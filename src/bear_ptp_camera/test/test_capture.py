"""The camera sources without a camera.

V4l2Source is driven against FakeDevice, a stand-in for v4l2.V4l2Device
(its device_factory) that behaves as uvcvideo does with an ELP module: S_FMT
and S_PARM answer with the nearest mode, the auto-exposure menu has only
Manual and Aperture Priority (0 -> ERANGE), the exposure time refuses to be
set outside manual mode (EACCES), integers are clamped. One test runs the
real V4l2Device over test_v4l2.py's byte-level fake kernel, so the source
and the device agree on the device's real API too.

FakeSource is driven by a simulated clock whose sleep advances it, so its
timing is checked exactly, and once against the real clocks.

What only a real camera can tell (this Mac has no V4L2): that a real ELP
and uvcvideo answer as the fakes do, the real controls' ranges, and the
kernel's frame timestamps.
"""

import errno
import math

import numpy as np
import pytest

from bear_ptp_camera import capture, jpeg, v4l2
from bear_ptp_camera.capture import (FAKE_DEVICE, CameraNotFound, CameraSettings, CapturedFrame,
                                     FakeSource, OpenedCamera, V4l2Source, frame_interval,
                                     make_source, parse_controls)
from bear_ptp_camera.synth import RollingShutterCamera
from bear_ptp_camera.timing import ClockSnapshot
from bear_ptp_camera.v4l2 import Control, DeviceGone, Frame, V4l2Error

MONO = 1_234_567_891_011        # CLOCK_MONOTONIC, us (14 days of uptime)
RAW_MINUS_MONO = -4_321_987     # chrony has slewed monotonic away from raw
REAL_MINUS_MONO = 1_790_000_000_000_000 - MONO   # a 2026 realtime clock

MJPG, YUYV = "MJPG", "YUYV"
FLAGS_UVC = v4l2.BUF_FLAG_TIMESTAMP_MONOTONIC | v4l2.BUF_FLAG_TSTAMP_SRC_SOE

# uvcvideo's ELP modes: (width, height) -> frame interval (num, den).
ELP_MODES = {
    MJPG: {(1920, 1080): (1, 30), (1280, 720): (1, 60), (640, 480): (83263, 10_000_000)},
    YUYV: {(1920, 1080): (1, 6), (640, 480): (1, 30)},
}

NEW = {v4l2.CID_EXPOSURE_AUTO: "Auto Exposure",
       v4l2.CID_EXPOSURE_ABSOLUTE: "Exposure Time, Absolute",
       v4l2.CID_EXPOSURE_AUTO_PRIORITY: "Exposure, Dynamic Framerate"}
OLD = {v4l2.CID_EXPOSURE_AUTO: "Exposure, Auto",
       v4l2.CID_EXPOSURE_ABSOLUTE: "Exposure (Absolute)",
       v4l2.CID_EXPOSURE_AUTO_PRIORITY: "Exposure, Auto Priority"}


def control(cid, name, kind, lo, hi, step=1, default=0, flags=0, menu=None):
    return Control(id=cid, name=name, key=v4l2.control_key(name), type=kind, minimum=lo,
                   maximum=hi, step=step, default=default, flags=flags, menu=dict(menu or {}))


def elp_controls(names=NEW, auto_menu=None):
    """The ELP's controls as QUERYCTRL describes them (GET_DEF garbage included)."""
    menu = {1: "Manual Mode", 3: "Aperture Priority Mode"} if auto_menu is None else auto_menu
    return [
        (control(v4l2.CID_BRIGHTNESS, "Brightness", v4l2.CTRL_TYPE_INTEGER, -64, 64,
                 default=-8193), 0),
        (control(v4l2.CID_GAIN, "Gain", v4l2.CTRL_TYPE_INTEGER, 0, 100), 0),
        (control(v4l2.CID_POWER_LINE_FREQUENCY, "Power Line Frequency", v4l2.CTRL_TYPE_MENU,
                 0, 2, default=1, menu={0: "Disabled", 1: "50 Hz", 2: "60 Hz"}), 1),
        (control(v4l2.CID_SHARPNESS, "Sharpness", v4l2.CTRL_TYPE_INTEGER, 0, 6, step=2), 2),
        (control(v4l2.CID_EXPOSURE_AUTO, names[v4l2.CID_EXPOSURE_AUTO], v4l2.CTRL_TYPE_MENU,
                 0, 3, default=3, menu=menu), 3),
        (control(v4l2.CID_EXPOSURE_ABSOLUTE, names[v4l2.CID_EXPOSURE_ABSOLUTE],
                 v4l2.CTRL_TYPE_INTEGER, 1, 5000, default=157), 157),
        (control(v4l2.CID_EXPOSURE_AUTO_PRIORITY, names[v4l2.CID_EXPOSURE_AUTO_PRIORITY],
                 v4l2.CTRL_TYPE_BOOLEAN, 0, 1), 1),       # powers up at 1
    ]


class FakeCamera:
    """One camera's state, shared by every FakeDevice opened on it."""

    def __init__(self, card="USB 2.0 Camera: HD USB Camera", driver="uvcvideo",
                 bus_info="usb-0000:01:00.0-1.3", modes=None, controls=None, kind="video",
                 open_errno=None, parm=True, max_buffers=32):
        self.card, self.driver, self.bus_info = card, driver, bus_info
        self.modes = modes if modes is not None else ELP_MODES
        entries = elp_controls() if controls is None else controls
        self.controls = {c.id: c for c, _ in entries}
        self.values = {c.id: value for c, value in entries}
        self.kind = kind
        self.open_errno = open_errno
        self.parm = parm
        self.max_buffers = max_buffers
        self.fmt = None
        self.interval = None
        self.frames = []          # what dequeue hands out, in order (a Frame or an exception)
        self.sets = []            # (cid, value) as asked
        self.keeps = {}           # cid -> the value the camera keeps whatever it is set to
        self.unreadable = set()   # cids G_CTRL fails for
        self.refuse = {}          # cid -> errno S_CTRL fails with
        self.undescribed = {}     # cid -> errno its QUERYCTRL fails with: left out of controls()
        self.start_errno = None
        self.format_errno = None
        self.opens = self.closes = 0
        self.streaming = False


class FakeDevice:
    """V4l2Device's interface over a FakeCamera (None: no such path)."""

    def __init__(self, path, camera):
        self.path = path
        self.camera = camera
        self.is_open = False
        self.timeouts = []

    def _check(self):
        if not self.is_open:
            raise V4l2Error(errno.EBADF, "%s is not open" % self.path)

    def open(self):
        cam = self.camera
        if cam is None:
            raise V4l2Error(errno.ENOENT, "open %s: no such device" % self.path)
        if cam.open_errno:
            why = "permission denied" if cam.open_errno == errno.EACCES else "failed"
            raise V4l2Error(cam.open_errno, "open %s: %s" % (self.path, why))
        if cam.kind != "video":
            raise V4l2Error(errno.EINVAL, "%s (%s) is not a video capture device" % (
                self.path, cam.card))
        self.is_open = True
        cam.opens += 1
        return self

    def close(self):
        if self.is_open:
            self.is_open = False
            self.camera.streaming = False
            self.camera.closes += 1

    def capability(self):
        self._check()
        cam = self.camera
        return {"driver": cam.driver, "card": cam.card, "bus_info": cam.bus_info,
                "version": 0x060C73, "capabilities": 0, "device_caps": 0x04000001}

    def formats(self):
        self._check()
        return [(code, code + " format") for code in self.camera.modes]

    def set_format(self, width, height, pixel_format):
        self._check()
        cam = self.camera
        if cam.format_errno:
            raise V4l2Error(cam.format_errno, "VIDIOC_S_FMT on %s: failed" % self.path)
        code = pixel_format if pixel_format in cam.modes else next(iter(cam.modes))
        sizes = cam.modes[code]
        size = min(sizes, key=lambda wh: abs(wh[0] - width) + abs(wh[1] - height))
        cam.fmt = (code, size)
        cam.interval = sizes[size]
        return {"width": size[0], "height": size[1], "fourcc": code,
                "bytesperline": 0 if code == MJPG else 2 * size[0],
                "sizeimage": size[0] * size[1] * 2, "field": 1, "colorspace": 8}

    def set_frame_interval(self, numerator, denominator):
        self._check()
        cam = self.camera
        if not cam.parm:
            return (0, 0)
        return cam.interval      # one interval per mode, as the ELP

    def frame_interval(self):
        self._check()
        return self.camera.interval if self.camera.parm else (0, 0)

    def controls(self):
        """As V4l2Device's: a control the camera fails to describe is left
        out and listed in control_errors."""
        self._check()
        cam = self.camera
        self.control_errors = [
            (cid, V4l2Error(code, "VIDIOC_QUERYCTRL 0x%08x on %s: failed" % (cid, self.path)))
            for cid, code in sorted(cam.undescribed.items())]
        return {c.key: c for c in cam.controls.values() if c.id not in cam.undescribed}

    def get_control(self, cid):
        self._check()
        cam = self.camera
        if cid not in cam.controls or cid in cam.unreadable:
            raise V4l2Error(errno.EIO, "VIDIOC_G_CTRL 0x%08x on %s: failed" % (cid, self.path))
        return cam.values[cid]

    def set_control(self, cid, value):
        self._check()
        cam = self.camera
        cam.sets.append((cid, value))
        ctrl = cam.controls.get(cid)
        if ctrl is None:
            raise V4l2Error(errno.EINVAL, "no control 0x%08x" % cid)
        if cid in cam.refuse:
            raise V4l2Error(cam.refuse[cid], "VIDIOC_S_CTRL 0x%08x = %d: refused" % (cid, value))
        if (cid == v4l2.CID_EXPOSURE_ABSOLUTE and v4l2.CID_EXPOSURE_AUTO in cam.controls
                and cam.values[v4l2.CID_EXPOSURE_AUTO] != v4l2.EXPOSURE_MANUAL):
            raise V4l2Error(errno.EACCES, "VIDIOC_S_CTRL 0x%08x: not in manual mode" % cid)
        if ctrl.type == v4l2.CTRL_TYPE_MENU:
            if value not in ctrl.menu:
                raise V4l2Error(errno.ERANGE, "VIDIOC_S_CTRL 0x%08x = %d: out of range" % (
                    cid, value))
        else:
            value = min(max(value, ctrl.minimum), ctrl.maximum)
        cam.values[cid] = cam.keeps.get(cid, value)
        return cam.values[cid]

    def start(self, buffers=4):
        self._check()
        cam = self.camera
        if cam.start_errno:
            raise V4l2Error(cam.start_errno, "VIDIOC_STREAMON on %s: no bandwidth" % self.path)
        cam.streaming = True
        return min(buffers, cam.max_buffers)

    def stop(self):
        self.camera.streaming = False

    def dequeue(self, timeout_s):
        self._check()
        self.timeouts.append(timeout_s)
        cam = self.camera
        if not cam.frames:
            return None
        item = cam.frames.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class Hardware:
    """device_factory: FakeDevices over the cameras at their paths."""

    def __init__(self, cameras=None):
        self.cameras = dict(cameras or {})
        self.devices = []

    def __call__(self, path):
        device = FakeDevice(path, self.cameras.get(path))
        self.devices.append(device)
        return device


class Clocks:
    """clock_reader: a ClockSnapshot per call, monotonic advancing 10 us a
    call unless told otherwise; the offsets are the constants above."""

    def __init__(self, mono=MONO):
        self.mono = mono
        self.calls = 0

    def __call__(self):
        self.calls += 1
        snap = ClockSnapshot(mono_us=self.mono, raw_us=self.mono + RAW_MINUS_MONO,
                             real_us=self.mono + REAL_MINUS_MONO)
        self.mono += 10
        return snap


def sysfs(tmp_path, hwtimestamps="0", clock="CLOCK_MONOTONIC"):
    folder = tmp_path / "sys" / "module" / "uvcvideo" / "parameters"
    folder.mkdir(parents=True)
    if hwtimestamps is not None:
        (folder / "hwtimestamps").write_text(hwtimestamps + "\n")
    if clock is not None:
        (folder / "clock").write_text(clock + "\n")
    return str(tmp_path / "sys")


def source(tmp_path, camera=None, hw="0", clock="CLOCK_MONOTONIC", path="/dev/video0",
           **settings):
    camera = camera if camera is not None else FakeCamera()
    hardware = Hardware({path: camera})
    settings.setdefault("device", path)
    src = V4l2Source(CameraSettings(**settings), device_factory=hardware, clock_reader=Clocks(),
                     sysfs_root=sysfs(tmp_path, hw, clock), dev_dir=str(tmp_path / "dev"))
    return src, camera, hardware


def frame(seq, ts_us, data=b"\xff\xd8 frame \xff\xd9", flags=FLAGS_UVC, index=0):
    return Frame(data=data, index=index, sequence=seq, timestamp_us=ts_us, flags=flags,
                 bytesused=len(data))


# -- settings ---------------------------------------------------------------------------

def test_settings_defaults_are_the_elp_1080p30_mode_in_auto_exposure():
    s = CameraSettings()
    assert (s.device, s.width, s.height, s.fps, s.pixel_format, s.buffers) == (
        "", 1920, 1080, 30.0, "MJPG", 4)
    assert s.exposure_us == 0.0 and s.dynamic_framerate is False and s.controls == ()
    assert s.period_us == pytest.approx(33333.333)


def test_settings_normalise_and_coerce():
    s = CameraSettings(device=" /dev/video2 ", width=640.0, height=480, fps=120,
                       pixel_format="Y8", exposure_us=500, controls=["gain=10"])
    assert s.device == "/dev/video2" and s.width == 640 and isinstance(s.width, int)
    assert s.fps == 120.0 and s.exposure_us == 500.0
    assert s.pixel_format == "Y8"      # padded to 'Y8  ' by the kernel, spelled without
    assert s.controls == (("gain", 10),)


@pytest.mark.parametrize("kwargs, text", [
    (dict(width=0), "size"),
    (dict(height=-5), "size"),
    (dict(width=640.5), "whole"),
    (dict(width=True), "whole"),
    (dict(buffers=0), "buffers"),
    (dict(buffers=33), "buffers"),
    (dict(fps=0), "fps"),
    (dict(fps=float("inf")), "fps"),
    (dict(fps=float("nan")), "fps"),
    (dict(exposure_us=-1), "exposure_us"),
    (dict(exposure_us=float("nan")), "exposure_us"),
    (dict(pixel_format="MJPEG"), "fourcc"),
    (dict(pixel_format=""), "fourcc"),
    (dict(controls=["gain"]), "key=value"),
])
def test_settings_refuse(kwargs, text):
    with pytest.raises(ValueError, match=text):
        CameraSettings(**kwargs)


def test_parse_controls():
    assert parse_controls(["gain=10", " brightness = -3 ", "0x9a0902=0x10", "sharpness=0"]) == (
        ("gain", 10), ("brightness", -3), ("0x9a0902", 16), ("sharpness", 0))
    assert parse_controls([("gain", 5), (0x980913, 6)]) == (("gain", 5), (0x980913, 6))
    assert parse_controls(None) == () and parse_controls([]) == ()


@pytest.mark.parametrize("bad", [["gain"], ["=5"], ["gain="], ["gain=ten"], ["gain=1.5"],
                                 [("gain", 1.5)], [("gain",)], [("", 3)],
                                 ["gain=4294967296"], [7]])
def test_parse_controls_refuses(bad):
    with pytest.raises(ValueError):
        parse_controls(bad)


@pytest.mark.parametrize("fps, interval", [(30, (1, 30)), (60.0, (1, 60)), (120.1, (10, 1201)),
                                           (29.97, (100, 2997)), (7.5, (2, 15)),
                                           (0.5, (2, 1))])
def test_frame_interval_is_exact(fps, interval):
    assert frame_interval(fps) == interval


def test_frame_interval_refuses_zero():
    with pytest.raises(ValueError):
        frame_interval(0)


# -- V4l2Source: opening and setting up -----------------------------------------------------

def test_manual_exposure_sets_manual_mode_then_the_time_and_reads_back(tmp_path):
    src, cam, _ = source(tmp_path, exposure_us=8000)
    opened = src.open()
    assert isinstance(opened, OpenedCamera)
    assert (opened.path, opened.card, opened.driver, opened.bus_info) == (
        "/dev/video0", "USB 2.0 Camera: HD USB Camera", "uvcvideo", "usb-0000:01:00.0-1.3")
    assert (opened.width, opened.height, opened.pixel_format) == (1920, 1080, "MJPG")
    assert opened.fps == 30.0 and opened.period_us == pytest.approx(1e6 / 30)
    # In this order: the time is refused (EACCES) until the mode is manual.
    assert cam.sets == [(v4l2.CID_EXPOSURE_AUTO, 1), (v4l2.CID_EXPOSURE_ABSOLUTE, 80),
                        (v4l2.CID_EXPOSURE_AUTO_PRIORITY, 0)]
    assert cam.values[v4l2.CID_EXPOSURE_AUTO_PRIORITY] == 0   # was 1 at power-up
    assert opened.exposure_mode == "manual" and opened.exposure_us == 8000.0
    assert "auto_exposure=1 (manual)" in opened.applied
    assert "exposure_time_absolute=80" in opened.applied
    assert "exposure_dynamic_framerate=0" in opened.applied
    assert "buffers=4" in opened.applied
    assert opened.warnings == []
    assert opened.hwtimestamps == "0"
    assert opened.timestamp_clock == "" and opened.timestamp_source == ""   # no frame yet
    assert cam.streaming
    assert src.exposure() == (8000.0, True)


@pytest.mark.parametrize("exposure_us, units, warned", [
    (8049, 80, False),      # round(80.49)
    (8050, 80, False),      # round half to even: 80.5 -> 80
    (8150, 82, False),      # 81.5 -> 82
    (30, 1, True),          # round(0.3) = 0, below the range: the shortest, 100 us
    (600_000, 5000, True),  # above the range: the longest, 500 ms
])
def test_manual_exposure_rounds_to_100_us_and_clamps(tmp_path, exposure_us, units, warned):
    src, cam, _ = source(tmp_path, exposure_us=exposure_us)
    opened = src.open()
    assert cam.values[v4l2.CID_EXPOSURE_ABSOLUTE] == units
    assert opened.exposure_us == units * 100.0
    clamp_warnings = [w for w in opened.warnings if "outside the camera's range" in w]
    assert bool(clamp_warnings) == warned
    if exposure_us > opened.period_us:
        assert any("longer than the frame period" in w for w in opened.warnings)


def test_manual_exposure_longer_than_the_frame_is_a_warning(tmp_path):
    src, _, _ = source(tmp_path, exposure_us=40_000)
    opened = src.open()
    assert opened.exposure_us == 40_000.0
    assert any("40000 us is longer than the frame period 33333 us" in w
               for w in opened.warnings)


def test_a_value_the_camera_does_not_keep_is_a_warning(tmp_path):
    cam = FakeCamera()
    cam.keeps[v4l2.CID_EXPOSURE_ABSOLUTE] = 79
    src, _, _ = source(tmp_path, camera=cam, exposure_us=8000)
    opened = src.open()
    # The value read back is what the stamps use.
    assert opened.exposure_us == 7900.0
    assert src.exposure() == (7900.0, True)
    assert any("exposure_time_absolute set to 80, the camera kept 79" in w
               for w in opened.warnings)


def test_auto_exposure_prefers_aperture_priority_and_polls_the_time(tmp_path):
    src, cam, _ = source(tmp_path)
    opened = src.open()
    assert (v4l2.CID_EXPOSURE_AUTO, 3) in cam.sets
    assert v4l2.CID_EXPOSURE_ABSOLUTE not in [cid for cid, _ in cam.sets]
    assert opened.exposure_mode == "auto"
    assert opened.exposure_us == 15700.0          # what the camera had
    assert "auto_exposure=3 (aperture priority)" in opened.applied
    cam.values[v4l2.CID_EXPOSURE_ABSOLUTE] = 333   # the camera's AE moved
    assert src.exposure() == (33300.0, True)
    cam.unreadable.add(v4l2.CID_EXPOSURE_ABSOLUTE)
    assert src.exposure() == (None, False)


def test_auto_exposure_falls_back_to_full_auto_without_aperture_priority(tmp_path):
    cam = FakeCamera(controls=elp_controls(auto_menu={0: "Auto Mode", 1: "Manual Mode"}))
    src, _, _ = source(tmp_path, camera=cam)
    opened = src.open()
    assert (v4l2.CID_EXPOSURE_AUTO, 0) in cam.sets
    assert "auto_exposure=0 (auto)" in opened.applied
    assert opened.exposure_mode == "auto" and opened.warnings == []


def test_auto_exposure_menu_without_an_automatic_mode(tmp_path):
    cam = FakeCamera(controls=elp_controls(auto_menu={1: "Manual Mode"}))
    src, _, _ = source(tmp_path, camera=cam)
    opened = src.open()
    assert v4l2.CID_EXPOSURE_AUTO not in [cid for cid, _ in cam.sets]
    assert any("no automatic mode" in w for w in opened.warnings)


def test_never_zero_on_the_elp(tmp_path):
    """The ELP answers auto_exposure 0 with ERANGE: auto must not try it."""
    src, cam, _ = source(tmp_path)
    src.open()
    assert (v4l2.CID_EXPOSURE_AUTO, 0) not in cam.sets


def test_controls_on_a_kernel_with_the_old_names(tmp_path):
    cam = FakeCamera(controls=elp_controls(OLD))
    src, _, _ = source(tmp_path, camera=cam, exposure_us=1000, dynamic_framerate=True,
                       controls=["exposure_auto_priority=1"])
    opened = src.open()
    assert "exposure_auto=1 (manual)" in opened.applied
    assert "exposure_absolute=10" in opened.applied
    assert "exposure_auto_priority=1" in opened.applied
    assert cam.values[v4l2.CID_EXPOSURE_AUTO_PRIORITY] == 1
    assert opened.warnings == []


def test_new_names_found_from_old_keys_and_ids(tmp_path):
    src, cam, _ = source(tmp_path, controls=[
        "exposure_auto_priority=1", "gain=40", "0x980900=-10", ("power_line_frequency", 2),
        (v4l2.CID_SHARPNESS, 3)])
    opened = src.open()
    assert cam.values[v4l2.CID_EXPOSURE_AUTO_PRIORITY] == 1   # extra controls come last
    assert cam.values[v4l2.CID_GAIN] == 40
    assert cam.values[v4l2.CID_BRIGHTNESS] == -10
    assert cam.values[v4l2.CID_POWER_LINE_FREQUENCY] == 2
    assert cam.values[v4l2.CID_SHARPNESS] == 4    # 3 on a step-2 grid from 0: rounds up
    assert any("sharpness 3 is outside" in w for w in opened.warnings)
    assert "gain=40" in opened.applied and "brightness=-10" in opened.applied


def test_extra_control_problems_are_warnings_not_failures(tmp_path):
    cam = FakeCamera()
    cam.refuse[v4l2.CID_GAIN] = errno.EIO
    src, _, _ = source(tmp_path, camera=cam, controls=[
        "focus_absolute=10", "power_line_frequency=7", "gain=5", "brightness=999"])
    opened = src.open()
    text = "\n".join(opened.warnings)
    assert "no control 'focus_absolute'" in text
    assert "power_line_frequency: 7 is not one of the menu entries [0, 1, 2]" in text
    assert "setting gain = 5 failed" in text
    assert "brightness 999 is outside the camera's range -64..64" in text
    assert cam.values[v4l2.CID_BRIGHTNESS] == 64
    assert cam.streaming


def test_a_control_the_camera_cannot_describe_is_left_out_with_a_warning(tmp_path):
    # uvcvideo's QUERYCTRL fails (EIO, EPIPE, ...) for a control whose
    # GET_DEF/MIN/MAX the camera stalls; one the setup does not need must
    # not keep the camera from opening.
    cam = FakeCamera()
    cam.undescribed[v4l2.CID_BRIGHTNESS] = errno.EIO
    src, _, _ = source(tmp_path, camera=cam, exposure_us=8000,
                       controls=["brightness=3", "focus_absolute=1", "gain=7"])
    opened = src.open()
    assert opened.exposure_mode == "manual" and opened.exposure_us == 8000.0
    assert "gain=7" in opened.applied
    text = "\n".join(opened.warnings)
    assert ("a control the camera failed to describe is left out: [Errno 5] "
            "VIDIOC_QUERYCTRL 0x00980900") in text
    assert "control 'brightness' not set: the camera failed to describe it" in text
    assert "no control 'focus_absolute'" in text
    assert "or it is one the camera failed to describe" in text
    assert v4l2.CID_BRIGHTNESS not in [cid for cid, _ in cam.sets]
    assert cam.streaming


@pytest.mark.parametrize("cid", [v4l2.CID_EXPOSURE_AUTO, v4l2.CID_EXPOSURE_ABSOLUTE,
                                 v4l2.CID_EXPOSURE_AUTO_PRIORITY])
@pytest.mark.parametrize("exposure_us", [0, 8000])
def test_an_exposure_control_the_camera_cannot_describe_fails_the_open(
        tmp_path, cid, exposure_us):
    # Left out, it would open with the exposure unset or unknown (the
    # stamp's exposure_us / 2) or the frame rate free to stretch.
    cam = FakeCamera()
    cam.undescribed[cid] = errno.EPIPE
    src, _, _ = source(tmp_path, camera=cam, exposure_us=exposure_us)
    with pytest.raises(V4l2Error) as error:
        src.open()
    assert not isinstance(error.value, DeviceGone) and error.value.errno == errno.EPIPE
    assert "0x%08x" % cid in str(error.value) and "exposure setup needs" in str(error.value)
    assert str(error.value).count("[Errno") == 1
    assert cam.sets == [] and not cam.streaming and cam.opens == cam.closes == 1


def test_an_exposure_time_given_as_an_extra_control_is_the_one_used(tmp_path):
    src, _, _ = source(tmp_path, exposure_us=8000, controls=["exposure_time_absolute=20"])
    opened = src.open()
    assert opened.exposure_us == 2000.0 and src.exposure() == (2000.0, True)


def test_dynamic_framerate_on(tmp_path):
    src, cam, _ = source(tmp_path, dynamic_framerate=True)
    opened = src.open()
    assert cam.values[v4l2.CID_EXPOSURE_AUTO_PRIORITY] == 1
    assert "exposure_dynamic_framerate=1" in opened.applied


def test_a_camera_without_exposure_controls(tmp_path):
    plain = [(c, v) for c, v in elp_controls()
             if c.id not in (v4l2.CID_EXPOSURE_AUTO, v4l2.CID_EXPOSURE_ABSOLUTE,
                             v4l2.CID_EXPOSURE_AUTO_PRIORITY)]
    src, _, _ = source(tmp_path, camera=FakeCamera(controls=plain))
    opened = src.open()
    assert opened.exposure_mode == "fixed (no control)" and opened.exposure_us is None
    assert src.exposure() == (None, False)
    src2, _, _ = source(tmp_path / "2", camera=FakeCamera(controls=plain), exposure_us=1000,
                        dynamic_framerate=True)
    opened2 = src2.open()
    assert opened2.exposure_mode == "fixed (no control)" and src2.exposure() == (None, False)
    text = "\n".join(opened2.warnings)
    assert "no exposure_time_absolute control" in text
    assert "no exposure_dynamic_framerate control" in text


def test_exposure_time_without_an_auto_exposure_control(tmp_path):
    controls = [(c, v) for c, v in elp_controls() if c.id != v4l2.CID_EXPOSURE_AUTO]
    src, cam, _ = source(tmp_path, camera=FakeCamera(controls=controls), exposure_us=2000)
    opened = src.open()
    assert opened.exposure_mode == "manual" and opened.exposure_us == 2000.0
    src2, cam2, _ = source(tmp_path / "2", camera=FakeCamera(controls=controls))
    opened2 = src2.open()
    assert opened2.exposure_mode == "auto" and src2.exposure() == (15700.0, True)
    assert any("no auto_exposure control" in w for w in opened2.warnings)


def test_what_the_driver_chose_is_used_and_differences_are_warnings(tmp_path):
    src, _, _ = source(tmp_path, width=1280, height=700, fps=30)
    opened = src.open()
    assert (opened.width, opened.height, opened.fps) == (1280, 720, 60.0)
    assert opened.period_us == pytest.approx(16666.667)
    text = "\n".join(opened.warnings)
    assert "asked for 1280x700, the camera delivers 1280x720" in text
    assert "asked for 30 fps, the camera runs 1280x720 MJPG at 60.000 fps" in text


def test_vga120_is_120_101_fps_without_a_warning(tmp_path):
    src, _, _ = source(tmp_path, width=640, height=480, fps=120)
    opened = src.open()
    assert opened.fps == pytest.approx(120.101, abs=1e-3)
    assert opened.period_us == pytest.approx(8326.3)
    assert opened.warnings == []


def test_a_format_the_camera_lacks_is_a_warning_naming_what_it_offers(tmp_path):
    src, _, _ = source(tmp_path, pixel_format="H264")
    opened = src.open()
    assert opened.pixel_format == "MJPG" and opened.jpeg
    assert any("asked for H264, the camera delivers MJPG (it offers MJPG, YUYV)" in w
               for w in opened.warnings)


def test_a_driver_without_a_frame_interval_keeps_the_asked_rate(tmp_path):
    src, _, _ = source(tmp_path, camera=FakeCamera(parm=False), fps=25)
    opened = src.open()
    assert opened.fps == 25.0 and opened.period_us == 40_000.0
    assert any("does not report its frame interval" in w for w in opened.warnings)


def test_fewer_buffers_granted_is_a_warning(tmp_path):
    src, _, _ = source(tmp_path, camera=FakeCamera(max_buffers=2), buffers=6)
    opened = src.open()
    assert "buffers=2" in opened.applied
    assert any("asked for 6 buffers, the driver granted 2" in w for w in opened.warnings)


@pytest.mark.parametrize("hw, warned", [("0", False), ("N", False), ("1", True), ("Y", True),
                                        (None, True)])
def test_hwtimestamps_parameter(tmp_path, hw, warned):
    src, _, _ = source(tmp_path, hw=hw)
    opened = src.open()
    assert opened.hwtimestamps == hw
    hw_warnings = [w for w in opened.warnings if "hwtimestamps" in w]
    assert bool(hw_warnings) == warned
    if hw is None:
        assert "cannot read" in hw_warnings[0]


def test_hwtimestamps_is_not_read_for_another_driver(tmp_path):
    src, _, _ = source(tmp_path, camera=FakeCamera(driver="vivid"), hw=None)
    opened = src.open()
    assert opened.hwtimestamps is None and opened.warnings == []


# -- V4l2Source: frames ---------------------------------------------------------------------

def test_frames_carry_the_driver_stamp_and_the_clocks_read_after_dequeue(tmp_path):
    src, cam, hardware = source(tmp_path)
    opened = src.open()
    clocks = src._clock_reader
    cam.frames = [frame(7, MONO - 25_000, data=b"\xff\xd8one\xff\xd9"),
                  frame(8, MONO + 8_333, flags=FLAGS_UVC | v4l2.BUF_FLAG_ERROR)]
    calls = clocks.calls
    got = src.read(0.5)
    assert isinstance(got, CapturedFrame)
    assert clocks.calls == calls + 1          # one snapshot, right after the dequeue
    assert hardware.devices[-1].timeouts == [0.5]
    assert got.data == b"\xff\xd8one\xff\xd9" and got.sequence == 7
    assert got.kernel_us == MONO - 25_000 and got.kernel_clock == "monotonic"
    assert (got.width, got.height, got.pixel_format) == (1920, 1080, "MJPG")
    assert got.clocks.raw_us - got.clocks.mono_us == RAW_MINUS_MONO
    assert got.error is False and got.flags == FLAGS_UVC
    assert opened.timestamp_clock == "monotonic"
    assert opened.timestamp_source == "start of exposure"    # what uvcvideo claims
    second = src.read()
    assert second.error is True and second.sequence == 8
    assert src.read() is None                 # nothing waiting
    assert opened.warnings == []


def test_a_driver_stamp_on_no_known_clock_is_replaced_by_the_dequeue_time(tmp_path):
    src, cam, _ = source(tmp_path)
    opened = src.open()
    cam.frames = [frame(0, 42, flags=v4l2.BUF_FLAG_TIMESTAMP_UNKNOWN),
                  frame(1, 43, flags=v4l2.BUF_FLAG_TIMESTAMP_COPY)]
    got = src.read()
    assert got.kernel_clock == "dequeue" and got.kernel_us == got.clocks.mono_us
    assert opened.timestamp_clock == "unknown"
    assert opened.timestamp_source == "end of frame"
    assert len(opened.warnings) == 1 and "not on CLOCK_MONOTONIC (unknown)" in opened.warnings[0]
    got = src.read()
    assert got.kernel_clock == "dequeue"
    assert len(opened.warnings) == 1          # said once, at the first frame


def test_uvcvideo_clock_realtime_is_not_taken_for_monotonic(tmp_path):
    src, cam, _ = source(tmp_path, clock="CLOCK_REALTIME")
    opened = src.open()
    assert any("clock=CLOCK_REALTIME" in w for w in opened.warnings)
    cam.frames = [frame(0, 1_790_000_000_123_456)]
    got = src.read()
    assert got.kernel_clock == "realtime" and got.kernel_us == 1_790_000_000_123_456
    assert opened.timestamp_clock == "realtime"


def test_device_gone_while_reading_propagates(tmp_path):
    src, cam, _ = source(tmp_path)
    src.open()
    cam.frames = [DeviceGone(errno.ENODEV, "VIDIOC_DQBUF on /dev/video0: No such device")]
    with pytest.raises(DeviceGone):
        src.read()
    src.close()
    assert not cam.streaming and cam.closes == 1


def test_close_is_idempotent_and_ends_reads_and_polls(tmp_path):
    src, cam, _ = source(tmp_path)
    assert src.exposure() == (None, False)          # before open
    with src as same:
        assert same is src and cam.streaming
    assert cam.closes == 1
    src.close()
    assert cam.closes == 1
    assert src.exposure() == (None, False)
    with pytest.raises(V4l2Error) as info:
        src.read()
    assert info.value.errno == errno.EBADF
    # And it opens again (the node's reconnect).
    src.open()
    assert cam.opens == 2 and cam.streaming
    assert src.open() is src.opened                 # already open: nothing more
    assert cam.opens == 2
    src.close()


# -- V4l2Source: which device ---------------------------------------------------------------

def make_dev(tmp_path, names):
    dev = tmp_path / "dev"
    dev.mkdir(exist_ok=True)
    for name in names:
        (dev / name).write_text("")
    return str(dev)


def auto_source(tmp_path, cameras, names, **settings):
    dev = make_dev(tmp_path, names)
    hardware = Hardware({dev + "/" + name: cam for name, cam in cameras.items()})
    src = V4l2Source(CameraSettings(**settings), device_factory=hardware, clock_reader=Clocks(),
                     sysfs_root=sysfs(tmp_path), dev_dir=dev)
    return src, hardware, dev


def test_auto_picks_the_first_capture_device_offering_the_format(tmp_path):
    yuyv_only = FakeCamera(card="YUYV webcam", modes={YUYV: {(640, 480): (1, 30)}})
    elp = FakeCamera()
    cameras = {"video0": yuyv_only, "video1": FakeCamera(kind="meta"),
               "video2": FakeCamera(open_errno=errno.EACCES), "video10": FakeCamera(),
               "video3": elp}
    src, hardware, dev = auto_source(tmp_path, cameras,
                                     ["video0", "video1", "video2", "video3", "video10",
                                      "video", "videoX", "media0"])
    opened = src.open()
    assert opened.path == dev + "/video3" and opened.card == elp.card
    # Looked at in number order; every one it did not take is closed again.
    assert [d.path for d in hardware.devices] == [dev + "/video%d" % n for n in (0, 1, 2, 3)]
    assert yuyv_only.opens == yuyv_only.closes == 1
    assert elp.streaming
    src.close()


def test_auto_finds_yuyv_when_asked_for_it(tmp_path):
    yuyv_only = FakeCamera(card="YUYV webcam", modes={YUYV: {(640, 480): (1, 30)}})
    src, _, dev = auto_source(tmp_path, {"video0": FakeCamera(kind="meta"),
                                         "video1": yuyv_only},
                              ["video0", "video1"], pixel_format="YUYV", width=640, height=480)
    assert src.open().path == dev + "/video1"


def test_no_device_offering_the_format_says_what_was_found(tmp_path):
    cameras = {"video0": FakeCamera(modes={YUYV: {(640, 480): (1, 30)}}),
               "video1": FakeCamera(kind="meta"), "video2": FakeCamera(open_errno=errno.EACCES)}
    src, _, dev = auto_source(tmp_path, cameras, ["video0", "video1", "video2"])
    with pytest.raises(CameraNotFound) as info:
        src.open()
    text = str(info.value)
    assert info.value.errno == errno.ENOENT and isinstance(info.value, OSError)
    assert "no capture device offers MJPG" in text
    assert dev + "/video0 offers YUYV" in text
    assert "not a video capture device" in text
    assert "permission denied" in text
    assert all(not cam.streaming and cam.opens == cam.closes for cam in cameras.values())


def test_no_video_devices_at_all(tmp_path):
    src, _, _ = auto_source(tmp_path, {}, ["null", "media0"])
    with pytest.raises(CameraNotFound, match="no video devices"):
        src.open()
    missing = V4l2Source(CameraSettings(), device_factory=Hardware(),
                         dev_dir=str(tmp_path / "nowhere"))
    with pytest.raises(CameraNotFound, match="no video devices"):
        missing.open()


def test_a_named_device_that_does_not_exist_is_camera_not_found(tmp_path):
    src = V4l2Source(CameraSettings(device="/dev/v4l/by-id/usb-HD_USB_Camera-video-index0"),
                     device_factory=Hardware())
    with pytest.raises(CameraNotFound, match="no such device") as info:
        src.open()
    assert info.value.errno == errno.ENOENT


def test_a_named_device_that_cannot_be_opened_is_the_device_error(tmp_path):
    src, cam, _ = source(tmp_path, camera=FakeCamera(open_errno=errno.EACCES))
    with pytest.raises(V4l2Error) as info:
        src.open()
    assert not isinstance(info.value, CameraNotFound)
    assert info.value.errno == errno.EACCES


@pytest.mark.parametrize("failure", ["start", "format"])
def test_a_failure_while_setting_up_closes_the_device(tmp_path, failure):
    cam = FakeCamera()
    if failure == "start":
        cam.start_errno = errno.ENOSPC
    else:
        cam.format_errno = errno.EBUSY
    src, _, _ = source(tmp_path, camera=cam)
    with pytest.raises(V4l2Error):
        src.open()
    assert cam.opens == cam.closes == 1 and not cam.streaming
    assert src.exposure() == (None, False)
    with pytest.raises(V4l2Error):
        src.read()


def test_against_the_real_device_class_over_a_fake_kernel(tmp_path):
    """V4l2Device (the real one) over test_v4l2.py's byte-level fake
    kernel: the source's calls are the device's real API."""
    test_v4l2 = pytest.importorskip("test_v4l2")
    kernel, camera = test_v4l2.elp_kernel()
    settings = CameraSettings(device="/dev/video0", width=1280, height=720, fps=60,
                              exposure_us=4000, controls=["gain=12"])
    src = V4l2Source(settings, device_factory=lambda path: v4l2.V4l2Device(path, kernel),
                     clock_reader=Clocks(), sysfs_root=sysfs(tmp_path))
    opened = src.open()
    assert (opened.width, opened.height, opened.pixel_format) == (1280, 720, "MJPG")
    assert opened.period_us == pytest.approx(16666.6, abs=0.1)
    assert camera.controls[0x9A0901]["value"] == 1          # manual
    assert camera.controls[0x9A0902]["value"] == 40         # 4000 us
    assert camera.controls[0x9A0903]["value"] == 0          # was 1 at power-up
    assert camera.controls[0x980913]["value"] == 12
    assert opened.exposure_us == 4000.0 and opened.warnings == []
    payload = b"\xff\xd8" + bytes(range(256)) * 40 + b"\xff\xd9"
    camera.produce(payload, MONO)
    got = src.read(0.1)
    assert got.data == payload and got.kernel_us == MONO and got.kernel_clock == "monotonic"
    assert got.sequence == 0 and not got.error
    assert src.read(0.0) is None
    src.close()
    assert not camera.streaming


def test_a_camera_that_stalls_one_control_over_the_real_device_class(tmp_path):
    """QUERYCTRL failing for one control, at the byte level: Hue (not
    needed) opens with a warning; exposure_time_absolute fails the open
    until the camera answers again; the camera going away is DeviceGone."""
    test_v4l2 = pytest.importorskip("test_v4l2")
    kernel, camera = test_v4l2.elp_kernel()
    root = sysfs(tmp_path)

    def new_source():
        settings = CameraSettings(device="/dev/video0", exposure_us=1000)
        return V4l2Source(settings, device_factory=lambda path: v4l2.V4l2Device(path, kernel),
                          clock_reader=Clocks(), sysfs_root=root)

    camera.query_errors[v4l2.CID_HUE] = errno.EIO       # every time
    src = new_source()
    opened = src.open()
    assert opened.exposure_mode == "manual" and opened.exposure_us == 1000.0
    assert camera.controls[0x9A0901]["value"] == 1      # manual
    assert camera.controls[0x9A0902]["value"] == 10     # 1000 us
    assert camera.controls[0x9A0903]["value"] == 0      # was 1 at power-up
    walk, hue = opened.warnings
    assert "stopped at an error" in walk and "after 0x00980902" in walk
    assert "left out" in hue and "0x00980903" in hue and "Input/output error" in hue
    assert camera.streaming
    src.close()

    camera.query_errors[v4l2.CID_EXPOSURE_ABSOLUTE] = [errno.EIO]   # once
    with pytest.raises(V4l2Error) as error:
        new_source().open()
    assert error.value.errno == errno.EIO and "exposure_time_absolute" in str(error.value)
    assert kernel.fds == {} and not camera.streaming
    src = new_source()
    assert src.open().exposure_us == 1000.0              # the node's next attempt opens
    src.close()

    camera.query_errors[v4l2.CID_EXPOSURE_ABSOLUTE] = errno.ENODEV
    with pytest.raises(DeviceGone):
        new_source().open()
    assert kernel.fds == {}


# -- FakeSource ------------------------------------------------------------------------------

class SimClock:
    """A clock_reader and sleep for FakeSource: sleeping advances the clock,
    so nothing waits and every instant is known."""

    def __init__(self, mono=MONO):
        self.mono = mono
        self.sleeps = []

    def read(self):
        return ClockSnapshot(mono_us=self.mono, raw_us=self.mono + RAW_MINUS_MONO,
                             real_us=self.mono + REAL_MINUS_MONO)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.mono += int(math.ceil(seconds * 1e6))


def fake(sim=None, camera=None, **kwargs):
    sim = sim or SimClock()
    settings = kwargs.pop("settings", None) or CameraSettings(
        device="fake", width=64, height=48, fps=30)
    if camera is None:
        camera = RollingShutterCamera(width=settings.width, height=settings.height,
                                      period_us=33333.0, readout_us=30000.0, exposure_us=2000.0,
                                      first_frame_us=sim.mono + 50_000, noise=0.0)
    return FakeSource(settings, camera=camera, clock_reader=sim.read, sleep=sim.sleep,
                      **kwargs), sim, camera


def test_fake_frames_are_stamped_from_the_truth_and_delivered_after_the_latency():
    src, sim, cam = fake(delay_us=7000.0, latency_us=2500.0)
    opened = src.open()
    assert (opened.path, opened.driver, opened.timestamp_clock) == ("fake", "synth", "monotonic")
    assert opened.exposure_mode == "auto" and opened.exposure_us == 2000.0
    assert opened.period_us == 33333.0 and opened.fps == pytest.approx(30.0003)
    for k in range(5):
        got = src.read(1.0)
        truth = cam.frame_time_us(k)       # the middle row's mid-exposure
        assert got.sequence == k
        assert got.kernel_us == math.floor(truth + 1000.0 + 7000.0)
        assert got.kernel_clock == "monotonic"
        assert got.clocks.mono_us == got.kernel_us + 2500       # dequeued after the latency
        assert got.clocks.raw_us - got.clocks.mono_us == RAW_MINUS_MONO
        assert not got.error and got.flags & v4l2.BUF_FLAG_TIMESTAMP_MONOTONIC
        assert jpeg.is_jpeg(got.data)
    assert src.exposure() == (2000.0, True)


def test_fake_frames_are_the_cameras_images():
    src, _, cam = fake(cycle=0)
    src.open()
    for k in range(3):
        got = src.read(1.0)
        decoded = jpeg.decode_gray(got.data)
        assert decoded.shape == (48, 64)
        assert np.abs(decoded - cam.render(k).astype(np.float32)).mean() < 3.0


def test_fake_yuyv_is_the_gray_image_with_neutral_chroma():
    settings = CameraSettings(device="fake", width=64, height=48, pixel_format="YUYV")
    src, _, cam = fake(settings=settings, cycle=0)
    src.open()
    got = src.read(1.0)
    raw = np.frombuffer(got.data, dtype=np.uint8).reshape(48, 128)
    assert np.array_equal(raw[:, 0::2], cam.render(0))
    assert (raw[:, 1::2] == 128).all()


def test_fake_waits_with_the_timeout_and_returns_none():
    src, sim, cam = fake(delay_us=0.0, latency_us=0.0)
    src.open()
    first_due = math.floor(cam.frame_time_us(0) + 1000.0)
    wait = (first_due - sim.mono) / 1e6
    assert src.read(wait / 2) is None
    assert sim.sleeps == [wait / 2]          # slept the whole timeout
    got = src.read(1.0)
    assert got.sequence == 0 and sim.mono == first_due


def test_fake_jitter_only_adds_delay_and_is_reproducible():
    times = []
    for _ in range(2):
        src, _, cam = fake(jitter_us=3000.0, seed=11)
        src.open()
        stamps = [src.read(1.0) for _ in range(60)]
        late = np.array([f.kernel_us - math.floor(cam.frame_time_us(f.sequence) + 1000.0
                                                  + capture.FAKE_DELAY_US)
                         for f in stamps])
        assert late.min() >= 0 and late.max() < 3000
        assert late.std() > 500                 # spread over the range
        times.append([f.kernel_us for f in stamps])
    assert times[0] == times[1]


def test_fake_drops_and_errors_like_a_driver():
    src, _, _ = fake(drop_every=4, error_every=5)
    src.open()
    got = [src.read(1.0) for _ in range(8)]
    # Frames 3 and 7 never arrive (their sequence numbers are used up).
    assert [f.sequence for f in got] == [0, 1, 2, 4, 5, 6, 8, 9]
    assert [f.sequence for f in got if f.error] == [4, 9]
    assert all(f.flags & v4l2.BUF_FLAG_ERROR for f in got if f.error)
    assert src.dropped == 2 and src.delivered == 8


def test_fake_drops_frames_a_slow_reader_left_behind():
    src, sim, cam = fake(latency_us=0.0)
    src.open()
    src.read(1.0)
    sim.mono += int(10 * cam.period_us)     # the reader stalled for ten periods
    got = src.read(1.0)
    # Four buffers' worth survive the stall; the older ones are gone.
    assert got.sequence == 6
    assert src.dropped == 5


def test_fake_manual_exposure_is_set_on_the_camera():
    settings = CameraSettings(device="fake", width=64, height=48, exposure_us=500)
    src, _, cam = fake(settings=settings)
    opened = src.open()
    assert cam.exposure_us == 500.0 and opened.exposure_mode == "manual"
    assert src.exposure() == (500.0, True)


def test_fake_refuses_formats_it_cannot_make():
    for settings in (CameraSettings(device="fake", width=64, height=48, pixel_format="H264"),
                     CameraSettings(device="fake", width=63, height=48, pixel_format="YUYV")):
        src, _, _ = fake(settings=settings)
        with pytest.raises(V4l2Error) as info:
            src.open()
        assert info.value.errno == errno.EINVAL


def test_fake_close_and_reopen():
    src, _, _ = fake()
    with src:
        assert src.read(1.0).sequence == 0
    assert src.exposure() == (None, False)
    with pytest.raises(V4l2Error):
        src.read()
    src.open()
    assert src.read(1.0).sequence == 0      # a fresh stream counts from 0


def test_fake_built_from_the_settings_renders_a_cycle_once():
    sim = SimClock()
    settings = CameraSettings(device="fake", width=96, height=64, fps=60, exposure_us=0)
    src = FakeSource(settings, clock_reader=sim.read, sleep=sim.sleep)
    opened = src.open()
    cam = src.camera
    assert (cam.width, cam.height) == (96, 64)
    assert cam.period_us == pytest.approx(16666.667)
    assert cam.readout_us == pytest.approx(0.9 * cam.period_us)
    assert cam.exposure_us == capture.FAKE_AUTO_EXPOSURE_US
    assert cam.first_frame_us > MONO
    assert src.cycle == capture.FAKE_CYCLE and len(src._cache) == capture.FAKE_CYCLE
    frames = [src.read(1.0) for _ in range(capture.FAKE_CYCLE + 2)]
    assert frames[capture.FAKE_CYCLE].data is frames[0].data     # repeated, not re-rendered
    assert frames[1].data != frames[0].data
    assert opened.fps == pytest.approx(60.0)


def test_fake_delivers_in_real_time():
    """With the real clocks: frames arrive a period apart, each after its stamp."""
    settings = CameraSettings(device="fake", width=32, height=24, fps=100)
    src = FakeSource(settings, latency_us=1000, jitter_us=200, cycle=2)
    src.open()
    frames = [src.read(1.0) for _ in range(12)]
    src.close()
    assert [f.sequence for f in frames] == list(range(12))
    for f in frames:
        assert f.clocks.mono_us >= f.kernel_us + 1000 - 50   # not dequeued before its time
    arrivals = np.diff([f.clocks.mono_us for f in frames[2:]])
    assert np.median(arrivals) == pytest.approx(10_000, abs=1500)


def test_make_source():
    assert isinstance(make_source(CameraSettings(device=FAKE_DEVICE)), FakeSource)
    assert isinstance(make_source(CameraSettings(device="/dev/video0")), V4l2Source)
    assert isinstance(make_source(CameraSettings()), V4l2Source)
    hardware = Hardware()
    src = make_source(CameraSettings(device="/dev/video9"), device_factory=hardware)
    with pytest.raises(CameraNotFound):
        src.open()
    assert [d.path for d in hardware.devices] == ["/dev/video9"]


def test_captured_frame_empty():
    clocks = ClockSnapshot(1, 2, 3)
    assert CapturedFrame(b"", "MJPG", 1, 1, 0, 0, "monotonic", clocks).empty
    assert not CapturedFrame(b"x", "MJPG", 1, 1, 0, 0, "monotonic", clocks).empty


def test_the_module_needs_no_ros_and_imports_quickly():
    import subprocess
    import sys
    code = ("import sys, time; t = time.perf_counter(); import bear_ptp_camera.capture; "
            "print(time.perf_counter() - t); "
            "print(any(m.split('.')[0] in ('rclpy', 'PIL') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True,
                         text=True, check=True, cwd=str(__import__("pathlib").Path(
                             capture.__file__).parent.parent)).stdout.split()
    assert out[1] == "False"
    assert float(out[0]) < 2.0

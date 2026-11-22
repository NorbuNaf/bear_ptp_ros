"""A camera source: a V4L2 device set up for timing, or a synthetic one (no ROS).

The camera node only needs four things from a camera: open it (and say what
was opened), hand over the next frame with its driver timestamp and the
host's clocks read right after it was dequeued, say what the exposure time
is, and close it. V4l2Source does that for a real camera through
v4l2.V4l2Device; FakeSource (device "fake") does it for the rolling-shutter
simulator in synth.py, delivering frames in real time, so the whole
pipeline can be dry-run and tested on a machine without a camera.

Setting a UVC camera up for timing (V4l2Source.open)
-----------------------------------------------------
Every setting is written explicitly after every open and read back: a UVC
camera powers up with its own idea of each control (the ELP boots in auto
exposure with exposure_dynamic_framerate on) and its GET_DEF answers can be
garbage, so nothing the camera claims as a default is trusted.

- Format and size (S_FMT), then the frame interval (S_PARM). uvcvideo
  silently picks the nearest size and interval it has, and the ELP has
  exactly one interval per mode, so what came back is what is used (the
  period the frame fit starts from) and a difference is a warning.
- Exposure. Manual (exposure_us > 0): auto_exposure = 1 (Manual), then
  exposure_time_absolute = round(exposure_us / 100), its unit being
  100 us, clamped to the control's range and step; the value read back is
  the exposure every stamp uses. Auto (exposure_us = 0): auto_exposure = 3
  (Aperture Priority: exposure time automatic, iris fixed) when the camera's
  menu offers it, else 0 (Auto): the ELP refuses 0 with ERANGE and offers
  only 1 and 3. Under auto exposure the stamp needs the exposure of each
  frame, so exposure() reads exposure_time_absolute back from the camera
  whenever the node polls it.
- exposure_dynamic_framerate = int(dynamic_framerate): off (the default)
  keeps the frame rate fixed, which the frame-period fit relies on; on lets
  the camera stretch its frame period in the dark.
- Then the extra controls, in order.
- Controls are addressed by CID, never by name: uvcvideo renamed them
  (exposure_auto -> auto_exposure, ...) in 5.15.99/5.16, and the Pi and the
  PC run kernels on both sides of that.
- A control the camera fails to describe (QUERYCTRL answering EIO, EPIPE
  and the like: a stalled UVC request, v4l2.V4l2Device.controls) is left
  out with a warning, unless it is one of the three exposure controls
  above: without those the exposure is neither set nor known, so open()
  fails and the node tries again (uvcvideo keeps a successful answer, so
  a one-off stall clears at the next attempt).

Warnings (OpenedCamera.warnings, logged by the node and shown in its
diagnostics) when: the format, size or frame rate came back different; the
manual exposure is longer than the frame period; a control could not be
described, could not be set or did not keep its value; the driver's
timestamps turn out not to be on CLOCK_MONOTONIC (known at the first
frame, from its buffer flags); or uvcvideo's hwtimestamps parameter is on
or unreadable. That parameter
silently swaps the kernel's software stamp for one derived from the
camera's clock, only for some frames, so a delay_us calibrated with one
setting is wrong with the other.

Which clock a frame's timestamp is on (CapturedFrame.kernel_clock)
-----------------------------------------------------------------
"monotonic": the driver's stamp, on CLOCK_MONOTONIC (uvcvideo by default).
"realtime": uvcvideo loaded with clock=realtime stamps on CLOCK_REALTIME
while its buffer flags still say MONOTONIC; the module parameter is read
at open so the stamp is not taken for a monotonic one ~56 years off.
"dequeue": the driver says its stamp is on no clock this code knows; the
frame then carries the monotonic clock read when it was dequeued, which
is late by the whole delivery delay, and a warning says so.

Nothing here imports ROS. Integer microseconds throughout.
"""

import errno
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import List, Optional

from . import v4l2
from .timing import ClockSnapshot, read_clocks
from .v4l2 import V4l2Device, V4l2Error

FAKE_DEVICE = "fake"
# Formats whose frames are JPEG images (CompressedImage "jpeg" as they are).
JPEG_FORMATS = ("MJPG", "JPEG")
# A frame rate within this fraction of the one asked for is not worth a
# warning (the ELP's "120 fps" mode runs at 120.101).
FPS_TOLERANCE = 0.005
# The frame interval asked of the driver, as a fraction: fps to this denominator.
FPS_DENOMINATOR_LIMIT = 10_000
# /dev/videoN, the nodes auto-detection looks at.
VIDEO_NODE = re.compile(r"^video([0-9]+)$")
# The controls the exposure setup needs: the mode, the time (100 us units:
# the stamp's exposure_us / 2 term) and the dynamic frame rate (off keeps
# the period steady for the fit). One the camera fails to describe fails
# the open instead of being left out.
EXPOSURE_CIDS = (v4l2.CID_EXPOSURE_AUTO, v4l2.CID_EXPOSURE_ABSOLUTE,
                 v4l2.CID_EXPOSURE_AUTO_PRIORITY)

# FakeSource's defaults. The synthetic pipeline: the middle row's
# readout ends FAKE_DELAY_US before its frame's driver stamp would be taken
# (what delay_us should be set to), the frame is dequeued FAKE_LATENCY_US
# after that stamp, and an auto exposure stands at FAKE_AUTO_EXPOSURE_US.
FAKE_DELAY_US = 8000
FAKE_LATENCY_US = 3000
FAKE_AUTO_EXPOSURE_US = 5000.0
# A synthetic camera built from the settings renders this many frames at
# open and repeats them: a 1080p frame costs tens of ms to render and
# encode, a dry run should not cost a whole core.
FAKE_CYCLE = 8
FAKE_QUALITY = 85


class CameraNotFound(OSError):
    """No camera to open: the device path does not exist, or no capture
    device offers the pixel format. The message lists what was looked at."""


@dataclass
class CameraSettings:
    """What to open and how to set it up (see the module docstring).

    device             a path (/dev/video0, or better a /dev/v4l/by-path or
                       by-id name, which survives renumbering), "" = the
                       first capture device offering pixel_format, "fake" =
                       the synthetic camera
    width, height      pixels; fps frames per second (the driver picks the
                       nearest mode it has)
    pixel_format       fourcc: "MJPG" (passed through as JPEG), "YUYV", ...
    buffers            driver buffers (>= 4 so one is always free when a
                       frame starts: uvcvideo drops a frame that finds none)
    exposure_us        0 = auto exposure; > 0 = manual exposure time, us
    dynamic_framerate  exposure_dynamic_framerate (UVC auto-exposure
                       priority); False keeps the frame rate fixed
    controls           ((key_or_id, int), ...) set last, in order; a key may
                       be either kernel generation's name or a CID
    """
    device: str = ""
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    pixel_format: str = "MJPG"
    buffers: int = 4
    exposure_us: float = 0.0
    dynamic_framerate: bool = False
    controls: tuple = ()

    def __post_init__(self):
        self.device = "" if self.device is None else str(self.device).strip()
        for name in ("width", "height", "buffers"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError("%s must be a whole number, not %r" % (name, value))
            setattr(self, name, int(value))
        if self.width < 1 or self.height < 1:
            raise ValueError("image size %dx%d: both must be >= 1" % (self.width, self.height))
        if not 1 <= self.buffers <= v4l2.VIDEO_MAX_FRAME:
            raise ValueError("buffers must be 1..%d, not %d" % (v4l2.VIDEO_MAX_FRAME,
                                                                self.buffers))
        self.fps = float(self.fps)
        if not (self.fps > 0 and math.isfinite(self.fps)):
            raise ValueError("fps must be a positive number, not %r" % self.fps)
        self.exposure_us = float(self.exposure_us)
        if not (self.exposure_us >= 0 and math.isfinite(self.exposure_us)):
            raise ValueError("exposure_us must be >= 0 (0 = auto), not %r" % self.exposure_us)
        # The kernel's spelling: "MJPG", padding spaces dropped.
        self.pixel_format = v4l2.fourcc_text(v4l2.fourcc(str(self.pixel_format)))
        self.dynamic_framerate = bool(self.dynamic_framerate)
        self.controls = parse_controls(self.controls)

    @property
    def period_us(self):
        """The nominal frame period asked for, us."""
        return 1e6 / self.fps


def parse_controls(items):
    """Extra controls as ((key_or_id, value), ...): from "key=value" text
    (the node's `controls` parameter: "gain=10", "0x9a0902=50",
    "power_line_frequency=1"; the value in decimal or 0x hex) or from
    (key, value) pairs. ValueError names the item that is neither."""
    out = []
    for item in items or ():
        if isinstance(item, str):
            key, sep, text = item.partition("=")
            key, text = key.strip(), text.strip()
            if not sep or not key or not text:
                raise ValueError("control %r: expected key=value" % item)
            try:
                value = int(text, 0)
            except ValueError:
                raise ValueError("control %r: %r is not an integer" % (item, text)) from None
        else:
            try:
                key, value = item
            except (TypeError, ValueError):
                raise ValueError("control %r: expected key=value or (key, value)" % (
                    item,)) from None
            if isinstance(value, bool) or int(value) != value:
                raise ValueError("control %r: %r is not an integer" % (key, value))
            value = int(value)
            if not isinstance(key, int):
                key = str(key).strip()
            if key == "" or isinstance(key, bool):
                raise ValueError("control %r: no key" % (item,))
        if not -(1 << 31) <= value < (1 << 31):
            raise ValueError("control %r: %d does not fit 32 bits" % (key, value))
        out.append((key, value))
    return tuple(out)


@dataclass
class OpenedCamera:
    """What was opened, for the node's log and diagnostics.

    timestamp_clock and timestamp_source come from the first frame's buffer
    flags ("" until it arrives): "monotonic" / "realtime" (uvcvideo's clock
    parameter) / "copy" / "unknown", and "start of exposure" / "end of
    frame" / "?". uvcvideo claims start of exposure; it is not (timing.py).
    hwtimestamps is uvcvideo's module parameter as text, None when it cannot
    be read or the driver is not uvcvideo. exposure_mode: "manual" (set, and
    exposure_us is what the camera kept), "auto" (the camera's, polled by
    exposure()), "fixed (no control)" (the camera has no exposure control:
    unknown). applied lists each setting as read back ("auto_exposure=1"),
    warnings what did not go as asked."""
    path: str
    card: str
    driver: str
    bus_info: str
    width: int
    height: int
    pixel_format: str
    fps: float
    period_us: float
    timestamp_clock: str = ""
    timestamp_source: str = ""
    hwtimestamps: Optional[str] = None
    exposure_mode: str = "fixed (no control)"
    exposure_us: Optional[float] = None
    applied: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def jpeg(self):
        """Whether the frames are JPEG images (MJPEG)."""
        return self.pixel_format in JPEG_FORMATS


@dataclass
class CapturedFrame:
    """One frame as the camera node gets it.

    kernel_us is the driver's timestamp, integer us, on the clock
    kernel_clock names ("monotonic", "realtime", or "dequeue": then it is
    clocks.mono_us, see the module docstring). clocks are the host's three
    clocks read right after the buffer was dequeued: they carry the stamp
    from the driver's clock onto the free-running and realtime clocks.
    error is V4L2_BUF_FLAG_ERROR (a frame the driver knows is damaged);
    empty data is a buffer the driver returned without a frame. The node
    counts both and publishes neither."""
    data: bytes
    pixel_format: str
    width: int
    height: int
    sequence: int
    kernel_us: int
    kernel_clock: str
    clocks: ClockSnapshot
    flags: int = 0
    error: bool = False

    @property
    def empty(self):
        return not self.data


def frame_interval(fps):
    """fps -> (numerator, denominator) seconds per frame for S_PARM, exact
    for whole and decimal rates: 30 -> (1, 30), 120.1 -> (10, 1201)."""
    fraction = Fraction(float(fps)).limit_denominator(FPS_DENOMINATOR_LIMIT)
    if fraction <= 0:
        raise ValueError("fps must be > 0, not %r" % fps)
    return fraction.denominator, fraction.numerator


def _video_nodes(dev_dir):
    """The /dev/videoN paths under dev_dir, in number order."""
    try:
        names = [name for name in os.listdir(dev_dir) if VIDEO_NODE.match(name)]
    except OSError:
        return []
    names.sort(key=lambda name: int(VIDEO_NODE.match(name).group(1)))
    return [os.path.join(dev_dir, name) for name in names]


def _find(controls, cid):
    """The Control with id cid in a controls() dict, or None."""
    for control in controls.values():
        if control.id == cid:
            return control
    return None


class V4l2Source:
    """A V4L2 camera set up for timing (the module docstring).

    open() -> OpenedCamera (raises CameraNotFound or v4l2.V4l2Error; the
    device is closed again on any failure), read(timeout_s) ->
    CapturedFrame or None, exposure() -> (exposure_us or None, known),
    close(). read() and close() belong to one thread (the node's capture
    thread); exposure() may be called from another one at the same time
    (the node's exposure poll): a lock keeps it off a device being closed.

    device_factory(path) -> a V4l2Device-like object (tests pass fakes);
    clock_reader() -> timing.ClockSnapshot; sysfs_root for uvcvideo's
    module parameters; dev_dir where auto-detection looks for videoN."""

    def __init__(self, settings, device_factory=V4l2Device, clock_reader=read_clocks,
                 sysfs_root="/sys", dev_dir="/dev"):
        self.settings = settings
        self._device_factory = device_factory
        self._clock_reader = clock_reader
        self._sysfs_root = sysfs_root
        self._dev_dir = dev_dir
        self._lock = threading.Lock()
        self._device = None
        self._exposure_cid = None     # polled under auto exposure (None: nothing to poll)
        self._realtime_stamps = False  # uvcvideo clock=realtime
        self._first_frame = True
        self.opened = None

    # -- open ---------------------------------------------------------------------------

    def open(self):
        if self._device is not None:
            return self.opened
        device, path = self._select()
        try:
            opened = self._configure(device, path)
            granted = device.start(self.settings.buffers)
            if granted != self.settings.buffers:
                opened.warnings.append("asked for %d buffers, the driver granted %d" % (
                    self.settings.buffers, granted))
            opened.applied.append("buffers=%d" % granted)
        except BaseException:
            device.close()
            raise
        with self._lock:
            self._device = device
            self.opened = opened
            self._first_frame = True
        return opened

    def _select(self):
        """The device to use, opened: the configured path, or the first
        capture node offering the pixel format."""
        want = self.settings.pixel_format
        path = self.settings.device
        if path:
            device = self._device_factory(path)
            try:
                device.open()
            except V4l2Error as exc:
                if exc.errno == errno.ENOENT:
                    raise CameraNotFound(errno.ENOENT, str(exc)) from exc
                raise
            return device, path
        paths = _video_nodes(self._dev_dir)
        if not paths:
            raise CameraNotFound(errno.ENOENT, "no camera: no video devices in %s (unplugged, "
                                 "or in Docker /dev not mounted)" % self._dev_dir)
        looked = []
        for path in paths:
            device = self._device_factory(path)
            try:
                device.open()
                formats = [code for code, _ in device.formats()]
            except OSError as exc:
                device.close()
                looked.append(str(exc))
                continue
            if want in formats:
                return device, path
            device.close()
            looked.append("%s offers %s" % (path, ", ".join(formats) or "no formats"))
        raise CameraNotFound(errno.ENOENT, "no capture device offers %s: %s" % (
            want, "; ".join(looked)))

    def _configure(self, device, path):
        s = self.settings
        caps = device.capability()
        warnings, applied = [], []

        # Format and size: what the driver chose is what the frames are.
        offered = [code for code, _ in device.formats()]
        fmt = device.set_format(s.width, s.height, s.pixel_format)
        width, height, pixel_format = int(fmt["width"]), int(fmt["height"]), fmt["fourcc"]
        if pixel_format != s.pixel_format:
            warnings.append("asked for %s, the camera delivers %s (it offers %s)" % (
                s.pixel_format, pixel_format, ", ".join(offered) or "nothing"))
        if (width, height) != (s.width, s.height):
            warnings.append("asked for %dx%d, the camera delivers %dx%d" % (
                s.width, s.height, width, height))

        # Frame rate: the interval in force decides the nominal period.
        try:
            interval = device.set_frame_interval(*frame_interval(s.fps))
        except V4l2Error as exc:
            warnings.append("setting %g fps failed: %s" % (s.fps, exc))
            interval = device.frame_interval()
        numerator, denominator = interval
        if numerator > 0 and denominator > 0:
            fps = denominator / numerator
            if abs(fps - s.fps) > FPS_TOLERANCE * s.fps:
                warnings.append("asked for %g fps, the camera runs %dx%d %s at %.3f fps" % (
                    s.fps, width, height, pixel_format, fps))
        else:
            fps = s.fps
            warnings.append("the driver does not report its frame interval: assuming %g fps"
                            % fps)
        period_us = 1e6 / fps
        applied.append("%dx%d %s at %.3f fps" % (width, height, pixel_format, fps))

        opened = OpenedCamera(path=path, card=caps.get("card", ""), driver=caps.get("driver", ""),
                              bus_info=caps.get("bus_info", ""), width=width, height=height,
                              pixel_format=pixel_format, fps=fps, period_us=period_us,
                              applied=applied, warnings=warnings)

        controls = device.controls()
        errors = self._control_errors(device, warnings)
        failed = {cid for cid, _ in errors if cid is not None}
        self._exposure(device, controls, opened)
        priority = _find(controls, v4l2.CID_EXPOSURE_AUTO_PRIORITY)
        if priority is not None:
            self._apply(device, priority, int(s.dynamic_framerate), opened)
        elif s.dynamic_framerate:
            warnings.append("dynamic_framerate asked for, but the camera has no "
                            "exposure_dynamic_framerate control")
        for key, value in s.controls:
            control = self._lookup(controls, key)
            if control is None:
                if v4l2.control_id(key) in failed:
                    warnings.append("control %r not set: the camera failed to describe it"
                                    % (key,))
                else:
                    warnings.append("the camera has no control %r (it has: %s)%s" % (
                        key, ", ".join(sorted(controls)) or "none",
                        ", or it is one the camera failed to describe" if errors else ""))
                continue
            self._apply(device, control, value, opened)
            if control.id == v4l2.CID_EXPOSURE_ABSOLUTE and opened.exposure_mode == "manual":
                self._read_exposure(device, opened)

        # The uvcvideo module's own settings (the host's, read through /sys).
        self._realtime_stamps = False
        if opened.driver == "uvcvideo":
            hw = v4l2.uvc_parameter("hwtimestamps", self._sysfs_root)
            opened.hwtimestamps = hw
            if hw is None:
                warnings.append("cannot read uvcvideo's hwtimestamps parameter (%s/module/"
                                "uvcvideo/parameters): delay_us holds only for the setting it "
                                "was calibrated with" % self._sysfs_root)
            elif hw not in ("N", "0"):
                warnings.append("uvcvideo hwtimestamps=%s: the driver swaps in stamps from the "
                                "camera's clock for some frames, silently; leave it 0 (delay_us "
                                "holds only for the setting it was calibrated with)" % hw)
            clock = v4l2.uvc_parameter("clock", self._sysfs_root)
            if clock is not None and "REALTIME" in clock.upper():
                self._realtime_stamps = True
                warnings.append("uvcvideo clock=%s: frame stamps are on the realtime clock (a "
                                "clock step between capture and dequeue moves a frame); leave "
                                "it CLOCK_MONOTONIC" % clock)

        if (opened.exposure_mode == "manual" and opened.exposure_us is not None
                and opened.exposure_us > period_us):
            warnings.append("manual exposure %.0f us is longer than the frame period %.0f us: "
                            "the camera stretches its frames or cuts the exposure" % (
                                opened.exposure_us, period_us))
        return opened

    @staticmethod
    def _control_errors(device, warnings):
        """What the camera failed to describe in its last controls()
        (V4l2Device.control_errors: [(id or None, V4l2Error)]), each a
        warning; returned. One of EXPOSURE_CIDS among them is raised
        instead: opening without it would leave the exposure unset or
        unknown, and the node's next attempt may find the camera answering."""
        errors = list(getattr(device, "control_errors", None) or ())
        for cid, exc in errors:
            if cid in EXPOSURE_CIDS:
                text = ("the camera failed to describe %s (0x%08x), which the exposure setup "
                        "needs: %s" % (v4l2.CTRL_NAMES[cid][0][1], cid, exc.strerror or exc))
                raise (V4l2Error(exc.errno, text) if exc.errno else V4l2Error(text)) from exc
        for cid, exc in errors:
            if cid is None:
                warnings.append("listing the camera's controls stopped at an error (%s): the "
                                "standard ones were asked for by id, others after it may be "
                                "missing" % exc)
            else:
                warnings.append("a control the camera failed to describe is left out: %s"
                                % exc)
        return errors

    def _exposure(self, device, controls, opened):
        """Manual or auto exposure, as the module docstring says."""
        s = self.settings
        auto = _find(controls, v4l2.CID_EXPOSURE_AUTO)
        absolute = _find(controls, v4l2.CID_EXPOSURE_ABSOLUTE)
        self._exposure_cid = absolute.id if absolute is not None else None
        if s.exposure_us > 0:
            if auto is not None:
                if auto.menu and v4l2.EXPOSURE_MANUAL not in auto.menu:
                    opened.warnings.append("auto_exposure offers no manual mode (%s)" % (
                        ", ".join("%d %s" % item for item in sorted(auto.menu.items()))))
                else:
                    self._apply(device, auto, v4l2.EXPOSURE_MANUAL, opened, " (manual)")
            if absolute is None:
                opened.warnings.append("exposure_us %.0f asked for, but the camera has no "
                                       "exposure_time_absolute control: exposure unknown" %
                                       s.exposure_us)
                opened.exposure_mode = "fixed (no control)"
                return
            wanted = round(s.exposure_us / v4l2.EXPOSURE_ABSOLUTE_UNIT_US)
            got = self._apply(device, absolute, wanted, opened)
            opened.exposure_mode = "manual"
            if got is None:
                opened.exposure_us = None
            else:
                opened.exposure_us = float(got * v4l2.EXPOSURE_ABSOLUTE_UNIT_US)
            return
        if auto is not None:
            menu = auto.menu
            if not menu or v4l2.EXPOSURE_APERTURE_PRIORITY in menu:
                mode, note = v4l2.EXPOSURE_APERTURE_PRIORITY, " (aperture priority)"
            elif v4l2.EXPOSURE_AUTO in menu:
                mode, note = v4l2.EXPOSURE_AUTO, " (auto)"
            else:
                mode = None
                opened.warnings.append("auto_exposure offers no automatic mode (%s): exposure "
                                       "left as the camera has it" % ", ".join(
                                           "%d %s" % item for item in sorted(menu.items())))
            if mode is not None:
                self._apply(device, auto, mode, opened, note)
        elif absolute is not None:
            opened.warnings.append("the camera has no auto_exposure control: exposure left as "
                                   "it is (polled)")
        if absolute is None:
            opened.exposure_mode = "fixed (no control)"
            opened.exposure_us = None
            return
        opened.exposure_mode = "auto"
        self._read_exposure(device, opened)

    @staticmethod
    def _read_exposure(device, opened):
        try:
            value = device.get_control(v4l2.CID_EXPOSURE_ABSOLUTE)
        except V4l2Error:
            opened.exposure_us = None
        else:
            opened.exposure_us = float(value * v4l2.EXPOSURE_ABSOLUTE_UNIT_US)

    @staticmethod
    def _lookup(controls, key):
        """A Control from an id or a key of either kernel generation."""
        cid = v4l2.control_id(key)
        if cid is not None:
            return _find(controls, cid)
        return controls.get(v4l2.control_key(str(key)))

    @staticmethod
    def _apply(device, control, wanted, opened, note=""):
        """Set one control and read it back. Returns the value it holds
        (None when setting failed); every surprise is a warning."""
        warnings = opened.warnings
        try:
            value = control.clamp(wanted)
        except ValueError as exc:
            warnings.append(str(exc))
            return None
        if value != wanted:
            warnings.append("%s %d is outside the camera's range %d..%d (step %d): set to %d" % (
                control.key, wanted, control.minimum, control.maximum, control.step, value))
        try:
            device.set_control(control.id, value)
        except V4l2Error as exc:
            warnings.append("setting %s = %d failed: %s" % (control.key, value, exc))
            return None
        try:
            got = device.get_control(control.id)
        except V4l2Error as exc:
            warnings.append("%s = %d set but cannot be read back: %s" % (control.key, value, exc))
            opened.applied.append("%s=%d%s" % (control.key, value, note))
            return value
        if got != value:
            warnings.append("%s set to %d, the camera kept %d" % (control.key, value, got))
        opened.applied.append("%s=%d%s" % (control.key, got, note))
        return got

    # -- frames -------------------------------------------------------------------------

    def read(self, timeout_s=0.2):
        """The next frame, or None when none arrived within timeout_s. The
        clocks are read right after the dequeue (before anything else), so
        the offsets that move its stamp between clocks are as of then."""
        device = self._device
        if device is None:
            raise V4l2Error(errno.EBADF, "%s is not open" % (self.settings.device or "camera"))
        frame = device.dequeue(timeout_s)
        if frame is None:
            return None
        clocks = self._clock_reader()
        clock = v4l2.timestamp_clock(frame.flags)
        if clock == "monotonic":
            kernel_clock = "realtime" if self._realtime_stamps else "monotonic"
            kernel_us = int(frame.timestamp_us)
        else:
            kernel_clock = "dequeue"
            kernel_us = clocks.mono_us
        if self._first_frame:
            self._first_frame = False
            opened = self.opened
            opened.timestamp_clock = kernel_clock if kernel_clock != "dequeue" else clock
            opened.timestamp_source = v4l2.timestamp_source(frame.flags)
            if kernel_clock == "dequeue":
                opened.warnings.append(
                    "the driver's timestamps are not on CLOCK_MONOTONIC (%s): frames are stamped "
                    "when dequeued, late by their whole delivery and its jitter" % clock)
        opened = self.opened
        return CapturedFrame(data=frame.data, pixel_format=opened.pixel_format,
                             width=opened.width, height=opened.height, sequence=frame.sequence,
                             kernel_us=kernel_us, kernel_clock=kernel_clock, clocks=clocks,
                             flags=frame.flags, error=bool(frame.flags & v4l2.BUF_FLAG_ERROR))

    def exposure(self):
        """(exposure_us, known): manual, the value the camera kept; auto,
        exposure_time_absolute * 100 us as the camera reports it now; (None,
        False) when there is nothing to read or reading failed."""
        with self._lock:
            device, opened = self._device, self.opened
            if device is None or opened is None:
                return None, False
            if opened.exposure_mode == "manual":
                return opened.exposure_us, opened.exposure_us is not None
            if opened.exposure_mode != "auto" or self._exposure_cid is None:
                return None, False
            try:
                value = device.get_control(self._exposure_cid)
            except OSError:
                return None, False
        return float(value * v4l2.EXPOSURE_ABSOLUTE_UNIT_US), True

    def close(self):
        """Stop streaming and close the device; safe to call twice."""
        with self._lock:
            device, self._device = self._device, None
            if device is not None:
                device.close()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()


class FakeSource:
    """Device "fake": synth.RollingShutterCamera frames delivered in real time.

    Frame k's middle row is mid-exposure at camera.frame_time_us(k), on
    CLOCK_MONOTONIC as clock_reader() reads it. Its driver stamp is that
    plus half the exposure (the end of the middle row's exposure) plus
    delay_us (the pipeline delay the LED calibration measures: set the
    node's delay_us to it and the stamps are the truth), plus a delivery
    jitter drawn uniformly from [0, jitter_us), floored to the microsecond
    as the kernel's struct timeval does. It is dequeued latency_us after
    that stamp: read() sleeps until then. Every drop_every-th frame never
    arrives (its sequence number is used up, as a driver's is), every
    error_every-th one arrives flagged V4L2_BUF_FLAG_ERROR; frames more than
    `buffers` periods overdue are dropped as a driver with no free buffer
    drops them.

    camera: a RollingShutterCamera (default: one built from the settings,
    its first frame a period after open, readout 90% of the period).
    cycle: render this many frames and repeat them (default FAKE_CYCLE for
    the built camera, 0 = render every frame, the default for a given
    camera, whose frames tests check against its truth). clock_reader and
    sleep make it deterministic in tests: with a fake clock whose sleep
    advances it, read() never waits.

    MJPG/JPEG frames are the synthetic camera's JPEGs (Pillow); YUYV frames
    are its gray image with neutral chroma."""

    def __init__(self, settings, camera=None, delay_us=FAKE_DELAY_US, latency_us=FAKE_LATENCY_US,
                 jitter_us=0.0, drop_every=0, error_every=0, cycle=None, quality=FAKE_QUALITY,
                 seed=0, clock_reader=read_clocks, sleep=time.sleep):
        self.settings = settings
        self.camera = camera
        self.delay_us = float(delay_us)
        self.latency_us = float(latency_us)
        self.jitter_us = float(jitter_us)
        if not (self.jitter_us >= 0 and self.latency_us >= 0):
            raise ValueError("jitter_us and latency_us must be >= 0")
        self.drop_every = int(drop_every)
        self.error_every = int(error_every)
        self.cycle = cycle
        self.quality = int(quality)
        self._rng = random.Random(seed)
        self._clock_reader = clock_reader
        self._sleep = sleep
        self._open = False
        self._next = 0              # the next frame number
        self._pending = None        # (k, kernel_us) of the frame read() waits for
        self._cache = {}
        self.dropped = 0            # frames never delivered (drop_every and overdue)
        self.delivered = 0
        self.opened = None

    def open(self):
        if self._open:
            return self.opened
        s = self.settings
        if s.pixel_format not in JPEG_FORMATS + ("YUYV",):
            raise V4l2Error(errno.EINVAL, "the fake camera offers MJPG and YUYV, not %s" %
                            s.pixel_format)
        if s.pixel_format == "YUYV" and s.width % 2:
            raise V4l2Error(errno.EINVAL, "YUYV needs an even width, not %d" % s.width)
        if self.camera is None:
            from .synth import RollingShutterCamera
            period = 1e6 / s.fps
            start = self._clock_reader().mono_us
            self.camera = RollingShutterCamera(
                width=s.width, height=s.height, period_us=period, readout_us=0.9 * period,
                exposure_us=s.exposure_us or FAKE_AUTO_EXPOSURE_US,
                first_frame_us=start + int(period))
            if self.cycle is None:
                self.cycle = FAKE_CYCLE
        elif s.exposure_us > 0:
            self.camera.exposure_us = s.exposure_us
        if self.cycle is None:
            self.cycle = 0
        cam = self.camera
        self._cache = {}
        for k in range(int(self.cycle)):
            self._cache[k] = self._render(k)
        manual = s.exposure_us > 0
        self.opened = OpenedCamera(
            path=FAKE_DEVICE, card="synthetic rolling-shutter camera", driver="synth",
            bus_info="", width=cam.width, height=cam.height, pixel_format=s.pixel_format,
            fps=1e6 / cam.period_us, period_us=cam.period_us, timestamp_clock="monotonic",
            timestamp_source="synthetic", hwtimestamps=None,
            exposure_mode="manual" if manual else "auto", exposure_us=cam.exposure_us,
            applied=["%dx%d %s at %.3f fps" % (cam.width, cam.height, s.pixel_format,
                                               1e6 / cam.period_us),
                     "synthetic: delay %.0f us, latency %.0f us, jitter %.0f us, readout "
                     "%.0f us" % (self.delay_us, self.latency_us, self.jitter_us,
                                  cam.readout_us)])
        self._next = 0
        self._pending = None
        self._open = True
        return self.opened

    def _render(self, k):
        cam = self.camera
        if self.settings.pixel_format == "YUYV":
            import numpy as np
            gray = cam.render(k)
            out = np.empty((cam.height, cam.width * 2), dtype=np.uint8)
            out[:, 0::2] = gray
            out[:, 1::2] = 128
            return out.tobytes()
        return cam.jpeg(k, quality=self.quality)

    def kernel_us(self, k):
        """Frame k's driver stamp without jitter (float us, monotonic)."""
        cam = self.camera
        return cam.frame_time_us(k) + cam.exposure_us / 2.0 + self.delay_us

    def _due(self, k):
        if self._pending is None or self._pending[0] != k:
            jitter = self._rng.uniform(0.0, self.jitter_us) if self.jitter_us else 0.0
            self._pending = (k, int(math.floor(self.kernel_us(k) + jitter)))
        return self._pending[1]

    def read(self, timeout_s=0.2):
        if not self._open:
            raise V4l2Error(errno.EBADF, "the fake camera is not open")
        cam = self.camera
        now = self._clock_reader().mono_us
        overdue_us = self.settings.buffers * cam.period_us
        while True:
            k = self._next
            if self.drop_every and (k + 1) % self.drop_every == 0:
                self._next += 1
                self.dropped += 1
                continue
            kernel = self._due(k)
            if kernel + self.latency_us + overdue_us < now:
                self._next += 1     # no free buffer when it came: the driver drops it
                self.dropped += 1
                continue
            break
        wait_us = kernel + self.latency_us - now
        if wait_us > timeout_s * 1e6:
            self._sleep(timeout_s)
            return None
        if wait_us > 0:
            self._sleep(wait_us / 1e6)
        clocks = self._clock_reader()
        data = self._cache.get(k % self.cycle) if self.cycle else None
        if data is None:
            data = self._render(k)
        error = bool(self.error_every and (k + 1) % self.error_every == 0)
        self._next = k + 1
        self._pending = None
        self.delivered += 1
        flags = (v4l2.BUF_FLAG_TIMESTAMP_MONOTONIC | v4l2.BUF_FLAG_TSTAMP_SRC_SOE
                 | (v4l2.BUF_FLAG_ERROR if error else 0))
        return CapturedFrame(data=data, pixel_format=self.settings.pixel_format,
                             width=cam.width, height=cam.height, sequence=k & 0xFFFFFFFF,
                             kernel_us=kernel, kernel_clock="monotonic", clocks=clocks,
                             flags=flags, error=error)

    def exposure(self):
        if not self._open:
            return None, False
        return float(self.camera.exposure_us), True

    def close(self):
        self._open = False
        self._cache = {}

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()


def make_source(settings, **kwargs):
    """FakeSource for device "fake", V4l2Source otherwise; kwargs go to it."""
    if settings.device == FAKE_DEVICE:
        return FakeSource(settings, **kwargs)
    return V4l2Source(settings, **kwargs)

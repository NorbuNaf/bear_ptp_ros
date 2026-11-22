"""The uvc_camera node under ROS, fed by scripted sources instead of a camera.

Each ScriptedSource hands the node CapturedFrames whose driver stamps and
clock snapshots the test chose, so every published stamp is checked
against the stamp convention exactly: header.stamp == round(F - delay_us -
exposure_us / 2), F being the driver stamp moved onto the realtime clock
with the frame's own snapshot (and de-jittered by the frame-period fit when
dejitter is on). A listener node checks what comes out on the topics and
on /diagnostics. Every test runs on a private context and its own domain,
so a node running on this machine (or another test process) cannot leak
into it.

No camera is touched: the V4L2 side is tested in test_capture.py and
test_v4l2.py against fakes. Needs the workspace sourced (rclpy,
bear_ptp_msgs importable); skipped otherwise. Skipped by a mark, never by
raising at import: the launch_testing pytest plugin imports every test
file in this directory while collecting any one of them, so a module-level
importorskip here would skip the pure tests in the files next to it too.
"""

import collections
import errno
import functools
import os
import random
import threading
import time

import numpy as np
import pytest

from bear_ptp_camera import jpeg, v4l2
from bear_ptp_camera.capture import CameraNotFound, CapturedFrame, OpenedCamera
from bear_ptp_camera.synth import RollingShutterCamera
from bear_ptp_camera.timing import (DROP_PROBATION_US, ClockSnapshot, FrameClock,
                                    time_fields_to_us)
from bear_ptp_camera.v4l2 import DeviceGone

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    from bear_ptp_camera import camera_node
    from bear_ptp_camera.camera_node import UvcCamera, uint8_array
    from bear_ptp_camera.common import SimTimeRefused
    from bear_ptp_msgs.msg import FrameTiming, SensorSample
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

DEVICE = "uvc_camera: device"
TIMING = "uvc_camera: timing"
W, H = 64, 48
PERIOD = 33333                     # us: the scripted frames' period (a whole number)
MONO0 = 3_000_000_000_000          # CLOCK_MONOTONIC at the first frame (~35 days up), us
RAW_OFF = -777_777                 # CLOCK_MONOTONIC_RAW - CLOCK_MONOTONIC
T0 = 1_791_234_567_000_000         # CLOCK_REALTIME at MONO0, us
REAL_OFF = T0 - MONO0
LATENCY = 4000                     # driver stamp -> dequeue, us


def domain_id():
    return random.Random(os.getpid() + 53).randint(1, 101)


@pytest.fixture
def context():
    # A private context on its own domain (see the module docstring).
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


@pytest.fixture(autouse=True)
def no_stall(monkeypatch):
    # Scripted sources go quiet between bursts; only the stall test wants
    # the node to give up on a quiet camera.
    if not ROS_MISSING:
        monkeypatch.setattr(camera_node, "STALL_MIN_S", 600.0)


@functools.lru_cache(maxsize=None)
def jpeg_frames():
    """Two different small MJPEG frames, with their Huffman tables."""
    cam = RollingShutterCamera(width=W, height=H, noise=0.02, seed=3)
    return cam.jpeg(0, quality=80), cam.jpeg(1, quality=80)


def opened_camera(**fields):
    values = dict(path="/dev/video0", card="test camera", driver="uvcvideo",
                  bus_info="usb-test-1.3", width=W, height=H, pixel_format="MJPG", fps=30.0,
                  period_us=1e6 / 30, timestamp_clock="monotonic",
                  timestamp_source="start of exposure", hwtimestamps="0",
                  exposure_mode="manual", exposure_us=1000.0, applied=["test"], warnings=[])
    values.update(fields)
    return OpenedCamera(**values)


def captured(seq, kernel_us, data=None, raw_off=RAW_OFF, real_off=REAL_OFF, latency=LATENCY,
             error=False, kernel_clock="monotonic", fmt="MJPG", width=W, height=H):
    """A frame stamped kernel_us by the driver (CLOCK_MONOTONIC) and dequeued
    `latency` later, when the clocks were read with these offsets."""
    if data is None:
        data = jpeg_frames()[seq % 2]
    mono = kernel_us + latency
    clocks = ClockSnapshot(mono_us=mono, raw_us=mono + raw_off, real_us=mono + real_off)
    flags = v4l2.BUF_FLAG_TIMESTAMP_MONOTONIC | (v4l2.BUF_FLAG_ERROR if error else 0)
    return CapturedFrame(data=data, pixel_format=fmt, width=width, height=height, sequence=seq,
                         kernel_us=kernel_us, kernel_clock=kernel_clock, clocks=clocks,
                         flags=flags, error=error)


class ScriptedSource:
    """A capture source handing out `items` in order (a CapturedFrame, or an
    exception to raise), once `go` is set; None (after a short sleep) when
    there is nothing to hand out. exposure() answers exposure_value, which
    a test may change at any time; so may it append items."""

    def __init__(self, items=(), opened=None, exposure=(1000.0, True), pace_s=0.002,
                 hook=None):
        self.items = collections.deque(items)
        self.opened = opened if opened is not None else opened_camera()
        self.exposure_value = exposure
        self.pace_s = pace_s
        self.hook = hook            # hook(n, frame) before the n-th frame is handed out
        self.go = None
        self.delivered = 0
        self.opens = 0
        self.closed = 0
        self.exposure_calls = 0

    def open(self):
        self.opens += 1
        return self.opened

    def read(self, timeout_s):
        if not self.items or (self.go is not None and not self.go.is_set()):
            time.sleep(min(timeout_s, 0.005))
            return None
        if self.pace_s:
            time.sleep(self.pace_s)
        item = self.items.popleft()
        if isinstance(item, BaseException):
            raise item
        if self.hook is not None:
            self.hook(self.delivered, item)
        self.delivered += 1
        return item

    def exposure(self):
        self.exposure_calls += 1
        return self.exposure_value

    def close(self):
        self.closed += 1


class Factory:
    """source_factory: hands out the scripted sources (or raises the
    scripted exceptions) in order, then idle sources. Frames flow once
    `go` is set; the factory itself answers once `gate` is set."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.made = []
        self.calls = 0
        self.settings = []
        self.go = threading.Event()
        self.gate = threading.Event()
        self.gate.set()

    def __call__(self, settings):
        self.gate.wait(10.0)
        self.calls += 1
        self.settings.append(settings)
        item = self.scripts.pop(0) if self.scripts else ScriptedSource()
        if isinstance(item, BaseException):
            raise item
        item.go = self.go
        self.made.append(item)
        return item


def make_node(context, factory, **params):
    params.setdefault("image_qos_depth", 100)
    params.setdefault("retry_s", 0.05)
    overrides = [Parameter(name, value=value) for name, value in params.items()]
    return UvcCamera(source_factory=factory, context=context, parameter_overrides=overrides)


class Harness:
    def __init__(self, context, node):
        self.node = node
        # The test publishes diagnostics itself, so the 1 Hz timer must not
        # roll a window between the frames and the assertions.
        node.diag_timer.cancel()
        self.listener = rclpy.create_node("camera_listener", context=context)
        self.images, self.raw, self.infos, self.timings, self.diagnostics = [], [], [], [], []
        self.pubs = [node.info_pub, node.timing_pub, node.diag_pub]
        if node.compressed_pub is not None:
            self.listener.create_subscription(CompressedImage, node.compressed_topic,
                                              self.images.append, node.image_qos)
            self.pubs.append(node.compressed_pub)
        if node.raw_pub is not None:
            self.listener.create_subscription(Image, node.image_topic, self.raw.append,
                                              node.image_qos)
            self.pubs.append(node.raw_pub)
        self.listener.create_subscription(CameraInfo, node.camera_info_topic, self.infos.append,
                                          node.image_qos)
        self.listener.create_subscription(FrameTiming, node.timing_topic, self.timings.append,
                                          node.timing_qos)
        self.listener.create_subscription(DiagnosticArray, "/diagnostics",
                                          self.diagnostics.append, 100)
        self.executor = SingleThreadedExecutor(context=context)
        self.executor.add_node(node)
        self.executor.add_node(self.listener)

    def spin_until(self, predicate, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)
        return predicate()

    def start(self, factory):
        """Once every topic has its subscriber, let the frames flow."""
        assert self.spin_until(lambda: all(p.get_subscription_count() >= 1 for p in self.pubs))
        factory.go.set()

    def wait_timings(self, count, timeout=10.0, images=True):
        assert self.spin_until(lambda: len(self.timings) >= count, timeout), (
            "%d of %d FrameTimings" % (len(self.timings), count))
        # Whatever else goes out with the last frame.
        assert self.spin_until(lambda: len(self.infos) >= count and (
            not images or self.node.compressed_pub is None or len(self.images) >= count), 5.0)

    def statuses(self, name):
        """Every published status of that name, in order."""
        return [s for array in self.diagnostics for s in array.status if s.name == name]

    def close(self):
        self.node.close()
        self.node.destroy_node()
        self.listener.destroy_node()


def stamp_us(stamp):
    return time_fields_to_us(stamp.sec, stamp.nanosec)


def by_name(array, name):
    found = [s for s in array.status if s.name == name]
    assert found, "no diagnostic %r in %s" % (name, [s.name for s in array.status])
    return found[0]


def values(status):
    return {kv.key: kv.value for kv in status.values}


def level(status):
    """A status's level as an int (Humble's levels are one-byte bytes)."""
    return status.level[0] if isinstance(status.level, bytes) else status.level


OK_, WARN_, ERROR_ = 0, 1, 2


def sawtooth(k, rng=None):
    """uvcvideo's URB sawtooth at 30 fps: one frame in three on the line,
    the others 1.33 and 2.67 ms late, plus a little noise."""
    late = (0, 1333, 2666)[k % 3]
    if late and rng is not None:
        late += rng.randint(0, 200)
    return late


def run_frames(context, frames, timeout=10.0, images=True, **params):
    """A node fed `frames`; returns (harness, factory, source) once every
    frame's FrameTiming arrived. The caller closes the harness."""
    source = frames if isinstance(frames, ScriptedSource) else ScriptedSource(frames)
    count = sum(1 for item in source.items if isinstance(item, CapturedFrame))
    factory = Factory(source)
    node = make_node(context, factory, **params)
    h = Harness(context, node)
    try:
        h.start(factory)
        h.wait_timings(count, timeout, images)
    except BaseException:
        h.close()
        raise
    return h, factory, source


# -- the stamp ---------------------------------------------------------------------------

@pytest.mark.parametrize("delay_us", [2500.25, -16000.4])
def test_stamps_without_dejitter_are_exactly_the_convention(context, delay_us):
    rng = random.Random(1)
    frames, expected = [], []
    for k in range(20):
        kernel = MONO0 + round(k * 1e6 / 30) + rng.randint(0, 3000)
        raw_off = RAW_OFF + 3 * k                          # chrony slewing monotonic
        real_off = REAL_OFF + (250_000 if k >= 10 else 0)  # and a realtime step
        frames.append(captured(100 + k, kernel, raw_off=raw_off, real_off=real_off))
        kernel_real = kernel + real_off
        expected.append((kernel_real, round(kernel_real - delay_us - 333.0 / 2),
                         kernel + LATENCY + real_off))
    source = ScriptedSource(frames, opened=opened_camera(exposure_us=333.0),
                            exposure=(333.0, True))
    h, factory, _ = run_frames(context, source, dejitter=False, delay_us=delay_us,
                               readout_us=29000.0, frame_id="elp", exposure_us=333.0)
    try:
        node = h.node
        assert node.exposure_timer is None        # manual exposure: nothing to poll
        assert factory.settings[0].exposure_us == 333.0
        assert len(h.images) == len(h.infos) == len(h.timings) == 20
        for k, (image, info, timing) in enumerate(zip(h.images, h.infos, h.timings)):
            kernel_real, stamp, received = expected[k]
            assert stamp_us(image.header.stamp) == stamp
            assert image.header.frame_id == "elp" and image.format == "jpeg"
            assert bytes(image.data) == jpeg_frames()[(100 + k) % 2]
            # CameraInfo and FrameTiming carry the image's exact header.
            assert info.header == image.header and timing.header == image.header
            assert (info.width, info.height) == (W, H)
            assert info.distortion_model == "plumb_bob" and list(info.k) == [0.0] * 9
            assert timing.sequence == 100 + k
            assert timing.index == k and timing.skipped == 0
            assert (timing.width, timing.height) == (W, H)
            assert stamp_us(timing.kernel_stamp) == kernel_real
            assert stamp_us(timing.fitted_stamp) == kernel_real     # no dejitter
            assert timing.fit_ready is False and timing.fit_residual_us == 0.0
            assert timing.period_us == pytest.approx(1e6 / 30)
            assert timing.delay_us == delay_us and timing.readout_us == 29000.0
            assert timing.exposure_us == 333.0 and timing.exposure_known is True
            assert stamp_us(timing.received) == received
            assert timing.clock == SensorSample.CLOCK_HOST == 5
        assert node.published == node.frames == 20
        assert node.corrupt == node._queue.dropped == node.unstampable == 0
    finally:
        h.close()


def test_stamps_with_dejitter_follow_the_lower_envelope(context):
    rng = random.Random(7)
    delay_us, exposure = 8000.3, 1000.0
    n, step_at = 75, 60
    frames = []
    for k in range(n):
        real_off = REAL_OFF + (1_000_000 if k >= step_at else 0)
        frames.append(captured(k, MONO0 + k * PERIOD + sawtooth(k, rng), real_off=real_off))
    h, _, _ = run_frames(context, frames, delay_us=delay_us, exposure_us=exposure)
    try:
        # The fit the node should be running, fed the same free-running times.
        clock = FrameClock(1e6 / 30, window_s=120.0, min_frames=30, min_span_s=1.0,
                           early_reset_us=1000)
        ready_seen = 0
        for k, (frame, timing) in enumerate(zip(frames, h.timings)):
            c = frame.clocks
            k_raw = frame.kernel_us - c.mono_us + c.raw_us
            fit = clock.add(k_raw, frame.sequence)
            fitted_real = fit.fitted_us - c.raw_us + c.real_us
            assert stamp_us(timing.kernel_stamp) == frame.kernel_us - c.mono_us + c.real_us
            assert stamp_us(timing.fitted_stamp) == fitted_real
            assert timing.fit_ready == fit.ready and timing.index == fit.index
            assert timing.fit_settled == fit.settled and timing.provisional == fit.provisional
            assert timing.period_us == pytest.approx(fit.period_us)
            assert timing.fit_residual_us == stamp_us(timing.kernel_stamp) - fitted_real
            assert stamp_us(timing.header.stamp) == round(fitted_real - delay_us - exposure / 2)
            if fit.ready:
                ready_seen += 1
                # The envelope is the true line: every third frame is on it.
                true_raw = MONO0 + k * PERIOD + RAW_OFF
                assert abs(fit.fitted_us - true_raw) <= 1
                assert timing.fit_residual_us >= 0
        assert ready_seen >= n - 35
        # The realtime step moves the very next stamp, and nothing else.
        before, after = (stamp_us(h.timings[i].header.stamp) for i in (step_at - 1, step_at))
        assert after - before == PERIOD + 1_000_000
        assert h.timings[step_at].fit_ready and h.timings[step_at].index == step_at
        stats = h.node.clock.stats()
        assert stats["ready"] and stats["resets"] == 0
        assert stats["period_us"] == pytest.approx(PERIOD, abs=0.01)
    finally:
        h.close()


def test_driver_clocks_other_than_monotonic(context):
    # uvcvideo with clock=realtime: the stamp is already on the realtime
    # clock (and the snapshot taken at dequeue carries it over unchanged).
    realtime = captured(0, MONO0 + 5_000)
    realtime.kernel_us, realtime.kernel_clock = T0 + 5_000, "realtime"
    # A driver stamp on no known clock: the dequeue instant stands in.
    dequeue = captured(1, MONO0 + 40_000)
    dequeue.kernel_us, dequeue.kernel_clock = dequeue.clocks.mono_us, "dequeue"
    # A stamp a Time cannot hold (a realtime clock before 1970) is counted, not published.
    unstampable = captured(2, MONO0 + 80_000, real_off=-MONO0 - 1_000_000)
    late = captured(3, MONO0 + 120_000)
    frames = [realtime, dequeue, unstampable, late]
    source = ScriptedSource(frames)
    factory = Factory(source)
    node = make_node(context, factory, dejitter=False, delay_us=100.0, exposure_us=1000.0)
    h = Harness(context, node)
    try:
        h.start(factory)
        h.wait_timings(3)
        first, second, third = h.timings
        assert stamp_us(first.kernel_stamp) == T0 + 5_000
        assert stamp_us(first.header.stamp) == T0 + 5_000 - 600
        assert stamp_us(second.kernel_stamp) == stamp_us(second.received)
        assert stamp_us(second.kernel_stamp) == MONO0 + 40_000 + LATENCY + REAL_OFF
        assert third.sequence == 3
        assert node.unstampable == 1 and node.published == 3 and node.publish_errors == 0
    finally:
        h.close()


def test_the_fake_device_end_to_end(context):
    """device "fake" through the default factory: the synthetic camera's
    frames in real time, stamped back onto their truth. Its driver stamp is
    the middle row's mid-exposure + exposure / 2 + FAKE_DELAY_US, so with
    delay_us set to that the stamps are the synthetic truth."""
    from bear_ptp_camera.capture import FAKE_DELAY_US, FAKE_LATENCY_US
    node = UvcCamera(context=context, parameter_overrides=[
        Parameter("device", value="fake"), Parameter("width", value=W),
        Parameter("height", value=H), Parameter("fps", value=60.0),
        Parameter("exposure_us", value=2000.0), Parameter("delay_us", value=FAKE_DELAY_US),
        Parameter("dejitter", value=False), Parameter("image_qos_depth", value=100)])
    h = Harness(context, node)
    try:
        assert h.spin_until(lambda: len(h.timings) >= 30)
        source = node.source
        cam = source.camera
        assert node.opened.path == "fake" and node.opened.exposure_mode == "manual"
        for t in h.timings:
            kernel, stamp = stamp_us(t.kernel_stamp), stamp_us(t.header.stamp)
            # The truth on the realtime clock: the driver stamp's own offset.
            truth = cam.frame_time_us(t.sequence) + (kernel - source.kernel_us(t.sequence))
            assert abs(stamp - truth) <= 1.0
            assert kernel - stamp == FAKE_DELAY_US + 1000
            assert t.exposure_us == 2000.0 and t.exposure_known
            assert stamp_us(t.received) - kernel >= FAKE_LATENCY_US - 100
        # Frame to frame, a period apart; each frame's realtime offset is read
        # afresh (macOS's realtime clock has microsecond resolution), so to a
        # few microseconds.
        steps = np.diff([stamp_us(t.header.stamp) for t in h.timings])
        sequences = np.diff([t.sequence for t in h.timings])
        assert np.all(np.abs(steps - sequences * cam.period_us) <= 3)
        h.spin_until(lambda: len(h.images) >= 1)
        assert jpeg.decode_gray(bytes(h.images[0].data)).shape == (H, W)
    finally:
        h.close()


# -- the image bytes ----------------------------------------------------------------------

@pytest.mark.parametrize("insert_dht", [True, False])
def test_huffman_tables_are_inserted_when_the_camera_leaves_them_out(context, insert_dht):
    with_tables = jpeg_frames()[0]
    bare = jpeg.strip_dht(with_tables)
    assert not jpeg.has_dht(bare)
    frames = [captured(0, MONO0, data=bare), captured(1, MONO0 + PERIOD, data=with_tables)]
    h, _, _ = run_frames(context, frames, insert_dht=insert_dht)
    try:
        first, second = (bytes(m.data) for m in h.images)
        if insert_dht:
            assert first == jpeg.ensure_dht(bare) and jpeg.has_dht(first)
            assert np.array_equal(jpeg.decode_rgb(first), jpeg.decode_rgb(with_tables))
            assert h.node.dht_inserted == 1
        else:
            assert first == bare and h.node.dht_inserted == 0
        assert second == with_tables          # untouched when it has them
    finally:
        h.close()


def test_uint8_array_is_the_bytes_without_a_per_byte_check():
    data = bytes(range(256)) * 4
    out = uint8_array(data)
    assert out.typecode == "B" and out.tobytes() == data
    assert uint8_array(np.arange(6, dtype=np.uint8).reshape(2, 3)).tolist() == list(range(6))


def test_bad_frames_are_counted_and_not_published(context):
    good = jpeg_frames()[0]
    frames = [
        captured(0, MONO0),
        captured(1, MONO0 + 1 * PERIOD, error=True),        # the driver flagged it
        captured(2, MONO0 + 2 * PERIOD, data=b""),          # an empty buffer
        captured(3, MONO0 + 3 * PERIOD, data=b"\x00" + good[1:]),   # no SOI: not a JPEG
        captured(4, MONO0 + 4 * PERIOD),
        captured(6, MONO0 + 6 * PERIOD),                    # 5 never came: a sequence gap
        captured(7, MONO0 + 7 * PERIOD),
    ]
    source = ScriptedSource(frames)
    factory = Factory(source)
    node = make_node(context, factory)
    h = Harness(context, node)
    try:
        h.start(factory)
        h.wait_timings(4)
        assert h.spin_until(lambda: node.frames == 7)
        assert [t.sequence for t in h.timings] == [0, 4, 6, 7]
        # Placed on the fit's grid by sequence: the frames not fed (bad) or
        # never come are gaps.
        assert [t.index for t in h.timings] == [0, 4, 6, 7]
        assert node.corrupt == 3 and node.driver_dropped == 1 and node.published == 4
        array = node.publish_diagnostics()
        v = values(by_name(array, DEVICE))
        assert (v["frames"], v["published"], v["corrupt"], v["driver_dropped"]) == (
            "7", "4", "3", "1")
        timing = by_name(array, TIMING)
        assert level(timing) == WARN_
        assert "(1 dropped by the driver)" in timing.message
    finally:
        h.close()


# -- the publisher queue ------------------------------------------------------------------

def test_a_slow_publisher_loses_the_oldest_frames(context):
    entered, release = threading.Event(), threading.Event()

    def hold_after_first(n, frame):
        if n >= 1:
            assert entered.wait(5.0)   # frame 0 is being published (and held)

    frames = [captured(k, MONO0 + k * PERIOD) for k in range(10)]
    source = ScriptedSource(frames, pace_s=0.0, hook=hold_after_first)
    factory = Factory(source)
    node = make_node(context, factory)
    publish = node._publish

    def slow_publish(item):
        if item.frame.sequence == 0:
            entered.set()
            release.wait(5.0)
        publish(item)

    node._publish = slow_publish
    h = Harness(context, node)
    try:
        h.start(factory)
        assert h.spin_until(lambda: node.frames == 10)
        # Frame 0 held by the publisher; of 1..9, the queue kept the last four.
        assert node._queue.dropped == 5 and len(node._queue) == 4
        assert values(by_name(node.publish_diagnostics(), DEVICE))["publish_dropped"] == "5"
        release.set()
        h.wait_timings(5)
        assert [t.sequence for t in h.timings] == [0, 6, 7, 8, 9]
        assert node.published == 5
    finally:
        release.set()
        h.close()


# -- failures -----------------------------------------------------------------------------

class RecordingLogger:
    def __init__(self):
        self.lines = []
        self.lock = threading.Lock()

    def _log(self, kind, text):
        with self.lock:
            self.lines.append((kind, text))

    def __getattr__(self, kind):
        return functools.partial(self._log, kind)

    def of(self, kind):
        with self.lock:
            return [text for k, text in self.lines if k == kind]


def test_failures_reopen_the_camera_and_each_new_failure_is_logged_once(context):
    first = ScriptedSource([captured(k, MONO0 + k * PERIOD) for k in range(3)]
                           + [DeviceGone(errno.ENODEV, "VIDIOC_DQBUF on /dev/video0: gone")])
    unplugged = CameraNotFound(errno.ENOENT, "open /dev/video0: no such device")
    later = MONO0 + 10_000_000
    second = ScriptedSource([captured(k, later + k * PERIOD) for k in range(3)])
    factory = Factory(first, unplugged, unplugged, unplugged, second)
    factory.gate.clear()
    node = make_node(context, factory, retry_s=0.02)
    log = RecordingLogger()
    node.get_logger = lambda: log
    h = Harness(context, node)
    try:
        factory.gate.set()
        h.start(factory)
        h.wait_timings(6)
        assert factory.calls == 5
        assert node.opens == 2 and node.link_errors == 4 and node.link_error is None
        assert first.closed == 1 and second.closed == 0
        assert [t.sequence for t in h.timings] == [0, 1, 2, 0, 1, 2]
        # A fresh fit for the new stream.
        assert [t.index for t in h.timings] == [0, 1, 2, 0, 1, 2]
        errors = log.of("error")
        assert len(errors) == 2, errors       # DeviceGone once, CameraNotFound once (not 3x)
        assert "DeviceGone" in errors[0] and "CameraNotFound" in errors[1]
        assert len(log.of("debug")) == 2      # the repeats
        assert any("again" in line for line in log.of("info"))
        # Every failure published an ERROR at once.
        assert h.spin_until(lambda: len(h.statuses(DEVICE)) >= 4)
        down = [s for s in h.statuses(DEVICE) if level(s) == ERROR_]
        assert len(down) >= 4
        assert down[0].message.startswith("camera down: DeviceGone")
        assert "camera down: CameraNotFound: [Errno 2] open /dev/video0" in down[-1].message
        assert values(down[-1])["link"].startswith("down: CameraNotFound")
        up = by_name(node.publish_diagnostics(), DEVICE)
        assert level(up) == OK_ and values(up)["opens"] == "2"
        assert values(up)["link_errors"] == "4"
    finally:
        h.close()


def test_a_camera_that_goes_quiet_is_opened_again(context, monkeypatch):
    monkeypatch.setattr(camera_node, "STALL_MIN_S", 0.3)
    monkeypatch.setattr(camera_node, "STALL_PERIODS", 1)
    first = ScriptedSource([captured(k, MONO0 + k * PERIOD) for k in range(2)])
    second = ScriptedSource([captured(k, MONO0 + 9_000_000 + k * PERIOD) for k in range(2)])
    factory = Factory(first, second)
    factory.gate.clear()      # nothing opens (and goes quiet) before the listener is there
    node = make_node(context, factory)
    h = Harness(context, node)
    try:
        h.start(factory)
        factory.gate.set()
        h.wait_timings(4)
        assert first.closed == 1 and node.opens >= 2
        assert node.link_errors >= 1
        stalls = [s for s in h.statuses(DEVICE) if level(s) == ERROR_]
        assert stalls and "CameraStalled: no frame for" in stalls[0].message
    finally:
        h.close()


def test_diagnostics_while_opening_and_while_down(context):
    factory = Factory(CameraNotFound(errno.ENOENT, "no capture device offers MJPG"))
    factory.gate.clear()
    node = make_node(context, factory, retry_s=30.0)
    h = Harness(context, node)
    try:
        opening = by_name(node.publish_diagnostics(), DEVICE)
        assert level(opening) == WARN_ and opening.message == "opening the camera"
        factory.gate.set()
        assert h.spin_until(lambda: node.link_error is not None)
        down = by_name(node.publish_diagnostics(), DEVICE)
        assert level(down) == ERROR_
        assert down.message == ("camera down: CameraNotFound: [Errno 2] no capture device "
                                "offers MJPG")
        # Filtered by name on the topic, as an aggregator sees it.
        assert h.spin_until(lambda: any(s.message == down.message
                                        for s in h.statuses(DEVICE)))
        assert all(s.name in (DEVICE, TIMING) for a in h.diagnostics for s in a.status)
    finally:
        h.close()


# -- diagnostics ---------------------------------------------------------------------------

def test_diagnostics_levels(context):
    frames = [captured(k, MONO0 + k * PERIOD + sawtooth(k)) for k in range(45)]
    h, _, _ = run_frames(context, frames, delay_us=0.0, readout_us=30000.0)
    try:
        node = h.node
        array = node.publish_diagnostics()
        device, timing = by_name(array, DEVICE), by_name(array, TIMING)
        dv, tv = values(device), values(timing)
        assert level(device) == OK_, device.message
        assert dv["link"] == "up" and dv["frames"] == "45" and dv["published"] == "45"
        assert dv["path"] == "/dev/video0" and dv["size"] == "64x48" and dv["format"] == "MJPG"
        assert dv["timestamp_clock"] == "monotonic" and dv["uvcvideo_hwtimestamps"] == "0"
        assert dv["exposure_mode"] == "manual" and dv["exposure_known"] == "true"
        assert float(dv["capture_cpu_us_per_frame"]) > 0
        assert float(dv["publish_cpu_us_per_frame"]) > 0
        assert device.hardware_id == "usb-test-1.3"
        # delay_us 0: published stamps are late by the whole delay.
        assert level(timing) == WARN_ and "not calibrated" in timing.message
        assert "fitting" not in timing.message      # the fit is ready
        assert tv["fit_ready"] == "true" and tv["skipped_last_s"] == "0"
        assert float(tv["period_us"]) == pytest.approx(PERIOD, abs=0.01)
        assert tv["readout_us"] == "30000"
        latency = int(tv["latency_floor_us"])
        # received - stamp = latency + delay (0) + half the exposure, above the envelope.
        assert latency == LATENCY + 500
        assert int(tv["latency_median_us"]) >= latency
        # Nothing new since: no frames in this window.
        quiet = by_name(node.publish_diagnostics(), DEVICE)
        assert level(quiet) == WARN_ and "no frames in the last" in quiet.message
    finally:
        h.close()


def test_timing_ok_once_calibrated_and_warnings_while_fitting_or_skipping(context):
    # A period off every URB lock (timing.urb_phases is None): nothing for
    # the fit to settle on but a slope across the window (PERIOD, 10 ppm
    # off the lock, warns: below). A 2 s window, so it settles within a
    # test: 0.99 * 2 s of slope, held SETTLE_CONFIRM_S (10 s) more.
    far = 33100
    frames = [captured(k, MONO0 + k * far) for k in range(12)]
    source = ScriptedSource(frames)
    factory = Factory(source)
    node = make_node(context, factory, delay_us=-12000.0, fit_window_s=2.0)
    h = Harness(context, node)
    try:
        h.start(factory)
        h.wait_timings(12)
        fitting = by_name(node.publish_diagnostics(), TIMING)
        assert level(fitting) == WARN_ and "fitting the frame period" in fitting.message
        assert "not calibrated" not in fitting.message
        source.items.extend(captured(k, MONO0 + k * far) for k in range(12, 50))
        h.wait_timings(50)
        settling = by_name(node.publish_diagnostics(), TIMING)
        assert level(settling) == WARN_, settling.message
        assert settling.message == (
            "settling: the frame period samples no USB URB lock, so the fit counts as settled "
            "once its slope has spanned the 2 s fit window and held 10 s more (10 s to go)")
        assert values(settling)["fit_ready"] == "true"
        assert values(settling)["fit_settled"] == "false"
        assert values(settling)["urb_phases"] == "-" and values(settling)["urb_wander_us"] == "-"
        assert h.timings[-1].fit_ready and not h.timings[-1].fit_settled
        # 0.99 * 2 s + 10 s of frames: settled from the frame that completes them.
        n = 400
        source.items.extend(captured(k, MONO0 + k * far) for k in range(50, n))
        h.wait_timings(n)
        first = next(k for k, t in enumerate(h.timings) if t.fit_settled)
        assert (first - next(k for k, t in enumerate(h.timings) if k * far >= 0.99 * 2e6)) * far \
            == pytest.approx(10e6, abs=far)
        assert all(t.fit_settled for t in h.timings[first:])
        ok = by_name(node.publish_diagnostics(), TIMING)
        assert level(ok) == OK_, ok.message
        assert ok.message.startswith("period 33100.000 us")
        assert values(ok)["fit_settled"] == "true"
        # Frames n..n+2 missing, then more: skipped in this window.
        source.items.extend(captured(k, MONO0 + k * far) for k in range(n + 3, n + 20))
        h.wait_timings(n + 17)
        skipping = by_name(node.publish_diagnostics(), TIMING)
        assert level(skipping) == WARN_ and "3 frames skipped in the last second" in (
            skipping.message)
        assert values(skipping)["skipped"] == "3"
        assert values(skipping)["late_frames"] == "0"
        assert h.timings[-1].skipped == 3
    finally:
        h.close()


def test_the_settling_warning_and_fit_settled_agree(context):
    # One state behind both: FrameTiming.fit_settled is false on exactly
    # the frames during which "uvc_camera: timing" says "settling". The
    # diagnostics are taken after every frame here.
    far = 33100
    frames = [captured(k, MONO0 + k * far) for k in range(420)]
    arrays = []
    source = ScriptedSource(frames, hook=None)
    factory = Factory(source)
    node = make_node(context, factory, delay_us=-12000.0, fit_window_s=2.0)
    source.hook = lambda n, frame: arrays.append(node.publish_diagnostics())
    h = Harness(context, node)
    try:
        h.start(factory)
        h.wait_timings(len(frames))
        arrays.append(node.publish_diagnostics())
        # arrays[n + 1] was taken after frame n went through the fit.
        flags = [t.fit_settled for t in h.timings]
        warned = [by_name(a, TIMING) for a in arrays[1:]]
        assert len(warned) == len(flags)
        for flag, status, timing in zip(flags, warned, h.timings):
            settling = "settling" in status.message
            assert values(status)["fit_settled"] == ("true" if flag else "false")
            assert settling == (timing.fit_ready and not flag), status.message
        assert flags[-1] and not flags[100]
    finally:
        h.close()


@pytest.mark.parametrize("window_s, text", [
    # 10 ppm off: the URB phase cycles every 133 s, longer than the window.
    (120.0, "frame rate 10.0 ppm from its USB URB lock (3 phases): its URB phase cycles every "
            "133 s, longer than the 120 s fit window, so the stamps wander by up to 2667 us "
            "while the fit settles; fit_window_s 150 would hold it, 277 s after a start"),
    # A window that holds the cycle: settling until the slope spans two.
    (200.0, "settling: the fit holds the stamps on the true line once it has spanned 267 s "
            "(frame rate 10.0 ppm from its USB URB lock (3 phases): its URB phase cycles "
            "every 133 s), and counts as settled 10 s after that"),
])
def test_timing_warns_near_the_urb_lock(context, window_s, text):
    # PERIOD (33333 us) is 10 ppm off 30 fps's URB lock (25 URBs per 3
    # frames, 33333.33 us): the least-delayed URB phase cycles every 133 s.
    frames = [captured(k, MONO0 + k * PERIOD) for k in range(45)]
    h, _, _ = run_frames(context, frames, delay_us=-12000.0, fit_window_s=window_s)
    try:
        timing = by_name(h.node.publish_diagnostics(), TIMING)
        assert level(timing) == WARN_
        assert text in timing.message, timing.message
        v = values(timing)
        assert (v["urb_phases"], v["urb_lock_ppm"], v["urb_cycle_s"]) == ("3", "10.00", "133")
        assert v["urb_wander_us"] == "2667"           # twice 4000/3 while it settles
        assert float(v["fit_slope_span_s"]) == pytest.approx(44 * PERIOD / 1e6, abs=0.1)
    finally:
        h.close()


def test_late_frames_keep_their_index_and_go_out_on_the_line(context):
    # Frames 40 and 50 come 0.81 and 0.96 of a period late. By the driver's
    # sequence each keeps its index and goes out on its own grid point (by
    # time alone frame 50 went out on 51's, with 51's index). Both are
    # provisional: whether the camera dropped a frame unseen before them is
    # open until the frame after them comes on time.
    kernels = [MONO0 + k * PERIOD for k in range(60)]
    kernels[40] += 27000
    kernels[50] += 32000
    frames = [captured(k, kernels[k]) for k in range(60)]
    h, _, _ = run_frames(context, frames, delay_us=-12000.0)
    try:
        assert [t.index for t in h.timings] == list(range(60))
        for k, late in ((40, 27000), (50, 32000)):
            t = h.timings[k]
            assert t.fit_ready and t.provisional
            assert stamp_us(t.kernel_stamp) - stamp_us(t.fitted_stamp) == late
            assert t.fit_residual_us == float(late)
        assert [k for k, t in enumerate(h.timings) if t.provisional] == [40, 50]
        stamps = [stamp_us(t.header.stamp) for t in h.timings]
        assert all(b - a == PERIOD for a, b in zip(stamps[35:], stamps[36:]))
        assert h.node.clock.late_frames == 0 and h.node.clock.skipped == 0
        timing = by_name(h.node.publish_diagnostics(), TIMING)
        v = values(timing)
        assert (v["late_frames"], v["provisional_frames"], v["provisional_last_s"]) == (
            "0", "2", "2")
        assert v["index_source"] == "sequence"
        assert "grid point found wrong" not in timing.message
    finally:
        h.close()


def test_a_frame_the_camera_dropped_unseen(context):
    # Frame 40 never comes and the driver's count does not see it (the
    # camera sent no FID toggle): from 41 on every frame is a period late
    # for the grid point its sequence gives. The first seven go out
    # provisional, an index low; the eighth confirms the drop, and from it
    # on the indices are right again and the drop counts as skipped. The
    # frames from it on stay provisional for a second (DROP_PROBATION_US):
    # latency of a whole period would look the same until it ended, and
    # they would all be a period off. (Before, they were not provisional.)
    frames = [captured(k if k < 40 else k - 1, MONO0 + k * PERIOD)
              for k in range(100) if k != 40]
    h, _, _ = run_frames(context, frames, delay_us=-12000.0)
    try:
        truth = [k for k in range(100) if k != 40]
        indices = [t.index for t in h.timings]
        provisional = [t.provisional for t in h.timings]
        assert indices[:40] == truth[:40] and not any(provisional[:40])
        assert indices[40:47] == [k - 1 for k in truth[40:47]] and all(provisional[40:47])
        assert indices[47:] == truth[47:]
        # Truth 48 confirms the drop; frames to 1 s after it are provisional.
        probation = [(k - 48) * PERIOD <= DROP_PROBATION_US for k in truth[47:]]
        assert provisional[47:] == probation and probation.count(True) == 31
        assert [t.skipped for t in h.timings[46:48]] == [0, 1]
        stamps = [stamp_us(t.header.stamp) for t in h.timings]
        assert all(b > a for a, b in zip(stamps, stamps[1:]))
        assert h.node.clock.unseen_skips == 1 and h.node.clock.late_frames == 7
        timing = by_name(h.node.publish_diagnostics(), TIMING)
        assert level(timing) == WARN_
        assert ("7 frames in the last second went out on a grid point found wrong later, a "
                "whole number of periods off (FrameTiming.provisional marked them)"
                in timing.message), timing.message
        assert ("31 frames in the last second went out provisional, within 1 s of a frame "
                "drop the driver's sequence did not show" in timing.message), timing.message
        v = values(timing)
        assert (v["late_frames"], v["unseen_skips"], v["skipped"]) == ("7", "1", "1")
        assert (v["provisional_frames"], v["probation_frames"], v["probation_last_s"],
                v["on_probation"]) == ("38", "31", "31", "false")
        quiet = by_name(h.node.publish_diagnostics(), TIMING)
        assert "grid point found wrong" not in quiet.message
        assert "went out provisional" not in quiet.message
        assert values(quiet)["late_frames_last_s"] == "0"
        assert values(quiet)["probation_last_s"] == "0"
    finally:
        h.close()


def test_a_stall_burst_at_120_fps_goes_out_in_order(context):
    # A 20 ms stall at 120 fps: frames 150..152 are stamped by the driver
    # 1 us apart when it ends. By sequence each goes out on its own grid
    # point, so the header stamps (which image, CameraInfo and FrameTiming
    # share) stay a period apart and never repeat.
    period = 1e6 / 120
    kernels = [MONO0 + round(k * period) for k in range(200)]
    burst = kernels[150] + 20_000
    kernels[150:153] = [burst, burst + 1, burst + 2]
    frames = [captured(k, kernels[k]) for k in range(200)]
    opened = opened_camera(fps=120.0, period_us=period)
    h, _, _ = run_frames(context, ScriptedSource(frames, opened=opened), delay_us=-5000.0)
    try:
        assert [t.index for t in h.timings] == list(range(200))
        assert [t.provisional for t in h.timings[149:154]] == [False, True, True, False, False]
        stamps = [stamp_us(t.header.stamp) for t in h.timings]
        assert all(b > a for a, b in zip(stamps, stamps[1:]))
        for k in range(150, 153):
            clean = MONO0 + round(k * period) + REAL_OFF
            assert abs(stamp_us(h.timings[k].fitted_stamp) - clean) <= 1
        assert [stamp_us(m.header.stamp) for m in h.images] == stamps
        assert h.node.stamps_bumped == 0
    finally:
        h.close()


def test_a_sequence_that_counts_twice_per_frame_is_set_aside(context):
    # uvcvideo before upstream f078966ca1fb ("media: uvcvideo: Fix sequence
    # number when no EOF"; in 6.12.97, 6.6.145, 6.1.183 and 5.15.216, not
    # in Raspberry Pi's rpi-6.6.y 6.6.78) counts a camera that sets no EOF
    # bit twice per frame: every sequence step is 2 for one period.
    # The fit gives up on the count after three such frames and places the
    # frames by time; the gaps it showed are not counted as driver drops.
    frames = [captured(2 * k, MONO0 + k * PERIOD) for k in range(60)]
    h, _, _ = run_frames(context, frames, delay_us=-12000.0)
    try:
        resets = [k for k, t in enumerate(h.timings) if t.index == 0]
        assert resets == [0, 3]
        assert [t.index for t in h.timings[3:]] == list(range(57))
        assert all(t.provisional for t in h.timings[1:3])
        assert h.node.driver_dropped <= 3
        timing = by_name(h.node.publish_diagnostics(), TIMING)
        assert level(timing) == WARN_
        assert "the driver's frame sequence counted more frames than came (3 times" in (
            timing.message), timing.message
        # It names the kernel fix to look for and the first stable releases
        # with it: a kernel of the same series before them (Raspberry Pi's
        # 6.6.78) still counts twice.
        assert "f078966ca1fb" in timing.message and "release kernel" not in timing.message
        assert ("fixed in 6.12.97, 6.6.145, 6.1.183, 5.15.216 and Raspberry Pi's 6.12 kernels "
                "from 6.12.97, not in its 6.6.78" in timing.message), timing.message
        v = values(timing)
        assert v["index_source"] == "time" and v["sequence_ahead"] == "3"
    finally:
        h.close()


def test_stamps_of_a_stream_strictly_increase(context):
    # Without the fit (dejitter off) the stamp is the driver's: frame 5 is
    # stamped 1 us after frame 4 (a burst), and its realtime offset was read
    # 3 us smaller (chrony slewing): it would go out 2 us before frame 4, so
    # it goes out 1 us after it. Frame 8 comes after a 1 s step back of the
    # system clock: a period or more back is the clock, not rounding, so it
    # goes out as it is. A reopened camera's stream starts over.
    kernels = [MONO0 + k * PERIOD for k in range(10)]
    kernels[5] = kernels[4] + 1
    offsets = [REAL_OFF] * 5 + [REAL_OFF - 3] * 3 + [REAL_OFF - 1_000_000] * 2
    first = ScriptedSource([captured(k, kernels[k], real_off=offsets[k]) for k in range(10)]
                           + [DeviceGone(errno.ENODEV, "gone")])
    # The second stream starts 10 us before the first one's last stamp.
    later = kernels[9] - 10
    second = ScriptedSource([captured(k, later + k * PERIOD, real_off=offsets[9])
                             for k in range(2)])
    factory = Factory(first, second)
    node = make_node(context, factory, dejitter=False, delay_us=0.0, exposure_us=1000.0)
    log = RecordingLogger()
    node.get_logger = lambda: log
    h = Harness(context, node)
    try:
        h.start(factory)
        h.wait_timings(12)
        stamps = [stamp_us(t.header.stamp) for t in h.timings]
        naive = [kernels[k] + offsets[k] - 500 for k in range(10)]
        assert stamps[:5] == naive[:5]
        assert stamps[5] == stamps[4] + 1                       # not naive[5] == stamps[4] - 2
        assert stamps[6:8] == naive[6:8]
        assert stamps[8] == naive[8] and stamps[8] < stamps[7] - 900_000
        assert stamps[9] == naive[9]
        assert stamps[10] == later + offsets[9] - 500 < stamps[9]    # a new stream
        assert stamps[11] > stamps[10]
        # The stamp the guard moved still pairs one image with one timing.
        assert [stamp_us(m.header.stamp) for m in h.images] == stamps
        assert (node.stamps_bumped, node.stamp_steps_back) == (1, 1)
        assert any("stepped back" in line for line in log.of("warn"))
        v = values(by_name(node.publish_diagnostics(), TIMING))
        assert (v["stamps_bumped"], v["stamp_steps_back"]) == ("1", "1")
    finally:
        h.close()


def test_setup_warnings_make_the_device_warn(context):
    opened = opened_camera(warnings=["uvcvideo hwtimestamps=1: ..."], hwtimestamps="1")
    h, _, _ = run_frames(context, ScriptedSource([captured(0, MONO0)], opened=opened))
    try:
        device = by_name(h.node.publish_diagnostics(), DEVICE)
        assert level(device) == WARN_
        assert "1 setup warning: uvcvideo hwtimestamps=1" in device.message
        assert values(device)["warnings"] == "uvcvideo hwtimestamps=1: ..."
    finally:
        h.close()


# -- the exposure ----------------------------------------------------------------------------

def test_auto_exposure_is_polled_and_used_for_the_stamp(context):
    source = ScriptedSource([], opened=opened_camera(exposure_mode="auto", exposure_us=2000.0),
                            exposure=(2000.0, True))
    factory = Factory(source)
    node = make_node(context, factory, exposure_poll_hz=100.0, dejitter=False, delay_us=0.25)
    h = Harness(context, node)
    try:
        assert node.exposure_timer is not None
        h.start(factory)
        assert h.spin_until(lambda: node.source is source and node._exposure_us == 2000.0)
        source.exposure_value = (4400.0, True)     # the camera's AE moved
        assert h.spin_until(lambda: node._exposure_us == 4400.0)
        source.items.append(captured(0, MONO0))
        h.wait_timings(1)
        t = h.timings[0]
        assert t.exposure_us == 4400.0 and t.exposure_known
        assert stamp_us(t.header.stamp) == round(stamp_us(t.kernel_stamp) - 0.25 - 2200.0)
        # The camera stops answering: the last value stays as the guess.
        source.exposure_value = (None, False)
        assert h.spin_until(lambda: not node._exposure_known)
        source.items.append(captured(1, MONO0 + PERIOD))
        h.wait_timings(2)
        t = h.timings[1]
        assert t.exposure_us == 4400.0 and not t.exposure_known
        device = by_name(node.publish_diagnostics(), DEVICE)
        assert level(device) == WARN_
        assert "exposure unknown (auto): stamps assume 4400 us" in device.message
        polls = source.exposure_calls
        assert polls >= 3
    finally:
        h.close()


def test_auto_exposure_read_only_at_the_open_is_not_known(context, monkeypatch):
    # exposure_poll_hz 0: the value read when the camera opened stays in
    # the stamps while auto exposure moves on (here 10 -> 30 ms, which
    # leaves them 10 ms late), so it is a guess, and said to be one.
    log = RecordingLogger()
    monkeypatch.setattr(UvcCamera, "get_logger", lambda self: log)
    source = ScriptedSource([], opened=opened_camera(exposure_mode="auto", exposure_us=10000.0),
                            exposure=(10000.0, True))
    factory = Factory(source)
    node = make_node(context, factory, exposure_poll_hz=0.0, dejitter=False, delay_us=0.25)
    h = Harness(context, node)
    try:
        assert node.exposure_timer is None
        assert any("exposure_poll_hz 0" in line and "exposure_known false" in line
                   for line in log.of("warn")), log.lines
        h.start(factory)
        assert h.spin_until(lambda: node.source is source and node._exposure_us == 10000.0)
        source.exposure_value = (30000.0, True)       # the room darkened; nobody asks
        source.items.append(captured(0, MONO0))
        h.wait_timings(1)
        t = h.timings[0]
        assert t.exposure_us == 10000.0 and not t.exposure_known
        assert source.exposure_calls == 1
        device = by_name(node.publish_diagnostics(), DEVICE)
        assert level(device) == WARN_
        assert ("exposure unknown (auto, not polled: exposure_poll_hz 0): stamps assume "
                "10000 us, read when the camera opened") in device.message
        assert values(device)["exposure_known"] == "false"
    finally:
        h.close()


def test_auto_exposure_not_read_back_for_a_while_is_not_known(context):
    # Polled, but the polls stop (an executor held up): after two polls'
    # time (and at least EXPOSURE_FRESH_MIN_S) the value is a guess again.
    source = ScriptedSource([], opened=opened_camera(exposure_mode="auto", exposure_us=2000.0),
                            exposure=(2000.0, True))
    factory = Factory(source)
    node = make_node(context, factory, exposure_poll_hz=100.0, dejitter=False, delay_us=0.25)
    h = Harness(context, node)
    try:
        h.start(factory)
        assert h.spin_until(lambda: node.source is source and source.exposure_calls >= 3)
        source.items.append(captured(0, MONO0))
        h.wait_timings(1)
        assert h.timings[0].exposure_known
        node.exposure_timer.cancel()
        h.spin_until(lambda: False, camera_node.EXPOSURE_FRESH_MIN_S + 0.3)
        source.items.append(captured(1, MONO0 + PERIOD))
        h.wait_timings(2)
        t = h.timings[1]
        assert t.exposure_us == 2000.0 and not t.exposure_known
        device = by_name(node.publish_diagnostics(), DEVICE)
        assert level(device) == WARN_
        assert "exposure unknown (auto, not read back for " in device.message
        assert values(device)["exposure_known"] == "false"
        assert float(values(device)["exposure_read_s_ago"]) >= camera_node.EXPOSURE_FRESH_MIN_S
    finally:
        h.close()


def test_exposure_without_a_control_is_unknown_from_the_start(context):
    opened = opened_camera(exposure_mode="fixed (no control)", exposure_us=None)
    source = ScriptedSource([captured(0, MONO0)], opened=opened, exposure=(None, False))
    h, _, _ = run_frames(context, source, dejitter=False, exposure_us=0.0)
    try:
        t = h.timings[0]
        # Nothing known and nothing asked: the stamp is the end of the exposure.
        assert t.exposure_us == 0.0 and not t.exposure_known
        assert stamp_us(t.header.stamp) == stamp_us(t.kernel_stamp)
        before = source.exposure_calls
        h.spin_until(lambda: False, 0.5)      # the poll timer leaves it alone
        assert source.exposure_calls == before
    finally:
        h.close()


# -- raw images and camera info -----------------------------------------------------------

def test_raw_rgb8_from_mjpeg(context):
    frames = [captured(k, MONO0 + k * PERIOD) for k in range(2)]
    h, _, _ = run_frames(context, frames, publish_raw=True)
    try:
        assert h.spin_until(lambda: len(h.raw) == 2)
        for k, image in enumerate(h.raw):
            assert image.header == h.images[k].header == h.timings[k].header
            assert (image.width, image.height, image.encoding) == (W, H, "rgb8")
            assert image.step == W * 3 and image.is_bigendian == 0
            assert bytes(image.data) == jpeg.decode_rgb(jpeg_frames()[k]).tobytes()
    finally:
        h.close()


def test_raw_yuyv_as_it_came_and_no_compressed_image(context):
    rng = np.random.default_rng(5)
    payloads = [rng.integers(0, 256, W * H * 2, dtype=np.uint8).tobytes() for _ in range(2)]
    frames = [captured(k, MONO0 + k * PERIOD, data=payloads[k], fmt="YUYV") for k in range(2)]
    frames.append(captured(2, MONO0 + 2 * PERIOD, data=payloads[0][:-2], fmt="YUYV"))
    opened = opened_camera(pixel_format="YUYV")
    h, _, _ = run_frames(context, ScriptedSource(frames, opened=opened), images=False,
                         publish_raw=True, pixel_format="YUYV")
    try:
        assert h.spin_until(lambda: len(h.raw) == 2)
        h.spin_until(lambda: False, 0.2)
        assert len(h.images) == 0 and len(h.raw) == 2 and len(h.infos) == 3
        for k, image in enumerate(h.raw):
            assert (image.width, image.height, image.encoding) == (W, H, "yuv422_yuy2")
            assert image.step == W * 2 and bytes(image.data) == payloads[k]
            assert image.header == h.timings[k].header
        # A short frame: no raw image, the rest still goes out.
        assert h.node.raw_errors == 1 and h.node.published == 3
    finally:
        h.close()


CALIBRATION = """\
image_width: {w}
image_height: {h}
camera_name: elp
camera_matrix:
  rows: 3
  cols: 3
  data: [50, 0, 32, 0, 50, 24, 0, 0, 1]
distortion_model: plumb_bob
distortion_coefficients:
  rows: 1
  cols: 5
  data: [-0.1, 0.01, 0, 0, 0]
rectification_matrix:
  rows: 3
  cols: 3
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
projection_matrix:
  rows: 3
  cols: 4
  data: [50, 0, 32, 0, 0, 50, 24, 0, 0, 0, 1, 0]
"""


@pytest.mark.parametrize("size, calibrated", [((W, H), True), ((1920, 1080), False)])
def test_camera_info_from_a_calibration_file(context, tmp_path, size, calibrated):
    path = tmp_path / "elp.yaml"
    path.write_text(CALIBRATION.format(w=size[0], h=size[1]))
    h, _, _ = run_frames(context, [captured(0, MONO0)], camera_info_path=str(path))
    try:
        info = h.infos[0]
        assert info.header == h.images[0].header
        assert (info.width, info.height) == (W, H)
        if calibrated:
            assert list(info.k) == [50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0]
            assert list(info.d) == [-0.1, 0.01, 0.0, 0.0, 0.0]
            assert list(info.p)[:3] == [50.0, 0.0, 32.0]
        else:   # a calibration of another size is no calibration of these frames
            assert list(info.k) == [0.0] * 9 and list(info.d) == []
    finally:
        h.close()


# -- parameters and lifecycle --------------------------------------------------------------

def test_refuses_sim_time(context):
    factory = Factory()
    with pytest.raises(SimTimeRefused):
        make_node(context, factory, use_sim_time=True)
    assert factory.calls == 0


@pytest.mark.parametrize("name, value, text", [
    ("fps", 0.0, "fps"),
    ("fps", "fast", "fps"),
    ("width", 0, "size"),
    ("width", 640.5, "whole"),
    ("buffers", 0, "buffers"),
    ("exposure_us", -1.0, "exposure_us"),
    ("pixel_format", "MJPEG", "fourcc"),
    ("controls", ["gain"], "key=value"),
    ("controls", ["gain=loud"], "not an integer"),
    ("delay_us", float("nan"), "delay_us"),
    ("readout_us", -1.0, "readout_us"),
    ("exposure_poll_hz", -5.0, "exposure_poll_hz"),
    ("retry_s", 0.0, "retry_s"),
    ("image_qos_depth", 0, "image_qos_depth"),
    ("timing_qos_depth", 0, "timing_qos_depth"),
    ("fit_min_frames", 1, "min_frames"),
    ("fit_window_s", 0.0, "window_s"),
    ("fit_early_reset_us", -1.0, "early_reset_us"),
    ("image_topic", "", "image_topic"),
    ("dejitter", "maybe", "dejitter"),
    ("camera_info_path", "/nonexistent/elp.yaml", "camera_info_path: cannot read"),
])
def test_bad_parameters_are_a_clean_value_error(context, name, value, text):
    factory = Factory()
    with pytest.raises(ValueError, match=text):
        make_node(context, factory, **{name: value})
    assert factory.calls == 0


def test_a_bad_calibration_file_is_a_clean_value_error(context, tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("image_width: 64\n")
    with pytest.raises(ValueError, match="camera_info_path: .*image_height"):
        make_node(context, Factory(), camera_info_path=str(path))


def test_integers_are_fine_for_float_parameters(context):
    factory = Factory()
    node = make_node(context, factory, fps=60, delay_us=-8000, exposure_us=500,
                     fit_window_s=30, controls=["gain=3"], device="/dev/v4l/by-id/elp")
    try:
        assert node.delay_us == -8000.0 and node.fit_window_s == 30.0
        s = node.settings
        assert (s.fps, s.exposure_us, s.device, s.controls) == (
            60.0, 500.0, "/dev/v4l/by-id/elp", (("gain", 3),))
        assert node.compressed_topic == "/camera/image_raw/compressed"
        assert node.image_qos.reliability.name == "RELIABLE" and node.image_qos.depth == 100
    finally:
        node.close()
        node.destroy_node()


def test_a_parameter_set_at_run_time_is_refused(context):
    # Every parameter is read once, at start: `ros2 param set /uvc_camera
    # delay_us -15800` used to be reported as set while the stamps kept the
    # old delay. (camera_led_calib's result line now says "put delay_us: N
    # in camera.yaml (uvc_camera) and restart it".)
    h, _, _ = run_frames(context, [captured(0, MONO0)], delay_us=-8000.0, dejitter=False,
                         exposure_us=1000.0)
    try:
        node = h.node
        for name, value in (("delay_us", -15800.0), ("exposure_us", 500.0),
                            ("fit_window_s", 30.0), ("dejitter", True)):
            result = node.set_parameters([Parameter(name, value=value)])[0]
            assert not result.successful and "read-only" in result.reason, (name, result)
        assert node.get_parameter("delay_us").value == -8000.0 and node.delay_us == -8000.0
        node.source.items.append(captured(1, MONO0 + PERIOD))
        h.wait_timings(2)
        assert h.timings[1].delay_us == -8000.0
        assert stamp_us(h.timings[1].header.stamp) == stamp_us(h.timings[1].kernel_stamp) + 7500
    finally:
        h.close()


def test_defaults(context):
    factory = Factory()
    node = UvcCamera(source_factory=factory, context=context)
    try:
        s = node.settings
        assert (s.device, s.width, s.height, s.fps, s.pixel_format, s.buffers) == (
            "", 1920, 1080, 30.0, "MJPG", 4)
        assert s.exposure_us == 0.0 and not s.dynamic_framerate and s.controls == ()
        assert node.delay_us == 0.0 and node.readout_us == 0.0 and node.dejitter
        assert node.exposure_poll_hz == 5.0 and node.exposure_timer is not None
        # 120 s: a 10 s window wanders with the URB phase drift (timing.FrameClock).
        assert (node.fit_window_s, node.fit_min_frames, node.fit_early_reset_us) == (
            120.0, 30, 1000.0)
        assert node.frame_id == "camera"
        assert node.compressed_topic == "/camera/image_raw/compressed"
        assert node.camera_info_topic == "/camera/camera_info"
        assert node.timing_topic == "/camera/frame_timing"
        assert node.publish_compressed and not node.publish_raw and node.insert_dht
        assert node.raw_pub is None and node.camera_info_path == ""
        # RESEARCH: images reliable, depth 2 (rviz2 and image_transport republish).
        assert node.image_qos.reliability.name == "RELIABLE" and node.image_qos.depth == 2
        assert node.timing_qos.reliability.name == "RELIABLE" and node.timing_qos.depth == 100
        assert node.retry_s == 2.0
        assert node.get_name() == "uvc_camera"
    finally:
        node.close()
        node.destroy_node()


def test_close_stops_everything_and_is_idempotent(context):
    source = ScriptedSource([captured(0, MONO0)])
    h, _, _ = run_frames(context, source)
    node = h.node
    h.close()
    assert source.closed == 1
    assert not node._capture.is_alive() and not node._publisher.is_alive()
    node.close()                      # again: nothing happens
    assert source.closed == 1
    assert node.publish_diagnostics() is None


def test_main_with_a_bad_parameter_exits_1():
    assert camera_node.main(["--ros-args", "-p", "fps:=0.0"]) == 1


# -- what it costs -------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def mjpeg_1080p():
    """A 1080p MJPEG frame of about 300 KB (the ELP's at 30 fps: 200-400 KB)."""
    cam = RollingShutterCamera(width=1920, height=1080, noise=0.01, seed=9)
    return cam.jpeg(0, quality=86)


class CopyingSource(ScriptedSource):
    """Copies each frame out of a buffer as V4l2Device.dequeue does
    (bytes(memoryview[:bytesused])), paced at 30 fps in real time."""

    def __init__(self, n):
        self.buffer = bytearray(mjpeg_1080p())
        self.n = n
        self.start = None
        super().__init__([], pace_s=0.0)

    def read(self, timeout_s):
        if self.go is not None and not self.go.is_set():
            time.sleep(0.005)
            return None
        if self.delivered >= self.n:
            time.sleep(min(timeout_s, 0.005))
            return None
        if self.start is None:
            self.start = time.monotonic()
        due = self.start + self.delivered / 30.0
        wait = due - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        with memoryview(self.buffer) as view:
            data = bytes(view[:len(self.buffer)])
        k = self.delivered
        self.delivered += 1
        return captured(k, MONO0 + k * PERIOD, data=data, width=1920, height=1080)


def test_cost_per_frame_of_a_300_kb_mjpeg_at_30_fps(context, capsys):
    """The capture and publish threads' CPU time per frame, from the node's
    own accounting (time.thread_time), with a subscriber on every topic.
    The bound only catches a regression to assigning bytes to a uint8[]
    field (~10 ms per 300 KB here); the figures are printed."""
    n = 90
    source = CopyingSource(n)
    factory = Factory(source)
    node = make_node(context, factory, image_qos_depth=5)
    h = Harness(context, node)
    try:
        h.start(factory)
        # Every frame published or dropped by the node's bounded queue. The
        # listener here shares the process (and the GIL) with the publish
        # thread, and on a loaded machine it can hold that thread back long
        # enough for the queue to drop the oldest frame: the queue doing its
        # job, not a cost regression, so a few drops are allowed.
        assert h.spin_until(lambda: node.published + node._queue.dropped >= n, 30.0), (
            "%d published + %d dropped of %d" % (node.published, node._queue.dropped, n))
        h.wait_timings(node.published, timeout=10.0)
        assert node.published >= n - 5, "%d of %d published" % (node.published, n)
        device = values(by_name(node.publish_diagnostics(), DEVICE))
        capture_us = float(device["capture_cpu_us_per_frame"])
        publish_us = float(device["publish_cpu_us_per_frame"])
        assert bytes(h.images[-1].data) == mjpeg_1080p()
        with capsys.disabled():
            print("\nuvc_camera, %d KB MJPEG 1920x1080 at 30 fps, %d frames: capture thread "
                  "%.0f us/frame, publish thread %.0f us/frame (CPU)" % (
                      len(mjpeg_1080p()) // 1000, n, capture_us, publish_us))
        assert publish_us < 5000
        assert capture_us < 5000
    finally:
        h.close()

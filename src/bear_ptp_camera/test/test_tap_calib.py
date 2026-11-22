"""The camera_tap_calib node under ROS, fed synthetic topics.

A source node publishes what a camera node and a direct IMU would: MJPEG
frames of a synthetic rolling-shutter camera (synth.RollingShutterCamera,
320x240, 30 fps, 30 ms readout) that rings after each tap, each stamped
LAG_US late, with its FrameTiming; and a 200 Hz IMU's acceleration with a
spike at each tap. A listener checks the AlignmentEstimates and the node's
/diagnostics (filtered by status name). Every test runs on a private context
and its own domain, so a node running on this machine (or another test
process) cannot leak into it. No camera or IMU hardware is involved: the
frames are synthetic JPEGs, decoded by the real path (jpeg.decode_gray).

Needs the workspace sourced (rclpy, bear_ptp_msgs importable); skipped
otherwise so the pure tests still run anywhere. Skipped by a mark, never by
raising at import: the launch_testing pytest plugin imports every test file
in this directory while collecting any one of them, so a module-level
importorskip here would skip the pure tests in the files next to it too.
"""

import array
import csv
import errno
import functools
import importlib.util
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

try:
    import bear_ptp_timeline.alignment  # noqa: F401
except ImportError:
    # A source checkout without the workspace sourced (see test_tap_analysis.py).
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bear_ptp_timeline"))

from bear_ptp_camera.synth import RollingShutterCamera  # noqa: E402
from bear_ptp_camera.tap_analysis import max_onset_span_us  # noqa: E402
from bear_ptp_camera.timing import DROP_CONFIRM_FRAMES  # noqa: E402

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    from bear_ptp_camera import tap_calib
    from bear_ptp_camera.common import SimTimeRefused
    from bear_ptp_camera.tap_calib import (TapCalib, Timing, clock_kind, clocks_differ,
                                           stream_id, utc_text)
    from bear_ptp_msgs.msg import AlignmentEstimate, FrameTiming, SensorSample
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import CompressedImage
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

DIAG = "camera_tap_calib: taps"
T0 = 1_791_234_567_000_000
G = 9.81
LAG_US = 20_000               # the camera's stamps run this late
DELAY_US = 1_234.0            # the delay_us the (pretend) camera node stamped with
FRAME_ID = "test_cam"
REFERENCE = "direct_imu:0:1"
PERIOD_US = 33_333.0
READOUT_US = 30_000.0
N_TAPS = 8
# diagnostic_msgs/DiagnosticStatus levels, as ints.
OK, WARN, ERROR = 0, 1, 2
# SensorSample.CLOCK_*, as ints: parametrize lists are built at import, when
# the messages may not be importable (test_clock_kinds checks them).
CLOCK_MESH_SYNCED, CLOCK_MESH_CONVERGED, CLOCK_HOST_FIT, CLOCK_MESH_FIT, CLOCK_HOST = 1, 2, 3, 4, 5


def domain_id():
    return random.Random(os.getpid() + 53).randint(1, 101)


@pytest.fixture
def context():
    # A private context on its own domain (see the module docstring).
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


# -- the synthetic world ------------------------------------------------------------------------

def ring(taps, amp=3.0, hz=10.0, tau=100_000.0):
    taps = np.asarray(taps, dtype=np.float64)

    def shift(t):
        t = np.asarray(t, dtype=np.float64)
        d = np.zeros_like(t)
        for tk in taps:
            dt = t - tk
            on = (dt > 0) & (dt < 8 * tau)
            if on.any():
                d[on] += amp * np.exp(-dt[on] / tau) * np.sin(2 * math.pi * hz * dt[on] / 1e6)
        return d
    return shift


@functools.lru_cache(maxsize=None)
def world(n_taps=N_TAPS, seed=3):
    """(taps, imu_t, imu_a, frames): frames are (true_us, jpeg bytes), the
    IMU 200 Hz |a| with a ~7 ms spike at each tap. Rendered once."""
    rng = np.random.default_rng(seed)
    taps = T0 + 2_000_000 + np.cumsum(rng.uniform(1_000_000, 1_300_000, n_taps)).astype(np.int64)
    end = int(taps[-1]) + 1_500_000 if n_taps else T0 + 3_000_000
    period = 5_000.0
    imu_t = T0 + np.round(rng.uniform(0, period) + period * np.arange(
        int((end - T0) / period))).astype(np.int64)
    imu_a = G + rng.normal(0.0, 0.05, imu_t.size)
    for tk in taps:
        x = (imu_t - tk) / 1_500.0
        imu_a += np.where(x > 0, 20.0 * x * np.exp(1.0 - np.maximum(x, 0.0)), 0.0)
    camera = RollingShutterCamera(width=320, height=240, period_us=PERIOD_US,
                                  readout_us=READOUT_US, exposure_us=2_000.0,
                                  first_frame_us=T0 + float(rng.uniform(0, PERIOD_US)),
                                  shift=ring(taps), noise=0.01, seed=seed)
    n = int((end - camera.first_frame_us) / PERIOD_US)
    frames = tuple((camera.frame_time_us(k), camera.jpeg(k)) for k in range(n))
    return taps, imu_t, imu_a, frames


# -- messages -----------------------------------------------------------------------------------

def set_us(time_msg, us):
    time_msg.sec, time_msg.nanosec = int(us) // 1_000_000, (int(us) % 1_000_000) * 1000


def stamp_us(time_msg):
    return time_msg.sec * 1_000_000 + time_msg.nanosec // 1000


def image_msg(stamp, data, frame_id=FRAME_ID):
    msg = CompressedImage()
    set_us(msg.header.stamp, stamp)
    msg.header.frame_id = frame_id
    msg.format = "jpeg"
    payload = array.array("B")
    payload.frombytes(data)
    msg.data = payload            # never bytes: the setter checks those byte by byte
    return msg


def timing_msg(stamp, readout_us=READOUT_US, period_us=PERIOD_US, height=240,
               exposure_us=2_000.0, exposure_known=True, clock=None, provisional=False,
               fit_ready=True, fit_settled=True, index=0):
    # A settled frame fit by default: what every test but the fit's own
    # assumes (index 0 throughout never reads as the fit going back).
    msg = FrameTiming()
    set_us(msg.header.stamp, stamp)
    msg.header.frame_id = FRAME_ID
    msg.width, msg.height = 320, height
    msg.period_us = period_us
    msg.delay_us = DELAY_US
    msg.exposure_us = exposure_us
    msg.exposure_known = exposure_known
    msg.readout_us = readout_us
    msg.fit_ready = fit_ready
    msg.fit_settled = fit_settled
    msg.index = index
    msg.provisional = provisional
    msg.clock = SensorSample.CLOCK_HOST if clock is None else clock
    return msg


def sample_msg(stamp, a, source="direct_imu", node=0, report=1, unit="m/s^2", clock=None):
    # |a| along a tilted axis: the node must take the norm of the three.
    msg = SensorSample()
    set_us(msg.header.stamp, stamp)
    msg.source, msg.node, msg.report = source, node, report
    msg.label = "test accel"
    msg.unit = unit
    msg.values = [0.6 * float(a), 0.0, 0.8 * float(a)]
    msg.clock = SensorSample.CLOCK_HOST_FIT if clock is None else clock
    return msg


def make_node(context, **params):
    overrides = [Parameter(name, value=value) for name, value in params.items()]
    return TapCalib(context=context, parameter_overrides=overrides)


class Harness:
    def __init__(self, context, node):
        self.node = node
        # The test publishes diagnostics itself when it wants them.
        node.diag_timer.cancel()
        self.source = rclpy.create_node("tap_source", context=context)
        self.image_pub = self.source.create_publisher(
            CompressedImage, node.image_topic + "/compressed", 10)
        self.timing_pub = self.source.create_publisher(FrameTiming, node.timing_topic, 100)
        self.imu_pub = self.source.create_publisher(SensorSample, node.inputs[0], 1000)
        self.listener = rclpy.create_node("tap_listener", context=context)
        self.estimates = []
        self.listener.create_subscription(AlignmentEstimate, node.alignment_topic,
                                          self.estimates.append, 100)
        self.diagnostics = []
        self.listener.create_subscription(DiagnosticArray, "/diagnostics",
                                          self.diagnostics.append, 100)
        self.executor = SingleThreadedExecutor(context=context)
        for n in (node, self.source, self.listener):
            self.executor.add_node(n)

    def spin_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.005)
        return predicate()

    def matched(self):
        # Both directions: a publisher that sees the node's subscription does
        # not mean the node has seen the publisher yet, and a reliable but
        # volatile reader drops what arrives before it has.
        return self.spin_until(lambda: all(p.get_subscription_count() >= 1 for p in (
            self.image_pub, self.timing_pub, self.imu_pub)) and
            all(self.node.count_publishers(topic) >= 1 for topic in (
                self.node.image_topic + "/compressed", self.node.timing_topic,
                self.node.inputs[0])) and
            self.node.alignment_pub.get_subscription_count() >= 1)

    def feed(self, frames, imu_t, imu_a, lag_us=LAG_US, timing=True, imu=True,
             provisional=None, fit=None, after_frame=None, stamp_error=None, timing_delay=0,
             timing_lost=(), **timing_kw):
        """Publish the IMU up to each frame's true instant + 16 ms, then the
        frame (stamped lag_us late) and its FrameTiming, and wait for the node
        to decode each frame before the next (or leave it out), as a 30 fps
        camera would give it time to: published as fast as the test can,
        frames would pile up and the node would drop them, as it should.
        Without FrameTiming a frame waits for TIMING_WAIT_US of newer frames.
        provisional maps frame numbers (in `frames`) to a stamp error (us):
        those go out that much off, their FrameTiming provisional;
        stamp_error does the same for frames that go out off and not
        provisional. fit(k) gives frame k's FrameTiming fields of the
        camera's frame fit (fit_ready, fit_settled, index); None: a settled
        fit throughout. Frame k's FrameTiming goes out with frame k +
        timing_delay (the rest after the last frame), never for the frames
        in timing_lost. after_frame(k) runs once frame k is through.

        It also waits for the node to take the IMU samples sent with each
        frame: a frame left out goes through in two callbacks, the executor
        takes one IMU sample per round of them, and the ~7 sent per frame
        then pile up past the subscription's depth of 1000 and are lost
        (taps then waited for IMU samples that never came)."""
        provisional = provisional or {}
        stamp_error = stamp_error or {}
        imu_sent = self.node.imu_samples
        if timing:
            # A frame waits for its FrameTiming, or for a later one when its
            # own is lost.
            behind = timing_delay + (1 if timing_lost else 0)
        else:
            behind = int(tap_calib.TIMING_WAIT_US // PERIOD_US) + 1
        held = []
        j = 0
        for k, (true_us, data) in enumerate(frames):
            stop = int(np.searchsorted(imu_t, true_us + 16_000))
            if imu:
                for i in range(j, stop):
                    self.imu_pub.publish(sample_msg(int(imu_t[i]), imu_a[i]))
                imu_sent += stop - j
            j = stop
            stamp = (int(round(true_us)) + lag_us + int(provisional.get(k, 0))
                     + int(stamp_error.get(k, 0)))
            self.image_pub.publish(image_msg(stamp, data))
            if timing and k not in timing_lost:
                fields = dict(timing_kw, **(fit(k) if fit is not None else {}))
                held.append((k, timing_msg(stamp, provisional=k in provisional, **fields)))
            while held and held[0][0] <= k - timing_delay:
                self.timing_pub.publish(held.pop(0)[1])
            need = k + 1 - behind
            self.spin_until(lambda: self.node.images > k and
                            self.node.decoded + self.node.corrupt
                            + self.node.provisional_skipped + self.node.frames_before_fit
                            >= need and self.node.imu_samples >= imu_sent, timeout=2.0)
            if after_frame is not None:
                after_frame(k)
        for _, msg in held:
            self.timing_pub.publish(msg)
        if imu:
            for i in range(j, len(imu_t)):
                self.imu_pub.publish(sample_msg(int(imu_t[i]), imu_a[i]))

    def ours(self):
        return [s for a in self.diagnostics for s in a.status if s.name == DIAG]

    def close(self):
        self.node.close()
        self.node.destroy_node()
        self.source.destroy_node()
        self.listener.destroy_node()


class Log:
    """Stands in for a node's logger: every line, by level."""

    def __init__(self):
        self.lines = []

    def _log(self, level, text):
        self.lines.append((level, text))
        return True

    def info(self, text):
        return self._log("info", text)

    def warn(self, text):
        return self._log("warn", text)

    warning = warn

    def error(self, text):
        return self._log("error", text)

    def at(self, level):
        return [text for lvl, text in self.lines if lvl == level]


def capture_log(node):
    log = Log()
    node.get_logger = lambda: log
    return log


def a_tap(event_us=T0 + 3_000_000, lag_us=4_000.0, valid=True, reason=""):
    """One TapAligner.update() result."""
    return {"event_us": event_us, "size": 5.0, "imu_onset_us": event_us - 1_000,
            "camera_onset_us": event_us - 1_000 + lag_us if valid else None,
            "lag_us": lag_us if valid else None, "camera_z": 12.0, "span_us": 1_000.0,
            "imu_samples": 40, "camera_samples": 190, "valid": valid, "reason": reason}


A_MEDIAN = {"lag_us": 4_000.0, "correlation": 0.0, "n": 6, "first_us": T0, "last_us": T0 + 1,
            "spread_us": 500.0, "valid": True, "reason": ""}


def values(status):
    return {kv.key: kv.value for kv in status.values}


def level(status):
    return status.level[0] if isinstance(status.level, bytes) else status.level


def by_name(array_msg, name):
    found = [s for s in array_msg.status if s.name == name]
    assert found, "no diagnostic %r in %s" % (name, [s.name for s in array_msg.status])
    return found[0]


# -- the whole calibration ----------------------------------------------------------------------

def test_taps_give_the_camera_lag(context, tmp_path):
    taps, imu_t, imu_a, frames = world()
    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path))
    h = Harness(context, node)
    try:
        assert h.matched()
        h.feed(frames, imu_t, imu_a)
        camera = "camera:" + FRAME_ID

        def per_tap():
            return [m for m in h.estimates if m.other == camera + " (tap)"]

        def headline():
            return [m for m in h.estimates if m.other == camera and m.valid]

        def done():
            # The median that includes the last tap ends where that tap's window does.
            return (len(per_tap()) >= N_TAPS and headline() and
                    headline()[-1].header.stamp == per_tap()[-1].header.stamp and
                    node.imu_samples == len(imu_t))

        # Waits for every IMU sample too: the last ones go out after the last
        # frame, and the diagnostics below count them.
        assert h.spin_until(done, timeout=30.0), (
            "taps %d, decoded %d of %d images, imu %d of %d" % (
                len(per_tap()), node.decoded, node.images, node.imu_samples, len(imu_t)))
        array_msg = node.publish_diagnostics()
        decoded = node.decoded
    finally:
        h.close()

    # Every frame went through the decoder, with its FrameTiming.
    assert decoded == len(frames) and node.timed == decoded and node.corrupt == 0
    assert node.decode_dropped == 0
    # The widest sample gap an onset is interpolated across follows the
    # frames' period and readout: ~20.9 ms, between the blanking's ~4.3 ms
    # and the ~37.6 ms a missing frame leaves.
    assert node.aligner.max_span_us == pytest.approx(max_onset_span_us(PERIOD_US, READOUT_US, 32))
    tap_msgs = per_tap()
    assert len(tap_msgs) == N_TAPS
    # The camera's onset reads late by its detection delay (a few ms: see
    # test_tap_analysis), so each lag is LAG_US plus 0..8 ms.
    for msg, tap in zip(tap_msgs, taps):
        assert msg.valid
        assert msg.reference == REFERENCE
        assert -2_000 < msg.lag_us - LAG_US < 8_000, msg.lag_us
        # Stamped at the end of its window: the IMU onset (within a sample
        # period of the tap) + max_lag.
        assert abs(stamp_us(msg.header.stamp) - 100_000 - int(tap)) < 5_000
        assert msg.window_s == pytest.approx(0.2)
        assert msg.correlation == 0.0
        assert 35 <= msg.reference_samples <= 45          # 200 Hz over 0.2 s
        assert msg.other_samples > 150                     # 32 bands x 6 frames
    head = headline()[-1]
    assert head.reference == REFERENCE
    assert 0 < head.lag_us - LAG_US < 6_000, head.lag_us
    assert head.lag_us == pytest.approx(float(np.median([m.lag_us for m in tap_msgs[-10:]])))

    status = by_name(array_msg, DIAG)
    v = values(status)
    assert level(status) == OK, status.message
    assert status.message.startswith("median lag +")
    assert v["readout_source"] == "frame_timing" and float(v["readout_us"]) == READOUT_US
    assert float(v["delay_us"]) == DELAY_US
    assert v["frame_id"] == FRAME_ID and v["reference"] == REFERENCE
    assert int(v["taps"]) == int(v["valid_taps"]) == N_TAPS
    assert v["median_valid"] == "true" and int(v["median_n"]) == N_TAPS
    assert int(v["imu_samples"]) == len(imu_t) and v["imu_not_accel"] == "0"
    assert v["imu_clock"] == str(SensorSample.CLOCK_HOST_FIT)
    assert v["camera_clock"] == str(SensorSample.CLOCK_HOST)
    assert v["clocks"] == "IMU 3, camera 5: both a host's realtime clock"
    assert v["provisional_skipped"] == "0"
    assert float(v["exposure_us_p50"]) == 2_000.0 and v["exposure_known"] == "true"
    assert float(v["max_span_us"]) == pytest.approx(node.aligner.max_span_us, rel=1e-5)
    assert int(v["images"]) == len(frames) and v["corrupt"] == "0"
    assert int(v["csv_rows"]) == N_TAPS and v["csv_error"] == "-"

    # One csv row per tap.
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == N_TAPS
    for row, msg in zip(rows, tap_msgs):
        assert row["valid"] == "1" and row["reason"] == ""
        assert float(row["lag_us"]) == pytest.approx(msg.lag_us, abs=0.06)
        assert float(row["delay_us"]) == DELAY_US
        assert float(row["readout_us"]) == READOUT_US and row["readout_source"] == "frame_timing"
        assert float(row["exposure_us"]) == 2_000.0 and row["exposure_known"] == "1"
        assert row["event_utc"] == utc_text(int(row["event_us"]))
        assert float(row["camera_onset_us"]) - int(row["imu_onset_us"]) == pytest.approx(
            float(row["lag_us"]), abs=0.2)


def test_no_taps_publishes_an_invalid_median(context):
    _, imu_t, imu_a, frames = world(n_taps=0)
    node = make_node(context)
    h = Harness(context, node)
    try:
        assert h.matched()
        h.feed(frames[:60], imu_t, imu_a)
        assert h.spin_until(lambda: any(m.other == "camera:" + FRAME_ID for m in h.estimates),
                            timeout=tap_calib.REPORT_PERIOD_S + 3.0)
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    head = [m for m in h.estimates if m.other == "camera:" + FRAME_ID]
    assert head and not any(m.valid for m in head) and head[-1].lag_us == 0.0
    assert not any(m.other.endswith("(tap)") for m in h.estimates)
    assert level(status) == OK
    assert status.message == "no lag yet: 0 valid taps in the last 300 s, 5 needed"


# -- inputs -------------------------------------------------------------------------------------

@pytest.mark.parametrize("readout_param, source, readout", [
    (0.0, "0.9 x period", 0.9 * PERIOD_US),
    (25_000.0, "parameter", 25_000.0),
])
def test_frames_without_a_readout_span(context, readout_param, source, readout):
    # No FrameTiming for any of the frames (all lost): the readout comes from
    # the parameter, else 0.9 of the period measured from the frames' stamps
    # (with a warning). FrameTimings of a settled fit came before them and
    # after them (of frames whose images did not come): without the first no
    # frame would count, the camera's frame fit being unknown; without the
    # second they would wait for their own until TIMING_WAIT_US, and then be
    # left out (test_frames_wait_for_their_timing_in_order).
    _, imu_t, imu_a, frames = world(n_taps=0)
    node = make_node(context, readout_us=readout_param)
    h = Harness(context, node)
    try:
        assert h.matched()
        node.on_timing(timing_msg(int(round(frames[0][0])) - 1_000_000))
        h.feed(frames[:45], imu_t, imu_a, timing=False)
        assert node.decoded == 0 and len(node.pending) == 45
        node.on_timing(timing_msg(int(round(frames[45][0])) + LAG_US))
        assert h.spin_until(lambda: node.decoded >= 45, timeout=30.0)
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    assert node.timed == 0 and node.untimed == node.decoded == 45 and node.timing_late == 0
    assert node.readout_source == source
    assert node.readout_us == pytest.approx(readout, abs=1.0)
    v = values(status)
    assert v["readout_source"] == source and v["delay_us"] == "-"
    if source == "parameter":
        assert level(status) == OK, status.message
    else:
        assert level(status) == WARN and "readout 0.9 x period" in status.message


def test_frame_timing_zero_readout_falls_back_too(context):
    _, imu_t, imu_a, frames = world(n_taps=0)
    node = make_node(context)
    h = Harness(context, node)
    try:
        assert h.matched()
        h.feed(frames[:20], imu_t, imu_a, readout_us=0.0, period_us=40_000.0)
        assert h.spin_until(lambda: node.decoded >= 20)
    finally:
        h.close()
    # FrameTiming's own period wins over the stamps' when it has one.
    assert node.timed == 20
    assert (node.readout_source, node.readout_us) == ("0.9 x period", pytest.approx(36_000.0))
    # And the widest onset gap follows both.
    assert node.aligner.max_span_us == pytest.approx(max_onset_span_us(40_000.0, 36_000.0, 32))


def test_readout_for_prefers_frame_timing_then_the_parameter(context):
    node = make_node(context, readout_us=12_000.0)
    try:
        with node.lock:
            assert node.readout_for(Timing(timing_msg(T0, readout_us=31_000.0))) == (
                31_000.0, "frame_timing")
            assert node.readout_for(Timing(timing_msg(T0, readout_us=0.0))) == (
                12_000.0, "parameter")
            assert node.readout_for(None) == (12_000.0, "parameter")
            node.readout_param_us = 0.0
            assert node.readout_for(None) == (0.0, "unknown")      # no period known yet
            node.released_us.extend([T0, T0 + 50_000, T0 + 100_000, T0 + 100_000])
            assert node.readout_for(None) == (pytest.approx(45_000.0), "0.9 x period")
    finally:
        node.close()
        node.destroy_node()


def test_only_the_reference_accelerometer_is_used(context):
    node = make_node(context)
    h = Harness(context, node)
    try:
        assert h.matched()
        for k in range(5):
            h.imu_pub.publish(sample_msg(T0 + k * 5_000, G, source="bear_ptp", node=3, report=1))
        for k in range(3):
            h.imu_pub.publish(sample_msg(T0 + k * 5_000, 0.1, unit="rad/s"))   # the gyro, say
        h.imu_pub.publish(sample_msg(0, G))                                    # never stamped
        for k in range(4):
            h.imu_pub.publish(sample_msg(T0 + k * 5_000, G))
        assert h.spin_until(lambda: node.imu_samples >= 4 and node.imu_not_accel >= 3
                            and node.imu_unstamped >= 1
                            and node.other_samples.get("bear_ptp:3:1", 0) >= 5)
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    assert node.imu_samples == 4 and node.imu_not_accel == 3 and node.imu_unstamped == 1
    assert len(node.aligner.imu) == 4
    assert [a for _, a in node.aligner.imu] == pytest.approx([G] * 4)    # the norm of the three
    v = values(status)
    assert v["other_streams"] == "bear_ptp:3:1 (5)" and v["imu_not_accel"] == "3"
    # No frames yet: worth a warning.
    assert level(status) == WARN and "no frames on" in status.message


def test_corrupt_frames_are_counted_and_skipped(context):
    _, imu_t, imu_a, frames = world(n_taps=0)
    node = make_node(context)
    h = Harness(context, node)
    try:
        assert h.matched()
        good_true, good = frames[0]
        stamp = int(round(good_true))
        h.image_pub.publish(image_msg(stamp, b"\x00not a jpeg"))
        h.timing_pub.publish(timing_msg(stamp))
        h.image_pub.publish(image_msg(stamp + 33_333, good[:len(good) // 3]))   # truncated
        h.timing_pub.publish(timing_msg(stamp + 33_333))
        assert h.spin_until(lambda: node.corrupt >= 1)
        status = by_name(node.publish_diagnostics(), DIAG)
        assert level(status) == WARN and "no frame decodes" in status.message
        assert "not a JPEG" in values(status)["last_decode_error"]
        # The decoder lives on: good frames still go through.
        for k in range(1, 4):
            true_us, data = frames[k]
            h.image_pub.publish(image_msg(int(round(true_us)) + 100_000, data))
            h.timing_pub.publish(timing_msg(int(round(true_us)) + 100_000))
        assert h.spin_until(lambda: node.decoded >= 3)
    finally:
        h.close()
    # The truncated frame: Pillow decodes what is there or refuses it; either
    # way nothing crashed and the two bad frames are accounted for.
    assert node.corrupt + node.decoded == 5 and node.corrupt >= 1


def test_frames_wait_for_their_timing_in_order(context):
    # A frame waits for its FrameTiming, and the frames after it wait behind
    # it (they go to the decoder in the order they came). It goes on without
    # one only once a later frame's FrameTiming has come: FrameTimings come
    # in the order published, so its own was lost, and a restart of the
    # camera's fit before it would be known by then. With neither, after
    # TIMING_WAIT_US of newer frames (or behind PENDING_FRAMES frames) it is
    # left out and counted (timing_late): a warning, once, and a WARN in
    # /diagnostics. It once went on untimed after half a second, judged by
    # what was known of the fit then.
    node = make_node(context)
    log = capture_log(node)
    try:
        stop_decoder(node)
        # A settled frame fit, from a FrameTiming that matches no image here.
        node.on_timing(timing_msg(T0 - 1_000_000))
        stamps = [T0 + k * 33_333 for k in range(9)]
        with node.lock:
            node.newest_image_us = stamps[3]
            node.pending.extend((stamps[k], FRAME_ID, b"%d" % k) for k in range(4))
            node._release()
            # No FrameTiming for them yet: all wait, even a second of frames on.
            node.newest_image_us = stamps[3] + 1_000_000
            node._release()
            assert len(node.pending) == 4 and not node.queue
        node.on_timing(timing_msg(stamps[0]))
        with node.lock:
            assert [q[0] for q in node.queue] == stamps[:1] and len(node.pending) == 3
        # Frame 1's FrameTiming is lost, frame 2's comes: frame 1 goes on
        # without its own, by the settled stretch its stamp lies in.
        node.on_timing(timing_msg(stamps[2]))
        with node.lock:
            assert [q[0] for q in node.queue] == stamps[:3] and len(node.pending) == 1
        # Frame 3's is lost too; that of frame 5 (whose image never came) lets it on.
        node.on_timing(timing_msg(stamps[5]))
        with node.lock:
            assert [(q[0], q[2], q[3] is None, q[4]) for q in node.queue] == [
                (stamps[0], b"0", False, 1), (stamps[1], b"1", True, 1),
                (stamps[2], b"2", False, 1), (stamps[3], b"3", True, 1)]
            assert not node.pending
            node.queue.clear()
        # Frame 6: neither its FrameTiming nor a later one comes. Once frames
        # TIMING_WAIT_US newer have, it is left out, as is 7 after it.
        node.on_image(image_msg(stamps[6], b"6"))
        node.on_image(image_msg(stamps[6] + tap_calib.TIMING_WAIT_US - 1, b"7"))
        with node.lock:
            assert len(node.pending) == 2 and not node.queue and node.timing_late == 0
        node.on_image(image_msg(stamps[6] + tap_calib.TIMING_WAIT_US, b"8"))
        node.on_image(image_msg(stamps[6] + 2 * tap_calib.TIMING_WAIT_US - 1, b"9"))
        with node.lock:
            assert node.timing_late == 2 and len(node.pending) == 2
            # One tick for the run: the decoder never sees them.
            assert list(node.queue) == [(stamps[6] + tap_calib.TIMING_WAIT_US - 1,
                                         None, None, None, None)]
            # And no more than PENDING_FRAMES wait, however close their stamps.
            first = node.pending[-1][0]
            node.pending.extend((first + k, FRAME_ID, b"") for k in range(1, 240))
            node.newest_image_us = first + 239
            assert node._release() is None          # warned already
            assert len(node.pending) == tap_calib.PENDING_FRAMES == 240
            assert node.timing_late == 3 and node.frames_before_fit == 0
            status = node.taps_status(time.monotonic())
            node.queue.clear()
    finally:
        node.close()
        node.destroy_node()
    late = [text for text in log.at("warn") if "without its FrameTiming" in text]
    assert late == [
        "a frame went without its FrameTiming: neither it nor a later frame's came within 2.0 s "
        "of frames (or 240 frames), so whether the camera's frame fit held for it is unknown, "
        "and it was left out (timing_late in /diagnostics; a tap among such frames goes out "
        "invalid for want of camera frames). FrameTimings on /camera/frame_timing come that "
        "late or have stopped: is uvc_camera publishing them, and this node keeping up?"]
    assert values(status)["timing_late"] == "3"
    assert level(status) == WARN
    assert ("frames left out for want of their FrameTiming (timing_late 3): FrameTimings over "
            "2.0 s late, or stopped") in status.message, status.message


def test_a_full_decode_queue_drops_the_oldest(context):
    node = make_node(context)
    try:
        with node.lock:
            node._stop.set()          # the decoder takes nothing from here on
            node.wake.notify_all()
        node._thread.join(2.0)
        with node.lock:
            for k in range(tap_calib.DECODE_QUEUE + 5):
                stamp = T0 + k * 33_333
                node.newest_image_us = stamp
                node.timings[stamp] = Timing(timing_msg(stamp))
                node.pending.append((stamp, FRAME_ID, b""))
                node._release()
            assert node.decode_dropped == 5
            assert node.queue[0][0] == T0 + 5 * 33_333
            assert len(node.queue) == tap_calib.DECODE_QUEUE
    finally:
        node.close()
        node.destroy_node()


def test_a_provisional_frame_never_reaches_the_decoder(context):
    # FrameTiming.provisional: uvc_camera may yet find the frame's index, and
    # so its stamp, a whole number of periods off. Such a frame is counted
    # and left out; the frames around it go on in order.
    node = make_node(context)
    try:
        with node.lock:
            node._stop.set()          # the decoder takes nothing from here on
            node.wake.notify_all()
        node._thread.join(2.0)
        with node.lock:
            for k in range(4):
                stamp = T0 + k * 33_333
                node.newest_image_us = stamp
                node.timings[stamp] = Timing(timing_msg(stamp, provisional=k in (1, 2)))
                node.pending.append((stamp, FRAME_ID, b""))
                node._release()
            assert [q[0] for q in node.queue] == [T0, T0 + 3 * 33_333]
            assert node.provisional_skipped == 2 and not node.pending and not node.timings
            # Nor do their stamps go into the period estimate.
            assert list(node.released_us) == [T0, T0 + 3 * 33_333]
            status = node.taps_status(time.monotonic())
    finally:
        node.close()
        node.destroy_node()
    assert values(status)["provisional_skipped"] == "2"


def test_provisional_frames_at_a_tap_make_it_invalid_not_a_period_off(context, tmp_path):
    # A drop the driver did not count: the camera never sent frame k, and
    # uvc_camera publishes the frames after it a period early, on k's grid
    # point and on, provisional until DROP_CONFIRM_FRAMES of them have shown
    # the drop and the index moves on. Decoded, they put the camera's onset
    # of a tap there a period early, and the tap came out valid, about a
    # period off (a lag of -9.9 ms for the true +20 ms). Left out, the tap
    # goes out invalid (frames missing, which does not count as the camera
    # missing the tap) and the other taps' lag holds.
    taps, imu_t, imu_a, frames = world()
    times = np.array([true_us for true_us, _ in frames])
    lost, early_frames = set(), set()
    for tap in taps[::2]:
        k = int(np.searchsorted(times, tap)) - 1     # the last frame whose middle row is before it
        lost.add(k)
        early_frames.update(range(k + 1, k + 1 + DROP_CONFIRM_FRAMES))
    sent, early = [], {}
    for n, frame in enumerate(frames):
        if n in lost:
            continue
        if n in early_frames:
            early[len(sent)] = -int(round(PERIOD_US))
        sent.append(frame)
    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path), median_min=3)
    h = Harness(context, node)
    camera = "camera:" + FRAME_ID

    def per_tap():
        return [m for m in h.estimates if m.other == camera + " (tap)"]

    try:
        assert h.matched()
        h.feed(sent, imu_t, imu_a, provisional=early)
        assert h.spin_until(lambda: len(per_tap()) >= N_TAPS and node.imu_samples == len(imu_t)
                            and node.csv_rows >= N_TAPS, timeout=30.0), (
            "taps %d, decoded %d of %d images; %s" % (len(per_tap()), node.decoded, node.images,
                                                      progress(node, imu_t)))
        array_msg = node.publish_diagnostics()
    finally:
        h.close()
    assert node.provisional_skipped == len(early) == 4 * DROP_CONFIRM_FRAMES
    assert node.decoded == len(sent) - len(early) and node.decode_dropped == 0
    tap_msgs = per_tap()
    assert len(tap_msgs) == N_TAPS
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for i, (msg, row) in enumerate(zip(tap_msgs, rows)):
        if i % 2 == 0:
            assert not msg.valid and row["lag_us"] == "", (msg.lag_us, row["reason"])
            assert row["reason"].startswith(("camera frame missing at the onset (gap ",
                                             "camera frames missing within +-100 ms of the tap "
                                             "(gap ")), row["reason"]
        else:
            assert msg.valid and -2_000 < msg.lag_us - LAG_US < 8_000, msg.lag_us
    assert node.aligner.no_motion == 0
    head = [m for m in h.estimates if m.other == camera and m.valid]
    assert head and 0 < head[-1].lag_us - LAG_US < 6_000, [m.lag_us for m in head]
    status = by_name(array_msg, DIAG)
    assert values(status)["provisional_skipped"] == str(len(early))
    assert level(status) == OK, status.message


# -- the camera's frame fit -----------------------------------------------------------------------

def stop_decoder(node):
    """Stop the node's decoder thread: what _release queues stays there."""
    with node.lock:
        node._stop.set()
        node.wake.notify_all()
    node._thread.join(2.0)


def first_frame_after(frames, t_us):
    """The number of the first frame (in `frames`) whose true instant is after t_us."""
    return int(np.searchsorted(np.array([true_us for true_us, _ in frames]), t_us, side="right"))


def progress(node, imu_t):
    """What a wait for the taps still lacks, for its assertion message."""
    return "IMU %d of %d, csv rows %d, taps %d valid %d before_fit %d, median %s" % (
        node.imu_samples, len(imu_t), node.csv_rows, node.aligner.taps, node.aligner.valid_taps,
        node.aligner.before_fit, node.median)


def as_in_time(node, k):
    """Run the node's update() every UPDATE_PERIOD_S of frames, as its timer
    does on a live camera. Frames left out are fed far faster than 30 fps,
    and the timer, on the wall clock, would let the IMU's buffer move past
    the taps among them before it measured them."""
    if k % round(tap_calib.UPDATE_PERIOD_S * 1e6 / PERIOD_US) == 0:
        node.update()


def test_frames_count_only_from_the_settled_fit_on(context):
    # Until uvc_camera's frame fit has settled (FrameTiming.fit_settled) its
    # stamps may be up to 2.7 ms off at 30 fps. A frame of an unsettled fit,
    # or of one that restarted, never reaches the decoder: it is counted
    # (frames_before_fit) and only tells the aligner how far the frames have
    # got (one tick for a run of them). A restart is a drop of fit_ready or
    # fit_settled, or the index going back; each ends the settled stretch
    # the taps are judged by, 1 us after the last frame whose FrameTiming
    # said the fit held. A frame without a FrameTiming counts by the stretch
    # its stamp lies in; with no FrameTiming heard at all, by none.
    node = make_node(context)
    log = capture_log(node)
    try:
        stop_decoder(node)
        early = T0 - 30 * 33_333
        with node.lock:
            node.newest_image_us = early + tap_calib.TIMING_WAIT_US
            node.pending.append((early, FRAME_ID, b"x"))
            node._release()
            assert node.frames_before_fit == 1 and list(node.queue) == [
                (early, None, None, None, None)]
            node.queue.clear()
            status = node.taps_status(time.monotonic())
        assert level(status) == WARN
        assert ("waiting for the camera's FrameTiming; taps until then are NOT USED (it settles "
                "130 s or more after uvc_camera starts") in status.message, status.message
        assert values(status)["fit_settled"] == "false"

        stamps = [T0 + k * 33_333 for k in range(7)]
        fits = [dict(fit_ready=False, fit_settled=False, index=0),
                dict(fit_ready=True, fit_settled=False, index=31),
                dict(fit_ready=True, fit_settled=True, index=100),    # settled: stretch 1
                dict(fit_ready=True, fit_settled=True, index=101),
                dict(fit_ready=True, fit_settled=True, index=0),      # went back: stretch 2
                dict(fit_ready=False, fit_settled=False, index=0),    # fit_ready dropped
                dict(fit_ready=True, fit_settled=False, index=1)]
        for stamp, fields in zip(stamps, fits):
            with node.lock:
                node.newest_image_us = stamp
                node.pending.append((stamp, FRAME_ID, b"%d" % stamp))
            node.on_timing(timing_msg(stamp, **fields))
        with node.lock:
            queue = [(q[0], q[2], q[4]) for q in node.queue]
            assert queue == [(stamps[1], None, None),
                             (stamps[2], b"%d" % stamps[2], 1), (stamps[3], b"%d" % stamps[3], 1),
                             (stamps[4], b"%d" % stamps[4], 2),
                             (stamps[6], None, None)]
            assert node.frames_before_fit == 1 + 4
            aligner = node.aligner
            assert [s[:3] for s in aligner.stretches] == [
                [stamps[2], stamps[3] + 1, 1], [stamps[4], stamps[4] + 1, 2]]
            # A tap's window must lie within one stretch.
            assert aligner.settled_over(stamps[2], stamps[3])
            assert not aligner.settled_over(stamps[1], stamps[3])      # begins before it settled
            assert not aligner.settled_over(stamps[2], stamps[3] + 1)  # past its last frame
            assert not aligner.settled_over(stamps[3], stamps[4])      # reaches the index drop
            assert aligner.settled_over(stamps[4], stamps[4])
            assert not aligner.settled_over(stamps[4], stamps[5])      # reaches fit_ready's drop
            assert not aligner.settled_over(stamps[5], stamps[6] + 100_000)
            # Frames that went on without their FrameTiming (lost): by their
            # stamps, once a later frame's FrameTiming has come. One between
            # the last settled frame and the restart (u1) may be the frame the
            # fit restarted at, and is left out. One after the last
            # FrameTiming (u2) waits for its own, or a later one, and after
            # TIMING_WAIT_US of frames is left out (timing_late).
            node.queue.clear()
            node.pending.extend([(stamps[2] + 10_000, FRAME_ID, b"u0"),
                                 (stamps[4] + 10_000, FRAME_ID, b"u1"),
                                 (stamps[6] + 33_333, FRAME_ID, b"u2")])
            node.newest_image_us = stamps[6] + 33_333 + tap_calib.TIMING_WAIT_US - 1
            node._release()
            assert [(q[0], q[2], q[3], q[4]) for q in node.queue] == [
                (stamps[2] + 10_000, b"u0", None, 1), (stamps[4] + 10_000, None, None, None)]
            assert node.frames_before_fit == 6 and len(node.pending) == 1
            node.newest_image_us += 1
            node._release()
            assert [(q[0], q[2], q[3], q[4]) for q in node.queue] == [
                (stamps[2] + 10_000, b"u0", None, 1), (stamps[6] + 33_333, None, None, None)]
            assert node.frames_before_fit == 6 and node.timing_late == 1 and not node.pending
            node.queue.clear()
            status = node.taps_status(time.monotonic())
    finally:
        node.close()
        node.destroy_node()
    assert node.fit.restarts == 2
    warned = log.at("warn")
    assert warned == [
        "the camera's frame fit restarted or stopped holding (its frame index went back from "
        "101 to 0): taps are NOT USED again until it has settled, " + tap_calib.SETTLE_HINT,
        "the camera's frame fit restarted or stopped holding (fit_ready dropped at index 0): "
        "taps are NOT USED again until it has settled, " + tap_calib.SETTLE_HINT]
    settled = [text for text in log.at("info")
               if text.startswith("the camera's frame fit has settled")]
    assert settled == [
        "the camera's frame fit has settled, 3 s after it (re)started: taps count from here",
        "the camera's frame fit has settled, 0 s after it (re)started: taps count from here"]
    # The first FrameTiming says the wait has begun.
    assert log.at("info")[0].startswith(
        "waiting for the camera's frame fit to be ready: taps are NOT USED until it has "
        "settled, 130 s or more after uvc_camera starts")
    v = values(status)
    assert (v["fit_settled"], v["fit_ready"], v["fit_restarts"]) == ("false", "true", "2")
    assert v["frames_before_fit"] == "6" and v["taps_before_fit"] == "0"
    assert v["timing_late"] == "1" and v["taps_withdrawn"] == "0"
    assert level(status) == WARN
    assert ("waiting for the camera's frame fit to settle (FrameTiming.fit_settled): it has run "
            "0 s since it (re)started") in status.message, status.message
    assert "taps until then are NOT USED (it settles 130 s or more" in status.message


def test_taps_before_the_camera_fit_settles_are_not_used(context, tmp_path, monkeypatch):
    # uvc_camera's frame fit settles (FrameTiming.fit_settled) 130 s or more
    # after it starts; until then its stamps may be up to 2.7 ms off at 30
    # fps, which a check good to a few ms can see. Taps before it settles are
    # not measured: invalid, "waiting for the camera's frame fit to settle",
    # logged as NOT USED, counted (taps_before_fit), never in the median, and
    # their frames never reach the decoder. The node says so at start, while
    # it waits (WARN), and when the fit has settled; the taps after that are
    # measured as before.
    taps, imu_t, imu_a, frames = world()
    q = first_frame_after(frames, taps[2] + 150_000)     # the fit's first settled frame
    log = Log()
    monkeypatch.setattr(TapCalib, "get_logger", lambda self: log)
    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path))
    h = Harness(context, node)
    camera = "camera:" + FRAME_ID
    while_waiting = []

    def per_tap():
        return [m for m in h.estimates if m.other == camera + " (tap)"]

    def headline():
        return [m for m in h.estimates if m.other == camera and m.valid]

    def look(k):
        as_in_time(node, k)
        if k == q - 1:
            while_waiting.append(by_name(node.publish_diagnostics(), DIAG))

    try:
        assert h.matched()
        h.feed(frames, imu_t, imu_a, after_frame=look,
               fit=lambda k: dict(fit_ready=True, fit_settled=k >= q, index=k))
        # The median the last tap made valid goes out with it.
        assert h.spin_until(lambda: len(per_tap()) >= N_TAPS and node.imu_samples == len(imu_t)
                            and node.csv_rows >= N_TAPS and headline(), timeout=30.0), (
            "taps %d, decoded %d of %d images; %s" % (len(per_tap()), node.decoded, node.images,
                                                      progress(node, imu_t)))
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    # The frames of the unsettled fit never reached the decoder.
    assert node.frames_before_fit == q and node.decoded == len(frames) - q
    tap_msgs = per_tap()
    assert len(tap_msgs) == N_TAPS
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for i, (msg, row) in enumerate(zip(tap_msgs, rows)):
        if i < 3:
            assert not msg.valid and msg.lag_us == 0.0
            assert row["reason"] == tap_calib.FIT_WAIT_REASON and row["valid"] == "0"
            assert row["lag_us"] == "" and row["camera_onset_us"] == ""
        else:
            assert msg.valid and -2_000 < msg.lag_us - LAG_US < 8_000, (i, msg.lag_us, row)
    assert node.aligner.before_fit == 3
    assert node.aligner.taps == node.aligner.valid_taps == N_TAPS - 3
    head = headline()
    assert 0 < head[-1].lag_us - LAG_US < 6_000, [m.lag_us for m in head]

    info = log.at("info")
    assert any(text.startswith("taps count only once the camera's frame fit has settled "
                               "(FrameTiming.fit_settled), 130 s or more after uvc_camera "
                               "starts") and "NOT USED" in text for text in info), info[:3]
    assert any(text.startswith("waiting for the camera's frame fit to settle "
                               "(FrameTiming.fit_settled): it has run 0 s since it (re)started")
               and "taps are NOT USED until it has settled, 130 s or more" in text
               for text in info)
    assert [text for text in info if text.startswith("the camera's frame fit has settled")] == [
        "the camera's frame fit has settled, %.0f s after it (re)started: taps count from "
        "here" % (q * PERIOD_US / 1e6)]
    not_used = [text for text in info if "NOT USED, " in text]
    assert len(not_used) == 3, not_used
    assert all(": NOT USED, waiting for the camera's frame fit to settle (FrameTiming."
               "fit_settled)" in text for text in not_used), not_used
    assert not log.at("warn"), log.at("warn")

    waiting = while_waiting[0]
    assert level(waiting) == WARN
    assert waiting.message.startswith(
        "waiting for the camera's frame fit to settle (FrameTiming.fit_settled): it has run "
        "%.0f s since it (re)started" % ((q - 1) * PERIOD_US / 1e6)), waiting.message
    assert "taps until then are NOT USED (it settles 130 s or more after uvc_camera starts or " \
        "its fit restarts, with its default fit_window_s 120)" in waiting.message
    assert values(waiting)["fit_settled"] == "false"
    assert values(waiting)["frames_before_fit"] == str(q)

    v = values(status)
    assert level(status) == OK, status.message
    assert (v["fit_settled"], v["fit_ready"], v["fit_restarts"]) == ("true", "true", "0")
    assert v["taps_before_fit"] == "3" and v["frames_before_fit"] == str(q)
    assert v["taps"] == v["valid_taps"] == str(N_TAPS - 3)


def test_a_fit_restart_makes_later_taps_wait_again(context, tmp_path):
    # The camera's fit restarts (more than 30 frames missing, a rate change,
    # the camera reopened: fit_ready drops, the index starts again from 0)
    # and takes 130 s or more to settle again. The taps measured on the
    # settled fit before it stay in the median, but for those whose window
    # ended within withdraw_span_us (2.0 s at 30 fps) before its last
    # settled frame: the frames just before a restart can be off and not
    # provisional (test_a_tap_on_frames_drifting_before_a_restart_is_withdrawn).
    # Those from the restart until it has settled again are not measured (a
    # warning says the wait begins again); after that they are again, on a
    # fresh start of the camera's samples.
    taps, imu_t, imu_a, frames = world()
    r = first_frame_after(frames, taps[2] + 150_000)     # fit_ready drops here
    q = first_frame_after(frames, taps[5] + 150_000)     # and it has settled again here

    def fit(k):
        if k < r:
            return dict(fit_ready=True, fit_settled=True, index=k)
        return dict(fit_ready=k >= r + 30, fit_settled=k >= q, index=k - r)

    path = tmp_path / "taps.csv"
    # Taps 6 and 7 alone make a median.
    node = make_node(context, csv_path=str(path), median_min=2)
    log = capture_log(node)
    h = Harness(context, node)
    camera = "camera:" + FRAME_ID

    def per_tap():
        return [m for m in h.estimates if m.other == camera + " (tap)"]

    def headline():
        return [m for m in h.estimates if m.other == camera and m.valid]

    def done():
        # The median that includes the last tap ends where that tap's window does.
        return (len(per_tap()) >= N_TAPS and node.imu_samples == len(imu_t)
                and node.csv_rows >= N_TAPS and headline()
                and headline()[-1].header.stamp == per_tap()[-1].header.stamp)

    try:
        assert h.matched()
        h.feed(frames, imu_t, imu_a, fit=fit, after_frame=lambda k: as_in_time(node, k))
        assert h.spin_until(done, timeout=30.0), (
            "taps %d, decoded %d of %d images; %s" % (len(per_tap()), node.decoded, node.images,
                                                      progress(node, imu_t)))
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    assert node.frames_before_fit == q - r and node.decoded == len(frames) - (q - r)
    tap_msgs = per_tap()
    assert len(tap_msgs) == N_TAPS
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    # The stretch ends 1 us after its last settled frame, r - 1.
    withdraw_from = (int(round(frames[r - 1][0])) + LAG_US + 1
                     - tap_calib.withdraw_span_us(PERIOD_US))
    in_median = [onset for onset, _ in node.aligner.recent]
    withdrawn = []
    for i, (msg, row) in enumerate(zip(tap_msgs, rows)):
        onset = int(row["imu_onset_us"])
        if 3 <= i < 6:
            assert not msg.valid and row["reason"] == tap_calib.FIT_WAIT_REASON, (i, row)
        elif i < 3 and onset + node.max_lag_us >= withdraw_from:
            # Taken out of the median when the restart came, or, measured
            # after it, not let in (invalid, its lag kept).
            withdrawn.append(i)
            assert -2_000 < float(row["lag_us"]) - LAG_US < 8_000, (i, row)
            assert msg.valid or row["reason"] == tap_calib.WITHDRAWN_REASON, (i, row)
            assert onset not in in_median
        else:
            assert msg.valid and -2_000 < msg.lag_us - LAG_US < 8_000, (i, msg.lag_us, row)
            assert onset in in_median
    assert withdrawn and withdrawn[-1] == 2, withdrawn       # tap 2 ended just before it
    assert node.aligner.before_fit == 3 and node.aligner.withdrawn == len(withdrawn)
    assert node.median["n"] == N_TAPS - 3 - len(withdrawn)
    head = headline()
    assert 0 < head[-1].lag_us - LAG_US < 6_000, [m.lag_us for m in head]
    warned = log.at("warn")
    assert warned[0] == (
        "the camera's frame fit restarted or stopped holding (fit_ready dropped at index 0): "
        "taps are NOT USED again until it has settled, " + tap_calib.SETTLE_HINT)
    # Those measured before the restart came: one warning that names them.
    taken_out = [i for i in withdrawn if tap_msgs[i].valid]
    if taken_out:
        assert len(warned) == 2 and warned[1].startswith(
            "took %d tap%s out of the median (lag " % (
                len(taken_out), "" if len(taken_out) == 1 else "s")), warned
        assert "within 2.0 s before the camera's frame fit restarted" in warned[1]
    else:
        assert len(warned) == 1, warned
    assert len([text for text in log.at("info")
                if text.startswith("the camera's frame fit has settled")]) == 2
    v = values(status)
    assert level(status) == OK, status.message
    assert (v["fit_settled"], v["fit_restarts"], v["taps_before_fit"]) == ("true", "1", "3")
    assert v["taps_withdrawn"] == str(len(withdrawn))


def test_late_frame_timings_never_let_a_restarted_fit_through(context):
    # The FrameTimings can come well after their images (separate queues:
    # best effort depth 10 against reliable depth 100). A frame once went on
    # without its FrameTiming half a second of frames after it, judged by the
    # settled stretches known then; a restart whose FrameTiming was still on
    # its way was not among them, and frames 10-14 of the restarted fit went
    # to the decoder as settled ones. A frame now waits for its FrameTiming,
    # or a later one.
    node = make_node(context)
    try:
        stop_decoder(node)
        stamps = [T0 + k * 33_333 for k in range(50)]
        r = 10      # the fit restarts at frame 10 (fit_ready drops)
        for k in range(r):
            node.on_image(image_msg(stamps[k], b"%d" % k))
            node.on_timing(timing_msg(stamps[k], index=100 + k))
        with node.lock:
            assert [q[4] for q in node.queue] == [1] * r
            node.queue.clear()
        # Frames 10-49 come; their FrameTimings (not ready) 20 frames late.
        for k in range(r, 50):
            node.on_image(image_msg(stamps[k], b"%d" % k))
            if k - 20 >= r:
                node.on_timing(timing_msg(stamps[k - 20], fit_ready=False, fit_settled=False,
                                          index=k - 20 - r))
        with node.lock:
            assert [(int((q[0] - T0) // 33_333), q[4]) for q in node.queue
                    if q[2] is not None] == []
            # Those whose FrameTiming came were left out, the rest wait for theirs.
            assert node.frames_before_fit == 20 and len(node.pending) == 20
            assert node.timing_late == 0
            assert [s[:3] for s in node.aligner.stretches] == [
                [stamps[0], stamps[r - 1] + 1, 1]]
            node.queue.clear()
    finally:
        node.close()
        node.destroy_node()


def test_a_lost_restart_frame_timing_leaves_its_frame_out(context):
    # Frame 10's FrameTiming, the one that would have shown the restart, is
    # lost; frame 11's (not ready) comes in time. The settled stretch once
    # ended at the FrameTiming that showed the restart, frame 11's, and frame
    # 10 went to the decoder as one of the settled fit, with the driver's
    # raw stamp. It ends 1 us after the last frame known to be settled now.
    node = make_node(context)
    try:
        stop_decoder(node)
        stamps = [T0 + k * 33_333 for k in range(30)]
        r = 10
        for k in range(r):
            node.on_image(image_msg(stamps[k], b"%d" % k))
            node.on_timing(timing_msg(stamps[k], index=100 + k))
        with node.lock:
            node.queue.clear()
        for k in range(r, 30):
            node.on_image(image_msg(stamps[k], b"%d" % k))
            if k > r:
                node.on_timing(timing_msg(stamps[k], fit_ready=False, fit_settled=False,
                                          index=k - r))
        with node.lock:
            assert [(int((q[0] - T0) // 33_333), q[4]) for q in node.queue
                    if q[2] is not None] == []
            assert node.frames_before_fit == 20 and not node.pending
            aligner = node.aligner
            assert [s[:3] for s in aligner.stretches] == [[stamps[0], stamps[r - 1] + 1, 1]]
            assert aligner.epoch_at(stamps[r - 1]) == 1 and aligner.epoch_at(stamps[r]) is None
            node.queue.clear()
    finally:
        node.close()
        node.destroy_node()


def test_a_clock_stepped_back_ends_the_stretch_at_once(context):
    # The realtime clock steps back 5 s: the next FrameTiming's stamp lies
    # before the settled stretch began, a restart (led_analysis.FitWatch),
    # and as the fit still holds, a new stretch begins there. The old one
    # ends at that stamp, not 1 us after its last settled frame as for a
    # restart the stamps went on through, so it holds nothing after the
    # step. Nothing is withdrawn either: its frames were not off.
    node = make_node(context)
    try:
        stop_decoder(node)
        stamps = [T0 + k * 33_333 for k in range(10)]
        for k, stamp in enumerate(stamps):
            node.on_timing(timing_msg(stamp, index=100 + k))
        aligner = node.aligner
        with node.lock:
            aligner._count(a_tap(event_us=stamps[-1] - 200_000, lag_us=20_000.0))
        step = stamps[-1] + 33_333 - 5_000_000
        node.on_timing(timing_msg(step, index=110))
        with node.lock:
            assert [s[:3] for s in aligner.stretches] == [[stamps[0], step, 1], [step, None, 2]]
            assert aligner.withdrawn == 0 and len(aligner.recent) == 1
    finally:
        node.close()
        node.destroy_node()
    assert node.fit.restarts == 1
    assert node.fit.reason.startswith("the frames' stamps went back 5.0 s"), node.fit.reason


def test_frame_timings_40_frames_late_through_the_node(context, tmp_path):
    # Every FrameTiming comes 40 frames (1.3 s) after its image; the camera's
    # fit restarts 300 ms before tap 3 and has settled again after tap 5.
    # Frames once went on without their FrameTiming after half a second,
    # judged by what was known of the fit then: 25 frames of the restarted,
    # unsettled fit were decoded and tap 3 was measured VALID on them, and
    # after the new settling the frames of tap 6 had been left out before its
    # stretch was known ("no camera frames within +-100 ms of the tap"). Now
    # each frame waits for its FrameTiming.
    taps, imu_t, imu_a, frames = world()
    r = first_frame_after(frames, taps[3] - 300_000)     # fit_ready drops here
    q = first_frame_after(frames, taps[5] + 150_000)     # and it has settled again here

    def fit(k):
        if k < r:
            return dict(fit_ready=True, fit_settled=True, index=k)
        return dict(fit_ready=k >= r + 30, fit_settled=k >= q, index=k - r)

    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path))
    decoded = []
    add = node.motion.add

    def recording(stamp_us, gray, height, readout_us):
        decoded.append(stamp_us)
        return add(stamp_us, gray, height, readout_us)

    node.motion.add = recording
    h = Harness(context, node)
    camera = "camera:" + FRAME_ID

    def per_tap():
        return [m for m in h.estimates if m.other == camera + " (tap)"]

    try:
        assert h.matched()
        h.feed(frames, imu_t, imu_a, fit=fit, timing_delay=40,
               after_frame=lambda k: as_in_time(node, k))
        assert h.spin_until(lambda: len(per_tap()) >= N_TAPS and node.imu_samples == len(imu_t)
                            and node.csv_rows >= N_TAPS
                            and node.decoded + node.frames_before_fit >= len(frames),
                            timeout=30.0), (
            "taps %d, decoded %d of %d images; %s" % (len(per_tap()), node.decoded, node.images,
                                                      progress(node, imu_t)))
    finally:
        h.close()
    unsettled = {int(round(frames[k][0])) + LAG_US for k in range(r, q)}
    assert sorted(unsettled & set(decoded)) == []
    assert node.decoded == len(frames) - (q - r) and node.frames_before_fit == q - r
    assert node.untimed == 0 and node.decode_dropped == 0
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == N_TAPS
    for i, row in enumerate(rows):
        if i < 3:
            # Measured on settled frames; those just before the restart are
            # taken out of the median (test_a_fit_restart_makes_later_taps_wait_again).
            assert row["valid"] == "1" or row["reason"] == tap_calib.WITHDRAWN_REASON, (i, row)
            assert -2_000 < float(row["lag_us"]) - LAG_US < 8_000, (i, row)
        elif i < 6:
            assert row["reason"] == tap_calib.FIT_WAIT_REASON, (i, row)
        else:
            assert row["valid"] == "1" and -2_000 < float(row["lag_us"]) - LAG_US < 8_000, (
                i, row)
    assert node.timing_late == 0 and node.aligner.before_fit == 3


def test_a_restart_withdraws_the_taps_just_before_it(context, monkeypatch):
    # The frames just before a restart of the camera's fit can be off and
    # not provisional (a falling frame rate; a lasting step in the camera's
    # frame timing), and a tap measured on them reads off by as much. When the
    # fit restarts, the valid taps whose window ended within
    # withdraw_span_us before the stretch's end (1 us after its last settled
    # frame) are taken out of the median, which goes out again, with a
    # warning; one measured there once the restart is known goes out invalid
    # (WITHDRAWN_REASON), its lag logged. Both count in taps_withdrawn; the
    # taps before stay.
    node = make_node(context, median_min=2)
    log = capture_log(node)
    published = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        stop_decoder(node)
        node.alignment_pub = Publisher()
        span = 45 * PERIOD_US + 500_000           # 2.0 s at 30 fps
        node.on_timing(timing_msg(T0, index=0))   # the fit has settled
        last = T0 + 10_000_000                    # the stretch's last settled frame
        node.on_timing(timing_msg(last, index=300))
        aligner = node.aligner
        # Window ends (onset + 100 ms): well before, 1 us before the span,
        # at its start, 1 s before and at the last settled frame itself.
        start = last + 1 - span
        onsets = [last - 4_000_000, start - 100_001, start - 100_000, last - 1_100_000,
                  last - 100_000]
        lags = [23_000.0, 23_400.0, 7_500.0, 8_000.0, 9_000.0]
        with node.lock:
            for onset, lag in zip(onsets, lags):
                aligner._count(a_tap(event_us=onset + 1_000, lag_us=lag))
        node.on_timing(timing_msg(last + 33_333, fit_ready=False, fit_settled=False, index=0))
        with node.lock:
            assert list(aligner.recent) == list(zip(onsets[:2], lags[:2]))
            assert aligner.withdrawn == 3 and aligner.valid_taps == 5
        # The median goes out again at the next update, with its line, once.
        aligner.update = lambda: []
        node.update()
        node.update()
        assert len(published) == 1 and published[0].other == "camera:camera"
        assert published[0].valid and published[0].lag_us == pytest.approx(23_200.0)
        median_lines = [text for text in log.at("info") if "median lag" in text]
        assert len(median_lines) == 1 and "median lag +23.2 ms over the last 2 valid taps" \
            in median_lines[0], median_lines
        warned = log.at("warn")
        assert warned[0].startswith("the camera's frame fit restarted or stopped holding")
        assert warned[1:] == [
            "took 3 taps out of the median (lag +7.5 ms, IMU onset %s; lag +8.0 ms, IMU onset "
            "%s; lag +9.0 ms, IMU onset %s): their windows ended within 2.0 s before the "
            "camera's frame fit restarted, and the frames just before a restart can go out off "
            "without being provisional (a falling frame rate, or a lasting step in the camera's "
            "frame timing: README, Known limits); taps_withdrawn in /diagnostics counts them" % (
                utc_text(onsets[2]), utc_text(onsets[3]), utc_text(onsets[4]))]
        # A tap in that last stretch measured after the restart came: invalid,
        # its lag kept and logged. One before it is measured as ever.
        monkeypatch.setattr(tap_calib.TapAligner, "_measure",
                            lambda self, peak_us, onset_us, *rest: a_tap(
                                event_us=onset_us + 1_000, lag_us=7_000.0))
        with node.lock:
            late = aligner._measure(last, last - 500_000, 5.0, None, None, None, True)
            aligner._count(late)
            early = aligner._measure(last, last - 5_000_000, 5.0, None, None, None, True)
            aligner._count(early)
            assert (late["valid"], late["reason"], late["lag_us"]) == (
                False, tap_calib.WITHDRAWN_REASON, 7_000.0)
            assert early["valid"] and early["reason"] == ""
            assert [onset for onset, _ in aligner.recent] == onsets[:2] + [last - 5_000_000]
            assert aligner.withdrawn == 4 and aligner.taps == 7 and aligner.valid_taps == 6
            status = node.taps_status(time.monotonic())
        aligner.update = lambda: [late]
        node.update()
        assert log.at("info")[-2].endswith(
            ": INVALID: %s (lag +7.0 ms)" % tap_calib.WITHDRAWN_REASON), log.at("info")[-2:]
        assert not published[-2].valid and published[-2].other == "camera:camera (tap)"
    finally:
        node.close()
        node.destroy_node()
    assert values(status)["taps_withdrawn"] == "4"
    assert tap_calib.withdraw_span_us(PERIOD_US) == span


def test_a_tap_on_frames_drifting_before_a_restart_is_withdrawn(context, tmp_path):
    # While the frame rate falls, the frames go out earlier and earlier, not
    # provisional and with fit_settled true, until the fit restarts at the new
    # period (README, Known limits). Here they go out 0.8 ms earlier each
    # over the 30 frames before fit_ready drops, 400 ms after tap 5, and tap
    # 5 was measured VALID some 15 ms early (true: LAG_US plus the detection
    # delay) and stayed in the median. It is taken out now, with every tap
    # whose window ended within withdraw_span_us before the last settled
    # frame; the others stay.
    taps, imu_t, imu_a, frames = world()
    r = first_frame_after(frames, taps[5] + 400_000)     # fit_ready drops here
    drift = {k: -800 * (k - (r - 30)) for k in range(r - 30, r)}

    def fit(k):
        if k < r:
            return dict(fit_ready=True, fit_settled=True, index=k)
        return dict(fit_ready=False, fit_settled=False, index=k - r)

    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path), median_min=3)
    h = Harness(context, node)
    camera = "camera:" + FRAME_ID

    def per_tap():
        return [m for m in h.estimates if m.other == camera + " (tap)"]

    try:
        assert h.matched()
        h.feed(frames, imu_t, imu_a, fit=fit, stamp_error=drift,
               after_frame=lambda k: as_in_time(node, k))
        assert h.spin_until(lambda: len(per_tap()) >= N_TAPS and node.imu_samples == len(imu_t)
                            and node.csv_rows >= N_TAPS, timeout=30.0), (
            "taps %d, decoded %d of %d images; %s" % (len(per_tap()), node.decoded, node.images,
                                                      progress(node, imu_t)))
        node.update()
    finally:
        h.close()
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == N_TAPS
    onsets = [int(row["imu_onset_us"]) for row in rows]
    in_median = [onset for onset, _ in node.aligner.recent]
    # Tap 5 read well off, and is not in the median.
    assert float(rows[5]["lag_us"]) - LAG_US < -5_000, rows[5]
    assert onsets[5] not in in_median, (rows[5], node.aligner.recent)
    # The stretch ends 1 us after frame r - 1 (stamped off by the drift too).
    end = int(round(frames[r - 1][0])) + LAG_US + drift[r - 1] + 1
    kept = [i for i in range(6) if onsets[i] + node.max_lag_us < end - tap_calib.withdraw_span_us(
        PERIOD_US)]
    assert 4 not in kept and kept == list(range(len(kept))) and len(kept) >= 3, kept
    assert in_median == [onsets[i] for i in kept]
    for i in kept:
        assert rows[i]["valid"] == "1" and -2_000 < float(rows[i]["lag_us"]) - LAG_US < 8_000
    for i in (6, 7):
        assert rows[i]["reason"] == tap_calib.FIT_WAIT_REASON, rows[i]
    assert node.aligner.withdrawn == 6 - len(kept)
    assert node.median["n"] == len(kept) and node.median["valid"]
    assert 0 < node.median["lag_us"] - LAG_US < 6_000, node.median


# -- what makes the lag mean something else -------------------------------------------------------

def test_clock_kinds():
    assert (CLOCK_MESH_SYNCED, CLOCK_MESH_CONVERGED, CLOCK_HOST_FIT, CLOCK_MESH_FIT,
            CLOCK_HOST) == (SensorSample.CLOCK_MESH_SYNCED, SensorSample.CLOCK_MESH_CONVERGED,
                            SensorSample.CLOCK_HOST_FIT, SensorSample.CLOCK_MESH_FIT,
                            SensorSample.CLOCK_HOST)
    mesh = (SensorSample.CLOCK_MESH_SYNCED, SensorSample.CLOCK_MESH_CONVERGED,
            SensorSample.CLOCK_MESH_FIT)
    host = (SensorSample.CLOCK_HOST_FIT, SensorSample.CLOCK_HOST)
    assert [clock_kind(c) for c in mesh] == ["mesh"] * 3
    assert [clock_kind(c) for c in host] == ["host"] * 2
    assert clock_kind(SensorSample.CLOCK_UNKNOWN) is None and clock_kind(None) is None
    for c in mesh:
        assert clocks_differ(c, SensorSample.CLOCK_HOST)
    assert not clocks_differ(SensorSample.CLOCK_HOST_FIT, SensorSample.CLOCK_HOST)
    assert not clocks_differ(SensorSample.CLOCK_UNKNOWN, SensorSample.CLOCK_HOST)
    assert not clocks_differ(SensorSample.CLOCK_MESH_FIT, None)      # no FrameTiming yet
    # Certainly two clocks only for an IMU with a mesh child of its own
    # (mesh_clock_port) against the camera: a mesh child IMU and a camera
    # host running bear-mesh-time.service share the mesh's clock.
    certain = tap_calib.clocks_certainly_differ
    assert certain(SensorSample.CLOCK_MESH_FIT, SensorSample.CLOCK_HOST)
    for c in (SensorSample.CLOCK_MESH_SYNCED, SensorSample.CLOCK_MESH_CONVERGED,
              SensorSample.CLOCK_HOST_FIT, SensorSample.CLOCK_HOST, SensorSample.CLOCK_UNKNOWN,
              None):
        assert not certain(c, SensorSample.CLOCK_HOST), c
    assert not certain(SensorSample.CLOCK_MESH_FIT, None)
    assert not certain(SensorSample.CLOCK_MESH_FIT, SensorSample.CLOCK_MESH_SYNCED)


@pytest.mark.parametrize("imu_clock", [CLOCK_MESH_SYNCED, CLOCK_MESH_CONVERGED, CLOCK_MESH_FIT,
                                       CLOCK_HOST_FIT])
def test_an_imu_on_another_clock_than_the_camera_is_flagged(context, imu_clock):
    # With MESH_CLOCK_PORT set, direct_imu stamps on the mesh's clock (4) and
    # leaves the system clock alone, which the camera (5) stays on, and
    # bear-mesh-time.service cannot share that child's port: the lag then
    # includes how far apart the two are and must not go into delay_us
    # (WARN). A mesh child's samples (1, 2) are on the mesh's clock too, but
    # so is the camera host's when bear-mesh-time.service runs there (the
    # README's setup), which the node cannot see: it says so once at info
    # level and in the median's line, shows the clocks at OK, and keeps the
    # delay_us advice. A WARN there stayed for the whole run of a correct
    # setup. An IMU on its host's clock (3) is the camera's own clock.
    node = make_node(context)
    log = capture_log(node)
    try:
        node.on_timing(timing_msg(T0))
        node.on_sample(sample_msg(T0, G, clock=imu_clock))
        with node.lock:
            node.delay_us = DELAY_US          # as a decoded frame's FrameTiming sets it
            node.last_image_mono = time.monotonic()    # as if frames came: no "no frames" WARN
        node.aligner.update = lambda: [a_tap()]
        node.aligner.median = lambda now_us=None: dict(A_MEDIAN)
        node.update()
        node.aligner.update = lambda: [a_tap(T0 + 4_000_000)]
        node.update()
        with node.lock:
            status = node.taps_status(time.monotonic())
    finally:
        node.close()
        node.destroy_node()
    median_lines = [text for text in log.at("info") if "median lag" in text]
    assert len(median_lines) == 2
    v = values(status)
    assert v["imu_clock"] == str(imu_clock) and v["camera_clock"] == str(SensorSample.CLOCK_HOST)
    noted = [text for text in log.at("info") if "mesh's clock" in text]
    if imu_clock == SensorSample.CLOCK_HOST_FIT:
        assert not any("clock" in text for text in log.at("warn")), log.at("warn")
        assert not noted
        assert "would line them up" in median_lines[-1] and "note that" not in median_lines[-1]
        assert level(status) == OK and "clock" not in status.message, status.message
        assert v["clocks"] == "IMU 3, camera 5: both a host's realtime clock"
        return
    if imu_clock != SensorSample.CLOCK_MESH_FIT:
        assert not any("clock" in text for text in log.at("warn")), log.at("warn")
        assert len(noted) == 1, noted                    # once, not per update
        assert "every lag here includes how far that host's clock is from the mesh" in noted[0]
        assert "bear-mesh-time.service" in noted[0] and "cannot tell" in noted[0]
        for line in median_lines:
            assert "would line them up" in line
            assert ("note that the IMU is stamped on clock %d (the mesh's), the camera on clock "
                    "5 (its host's realtime clock): the lag also includes how far that host's "
                    "clock is from the mesh" % imu_clock) in line
            assert "do NOT fold" not in line
        assert level(status) == OK and "clock" not in status.message, status.message
        assert v["clocks"] == (
            "IMU %d, camera 5: one the mesh's, one a host's, apart by that host's offset "
            "from the mesh (tens of us with bear-mesh-time.service)" % imu_clock)
        return
    assert not noted
    warned = [text for text in log.at("warn") if "mesh's clock" in text]
    assert len(warned) == 1, log.at("warn")              # once, not per update
    assert "Do NOT fold it into delay_us" in warned[0]
    assert "bear-mesh-time.service" in warned[0] and "mesh_clock_port" in warned[0]
    for line in median_lines:
        assert "the IMU is stamped on clock 4 (the mesh's), the camera on clock 5" in line
        assert "includes the offset between those two clocks, so do NOT fold it into " \
            "delay_us" in line
        assert "would line them up" not in line and "note that" not in line
    assert level(status) == WARN
    assert "clock 4 (the mesh's)" in status.message
    assert "the lag includes their offset" in status.message
    assert v["clocks"] == "IMU 4, camera 5: two clocks (mesh_clock_port), the lag includes " \
        "their offset"


@pytest.mark.parametrize("exposure_us, known, flagged", [
    (2_000.0, True, None),
    (5_000.0, True, None),
    (30_000.0, True, "frames exposed 30.0 ms (over 5 ms)"),
    (10_000.0, False, "the exposure is unknown (auto exposure, not reported)"),
])
def test_a_long_or_unknown_exposure_is_flagged(context, tmp_path, exposure_us, known, flagged):
    # A row integrates its whole exposure and is stamped at its middle: under
    # a long one a hard tap's onset reads early by up to half of it, a gentle
    # one's later (test_tap_analysis), so the median's delay_us advice would
    # mislead. Short and known: the advice stands.
    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path))
    log = capture_log(node)
    try:
        for k in range(5):
            node.on_timing(timing_msg(T0 + k * 33_333, exposure_us=exposure_us,
                                      exposure_known=known))
        node.on_sample(sample_msg(T0, G))
        with node.lock:
            node.delay_us = DELAY_US          # as a decoded frame's FrameTiming sets it
        node.aligner.update = lambda: [a_tap()]
        node.aligner.median = lambda now_us=None: dict(A_MEDIAN)
        node.update()
        node.update()
        with node.lock:
            status = node.taps_status(time.monotonic())
    finally:
        node.close()
        node.destroy_node()
    median_line = [text for text in log.at("info") if "median lag" in text][-1]
    warned = [text for text in log.at("warn") if "frames are exposed" in text]
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["exposure_known"] == ("1" if known else "0")
    assert rows[0]["exposure_us"] == ("%.1f" % exposure_us if known else "")
    if flagged is None:
        # (WARN all the same: no frames came, only their FrameTimings.)
        assert not warned and "exposure" not in status.message, status.message
        assert "frames exposed %.1f ms" % (exposure_us / 1e3) in median_line
        assert "would line them up" in median_line
        return
    assert len(warned) == 1
    assert "reads EARLY by up to half the exposure" in warned[0]
    assert "exposure_us, 2000 us by default" in warned[0]
    assert ("%.1f ms (median)" % (exposure_us / 1e3) in warned[0]) == known
    assert flagged + ": a hard tap's onset reads early by up to half of it" in median_line
    assert "would line them up" not in median_line
    assert level(status) == WARN and flagged in status.message
    assert values(status)["exposure_known"] == ("true" if known else "false")


def test_a_failed_csv_write_ends_the_file_not_the_node(context, tmp_path):
    # A full disk (or a stick pulled out) under csv_path: the write raised out
    # of the update() timer, then out of rclpy.spin, and the node died with
    # its taps and median. The file is given up instead; the taps go on.
    path = tmp_path / "taps.csv"
    node = make_node(context, csv_path=str(path))
    log = capture_log(node)

    class FullDisk:
        def __init__(self, handle):
            self.handle = handle

        def write(self, text):
            return self.handle.write(text)

        def flush(self):
            raise OSError(errno.ENOSPC, "No space left on device")

        def close(self):
            self.handle.close()
            raise OSError(errno.ENOSPC, "No space left on device")

    taps = iter([[a_tap(T0 + 3_000_000)], [a_tap(T0 + 4_000_000)], [a_tap(T0 + 5_000_000)]])
    node.aligner.update = lambda: next(taps, [])
    try:
        node.update()                         # written
        assert node.csv_rows == 1
        node.csv_file = FullDisk(node.csv_file)
        node.csv_writer = csv.writer(node.csv_file)
        node.update()                         # fails: given up, logged
        node.update()                         # and the node goes on
        with node.lock:
            status = node.taps_status(time.monotonic())
    finally:
        node.close()
        node.destroy_node()
    assert node.csv_file is None and node.csv_writer is None
    assert node.last_tap["event_us"] == T0 + 5_000_000
    errors = log.at("error")
    assert len(errors) == 1 and errors[0].startswith("writing %s failed, no more rows" % path)
    v = values(status)
    assert v["csv_rows"] == "1" and "No space left on device" in v["csv_error"]
    assert level(status) == WARN and "csv given up (OSError: " in status.message
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and rows[0]["event_us"] == str(T0 + 3_000_000)


def test_the_tap_launch_sets_a_short_manual_exposure():
    # The launch file starts the camera with a manual 2 ms exposure (the
    # config's default is auto, 10 to 30 ms indoors, under which a hard tap
    # reads several ms early); exposure_us overrides it.
    path = (Path(__file__).resolve().parents[2] / "bear_ptp_bringup" / "launch"
            / "camera_tap_calib.launch.py")
    if not path.exists():
        pytest.skip("no source tree next to this package: %s" % path)
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node as LaunchNode
    from launch_ros.utilities import evaluate_parameters
    spec = importlib.util.spec_from_file_location("camera_tap_calib_launch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    launch_context = LaunchContext()
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.visit(launch_context)
    assert launch_context.launch_configurations["exposure_us"] == "2000"
    camera = [e for e in description.entities
              if isinstance(e, LaunchNode) and e.node_executable == "uvc_camera"]
    assert len(camera) == 1
    # Node keeps its parameters private; evaluated as launch would, the
    # override follows the yaml, so it wins over the yaml's auto exposure.
    evaluated = evaluate_parameters(launch_context, camera[0]._Node__parameters)
    assert evaluated[-1]["exposure_us"] == 2_000.0


# -- configuration and lifecycle ------------------------------------------------------------------

def test_refuses_sim_time(context):
    with pytest.raises(SimTimeRefused):
        make_node(context, use_sim_time=True)


@pytest.mark.parametrize("params", [
    {"reduce": 3}, {"bands": 0}, {"max_lag_ms": 0}, {"median_min": 11},
    {"median_n": 0}, {"threshold": 0.0}, {"z_threshold": -1.0}, {"readout_us": -5.0},
    {"reference": "direct_imu"}, {"max_lag_ms": "soon"},
])
def test_bad_parameters_are_refused(context, params):
    with pytest.raises(ValueError):
        make_node(context, **params)


def test_numbers_may_be_written_as_either_type(context):
    node = make_node(context, max_lag_ms=50, readout_us=30000, reduce=2.0, z_threshold=8)
    try:
        assert node.max_lag_us == 50_000 and node.readout_param_us == 30_000.0
        assert node.reduce == 2 and node.aligner.z_threshold == 8.0
    finally:
        node.close()
        node.destroy_node()


def test_an_unwritable_csv_path_is_refused(context, tmp_path):
    with pytest.raises(ValueError, match="csv_path"):
        make_node(context, csv_path=str(tmp_path / "missing" / "taps.csv"))


def test_close_stops_the_decoder_and_is_idempotent(context):
    node = make_node(context)
    assert node._thread.is_alive()
    node.close()
    assert not node._thread.is_alive()
    node.close()
    assert node.publish_diagnostics() is None
    node.update()                  # a timer firing after close does nothing
    node.destroy_node()


def test_main_reports_a_bad_parameter_and_exits_1(monkeypatch):
    # The default context, kept off the default domain.
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain_id()))
    assert tap_calib.main(["--ros-args", "-p", "reduce:=3"]) == 1


def test_helpers():
    assert stream_id("direct_imu", 0, 1) == REFERENCE
    assert utc_text(1_790_000_000_123_456) == "2026-09-21T14:13:20.123456Z"
    assert utc_text(0) == "1970-01-01T00:00:00.000000Z"

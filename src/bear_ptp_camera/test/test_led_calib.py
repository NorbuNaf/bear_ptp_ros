"""The camera_led_calib node under ROS, fed a synthetic camera and LED.

A test node publishes what uvc_camera and led_sync would: CompressedImage
frames of synth.RollingShutterCamera (the ELP's MJPEG), their FrameTiming
with the same header, and led_sync's SensorSample per edge, in the order
they would arrive (an edge right away, a frame some tens of milliseconds
after its exposure). The node's AlignmentEstimate must report the camera's
true delay, and its /diagnostics what it did. The stamps are made with
delay_us 0 while the camera's true delay is D_TRUE, so the stamps are late by
exactly D_TRUE. Their FrameTimings say the camera's frame-period fit is
ready and settled (fit_ready, fit_settled), except in the tests of that
wait, which run the camera node's real fit (timing.FrameClock, fed the
driver's sequence) on uvcvideo-like driver stamps and pass on what it says.

Every test runs on a private context and its own domain, so a node running
on this machine (or another test process) cannot leak into it. No camera or
GPIO hardware is involved.

Needs the workspace sourced (rclpy, bear_ptp_msgs importable); skipped
otherwise so the pure tests still run anywhere. Skipped by a mark, never by
raising at import: the launch_testing pytest plugin imports every test file
in this directory while collecting any one of them, so a module-level
importorskip here would skip the pure tests in the files next to it too.
"""

import array
import csv
import os
import random
import signal
import threading
import time

import numpy as np
import pytest

from bear_ptp_camera import jpeg
from bear_ptp_camera.led_analysis import BETWEEN_FRAMES, IMPRECISE
from bear_ptp_camera.synth import RollingShutterCamera
from bear_ptp_camera.timing import FrameClock, frame_stamp_us

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    from bear_ptp_camera import led_calib
    from bear_ptp_camera.common import SimTimeRefused
    from bear_ptp_camera.led_calib import LedCalib, decode_profile
    from bear_ptp_msgs.msg import AlignmentEstimate, FrameTiming, SensorSample
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import CompressedImage
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

DIAG = "camera_led_calib: calibration"
T0 = 1_791_234_567_000_000
PERIOD_US = 1e6 / 30
WIDTH, HEIGHT = 96, 270
READOUT_US = 30_000.0
EXPOSURE_US = 1000.0
D_TRUE = 5_000            # the camera's true delay: the stamps (made with 0) are this late
ARRIVAL_US = 40_000       # a frame reaches the node this long after its exposure
TOPICS = dict(image_topic="/test_led/camera/image_raw", timing_topic="/test_led/camera/timing",
              edges_topic="/test_led/led_sync/edges", alignment_topic="/test_led/alignment")
OK, WARN, ERROR = 0, 1, 2


def domain_id():
    return random.Random(os.getpid() + 41).randint(1, 101)


@pytest.fixture
def context():
    # A private context on its own domain (see the module docstring).
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


def make_node(context, decoder=None, **params):
    for name, value in TOPICS.items():
        params.setdefault(name, value)
    params.setdefault("report_period_s", 100.0)     # reports are asked for by the tests
    # None: the node's own default.
    overrides = [Parameter(name, value=value) for name, value in params.items()
                 if value is not None]
    return LedCalib(decoder=decoder, context=context, parameter_overrides=overrides)


# -- what uvc_camera and led_sync would publish ---------------------------------------------------

def set_time(t, us):
    t.sec, t.nanosec = us // 1_000_000, (us % 1_000_000) * 1000


def edge_msg(stamp_us, on, precise=True, seq=1):
    msg = SensorSample()
    set_time(msg.header.stamp, stamp_us)
    msg.header.frame_id = "led_sync"
    msg.source, msg.node, msg.addr, msg.report = "led_sync", 0, 0, 0
    msg.label = "LED"
    msg.values = [1.0 if on else 0.0]
    msg.raw = [1 if on else 0]
    msg.seq = seq
    msg.status = 0 if precise else 1
    msg.clock = SensorSample.CLOCK_HOST
    set_time(msg.received, stamp_us + 10)
    return msg


def touch_msg(stamp_us, on, counter, node=2, clock=None):
    """A touch edge as mesh_bridge publishes it (the firmware's report
    0x83 on GP27): values [level after the edge, edge counter], unit "",
    status 0, on the mesh's clock (CLOCK_MESH_CONVERGED by default). The
    counter goes out as int16 on the wire, so above 32767 it reads
    negative."""
    msg = SensorSample()
    set_time(msg.header.stamp, stamp_us)
    msg.header.frame_id = "bear_ptp/node%d" % node
    msg.source, msg.node, msg.addr, msg.report = "bear_ptp", node, 4, 131
    msg.label = "Touch edge"
    raw = counter - 65536 if counter > 32767 else counter
    msg.values = [1.0 if on else 0.0, float(raw)]
    msg.raw = [1 if on else 0, raw]
    msg.raw_scale = 1.0
    msg.status = 0
    msg.clock = SensorSample.CLOCK_MESH_CONVERGED if clock is None else clock
    set_time(msg.received, stamp_us + 30_000)
    return msg


def imu_msg(stamp_us, node=2, report=128, clock=None):
    """An accelerometer sample of the same node, on the same topic."""
    msg = SensorSample()
    set_time(msg.header.stamp, stamp_us)
    msg.header.frame_id = "bear_ptp/node%d" % node
    msg.source, msg.node, msg.addr, msg.report = "bear_ptp", node, 4, report
    msg.label = "MPU6050 accel"
    msg.unit = "m/s^2"
    msg.values = [0.3, -0.1, 9.81]
    msg.status = 0
    msg.clock = SensorSample.CLOCK_MESH_CONVERGED if clock is None else clock
    return msg


def frame_msgs(stamp_us, data, k, delay_us=0.0, frame_id="test_cam", fmt="jpeg",
               height=HEIGHT, index=None, fit_ready=True, period_us=PERIOD_US,
               fit_settled=None, provisional=False):
    """fit_settled None: as fit_ready (the camera's fit settled once ready)."""
    image = CompressedImage(format=fmt, data=array.array("B", data))
    set_time(image.header.stamp, stamp_us)
    image.header.frame_id = frame_id
    timing = FrameTiming()
    # The same header, as uvc_camera sends it; a copy, not the same object
    # (a message keeps the object it is given, and a test may change one).
    set_time(timing.header.stamp, stamp_us)
    timing.header.frame_id = frame_id
    timing.sequence = k
    timing.index = k if index is None else index
    timing.fit_ready = fit_ready
    timing.fit_settled = fit_ready if fit_settled is None else fit_settled
    timing.provisional = provisional
    timing.period_us = float(period_us)
    timing.width = WIDTH
    timing.height = height
    timing.delay_us = float(delay_us)
    timing.exposure_us = EXPOSURE_US
    timing.exposure_known = True
    timing.readout_us = 0.0
    timing.clock = SensorSample.CLOCK_HOST
    return image, timing


class Scene:
    """A synthetic camera filming led_sync's LED, and the messages it makes,
    in the order they would arrive: (arrival_us, kind, message(s))."""

    def __init__(self, n_edges=16, seed=3, spacing_us=280_000, jitter_us=40_000,
                 imprecise=(), late_edges_us=0, delay_used=0.0, fit=None, edge_maker=None):
        """fit: k -> (FrameTiming index, fit_ready, fit_settled) of frame k;
        default (k, True, True). edge_maker: (i, t_us, on) -> (arrival_us,
        SensorSample) for edge i, the LED's true instant t_us (on the
        camera's clock); default led_sync's message, 1 ms after."""
        rng = random.Random(seed)
        t, on, self.edges = T0 + 200_000, False, []
        for _ in range(n_edges):
            t += spacing_us + rng.randint(0, jitter_us)
            on = not on
            self.edges.append((t, on))
        self.camera = RollingShutterCamera(
            width=WIDTH, height=HEIGHT, period_us=PERIOD_US, readout_us=READOUT_US,
            exposure_us=EXPOSURE_US, first_frame_us=T0, led_edges=self.edges, seed=seed)
        events = []
        for i, (t_e, on) in enumerate(self.edges):
            if edge_maker is not None:
                arrival, msg = edge_maker(i, t_e, on)
                events.append((arrival, "edge", msg))
                continue
            events.append((t_e + 1_000 + late_edges_us, "edge",
                           edge_msg(t_e, on, precise=i not in imprecise, seq=i + 1)))
        last = self.edges[-1][0] + 400_000
        self.frames = 0
        for k in range(int((last - T0) / PERIOD_US)):
            true_us = self.camera.frame_time_us(k)
            stamp = int(round(true_us + D_TRUE - delay_used))
            index, ready, settled = fit(k) if fit else (k, True, True)
            events.append((int(true_us) + ARRIVAL_US, "frame",
                           frame_msgs(stamp, self.camera.jpeg(k), k, delay_used, index=index,
                                      fit_ready=ready, fit_settled=settled)))
            self.frames += 1
        events.sort(key=lambda event: event[0])
        self.events = events


class Harness:
    def __init__(self, context, node):
        self.node = node
        self.peer = rclpy.create_node("led_calib_peer", context=context)
        self.image_pub = self.peer.create_publisher(
            CompressedImage, TOPICS["image_topic"] + "/compressed", 10)
        self.timing_pub = self.peer.create_publisher(FrameTiming, TOPICS["timing_topic"], 100)
        self.edge_pub = self.peer.create_publisher(SensorSample, TOPICS["edges_topic"], 100)
        self.estimates = []
        self.peer.create_subscription(AlignmentEstimate, TOPICS["alignment_topic"],
                                      self.estimates.append, 10)
        self.diagnostics = []
        self.peer.create_subscription(DiagnosticArray, "/diagnostics",
                                      self.diagnostics.append, 100)
        self.executor = SingleThreadedExecutor(context=context)
        self.executor.add_node(node)
        self.executor.add_node(self.peer)

    def spin_until(self, predicate, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)
        return predicate()

    def matched(self):
        return self.spin_until(lambda: (
            self.image_pub.get_subscription_count() >= 1
            and self.timing_pub.get_subscription_count() >= 1
            and self.edge_pub.get_subscription_count() >= 1
            and self.node.alignment_pub.get_subscription_count() >= 1))

    def play(self, scene, timing_first=True):
        """Publish the scene's messages one by one, each once the node has
        the previous one (the image subscription is best effort)."""
        node = self.node
        for i, (_, kind, msg) in enumerate(scene.events):
            if kind == "edge":
                before = node.edges
                self.edge_pub.publish(msg)
                assert self.spin_until(lambda: node.edges > before), "edge %d lost" % i
                continue
            image, timing = msg
            images, timings = node.images, node.timings
            first, second = (timing, image) if (timing_first and i % 2) else (image, timing)
            for m in (first, second):
                (self.timing_pub if m is timing else self.image_pub).publish(m)
            assert self.spin_until(lambda: node.images > images and node.timings > timings), \
                "frame %d lost" % i

    def settle(self, timeout=20.0):
        """Wait until the worker has decoded everything and measured every edge."""
        node = self.node

        def idle():
            with node.lock:
                return (node._jobs.qsize() == 0 and node._queued_decodes == 0
                        and node.calibrator.pending == 0)
        assert self.spin_until(idle, timeout)

    def close(self):
        self.node.close()
        self.node.destroy_node()
        self.peer.destroy_node()


def by_name(array_msg, name):
    found = [s for s in array_msg.status if s.name == name]
    assert found, "no diagnostic %r in %s" % (name, [s.name for s in array_msg.status])
    return found[0]


def values(status):
    return {kv.key: kv.value for kv in status.values}


def level(status):
    return status.level[0] if isinstance(status.level, bytes) else status.level


# -- end to end ----------------------------------------------------------------------------------

def test_measures_the_delay_from_published_frames_and_edges(context, tmp_path):
    scene = Scene(imprecise={5})
    path = tmp_path / "edges.csv"
    node = make_node(context, min_edges=8, max_lag_ms=100.0, report_period_s=0.3,
                     csv_path=str(path))
    h = Harness(context, node)
    try:
        assert h.matched()
        h.play(scene)
        h.settle()
        # The report timer publishes the estimate.
        assert h.spin_until(lambda: any(e.valid for e in h.estimates), timeout=5.0)
        estimate = [e for e in h.estimates if e.valid][-1]
        result = node.calibrator.result()
        array_msg = node.publish_diagnostics()
        assert h.spin_until(lambda: any(
            s.name == DIAG for a in h.diagnostics for s in a.status))
    finally:
        h.close()

    assert result["valid"], result
    assert abs(result["delay_us"] - D_TRUE) <= 20, result
    assert result["row_time_us"] == pytest.approx(READOUT_US / (HEIGHT - 1), rel=0.01)
    assert result["delay_used_us"] == 0.0
    assert result["skipped"][IMPRECISE] == 1
    assert result["n"] + result["outliers"] + sum(result["skipped"].values()) == 16

    assert estimate.reference == "led_sync:0:0"
    assert estimate.other == "camera:test_cam"
    assert estimate.lag_us == pytest.approx(D_TRUE, abs=20)     # stamps late by D_TRUE
    assert estimate.correlation > 0.999
    assert estimate.other_samples == result["n"] >= 8
    assert estimate.reference_samples == 15                     # precise edges taken
    assert estimate.window_s == pytest.approx(
        (result["last_edge_us"] - result["first_edge_us"]) / 1e6)
    assert estimate.header.stamp.sec * 1_000_000 + estimate.header.stamp.nanosec // 1000 == \
        result["last_edge_us"]

    # Only frames near an edge were decoded: within 100 ms of one, ~7 a precise edge.
    status = by_name(array_msg, DIAG)
    v = values(status)
    assert level(status) == OK, status.message
    assert "delay" in status.message
    assert int(v["frames"]) == scene.frames
    assert int(v["edges"]) == 16 and int(v["imprecise"]) == 1
    decoded = int(v["decoded"])
    assert 15 * 5 <= decoded <= 15 * 8 < scene.frames
    assert v["decode_errors"] == "0" and v["unpaired_images"] == "0"
    assert float(v["delay_us"]) == pytest.approx(result["delay_us"], rel=1e-5)
    assert v["skipped: " + IMPRECISE] == "1"

    # One csv line per measured edge.
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == int(v["measured"]) >= result["n"]
    measured = {m.edge_us: m for m in node.calibrator.measurements}
    for row in rows:
        m = measured[int(row["edge_us"])]
        assert int(row["frame_stamp_us"]) == m.frame_stamp_us
        assert float(row["y_us"]) == pytest.approx(m.y_us, abs=1e-3)
        assert float(row["row"]) == pytest.approx(m.row, abs=1e-4)
        assert row["rising"] == str(int(m.rising))


def test_edges_arriving_after_their_frames_still_find_them(context):
    # The edges come 0.6 s late (another host, a slow link): the frames
    # around each are already in, undecoded, and wait in the ring.
    scene = Scene(n_edges=10, late_edges_us=600_000, seed=4)
    node = make_node(context, min_edges=6, max_lag_ms=100.0)
    h = Harness(context, node)
    try:
        assert h.matched()
        h.play(scene)
        h.settle()
        msg, result = node.report()
    finally:
        h.close()
    assert result["n"] >= 6, result
    assert result["valid"]
    assert abs(result["delay_us"] - D_TRUE) <= 30
    assert msg.valid and msg.lag_us == pytest.approx(D_TRUE, abs=30)


def test_report_before_anything_arrived(context):
    node = make_node(context)
    h = Harness(context, node)
    try:
        assert h.matched()
        msg, result = node.report()
        assert h.spin_until(lambda: h.estimates)
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    assert not msg.valid and msg.lag_us == 0.0 and msg.other_samples == 0
    assert msg.reference == "led_sync:0:0" and msg.other == "camera:camera"
    assert not h.estimates[0].valid
    assert result["reason"] == "waiting for the camera's FrameTiming"
    assert level(status) == WARN
    assert status.message == "waiting for the camera's FrameTiming"


# -- pairing, decoding, counting (callbacks driven directly) -------------------------------------

def jpeg_frame(k=0):
    cam = RollingShutterCamera(width=WIDTH, height=HEIGHT, readout_us=READOUT_US,
                               first_frame_us=T0)
    return cam.jpeg(k)


def test_images_and_timings_pair_by_exact_stamp(context, monkeypatch):
    monkeypatch.setattr(led_calib, "UNPAIRED_IMAGES_MAX", 3)
    monkeypatch.setattr(led_calib, "UNPAIRED_TIMINGS_MAX", 3)
    data = jpeg_frame()
    node = make_node(context)
    try:
        image, timing = frame_msgs(T0, data, 0)
        node.on_timing(timing)
        node.on_image(image)
        assert node.frames == 1
        # Images whose timing never comes, and the reverse: kept a while, then counted.
        for i in range(1, 6):
            node.on_image(frame_msgs(T0 + i * 33_333, data, i)[0])
        for i in range(6, 11):
            node.on_timing(frame_msgs(T0 + i * 33_333, data, i)[1])
        assert node.unpaired_images == 2 and node.unpaired_timings == 2
        assert node.frames == 1
        # A stamp one microsecond off is another frame.
        image, timing = frame_msgs(T0 + 500_000, data, 20)
        set_time(timing.header.stamp, T0 + 500_001)
        node.on_image(image)
        node.on_timing(timing)
        assert node.frames == 1
        # Not JPEG: counted, never paired.
        image, timing = frame_msgs(T0 + 600_000, data, 21, fmt="png")
        node.on_image(image)
        node.on_timing(timing)
        assert node.not_jpeg == 1 and node.frames == 1
        # The frame id comes from the frames.
        assert node.other() == "camera:test_cam"
    finally:
        node.close()
        node.destroy_node()


@pytest.mark.parametrize("half, expected", [("image", "no FrameTiming"),
                                            ("timing", "no images"),
                                            (None, "no frames")])
def test_diagnostics_say_which_half_of_the_frames_is_missing(context, half, expected):
    data = jpeg_frame()
    node = make_node(context)
    try:
        image, timing = frame_msgs(T0, data, 0)
        if half == "image":
            node.on_image(image)
        elif half == "timing":
            node.on_timing(timing)
        status = node.calibration_status(node.now_us() + 10_000_000)
    finally:
        node.close()
        node.destroy_node()
    assert level(status) == WARN
    assert expected in status.message


class SpyDecoder:
    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = set(fail_on)
        self.lock = threading.Lock()

    def __call__(self, data, reduce, gamma):
        with self.lock:
            self.calls.append((len(data), reduce, gamma))
        if len(self.calls) in self.fail_on:
            raise OSError("broken data stream")
        return decode_profile(data, reduce, gamma)


def wait(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    return predicate()


def test_only_frames_near_a_precise_edge_are_decoded(context):
    spy = SpyDecoder()
    data = jpeg_frame()
    node = make_node(context, spy, max_lag_ms=50.0, reduce=2, gamma=2.0)
    try:
        # Frames 0..29 (1 s); a precise edge at frame 10's key, an imprecise
        # one at frame 25's: only frames within 50 ms of the first are decoded.
        # Frame 0 first: it tells the node the camera's fit has settled.
        for m in frame_msgs(T0, data, 0):
            (node.on_image if isinstance(m, CompressedImage) else node.on_timing)(m)
        node.on_edge(edge_msg(T0 + 10 * 33_333, True))
        node.on_edge(edge_msg(T0 + 25 * 33_333, False, precise=False))
        for k in range(1, 30):
            image, timing = frame_msgs(T0 + k * 33_333, data, k)
            node.on_image(image)
            node.on_timing(timing)
        assert wait(lambda: node._jobs.qsize() == 0 and node.calibrator.pending == 0)
        assert wait(lambda: node.decoded == 3)
        assert len(spy.calls) == 3                  # frames 9, 10, 11
        assert all(c[1:] == (2, 2.0) for c in spy.calls)
        assert node.imprecise == 1 and node.edges == 2
        # Three frames, all lit the same: no step to measure (not enough
        # frames on either side, or no change).
        assert sum(node.calibrator.result()["skipped"].values()) == 2
    finally:
        node.close()
        node.destroy_node()


def test_a_frame_that_cannot_be_decoded_is_counted_and_the_worker_goes_on(context):
    spy = SpyDecoder(fail_on={2})
    data = jpeg_frame()
    node = make_node(context, spy, max_lag_ms=100.0)
    try:
        for m in frame_msgs(T0, data, 0):
            (node.on_image if isinstance(m, CompressedImage) else node.on_timing)(m)
        node.on_edge(edge_msg(T0 + 10 * 33_333, True))
        for k in range(1, 20):
            image, timing = frame_msgs(T0 + k * 33_333, data, k)
            node.on_image(image)
            node.on_timing(timing)
        # And a frame whose rows do not match its FrameTiming's height.
        image, timing = frame_msgs(T0 + 11 * 33_333 + 5, data, 99, height=HEIGHT + 50)
        node.on_image(image)
        node.on_timing(timing)
        assert wait(lambda: node._jobs.qsize() == 0 and node.calibrator.pending == 0)
        assert wait(lambda: node.decode_errors == 2)
        assert node.decoded == len(spy.calls) - 2
        status = node.calibration_status(node.now_us())
        v = values(status)
        assert v["decode_errors"] == "2"
        assert "frame" in v["last_error"]
    finally:
        node.close()
        node.destroy_node()


def test_malformed_edges_are_counted(context):
    node = make_node(context)
    try:
        msg = edge_msg(T0, True)
        msg.values = []
        node.on_edge(msg)
        assert node.malformed == 1 and node.edges == 0
        other = edge_msg(T0 + 1, True)
        other.source, other.node, other.report = "led_sync", 2, 7
        node.on_edge(other)
        assert node.reference == "led_sync:2:7"
    finally:
        node.close()
        node.destroy_node()


def test_describe_a_valid_result(context):
    node = make_node(context)
    try:
        result = node.calibrator.result()
        result.update(delay_us=-15_987.4, delay_used_us=-16_000.0, lag_us=12.6,
                      row_time_us=-30.21, readout_us=32_596.6, rising_delay_us=-15_970.0,
                      falling_delay_us=-16_004.8, residual_rms_us=6.2, r_squared=0.99999,
                      n=40, n_rising=20, n_falling=20, outliers=1, exposure_us=1000.0,
                      exposure_known=False, measured_exposure_us=1012.0, valid=True,
                      reason="", skipped={BETWEEN_FRAMES: 3, IMPRECISE: 1})
        line = node.describe(result)
    finally:
        node.close()
        node.destroy_node()
    # The camera node's parameters are read-only: the line says where the
    # values go, not to set them on the running node.
    assert "put delay_us: -15987 in camera.yaml (uvc_camera) and restart it" in line
    assert "set delay_us" not in line and "set readout_us" not in line
    assert "12.6 us late" in line
    assert "bottom row first" in line and "put readout_us: 32597 there too" in line
    assert "between frames 3" in line and "imprecise 1" in line
    assert "(guessed)" in line


# -- the camera's frame-period fit: measuring only once it has settled ---------------------------

URB_US = 4000.0           # uvcvideo's isochronous URB: 32 microframes of 125 us


def uvc_stamps(ideal_us, seed, phase_us, irq_us=30.0, stall_p=0.002):
    """uvcvideo's driver stamps for frames whose first packet is ready at
    ideal_us: the end of the 4 ms URB that carries it (URBs end at phase_us +
    n * 4000 on the host's clock), plus interrupt latency and now and then a
    1-3 ms stall; whole microseconds, increasing."""
    rng = np.random.default_rng(seed)
    end = phase_us + URB_US * np.ceil((ideal_us - phase_us) / URB_US)
    late = end + rng.exponential(irq_us, ideal_us.size)
    late += np.where(rng.random(ideal_us.size) < stall_p,
                     rng.uniform(1000.0, 3000.0, ideal_us.size), 0.0)
    out = np.floor(np.maximum.accumulate(late)).astype(np.int64)
    for i in range(1, out.size):
        out[i] = max(out[i], out[i - 1] + 1)
    return out


def feed(node, events, checkpoints=(), at_checkpoint=None):
    """Hand the node a scene's messages in arrival order, by calling its
    callbacks (thousands of frames through the middleware would be slow);
    at each checkpoint (arrival us) wait for the worker, then call
    at_checkpoint(us)."""
    checkpoints = list(checkpoints)
    for arrival, kind, msg in events:
        while checkpoints and arrival >= checkpoints[0]:
            drain(node)
            at_checkpoint(checkpoints.pop(0))
        if kind == "edge":
            node.on_edge(msg)
        else:
            image, timing = msg
            node.on_timing(timing)
            node.on_image(image)
    drain(node)


def drain(node, timeout=20.0):
    """Wait until the worker has done every job queued so far: a harmless
    tick behind them, taken only once they are done."""
    node._jobs.put(("tick", None))
    assert wait(lambda: node._jobs.qsize() == 0, timeout)


@pytest.mark.parametrize("seed, urb_phase_us, ppm, total_s", [(11, 2000.0, 60.0, 70.0),
                                                              (21, 1234.5, 60.0, 70.0),
                                                              (11, 2000.0, 36.0, 96.0)])
def test_measures_only_once_the_cameras_frame_fit_has_settled(
        context, seed, urb_phase_us, ppm, total_s):
    # The camera node's own frame-period fit (timing.FrameClock, its
    # settings but a 45 s window, fed the driver's sequence) on
    # uvcvideo-like driver stamps. Until the fit holds the true line its
    # stamps sit up to ~1.3 ms above where they settle. Measured on them,
    # the 60 ppm scenes once gave "valid" 820 us off at 10 s (seed 11), or
    # "residual rms too large: are the frame stamps de-jittered?" for 50 s
    # (seed 21), and kept those edges as outliers after. The node must wait
    # for FrameTiming.fit_settled, which the fit gives at max(window, 2 C)
    # + 10 s: 55 s at 60 ppm (a URB phase cycle C of 1333 / 60 = 22 s), and
    # 84 s at 36 ppm (C = 37 s). There waiting out the window, as a fixed
    # settle_s of it did, gave "valid" 1.0-1.1 ms off at 55 and 60 s. Then
    # it must measure the true delay. 45 s rather than uvc_camera's 120
    # keeps the test short.
    window_s = 45.0
    period = PERIOD_US / (1 + ppm * 1e-6)
    rng = random.Random(seed)
    edges, t, on = [], T0 + 500_000, False
    while t < T0 + total_s * 1e6:
        t += 300_000 + rng.randint(0, 40_000)
        on = not on
        edges.append((t, on))
    camera = RollingShutterCamera(width=WIDTH, height=HEIGHT, period_us=period,
                                  readout_us=READOUT_US, exposure_us=EXPOSURE_US,
                                  first_frame_us=T0, led_edges=edges, seed=seed)
    n = int(total_s * 1e6 / period)
    truth = T0 + np.arange(n) * period
    # The driver's stamp of a perfect delivery: the middle row's readout
    # (mid-exposure + E/2) plus the camera's delay.
    kernel = uvc_stamps(truth + EXPOSURE_US / 2 + D_TRUE, seed=seed, phase_us=urb_phase_us)
    clock = FrameClock(PERIOD_US, window_s=window_s, min_frames=30, min_span_s=1.0,
                       early_reset_us=1000)
    events = [(e + 1_000, "edge", edge_msg(e, state, seq=i + 1))
              for i, (e, state) in enumerate(edges)]
    settled_s = None
    for k in range(n):
        fit = clock.add(int(kernel[k]), k)
        if fit.settled and settled_s is None:
            settled_s = (truth[k] - T0) / 1e6
        stamp = frame_stamp_us(fit.fitted_us, 0.0, EXPOSURE_US)
        events.append((int(kernel[k]) + 3_000, "frame", frame_msgs(
            stamp, camera.jpeg(k), k, index=fit.index, fit_ready=fit.ready,
            fit_settled=fit.settled, provisional=fit.provisional, period_us=fit.period_us)))
    events.sort(key=lambda event: event[0])
    assert clock.resets == 0
    cycle_s = (4000.0 / 3) / ppm
    assert settled_s == pytest.approx(max(window_s, 2 * cycle_s) + 10.0, abs=2.0)

    node = make_node(context, min_edges=20, max_lag_ms=100.0)
    reports = []

    def check(us):
        # Every 5 s, what the log, the topic and the diagnostics say.
        msg, result = node.report()
        reports.append(((us - T0) / 1e6, msg, result, node.calibration_status(node.now_us())))

    try:
        feed(node, events, range(T0 + 5_000_000, T0 + int(total_s * 1e6), 5_000_000), check)
        check(T0 + int(total_s * 1e6))
        measured = node.calibrator.measurements
    finally:
        node.close()
        node.destroy_node()

    assert len(reports) == int((total_s - 0.001) / 5) + 1
    # Never a valid result that is wrong.
    for t_s, msg, result, _ in reports:
        if result["valid"]:
            assert abs(result["delay_us"] - D_TRUE) <= 50, (t_s, result)
            assert msg.valid and msg.lag_us == pytest.approx(result["delay_us"])
    # Waiting, and saying so (no numbers yet), until the fit has settled.
    for t_s, msg, result, status in reports:
        if t_s < settled_s:
            assert not result["valid"] and not msg.valid, (t_s, result)
            assert result["delay_us"] is None and msg.other_samples == 0, (t_s, result)
            assert result["reason"].startswith("waiting for the camera's frame fit"), result
            assert level(status) == WARN and status.message == result["reason"]
            assert values(status)["fit_settled"] == "false"
        if window_s + 5 <= t_s < settled_s:
            # Ready long since, the window spanned: only fit_settled is missing.
            assert result["reason"].startswith(
                "waiting for the camera's frame fit to settle (FrameTiming.fit_settled)")
    # Then the true delay, from 20 edges or more of the settled fit.
    t_s, msg, result, status = reports[-1]
    assert result["valid"], result
    assert abs(result["delay_us"] - D_TRUE) <= 50, result
    assert result["n"] >= 20
    assert level(status) == OK
    v = values(status)
    assert v["fit_settled"] == "true" and v["fit_restarts"] == "0"
    # The frames before the fit settled, and the edges whose window
    # reaches them, never got to the analysis.
    assert int(v["frames_before_fit"]) >= settled_s * 30 - 5
    assert int(v["edges_before_fit"]) >= settled_s / 0.34 - 3
    since = node.fit.since_us
    assert since >= T0 + settled_s * 1e6
    assert all(m.edge_us >= since + 100_000 for m in measured)


def test_a_restarted_fit_drops_what_was_measured_and_waits_again(context):
    # The camera's fit restarts at frame RESTART (the camera reopened, or a
    # stall: index 0 again, not ready for 30 frames). What was measured on
    # the old fit goes, the node waits until the new one says it has
    # settled (from its frame 45 here), then measures again.
    restart = 150

    def fit(k):
        if k < restart:
            return k + 100, True, True
        return k - restart, k - restart >= 30, k - restart >= 45

    scene = Scene(n_edges=30, seed=5, fit=fit)
    frame_events = [i for i, e in enumerate(scene.events) if e[1] == "frame"]
    restart_us = scene.events[frame_events[restart]][0]
    ready_us = scene.events[frame_events[restart + 30]][0]
    node = make_node(context, min_edges=6, max_lag_ms=100.0)
    seen = {}

    def check(us):
        seen[us] = (node.report()[1], len(node.calibrator.measurements))

    try:
        feed(node, scene.events, [restart_us - 1, restart_us + 100_000, ready_us + 1], check)
        node.report()
        result = node.calibrator.result()
        status = node.calibration_status(node.now_us())
        measured = node.calibrator.measurements
    finally:
        node.close()
        node.destroy_node()

    before, n_before = seen[restart_us - 1]
    assert before["valid"] and n_before >= 6
    assert abs(before["delay_us"] - D_TRUE) <= 20
    after, n_after = seen[restart_us + 100_000]
    assert not after["valid"] and after["n"] == 0 and n_after == 0, after
    assert after["reason"] == "waiting for the camera's frame fit to be ready"
    ready, _ = seen[ready_us + 1]
    assert ready["reason"].startswith(
        "waiting for the camera's frame fit to settle (FrameTiming.fit_settled): it has run 1 s")
    # Measured again, on the new fit's frames only: from its frame 45, and
    # the edges 100 ms (max_lag) after it.
    since = int(round(scene.camera.frame_time_us(restart + 45) + D_TRUE))
    assert node.fit.since_us == since
    assert measured and all(m.edge_us >= since + 100_000 for m in measured)
    assert result["valid"] and result["n"] >= 6
    assert abs(result["delay_us"] - D_TRUE) <= 20
    v = values(status)
    assert v["fit_restarts"] == "1" and v["fit_settled"] == "true"
    assert int(v["measured"]) >= n_before + result["n"]


def test_a_drop_of_fit_settled_drops_what_was_measured(context):
    # uvc_camera's fit stays ready but says it no longer holds the true
    # line: the stamps may be moving again. What was measured goes, and
    # the node waits for fit_settled again.
    data = jpeg_frame()
    node = make_node(context)
    try:
        for k in range(100):
            node.on_timing(frame_msgs(T0 + k * 33_333, data, k, index=4000 + k)[1])
        assert node.fit.settled and node._epoch == 1
        node.on_timing(frame_msgs(T0 + 100 * 33_333, data, 100, index=4100,
                                  fit_settled=False)[1])
        assert node.fit.restarts == 1 and node._epoch == 2
        assert not node.fit.settled and node.fit.reason == "fit_settled dropped at index 4100"
        drain(node)
        _, result = node.report()
        assert not result["valid"] and result["reason"].startswith(
            "waiting for the camera's frame fit to settle (FrameTiming.fit_settled)")
        status = node.calibration_status(node.now_us())
        assert level(status) == WARN and status.message == result["reason"]
        assert values(status)["fit_restarts"] == "1"
        # Settled again: measured from here.
        node.on_timing(frame_msgs(T0 + 101 * 33_333, data, 101, index=4101)[1])
        assert node.fit.settled and node.fit.since_us == T0 + 101 * 33_333
        assert node.fit.restarts == 1 and node._epoch == 3
    finally:
        node.close()
        node.destroy_node()


def test_an_index_going_back_while_ready_is_a_restart(context):
    # A camera node restarted while this node missed its first FrameTimings
    # (or any fit restart missed): the index goes back by more than a
    # second of frames although fit_ready stays true. settle_s 2 adds a
    # wait of 2 s of the fit's run on top of fit_settled.
    data = jpeg_frame()
    node = make_node(context, settle_s=2.0)
    try:
        for k in range(100):
            node.on_timing(frame_msgs(T0 + k * 33_333, data, k, index=1000 + k)[1])
        assert node.fit.settled and node._epoch == 1
        node.on_timing(frame_msgs(T0 + 100 * 33_333, data, 100, index=900)[1])
        assert node.fit.restarts == 1
        # Settled, and far enough into the new fit: counts from here.
        assert node.fit.settled and node.fit.since_us == T0 + 100 * 33_333
        assert node._epoch == 3
        # A frame or two back is FrameClock (placing by time) moving a late
        # frame into its gap.
        node.on_timing(frame_msgs(T0 + 101 * 33_333, data, 101, index=899)[1])
        assert node.fit.restarts == 1 and node._epoch == 3
        # Back to index 30 (1 s): settled, but short of settle_s.
        node.on_timing(frame_msgs(T0 + 102 * 33_333, data, 102, index=30)[1])
        assert node.fit.restarts == 2 and not node.fit.settled
        _, result = node.report()
        assert result["reason"] == ("waiting for the camera's frame fit to settle: it is "
                                    "settled, but has run 1 of the 2 s settle_s asks for since "
                                    "it (re)started")
    finally:
        node.close()
        node.destroy_node()


def test_frames_and_edges_before_the_fit_settled_are_left_out(context):
    spy = SpyDecoder()
    data = jpeg_frame()
    node = make_node(context, spy, max_lag_ms=50.0)
    try:
        # Frames 0..59 (2 s), the fit ready from frame 10 and settled from
        # frame 30; an edge at frame 20, one at frame 31 (within max_lag of
        # frame 30, the first settled one: its window holds frame 29) and
        # one at frame 45.
        for k in range(60):
            if k in (20, 31, 45):
                node.on_edge(edge_msg(T0 + k * 33_333, k % 2 == 1))
            image, timing = frame_msgs(T0 + k * 33_333, data, k, fit_ready=k >= 10,
                                       fit_settled=k >= 30)
            node.on_image(image)
            node.on_timing(timing)
        drain(node)
        assert node.fit.since_us == T0 + 30 * 33_333
        assert node.frames == 60 and node.frames_before_fit == 30
        assert node.edges == 3 and node.edges_before_fit == 2
        assert node.calibrator.edges == 1               # only the edge at frame 45
        assert len(spy.calls) == 3                      # frames 44, 45, 46
        status = node.calibration_status(node.now_us())
        v = values(status)
        assert v["frames_before_fit"] == "30" and v["edges_before_fit"] == "2"
        assert v["frames_provisional"] == "0"
    finally:
        node.close()
        node.destroy_node()


def test_provisional_frames_are_left_out_and_counted(context):
    # FrameTiming.provisional: the frame's grid point is still open (a
    # stall, or a drop the driver's sequence did not count), so its stamp
    # may be a period or more off. Frames 0..29 of a settled fit, an edge
    # at frame 10 and frame 10 provisional: only frames 9 and 11 are
    # decoded, and the edge, its transition frame missing, is not measured
    # on a stamp that may be wrong.
    spy = SpyDecoder()
    data = jpeg_frame()
    node = make_node(context, spy, max_lag_ms=50.0)
    try:
        for m in frame_msgs(T0, data, 0):
            (node.on_image if isinstance(m, CompressedImage) else node.on_timing)(m)
        node.on_edge(edge_msg(T0 + 10 * 33_333, True))
        for k in range(1, 30):
            image, timing = frame_msgs(T0 + k * 33_333, data, k, provisional=k == 10)
            node.on_image(image)
            node.on_timing(timing)
        drain(node)
        assert wait(lambda: node.decoded == 2)
        assert len(spy.calls) == 2                      # frames 9 and 11
        assert node.frames == 30 and node.frames_provisional == 1
        assert node.frames_before_fit == 0 and node.fit.restarts == 0
        v = values(node.calibration_status(node.now_us()))
        assert v["frames_provisional"] == "1"
    finally:
        node.close()
        node.destroy_node()


def test_waiting_says_what_for(context):
    data = jpeg_frame()
    node = make_node(context)
    try:
        # Not ready 20 s after the fit started: uvc_camera's dejitter is off.
        node.on_timing(frame_msgs(T0, data, 600, fit_ready=False)[1])
        _, result = node.report()
        assert "dejitter" in result["reason"] and not result["valid"]
        # Ready for 300 s, not settled: a camera near its URB lock, which
        # uvc_camera's diagnostics tell about.
        node.on_timing(frame_msgs(T0 + 33_333, data, 9000, fit_settled=False)[1])
        _, result = node.report()
        assert result["reason"] == (
            "waiting for the camera's frame fit to settle (FrameTiming.fit_settled): it has "
            "run 300 s since it (re)started; \"uvc_camera: timing\" in /diagnostics says how "
            "long it still needs, or which fit_window_s would hold it")
        status = node.calibration_status(node.now_us())
        assert level(status) == WARN and status.message == result["reason"]
        assert values(status)["settle_s"] == "0"
    finally:
        node.close()
        node.destroy_node()


# -- parameters, refusals, shutdown ---------------------------------------------------------------

def test_defaults(context):
    node = make_node(context, image_topic="/camera/image_raw",
                     timing_topic="/camera/frame_timing", edges_topic="/led_sync/edges",
                     alignment_topic="/camera/alignment", report_period_s=5.0,
                     settle_s=None)
    try:
        assert node.reduce == 1 and node.gamma == 2.2 and node.min_edges == 20
        assert node.max_lag_us == 150_000 and node.min_contrast == 0.05
        assert node.settle_s == 0.0 and node.fit.settle_us == 0.0    # fit_settled is the wait
        assert node.csv_path == "" and node.ring_s == 2.0
        assert node.edge_stream == "" and node.reference == "led_sync:0:0"
        assert node.edges_qos_depth == 100 and node.edges_sub.qos_profile.depth == 100
        assert node.image_sub.topic_name == "/camera/image_raw/compressed"
        assert node.timing_sub.topic_name == "/camera/frame_timing"
        assert node.edges_sub.topic_name == "/led_sync/edges"
        assert node.alignment_pub.topic_name == "/camera/alignment"
    finally:
        node.close()
        node.destroy_node()


def test_integer_values_are_accepted_for_floats(context):
    node = make_node(context, max_lag_ms=80, gamma=2, report_period_s=3)
    try:
        assert node.max_lag_us == 80_000 and node.gamma == 2.0
    finally:
        node.close()
        node.destroy_node()


@pytest.mark.parametrize("name, value", [("reduce", 3), ("gamma", 0.0), ("min_edges", 2),
                                         ("max_lag_ms", 0.0), ("min_contrast", 1.0),
                                         ("report_period_s", -1.0), ("ring_s", -0.5),
                                         ("settle_s", -1.0), ("settle_s", float("nan")),
                                         ("reduce", "two"), ("edges_qos_depth", 0)])
def test_bad_parameters_are_a_clean_value_error(context, name, value):
    with pytest.raises(ValueError, match=name):
        make_node(context, **{name: value})


@pytest.mark.parametrize("name", ["image_topic", "timing_topic", "edges_topic",
                                  "alignment_topic"])
def test_a_bad_topic_name_is_a_clean_value_error(context, name):
    with pytest.raises(ValueError, match=name):
        make_node(context, **{name: "/camera//two slashes"})


def test_an_unwritable_csv_path_is_a_clean_error(context, tmp_path):
    with pytest.raises(ValueError, match="csv_path"):
        make_node(context, csv_path=str(tmp_path / "no" / "such" / "dir" / "edges.csv"))


def test_refuses_sim_time(context):
    with pytest.raises(SimTimeRefused):
        make_node(context, use_sim_time=True)


def test_close_twice_stops_the_worker(context):
    node = make_node(context)
    node.close()
    node.close()
    assert not node._worker.is_alive()
    assert node.report() == (None, None)
    assert node.publish_diagnostics() is None
    node.destroy_node()


def test_main_reports_a_bad_parameter_in_one_line(monkeypatch, capfd):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain_id()))
    sigint = signal.getsignal(signal.SIGINT)
    try:
        assert led_calib.main(args=["--ros-args", "-p", "reduce:=3"]) == 1
    finally:
        signal.signal(signal.SIGINT, sigint)
    err = capfd.readouterr().err
    assert "reduce" in err and "Traceback" not in err


def test_profile_of_a_frame():
    # The decoder the node uses: one linear-light value per decoded row.
    profile = decode_profile(jpeg_frame(), 2, 2.2)
    assert profile.shape == (HEIGHT // 2,)
    assert profile.dtype == np.float64
    assert 0.0 < profile.min() <= profile.max() < 1.0


def test_profile_is_the_linearised_rows_without_linearising_the_frame(monkeypatch):
    # decode_profile looks the decoder's 8-bit values up in a 256-entry
    # table instead of running jpeg.linearize (a float32 copy of the frame
    # and a power per pixel) over every frame it decodes: the same numbers,
    # in about half the time at 1080p.
    data = jpeg_frame()
    want = {(reduce, gamma): jpeg.linearize(jpeg.decode_gray(data, reduce), gamma).mean(
                axis=1, dtype="float64")
            for reduce in (1, 2, 4) for gamma in (2.2, 1.8)}
    sizes = []
    linearize = jpeg.linearize

    def spy(gray, gamma=2.2):
        sizes.append(np.size(gray))
        return linearize(gray, gamma)
    monkeypatch.setattr(jpeg, "linearize", spy)
    for (reduce, gamma), profile in want.items():
        got = decode_profile(data, reduce, gamma)
        assert got.dtype == np.float64 and got.shape == profile.shape
        np.testing.assert_allclose(got, profile, rtol=0, atol=1e-6)
    assert max(sizes, default=0) <= 256            # the table, never a frame


# -- touch edges: a sensor on a Pico's GP27 lighting the LED, on the IMUs' clock -----------------

OFFSET_US = 1_500          # the mesh's clock less the camera host's: the edges read this late
TOUCH = "bear_ptp:2:131"


def touch_scene(offset_us=OFFSET_US, imu_hz=500, clock=None, n_edges=16, seed=6):
    """The LED lit by the touch sensor, rendered on the camera host's clock;
    its edges stamped on the mesh's (t + offset_us), counted 1, 2, ..., and
    arriving 30 ms later through the radio and the master's USB, with node
    2's accelerometer at imu_hz on the same topic (stamped on the mesh's
    clock too)."""
    def make(i, t_us, on):
        return t_us + 30_000, touch_msg(t_us + offset_us, on, i + 1, clock=clock)
    scene = Scene(n_edges=n_edges, seed=seed, edge_maker=make)
    period = int(1e6 / imu_hz)
    imu = [(t + 30_000, "edge", imu_msg(t + offset_us, clock=clock))
           for t in range(T0, scene.edges[-1][0] + 400_000, period)]
    scene.imu_samples = len(imu)
    scene.events = sorted(scene.events + imu, key=lambda event: event[0])
    return scene


def test_touch_edges_on_the_mesh_clock_among_imu_samples(context):
    # mesh_bridge's /bear_ptp/samples: node 2's touch edges (report 0x83)
    # among its accelerometer's 500 samples a second. edge_stream picks
    # the edges; the IMU samples are counted and touch nothing else (no
    # decoding near them). The edges are on the mesh's clock, OFFSET_US
    # ahead of the camera host's, so the delay measured against them is
    # the camera's true delay less that offset: led_analysis takes the
    # delay as edge - (stamp + delay_used) at the ramp, and an edge stamp
    # later by OFFSET_US makes the frames look that much less late.
    scene = touch_scene()
    spy = SpyDecoder()
    node = make_node(context, spy, edge_stream=TOUCH, edges_topic="/bear_ptp/samples",
                     edges_qos_depth=1000, min_edges=8, max_lag_ms=100.0)
    log = capture_log(node)
    try:
        assert node.edges_sub.qos_profile.depth == 1000
        feed(node, scene.events)
        msg, result = node.report()
        node.report()
        status = node.calibration_status(node.now_us())
    finally:
        node.close()
        node.destroy_node()

    assert result["valid"], result
    assert abs(result["delay_us"] - (D_TRUE - OFFSET_US)) <= 20, result
    assert msg.valid and msg.reference == TOUCH and msg.other == "camera:test_cam"
    assert msg.lag_us == pytest.approx(D_TRUE - OFFSET_US, abs=20)     # end to end
    assert msg.reference_samples == 16
    # The IMU samples: counted, never edges, never a reason to decode.
    assert node.edges == 16 and node.malformed == 0
    assert node.other_samples == {"bear_ptp:2:128": scene.imu_samples}
    assert 16 * 5 <= len(spy.calls) <= 16 * 8 < scene.frames
    assert node.edges_lost == 0 and node.edges_too_close == 0
    v = values(status)
    assert v["edge_stream"] == TOUCH and v["reference"] == TOUCH
    assert v["other_streams"] == "bear_ptp:2:128 (%d)" % scene.imu_samples
    assert v["edge_clock"] == "2" and v["camera_clock"] == "5"
    assert v["clocks"] == ("edges 2, camera 5: the mesh's and its host's realtime clock: the "
                           "lag is end to end, the camera's delay error plus that host's "
                           "offset from the mesh")
    assert level(status) == OK and status.message.startswith("end to end")
    # Said once, at info level, not as a warning; and the result line is
    # the end-to-end one.
    noted = [text for text in log.at("info") if "end-to-end check" in text]
    assert len(noted) == 1 and TOUCH in noted[0]
    assert "mesh - host" in noted[0] and "led_sync" in noted[0]
    # The lag is host - mesh: here the mesh is ahead, and the lag came out
    # below the true delay, the opposite sign of bear-mesh-time's "mesh - host".
    assert "opposite sign (host ahead of the mesh makes the lag positive)" in noted[0]
    assert not log.at("warn")
    line = [text for text in log.at("info") if text.startswith("camera:test_cam vs ")][-1]
    assert "End to end against the IMUs' clock" in line
    assert "put delay_us" not in line


@pytest.mark.parametrize("edge_clock", [1, 2, 4, 5, 3])
def test_the_result_line_says_what_the_edges_clock_makes_the_lag(context, edge_clock):
    # Edges on the camera's own clock (led_sync, 5; a direct IMU on its
    # host's fit, 3): the delay_us advice, as always. On the mesh's (1, 2):
    # how late the frames are against the IMUs, end to end, with delay_us
    # left to the LED calibration, an info line once and OK. On a direct
    # IMU's own mesh child (4): two clocks for certain, a warning once and
    # WARN, as camera_tap_calib does.
    data = jpeg_frame()
    node = make_node(context, edge_stream=TOUCH)
    log = capture_log(node)
    try:
        node.on_timing(frame_msgs(T0, data, 0)[1])
        node.on_edge(touch_msg(T0 + 1_000_000, True, 1, clock=edge_clock))
        result = node.calibrator.result()
        result.update(delay_us=-15_987.4, delay_used_us=-16_000.0, lag_us=12.6,
                      row_time_us=-30.21, readout_us=32_596.6, rising_delay_us=-15_970.0,
                      falling_delay_us=-16_004.8, residual_rms_us=6.2, r_squared=0.99999,
                      n=40, n_rising=20, n_falling=20, outliers=1, exposure_us=1000.0,
                      exposure_known=True, measured_exposure_us=1012.0, valid=True,
                      reason="", skipped={})
        line = node.describe(result)
        node.report()
        node.report()
        clocks = values(node.calibration_status(node.now_us()))["clocks"]
    finally:
        node.close()
        node.destroy_node()
    # The row time does not depend on the clock: advised either way.
    assert "readout_us: 32597" in line
    if edge_clock in (3, 5):
        assert "put delay_us: -15987 in camera.yaml (uvc_camera) and restart it" in line
        assert "End to end" not in line
        assert not log.at("warn") and not any("clock" in t for t in log.at("info"))
        assert clocks == "edges %d, camera 5: both a host's realtime clock" % edge_clock
        return
    assert "put delay_us" not in line
    assert "End to end against the IMUs' clock: the camera's frames are stamped 12.6 us " \
        "late" in line
    assert "(SensorSample.clock %d)" % edge_clock in line
    assert "take delay_us from the LED calibration (led_sync" in line.replace("Take", "take")
    if edge_clock == 4:
        warned = [t for t in log.at("warn") if "mesh's clock" in t]
        assert len(warned) == 1 and "Do NOT fold it into delay_us" in warned[0]
        assert "do NOT fold it into delay_us" in line and "mesh_clock_port" in line
        assert not any("end-to-end check" in t for t in log.at("info"))
        assert clocks.startswith("edges 4, camera 5: two clocks (mesh_clock_port)")
        return
    assert not log.at("warn")
    assert len([t for t in log.at("info") if "end-to-end check" in t]) == 1
    assert "camera's delay error plus that host's offset from the mesh" in line
    assert "with led_sync's delay_us already in camera.yaml, the lag left here is the " \
        "camera host's offset from the mesh plus the calibration's residual" in line
    assert "journalctl -u bear-mesh-time" in line and "mesh - host" in line


def test_the_valid_status_says_end_to_end_or_two_clocks(context):
    data = jpeg_frame()
    node = make_node(context, edge_stream=TOUCH)
    try:
        node.on_timing(frame_msgs(T0, data, 0)[1])
        drain(node)                          # the worker has started over for the settled fit
        for clock, want in ((2, OK), (4, WARN)):
            node.on_edge(touch_msg(T0 + 1_000_000, True, 1, clock=clock))
            result = dict(node.calibrator.result(), delay_us=3_500.0, lag_us=3_500.0,
                          row_time_us=111.5, n=20, valid=True, reason="")
            node.calibrator.result = lambda result=result: result
            with node.lock:
                node.last_frame_us = node.last_edge_us = node.now_us()
            status = node.calibration_status(node.now_us())
            assert level(status) == want, status.message
            assert status.message.startswith("end to end, frames +3500.0 us late")
            if clock == 4:
                assert "two clocks for certain" in status.message
    finally:
        node.close()
        node.destroy_node()


def test_a_gap_in_the_edge_counter_is_counted_as_lost_edges(context):
    data = jpeg_frame()
    node = make_node(context, edge_stream=TOUCH)
    t = T0 + 1_000_000

    def run(counters):
        node._last_counter = None            # each run starts afresh
        before = node.edges_lost
        for counter in counters:
            nonlocal t
            t += 500_000
            node.on_edge(touch_msg(t, node.edges % 2 == 0, counter))
        return node.edges_lost - before

    try:
        node.on_timing(frame_msgs(T0, data, 0)[1])
        assert run((1, 2, 5, 6)) == 2                       # 3 and 4 never came
        assert run((32766, 32767, 32768, 32769)) == 0       # through the int16 sign
        assert run((65534, 65535, 0, 1)) == 0               # through the 16-bit wrap
        assert run((40, 3, 4)) == 0                         # the node restarted
        assert run((7, 7)) == 0                             # the same edge twice
        assert run((10, 50)) == 39
        assert node.edges_lost == 41 and node.edges == 19
        line = node.describe(node.calibrator.result())
        assert "41 edges lost on the way" in line
        assert values(node.calibration_status(node.now_us()))["edges_lost"] == "41"
    finally:
        node.close()
        node.destroy_node()


def test_without_edge_stream_the_counter_is_not_read(context):
    # led_sync's edges have no counter; anything on the topic is an edge,
    # as before edge_stream existed.
    node = make_node(context)
    try:
        node.on_edge(touch_msg(T0, True, 1))
        node.on_edge(touch_msg(T0 + 500_000, False, 9))
        assert node.edges == 2 and node.edges_lost == 0
        assert node.reference == TOUCH and not node.other_samples
    finally:
        node.close()
        node.destroy_node()


@pytest.mark.parametrize("edge_stream, advice", [
    (TOUCH, "hold each touch at least ~300 ms and pause as long between touches"),
    ("", "keep led_sync's period_s above twice max_lag_ms")])
def test_edges_too_close_together_are_counted_with_advice(context, edge_stream, advice):
    # A touch released 200 ms after it began: within 2 x max_lag (300 ms)
    # the two edges share each other's window and both are skipped as
    # unsteady. Edges before the camera's fit settled are not counted.
    data = jpeg_frame()
    node = make_node(context, edge_stream=edge_stream)
    make = (lambda t, on: touch_msg(t, on, 1)) if edge_stream else edge_msg
    try:
        node.on_edge(make(T0 - 1_000_000, True))                # before the fit: not counted
        node.on_edge(make(T0 - 900_000, False))
        for m in frame_msgs(T0, data, 0):
            (node.on_image if isinstance(m, CompressedImage) else node.on_timing)(m)
        for t, on in ((1_000_000, True), (1_200_000, False), (2_000_000, True),
                      (2_400_000, False), (2_650_000, True)):
            node.on_edge(make(T0 + t, on))
        assert node.edges_before_fit == 2
        assert node.edges_too_close == 2                        # at 1.2 s and 2.65 s
        line = node.describe(node.calibrator.result())
        assert ("2 edges came within 300 ms (2 x max_lag_ms) of the edge before, which "
                "skips both as unsteady: " + advice) in line
        assert values(node.calibration_status(node.now_us()))["edges_too_close"] == "2"
    finally:
        node.close()
        node.destroy_node()


def test_quiet_edge_stream_says_which_stream_is_missing(context):
    node = make_node(context, edge_stream="bear_ptp:3:131", edges_topic="/bear_ptp/samples")
    try:
        node.on_edge(imu_msg(T0))
        with node.lock:
            node.last_frame_us = node.now_us() + 10_000_000
        status = node.calibration_status(node.now_us() + 10_000_000)
    finally:
        node.close()
        node.destroy_node()
    assert level(status) == WARN
    assert status.message == ("no edges of bear_ptp:3:131 on /bear_ptp/samples (1 other "
                              "streams there: is edge_stream right?)")
    assert node.edges == 0 and node.reference == "bear_ptp:3:131"


@pytest.mark.parametrize("value", ["bear_ptp:2", "bear_ptp:x:131", ":2:131", "bear_ptp:2:300",
                                   "bear_ptp:2:131:0", "bear_ptp:-1:131"])
def test_a_bad_edge_stream_is_a_clean_value_error(context, value):
    with pytest.raises(ValueError, match="edge_stream"):
        make_node(context, edge_stream=value)


def test_edge_stream_is_normalised(context):
    node = make_node(context, edge_stream=" bear_ptp:02:131 ")
    try:
        assert node.edge_stream == TOUCH and node.reference == TOUCH
    finally:
        node.close()
        node.destroy_node()


class Log:
    """Stands in for a node's logger: every line, by level."""

    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(("info", text))

    def warn(self, text):
        self.lines.append(("warn", text))

    warning = warn

    def error(self, text):
        self.lines.append(("error", text))

    def at(self, level):
        return [text for lvl, text in self.lines if lvl == level]


def capture_log(node):
    log = Log()
    node.get_logger = lambda: log
    return log

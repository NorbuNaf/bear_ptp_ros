"""camera_preview (preview.py) and camera_view's non-GUI parts (camera_view.py).

The rate gate and the shrinking are tested on their own; the preview node
under ROS on a private context and domain (as test_led_sync.py), fed
synthetic 1080p MJPEG frames by a test publisher; camera.yaml's
camera_preview section is loaded into the node as camera.launch.py does.
camera_view's window needs a display and is not opened here: its title,
arrival rate, save names and subscription are.

Needs the workspace sourced (rclpy, the messages importable); skipped
otherwise, by a mark (see test_led_sync.py for why not at import).
"""

import io
import os
import random
import time

import numpy as np
import pytest
import yaml

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CompressedImage

    from bear_ptp_camera import camera_view, preview
    from bear_ptp_camera.camera_view import ArrivalRate, CameraView, Frame
    from bear_ptp_camera.common import qos
    from bear_ptp_camera.preview import CameraPreview, RateGate, shrink_jpeg
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "bear_ptp_bringup", "config",
                      "camera.yaml")
PERIOD_US = 33_522          # the ELP's measured frame period at "30 fps"


def jpeg_frame(width=1920, height=1080, seed=0, quality=85):
    from PIL import Image
    rng = np.random.default_rng(seed)
    # Smooth gradients plus a little noise: compresses like a real scene.
    y, x = np.mgrid[0:height, 0:width]
    img = np.stack([(x * 255 // width), (y * 255 // height),
                    ((x + y) * 255 // (width + height))], axis=-1).astype(np.int16)
    img += rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    out = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=quality)
    return out.getvalue()


@pytest.fixture(scope="module")
def frame_1080p():
    return jpeg_frame()


# -- the rate gate ----------------------------------------------------------------------------

def test_gate_keeps_every_sixth_frame_at_30_fps_for_5_hz():
    gate = RateGate(5.0)
    kept = [i for i in range(120) if gate.accept(1_700_000_000_000_000 + i * PERIOD_US)]
    assert kept == list(range(0, 120, 6))


@pytest.mark.parametrize("rate_hz, every", [(10.0, 3), (30.0, 1), (1.0, 30), (2.0, 15)])
def test_gate_spacing_for_other_rates(rate_hz, every):
    gate = RateGate(rate_hz)
    kept = [i for i in range(300) if gate.accept(i * PERIOD_US)]
    assert set(np.diff(kept)) == {every}


def test_gate_jittered_stamps_never_drift_below_the_rate():
    gate = RateGate(5.0)
    rng = random.Random(3)
    stamps = [i * PERIOD_US + rng.randint(-2000, 2000) for i in range(3000)]
    kept = [s for s in stamps if gate.accept(s)]
    gaps = np.diff(kept)
    assert gaps.min() >= 0.9 * 200_000
    assert 4.5 < len(kept) / (stamps[-1] / 1e6) <= 5.0


def test_gate_restarts_when_the_clock_steps_back():
    gate = RateGate(5.0)
    assert gate.accept(10_000_000)
    assert not gate.accept(10_100_000)
    assert gate.accept(9_000_000)          # stepped back: kept, and the gate starts there
    assert not gate.accept(9_050_000)
    assert gate.accept(9_200_000)


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_gate_refuses_a_rate_that_is_not_positive(rate):
    with pytest.raises(ValueError):
        RateGate(rate)


# -- shrinking ----------------------------------------------------------------------------------

def test_shrink_1080p_to_480_wide(frame_1080p):
    from PIL import Image
    data, w, h = shrink_jpeg(frame_1080p, 480, 70)
    assert (w, h) == (480, 270)
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG" and image.size == (480, 270)
    assert len(data) < len(frame_1080p) / 5


def test_shrink_keeps_the_picture(frame_1080p):
    from PIL import Image
    data, _, _ = shrink_jpeg(frame_1080p, 480, 90)
    small = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=float)
    full = Image.open(io.BytesIO(frame_1080p)).convert("RGB").resize((480, 270), Image.BILINEAR)
    assert np.abs(small - np.asarray(full, dtype=float)).mean() < 6.0


@pytest.mark.parametrize("size, width, expect", [
    ((1280, 720), 480, (480, 270)),
    ((640, 480), 480, (480, 360)),
    ((320, 240), 480, (320, 240)),      # never enlarged
    ((1920, 1080), 1000, (1000, 562)),  # no draft scale fits: a full decode, then resized
])
def test_shrink_sizes(size, width, expect):
    data, w, h = shrink_jpeg(jpeg_frame(*size, quality=80), width)
    assert (w, h) == expect


def test_shrink_is_fast_enough_for_5_hz_on_a_pi(frame_1080p):
    # About 3-6 ms on a desktop; a Pi 4 is several times slower and must
    # still keep up with 5 a second on one core with room to spare.
    shrink_jpeg(frame_1080p, 480)
    start = time.perf_counter()
    for _ in range(5):
        shrink_jpeg(frame_1080p, 480)
    assert (time.perf_counter() - start) / 5 < 0.1


def test_shrink_refuses_garbage_and_tiny_widths(frame_1080p):
    with pytest.raises(Exception):
        shrink_jpeg(b"not a jpeg", 480)
    with pytest.raises(ValueError):
        shrink_jpeg(frame_1080p, 8)


# -- the preview node under ROS ----------------------------------------------------------------

def domain_id():
    return random.Random(os.getpid() + 57).randint(1, 101)


@pytest.fixture
def context():
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


def config_section(name):
    with open(CONFIG) as f:
        return yaml.safe_load(f)[name]["ros__parameters"]


def make_preview(context, **params):
    overrides = [Parameter(k, value=v) for k, v in params.items()]
    return CameraPreview(context=context, parameter_overrides=overrides)


class Harness:
    """A camera stand-in publishing full frames reliably, as uvc_camera does,
    and a best-effort listener on the preview topic, as camera_view does."""

    def __init__(self, context, node):
        self.node = node
        self.peer = rclpy.create_node("preview_peer", context=context)
        self.camera = self.peer.create_publisher(CompressedImage, node.input_topic, qos(2, True))
        self.previews = []
        self.peer.create_subscription(CompressedImage, node.output_topic,
                                      self.previews.append, qos(100, False))
        self.executor = SingleThreadedExecutor(context=context)
        self.executor.add_node(node)
        self.executor.add_node(self.peer)

    def spin_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.02)
        return predicate()

    def matched(self):
        return self.spin_until(lambda: self.camera.get_subscription_count() >= 1
                               and self.node.pub.get_subscription_count() >= 1)

    def send(self, data, stamp_us, frame_id="camera"):
        msg = CompressedImage()
        msg.header.stamp.sec, msg.header.stamp.nanosec = (stamp_us // 1_000_000,
                                                          (stamp_us % 1_000_000) * 1000)
        msg.header.frame_id = frame_id
        msg.format = "jpeg"
        msg.data = data
        self.camera.publish(msg)
        # One frame at a time: the node's input is best effort, depth 1.
        self.spin_until(lambda: self.node.received >= self.sent + 1, timeout=2.0)
        self.sent += 1

    sent = 0

    def close(self):
        self.node.destroy_node()
        self.peer.destroy_node()


def test_preview_node_republishes_every_sixth_frame_small_with_its_header(context, frame_1080p):
    node = make_preview(context)
    h = Harness(context, node)
    try:
        assert h.matched()
        t0 = 1_795_000_000_000_000
        for i in range(30):
            h.send(frame_1080p, t0 + i * PERIOD_US)
        assert h.spin_until(lambda: len(h.previews) >= 5)
        h.spin_until(lambda: False, timeout=0.2)
        assert node.received == 30
        stamps = [m.header.stamp.sec * 1_000_000 + m.header.stamp.nanosec // 1000
                  for m in h.previews]
        assert stamps == [t0 + i * PERIOD_US for i in range(0, 30, 6)]
        from PIL import Image
        for m in h.previews:
            assert m.format == "jpeg" and m.header.frame_id == "camera"
            assert Image.open(io.BytesIO(bytes(m.data))).size == (480, 270)
            assert len(m.data) < 60_000
    finally:
        h.close()


def test_preview_node_skips_a_corrupt_frame_and_goes_on(context, frame_1080p):
    node = make_preview(context, rate_hz=30.0)
    h = Harness(context, node)
    try:
        assert h.matched()
        h.send(b"\xff\xd8 garbage", 1_000_000)
        h.send(frame_1080p, 1_000_000 + PERIOD_US)
        assert h.spin_until(lambda: len(h.previews) >= 1)
        assert node.failed == 1 and node.published == 1
        assert node.last_error          # named once in the log and /diagnostics
    finally:
        h.close()


def test_preview_node_takes_camera_yaml_section(context, frame_1080p):
    params = config_section("camera_preview")
    node = make_preview(context, **params)
    try:
        assert node.input_topic == "/camera/image_raw/compressed"
        assert node.output_topic == "/camera/preview/compressed"
        assert (node.rate_hz, node.width, node.quality) == (5.0, 480, 70)
        from rclpy.qos import ReliabilityPolicy
        assert node.input_qos.reliability == ReliabilityPolicy.BEST_EFFORT
        assert node.output_qos.reliability == ReliabilityPolicy.BEST_EFFORT
    finally:
        node.destroy_node()


@pytest.mark.parametrize("params", [{"rate_hz": 0}, {"width": 4}, {"quality": 0},
                                    {"quality": 101}, {"rate_hz": "fast"}])
def test_preview_node_refuses_bad_parameters(context, params):
    with pytest.raises(ValueError):
        make_preview(context, **params)


def test_preview_node_refuses_sim_time(context):
    from bear_ptp_camera.common import SimTimeRefused
    with pytest.raises(SimTimeRefused):
        make_preview(context, use_sim_time=True)


# -- camera_view's non-GUI parts ---------------------------------------------------------------

def test_title_text():
    stamp = 1_795_330_000_123_456
    frame = Frame(b"", stamp, stamp + 45_000)
    frame.width, frame.height = 480, 270
    text = camera_view.title_text(frame, stamp + 50_000, 4.98)
    assert camera_view.clock_text(stamp) in text
    assert camera_view.clock_text(stamp).endswith(".123")
    assert "age 45 ms" in text and "5.0 fps" in text and "480x270" in text
    assert camera_view.title_text(frame, stamp + 50_000, 5.0, paused=True).startswith("PAUSED")
    assert "no new frame for 3 s" in camera_view.title_text(frame, stamp + 3_045_000, 0.0)
    assert camera_view.title_text(None, stamp, 0.0) == "waiting for frames"


def test_arrival_rate():
    rate = ArrivalRate(window_s=2.0)
    assert rate.rate(0) == 0.0
    for i in range(20):
        rate.add(10_000_000 + i * 200_000)
    assert rate.rate(10_000_000 + 19 * 200_000) == pytest.approx(5.0)
    assert rate.rate(10_000_000 + 30 * 200_000) == 0.0      # gone quiet


def test_save_name_and_frame_decode(frame_1080p, tmp_path):
    assert camera_view.save_name(1_795_330_000_000_042) == "camera_1795330000.000042.jpg"
    data, _, _ = shrink_jpeg(frame_1080p, 480)
    frame = Frame(data, 1, 2)
    assert frame.decode().shape == (270, 480, 3)
    assert (frame.width, frame.height) == (480, 270)


def test_camera_view_node_keeps_the_newest_frame_and_saves_it(context, frame_1080p, tmp_path):
    view = CameraView(context=context, parameter_overrides=[
        Parameter("save_dir", value=str(tmp_path))])
    peer = rclpy.create_node("view_peer", context=context)
    pub = peer.create_publisher(CompressedImage, view.topic, qos(1, False))
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(view)
    executor.add_node(peer)

    def spin_until(predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        return predicate()

    try:
        assert spin_until(lambda: pub.get_subscription_count() >= 1)
        data, _, _ = shrink_jpeg(frame_1080p, 480)
        for i in range(3):
            msg = CompressedImage()
            msg.header.stamp.sec, msg.header.stamp.nanosec = 1_795_330_000 + i, 500_000_000
            msg.format = "jpeg"
            msg.data = data
            pub.publish(msg)
            assert spin_until(lambda: view.received >= i + 1)
        frame, fps = view.snapshot()
        assert frame.stamp_us == (1_795_330_002 * 1_000_000 + 500_000)
        path = view.save(frame)
        assert os.path.basename(path) == "camera_1795330002.500000.jpg"
        with open(path, "rb") as f:
            assert f.read() == data
    finally:
        view.destroy_node()
        peer.destroy_node()

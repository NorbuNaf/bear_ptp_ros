"""camera_review (review.py) on a synthetic recording with taps at known instants.

A bag is written with rosbag2_py as `ros2 bag record` would: rolling-shutter
frames from synth.RollingShutterCamera (the image ringing after each tap),
their FrameTimings, and a 500 Hz accelerometer feeling each tap as a spike,
all on one clock. Then the frame and row each tap fell in are known exactly,
and review.py must find them: the IMU onset in that frame, the camera's in
the same frame (or the next, for a tap in the blanking), the lag a couple
of ms. The window is built on the Agg backend and driven by key events.

Touch edges: a second recording adds the touch input's edges (report 131,
values [level, counter], on /bear_ptp/samples) and an LED in view that
follows them (synth's led_edges), so the frame and row each edge falls on,
and the rows its exposure spans, are known from the camera model too.

Needs the workspace sourced (rclpy, rosbag2_py, the messages); skipped
otherwise, by a mark (see test_led_sync.py for why not at import).
"""

import csv
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

try:
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import CompressedImage

    from bear_ptp_camera import review
    from bear_ptp_camera.synth import RollingShutterCamera
    from bear_ptp_msgs.msg import FrameTiming, SensorSample
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

T0 = 1_795_330_000_000_000
WIDTH, HEIGHT = 320, 240
PERIOD_US = 33_333.0
READOUT_US = 30_000.0
EXPOSURE_US = 2_000.0
N_FRAMES = 255
IMU_HZ = 500.0
G = 9.81
SPIKE_AMP, SPIKE_TAU_US = 20.0, 1_500.0
RING_PX, RING_HZ, RING_TAU_US = 3.0, 10.0, 100_000.0


def frame_mid(k):
    return T0 + k * PERIOD_US


# Tap instants: frame 50 a third of the way down its readout, frame 95 near
# its top, frame 140 just after its middle, frame 185 in the blanking after
# its last row (seen first by frame 186), frame 225 two-thirds down.
TAPS = [frame_mid(50) - 5_000, frame_mid(95) - 12_000, frame_mid(140) + 1_000,
        frame_mid(185) + READOUT_US / 2 + 1_500, frame_mid(225) + 5_000]
TRUTH_FRAMES = [50, 95, 140, 186, 225]


def spike(dt_us):
    x = np.asarray(dt_us, dtype=np.float64) / SPIKE_TAU_US
    return np.where(x > 0, SPIKE_AMP * x * np.exp(1.0 - np.maximum(x, 0.0)), 0.0)


def ring(t, starts=None):
    """The image's shift (px): a damped ringing from each instant in starts
    (the taps by default)."""
    t = np.asarray(t, dtype=np.float64)
    d = np.zeros_like(t)
    for tk in (TAPS if starts is None else starts):
        dt = t - tk
        on = (dt > 0) & (dt < 8 * RING_TAU_US)
        if on.any():
            d[on] += RING_PX * np.exp(-dt[on] / RING_TAU_US) * np.sin(
                2 * math.pi * RING_HZ * dt[on] / 1e6)
    return d


# Touch edges: frame 60 a third of the way down (on), frame 100 just after
# its middle (off), in the blanking after frame 150 (on: every row of 150
# dark, every row of 151 lit, none partly), frame 200 near its top (off).
# The counter skips 4: one edge the Pico saw but did not send.
EDGES = [(int(round(frame_mid(60) - 5_000)), 1), (int(round(frame_mid(100) + 3_000)), 0),
         (int(round(frame_mid(150) + READOUT_US / 2 + 1_500)), 1),
         (int(round(frame_mid(200) - 14_500)), 0)]
EDGE_COUNTERS = [1, 2, 3, 5]
EDGE_FRAMES = [60, 100, 151, 200]
TOUCH = ("bear_ptp", 2, 131)


def set_stamp(header_stamp, us):
    header_stamp.sec, header_stamp.nanosec = int(us // 1_000_000), int(us % 1_000_000) * 1000


def write_bag(path, frames=True, imu=True, timing=True, settled_from=0, image_lead_us=0,
              pre_dip_us=0, pre_dip_frac=0.5, small_from=None, corrupt=(), edges=None,
              edge_stream=TOUCH, edge_topic="/bear_ptp/samples"):
    """image_lead_us > 0: the image starts moving that long BEFORE each tap
    (a hand coming into view), and the tap itself does not jolt it.
    pre_dip_us > 0: each knock rings, a dip in |a| at the tap and the larger
    spike that much later, the dip pre_dip_frac of the spike's height.
    small_from: frames from that index on are half size (a mode change).
    corrupt: {frame index: "truncated" | "garbage" | "empty"}.
    edges: [(t_us, level), ...]: an LED in view follows them, and they are
    recorded on edge_topic as edge_stream (source, node, report): report
    131 as the touch input sends them, [level, counter]; else as led_sync,
    [level]."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    topics = []
    if frames:
        topics.append(("/camera/image_raw/compressed", "sensor_msgs/msg/CompressedImage"))
    if timing:
        topics.append(("/camera/frame_timing", "bear_ptp_msgs/msg/FrameTiming"))
    if imu:
        topics.append(("/direct_imu/samples", "bear_ptp_msgs/msg/SensorSample"))
    if edges:
        topics.append((edge_topic, "bear_ptp_msgs/msg/SensorSample"))
    for name, kind in topics:
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=kind,
                                                     serialization_format="cdr"))
    records = []
    if frames:
        starts = [tk - image_lead_us for tk in TAPS]
        cam = RollingShutterCamera(WIDTH, HEIGHT, PERIOD_US, READOUT_US, EXPOSURE_US,
                                   first_frame_us=T0, shift=lambda t: ring(t, starts),
                                   noise=0.004, seed=5, led_edges=edges or ())
        small = RollingShutterCamera(WIDTH // 2, HEIGHT // 2, PERIOD_US, READOUT_US,
                                     EXPOSURE_US, first_frame_us=T0, noise=0.004, seed=6)
        corrupt = dict(corrupt)
        for k in range(N_FRAMES):
            stamp = int(round(frame_mid(k)))
            img = CompressedImage()
            set_stamp(img.header.stamp, stamp)
            img.header.frame_id = "camera"
            img.format = "jpeg"
            is_small = small_from is not None and k >= small_from
            data = (small if is_small else cam).jpeg(k, quality=92, color=False)
            kind = corrupt.get(k)
            if kind == "truncated":
                data = data[:len(data) // 2]
            elif kind == "garbage":
                data = b"\xff\xd8" + bytes(200)
            elif kind == "empty":
                data = b""
            img.data = data
            records.append((stamp + 40_000, "/camera/image_raw/compressed", img))
            if timing:
                ft = FrameTiming()
                ft.header = img.header
                ft.width, ft.height = (WIDTH // 2, HEIGHT // 2) if is_small else (WIDTH, HEIGHT)
                ft.readout_us = READOUT_US
                ft.exposure_us = EXPOSURE_US
                ft.exposure_known = True
                ft.fit_ready = True
                ft.fit_settled = k >= settled_from
                ft.sequence = k + 1
                ft.index = k
                ft.clock = 5
                records.append((stamp + 40_001, "/camera/frame_timing", ft))
    if imu:
        rng = np.random.default_rng(1)
        n = int(N_FRAMES * PERIOD_US / 1e6 * IMU_HZ)
        t = T0 - 200_000 + np.round(np.arange(n) * 1e6 / IMU_HZ + 731).astype(np.int64)
        a = G + rng.normal(0, 0.05, n)
        for tk in TAPS:
            if pre_dip_us:
                a = a - pre_dip_frac * spike(t - tk)
                a = a + spike(t - tk - pre_dip_us)
            else:
                a = a + spike(t - tk)
        for i, (ti, ai) in enumerate(zip(t, a)):
            s = SensorSample()
            set_stamp(s.header.stamp, int(ti))
            s.source, s.node, s.report = "direct_imu", 0, 1
            s.unit = "m/s^2"
            s.values = [0.0, 0.0, float(ai)]
            s.seq = i
            records.append((int(ti) + 3_000, "/direct_imu/samples", s))
    for (t_edge, level), counter in zip(edges or (), EDGE_COUNTERS):
        s = SensorSample()
        set_stamp(s.header.stamp, t_edge)
        s.source, s.node, s.report = edge_stream
        s.unit = ""
        # A touch input (report 131, or gpio_edges' source "touch") counts its edges.
        touch = edge_stream[2] == 131 or edge_stream[0] == "touch"
        s.values = [float(level), float(counter)] if touch else [float(level)]
        s.status = 0
        s.clock = 1 if edge_stream[2] == 131 else 5
        records.append((t_edge + 6_000, edge_topic, s))
    for t_rec, topic, msg in sorted(records, key=lambda r: r[0]):
        writer.write(topic, serialize_message(msg), int(t_rec) * 1000)
    del writer
    return str(path)


@pytest.fixture(scope="module")
def bag(tmp_path_factory):
    return write_bag(tmp_path_factory.mktemp("rec") / "taps")


@pytest.fixture(scope="module")
def analysed(bag, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("out"))
    frames, streams = review.read_bags([bag], out, log=None or (lambda *a: None))
    review.fill_untimed(frames)
    taps, samples, peak = review.find_taps(frames, streams, "direct_imu:0:1",
                                           log=lambda *a: None)
    return SimpleNamespace(out=out, frames=frames, streams=streams, taps=taps,
                           samples=samples, peak=peak)


def test_bag_is_read_into_frames_on_disk_and_an_accelerometer(analysed):
    frames = analysed.frames
    assert len(frames) == N_FRAMES
    assert all(f.timed and f.settled and not f.provisional for f in frames)
    assert frames[0].stamp_us == T0 and frames[0].height == HEIGHT
    assert frames[0].readout_us == READOUT_US
    assert all(os.path.exists(f.path) for f in frames)
    assert os.path.basename(frames[1].path) == review.stamp_name(frames[1].stamp_us)
    t, a = analysed.streams["direct_imu:0:1"]
    assert t.size > 4000 and np.all(np.diff(t) > 0)
    assert abs(np.median(a) - G) < 0.05


def test_every_tap_is_found_in_its_true_frame(analysed):
    taps = analysed.taps
    assert len(taps) == len(TAPS)
    for tap, truth, k in zip(taps, TAPS, TRUTH_FRAMES):
        # Within a 500 Hz sample period of the tap: timed from where the
        # spike leaves the noise.
        assert abs(tap["imu_onset_us"] - truth) < 2_000, tap
        assert tap["imu_frame"] == k, (tap, k)
        assert tap["valid"], tap


def test_the_onset_rows_are_where_the_tap_was_exposed(analysed):
    for tap, truth, k in zip(analysed.taps, TAPS, TRUTH_FRAMES):
        first = frame_mid(k) - READOUT_US / 2
        true_row = min(max((truth - first) / READOUT_US * (HEIGHT - 1), 0), HEIGHT - 1)
        # 2.5 ms of IMU onset error is ~20 rows at 125 us a row.
        assert abs(tap["imu_row"] - true_row) < 25, (tap, true_row)


def test_the_camera_sees_each_tap_in_the_same_frame_or_the_next_a_few_ms_late(analysed):
    for i, (tap, k) in enumerate(zip(analysed.taps, TRUTH_FRAMES)):
        assert tap["camera_frame"] in (k, k + 1), tap
        if i == 3:
            # In the blanking no row is exposed: the onset is interpolated
            # across the gap (period - readout, 3.3 ms), either side of the tap.
            assert abs(tap["lag_us"]) <= PERIOD_US - READOUT_US + 1_000, tap
        else:
            assert 0.0 <= tap["lag_us"] <= 8_000, tap
    # Mid-readout taps: the very same frame.
    for i in (0, 2, 4):
        assert analysed.taps[i]["frames_apart"] == 0, analysed.taps[i]


def test_a_tap_in_the_blanking_belongs_to_the_next_frame(analysed):
    tap = analysed.taps[3]
    assert tap["imu_frame"] == 186 and tap["imu_note"] == "blanking"
    assert tap["imu_row"] == 0.0
    assert tap["camera_frame"] == 186


def test_locate_maps_instants_to_frames_and_rows(analysed):
    frames = analysed.frames
    starts = np.array([f.first_row_us() for f in frames])
    k, row, note = review.locate(frames, starts, frame_mid(10))
    assert (k, note) == (10, "") and row == pytest.approx((HEIGHT - 1) / 2)
    k, row, note = review.locate(frames, starts, frame_mid(10) - READOUT_US / 2)
    assert (k, round(row)) == (10, 0)
    assert review.locate(frames, starts, T0 - 1_000_000)[0] is None
    assert review.locate(frames, starts, frame_mid(N_FRAMES + 3))[0] is None
    assert review.locate(frames, starts, None) == (None, None, "-")


def test_report_and_csv(analysed):
    lines = review.report_lines(analysed.taps, analysed.frames)
    assert len(lines) == len(TAPS) + 2
    assert "same frame 4, next frame 1" in lines[-1] or "same frame 5" in lines[-1]
    path = os.path.join(analysed.out, "taps.csv")
    review.write_csv(path, analysed.taps, analysed.frames)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert [int(r["imu_frame"]) for r in rows] == TRUTH_FRAMES
    assert rows[0]["imu_frame_file"] == os.path.basename(analysed.frames[50].path)
    assert all(r["valid"] == "1" for r in rows)


def test_taps_before_the_fit_settled_are_flagged(tmp_path):
    bag = write_bag(tmp_path / "early", settled_from=120)
    frames, streams = review.read_bags([bag], str(tmp_path / "out"), log=lambda *a: None)
    review.fill_untimed(frames)
    taps, _, _ = review.find_taps(frames, streams, "direct_imu:0:1", log=lambda *a: None)
    assert "not settled" in taps[0]["note"] and "not settled" in taps[1]["note"]
    assert taps[2]["note"] == ""


def test_camera_and_imu_in_separate_bags(tmp_path):
    cam = write_bag(tmp_path / "cam", imu=False)
    imu = write_bag(tmp_path / "imu", frames=False, timing=False)
    frames, streams = review.read_bags([cam, imu], str(tmp_path / "out"), log=lambda *a: None)
    assert len(frames) == N_FRAMES and "direct_imu:0:1" in streams


def test_main_without_gui(bag, tmp_path, capsys):
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 0
    out = capsys.readouterr().out
    assert "reference direct_imu:0:1" in out and "same frame" in out
    assert os.path.exists(tmp_path / "r" / "taps.csv")
    # Again: the frames are already on disk and are reused.
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 0


def test_main_explains_a_missing_imu(tmp_path, capsys):
    bag = write_bag(tmp_path / "noimu", imu=False)
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 1
    assert "no accelerometer" in capsys.readouterr().err


@pytest.mark.parametrize("frac", [0.5, 0.2])
def test_a_ringing_knock_is_timed_from_its_first_swing(tmp_path, frac):
    # A dip at the knock, the larger spike 12 ms later: the bump began at the
    # dip, and the frame it happened in is the dip's, even when the dip is
    # only a fifth of the spike (below 0.3 x the peak, which the first
    # version took as the level and so missed: 2026-11-22, bump 6).
    bag = write_bag(tmp_path / "ring", pre_dip_us=12_000, pre_dip_frac=frac)
    frames, streams = review.read_bags([bag], str(tmp_path / "out"), log=lambda *a: None)
    review.fill_untimed(frames)
    taps, _, _ = review.find_taps(frames, streams, "direct_imu:0:1", log=lambda *a: None)
    assert len(taps) == len(TAPS)
    for tap, truth, k in zip(taps, TAPS, TRUTH_FRAMES):
        assert abs(tap["imu_onset_us"] - truth) < 2_500, tap
        assert tap["largest_swing_onset_us"] - truth > 8_000, tap
        assert tap["imu_frame"] == k


def test_first_motion_needs_a_quiet_lead_in():
    t = np.arange(0, 2_000_000, 2_000, dtype=np.int64)
    a = np.full(t.size, G)
    a[(t >= 1_000_000) & (t < 1_030_000)] += 5.0       # moving for 30 ms before the peak
    a[t == 1_030_000] += 20.0
    assert review.first_motion_us(t, a, 1_030_000, 20.0) == pytest.approx(1_000_000, abs=2_000)
    # Already moving 60 ms before the peak, past the 50 ms looked back: the
    # first swing is out of reach, so no answer rather than a wrong one.
    early = a.copy()
    early[(t >= 970_000) & (t < 1_000_000)] += 5.0
    assert review.first_motion_us(t, early, 1_030_000, 20.0) is None
    assert review.first_motion_us(t[:3], a[:3], 1_030_000, 20.0) is None


def test_first_motion_level_follows_the_noise():
    # Noisy baseline (sigma 0.3): a first swing of 1.0 is under 6 sigma and
    # is not taken for the start; one of 3.0 is.
    rng = np.random.default_rng(4)
    t = np.arange(0, 2_000_000, 2_000, dtype=np.int64)
    base = G + rng.normal(0, 0.3, t.size)
    for first, expect in ((1.0, 1_020_000), (3.0, 1_000_000)):
        a = base.copy()
        a[(t >= 1_000_000) & (t < 1_010_000)] += first
        a[(t >= 1_020_000) & (t < 1_040_000)] += 15.0
        got = review.first_motion_us(t, a, 1_030_000, 15.0)
        assert got == pytest.approx(expect, abs=2_500), (first, got)


def test_corrupt_frames_are_left_out_not_fatal(tmp_path):
    bag = write_bag(tmp_path / "bad", corrupt={30: "truncated", 31: "garbage", 200: "empty"})
    out = str(tmp_path / "out")
    frames, streams = review.read_bags([bag], out, log=lambda *a: None)
    review.fill_untimed(frames)
    taps, _, _ = review.find_taps(frames, streams, "direct_imu:0:1", log=lambda *a: None)
    assert [f.corrupt for f in frames].count(True) >= 2
    assert [t["imu_frame"] for t in taps] == TRUTH_FRAMES
    # A frame half-written by an interrupted run is written again.
    with open(frames[100].path, "wb") as f:
        f.write(b"\xff\xd8 half")
    frames2, _ = review.read_bags([bag], out, log=lambda *a: None)
    with open(frames2[100].path, "rb") as f:
        assert len(f.read()) > 1000
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    win = review.Review(plt, frames, streams, "direct_imu:0:1", taps, [])
    try:
        for k in (30, 31, 32, 200, 201):
            win.show_frame(k)
            assert win.k == k
        win.show_frame(31)
        assert "CORRUPT" in win.fig._suptitle.get_text()
        win.fig.canvas.draw()
    finally:
        plt.close(win.fig)


def test_a_mode_change_mid_recording(tmp_path):
    bag = write_bag(tmp_path / "mode", small_from=128)
    frames, streams = review.read_bags([bag], str(tmp_path / "out"), log=lambda *a: None)
    review.fill_untimed(frames)
    taps, samples, _ = review.find_taps(frames, streams, "direct_imu:0:1", log=lambda *a: None)
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    win = review.Review(plt, frames, streams, "direct_imu:0:1", taps, samples)
    try:
        win.show_frame(127)
        win.step(1)
        assert win.k == 128 and "frame 128 " in win.fig._suptitle.get_text()
        assert not win.diff.get_array().any()        # no difference across the change
        win.toggle_play()
        win._tick()
        assert win.k == 129 and win.playing
        win.fig.canvas.draw()
    finally:
        plt.close(win.fig)


def test_window_survives_garbage_collection(analysed):
    # main() used to drop the Review; matplotlib holds its callbacks weakly,
    # so after a collection every key, button and the slider went dead and
    # the window sat on its first frame (2026-11-22, the user's report).
    import gc
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent
    review.Review(plt, analysed.frames, analysed.streams, "direct_imu:0:1",
                  analysed.taps, analysed.samples)
    fig = plt.gcf()
    try:
        gc.collect()
        event = KeyEvent("key_press_event", fig.canvas, "right")
        if hasattr(event, "_process"):
            event._process()
        else:  # matplotlib < 3.8
            fig.canvas.callbacks.process("key_press_event", event)
        assert fig.bear_review.k == 51
        click(fig.bear_review, fig.bear_review.buttons[3].ax)
        assert fig.bear_review.k == 52
    finally:
        plt.close(fig)


def test_motion_well_before_the_bump_is_not_the_tap(tmp_path):
    # The image moves 80 ms before each IMU bump (the hand on its way): the
    # onset is found but cannot be the tap jolting the camera.
    bag = write_bag(tmp_path / "hand", image_lead_us=80_000)
    frames, streams = review.read_bags([bag], str(tmp_path / "out"), log=lambda *a: None)
    review.fill_untimed(frames)
    taps, _, _ = review.find_taps(frames, streams, "direct_imu:0:1", log=lambda *a: None)
    early = [t for t in taps if t["camera_onset_us"] is not None]
    assert early
    for t in early:
        assert not t["valid"] and t["note"].startswith("camera motion began")
        assert t["lag_us"] < -review.EARLY_LIMIT_US
    lines = review.report_lines(taps, frames)
    assert any("judge the frames by eye" in line for line in lines)


@pytest.fixture
def window(analysed):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    win = review.Review(plt, analysed.frames, analysed.streams, "direct_imu:0:1",
                        analysed.taps, analysed.samples)
    yield win
    plt.close(win.fig)


def click(win, ax, x=0.5, y=0.5):
    """A real left click (press and release) at (x, y) of ax, in axes fractions."""
    from matplotlib.backend_bases import MouseEvent
    px, py = ax.transAxes.transform((x, y))
    for name in ("button_press_event", "button_release_event"):
        event = MouseEvent(name, win.fig.canvas, px, py, button=1)
        if hasattr(event, "_process"):
            event._process()
        else:  # matplotlib < 3.8
            win.fig.canvas.callbacks.process(name, event)


def test_window_opens_on_the_first_bump_with_its_filmstrip(window):
    assert window.k == 50
    assert "bump 1 of 5" in window.info.get_text()
    assert window.strip_k == list(range(47, 54))
    centre = window.ax_strip[3]
    assert centre.spines["left"].get_edgecolor()[:3] == pytest.approx((0.0, 0.75, 0.75), abs=0.01)
    # Titled with the frame and its time from the bump's IMU onset.
    assert centre.get_title().startswith("50 ") and centre.get_title().endswith(" ms")
    assert window.strip_lines       # the IMU onset's row on its thumbnail
    assert "buttons or keys" in window.info.get_text()


def test_keys_step_frames_and_bumps(window):
    from types import SimpleNamespace as N
    window.on_key(N(key="right"))
    assert window.k == 51
    window.on_key(N(key="shift+right"))
    assert window.k == 61
    window.on_key(N(key="up"))                  # the next bump after frame 61
    assert window.k == 95 and window.tap_i == 1
    lo, hi = window.ax_t.get_xlim()
    assert hi - lo == pytest.approx(0.3)
    window.on_key(N(key="down"))
    assert window.k == 50 and window.tap_i == 0
    window.on_key(N(key="down"))                # wraps round to the last
    assert window.k == 225 and window.tap_i == len(TAPS) - 1
    window.on_key(N(key="up"))                  # and forward again to the first
    assert window.k == 50
    window.on_key(N(key="f"))
    assert window.ax_t.get_xlim()[1] > 8.0
    window.on_key(N(key="left"))
    assert window.k == 49


def test_buttons_work_with_the_mouse(window):
    labels = [b.label.get_text() for b in window.buttons]
    assert labels == ["|< bump", "< frame", "play", "frame >", "bump >|", "whole"]
    click(window, window.buttons[3].ax)
    assert window.k == 51
    click(window, window.buttons[1].ax)
    click(window, window.buttons[1].ax)
    assert window.k == 49
    click(window, window.buttons[4].ax)
    assert window.k == 50                        # the bump is just after frame 49
    click(window, window.buttons[4].ax)
    assert window.k == 95
    click(window, window.buttons[0].ax)
    assert window.k == 50


def test_slider_and_frame_stay_in_step(window):
    window.slider.set_val(140)
    assert window.k == 140
    window.show_frame(141)
    assert int(window.slider.val) == 141
    click(window, window.slider.ax, x=0.1)      # a tenth of the way along
    assert window.k == round(0.1 * (len(window.frames) - 1))
    assert int(window.slider.val) == window.k


def test_play_steps_frames_until_paused(window):
    window.toggle_play()
    assert window.playing and window.play_button.label.get_text() == "pause"
    k = window.k
    for _ in range(5):
        window._tick()
    assert window.k == k + 5
    window.on_key(SimpleNamespace(key=" "))
    assert not window.playing and window.play_button.label.get_text() == "play"
    window._tick()
    assert window.k == k + 5
    window.show_frame(len(window.frames) - 2)
    window.toggle_play()
    window._tick()
    window._tick()                               # stops at the last frame
    assert window.k == len(window.frames) - 1 and not window.playing


def test_clicks_on_the_plot_and_the_filmstrip(window):
    window.on_click(SimpleNamespace(inaxes=window.ax_t, button=1,
                                    xdata=(frame_mid(140) - T0) / 1e6))
    assert window.k == 140
    click(window, window.ax_strip[0])
    assert window.k == 137
    click(window, window.ax_strip[6])
    assert window.k == 140
    window.fig.canvas.draw()


# -- touch edges --------------------------------------------------------------------------------

def edge_truth(k, t_us):
    """The camera model's own answer for edge t_us in frame k: the row whose
    mid-exposure it is, and the rows the LED lit for part of their exposure."""
    cam = RollingShutterCamera(WIDTH, HEIGHT, PERIOD_US, READOUT_US, EXPOSURE_US,
                               first_frame_us=T0, led_edges=EDGES)
    row = (t_us - (frame_mid(k) - READOUT_US / 2)) / READOUT_US * (HEIGHT - 1)
    frac = cam.led_fraction(k)
    partly = [r for r in range(HEIGHT) if 1e-6 < frac[r] < 1 - 1e-6]
    return row, partly, frac


@pytest.fixture(scope="module")
def edge_bag(tmp_path_factory):
    return write_bag(tmp_path_factory.mktemp("rec") / "edges", edges=EDGES)


@pytest.fixture(scope="module")
def edged(edge_bag, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("out"))
    frames, streams, edges = review.read_bags([edge_bag], out, log=lambda *a: None,
                                              with_edges=True)
    review.fill_untimed(frames)
    taps, samples, _ = review.find_taps(frames, streams, "direct_imu:0:1", log=lambda *a: None)
    located = review.locate_edges(frames, edges)
    return SimpleNamespace(out=out, frames=frames, streams=streams, edges=edges,
                           located=located, taps=taps, samples=samples)


def test_touch_edges_are_read_from_their_sensor_samples(edged, edge_bag, tmp_path):
    assert set(edged.edges) == {"bear_ptp:2:131"}
    got = edged.edges["bear_ptp:2:131"]
    assert [(e["t_us"], e["level"]) for e in got] == EDGES
    assert [e["counter"] for e in got] == EDGE_COUNTERS
    assert all(e["status"] == 0 for e in got)
    # Not an accelerometer: no |a| stream for it.
    assert set(edged.streams) == {"direct_imu:0:1"}
    # Existing callers: two values, as before.
    frames, streams = review.read_bags([edge_bag], str(tmp_path / "o"), log=lambda *a: None)
    assert len(frames) == N_FRAMES and set(streams) == {"direct_imu:0:1"}


def test_each_edge_falls_on_its_frame_and_row_as_the_camera_saw_it(edged):
    located = edged.located
    assert [e["frame"] for e in located] == EDGE_FRAMES
    assert [e["n"] for e in located] == [1, 2, 3, 4]
    for e, k, (t, level) in zip(located, EDGE_FRAMES, EDGES):
        assert e["level"] == level
        if k == 151:
            continue
        row, partly, frac = edge_truth(k, t)
        assert e["note"] == "" and e["row"] == pytest.approx(row, abs=0.5)
        # The row whose mid-exposure is the edge was lit for half of it.
        assert frac[int(round(e["row"]))] == pytest.approx(0.5, abs=0.07)
        # The rows lit partly are the model's (give or take a boundary row
        # exactly at an end of its exposure).
        first, last = e["lit"]
        assert e["lit_frame"] == k
        assert set(partly) <= set(range(first, last + 1))
        assert (last - first + 1) - len(partly) <= 2
    # Near the top: the partly lit rows are cut off by row 0.
    assert located[3]["lit"][0] == 0 and located[3]["row"] == pytest.approx(4, abs=0.5)
    assert located[1]["lost"] == 0 and located[3]["lost"] == 1

    # Across the counter's wrap: none lost; a board that restarted: not lost.
    def counted(counters):
        edges = {"bear_ptp:2:131": [dict(t_us=t, level=lv, counter=c, status=0, clock=1,
                                         stream="bear_ptp:2:131")
                                    for (t, lv), c in zip(EDGES, counters)]}
        return [e["lost"] for e in review.locate_edges(edged.frames, edges)]
    assert counted([65534, 65535, 0, 2]) == [0, 0, 0, 1]
    assert counted([500, 501, 1, 2]) == [0, 0, 0, 0]


def test_an_edge_in_the_blanking_belongs_to_the_next_frame_and_lights_no_row_partly(edged):
    e = edged.located[2]
    assert (e["frame"], e["row"], e["note"]) == (151, 0.0, "blanking")
    assert e["lit"] is None and e["lit_frame"] is None
    # The camera agrees: frame 150 all dark, 151 all lit.
    _, partly150, frac150 = edge_truth(150, e["t_us"])
    _, partly151, frac151 = edge_truth(151, e["t_us"])
    assert not partly150 and not partly151
    assert frac150.max() == 0.0 and frac151.min() == 1.0


def test_the_image_shows_the_led_step_at_the_located_row(edged):
    from bear_ptp_camera import jpeg
    e = edged.located[0]
    with open(edged.frames[60].path, "rb") as f:
        gray = jpeg.decode_gray(f.read(), reduce=1)
    rows = gray.mean(axis=1)
    first, last = e["lit"]
    dark, lit = rows[:first - 2].mean(), rows[last + 3:].mean()
    assert lit - dark > 40                       # the LED, rows after the edge
    half = 0.5 * (dark + lit)
    crossing = int(np.argmax(rows > half))
    assert abs(crossing - e["row"]) <= 3


def test_edge_report_and_csv(edged):
    lines = review.edge_report_lines(edged.located, edged.frames)
    assert len(lines) == len(EDGES) + 2
    assert "151 row 0 (blanking)" in lines[3] and "none" in lines[3]
    assert "1 edge(s) lost" in lines[4]
    assert lines[-1].startswith("4 edges, 4 within the frames (1 in the blanking")
    path = os.path.join(edged.out, "edges.csv")
    review.write_edges_csv(path, edged.located, edged.frames)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert [int(r["frame"]) for r in rows] == EDGE_FRAMES
    assert [r["level"] for r in rows] == ["1", "0", "1", "0"]
    assert rows[2]["note"] == "blanking" and rows[2]["lit_first_row"] == ""
    assert rows[0]["frame_file"] == os.path.basename(edged.frames[60].path)
    assert int(rows[0]["lit_first_row"]) < float(rows[0]["row"]) < int(rows[0]["lit_last_row"])
    assert rows[3]["lost_before"] == "1"


def test_select_edges():
    edges = {"bear_ptp:2:131": [1], "direct_imu:0:131": [2], "led_sync:0:0": [3],
             "touch:0:27": [4]}
    assert set(review.select_edges(edges)[0]) == {"bear_ptp:2:131", "direct_imu:0:131",
                                                  "touch:0:27"}
    assert review.select_edges(edges, "none") == ({}, [])
    assert review.select_edges(edges, "led_sync:0:0, bear_ptp:9:131") == (
        {"led_sync:0:0": [3]}, ["bear_ptp:9:131"])
    assert review.select_edges({"led_sync:0:0": [3]}, "auto") == ({}, [])


@pytest.fixture
def edge_window(edged):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    win = review.Review(plt, edged.frames, edged.streams, "direct_imu:0:1", edged.taps,
                        edged.samples, edges=edged.located)
    yield win
    plt.close(win.fig)


def edge_lines(ax):
    from matplotlib.colors import to_rgb
    return [line for line in ax.get_lines()
            if to_rgb(line.get_color()) == pytest.approx(to_rgb(review.EDGE_COLOR))]


def test_edges_are_marked_on_the_time_plot(edge_window):
    marks = edge_lines(edge_window.ax_t)
    t0 = edge_window.t0
    assert [line.get_xdata()[0] for line in marks] == pytest.approx(
        [(t - t0) / 1e6 for t, _ in EDGES])
    assert [line.get_linestyle() for line in marks] == ["-", ":", "-", ":"]
    labels = [t.get_text() for t in edge_window.ax_t.get_legend().get_texts()]
    assert "touch edge: on" in labels and "touch edge: off" in labels
    assert "IMU onset" in labels
    edge_window.fig.canvas.draw()


def test_the_frame_holding_an_edge_shows_its_row(edge_window, edged):
    e = edged.located[0]
    edge_window.show_frame(60)
    text = edge_window.info.get_text().replace("\n  ", " ")
    assert ("touch edge 1 (on) at row %d, rows %d..%d lit partly (exposure 2.0 ms)"
            % (round(e["row"]), e["lit"][0], e["lit"][1])) in text
    rows = [line for line in edge_window.row_lines
            if line.get_color() == review.EDGE_COLOR]
    assert len(rows) == 2                        # the frame and the difference image
    image_rows = edge_window.img.get_array().shape[0]
    assert rows[0].get_ydata()[0] == pytest.approx(
        e["row"] / (HEIGHT - 1) * (image_rows - 1))
    # Its frame outlined green in the filmstrip, its row drawn on it.
    centre = edge_window.ax_strip[3]
    assert edge_window.strip_k[3] == 60
    from matplotlib.colors import to_rgb
    assert centre.spines["left"].get_edgecolor()[:3] == pytest.approx(
        to_rgb(review.EDGE_COLOR), abs=0.01)
    assert any(line.get_color() == review.EDGE_COLOR for line in edge_window.strip_lines)
    edge_window.show_frame(151)
    text = edge_window.info.get_text().replace("\n  ", " ")
    assert "touch edge 3 (on) in the blanking before this frame" in text
    assert "no row exposed across it" in text
    edge_window.show_frame(61)
    assert "touch edge" not in edge_window.info.get_text()
    edge_window.fig.canvas.draw()


def test_keys_and_buttons_go_edge_to_edge(edge_window):
    from types import SimpleNamespace as N
    assert edge_window.k == 50                   # opens on the first bump, as before
    edge_window.on_key(N(key="e"))
    assert edge_window.k == 60 and edge_window.edge_i == 0
    lo, hi = edge_window.ax_t.get_xlim()
    assert hi - lo == pytest.approx(0.3)
    edge_window.on_key(N(key="e"))
    assert edge_window.k == 100
    edge_window.on_key(N(key="]"))
    assert edge_window.k == 151 and edge_window.edge_i == 2
    edge_window.on_key(N(key="E"))
    assert edge_window.k == 100
    edge_window.on_key(N(key="["))
    assert edge_window.k == 60
    edge_window.on_key(N(key="E"))               # wraps round to the last
    assert edge_window.k == 200 and edge_window.edge_i == 3
    edge_window.on_key(N(key="e"))               # and on to the first
    assert edge_window.k == 60
    labels = [b.label.get_text() for b in edge_window.buttons]
    assert labels[-2:] == ["|< edge", "edge >|"]
    click(edge_window, edge_window.buttons[-1].ax)
    assert edge_window.k == 100
    click(edge_window, edge_window.buttons[-2].ax)
    assert edge_window.k == 60
    assert "e/E or ]/[: edge" in edge_window.info.get_text()


def test_main_with_an_imu_and_edges(edge_bag, tmp_path, capsys):
    assert review.main([edge_bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 0
    out = capsys.readouterr().out
    assert "reference direct_imu:0:1" in out and "edges: bear_ptp:2:131 (4)" in out
    assert "4 edges, 4 within the frames" in out
    assert "edges stamped on the mesh's clock (clock 1)" in out
    assert os.path.exists(tmp_path / "r" / "taps.csv")
    assert os.path.exists(tmp_path / "r" / "edges.csv")
    assert review.main([edge_bag, "--out", str(tmp_path / "r"), "--no-gui",
                        "--edges", "none"]) == 0
    assert "edges: none" in capsys.readouterr().out
    assert review.main([edge_bag, "--out", str(tmp_path / "r"), "--no-gui",
                        "--edges", "bear_ptp:9:131"]) == 1
    assert "no edge stream bear_ptp:9:131; recorded: bear_ptp:2:131" in capsys.readouterr().err


def test_a_bag_with_frames_and_edges_but_no_imu_opens(tmp_path, capsys):
    bag = write_bag(tmp_path / "ledonly", imu=False, edges=EDGES)
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 0
    out = capsys.readouterr().out
    assert "accelerometers: none; edges: bear_ptp:2:131 (4)" in out
    assert "the edges only, no bumps" in out
    assert os.path.exists(tmp_path / "r" / "edges.csv")
    assert not os.path.exists(tmp_path / "r" / "taps.csv")
    # Naming an accelerometer that is not there is still an error.
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui",
                        "--imu", "direct_imu:0:1"]) == 1
    assert "no stream direct_imu:0:1" in capsys.readouterr().err

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames, streams, edges = review.read_bags([bag], str(tmp_path / "r"), log=lambda *a: None,
                                              with_edges=True)
    review.fill_untimed(frames)
    win = review.Review(plt, frames, streams, None, [], [],
                        edges=review.locate_edges(frames, edges))
    try:
        assert win.k == 60                       # opens on the first edge
        assert "touch edge 1 (on) at row" in win.info.get_text()
        assert win.strip_k[3] == 60 and win.ax_strip[3].get_title().startswith("60 ")
        assert "from touch edge 1" in win.fig._suptitle.get_text()
        assert len(edge_lines(win.ax_t)) == len(EDGES)
        win.on_key(SimpleNamespace(key="up"))    # no bumps: nothing happens
        assert win.k == 60
        win.on_key(SimpleNamespace(key="e"))
        assert win.k == 100
        win.fig.canvas.draw()
    finally:
        plt.close(win.fig)


def test_led_sync_edges_are_shown_when_asked_for(tmp_path, capsys):
    bag = write_bag(tmp_path / "ledsync", imu=False, edges=EDGES, edge_stream=("led_sync", 0, 0),
                    edge_topic="/led_sync/edges")
    # Not report 131: auto leaves them out, and with no IMU that is an error.
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 1
    assert "no accelerometer" in capsys.readouterr().err
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui",
                        "--edges", "led_sync:0:0"]) == 0
    out = capsys.readouterr().out
    assert "edges: led_sync:0:0 (4)" in out and "151 row 0 (blanking)" in out
    assert "mesh's clock" not in out             # led_sync: the camera host's clock
    frames, _, edges = review.read_bags([bag], str(tmp_path / "r"), log=lambda *a: None,
                                        with_edges=True)
    review.fill_untimed(frames)
    located = review.locate_edges(frames, edges)
    assert [e["counter"] for e in located] == [None] * 4
    assert [e["frame"] for e in located] == EDGE_FRAMES
    assert review.edge_kind(located[0]) == "LED edge"


def test_gpio_edges_touch_input_is_read_as_a_touch_input(tmp_path, capsys):
    # gpio_edges on the camera host: stream touch:0:27 on /touch/edges,
    # values [level, line_seqno], clock 5 (the camera's own clock).
    bag = write_bag(tmp_path / "gpio", imu=False, edges=EDGES, edge_stream=("touch", 0, 27),
                    edge_topic="/touch/edges")
    assert review.main([bag, "--out", str(tmp_path / "r"), "--no-gui"]) == 0   # auto
    out = capsys.readouterr().out
    assert "edges: touch:0:27 (4)" in out and "mesh's clock" not in out
    assert review.main([bag, "--out", str(tmp_path / "r2"), "--no-gui",
                        "--edges", "touch:0:27"]) == 0
    assert "edges: touch:0:27 (4)" in capsys.readouterr().out
    frames, _, edges = review.read_bags([bag], str(tmp_path / "r"), log=lambda *a: None,
                                        with_edges=True)
    review.fill_untimed(frames)
    located = review.locate_edges(frames, edges)
    assert [e["counter"] for e in located] == EDGE_COUNTERS
    assert [e["frame"] for e in located] == EDGE_FRAMES
    assert review.edge_kind(located[0]) == "touch edge"

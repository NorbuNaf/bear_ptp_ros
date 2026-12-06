"""The live plot: its rolling buffers, its figure (drawn off screen), its node."""

import datetime as dt
import os
import random
import re

import pytest

from bear_ptp_timeline.rolling import AGE_SAMPLES, RollingStreams, magnitude, median

NOW = 1_790_000_000_000_000                 # 2026-09-21 14:13:20 UTC
NOW_S = NOW / 1e6
UTC = dt.timezone.utc


def test_samples_are_placed_by_stamp_and_trimmed_to_the_window():
    data = RollingStreams(window_s=2.0)
    # Arrival order is not stamp order; the snapshot is in stamp order.
    for stamp in (NOW - 500_000, NOW - 1_500_000, NOW - 3_000_000, NOW - 1_000_000):
        assert data.add_sample("bear_ptp:3:1", stamp, "m/s^2", [0.0, 3.0, 4.0], stamp + 2_500)
    snap = data.snapshot(NOW)
    x, v, age_ms = snap["streams"]["bear_ptp:3:1"]
    assert x == [-1.5, -1.0, -0.5]          # 3 s ago is outside the 2 s window
    assert v == [5.0, 5.0, 5.0]
    assert age_ms == pytest.approx(2.5)


def test_only_stamped_accelerometers_are_drawn():
    data = RollingStreams()
    assert not data.add_sample("bear_ptp:2:129", NOW, "rad/s", [1, 2, 3], NOW)
    assert not data.add_sample("direct_imu:0:5", NOW, "", [0, 0, 0, 1], NOW)
    assert not data.add_sample("bear_ptp:3:1", 0, "m/s^2", [0, 0, 9.8], NOW)
    assert not data.add_sample("bear_ptp:3:1", NOW, "m/s^2", [9.8], NOW)
    assert data.skipped == 4
    assert data.snapshot(NOW)["streams"] == {}


def test_age_shows_another_hosts_clock_offset():
    # A stream stamped on a clock 30 ms ahead of this host's, 3 ms in transit:
    # it arrives "27 ms before it was taken".
    data = RollingStreams()
    for i in range(AGE_SAMPLES + 50):
        stamp = NOW - 1_000_000 + 8_000 * i
        data.add_sample("direct_imu:0:1", stamp, "m/s^2", [0, 0, 9.8], stamp - 30_000 + 3_000)
    _, _, age_ms = data.snapshot(NOW)["streams"]["direct_imu:0:1"]
    assert age_ms == pytest.approx(-27.0)


def test_only_valid_lags_are_plotted_but_the_latest_is_kept():
    data = RollingStreams(lag_history_s=60.0)
    data.add_alignment("bear_ptp:3:1", NOW - 90_000_000, 120.0, 0.9, True)    # too old
    data.add_alignment("bear_ptp:3:1", NOW - 4_000_000, -80.0, 0.95, True)
    data.add_alignment("bear_ptp:3:1", NOW - 2_000_000, 0.0, 0.2, False)
    snap = data.snapshot(NOW)
    assert snap["lags"]["bear_ptp:3:1"] == ([-4.0], [-80.0])
    assert snap["latest_lag"]["bear_ptp:3:1"] == (0.0, 0.2, False)


def test_a_stopped_stream_shows_no_age():
    data = RollingStreams(window_s=2.0)
    data.add_sample("direct_imu:0:1", NOW - 1_000_000, "m/s^2", [0, 0, 9.8], NOW - 998_000)
    assert data.snapshot(NOW)["streams"]["direct_imu:0:1"][2] == pytest.approx(2.0)
    x, _, age_ms = data.snapshot(NOW + 60_000_000)["streams"]["direct_imu:0:1"]
    assert x == [] and age_ms is None


def test_a_backward_step_of_this_hosts_clock_clears_what_was_drawn():
    data = RollingStreams(window_s=10.0)
    for i in range(100):
        stamp = NOW - 1_000_000 + 10_000 * i
        data.add_sample("bear_ptp:3:1", stamp, "m/s^2", [0, 0, 9.8], stamp + 2_000)
    data.add_alignment("bear_ptp:3:1", NOW - 1_000_000, 50.0, 0.9, True)
    assert len(data.snapshot(NOW)["streams"]["bear_ptp:3:1"][0]) == 100
    stepped = NOW - 60_000_000
    snap = data.snapshot(stepped)
    assert data.clock_steps == 1
    assert snap["streams"]["bear_ptp:3:1"][0] == []
    assert snap["lags"]["bear_ptp:3:1"] == ([], [])
    # Small jitter backwards is not a step.
    data.snapshot(stepped - 500_000)
    assert data.clock_steps == 1


def test_helpers():
    assert magnitude([3.0, 4.0, 0.0, 99.0]) == 5.0
    assert median([]) is None
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == 2.5
    with pytest.raises(ValueError):
        RollingStreams(window_s=0)


def test_figure_draws_streams_and_lags_off_screen():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bear_ptp_timeline.live_plot import Figure

    data = RollingStreams(window_s=5.0)
    for i in range(100):
        stamp = NOW - 4_000_000 + 40_000 * i
        data.add_sample("bear_ptp:3:1", stamp, "m/s^2", [0, 0, 9.8 + i % 3], stamp + 2_500)
        data.add_sample("direct_imu:0:1", stamp + 50_000, "m/s^2", [0, 0, 9.8], stamp)
    data.add_alignment("bear_ptp:3:1", NOW - 1_000_000, -75.0, 0.98, True)
    figure = Figure(plt, 5.0, 300.0, tz=UTC)
    try:
        figure.update(data.snapshot(NOW))
        figure.fig.canvas.draw()
        assert set(figure.lines) == {"bear_ptp:3:1", "direct_imu:0:1"}
        # Every point sits at its stamp's wall-clock time (Unix seconds).
        x = figure.lines["bear_ptp:3:1"].get_xdata()
        assert x[0] == pytest.approx((NOW - 4_000_000) / 1e6, abs=1e-6)
        assert x[-1] == pytest.approx((NOW - 4_000_000 + 40_000 * 99) / 1e6, abs=1e-6)
        assert figure.lag_lines["bear_ptp:3:1"].get_xdata()[0] == \
            pytest.approx(NOW_S - 1.0, abs=1e-6)
        assert figure.lag_ax.get_xlim() == pytest.approx((NOW_S - 300.0, NOW_S))
        ticks = [t.get_text() for t in figure.ax.get_xticklabels() if t.get_text()]
        assert ticks and all(t.startswith("14:13:") for t in ticks)
        assert "UTC, 2026-09-21" in figure.ax.get_xlabel()
        # Same colour for a stream in both panels.
        assert figure.lag_lines["bear_ptp:3:1"].get_color() == \
            figure.lines["bear_ptp:3:1"].get_color()
        labels = [t.get_text() for t in figure.ax.get_legend().get_texts()]
        assert "bear_ptp:3:1  age +2.5 ms" in labels
        assert "direct_imu:0:1  age -50.0 ms" in labels
        # The stream stamped 50 ms "ahead" widens the axis right of now.
        assert figure.ax.get_xlim()[1] > NOW_S
        lag_labels = [t.get_text() for t in figure.lag_ax.get_legend().get_texts()]
        assert lag_labels == ["bear_ptp:3:1  -75 µs  r 0.98"]
    finally:
        plt.close(figure.fig)


def test_a_stream_with_only_invalid_lags_is_in_the_legend():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bear_ptp_timeline.live_plot import Figure

    data = RollingStreams()
    for i in range(5):
        data.add_alignment("bear_ptp:3:1", NOW - 1_000_000 * i, 0.0, 0.12, False)
    figure = Figure(plt, 10.0, 300.0)
    try:
        figure.update(data.snapshot(NOW))
        figure.fig.canvas.draw()
        labels = [t.get_text() for t in figure.lag_ax.get_legend().get_texts()]
        assert labels == ["bear_ptp:3:1  latest estimate invalid (r 0.12)"]
        assert figure.lag_ax.get_ylim() == (-1000.0, 1000.0)
    finally:
        plt.close(figure.fig)


def test_edge_streams_are_kept_as_edges_not_skipped():
    data = RollingStreams(window_s=5.0)
    # The touch input on node 2 (report 0x83, values [level, counter]) and
    # led_sync's Pi GPIO edges (values [1] / [0]).
    assert data.add_sample("bear_ptp:2:131", NOW - 3_000_000, "", [1.0, 7.0], NOW)
    assert data.add_sample("bear_ptp:2:131", NOW - 2_500_000, "", [0.0, 8.0], NOW)
    assert data.add_sample("bear_ptp:2:131", NOW - 9_000_000, "", [1.0, 6.0], NOW)  # old
    assert data.add_sample("led_sync:0:0", NOW - 1_000_000, "", [1.0], NOW)
    # gpio_edges' kernel-stamped Pi GPIO27 edges (values [level, line_seqno]).
    assert data.add_sample("touch:0:27", NOW - 1_500_000, "", [1.0, 1.0], NOW)
    assert not data.add_sample("bear_ptp:2:131", 0, "", [1.0, 9.0], NOW)    # unstamped
    assert data.skipped == 1
    snap = data.snapshot(NOW)
    assert snap["edges"]["bear_ptp:2:131"] == ([-3.0, -2.5], [1, 0])
    assert snap["edges"]["led_sync:0:0"] == ([-1.0], [1])
    assert snap["edges"]["touch:0:27"] == ([-1.5], [1])
    assert snap["streams"] == {}
    # show_edges off: skipped, as before edges were drawn.
    off = RollingStreams(edges=False)
    assert not off.add_sample("bear_ptp:2:131", NOW, "", [1.0, 1.0], NOW)
    assert off.skipped == 1 and off.snapshot(NOW)["edges"] == {}


def test_figure_marks_edges_across_the_acceleration_panel():
    plt, figure = make_figure(window_s=5.0)
    try:
        data = RollingStreams(window_s=5.0)
        for i in range(100):
            stamp = NOW - 4_000_000 + 40_000 * i
            data.add_sample("bear_ptp:2:128", stamp, "m/s^2", [0, 0, 9.8 + i % 3], stamp + 2_500)
        for stamp, level in ((NOW - 3_000_000, 1), (NOW - 2_000_000, 0), (NOW - 1_000_000, 1)):
            data.add_sample("bear_ptp:2:131", stamp, "", [float(level), 1.0], stamp + 5_000)
        figure.update(data.snapshot(NOW))
        figure.fig.canvas.draw()
        rise, fall = figure.edge_marks["bear_ptp:2:131"]
        assert [seg[0][0] for seg in rise.get_segments()] == pytest.approx(
            [NOW_S - 3.0, NOW_S - 1.0], abs=1e-6)
        assert [seg[0][0] for seg in fall.get_segments()] == pytest.approx(
            [NOW_S - 2.0], abs=1e-6)
        # Full height of the panel, whatever |a| is: y in axes fractions.
        assert [p[1] for p in rise.get_segments()[0]] == [0.0, 1.0]
        assert rise.get_linestyle() != fall.get_linestyle()
        # The |a| range is the samples', not stretched to the markers.
        low, high = figure.ax.get_ylim()
        assert 9.0 < low and high < 12.5
        labels = [t.get_text() for t in figure.ax.get_legend().get_texts()]
        assert "bear_ptp:2:131 edges (solid: on, dashed: off)" in labels
        assert not any(label.startswith("bear_ptp:2:131 ") and "age" in label
                       for label in labels)
        # Zooming fits |a| to the samples alone too.
        figure.zoom(figure.ax, NOW_S - 2.0, 0.1)
        low, high = figure.ax.get_ylim()
        assert 9.0 < low and high < 12.5
    finally:
        plt.close(figure.fig)


def test_wall_text_is_the_time_of_day_resolved_to_the_span():
    from bear_ptp_timeline.live_plot import wall_text
    assert wall_text(NOW_S - 7.0, 10.0, UTC) == "14:13:13"
    assert wall_text(NOW_S - 2.5, 3.0, UTC) == "14:13:17.5"
    assert wall_text(NOW_S - 2.3456, 0.02, UTC) == "14:13:17.654"      # 2 ms ticks
    assert wall_text(NOW_S - 2.34567, 0.002, UTC) == "14:13:17.6543"   # 0.2 ms ticks
    assert wall_text(NOW_S - 2.345678, 0.0002, UTC) == "14:13:17.65432"
    # Rounding up to the next whole second carries into the seconds.
    assert wall_text(NOW_S + 5.9996, 0.02, UTC) == "14:13:26.000"
    # A zone: the same instant in UTC-5.
    assert wall_text(NOW_S, 10.0, dt.timezone(dt.timedelta(hours=-5))) == "09:13:20"


def make_figure(window_s=10.0):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bear_ptp_timeline.live_plot import Figure
    return plt, Figure(plt, window_s, 300.0, tz=UTC)


def shaken(data, offset_us=0):
    # Two streams 8 ms apart in time, one with a 1 ms step in its stamps.
    for i in range(1000):
        stamp = NOW - 9_000_000 + 8_000 * i
        data.add_sample("bear_ptp:3:1", stamp, "m/s^2", [0, 0, 9.8 + (i % 7)], stamp + 2_500)
        data.add_sample("direct_imu:0:1", stamp + offset_us, "m/s^2", [0, 0, 9.8 + (i % 7)],
                        stamp + 2_500)


def test_paused_figure_ignores_new_data_until_resumed():
    plt, figure = make_figure()
    try:
        data = RollingStreams()
        shaken(data)
        figure.update(data.snapshot(NOW))
        before = list(figure.lines["bear_ptp:3:1"].get_xdata())
        before_xlim = figure.ax.get_xlim()
        figure.toggle_pause()
        assert figure.paused and figure.button.label.get_text() == "Resume"
        assert "PAUSED" in figure.ax.get_title()
        assert "2026-09-21" in figure.ax.get_xlabel()     # the date of the view
        # A second later, with a new sample: ignored while paused.
        data.add_sample("bear_ptp:3:1", NOW + 500_000, "m/s^2", [0, 0, 9.8], NOW + 502_500)
        figure.update(data.snapshot(NOW + 1_000_000))
        assert list(figure.lines["bear_ptp:3:1"].get_xdata()) == before
        assert figure.ax.get_xlim() == before_xlim
        figure.toggle_pause()
        figure.update(data.snapshot(NOW + 1_000_000))
        assert not figure.paused
        # Live again: the new sample at its own time, the window a second on.
        assert figure.lines["bear_ptp:3:1"].get_xdata()[-1] == pytest.approx(NOW_S + 0.5)
        assert figure.ax.get_xlim()[0] == pytest.approx(before_xlim[0] + 1.0)
    finally:
        plt.close(figure.fig)


def test_scrolling_pauses_and_zooms_to_a_millisecond_scale():
    import types
    plt, figure = make_figure()
    try:
        data = RollingStreams()
        shaken(data, offset_us=1_000)
        figure.update(data.snapshot(NOW))
        figure.fig.canvas.draw()
        centre = NOW_S - 1.0
        up = types.SimpleNamespace(inaxes=figure.ax, xdata=centre, button="up")
        for _ in range(20):                               # 1.5**20: 10 s down to ~3 ms
            figure._on_scroll(up)
        assert figure.paused
        left, right = figure.ax.get_xlim()
        assert left < centre < right and (right - left) < 0.005
        # The |a| axis was fitted to the few samples in view, not the whole run.
        low, high = figure.ax.get_ylim()
        assert high - low < 7.5
        figure.fig.canvas.draw()                          # ticks render at this scale
        labels = [t.get_text() for t in figure.ax.get_xticklabels() if t.get_text()]
        # Sub-ms resolution: HH:MM:SS and four decimals of a second, either
        # side of 14:13:19, the instant zoomed on.
        assert labels and all(re.fullmatch(r"14:13:1[89]\.\d{4}", t) for t in labels)
        assert len(set(labels)) == len(labels)            # neighbouring ticks differ
        down = types.SimpleNamespace(inaxes=figure.ax, xdata=centre, button="down")
        figure._on_scroll(down)
        assert figure.ax.get_xlim()[1] - figure.ax.get_xlim()[0] > right - left
    finally:
        plt.close(figure.fig)


def test_space_toggles_pause():
    import types
    plt, figure = make_figure()
    try:
        figure._on_key(types.SimpleNamespace(key=" "))
        assert figure.paused
        figure._on_key(types.SimpleNamespace(key=" "))
        assert not figure.paused
        figure._on_key(types.SimpleNamespace(key="x"))
        assert not figure.paused
    finally:
        plt.close(figure.fig)


# -- the node, under ROS ------------------------------------------------------

@pytest.fixture
def context():
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("bear_ptp_msgs.msg")
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=random.Random(os.getpid() + 7).randint(1, 101))
    yield ctx
    rclpy.try_shutdown(context=ctx)


def test_node_callbacks_fill_the_buffers(context):
    from bear_ptp_msgs.msg import AlignmentEstimate, SensorSample
    from bear_ptp_timeline.csvlog import us_to_time_fields
    from bear_ptp_timeline.live_plot import LivePlot

    node = LivePlot(context=context)
    try:
        assert node.inputs == ["/bear_ptp/samples", "/direct_imu/samples"]
        assert node.show_edges and node.data.show_edges
        now = node.now_us()
        msg = SensorSample()
        msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(now - 1_000_000)
        msg.source, msg.node, msg.report, msg.unit = "bear_ptp", 3, 1, "m/s^2"
        msg.values = [0.0, 0.0, 9.8]
        node.on_sample(msg)
        est = AlignmentEstimate()
        est.header.stamp.sec, est.header.stamp.nanosec = us_to_time_fields(now - 2_000_000)
        est.other, est.lag_us, est.correlation, est.valid = "bear_ptp:3:1", 42.0, 0.9, True
        node.on_alignment(est)
        snap = node.snapshot()
        x, v, age_ms = snap["streams"]["bear_ptp:3:1"]
        assert len(x) == 1 and -1.5 < x[0] < -0.9 and v == [pytest.approx(9.8)]
        assert age_ms >= 1000.0       # arrived (here, now) a second after its stamp
        assert snap["lags"]["bear_ptp:3:1"][1] == [42.0]
        edge = SensorSample()
        edge.header.stamp.sec, edge.header.stamp.nanosec = us_to_time_fields(now - 500_000)
        edge.source, edge.node, edge.report = "bear_ptp", 3, 131
        edge.values = [1.0, 12.0]
        node.on_sample(edge)
        assert node.snapshot()["edges"]["bear_ptp:3:131"][1] == [1]
    finally:
        node.destroy_node()


def test_node_refuses_sim_time(context):
    from rclpy.parameter import Parameter
    from bear_ptp_timeline.live_plot import LivePlot
    from bear_ptp_timeline.stitcher import SimTimeRefused

    with pytest.raises(SimTimeRefused):
        LivePlot(context=context, parameter_overrides=[Parameter("use_sim_time", value=True)])

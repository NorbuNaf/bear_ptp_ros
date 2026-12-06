"""The stitcher node under ROS: callbacks in, ordered /timeline out.

Needs the workspace sourced (rclpy and bear_ptp_msgs importable); skipped
otherwise so the pure-python tests still run anywhere.
"""

import math
import os
import random
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bear_ptp_msgs.msg")

from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402

from bear_ptp_msgs.msg import SensorSample  # noqa: E402
from bear_ptp_timeline.csvlog import read_rows, time_to_us, us_to_time_fields  # noqa: E402
from bear_ptp_timeline.stitcher import SimTimeRefused, Stitcher  # noqa: E402


@pytest.fixture
def context():
    # A private context on its own domain, so a bridge or simulator running
    # on this machine cannot leak samples into the test (or the reverse).
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=random.Random(os.getpid()).randint(1, 101))
    yield ctx
    rclpy.try_shutdown(context=ctx)


def sample(source, node, report, stamp_us, value):
    msg = SensorSample()
    msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(stamp_us)
    msg.source = source
    msg.node = node
    msg.report = report
    msg.unit = "m/s^2"
    msg.values = [0.0, 0.0, float(value)]
    return msg


def test_callbacks_in_ordered_timeline_out(context, tmp_path):
    csv_path = tmp_path / "timeline.csv"
    stitcher = Stitcher(context=context,
                        parameter_overrides=[Parameter("csv_path", value=str(csv_path))])
    listener = rclpy.create_node("timeline_listener", context=context)
    got = []
    listener.create_subscription(SensorSample, "/timeline", got.append, stitcher.qos)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(stitcher)
    executor.add_node(listener)
    try:
        # Let discovery match the subscription before anything is published.
        deadline = time.monotonic() + 5.0
        while stitcher.timeline_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert stitcher.timeline_pub.get_subscription_count() == 1

        # Two streams acquired over the last 100 ms, delivered stream by
        # stream (all of the mesh first): arrival order is badly wrong.
        base = stitcher.now_us() - 100_000
        msgs = [sample("bear_ptp", 2, 128, base + 10_000 * i, i) for i in range(10)]
        msgs += [sample("direct_imu", 0, 1, base + 3_000 + 7_874 * i, 100 + i) for i in range(12)]
        for msg in msgs:
            stitcher.on_sample(msg)
        imu = Imu()
        imu.header.stamp.sec, imu.header.stamp.nanosec = us_to_time_fields(base + 55_555)
        imu.linear_acceleration.z = 9.8
        stitcher.on_imu("/some/imu", imu)

        deadline = time.monotonic() + 5.0
        while len(got) < len(msgs) + 1 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
    finally:
        stitcher.close()
        stitcher.destroy_node()
        listener.destroy_node()

    stamps = [time_to_us(m.header.stamp) for m in got]
    assert len(got) == len(msgs) + 1
    assert stamps == sorted(stamps)
    from_imu = [m for m in got if m.source == "/some/imu"]
    assert len(from_imu) == 1 and from_imu[0].unit == "m/s^2"
    assert list(from_imu[0].values) == [0.0, 0.0, 9.8]
    assert stitcher.merger.late == 0
    # The CSV holds the same rows in the same order.
    rows = list(read_rows(csv_path))
    assert [r["stamp_unix_us"] for r in rows] == stamps
    assert rows[0]["stream"] in ("bear_ptp:2:128", "direct_imu:0:1")
    # Released acceleration fed the alignment buffers by stream id.
    assert len(stitcher.buffers["direct_imu:0:1"]) == 12
    assert len(stitcher.buffers.get("bear_ptp:2:128", ())) == 10


def test_default_parameters(context):
    stitcher = Stitcher(context=context)
    try:
        assert stitcher.inputs == ["/bear_ptp/samples", "/direct_imu/samples"]
        assert stitcher.imu_inputs == []
        assert stitcher.reference == "direct_imu:0:1"
        assert stitcher.compare == ["bear_ptp:3:1", "bear_ptp:2:128"]
        # Above the mesh's 1 s RECAL halt (see merge.DEFAULT_MAX_DELAY_S).
        assert stitcher.merger.max_delay_us == 1_500_000
        assert stitcher.merger.source_timeout_us == 2_000_000
        assert stitcher.merger.max_future_us == 5_000_000
        assert stitcher.merger.max_past_us == 5_000_000
        # Edge streams hold the timeline back only 50 ms behind their device.
        assert stitcher.merger.event_margin_us == 50_000
        assert stitcher.merger.event_stream("bear_ptp:2:131")
        assert stitcher.qos.depth == 1000
        assert stitcher.qos.reliability.name == "RELIABLE"
        assert stitcher.inputs_qos.reliability.name == "RELIABLE"
        assert stitcher.imu_inputs_qos.reliability.name == "BEST_EFFORT"
        # Lags are measured per bump, and must pass the stricter checks.
        assert stitcher.mode == "events"
        assert stitcher.checks == {"min_correlation": 0.8, "min_peak_margin": 0.1,
                                   "edge_guard_us": 500_000, "max_edge_ratio": 2.0}
        assert set(stitcher.aligners) == {"bear_ptp:3:1", "bear_ptp:2:128"}
        # No data yet: alignment publishes invalid estimates without failing.
        stitcher.align()
        stitcher.log_stats()
    finally:
        stitcher.close()
        stitcher.destroy_node()


def test_string_list_parameters_accept_overrides(context):
    stitcher = Stitcher(context=context, parameter_overrides=[
        Parameter("imu_inputs", value=["/a/imu", "/b/imu"]),
        Parameter("compare", value=["bear_ptp:2:128"])])
    try:
        assert stitcher.imu_inputs == ["/a/imu", "/b/imu"]
        assert stitcher.compare == ["bear_ptp:2:128"]
    finally:
        stitcher.destroy_node()


def test_refuses_sim_time(context):
    with pytest.raises(SimTimeRefused):
        Stitcher(context=context, parameter_overrides=[Parameter("use_sim_time", value=True)])


def spin_until(executor, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    return predicate()


def test_imu_without_linear_acceleration_is_skipped(context):
    stitcher = Stitcher(context=context)
    try:
        now = stitcher.now_us()
        gyro_only = Imu()
        gyro_only.header.stamp.sec, gyro_only.header.stamp.nanosec = us_to_time_fields(now)
        gyro_only.angular_velocity.z = 1.0
        # REP-145: covariance[0] = -1 marks a field as not provided, as
        # direct_imu's Imu for a gyro report does.
        gyro_only.linear_acceleration_covariance[0] = -1.0
        gyro_only.orientation_covariance[0] = -1.0
        for _ in range(3):
            stitcher.on_imu("/gyro/imu", gyro_only)
        assert stitcher.merger.pending() == 0 and stitcher.merger.stream_ids() == []
        assert stitcher.imu_without_accel == 3
        accel = Imu()
        accel.header.stamp = gyro_only.header.stamp
        accel.linear_acceleration.z = 9.8
        stitcher.on_imu("/accel/imu", accel)
        assert stitcher.merger.stream_ids() == ["/accel/imu:0:0"]
        stitcher.log_stats()
    finally:
        stitcher.destroy_node()


def test_imu_inputs_hear_a_best_effort_driver(context):
    from rclpy.qos import qos_profile_sensor_data

    stitcher = Stitcher(context=context, parameter_overrides=[
        Parameter("imu_inputs", value=["/be/imu"]), Parameter("inputs", value=["/rel/samples"])])
    driver = rclpy.create_node("imu_driver", context=context)
    # The usual IMU driver: SensorDataQoS, best effort.
    imu_pub = driver.create_publisher(Imu, "/be/imu", qos_profile_sensor_data)
    # The bridges: reliable, still heard on `inputs`.
    sample_pub = driver.create_publisher(SensorSample, "/rel/samples", stitcher.qos)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(stitcher)
    executor.add_node(driver)
    try:
        assert spin_until(executor, lambda: imu_pub.get_subscription_count() == 1
                          and sample_pub.get_subscription_count() == 1)
        now = stitcher.now_us()
        for i in range(5):
            imu = Imu()
            imu.header.stamp.sec, imu.header.stamp.nanosec = us_to_time_fields(now + i)
            imu.linear_acceleration.z = 9.8
            imu_pub.publish(imu)
            sample_pub.publish(sample("bear_ptp", 2, 128, now + i, i))
        stats = stitcher.merger.stream_stats

        def heard():
            rows = stats()
            return (rows.get("/be/imu:0:0", {}).get("pushed", 0) >= 3
                    and rows.get("bear_ptp:2:128", {}).get("pushed", 0) == 5)
        assert spin_until(executor, heard), stats()
    finally:
        stitcher.destroy_node()
        driver.destroy_node()


def test_integer_values_for_float_parameters_are_accepted(context):
    stitcher = Stitcher(context=context, parameter_overrides=[
        Parameter("window_s", value=8), Parameter("max_delay_s", value=2),
        Parameter("source_timeout_s", value=3), Parameter("max_lag_ms", value=20),
        Parameter("grid_us", value=250.0), Parameter("qos_depth", value=10)])
    try:
        assert stitcher.window_s == 8.0 and stitcher.max_lag_us == 20_000.0
        assert stitcher.merger.max_delay_us == 2_000_000
        assert stitcher.merger.source_timeout_us == 3_000_000
        assert stitcher.grid_us == 250 and stitcher.qos.depth == 10
    finally:
        stitcher.destroy_node()


@pytest.mark.parametrize("name,value", [("window_s", "long"), ("grid_us", 2.5)])
def test_non_numbers_are_a_clean_value_error(context, name, value):
    with pytest.raises(ValueError, match=name):
        Stitcher(context=context, parameter_overrides=[Parameter(name, value=value)])


def test_main_reports_a_bad_parameter_in_one_line(capfd):
    from bear_ptp_timeline import stitcher
    assert stitcher.main(args=["--ros-args", "-p", "window_s:=long"]) == 1
    err = capfd.readouterr().err
    assert "window_s" in err and "Traceback" not in err


def test_a_future_stamp_is_dropped_and_counted(context):
    stitcher = Stitcher(context=context)
    try:
        now = stitcher.now_us()
        stitcher.on_sample(sample("bear_ptp", 3, 1, now + 10_000_000, 0))
        stitcher.on_sample(sample("bear_ptp", 3, 1, now - 5_000, 1))
        assert stitcher.merger.future == 1
        assert stitcher.merger.pending() == 1
        row = stitcher.merger.stream_stats()["bear_ptp:3:1"]
        assert row["future"] == 1 and row["latest_stamp_us"] == now - 5_000
        stitcher.log_stats()
    finally:
        stitcher.destroy_node()


def test_unknown_mode_is_a_clean_value_error(context):
    with pytest.raises(ValueError, match="mode"):
        Stitcher(context=context, parameter_overrides=[Parameter("mode", value="sliding")])


class Capture:
    """Stands in for a publisher: keeps what was published."""

    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


def knocked(stitcher, stream, rate_hz, start_us, seconds, centres_s, lag_us=0, after_s=0.0):
    """Feed a stream's alignment buffer with |a| of knocks at centres_s,
    from after_s to `seconds` after start_us."""
    period = 1e6 / rate_hz
    for i in range(int(after_s * rate_hz), int(seconds * rate_hz)):
        t = start_us + int(i * period)
        s = (t - lag_us - start_us) / 1e6
        a = 9.8
        for c in centres_s:
            x = max(s - c, 0.0) / 0.03
            a += 5.0 * x * math.exp(1.0 - x)
        stitcher._buffer(stream, t, [0.0, 0.0, a])


def test_events_mode_publishes_each_bump_once_and_the_median(context):
    stitcher = Stitcher(context=context, parameter_overrides=[
        Parameter("compare", value=["bear_ptp:2:128"])])
    try:
        stitcher.alignment_pub = capture = Capture()
        start = stitcher.now_us() - 20_000_000
        centres = [1.0 + 1.1 * k for k in range(14)]
        # 2 s at a time with a look after each, as the period_s timer does:
        # the buffers keep only a few bumps' worth.
        for end_s in range(2, 18, 2):
            knocked(stitcher, "direct_imu:0:1", 127.0, start, end_s, centres, after_s=end_s - 2)
            knocked(stitcher, "bear_ptp:2:128", 100.0, start, end_s, centres, lag_us=1300,
                    after_s=end_s - 2)
            stitcher.align()
        bumps = [m for m in capture.msgs if m.other == "bear_ptp:2:128 (bump)"]
        heads = [m for m in capture.msgs if m.other == "bear_ptp:2:128"]
        assert len(bumps) >= 8 and all(m.valid for m in bumps)
        assert all(abs(m.window_s - 1.0) < 1e-9 for m in bumps)
        assert all(abs(m.lag_us - 1300) < 600 for m in bumps), [m.lag_us for m in bumps]
        # A headline every look, valid from the fifth bump.
        assert len(heads) == 8 and not heads[0].valid and heads[-1].valid
        assert abs(heads[-1].lag_us - 1300) < 300
        # Its window spans every bump in it.
        assert heads[-1].window_s > 9.0
        # Nothing new: the same headline again, and no bump.
        capture.msgs.clear()
        stitcher.align()
        assert [m.other for m in capture.msgs] == ["bear_ptp:2:128"]
        assert capture.msgs[0].valid and capture.msgs[0].lag_us == heads[-1].lag_us
    finally:
        stitcher.destroy_node()


def test_window_mode_still_publishes_one_estimate_per_look(context):
    stitcher = Stitcher(context=context, parameter_overrides=[
        Parameter("compare", value=["bear_ptp:2:128"]), Parameter("mode", value="window"),
        Parameter("window_s", value=8.0)])
    try:
        stitcher.alignment_pub = capture = Capture()
        start = stitcher.now_us() - 12_000_000
        centres = [0.7 + 0.9 * k for k in range(12)]
        knocked(stitcher, "direct_imu:0:1", 127.0, start, 11.0, centres)
        knocked(stitcher, "bear_ptp:2:128", 100.0, start, 11.0, centres, lag_us=1300)
        stitcher.align()
        stitcher.align()
        assert [m.other for m in capture.msgs] == ["bear_ptp:2:128"] * 2
        assert all(m.valid and abs(m.lag_us - 1300) < 300 for m in capture.msgs)
    finally:
        stitcher.destroy_node()


def test_events_mode_measures_a_stream_released_seconds_late(context):
    # The merger releases a stream that is more than max_delay_s late on its
    # own, up to max_past_s behind the others: its buffer trails by that much.
    stitcher = Stitcher(context=context, parameter_overrides=[
        Parameter("compare", value=["bear_ptp:2:128"])])
    try:
        stitcher.alignment_pub = capture = Capture()
        start = stitcher.now_us() - 40_000_000
        centres = [1.0 + 1.1 * k for k in range(30)]
        trail = 3
        for end_s in range(2, 36, 2):
            knocked(stitcher, "direct_imu:0:1", 127.0, start, end_s, centres, after_s=end_s - 2)
            if end_s > trail:
                knocked(stitcher, "bear_ptp:2:128", 100.0, start, end_s - trail, centres,
                        lag_us=1300, after_s=max(0, end_s - 2 - trail))
            stitcher.align()
        bumps = [m for m in capture.msgs if m.other.endswith("(bump)") and m.valid]
        assert len(bumps) >= 25, len(bumps)
    finally:
        stitcher.destroy_node()

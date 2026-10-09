"""The bridges' arithmetic without ROS: stamps, SI values, Imu fields, stream health."""

import math

import pytest

from bear_ptp_bridge.convert import (CLOCK_HOST_FIT, SOURCE_DIRECT, SOURCE_MESH, SeqTracker,
                                     StreamCatalog, StreamStats, counters, direct_sample_fields,
                                     imu_fields, mesh_frame_id, mesh_sample_fields,
                                     parse_frame_ids, text, time_fields_to_us,
                                     us_to_time_fields)

G = 9.80665


def frame(**over):
    row = {"data": True, "node": 2, "addr": 4, "seq": 17, "clock": 2, "lost": 3,
           "report": 0x80, "status": 0, "t_us": 1_791_234_567_891_234, "rx_us": 1,
           "v": [16384, -8192, 0]}
    row.update(over)
    return row


# -- stamps ------------------------------------------------------------------------------

@pytest.mark.parametrize("us", [0, 1, 999_999, 1_000_000, 1_791_234_567_891_234,
                                2_147_483_647_999_999])
def test_time_fields_round_trip_exactly(us):
    sec, nanosec = us_to_time_fields(us)
    assert 0 <= nanosec <= 999_999_000 and nanosec % 1000 == 0
    assert time_fields_to_us(sec, nanosec) == us


def test_time_fields_are_exact_where_float_seconds_are_not():
    # A float of Unix seconds has ~0.24 us of resolution here; the integer
    # path keeps every microsecond.
    us = 1_791_234_567_891_235
    assert us_to_time_fields(us) == (1_791_234_567, 891_235_000)


# -- caps and fallbacks ----------------------------------------------------------------------

def test_catalog_falls_back_then_announcement_wins():
    catalog = StreamCatalog()
    default = catalog.describe(2, 0x80)
    assert (default.scale, default.unit, default.label, default.announced) == (
        1 / 16384, "g", "MPU6050 accel", False)
    assert catalog.announce(2, 0x80, 1 / 8192, "g", "MPU6050 accel 4g", 10_000)
    announced = catalog.describe(2, 0x80)
    assert (announced.scale, announced.label, announced.period_us, announced.announced) == (
        1 / 8192, "MPU6050 accel 4g", 10_000, True)
    # Per node: another child's report 0x80 still uses the default.
    assert catalog.describe(3, 0x80).announced is False
    # Repeats every 5 s change nothing.
    assert not catalog.announce(2, 0x80, 1 / 8192, "g", "MPU6050 accel 4g", 10_000)


def test_catalog_unknown_report_passes_raw():
    stream = StreamCatalog().describe(5, 0x42)
    assert (stream.scale, stream.unit, stream.label) == (1.0, "", "report 0x42")


# -- frame ids ---------------------------------------------------------------------------------

def test_frame_ids_parse_and_resolve():
    ids = parse_frame_ids(["2:0x80=mpu_link", "3=bno_link", " ", "2:1=other"])
    assert ids == {(2, 0x80): "mpu_link", (3, None): "bno_link", (2, 1): "other"}
    assert mesh_frame_id(ids, "bear_ptp", 2, 0x80) == "mpu_link"
    assert mesh_frame_id(ids, "bear_ptp", 3, 0x05) == "bno_link"
    assert mesh_frame_id(ids, "bear_ptp", 2, 0x81) == "bear_ptp/node2"
    assert mesh_frame_id({}, "", 4, 1) == "node4"


@pytest.mark.parametrize("bad", ["2:0x80", "x:1=a", "2:1=", "300=a", "2:256=a"])
def test_frame_ids_reject_typos(bad):
    with pytest.raises(ValueError):
        parse_frame_ids([bad])


# -- mesh frames ---------------------------------------------------------------------------------

def test_mesh_fields_stamp_is_t_us_and_values_are_si():
    catalog = StreamCatalog()
    received = 1_791_234_567_894_000
    fields = mesh_sample_fields(frame(), catalog.describe(2, 0x80), received, "bear_ptp/node2")
    assert fields["stamp_us"] == 1_791_234_567_891_234
    assert fields["received_us"] == received
    assert fields["source"] == SOURCE_MESH
    assert (fields["node"], fields["addr"], fields["report"], fields["seq"], fields["lost"],
            fields["status"], fields["clock"]) == (2, 4, 0x80, 17, 3, 0, 2)
    assert fields["unit"] == "m/s^2" and fields["raw_unit"] == "g"
    assert fields["raw"] == [16384, -8192, 0]
    assert fields["raw_scale"] == 1 / 16384
    assert fields["values"] == pytest.approx([G, -G / 2, 0.0])
    assert all(type(v) is float for v in fields["values"])
    assert fields["label"] == "MPU6050 accel"


def test_mesh_fields_use_announced_scale():
    catalog = StreamCatalog()
    catalog.announce(2, 0x81, 1 / 65.5, "deg/s", "MPU6050 gyro 500", 10_000)
    fields = mesh_sample_fields(frame(report=0x81, v=[655, 0, -655]),
                                catalog.describe(2, 0x81), 1_791_234_567_900_000, "f")
    assert fields["unit"] == "rad/s" and fields["raw_unit"] == "deg/s"
    assert fields["raw_scale"] == 1 / 65.5
    assert fields["values"] == pytest.approx([math.radians(10), 0.0, -math.radians(10)])


@pytest.mark.parametrize("over", [{"node": 256}, {"addr": 70000}, {"report": -1},
                                  {"status": 999}, {"clock": 300}, {"seq": 1 << 32},
                                  {"lost": -1}, {"t_us": 1 << 62}])
def test_mesh_fields_reject_what_would_not_fit_the_message(over):
    catalog = StreamCatalog()
    assert mesh_sample_fields(frame(**over), catalog.describe(2, 0x80), 1, "f") is None


# -- direct samples and Imu --------------------------------------------------------------------------

def direct(**over):
    row = {"seq": 41, "report": 0x01, "status": 3, "local_us": 12_345_678, "v": [256, -512, 2511]}
    row.update(over)
    return row


def test_direct_fields_use_host_fit_stamp():
    catalog = StreamCatalog()
    fields = direct_sample_fields(direct(), 1_791_000_000_000_007, catalog.describe(0, 1),
                                  1_791_000_000_002_100, "direct_imu", lost=5)
    assert fields["stamp_us"] == 1_791_000_000_000_007
    assert fields["source"] == SOURCE_DIRECT
    assert (fields["node"], fields["addr"], fields["clock"], fields["lost"]) == (
        0, 0, CLOCK_HOST_FIT, 5)
    assert fields["values"] == pytest.approx([1.0, -2.0, 2511 / 256])
    assert fields["unit"] == "m/s^2" and fields["label"] == "BNO085 accel"


def test_direct_fields_none_until_the_clock_is_ready():
    stream = StreamCatalog().describe(0, 1)
    assert direct_sample_fields(direct(), None, stream, 1, "d") is None


@pytest.mark.parametrize("report,field", [(0x01, "linear_acceleration"),
                                          (0x80, "linear_acceleration"),
                                          (0x02, "angular_velocity"),
                                          (0x81, "angular_velocity")])
def test_imu_vectors(report, field):
    imu = imu_fields(report, [1.0, 2.0, 3.0], "m/s^2" if field != "angular_velocity" else "rad/s")
    assert imu == {"field": field, "value": (1.0, 2.0, 3.0)}


@pytest.mark.parametrize("report", [0x04, 0x06])
def test_linear_acceleration_and_gravity_reports_are_not_imu_accel(report):
    # REP-145: Imu.linear_acceleration is the accelerometer reading with
    # gravity in it. 0x04 has gravity removed and 0x06 is gravity alone, so
    # neither may fill it (robot_localization would remove gravity twice,
    # a Madgwick filter could not level). They stay SensorSample-only.
    assert imu_fields(report, [0.1, 0.2, 9.8], "m/s^2") is None


def test_mpu6050_reports_fill_imu_in_si_units():
    catalog = StreamCatalog()
    accel = direct_sample_fields(direct(report=0x80, v=[16384, 0, -16384]), 10,
                                 catalog.describe(0, 0x80), 20, "d")
    imu = imu_fields(0x80, accel["values"], accel["unit"])
    assert imu["field"] == "linear_acceleration"
    assert imu["value"] == pytest.approx((9.80665, 0.0, -9.80665))
    gyro = direct_sample_fields(direct(report=0x81, v=[131, 0, 0]), 10,
                                catalog.describe(0, 0x81), 20, "d")
    imu = imu_fields(0x81, gyro["values"], gyro["unit"])
    assert imu["field"] == "angular_velocity"
    assert imu["value"] == pytest.approx((math.radians(1.0), 0.0, 0.0))


@pytest.mark.parametrize("report", [0x05, 0x08])
def test_imu_quaternion_is_ijk_real_to_xyzw(report):
    # i, j, k, real from the BNO085 -> x, y, z, w.
    imu = imu_fields(report, [0.1, 0.2, 0.3, 0.9], "")
    assert imu == {"field": "orientation", "value": (0.1, 0.2, 0.3, 0.9)}


def test_imu_quaternion_from_raw_words():
    catalog = StreamCatalog()
    fields = direct_sample_fields(direct(report=0x05, v=[0, 0, 11585, 11585]), 10,
                                  catalog.describe(0, 0x05), 20, "d")
    imu = imu_fields(0x05, fields["values"], fields["unit"])
    x, y, z, w = imu["value"]
    assert (x, y) == (0.0, 0.0) and z == pytest.approx(math.sqrt(0.5), abs=1e-4)
    assert w == pytest.approx(math.sqrt(0.5), abs=1e-4)


def test_imu_none_for_mag_short_values_and_wrong_units():
    assert imu_fields(0x03, [1.0, 2.0, 3.0], "T") is None
    assert imu_fields(0x01, [1.0, 2.0], "m/s^2") is None
    assert imu_fields(0x05, [1.0, 2.0, 3.0], "") is None
    assert imu_fields(0x01, [1.0, 2.0, 3.0], "furlongs") is None


# -- counters and text -------------------------------------------------------------------------------

def test_counters_parse_status_text():
    assert counters("seeds=3 fit=2 step_us=-12 junk bad=x") == {
        "seeds": 3, "fit": 2, "step_us": -12}
    assert counters(None) == {}


def test_text():
    assert text(None) == "-" and text(True) == "true" and text(3) == "3"
    assert text(1.23456, 2) == "1.23"


# -- stream health --------------------------------------------------------------------------------------

def test_seq_gaps_wrap_at_u16():
    seq = SeqTracker(16)
    for s in (65533, 65534, 65535, 0, 1, 4, 5):
        seq.add(s)
    assert (seq.gaps, seq.missing, seq.backwards) == (1, 2, 0)


def test_seq_gaps_wrap_at_u32():
    seq = SeqTracker(32)
    for s in (0xFFFFFFFE, 0xFFFFFFFF, 0, 2):
        seq.add(s)
    assert (seq.gaps, seq.missing, seq.backwards) == (1, 1, 0)


def test_seq_restart_and_repeat_are_not_losses():
    seq = SeqTracker(16)
    for s in (100, 101, 101, 0, 1):
        seq.add(s)
    assert (seq.gaps, seq.missing) == (0, 0)
    assert seq.backwards == 2


def test_stream_stats_window():
    stats = StreamStats(now_us=0, seq_bits=16, lost_bits=16)
    stamps = [1_000_000 + 10_000 * i for i in range(10)]
    stamps[6] = stamps[5] - 1  # one stamp back in time
    for i, stamp in enumerate(stamps):
        latency = 3000 + (i % 3) * 500
        stats.add(stamp, stamp + latency, seq=(65530 + i) % 65536 if i != 9 else 5,
                  lost=65535 if i < 5 else 1)
    window = stats.roll(500_000)
    assert window["window_samples"] == 10
    assert window["rate_hz"] == pytest.approx(20.0)
    assert window["latency_floor_us"] == 3000
    assert window["backwards_stamps"] == 1
    # seq 65530..65538 (wrapping to 2), then 5: one gap of two.
    assert (window["seq_gaps"], window["seq_missing"]) == (1, 2)
    # lost went 65535 -> 1 through the wrap: two more.
    assert window["lost"] == 1 and window["lost_in_window"] == 2
    empty = stats.roll(1_500_000)
    assert empty["window_samples"] == 0 and empty["rate_hz"] == 0.0
    assert empty["latency_floor_us"] is None
    assert empty["samples"] == 10 and empty["lost_growth"] == 2

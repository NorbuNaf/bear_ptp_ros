"""Both bridge nodes under ROS, each driven by a fake link instead of a serial port.

The fake link hands the node the same event objects bear_ptp_host's links
emit, from its own thread as the real ones do; a listener node checks what
comes out on the topics and on /diagnostics.

Needs the workspace sourced (rclpy, sensor_msgs, bear_ptp_msgs importable);
skipped otherwise so the pure tests still run anywhere.
"""

import json
import math
import os
import queue
import random
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bear_ptp_msgs.msg")

from bear_ptp_host.link import (CapsEvent, ClockEvent, DataEvent, DirectCapsEvent,  # noqa: E402
                                DirectImuLink, DirectSampleEvent, DirectStatusEvent, ErrorEvent,
                                MasterLink, MeshClockEvent, SeedEvent, StatusEvent)
from bear_ptp_host.protocol import (parse_caps, parse_data, parse_direct_caps,  # noqa: E402
                                    parse_direct_sample, parse_direct_status, parse_status)
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402

from bear_ptp_bridge.common import SimTimeRefused  # noqa: E402
from bear_ptp_bridge.direct_imu import DirectImu  # noqa: E402
from bear_ptp_bridge.mesh_bridge import MeshBridge  # noqa: E402
from bear_ptp_msgs.msg import SensorSample  # noqa: E402

G = 9.80665
T0 = 1_791_234_567_000_000   # a Unix-us instant to stamp around


@pytest.fixture
def context():
    # A private context on its own domain, so a bridge or simulator running
    # on this machine cannot leak messages into the test (or the reverse).
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=random.Random(os.getpid() + 7).randint(1, 101))
    yield ctx
    rclpy.try_shutdown(context=ctx)


class QueueLink:
    """A link whose lines come from a queue: run() hands each queued event
    to on_event on the runner's thread, and returns after an ErrorEvent
    (as a real link does when its port fails)."""

    def __init__(self):
        self.events = queue.Queue()
        self.running = threading.Event()

    def run(self, stop, on_event):
        self.running.set()
        try:
            while not stop.is_set():
                try:
                    event = self.events.get(timeout=0.02)
                except queue.Empty:
                    continue
                on_event(event)
                if isinstance(event, ErrorEvent):
                    return
        finally:
            self.running.clear()


class Factory:
    """link_factory for a node: a fresh QueueLink per (re)open, kept in order."""

    def __init__(self):
        self.links = []
        self.made = threading.Event()

    def __call__(self):
        link = QueueLink()
        self.links.append(link)
        self.made.set()
        return link

    def wait_running(self, count, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.links) >= count and self.links[count - 1].running.is_set():
                return self.links[count - 1]
            time.sleep(0.01)
        raise AssertionError("link %d never ran" % count)


class Harness:
    def __init__(self, context, node, topics):
        self.node = node
        # Diagnostics windows are rolled by whoever publishes them; the test
        # publishes them itself, so the 1 Hz timer must not roll one between
        # the events and the assertions.
        node.diag_timer.cancel()
        self.listener = rclpy.create_node("bridge_listener", context=context)
        self.got = {topic: [] for topic, _ in topics}
        self.subs = [self.listener.create_subscription(
            kind, topic, self.got[topic].append, node.qos) for topic, kind in topics]
        self.diagnostics = []
        self.listener.create_subscription(DiagnosticArray, "/diagnostics",
                                          self.diagnostics.append, 100)
        self.executor = SingleThreadedExecutor(context=context)
        self.executor.add_node(node)
        self.executor.add_node(self.listener)

    def spin_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.02)
        return predicate()

    def matched(self, *publishers):
        return self.spin_until(lambda: all(p.get_subscription_count() >= 1 for p in publishers))

    def close(self):
        self.node.close()
        self.node.destroy_node()
        self.listener.destroy_node()


def stamp_us(stamp):
    return stamp.sec * 1_000_000 + stamp.nanosec // 1000


def by_name(array, name):
    found = [s for s in array.status if s.name == name]
    assert found, "no diagnostic %r in %s" % (name, [s.name for s in array.status])
    return found[0]


def values(status):
    return {kv.key: kv.value for kv in status.values}


def ev(cls, n, **fields):
    """An event whose line arrived n ms after T0 on the realtime clock (what
    `received` carries) and now on the monotonic one (what the nodes age
    status lines and windows by)."""
    return cls(host_mono_us=time.monotonic_ns() // 1000, host_unix_us=T0 + 1000 * n, **fields)


# -- mesh bridge ----------------------------------------------------------------------------

MASTER_STATUS = {
    "node": 0, "state": "REFERENCE", "local_us": 1000, "world_us": T0, "delta_us": 4,
    "offset_us": 0, "tof_us": None, "rtt_us": -1, "skew_ppm": 0.0, "obs": 0, "fit": 0,
    "session": 7, "sample_local_us": 0, "radio": True, "epoch": 2,
    "pc": {"seeds": 3, "fit": 3, "step_us": -12}, "data": {"rx": 120, "bad": 0, "caps": 4},
}


def data_line(node, report, seq, t_us, v, lost=0, clock=2, addr=4):
    return parse_data(json.dumps({
        "data": True, "node": node, "addr": addr, "seq": seq, "clock": clock, "lost": lost,
        "report": report, "status": 0, "t_us": t_us, "rx_us": t_us + 2000, "v": v}))


def test_mesh_bridge_publishes_frames_and_diagnostics(context):
    factory = Factory()
    bridge = MeshBridge(link_factory=factory, retry_s=0.1, context=context, parameter_overrides=[
        Parameter("frame_ids", value=["3:1=bno_link"])])
    h = Harness(context, bridge, [("/bear_ptp/samples", SensorSample)])
    try:
        assert h.matched(bridge.samples_pub)
        link = factory.wait_running(1)
        status_row = parse_status(json.dumps(MASTER_STATUS))
        assert status_row is not None
        caps = parse_caps(json.dumps({"caps": True, "node": 2, "addr": 4, "report": 0x80,
                                      "unit": "g", "scale": 1 / 8192, "period_us": 10_000,
                                      "label": "MPU6050 accel 4g"}))
        frames = [
            # Node 3's BNO085 before any caps line: DEFAULT_STREAMS (1/256 m/s^2).
            data_line(3, 0x01, 100, T0 - 5_000, [256, 0, 2511], clock=1, addr=0o14),
            data_line(2, 0x80, 65535, T0 - 4_321, [8192, 0, -8192], lost=1),
            data_line(2, 0x80, 1, T0 - 3_999, [0, 4096, 8192], lost=2),   # seq 0 lost
        ]
        link.events.put(ev(StatusEvent, 0, row=status_row))
        link.events.put(ev(SeedEvent, 1, rtt_us=412))
        link.events.put(ev(CapsEvent, 2, caps=caps))
        for i, frame in enumerate(frames):
            assert frame is not None
            link.events.put(ev(DataEvent, 3 + i, frame=frame))

        got = h.got["/bear_ptp/samples"]
        assert h.spin_until(lambda: len(got) == 3)
        bno, mpu_a, mpu_b = got
        # Stamps are t_us to the microsecond; received is the line's arrival.
        assert [stamp_us(m.header.stamp) for m in got] == [T0 - 5_000, T0 - 4_321, T0 - 3_999]
        assert [stamp_us(m.received) for m in got] == [T0 + 3000, T0 + 4000, T0 + 5000]
        assert (bno.header.frame_id, mpu_a.header.frame_id) == ("bno_link", "bear_ptp/node2")
        assert bno.source == "bear_ptp" and bno.node == 3 and bno.addr == 0o14
        assert bno.clock == SensorSample.CLOCK_MESH_SYNCED
        assert mpu_a.clock == SensorSample.CLOCK_MESH_CONVERGED
        assert bno.label == "BNO085 accel" and bno.unit == "m/s^2" and bno.raw_unit == "m/s^2"
        assert list(bno.values) == pytest.approx([1.0, 0.0, 2511 / 256])
        # The announced 4 g range: raw 8192 is 1 g.
        assert mpu_a.label == "MPU6050 accel 4g" and mpu_a.raw_unit == "g"
        assert mpu_a.raw_scale == 1 / 8192 and mpu_a.unit == "m/s^2"
        assert list(mpu_a.values) == pytest.approx([G, 0.0, -G])
        assert list(mpu_a.raw) == [8192, 0, -8192]
        assert (mpu_b.seq, mpu_b.lost) == (1, 2)

        array = bridge.publish_diagnostics()
        master = by_name(array, "mesh_bridge: master")
        assert master.level == DiagnosticStatus.OK, master.message
        mv = values(master)
        assert (mv["state"], mv["session"], mv["epoch"], mv["delta_us"], mv["step_us"]) == (
            "REFERENCE", "7", "2", "4", "-12")
        assert (mv["seeds"], mv["seed_rtt_us"], mv["frames_published"]) == ("1", "412", "3")
        assert mv["data_rx"] == "120" and mv["link"] == "up"
        node2 = values(by_name(array, "mesh_bridge: node 2"))
        assert (node2["frames"], node2["seq_gaps"], node2["seq_missing"]) == ("2", "1", "1")
        assert (node2["lost"], node2["lost_in_window"]) == ("2", "1")
        # received - stamp: 4000 + 4321 and 5000 + 3999 us; the floor is the smaller.
        assert node2["latency_floor_us"] == "8321"
        assert node2["report_0x80_label"] == "MPU6050 accel 4g"
        assert node2["report_0x80_announced"] == "true"
        node3 = values(by_name(array, "mesh_bridge: node 3"))
        assert node3["frames"] == "1" and node3["clock"] == "1" and node3["addr"] == "014"
        assert node3["report_0x01_announced"] == "false"
        assert h.spin_until(lambda: any(
            a.status and a.status[0].name == "mesh_bridge: master" for a in h.diagnostics))

        # The port fails: an ERROR diagnostic at once, and a fresh link after retry_s.
        link.events.put(ev(ErrorEvent, 10, error=OSError("device disconnected")))

        def error_published():
            return any(s.name == "mesh_bridge: master" and s.level == DiagnosticStatus.ERROR
                       for a in h.diagnostics for s in a.status)
        assert h.spin_until(error_published)
        error = [s for a in h.diagnostics for s in a.status
                 if s.name == "mesh_bridge: master" and s.level == DiagnosticStatus.ERROR][0]
        assert "device disconnected" in error.message
        assert values(error)["link_errors"] == "1"

        second = factory.wait_running(2)
        second.events.put(ev(StatusEvent, 2000, row=status_row))
        second.events.put(ev(DataEvent, 2001, frame=data_line(2, 0x80, 2, T0 + 1_990_000,
                                                              [1, 2, 3], lost=2)))
        assert h.spin_until(lambda: len(got) == 4)
        assert stamp_us(got[3].header.stamp) == T0 + 1_990_000
        assert bridge.link_error is None
        assert by_name(bridge.publish_diagnostics(), "mesh_bridge: master").level == \
            DiagnosticStatus.OK
    finally:
        h.close()


def test_mesh_bridge_rejects_frames_that_do_not_fit(context):
    factory = Factory()
    bridge = MeshBridge(link_factory=factory, context=context)
    try:
        link = factory.wait_running(1)
        bad = data_line(2, 0x80, 1, T0, [1, 2, 3])
        bad["node"] = 999   # parse_data checks the type, not the width
        link.events.put(ev(DataEvent, 0, frame=bad))
        deadline = time.monotonic() + 5
        while bridge.rejected == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert bridge.rejected == 1 and bridge.published == 0
        assert bridge.callback_errors == 0
    finally:
        bridge.close()
        bridge.destroy_node()


def test_mesh_bridge_defaults(context):
    bridge = MeshBridge(link_factory=Factory(), context=context)
    try:
        assert bridge.topic == "/bear_ptp/samples"
        assert bridge.frame_prefix == "bear_ptp"
        assert bridge.reseed_s == 60.0 and bridge.step_reseed_us == 500
        assert bridge.startup_reseed_s == 10.0
        assert bridge.qos.depth == 1000
        assert bridge.qos.reliability.name == "RELIABLE"
        assert bridge.port == "" and bridge.frame_ids == {}
    finally:
        bridge.close()
        bridge.destroy_node()


def test_mesh_bridge_passes_its_seed_schedule_to_the_link(context):
    # The startup spacing reaches MasterLink: without it the master has no
    # rate for minutes after start (four seeds at 60 s) and the mesh saws
    # off the host clock by its crystal's error.
    bridge = MeshBridge(link_factory=Factory(), context=context, parameter_overrides=[
        Parameter("port", value="/dev/null-master"), Parameter("startup_reseed_s", value=7),
        Parameter("reseed_s", value=30), Parameter("step_reseed_us", value=800)])
    try:
        link = bridge.make_link()
        assert isinstance(link, MasterLink)
        assert link.startup_reseed_s == 7.0 and link.reseed_s == 30.0
        assert link.step_reseed_us == 800
    finally:
        bridge.close()
        bridge.destroy_node()


def test_best_effort_and_depth_params(context):
    bridge = MeshBridge(link_factory=Factory(), context=context, parameter_overrides=[
        Parameter("reliable", value=False), Parameter("qos_depth", value=50),
        Parameter("step_reseed_us", value=0)])
    try:
        assert bridge.qos.reliability.name == "BEST_EFFORT" and bridge.qos.depth == 50
        assert bridge.step_reseed_us is None
    finally:
        bridge.close()
        bridge.destroy_node()


@pytest.mark.parametrize("cls", [MeshBridge, DirectImu])
def test_refuses_sim_time(context, cls):
    factory = Factory()
    with pytest.raises(SimTimeRefused):
        cls(link_factory=factory, context=context,
            parameter_overrides=[Parameter("use_sim_time", value=True)])
    assert factory.links == []   # never touched a port


def test_mesh_bridge_rejects_bad_frame_ids(context):
    with pytest.raises(ValueError):
        MeshBridge(link_factory=Factory(), context=context,
                   parameter_overrides=[Parameter("frame_ids", value=["2:0x80"])])


# -- direct IMU ---------------------------------------------------------------------------------

def direct_sample(seq, report, local_us, v):
    return parse_direct_sample(json.dumps({"imu": True, "seq": seq, "report": report,
                                           "status": 3, "local_us": local_us, "v": v}))


# A fake link has no PingClock to ask, so the node judges readiness by the
# points (at least the host's DEFAULT_MIN_POINTS) and a residual.
CLOCK_READY = {"points": 6, "rtt_floor_us": 380, "residual_rms_us": 6.5, "drift_ppm": -40.2,
               "last_rtt_us": 401, "rejected": 0, "resets": 1, "span_s": 5.0, "reanchors": 2}


def test_direct_imu_publishes_samples_and_imu(context):
    factory = Factory()
    node = DirectImu(link_factory=factory, retry_s=0.1, context=context,
                     parameter_overrides=[Parameter("frame_id", value="imu_link")])
    h = Harness(context, node, [("/direct_imu/samples", SensorSample), ("/direct_imu/imu", Imu)])
    try:
        assert h.matched(node.samples_pub, node.imu_pub)
        link = factory.wait_running(1)
        status_row = parse_direct_status(json.dumps({
            "direct": True, "proto": 1, "local_us": 9_000_000, "samples": 900, "printed": 900,
            "overruns": 2, "pings": 40, "ready": True, "sensors": {"bno085": {"ready": True}}}))
        caps = parse_direct_caps(json.dumps({
            "caps": True, "direct": True, "report": 0x02, "unit": "deg/s", "scale": 0.5,
            "period_us": 2500, "label": "gyro in deg/s"}))
        # Before the clock fit is ready: no stamp, dropped.
        link.events.put(ev(DirectSampleEvent, 0, sample=direct_sample(10, 1, 9_000_100, [1, 2, 3]),
                           stamp_unix_us=None))
        link.events.put(ev(ClockEvent, 1, stats=CLOCK_READY))
        link.events.put(ev(DirectStatusEvent, 2, row=status_row))
        link.events.put(ev(DirectCapsEvent, 3, caps=caps))
        samples = [
            (11, 0x01, [256, -512, 2511], T0 - 2_003),        # accel, default 1/256 m/s^2
            (12, 0x02, [180, 0, -360], T0 - 1_501),           # gyro, announced 0.5 deg/s
            (14, 0x05, [0, 0, 11585, 11585], T0 - 1_001),     # rotation vector (seq 13 lost)
            (15, 0x03, [16, 32, 48], T0 - 997),               # magnetometer: no Imu field
        ]
        for i, (seq, report, v, stamp) in enumerate(samples):
            link.events.put(ev(DirectSampleEvent, 4 + i,
                               sample=direct_sample(seq, report, 9_000_200 + i, v),
                               stamp_unix_us=stamp))

        got = h.got["/direct_imu/samples"]
        imus = h.got["/direct_imu/imu"]
        assert h.spin_until(lambda: len(got) == 4 and len(imus) == 3)
        assert [stamp_us(m.header.stamp) for m in got] == [s[3] for s in samples]
        assert [stamp_us(m.received) for m in got] == [T0 + 4000, T0 + 5000, T0 + 6000, T0 + 7000]
        assert all(m.source == "direct_imu" and m.node == 0 and m.addr == 0 for m in got)
        assert all(m.clock == SensorSample.CLOCK_HOST_FIT for m in got)
        assert all(m.header.frame_id == "imu_link" for m in got)
        accel, gyro, rv, mag = got
        assert list(accel.values) == pytest.approx([1.0, -2.0, 2511 / 256])
        assert gyro.unit == "rad/s" and gyro.raw_unit == "deg/s" and gyro.raw_scale == 0.5
        assert gyro.label == "gyro in deg/s"
        assert list(gyro.values) == pytest.approx([math.radians(90), 0.0, -math.radians(180)])
        assert mag.unit == "T" and list(mag.values) == pytest.approx([1e-6, 2e-6, 3e-6])
        assert accel.lost == 2   # the device's own overrun count
        assert [m.seq for m in got] == [11, 12, 14, 15]

        # Imu: same stamps, one field each, -1 marking the others absent.
        assert [stamp_us(m.header.stamp) for m in imus] == [s[3] for s in samples[:3]]
        a, w, q = imus
        assert all(m.header.frame_id == "imu_link" for m in imus)
        assert (a.linear_acceleration.x, a.linear_acceleration.y) == pytest.approx((1.0, -2.0))
        assert a.linear_acceleration.z == pytest.approx(2511 / 256)
        assert a.linear_acceleration_covariance[0] == 0.0
        assert a.angular_velocity_covariance[0] == -1.0 and a.orientation_covariance[0] == -1.0
        assert w.angular_velocity.x == pytest.approx(math.radians(90))
        assert w.angular_velocity.z == pytest.approx(-math.radians(180))
        assert w.angular_velocity_covariance[0] == 0.0
        assert w.linear_acceleration_covariance[0] == -1.0
        assert (q.orientation.x, q.orientation.y) == (0.0, 0.0)
        assert q.orientation.z == pytest.approx(math.sqrt(0.5), abs=1e-4)
        assert q.orientation.w == pytest.approx(math.sqrt(0.5), abs=1e-4)
        assert q.orientation_covariance[0] == 0.0
        assert q.angular_velocity_covariance[0] == -1.0

        array = node.publish_diagnostics()
        clock = by_name(array, "direct_imu: clock")
        assert clock.level == DiagnosticStatus.OK, clock.message
        cv = values(clock)
        assert (cv["ready"], cv["points"], cv["rtt_floor_us"], cv["residual_rms_us"]) == (
            "true", "6", "380", "6.5")
        assert cv["drift_ppm"] == "-40.2"
        assert (cv["span_s"], cv["reanchors"]) == ("5.0", "2")
        device = by_name(array, "direct_imu: device")
        dv = values(device)
        assert (dv["received"], dv["published"], dv["imu_published"]) == ("5", "4", "3")
        assert dv["dropped_unstamped"] == "1"
        assert (dv["seq_gaps"], dv["seq_missing"]) == ("1", "1")
        assert (dv["device_overruns"], dv["proto"], dv["link"]) == ("2", "1", "up")
        report2 = values(by_name(array, "direct_imu: report 0x02"))
        assert report2["label"] == "gyro in deg/s" and report2["announced"] == "true"
        assert report2["nominal_hz"] == "400.0" and report2["samples"] == "1"
        # received - stamp = 5000 + 1501
        assert report2["latency_floor_us"] == "6501"

        link.events.put(ev(ErrorEvent, 20, error=OSError("could not open port")))

        def error_published():
            return any(s.name == "direct_imu: device" and s.level == DiagnosticStatus.ERROR
                       and "could not open port" in s.message
                       for a in h.diagnostics for s in a.status)
        assert h.spin_until(error_published)
        factory.wait_running(2)
    finally:
        h.close()


def statuses_at(node, mono_us):
    with node.lock:
        return {st.name: st for st in node.diagnostics(mono_us)}


def test_direct_imu_self_paced_report_does_not_warn_when_silent(context):
    # The touch edges of GP27 (report 0x83) come only when the sensor is
    # touched or released, and the caps line says so (period_us 0): a
    # second without one is no fault. The accelerometer, 400 Hz announced,
    # still WARNs when silent; so does a report not yet announced.
    node = DirectImu(link_factory=Factory(), context=context)
    try:
        node.handle_event(ev(DirectCapsEvent, 0, caps=parse_direct_caps(json.dumps({
            "caps": True, "direct": True, "report": 0x83, "unit": "", "scale": 1.0,
            "period_us": 0, "label": "Touch edge"}))))
        node.handle_event(ev(DirectCapsEvent, 1, caps=parse_direct_caps(json.dumps({
            "caps": True, "direct": True, "report": 0x01, "unit": "m/s^2", "scale": 1 / 256,
            "period_us": 2500, "label": "accel"}))))
        for i, (report, v) in enumerate(((0x83, [1, 1]), (0x01, [0, 0, 2511]),
                                         (0x42, [7]), (0x83, [0, 2]))):
            node.handle_event(ev(DirectSampleEvent, 2 + i,
                                 sample=direct_sample(20 + i, report, 9_000_000 + i, v),
                                 stamp_unix_us=T0 + i))
        assert node.published == 4
        now = time.monotonic_ns() // 1000
        first = statuses_at(node, now + 1_000_000)
        touch = first["direct_imu: report 0x83"]
        assert touch.level == DiagnosticStatus.OK and values(touch)["samples"] == "2"
        silent = statuses_at(node, now + 2_000_000)
        touch = silent["direct_imu: report 0x83"]
        assert touch.level == DiagnosticStatus.OK, touch.message
        assert touch.message == "self-paced: no samples in the last window, 2 in all"
        tv = values(touch)
        assert tv["self_paced"] == "true" and tv["nominal_hz"] == "-"
        accel = silent["direct_imu: report 0x01"]
        assert accel.level == DiagnosticStatus.WARN
        assert accel.message == "no samples in the last window"
        assert values(accel)["self_paced"] == "false"
        unknown = silent["direct_imu: report 0x42"]
        assert unknown.level == DiagnosticStatus.WARN and values(unknown)["self_paced"] == "false"
    finally:
        node.close()
        node.destroy_node()


def test_mesh_bridge_node_with_only_self_paced_streams_does_not_warn_when_silent(context):
    # Node 5 has only the touch sensor (report 0x83, announced self-paced):
    # silent between touches, and that is fine. Node 2 has an IMU too, so
    # a silent second there still WARNs.
    bridge = MeshBridge(link_factory=Factory(), context=context)
    try:
        for i, (node, report, period) in enumerate(((5, 0x83, 0), (2, 0x83, 0),
                                                    (2, 0x80, 2000))):
            bridge.handle_event(ev(CapsEvent, i, caps=parse_caps(json.dumps({
                "caps": True, "node": node, "addr": 4, "report": report, "unit": "",
                "scale": 1.0, "period_us": period, "label": "stream %d" % i}))))
        for i, (node, report, v) in enumerate(((5, 0x83, [1, 1]), (2, 0x83, [1, 1]),
                                               (2, 0x80, [0, 0, 8192]))):
            bridge.handle_event(ev(DataEvent, 5 + i, frame=data_line(node, report, i + 1,
                                                                     T0 + i, v)))
        assert bridge.published == 3
        now = time.monotonic_ns() // 1000
        statuses_at(bridge, now + 1_000_000)
        silent = statuses_at(bridge, now + 2_000_000)
        touch_only = silent["mesh_bridge: node 5"]
        assert touch_only.level == DiagnosticStatus.OK, touch_only.message
        assert touch_only.message == "self-paced streams only: no frames in the last window"
        assert values(touch_only)["frames"] == "1"
        both = silent["mesh_bridge: node 2"]
        assert both.level == DiagnosticStatus.WARN
        assert both.message == "no frames in the last window"
        # Node 6 announced an IMU that never sent a frame, and the touch
        # sensor that did: the IMU's silence is still a fault.
        for i, (report, period) in enumerate(((0x80, 2000), (0x83, 0))):
            bridge.handle_event(ev(CapsEvent, 10 + i, caps=parse_caps(json.dumps({
                "caps": True, "node": 6, "addr": 5, "report": report, "unit": "",
                "scale": 1.0, "period_us": period, "label": "node 6 stream %d" % i}))))
        bridge.handle_event(ev(DataEvent, 12, frame=data_line(6, 0x83, 1, T0 + 9, [1, 1])))
        now = time.monotonic_ns() // 1000
        statuses_at(bridge, now + 1_000_000)
        dead_imu = statuses_at(bridge, now + 2_000_000)["mesh_bridge: node 6"]
        assert dead_imu.level == DiagnosticStatus.WARN
        assert dead_imu.message == "no frames in the last window"
    finally:
        bridge.close()
        bridge.destroy_node()


def test_direct_imu_clock_not_ready_warns(context):
    node = DirectImu(link_factory=Factory(), context=context)
    try:
        assert node.samples_topic == "/direct_imu/samples"
        assert node.imu_topic == "/direct_imu/imu"
        assert node.frame_id == "direct_imu" and node.ping_period_s == 1.0 and node.burst == 8
        array = node.publish_diagnostics()
        assert by_name(array, "direct_imu: clock").level == DiagnosticStatus.WARN
        assert by_name(array, "direct_imu: device").level == DiagnosticStatus.WARN
    finally:
        node.close()
        node.destroy_node()


CHILD_STATUS = {
    "node": 2, "state": "CONVERGED", "local_us": 4_000_000, "world_us": T0, "delta_us": -3,
    "offset_us": T0 - 4_000_000, "tof_us": 900, "rtt_us": 1800, "rtt_floor_us": 1750,
    "skew_ppm": -12.0, "obs": 40, "kept": 38, "fit": 32, "session": 7,
    "sample_local_us": 3_990_000, "sync_interval_us": 65_000_000, "epoch": 3, "radio": True,
}
MESH_READY = dict(CLOCK_READY, ready=True, bursts=9, mesh_pairs=8, mesh_rate_ppm=-12.0,
                  mesh_steps=1, last_step_us=-35, unsynced=0, stale=0,
                  mesh_minus_realtime_us=-2870)


def test_direct_imu_on_the_mesh_clock(context):
    """mesh_clock_port set: a second link on the child's port, samples
    marked CLOCK_MESH_FIT, the mesh clock in /diagnostics -- and a failure
    of the child's link is its own, not the direct IMU's."""
    factory, mesh_factory = Factory(), Factory()
    node = DirectImu(link_factory=factory, mesh_link_factory=mesh_factory, retry_s=0.1,
                     context=context, parameter_overrides=[
                         Parameter("mesh_clock_port", value="/dev/serial/by-id/child"),
                         Parameter("port", value="/dev/serial/by-id/direct")])
    h = Harness(context, node, [("/direct_imu/samples", SensorSample)])
    try:
        assert node.mesh_clock is not None
        # The real direct link would stamp through the mesh clock.
        real = node.make_link()
        assert isinstance(real, DirectImuLink) and real.timebase == node.mesh_clock.to_mesh
        assert h.matched(node.samples_pub)
        link = factory.wait_running(1)
        mesh = mesh_factory.wait_running(1)
        array = node.publish_diagnostics()
        assert by_name(array, "direct_imu: mesh clock").level == DiagnosticStatus.WARN

        mesh.events.put(ev(StatusEvent, 0, row=parse_status(json.dumps(CHILD_STATUS))))
        mesh.events.put(ev(MeshClockEvent, 1, stats=MESH_READY))
        link.events.put(ev(ClockEvent, 2, stats=CLOCK_READY))
        link.events.put(ev(DirectSampleEvent, 3, sample=direct_sample(1, 1, 9_000_000, [0, 0, 2510]),
                           stamp_unix_us=T0 - 1500))
        got = h.got["/direct_imu/samples"]
        assert h.spin_until(lambda: len(got) == 1 and node.mesh_ready)
        assert got[0].clock == SensorSample.CLOCK_MESH_FIT
        assert stamp_us(got[0].header.stamp) == T0 - 1500

        array = node.publish_diagnostics()
        meshd = by_name(array, "direct_imu: mesh clock")
        assert meshd.level == DiagnosticStatus.OK, meshd.message
        assert "-2870 us from realtime" in meshd.message
        mv = values(meshd)
        assert (mv["child_node"], mv["child_state"], mv["child_session"]) == ("2", "CONVERGED", "7")
        assert (mv["mesh_steps"], mv["last_step_us"], mv["mesh_pairs"]) == ("1", "-35", "8")
        assert mv["port"] == "-"   # the fake factory opens nothing

        mesh.events.put(ev(ErrorEvent, 5, error=OSError("child unplugged")))

        def mesh_error_published():
            return any(s.name == "direct_imu: mesh clock" and s.level == DiagnosticStatus.ERROR
                       and "child unplugged" in s.message
                       for s in node.publish_diagnostics().status)
        assert h.spin_until(mesh_error_published)
        # The direct IMU's own link is still up, and the child's is reopened.
        assert values(by_name(node.publish_diagnostics(), "direct_imu: device"))["link"] == "up"
        mesh_factory.wait_running(2)
        # Back once the new link says anything.
        mesh_factory.links[1].events.put(ev(MeshClockEvent, 6, stats=MESH_READY))
        assert h.spin_until(lambda: node.mesh_link_error is None)
    finally:
        h.close()


def test_direct_imu_without_a_mesh_clock_has_no_mesh_diagnostic(context):
    node = DirectImu(link_factory=Factory(), context=context)
    try:
        assert node.mesh_clock is None and node.mesh_runner is None
        names = [s.name for s in node.publish_diagnostics().status]
        assert "direct_imu: mesh clock" not in names
        node.port = "/dev/serial/by-id/direct"
        assert node.make_link().timebase is None
    finally:
        node.close()
        node.destroy_node()


# -- the reader thread never waits on a publish ----------------------------------------------

def test_reader_only_queues_and_publishing_follows_within_microseconds(context):
    """on_event (the link's reader thread) must return at once even when a
    publish blocks (DDS backpressure, a slow reliable reader): the reader
    stamps the next line -- maybe a PONG -- at its next read(). The publisher
    thread then handles every event, in order, a few tens of us later."""
    factory = Factory()
    bridge = MeshBridge(link_factory=factory, context=context)
    try:
        factory.wait_running(1)
        handled = []
        real = bridge.handle_event

        def slow(event):
            handled.append((time.monotonic_ns(), event))
            time.sleep(0.02)          # a publish stuck for 20 ms
            real(event)
        bridge.handle_event = slow

        frames = [ev(DataEvent, i, frame=data_line(2, 0x80, i, T0 + 10_000 * i, [i, 0, 0]))
                  for i in range(5)]
        costs = []
        for event in frames:
            started = time.perf_counter()
            bridge.on_event(event)
            costs.append(time.perf_counter() - started)
        # Without the queue each call would take the publish's 20 ms.
        assert max(costs) < 0.002, costs
        deadline = time.monotonic() + 5
        while bridge.published < len(frames) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert bridge.published == len(frames)
        assert [e for _, e in handled] == frames   # in order

        # The hand-off itself, with a publish that does not block.
        bridge.handle_event = lambda event: handled.append((time.monotonic_ns(), event))
        handled.clear()
        queued = []
        for i in range(200):
            event = ev(DataEvent, 100 + i, frame=data_line(2, 0x80, i, T0 + 1000 * i, [0, 0, 0]))
            queued.append(time.monotonic_ns())
            bridge.on_event(event)
            time.sleep(0.001)   # a sample every ms, as from the mesh
        deadline = time.monotonic() + 5
        while len(handled) < 200 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(handled) == 200
        delays_us = sorted((h - q) / 1000 for (h, _), q in zip(handled, queued))
        median, p95 = delays_us[100], delays_us[190]
        print("queue hand-off: median %.0f us, p95 %.0f us, max %.0f us" % (
            median, p95, delays_us[-1]))
        assert median < 1000, delays_us
        values_ = dict(bridge.link_values())
        assert values_["publish_queue"] == 0 and values_["queue_delay_peak_us"] >= 0
    finally:
        bridge.close()
        bridge.destroy_node()
    assert not bridge._publisher.is_alive()


# -- numeric parameters written as integers ---------------------------------------------------

def test_integer_values_for_float_parameters_are_accepted(context):
    # `-p reseed_s:=60` and `reseed_s: 60` in a yaml are INTEGER parameters;
    # Humble refuses those on a parameter declared DOUBLE.
    bridge = MeshBridge(link_factory=Factory(), context=context, parameter_overrides=[
        Parameter("reseed_s", value=60), Parameter("qos_depth", value=50.0),
        Parameter("step_reseed_us", value=250)])
    try:
        assert bridge.reseed_s == 60.0 and isinstance(bridge.reseed_s, float)
        assert bridge.qos.depth == 50 and bridge.step_reseed_us == 250
    finally:
        bridge.close()
        bridge.destroy_node()
    node = DirectImu(link_factory=Factory(), context=context, parameter_overrides=[
        Parameter("ping_period_s", value=2), Parameter("burst", value=4.0)])
    try:
        assert node.ping_period_s == 2.0 and isinstance(node.ping_period_s, float)
        assert node.burst == 4 and isinstance(node.burst, int)
    finally:
        node.close()
        node.destroy_node()


@pytest.mark.parametrize("name,value", [("reseed_s", "soon"), ("qos_depth", 10.5),
                                        ("reseed_s", True)])
def test_non_numbers_are_a_clean_value_error(context, name, value):
    with pytest.raises(ValueError, match=name):
        MeshBridge(link_factory=Factory(), context=context,
                   parameter_overrides=[Parameter(name, value=value)])


def test_main_reports_a_bad_parameter_in_one_line(capfd):
    from bear_ptp_bridge import mesh_bridge
    # Text for a number: refused at startup with one error line naming the
    # parameter (an uncaught exception here would fail the test).
    rc = mesh_bridge.main(args=["--ros-args", "-p", "reseed_s:=soon"])
    assert rc == 1
    err = capfd.readouterr().err
    assert "reseed_s" in err and "Traceback" not in err


# -- clock readiness thresholds -----------------------------------------------------------------

def test_readiness_arguments_go_to_whichever_constructor_takes_them():
    from bear_ptp_bridge.direct_imu import readiness_arguments

    class Link:
        def __init__(self, port, clock=None, min_span_s=0.0):
            pass

    class Clock:
        def __init__(self, window=60, min_points=3):
            pass

    link, clock, unsupported = readiness_arguments(
        {"min_points": 8, "min_span_s": 7.0, "settle_bursts": 3}, Link, Clock)
    assert link == {"min_span_s": 7.0}
    assert clock == {"min_points": 8}
    assert unsupported == ["settle_bursts"]

    class NoClockLink:
        def __init__(self, port):
            pass
    assert readiness_arguments({"min_points": 8}, NoClockLink, Clock) == ({}, {}, ["min_points"])


def test_direct_imu_clock_min_points_parameter_reaches_the_clock(context):
    from bear_ptp_host.clockfit import PingClock
    from bear_ptp_host.link import DirectImuLink

    from bear_ptp_bridge.direct_imu import accepts

    node = DirectImu(link_factory=Factory(), context=context, parameter_overrides=[
        Parameter("port", value="/dev/does-not-exist"), Parameter("clock_min_points", value=9)])
    try:
        assert node.clock_readiness == {"min_points": 9}
        link = node.make_link()        # builds the link; the port is opened only by run()
        assert isinstance(link, DirectImuLink)
        if accepts(DirectImuLink, "min_points"):
            assert node._link_kwargs == {"min_points": 9}
        else:
            assert accepts(PingClock, "min_points")
            assert node._clock_kwargs == {"min_points": 9}
        assert link.clock.min_points == 9
        # The fallback readiness test (a link without a clock) uses it too.
        assert node.clock_min_points == 9
    finally:
        node.close()
        node.destroy_node()
    # All three settings, as far as this bear_ptp_host takes them.
    node = DirectImu(link_factory=Factory(), context=context, parameter_overrides=[
        Parameter("port", value="/dev/does-not-exist"), Parameter("clock_min_span_s", value=10),
        Parameter("clock_max_rms_us", value=-1)])
    try:
        assert node.clock_readiness == {"min_span_s": 10.0, "max_rms_us": None}
        link = node.make_link()
        if accepts(DirectImuLink, "min_span_s"):
            assert link.clock.min_span_us == 10_000_000
        if accepts(DirectImuLink, "max_rms_us"):
            assert link.clock.max_rms_us is None
    finally:
        node.close()
        node.destroy_node()
    # Defaults: nothing passed, the host package decides.
    node = DirectImu(link_factory=Factory(), context=context)
    try:
        assert node.clock_readiness == {}
        assert node._link_kwargs == {} and node._clock_kwargs == {}
    finally:
        node.close()
        node.destroy_node()

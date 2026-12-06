"""The gpio_edges node under ROS, reading a fake GPIO input, and camera_led_calib taking its edges.

The fake input (gpio.FakeGpioEdgeInput) is fed edges as the kernel would
queue them, with their CLOCK_REALTIME stamps in ns; a listener (or a
Recorder in place of the publisher) checks the SensorSamples the node
publishes and its /diagnostics: every kernel event with hold_us 0, one ON
and one OFF per touch through the deglitcher otherwise (its logic on its
own: test_deglitch.py), published from a thread of its own. The last tests hand
those very messages to camera_led_calib, configured as
camera_touch_calib.launch.py configures it for the Pi's GPIO27 (edges_topic
/touch/edges, edge_stream touch:0:27), with a synthetic camera filming the
LED, and check that it measures the camera's delay from them as precise
edges on the camera's own clock. No GPIO hardware: the line request and the
event records are tested in test_gpio.py against a fake kernel.

Every test runs on a private context and its own domain. Needs the
workspace sourced; skipped by a mark otherwise (see test_led_sync.py).
"""

import errno
import os
import random
import signal
import threading
import time

import pytest

from bear_ptp_camera.gpio import Edge, FakeGpioEdgeInput, GpioEdgeInput, GpioError

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import ReliabilityPolicy

    from bear_ptp_camera import gpio_edges
    from bear_ptp_camera.common import SimTimeRefused
    from bear_ptp_camera.gpio_edges import GpioEdges, int16
    from bear_ptp_camera.led_sync import GpioUnavailable
    from bear_ptp_msgs.msg import SensorSample
    from diagnostic_msgs.msg import DiagnosticArray
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

DIAG = "gpio_edges: 27"
T_NS = 1_794_000_000_123_456_789        # a kernel stamp, ns on CLOCK_REALTIME
OK, WARN, ERROR = 0, 1, 2


def domain_id():
    return random.Random(os.getpid() + 53).randint(1, 101)


@pytest.fixture
def context():
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


class Factory:
    """input_factory: a FakeGpioEdgeInput per call, kept, with the arguments
    the node passed. chip_path overrides what the fake calls its chip (a
    non-"fake" name makes the node treat it as hardware)."""

    def __init__(self, chip_path=None, **fake_kwargs):
        self.chip_path = chip_path
        self.fake_kwargs = fake_kwargs
        self.calls = []
        self.fakes = []

    def __call__(self, chip, line, active_low, consumer):
        self.calls.append((chip, line, active_low, consumer))
        fake = FakeGpioEdgeInput(self.chip_path or chip or "fake", line, active_low, consumer,
                                 **self.fake_kwargs)
        self.fakes.append(fake)
        return fake

    @property
    def fake(self):
        return self.fakes[-1]


def make_node(context, factory=None, clock_ns=time.time_ns, publish_queue_max=None,
              **params):
    params.setdefault("gpio_chip", "fake")
    overrides = [Parameter(name, value=value) for name, value in params.items()]
    extra = {} if publish_queue_max is None else {"publish_queue_max": publish_queue_max}
    return GpioEdges(input_factory=factory, clock_ns=clock_ns, context=context,
                     parameter_overrides=overrides, **extra)


class Harness:
    def __init__(self, context, node):
        self.node = node
        self.listener = rclpy.create_node("gpio_edges_listener", context=context)
        self.edges = []
        self.listener.create_subscription(SensorSample, node.topic, self.edges.append, node.qos)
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

    def matched(self):
        return self.spin_until(lambda: self.node.pub.get_subscription_count() >= 1)

    def close(self):
        self.node.close()
        self.node.destroy_node()
        self.listener.destroy_node()


def by_name(array, name):
    found = [s for s in array.status if s.name == name]
    assert found, "no diagnostic %r in %s" % (name, [s.name for s in array.status])
    return found[0]


def values(status):
    return {kv.key: kv.value for kv in status.values}


def level(status):
    return status.level[0] if isinstance(status.level, bytes) else status.level


def wait(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.002)
    return predicate()


# -- edges ------------------------------------------------------------------------------------

def test_each_edge_is_published_with_the_kernels_stamp_with_hold_us_0(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    # Read 750 us after the kernel's stamp of the first edge.
    node = make_node(context, factory, clock_ns=lambda: T_NS + 750_000, hold_us=0)
    h = Harness(context, node)
    try:
        assert h.matched()
        fake = factory.fake
        fake.feed(True, timestamp_ns=T_NS)
        fake.feed(False, timestamp_ns=T_NS + 400_000_001)
        fake.feed(True, timestamp_ns=T_NS + 900_000_002, line_seqno=5)   # 3, 4 dropped
        assert h.spin_until(lambda: len(h.edges) >= 3)
    finally:
        h.close()
    got = h.edges
    assert [(m.header.stamp.sec, m.header.stamp.nanosec) for m in got] == [
        (1_794_000_000, 123_456_789), (1_794_000_000, 523_456_790), (1_794_000_001, 23_456_791)]
    assert [m.values.tolist() for m in got] == [[1.0, 1.0], [0.0, 2.0], [1.0, 5.0]]
    assert [m.raw.tolist() for m in got] == [[1, 1], [0, 2], [1, 5]]
    assert [m.seq for m in got] == [1, 2, 5]
    assert [m.lost for m in got] == [0, 0, 2]
    for m in got:
        assert (m.source, m.node, m.addr, m.report, m.label, m.unit) == \
            ("touch", 0, 0, 27, "Touch", "")
        assert (m.raw_scale, m.raw_unit, m.status) == (1.0, "", 0)
        assert m.clock == SensorSample.CLOCK_HOST == 5
        assert m.header.frame_id == "touch"
        assert (m.received.sec, m.received.nanosec) == (1_794_000_000, 124_206_789)


class Recorder:
    """Stands in for the node's publisher: keeps every message, with when it
    came (monotonic s)."""

    def __init__(self):
        self.messages = []
        self.times = []

    def publish(self, msg):
        self.messages.append(msg)
        self.times.append(time.monotonic())


class BlockingPublisher(Recorder):
    """A publisher stalled by a subscriber on a bad link: each publish()
    sleeps `delay` s, or waits for `gate` when given."""

    def __init__(self, delay=0.0, gate=None):
        super().__init__()
        self.delay = delay
        self.gate = gate

    def publish(self, msg):
        if self.gate is not None:
            self.gate.wait(10.0)
        else:
            time.sleep(self.delay)
        super().publish(msg)


def recording_node(context, factory, recorder=None, **params):
    node = make_node(context, factory, **params)
    recorder = recorder or Recorder()
    node.pub = recorder
    return node, recorder


def glitchy_burst(fake, press_ns, n=400, period_ns=2_440_000):
    """As the bench line: a press, then n dips reported as RISING (two 6 us
    apart every 7th), then the release as a falling event. Returns the
    release's stamp."""
    fake.feed(True, timestamp_ns=press_ns)
    t = press_ns
    for k in range(1, n + 1):
        t += period_ns
        fake.feed(True, timestamp_ns=t)
        if k % 7 == 0:
            fake.feed(True, timestamp_ns=t + 6_000)
    release = t + period_ns
    fake.feed(False, timestamp_ns=release)
    return release


def test_a_glitchy_touch_goes_out_as_one_on_and_one_off(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node = make_node(context, factory, clock_ns=lambda: T_NS + 750_000)
    h = Harness(context, node)
    try:
        assert h.matched()
        fake = factory.fake
        release = glitchy_burst(fake, T_NS)
        raw = fake.line_seqno
        assert h.spin_until(lambda: len(h.edges) >= 2)
        # A second touch 300 ms later.
        fake.feed(True, timestamp_ns=release + 300_000_000)
        fake.feed(True, timestamp_ns=release + 302_000_000)
        fake.feed(False, timestamp_ns=release + 318_000_000)
        assert h.spin_until(lambda: len(h.edges) >= 4)
        h.spin_until(lambda: False, timeout=0.15)          # and nothing more
        assert node.raw_events == raw + 3
    finally:
        h.close()
    got = h.edges
    assert len(got) == 4
    assert [m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec for m in got] == [
        T_NS, release, release + 300_000_000, release + 318_000_000]
    assert [m.values.tolist() for m in got] == [[1.0, 1.0], [0.0, 2.0], [1.0, 3.0], [0.0, 4.0]]
    assert [m.raw.tolist() for m in got] == [[1, 1], [0, 2], [1, 3], [0, 4]]
    assert [m.seq for m in got] == [1, 2, 3, 4]
    assert all(m.status == 0 and m.lost == 0 for m in got)
    assert all((m.source, m.report, m.label) == ("touch", 27, "Touch") for m in got)
    assert node.deglitcher.glitches == raw + 3 - 4


def test_the_off_goes_out_once_the_line_was_quiet_for_hold_us(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node, recorder = recording_node(context, factory, hold_us=50_000)
    try:
        fake = factory.fake
        fake.feed(True, timestamp_ns=T_NS)
        fake.feed(True, timestamp_ns=T_NS + 2_000_000)
        fed = time.monotonic()
        fake.feed(False, timestamp_ns=T_NS + 4_000_000)
        assert wait(lambda: len(recorder.messages) >= 2)
        waited = recorder.times[1] - fed
        assert 0.045 <= waited <= 0.05 + 0.15, waited
        on, off = recorder.messages
        assert (on.values.tolist(), on.status) == ([1.0, 1.0], 0)
        assert (off.values.tolist(), off.status, off.seq) == ([0.0, 2.0], 0, 2)
        assert (off.header.stamp.sec, off.header.stamp.nanosec) == (1_794_000_000, 127_456_789)
    finally:
        node.close()
        node.destroy_node()


def test_a_line_still_active_after_the_hold_stays_on(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node, recorder = recording_node(context, factory)
    try:
        fake = factory.fake
        fake.feed(True, timestamp_ns=T_NS)
        fake.feed(False, timestamp_ns=T_NS + 1_000_000)
        fake.feed(True, timestamp_ns=T_NS + 1_000_006)
        time.sleep(0.3)                     # the line reads active (the last event's level)
        assert len(recorder.messages) == 1 and node.deglitcher.active
        fake.level = False                  # released with no event: off, imprecise
        assert wait(lambda: len(recorder.messages) == 2, timeout=1.0)
        off = recorder.messages[1]
        assert off.values[0] == 0.0 and off.status == 1
        assert off.header.stamp.nanosec == 124_456_789          # the falling one, not proven
        status = by_name(node.publish_diagnostics(), DIAG)
        v = values(status)
        assert (v["filtered_on"], v["filtered_off"], v["imprecise_off"]) == ("1", "1", "1")
        assert "1 OFF imprecise" in status.message
    finally:
        node.close()
        node.destroy_node()


def test_hold_us_0_publishes_every_kernel_event(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node, recorder = recording_node(context, factory, hold_us=0)
    try:
        for k in range(5):
            factory.fake.feed(True, timestamp_ns=T_NS + k * 6_000)
        assert wait(lambda: len(recorder.messages) == 5)
        assert [m.values.tolist() for m in recorder.messages] == [
            [1.0, float(k)] for k in range(1, 6)]
        assert node.deglitcher.glitches == 0
    finally:
        node.close()
        node.destroy_node()


# -- publishing off the reader ----------------------------------------------------------------

def test_the_reader_does_not_wait_for_a_blocked_publisher(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    slow = BlockingPublisher(delay=0.2)
    node, _ = recording_node(context, factory, hold_us=0, recorder=slow)
    try:
        started = time.monotonic()
        for _ in range(300):
            factory.fake.feed(True)          # stamped now, on the realtime clock
            time.sleep(0.0005)
        assert wait(lambda: node.raw_events == 300, timeout=2.0)
        assert time.monotonic() - started < 1.5          # 300 x 0.2 s if it waited
        assert len(slow.messages) <= 10
        with node.lock:
            read_max = node.latency_max_us
        assert read_max < 100_000, read_max              # read promptly, not after publishes
        status = by_name(node.publish_diagnostics(), DIAG)
        v = values(status)
        assert int(v["publish_queue"]) >= 280 and int(v["publish_queue_high"]) >= 280
        assert v["publish_dropped"] == "0" and v["edges"] == "300"
        assert wait(lambda: node.published >= 2, timeout=2.0)
        status = by_name(node.publish_diagnostics(), DIAG)
        assert int(values(status)["publish_latency_max_us"]) >= 150_000
    finally:
        started = time.monotonic()
        node.close()
        node.destroy_node()
    assert time.monotonic() - started < 2.0 and factory.fake.closed


def test_a_full_publish_queue_drops_and_counts_and_says_so_once(context, capfd):
    factory = Factory(chip_path="/dev/gpiochip0")
    gate = threading.Event()
    stuck = BlockingPublisher(gate=gate)
    # A small queue for the test (PUBLISH_QUEUE_MAX, 10000, by default).
    node, _ = recording_node(context, factory, recorder=stuck, publish_queue_max=5, hold_us=0)
    try:
        for k in range(1, 21):
            factory.fake.feed(True, timestamp_ns=T_NS + k * 1_000_000)
        assert wait(lambda: node.raw_events == 20)
        assert wait(lambda: node.edges == 20)
        dropped = node.publish_dropped
        assert 14 <= dropped <= 15, dropped
        gate.set()
        assert wait(lambda: node.published == 20 - dropped)
        # The counter shows the drops to camera_led_calib as gaps.
        seqs = [m.seq for m in stuck.messages]
        assert seqs[0] == 1 and len(seqs) == 20 - dropped
        status = by_name(node.publish_diagnostics(), DIAG)
        v = values(status)
        assert v["publish_dropped"] == str(dropped) and v["publish_queue_max"] == "5"
        assert "dropped (the publish queue was full)" in status.message
    finally:
        gate.set()
        node.close()
        node.destroy_node()
    assert capfd.readouterr().err.count("the publish queue is full") == 1


def test_the_counter_goes_out_as_int16_and_reads_back_as_uint16():
    assert [int16(n) for n in (0, 1, 32767, 32768, 40000, 65535, 65536, 65537)] == \
        [0, 1, 32767, -32768, 40000 - 65536, -1, 0, 1]
    for n in (5, 32768, 40000, 70001):
        assert int16(n) & 0xFFFF == n % 65536


def test_kernel_stamps_on_a_wrong_clock_are_warned_once(context, capfd):
    factory = Factory(chip_path="/dev/gpiochip0")
    node = make_node(context, factory)                  # read on the real clock
    try:
        factory.fake.feed(True, timestamp_ns=12_345_000_000)   # CLOCK_MONOTONIC-like
        factory.fake.feed(False, timestamp_ns=12_445_000_000)
        assert wait(lambda: node.raw_events == 2)
    finally:
        node.close()
        node.destroy_node()
    err = capfd.readouterr().err
    assert err.count("not stamping on CLOCK_REALTIME") == 1


def test_debounced_edges_go_out_imprecise(context, capfd):
    factory = Factory(chip_path="/dev/gpiochip0")
    node = make_node(context, factory, debounce_us=2000)
    h = Harness(context, node)
    try:
        assert factory.fake.info["debounce_us"] == 2000
        assert h.matched()
        factory.fake.feed(True)
        assert h.spin_until(lambda: len(h.edges) >= 1)
        assert h.edges[0].status == 1
        status = by_name(node.publish_diagnostics(), DIAG)
        assert values(status)["debounce_us"] == "2000"
    finally:
        h.close()
    assert "debounce period ends" in capfd.readouterr().err


# -- diagnostics ------------------------------------------------------------------------------

def test_diagnostics_count_edges_unpaired_lost_and_latency(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    reads = iter([T_NS + 300_000, T_NS + 2_000_000 + 900_000, T_NS + 3_000_000 + 600_000,
                  T_NS + 4_000_000 + 500_000])
    node = make_node(context, factory, clock_ns=lambda: next(reads), hold_us=0)
    h = Harness(context, node)
    try:
        fake = factory.fake
        status = by_name(node.publish_diagnostics(), DIAG)
        assert level(status) == OK and "waiting for the first edge" in status.message
        assert "inactive" in status.message
        stamps = [T_NS, T_NS + 2_000_000, T_NS + 3_000_000, T_NS + 4_000_000]
        for k, (rising, seqno) in enumerate([(True, 1), (False, 2), (True, 3), (True, 7)]):
            fake.feed(rising, timestamp_ns=stamps[k], line_seqno=seqno)
            assert wait(lambda: node.raw_events == k + 1)
        array = node.publish_diagnostics()
        status = by_name(array, DIAG)
        v = values(status)
        assert level(status) == OK, status.message
        assert status.hardware_id == "/dev/gpiochip0:27"
        assert (v["chip"], v["label"], v["line"], v["line_name"]) == (
            "/dev/gpiochip0", "fake", "27", "FAKE27")
        assert (v["bias"], v["debounce_us"], v["event_buffer"], v["active_low"]) == (
            "pull_down", "0", "1024", "false")
        assert (v["hold_us"], v["state"], v["raw_events"], v["glitches_suppressed"]) == (
            "0", "-", "4", "0")
        assert (v["topic"], v["stream"]) == ("/touch/edges", "touch:0:27")
        assert (v["edges"], v["rising"], v["falling"]) == ("4", "3", "1")
        assert v["unpaired"] == "1" and v["lost"] == "3"
        assert v["last_level"] == "active" and v["value"] == "active"
        # Read 300, 900, 600, 500 us after the kernel's stamps.
        assert (v["latency_last_us"], v["latency_p50_us"], v["latency_max_us"]) == (
            "500", "600", "900")
        assert float(v["last_edge_age_s"]) < 5 and v["error"] == "-"
        assert wait(lambda: node.published == 4)
        v = values(by_name(node.publish_diagnostics(), DIAG))
        assert (v["published"], v["publish_dropped"], v["publish_errors"]) == ("4", "0", "0")
        assert v["publish_queue"] == "0" and v["publish_queue_max"] == "10000"
        assert int(v["publish_latency_max_us"]) >= int(v["publish_latency_p50_us"]) >= 0
        assert "4 edges (3 rising, 1 falling)" in status.message
        assert "1 unpaired" in status.message and "3 lost" in status.message
        # Quiet for a long time: still OK (edges are human-paced).
        with node.lock:
            later = node.edges_status(node.last_edge_mono_ns + int(3600e9), "inactive")
        assert level(later) == OK and "last 3600.0 s ago" in later.message
        assert h.spin_until(lambda: any(
            s.name == DIAG for a in h.diagnostics for s in a.status), timeout=3.0)
        assert node.diag_timer.timer_period_ns == 1_000_000_000
    finally:
        h.close()


def test_diagnostics_of_the_deglitcher(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node, recorder = recording_node(context, factory, hold_us=30_000)
    try:
        fake = factory.fake
        release = glitchy_burst(fake, T_NS, n=50)
        raw = fake.line_seqno
        assert wait(lambda: len(recorder.messages) == 2)
        status = by_name(node.publish_diagnostics(), DIAG)
        v = values(status)
        assert level(status) == OK
        assert (v["hold_us"], v["edges"], v["filtered_on"], v["filtered_off"]) == (
            "30000", "2", "1", "1")
        assert (v["imprecise_on"], v["imprecise_off"], v["state"]) == ("0", "0", "inactive")
        assert v["raw_events"] == str(raw) and v["glitches_suppressed"] == str(raw - 2)
        assert v["rising"] == str(raw - 1) and v["falling"] == "1"
        assert v["lost"] == "0" and v["published"] == "2" and v["publish_dropped"] == "0"
        for key in ("latency_last_us", "latency_p50_us", "latency_max_us",
                    "publish_latency_last_us", "publish_latency_p50_us",
                    "publish_latency_max_us", "publish_queue", "publish_queue_high",
                    "publish_queue_max", "publish_errors", "unpaired"):
            assert key in v, key
        assert ("2 edges (1 on, 1 off) from %d kernel events (%d glitches suppressed, hold "
                "30000 us)" % (raw, raw - 2)) in status.message
        assert recorder.messages[1].header.stamp.nanosec == (release % 1_000_000_000)
    finally:
        node.close()
        node.destroy_node()


def test_a_fake_chip_warns(context):
    node = make_node(context, Factory())
    try:
        status = by_name(node.publish_diagnostics(), DIAG)
        assert level(status) == WARN and "fake" in status.message
        assert status.hardware_id == "fake:27"
    finally:
        node.close()
        node.destroy_node()


def test_a_failing_read_stops_the_reader_with_an_error(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node = make_node(context, factory)
    try:
        factory.fake.feed(True)
        assert wait(lambda: node.raw_events == 1)
        factory.fake.fail(GpioError(errno.EIO, "reading edges of GPIO line 27: I/O error"))
        assert wait(lambda: node.error is not None)
        assert wait(lambda: not node._thread.is_alive())
        status = by_name(node.publish_diagnostics(), DIAG)
        assert level(status) == ERROR and "edges stopped" in status.message
        assert "I/O error" in status.message
    finally:
        node.close()
        node.destroy_node()
    assert factory.fake.closed


# -- shutdown ---------------------------------------------------------------------------------

def test_close_stops_the_reader_and_releases_the_line(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node = make_node(context, factory)
    try:
        assert wait(lambda: factory.fake.reads >= 1)     # the reader waits on the line
        started = time.monotonic()
        node.close()
        assert time.monotonic() - started < 1.0
        assert not node._thread.is_alive()
        assert factory.fake.closed and not factory.fake.opened
        node.close()                                     # twice: nothing more
        assert node.publish_diagnostics() is None
        assert node.current_value() is None
    finally:
        node.destroy_node()


def test_main_releases_the_line_from_runs_finally(monkeypatch, capfd):
    factory = Factory()
    monkeypatch.setattr(gpio_edges, "make_edge_input", factory)
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain_id()))
    sigint = signal.getsignal(signal.SIGINT)
    result = {}

    def stop_soon():
        assert wait(lambda: factory.fakes and factory.fake.reads >= 2)
        factory.fake.feed(True)
        time.sleep(0.2)
        rclpy.shutdown()

    stopper = threading.Thread(target=stop_soon, daemon=True)
    stopper.start()
    try:
        result["rc"] = gpio_edges.main(args=["--ros-args", "-p", "gpio_chip:=fake"])
    finally:
        signal.signal(signal.SIGINT, sigint)
        stopper.join(5.0)
    assert result["rc"] == 0
    assert factory.fake.closed
    err = capfd.readouterr().err
    assert "Traceback" not in err and "touch:0:27" in err


# -- parameters and refusals ------------------------------------------------------------------

def test_defaults(context):
    factory = Factory()
    node = GpioEdges(input_factory=factory, context=context)
    try:
        assert factory.calls == [("", 27, False, "bear_ptp_edges")]
        info = factory.fake.info
        assert (info["bias"], info["debounce_us"], info["event_buffer"]) == ("pull_down", 0, 1024)
        assert node.hold_us == 20000 and node.deglitcher.hold_us == 20000
        assert not node.deglitcher.active               # the fake line reads inactive
        assert node.publish_queue_max == 10000
        assert (node.topic, node.frame_id, node.source, node.report, node.label) == (
            "/touch/edges", "touch", "touch", 27, "Touch")
        assert node.stream == "touch:0:27"
        assert node.qos.depth == 100 and node.qos.reliability == ReliabilityPolicy.RELIABLE
    finally:
        node.close()
        node.destroy_node()


def test_choices_reach_the_line_and_the_stream(context):
    factory = Factory()
    node = make_node(context, factory, gpio_line=17.0, active_low="true", bias="pull_up",
                     debounce_us=0, event_buffer=64, source="pi_touch", report=200,
                     qos_depth=10.0, reliable=False, hold_us=5000.0)
    try:
        assert factory.calls == [("fake", 17, True, "bear_ptp_edges")]
        info = factory.fake.info
        assert (info["bias"], info["event_buffer"], info["active_low"]) == ("pull_up", 64, True)
        assert node.stream == "pi_touch:0:200"
        assert node.hold_us == 5000 and node.deglitcher.hold_ns == 5_000_000
        assert node.qos.depth == 10 and node.qos.reliability == ReliabilityPolicy.BEST_EFFORT
    finally:
        node.close()
        node.destroy_node()


@pytest.mark.parametrize("name,value", [
    ("gpio_line", -1), ("gpio_line", 2.5), ("gpio_line", 300), ("bias", "up"), ("bias", ""),
    ("debounce_us", -1), ("hold_us", -1), ("hold_us", 2_000_000), ("event_buffer", 2000),
    ("event_buffer", -1), ("report", 256), ("report", -2), ("source", ""), ("source", "a:b"), ("qos_depth", 0),
    ("active_low", "maybe"), ("reliable", 2)])
def test_bad_parameters_are_a_clean_value_error(context, name, value):
    factory = Factory()
    with pytest.raises(ValueError, match="gpio_line|report" if name == "gpio_line" else name):
        make_node(context, factory, **{name: value})
    assert factory.calls == []          # refused before the line is touched


def test_refuses_sim_time(context):
    factory = Factory()
    with pytest.raises(SimTimeRefused):
        make_node(context, factory, use_sim_time=True)
    assert factory.calls == []


def test_a_busy_line_is_a_clean_error_naming_who_holds_it(context):
    from test_gpio import EdgeKernel, chip
    kernel = EdgeKernel({"/dev/gpiochip0": chip("pinctrl-bcm2711", 58, "gpiochip0",
                                                {27: "GPIO27"}, used={27: "bear_ptp_led"})})

    def real(chip_path, line, active_low, consumer):
        return GpioEdgeInput(chip_path, line, active_low, consumer, syscalls=kernel)

    with pytest.raises(GpioUnavailable) as raised:
        make_node(context, real, gpio_chip="/dev/gpiochip0")
    text = str(raised.value)
    assert isinstance(raised.value, ValueError)
    assert "line 27" in text and "in use by 'bear_ptp_led'" in text and "led_sync" in text
    assert kernel.fds == {}
    # The real input, on a chip that does not exist.
    with pytest.raises(GpioUnavailable, match="gpiochip9"):
        make_node(context, None, gpio_chip="/nonexistent/gpiochip9")


def test_a_failure_after_the_line_is_open_still_releases_it(context):
    factory = Factory()
    with pytest.raises(Exception):
        make_node(context, factory, topic="not a topic!")
    assert factory.fake.closed


def test_main_reports_a_bad_parameter_or_line_in_one_line(monkeypatch, capfd):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain_id()))
    assert gpio_edges.main(args=["--ros-args", "-p", "bias:=sideways"]) == 1
    err = capfd.readouterr().err
    assert "bias" in err and "Traceback" not in err
    assert gpio_edges.main(args=["--ros-args", "-p", "gpio_chip:=/nonexistent/gpiochip9"]) == 1
    err = capfd.readouterr().err
    assert "gpiochip9" in err and "Traceback" not in err


# -- camera_led_calib takes these edges -------------------------------------------------------

def gpio_scene(context, lose=(), **params):
    """test_led_calib's synthetic camera filming the LED, whose edges come
    from a gpio_edges node: each edge is fed to its fake input with the
    kernel's stamp = the LED's true instant (ns, on the camera's clock),
    read by the node's own thread, and the message it publishes goes to
    camera_led_calib 2 ms later. Edge numbers in `lose` are skipped, as a
    full kernel buffer would. With the deglitcher (hold_us > 0) each OFF
    goes out hold_us after its falling event, with that event's stamp."""
    import test_led_calib as tlc

    factory = Factory(chip_path="/dev/gpiochip0")
    node, recorder = recording_node(context, factory, **params)
    seqno = [0]

    def make(i, t_us, on):
        seqno[0] += 1
        while seqno[0] in lose:
            seqno[0] += 1
        factory.fake.feed(on, timestamp_ns=t_us * 1000, line_seqno=seqno[0])
        assert wait(lambda: len(recorder.messages) == i + 1)
        return t_us + 2_000, recorder.messages[-1]

    try:
        scene = tlc.Scene(n_edges=16, seed=6, edge_maker=make)
    finally:
        node.close()
        node.destroy_node()
    return tlc, scene, recorder.messages


def test_camera_led_calib_measures_the_delay_from_gpio_edges(context):
    tlc, scene, messages = gpio_scene(context)
    assert all(m.status == 0 and m.clock == 5 and (m.source, m.report) == ("touch", 27)
               for m in messages)
    # As camera_touch_calib.launch.py starts it by default.
    calib = tlc.make_node(context, edge_stream="touch:0:27", edges_topic="/touch/edges",
                          edges_qos_depth=1000, min_edges=8, max_lag_ms=100.0)
    log = tlc.capture_log(calib)
    try:
        tlc.feed(calib, scene.events)
        msg, result = calib.report()
        status = calib.calibration_status(calib.now_us())
    finally:
        calib.close()
        calib.destroy_node()
    # The edges are on the camera's own clock: the delay measured is the
    # camera's true delay, as with led_sync, and the advice is delay_us.
    assert result["valid"], result
    assert abs(result["delay_us"] - tlc.D_TRUE) <= 20, result
    assert msg.valid and msg.reference == "touch:0:27"
    assert msg.reference_samples == 16
    assert calib.edges == 16 and calib.imprecise == 0 and calib.malformed == 0
    assert calib.edges_lost == 0 and calib.edges_too_close == 0
    v = tlc.values(status)
    assert v["edge_stream"] == "touch:0:27" and v["reference"] == "touch:0:27"
    assert v["edge_clock"] == "5" and v["camera_clock"] == "5"
    assert v["clocks"] == "edges 5, camera 5: both a host's realtime clock"
    assert tlc.level(status) == OK
    line = [text for text in log.at("info") if text.startswith("camera:test_cam vs ")][-1]
    assert "put delay_us:" in line and "End to end" not in line
    assert not log.at("warn")


def test_camera_led_calib_counts_edges_the_kernel_dropped(context):
    # Every kernel event (hold_us 0): the counter is the kernel's line_seqno.
    tlc, scene, messages = gpio_scene(context, lose=(4, 9, 10), hold_us=0)
    assert [m.seq for m in messages][:6] == [1, 2, 3, 5, 6, 7]
    assert messages[-1].lost == 3
    calib = tlc.make_node(context, edge_stream="touch:0:27", edges_topic="/touch/edges")
    try:
        for m in messages:
            calib.on_edge(m)
        assert calib.edges == 16 and calib.edges_lost == 3
    finally:
        calib.close()
        calib.destroy_node()

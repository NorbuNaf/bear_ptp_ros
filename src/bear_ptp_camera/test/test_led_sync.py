"""The led_sync node under ROS, blinking a fake GPIO line.

A listener node checks the edges on the topic against the brackets the fake
line recorded, and the node's /diagnostics. Every test runs on a private
context and its own domain, so a node running on this machine (or another
test process) cannot leak into it. No GPIO hardware is touched: the ioctl
path is tested in test_gpio.py against a fake kernel.

Needs the workspace sourced (rclpy, bear_ptp_msgs importable); skipped
otherwise so the pure tests still run anywhere. Skipped by a mark, never by
raising at import: the launch_testing pytest plugin imports every test file
in this directory while collecting any one of them, so a module-level
importorskip here would skip the pure tests in the files next to it too.
"""

import errno
import os
import random
import signal
import sys
import threading
import time

import pytest

from bear_ptp_camera.gpio import FakeGpioOutput, GpioError

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import ReliabilityPolicy

    from bear_ptp_camera import led_sync
    from bear_ptp_camera.common import SimTimeRefused
    from bear_ptp_camera.led_sync import GpioUnavailable, LedSync
    from bear_ptp_msgs.msg import SensorSample
    from diagnostic_msgs.msg import DiagnosticArray
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)

DIAG = "led_sync: led"


def domain_id():
    return random.Random(os.getpid() + 31).randint(1, 101)


@pytest.fixture
def context():
    # A private context on its own domain (see the module docstring).
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


class Factory:
    """gpio_factory: a FakeGpioOutput per call, kept, with the arguments the
    node passed. chip_path overrides what the fake calls its chip (a
    non-"fake" name makes the node treat it as hardware)."""

    def __init__(self, chip_path=None, **fake_kwargs):
        self.chip_path = chip_path
        self.fake_kwargs = fake_kwargs
        self.calls = []
        self.fakes = []

    def __call__(self, chip, line, active_low, consumer):
        self.calls.append((chip, line, active_low, consumer))
        fake = FakeGpioOutput(self.chip_path or chip or "fake", line, active_low, consumer,
                              **self.fake_kwargs)
        self.fakes.append(fake)
        return fake

    @property
    def fake(self):
        return self.fakes[-1]


def make_node(context, factory=None, **params):
    params.setdefault("gpio_chip", "fake")
    overrides = [Parameter(name, value=value) for name, value in params.items()]
    return LedSync(gpio_factory=factory, context=context, parameter_overrides=overrides)


class Harness:
    def __init__(self, context, node):
        self.node = node
        self.listener = rclpy.create_node("led_sync_listener", context=context)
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


def stamp_us(stamp):
    return stamp.sec * 1_000_000 + stamp.nanosec // 1000


def by_name(array, name):
    found = [s for s in array.status if s.name == name]
    assert found, "no diagnostic %r in %s" % (name, [s.name for s in array.status])
    return found[0]


def values(status):
    return {kv.key: kv.value for kv in status.values}


def as_int(level_value):
    return level_value[0] if isinstance(level_value, bytes) else level_value


def level(status):
    """A status's level as an int (Humble's levels are one-byte bytes)."""
    return as_int(status.level)


# diagnostic_msgs/DiagnosticStatus levels, as ints.
OK, WARN, ERROR = 0, 1, 2


# -- edges ------------------------------------------------------------------------------------

def test_edges_alternate_and_are_stamped_inside_their_bracket(context):
    factory = Factory()
    node = make_node(context, factory, period_s=0.05, jitter_s=0.01, max_span_us=100_000,
                     frame_id="led_frame")
    h = Harness(context, node)
    try:
        assert h.matched()
        assert h.spin_until(lambda: len(h.edges) >= 6)
    finally:
        h.close()
    got = h.edges
    writes = factory.fake.writes
    assert len(writes) >= len(got) + 1           # every published edge, then close's off
    for i, msg in enumerate(got):
        before, after, on = writes[i]
        on_expected = i % 2 == 0                 # the line starts off: on, off, on, ...
        assert on is on_expected
        assert msg.values.tolist() == [1.0 if on else 0.0]
        assert msg.raw.tolist() == [1 if on else 0]
        stamp = stamp_us(msg.header.stamp)
        assert stamp == (before + after) // 2 and before <= stamp <= after
        assert stamp_us(msg.received) == after
        assert msg.seq == i + 1
        assert msg.clock == SensorSample.CLOCK_HOST == 5
        assert (msg.source, msg.node, msg.addr, msg.report, msg.label, msg.unit) == \
            ("led_sync", 0, 0, 0, "LED", "")
        assert (msg.raw_scale, msg.raw_unit, msg.lost, msg.status) == (1.0, "", 0, 0)
        assert msg.header.frame_id == "led_frame"
    # Edges are at least period_s apart (the interval starts after the
    # previous edge) and come on schedule (generous bound: a loaded machine).
    stamps = [stamp_us(m.header.stamp) for m in got]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert min(gaps) >= 49_000, gaps
    assert max(gaps) <= 500_000, gaps
    # The stamps are on the realtime clock: within a few seconds of now.
    assert abs(stamps[-1] - time.time_ns() // 1000) < 5_000_000
    # close() turned it off.
    assert writes[-1][2] is False and factory.fake.closed and factory.fake.level is False


def test_slow_writes_go_out_imprecise(context):
    # Rising edges take 3 ms between the clock reads, falling ones do not.
    factory = Factory(chip_path="/dev/gpiochip0",
                      set_hook=lambda on: time.sleep(0.003) if on else None)
    node = make_node(context, factory, period_s=0.04, jitter_s=0.0, max_span_us=1000)
    h = Harness(context, node)
    try:
        assert h.matched()
        assert h.spin_until(lambda: len(h.edges) >= 6)
        array = node.publish_diagnostics()
    finally:
        h.close()
    for msg, (before, after, on) in zip(h.edges, factory.fake.writes):
        assert msg.status == (1 if after - before > 1000 else 0)
        if on:
            assert after - before >= 3000 and msg.status == 1
    assert any(m.status == 0 for m in h.edges)
    status = by_name(array, DIAG)
    v = values(status)
    published = int(v["edges"])
    spans = [a - b for b, a, _ in factory.fake.writes[:published]]
    assert int(v["imprecise"]) == sum(1 for s in spans if s > 1000) >= published // 2
    assert int(v["span_max_us"]) == max(spans) >= 3000


def test_mostly_imprecise_edges_warn(context):
    factory = Factory(chip_path="/dev/gpiochip0", set_hook=lambda on: time.sleep(0.002))
    node = make_node(context, factory, period_s=0.03, jitter_s=0.0)   # max_span_us 50
    h = Harness(context, node)
    try:
        assert h.spin_until(lambda: node.edges >= 4)
        status = by_name(node.publish_diagnostics(), DIAG)
    finally:
        h.close()
    assert level(status) == WARN
    assert "imprecise" in status.message and "max_span_us 50" in status.message
    assert int(values(status)["span_p50_us"]) >= 2000


# -- diagnostics ------------------------------------------------------------------------------

def test_diagnostics_of_a_healthy_line(context):
    factory = Factory(chip_path="/dev/gpiochip0")
    node = make_node(context, factory, period_s=0.04, jitter_s=0.0, gpio_line=4,
                     max_span_us=1000)
    h = Harness(context, node)
    try:
        assert h.spin_until(lambda: node.edges >= 4)
        array = node.publish_diagnostics()
        status = by_name(array, DIAG)
        v = values(status)
        assert level(status) == OK, status.message
        assert status.hardware_id == "/dev/gpiochip0:4"
        assert v["chip"] == "/dev/gpiochip0" and v["label"] == "fake" and v["line"] == "4"
        assert v["line_name"] == "FAKE4" and v["stream"] == "led_sync:0:0"
        edges = int(v["edges"])
        assert edges >= 4 and int(v["rising"]) == (edges + 1) // 2
        assert v["imprecise"] == "0"
        spans = [a - b for b, a, _ in factory.fake.writes[:edges]]
        assert int(v["span_last_us"]) == spans[-1]
        assert int(v["span_max_us"]) == max(spans)
        assert int(v["span_p50_us"]) == sorted(spans)[len(spans) // 2]
        assert v["led"] == ("on" if edges % 2 else "off")
        assert float(v["switch_interval_s"]) == pytest.approx(0.0005)
        assert v["error"] == "-"
        assert "%d edges" % edges in status.message
        # And the same array reached /diagnostics.
        assert h.spin_until(lambda: any(
            s.name == DIAG and s.hardware_id == "/dev/gpiochip0:4"
            for a in h.diagnostics for s in a.status))
    finally:
        h.close()


def test_diagnostics_at_one_hertz_on_the_topic(context):
    node = make_node(context, Factory(), period_s=0.05, jitter_s=0.04)
    h = Harness(context, node)
    try:
        assert node.diag_timer.timer_period_ns == 1_000_000_000

        def ours():
            return [s for a in h.diagnostics for s in a.status if s.name == DIAG]
        assert h.spin_until(lambda: ours(), timeout=3.0)
        status = ours()[-1]
        # A fake chip is not a blinking LED: worth a warning, not an OK.
        assert level(status) == WARN and "fake" in status.message
        assert status.hardware_id == "fake:17"
    finally:
        h.close()


def test_a_failing_line_stops_the_edges_with_an_error(context):
    failing = threading.Event()

    def hook(on):
        if failing.is_set():
            raise GpioError(errno.EIO, "Input/output error")

    factory = Factory(chip_path="/dev/gpiochip0", set_hook=hook)
    node = make_node(context, factory, period_s=0.03, jitter_s=0.0)
    h = Harness(context, node)
    try:
        assert h.spin_until(lambda: node.edges >= 2)
        failing.set()
        assert h.spin_until(lambda: node.error is not None)
        edges = node.edges
        status = by_name(node.publish_diagnostics(), DIAG)
        assert level(status) == ERROR
        assert "edges stopped" in status.message and "Input/output error" in status.message
        time.sleep(0.1)
        assert node.edges == edges and not node._thread.is_alive()
        # Diagnostics on the topic carry the error too.
        assert h.spin_until(lambda: any(
            s.name == DIAG and level(s) == ERROR
            for a in h.diagnostics for s in a.status))
    finally:
        # The off write fails too: close() warns, and still releases the line.
        h.close()
    assert factory.fake.closed and not factory.fake.opened


def test_no_edge_for_too_long_warns(context):
    node = make_node(context, Factory(chip_path="/dev/gpiochip0"), period_s=5.0, jitter_s=0.0)
    try:
        status = by_name(node.publish_diagnostics(), DIAG)
        assert level(status) == OK and "first edge" in status.message
        later = node._started_mono_ns + int(7e9)
        with node.lock:
            status = node.led_status(later)
        assert level(status) == WARN and "no edge for 7.0 s" in status.message
    finally:
        node.close()
        node.destroy_node()


# -- shutdown ---------------------------------------------------------------------------------

def test_close_turns_a_lit_led_off_and_releases_the_line(context):
    factory = Factory()
    previous = sys.getswitchinterval()
    node = make_node(context, factory, period_s=0.3, jitter_s=0.0)
    h = Harness(context, node)
    try:
        assert sys.getswitchinterval() == pytest.approx(led_sync.SWITCH_INTERVAL_S)
        assert h.spin_until(lambda: len(h.edges) >= 1)
        assert factory.fake.level is True                 # lit: the first edge turns it on
        node.close()
        writes = list(factory.fake.writes)
        assert [w[2] for w in writes] == [True, False]
        assert factory.fake.level is False and factory.fake.closed and not factory.fake.opened
        assert not node._thread.is_alive()
        assert sys.getswitchinterval() == pytest.approx(previous)
        node.close()                                      # twice: nothing more happens
        assert factory.fake.writes == writes
        assert node.publish_diagnostics() is None
        time.sleep(0.4)                                   # no edge after close
        assert factory.fake.writes == writes
    finally:
        h.close()


def test_close_from_another_thread_while_waiting(context):
    factory = Factory()
    node = make_node(context, factory, period_s=30.0, jitter_s=0.0)
    try:
        closer = threading.Thread(target=node.close)
        started = time.monotonic()
        closer.start()
        closer.join(5.0)
        # The edge thread was sleeping 30 s; close() wakes it at once.
        assert not closer.is_alive() and time.monotonic() - started < 2.0
        assert not node._thread.is_alive()
        assert [w[2] for w in factory.fake.writes] == [False] and factory.fake.closed
    finally:
        node.close()
        node.destroy_node()


def test_main_closes_the_led_from_runs_finally(monkeypatch, capfd):
    # main() as `ros2 run` starts it, on the default context (on this test's
    # domain), shut down from outside: run()'s finally must turn the LED off.
    factory = Factory()
    monkeypatch.setattr(led_sync, "make_gpio", factory)
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain_id()))
    sigint = signal.getsignal(signal.SIGINT)
    result = {}

    def stop_after_edges():
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not (
                factory.fakes and len(factory.fake.writes) >= 3):
            time.sleep(0.01)
        rclpy.shutdown()

    stopper = threading.Thread(target=stop_after_edges, daemon=True)
    stopper.start()
    try:
        result["rc"] = led_sync.main(args=["--ros-args", "-p", "gpio_chip:=fake",
                                           "-p", "period_s:=0.03", "-p", "jitter_s:=0"])
    finally:
        signal.signal(signal.SIGINT, sigint)   # run() ignores SIGINT once closing
        stopper.join(5.0)
    assert result["rc"] == 0
    fake = factory.fake
    assert len(fake.writes) >= 4 and fake.writes[-1][2] is False
    assert fake.closed and fake.level is False
    assert "Traceback" not in capfd.readouterr().err


# -- parameters and refusals ------------------------------------------------------------------

def test_defaults(context):
    factory = Factory()
    node = LedSync(gpio_factory=factory, context=context)
    try:
        assert factory.calls == [("", 17, False, "bear_ptp_led")]
        assert (node.period_s, node.jitter_s, node.max_span_us) == (0.5, 0.05, 50)
        assert (node.topic, node.frame_id, node.seed) == ("/led_sync/edges", "led_sync", 0)
        assert node.qos.depth == 100 and node.qos.reliability == ReliabilityPolicy.RELIABLE
    finally:
        node.close()
        node.destroy_node()


def test_integer_and_text_values_are_accepted(context):
    factory = Factory()
    node = make_node(context, factory, period_s=2, jitter_s=0, max_span_us=80.0, gpio_line=5.0,
                     active_low="true", qos_depth=10.0, reliable=False)
    try:
        assert node.period_s == 2.0 and isinstance(node.period_s, float)
        assert node.jitter_s == 0.0 and isinstance(node.jitter_s, float)
        assert node.max_span_us == 80 and isinstance(node.max_span_us, int)
        assert factory.calls == [("fake", 5, True, "bear_ptp_led")]
        assert node.qos.depth == 10 and node.qos.reliability == ReliabilityPolicy.BEST_EFFORT
    finally:
        node.close()
        node.destroy_node()


@pytest.mark.parametrize("name,value", [
    ("period_s", "soon"), ("period_s", 0), ("period_s", -0.5), ("period_s", float("nan")),
    ("period_s", float("inf")), ("jitter_s", -0.01), ("jitter_s", float("inf")),
    ("gpio_line", -1), ("gpio_line", 2.5), ("gpio_line", "seventeen"), ("max_span_us", -1),
    ("qos_depth", 0), ("seed", -3), ("active_low", "maybe"), ("reliable", 2)])
def test_bad_parameters_are_a_clean_value_error(context, name, value):
    factory = Factory()
    with pytest.raises(ValueError, match=name):
        make_node(context, factory, **{name: value})
    assert factory.calls == []          # refused before the line is touched


def test_refuses_sim_time(context):
    factory = Factory()
    with pytest.raises(SimTimeRefused):
        make_node(context, factory, use_sim_time=True)
    assert factory.calls == []


def test_an_unusable_line_is_a_clean_error(context):
    class Denied:
        def __init__(self, *args):
            pass

        def open(self, initial=False):
            raise PermissionError(errno.EACCES, "permission denied opening /dev/gpiochip0 "
                                                "(in Docker: device_cgroup_rules ...)")

    with pytest.raises(GpioUnavailable) as raised:
        make_node(context, Denied, gpio_chip="/dev/gpiochip0")
    assert isinstance(raised.value, ValueError)
    assert "line 17" in str(raised.value) and "permission denied" in str(raised.value)
    assert isinstance(raised.value.__cause__, PermissionError)
    # The real GpioOutput, on a chip that does not exist.
    with pytest.raises(GpioUnavailable, match="gpiochip9"):
        make_node(context, None, gpio_chip="/nonexistent/gpiochip9")


def test_a_failure_after_the_line_is_open_still_releases_it(context):
    factory = Factory()
    previous = sys.getswitchinterval()
    with pytest.raises(Exception):
        make_node(context, factory, topic="not a topic!")
    assert factory.fake.closed and factory.fake.level is False
    assert sys.getswitchinterval() == pytest.approx(previous)


def test_main_reports_a_bad_parameter_or_line_in_one_line(monkeypatch, capfd):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain_id()))
    assert led_sync.main(args=["--ros-args", "-p", "period_s:=soon"]) == 1
    err = capfd.readouterr().err
    assert "period_s" in err and "Traceback" not in err
    assert led_sync.main(args=["--ros-args", "-p", "gpio_chip:=/nonexistent/gpiochip9"]) == 1
    err = capfd.readouterr().err
    assert "gpiochip9" in err and "Traceback" not in err


def test_the_jitter_is_reproducible_with_a_seed(context):
    # With a 10 s period no edge happens; close() joins the edge thread,
    # which drew exactly one interval (its first) when it started.
    node = make_node(context, Factory(), period_s=10.0, jitter_s=0.05, seed=7)
    node.close()
    try:
        expected = random.Random(7)
        expected.uniform(0.0, 0.05)
        for _ in range(20):
            interval = node._interval_ns()
            assert interval == int(round((10.0 + expected.uniform(0.0, 0.05)) * 1e9))
            assert 10_000_000_000 <= interval <= 10_050_000_000
    finally:
        node.destroy_node()
    # seed 0: a different pattern every run.
    a = make_node(context, Factory(), period_s=10.0, jitter_s=0.05)
    b = make_node(context, Factory(), period_s=10.0, jitter_s=0.05)
    try:
        a.close()
        b.close()
        assert [a._interval_ns() for _ in range(5)] != [b._interval_ns() for _ in range(5)]
    finally:
        a.destroy_node()
        b.destroy_node()

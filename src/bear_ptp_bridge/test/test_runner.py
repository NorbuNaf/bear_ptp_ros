"""LinkRunner and port auto-detection without ROS: events forwarded, failures
retried with a fresh link, busy ports retried soon."""

import random
import threading
import time

import pytest
from bear_ptp_host.link import ErrorEvent, OtherEvent

from bear_ptp_bridge.runner import (BUSY_QUICK_RETRIES, BUSY_RETRY_S, LinkRunner, PortBusy,
                                    PortFinder, PortNotFound)


class OneShotLink:
    """Emits its lines, then fails like an unplugged port (or waits for stop)."""

    def __init__(self, lines, fail=True):
        self.lines = lines
        self.fail = fail

    def run(self, stop, on_event):
        for line in self.lines:
            on_event(OtherEvent(1, 2, line))
        if self.fail:
            on_event(ErrorEvent(3, 4, OSError("device disconnected")))
            return
        stop.wait()


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def test_reopens_a_fresh_link_after_each_failure():
    made = []
    events = []
    lock = threading.Lock()

    def make_link():
        made.append(len(made))
        if len(made) == 1:
            raise PortNotFound("nothing plugged in yet")
        return OneShotLink(["hello %d" % len(made)], fail=len(made) < 3)

    def on_event(event):
        with lock:
            events.append(event)

    runner = LinkRunner(make_link, on_event, retry_s=0.05)
    runner.start()
    try:
        assert wait_for(lambda: len(made) == 3 and runner.link is not None)
    finally:
        assert runner.stop()
    kinds = [type(e).__name__ for e in events]
    assert kinds == ["ErrorEvent", "OtherEvent", "ErrorEvent", "OtherEvent"]
    assert isinstance(events[0].error, PortNotFound)
    assert [e.line for e in events if isinstance(e, OtherEvent)] == ["hello 2", "hello 3"]
    assert runner.failures == 2 and runner.attempts == 3
    assert runner.link is None and not runner.alive


def test_an_exception_inside_run_is_reported_and_retried():
    calls = []

    class Broken:
        def run(self, stop, on_event):
            calls.append(1)
            raise ValueError("parser bug")

    events = []
    runner = LinkRunner(Broken, events.append, retry_s=0.02)
    runner.start()
    try:
        assert wait_for(lambda: len(calls) >= 2)
    finally:
        runner.stop()
    assert isinstance(events[0], ErrorEvent) and isinstance(events[0].error, ValueError)


def test_stop_ends_a_running_link_promptly():
    runner = LinkRunner(lambda: OneShotLink([], fail=False), lambda e: None, retry_s=10)
    runner.start()
    assert wait_for(lambda: runner.link is not None)
    started = time.monotonic()
    assert runner.stop(timeout=2.0)
    assert time.monotonic() - started < 1.0


# -- auto-detection with another bridge probing the same ports ------------------------------

def test_finder_returns_the_first_port_of_its_kind():
    kinds = {"/dev/a": "master", "/dev/b": "direct", "/dev/c": "direct"}
    finder = PortFinder("direct", "direct IMU", kinds.get, lambda: list(kinds))
    assert finder.find() == "/dev/b"


def test_finder_says_busy_with_a_jittered_quick_retry_then_gives_up_on_quick():
    kinds = {"/dev/a": "master", "/dev/b": "busy"}
    finder = PortFinder("direct", "direct IMU", kinds.get, lambda: list(kinds),
                        rng=random.Random(1))
    waits = []
    for _ in range(BUSY_QUICK_RETRIES):
        with pytest.raises(PortBusy) as caught:
            finder.find()
        assert "/dev/b" in str(caught.value)
        waits.append(caught.value.retry_after_s)
    assert all(BUSY_RETRY_S[0] <= w <= BUSY_RETRY_S[1] for w in waits)
    assert len(set(waits)) > 1     # jittered, so two bridges do not retry in step
    # Still busy after that many: it is owned, not being probed. Normal pace.
    with pytest.raises(PortNotFound) as caught:
        finder.find()
    assert not isinstance(caught.value, PortBusy)
    # Found at last: the streak starts over.
    kinds["/dev/b"] = "direct"
    assert finder.find() == "/dev/b" and finder.busy_streak == 0


def test_finder_with_nothing_busy_is_not_found():
    finder = PortFinder("master", "master", lambda port: None, lambda: ["/dev/a"])
    with pytest.raises(PortNotFound) as caught:
        finder.find()
    assert not isinstance(caught.value, PortBusy)


def test_busy_is_what_the_host_probe_says():
    # PortFinder's probe is bear_ptp_host.ports.probe_kind: its word for a
    # port another program has open must be the one find() looks for.
    from bear_ptp_host.ports import BUSY
    assert BUSY == "busy"


def test_runner_retries_a_busy_port_soon_not_after_retry_s():
    made = []

    def make_link():
        made.append(time.monotonic())
        if len(made) == 1:
            raise PortBusy("busy: /dev/b", retry_after_s=0.05)
        return OneShotLink([], fail=False)

    runner = LinkRunner(make_link, lambda event: None, retry_s=30.0)
    runner.start()
    try:
        assert wait_for(lambda: runner.link is not None, timeout=2.0)
    finally:
        runner.stop()
    assert len(made) == 2 and made[1] - made[0] < 1.0

"""A link's read loop on a background thread, reopened after every failure.

A bear_ptp_host link (MasterLink, DirectImuLink) owns one serial port and
blocks in run() until it is told to stop or the port fails; on a failure it
emits an ErrorEvent and returns. A board unplugged and plugged back in
comes back as a new port, possibly under another name, so the runner does
not reuse the dead link: every retry_s it asks make_link() for a fresh one
(which may look the port up again) until stop() is called.

No ROS here: the node passes in what to build and what to do with each
event, so this can be tested with a fake link and plain pytest.
"""

import random
import threading
import time

from bear_ptp_host.link import ErrorEvent

DEFAULT_RETRY_S = 2.0
# A port another process holds (most often the other bridge, probing every
# Pico port at the same moment at startup) is free again within a probe's
# length: retry soon, at a random moment so two bridges do not keep
# colliding in step...
BUSY_RETRY_S = (0.2, 0.8)
# ...but only this many times in a row: a port that stays busy is owned
# (by the other bridge's link, or another program), and the normal retry_s
# applies after that.
BUSY_QUICK_RETRIES = 10


class PortNotFound(OSError):
    """make_link() found no board to open (auto-detection came up empty)."""


class PortBusy(PortNotFound):
    """Auto-detection found nothing, but some port could not be opened
    because another process had it: the board may be there. The runner
    waits retry_after_s instead of its retry_s."""

    def __init__(self, message, retry_after_s):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class PortFinder:
    """Auto-detection of one kind of board among the Pico ports.

    probe(port) says what a port is: "master", "child", "direct", "busy"
    (another process has it open) or None (silent, or unreadable) --
    bear_ptp_host.ports.probe_kind. The probe stops at the first line that
    says what the board is, so a bridge probing the other bridge's board
    lets go of it within about a second.
    find() returns the first port of `kind`; if there is none it raises
    PortBusy (retry soon, with jitter) when any port was busy and fewer than
    BUSY_QUICK_RETRIES finds in a row have been, else PortNotFound (retry
    at the runner's normal pace)."""

    def __init__(self, kind, what, probe, list_ports, rng=None):
        self.kind = kind
        self.what = what
        self.probe = probe
        self.list_ports = list_ports
        self.rng = rng or random.Random()
        self.busy_streak = 0

    def find(self):
        ports = list(self.list_ports())
        busy = []
        for port in ports:
            found = self.probe(port)
            if found == self.kind:
                self.busy_streak = 0
                return port
            if found == "busy":
                busy.append(port)
        if busy:
            self.busy_streak += 1
            # Stable text (no random numbers): the node logs a message once
            # until it changes, and quick retries should not flood the log.
            message = "no %s found among %d Pico port(s); busy (open elsewhere): %s" % (
                self.what, len(ports), ", ".join(busy))
            if self.busy_streak <= BUSY_QUICK_RETRIES:
                raise PortBusy(message, self.rng.uniform(*BUSY_RETRY_S))
            raise PortNotFound(message)
        self.busy_streak = 0
        raise PortNotFound("no %s found among %d Pico port(s)" % (self.what, len(ports)))


def _now():
    return time.monotonic_ns() // 1000, time.time_ns() // 1000


class LinkRunner:
    def __init__(self, make_link, on_event, retry_s=DEFAULT_RETRY_S, name="bear_ptp_link"):
        self.make_link = make_link
        self.on_event = on_event
        self.retry_s = retry_s
        self.stop_event = threading.Event()
        self.link = None       # the link currently running, for diagnostics
        self.attempts = 0      # make_link() calls
        self.failures = 0      # runs (or attempts to build one) that ended in an error
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self, timeout=5.0):
        """Ask the loop to end and wait for it. A link notices within its
        read timeout (0.2 s); auto-detection probing a port can take a few
        seconds, and the thread is a daemon so a slow one cannot hold up
        the process's exit."""
        self.stop_event.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def alive(self):
        return self._thread.is_alive()

    def _error(self, error):
        self.failures += 1
        self.on_event(ErrorEvent(*_now(), error))

    def _run(self):
        while not self.stop_event.is_set():
            self.attempts += 1
            failures = self.failures
            wait_s = self.retry_s
            try:
                link = self.make_link()
            except Exception as exc:  # no port, a bad parameter: report and retry
                self._error(exc)
                # A busy port is worth trying again soon (see PortBusy).
                retry_after_s = getattr(exc, "retry_after_s", None)
                if retry_after_s is not None:
                    wait_s = min(float(retry_after_s), self.retry_s)
            else:
                self.link = link
                try:
                    link.run(self.stop_event, self._forward)
                except Exception as exc:
                    # Not a port failure (those come as an ErrorEvent): a bug
                    # in a parser or a callback. Reported the same way, and
                    # the port is reopened rather than the bridge dying.
                    self._error(exc)
                finally:
                    self.link = None
            if self.stop_event.is_set():
                break
            if self.failures == failures:
                # run() returned without saying why (a link that only ends on
                # stop should not): still wait before going again, never spin.
                self.failures += 1
            self.stop_event.wait(wait_s)

    def _forward(self, event):
        if isinstance(event, ErrorEvent):
            self.failures += 1
        self.on_event(event)

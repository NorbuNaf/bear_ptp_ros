"""Node led_sync: blinks an LED on a GPIO line and publishes the instant of every edge.

The camera's delay is measured by filming an LED whose edges are known on
the realtime clock to a few microseconds (camera_led_calib). This node makes
those edges. It owns one GPIO line (gpio.GpioOutput) and a thread that
toggles it: each change is one ioctl, bracketed by realtime clock reads
right before and right after, and the edge is published as a SensorSample
stamped with the bracket's midpoint, its width deciding whether the edge is
precise. A rolling shutter catches the change partway down a frame, at the
row read out at that instant, which is what the calibration measures.

Edges are spaced period_s + uniform(0, jitter_s) apart. The random part,
wider than a frame (33 ms at 30 fps), keeps the edges from locking onto the
frame rate: a fixed period would put every edge on the same few rows (or
always into the vertical blanking), and the row time could not be fitted.

How the bracket is kept narrow: the thread sleeps until ~2 ms before the
edge, then busy-waits to it, so the write starts on time without the
thread having just been woken (a wake-up is late by a scheduler tick at
worst, and nothing between the clock reads waits for one). Scheduling is on
the monotonic clock, so a realtime step does not stretch or collapse an
interval; only the bracket reads the realtime clock. The ioctl releases the
GIL, and in a process with other Python threads (the executor) the edge
thread can then wait for it before reading the second clock, by up to the
interpreter's switch interval (5 ms by default): the node sets it to
0.5 ms, and every edge whose bracket is still wider than max_span_us goes
out with status 1 (imprecise), which the calibration ignores. The bracket
itself is never wrong, only wide. No objects are built between the two
clock reads, so the garbage collector cannot run there.

Published (topic, default /led_sync/edges): one SensorSample per edge,
source "led_sync", node 0, report 0 (stream id "led_sync:0:0"), label "LED",
values [1.0] for on and [0.0] for off (raw [1] / [0]), seq = the edge's
number counting from 1, status 0 or 1 (imprecise), clock CLOCK_HOST (stamped
on this host's realtime clock directly), received = the bracket's end.
/diagnostics at 1 Hz: "led_sync: led" with the chip, line, edge counts and
the bracket widths (last, median of the last SPAN_WINDOW, max).

The LED starts off (the line is requested with an initial value of 0), and
on shutdown it is turned off before the line is released: Raspberry Pi
kernels keep a released line at its last level.
"""

import collections
import math
import random
import sys
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node

from bear_ptp_msgs.msg import SensorSample

from .common import (DIAGNOSTICS_PERIOD_S, ERROR, OK, WARN, declare_bool, declare_number,
                     declare_string, qos, refuse_sim_time, run, set_stamp, status, system_clock)
from .gpio import DEFAULT_CONSUMER, FAKE_CHIP, HEADER_CHIP_LABELS, make_gpio
from .timing import CLOCK_HOST

SOURCE = "led_sync"
LABEL = "LED"
STREAM_ID = "led_sync:0:0"        # the stitcher's "<source>:<node>:<report>"
STATUS_PRECISE = 0
STATUS_IMPRECISE = 1
# The interpreter's switch interval while the node runs (s): how long the
# edge thread can wait for the GIL after the ioctl returns.
SWITCH_INTERVAL_S = 0.0005
# The thread sleeps until this long before an edge, then busy-waits (ns).
SPIN_NS = 2_000_000
# Edges the median bracket width is taken over.
SPAN_WINDOW = 200
# How long close() waits for the edge thread (s): it is never further
# than SPIN_NS of busy-waiting and one publish from noticing the stop.
JOIN_TIMEOUT_S = 2.0
# Below this jitter, edges can lock onto a 30 fps camera's frames (s).
FRAME_30FPS_S = 1 / 30


class GpioUnavailable(ValueError):
    """The GPIO line could not be requested at startup (no such chip or
    line, permission denied, held by another process).

    A ValueError so that common.run reports it as the one clean error line
    it gives any other configuration mistake, and exits 1: each of these is
    fixed in the configuration (gpio_chip, gpio_line, the container's
    device rules), not by retrying."""


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else None


class LedSync(Node):
    """gpio_factory(chip_path, line, active_low, consumer) -> an object with
    GpioOutput's open/set/close (tests); default gpio.make_gpio, which gives
    a FakeGpioOutput for gpio_chip "fake"."""

    def __init__(self, gpio_factory=None, **kwargs):
        super().__init__("led_sync", **kwargs)
        refuse_sim_time(self, "led_sync")
        self.chip = declare_string(
            self, "gpio_chip", "",
            "GPIO chip: /dev/gpiochipN, \"\" = the 40-pin header's chip found by label "
            "(%s), \"fake\" = no hardware" % ", ".join(HEADER_CHIP_LABELS)).strip()
        self.line = declare_number(self, "gpio_line", 17, int,
                                   "line offset on the chip; on a Pi = the BCM GPIO number "
                                   "(17 = header pin 11)")
        self.active_low = declare_bool(self, "active_low", False,
                                       "true when the LED lights with the pin low (wired to 3.3 V)")
        self.period_s = declare_number(self, "period_s", 0.5, float,
                                       "shortest time between edges (s)")
        self.jitter_s = declare_number(self, "jitter_s", 0.05, float,
                                       "random extra time per edge, uniform 0..jitter_s (s)")
        self.max_span_us = declare_number(self, "max_span_us", 50, int,
                                          "edges whose clock bracket is wider are imprecise "
                                          "(status 1) (us)")
        self.topic = declare_string(self, "topic", "/led_sync/edges")
        self.frame_id = declare_string(self, "frame_id", "led_sync")
        qos_depth = declare_number(self, "qos_depth", 100, int)
        reliable = declare_bool(self, "reliable", True)
        seed = declare_number(self, "seed", 0, int, "random seed of the jitter; 0 = random")
        for name, value, ok, need in (
                ("gpio_line", self.line, self.line >= 0, ">= 0"),
                ("period_s", self.period_s, math.isfinite(self.period_s) and self.period_s > 0,
                 "> 0"),
                ("jitter_s", self.jitter_s, math.isfinite(self.jitter_s) and self.jitter_s >= 0,
                 ">= 0"),
                ("max_span_us", self.max_span_us, self.max_span_us >= 0, ">= 0"),
                ("qos_depth", qos_depth, qos_depth >= 1, ">= 1"),
                ("seed", seed, seed >= 0, ">= 0 (0 = random)")):
            if not ok:
                raise ValueError("parameter %s: %r must be %s" % (name, value, need))
        self.seed = seed
        # Seed 0: from the OS, so two runs never repeat the same pattern.
        self.rng = random.Random(seed if seed else None)

        self.lock = threading.Lock()          # the counters below
        self.edges = 0
        self.rising = 0
        self.imprecise = 0
        self.span_last_us = None
        self.span_max_us = None
        self.spans = collections.deque(maxlen=SPAN_WINDOW)
        self.last_level = None
        self.last_edge_mono_ns = None
        self.publish_errors = 0
        self.error = None                     # why the edges stopped, if they did
        self._started_mono_ns = time.monotonic_ns()
        self._system_clock = system_clock()

        # The line first: nothing is advertised by a node that cannot blink.
        self.gpio = (gpio_factory or make_gpio)(self.chip, self.line, self.active_low,
                                                DEFAULT_CONSUMER)
        try:
            self.info = self.gpio.open(initial=False)
        except OSError as error:
            self.destroy_node()
            raise GpioUnavailable("cannot drive GPIO line %d of %s: %s" % (
                self.line, self.chip or "the header chip", error)) from error
        self._stop = threading.Event()      # ends the edge thread
        try:
            self.fake = self.info.get("path") == FAKE_CHIP
            # The line, between the edge thread and close().
            self._gpio_lock = threading.Lock()
            self._close_lock = threading.Lock()
            self._closed = False
            self._thread = None
            self.qos = qos(qos_depth, reliable)
            self.pub = self.create_publisher(SensorSample, self.topic, self.qos)
            self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)

            # Process-wide; put back by close() unless someone changed it since.
            self._previous_switch_s = sys.getswitchinterval()
            sys.setswitchinterval(SWITCH_INTERVAL_S)

            self.get_logger().info(
                "LED on %s [%s] line %d (%s)%s: an edge every %.3f..%.3f s -> %s (%s, depth %d); "
                "edges with a bracket over %d us go out imprecise; jitter seed %s" % (
                    self.info.get("path"), self.info.get("label"), self.line,
                    self.info.get("line_name") or "unnamed",
                    ", active low" if self.active_low else "",
                    self.period_s, self.period_s + self.jitter_s, self.topic,
                    "reliable" if reliable else "best effort", qos_depth, self.max_span_us,
                    seed if seed else "random"))
            if self.fake:
                self.get_logger().warn("gpio_chip is \"fake\": edges are published, no LED blinks")
            if self.jitter_s < FRAME_30FPS_S:
                self.get_logger().warn(
                    "jitter_s %.3f s is narrower than a 30 fps frame (%.1f ms): the edges may keep "
                    "landing on the same rows" % (self.jitter_s, FRAME_30FPS_S * 1e3))

            self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S, self.publish_diagnostics)
            self._thread = threading.Thread(target=self._run_edges, daemon=True,
                                            name="led_sync_edges")
            self._thread.start()
        except BaseException:
            # Whatever failed after the line was requested (a topic name rclpy
            # refuses, say), the line must not stay requested, or lit.
            self._stop.set()
            try:
                self.gpio.close()
            except OSError:
                pass
            previous = getattr(self, "_previous_switch_s", None)
            if previous is not None and sys.getswitchinterval() == SWITCH_INTERVAL_S:
                sys.setswitchinterval(previous)
            self.destroy_node()
            raise

    # -- the edge thread --------------------------------------------------------------------

    def _interval_ns(self):
        return int(round((self.period_s + self.rng.uniform(0.0, self.jitter_s)) * 1e9))

    def _wait_until(self, target_ns):
        """Sleep until SPIN_NS before the monotonic instant target_ns, then
        busy-wait to it. False when stopped meanwhile."""
        while True:
            remaining = target_ns - time.monotonic_ns()
            if remaining <= SPIN_NS:
                break
            if self._stop.wait((remaining - SPIN_NS) / 1e9):
                return False
        while time.monotonic_ns() < target_ns:
            pass
        return not self._stop.is_set()

    def _run_edges(self):
        level = False   # requested off
        target_ns = time.monotonic_ns() + self._interval_ns()
        while self._wait_until(target_ns):
            level = not level
            try:
                with self._gpio_lock:
                    if self._stop.is_set():
                        return
                    before_us, after_us = self.gpio.set(level)
            except OSError as error:
                with self.lock:
                    self.error = "%s: %s" % (type(error).__name__, error)
                self.get_logger().error("GPIO write failed, no more edges: %s" % self.error)
                self.publish_diagnostics()
                return
            self._edge(level, before_us, after_us)
            # From now, not from the target: two edges are never closer than
            # period_s, however late this one was.
            target_ns = time.monotonic_ns() + self._interval_ns()

    def _edge(self, on, before_us, after_us):
        """Count and publish one edge (after it, never between the clock reads)."""
        span_us = after_us - before_us
        imprecise = span_us > self.max_span_us
        stamp_us = (before_us + after_us) // 2
        with self.lock:
            self.edges += 1
            seq = self.edges
            if on:
                self.rising += 1
            if imprecise:
                self.imprecise += 1
            self.span_last_us = span_us
            self.spans.append(span_us)
            if self.span_max_us is None or span_us > self.span_max_us:
                self.span_max_us = span_us
            self.last_level = on
            self.last_edge_mono_ns = time.monotonic_ns()
        msg = SensorSample()
        set_stamp(msg.header.stamp, stamp_us)
        msg.header.frame_id = self.frame_id
        msg.source = SOURCE
        msg.node = 0
        msg.addr = 0
        msg.report = 0
        msg.label = LABEL
        msg.unit = ""
        msg.values = [1.0 if on else 0.0]
        msg.raw = [1 if on else 0]
        msg.raw_scale = 1.0
        msg.raw_unit = ""
        msg.seq = seq & 0xFFFFFFFF
        msg.lost = 0
        msg.status = STATUS_IMPRECISE if imprecise else STATUS_PRECISE
        msg.clock = CLOCK_HOST
        set_stamp(msg.received, after_us)
        try:
            self.pub.publish(msg)
        except Exception as error:
            # A publish racing shutdown is not worth a word; anything else is
            # counted and logged once, and the LED keeps blinking.
            if self._closed or not self.context.ok():
                return
            with self.lock:
                self.publish_errors += 1
                first = self.publish_errors == 1
            if first:
                self.get_logger().error("publishing edge %d failed: %s: %s" % (
                    seq, type(error).__name__, error))

    # -- diagnostics ---------------------------------------------------------------------------

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def publish_diagnostics(self):
        if self._closed:
            return None
        array = DiagnosticArray()
        set_stamp(array.header.stamp, self.now_us())
        with self.lock:
            array.status = [self.led_status(time.monotonic_ns())]
        try:
            self.diag_pub.publish(array)
        except Exception:  # shutting down under us
            pass
        return array

    def led_status(self, now_mono_ns):
        """The "led_sync: led" DiagnosticStatus (call under self.lock)."""
        # Longest a healthy thread goes without an edge, with a second to spare.
        quiet_s = self.period_s + self.jitter_s + 1.0
        last = self.last_edge_mono_ns
        age_s = (now_mono_ns - (last if last is not None else self._started_mono_ns)) / 1e9
        span_p50 = median(self.spans)
        values = [
            ("chip", self.info.get("path")),
            ("label", self.info.get("label")),
            ("line", self.line),
            ("line_name", self.info.get("line_name") or "-"),
            ("active_low", self.active_low),
            ("topic", self.topic),
            ("stream", STREAM_ID),
            ("edges", self.edges),
            ("rising", self.rising),
            ("imprecise", self.imprecise),
            ("span_last_us", self.span_last_us),
            ("span_p50_us", span_p50),
            ("span_max_us", self.span_max_us),
            ("max_span_us", self.max_span_us),
            ("period_s", self.period_s),
            ("jitter_s", self.jitter_s),
            ("seed", self.seed if self.seed else "random"),
            ("led", None if self.last_level is None else ("on" if self.last_level else "off")),
            ("last_edge_age_s", round(age_s, 3) if last is not None else None),
            ("publish_errors", self.publish_errors),
            ("switch_interval_s", sys.getswitchinterval()),
            ("error", self.error),
        ]
        if self.error:
            level, message = ERROR, "edges stopped: " + self.error
        elif age_s > quiet_s:
            level = WARN
            message = "no edge for %.1f s (expected one every %.2f..%.2f s)" % (
                age_s, self.period_s, self.period_s + self.jitter_s)
        elif span_p50 is not None and span_p50 > self.max_span_us:
            level = WARN
            message = ("most edges imprecise: median bracket %d us > max_span_us %d "
                       "(the calibration ignores them)" % (span_p50, self.max_span_us))
        elif self.fake:
            level, message = WARN, "fake GPIO: %d edges published, no LED blinking" % self.edges
        elif self.edges == 0:
            level, message = OK, "waiting for the first edge"
        else:
            level = OK
            message = "%d edges, bracket median %s us, max %s us, %d imprecise" % (
                self.edges, span_p50, self.span_max_us, self.imprecise)
        return status("led_sync: led", level, message,
                      "%s:%d" % (self.info.get("path"), self.line), values)

    # -- shutdown ----------------------------------------------------------------------------

    def close(self):
        """Stop the edges, turn the LED off and release the line. Safe to call
        twice, and from any thread (run() calls it from its finally)."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(JOIN_TIMEOUT_S)
        locked = self._gpio_lock.acquire(timeout=JOIN_TIMEOUT_S)
        try:
            self.gpio.close()
        except OSError as error:
            self.get_logger().warn("could not turn the LED off: %s" % error)
        finally:
            if locked:
                self._gpio_lock.release()
        if sys.getswitchinterval() == SWITCH_INTERVAL_S:
            sys.setswitchinterval(self._previous_switch_s)


def main(args=None):
    return run(LedSync, "led_sync", args)


if __name__ == "__main__":
    sys.exit(main())

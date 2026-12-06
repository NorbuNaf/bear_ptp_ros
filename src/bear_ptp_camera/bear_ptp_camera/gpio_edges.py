"""Node gpio_edges: a GPIO input's touches, stamped by the kernel, as SensorSamples.

The touch check's input on the camera's own host. A capacitive touch sensor
(a TTP223 module: push-pull output, high while touched) lights the LED the
camera films, and the same output goes to a GPIO line of the Pi that owns
the camera (GPIO27, header pin 13, by default). This node requests that
line as an input with both edges and EVENT_CLOCK_REALTIME (gpio.
GpioEdgeInput): the kernel stamps each edge on CLOCK_REALTIME in the GPIO
interrupt and queues it on the line fd. The stamp is the kernel's, not the
read's: the reader may run late (the latency_* values in the diagnostics
show by how much) without moving it. The camera stamps its frames on the
same clock (FrameTiming.clock CLOCK_HOST), so camera_led_calib measures the
frames against these edges as it does against led_sync's: the camera's
delay_us and readout_us, with human-paced edges (camera_touch_calib.launch.py,
edges_topic /touch/edges, edge_stream touch:0:27).

Deglitching (hold_us, default 20000). On the bench (2026-12-05) the line
is high while touched but dips low for a few us every ~2.4 ms, and the
kernel names almost every dip a RISING event (it reads the level after the
dip is over): ~410 events a second while held, two ~6 us apart now and
then. deglitch.EdgeDeglitcher makes one ON per touch, stamped with the
touch's first kernel event, and one OFF, stamped with the burst's last
falling event (the release), sent once no event has come for hold_us and a
GET_VALUES read says the line is inactive (an OFF with no such falling
event goes out imprecise, status 1). The events in between are glitches:
counted, not published. hold_us 0 publishes every kernel event as it
comes, as before.

Published (topic, default /touch/edges): one SensorSample per edge, source
`source` ("touch"), node 0, addr 0, report `report` (default the line
number: stream id "touch:0:27"), label `label` ("Touch"), unit "",
header.stamp = the kernel's stamp to the nanosecond, values [level after
the edge (1.0 active: touched, LED lit; 0.0 released), edge number], raw
[level (1/0), edge number as int16 (its low 16 bits, two's complement: read
back as uint16 it is the number mod 65536, the 16-bit edge counter
camera_led_calib and camera_review read from values[1], as for Bear_PTP's
touch input)], raw_scale 1.0, seq = the edge number, lost = kernel events
dropped so far (gaps in line_seqno: its event buffer was full), status 0
(precise) or 1 (imprecise: an OFF without a closing falling event, an ON
after lost events, and every edge when debounce_us > 0, whose stamp the
kernel takes when the debounce period ends: camera_led_calib ignores
them), clock CLOCK_HOST (5), received = the realtime clock when the edge
was decided (read, or for an OFF the hold's end). The edge number counts
the published edges from 1; with hold_us 0 it is the kernel's line_seqno.

Publishing never holds up the reader: the reader thread only reads,
filters and queues (bounded, PUBLISH_QUEUE_MAX); a publisher thread
publishes. A subscriber that stalls the reliable publisher (a bad Wi-Fi
link) then fills the queue, not the kernel's buffer; a full queue drops
the newest edge (publish_dropped, logged once).

Edges are human-paced, so silence is normal: the diagnostics never WARN for
it. /diagnostics at 1 Hz: "gpio_edges: <line>".
"""


import collections
import queue
import sys
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node

from bear_ptp_msgs.msg import SensorSample

from .common import (DIAGNOSTICS_PERIOD_S, ERROR, OK, WARN, declare_bool, declare_number,
                     declare_string, qos, refuse_sim_time, run, set_stamp, status, stream_id,
                     system_clock)
from .deglitch import STATUS_PRECISE, EdgeDeglitcher
from .gpio import (BIAS_FLAGS, EDGE_CONSUMER, EVENT_BUFFER_MAX, FAKE_CHIP, HEADER_CHIP_LABELS,
                   make_edge_input)
from .led_sync import GpioUnavailable, median
from .timing import CLOCK_HOST

NAME = "gpio_edges"
STATUS_DEBOUNCED = 1        # stamped when the kernel's debounce period ended
# Deglitch hold (us): an OFF goes out once no event came for this long and
# the line reads inactive. Touches on the bench lasted 18 ms to 4.6 s, 0.3 s
# or more apart; the line's dips while held come every ~2.4 ms.
HOLD_US_DEFAULT = 20_000
HOLD_US_MAX = 1_000_000
# The kernel's own maximum (GPIO_V2_LINES_MAX * 16): the most a stalled
# reader can fall behind before the kernel drops the oldest events.
EVENT_BUFFER_DEFAULT = EVENT_BUFFER_MAX
# Edges queued for the publisher thread before the newest is dropped.
PUBLISH_QUEUE_MAX = 10_000
# How long the reader waits on the line fd per call (s): how soon it sees
# close()'s stop, and the longest an OFF waits past its hold.
READ_TIMEOUT_S = 0.1
READ_TIMEOUT_NS = int(READ_TIMEOUT_S * 1e9)
# The shortest wait on the line fd while an OFF is due (s): no busy loop.
MIN_READ_TIMEOUT_S = 0.001
# How long close() waits for each thread (s).
JOIN_TIMEOUT_S = 2.0
# Edges the median latencies are taken over.
LATENCY_WINDOW = 200
# A kernel stamp further than this from the realtime clock at the read is
# not on CLOCK_REALTIME (a kernel that ignored the flag): said once (ns).
STAMP_SANITY_NS = 5_000_000_000
# Queued by the reader when it stops on an error: the publisher thread
# publishes the diagnostics at once (the reader never publishes).
_DIAGNOSTICS = object()


def int16(value):
    """The low 16 bits of value as a signed int16 (SensorSample.raw)."""
    return ((int(value) + 0x8000) & 0xFFFF) - 0x8000


def stamp_from_ns(time_msg, ns):
    """Integer ns into a builtin_interfaces/Time, exactly."""
    time_msg.sec, time_msg.nanosec = divmod(int(ns), 1_000_000_000)
    return time_msg


def _active(level):
    return None if level is None else ("active" if level else "inactive")


class GpioEdges(Node):
    """input_factory(chip_path, line, active_low, consumer) -> an object with
    GpioEdgeInput's open/read_events/value/close (tests); default
    gpio.make_edge_input, which gives a FakeGpioEdgeInput for gpio_chip
    "fake". clock_ns: the realtime clock, read when edges are read (and
    when an OFF is decided). publish_queue_max: the publisher queue's
    bound (tests)."""

    def __init__(self, input_factory=None, clock_ns=time.time_ns,
                 publish_queue_max=PUBLISH_QUEUE_MAX, **kwargs):
        super().__init__(NAME, **kwargs)
        refuse_sim_time(self, NAME)
        self.chip = declare_string(
            self, "gpio_chip", "",
            "GPIO chip: /dev/gpiochipN, \"\" = the 40-pin header's chip found by label "
            "(%s), \"fake\" = no hardware" % ", ".join(HEADER_CHIP_LABELS)).strip()
        self.line = declare_number(self, "gpio_line", 27, int,
                                   "line offset on the chip; on a Pi = the BCM GPIO number "
                                   "(27 = header pin 13)")
        self.active_low = declare_bool(self, "active_low", False,
                                       "true when the input is active (touched) low")
        self.bias = declare_string(self, "bias", "pull_down",
                                   "the pin's pull: %s" % ", ".join(BIAS_FLAGS)).strip()
        self.debounce_us = declare_number(self, "debounce_us", 0, int,
                                          "kernel debounce (us); 0 = none. > 0 stamps edges "
                                          "late, as imprecise (status 1)")
        self.hold_us = declare_number(self, "hold_us", HOLD_US_DEFAULT, int,
                                      "deglitch: one ON per touch (its first kernel event) "
                                      "and one OFF (its last falling event) once no event "
                                      "came for hold_us and the line reads inactive; "
                                      "0 = publish every kernel event")
        self.event_buffer = declare_number(self, "event_buffer", EVENT_BUFFER_DEFAULT, int,
                                           "events the kernel holds before dropping the "
                                           "oldest (0 = its default, 16; at most %d)"
                                           % EVENT_BUFFER_MAX)
        self.topic = declare_string(self, "topic", "/touch/edges")
        self.frame_id = declare_string(self, "frame_id", "touch")
        self.source = declare_string(self, "source", "touch",
                                     "SensorSample.source: the stream id's first part").strip()
        report = declare_number(self, "report", -1, int,
                                "SensorSample.report, 0..255; -1 = gpio_line")
        self.label = declare_string(self, "label", "Touch")
        qos_depth = declare_number(self, "qos_depth", 100, int)
        reliable = declare_bool(self, "reliable", True)
        self.report = self.line if report == -1 else report
        for name, value, ok, need in (
                ("gpio_line", self.line, self.line >= 0, ">= 0"),
                ("bias", self.bias, self.bias in BIAS_FLAGS, "one of " + ", ".join(BIAS_FLAGS)),
                ("debounce_us", self.debounce_us, 0 <= self.debounce_us <= 0xFFFFFFFF,
                 "0..4294967295"),
                ("hold_us", self.hold_us, 0 <= self.hold_us <= HOLD_US_MAX,
                 "0..%d" % HOLD_US_MAX),
                ("event_buffer", self.event_buffer, 0 <= self.event_buffer <= EVENT_BUFFER_MAX,
                 "0..%d" % EVENT_BUFFER_MAX),
                ("source", self.source, bool(self.source) and ":" not in self.source,
                 "non-empty, without ':'"),
                ("report", report if report != -1 else self.report, 0 <= self.report <= 255,
                 "0..255 (SensorSample.report is a uint8; -1 = gpio_line)"),
                ("qos_depth", qos_depth, qos_depth >= 1, ">= 1"),
                ("publish_queue_max", publish_queue_max, publish_queue_max >= 1, ">= 1")):
            if not ok:
                raise ValueError("parameter %s: %r must be %s" % (name, value, need))
        self.stream = stream_id(self.source, 0, self.report)
        self.edge_status = STATUS_DEBOUNCED if self.debounce_us else STATUS_PRECISE
        self._clock_ns = clock_ns

        self.lock = threading.Lock()          # the counters and the deglitcher below
        # Kernel events, as read.
        self.raw_events = 0
        self.rising = 0
        self.falling = 0
        self.unpaired = 0
        self.lost = 0
        self.last_level = None
        self.last_line_seqno = None
        self.last_edge_mono_ns = None
        self.latency_last_us = None           # kernel stamp -> read
        self.latency_max_us = None
        self.latencies = collections.deque(maxlen=LATENCY_WINDOW)
        # Edges out of the deglitcher (all kernel events with hold_us 0),
        # numbered from 1, and their publishing.
        self.edges = 0
        self.published = 0
        self.publish_dropped = 0
        self.publish_errors = 0
        self.publish_queue_high = 0
        self.publish_latency_last_us = None   # queued -> published
        self.publish_latency_max_us = None
        self.publish_latencies = collections.deque(maxlen=LATENCY_WINDOW)
        self.error = None                     # why the reader stopped, if it did
        self.deglitcher = None
        self._stamp_warned = False
        self._system_clock = system_clock()
        self._queue = queue.Queue(maxsize=publish_queue_max)
        self.publish_queue_max = publish_queue_max

        # The line first: nothing is advertised by a node without its input.
        self.gpio = (input_factory or make_edge_input)(self.chip, self.line, self.active_low,
                                                       EDGE_CONSUMER)
        try:
            self.info = self.gpio.open(bias=self.bias, debounce_us=self.debounce_us,
                                       event_buffer=self.event_buffer)
        except OSError as error:
            self.destroy_node()
            raise GpioUnavailable("cannot read GPIO line %d of %s: %s" % (
                self.line, self.chip or "the header chip", error)) from error
        self._stop = threading.Event()        # ends both threads
        try:
            self.fake = self.info.get("path") == FAKE_CHIP
            self._gpio_lock = threading.Lock()   # value() against close()
            self._close_lock = threading.Lock()
            self._closed = False
            self._thread = None
            self._publisher = None
            self.qos = qos(qos_depth, reliable)
            self.pub = self.create_publisher(SensorSample, self.topic, self.qos)
            self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
            try:
                now = self.gpio.value()
            except OSError:
                now = None
            # The debounced state starts at the line's level at open.
            self.deglitcher = EdgeDeglitcher(self.hold_us, active=bool(now))
            self._last_read_mono = time.monotonic_ns()   # the last read that gave events
            self._next_value_mono = 0                    # GET_VALUES not before (while held)
            self.get_logger().info(
                "edges of %s [%s] line %d (%s)%s, bias %s, %s, %s -> %s as stream %s (%s, depth "
                "%d), stamped by the kernel on CLOCK_REALTIME; the line reads %s" % (
                    self.info.get("path"), self.info.get("label"), self.line,
                    self.info.get("line_name") or "unnamed",
                    ", active low" if self.active_low else "", self.bias,
                    "debounce %d us" % self.debounce_us if self.debounce_us else "no debounce",
                    "deglitch hold %d us" % self.hold_us if self.hold_us
                    else "every kernel event (hold_us 0)",
                    self.topic, self.stream, "reliable" if reliable else "best effort",
                    qos_depth, _active(now) or "-"))
            if self.debounce_us:
                self.get_logger().warn(
                    "debounce_us %d: the kernel stamps a debounced edge when the debounce "
                    "period ends, on a workqueue, not at the edge; every edge goes out "
                    "imprecise (status 1) and camera_led_calib ignores it. Use 0 for timing."
                    % self.debounce_us)
            if self.fake:
                self.get_logger().warn("gpio_chip is \"fake\": no hardware, no edges")

            self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S, self.publish_diagnostics)
            self._publisher = threading.Thread(target=self._publish_edges, daemon=True,
                                               name="gpio_edges_publisher")
            self._publisher.start()
            self._thread = threading.Thread(target=self._read_edges, daemon=True,
                                            name="gpio_edges_reader")
            self._thread.start()
        except BaseException:
            # Whatever failed after the line was requested, it must not stay
            # requested (a later start would find it busy).
            self._stop.set()
            try:
                self.gpio.close()
            except OSError:
                pass
            self.destroy_node()
            raise

    # -- the reader: reads, filters, queues; never publishes ------------------------------------

    def _read_edges(self):
        while not self._stop.is_set():
            try:
                edges = self.gpio.read_events(self._read_timeout())
            except OSError as error:
                if self._stop.is_set():
                    return
                with self.lock:
                    self.error = "%s: %s" % (type(error).__name__, error)
                self.get_logger().error("reading the GPIO line failed, no more edges: %s"
                                        % self.error)
                try:
                    self._queue.put_nowait(_DIAGNOSTICS)
                except queue.Full:
                    pass
                return
            mono = time.monotonic_ns()
            if edges:
                read_ns = self._clock_ns()
                self._last_read_mono = mono
                self._next_value_mono = 0
                for edge in edges:
                    self._edge(edge, read_ns)
            self._poll_release(mono)

    def _read_timeout(self):
        """How long to wait on the line fd: READ_TIMEOUT_S, or less while a
        touch is ON, so its OFF goes out right after hold_us of silence."""
        with self.lock:
            d = self.deglitcher
            if d.raw or not d.active:
                return READ_TIMEOUT_S
            due = max(self._last_read_mono + d.hold_ns, self._next_value_mono)
        wait = (due - time.monotonic_ns()) / 1e9
        return min(READ_TIMEOUT_S, max(MIN_READ_TIMEOUT_S, wait))

    def _poll_release(self, mono):
        """While ON: once no event was read for hold_us, read the line; an
        inactive line ends the touch (the deglitcher's OFF)."""
        with self.lock:
            d = self.deglitcher
            if d.raw or not d.active:
                return
            silence = mono - self._last_read_mono
            if silence < d.hold_ns or mono < self._next_value_mono:
                return
        line_active = self._line_value()
        # A held line (or an unreadable one) is read again READ_TIMEOUT_S on.
        self._next_value_mono = mono + READ_TIMEOUT_NS
        with self.lock:
            # The events' clock: the last event's stamp + the silence since it
            # was read (at least that long, whatever the realtime clock does).
            now_ns = d.last_ts + silence if d.last_ts is not None else 0
            out = d.poll(now_ns, line_active)
        if out:
            decided_ns = self._clock_ns()
            for filtered in out:
                self._queue_edge(filtered, decided_ns)

    def _edge(self, edge, read_ns):
        """Count one kernel event (a gpio.Edge), filter it, queue what comes out."""
        latency_ns = read_ns - edge.timestamp_ns
        latency_us = latency_ns // 1000
        with self.lock:
            self.raw_events += 1
            if edge.rising:
                self.rising += 1
            else:
                self.falling += 1
            if self.last_level is not None and edge.rising == self.last_level:
                self.unpaired += 1
            previous = self.last_line_seqno
            if previous is not None and edge.line_seqno > previous + 1:
                self.lost += edge.line_seqno - previous - 1
            self.last_line_seqno = edge.line_seqno
            self.last_level = edge.rising
            self.last_edge_mono_ns = time.monotonic_ns()
            self.latency_last_us = latency_us
            self.latencies.append(latency_us)
            if self.latency_max_us is None or latency_us > self.latency_max_us:
                self.latency_max_us = latency_us
            warn_stamp = abs(latency_ns) > STAMP_SANITY_NS and not self._stamp_warned
            if warn_stamp:
                self._stamp_warned = True
            out = self.deglitcher.feed(edge.timestamp_ns, edge.rising, edge.line_seqno)
        if warn_stamp:
            self.get_logger().warn(
                "an edge's kernel stamp is %.1f s from the realtime clock: the kernel is not "
                "stamping on CLOCK_REALTIME (Linux 5.11+ needed), the edges are on another "
                "clock than the camera" % (latency_ns / 1e9))
        for filtered in out:
            self._queue_edge(filtered, read_ns)

    def _queue_edge(self, filtered, received_ns):
        """Number one edge (a deglitch.FilteredEdge), make its SensorSample
        and queue it for the publisher thread."""
        with self.lock:
            self.edges += 1
            raw = self.deglitcher.raw
            number = filtered.line_seqno if raw else self.edges
            lost = self.lost
        msg = SensorSample()
        stamp_from_ns(msg.header.stamp, filtered.timestamp_ns)
        msg.header.frame_id = self.frame_id
        msg.source = self.source
        msg.node = 0
        msg.addr = 0
        msg.report = self.report
        msg.label = self.label
        msg.unit = ""
        level = 1 if filtered.rising else 0
        msg.values = [float(level), float(number)]
        msg.raw = [level, int16(number)]
        msg.raw_scale = 1.0
        msg.raw_unit = ""
        msg.seq = number & 0xFFFFFFFF
        msg.lost = lost & 0xFFFFFFFF
        msg.status = max(filtered.status, self.edge_status)
        msg.clock = CLOCK_HOST
        stamp_from_ns(msg.received, received_ns)
        try:
            self._queue.put_nowait((msg, time.monotonic_ns()))
        except queue.Full:
            with self.lock:
                self.publish_dropped += 1
                first = self.publish_dropped == 1
            if first:
                self.get_logger().error(
                    "the publish queue is full (%d edges): the publisher is stalled (a reliable "
                    "subscriber on a slow link?); edge %d dropped, and every edge until it "
                    "drains (publish_dropped in /diagnostics)" % (self.publish_queue_max, number))
            return
        size = self._queue.qsize()
        with self.lock:
            if size > self.publish_queue_high:
                self.publish_queue_high = size

    # -- the publisher thread ------------------------------------------------------------------

    def _publish_edges(self):
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=READ_TIMEOUT_S)
            except queue.Empty:
                continue
            if item is _DIAGNOSTICS:
                self.publish_diagnostics()
                continue
            msg, queued_mono = item
            try:
                self.pub.publish(msg)
            except Exception as error:
                if self._closed or not self.context.ok():
                    return
                with self.lock:
                    self.publish_errors += 1
                    first = self.publish_errors == 1
                if first:
                    self.get_logger().error("publishing edge %d failed: %s: %s" % (
                        msg.seq, type(error).__name__, error))
                continue
            latency_us = (time.monotonic_ns() - queued_mono) // 1000
            with self.lock:
                self.published += 1
                self.publish_latency_last_us = latency_us
                self.publish_latencies.append(latency_us)
                if self.publish_latency_max_us is None or latency_us > self.publish_latency_max_us:
                    self.publish_latency_max_us = latency_us

    # -- diagnostics ---------------------------------------------------------------------------

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def _line_value(self):
        """The line's logical level now (True active), or None (closed, unreadable)."""
        with self._gpio_lock:
            if self._closed:
                return None
            try:
                return bool(self.gpio.value())
            except OSError:
                return None

    def current_value(self):
        """The line's level now, "active"/"inactive", or None (closed, unreadable)."""
        return _active(self._line_value())

    def publish_diagnostics(self):
        if self._closed:
            return None
        value = self.current_value()
        array = DiagnosticArray()
        set_stamp(array.header.stamp, self.now_us())
        with self.lock:
            array.status = [self.edges_status(time.monotonic_ns(), value)]
        try:
            self.diag_pub.publish(array)
        except Exception:  # shutting down under us
            pass
        return array

    def edges_status(self, now_mono_ns, value=None):
        """The "gpio_edges: <line>" DiagnosticStatus (call under self.lock)."""
        d = self.deglitcher
        last = self.last_edge_mono_ns
        age_s = (now_mono_ns - last) / 1e9 if last is not None else None
        latency_p50 = median(self.latencies)
        publish_p50 = median(self.publish_latencies)
        values = [
            ("chip", self.info.get("path")),
            ("label", self.info.get("label")),
            ("line", self.line),
            ("line_name", self.info.get("line_name") or "-"),
            ("active_low", self.active_low),
            ("bias", self.bias),
            ("debounce_us", self.debounce_us),
            ("hold_us", self.hold_us),
            ("event_buffer", self.event_buffer),
            ("topic", self.topic),
            ("stream", self.stream),
            # Edges out (published or queued), after the deglitcher.
            ("edges", self.edges),
            ("filtered_on", d.on),
            ("filtered_off", d.off),
            ("imprecise_on", d.imprecise_on),
            ("imprecise_off", d.imprecise_off),
            ("state", "-" if d.raw else _active(d.active)),
            # Kernel events, as read.
            ("raw_events", self.raw_events),
            ("rising", self.rising),
            ("falling", self.falling),
            ("glitches_suppressed", d.glitches),
            ("unpaired", self.unpaired),
            ("lost", self.lost),
            ("last_level", _active(self.last_level)),
            ("value", value),
            ("last_edge_age_s", round(age_s, 3) if age_s is not None else None),
            # Kernel stamp -> read by the reader thread.
            ("latency_last_us", self.latency_last_us),
            ("latency_p50_us", latency_p50),
            ("latency_max_us", self.latency_max_us),
            # Queued -> published by the publisher thread.
            ("published", self.published),
            ("publish_queue", self._queue.qsize()),
            ("publish_queue_high", self.publish_queue_high),
            ("publish_queue_max", self.publish_queue_max),
            ("publish_dropped", self.publish_dropped),
            ("publish_latency_last_us", self.publish_latency_last_us),
            ("publish_latency_p50_us", publish_p50),
            ("publish_latency_max_us", self.publish_latency_max_us),
            ("publish_errors", self.publish_errors),
            ("error", self.error),
        ]
        if self.error:
            level, message = ERROR, "edges stopped: " + self.error
        elif self.fake:
            level, message = WARN, "fake GPIO: no hardware, %d edges" % self.edges
        elif self.raw_events == 0:
            level = OK
            message = "waiting for the first edge (the line reads %s)" % (value or "-")
        else:
            level = OK
            if d.raw:
                message = ("%d edges (%d rising, %d falling), last %.1f s ago; read %s us after "
                           "the kernel's stamp (median)" % (
                               self.edges, self.rising, self.falling, age_s, latency_p50))
            else:
                message = ("%d edges (%d on, %d off) from %d kernel events (%d glitches "
                           "suppressed, hold %d us), last event %.1f s ago; read %s us after "
                           "the kernel's stamp (median)" % (
                               self.edges, d.on, d.off, self.raw_events, d.glitches,
                               self.hold_us, age_s, latency_p50))
            extra = []
            if d.raw and self.unpaired:
                extra.append("%d unpaired (a glitch or bounce)" % self.unpaired)
            if not d.raw and (d.imprecise_on or d.imprecise_off):
                extra.append("%d ON, %d OFF imprecise" % (d.imprecise_on, d.imprecise_off))
            if self.lost:
                extra.append("%d lost (the kernel's buffer was full)" % self.lost)
            if self.publish_dropped:
                extra.append("%d dropped (the publish queue was full)" % self.publish_dropped)
            if extra:
                message += "; " + ", ".join(extra)
        return status("%s: %d" % (NAME, self.line), level, message,
                      "%s:%d" % (self.info.get("path"), self.line), values)

    # -- shutdown ----------------------------------------------------------------------------

    def close(self):
        """Stop both threads and release the line. Safe to call twice, and
        from any thread (run() calls it from its finally). Edges still
        queued are not published."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        for thread in (self._thread, self._publisher):
            if thread is not None and thread is not threading.current_thread():
                thread.join(JOIN_TIMEOUT_S)
        locked = self._gpio_lock.acquire(timeout=JOIN_TIMEOUT_S)
        try:
            self.gpio.close()
        except OSError as error:
            self.get_logger().warn("releasing the GPIO line: %s" % error)
        finally:
            if locked:
                self._gpio_lock.release()


def main(args=None):
    return run(GpioEdges, NAME, args)


if __name__ == "__main__":
    sys.exit(main())

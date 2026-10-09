"""What both bridge nodes share under ROS: QoS, diagnostics, messages, main().

Three threads per node:

- the link's reader thread reads the port, stamps each line at the read
  that brought its first byte, parses it and hands the event to
  on_event(), which only puts it on a queue and returns. The reader is
  back in read() within microseconds, so a PONG that arrives while a
  sample is being published is still stamped when it arrived (a reader
  that published itself would stamp it up to a few ms late and bias that
  ping's round trip);
- the publisher thread takes events off that queue in order and publishes
  each one at once (rclpy publishers may be used from any thread). The
  hand-off adds tens of microseconds, measured in the tests and reported
  in /diagnostics as queue_delay_max_us;
- the executor runs only the 1 Hz diagnostics timer.

Counters are touched by more than one thread, so each node guards them
with one lock.
"""

import queue
import signal
import threading
import time

import rclpy
import rclpy.logging
from bear_ptp_host.link import ErrorEvent
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.exceptions import ParameterException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from .convert import text, us_to_time_fields
from .runner import DEFAULT_RETRY_S, LinkRunner, PortBusy

# Put on the event queue to end the publisher thread.
_STOP = object()

OK = DiagnosticStatus.OK
WARN = DiagnosticStatus.WARN
ERROR = DiagnosticStatus.ERROR
DIAGNOSTICS_PERIOD_S = 1.0


class SimTimeRefused(RuntimeError):
    pass


def refuse_sim_time(node, what):
    """Every stamp these nodes publish is on the system realtime clock, the
    one the boards were seeded from or fitted to. Under use_sim_time the
    rest of the graph would read a bag's clock and every sample would look
    years off, so the node will not start."""
    if node.get_parameter("use_sim_time").value:
        raise SimTimeRefused(
            "use_sim_time is true: %s stamps samples on the system realtime clock "
            "and cannot run on simulated time" % what)


def coerce_number(name, value, kind):
    """A numeric parameter's value as `kind` (float or int).

    ROS types a parameter by how its value was written: `-p reseed_s:=60`
    or `reseed_s: 60` in a yaml is an INTEGER, and Humble refuses to set an
    INTEGER on a parameter declared DOUBLE, so a node declared with a float
    default would die at startup over a missing ".0". The parameters are
    declared dynamically typed instead and the value converted here: an
    int is a fine float, and an integral float (or numeric text) a fine
    int. Anything else raises ValueError naming the parameter, which main()
    turns into one clean error line."""
    if isinstance(value, bool) or value is None:
        raise ValueError("parameter %s: %r is not a number" % (name, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("parameter %s: %r is not a number" % (name, value)) from None
    if kind is float:
        return number
    if number != int(number):
        raise ValueError("parameter %s: %r is not a whole number" % (name, value))
    return int(number)


def declare_number(node, name, default, kind=float, description=""):
    """Declare a numeric parameter that accepts an integer or a float as
    written, and return its value as `kind` (see coerce_number)."""
    value = node.declare_parameter(name, default, ParameterDescriptor(
        dynamic_typing=True, description=description)).value
    return coerce_number(name, value, kind)


def sample_qos(depth, reliable):
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=int(depth),
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)


def system_clock():
    # The system clock explicitly, not the node's ROS clock: they agree
    # without sim time, and this one cannot be redirected.
    return Clock(clock_type=ClockType.SYSTEM_TIME)


def fill_sample(msg, fields):
    """Copy convert.*_sample_fields() into a bear_ptp_msgs/SensorSample."""
    msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(fields["stamp_us"])
    msg.header.frame_id = fields["frame_id"]
    msg.received.sec, msg.received.nanosec = us_to_time_fields(fields["received_us"])
    for name in ("source", "node", "addr", "report", "label", "unit", "values", "raw",
                 "raw_scale", "raw_unit", "seq", "lost", "status", "clock"):
        setattr(msg, name, fields[name])
    return msg


def status(name, level, message, hardware_id, values):
    """A DiagnosticStatus; `values` is a list of (key, value) pairs, each
    value written with convert.text (None -> '-')."""
    msg = DiagnosticStatus()
    msg.name = name
    msg.level = level
    msg.message = message
    msg.hardware_id = hardware_id or ""
    msg.values = [KeyValue(key=key, value=value if isinstance(value, str) else text(value))
                  for key, value in values]
    return msg


def worst(levels):
    """The most severe of some DiagnosticStatus levels (bytes in Humble)."""
    return max(levels, key=lambda level: level[0] if isinstance(level, bytes) else level,
               default=OK)


class BridgeNode(Node):
    """A node that owns one board's port through a bear_ptp_host link.

    The subclass builds its publishers, then calls start_link(). Every event
    the link emits is queued by on_event() on the link's thread and goes to
    handle_event(event) on the publisher thread, in order; an ErrorEvent is
    logged, marks the link down and publishes an ERROR diagnostic at once,
    and the runner reopens the port every retry_s (sooner when the port was
    only busy, see runner.PortBusy).
    diagnostics(now_mono_us) returns the subclass's DiagnosticStatus list
    for the 1 Hz /diagnostics array.

    link_factory (tests): a callable returning a link-like object with
    run(stop, on_event), used instead of opening a real port."""

    def __init__(self, name, link_factory=None, retry_s=DEFAULT_RETRY_S, **kwargs):
        super().__init__(name, **kwargs)
        refuse_sim_time(self, name)
        self.lock = threading.Lock()
        self._link_factory = link_factory
        self._retry_s = retry_s
        self.runner = None
        self.current_port = None      # the port the latest link was opened on
        self.link_error = None        # text of the failure the link is down for, None while up
        self.link_errors = 0
        self.callback_errors = 0      # exceptions from handle_event(): counted, never fatal
        self.other_lines = 0
        self._last_logged_error = None
        self._closing = False
        self._system_clock = system_clock()
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        # Events from the link's reader thread, published by _publisher.
        self._events = queue.SimpleQueue()
        self._publisher = None
        self.events_handled = 0
        self.queue_delay_max_us = 0   # longest wait on the queue since the last diagnostics
        self.queue_delay_peak_us = 0  # and ever

    # -- parameters ---------------------------------------------------------------

    def float_param(self, name, default, description=""):
        return declare_number(self, name, float(default), float, description)

    def int_param(self, name, default, description=""):
        return declare_number(self, name, int(default), int, description)

    def string_list(self, name, default):
        # Typed dynamically: an empty list default would otherwise be
        # declared BYTE_ARRAY and a later string list from a launch file or
        # the command line rejected as the wrong type.
        value = self.declare_parameter(
            name, default, ParameterDescriptor(dynamic_typing=True)).value
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        return [str(v) for v in value if str(v)]

    # -- the link -----------------------------------------------------------------

    def start_link(self):
        self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S, self.publish_diagnostics)
        self._publisher = threading.Thread(target=self._publish_loop, daemon=True,
                                           name=self.get_name() + "_publish")
        self._publisher.start()
        self.runner = LinkRunner(self._link_factory or self.make_link, self.on_event,
                                 self._retry_s, name=self.get_name() + "_link")
        self.runner.start()

    def make_link(self):
        raise NotImplementedError

    def on_event(self, event):
        """Called on the link's reader thread: queue the event and return at
        once, so the reader goes straight back to read()."""
        if self._closing:
            return
        self._events.put((time.monotonic_ns(), event))

    def _publish_loop(self):
        while True:
            queued_ns, event = self._events.get()
            if event is _STOP:
                return
            if self._closing:
                continue   # shutting down: drain without publishing
            delay_us = (time.monotonic_ns() - queued_ns) // 1000
            if delay_us > self.queue_delay_max_us:
                self.queue_delay_max_us = delay_us
                if delay_us > self.queue_delay_peak_us:
                    self.queue_delay_peak_us = delay_us
            self.dispatch(event)
            self.events_handled += 1

    def dispatch(self, event):
        """Act on one link event (publisher thread)."""
        if self._closing:
            return
        try:
            if isinstance(event, ErrorEvent):
                self._link_failed(event)
                return
            if self.link_error is not None:
                with self.lock:
                    was, self.link_error = self.link_error, None
                if was is not None:
                    self.get_logger().info("%s: receiving again" % (self.current_port or "port"))
                    self._last_logged_error = None
            self.handle_event(event)
        except Exception as exc:
            # A publish racing shutdown, or a bug: count and log it, but
            # never let it take the port down with it.
            with self.lock:
                self.callback_errors += 1
                first = self.callback_errors == 1
            # On Ctrl-C rclpy's signal handler invalidates the context before
            # spin() returns and close() runs, so the link thread can still be
            # publishing into it: that is shutdown, not an error to report.
            if not self._closing and self.context.ok():
                log = self.get_logger().error if first else self.get_logger().debug
                log("event %s failed: %s: %s" % (type(event).__name__, type(exc).__name__, exc))

    def _link_failed(self, event):
        error = event.error
        message = "%s: %s" % (type(error).__name__, error)
        with self.lock:
            self.link_error = message
            self.link_errors += 1
        # The runner retries every retry_s: log each new failure once, and
        # the same failure repeating (a board still unplugged) quietly.
        if message != self._last_logged_error:
            if isinstance(error, PortBusy):
                # Usually the other bridge probing the same ports at startup:
                # retried within a second, worth a note, not an error.
                self.get_logger().info("%s; retrying shortly" % message)
            else:
                self.get_logger().error("%s: %s; retrying every %.1f s" % (
                    self.current_port or "port", message, self._retry_s))
            self._last_logged_error = message
        else:
            self.get_logger().debug("%s: still failing: %s" % (self.current_port or "port", message))
        self.publish_diagnostics()

    def handle_event(self, event):
        # Not handle(): rclpy's Node already has a `handle` (its rcl node).
        raise NotImplementedError

    def link_values(self):
        """The link's own health as diagnostic (key, value) pairs."""
        return [("port", self.current_port or "-"),
                ("link", "down: " + self.link_error if self.link_error else "up"),
                ("link_errors", self.link_errors),
                ("open_attempts", self.runner.attempts if self.runner else 0),
                ("callback_errors", self.callback_errors),
                ("other_lines", self.other_lines),
                ("publish_queue", self._events.qsize()),
                ("queue_delay_max_us", self.queue_delay_max_us),
                ("queue_delay_peak_us", self.queue_delay_peak_us)]

    # -- diagnostics ----------------------------------------------------------------

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def publish_diagnostics(self):
        if self._closing:
            return
        now_mono_us = time.monotonic_ns() // 1000
        array = DiagnosticArray()
        array.header.stamp.sec, array.header.stamp.nanosec = us_to_time_fields(self.now_us())
        with self.lock:
            array.status = self.diagnostics(now_mono_us)
        self.queue_delay_max_us = 0   # a fresh window for the next array
        try:
            self.diag_pub.publish(array)
        except Exception:  # shutting down under us
            pass
        return array

    def diagnostics(self, now_mono_us):
        raise NotImplementedError

    def close(self):
        """Stop the link (closing its port) and wait for its thread."""
        self._closing = True
        if self.runner is not None:
            self.runner.stop()
        if self._publisher is not None:
            self._events.put((0, _STOP))
            if self._publisher is not threading.current_thread():
                self._publisher.join(2.0)


def ignore_further_interrupts():
    """Once shutting down, let it finish. Ctrl-C in a terminal signals the
    whole process group and `ros2 launch` then forwards one more SIGINT, so
    a node launched from a terminal gets two: the second would land in
    close() while it waits for the link thread, and die with a traceback
    instead of closing its port."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except ValueError:  # not the main thread (tests): nothing to protect
        pass


def run(node_factory, name, args=None):
    """main() for both executables: build the node, spin it until Ctrl-C or
    shutdown, then stop its link and tear down."""
    rclpy.init(args=args)
    try:
        node = node_factory()
    except (SimTimeRefused, ValueError, ParameterException) as error:
        rclpy.logging.get_logger(name).error(str(error))
        rclpy.try_shutdown()
        return 1
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ignore_further_interrupts()
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0

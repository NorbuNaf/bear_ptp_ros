"""One timeline: every sample from every input, republished in acquisition order.

The bridges publish each sample as soon as it arrives, stamped with when it
was ACQUIRED on the shared clock. Arrival order across streams is not
acquisition order (a mesh frame is a few ms older than a direct IMU sample
that arrives at the same moment), so this node holds samples in a
TimelineMerger and republishes them on /timeline once nothing older can
still turn up: by stamp, never by arrival time.

It also checks the stamps against the physics. Accelerometers on the same
body feel the same shakes; every period_s the last window_s of each
compared stream's |a| is cross-correlated with the reference stream's, and
the lag that lines them up is published on /timeline/alignment and logged.
If every clock in the chain is right that lag is ~0 (less what a sensor's
own filter delays, e.g. ~5 ms for the MPU6050's DLPF).

Inputs: SensorSample topics (`inputs`) and sensor_msgs/Imu topics
(`imu_inputs`, accelerometer only: an Imu whose linear_acceleration is
marked "not provided" by REP-145, covariance[0] = -1, is counted and
skipped). The two kinds have their own subscription reliability: the
bridges here publish reliable and are heard reliably by default, while
third-party IMU drivers mostly publish best effort (SensorDataQoS), which
a reliable subscription never hears -- so Imu inputs subscribe best effort
by default, which hears both kinds of publisher.

Time: the merger's "now" is the system realtime clock, the clock the
stamps are on. Under use_sim_time "now" would be a bag's clock and every
sample would look either from the future or hopelessly late, so the node
refuses to start.
"""

import math
import signal
import sys
from collections import deque

import rclpy
import rclpy.logging
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.exceptions import ParameterException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu

from bear_ptp_msgs.msg import AlignmentEstimate, SensorSample

from .alignment import estimate_lag
from .csvlog import TimelineCsv, stream_id, time_to_us, us_to_time_fields
from .merge import (DEFAULT_MAX_DELAY_S, DEFAULT_MAX_FUTURE_S, DEFAULT_MAX_PAST_S,
                    DEFAULT_SOURCE_TIMEOUT_S, TimelineMerger)

ACCEL_UNIT = "m/s^2"
STATS_PERIOD_S = 5.0
# Alignment buffers are trimmed to the window plus the lag search on both
# sides, and capped in count so a misconfigured fast stream cannot grow
# without bound (2 kHz for a full window is far above any sensor here).
BUFFER_MAX_RATE_HZ = 2_000


class SimTimeRefused(RuntimeError):
    pass


def coerce_number(name, value, kind):
    """A numeric parameter's value as float or int. `-p window_s:=8` (or
    `window_s: 8` in a yaml) is an INTEGER parameter, which Humble refuses
    on one declared DOUBLE: the parameters are declared dynamically typed
    and converted here instead. ValueError (one clean line from main())
    for anything that is not a number of that kind."""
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


def qos(depth, reliable):
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)


class Stitcher(Node):
    def __init__(self, **kwargs):
        super().__init__("stitcher", **kwargs)
        if self.get_parameter("use_sim_time").value:
            raise SimTimeRefused(
                "use_sim_time is true: the stitcher orders samples against the system "
                "realtime clock their stamps are on and cannot run on simulated time")

        self.inputs = self._string_list("inputs", ["/bear_ptp/samples", "/direct_imu/samples"])
        self.imu_inputs = self._string_list("imu_inputs", [])
        self.output_topic = self.declare_parameter("output_topic", "/timeline").value
        self.alignment_topic = self.declare_parameter(
            "alignment_topic", "/timeline/alignment").value
        max_delay_s = self._number(
            "max_delay_s", DEFAULT_MAX_DELAY_S, float,
            "longest a sample waits for a silent stream before it is released anyway. "
            "Above the mesh's 1 s RECAL halt (every reseed), so the halt does not "
            "reorder /timeline; in steady flow samples wait only for the slowest "
            "stream's newest stamp, a few ms, so this costs latency only while a "
            "stream is silent")
        source_timeout_s = self._number(
            "source_timeout_s", DEFAULT_SOURCE_TIMEOUT_S, float,
            "a stream silent this long stops holding the others back; above the RECAL halt")
        max_future_s = self._number(
            "max_future_s", DEFAULT_MAX_FUTURE_S, float,
            "a sample stamped this long AFTER it arrived is dropped and counted "
            "(it cannot be an acquisition time); 0 turns the check off")
        max_past_s = self._number(
            "max_past_s", DEFAULT_MAX_PAST_S, float,
            "a sample stamped this long before it arrived is released at once, "
            "flagged late, without holding the others back; 0 turns the check off")
        tick_s = self._number("tick_s", 0.005, float)
        self.csv_path = self.declare_parameter("csv_path", "").value
        self.reference = self.declare_parameter("reference", "direct_imu:0:1").value
        self.compare = self._string_list("compare", ["bear_ptp:3:1", "bear_ptp:2:128"])
        self.window_s = self._number("window_s", 10.0, float)
        period_s = self._number("period_s", 2.0, float)
        self.max_lag_us = self._number("max_lag_ms", 50.0, float) * 1000.0
        self.grid_us = self._number("grid_us", 500, int)
        qos_depth = self._number("qos_depth", 1000, int)
        reliable = bool(self.declare_parameter("reliable", True).value)
        inputs_reliable = bool(self.declare_parameter(
            "inputs_reliable", True, ParameterDescriptor(
                description="subscribe to `inputs` (SensorSample) reliably; false hears "
                            "best-effort bridges too")).value)
        imu_inputs_reliable = bool(self.declare_parameter(
            "imu_inputs_reliable", False, ParameterDescriptor(
                description="subscribe to `imu_inputs` reliably; the default best effort "
                            "hears reliable and best-effort (SensorDataQoS) drivers")).value)

        # The system clock explicitly, not the node's ROS clock: they agree
        # without sim time, and this one cannot be redirected.
        self._system_clock = Clock(clock_type=ClockType.SYSTEM_TIME)
        self.merger = TimelineMerger(
            max_delay_us=round(max_delay_s * 1e6),
            source_timeout_us=round(source_timeout_s * 1e6),
            max_future_us=round(max_future_s * 1e6) if max_future_s > 0 else None,
            max_past_us=round(max_past_s * 1e6) if max_past_s > 0 else None)
        # Publishers: /timeline and /timeline/alignment.
        self.qos = qos(qos_depth, reliable)
        self.inputs_qos = qos(qos_depth, inputs_reliable)
        self.imu_inputs_qos = qos(qos_depth, imu_inputs_reliable)

        self.timeline_pub = self.create_publisher(SensorSample, self.output_topic, self.qos)
        self.alignment_pub = self.create_publisher(
            AlignmentEstimate, self.alignment_topic, self.qos)

        self._subs = []
        for topic in dict.fromkeys(self.inputs):
            self._subs.append(self.create_subscription(
                SensorSample, topic, self.on_sample, self.inputs_qos))
        for topic in dict.fromkeys(self.imu_inputs):
            self._subs.append(self.create_subscription(
                Imu, topic, lambda msg, topic=topic: self.on_imu(topic, msg),
                self.imu_inputs_qos))

        self.csv = TimelineCsv(self.csv_path) if self.csv_path else None

        # Per compared stream: (stamp_us, |a|) of what the timeline released,
        # acceleration streams only (|a| of anything else means nothing).
        self.tracked = set([self.reference] + list(self.compare))
        self.buffers = {}
        self._newest = {}
        self._buffer_keep_us = int(self.window_s * 1e6 + 2 * self.max_lag_us)
        self._buffer_cap = max(1000, int(BUFFER_MAX_RATE_HZ * (self.window_s + 1)))

        self.published = 0
        self.unstamped = 0
        self.imu_without_accel = 0    # Imu messages whose linear_acceleration is "not provided"
        self._warned = set()          # streams already warned about a future stamp
        self.publish_errors = 0
        self._last_stats = {"published": 0, "late": 0, "forced": 0, "streams": {}}

        self.create_timer(tick_s, self.release)
        if period_s > 0 and self.compare:
            self.create_timer(period_s, self.align)
        self.create_timer(STATS_PERIOD_S, self.log_stats)

        self.get_logger().info(
            "timeline: %s%s -> %s, max_delay %.0f ms, source_timeout %.1f s, "
            "alignment %s vs %s every %.1f s over %.0f s%s" % (
                ", ".join(self.inputs) or "(no SensorSample inputs)",
                "".join(", %s (Imu)" % t for t in self.imu_inputs),
                self.output_topic, max_delay_s * 1e3, source_timeout_s,
                ", ".join(self.compare) or "(none)", self.reference, period_s, self.window_s,
                ", csv " + self.csv_path if self.csv_path else ""))

    def _number(self, name, default, kind, description=""):
        value = self.declare_parameter(name, default, ParameterDescriptor(
            dynamic_typing=True, description=description)).value
        return coerce_number(name, value, kind)

    def _string_list(self, name, default):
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

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    # -- inputs ---------------------------------------------------------------

    def on_sample(self, msg):
        stamp_us = time_to_us(msg.header.stamp)
        if stamp_us <= 0:
            # Never stamped: no place on the timeline, and letting it in
            # would only make it "late" against everything else.
            self.unstamped += 1
            return
        self._push(stream_id(msg.source, msg.node, msg.report), stamp_us, msg, self.now_us())

    def on_imu(self, topic, msg):
        if msg.linear_acceleration_covariance[0] == -1.0:
            # REP-145: "linear acceleration not provided" (a gyro-only or
            # orientation-only message, or direct_imu's Imu for a non-accel
            # report). Its zeros are not a measurement.
            self.imu_without_accel += 1
            return
        now_us = self.now_us()
        sample = SensorSample()
        sample.header = msg.header
        sample.source = topic
        sample.label = "sensor_msgs/Imu"
        sample.unit = ACCEL_UNIT
        a = msg.linear_acceleration
        sample.values = [float(a.x), float(a.y), float(a.z)]
        sample.clock = SensorSample.CLOCK_UNKNOWN
        sample.received.sec, sample.received.nanosec = us_to_time_fields(now_us)
        stamp_us = time_to_us(msg.header.stamp)
        if stamp_us <= 0:
            self.unstamped += 1
            return
        self._push(stream_id(topic, 0, 0), stamp_us, sample, now_us)

    def _push(self, stream, stamp_us, msg, now_us):
        if not self.merger.push(stream, stamp_us, msg, now_us) and stream not in self._warned:
            # Counted in the 5 s stats from then on; said in words once.
            self._warned.add(stream)
            self.get_logger().warn(
                "%s: a sample stamped %.3f s after it arrived was dropped (a bad stamp "
                "or a clock stepped back); see max_future_s" % (
                    stream, (stamp_us - now_us) / 1e6))

    # -- output ---------------------------------------------------------------

    def release(self):
        self._emit(self.merger.pop_ready(self.now_us()))

    def _emit(self, ready):
        for released in ready:
            stamp_us, stream, sample = released
            try:
                self.timeline_pub.publish(sample)
                self.published += 1
            except Exception:  # context shutting down: still log it to the CSV
                self.publish_errors += 1
            if self.csv is not None:
                self.csv.write(stamp_us, stream, sample, released.late)
            if stream in self.tracked and sample.unit == ACCEL_UNIT and sample.values:
                self._buffer(stream, stamp_us, sample.values)
        if self.csv is not None:
            self.csv.maybe_flush()

    def _buffer(self, stream, stamp_us, values):
        buf = self.buffers.get(stream)
        if buf is None:
            buf = self.buffers[stream] = deque(maxlen=self._buffer_cap)
        buf.append((stamp_us, math.sqrt(sum(v * v for v in list(values)[:3]))))
        newest = max(stamp_us, self._newest.get(stream, stamp_us))
        self._newest[stream] = newest
        # Released order is stamp order except for late samples, so the
        # left end is the oldest (or close enough to trim by).
        while buf and buf[0][0] < newest - self._buffer_keep_us:
            buf.popleft()

    # -- alignment --------------------------------------------------------------

    def align(self):
        ref = self.buffers.get(self.reference)
        for other in self.compare:
            if other == self.reference:
                continue
            oth = self.buffers.get(other)
            msg = AlignmentEstimate()
            msg.reference = self.reference
            msg.other = other
            msg.window_s = self.window_s
            if not ref or not oth:
                msg.valid = False
                msg.reference_samples = len(ref) if ref else 0
                msg.other_samples = len(oth) if oth else 0
                msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(self.now_us())
                self.alignment_pub.publish(msg)
                self.get_logger().debug("align %s vs %s: no samples yet" % (other, self.reference))
                continue
            # Both streams must cover the window, so it ends at the older of
            # their newest stamps; the other stream is taken max_lag wider on
            # each side so every candidate lag has data under it.
            end = min(max(t for t, _ in ref), max(t for t, _ in oth))
            start = end - int(self.window_s * 1e6)
            lag = int(self.max_lag_us)
            rt = [t for t, _ in ref if start <= t <= end]
            rv = [v for t, v in ref if start <= t <= end]
            ot = [t for t, _ in oth if start - lag <= t <= end + lag]
            ov = [v for t, v in oth if start - lag <= t <= end + lag]
            result = estimate_lag(rt, rv, ot, ov, self.max_lag_us, self.grid_us)
            msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(end)
            msg.lag_us = float(result["lag_us"])
            msg.correlation = float(result["correlation"])
            msg.reference_samples = result["n_ref"]
            msg.other_samples = result["n_other"]
            msg.valid = bool(result["valid"])
            self.alignment_pub.publish(msg)
            self.get_logger().info(
                "align %s vs %s: lag %+.1f us corr %.3f (%d/%d samples over %.0f s)%s" % (
                    other, self.reference, msg.lag_us, msg.correlation,
                    msg.other_samples, msg.reference_samples, self.window_s,
                    "" if msg.valid else " INVALID: " + result.get("reason", "")))

    # -- health -----------------------------------------------------------------

    def log_stats(self):
        now_us = self.now_us()
        stats = self.merger.stream_stats(now_us)
        last = self._last_stats
        parts = []
        for stream, row in sorted(stats.items()):
            before = last["streams"].get(stream, 0)
            parts.append("%s %.0f/s%s%s" % (
                stream, (row["released"] - before) / STATS_PERIOD_S,
                "" if row["active"] else " idle",
                " late %d" % row["late"] if row["late"] else ""))
        rejected = "".join(
            ", %s %d" % (label, count) for label, count in (
                ("future-stamped dropped", self.merger.future),
                ("far-past released", self.merger.stale),
                ("imu without accel", self.imu_without_accel)) if count)
        self.get_logger().info(
            "timeline: %d out (%.0f/s), pending %d, late %d (+%d), forced %d (+%d), "
            "unstamped %d%s%s | %s" % (
                self.published, (self.published - last["published"]) / STATS_PERIOD_S,
                self.merger.pending(), self.merger.late, self.merger.late - last["late"],
                self.merger.forced, self.merger.forced - last["forced"], self.unstamped,
                rejected, ", csv rows %d" % self.csv.rows if self.csv is not None else "",
                "; ".join(parts) or "no input yet"))
        self._last_stats = {"published": self.published, "late": self.merger.late,
                            "forced": self.merger.forced,
                            "streams": {s: r["released"] for s, r in stats.items()}}

    def close(self):
        """Release what is still held (in order) and close the CSV."""
        try:
            self._emit(self.merger.flush())
        finally:
            if self.csv is not None:
                self.csv.close()


def main(args=None):
    # Ctrl-C is recorded here before rclpy chains its own handler in front
    # of this one: the KeyboardInterrupt it raises can land inside rclpy's
    # C++ take_message while a sample is being taken, and come out of spin()
    # as a RuntimeError ("Unable to convert call argument") instead.
    interrupted = []

    def on_sigint(signum, frame):
        interrupted.append(signum)
        signal.default_int_handler(signum, frame)

    signal.signal(signal.SIGINT, on_sigint)
    rclpy.init(args=args)
    try:
        node = Stitcher()
    except (SimTimeRefused, ValueError, ParameterException) as error:
        rclpy.logging.get_logger("stitcher").error(str(error))
        rclpy.try_shutdown()
        return 1
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if not interrupted:
            raise
    finally:
        # Ctrl-C in a terminal reaches the node twice (the process group,
        # then `ros2 launch` forwarding it): let the CSV flush and close
        # rather than die in the middle of it on the second one.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

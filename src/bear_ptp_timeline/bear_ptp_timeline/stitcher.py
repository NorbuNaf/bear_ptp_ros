"""One timeline: every sample from every input, republished in acquisition order.

The bridges publish each sample as soon as it arrives, stamped with when it
was ACQUIRED on the shared clock. Arrival order across streams is not
acquisition order (a mesh frame is a few ms older than a direct IMU sample
that arrives at the same moment), so this node holds samples in a
TimelineMerger and republishes them on /timeline once nothing older can
still turn up: by stamp, never by arrival time.

It also checks the stamps against the physics. Accelerometers on the same
body feel the same shakes, and the lag that lines up each compared
stream's |a| with the reference stream's is published on
/timeline/alignment and logged. If every clock in the chain is right that
lag is ~0 (less any filter delay a sensor's firmware leaves in its
stamps, e.g. an MPU6050 whose BEAR_MPU6050_LAG_US does not match its
DLPF). In `events` mode (the default) every bump of the
reference is measured on its own, over event_window_s centred on it, and
published as "<stream> (bump)"; the median of the last event_median_n
valid bumps is published under the stream's own id, once per new bump.
In `window` mode every period_s the last window_s is cross-correlated and
published under the stream's id; there the largest shake in the window
decides the lag, and each window that holds it repeats it (see
alignment.py).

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

import os

# Before anything imports numpy (rclpy's message modules do): numpy's
# OpenBLAS otherwise starts a worker per core that spins around the small
# vector products made here every few ms. Measured 2026-10-31 on a 20-core
# PC: the stitcher kept ~6 cores busy for 18 h; these sizes gain nothing
# from threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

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

from .alignment import EventAligner, estimate_lag
from .csvlog import TimelineCsv, stream_id, time_to_us, us_to_time_fields, utc_text
from .merge import (DEFAULT_EVENT_MARGIN_S, DEFAULT_MAX_DELAY_S, DEFAULT_MAX_FUTURE_S,
                    DEFAULT_MAX_PAST_S, DEFAULT_SOURCE_TIMEOUT_S, TimelineMerger)

ACCEL_UNIT = "m/s^2"
STATS_PERIOD_S = 5.0
# Alignment buffers are trimmed to the window plus the lag search on both
# sides, and capped in count so a misconfigured fast stream cannot grow
# without bound (2 kHz for a full window is far above any sensor here).
BUFFER_MAX_RATE_HZ = 2_000
# events mode: |a| is measured against its running median over this long
# when looking for bumps, and the buffers keep this much more than a bump's
# window so the median is whole around the newest bump not yet estimated.
EVENT_BASELINE_S = 1.0
ALIGN_MODES = ("events", "window")
BUMP_SUFFIX = " (bump)"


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
        event_margin_s = self._number(
            "event_margin_s", DEFAULT_EVENT_MARGIN_S, float,
            "an edge stream (report 0x83, led_sync) holds the others back only this far "
            "behind the newest sample of another stream of its device, not at its last "
            "edge for source_timeout_s; must exceed the touch driver's poll delay")
        if event_margin_s < 0:
            raise ValueError("event_margin_s must not be negative")
        tick_s = self._number("tick_s", 0.005, float)
        self.csv_path = self.declare_parameter("csv_path", "").value
        self.reference = self.declare_parameter("reference", "direct_imu:0:1").value
        self.compare = self._string_list("compare", ["bear_ptp:3:1", "bear_ptp:2:128"])
        self.mode = str(self.declare_parameter(
            "mode", "events", ParameterDescriptor(
                description="events: one lag per bump of the reference, median of the last "
                            "event_median_n; window: one lag per window_s, every period_s")).value)
        if self.mode not in ALIGN_MODES:
            raise ValueError("parameter mode: %r is not one of %s" % (self.mode, ", ".join(ALIGN_MODES)))
        self.window_s = self._number("window_s", 10.0, float)
        period_s = self._number("period_s", 2.0, float)
        self.max_lag_us = self._number("max_lag_ms", 50.0, float) * 1000.0
        self.grid_us = self._number("grid_us", 500, int)
        # What a lag estimate must pass (alignment.estimate_lag), in both modes.
        self.checks = {
            "min_correlation": self._number(
                "min_correlation", 0.8, float, "estimates below this peak correlation are invalid"),
            "min_peak_margin": self._number(
                "min_peak_margin", 0.1, float,
                "invalid when another lag outside the peak scores within this of it; 0 = off"),
            "edge_guard_us": self._number(
                "edge_guard_s", 0.5, float,
                "how near the window's ends an event counts as cut by them") * 1e6,
            "max_edge_ratio": self._number(
                "max_edge_ratio", 2.0, float,
                "invalid when the reference's shake energy within edge_guard_s of either end "
                "is more than this times its average density; 0 = off"),
        }
        event_window_s = self._number(
            "event_window_s", 1.0, float, "events mode: seconds of signal per bump, centred on it")
        event_min_gap_s = self._number(
            "event_min_gap_s", 0.3, float,
            "events mode: a bump suppresses smaller ones this close to it")
        self.event_args = {
            "half_window_us": int(event_window_s * 1e6 / 2),
            "threshold": self._number(
                "event_threshold", 0.5, float,
                "events mode: a bump is |a| this far (m/s^2) from its running median"),
            "min_gap_us": int(event_min_gap_s * 1e6),
            "baseline_us": int(EVENT_BASELINE_S * 1e6),
            "median_n": self._number(
                "event_median_n", 10, int, "events mode: bumps in the published median"),
            "median_min": self._number(
                "event_median_min", 5, int, "events mode: valid bumps before the median is valid"),
            "max_age_us": int(self._number(
                "event_max_age_s", 300.0, float,
                "events mode: bumps older than this leave the median") * 1e6),
        }
        if self.max_lag_us <= 0 or event_window_s <= 0 or event_min_gap_s < 0:
            raise ValueError("max_lag_ms and event_window_s must be positive, "
                             "event_min_gap_s not negative")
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
            max_past_us=round(max_past_s * 1e6) if max_past_s > 0 else None,
            event_margin_us=round(event_margin_s * 1e6))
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
        # events mode needs the bump's window, its suppression gap and the
        # running median around it, behind the newest sample, plus one period
        # between looks, plus max_past_s: each buffer is trimmed against its
        # own newest stamp, and a stream the merger releases late (up to
        # max_past_s behind) would otherwise lose bumps before the other
        # stream's buffer covers them. window mode needs the window.
        keep_s = self.window_s if self.mode == "window" else (
            event_window_s + event_min_gap_s + 2 * EVENT_BASELINE_S + period_s + max(0.0, max_past_s))
        self._buffer_keep_us = int(keep_s * 1e6 + 2 * self.max_lag_us)
        self._buffer_cap = max(1000, int(BUFFER_MAX_RATE_HZ * (keep_s + 1)))
        # A bump's window is short: the edge guard is at most a quarter of
        # each half, or it would cover the bump itself.
        event_checks = dict(self.checks, edge_guard_us=min(
            self.checks["edge_guard_us"], self.event_args["half_window_us"] / 4))
        self.aligners = {other: EventAligner(self.max_lag_us, self.grid_us,
                                             **self.event_args, **event_checks)
                         for other in self.compare if other != self.reference}
        self._headline_valid = {}     # per compared stream, for logging changes only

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

        how = ("per bump over %.1f s, median of %d" % (
            event_window_s, self.event_args["median_n"]) if self.mode == "events"
            else "every %.1f s over %.0f s" % (period_s, self.window_s))
        self.get_logger().info(
            "timeline: %s%s -> %s, max_delay %.0f ms, source_timeout %.1f s, "
            "alignment %s vs %s %s, lags ±%.0f ms, r >= %.2f%s" % (
                ", ".join(self.inputs) or "(no SensorSample inputs)",
                "".join(", %s (Imu)" % t for t in self.imu_inputs),
                self.output_topic, max_delay_s * 1e3, source_timeout_s,
                ", ".join(self.compare) or "(none)", self.reference, how,
                self.max_lag_us / 1e3, self.checks["min_correlation"],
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
            if not ref or not oth:
                msg = self._estimate_msg(other, self.window_s, self.now_us())
                msg.valid = False
                msg.reference_samples = len(ref) if ref else 0
                msg.other_samples = len(oth) if oth else 0
                self.alignment_pub.publish(msg)
                self.get_logger().debug("align %s vs %s: no samples yet" % (other, self.reference))
            elif self.mode == "events":
                self._align_events(other, ref, oth)
            else:
                self._align_window(other, ref, oth)

    def _estimate_msg(self, other, window_s, end_us, result=None):
        msg = AlignmentEstimate()
        msg.reference = self.reference
        msg.other = other
        msg.window_s = float(window_s)
        msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(end_us)
        if result is not None:
            msg.lag_us = float(result["lag_us"])
            msg.correlation = float(result["correlation"])
            msg.reference_samples = result["n_ref"]
            msg.other_samples = result["n_other"]
            msg.valid = bool(result["valid"])
        return msg

    def _align_window(self, other, ref, oth):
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
        result = estimate_lag(rt, rv, ot, ov, self.max_lag_us, self.grid_us, **self.checks)
        msg = self._estimate_msg(other, self.window_s, end, result)
        self.alignment_pub.publish(msg)
        self.get_logger().info(
            "align %s vs %s: lag %+.1f us corr %.3f (%d/%d samples over %.0f s)%s" % (
                other, self.reference, msg.lag_us, msg.correlation,
                msg.other_samples, msg.reference_samples, self.window_s,
                "" if msg.valid else " INVALID: " + result.get("reason", "")))

    def _align_events(self, other, ref, oth):
        aligner = self.aligners[other]
        bumps = aligner.update(ref, oth)
        half_us = aligner.half_window_us
        for result in bumps:
            # Each bump on its own: stamped at the end of its window.
            self.alignment_pub.publish(self._estimate_msg(
                other + BUMP_SUFFIX, 2 * half_us / 1e6, result["event_us"] + half_us, result))
            self.get_logger().info(
                "bump %s vs %s at %s (%+.1f m/s^2): lag %+.1f us corr %.3f%s" % (
                    other, self.reference, utc_text(result["event_us"]), result["size"],
                    result["lag_us"], result["correlation"],
                    "" if result["valid"] else " INVALID: " + result["reason"]))
        # The headline, every look: the median of the recent valid bumps, its
        # window spanning all of them; invalid (stamped at the newest sample)
        # once too few are recent, so a still bench or a lag that has left
        # the search range reads as unmeasured rather than as the old value.
        newest_us = min(self._newest[self.reference], self._newest[other])
        median = aligner.median(newest_us)
        if median["n"]:
            end_us = median["last_us"] + half_us
            span_s = ((median["last_us"] - median["first_us"]) + 2 * half_us) / 1e6
        else:
            end_us, span_s = newest_us, 2 * half_us / 1e6
        msg = self._estimate_msg(other, span_s, end_us)
        msg.lag_us = median["lag_us"]
        msg.correlation = median["correlation"]
        msg.reference_samples = len(ref)
        msg.other_samples = len(oth)
        msg.valid = bool(median["valid"])
        self.alignment_pub.publish(msg)
        # Logged when it can have changed, not every look.
        if bumps or msg.valid != self._headline_valid.get(other):
            self.get_logger().info(
                "align %s vs %s: median lag %+.1f us corr %.3f over the last %d valid bumps%s" % (
                    other, self.reference, msg.lag_us, msg.correlation, median["n"],
                    "" if msg.valid else " INVALID: " + median["reason"]))
        self._headline_valid[other] = msg.valid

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

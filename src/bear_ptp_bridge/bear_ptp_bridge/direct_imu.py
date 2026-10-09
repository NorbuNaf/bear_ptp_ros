"""A Pico + BNO085 on USB (firmware Bear_direct_imu) on ROS 2, on the same clock as the mesh.

The board stamps each sample with its own timer (local_us, time_us_64()).
DirectImuLink places those on this host's clock: a burst of PINGs every
ping_period_s gives one (board time, host monotonic time) pair from the
fastest round trip, a PingClock fits local -> host monotonic through them,
and each sample's stamp is that fit plus the host's live realtime -
monotonic offset. So the stamp is the acquisition instant on the system
realtime clock, the same clock the mesh master is seeded from, and a step
of that clock shows in the very next stamp without ever bending the fit.

Samples arriving before the fit is ready have no stamp; they are dropped
(and counted), never published with a guess.

Each sample goes out at once, from the link's thread, twice: as a
SensorSample on /direct_imu/samples (raw words, announced scale, SI values,
clock CLOCK_HOST_FIT) and, for the reports an Imu has a field for, as a
sensor_msgs/Imu on /direct_imu/imu with only that field filled
(accelerometer -> linear_acceleration, gyro -> angular_velocity, rotation
vectors -> orientation) and covariance[0] = -1 on the others (REP-145: not
provided). The BNO085's linear-acceleration (0x04) and gravity (0x06)
reports are not accelerometer readings, so they go out as SensorSample
only (see convert.IMU_FIELDS).

/diagnostics at 1 Hz: the clock fit (points, rtt floor, residual rms,
drift), the device's counters (overruns are samples its ring dropped),
sequence gaps (lines lost on USB), and each report's rate and latency floor.
"""

import inspect
import sys

from bear_ptp_host import clockfit
from bear_ptp_host.link import (ClockEvent, DirectCapsEvent, DirectImuLink, DirectSampleEvent,
                                DirectStatusEvent, OtherEvent)
from bear_ptp_host.ports import pico_ports, probe_kind
from bear_ptp_host.protocol import PROTOCOL_DIRECT
from sensor_msgs.msg import Imu

from bear_ptp_msgs.msg import SensorSample

from .common import (ERROR, OK, WARN, BridgeNode, declare_number, fill_sample, run, sample_qos,
                     status, worst)
from .convert import (DIRECT_SEQ_BITS, SeqTracker, StreamCatalog, StreamStats,
                      direct_sample_fields, imu_fields, us_to_time_fields)
from .runner import DEFAULT_RETRY_S, PortFinder

# The board prints a status line every second.
STATUS_STALE_US = 3_000_000
# PingClock's default min_points, for a link that does not expose its clock.
CLOCK_MIN_POINTS = getattr(clockfit, "DEFAULT_MIN_POINTS", 3)

# When the clock fit counts as ready (samples are published from then on):
# parameter name -> (constructor argument of the host's DirectImuLink or
# PingClock, type). 0 leaves the host package's own default; for
# clock_max_rms_us a negative value means no bound (None). Passed to
# whichever of the two takes it; a host package that takes neither gets a
# warning and its default.
CLOCK_READINESS = {
    "clock_min_points": ("min_points", int),
    "clock_min_span_s": ("min_span_s", float),
    "clock_max_rms_us": ("max_rms_us", float),
}


def accepts(callable_, name):
    try:
        return name in inspect.signature(callable_).parameters
    except (TypeError, ValueError):
        return False


def readiness_arguments(settings, link_cls, clock_cls):
    """Split clock readiness settings ({argument: value}, unset ones left
    out) into (link kwargs, PingClock kwargs, unsupported names) by which
    constructor takes each argument. The link is preferred: it may apply
    the setting to a clock it builds itself."""
    link_kwargs, clock_kwargs, unsupported = {}, {}, []
    for name, value in settings.items():
        if accepts(link_cls, name):
            link_kwargs[name] = value
        elif accepts(clock_cls, name) and accepts(link_cls, "clock"):
            clock_kwargs[name] = value
        else:
            unsupported.append(name)
    return link_kwargs, clock_kwargs, unsupported


def fill_imu(msg, fields, imu):
    """A sensor_msgs/Imu with just the field this sample's report provides."""
    msg.header.stamp.sec, msg.header.stamp.nanosec = us_to_time_fields(fields["stamp_us"])
    msg.header.frame_id = fields["frame_id"]
    present = imu["field"]
    for name, covariance in (("orientation", "orientation_covariance"),
                             ("angular_velocity", "angular_velocity_covariance"),
                             ("linear_acceleration", "linear_acceleration_covariance")):
        # All zeros: "known, covariance unknown"; -1 in [0]: "not provided".
        cov = [0.0] * 9
        if name != present:
            cov[0] = -1.0
        setattr(msg, covariance, cov)
    target = getattr(msg, present)
    if present == "orientation":
        target.x, target.y, target.z, target.w = imu["value"]
    else:
        target.x, target.y, target.z = imu["value"]
    return msg


class DirectImu(BridgeNode):
    def __init__(self, link_factory=None, retry_s=DEFAULT_RETRY_S, **kwargs):
        super().__init__("direct_imu", link_factory, retry_s, **kwargs)
        self.port = str(self.declare_parameter("port", "").value)
        self.ping_period_s = self.float_param("ping_period_s", 1.0)
        self.burst = self.int_param("burst", 8)
        # Clock readiness thresholds (CLOCK_READINESS); 0 = the host
        # package's default.
        self.clock_readiness = {}
        for param, (argument, kind) in CLOCK_READINESS.items():
            value = declare_number(
                self, param, kind(0), kind,
                "clock fit readiness: %s for DirectImuLink/PingClock; 0 = the host "
                "package's default" % argument)
            if value < 0:
                if argument != "max_rms_us":
                    raise ValueError("parameter %s: must be >= 0" % param)
                self.clock_readiness[argument] = None   # no bound
            elif value:
                self.clock_readiness[argument] = value
        self._link_kwargs, self._clock_kwargs, unsupported = readiness_arguments(
            self.clock_readiness, DirectImuLink, clockfit.PingClock)
        if unsupported:
            self.get_logger().warn(
                "this bear_ptp_host takes no %s: the clock is ready by its own default" %
                ", ".join(unsupported))
        self.clock_min_points = self.clock_readiness.get("min_points", CLOCK_MIN_POINTS)
        self.frame_id = str(self.declare_parameter("frame_id", "direct_imu").value)
        self.samples_topic = str(self.declare_parameter(
            "samples_topic", "/direct_imu/samples").value)
        self.imu_topic = str(self.declare_parameter("imu_topic", "/direct_imu/imu").value)
        qos_depth = self.int_param("qos_depth", 1000)
        reliable = bool(self.declare_parameter("reliable", True).value)
        self.qos = sample_qos(qos_depth, reliable)
        self.samples_pub = self.create_publisher(SensorSample, self.samples_topic, self.qos)
        self.imu_pub = self.create_publisher(Imu, self.imu_topic, self.qos)
        # Auto-detection: the first port printing direct-IMU lines (see
        # MeshBridge: probes let go early, busy ports are retried soon).
        self.finder = PortFinder("direct", "direct IMU (a port printing direct-IMU lines)",
                                 probe_kind, pico_ports)

        self.catalog = StreamCatalog()
        self.device = None            # StreamStats over every published sample
        self.reports = {}             # report -> StreamStats
        self.seq = SeqTracker(DIRECT_SEQ_BITS)  # every sample line, stamped or not
        self.received = 0
        self.published = 0
        self.imu_published = 0
        self.unstamped = 0            # dropped: the clock fit was not ready
        self.rejected = 0             # values that do not fit a SensorSample
        self.status_row = None
        self.status_mono_us = None
        self.last_overruns = None     # overruns at the previous diagnostics tick
        self.clock_stats = None
        self.clock_ready = False
        self.bursts = 0
        self._proto_warned = False

        self.get_logger().info(
            "direct imu: port %s, samples -> %s, imu -> %s (%s, depth %d), "
            "%d-ping burst every %.1f s, frame %s" % (
                self.port or "auto (first port printing direct-IMU lines)",
                self.samples_topic, self.imu_topic, "reliable" if reliable else "best effort",
                qos_depth, self.burst, self.ping_period_s, self.frame_id))
        self.start_link()

    def make_link(self):
        port = self.port
        if not port:
            port = self.finder.find()
        self.current_port = port
        kwargs = dict(self._link_kwargs)
        if self._clock_kwargs:
            kwargs["clock"] = clockfit.PingClock(**self._clock_kwargs)
        return DirectImuLink(port, ping_period_s=self.ping_period_s, burst=self.burst, **kwargs)

    # -- events (link thread) ---------------------------------------------------------

    def handle_event(self, event):
        if isinstance(event, DirectSampleEvent):
            self._sample(event)
        elif isinstance(event, DirectCapsEvent):
            self._caps(event.caps)
        elif isinstance(event, DirectStatusEvent):
            self._status(event)
        elif isinstance(event, ClockEvent):
            self._clock_burst(event)
        elif isinstance(event, OtherEvent):
            with self.lock:
                self.other_lines += 1
            self.get_logger().debug("direct imu: %s" % event.line[:200])

    def _sample(self, event):
        sample = event.sample
        with self.lock:
            self.received += 1
            self.seq.add(sample["seq"])
            if event.stamp_unix_us is None:
                self.unstamped += 1
                return
            overruns = self.status_row.get("overruns", 0) if self.status_row else 0
        report = sample["report"]
        stream = self.catalog.describe(0, report)
        fields = direct_sample_fields(sample, event.stamp_unix_us, stream, event.host_unix_us,
                                      self.frame_id,
                                      lost=overruns if type(overruns) is int else 0)
        if fields is None:
            with self.lock:
                self.rejected += 1
            return
        self.samples_pub.publish(fill_sample(SensorSample(), fields))
        imu = imu_fields(report, fields["values"], fields["unit"])
        if imu is not None:
            self.imu_pub.publish(fill_imu(Imu(), fields, imu))
        with self.lock:
            self.published += 1
            if imu is not None:
                self.imu_published += 1
            if self.device is None:
                self.device = StreamStats(event.host_mono_us)
            self.device.add(fields["stamp_us"], fields["received_us"])
            per_report = self.reports.get(report)
            if per_report is None:
                per_report = self.reports[report] = StreamStats(event.host_mono_us)
            per_report.add(fields["stamp_us"], fields["received_us"])

    def _caps(self, caps):
        with self.lock:
            changed = self.catalog.announce(0, caps["report"], caps["scale"], caps["unit"],
                                            caps["label"], caps["period_us"])
        if changed:
            period = caps["period_us"]
            self.get_logger().info("report 0x%02x: %s, %.9g %s per LSB%s" % (
                caps["report"], caps["label"], caps["scale"], caps["unit"] or "(unitless)",
                ", %.1f Hz nominal" % (1e6 / period) if period else ""))

    def _status(self, event):
        row = event.row
        with self.lock:
            self.status_row = row
            self.status_mono_us = event.host_mono_us
        if row["proto"] != PROTOCOL_DIRECT and not self._proto_warned:
            self._proto_warned = True
            self.get_logger().warn("direct imu speaks protocol %d; this bridge knows %d" % (
                row["proto"], PROTOCOL_DIRECT))

    def _clock_burst(self, event):
        link = self.runner.link if self.runner else None
        clock = getattr(link, "clock", None)
        stats = event.stats
        if clock is not None:
            ready = bool(clock.ready)
        else:
            ready = stats.get("residual_rms_us") is not None and stats.get(
                "points", 0) >= self.clock_min_points
        with self.lock:
            became_ready = ready and not self.clock_ready
            self.clock_stats = dict(stats)
            self.clock_ready = ready
            self.bursts += 1
        if became_ready:
            self.get_logger().info(
                "clock fit ready: %d points, rtt floor %s us, residual %.1f us; publishing" % (
                    stats.get("points", 0), stats.get("rtt_floor_us"),
                    stats.get("residual_rms_us") or 0.0))

    # -- diagnostics (executor thread, under the lock) -------------------------------------

    def diagnostics(self, now_mono_us):
        return ([self._clock_status(), self._device_status(now_mono_us)]
                + [self._report_status(report, now_mono_us) for report in sorted(self.reports)])

    def _clock_status(self):
        stats = self.clock_stats or {}
        values = [("ready", self.clock_ready), ("bursts", self.bursts)] + [
            (key, round(stats[key], 3) if isinstance(stats.get(key), float) else stats.get(key))
            for key in ("points", "span_s", "rtt_floor_us", "residual_rms_us", "drift_ppm",
                        "last_rtt_us", "rejected", "resets", "reanchors")]
        if self.clock_ready:
            level = OK
            message = "fit on %d points, residual %.1f us, drift %+.2f ppm" % (
                stats.get("points", 0), stats.get("residual_rms_us") or 0.0,
                stats.get("drift_ppm") or 0.0)
        else:
            level = WARN
            message = "fitting: %d points, samples dropped until ready" % stats.get("points", 0)
        return status("direct_imu: clock", level, message, self.current_port, values)

    def _device_status(self, now_mono_us):
        row = self.status_row
        window = self.device.roll(now_mono_us) if self.device is not None else None
        overruns = row.get("overruns") if row else None
        new_overruns = (overruns - self.last_overruns
                        if type(overruns) is int and type(self.last_overruns) is int else 0)
        self.last_overruns = overruns
        age_us = None if row is None else now_mono_us - self.status_mono_us
        values = self.link_values() + [
            ("proto", row.get("proto") if row else None),
            ("device_ready", row.get("ready") if row else None),
            ("device_samples", row.get("samples") if row else None),
            ("device_printed", row.get("printed") if row else None),
            ("device_overruns", overruns),
            ("device_pings", row.get("pings") if row else None),
            ("status_age_s", age_us / 1e6 if age_us is not None else None),
            ("received", self.received),
            ("published", self.published),
            ("imu_published", self.imu_published),
            ("dropped_unstamped", self.unstamped),
            ("rejected", self.rejected),
            ("seq_gaps", self.seq.gaps),
            ("seq_missing", self.seq.missing),
            ("seq_backwards", self.seq.backwards),
            ("rate_hz", "%.1f" % window["rate_hz"] if window else None),
            ("latency_floor_us", window["latency_floor_us"] if window else None),
            ("backwards_stamps", window["backwards_stamps"] if window else None),
        ]
        if self.link_error:
            level, message = ERROR, "link down: " + self.link_error
        elif row is None:
            level, message = WARN, "no direct-IMU status line yet"
        elif age_us > STATUS_STALE_US:
            level, message = WARN, "no status line for %.1f s" % (age_us / 1e6)
        elif row.get("proto") != PROTOCOL_DIRECT:
            level, message = WARN, "unknown protocol %s" % row.get("proto")
        elif row.get("ready") is False:
            level, message = WARN, "device reports its sensor not ready"
        elif new_overruns > 0:
            level, message = WARN, "%d samples dropped on the device (ring overrun)" % new_overruns
        else:
            level = OK
            message = "%s samples/s published, %d dropped before the clock was ready" % (
                "%.0f" % window["rate_hz"] if window else "0", self.unstamped)
        return status("direct_imu: device", level, message, self.current_port, values)

    def _report_status(self, report, now_mono_us):
        window = self.reports[report].roll(now_mono_us)
        stream = self.catalog.describe(0, report)
        values = [("label", stream.label), ("raw_unit", stream.unit),
                  ("raw_scale", "%.9g" % stream.scale), ("announced", stream.announced),
                  ("nominal_hz", "%.1f" % (1e6 / stream.period_us) if stream.period_us else None),
                  ("rate_hz", "%.1f" % window["rate_hz"]), ("samples", window["samples"]),
                  ("latency_floor_us", window["latency_floor_us"]),
                  ("backwards_stamps", window["backwards_stamps"])]
        levels = [OK]
        if window["window_samples"] == 0:
            levels.append(WARN)
            message = "no samples in the last window"
        else:
            message = "%.0f samples/s, latency floor %s us" % (
                window["rate_hz"], window["latency_floor_us"])
        # Named by report ID only: the label can change when the caps line
        # arrives, and a diagnostic's name is its identity to aggregators.
        return status("direct_imu: report 0x%02x" % report, worst(levels),
                      message, self.current_port, values)


def main(args=None):
    return run(DirectImu, "direct_imu", args)


if __name__ == "__main__":
    sys.exit(main())

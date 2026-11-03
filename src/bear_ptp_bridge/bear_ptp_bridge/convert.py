"""Everything the bridges compute, without ROS: frames to message fields, and stream health.

The nodes (mesh_bridge, direct_imu) are thin: they take a link's events,
ask this module what to publish and copy the answer into messages. Keeping
the arithmetic here means the parts that decide a stamp, a unit or a lost
count are tested with plain pytest, no ROS install needed.

Stamps stay integer microseconds until the very last step (us_to_time_fields):
a Unix time in float seconds has only ~0.2 us of resolution left and every
conversion through it rounds differently.
"""

from dataclasses import dataclass

from bear_ptp_host.scales import DEFAULT_STREAMS, to_si

SOURCE_MESH = "bear_ptp"
SOURCE_DIRECT = "direct_imu"

# bear_ptp_msgs/SensorSample's clock constants, repeated so this module needs
# no ROS. The mesh frame's own clock byte uses the same numbers
# (src/data_link.h DATA_CLOCK_SYNCED = 1, DATA_CLOCK_CONVERGED = 2).
CLOCK_UNKNOWN = 0
CLOCK_MESH_SYNCED = 1
CLOCK_MESH_CONVERGED = 2
CLOCK_HOST_FIT = 3
CLOCK_MESH_FIT = 4

# Sequence numbers: a mesh child counts its frames in a uint16
# (data_frame_t.seq), a direct IMU its printed sample lines in a uint32.
MESH_SEQ_BITS = 16
DIRECT_SEQ_BITS = 32
# A mesh child's running count of samples that never reached the air is a
# uint16 that wraps too (data_frame_t.lost).
MESH_LOST_BITS = 16

U8_MAX = 0xFF
U16_MAX = 0xFFFF
U32_MAX = 0xFFFFFFFF
# builtin_interfaces/Time.sec is an int32: the last representable second.
TIME_SEC_MAX = 0x7FFFFFFF

# Which sensor_msgs/Imu field a direct IMU's report fills, with the SI unit
# that field is in; a report whose announced unit converts to something
# else is not put into an Imu message (it would be wrong by a factor
# nobody sees).
#
# Imu.linear_acceleration is the ACCELEROMETER reading, gravity included
# (REP-145: about +9.81 m/s^2 up at rest). Consumers rely on that:
# robot_localization subtracts gravity itself when asked to, and a
# Madgwick filter levels on it. So only true accelerometer reports go
# there -- the BNO085's calibrated accelerometer (SH-2 0x01) and the
# MPU6050's raw accelerometer (0x80, announced in g). The BNO085's linear
# acceleration (0x04, gravity already removed) and gravity (0x06, the
# filtered gravity vector alone) are not accelerometer readings: they stay
# on the SensorSample topic, where the report ID says what they are.
# Angular velocity: the BNO085's calibrated gyroscope (0x02) and the
# MPU6050's gyro (0x81, deg/s -> rad/s). Orientation: the rotation vector
# (0x05) and the game rotation vector (0x08).
IMU_FIELDS = {
    0x01: ("linear_acceleration", "m/s^2"),
    0x80: ("linear_acceleration", "m/s^2"),
    0x02: ("angular_velocity", "rad/s"),
    0x81: ("angular_velocity", "rad/s"),
    0x05: ("orientation", ""),
    0x08: ("orientation", ""),
}


def us_to_time_fields(us):
    """Integer microseconds -> (sec, nanosec) for builtin_interfaces/Time,
    exactly (floor division, so nanosec is always 0..999_999_000)."""
    us = int(us)
    return us // 1_000_000, (us % 1_000_000) * 1000


def time_fields_to_us(sec, nanosec):
    """builtin_interfaces/Time fields -> integer microseconds, exactly."""
    return int(sec) * 1_000_000 + int(nanosec) // 1000


def stampable(us):
    """Whether a Unix-us stamp fits a builtin_interfaces/Time."""
    return type(us) is int and 0 <= us and us // 1_000_000 <= TIME_SEC_MAX


# -- what a stream's raw words mean ---------------------------------------------

@dataclass(frozen=True)
class Stream:
    scale: float      # firmware unit per raw LSB
    unit: str         # the firmware's ASCII unit name ("g", "deg/s", "m/s^2", "")
    label: str
    period_us: int    # nominal sample period, 0 if the sensor sets its own pace or unknown
    announced: bool   # from a capability line (False: DEFAULT_STREAMS or nothing)


class StreamCatalog:
    """Per (node, report): the scale, unit and label its device announced.

    Capability lines repeat every 5 s, so frames arriving in the first
    seconds -- or from firmware that announces nothing -- fall back to
    bear_ptp_host.scales.DEFAULT_STREAMS by report ID, and a report not
    there either is passed through raw (scale 1, no unit) under a label
    that says so. The latest announcement always wins: a reflashed child
    may have changed a range."""

    def __init__(self):
        self.streams = {}

    def announce(self, node, report, scale, unit, label, period_us=0):
        """Remember a capability line. True if it changed what was known."""
        stream = Stream(float(scale), str(unit), str(label), int(period_us), True)
        key = (int(node), int(report))
        changed = self.streams.get(key) != stream
        self.streams[key] = stream
        return changed

    def describe(self, node, report):
        stream = self.streams.get((node, report))
        if stream is not None:
            return stream
        default = DEFAULT_STREAMS.get(report)
        if default is not None:
            scale, unit, label = default
            return Stream(scale, unit, label, 0, False)
        return Stream(1.0, "", "report 0x%02x" % report, 0, False)


# -- frame ids --------------------------------------------------------------------

def parse_frame_ids(entries):
    """The mesh bridge's `frame_ids` parameter -> {(node, report): frame_id}.

    Each entry is "node:report=frame" (report decimal or 0x hex, e.g.
    "2:0x80=imu_link"), or "node=frame" for every report of a node (stored
    under report None). Raises ValueError naming the bad entry, so a typo
    stops the node at start rather than silently publishing the default."""
    mapping = {}
    for entry in entries or ():
        entry = str(entry).strip()
        if not entry:
            continue
        key, sep, frame = entry.partition("=")
        frame = frame.strip()
        if not sep or not frame:
            raise ValueError("frame_ids entry %r is not node:report=frame" % entry)
        node_text, colon, report_text = key.partition(":")
        try:
            node = int(node_text.strip(), 0)
            report = int(report_text.strip(), 0) if colon else None
        except ValueError:
            raise ValueError("frame_ids entry %r is not node:report=frame" % entry) from None
        if not 0 <= node <= U8_MAX or (report is not None and not 0 <= report <= U8_MAX):
            raise ValueError("frame_ids entry %r: node and report are 0..255" % entry)
        mapping[(node, report)] = frame
    return mapping


def mesh_frame_id(frame_ids, prefix, node, report):
    """An override for this exact stream, else one for the whole node, else
    <prefix>/node<N>."""
    frame = frame_ids.get((node, report)) or frame_ids.get((node, None))
    if frame:
        return frame
    return "%s/node%d" % (prefix, node) if prefix else "node%d" % node


# -- message fields -------------------------------------------------------------------

def _fields(stamp_us, received_us, frame_id, source, node, addr, report, stream, raw,
            seq, lost, status, clock):
    values, si_unit = to_si(raw, stream.scale, stream.unit)
    return {
        "stamp_us": stamp_us,
        "received_us": received_us,
        "frame_id": frame_id,
        "source": source,
        "node": node,
        "addr": addr,
        "report": report,
        "label": stream.label,
        "unit": si_unit,
        "values": [float(v) for v in values],
        "raw": list(raw),
        "raw_scale": float(stream.scale),
        "raw_unit": stream.unit,
        "seq": seq,
        "lost": lost,
        "status": status,
        "clock": clock,
    }


def mesh_sample_fields(frame, stream, received_unix_us, frame_id):
    """SensorSample fields for one data frame the master printed, or None if
    a value would not fit the message (the protocol parser checks types,
    not every width; a uint8 field given 300 would make rclpy throw from
    the reader thread). The stamp is the frame's t_us untouched: the
    child's acquisition time in Unix us on the clock the master was seeded
    from, which is the clock the ROS graph runs on."""
    if not stampable(frame["t_us"]) or not stampable(received_unix_us):
        return None
    if (not 0 <= frame["node"] <= U8_MAX or not 0 <= frame["addr"] <= U16_MAX
            or not 0 <= frame["report"] <= U8_MAX or not 0 <= frame["status"] <= U8_MAX
            or not 0 <= frame["seq"] <= U32_MAX or not 0 <= frame["lost"] <= U32_MAX
            or not 0 <= frame["clock"] <= U8_MAX):
        return None
    return _fields(frame["t_us"], received_unix_us, frame_id, SOURCE_MESH, frame["node"],
                   frame["addr"], frame["report"], stream, frame["v"], frame["seq"],
                   frame["lost"], frame["status"], frame["clock"])


def direct_sample_fields(sample, stamp_unix_us, stream, received_unix_us, frame_id, lost=0,
                         clock=CLOCK_HOST_FIT):
    """SensorSample fields for one direct-IMU sample already placed on the
    host's realtime clock, or on the mesh's (DirectSampleEvent.stamp_unix_us;
    `clock` says which), or None if it is not (the clock fit is not ready)
    or would not fit. `lost` is the device's own count of samples it
    dropped (its status line's overruns): those never reached the USB line,
    so no seq gap shows them."""
    if stamp_unix_us is None or not stampable(stamp_unix_us) or not stampable(received_unix_us):
        return None
    return _fields(stamp_unix_us, received_unix_us, frame_id, SOURCE_DIRECT, 0, 0,
                   sample["report"], stream, sample["v"], sample["seq"],
                   min(max(int(lost), 0), U32_MAX), sample["status"], clock)


def imu_fields(report, values, unit):
    """What one direct-IMU sample puts in a sensor_msgs/Imu, or None if its
    report fills no Imu field (the magnetometer, anything unknown) or its
    values are not what that field needs.

    Returns {"field": name, "value": tuple}: a 3-vector (x, y, z) for
    linear_acceleration / angular_velocity, (x, y, z, w) for orientation.
    The BNO085 sends a quaternion as i, j, k, real, which is ROS's x, y, z,
    w in that order; it is passed on as scaled, not renormalised, so the
    Imu and the SensorSample carry the same numbers."""
    field = IMU_FIELDS.get(report)
    if field is None:
        return None
    name, want_unit = field
    if unit != want_unit:
        return None
    if name == "orientation":
        if len(values) < 4:
            return None
        return {"field": name, "value": tuple(float(v) for v in values[:4])}
    if len(values) < 3:
        return None
    return {"field": name, "value": tuple(float(v) for v in values[:3])}


def counters(text):
    """A status row's "key=value ..." counter text (protocol.counters_text,
    e.g. the master's "pc" and "data") back into a dict of ints. Anything
    that is not key=int is skipped rather than failing a diagnostic."""
    found = {}
    for item in (text or "").split():
        key, sep, value = item.partition("=")
        if not sep:
            continue
        try:
            found[key] = int(value)
        except ValueError:
            continue
    return found


# -- stream health ------------------------------------------------------------------------

class SeqTracker:
    """Sequence-number gaps on a counter that wraps at 2**bits.

    The step from one seq to the next, modulo the counter, is 1 for an
    unbroken stream and 1 + n for n lost in between. A step of more than
    half the counter is taken as going backwards instead -- a repeat, a
    reordering or the device restarting from 0 -- which is counted apart
    and never as a huge loss."""

    def __init__(self, bits):
        self.modulus = 1 << bits
        self.last = None
        self.gaps = 0        # times at least one seq was skipped
        self.missing = 0     # seqs skipped in all
        self.backwards = 0   # repeats, reorderings, restarts

    def add(self, seq):
        """Account for one seq; returns how many were skipped just before it."""
        last, self.last = self.last, seq
        if last is None:
            return 0
        step = (seq - last) % self.modulus
        if step == 1:
            return 0
        if step == 0 or step > self.modulus // 2:
            self.backwards += 1
            return 0
        self.gaps += 1
        self.missing += step - 1
        return step - 1


class StreamStats:
    """Rate, latency floor and stamp order of one stream, per diagnostics window.

    add() is called for every sample; roll(now) closes the window (about a
    second, at the diagnostics rate) and reports it. The latency floor is
    the smallest received - stamp in the window: the fastest any sample
    made it from acquisition to the host, which is the path's fixed delay
    plus any clock error, without the queueing every other sample adds. A
    stamp older than the stream's previous one is a backwards stamp: a
    clock step, a re-seed, or a fit that moved."""

    def __init__(self, now_us, seq_bits=None, lost_bits=None):
        self.seq = SeqTracker(seq_bits) if seq_bits else None
        self.lost_modulus = (1 << lost_bits) if lost_bits else None
        self.total = 0
        self.backwards_stamps = 0
        self.last_stamp_us = None
        self.lost = None              # the device's latest running count
        self.lost_growth = 0          # since the first sample, through wraps
        self._window_start_us = now_us
        self._window_samples = 0
        self._window_latency_min = None
        self._window_lost = 0
        self.last_window = None

    def add(self, stamp_us, received_us, seq=None, lost=None):
        self.total += 1
        self._window_samples += 1
        if self.last_stamp_us is not None and stamp_us < self.last_stamp_us:
            self.backwards_stamps += 1
        self.last_stamp_us = stamp_us if self.last_stamp_us is None else max(
            stamp_us, self.last_stamp_us)
        latency = received_us - stamp_us
        if self._window_latency_min is None or latency < self._window_latency_min:
            self._window_latency_min = latency
        if self.seq is not None and seq is not None:
            self.seq.add(seq)
        if lost is not None:
            if self.lost is not None:
                grew = lost - self.lost
                if self.lost_modulus is not None:
                    grew %= self.lost_modulus
                    # A counter that went back by a little is a reordered
                    # frame or a restarted device, not 65 000 losses.
                    if grew > self.lost_modulus // 2:
                        grew = 0
                elif grew < 0:
                    grew = 0
                self.lost_growth += grew
                self._window_lost += grew
            self.lost = lost

    def roll(self, now_us):
        """Close the window ending at now_us (host monotonic) and return its
        report; also kept as last_window."""
        elapsed_us = max(now_us - self._window_start_us, 1)
        window = {
            "samples": self.total,
            "window_samples": self._window_samples,
            "rate_hz": self._window_samples * 1e6 / elapsed_us,
            "latency_floor_us": self._window_latency_min,
            "backwards_stamps": self.backwards_stamps,
            "lost": self.lost,
            "lost_in_window": self._window_lost,
            "lost_growth": self.lost_growth,
        }
        if self.seq is not None:
            window.update(seq_gaps=self.seq.gaps, seq_missing=self.seq.missing,
                          seq_backwards=self.seq.backwards)
        self._window_start_us = now_us
        self._window_samples = 0
        self._window_latency_min = None
        self._window_lost = 0
        self.last_window = window
        return window


def text(value, digits=None):
    """A diagnostic KeyValue's text: '-' for unknown, floats to `digits`."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return ("%.*f" % (digits, value)) if digits is not None else repr(value)
    return str(value)

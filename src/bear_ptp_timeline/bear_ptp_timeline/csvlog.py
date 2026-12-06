"""The stitcher's CSV: one row per sample, in the order the timeline released them.

Pure python (no ROS) so the overlay script and the tests can read and write
it without a ROS install. Rows are built from anything with SensorSample's
attribute names, so a bear_ptp_msgs message and a test stand-in both work.
"""

import csv
import datetime as dt
import time

# stamp_unix_us is the acquisition time the sample carried, exact integer
# microseconds; stamp_utc is the same instant written out. received_unix_us
# is when its line's first byte reached the host that published it, and
# latency_us = received - stamp: the whole path from sensor to host. `late`
# is 1 for a sample released after something newer had already gone out.
CSV_FIELDS = ("stamp_unix_us", "stamp_utc", "stream", "source", "node", "report",
              "label", "unit", "v0", "v1", "v2", "v3", "received_unix_us",
              "latency_us", "late")
FLUSH_S = 1.0


def time_to_us(stamp):
    """builtin_interfaces/Time -> integer Unix microseconds, exactly."""
    return int(stamp.sec) * 1_000_000 + int(stamp.nanosec) // 1000


def us_to_time_fields(us):
    """Integer microseconds -> (sec, nanosec) for builtin_interfaces/Time."""
    us = int(us)
    return us // 1_000_000, (us % 1_000_000) * 1000


def utc_text(us):
    seconds, micros = divmod(int(us), 1_000_000)
    when = dt.datetime.fromtimestamp(seconds, tz=dt.timezone.utc).replace(microsecond=micros)
    return when.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def stream_id(source, node, report):
    return "%s:%d:%d" % (source, int(node), int(report))


# Edge streams: one sample per edge of a digital line, values[0] the level
# after it (1 = on). Bear_PTP's touch input (report 0x83, GP27, from a mesh
# node or the direct IMU: values [level, edge counter], unit "");
# camera_led_sync's Pi GPIO edges (values [1] or [0], on the camera host's
# clock); and gpio_edges' kernel-stamped edges of a Pi GPIO input (source
# "touch", report = the line: "touch:0:27"; values [level, edge counter],
# on the camera host's clock). Self-paced: nothing for minutes, then a few
# in a second. These helpers are shared by the merger, the plots and
# camera_review.
EDGE_REPORT = 0x83
LED_SYNC_STREAM = "led_sync:0:0"
# gpio_edges' default source: every stream of it is an edge stream, whatever
# its report (the GPIO line). A gpio_edges given another `source` is not
# recognised here (camera_review still reads it when named with --edges).
GPIO_EDGES_SOURCE = "touch"


def split_stream_id(stream):
    """(source, node, report) of "source:node:report"; (stream, None, None)
    for an id not of that form. The source may itself hold colons."""
    parts = str(stream).rsplit(":", 2)
    if len(parts) == 3:
        try:
            return parts[0], int(parts[1]), int(parts[2])
        except ValueError:
            pass
    return str(stream), None, None


def is_edge_stream(stream):
    """True for a touch-edge stream (any source, report 0x83), led_sync's,
    or gpio_edges' (source "touch", any report)."""
    source, _, report = split_stream_id(stream)
    return stream == LED_SYNC_STREAM or (report is not None and (
        report == EDGE_REPORT or source == GPIO_EDGES_SOURCE))


def device_of(stream):
    """"source:node": the device whose ring and link a stream's samples
    share with its other streams (the id itself when not source:node:report)."""
    source, node, report = split_stream_id(stream)
    return stream if report is None else "%s:%d" % (source, node)


def row_for(stamp_us, stream, sample, late):
    values = list(sample.values)[:4]
    received = time_to_us(sample.received)
    row = {
        "stamp_unix_us": stamp_us,
        "stamp_utc": utc_text(stamp_us),
        "stream": stream,
        "source": sample.source,
        "node": sample.node,
        "report": sample.report,
        "label": sample.label,
        "unit": sample.unit,
        # An unset `received` (0) means the publisher did not say: blank,
        # not a latency of 56 years.
        "received_unix_us": received if received else "",
        "latency_us": received - stamp_us if received else "",
        "late": 1 if late else 0,
    }
    for i in range(4):
        row["v%d" % i] = repr(float(values[i])) if i < len(values) else ""
    return row


class TimelineCsv:
    """Appends rows and flushes about once a second, so a crash or a kill
    loses at most a second of rows without a write call per sample."""

    def __init__(self, path, flush_s=FLUSH_S, clock=time.monotonic):
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self._flush_s = flush_s
        self._clock = clock
        self._last_flush = clock()
        self.rows = 0

    def write(self, stamp_us, stream, sample, late=False):
        self._writer.writerow(row_for(stamp_us, stream, sample, late))
        self.rows += 1
        self.maybe_flush()

    def maybe_flush(self):
        now = self._clock()
        if now - self._last_flush >= self._flush_s:
            self._file.flush()
            self._last_flush = now

    def close(self):
        if not self._file.closed:
            self._file.flush()
            self._file.close()


def read_rows(path):
    """Yield each CSV row as a dict with the integer columns converted."""
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                row["stamp_unix_us"] = int(row["stamp_unix_us"])
            except (KeyError, TypeError, ValueError):
                continue
            row["values"] = [float(row[k]) for k in ("v0", "v1", "v2", "v3")
                             if row.get(k) not in (None, "")]
            row["late"] = row.get("late") == "1"
            yield row

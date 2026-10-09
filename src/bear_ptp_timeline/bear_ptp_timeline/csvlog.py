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

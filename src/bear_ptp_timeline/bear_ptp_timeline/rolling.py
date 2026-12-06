"""What the live plot draws: the last few seconds of each stream, by stamp.

Pure python (no ROS) so the tests can drive it without a ROS install.

Every sample is placed by its stamp, the acquisition time on the clock of
the host that published it, never by when it arrived here. On one host
that is the shared clock. With publishers on two hosts, each stream sits
on its own host's clock, and any offset between those clocks shows as a
shift between the streams' copies of the same shake (and, for bolted
accelerometers, as the stitcher's lag).

`age` is arrival on THIS host's realtime clock minus the stamp. For a
stream published here it is the sensor-to-host latency (a few ms). For a
stream published on another host it is that latency, plus the network,
plus (this host's clock - the other host's clock): a coarse, live view of
how far apart the two hosts' clocks are, which the stitcher's lag then
measures precisely.

Edge streams (Bear_PTP's touch input, report 0x83, values [level,
counter]; camera_led_sync's led_sync:0:0, values [1] or [0]) are kept apart:
their level is not an acceleration, but the instant of each edge is what a
camera check lines frames up against, so the plot draws each one as a
vertical marker across the |a| panel.
"""

import math
from collections import deque

from .csvlog import is_edge_stream

ACCEL_UNIT = "m/s^2"
AGE_SAMPLES = 256         # arrivals the median age is taken over, per stream
# Caps in count, so a misconfigured fast stream cannot grow without bound
# (2 kHz for the whole window is far above any sensor here).
MAX_RATE_HZ = 2_000
MAX_LAG_POINTS = 10_000
# Edges kept per edge stream: far above a hand on a touch pad (or a 2 Hz LED)
# over any sensible window; a line chattering at kHz is capped, not hoarded.
MAX_EDGES = 2_000
# "Now" going back further than this between two snapshots is this host's
# clock stepping back: what was drawn would sit in the future until the
# clock caught up again, squeezing the live data into a corner.
STEP_BACK_US = 1_000_000


def magnitude(values):
    """|a| of the first three values, as the stitcher and overlay compare."""
    return math.sqrt(sum(v * v for v in list(values)[:3]))


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


class RollingStreams:
    """Per stream: (stamp_us, |a|) over the last window_s, and recent ages;
    per edge stream (unless edges=False): (stamp_us, level) of its edges;
    per compared stream: the stitcher's lag estimates over lag_history_s."""

    def __init__(self, window_s=10.0, lag_history_s=300.0, edges=True):
        if window_s <= 0 or lag_history_s <= 0:
            raise ValueError("window_s and lag_history_s must be positive")
        self.window_us = int(window_s * 1e6)
        self.lag_history_us = int(lag_history_s * 1e6)
        self._cap = max(1000, int(MAX_RATE_HZ * (window_s + 1)))
        self.samples = {}         # stream -> deque[(stamp_us, |a|)]
        self.show_edges = bool(edges)
        self.edges = {}           # edge stream -> deque[(stamp_us, level 0/1)]
        self.ages = {}            # stream -> deque[arrival - stamp, us]
        self.lags = {}            # other -> deque[(end_us, lag_us, correlation)]
        self.latest_lag = {}      # other -> (lag_us, correlation, valid)
        self.skipped = 0          # samples that are not acceleration, or unstamped
        self.clock_steps = 0      # backward steps of this host's clock, buffers cleared
        self._last_now_us = None

    def add_sample(self, stream, stamp_us, unit, values, arrived_us):
        """One sample. An edge of an edge stream is kept as (stamp, level);
        otherwise False (and counted) for anything but an accelerometer with
        a stamp: |a| of anything else means nothing on a shared axis."""
        if self.show_edges and stamp_us > 0 and len(values) >= 1 and is_edge_stream(stream):
            buf = self.edges.get(stream)
            if buf is None:
                buf = self.edges[stream] = deque(maxlen=MAX_EDGES)
            buf.append((int(stamp_us), 1 if float(values[0]) > 0.5 else 0))
            return True
        if stamp_us <= 0 or unit != ACCEL_UNIT or len(values) < 3:
            self.skipped += 1
            return False
        buf = self.samples.get(stream)
        if buf is None:
            buf = self.samples[stream] = deque(maxlen=self._cap)
            self.ages[stream] = deque(maxlen=AGE_SAMPLES)
        buf.append((int(stamp_us), magnitude(values)))
        self.ages[stream].append(int(arrived_us) - int(stamp_us))
        return True

    def add_alignment(self, other, end_us, lag_us, correlation, valid):
        """One AlignmentEstimate. Only valid ones are plotted; the latest of
        each, valid or not, is kept for the legend."""
        self.latest_lag[other] = (float(lag_us), float(correlation), bool(valid))
        if not valid:
            return
        buf = self.lags.get(other)
        if buf is None:
            buf = self.lags[other] = deque(maxlen=MAX_LAG_POINTS)
        buf.append((int(end_us), float(lag_us), float(correlation)))

    def snapshot(self, now_us):
        """What to draw at now_us, trimmed to the windows.

        now_us: the instant every relative time is measured from;
        streams: stream -> (seconds relative to now_us, |a|, median age in
        ms or None), in stamp order; edges: edge stream -> (seconds
        relative to now_us, levels after each edge), in stamp order; lags:
        other -> (seconds relative to now_us, lag_us), oldest first. A
        backward step of now_us by more than STEP_BACK_US clears the
        buffers first.
        """
        now_us = int(now_us)
        if self._last_now_us is not None and now_us < self._last_now_us - STEP_BACK_US:
            self.clock_steps += 1
            for buffers in (self.samples, self.ages, self.lags, self.edges):
                for buf in buffers.values():
                    buf.clear()
        self._last_now_us = now_us
        streams = {}
        for stream, buf in self.samples.items():
            # Trim what fell out of the window (stamps arrive nearly in order;
            # a late one is dropped at the next trim that reaches it).
            while buf and buf[0][0] < now_us - self.window_us:
                buf.popleft()
            points = sorted(p for p in buf if p[0] >= now_us - self.window_us)
            # A stream with nothing in the window has stopped: its last ages
            # are not a live reading any more.
            age = median(self.ages[stream]) if points else None
            streams[stream] = ([(t - now_us) / 1e6 for t, _ in points],
                               [v for _, v in points],
                               None if age is None else age / 1e3)
        edges = {}
        for stream, buf in self.edges.items():
            while buf and buf[0][0] < now_us - self.window_us:
                buf.popleft()
            points = sorted(p for p in buf if p[0] >= now_us - self.window_us)
            edges[stream] = ([(t - now_us) / 1e6 for t, _ in points], [v for _, v in points])
        lags = {}
        for other, buf in self.lags.items():
            while buf and buf[0][0] < now_us - self.lag_history_us:
                buf.popleft()
            lags[other] = ([(t - now_us) / 1e6 for t, _, _ in buf], [lag for _, lag, _ in buf])
        return {"now_us": now_us, "streams": streams, "edges": edges, "lags": lags,
                "latest_lag": dict(self.latest_lag)}

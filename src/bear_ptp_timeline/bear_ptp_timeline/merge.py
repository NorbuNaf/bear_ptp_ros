"""Put samples from several streams back into acquisition order.

Every sample arrives stamped with the instant it was ACQUIRED on the shared
clock, but the streams reach the host along different paths: a mesh frame
crosses the radio, the master and USB (a few ms), a direct IMU sample only
USB (about 2 ms), and either can stall for a while when a link retries. So
arrival order is not acquisition order, and a consumer that wants one
timeline has to hold samples back until nothing older can still turn up.

TimelineMerger decides that from the stamps alone. Each stream's newest
stamp says "this stream has delivered everything up to here", because a
device prints its samples in the order it took them; the minimum of those
over the streams still talking (the watermark) is a point no stream can
deliver anything older than, so everything at or before it is released, in
stamp order. Two limits keep it moving when a stream misbehaves:

- a stream not heard from for source_timeout_us stops holding the
  watermark back, so a board that was unplugged does not freeze everything;
- a sample older than now - max_delay_us is released regardless, so a slow
  stream costs every stream at most max_delay_us of latency.

The second limit means a slow stream's samples can turn up after newer ones
were already released. They are not dropped: they are released at once,
counted and flagged as late, and the order is only broken across that one
boundary. Arrival time is used only to judge whether a stream is still
talking and whether a stamp is believable, never to order or place a
sample.

A stream's newest stamp only ever rises, so one bad stamp would decide its
place in the watermark for as long as the error lasts. Two guards, both
judged against the sample's own arrival time:

- a stamp more than max_future_us AFTER its arrival cannot be an
  acquisition time (nothing arrives before it is acquired): a bad fit
  point, a corrupted t_us, a host clock stepped back. It would lift the
  stream's newest stamp into the future, the stream would stop holding
  the watermark back, and its real samples would go out late until real
  time caught up -- seconds to hours. It is dropped and counted (`future`).
- a stamp more than max_past_us BEFORE its arrival is from a stream whose
  clock is far behind (an unseeded board, a stale backlog). Holding the
  watermark at it would make every other stream wait max_delay_us. It is
  released at once, flagged late and counted (`stale`), and does not count
  as the stream talking.

And a stream that was silent for source_timeout_us starts its newest stamp
afresh from its next sample, so a clock that moved back while it was
silent does not keep it out of the watermark.

Pure python (no ROS) so it can be unit tested and reused offline.
"""

import heapq
import itertools

# A stream whose stamps run far ahead of `now` (an unseeded mesh, a wrong
# host clock) would never be released by max_delay; this bounds what such
# a stream can pile up: past it the oldest pending samples are released.
DEFAULT_MAX_PENDING = 200_000

# The stitcher's defaults, here so they can be tested without ROS.
#
# max_delay and source_timeout are set by the longest silence a healthy
# stream has. Every seed of the Bear_PTP master (every reseed_s, 60 s by
# default, and on host clock steps) announces a RECAL, and every child then
# holds its data for the whole RECAL window, 1 s (BEAR_PTP_RECAL_WINDOW_US),
# sending its backlog afterwards. With a shorter max_delay or
# source_timeout the direct IMU's samples are released past the mesh's
# during that second and the mesh backlog goes out late, out of order, every
# minute. 1.5 s / 2.0 s ride it out. The cost is only paid while a stream is
# silent: in steady flow a sample waits for the slowest stream's newest
# stamp (a few ms), not for max_delay; during a halt the other streams wait
# up to ~1 s, and a board that is unplugged costs the rest 1.5-2 s once.
DEFAULT_MAX_DELAY_S = 1.5
DEFAULT_SOURCE_TIMEOUT_S = 2.0
DEFAULT_MAX_FUTURE_S = 5.0
DEFAULT_MAX_PAST_S = 5.0


class Released(tuple):
    """One released sample: unpacks as (stamp_us, stream_id, item), with
    `.late` True when it was older than something already released."""

    def __new__(cls, stamp_us, stream_id, item, late=False):
        self = super().__new__(cls, (stamp_us, stream_id, item))
        self.late = late
        return self

    @property
    def stamp_us(self):
        return self[0]

    @property
    def stream_id(self):
        return self[1]

    @property
    def item(self):
        return self[2]


class _Stream:
    __slots__ = ("latest_stamp_us", "last_arrival_us", "pushed", "released", "late",
                 "future", "stale")

    def __init__(self):
        self.latest_stamp_us = None
        self.last_arrival_us = None
        self.pushed = 0
        self.released = 0
        self.late = 0
        self.future = 0   # dropped: stamped after it arrived by more than max_future_us
        self.stale = 0    # released at once: stamped before it arrived by more than max_past_us


class TimelineMerger:
    """max_future_us / max_past_us: None turns that guard off (see the
    module docstring); max_past_us must exceed max_delay_us, or samples
    max_delay would hold in order would be flagged stale instead."""

    def __init__(self, max_delay_us, source_timeout_us, max_pending=DEFAULT_MAX_PENDING,
                 max_future_us=None, max_past_us=None):
        self.max_delay_us = int(max_delay_us)
        self.source_timeout_us = int(source_timeout_us)
        self.max_pending = int(max_pending)
        self.max_future_us = None if max_future_us is None else int(max_future_us)
        self.max_past_us = None if max_past_us is None else int(max_past_us)
        if self.max_past_us is not None and self.max_past_us <= self.max_delay_us:
            raise ValueError("max_past_us (%d) must exceed max_delay_us (%d)" % (
                self.max_past_us, self.max_delay_us))
        self.future = 0
        self.stale = 0
        # Heap of (stamp_us, arrival counter, stream_id, item): the counter
        # breaks ties so samples with equal stamps leave in the order they
        # were pushed, and the items themselves are never compared.
        self._heap = []
        self._order = itertools.count()
        self._late = []
        self._streams = {}
        self.last_released_us = None
        self.released = 0
        self.late = 0
        self.forced = 0  # released by max_delay or max_pending, not the watermark

    def push(self, stream_id, stamp_us, item, arrival_us):
        """Queue one sample. stamp_us is its acquisition time; arrival_us
        is when the host got it, used only to tell whether the stream is
        still active and whether the stamp is believable. False if the
        sample was dropped (stamped too far after its arrival)."""
        stamp_us = int(stamp_us)
        arrival_us = int(arrival_us)
        stream = self._streams.get(stream_id)
        if stream is None:
            stream = self._streams[stream_id] = _Stream()
        stream.pushed += 1
        if self.max_future_us is not None and stamp_us > arrival_us + self.max_future_us:
            # Not an acquisition time: kept out of everything.
            stream.future += 1
            self.future += 1
            return False
        if self.max_past_us is not None and stamp_us < arrival_us - self.max_past_us:
            # Far behind: out at once, flagged, without holding anyone back.
            stream.stale += 1
            stream.late += 1
            self.stale += 1
            self.late += 1
            self._late.append((stamp_us, next(self._order), stream_id, item))
            return True
        silent = (stream.last_arrival_us is None
                  or arrival_us - stream.last_arrival_us > self.source_timeout_us)
        stream.last_arrival_us = arrival_us
        if silent or stamp_us > stream.latest_stamp_us:
            # After a silence the newest stamp starts afresh: the stream's
            # clock may have moved back meanwhile.
            stream.latest_stamp_us = stamp_us
        if self.last_released_us is not None and stamp_us < self.last_released_us:
            # Something newer already went out: holding this back cannot
            # restore the order, so it goes out on the next pop, flagged.
            stream.late += 1
            self.late += 1
            self._late.append((stamp_us, next(self._order), stream_id, item))
            return True
        heapq.heappush(self._heap, (stamp_us, next(self._order), stream_id, item))
        return True

    def watermark(self, now_us):
        """Min over active streams of their newest stamp; None when no
        stream has been heard from within source_timeout_us."""
        mark = None
        for stream in self._streams.values():
            if stream.last_arrival_us is None or stream.latest_stamp_us is None:
                continue
            if now_us - stream.last_arrival_us > self.source_timeout_us:
                continue
            if mark is None or stream.latest_stamp_us < mark:
                mark = stream.latest_stamp_us
        return mark

    def pop_ready(self, now_us):
        """Release everything that can no longer be overtaken, oldest first.

        Late samples come first: each is older than the last stamp already
        released, so putting them ahead of this batch keeps the batch itself
        in non-decreasing stamp order."""
        now_us = int(now_us)
        out = []
        if self._late:
            self._late.sort()
            for stamp_us, _, stream_id, item in self._late:
                out.append(Released(stamp_us, stream_id, item, late=True))
                self._streams[stream_id].released += 1
            self._late.clear()
        mark = self.watermark(now_us)
        deadline = now_us - self.max_delay_us
        heap = self._heap
        while heap:
            stamp_us = heap[0][0]
            if mark is not None and stamp_us <= mark:
                pass
            elif stamp_us < deadline or len(heap) > self.max_pending:
                self.forced += 1
            else:
                break
            stamp_us, _, stream_id, item = heapq.heappop(heap)
            out.append(Released(stamp_us, stream_id, item))
            self._streams[stream_id].released += 1
            self.last_released_us = stamp_us
        self.released += len(out)
        return out

    def flush(self):
        """Release everything still held, in order (at shutdown)."""
        out = self.pop_ready(0)
        while self._heap:
            stamp_us, _, stream_id, item = heapq.heappop(self._heap)
            out.append(Released(stamp_us, stream_id, item))
            self._streams[stream_id].released += 1
            self.last_released_us = stamp_us
            self.released += 1
        return out

    def pending(self):
        return len(self._heap) + len(self._late)

    def stream_ids(self):
        return list(self._streams)

    def stream_stats(self, now_us=None):
        """Per stream: pushed, released and late counts, newest stamp and,
        given now_us, whether it is still holding the watermark."""
        stats = {}
        for stream_id, s in self._streams.items():
            row = {"pushed": s.pushed, "released": s.released, "late": s.late,
                   "future": s.future, "stale": s.stale,
                   "latest_stamp_us": s.latest_stamp_us}
            if now_us is not None:
                row["active"] = (s.last_arrival_us is not None
                                 and now_us - s.last_arrival_us <= self.source_timeout_us)
            stats[stream_id] = row
        return stats

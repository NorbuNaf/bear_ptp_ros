"""One clean ON and OFF per touch from a glitchy GPIO input's kernel edge events. No ROS.

Why: on the bench (2026-12-05) the TTP223 touch line on the Pi's GPIO27 is
high while touched but dips low for a few microseconds about every 2.4 ms
(~410 Hz). The kernel stamps each dip's edge in the hard interrupt, but
names it (RISING/FALLING) from the level its threaded handler reads later,
by which time the dip is over: almost every dip comes out as a RISING event
(one 4.6 s touch: 1878 "rising", 3 "falling"; every 6-8 events two arrive
~6 us apart, the dip's two edges handled separately). A real release ends
the burst with a falling event, then silence, and the line reads inactive.

EdgeDeglitcher turns such a stream into one ON per touch, stamped with the
touch's first kernel event, and one OFF, stamped with the burst's last
falling event (the true release), using only what the kernel gives:

- It tracks a debounced state, starting from the line's level at open.
- While inactive, the first event saying active (id RISING: the level the
  kernel read) is the press: ON, with that event's stamp, precise (status
  0). A falling event while inactive is a glitch (counted, not published).
  When events were lost since the last OFF (a gap in line_seqno: the
  kernel's buffer was full and dropped the oldest, maybe the press itself)
  the ON goes out imprecise (status 1).
- While active, every event is a glitch (counted, not published). The OFF
  candidate is the latest falling event (if there is none, the latest
  event).
- poll(now, line_active): when no event has come for hold_us and the line
  reads inactive, OFF, stamped with the candidate. It is precise only when
  the candidate is a falling event and the burst's last event (a falling
  event followed by risings is not proven to be the release); otherwise
  (no falling event at all, or risings after it) status 1, which
  camera_led_calib ignores. A line that still reads active after hold_us
  of silence is held (a clean line sends nothing while held): no OFF.
- feed() also closes a touch on the events' own stamps: a falling event
  followed, with no seqno gap, by the next event hold_us or more later
  proves the line sat inactive that long (any change would have made an
  event). That is what keeps two touches apart in a backlog read at once,
  and in recorded edges (collapse_recorded).

hold_us 0 passes every event through unchanged (ON for rising, OFF for
falling, status 0). Edges are FilteredEdge tuples; a caller numbers them.
"""

import collections

STATUS_PRECISE = 0
STATUS_IMPRECISE = 1

# One output edge: the kernel stamp it carries (ns), whether it is ON
# (rising: touched), its status (0 precise, 1 imprecise), and the
# line_seqno of the kernel event whose stamp it carries (None if unknown).
FilteredEdge = collections.namedtuple("FilteredEdge", "timestamp_ns rising status line_seqno")


class EdgeDeglitcher:
    """feed(ts_ns, rising, line_seqno) for each kernel event, in order;
    poll(now_ns, line_active) when no event came for a while (now_ns on
    the events' clock); each returns the list of FilteredEdges to publish.

    Counters (read freely): raw_events, rising_events, falling_events,
    glitches (events whose stamp no edge carries: suppressed), lost (events missing from line_seqno
    gaps), on, off, imprecise_on, imprecise_off."""

    def __init__(self, hold_us=20_000, active=False):
        if int(hold_us) < 0:
            raise ValueError("hold_us must be >= 0, not %r" % (hold_us,))
        self.hold_us = int(hold_us)
        self.hold_ns = self.hold_us * 1000
        self.active = bool(active)     # the debounced state
        self.last_ts = None            # the last event's stamp
        self.last_falling = False      # the last event was a falling one
        self.last_seqno = None
        # The touch in progress (active): the OFF candidate.
        self._off_ts = None            # the latest falling event's stamp
        self._off_seqno = None
        self._last_seqno_in_burst = None
        self._burst_glitches = 0       # events since the ON
        self._gap_while_off = False    # events lost since the last OFF: the press may be one
        self.raw_events = 0
        self.rising_events = 0
        self.falling_events = 0
        self.glitches = 0
        self.lost = 0
        self.on = 0
        self.off = 0
        self.imprecise_on = 0
        self.imprecise_off = 0

    @property
    def raw(self):
        """True when every event passes through (hold_us 0)."""
        return self.hold_ns == 0

    def off_due_ns(self):
        """When (on the events' clock) a poll may next give an OFF: the last
        event's stamp + hold, while active; None while inactive."""
        if not self.active or self.raw or self.last_ts is None:
            return None
        return self.last_ts + self.hold_ns

    def feed(self, ts_ns, rising, line_seqno=None):
        """One kernel event: its stamp (ns), its id (True RISING: the level
        the kernel read is active) and line_seqno (None if unknown)."""
        ts_ns = int(ts_ns)
        rising = bool(rising)
        gap = False
        if line_seqno is not None:
            line_seqno = int(line_seqno)
            if self.last_seqno is not None and line_seqno > self.last_seqno + 1:
                self.lost += line_seqno - self.last_seqno - 1
                gap = True
        self.raw_events += 1
        if rising:
            self.rising_events += 1
        else:
            self.falling_events += 1
        out = []
        if self.raw:
            out.append(self._emit(ts_ns, rising, STATUS_PRECISE, line_seqno))
            self.active = rising
        else:
            if (self.active and self.last_falling and not gap and self.last_ts is not None
                    and ts_ns - self.last_ts >= self.hold_ns):
                # The burst's last event was falling and nothing changed for
                # hold: the line sat released. Close that touch first.
                out.extend(self._close())
            if gap and not self.active:
                self._gap_while_off = True
            if not self.active and rising:
                self.active = True
                self._off_ts = self._off_seqno = None
                self._burst_glitches = 0
                status = STATUS_IMPRECISE if self._gap_while_off else STATUS_PRECISE
                self._gap_while_off = False
                out.append(self._emit(ts_ns, True, status, line_seqno))
            else:
                self.glitches += 1
                self._burst_glitches += 1
                if self.active and not rising:
                    self._off_ts, self._off_seqno = ts_ns, line_seqno
            self._last_seqno_in_burst = line_seqno
        self.last_ts = ts_ns
        self.last_falling = not rising
        if line_seqno is not None:
            self.last_seqno = line_seqno
        return out

    def poll(self, now_ns, line_active):
        """No event since the last feed() until now_ns (the events' clock),
        and the line reads line_active now (a GET_VALUES read; None =
        unreadable): the OFF, once hold_us has passed with the line
        inactive."""
        if self.raw or not self.active or line_active is None or line_active:
            return []
        if self.last_ts is None:
            # Active at open, no event since, and now inactive: the line
            # changed without an edge the kernel queued (or during the
            # request). Nothing to stamp an OFF with: follow it silently.
            self.active = False
            return []
        if int(now_ns) - self.last_ts < self.hold_ns:
            return []
        return self._close()

    def _close(self):
        """The OFF of the touch in progress."""
        if self._off_ts is not None:
            ts, seqno = self._off_ts, self._off_seqno
            # Precise only when that falling event ended the burst.
            status = STATUS_PRECISE if self.last_falling else STATUS_IMPRECISE
            self.glitches -= 1          # its stamp goes out: not a glitch after all
        else:
            ts, seqno, status = self.last_ts, self._last_seqno_in_burst, STATUS_IMPRECISE
            if self._burst_glitches:
                self.glitches -= 1      # the last event's stamp goes out
        self.active = False
        self._off_ts = self._off_seqno = None
        return [self._emit(ts, False, status, seqno)]

    def _emit(self, ts, rising, status, seqno):
        if rising:
            self.on += 1
            self.imprecise_on += status != STATUS_PRECISE
        else:
            self.off += 1
            self.imprecise_off += status != STATUS_PRECISE
        return FilteredEdge(ts, rising, status, seqno)


def collapse_recorded(edges, hold_us=20_000, active=False):
    """The FilteredEdges for recorded raw edges, offline: edges is a list of
    (ts_ns, rising) or (ts_ns, rising, line_seqno), in the order the kernel
    queued them (e.g. an old /touch/edges recording: header.stamp,
    values[0] > 0.5, values[1]). The line is assumed to start `active` and
    to read inactive whenever hold_us passed without an event (as the live
    node's GET_VALUES read finds it on the bench line, whose dips make an
    event every ~2.4 ms while it is held), so each burst ends with its OFF
    as the live filter's poll() gives it, including one with no closing
    falling event (imprecise), and so does a touch still in progress at the
    end of the recording. Across a line_seqno gap (events lost) no silence
    is proven and nothing is closed, as live."""
    deglitcher = EdgeDeglitcher(hold_us, active=active)
    out = []
    for edge in edges:
        ts_ns, rising = int(edge[0]), edge[1]
        seqno = edge[2] if len(edge) > 2 else None
        d = deglitcher
        gap = (seqno is not None and d.last_seqno is not None
               and int(seqno) > d.last_seqno + 1)
        if d.active and d.last_ts is not None and not gap and ts_ns - d.last_ts >= d.hold_ns:
            # hold_us of silence before this event: the live poll's OFF.
            out.extend(d.poll(d.last_ts + d.hold_ns, False))
        out.extend(deglitcher.feed(ts_ns, rising, seqno))
    if deglitcher.last_ts is not None:
        out.extend(deglitcher.poll(deglitcher.last_ts + deglitcher.hold_ns, False))
    return out

"""deglitch.EdgeDeglitcher and collapse_recorded on synthetic kernel event streams. No ROS.

The streams copy the bench (2026-12-05): a TTP223 line on the Pi's GPIO27
that dips for a few us every ~2.4 ms while held, which the kernel reports
almost always as RISING events (two ~6 us apart every 6-8 events), with a
falling event at the release.
"""

import random

import pytest

from bear_ptp_camera.deglitch import (STATUS_IMPRECISE, STATUS_PRECISE, EdgeDeglitcher,
                                      FilteredEdge, collapse_recorded)

T0 = 1_794_000_000_000_000_000      # ns on CLOCK_REALTIME
MS = 1_000_000
US = 1_000
HOLD_US = 20_000


class Stream:
    """Kernel events (ts_ns, rising, line_seqno), numbered on."""

    def __init__(self, seqno=0):
        self.events = []
        self.seqno = seqno

    def add(self, ts, rising, skip=0):
        self.seqno += 1 + skip
        self.events.append((int(ts), bool(rising), self.seqno))
        return self

    def glitchy_touch(self, press, length, seed=1, period=2_440 * US, falling_inside=3):
        """A press (rising), dips every ~period reported as rising (two 6 us
        apart every 6-8), a few falling ids among them, then the release (a
        falling event). Returns the release's stamp."""
        rng = random.Random(seed)
        self.add(press, True)
        t = press + period
        n = 0
        next_double = rng.randint(6, 8)
        inside = set(rng.sample(range(50, 1000), falling_inside)) if falling_inside else set()
        release = press + length
        while t < release - 100 * US:
            n += 1
            self.add(t, n not in inside)
            if n == next_double:
                self.add(t + 6 * US, True)
                next_double = n + rng.randint(6, 8)
            t += period + rng.randint(-20, 20) * US
        self.add(release, False)
        return release


def run(events, hold_us=HOLD_US, polls=(), active=False):
    """Feed events in order; polls: (after_event_index, now_ns, line_active)."""
    d = EdgeDeglitcher(hold_us, active=active)
    out = []
    by_index = {}
    for index, now, line_active in polls:
        by_index.setdefault(index, []).append((now, line_active))
    for i, (ts, rising, seqno) in enumerate(events):
        out += d.feed(ts, rising, seqno)
        for now, line_active in by_index.get(i, ()):
            out += d.poll(now, line_active)
    return d, out


def test_a_clean_press_and_release():
    s = Stream().add(T0, True).add(T0 + 400 * MS, False)
    d, out = run(s.events, polls=[(0, T0 + 100 * MS, True), (1, T0 + 410 * MS, False),
                                  (1, T0 + 420 * MS, False), (1, T0 + 500 * MS, False)])
    assert out == [FilteredEdge(T0, True, STATUS_PRECISE, 1),
                   FilteredEdge(T0 + 400 * MS, False, STATUS_PRECISE, 2)]
    assert (d.on, d.off, d.glitches, d.raw_events, d.active) == (1, 1, 0, 2, False)


def test_a_long_glitchy_press_gives_one_on_and_one_off():
    s = Stream()
    release = s.glitchy_touch(T0, 4_600 * MS)
    assert len(s.events) > 1800
    risings = sum(1 for e in s.events if e[1])
    assert risings > 1800 and len(s.events) - risings == 4      # 3 inside + the release
    # Polled after each event as a live reader would (never hold_us of
    # silence inside the burst, the line reads active there), then after it.
    d = EdgeDeglitcher(HOLD_US)
    out = []
    for ts, rising, seqno in s.events:
        out += d.feed(ts, rising, seqno)
        out += d.poll(ts + 1 * MS, True)
    assert out == [FilteredEdge(T0, True, STATUS_PRECISE, 1)]
    assert d.poll(release + 19 * MS, False) == []                # not yet hold_us
    out += d.poll(release + 20 * MS, False)
    assert out == [FilteredEdge(T0, True, STATUS_PRECISE, 1),
                   FilteredEdge(release, False, STATUS_PRECISE, len(s.events))]
    assert d.glitches == len(s.events) - 2 and d.imprecise_off == 0     # all but ON and OFF


def test_a_20_ms_touch():
    s = Stream().add(T0, True)
    for k in range(1, 8):
        s.add(T0 + k * 2_440 * US, True)
    s.add(T0 + 20 * MS, False)
    out = collapse_recorded(s.events, HOLD_US)
    assert out == [FilteredEdge(T0, True, STATUS_PRECISE, 1),
                   FilteredEdge(T0 + 20 * MS, False, STATUS_PRECISE, 9)]


def test_two_touches_300_ms_apart_live_and_read_at_once():
    s = Stream()
    r1 = s.glitchy_touch(T0, 500 * MS, seed=2, falling_inside=0)
    n1 = s.seqno
    p2 = r1 + 300 * MS
    r2 = s.glitchy_touch(p2, 250 * MS, seed=3, falling_inside=0)
    expected = [FilteredEdge(T0, True, 0, 1), FilteredEdge(r1, False, 0, n1),
                FilteredEdge(p2, True, 0, n1 + 1), FilteredEdge(r2, False, 0, s.seqno)]
    # Live: polled once hold_us passed after each release.
    d, out = run(s.events, polls=[(n1 - 1, r1 + 25 * MS, False),
                                  (len(s.events) - 1, r2 + 25 * MS, False)])
    assert out == expected
    # A backlog read in one go, never polled between: the stamps alone
    # (a falling event, then 300 ms with no event) split the touches.
    d, out = run(s.events)
    assert out == expected[:3]
    assert d.poll(r2 + 25 * MS, False) == expected[3:]
    assert collapse_recorded([e[:2] for e in s.events], HOLD_US) == [
        e._replace(line_seqno=None) for e in expected]


def test_a_release_without_a_falling_event_goes_out_imprecise():
    s = Stream().add(T0, True)
    for k in range(1, 20):
        s.add(T0 + k * 2_440 * US, True)
    last = s.events[-1][0]
    d, out = run(s.events, polls=[(19, last + 25 * MS, False)])
    assert out == [FilteredEdge(T0, True, STATUS_PRECISE, 1),
                   FilteredEdge(last, False, STATUS_IMPRECISE, 20)]
    assert d.imprecise_off == 1


def test_a_falling_event_then_risings_is_not_proven_the_release():
    s = Stream().add(T0, True).add(T0 + 5 * MS, False).add(T0 + 7 * MS, True)
    d, out = run(s.events, polls=[(2, T0 + 40 * MS, False)])
    assert out[1] == FilteredEdge(T0 + 5 * MS, False, STATUS_IMPRECISE, 2)


def test_a_line_still_active_after_the_hold_stays_on():
    s = Stream().add(T0, True).add(T0 + 3 * MS, True)
    d, out = run(s.events, polls=[(1, T0 + 50 * MS, True), (1, T0 + 2_000 * MS, True)])
    assert out == [FilteredEdge(T0, True, STATUS_PRECISE, 1)] and d.active
    # An unreadable line: no decision either.
    assert d.poll(T0 + 3_000 * MS, None) == [] and d.active
    # The release comes later, as an event.
    assert d.feed(T0 + 3_100 * MS, False, 3) == []
    assert d.poll(T0 + 3_130 * MS, False) == [FilteredEdge(T0 + 3_100 * MS, False, 0, 3)]


def test_on_while_on_is_never_published_twice():
    s = Stream().add(T0, True).add(T0 + 1 * MS, True).add(T0 + 500 * MS, True)
    d, out = run(s.events)
    assert out == [FilteredEdge(T0, True, 0, 1)] and d.glitches == 2


def test_a_seqno_gap_while_inactive_still_gives_one_on():
    # The press and the first dips were dropped from a full kernel buffer.
    s = Stream().add(T0, True).add(T0 + 100 * MS, False)
    s.add(T0 + 600 * MS, True, skip=40).add(T0 + 602 * MS, True).add(T0 + 700 * MS, False)
    d, out = run(s.events, polls=[(1, T0 + 130 * MS, False), (4, T0 + 730 * MS, False)])
    assert [(e.rising, e.status) for e in out] == [
        (True, 0), (False, 0), (True, STATUS_IMPRECISE), (False, 0)]
    assert out[2].timestamp_ns == T0 + 600 * MS
    assert d.lost == 40 and d.on == 2 and d.imprecise_on == 1


def test_a_seqno_gap_inside_a_burst_does_not_split_it():
    # Events lost between a falling event and the next: no proof of silence.
    s = Stream().add(T0, True).add(T0 + 5 * MS, False).add(T0 + 90 * MS, True, skip=30)
    d, out = run(s.events)
    assert out == [FilteredEdge(T0, True, 0, 1)] and d.active


def test_a_falling_event_while_inactive_is_a_glitch():
    s = Stream().add(T0, False).add(T0 + 10 * MS, True)
    d, out = run(s.events)
    assert out == [FilteredEdge(T0 + 10 * MS, True, 0, 2)] and d.glitches == 1


def test_active_at_open():
    # Touched when the line was requested: the glitches, then the release.
    s = Stream().add(T0, True).add(T0 + 2 * MS, False)
    d, out = run(s.events, active=True, polls=[(1, T0 + 30 * MS, False)])
    assert out == [FilteredEdge(T0 + 2 * MS, False, 0, 2)]
    # No event at all and the line now inactive: followed without an edge.
    d = EdgeDeglitcher(HOLD_US, active=True)
    assert d.poll(T0, False) == [] and not d.active and d.off == 0


def test_hold_us_0_passes_every_event_raw():
    s = Stream().add(T0, True).add(T0 + 6 * US, True).add(T0 + 2 * MS, False)
    s.add(T0 + 3 * MS, False, skip=2)
    d, out = run(s.events, hold_us=0, polls=[(3, T0 + 1_000 * MS, False)])
    assert out == [FilteredEdge(ts, rising, 0, seqno) for ts, rising, seqno in s.events]
    assert d.raw and d.glitches == 0 and d.lost == 2 and d.off_due_ns() is None


def test_off_due():
    d = EdgeDeglitcher(HOLD_US)
    assert d.off_due_ns() is None
    d.feed(T0, True, 1)
    assert d.off_due_ns() == T0 + HOLD_US * US
    d.feed(T0 + 5 * MS, False, 2)
    assert d.off_due_ns() == T0 + 5 * MS + HOLD_US * US


def test_collapse_recorded_on_a_list():
    s = Stream()
    r1 = s.glitchy_touch(T0, 1_200 * MS, seed=4)
    p2 = r1 + 400 * MS
    s.add(p2, True)
    s.add(p2 + 2 * MS, True)
    # The recording stops while touched: the line is assumed released at
    # the end, with no falling event: imprecise.
    out = collapse_recorded([(ts, rising) for ts, rising, _ in s.events], HOLD_US)
    assert [(e.timestamp_ns, e.rising, e.status) for e in out] == [
        (T0, True, 0), (r1, False, 0), (p2, True, 0), (p2 + 2 * MS, False, 1)]
    assert collapse_recorded([], HOLD_US) == []
    # hold_us 0: unchanged.
    assert len(collapse_recorded(s.events, 0)) == len(s.events)


def live(events, hold_us, line_active_at):
    """As the node runs the filter: feed each event, and poll every 1 ms of
    silence with the line's level then."""
    d = EdgeDeglitcher(hold_us)
    out = []
    for i, (ts, rising, seqno) in enumerate(events):
        out += d.feed(ts, rising, seqno)
        end = events[i + 1][0] if i + 1 < len(events) else ts + 3 * hold_us * US
        t = ts + 1 * MS
        while t < end:
            out += d.poll(t, line_active_at(t))
            t += 1 * MS
    return out


def test_collapse_recorded_matches_the_live_filter_without_a_closing_falling_event():
    # Touch 1 ends with no falling event (released, but the kernel's last
    # event says rising); touch 2, 300 ms later, ends with a falling one.
    s = Stream()
    for k in range(50):
        s.add(T0 + k * 2_440 * US, True)
    last1 = s.events[-1][0]
    released1 = last1 + 1 * MS
    p2 = released1 + 300 * MS
    r2 = s.glitchy_touch(p2, 60 * MS, seed=5, falling_inside=0)

    def held(t):
        return T0 <= t < released1 or p2 <= t < r2

    expected = [FilteredEdge(T0, True, 0, 1), FilteredEdge(last1, False, STATUS_IMPRECISE, 50),
                FilteredEdge(p2, True, 0, 51), FilteredEdge(r2, False, 0, s.seqno)]
    assert live(s.events, HOLD_US, held) == expected
    assert collapse_recorded(s.events, HOLD_US) == expected
    assert collapse_recorded([e[:2] for e in s.events], HOLD_US) == [
        e._replace(line_seqno=None) for e in expected]
    # Across a seqno gap nothing is closed (no silence is proven).
    gapped = s.events[:50] + [(p2, True, 51 + 5)]
    assert collapse_recorded(gapped, HOLD_US) == [
        FilteredEdge(T0, True, 0, 1), FilteredEdge(p2, False, STATUS_IMPRECISE, 56)]


def test_a_negative_hold_is_refused():
    with pytest.raises(ValueError):
        EdgeDeglitcher(-1)

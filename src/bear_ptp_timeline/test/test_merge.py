"""TimelineMerger: acquisition order out of arrival order, from stamps alone."""

import random

import pytest

from bear_ptp_timeline.merge import (DEFAULT_MAX_DELAY_S, DEFAULT_MAX_FUTURE_S,
                                     DEFAULT_MAX_PAST_S, DEFAULT_SOURCE_TIMEOUT_S,
                                     TimelineMerger)

MS = 1_000
T0 = 1_790_000_000_000_000  # an ordinary Unix-us stamp, so int precision matters


def drive(merger, events, step_us=1 * MS):
    """events: (arrival_us, stream, stamp_us, item), applied in arrival
    order with a pop after every millisecond of host time."""
    out = []
    events = sorted(events, key=lambda e: e[0])
    now = events[0][0]
    i = 0
    while i < len(events):
        while i < len(events) and events[i][0] <= now:
            arrival, stream, stamp, item = events[i]
            merger.push(stream, stamp, item, arrival)
            i += 1
        out.extend(merger.pop_ready(now))
        now += step_us
    return out


def test_orders_two_sources_with_different_latencies():
    # Mesh frames arrive 3 ms after acquisition at 100 Hz, direct samples
    # 2 ms after at ~127 Hz, each with a little jitter: arrival order
    # interleaves them wrongly, the output must not.
    rng = random.Random(4)
    events = []
    for n in range(300):
        stamp = T0 + n * 10 * MS
        events.append((stamp + 3 * MS + rng.randint(0, 1500), "bear_ptp:2:128", stamp, ("m", n)))
    for n in range(380):
        stamp = T0 + n * 7_874
        events.append((stamp + 2 * MS + rng.randint(0, 800), "direct_imu:0:1", stamp, ("d", n)))
    merger = TimelineMerger(max_delay_us=250 * MS, source_timeout_us=1_000 * MS)
    out = drive(merger, events)
    out.extend(merger.flush())
    stamps = [r[0] for r in out]
    assert len(out) == len(events)
    assert stamps == sorted(stamps)
    assert merger.late == 0 and merger.forced == 0
    assert not any(r.late for r in out)
    # Each stream's own sequence survives intact.
    assert [r[2][1] for r in out if r[1] == "bear_ptp:2:128"] == list(range(300))


def test_released_by_watermark_not_by_waiting():
    merger = TimelineMerger(max_delay_us=250 * MS, source_timeout_us=1_000 * MS)
    merger.push("a", T0 + 10, "a1", T0 + 1000)
    merger.push("b", T0 + 5, "b1", T0 + 1000)
    # Watermark = min(newest a, newest b) = T0 + 5: only b1 can go.
    assert [r[2] for r in merger.pop_ready(T0 + 1001)] == ["b1"]
    merger.push("b", T0 + 20, "b2", T0 + 1100)
    assert [r[2] for r in merger.pop_ready(T0 + 1101)] == ["a1"]
    assert merger.pending() == 1


def test_inactive_source_stops_holding_the_watermark():
    timeout = 1_000 * MS
    merger = TimelineMerger(max_delay_us=10_000 * MS, source_timeout_us=timeout)
    # "quiet" spoke once, long ago, and has been silent since.
    merger.push("quiet", T0, "q", T0 + 2 * MS)
    merger.pop_ready(T0 + 2 * MS)
    for n in range(1, 5):
        merger.push("live", T0 + n * MS, n, T0 + n * MS + 2 * MS)
    # While quiet is still active its newest stamp (T0) caps the watermark.
    assert merger.pop_ready(T0 + 10 * MS) == []
    assert merger.watermark(T0 + 10 * MS) == T0
    # Past the timeout it no longer counts; live is released up to its newest.
    now = T0 + 2 * MS + timeout + 1
    assert [r[2] for r in merger.pop_ready(now)] == [1, 2, 3, 4]
    assert merger.stream_stats(now)["quiet"]["active"] is False


def test_max_delay_releases_regardless():
    merger = TimelineMerger(max_delay_us=250 * MS, source_timeout_us=10_000 * MS)
    merger.push("slow", T0, "s0", T0 + 1 * MS)
    merger.push("fast", T0 + 1 * MS, "f1", T0 + 2 * MS)
    merger.push("fast", T0 + 2 * MS, "f2", T0 + 3 * MS)
    merger.push("fast", T0 + 300 * MS, "f3", T0 + 301 * MS)
    # slow (newest T0) holds the watermark at T0: only s0 goes.
    assert [r[2] for r in merger.pop_ready(T0 + 100 * MS)] == ["s0"]
    # 250 ms later f1 and f2 are past now - max_delay and go anyway; f3 is not.
    out = merger.pop_ready(T0 + 252 * MS + 1)
    assert [r[2] for r in out] == ["f1", "f2"]
    assert merger.forced == 2
    assert merger.pending() == 1


def test_late_samples_are_released_at_once_and_flagged():
    merger = TimelineMerger(max_delay_us=250 * MS, source_timeout_us=10_000 * MS)
    merger.push("slow", T0, "s0", T0)
    merger.push("fast", T0 + 100 * MS, "f1", T0 + 100 * MS)
    merger.pop_ready(T0 + 100 * MS)
    out = merger.pop_ready(T0 + 400 * MS)          # f1 forced out by max_delay
    assert [r[2] for r in out] == ["f1"]
    # slow's next sample was taken before f1 but arrives after it went out.
    merger.push("slow", T0 + 50 * MS, "s1", T0 + 401 * MS)
    merger.push("slow", T0 + 60 * MS, "s2", T0 + 401 * MS)
    merger.push("fast", T0 + 500 * MS, "f2", T0 + 402 * MS)
    out = merger.pop_ready(T0 + 402 * MS)
    assert [r[2] for r in out] == ["s1", "s2"]
    assert [r.late for r in out] == [True, True]
    assert merger.late == 2
    assert merger.stream_stats()["slow"]["late"] == 2
    # Equal to the last released stamp is not late.
    merger.push("slow", T0 + 100 * MS, "s3", T0 + 403 * MS)
    assert merger.late == 2


def test_equal_stamps_keep_push_order():
    merger = TimelineMerger(max_delay_us=0, source_timeout_us=1)
    for n in range(10):
        merger.push("ab"[n % 2], T0, n, T0)
    merger.push("a", T0 - 1, "first", T0)
    out = merger.pop_ready(T0 + 10)
    assert [r[2] for r in out] == ["first"] + list(range(10))
    # Released items unpack as plain (stamp_us, stream_id, item) triples.
    stamp, stream, item = out[1]
    assert (stamp, stream, item) == (T0, "a", 0) and out[1].stamp_us == T0


def test_flush_releases_everything_in_order():
    merger = TimelineMerger(max_delay_us=10_000 * MS, source_timeout_us=10_000 * MS)
    for stamp in (5, 1, 4, 2, 3):
        merger.push("s%d" % (stamp % 2), T0 + stamp, stamp, T0)
    merger.push("idle", T0 - 10, "x", T0)
    merger.pop_ready(T0)
    assert [r[2] for r in merger.flush()] == [1, 2, 3, 4, 5]
    assert merger.pending() == 0


# -- stamps that cannot be right ------------------------------------------------------------------

def two_streams(seconds, phase_us, outlier_at_us=None, outlier_offset_us=0):
    """Direct IMU at 125 Hz over a 2 ms path, a mesh node at 100 Hz over a
    5 ms path. With outlier_at_us, the node's sample nearest it carries a
    stamp outlier_offset_us off."""
    events = []
    for n in range(int(seconds * 125)):
        stamp = T0 + n * 8 * MS
        events.append((stamp + 2 * MS, "direct", stamp, ("d", n)))
    for n in range(int(seconds * 100)):
        stamp = T0 + phase_us + n * 10 * MS
        wrong = stamp
        if outlier_at_us is not None and n == outlier_at_us // (10 * MS):
            wrong = stamp + outlier_offset_us
        events.append((stamp + 5 * MS, "node", wrong, ("n", n)))
    return events


def node_late(merger, events):
    out = drive(merger, events, step_us=5 * MS)
    return sum(1 for r in out if r.late and r[1] == "node")


@pytest.mark.parametrize("phase_us", [0, 1 * MS, 3 * MS, 7 * MS, 8 * MS, 9 * MS])
def test_a_far_future_stamp_is_dropped_and_does_not_reorder_its_stream(phase_us):
    def merger(guard):
        return TimelineMerger(max_delay_us=250 * MS, source_timeout_us=1_000 * MS,
                              max_future_us=5_000 * MS if guard else None)

    clean = node_late(merger(True), two_streams(4, phase_us))
    guarded = merger(True)
    late = node_late(guarded, two_streams(4, phase_us, 500 * MS, 10_000 * MS))
    # The +10 s sample is dropped and counted; the rest of the node's samples
    # go out exactly as they would have without it.
    assert guarded.future == 1 and guarded.stream_stats()["node"]["future"] == 1
    assert late == clean
    assert guarded.watermark(T0 + 4_000 * MS) < T0 + 4_100 * MS


def test_without_the_future_guard_one_outlier_reorders_the_stream():
    # What the guard prevents: the stream's newest stamp sits 10 s ahead, it
    # stops holding the watermark, and whenever its path is slower than the
    # other stream's by more than their relative phase (here 3 ms) its real
    # samples go out late for as long as the outlier's offset.
    unguarded = TimelineMerger(max_delay_us=250 * MS, source_timeout_us=1_000 * MS)
    late = node_late(unguarded, two_streams(4, 3 * MS, 500 * MS, 10_000 * MS))
    assert late > 50
    assert node_late(TimelineMerger(max_delay_us=250 * MS, source_timeout_us=1_000 * MS),
                     two_streams(4, 3 * MS)) == 0


def test_a_stream_far_behind_is_released_at_once_and_holds_no_one_back():
    merger = TimelineMerger(max_delay_us=1_500 * MS, source_timeout_us=2_000 * MS,
                            max_past_us=5_000 * MS)
    hour = 3_600_000 * MS
    out = []
    for n in range(100):
        arrival = T0 + n * 10 * MS
        merger.push("ok", arrival - 2 * MS, n, arrival)
        merger.push("behind", arrival - hour, ("b", n), arrival)
        out.extend(merger.pop_ready(arrival))
    ok = [r for r in out if r[1] == "ok"]
    behind = [r for r in out if r[1] == "behind"]
    # "ok" is released by its own watermark, not after max_delay.
    assert len(ok) == 100 and merger.forced == 0
    assert len(behind) == 100 and all(r.late for r in behind)
    assert merger.stale == 100 and merger.stream_stats()["behind"]["stale"] == 100
    assert merger.stream_stats(T0 + 1_000 * MS)["behind"]["active"] is False


def test_max_past_must_exceed_max_delay():
    with pytest.raises(ValueError):
        TimelineMerger(max_delay_us=1_500 * MS, source_timeout_us=2_000 * MS,
                       max_past_us=1_000 * MS)


def test_newest_stamp_starts_afresh_after_a_silence():
    merger = TimelineMerger(max_delay_us=10_000 * MS, source_timeout_us=1_000 * MS)
    merger.push("a", T0 + 3_000 * MS, "a1", T0)
    # Silent for 2 s, back with a clock that moved back by 2.9 s.
    merger.push("a", T0 + 100 * MS, "a2", T0 + 2_000 * MS)
    assert merger.stream_stats()["a"]["latest_stamp_us"] == T0 + 100 * MS
    # Not silent: newest stamps only rise.
    merger.push("a", T0 + 50 * MS, "a3", T0 + 2_001 * MS)
    assert merger.stream_stats()["a"]["latest_stamp_us"] == T0 + 100 * MS


# -- the mesh halts at every RECAL ---------------------------------------------------------------

def recal_halt(seconds=6, halt_at_s=2.0, halt_s=1.0, seed=3):
    """The direct IMU (127 Hz, 2 ms path) keeps streaming while both mesh
    children (node 2 at 100 Hz, node 3 at ~127 Hz, 5 ms path) hold their
    data for a RECAL window and then send the backlog at the mesh's ~230
    frames/s."""
    rng = random.Random(seed)
    events = []
    for n in range(int(seconds * 127)):
        stamp = T0 + n * 7_874
        events.append((stamp + 2 * MS + rng.randint(0, 500), "direct_imu:0:1", stamp, n))
    halt_from = T0 + int(halt_at_s * 1e6)
    halt_until = halt_from + int(halt_s * 1e6)
    for stream, period in (("bear_ptp:2:128", 10_000), ("bear_ptp:3:1", 7_874)):
        last = None
        for n in range(int(seconds * 1e6 / period)):
            stamp = T0 + 1_234 + n * period
            arrival = stamp + 5 * MS + rng.randint(0, 1500)
            if halt_from <= arrival < halt_until:
                arrival = halt_until + 5 * MS   # held on the child for the window
            if last is not None:
                # The child's ring is first in, first out: the backlog drains
                # one frame per 3 ms slot before newer samples go out.
                arrival = max(arrival, last + 3 * MS)
            last = arrival
            events.append((arrival, stream, stamp, n))
    return events


def test_default_delays_ride_out_a_recal_halt_in_order():
    merger = TimelineMerger(max_delay_us=round(DEFAULT_MAX_DELAY_S * 1e6),
                            source_timeout_us=round(DEFAULT_SOURCE_TIMEOUT_S * 1e6),
                            max_future_us=round(DEFAULT_MAX_FUTURE_S * 1e6),
                            max_past_us=round(DEFAULT_MAX_PAST_S * 1e6))
    events = recal_halt()
    out = drive(merger, events, step_us=5 * MS)
    out.extend(merger.flush())
    stamps = [r[0] for r in out]
    assert len(out) == len(events)
    assert merger.late == 0 and stamps == sorted(stamps)


def test_the_old_quarter_second_delay_broke_order_at_every_recal():
    merger = TimelineMerger(max_delay_us=250 * MS, source_timeout_us=1_000 * MS)
    drive(merger, recal_halt(), step_us=5 * MS)
    assert merger.late > 100


# -- self-paced edge streams ----------------------------------------------------------------------

def touch_node(seconds=12, edge_every_s=3.0, poll_us=300, mpu_lag_us=2_200, path_us=5 * MS,
               edge_stream="bear_ptp:2:131", seed=7):
    """One mesh node with an MPU6050 at 500 Hz and the touch input, plus
    the direct IMU (BNO085, 125 Hz, 2 ms path) on its own device.

    The node's ring is first in, first out: an MPU sample enters it when
    read, ~0.3 ms after its data-ready edge, stamped that edge less
    mpu_lag_us; a touch edge enters at the driver's next poll, poll_us after
    its interrupt, stamped at the interrupt. Both then share the node's
    link (path_us, with jitter, never overtaking each other)."""
    rng = random.Random(seed)
    ring = []
    for n in range(int(seconds * 500)):
        drdy = T0 + n * 2 * MS + 137
        ring.append((drdy + 300, "bear_ptp:2:128", drdy - mpu_lag_us, ("mpu", n)))
    edges = []
    t = T0 + 500 * MS
    while t < T0 + int((seconds - 0.5) * 1e6):
        edges.append(t)
        t += int(edge_every_s * 1e6) + rng.randint(-200 * MS, 200 * MS)
    for n, t in enumerate(edges):
        ring.append((t + poll_us, edge_stream, t, ("edge", n)))
    ring.sort(key=lambda r: r[0])
    events = []
    last = None
    for pushed, stream, stamp, item in ring:
        arrival = pushed + path_us + rng.randint(0, 1500)
        if last is not None:
            arrival = max(arrival, last)        # one link, in ring order
        last = arrival
        events.append((arrival, stream, stamp, item))
    for n in range(int(seconds * 125)):
        # From 20 ms on: both devices are talking before either is released.
        stamp = T0 + 20 * MS + n * 8 * MS
        events.append((stamp + 2 * MS + rng.randint(0, 500), "direct_imu:0:1", stamp, ("d", n)))
    return events, edges


def defaults_merger(**kwargs):
    return TimelineMerger(max_delay_us=round(DEFAULT_MAX_DELAY_S * 1e6),
                          source_timeout_us=round(DEFAULT_SOURCE_TIMEOUT_S * 1e6),
                          max_future_us=round(DEFAULT_MAX_FUTURE_S * 1e6),
                          max_past_us=round(DEFAULT_MAX_PAST_S * 1e6), **kwargs)


def release_delays(merger, events, step_us=1 * MS):
    """Per released sample: (stream, released at - arrival), and the output.
    The last 200 ms of arrivals are left out of the delays and of
    merger.steady_forced: there one device stops before the other, and
    its last samples wait out source_timeout as at any unplugging."""
    arrival = {(e[1], e[3]): e[0] for e in events}
    events = sorted(events, key=lambda e: e[0])
    tail = events[-1][0] - 200 * MS
    out, delays = [], []
    now, i = events[0][0], 0
    merger.steady_forced = None
    while i < len(events) or merger.pending():
        if merger.steady_forced is None and now >= tail:
            merger.steady_forced = merger.forced
        while i < len(events) and events[i][0] <= now:
            a, stream, stamp, item = events[i]
            merger.push(stream, stamp, item, a)
            i += 1
        for r in merger.pop_ready(now):
            out.append(r)
            if arrival[(r[1], r[2])] < tail:
                delays.append((r[1], now - arrival[(r[1], r[2])]))
        now += step_us
        if i >= len(events) and now > events[-1][0] + 3_000 * MS:
            out.extend(merger.flush())
            break
    return out, delays


def test_an_edge_stream_no_longer_stalls_the_imus():
    events, edges = touch_node()
    merger = defaults_merger()
    out, delays = release_delays(merger, events)
    stamps = [r[0] for r in out]
    assert len(out) == len(events) and len(edges) >= 3
    # In order, nothing late, nothing forced out by max_delay ...
    assert stamps == sorted(stamps) and merger.late == 0 and merger.steady_forced == 0
    # ... and the IMUs wait for the node's path (5-7 ms) and the event
    # margin (50 ms), not for max_delay (1.5 s, which the old rule cost).
    imu = [d for s, d in delays if s != "bear_ptp:2:131"]
    assert max(imu) < merger.event_margin_us + 20 * MS
    assert merger.stream_stats()["bear_ptp:2:131"]["event"] is True
    assert [r[2][1] for r in out if r[1] == "bear_ptp:2:131"] == list(range(len(edges)))


def test_held_to_its_last_edge_the_edge_stream_stalled_everything():
    # The old rule (every stream continuous): after each edge the watermark
    # sat at the edge's stamp for source_timeout, and everything else went
    # out through max_delay, 1.5 s late.
    events, _ = touch_node()
    merger = defaults_merger(event_stream=None)
    _, delays = release_delays(merger, events)
    assert merger.steady_forced > 1000
    assert max(d for s, d in delays if s == "direct_imu:0:1") > 1_400 * MS


def test_an_edge_slower_to_its_poll_than_the_mpu_lag_stays_in_order():
    # The poll comes 4 ms after the interrupt, later than the MPU's 2.2 ms
    # stamp lag: the edge leaves the ring behind MPU samples stamped after
    # it. The event margin covers that; without one it would go out late.
    events, _ = touch_node(poll_us=4 * MS)
    merger = defaults_merger()
    out, _ = release_delays(merger, events)
    assert merger.late == 0 and [r[0] for r in out] == sorted(r[0] for r in out)
    tight = defaults_merger(event_margin_us=0)
    release_delays(tight, touch_node(poll_us=4 * MS)[0])
    assert tight.stream_stats()["bear_ptp:2:131"]["late"] > 0


def test_an_edge_stream_alone_on_its_device_still_holds_the_watermark():
    # A node with the touch input and no IMU has no sibling to borrow
    # progress from: it holds the watermark at its last edge as any stream
    # does (no reordering; the cost is max_delay's latency, documented).
    merger = TimelineMerger(max_delay_us=1_500 * MS, source_timeout_us=2_000 * MS)
    merger.push("bear_ptp:4:131", T0, ("edge", 0), T0 + 5 * MS)
    for n in range(1, 200):
        merger.push("direct_imu:0:1", T0 + n * 8 * MS, n, T0 + n * 8 * MS + 2 * MS)
    now = T0 + 200 * 8 * MS
    assert merger.watermark(now) == T0
    # The led_sync stream is an edge stream too; a plain id never is.
    assert merger.event_stream("led_sync:0:0") and not merger.event_stream("slow")
    # So are gpio_edges' (source "touch", report = its GPIO line).
    assert merger.event_stream("touch:0:27") and merger.event_stream("touch:0:5")
    assert not merger.event_stream("bear_ptp:2:27") and not merger.event_stream("touch")


def test_the_edge_streams_lift_follows_its_device_not_another():
    merger = TimelineMerger(max_delay_us=1_500 * MS, source_timeout_us=2_000 * MS,
                            event_margin_us=50 * MS)
    merger.push("bear_ptp:2:131", T0, "e", T0 + 5 * MS)
    merger.push("bear_ptp:3:1", T0 + 900 * MS, "other node", T0 + 905 * MS)
    # Another node's progress says nothing about node 2's ring.
    assert merger.watermark(T0 + 906 * MS) == T0
    merger.push("bear_ptp:2:128", T0 + 800 * MS, "sibling", T0 + 906 * MS)
    assert merger.watermark(T0 + 907 * MS) == T0 + 750 * MS
    # The continuous streams are not lifted: the sibling's own stamp counts.
    merger.push("bear_ptp:2:131", T0 + 850 * MS, "e2", T0 + 908 * MS)
    assert merger.watermark(T0 + 909 * MS) == T0 + 800 * MS
    with pytest.raises(ValueError):
        TimelineMerger(max_delay_us=1, source_timeout_us=1, event_margin_us=-1)

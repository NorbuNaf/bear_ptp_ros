"""The camera's timing core against a known truth: time-field conversions,
the clock snapshot, the stamp and row helpers, and the frame-period fit
(FrameClock) on simulated uvcvideo timestamps -- a camera with its own
crystal, the 4 ms isochronous URB sawtooth, interrupt noise, scheduling
stalls, drops, frame-rate and mode changes."""

import importlib.util
import math
import time

import numpy as np
import pytest

from bear_ptp_camera import timing
from bear_ptp_camera.timing import (CLOCK_HOST, DROP_CONFIRM_FRAMES, DROP_PROBATION_US,
                                    LATE_FRACTION, SETTLE_CONFIRM_S, SLOPE_WINDOWS, TAIL_FRAMES,
                                    ClockSnapshot,
                                    FrameClock, FrameFit, frame_stamp_us, read_clocks,
                                    row_stamp_us, row_time_us, stampable, time_fields_to_us,
                                    urb_beat, urb_phases, urb_wander, us_to_time_fields)

# -- a simulated UVC camera ------------------------------------------------------------------

URB_US = 32 * 125.0        # 32 isochronous packets of one 125 us microframe each
HOST_T0_US = 7_000_000_000.0   # the raw clock when the simulation starts (~2 h of uptime)


def camera_times(n, fps, ppm=40.0, t0=HOST_T0_US):
    """TRUE instants of n frames of a camera whose crystal runs `ppm` fast
    against the host (so its frames come that much more often), as float us
    on the host's free-running clock: the zero-jitter line, and its period."""
    period = 1e6 / fps / (1.0 + ppm * 1e-6)
    return t0 + np.arange(n) * period, period


def drifting_times(n, fps, ppm, ppm_per_s, t0=HOST_T0_US):
    """As camera_times, for a crystal whose offset drifts linearly (warming
    up): ppm at the first frame, ppm_per_s more every second after it."""
    nominal = 1e6 / fps
    seconds = np.arange(n) * nominal / 1e6
    periods = nominal / (1.0 + (ppm + ppm_per_s * seconds) * 1e-6)
    return t0 + np.concatenate([[0.0], np.cumsum(periods[:-1])])


def uvc_stamps(true_us, seed=0, irq_mean_us=30.0, stall_p=0.0, stall_us=(1000.0, 5000.0),
               urb_phase_us=1234.5):
    """What uvcvideo stamps for frames whose first packet crossed the bus at
    true_us: the end of that packet's 4 ms URB (the softirq runs when the
    URB completes), plus exponential interrupt latency, plus, with
    probability stall_p, a scheduling stall of a few ms; in microseconds
    (struct timeval truncates). URB completions are handled one after
    another, so a frame whose URB completed during a stall is stamped right
    after the stalled one."""
    rng = np.random.default_rng(seed)
    true_us = np.asarray(true_us, dtype=np.float64)
    urb_end = urb_phase_us + URB_US * np.ceil((true_us - urb_phase_us) / URB_US)
    late = urb_end + rng.exponential(irq_mean_us, len(true_us))
    if stall_p:
        stalls = rng.random(len(true_us)) < stall_p
        late = late + np.where(stalls, rng.uniform(stall_us[0], stall_us[1], len(true_us)), 0.0)
    stamps = np.floor(np.maximum.accumulate(late)).astype(np.int64)
    for i in range(1, len(stamps)):
        if stamps[i] <= stamps[i - 1]:
            stamps[i] = stamps[i - 1] + 1
    return stamps


# How far apart the fitted stamps of a 30 fps camera can wander with a
# window shorter than the URB phase cycle (FrameClock's docstring): about
# 4000/3 us either side of the true line, plus noise.
WANDER_30FPS_US = 2 * URB_US / 3 + 600.0


def run(clock, stamps, sequences=None):
    """Every frame through clock.add, by time, or with the driver's
    sequence numbers (sequences=True: the frames' own positions)."""
    if sequences is None:
        return [clock.add(int(s)) for s in stamps]
    if sequences is True:
        sequences = range(len(stamps))
    return [clock.add(int(s), int(q)) for s, q in zip(stamps, sequences)]


def strictly_increasing(fits):
    fitted = [f.fitted_us for f in fits]
    return all(b > a for a, b in zip(fitted, fitted[1:]))


def fitted_array(fits):
    return np.array([f.fitted_us for f in fits], dtype=np.float64)


def ready_mask(fits):
    return np.array([f.ready for f in fits])


# -- time fields ---------------------------------------------------------------------------

@pytest.mark.parametrize("us, fields", [
    (0, (0, 0)),
    (1, (0, 1000)),
    (999_999, (0, 999_999_000)),
    (1_000_000, (1, 0)),
    (1_791_234_567_891_234, (1_791_234_567, 891_234_000)),
    (-1, (-1, 999_999_000)),          # floor: nanosec always in range
])
def test_time_fields_exact(us, fields):
    assert us_to_time_fields(us) == fields
    assert time_fields_to_us(*fields) == us


def test_time_fields_drop_sub_microsecond():
    assert time_fields_to_us(5, 1999) == 5_000_001


def test_stampable():
    assert stampable(0)
    assert stampable(1_791_234_567_891_234)
    assert stampable(0x7FFFFFFF * 1_000_000 + 999_999)
    assert not stampable(0x80000000 * 1_000_000)      # sec overflows int32
    assert not stampable(-1)
    assert not stampable(1.5e15)                      # a float stamp is a bug upstream
    assert not stampable(True)


def test_clock_host_matches_the_message():
    assert CLOCK_HOST == 5


# -- the three clocks -----------------------------------------------------------------------

def test_snapshot_conversions():
    snap = ClockSnapshot(mono_us=1_000_000, raw_us=999_900, real_us=1_791_000_000_000_000)
    assert snap.mono_to_raw(1_000_500) == 1_000_400
    assert snap.raw_to_real(999_900) == 1_791_000_000_000_000
    assert snap.raw_to_real(1_000_400) == 1_791_000_000_000_500
    assert snap.mono_to_real(1_000_500) == snap.raw_to_real(snap.mono_to_raw(1_000_500))
    assert isinstance(snap.mono_to_raw(np.int64(5)), int)


class FakeClocks:
    """clock_gettime_ns on a fake host: the three clocks at fixed offsets
    from a counter that advances `step_ns` per read (the time a read takes),
    plus, for chosen read numbers, an extra delay (a preemption)."""

    def __init__(self, mono0, raw0, real0, step_ns=40, stalls=None):
        self.offsets = {timing.CLOCK_MONOTONIC: mono0, timing.CLOCK_MONOTONIC_RAW: raw0,
                        timing.CLOCK_REALTIME: real0}
        self.now = 0
        self.step = step_ns
        self.stalls = stalls or {}
        self.reads = []

    def __call__(self, clock_id):
        self.now += self.step + self.stalls.get(len(self.reads), 0)
        self.reads.append(clock_id)
        return self.offsets[clock_id] + self.now


@pytest.mark.skipif(timing.CLOCK_MONOTONIC_RAW == timing.CLOCK_MONOTONIC,
                    reason="this platform has no CLOCK_MONOTONIC_RAW")
def test_read_clocks_midpoints_refer_to_the_realtime_read():
    fake = FakeClocks(mono0=5_000_000_000_123, raw0=4_999_000_000_000,
                      real0=1_791_000_000_000_000_000)
    snap = read_clocks(fake, tries=1)
    assert fake.reads == [timing.CLOCK_MONOTONIC, timing.CLOCK_MONOTONIC_RAW,
                          timing.CLOCK_REALTIME, timing.CLOCK_MONOTONIC_RAW,
                          timing.CLOCK_MONOTONIC]
    # The realtime read happened at counter 120 ns: the midpoints of the
    # monotonic reads (40, 200) and raw reads (80, 160) are both 120 ns.
    assert snap.raw_us == (4_999_000_000_000 + 120) // 1000
    assert snap.mono_us - snap.raw_us == round((5_000_000_000_123 - 4_999_000_000_000) / 1000)
    assert snap.real_us - snap.raw_us == round(
        (1_791_000_000_000_000_000 - 4_999_000_000_000) / 1000)


@pytest.mark.skipif(timing.CLOCK_MONOTONIC_RAW == timing.CLOCK_MONOTONIC,
                    reason="this platform has no CLOCK_MONOTONIC_RAW")
def test_read_clocks_keeps_the_tightest_try():
    # A 2 ms preemption between the realtime read and the second raw read of
    # the first try: with one try the raw midpoint lands 1 ms off; with three
    # the clean try wins and the offsets are exact.
    def fake():
        return FakeClocks(mono0=10_000_000_000, raw0=9_000_000_000, real0=1_791_000_000_000_000_000,
                          stalls={3: 2_000_000})
    one = read_clocks(fake(), tries=1)
    best = read_clocks(fake(), tries=3)
    exact = (1_791_000_000_000_000_000 - 9_000_000_000) // 1000
    assert abs((one.real_us - one.raw_us) - exact) >= 999
    assert best.real_us - best.raw_us == exact
    assert best.mono_us - best.raw_us == (10_000_000_000 - 9_000_000_000) // 1000


def test_read_clocks_on_this_host():
    before = time.time_ns() // 1000
    snap = read_clocks()
    after = time.time_ns() // 1000
    assert before - 2 <= snap.real_us <= after + 2
    mono = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
    assert 0 <= mono - snap.mono_us < 1_000_000
    assert all(isinstance(v, int) for v in (snap.mono_us, snap.raw_us, snap.real_us))


def test_without_clock_monotonic_raw_the_module_falls_back(monkeypatch):
    # A separate copy of the module, imported while time has no
    # CLOCK_MONOTONIC_RAW, so the package's own module stays untouched.
    monkeypatch.delattr(time, "CLOCK_MONOTONIC_RAW", raising=False)
    spec = importlib.util.spec_from_file_location("timing_without_raw", timing.__file__)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    assert copy.CLOCK_MONOTONIC_RAW == time.CLOCK_MONOTONIC
    snap = copy.read_clocks()
    assert snap.mono_us == snap.raw_us


# -- the stamp ------------------------------------------------------------------------------

def test_frame_stamp():
    assert frame_stamp_us(1_791_000_000_000_000, 8000.0, 1000.0) == 1_791_000_000_000_000 - 8500
    assert isinstance(frame_stamp_us(1_000_000, 0, 0), int)
    # delay_us may be negative: the first packet left before the middle row was read
    assert frame_stamp_us(1_000_000, -16_000.0, 2000.0) == 1_015_000
    assert frame_stamp_us(1_000_000, 8000, 0) == 992_000          # integers work too
    assert frame_stamp_us(1_000_000, 0.4, 0.0) == 1_000_000        # nearest microsecond
    assert frame_stamp_us(1_000_000, 0.6, 0.0) == 999_999


@pytest.mark.parametrize("delay, exposure", [(0.0, -1.0), (float("nan"), 0.0),
                                             (0.0, float("inf")), (float("-inf"), 10.0)])
def test_frame_stamp_rejects(delay, exposure):
    with pytest.raises(ValueError):
        frame_stamp_us(1_000_000, delay, exposure)


def test_row_time():
    assert row_time_us(32_600.0, 1080) == pytest.approx(32_600.0 / 1079)
    assert row_time_us(0.0, 1080) == 0.0
    assert row_time_us(-5.0, 1080) == 0.0
    assert row_time_us(float("nan"), 1080) == 0.0
    assert row_time_us(float("inf"), 1080) == 0.0
    assert row_time_us(30_000.0, 1) == 0.0


def test_row_stamp():
    stamp, height, readout = 1_791_000_000_000_000, 1080, 32_600.0
    # The middle row of an even height lies between two rows.
    assert row_stamp_us(stamp, 539.5, height, readout) == stamp
    assert row_stamp_us(stamp, 0, height, readout) == pytest.approx(stamp - readout / 2, abs=0.5)
    assert row_stamp_us(stamp, height - 1, height, readout) == pytest.approx(
        stamp + readout / 2, abs=0.5)
    # Relative to the stamp the arithmetic is exact to well under a microsecond.
    rel = row_stamp_us(0, np.arange(height), height, readout)
    np.testing.assert_allclose(np.diff(rel), readout / (height - 1), rtol=1e-12)
    assert row_stamp_us(stamp, 0, height, 0.0) == stamp            # unknown readout
    assert row_stamp_us(100, 2, 5, 400.0) == 100.0                 # odd height: a real middle row


# -- FrameClock: construction ---------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(nominal_period_us=0), dict(nominal_period_us=-33_333),
    dict(nominal_period_us=float("nan")),
    dict(nominal_period_us=float("inf")), dict(window_s=0), dict(min_frames=1),
    dict(min_span_s=11.0), dict(min_span_s=-1.0), dict(early_reset_us=-1),
    dict(early_reset_us=float("nan")), dict(late_reset_us=0), dict(late_reset_frames=0),
    dict(max_gap_frames=-1), dict(slope_windows=0), dict(slope_windows=0.5),
    dict(slope_windows=float("inf")),
])
def test_frameclock_rejects_bad_settings(kwargs):
    kwargs.setdefault("nominal_period_us", 33_333.3)
    with pytest.raises(ValueError):
        FrameClock(**kwargs)


def test_fresh_clock_stats():
    clock = FrameClock(33_333.3)
    stats = clock.stats()
    assert stats["ready"] is False and stats["frames"] == 0 and stats["span_s"] == 0.0
    assert stats["rate_ppm"] is None and stats["residual_p95_us"] is None
    assert stats["period_us"] == 33_333.3 and stats["skipped"] == 0 and stats["resets"] == 0
    assert stats["slope_span_s"] == 0.0 and stats["late_frames"] == 0
    assert stats["probation_frames"] == 0 and stats["on_probation"] is False
    # The phases come from the period in use; the beat only from a fitted one.
    assert stats["urb_phases"] == 3
    assert stats["urb_lock_ppm"] is None and stats["urb_cycle_s"] is None
    assert clock.period_us == 33_333.3 and not clock.ready


# -- the URB lock --------------------------------------------------------------------------

@pytest.mark.parametrize("fps, m", [(30.0, 3), (60.0, 6), (120.0, 12), (25.0, 1), (50.0, 1),
                                    (15.0, 3), (24.0, 12), (20.0, 2), (7.5, 3)])
def test_urb_phases(fps, m):
    assert urb_phases(1e6 / fps) == m
    assert urb_phases(1e6 / fps / (1 + 50e-6)) == m        # a crystal 50 ppm off still has them


def test_urb_phases_of_a_period_off_every_lock():
    assert urb_phases(33_100.0) is None
    assert urb_beat(33_100.0) is None
    assert urb_phases(0.0) is None and urb_phases(float("nan")) is None


@pytest.mark.parametrize("fps, ppm, cycle_s", [
    (30.0, 40.0, 4000 / 3 / 40), (30.0, -15.0, 4000 / 3 / 15), (60.0, 10.0, 4000 / 6 / 10),
    (120.0, 40.0, 4000 / 12 / 40), (50.0, 20.0, 4000 / 20)])
def test_urb_beat(fps, ppm, cycle_s):
    # cycle_s = (4000 / m) / |ppm off the lock|
    _, period = camera_times(1, fps, ppm=ppm)
    m, offset, cycle = urb_beat(period)
    assert m == urb_phases(1e6 / fps)
    assert offset == pytest.approx(ppm, rel=1e-3)     # > 0: frames faster than the lock
    assert cycle == pytest.approx(cycle_s, rel=1e-3)


def test_urb_beat_on_the_lock():
    m, offset, cycle = urb_beat(100_000.0 / 3)
    assert (m, offset, cycle) == (3, 0.0, math.inf)


def test_urb_wander():
    step = URB_US / 3
    # Two cycles of 33 s fit in the first window: held once it has run a window.
    assert urb_wander(3, 33.3, 120.0, 10.0) == (2 * step, True)
    assert urb_wander(3, 33.3, 120.0, 119.0) == (0.0, False)
    # 15 ppm: one 89 s cycle fits the window; held once the slope spans two.
    assert urb_wander(3, 88.9, 120.0, 150.0) == (2 * step, True)
    assert urb_wander(3, 88.9, 120.0, 178.0) == (0.0, False)
    # 8 ppm: a 167 s cycle never fits the window; two fit the 480 s slope span.
    wander, settling = urb_wander(3, 166.7, 120.0, 400.0)
    assert not settling and wander == pytest.approx(step * (1 - 120.0 / 166.7))
    # 3 ppm: two 444 s cycles never fit the slope span either: settling
    # until it has spanned all of it, then the slope may tilt.
    assert urb_wander(3, 444.0, 120.0, 400.0) == (2 * step, True)
    assert urb_wander(3, 444.0, 120.0, 478.0) == (1.25 * step, False)
    assert urb_wander(3, math.inf, 120.0, 480.0) == (1.25 * step, False)
    # A single window (slope_windows 1) needs two cycles in the window itself.
    assert urb_wander(3, 55.0, 120.0, 119.0, slope_windows=1) == (0.0, False)
    assert urb_wander(3, 88.9, 120.0, 119.0, slope_windows=1) == (2 * step, False)
    # m = 1 (25 and 50 fps): the whole 4 ms.
    assert urb_wander(1, 200.0, 120.0, 480.0) == (pytest.approx(4000.0 * 0.4), False)


# -- FrameClock: not ready -------------------------------------------------------------------

def test_not_ready_output_is_the_input():
    true, _ = camera_times(200, 30.0)
    stamps = uvc_stamps(true, seed=3)
    clock = FrameClock(1e6 / 30, min_frames=30, min_span_s=1.0)
    fits = run(clock, stamps)
    first_ready = next(i for i, f in enumerate(fits) if f.ready)
    # Ready at the first frame that makes 30 frames spanning a second.
    assert first_ready == next(i for i in range(len(stamps))
                               if i + 1 >= 30 and stamps[i] - stamps[0] >= 1_000_000)
    for i, (f, s) in enumerate(zip(fits[:first_ready], stamps)):
        assert f == FrameFit(index=i, gap=0, fitted_us=int(s), residual_us=0, ready=False,
                             period_us=pytest.approx(1e6 / 30), reset="")
    assert all(f.ready for f in fits[first_ready:])


def test_ready_output_never_after_the_input():
    true, _ = camera_times(3000, 30.0)
    stamps = uvc_stamps(true, seed=4, stall_p=0.01)
    fits = run(FrameClock(1e6 / 30), stamps)
    for f, s in zip(fits, stamps):
        if f.ready:
            assert f.residual_us >= 0
            assert f.fitted_us + f.residual_us == s
            assert isinstance(f.fitted_us, int) and isinstance(f.residual_us, int)


# -- FrameClock: a realistic camera ----------------------------------------------------------

def assert_on_a_line(err_us, block_frames, tolerance_us, drift_us):
    """err = fitted - true: a constant within tolerance, and that constant
    the same (within drift) in every block of frames."""
    constant = np.median(err_us)
    assert np.max(np.abs(err_us - constant)) <= tolerance_us, (
        "fitted stamps stray %.0f us from the true line" % np.max(np.abs(err_us - constant)))
    medians = [np.median(err_us[i:i + block_frames])
               for i in range(0, len(err_us) - block_frames + 1, block_frames)]
    assert max(medians) - min(medians) <= drift_us, medians
    return constant


@pytest.mark.parametrize("ppm", [40.0, -25.0])
def test_30fps_camera_with_a_long_window_sits_on_the_true_line(ppm):
    # 1080p30 MJPEG: 10.67 microframes of URB phase per frame, a 3-frame
    # pattern whose lowest phase drifts through 1.33 ms every
    # 1333 / |ppm| s (33 s at 40 ppm). A 120 s window holds that cycle
    # twice over, and the fit lands on the true line plus a constant.
    fps, minutes = 30.0, 7
    true, period = camera_times(int(fps * 60 * minutes), fps, ppm=ppm)
    stamps = uvc_stamps(true, seed=11, stall_p=0.005)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps)
    assert clock.resets == 0 and clock.skipped == 0
    assert all(f.index == i and f.gap == 0 for i, f in enumerate(fits))
    err = fitted_array(fits) - true
    settled = slice(int(fps * 120), None)         # once the window has filled
    assert ready_mask(fits)[settled].all()
    constant = assert_on_a_line(err[settled], block_frames=int(fps * 60), tolerance_us=50.0,
                                drift_us=40.0)
    # The constant is the least delay any frame saw: the lower envelope.
    assert 0.0 <= constant <= 50.0
    stats = clock.stats()
    assert stats["rate_ppm"] == pytest.approx(ppm, abs=0.5)
    assert stats["period_us"] == pytest.approx(period, abs=0.02)
    # Residuals: the URB sawtooth plus noise, never below the envelope.
    assert 0.0 <= stats["residual_p50_us"] <= 2500.0
    assert 2500.0 <= stats["residual_p95_us"] <= 4300.0
    assert stats["residual_max_us"] <= 4000.0 + 5000.0 + 1000.0
    assert stats["frames"] == pytest.approx(fps * 120, abs=2)
    assert stats["span_s"] == pytest.approx(120.0, abs=0.1)


def test_long_window_holds_across_crystals_and_urb_phases():
    # Not one lucky draw: several crystal offsets, URB phases and noise
    # draws, each within 50 us of its true line once the window has filled.
    fps = 30.0
    for ppm in (60.0, -45.0, 33.0):
        for seed in range(3):
            true, _ = camera_times(int(fps * 60 * 4.5), fps, ppm=ppm)
            stamps = uvc_stamps(true, seed=200 + seed, stall_p=0.005,
                                urb_phase_us=300.0 + 1237.0 * seed)
            clock = FrameClock(1e6 / fps, window_s=120.0)
            fits = run(clock, stamps)
            assert clock.resets == 0
            err = (fitted_array(fits) - true)[int(fps * 120):]
            assert np.ptp(err) <= 100.0, (ppm, seed, np.ptp(err))


@pytest.mark.parametrize("ppm", [15.0, -18.0])
def test_a_camera_within_22_ppm_of_the_lock_settles_after_two_cycles(ppm):
    # A 30 fps camera 15 ppm off the URB lock: its URB phase cycle is 89 s,
    # so a 120 s window holds only one bottom at a time. Through that
    # window alone the hull tilts and the stamps wander by 1.5-1.8 ms; with
    # the slope over SLOPE_WINDOWS windows they settle on the true line
    # once the slope has spanned two cycles (and the window a full one).
    fps, minutes = 30.0, 8
    cycle = URB_US / 3 / abs(ppm)
    true, _ = camera_times(int(fps * 60 * minutes), fps, ppm=ppm)
    stamps = uvc_stamps(true, seed=14, stall_p=0.005, urb_phase_us=777.0)
    settled = slice(int(fps * max(120.0, 2 * cycle) + fps * 10), None)
    errs = {}
    for slope_windows in (1, SLOPE_WINDOWS):
        clock = FrameClock(1e6 / fps, window_s=120.0, slope_windows=slope_windows)
        fits = run(clock, stamps)
        assert clock.resets == 0 and clock.skipped == 0
        errs[slope_windows] = (fitted_array(fits) - true)[settled]
    assert np.ptp(errs[1]) >= 1000.0               # the window alone wanders...
    assert_on_a_line(errs[SLOPE_WINDOWS], block_frames=int(fps * 60), tolerance_us=50.0,
                     drift_us=40.0)                # ...the longer slope does not
    stats = clock.stats()
    assert stats["urb_phases"] == 3
    assert stats["urb_lock_ppm"] == pytest.approx(ppm, abs=0.5)
    assert stats["urb_cycle_s"] == pytest.approx(cycle, rel=0.05)
    assert stats["slope_span_s"] == pytest.approx(SLOPE_WINDOWS * 120.0, abs=5.0)
    assert urb_wander(3, stats["urb_cycle_s"], 120.0, stats["slope_span_s"]) == (0.0, False)


@pytest.mark.parametrize("ppm, bound_us", [(8.0, URB_US / 3 * (1 - 120.0 / 166.7) + 60.0),
                                           (5.0, URB_US / 3 + 120.0)])
def test_a_camera_closer_to_the_lock_wanders_within_its_bound(ppm, bound_us):
    # A cycle longer than the window (167 s at 8 ppm, 267 s at 5): no line
    # holds every frame, but with the slope from 480 s the stamps stay
    # within (4000/3) * (1 - 120 / cycle) at 8 ppm and 4000/3 at 5 ppm,
    # where the window alone wandered by 2.2-2.4 ms.
    fps, minutes = 30.0, 16
    true, _ = camera_times(int(fps * 60 * minutes), fps, ppm=ppm)
    stamps = uvc_stamps(true, seed=15, stall_p=0.005, urb_phase_us=2100.0)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps)
    assert clock.resets == 0
    err = (fitted_array(fits) - true)[int(fps * 600):]
    assert np.ptp(err) <= bound_us
    stats = clock.stats()
    wander, settling = urb_wander(3, stats["urb_cycle_s"], 120.0, stats["slope_span_s"])
    assert not settling and np.ptp(err) <= wander + 120.0
    # It never holds the true line, so it never counts as settled.
    assert not any(f.settled for f in fits) and stats["settled"] is False


def test_a_drifting_crystal_costs_the_longer_slope_little():
    # The slope is read at the centre of 480 s, so it lags a crystal that
    # warms up; 2 ppm in 10 minutes still leaves the stamps within 80 us.
    fps = 30.0
    true = drifting_times(int(fps * 60 * 12), fps, 40.0, 2.0 / 600.0)
    stamps = uvc_stamps(true, seed=16, stall_p=0.005)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps)
    assert clock.resets == 0
    err = (fitted_array(fits) - true)[int(fps * 300):]
    assert np.ptp(err) <= 80.0


def test_30fps_camera_with_the_default_window_wanders_within_the_urb_phase():
    # The known limit: a 10 s window is shorter than the 33 s cycle of the
    # lowest URB phase, so the fit follows it, within about 4000/3 us of
    # the true line -- and the one frame in three that comes up to 1.33 ms
    # below the line when the phase wraps never restarts the fit.
    fps = 30.0
    true, _ = camera_times(int(fps * 300), fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=12, stall_p=0.005)
    clock = FrameClock(1e6 / fps)
    fits = run(clock, stamps)
    assert clock.resets == 0 and clock.skipped == 0
    err = (fitted_array(fits) - true)[ready_mask(fits)]
    assert err.min() >= -URB_US / 3 - 300.0
    assert err.max() <= URB_US / 3 + 300.0
    # ...and it does move: this is a limit, not noise.
    assert err.max() - err.min() >= 1000.0


@pytest.mark.parametrize("window_s, tolerance_us", [(120.0, 50.0), (10.0, 400.0)])
def test_120fps_camera(window_s, tolerance_us):
    # 640x480@120: 2.67 microframes per frame, 12 phases 333 us apart; at
    # 40 ppm their cycle is 8.3 s. Scheduling stalls of up to 5 ms on top of
    # a 4 ms URB make some frames later than 3/4 of a period: they are
    # first taken for frames after a skip, then moved back.
    fps = 120.0
    true, period = camera_times(int(fps * 300), fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=13, stall_p=0.005)
    clock = FrameClock(1e6 / fps, window_s=window_s)
    fits = run(clock, stamps)
    assert clock.resets == 0 and clock.skipped == 0
    err = fitted_array(fits) - true
    settled = np.zeros(len(fits), dtype=bool)
    settled[int(fps * max(window_s, 10.0)):] = True
    # Frames delivered more than 3/4 of a period late but too early for the
    # next grid point go out on their own (test_a_frame_too_early_for_...);
    # the ones delivered later still carry a provisional index one too
    # high when they go out (their next frame corrects the history, not
    # what was already published): few, and only those.
    provisional = np.array([f.provisional for f in fits])
    assert (provisional == np.array([f.gap > 0 for f in fits])).all()
    assert provisional.sum() <= 0.0005 * len(fits)
    # (within 4000/12 + 500 us of a period after the fitted line, which
    # itself wanders by up to 4000/12 us with the short window)
    late = stamps - true > period - 2 * URB_US / 12 - 600.0
    assert not (provisional & ~late).any()
    good = settled & ~provisional
    constant = assert_on_a_line(err[good], block_frames=int(fps * 60), tolerance_us=tolerance_us,
                                drift_us=40.0 if window_s > 100 else 300.0)
    assert -50.0 <= constant <= 400.0
    # Every other frame goes out with its true index; the frame after a
    # provisional one takes the index that one claimed, with gap 0.
    indices = np.array([f.index for f in fits])
    truth = np.arange(len(fits))
    assert (indices[~provisional] == truth[~provisional]).all()
    assert (indices[provisional] > truth[provisional]).all()
    assert (np.diff(indices) >= 0).all()
    # late_frames counts exactly the frames that went out on the wrong index.
    assert clock.late_frames == (indices != truth).sum()
    # Late frames and the frames after them never share a stamp.
    assert strictly_increasing(fits)


# -- FrameClock: drops ----------------------------------------------------------------------

@pytest.mark.parametrize("fps", [30.0, 120.0])
def test_drops_are_counted_with_the_right_indices(fps):
    n = int(fps * 100)
    true, _ = camera_times(n, fps)
    stamps = uvc_stamps(true, seed=21)
    dropped = [int(fps * 20), int(fps * 40), int(fps * 40) + 1, int(fps * 40) + 2,
               int(fps * 60), int(fps * 70) + 5, int(fps * 70) + 6]
    keep = np.ones(n, dtype=bool)
    keep[dropped] = False
    clock = FrameClock(1e6 / fps)
    fits = run(clock, stamps[keep])
    assert [f.index for f in fits] == list(np.flatnonzero(keep))
    gaps = {f.index: f.gap for f in fits if f.gap}
    assert gaps == {int(fps * 20) + 1: 1, int(fps * 40) + 3: 3, int(fps * 60) + 1: 1,
                    int(fps * 70) + 7: 2}
    assert clock.resets == 0
    assert clock.skipped == len(dropped)
    assert clock.stats()["skipped"] == len(dropped)
    err = (fitted_array(fits) - true[keep])[ready_mask(fits)]
    assert np.ptp(err) <= WANDER_30FPS_US


def test_a_skip_counts_once_the_frame_after_it_has_settled():
    true, _ = camera_times(400, 30.0)
    stamps = np.delete(uvc_stamps(true, seed=22), 200)
    clock = FrameClock(1e6 / 30)
    for i, s in enumerate(stamps):
        fit = clock.add(int(s))
        if i == 200:                                   # true frame 201
            assert fit.gap == 1 and fit.index == 201
        if i < 200 + TAIL_FRAMES:
            assert clock.skipped == 0
    assert clock.skipped == 1


def test_a_long_gap_restarts_the_fit():
    true, _ = camera_times(600, 30.0)
    stamps = uvc_stamps(true, seed=23)
    keep = np.ones(600, dtype=bool)
    keep[300:340] = False                          # 40 frames > max_gap_frames 30
    clock = FrameClock(1e6 / 30, max_gap_frames=30)
    fits = run(clock, stamps[keep])
    restart = fits[300]
    assert restart.reset == "gap of 40 frames"
    assert restart.index == 0 and not restart.ready and restart.fitted_us == stamps[340]
    assert clock.skipped == 40 and clock.resets == 1
    assert fits[-1].index == 599 - 340
    assert fits[-1].ready


# -- FrameClock: frames that come late ------------------------------------------------------

def clean_stamps(n, period, t0=1_000_000_000):
    return [t0 + round(k * period) for k in range(n)]


def test_a_frame_delayed_past_three_quarters_of_a_period_is_moved_back():
    period = 1e6 / 120
    stamps = clean_stamps(600, period)
    # 0.96 period late: 333 us before frame 401's grid point, which a frame
    # of 401 can be (the URB phase wrap: 4000/12 us), so it could be 401.
    stamps[400] += 8000
    clock = FrameClock(period, min_span_s=1.0)
    fits = run(clock, stamps)
    assert (fits[400].index, fits[400].gap) == (401, 1)     # taken for one after a skip...
    assert fits[400].provisional and fits[400].ready
    assert (fits[401].index, fits[401].gap) == (401, 0)     # ...until the next frame lands there
    assert not fits[401].provisional
    assert [f.index for f in fits[402:]] == list(range(402, 600))
    assert clock.skipped == 0 and clock.resets == 0
    assert clock.late_frames == 1 and clock.stats()["late_frames"] == 1
    # The history was corrected, so the line is the clean one (to the
    # microsecond the clean stamps were rounded to).
    assert all(f.residual_us <= 1 for f in fits[402:])
    assert fits[400].fitted_us == stamps[400]               # nothing better is known then


@pytest.mark.parametrize("fps", [120.0, 30.0])
def test_a_frame_too_early_for_the_grid_point_after_a_gap_is_the_one_before_it(fps):
    # 0.8 period late: as far before frame 401's grid point as no frame of
    # 401 can be (more than 4000/m + 500 us), so it is frame 400, late. It
    # goes out with its own index and on the line, not on its own late
    # driver stamp with an index one too high.
    period = 1e6 / fps
    stamps = clean_stamps(int(fps * 3) + 200, period)
    k = int(fps * 3)
    stamps[k] += round(0.8 * period)
    clock = FrameClock(period, min_span_s=1.0)
    fits = run(clock, stamps)
    late = fits[k]
    assert late.ready and (late.index, late.gap, late.provisional) == (k, 0, False)
    assert abs(late.fitted_us - (stamps[k] - round(0.8 * period))) <= 1
    assert abs(late.residual_us - 0.8 * period) <= 1
    assert [f.index for f in fits] == list(range(len(stamps)))
    assert clock.late_frames == 0 and clock.skipped == 0 and clock.resets == 0


def test_a_frame_after_a_real_skip_keeps_its_place():
    # The rule above never takes a frame after a real skip for the one
    # before it: frame 401 never came, 402 is on time.
    period = 1e6 / 120
    stamps = clean_stamps(800, period)
    del stamps[401]
    clock = FrameClock(period, min_span_s=1.0)
    fits = run(clock, stamps)
    after = fits[401]
    assert (after.index, after.gap, after.provisional) == (402, 1, True)
    assert after.ready and abs(after.fitted_us - stamps[401]) <= 1
    assert [f.index for f in fits[402:]] == list(range(403, 800))
    assert clock.skipped == 1 and clock.late_frames == 0 and clock.resets == 0
    # The frames after it are provisional while the skip is in the tail,
    # and for DROP_PROBATION_US after it leaves (with the frame TAIL_FRAMES
    # on): latency of 3/4 of a period or more looks the same until it ends.
    confirmed = 401 + TAIL_FRAMES
    times = np.array(stamps[confirmed:]) - stamps[confirmed]
    provisional = [f.provisional for f in fits]
    assert all(provisional[401:confirmed])
    assert provisional[confirmed:] == list(times <= DROP_PROBATION_US)
    assert clock.probation_frames == (times <= DROP_PROBATION_US).sum()


def test_a_stall_that_delivers_frames_at_once_is_sorted_out():
    # By time alone: a 20 ms stall at 120 fps, frames 300..302 all handled
    # when it ends, 1 us apart, before frame 303 arrives on time. The first
    # is taken for 302 after a skip, and the next two land on it too, each
    # moving the ones before it back into the gap: all three go out on
    # 302's grid point, a microsecond apart (never on one stamp). 300 and
    # 301 go out provisional, with the gap still in the tail; 302 uses the
    # last of it up, and is where it belongs.
    period = 1e6 / 120
    stamps = clean_stamps(600, period)
    burst = stamps[300] + 20_000
    stamps[300:303] = [burst, burst + 1, burst + 2]
    clock = FrameClock(period)
    fits = run(clock, stamps)
    assert [(f.index, f.gap) for f in fits[300:303]] == [(302, 2), (302, 0), (302, 0)]
    assert [f.provisional for f in fits[299:304]] == [False, True, True, False, False]
    line_302 = fits[300].fitted_us
    assert [f.fitted_us for f in fits[300:303]] == [line_302, line_302 + 1, line_302 + 2]
    assert strictly_increasing(fits) and clock.bumped == 2
    assert all(f.residual_us >= 0 for f in fits)
    assert [f.index for f in fits[303:]] == list(range(303, 600))
    assert clock.skipped == 0 and clock.resets == 0 and clock.late_frames == 2
    assert all(f.residual_us <= 1 for f in fits[310:])


def test_a_stall_by_sequence_puts_each_frame_on_its_own_grid_point():
    # The same stall with the driver's sequence numbers: each frame keeps
    # its index and goes out on its own grid point, exactly. The two that
    # came 3/4 of a period or more late are provisional (late, or after
    # frames the camera dropped unseen) until 302, near the line, tells.
    period = 1e6 / 120
    stamps = clean_stamps(600, period)
    burst = stamps[300] + 20_000
    stamps[300:303] = [burst, burst + 1, burst + 2]
    clock = FrameClock(period)
    fits = run(clock, stamps, sequences=True)
    assert [(f.index, f.gap) for f in fits] == [(k, 0) for k in range(600)]
    for k in range(300, 303):
        assert abs(fits[k].fitted_us - clean_stamps(600, period)[k]) <= 1
    assert [f.provisional for f in fits[299:304]] == [False, True, True, False, False]
    assert strictly_increasing(fits) and clock.bumped == 0
    assert clock.skipped == clock.late_frames == clock.resets == 0
    assert clock.stats()["index_source"] == "sequence"


# The stall model of the review's dup_stamps / dup_cascade scenarios: a
# stall of 1-1.8 or 2-3 periods in one frame in 200, which makes the frames
# behind it come in a burst.
@pytest.mark.parametrize("fps", [30.0, 60.0, 120.0])
@pytest.mark.parametrize("stall_periods", [(1.0, 1.8), (2.0, 3.0)])
def test_frames_delivered_periods_late_keep_their_grid_point_by_sequence(fps, stall_periods):
    period_nominal = 1e6 / fps
    n = int(fps * 300)
    true, period = camera_times(n, fps, ppm=40.0)
    stall_us = tuple(p * period_nominal for p in stall_periods)
    stamps = uvc_stamps(true, seed=3, stall_p=0.005, stall_us=stall_us)
    truth = np.arange(n)
    late = stamps - true >= period
    assert late.sum() >= 10                        # the scenario does what it says

    # By sequence: every frame on its own grid point, every stamp unique.
    clock = FrameClock(period_nominal, window_s=120.0)
    fits = run(clock, stamps, sequences=True)
    assert clock.resets == clock.skipped == clock.late_frames == clock.unseen_skips == 0
    indices = np.array([f.index for f in fits])
    assert (indices == truth).all()
    assert strictly_increasing(fits)
    err = fitted_array(fits) - true
    settled = np.zeros(n, dtype=bool)
    settled[int(fps * 130):] = True
    constant = np.median(err[settled])
    # The frames delivered a period or more late sit on the line like the
    # rest (the fit's normal error: under 50 us once settled).
    assert np.abs(err[settled] - constant).max() <= 50.0
    assert (settled & late).sum() >= 5
    assert np.abs(err[settled & late] - constant).max() <= 50.0
    # Each of them went out provisional (it could have been after an unseen
    # drop), and a frame is provisional only for coming 3/4 of a period late.
    provisional = np.array([f.provisional for f in fits])
    ready = ready_mask(fits)
    assert provisional[ready & late].all()
    residual = np.array([f.residual_us for f in fits])
    assert (residual[ready & provisional] >= LATE_FRACTION * period - 60.0).all()

    # By time alone (no sequence) the same stamps put some of those frames
    # on the next frame's grid point: their stamps still never repeat or go
    # back, and every frame that went out on a wrong grid point said so.
    clock = FrameClock(period_nominal, window_s=120.0)
    fits = run(clock, stamps)
    assert clock.resets == 0 and clock.skipped == 0
    assert strictly_increasing(fits)
    indices = np.array([f.index for f in fits])
    provisional = np.array([f.provisional for f in fits])
    wrong = indices != truth
    assert wrong.sum() >= 5
    assert not (wrong & ~provisional).any()
    assert clock.late_frames == wrong.sum()


@pytest.mark.parametrize("fps", [30.0, 120.0])
def test_an_unseen_drop_moves_the_index_on_once_confirmed(fps):
    # The camera drops frame 3000 itself: no FID toggle, so the driver's
    # count goes on without it, and every frame after it comes a period
    # late for the grid point its sequence gives. The first
    # DROP_CONFIRM_FRAMES - 1 of them go out provisional, an index low;
    # then the run, steadily a period late, is the drop: the index moves on,
    # the frame counts as skipped, and the fit goes on.
    n = int(fps * 200)
    true, period = camera_times(n, fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=5, stall_p=0.0)
    keep = np.ones(n, dtype=bool)
    keep[3000] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    assert clock.drop_confirm_frames() == DROP_CONFIRM_FRAMES
    fits = run(clock, stamps[keep], sequences=range(len(ids)))
    indices = np.array([f.index for f in fits])
    provisional = np.array([f.provisional for f in fits])
    after = int(np.searchsorted(ids, 3001))
    k = DROP_CONFIRM_FRAMES
    assert (indices[:after] == ids[:after]).all() and not provisional[:after].any()
    assert (indices[after:after + k - 1] == ids[after:after + k - 1] - 1).all()
    assert provisional[after:after + k - 1].all()
    assert (indices[after + k - 1:] == ids[after + k - 1:]).all()
    assert fits[after + k - 1].gap == 0          # the skip is behind the run, not this frame
    assert clock.resets == 0 and clock.skipped == 1 and clock.unseen_skips == 1
    assert clock.late_frames == k - 1
    # From the frame that confirms it, for DROP_PROBATION_US, the frames go
    # out provisional: latency that came to a whole period looks the same
    # until it ends, and then they were all a period off. (Before, they
    # were not, and nothing marked them when it was latency.)
    confirmed = after + k - 1
    times = stamps[keep][confirmed:] - stamps[keep][confirmed]
    assert (provisional[confirmed:] == (times <= DROP_PROBATION_US)).all()
    assert clock.probation_frames == (times <= DROP_PROBATION_US).sum()
    assert clock.probation_frames == pytest.approx(fps * DROP_PROBATION_US / 1e6, abs=1)
    assert clock.stats()["probation_frames"] == clock.probation_frames
    assert clock.stats()["on_probation"] is False
    assert strictly_increasing(fits)
    # The history was corrected: once settled, every frame on the line.
    err = (fitted_array(fits) - true[keep])[int(fps * 130):]
    assert np.ptp(err) <= 60.0


def test_a_lost_stretch_the_count_saw_only_once_is_sorted_out():
    # A 100 ms stall at 120 fps: frames 997..999 are stamped when it ends;
    # 1000..1011 came while uvcvideo had no URB queued and are lost, their
    # FID toggles with them, but for one. The frames from 1012 on are
    # eleven periods late for the grid points their count gives: after
    # DROP_CONFIRM_FRAMES of them the index moves on by 11, and 997..999,
    # which only came late, keep theirs.
    fps = 120.0
    n = 4000
    true, period = camera_times(n, fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=7).astype(np.int64)
    stall_end = int(true[1012])
    for k in (997, 998, 999):
        stamps[k] = max(stamps[k], stall_end + (k - 997))
    keep = np.ones(n, dtype=bool)
    keep[1000:1012] = False
    ids = np.flatnonzero(keep)
    sequences = np.where(ids < 1000, ids, ids - 11)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps[keep], sequences=sequences)
    indices = np.array([f.index for f in fits])
    provisional = np.array([f.provisional for f in fits])
    wrong = indices != ids
    assert clock.resets == 0 and clock.skipped == 12 and clock.unseen_skips == 11
    assert not wrong[:1000].any()
    assert wrong.sum() == clock.late_frames == DROP_CONFIRM_FRAMES - 1
    assert not (wrong & ~provisional).any()
    assert strictly_increasing(fits)


def delivered_late(stamps, late_us):
    """uvc_stamps with each frame's delivery further delayed by late_us
    (us per frame, 0 for most): URB completions handled late for a while.
    Frames are still handled in order, so none comes before the one before
    it; the result is strictly increasing integer us, as uvcvideo gives."""
    late = np.maximum.accumulate(np.asarray(stamps, dtype=np.float64) + late_us)
    out = np.floor(late).astype(np.int64)
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1
    return out


@pytest.mark.parametrize("fps, periods, burst_ms, bursts", [
    (120.0, 0.6, 100.0, 6), (120.0, 0.8, 70.0, 1), (60.0, 0.85, 140.0, 1)])
def test_latency_short_of_a_period_is_not_taken_for_an_unseen_drop(fps, periods, burst_ms, bursts):
    # The review's sustained-latency scenario: for 70-140 ms every URB
    # completion is handled 0.6-0.85 of a period late (+-0.5 ms), which
    # uvcvideo's 20 ms of queued URBs allows at 60 and 120 fps without
    # losing a frame. The run of late frames is steady and longer than
    # drop_confirm_frames, but not whole periods late: it is latency, its
    # frames stay on their own grid points (provisional if 3/4 of a period
    # late), and every settled frame that is not provisional stays on the
    # line. (Taken for a drop, they went out a period late, and the fit,
    # refitted onto the wrong grid, kept fit_settled with stamps up to
    # 14 ms off.) At 120 fps the URB sawtooth adds up to 0.44 of a period,
    # so latency of 0.7 of one or more can come to a whole period with it
    # and be taken for a drop after all (the next test); in these bursts,
    # the review's, it does not.
    period = 1e6 / fps
    n = int(fps * 300)
    true, _ = camera_times(n, fps, ppm=40.0)
    rng = np.random.default_rng(5)
    late_us = np.zeros(n)
    count = int(burst_ms * 1e3 / period)
    for start in [int(fps * (140 + 20 * j)) for j in range(bursts)]:
        late_us[start:start + count] = periods * period + rng.uniform(-500.0, 500.0, count)
    stamps = delivered_late(uvc_stamps(true, seed=12), late_us)
    clock = FrameClock(period, window_s=120.0)
    fits = run(clock, stamps, sequences=True)
    assert clock.resets == clock.skipped == clock.unseen_skips == clock.late_frames == 0
    assert [f.index for f in fits] == list(range(n))
    seconds = (true - true[0]) / 1e6
    err = fitted_array(fits) - true
    err -= np.median(err[(seconds > 130) & (seconds < 139)])
    settled = np.array([f.settled for f in fits])
    provisional = np.array([f.provisional for f in fits])
    assert settled[late_us > 0].all()                 # the latency came while settled
    assert provisional.any()
    assert np.abs(err[settled & ~provisional]).max() <= 100.0


@pytest.mark.parametrize("fps, fade", [(120.0, 0), (120.0, 20), (60.0, 0), (60.0, 50)])
def test_a_whole_period_of_latency_restarts_the_fit_once_it_ends(fps, fade):
    # 12 frames each handled a whole period late cannot be told from an
    # unseen drop, and are taken for one: from the frame that confirms it,
    # frames go out on the next grid point, a period late. When the
    # latency ends, the next frame comes a period early for the grid point
    # its sequence gives, earlier than any frame of it can be, and the fit
    # restarts at that frame instead of refitting onto the wrong grid. A
    # latency that fades out over 20 or 50 frames would pull the line down
    # a frame at a time: the frames are checked against the line the drop
    # was found on as well, and the fit restarts as soon as one is that
    # early against it. (Before, the fit kept fit_settled for 58 s with
    # thousands of stamps 1-8 ms off, until 15 late frames restarted it.)
    # The frames from the one that confirms the drop until the restart are
    # a period off with fit_settled still true, so they go out provisional,
    # as every frame does within DROP_PROBATION_US of an unseen drop (before,
    # they did not, and nothing marked them).
    period = 1e6 / fps
    n = int(fps * 230)
    true, _ = camera_times(n, fps, ppm=40.0)
    start, hold = int(fps * 200), 12
    late_us = np.zeros(n)
    late_us[start:start + hold] = period
    late_us[start + hold:start + hold + fade] = period * (1 - (np.arange(fade) + 1) / (fade + 1))
    stamps = delivered_late(uvc_stamps(true, seed=3), late_us)
    clock = FrameClock(period, window_s=120.0)
    fits = run(clock, stamps, sequences=True)
    resets = [i for i, f in enumerate(fits) if f.reset]
    assert len(resets) == 1 and clock.unseen_skips == 1
    at = resets[0]
    assert "early for the grid point its sequence gives" in fits[at].reset
    end = start + hold + fade                         # the first frame on time again
    assert start + hold <= at <= end + 1
    if not fade:
        assert at == end                              # within 2 frames of the run's end
    # Until the restart the frames went out on their own grid points but
    # for those placed after the drop was confirmed (the 8th late frame on).
    confirmed = start + DROP_CONFIRM_FRAMES - 1
    indices = np.array([f.index for f in fits[:at]])
    wrong = np.flatnonzero(indices != np.arange(at))
    assert wrong.min() >= confirmed
    err = fitted_array(fits) - true
    err -= np.median(err[int(fps * 150):start])
    settled = np.array([f.settled for f in fits])
    provisional = np.array([f.provisional for f in fits])
    off = np.flatnonzero(settled & (np.abs(err) > 100.0))
    assert off.size and off.min() >= confirmed and off.max() < at
    assert provisional[confirmed:at].all()
    assert not (settled & ~provisional & (np.abs(err) > 100.0)).any()
    assert not any(f.settled for f in fits[at:])


@pytest.mark.parametrize("fps, fade, reason", [
    (120.0, 0, "grid point after the latest"), (60.0, 0, "grid point after the latest"),
    (120.0, 20, "line from before a skip"), (60.0, 60, "line from before a skip")])
def test_by_time_latency_taken_for_a_skip_restarts_the_fit_once_it_ends(fps, fade, reason):
    # The same by time (the fallback for kernels whose frame sequence
    # counts twice per frame): 200 ms of frames handled 0.8-0.95 of a
    # period late (+-0.5 ms) is taken for a skip once the gap leaves the
    # tail, and its frames, a little early for the grid point after the
    # gap, walk the line down. When the latency ends at once, the next
    # frame comes about a period early for the grid point after the
    # latest, with no gap to move back into: the fit restarts there. When
    # it fades out, the line follows it down a frame at a time, so within
    # DROP_PROBATION_US of a skip the frames are checked against the line
    # from before it as well. Frames placed in that second go out
    # provisional. (Before, the fit kept fit_settled for 58-81 s with
    # thousands of stamps up to 16 ms off; with the restart at the end of
    # the latency alone, a fade out still did.)
    period = 1e6 / fps
    n = int(fps * 230)
    true, _ = camera_times(n, fps, ppm=40.0)
    start, count = int(fps * 200), int(200e3 / period)
    rng = np.random.default_rng(1)
    late_us = np.zeros(n)
    late_us[start:start + count] = 0.85 * period + rng.uniform(-0.05 * period, 0.05 * period,
                                                               count)
    late_us[start + count:start + count + fade] = (
        0.85 * period * (1 - (np.arange(fade) + 1) / (fade + 1)))
    stamps = delivered_late(uvc_stamps(true, seed=1), late_us)
    clock = FrameClock(period, window_s=120.0)
    fits = run(clock, stamps)
    resets = [i for i, f in enumerate(fits) if f.reset]
    assert resets and start + TAIL_FRAMES < resets[0] <= start + count + fade
    assert "early" in fits[resets[0]].reset and reason in fits[resets[0]].reset
    if not fade:
        assert resets[0] == start + count                 # the first frame on time again
    err = fitted_array(fits) - true
    err -= np.median(err[int(fps * 150):start])
    good = np.array([f.settled and not f.provisional for f in fits])
    assert good[start - 1]                               # it came while settled
    assert not (good & (np.abs(err) > 100.0)).any()


@pytest.mark.parametrize("fps", [30.0, 120.0])
@pytest.mark.parametrize("stall_periods", [1.2, 2.0])
@pytest.mark.parametrize("k", [3, 6, 7])
def test_an_unseen_drop_with_a_stall_in_its_run_is_sorted_out(fps, stall_periods, k):
    # The camera drops frame D unseen; k frames later a stall holds a frame
    # back by 1.2 or 2 periods, the burst behind it on its heels. The
    # burst's frames are a period or more later than the run's floor, so
    # its lateness is not steady until the frames after the burst show the
    # floor again: then the drop is confirmed (before, only once the burst
    # had left the last drop_confirm_frames, by when 15 late frames had
    # restarted the fit, for k = 6 and 7: the review's drop_then_stall).
    # Every frame after the drop moves on, those before the burst too
    # (before, only the latest drop_confirm_frames did, and late_frames
    # missed the rest).
    period = 1e6 / fps
    n = int(fps * 60)
    true, _ = camera_times(n, fps, ppm=40.0)
    drop = int(fps * 30)
    late_us = np.zeros(n)
    late_us[drop + 1 + k] = stall_periods * period
    stamps = delivered_late(uvc_stamps(true, seed=11), late_us)
    keep = np.ones(n, dtype=bool)
    keep[drop] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(period, window_s=120.0)
    fits = run(clock, stamps[keep], sequences=range(len(ids)))
    indices = np.array([f.index for f in fits])
    provisional = np.array([f.provisional for f in fits])
    wrong = indices != ids
    assert clock.resets == 0 and clock.skipped == clock.unseen_skips == 1
    assert wrong.sum() >= DROP_CONFIRM_FRAMES - 1
    assert clock.late_frames == wrong.sum()
    assert not (wrong & ~provisional).any()
    after = int(np.searchsorted(ids, drop + 1))
    assert not wrong[:after].any() and wrong[after]
    assert strictly_increasing(fits)


def test_two_unseen_drops_in_one_run_are_both_sorted_out():
    # The camera drops frame 3000, then 3005 and 3006, all unseen: the run
    # of late frames is a period late for four frames, then three periods.
    # Once three periods are confirmed, the frames before them, a period
    # late, move on by one (before, they kept an index too low in the
    # history, and late_frames missed them).
    fps = 120.0
    n = int(fps * 60)
    true, _ = camera_times(n, fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=9)
    keep = np.ones(n, dtype=bool)
    keep[[3000, 3005, 3006]] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps[keep], sequences=range(len(ids)))
    indices = np.array([f.index for f in fits])
    provisional = np.array([f.provisional for f in fits])
    wrong = indices != ids
    assert clock.resets == 0 and clock.skipped == clock.unseen_skips == 3
    assert wrong.sum() == 4 + DROP_CONFIRM_FRAMES - 1
    assert clock.late_frames == wrong.sum()
    assert not (wrong & ~provisional).any()
    assert (indices[np.searchsorted(ids, 3007) + DROP_CONFIRM_FRAMES - 1:] ==
            ids[np.searchsorted(ids, 3007) + DROP_CONFIRM_FRAMES - 1:]).all()


@pytest.mark.parametrize("fps", [30.0, 60.0, 120.0])
@pytest.mark.parametrize("drop_s", [60.0, 200.0])
@pytest.mark.parametrize("held", [0.95, 0.98])
@pytest.mark.parametrize("lost", [1, 2])
def test_a_frame_held_back_short_of_a_period_before_an_unseen_drop_keeps_its_place(
        fps, drop_s, held, lost):
    # Frame D-1 is handled `held` of a period late (a stall; nothing waits
    # behind it, as the camera dropped D unseen, or D and D+1). It opens the
    # run of late frames that the frames after the drop, `lost` periods
    # late, then join. It is less late than a whole period, and less late
    # than every frame after it, so moved on with them it would sit below
    # the line and pull the line down for as long as it stays in the window
    # (the review's predrop_band: every settled frame for 130 s, up to
    # 2.7 ms early at 30 fps, 1.4 ms at 60, 1.1 ms at 120). It keeps its own
    # grid point; the drop is still found, and late_frames counts only the
    # frames that truly went out an index low. With two frames lost, it
    # also looks like the last frame after an earlier drop of one, which
    # the run would move on by one period (before, it did: settled stamps
    # up to 650 us off after a drop at 60 s at 30 fps, 280 us after one at
    # 200 s at 120 fps). A drop at 60 s comes while the fit is young, at
    # 200 s while it is settled.
    n = int(fps * 330)
    true, period = camera_times(n, fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=21).astype(np.float64)
    drop = int(fps * drop_s)
    stamps[drop - 1] = true[drop - 1] + held * period
    stamps = delivered_late(stamps, 0.0)
    keep = np.ones(n, dtype=bool)
    keep[drop:drop + lost] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps[keep], sequences=range(len(ids)))
    indices = np.array([f.index for f in fits])
    provisional = np.array([f.provisional for f in fits])
    wrong = indices != ids
    assert clock.resets == 0 and clock.skipped == clock.unseen_skips == lost
    assert clock.late_frames == wrong.sum() == DROP_CONFIRM_FRAMES - 1
    assert not wrong[:drop].any()                        # D-1 kept its index
    assert not (wrong & ~provisional).any()
    err = fitted_array(fits) - true[keep]
    seconds = (true[keep] - true[0]) / 1e6
    good = np.array([f.settled and not f.provisional for f in fits])
    # The constant from settled frames well away from the drop's window.
    reference = (seconds > 150) & (seconds < drop_s - 1) if drop_s > 160 else seconds > 300
    err -= np.median(err[good & reference])
    assert good[seconds > drop_s + 140].all()
    assert np.abs(err[good & (seconds > drop_s)]).max() <= 100.0


def test_an_unseen_drop_at_30_fps_under_a_fast_drifting_crystal_is_confirmed():
    # A camera 14 ppm off whose crystal drifts 30 ppm in 10 minutes: the
    # settled line lags it, and at 211 s frame 6332 of the lowest URB phase
    # comes 302 us below the line. The camera drops frame 6328 unseen, so
    # that frame is among the run's. Once settled, the fit asks a run to be
    # whole periods late to within SETTLED_BELOW_US (250 us), but only
    # where the run could be latency: at 30 fps a run a period late is
    # later than uvcvideo's queued URBs can hold, so the allowance stays
    # the URB phase wrap and the drop is confirmed as usual. (With 250 us
    # there, the line stayed too high for every 8 frames, so the drop was
    # never confirmed and 15 late frames restarted the fit.)
    fps, drop = 30.0, 6328
    n = drop + int(fps * 10)
    true = drifting_times(n, fps, 14.0, 30.0 / 600.0)
    stamps = uvc_stamps(true, seed=3, stall_p=0.003, urb_phase_us=2600.0)
    keep = np.ones(n, dtype=bool)
    keep[drop] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps[keep], sequences=range(len(ids)))
    after = int(np.searchsorted(ids, drop))
    assert fits[after - 1].settled
    indices = np.array([f.index for f in fits])
    assert clock.resets == 0 and clock.skipped == clock.unseen_skips == 1
    assert clock.late_frames == (indices != ids).sum() == DROP_CONFIRM_FRAMES - 1
    confirmed = after + DROP_CONFIRM_FRAMES - 1
    assert (indices[confirmed:] == ids[confirmed:]).all()


@pytest.mark.parametrize("fps, ppm, seed, irq_us, urb_phase_us, drop", [
    (25.0, -60.0, 1, 10.0, 1120.169, 1131), (25.0, -60.0, 2, 10.0, 2344.73, 2417),
    (50.0, 14.0, 1, 100.0, 3773.117, 810)])
def test_an_unseen_drop_below_a_young_line_is_still_confirmed(
        fps, ppm, seed, irq_us, urb_phase_us, drop):
    # Not a regression test but a guard for the rule above: at 25 and
    # 50 fps every frame samples one URB phase, and a young line can sit
    # above all the frames after a drop by more than their delivery delay,
    # so every one of them is less than a period late. Leaving out every
    # leading frame short of whole periods (not only one less late than
    # all after it) would then never confirm the drop, and 15 late frames
    # would restart the fit (the review's proto3b did, for 7 of 1100
    # simulated drops).
    n = drop + int(fps * 5)
    true, _ = camera_times(n, fps, ppm=ppm)
    stamps = uvc_stamps(true, seed=seed, irq_mean_us=irq_us, stall_p=0.003,
                        urb_phase_us=urb_phase_us)
    keep = np.ones(n, dtype=bool)
    keep[drop] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(1e6 / fps, window_s=120.0, early_reset_us=4500)
    fits = run(clock, stamps[keep], sequences=range(len(ids)))
    after = int(np.searchsorted(ids, drop))
    assert fits[after].provisional and not fits[after - 1].settled
    assert fits[after].residual_us < 1e6 / fps            # less than a period late
    assert clock.resets == 0 and clock.skipped == clock.unseen_skips == 1
    indices = np.array([f.index for f in fits])
    assert clock.late_frames == (indices != ids).sum() == DROP_CONFIRM_FRAMES - 1


def test_an_unseen_drop_just_after_the_fit_is_ready_is_confirmed():
    # 25 fps, a frame dropped unseen 2.4 s in, the fit ready for a second:
    # its young slope is more than a part per thousand off, which misses
    # the URB lock (m = 1), so the wrap allowance comes from the nominal
    # period's lock (4000 us), not 4000/12. The run a period late is the
    # drop, and the fit goes on.
    fps = 25.0
    true, _ = camera_times(int(fps * 20), fps, ppm=-28.397)
    stamps = uvc_stamps(true, seed=3, stall_p=0.005, stall_us=(1000.0, 5000.0),
                        urb_phase_us=34.175)
    keep = np.ones(len(true), dtype=bool)
    keep[59] = False
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps[keep], sequences=range(keep.sum()))
    assert urb_phases(fits[65].period_us) is None          # the young fit missed the lock
    assert clock.resets == 0 and clock.skipped == clock.unseen_skips == 1
    ids = np.flatnonzero(keep)
    indices = np.array([f.index for f in fits])
    confirmed = 59 + DROP_CONFIRM_FRAMES - 1
    assert (indices[:59] == ids[:59]).all() and (indices[confirmed:] == ids[confirmed:]).all()
    assert clock.late_frames == DROP_CONFIRM_FRAMES - 1


@pytest.mark.parametrize("fps, ppm", [(f, p) for f in (25.0, 30.0, 50.0, 60.0, 120.0)
                                      for p in (-40.0, 40.0)])
def test_the_one_frame_early_restart_spares_the_urb_wrap(fps, ppm):
    # Not a regression test but a guard: by sequence, the URB phase wrap
    # brings frames up to 4000/m us below the line (4 ms at 25 and 50 fps,
    # m = 1), in either direction of the crystal's offset; with stalls and
    # from the very first frames of the fit, none of that restarts it.
    # (early_reset_us 4500 at 25 and 50 fps, as the class docstring says
    # those rates need for the two-frame rule.)
    period = 1e6 / fps
    true, _ = camera_times(int(fps * 150), fps, ppm=ppm)
    stamps = uvc_stamps(true, seed=int(fps), stall_p=0.005, urb_phase_us=1900.0)
    clock = FrameClock(period, window_s=120.0,
                       early_reset_us=4500 if urb_phases(period) == 1 else 1000)
    fits = run(clock, stamps, sequences=True)
    assert clock.resets == clock.skipped == 0
    assert [f.index for f in fits] == list(range(len(true)))


def test_a_sequence_that_counts_twice_per_frame_gives_way_to_time():
    # uvcvideo before f078966ca1fb ("media: uvcvideo: Fix sequence number
    # when no EOF", 2026; not in Raspberry Pi's rpi-6.6.y 6.6.78) counts a
    # camera that sets no EOF bit twice per frame. Each frame then comes a
    # period before the grid point its count gives: placed by time, and
    # after SEQUENCE_AHEAD_LIMIT of them the count is ignored and the fit
    # starts over.
    fps = 30.0
    n = 3000
    true, _ = camera_times(n, fps, ppm=40.0)
    stamps = uvc_stamps(true, seed=6, stall_p=0.005)
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, stamps, sequences=range(0, 2 * n, 2))
    resets = [(i, f.reset) for i, f in enumerate(fits) if f.reset]
    assert len(resets) == 1 and resets[0][0] == timing.SEQUENCE_AHEAD_LIMIT
    assert "frame sequence ran ahead" in resets[0][1]
    assert all(f.provisional for f in fits[1:resets[0][0]])
    stats = clock.stats()
    assert stats["index_source"] == "time" and stats["sequence_trusted"] is False
    assert stats["sequence_ahead"] == timing.SEQUENCE_AHEAD_LIMIT
    at = resets[0][0]
    assert [f.index for f in fits[at:]] == list(range(n - at))
    assert clock.skipped == 0


def test_a_sequence_that_goes_back_restarts_the_fit():
    period = 1e6 / 30
    stamps = clean_stamps(300, period)
    sequences = list(range(100, 300)) + list(range(0, 100))   # the count started over
    clock = FrameClock(period)
    fits = run(clock, stamps, sequences=sequences)
    assert fits[200].reset == "frame sequence went from 299 to 0"
    assert fits[200].index == 0 and not fits[200].ready
    assert [f.index for f in fits[200:]] == list(range(100))
    assert clock.resets == 1


@pytest.mark.parametrize("fps", [30.0, 120.0])
def test_sequence_gaps_are_skips_counted_at_once(fps):
    n = int(fps * 100)
    true, _ = camera_times(n, fps)
    stamps = uvc_stamps(true, seed=21)
    dropped = [int(fps * 20), int(fps * 40), int(fps * 40) + 1, int(fps * 40) + 2]
    keep = np.ones(n, dtype=bool)
    keep[dropped] = False
    ids = np.flatnonzero(keep)
    clock = FrameClock(1e6 / fps)
    fits = []
    for i in ids:
        fits.append(clock.add(int(stamps[i]), int(i) + 7))      # any start
        if i == int(fps * 20) + 1:
            assert fits[-1].gap == 1 and clock.skipped == 1       # no tail to wait for
    assert [f.index for f in fits] == list(ids)
    assert clock.skipped == len(dropped) and clock.resets == 0
    assert not any(f.provisional for f in fits)


def test_a_late_frame_inside_three_quarters_of_a_period_keeps_its_index():
    period = 1e6 / 30
    stamps = clean_stamps(300, period)
    stamps[200] += 24_000                          # 0.72 period late
    fits = run(FrameClock(period), stamps)
    assert fits[200].index == 200 and fits[200].gap == 0
    assert abs(fits[200].fitted_us - (stamps[200] - 24_000)) <= 1
    assert abs(fits[200].residual_us - 24_000) <= 1


# -- FrameClock: resets ---------------------------------------------------------------------

def test_a_backwards_stamp_restarts_the_fit():
    true, _ = camera_times(300, 30.0)
    stamps = list(uvc_stamps(true, seed=31))
    stamps[200] = stamps[199] - 500
    clock = FrameClock(1e6 / 30)
    fits = run(clock, stamps)
    assert fits[199].ready
    assert fits[200].reset == "frame time went backwards by 500 us"
    assert (fits[200].index, fits[200].ready, fits[200].fitted_us) == (0, False, stamps[200])
    # The new fit's first frame sits near frame 199's slot, so frame 201 is
    # two periods after it.
    assert (fits[201].index, fits[201].gap, fits[201].ready) == (2, 1, False)
    assert clock.resets == 1 and clock.last_reset == fits[200].reset


def test_a_repeated_stamp_restarts_the_fit():
    clock = FrameClock(1e6 / 30)
    clock.add(1_000_000)
    clock.add(1_033_333)
    fit = clock.add(1_033_333)
    assert fit.reset == "frame time did not advance" and fit.index == 0


@pytest.mark.parametrize("by_sequence", [False, True])
def test_frame_rate_halving_restarts_at_the_new_period(by_sequence):
    # exposure_dynamic_framerate: in the dark the camera drops to 15 fps.
    # By sequence the frames come later and later for the grid points
    # their count gives (never steadily late, so never taken for an unseen
    # drop), and late_reset_frames of them restart the fit as by time.
    fps = 30.0
    before, period = camera_times(int(fps * 60), fps)
    after = before[-1] + 2 * period * (1 + np.arange(int(fps / 2 * 60)))
    true = np.concatenate([before, after])
    stamps = uvc_stamps(true, seed=32)
    clock = FrameClock(1e6 / fps)
    fits = run(clock, stamps, sequences=True if by_sequence else None)
    assert clock.unseen_skips == 0 and clock.late_frames == 0
    resets = [(i, f.reset) for i, f in enumerate(fits) if f.reset]
    assert len(resets) == 1
    at, reason = resets[0]
    assert len(before) < at <= len(before) + 30
    assert "late" in reason and "frame rate changed" in reason
    assert fits[at].index == 0 and not fits[at].ready
    # A fresh fit at the new period, every frame one step on its grid.
    assert [f.index for f in fits[at:]] == list(range(len(fits) - at))
    assert clock.ready
    assert clock.period_us == pytest.approx(2 * period, rel=2e-4)
    err = (fitted_array(fits) - true)[at:][ready_mask(fits)[at:]]
    assert np.ptp(err) <= WANDER_30FPS_US       # 15 fps is a 3-phase URB pattern too


@pytest.mark.parametrize("fps, new_fps", [(120.0, 119.0), (30.0, 29.8)])
def test_a_slow_frame_rate_fall_by_sequence_restarts_instead_of_counting_drops(fps, new_fps):
    # Not a regression test but a guard. By sequence a frame rate that
    # falls by under 1 % makes each frame later than the one before by
    # less than the URB sawtooth spreads them (84 us per frame at 120 fps,
    # 225 at 30), which cannot be told from latency that stays level for
    # late_reset_frames frames. The late frames restart the fit, as
    # latency over half a period for that long does too: waiting for the
    # lateness to grow would let such a fall reach a whole period, steady
    # enough to be taken for an unseen drop, again and again (simulated
    # with the mean interval required to grow: 17-60 false drops in 30 s
    # and no restart).
    before, period = camera_times(int(fps * 150), fps)
    after = before[-1] + (1e6 / new_fps) * (1 + np.arange(int(new_fps * 30)))
    true = np.concatenate([before, after])
    clock = FrameClock(1e6 / fps, window_s=120.0)
    fits = run(clock, uvc_stamps(true, seed=0), sequences=True)
    resets = [i for i, f in enumerate(fits) if f.reset]
    assert clock.unseen_skips == 0 and len(resets) == 1
    assert len(before) < resets[0] <= len(before) + 160
    assert "late" in fits[resets[0]].reset and "frame rate changed" in fits[resets[0]].reset


@pytest.mark.parametrize("by_sequence", [False, True])
def test_frame_rate_doubling_restarts_within_two_frames(by_sequence):
    # The first frame at the new rate comes half a period before the grid
    # point after the latest, earlier than any frame of it can (the URB
    # wrap brings one at most 4000/m us below the line), so the fit
    # restarts at that frame. By sequence its count gives that point. By
    # time it is more than a quarter period early for it, so it would take
    # the latest frame's point; with no skip to move that frame back into,
    # it is put on the next one, and restarts the fit there (before, it
    # refitted the line as its run's lowest, and the restart came with the
    # second early frame, by the two-frame rule).
    fps = 15.0
    before, period = camera_times(int(fps * 60), fps)
    after = before[-1] + period / 2 * (1 + np.arange(30 * 30))
    true = np.concatenate([before, after])
    clock = FrameClock(1e6 / fps)
    fits = run(clock, uvc_stamps(true, seed=33), sequences=True if by_sequence else None)
    resets = [i for i, f in enumerate(fits) if f.reset]
    assert resets == [len(before)]
    assert "early" in fits[resets[0]].reset
    assert clock.ready and clock.period_us == pytest.approx(period / 2, rel=2e-4)


@pytest.mark.parametrize("by_sequence", [False, True])
def test_mode_change_restarts_and_refits(by_sequence):
    # 1080p30 -> 720p60 without telling the clock: frames twice as often.
    before, _ = camera_times(int(30 * 60), 30.0)
    after, period60 = camera_times(int(60 * 60), 60.0, t0=before[-1] + 40_000)
    true = np.concatenate([before, after])
    clock = FrameClock(1e6 / 30)
    fits = run(clock, uvc_stamps(true, seed=34), sequences=True if by_sequence else None)
    resets = [i for i, f in enumerate(fits) if f.reset]
    assert len(resets) == 1 and len(before) <= resets[0] <= len(before) + 2
    assert clock.ready
    assert clock.period_us == pytest.approx(period60, rel=2e-4)
    assert [f.index for f in fits[resets[0]:]] == list(range(len(fits) - resets[0]))


def test_reset_reports_its_reason_on_the_next_frame():
    true, _ = camera_times(200, 30.0)
    stamps = uvc_stamps(true, seed=35)
    clock = FrameClock(1e6 / 30)
    run(clock, stamps[:100])
    assert clock.ready
    clock.reset("stream restarted")
    assert not clock.ready and clock.stats()["frames"] == 0
    fit = clock.add(int(stamps[100]))
    assert fit.reset == "stream restarted" and fit.index == 0 and not fit.ready
    assert clock.add(int(stamps[101])).reset == ""
    assert clock.resets == 1 and clock.last_reset == "stream restarted"


def test_a_single_early_frame_does_not_restart():
    period = 1e6 / 30
    stamps = clean_stamps(300, period)
    stamps[200] -= 1300                    # the URB phase wrapped: the envelope moved down
    clock = FrameClock(period)
    fits = run(clock, stamps)
    assert clock.resets == 0
    assert fits[200].index == 200 and fits[200].residual_us == 0
    assert fits[200].fitted_us == stamps[200]


def test_late_frames_alone_count_down_and_do_not_restart():
    # One frame in three over half a period late: never a lasting majority.
    period = 1e6 / 30
    stamps = clean_stamps(900, period)
    for k in range(100, 900, 3):
        stamps[k] += 20_000
    clock = FrameClock(period)
    fits = run(clock, stamps)
    assert clock.resets == 0 and clock.skipped == 0
    assert [f.index for f in fits] == list(range(900))


# -- FrameClock: settled --------------------------------------------------------------------

def test_settled_only_while_the_fit_holds_the_true_line():
    # 30 fps cameras 12 and 15 ppm from the URB lock (cycles of 111 and 89 s,
    # inside the 120 s window): the fit holds the true line from max(W, 2C).
    # urb_wander's bare verdict, from the cycle the hull estimates, says
    # "held" for a second or two around the first 2C while the stamps are
    # still about a millisecond off (the review's false_held.py); held for
    # SETTLE_CONFIRM_S in a row it never does.
    fps, window = 30.0, 120.0
    bare_off = 0
    for ppm in (15.0, 12.0):
        for seed in range(2):
            true, _ = camera_times(int(fps * 600), fps, ppm=ppm)
            stamps = uvc_stamps(true, seed=300 + seed, stall_p=0.005,
                                urb_phase_us=200.0 + 1311.0 * seed)
            clock = FrameClock(1e6 / fps, window_s=window)
            fits, bare_held = [], []
            for i, s in enumerate(stamps):
                fits.append(clock.add(int(s), i))
                if i % 30 == 29 and fits[-1].ready:
                    stats = clock.stats()
                    assert stats["settled"] == fits[-1].settled
                    if urb_wander(stats["urb_phases"], stats["urb_cycle_s"], window,
                                  stats["slope_span_s"]) == (0.0, False):
                        bare_held.append(i)
            err = fitted_array(fits) - true
            seconds = (true - true[0]) / 1e6
            off = np.abs(err - np.median(err[seconds > 400])) > 100.0
            settled = np.array([f.settled for f in fits])
            assert not (settled & off).any(), (ppm, seed)
            assert not (settled & ~ready_mask(fits)).any()
            bare_off += sum(1 for i in bare_held if off[i - 29:i + 1].any())
            cycle = URB_US / 3 / ppm
            first = seconds[np.argmax(settled)]
            assert settled.any() and first <= max(window, 2 * cycle) + SETTLE_CONFIRM_S + 30.0
            assert settled[int(fps * 450):].all()
    assert bare_off >= 1          # the hold is what keeps those seconds out


def test_settled_without_a_urb_lock_once_the_slope_spans_the_window():
    # A period off every URB lock has no cycle to wait for: settled once
    # the slope has spanned the window, and held that SETTLE_CONFIRM_S more.
    period = 33_100.0
    assert urb_phases(period) is None
    stamps = clean_stamps(1500, period)
    clock = FrameClock(period, window_s=10.0)
    fits = []
    for s in stamps:
        fits.append(clock.add(s))
        assert clock.settled == fits[-1].settled == clock.stats()["settled"]
    first = next(i for i, f in enumerate(fits) if f.settled)
    since = stamps[first] - stamps[0]
    earliest = 0.99 * 10e6 + SETTLE_CONFIRM_S * 1e6
    assert earliest <= since < earliest + 2 * period
    assert all(f.settled for f in fits[first:])
    assert clock.stats()["held_s"] >= SETTLE_CONFIRM_S


def test_settled_drops_with_a_restart():
    period = 33_100.0
    stamps = clean_stamps(1500, period)
    clock = FrameClock(period, window_s=5.0, max_gap_frames=30)
    fits = run(clock, stamps[:700])
    assert fits[-1].settled
    later = [s + round(40 * period) for s in stamps[700:]]     # 40 frames missing
    restart = clock.add(later[0])
    assert restart.reset == "gap of 40 frames" and not restart.settled
    assert not clock.settled and clock.stats()["held_s"] is None
    fits = run(clock, later[1:])
    first = next(i for i, f in enumerate(fits, 1) if f.settled)
    assert later[first] - later[0] >= (0.99 * 5 + SETTLE_CONFIRM_S) * 1e6


# -- FrameClock: housekeeping ----------------------------------------------------------------

def test_history_grows_past_its_first_allocation():
    # Frames 1000 times more often than the nominal period suggests: the
    # arrays sized for the nominal rate must grow, and the guess (too long a
    # period, which is safe) gives way to the fitted one.
    clock = FrameClock(1_000_000.0, window_s=10.0, min_span_s=1.0)
    fits = run(clock, clean_stamps(30_000, 1000.0))
    assert fits[-1].ready and fits[-1].index == 29_999
    assert clock.period_us == pytest.approx(1000.0, abs=1e-6)
    assert clock.stats()["frames"] == pytest.approx(10_001, abs=1)


def test_a_window_shorter_than_the_tail_still_works():
    # Frames leave the window before they leave the tail: their gaps are
    # confirmed as they go, and nothing indexes outside the arrays.
    period = 1e6 / 30
    stamps = clean_stamps(400, period)
    del stamps[300:302]
    del stamps[100]
    clock = FrameClock(period, window_s=0.1, min_frames=2, min_span_s=0.05)
    fits = run(clock, stamps)
    assert clock.resets == 0 and clock.skipped == 3
    assert fits[-1].index == 399 and fits[-1].ready
    assert clock.stats()["frames"] <= 4


def test_ready_at_once_with_no_span_required():
    clock = FrameClock(1e6 / 30, min_frames=2, min_span_s=0.0)
    assert not clock.add(1_000_000).ready
    fit = clock.add(1_033_333)
    assert fit.ready and fit.fitted_us == 1_033_333 and fit.residual_us == 0


def test_add_takes_integer_like_input():
    clock = FrameClock(1e6 / 30)
    fit = clock.add(np.int64(5_000_000))
    assert isinstance(fit.fitted_us, int) and fit.fitted_us == 5_000_000


def test_add_cost_does_not_grow_with_the_window():
    # The fit is incremental: a 12x longer window must not make add() 12x slower.
    def cost(window_s):
        true, _ = camera_times(int(120 * 150), 120.0)
        stamps = [int(s) for s in uvc_stamps(true, seed=41)]
        best = float("inf")
        for _ in range(2):
            clock = FrameClock(1e6 / 120, window_s=window_s)
            start = time.perf_counter()
            for s in stamps:
                clock.add(s)
            best = min(best, (time.perf_counter() - start) / len(stamps))
        return best
    short, long = cost(10.0), cost(120.0)
    assert long < 3 * short
    assert short < 200e-6

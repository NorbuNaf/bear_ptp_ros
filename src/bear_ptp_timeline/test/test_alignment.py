"""estimate_lag recovers known stamp offsets between two jittery accelerometers."""

import numpy as np
import pytest

from bear_ptp_timeline.alignment import EventAligner, estimate_lag, find_events

T0 = 1_790_000_000_000_000
WINDOW_S = 10.0          # the stitcher's default window
MAX_LAG_US = 50_000      # and its default search range


def shakes(seed, f_lo=1.0, f_hi=12.0, parts=40):
    """|a| of a hand-shaken board: gravity plus band-limited shakes, a sum
    of incommensurate sinusoids so the correlation has one clear peak."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(f_lo, f_hi, parts)
    amp = rng.uniform(0.2, 1.0, parts) * 3.0 / np.sqrt(parts)
    phase = rng.uniform(0.0, 2.0 * np.pi, parts)

    def at(t_us):
        t = (np.asarray(t_us, dtype=np.int64) - T0).astype(np.float64) / 1e6
        return 9.80665 + (amp * np.sin(2.0 * np.pi * f * t[:, None] + phase)).sum(axis=1)
    return at


def acquire(rng, rate_hz, jitter=0.1, start_us=T0, seconds=WINDOW_S):
    """True acquisition instants of a sensor at rate_hz whose samples land
    up to ±jitter of a period off the nominal cadence."""
    period = 1e6 / rate_hz
    n = int(seconds * rate_hz)
    t = start_us + period * np.arange(n) + rng.uniform(-jitter, jitter, n) * period
    return np.round(t).astype(np.int64)


def pair(seed, lag_us, noise=0.01):
    """Reference: BNO085-like, ~127 Hz, stamped exactly. Other: MPU6050-like,
    100 Hz, whose stamps run lag_us late. Both see the same motion plus
    their own sensor noise."""
    rng = np.random.default_rng(seed)
    motion = shakes(seed + 1000)
    ref_t = acquire(rng, 127.0)
    oth_true = acquire(rng, 100.0)
    ref_v = motion(ref_t) + rng.normal(0.0, noise, ref_t.size)
    oth_v = motion(oth_true) + rng.normal(0.0, noise, oth_true.size)
    return ref_t, ref_v, oth_true + lag_us, oth_v


@pytest.mark.parametrize("lag_us,tolerance_us", [(3200, 25), (-150, 20), (0, 20)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_recovers_known_lag(seed, lag_us, tolerance_us):
    ref_t, ref_v, oth_t, oth_v = pair(seed, lag_us)
    result = estimate_lag(ref_t, ref_v, oth_t, oth_v, MAX_LAG_US)
    assert result["valid"], result
    assert result["correlation"] > 0.9
    assert abs(result["lag_us"] - lag_us) < tolerance_us, result
    assert result["n_ref"] == ref_t.size and result["n_other"] == oth_t.size


def test_sign_convention_other_late_is_positive():
    ref_t, ref_v, oth_t, oth_v = pair(7, 2000)
    forward = estimate_lag(ref_t, ref_v, oth_t, oth_v, MAX_LAG_US)
    backward = estimate_lag(oth_t, oth_v, ref_t, ref_v, MAX_LAG_US)
    assert forward["lag_us"] > 1900 and backward["lag_us"] < -1900


def test_unordered_input_is_fine():
    ref_t, ref_v, oth_t, oth_v = pair(5, -150)
    order = np.random.default_rng(0).permutation(oth_t.size)
    result = estimate_lag(ref_t, ref_v, oth_t[order], oth_v[order], MAX_LAG_US)
    assert abs(result["lag_us"] + 150) < 20


def test_unrelated_noise_is_low_correlation():
    rng = np.random.default_rng(11)
    ref_t = acquire(rng, 127.0)
    oth_t = acquire(rng, 100.0)
    a = shakes(1)(ref_t) + rng.normal(0.0, 0.01, ref_t.size)
    b = shakes(2)(oth_t) + rng.normal(0.0, 0.01, oth_t.size)
    for result in (estimate_lag(ref_t, a, oth_t, b, MAX_LAG_US),
                   estimate_lag(ref_t, rng.normal(size=ref_t.size),
                                oth_t, rng.normal(size=oth_t.size), MAX_LAG_US)):
        assert result["correlation"] < 0.3, result
        assert not result["valid"]


def test_too_little_data_or_no_overlap_is_invalid():
    ref_t, ref_v, oth_t, oth_v = pair(3, 0)
    assert estimate_lag(ref_t[:5], ref_v[:5], oth_t, oth_v, MAX_LAG_US)["valid"] is False
    apart = estimate_lag(ref_t, ref_v, oth_t + 60_000_000, oth_v, MAX_LAG_US)
    assert apart["valid"] is False and apart["reason"] == "streams do not overlap"


# -- same-rate streams (BNO085 vs BNO085) ----------------------------------------------------------
#
# Two BNO085s both sample every 7874 us, so their samples keep one relative
# phase for the whole window. Linear interpolation onto the grid then errs
# the same way at every sample instead of averaging out as it does between
# 100 Hz and 127 Hz streams, and the estimate carries an error that depends
# on that phase: ~0 at phase 0 and half a period, largest near a quarter
# period, opposite in sign either side. Over phases it averages to zero.
# Measured (8 s windows, Q8 values, 12 seeds x 16 phases x lag 0/250 us):
#   band-limited shakes below, noise 0.005: sd 10 us, -20..+23 us, mean +0.1 us
#   bear_ptp_host.sim.Motion (taps), noise 0.005: sd 17 us, -36..+42 us, mean +1.3 us
#   bear_ptp_host.sim.Motion, the simulator's default noise 0.02: -82..+75 us
# So a same-rate pair is good to about ±40 us at one phase, not the ~10 us
# rms of a different-rate pair; an e2e run with one sim_seed samples one
# phase of that error.

BNO_PERIOD_US = 7874
SAME_RATE_WINDOW_S = 8.0      # test_setup.yaml's window_s
PHASES = [k * BNO_PERIOD_US // 16 for k in range(16)]


def q8(v):
    """The BNO085 accelerometer's Q8 fixed point: 1/256 m/s^2 per LSB."""
    return np.round(np.asarray(v) * 256.0) / 256.0


def same_rate_errors(make_magnitude, seeds, noise):
    errors = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        magnitude = make_magnitude(seed)
        start = T0 + seed * 37_000_003
        n = int(SAME_RATE_WINDOW_S * 1e6 / BNO_PERIOD_US)
        ref_t = start + BNO_PERIOD_US * np.arange(n, dtype=np.int64)
        for phase in PHASES:
            oth_true = ref_t + phase
            ref_v = magnitude(ref_t, rng, noise)
            oth_v = magnitude(oth_true, rng, noise)
            for lag_us in (0, 250):
                result = estimate_lag(ref_t, ref_v, oth_true + lag_us, oth_v, MAX_LAG_US)
                assert result["valid"], (seed, phase, result)
                errors.append((phase, result["lag_us"] - lag_us))
    return errors


def test_same_rate_streams_error_is_bounded_and_unbiased_over_phases():
    def make_magnitude(seed):
        motion = shakes(seed + 1000)
        return lambda t, rng, noise: q8(motion(t) + rng.normal(0.0, noise, len(t)))

    errors = same_rate_errors(make_magnitude, range(6), noise=0.005)
    values = np.array([e for _, e in errors])
    assert np.abs(values).max() < 30.0, values      # measured -20..+23
    assert abs(values.mean()) < 3.0, values.mean()  # measured ~0
    # The error follows the phase: none at phase 0, most near a quarter
    # period, opposite signs a quarter period either side of half.
    by_phase = {p: np.mean([e for q, e in errors if q == p]) for p in PHASES}
    assert abs(by_phase[0]) < 3.0
    assert by_phase[PHASES[4]] > 5.0 and by_phase[PHASES[12]] < -5.0


def test_same_rate_streams_with_the_simulators_motion():
    sim = pytest.importorskip("bear_ptp_host.sim")

    def make_magnitude(seed):
        motion = sim.Motion(seed)

        def magnitude(t, rng, noise):
            a = np.array([motion.accel(int(x)) for x in t], dtype=np.float64)
            a = q8(a + rng.normal(0.0, noise, a.shape))   # quantised per axis
            return np.sqrt((a * a).sum(axis=1))
        return magnitude

    values = np.array([e for _, e in same_rate_errors(make_magnitude, range(4), noise=0.005)])
    assert np.abs(values).max() < 55.0, values      # measured -36..+42 over 12 seeds
    assert abs(values.mean()) < 6.0, values.mean()  # measured +1.3 over 12 seeds


# -- validity checks and per-bump estimates ---------------------------------------------------------

def knocks(centres_s, amps, rise_s=0.03):
    """|a| of a board knocked at centres_s (seconds after T0): gravity plus
    one-sided pulses that rise over rise_s and decay over a few of it."""
    centres = np.asarray(centres_s, dtype=np.float64)
    amps = np.asarray(amps, dtype=np.float64)

    def at(t_us):
        s = (np.asarray(t_us, dtype=np.int64) - T0).astype(np.float64) / 1e6
        x = np.maximum(s[:, None] - centres[None, :], 0.0) / rise_s
        return 9.80665 + (amps * x * np.exp(1.0 - x)).sum(axis=1)
    return at


def knocked_pair(seed, lag_us, centres_s, amps, seconds, noise=0.01):
    rng = np.random.default_rng(seed)
    motion = knocks(centres_s, amps)
    ref_t = acquire(rng, 127.0, seconds=seconds)
    oth_true = acquire(rng, 100.0, seconds=seconds)
    return (ref_t, motion(ref_t) + rng.normal(0.0, noise, ref_t.size),
            oth_true + lag_us, motion(oth_true) + rng.normal(0.0, noise, oth_true.size))


def test_new_checks_are_off_by_default():
    ref_t, ref_v, oth_t, oth_v = pair(1, 3200)
    result = estimate_lag(ref_t, ref_v, oth_t, oth_v, MAX_LAG_US)
    assert result["valid"] and result["reason"] == ""
    assert "second_correlation" in result and "edge_ratio" in result


def test_two_candidate_alignments_are_not_unique():
    # A steady 25 Hz shake lines up every 40 ms: within ±50 ms there are
    # three equally good lags and no one answer.
    rng = np.random.default_rng(4)
    ref_t, oth_t = acquire(rng, 127.0), acquire(rng, 100.0)
    shake = lambda t: 9.8 + np.sin(2 * np.pi * 25.0 * (t - T0) / 1e6)  # noqa: E731
    args = (ref_t, shake(ref_t), oth_t + 1000, shake(oth_t), MAX_LAG_US)
    assert estimate_lag(*args)["valid"]                     # the old check passes it
    result = estimate_lag(*args, min_peak_margin=0.1)
    assert not result["valid"] and result["reason"].startswith("peak not unique")
    assert result["second_correlation"] > result["correlation"] - 0.1


def test_event_cut_by_the_window_edge_is_rejected():
    # The reference window starts in the tail of a big knock; the other
    # stream, taken max_lag wider, still holds the knock itself.
    ref_t, ref_v, oth_t, oth_v = knocked_pair(2, 1300, [0.95, 3.0, 5.5], [12.0, 1.0, 1.0], 9.0)
    keep = ref_t >= T0 + 1_000_000
    checks = {"edge_guard_us": 500_000, "max_edge_ratio": 2.0}
    cut = estimate_lag(ref_t[keep], ref_v[keep], oth_t, oth_v, 200_000, **checks)
    assert cut["edge_ratio"] > 2.0
    assert not cut["valid"] and cut["reason"].startswith("event at the window edge")
    # The same window without the cut knock passes.
    whole = estimate_lag(ref_t[ref_t >= T0 + 2_000_000], ref_v[ref_t >= T0 + 2_000_000],
                         oth_t, oth_v, 30_000, **checks)
    assert whole["valid"], whole


def test_find_events_one_per_knock_at_its_largest_sample():
    centres = [1.0, 1.6, 3.0, 3.1, 5.0]          # 3.0 and 3.1 are one knock that rings
    amps = [3.0, -2.0, 6.0, 4.0, 0.6]            # -2: a drop, |a| toward zero
    rng = np.random.default_rng(6)
    t = acquire(rng, 127.0, seconds=6.5)
    a = knocks(centres, amps)(t) + rng.normal(0.0, 0.01, t.size)
    events = find_events(t, a, 0.5)
    seconds = [(e - T0) / 1e6 for e, _ in events]
    assert len(events) == 4, seconds
    for got, want in zip(seconds, [1.03, 1.63, 3.03, 5.03]):
        assert abs(got - want) < 0.03, seconds
    assert events[1][1] < 0 < events[0][1]
    assert find_events(t, a, 10.0) == []


def test_event_aligner_measures_each_knock_once_and_reports_the_median():
    rng = np.random.default_rng(8)
    centres = np.arange(1.0, 29.0, 0.9)
    centres += rng.uniform(0.0, 0.2, centres.size)
    amps = rng.uniform(1.0, 9.0, centres.size)
    ref_t, ref_v, oth_t, oth_v = knocked_pair(8, 1300, centres, amps, 30.0)
    aligner = EventAligner(30_000, min_correlation=0.8, min_peak_margin=0.1,
                           edge_guard_us=125_000, max_edge_ratio=2.0)
    got = []
    for end_s in range(2, 31, 2):                # the stitcher's 2 s looks
        end = T0 + end_s * 1_000_000
        r = [(t, v) for t, v in zip(ref_t, ref_v) if end - 8_000_000 <= t <= end]
        o = [(t, v) for t, v in zip(oth_t, oth_v) if end - 8_000_000 <= t <= end]
        got += aligner.update(r, o)
    events = [r["event_us"] for r in got]
    assert len(events) == len(set(events)) >= centres.size - 3    # once each; the last may wait
    lags = [r["lag_us"] for r in got if r["valid"]]
    assert len(lags) >= 0.9 * len(got)
    assert abs(np.median(lags) - 1300) < 150, np.median(lags)
    median = aligner.median()
    assert median["valid"] and median["n"] == 10
    assert abs(median["lag_us"] - 1300) < 300, median
    assert median["first_us"] < median["last_us"] == max(e for e, _, _ in aligner.recent)


def test_event_aligner_waits_for_both_streams_and_a_settled_knock():
    ref_t, ref_v, oth_t, oth_v = knocked_pair(9, 0, [2.0], [5.0], 4.0)
    aligner = EventAligner(30_000)
    # The other stream stops before the knock's window ends: not yet.
    r = list(zip(ref_t, ref_v))
    o = [(t, v) for t, v in zip(oth_t, oth_v) if t < T0 + 2_400_000]
    assert aligner.update(r, o) == []
    # Both cover it now; measured once, and never again.
    o = list(zip(oth_t, oth_v))
    first = aligner.update(r, o)
    assert len(first) == 1 and first[0]["valid"]
    assert aligner.update(r, o) == []
    assert not aligner.median()["valid"]           # one bump is not a median


def feed(aligner, ref_t, ref_v, oth_t, oth_v, seconds, keep_s=8.0):
    got = []
    for end_s in range(2, int(seconds) + 1, 2):
        end = T0 + end_s * 1_000_000
        r = [(t, v) for t, v in zip(ref_t, ref_v) if end - keep_s * 1e6 <= t <= end]
        o = [(t, v) for t, v in zip(oth_t, oth_v) if end - keep_s * 1e6 <= t <= end]
        got.append((end, aligner.update(r, o), aligner.median(end)))
    return got


def test_a_lag_that_leaves_the_search_range_invalidates_the_median():
    # A clock step of 50 ms half way, outside the ±30 ms search: every bump
    # after it matches at the edge of the range, and the old median must not
    # keep being reported as valid.
    centres = np.arange(1.0, 59.0, 1.1)
    # Jittered: knocks at one fixed sampling phase bias the lag (see above).
    centres += np.random.default_rng(12).uniform(0.0, 0.2, centres.size)
    ref_t, ref_v, oth_t, oth_v = knocked_pair(12, 1300, centres, np.full(centres.size, 5.0), 60.0)
    oth_t = oth_t + np.where(oth_t > T0 + 30_000_000, 50_000, 0)
    aligner = EventAligner(30_000, min_correlation=0.8)
    medians = [(end, median) for end, _, median in feed(aligner, ref_t, ref_v, oth_t, oth_v, 60)]
    before = [m for end, m in medians if end <= T0 + 28_000_000]
    after = [m for end, m in medians if end >= T0 + 40_000_000]
    assert before[-1]["valid"] and abs(before[-1]["lag_us"] - 1300) < 300
    assert after and not any(m["valid"] for m in after), after
    assert "edge of the lag range" in after[-1]["reason"]


def test_old_bumps_age_out_of_the_median():
    centres = np.arange(1.0, 9.0, 1.1)              # bumps for 9 s, then a still bench
    ref_t, ref_v, oth_t, oth_v = knocked_pair(13, 0, centres, np.full(centres.size, 5.0), 20.0)
    aligner = EventAligner(30_000, median_min=3, max_age_us=8_000_000)
    feed(aligner, ref_t, ref_v, oth_t, oth_v, 12)
    assert aligner.median(T0 + 12_000_000)["valid"]
    late = aligner.median(T0 + 20_000_000)
    assert not late["valid"] and late["n"] == 0 and "in the last 8 s" in late["reason"]

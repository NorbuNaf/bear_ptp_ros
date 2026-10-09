"""estimate_lag recovers known stamp offsets between two jittery accelerometers."""

import numpy as np
import pytest

from bear_ptp_timeline.alignment import estimate_lag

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

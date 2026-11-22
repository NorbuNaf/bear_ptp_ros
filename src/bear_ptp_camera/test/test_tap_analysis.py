"""Taps seen by a synthetic IMU and a synthetic rolling-shutter camera, against their truth.

The truth: taps at known instants (random phases against the IMU's samples
and the camera's frames). The IMU's |a| is gravity plus, at each tap, a
sharp spike a few ms long, sampled at 200 Hz with noise. The camera
(synth.RollingShutterCamera, 320x240, 30 fps, 30 ms readout, 2 ms exposure)
rings after each tap: its image shifts by a damped 10 Hz oscillation a few
pixels in amplitude starting at the tap instant. Its frames are stamped with
their true middle-row mid-exposure instant plus a known lag L, so the tap
lag must come out at L plus the method's own biases, which are measured
here against the truth rather than assumed.

No ROS. bear_ptp_timeline (find_events) is imported from the sibling
source tree when the workspace is not sourced.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    import bear_ptp_timeline.alignment  # noqa: F401
except ImportError:
    # A source checkout without the workspace sourced: the sibling package
    # is pure python and importable from its sources as they are.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bear_ptp_timeline"))

from bear_ptp_timeline.alignment import find_events  # noqa: E402

from bear_ptp_camera import jpeg  # noqa: E402
from bear_ptp_camera.synth import RollingShutterCamera  # noqa: E402
from bear_ptp_camera.tap_analysis import (MIN_SCALE, BandMotion, TapAligner,  # noqa: E402
                                          camera_onset, imu_onsets, max_onset_span_us)
from bear_ptp_camera.timing import row_stamp_us  # noqa: E402

T0 = 1_791_234_567_000_000      # a Unix-us origin: float64 resolves only 0.25 us here
G = 9.81
WIDTH, HEIGHT = 320, 240
PERIOD_US = 33_333.0
READOUT_US = 30_000.0
EXPOSURE_US = 2_000.0
REDUCE = 4
IMU_RATE_HZ = 200.0
SPIKE_TAU_US = 1_500.0          # x*exp(1-x), x = dt/tau: peak 1.5 ms after the tap, ~7 ms wide
SPIKE_AMP = 20.0                # m/s^2
RING_AMP_PX = 3.0
RING_HZ = 10.0
RING_TAU_US = 100_000.0
BANDS = 32                      # BandMotion's default
# The widest sample gap an onset is interpolated across, as camera_tap_calib
# sets it for these frames: ~20.9 ms, against a blanking gap of ~4.3 ms and
# ~37.6 ms with a frame missing.
MAX_SPAN_US = max_onset_span_us(PERIOD_US, READOUT_US, BANDS)


# -- the synthetic truth ------------------------------------------------------------------------

def tap_times(seed, n=16, start_us=T0 + 2_000_000, spacing=(1_000_000, 1_400_000)):
    """n tap instants (int us) 1.0..1.4 s apart: random phases against both
    the IMU's samples and the camera's frames."""
    rng = np.random.default_rng(seed)
    gaps = rng.uniform(spacing[0], spacing[1], n).astype(np.int64)
    return start_us + np.cumsum(gaps)


def spike(dt_us, amp=SPIKE_AMP, tau=SPIKE_TAU_US):
    """A tap's |a| deviation dt_us after it: 0 before, then a sharp rise and
    an exponential fall (x * e^(1-x), x = dt / tau, peak amp at x = 1)."""
    x = np.asarray(dt_us, dtype=np.float64) / tau
    return np.where(x > 0, amp * x * np.exp(1.0 - np.maximum(x, 0.0)), 0.0)


def imu_stream(taps, seed, rate_hz=IMU_RATE_HZ, noise=0.05, amp=SPIKE_AMP, end_us=None,
               start_us=T0):
    """(t_us int64, |a|) of a 200 Hz IMU at a random phase: gravity, noise,
    and each tap's spike."""
    rng = np.random.default_rng(seed + 1000)
    period = 1e6 / rate_hz
    end_us = end_us if end_us is not None else int(taps[-1]) + 2_000_000
    n = int((end_us - start_us) / period)
    t = start_us + np.round(rng.uniform(0, period) + period * np.arange(n)).astype(np.int64)
    a = G + rng.normal(0.0, noise, n)
    for tk in taps:
        a += spike(t - tk, amp)
    return t, a


def ring(taps, amp=RING_AMP_PX):
    """shift(t): the image's horizontal displacement (px), a damped
    oscillation starting at each tap."""
    taps = np.asarray(taps, dtype=np.float64)

    def shift(t):
        t = np.asarray(t, dtype=np.float64)
        d = np.zeros_like(t)
        for tk in taps:
            dt = t - tk
            on = (dt > 0) & (dt < 8 * RING_TAU_US)
            if on.any():
                d[on] += amp * np.exp(-dt[on] / RING_TAU_US) * np.sin(
                    2 * math.pi * RING_HZ * dt[on] / 1e6)
        return d
    return shift


def block_mean(img, reduce=REDUCE):
    """What jpeg.decode_gray(reduce) approximates, without the JPEG round trip."""
    h, w = img.shape
    img = img[:h // reduce * reduce, :w // reduce * reduce].astype(np.float32)
    return img.reshape(h // reduce, reduce, w // reduce, reduce).mean(axis=(1, 3))


class Scenario:
    """Taps, the IMU that felt them and the camera that saw them (frames
    rendered once, decoded at reduce 4, kept). exposure_us and blur_samples
    go to the camera (synth averages blur_samples instants across each
    row's exposure while the image moves)."""

    def __init__(self, seed, ring_taps=None, amp=RING_AMP_PX, use_jpeg=False, n_taps=16,
                 exposure_us=EXPOSURE_US, blur_samples=8):
        self.seed = seed
        self.taps = tap_times(seed, n_taps)
        self.imu_t, self.imu_a = imu_stream(self.taps, seed)
        rng = np.random.default_rng(seed + 2000)
        self.camera = RollingShutterCamera(
            width=WIDTH, height=HEIGHT, period_us=PERIOD_US, readout_us=READOUT_US,
            exposure_us=exposure_us, first_frame_us=T0 + float(rng.uniform(0, PERIOD_US)),
            shift=ring(self.taps if ring_taps is None else ring_taps, amp), noise=0.01,
            seed=seed, blur_samples=blur_samples)
        n = int((int(self.taps[-1]) + 1_500_000 - self.camera.first_frame_us) / PERIOD_US)
        self.frames = []
        for k in range(n):
            if use_jpeg:
                gray = jpeg.decode_gray(self.camera.jpeg(k), REDUCE)
            else:
                gray = block_mean(self.camera.render(k))
            self.frames.append((self.camera.frame_time_us(k), gray))

    def run(self, lag_us, aligner=None, motion=None, drop=()):
        """Feed both streams as a node would hear them (IMU up to ~half a
        frame ahead of the frame being decoded), frames stamped true + lag_us,
        the aligner (default: one with camera_tap_calib's max_span_us for
        these frames) and the frames numbered in `drop` left out, as a node
        whose decoder fell behind would. Returns (aligner, every tap result)."""
        aligner = aligner or TapAligner(max_span_us=MAX_SPAN_US)
        motion = motion or BandMotion(bands=BANDS)
        results, j = [], 0
        for k, (true_us, gray) in enumerate(self.frames):
            stop = int(np.searchsorted(self.imu_t, true_us + 16_000))
            aligner.add_imu(self.imu_t[j:stop], self.imu_a[j:stop])
            j = stop
            if k in drop:
                continue
            stamp = int(round(true_us)) + lag_us
            aligner.add_camera(motion.add(stamp, gray, HEIGHT, READOUT_US))
            results += aligner.update()
        aligner.add_imu(self.imu_t[j:], self.imu_a[j:])
        results += aligner.update()
        return aligner, results

    def nearest_tap(self, t_us):
        return int(self.taps[np.argmin(np.abs(self.taps - t_us))])


_SCENARIOS = {}


def scenario(seed, **kwargs):
    key = (seed, tuple(sorted(kwargs.items())))
    if key not in _SCENARIOS:
        _SCENARIOS[key] = Scenario(seed, **kwargs)
    return _SCENARIOS[key]


# -- imu_onsets ---------------------------------------------------------------------------------

def test_onset_of_a_linear_ramp_is_exact_between_samples():
    # |a| rises linearly for 50 ms from the tap, then drops back: linear
    # interpolation between two samples on the ramp is exact, so the onset
    # is where 30 % of the peak SAMPLE's deviation lies on the ramp.
    period = 5_000
    t = T0 + 1_234 + period * np.arange(400, dtype=np.int64)
    tap = T0 + 1_000_000 + 777
    slope = 30.0 / 50_000              # m/s^2 per us
    dt = (t - tap).astype(np.float64)
    a = G + np.where((dt > 0) & (dt <= 50_000), slope * dt, 0.0)
    (peak, onset, size), = imu_onsets(t, a, threshold=2.0)
    peak_dev = slope * (peak - tap)
    assert peak == t[np.argmax(a)] and size == pytest.approx(peak_dev)
    truth = tap + 0.3 * (peak - tap)
    assert abs(onset - truth) <= 1          # integer us, rounded
    # Not on a sample: the interpolation put it between two.
    assert onset not in set(t.tolist())


def test_onset_fraction_moves_the_onset_along_the_ramp():
    period = 2_000
    t = T0 + period * np.arange(1000, dtype=np.int64)
    tap = T0 + 1_000_000 + 333
    dt = (t - tap).astype(np.float64)
    a = G + np.where((dt > 0) & (dt <= 40_000), dt * 1e-3, 0.0)
    peak = int(t[np.argmax(a)])
    for fraction in (0.1, 0.3, 0.5, 0.8):
        (_, onset, _), = imu_onsets(t, a, 2.0, onset_fraction=fraction)
        assert abs(onset - (tap + fraction * (peak - tap))) <= 1


def test_spike_onset_tracks_the_tap_at_a_fine_rate():
    # 2 kHz sampling resolves the spike: the 30 % crossing of x e^(1-x) is
    # at x = 0.1347 (solved below), 0.2 ms after the tap.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mid * math.exp(1 - mid) < 0.3 else (lo, mid)
    taps = tap_times(3, 6)
    t, a = imu_stream(taps, 3, rate_hz=2000.0, noise=0.01)
    found = imu_onsets(t, a, 2.0)
    assert len(found) == len(taps)
    for (peak, onset, size), tap in zip(found, taps):
        assert abs(onset - (tap + lo * SPIKE_TAU_US)) < 60     # us
        assert abs(peak - (tap + SPIKE_TAU_US)) <= 250          # the sample nearest the top
        assert size == pytest.approx(SPIKE_AMP, rel=0.03)


def test_onsets_at_200_hz_scatter_by_less_than_a_sample_period():
    # A 200 Hz IMU catches the ~7 ms spike on one or two samples: where they
    # fall moves the onset by up to a sample period (5 ms) either way of the
    # tap; over random phases the median stays within a couple of ms.
    taps = tap_times(11, 40, spacing=(700_000, 900_000))
    t, a = imu_stream(taps, 11)
    found = imu_onsets(t, a, 2.0)
    assert len(found) == len(taps)
    errors = np.array([onset - tap for (_, onset, _), tap in zip(found, taps)])
    assert np.all(np.abs(errors) < 5_000), errors
    assert abs(np.median(errors)) < 2_500
    # The interpolation is what keeps it inside: without it the onset would
    # be a sample instant, up to a whole period late.
    assert np.ptp(errors) > 1_000


def test_peaks_and_sizes_are_find_events_own():
    taps = tap_times(5, 8)
    t, a = imu_stream(taps, 5)
    events = find_events(t, a, 2.0)
    found = imu_onsets(t, a, 2.0)
    assert [(p, s) for p, _, s in found] == [(p, pytest.approx(s)) for p, s in events]
    for peak, onset, _ in found:
        assert peak - 300_000 <= onset <= peak


def test_a_drop_in_magnitude_is_a_bump_too():
    # Free fall pulls |a| toward zero: a negative deviation, onset on its way down.
    period = 5_000
    t = T0 + period * np.arange(600, dtype=np.int64)
    tap = T0 + 1_500_000 + 1_111
    dt = (t - tap).astype(np.float64)
    a = G - np.where((dt > 0) & (dt <= 30_000), dt * 2e-4, 0.0)
    (peak, onset, size), = imu_onsets(t, a, 2.0)
    assert size < 0
    assert abs(onset - (tap + 0.3 * (peak - tap))) <= 1


def test_unsorted_input_gives_the_same_onsets():
    taps = tap_times(6, 5)
    t, a = imu_stream(taps, 6)
    order = np.random.default_rng(0).permutation(t.size)
    assert imu_onsets(t[order], a[order], 2.0) == imu_onsets(t, a, 2.0)


def test_a_bump_the_data_begins_in_is_measured_against_itself():
    # find_events pads the running median with the first sample, so the
    # first sample is its own baseline: a bump the data begins in comes out
    # smaller than it is (10 instead of 20 m/s^2 here) and its onset is
    # meaningless. TapAligner marks such taps invalid (see
    # test_a_tap_too_close_to_the_start_of_the_imu_data_is_flagged).
    period = 5_000
    t = T0 + period * np.arange(400, dtype=np.int64)
    dt = (t - t[0]).astype(np.float64)
    a = G + np.where(dt <= 10_000, 10.0 + dt * 1e-3, 0.0)
    (peak, _, size), = imu_onsets(t, a, 2.0)
    assert peak == t[2] and size == pytest.approx(10.0)


def test_a_slow_push_is_not_a_tap():
    # |a| creeps up for 600 ms (longer than min_gap_us) then falls back.
    period = 5_000
    t = T0 + period * np.arange(1200, dtype=np.int64)
    push = T0 + 2_000_000
    dt = (t - push).astype(np.float64)
    a = G + np.where((dt > 0) & (dt <= 600_000), dt * 1e-5, 0.0)
    # find_events cuts it into pieces min_gap_us apart (300 and 600 ms in);
    # each rose for longer than max_rise_us.
    assert len(find_events(t, a, 2.0, baseline_us=3_000_000)) == 2
    assert imu_onsets(t, a, 2.0, baseline_us=3_000_000) == []
    # With a generous enough max_rise_us the 300 ms piece counts (its rise
    # starts where the push did: 30 % of its 3 m/s^2 at 90 ms).
    (peak, onset, size), = imu_onsets(t, a, 2.0, baseline_us=3_000_000, max_rise_us=250_000)
    assert peak == push + 300_000 and abs(onset - (push + 90_000)) <= 1 and size == 3.0


def test_too_little_data_and_bad_arguments():
    assert imu_onsets([T0, T0 + 5_000], [G, G + 5], 2.0) == []
    assert imu_onsets([], [], 2.0) == []
    t = T0 + 5_000 * np.arange(10)
    assert imu_onsets(t, np.full(10, G), 2.0) == []
    with pytest.raises(ValueError):
        imu_onsets(t, np.full(10, G), 2.0, onset_fraction=0.0)
    with pytest.raises(ValueError):
        imu_onsets(t, np.full(10, G), 2.0, onset_fraction=1.0)
    with pytest.raises(ValueError):
        imu_onsets(t, np.full(9, G), 2.0)


# -- BandMotion ---------------------------------------------------------------------------------

def noisy_frames(n, rows=60, cols=80, seed=0, noise=1.0):
    """n frames of a fixed random texture plus fresh noise each (gray levels)."""
    rng = np.random.default_rng(seed)
    scene = rng.uniform(40, 200, (rows, cols)).astype(np.float32)
    return [scene + rng.normal(0, noise, scene.shape).astype(np.float32) for _ in range(n)]


def test_samples_wait_for_a_previous_frame_and_a_baseline():
    motion = BandMotion(bands=8, baseline_frames=10)
    assert motion.min_frames == 5
    frames = noisy_frames(12)
    out = [motion.add(T0 + k * 33_333, g, 240, READOUT_US) for k, g in enumerate(frames)]
    # Frame 0 has nothing to compare with; frames 1..5 fill the histories.
    assert all(o == [] for o in out[:6])
    assert all(len(o) == 8 for o in out[6:])


def test_band_instants_are_their_centre_rows_mid_exposure():
    motion = BandMotion(bands=32, baseline_frames=4, min_frames=1)
    frames = noisy_frames(4)              # 60 decoded rows of a 240-row frame (reduce 4)
    for k, g in enumerate(frames[:-1]):
        motion.add(T0 + k * 33_333, g, 240, READOUT_US)
    stamp = T0 + 3 * 33_333
    out = motion.add(stamp, frames[-1], 240, READOUT_US)
    edges = np.round(np.linspace(0, 60, 33)).astype(int)
    want = [row_stamp_us(stamp, (a + b) * 4 / 2.0 - 0.5, 240, READOUT_US)
            for a, b in zip(edges, edges[1:])]
    assert [t for t, _ in out] == pytest.approx(want, abs=1e-6)
    # The first band (full rows 0..7) is ~14.6 ms before the stamp, the last
    # (rows 232..239) as far after.
    # (Float us at a Unix-us magnitude: a quarter of a microsecond apart.)
    assert out[0][0] - stamp == pytest.approx(-(119.5 - 3.5) * READOUT_US / 239, abs=0.5)
    assert out[-1][0] - stamp == pytest.approx((235.5 - 119.5) * READOUT_US / 239, abs=0.5)
    assert all(b[0] > a[0] for a, b in zip(out, out[1:]))


def test_unknown_readout_puts_every_band_at_the_stamp():
    motion = BandMotion(bands=6, baseline_frames=3, min_frames=1)
    frames = noisy_frames(3, rows=30)
    motion.add(T0, frames[0], 30, 0.0)
    motion.add(T0 + 33_333, frames[1], 30, 0.0)
    out = motion.add(T0 + 66_666, frames[2], 30, 0.0)
    assert [t for t, _ in out] == [T0 + 66_666] * 6


def test_fewer_rows_than_bands_gives_one_band_per_row():
    motion = BandMotion(bands=32, baseline_frames=3, min_frames=1)
    frames = noisy_frames(3, rows=5, cols=20)
    for k, g in enumerate(frames):
        out = motion.add(T0 + k * 33_333, g, 20, READOUT_US)
    assert len(out) == 5
    assert list(motion.band_edges(5)) == [0, 1, 2, 3, 4, 5]


def test_noise_scores_low_and_a_moving_band_high():
    motion = BandMotion(bands=10, baseline_frames=30)
    frames = noisy_frames(60, rows=100, cols=80)
    zs = []
    for k, g in enumerate(frames[:50]):
        zs += [z for _, z in motion.add(T0 + k * 33_333, g, 400, READOUT_US)]
    zs = np.array(zs)
    # A robust z of noise: centred on 0, almost never past 4.
    assert abs(np.median(zs)) < 0.3
    assert np.mean(np.abs(zs) > 4) < 0.01
    # Rows 30..39 (band 3) shift by one pixel in the next frame.
    moved = frames[50].copy()
    moved[30:40] = np.roll(frames[49][30:40], 1, axis=1) + (frames[50][30:40] - frames[49][30:40])
    out = motion.add(T0 + 50 * 33_333, moved, 400, READOUT_US)
    z = np.array([z for _, z in out])
    assert z[3] > 20 and np.all(np.abs(np.delete(z, 3)) < 6)


def test_motion_stays_out_of_the_baseline_and_a_lasting_change_is_relearnt():
    motion = BandMotion(bands=4, baseline_frames=20)
    rng = np.random.default_rng(1)
    scene = rng.uniform(40, 200, (40, 40)).astype(np.float32)

    def frame(k, shaken=False):
        g = scene + rng.normal(0, 1.0, scene.shape).astype(np.float32)
        return np.roll(g, k % 3, axis=1) if shaken else g

    k = 0
    for _ in range(25):
        motion.add(T0 + k * 33_333, frame(k), 160, READOUT_US)
        k += 1
    before = np.nanmedian(motion._history, axis=0).copy()
    # Eight frames of shaking: scored high, and kept out of the history.
    for _ in range(8):
        out = motion.add(T0 + k * 33_333, frame(k, shaken=True), 160, READOUT_US)
        k += 1
        assert min(z for _, z in out) > 10
    assert np.nanmedian(motion._history, axis=0) == pytest.approx(before, rel=0.2)
    out = motion.add(T0 + k * 33_333, frame(k), 160, READOUT_US)   # still again
    k += 1
    assert max(abs(z) for _, z in out) > 10       # the jump back from the last shaken frame
    out = motion.add(T0 + k * 33_333, frame(k), 160, READOUT_US)
    k += 1
    assert max(abs(z) for _, z in out) < 6

    # A lasting change (a light left flickering): every frame scores high at
    # first, then the bands re-learn it as their baseline.
    flicker = []
    for _ in range(60):
        g = frame(k) * (1.0 + 0.2 * (k % 2))
        out = motion.add(T0 + k * 33_333, g, 160, READOUT_US)
        k += 1
        flicker.append(max(z for _, z in out) if out else None)
    assert flicker[0] > 10
    # Re-learnt: back to noise (a max over 4 bands of a 20-frame MAD can
    # reach 6 or 7 now and then; the flicker scored ~1000).
    settled = flicker[-30:]
    assert all(z is not None and z < 10 for z in settled)
    assert np.median(settled) < 3


def test_a_still_noiseless_image_scores_finite():
    motion = BandMotion(bands=4, baseline_frames=5)
    flat = np.full((16, 16), 100.0, dtype=np.float32)
    for k in range(8):
        out = motion.add(T0 + k * 33_333, flat, 16, READOUT_US)
    assert [z for _, z in out] == [0.0] * 4
    bumped = flat.copy()
    bumped[:4] += 1.0
    out = motion.add(T0 + 8 * 33_333, bumped, 16, READOUT_US)
    assert out[0][1] == pytest.approx(1.0 / MIN_SCALE)
    assert all(math.isfinite(z) for _, z in out)


def test_a_new_mode_or_a_stamp_that_does_not_advance_starts_over():
    motion = BandMotion(bands=4, baseline_frames=4, min_frames=1)
    a, b, c = noisy_frames(3, rows=8, cols=8)
    assert motion.add(T0, a, 8, READOUT_US) == []                # nothing to compare with
    assert motion.add(T0 + 33_333, b, 8, READOUT_US) == []       # no history yet
    # The same stamp again (or an older one): no time passed, no sample.
    assert motion.add(T0 + 33_333, c, 8, READOUT_US) == []
    assert motion.add(T0 + 10, c, 8, READOUT_US) == []
    assert len(motion.add(T0 + 66_666, a, 8, READOUT_US)) == 4
    assert motion.restarts == 2
    # A new size: the bands are other rows; it starts again from this frame.
    big = noisy_frames(3, rows=16, cols=8)
    assert motion.add(T0 + 99_999, big[0], 16, READOUT_US) == []
    assert motion.add(T0 + 133_332, big[1], 16, READOUT_US) == []   # history refilling
    assert len(motion.add(T0 + 166_665, big[2], 16, READOUT_US)) == 4
    assert motion.restarts == 3
    motion.reset()
    assert motion.previous is None and motion.frames == 0 and motion.restarts == 0


def test_band_motion_rejects_bad_input():
    with pytest.raises(ValueError):
        BandMotion(bands=0)
    with pytest.raises(ValueError):
        BandMotion(baseline_frames=2)
    with pytest.raises(ValueError):
        BandMotion(baseline_frames=10, min_frames=11)
    with pytest.raises(ValueError):
        BandMotion(min_scale=0)
    motion = BandMotion()
    with pytest.raises(ValueError):
        motion.add(T0, np.zeros(10), 10, READOUT_US)
    with pytest.raises(ValueError):
        motion.add(T0, np.zeros((10, 10)), 5, READOUT_US)


# -- camera_onset -------------------------------------------------------------------------------

def ramp_samples(start_us, cross_us, step_us=1_000.0, n=200, slope=0.01, noise=None):
    """z = 0 until cross_us - 6 / slope... precisely: z = slope * (t - t0)
    after t0 = cross_us - 6 / slope, so z crosses 6 at cross_us."""
    t = start_us + step_us * np.arange(n)
    t0 = cross_us - 6.0 / slope
    z = np.where(t > t0, slope * (t - t0), 0.0)
    if noise is not None:
        z = z + noise
    return list(zip(t.tolist(), z.tolist()))


def test_camera_onset_interpolates_a_linear_rise_exactly():
    samples = ramp_samples(0.0, 100_437.0, slope=0.002)
    assert camera_onset(samples, 50_000, 150_000, 6.0) == pytest.approx(100_437.0, abs=1e-6)
    # Any order in, same answer.
    shuffled = [samples[i] for i in np.random.default_rng(2).permutation(len(samples))]
    assert camera_onset(shuffled, 50_000, 150_000, 6.0) == pytest.approx(100_437.0, abs=1e-6)


def test_camera_onset_needs_a_rise_inside_the_window():
    samples = ramp_samples(0.0, 100_437.0, slope=0.002)
    # The rise is before the window: already moving at its start.
    assert camera_onset(samples, 120_000, 180_000, 6.0) is None
    # After it: nothing in the window crosses.
    assert camera_onset(samples, 10_000, 90_000, 6.0) is None
    # The samples begin inside the window: no telling what came before.
    assert camera_onset(samples, -10_000, 150_000, 6.0) is None
    assert camera_onset([], 0, 1, 6.0) is None


def test_one_flickering_band_is_not_an_onset():
    t = np.arange(0.0, 200_000.0, 1_000.0)
    z = np.zeros_like(t)
    z[50] = 30.0                   # one band at 50 ms
    z[120:] = 30.0                 # the real motion from 120 ms
    samples = list(zip(t, z))
    onset = camera_onset(samples, 20_000, 180_000, 6.0)
    assert onset == pytest.approx(119_000 + 6.0 / 30.0 * 1_000.0)
    assert camera_onset(samples, 20_000, 180_000, 6.0, confirm=0) == pytest.approx(
        49_000 + 6.0 / 30.0 * 1_000.0)


# -- TapAligner on the synthetic truth ----------------------------------------------------------

def biases(scene, results, lag_us):
    """Per valid tap: (camera onset - true tap - lag_us, IMU onset - true tap), us."""
    cam, imu = [], []
    for r in results:
        if r["valid"]:
            tap = scene.nearest_tap(r["event_us"])
            cam.append(r["camera_onset_us"] - lag_us - tap)
            imu.append(r["imu_onset_us"] - tap)
    return np.array(cam), np.array(imu)


def test_detection_biases_measured_against_the_truth():
    """How late the camera's onset is (its detection delay) and how early the
    IMU's is, on the truth, for a 3 px ringing. These are the numbers the
    module docstring quotes."""
    scene = scenario(1)
    aligner, results = scene.run(0)
    assert len(results) == len(scene.taps)
    assert all(r["valid"] for r in results), [r["reason"] for r in results]
    cam, imu = biases(scene, results, 0)
    # The camera onset is LATE, always, at this 2 ms exposure: the image has
    # to move before a band stands out of its noise. A few ms for this
    # ringing. (A long exposure moves it either way: see
    # test_a_long_exposure_reads_a_hard_tap_early_and_a_gentle_one_late.)
    assert np.all(cam > 0), cam
    assert 500 < np.median(cam) < 4_000, np.median(cam)
    assert np.max(cam) < 6_000
    # The IMU onset scatters by up to a sample period with the tap's phase,
    # slightly early on the median (linear interpolation from the last quiet
    # sample cuts the corner of the spike's steep rise).
    assert np.all(np.abs(imu) < 5_000), imu
    assert -3_000 < np.median(imu) < 1_000
    # So the lag reads late by the sum.
    lags = np.array([r["lag_us"] for r in results])
    assert np.median(lags) == pytest.approx(np.median(cam - imu), abs=1_000)
    assert 1_000 < np.median(lags) < 6_000


def test_a_long_exposure_reads_a_hard_tap_early_and_a_gentle_one_late():
    """A row integrates its whole exposure E and is stamped at its middle, so
    the rows stamped up to E/2 before a tap already show it: under a 30 ms
    exposure the 3 px ringing's onset reads EARLY (late at 2 ms), though
    never by more than E/2, and so does the lag. The blur weakens a gentle
    tap's change instead, and the 1 px ringing reads later than at 2 ms.
    These are the numbers the module docstring quotes for E = 30 ms, and
    why camera_tap_calib wants a short manual exposure."""
    exposure = 30_000.0
    hard = scenario(1, exposure_us=exposure, blur_samples=32)
    _, results = hard.run(0)
    assert len(results) == len(hard.taps)
    assert all(r["valid"] for r in results), [r["reason"] for r in results]
    cam, _ = biases(hard, results, 0)
    cam_short, _ = biases(scenario(1), scenario(1).run(0)[1], 0)
    assert np.median(cam_short) > 500, cam_short
    assert np.median(cam) < -1_500, cam
    assert np.all(cam > -exposure / 2), cam
    # The stamps are right (lag 0), yet the camera reads EARLY against the IMU.
    assert np.median([r["lag_us"] for r in results]) < -500

    gentle = scenario(5, amp=1.0, exposure_us=exposure, blur_samples=32)
    _, results = gentle.run(0)
    assert sum(r["valid"] for r in results) >= len(gentle.taps) - 1
    cam_gentle, _ = biases(gentle, results, 0)
    cam_gentle_short, _ = biases(scenario(5, amp=1.0), scenario(5, amp=1.0).run(0)[1], 0)
    assert np.median(cam_gentle) > np.median(cam_gentle_short) + 1_000
    assert np.all(cam_gentle > 0), cam_gentle


def test_a_gentler_ringing_is_seen_later():
    # One pixel instead of three: the image needs longer to move far enough.
    gentle = scenario(5, amp=1.0)
    _, results = gentle.run(0)
    assert sum(r["valid"] for r in results) >= len(gentle.taps) - 1
    cam_gentle, _ = biases(gentle, results, 0)
    cam_strong, _ = biases(scenario(1), scenario(1).run(0)[1], 0)
    assert np.median(cam_gentle) > np.median(cam_strong) + 2_000
    assert np.median(cam_gentle) < 15_000


@pytest.mark.parametrize("lag_us", [0, 20_000, -15_000])
def test_the_median_lag_recovers_the_stamp_lag(lag_us):
    # The method's bias is calibrated on one scene stamped right (seed 1),
    # then a different scene (other tap phases, frame phase, noise) stamped
    # lag_us late must come out at lag_us once that bias is taken off.
    _, calibration = scenario(1).run(0)
    bias = np.median([r["lag_us"] for r in calibration if r["valid"]])
    scene = scenario(2)
    aligner, results = scene.run(lag_us)
    assert len(results) == len(scene.taps)
    assert all(r["valid"] for r in results), [r["reason"] for r in results]
    median = aligner.median()
    assert median["valid"] and median["n"] == 10 and median["reason"] == ""
    assert median["lag_us"] - bias == pytest.approx(lag_us, abs=2_000)
    # Every tap on its own within a few ms of it, too.
    for r in results:
        assert r["lag_us"] - bias == pytest.approx(lag_us, abs=6_000)
        assert r["lag_us"] == pytest.approx(r["camera_onset_us"] - r["imu_onset_us"])
        assert r["imu_samples"] > 30 and r["camera_samples"] > 150
        assert r["camera_z"] > 50
    assert 0 < median["spread_us"] < 3_000
    assert median["first_us"] == results[-10]["imu_onset_us"]
    assert median["last_us"] == results[-1]["imu_onset_us"]
    assert median["correlation"] == 0.0


def test_stamps_shifted_by_a_lag_shift_every_tap_by_exactly_that():
    # Same scene, same frames: only the stamps move, and every onset with them.
    scene = scenario(3)
    _, right = scene.run(0)
    _, late = scene.run(20_000)
    assert [r["event_us"] for r in late] == [r["event_us"] for r in right]
    for a, b in zip(right, late):
        assert b["lag_us"] - a["lag_us"] == pytest.approx(20_000, abs=0.01)


def test_jpeg_decoded_frames_give_the_same_answer():
    # Through the real path: MJPEG (4:2:2, restart markers), decode at reduce 4.
    plain = scenario(4, n_taps=8)
    coded = scenario(4, n_taps=8, use_jpeg=True)
    _, a = plain.run(0, TapAligner(median_min=3))
    aligner, b = coded.run(0, TapAligner(median_min=3))
    assert all(r["valid"] for r in b), [r["reason"] for r in b]
    lag_plain = np.median([r["lag_us"] for r in a])
    lag_coded = np.median([r["lag_us"] for r in b])
    assert lag_coded == pytest.approx(lag_plain, abs=1_000)
    assert aligner.median()["valid"]


def test_max_onset_span_sits_between_the_blanking_and_a_missing_frame():
    for period, readout, bands in ((PERIOD_US, READOUT_US, 32), (PERIOD_US, 0.0, 32),
                                   (PERIOD_US, READOUT_US, 1), (16_667.0, 15_000.0, 8),
                                   (PERIOD_US, 5_000.0, 32)):
        # The widest gap between two frames' samples: the blanking and a band.
        normal = period - readout + readout / bands
        missing = normal + period              # a frame left out between them
        span = max_onset_span_us(period, readout, bands)
        assert span - normal == pytest.approx(period / 2)
        assert missing - span == pytest.approx(period / 2)
    assert max_onset_span_us(0.0, READOUT_US, 32) is None      # no period known yet
    # A readout longer than the period (a wrong parameter) counts as the period.
    assert max_onset_span_us(PERIOD_US, 50_000.0, 32) == pytest.approx(
        PERIOD_US / 2 + PERIOD_US / 32)
    with pytest.raises(ValueError):
        TapAligner(max_span_us=0)


def test_camera_onset_is_not_interpolated_across_a_missing_frame():
    samples = ramp_samples(0.0, 100_437.0, slope=0.002)
    # 37 ms of samples missing just where z rises through 6.
    gap = [(t, z) for t, z in samples if not 80_000 < t < 117_000]
    unchecked = camera_onset(gap, 50_000, 150_000, 6.0)
    assert unchecked is not None and abs(unchecked - 100_437.0) > 10_000
    assert camera_onset(gap, 50_000, 150_000, 6.0, max_span_us=20_000) is None
    # A gap before the window, or after the onset, does not matter.
    for lo, hi in ((5_000, 42_000), (110_000, 147_000)):
        other = [(t, z) for t, z in samples if not lo < t < hi]
        assert camera_onset(other, 50_000, 150_000, 6.0, max_span_us=20_000) == pytest.approx(
            100_437.0, abs=1e-6)


@pytest.mark.parametrize("after_gap", [
    [2.0] * 8,                    # back near its rest position for 8 ms
    [30.0, 2.0, 2.0],             # one band over, then near rest: no confirmed crossing
])
def test_a_gap_between_the_window_start_and_the_onset_rejects_it(after_gap):
    # The image starts to ring at 70 ms, inside 37 ms of missing samples
    # (60..97 ms). A ringing image passes back through where it rested, so
    # the samples just after the gap can read still (or cross for one band
    # only), and the first confirmed crossing comes after them: interpolated
    # there, across 1 ms, the onset came out valid and 30 to 35 ms late.
    t = np.arange(0.0, 200_000.0, 1_000.0)
    z = np.where(t >= 98_000, 30.0, 0.0)
    z[98:98 + len(after_gap)] = after_gap
    samples = [(ti, zi) for ti, zi in zip(t, z) if not 60_000 < ti < 97_000]
    unchecked = camera_onset(samples, 50_000, 150_000, 6.0)
    assert unchecked is not None and unchecked > 98_000
    assert camera_onset(samples, 50_000, 150_000, 6.0, max_span_us=20_000) is None
    # With the gap after the onset instead, the same samples give it.
    later = [(ti, zi) for ti, zi in zip(t, np.where(t >= 70_000, 30.0, 0.0))
             if not 80_000 < ti < 117_000]
    assert camera_onset(later, 50_000, 150_000, 6.0, max_span_us=20_000) == pytest.approx(
        69_000 + 6.0 / 30.0 * 1_000.0)


@pytest.mark.parametrize("before, length, reason", [
    (1, 3, "camera frame missing at the onset (gap "),
    (0, 8, "camera frames missing within +-100 ms of the tap (gap "),
    (1, 12, "camera frames missing within +-100 ms of the tap (gap "),
])
def test_a_run_of_frames_left_out_at_the_onset_never_gives_a_lag(before, length, reason):
    # camera_tap_calib leaves out frames whose FrameTiming is provisional: a
    # run of them after a drop the driver did not count (up to
    # timing.DROP_CONFIRM_FRAMES, 8), or a late burst. Here, around every
    # tap, `length` frames from `before` frames ahead of the one the onset
    # was seen in. Before: with the 3-frame hole 4 of the 16 taps came out
    # valid, 50 to 53 ms late (the ringing read still just after the hole
    # and crossed again a half-cycle later), and the 8- and 12-frame holes
    # gave "no camera motion", which after median_min taps in a row cleared
    # the median as if the camera no longer saw the taps.
    scene = scenario(1)
    _, clean = scene.run(0)
    times = np.array([t for t, _ in scene.frames])
    drop = set()
    for r in clean:
        first = int(np.searchsorted(times, r["camera_onset_us"])) - 1 - before
        drop.update(range(first, first + length))
    aligner, results = scene.run(0, drop=drop)
    assert len(results) == len(clean)
    for r in results:
        assert not r["valid"] and r["lag_us"] is None, r
        assert r["reason"].startswith(reason) or r["reason"] == (
            "no camera frames within +-100 ms of the tap"), r["reason"]
    assert any(r["reason"].startswith(reason) for r in results)
    assert aligner.no_motion == 0 and not aligner.cleared
    assert aligner.median()["reason"] == "0 valid taps in the last 300 s, 5 needed"


def test_a_frame_missing_at_the_onset_makes_the_tap_invalid():
    # Every other tap, the frame its camera onset was found in never reaches
    # BandMotion (a decoder that fell behind drops the oldest frame waiting;
    # a best-effort topic loses one). The next frame is then compared with
    # the one before the gap, and the crossing, interpolated across a gap a
    # period wider than the blanking, came out valid and up to ~24 ms off.
    scene = scenario(1)
    _, clean = scene.run(0)
    assert all(r["valid"] for r in clean)
    times = np.array([t for t, _ in scene.frames])
    drop = {int(np.argmin(np.abs(times - r["camera_onset_us"]))) for r in clean[::2]}
    aligner, results = scene.run(0, drop=drop)
    assert len(results) == len(clean)
    for i, (r, c) in enumerate(zip(results, clean)):
        if i % 2 == 0:
            assert not r["valid"] and r["lag_us"] is None and r["camera_onset_us"] is None
            assert r["reason"] == "camera frame missing at the onset (gap 37.5 ms)"
            # Two periods less the readout, plus a band (to the rounding of
            # the band edges).
            assert r["span_us"] == pytest.approx(
                2 * PERIOD_US - READOUT_US + READOUT_US / BANDS, abs=300)
        else:
            assert r["valid"], r["reason"]
            assert r["lag_us"] == pytest.approx(c["lag_us"], abs=500)
    # Neither "no camera motion" (which would clear the median) nor in it.
    assert aligner.valid_taps == len(clean) // 2 and aligner.no_motion == 0
    assert aligner.median()["valid"]
    # Without the limit the same taps came out valid, across the gap.
    _, unchecked = scene.run(0, TapAligner(), drop=drop)
    assert all(r["valid"] for r in unchecked)
    assert min(r["span_us"] for r in unchecked[::2]) > 30_000


def test_taps_the_camera_did_not_see_are_rejected_with_a_reason():
    # The rig rings after every other tap only: the others shook the IMU but
    # not the camera (a tap on the IMU's mount, say).
    taps = tap_times(7)
    scene = scenario(7, ring_taps=tuple(taps[::2]))
    aligner, results = scene.run(0)
    assert len(results) == len(taps)
    for i, r in enumerate(results):
        if i % 2 == 0:
            assert r["valid"], r["reason"]
        else:
            assert not r["valid"]
            assert r["reason"].startswith("no camera motion within +-100 ms of the tap")
            assert r["camera_onset_us"] is None and r["lag_us"] is None
            assert r["camera_z"] < 6
    median = aligner.median()
    # Unseen taps leave the median alone (none in a row reaches median_min).
    assert median["valid"] and median["n"] == 8
    assert aligner.taps == 16 and aligner.valid_taps == 8


def test_no_taps_no_lag():
    scene = scenario(1)
    aligner = TapAligner()
    motion = BandMotion()
    # Five quiet seconds before the first tap.
    stop_us = int(scene.taps[0]) - 200_000
    t, a = scene.imu_t, scene.imu_a
    for true_us, gray in scene.frames:
        if true_us > stop_us:
            break
        aligner.add_camera(motion.add(int(round(true_us)), gray, HEIGHT, READOUT_US))
    aligner.add_imu(t[t < stop_us], a[t < stop_us])
    assert aligner.update() == []
    median = aligner.median()
    assert not median["valid"] and median["n"] == 0 and median["lag_us"] == 0.0
    assert median["reason"] == "0 valid taps in the last 300 s, 5 needed"


def test_taps_that_keep_missing_the_camera_clear_the_median():
    # The camera's stamps jump 150 ms late halfway (a clock step): beyond
    # max_lag, every later tap finds no motion in its window, and after
    # median_min of them the old median is withdrawn.
    scene = scenario(2)
    aligner, motion = TapAligner(), BandMotion()
    results, j = [], 0
    half = int(scene.taps[7]) + 500_000
    for true_us, gray in scene.frames:
        stop = int(np.searchsorted(scene.imu_t, true_us + 16_000))
        aligner.add_imu(scene.imu_t[j:stop], scene.imu_a[j:stop])
        j = stop
        stamp = int(round(true_us)) + (150_000 if true_us > half else 0)
        aligner.add_camera(motion.add(stamp, gray, HEIGHT, READOUT_US))
        results += aligner.update()
        if len(results) == 8:
            assert aligner.median()["valid"]
    assert all(r["valid"] for r in results[:8])
    late = results[8:]
    assert late and not any(r["valid"] for r in late)
    assert all(r["reason"].startswith("no camera motion") for r in late)
    median = aligner.median()
    assert not median["valid"]
    assert median["reason"] == (
        "the last %d taps showed no camera motion within +-100 ms" % len(late))
    assert median["n"] == 0


def test_a_camera_that_stops_lets_the_taps_go_out_invalid():
    scene = scenario(1)
    aligner, motion = TapAligner(), BandMotion()
    # Frames until just before the third tap, the IMU for nine seconds more.
    third = int(scene.taps[2])
    for true_us, gray in scene.frames:
        if true_us > third - 50_000:
            break
        aligner.add_camera(motion.add(int(round(true_us)), gray, HEIGHT, READOUT_US))
    results = []
    for stop in range(T0 + 100_000, third + 9_000_000, 100_000):
        keep = (scene.imu_t >= stop - 100_000) & (scene.imu_t < stop)
        aligner.add_imu(scene.imu_t[keep], scene.imu_a[keep])
        results += [(stop, r) for r in aligner.update()]
    valid = [r for _, r in results if r["valid"]]
    stale = [(stop, r) for stop, r in results if not r["valid"]]
    assert len(valid) == 2
    assert len(stale) >= 2, "the taps after the camera stopped never went out"
    # The third tap: the camera's last frames show it still, then stop.
    assert stale[0][1]["reason"].startswith("no camera motion within +-100 ms of the tap")
    # Later ones: nothing at all.
    assert stale[1][1]["reason"].startswith("no camera frames within +-100 ms of the tap")
    for stop, r in stale:
        assert r["reason"].endswith("(camera frames stopped before the window ended)")
        # Each went out only once the camera had been missing camera_timeout_us
        # past its window, and within one look of that.
        due = r["imu_onset_us"] + 100_000 + aligner.camera_timeout_us
        assert due <= stop - 16_000 + 5_000 and stop <= due + 200_000 + 5_000


def test_a_camera_starting_late_cannot_vouch_for_the_first_tap():
    scene = scenario(1)
    aligner, motion = TapAligner(), BandMotion()
    first = int(scene.taps[0])
    results, j = [], 0
    for true_us, gray in scene.frames:
        stop = int(np.searchsorted(scene.imu_t, true_us + 16_000))
        aligner.add_imu(scene.imu_t[j:stop], scene.imu_a[j:stop])
        j = stop
        # The camera's samples start ~0.55 s before the first tap; BandMotion
        # needs half a second of frames, so its samples begin inside the window.
        if true_us > first - 550_000:
            aligner.add_camera(motion.add(int(round(true_us)), gray, HEIGHT, READOUT_US))
        results += aligner.update()
    assert not results[0]["valid"]
    assert results[0]["reason"] == "camera samples begin inside the window"
    assert all(r["valid"] for r in results[1:])


def test_a_tap_too_close_to_the_start_of_the_imu_data_is_flagged():
    scene = scenario(1)
    aligner, motion = TapAligner(), BandMotion()
    first = int(scene.taps[0])
    keep = scene.imu_t >= first - 300_000          # IMU data begins 0.3 s before the tap
    t, a = scene.imu_t[keep], scene.imu_a[keep]
    results, j = [], 0
    for true_us, gray in scene.frames:
        stop = int(np.searchsorted(t, true_us + 16_000))
        aligner.add_imu(t[j:stop], a[j:stop])
        j = stop
        aligner.add_camera(motion.add(int(round(true_us)), gray, HEIGHT, READOUT_US))
        results += aligner.update()
    assert results[0]["reason"] == "IMU data begins too close before the tap"
    assert not results[0]["valid"] and results[0]["lag_us"] is not None
    assert all(r["valid"] for r in results[1:])


def test_each_tap_is_measured_once_however_often_update_is_called():
    scene = scenario(1)
    aligner = TapAligner()
    _, once = scene.run(0)
    _, results = scene.run(0, aligner)
    assert [r["event_us"] for r in results] == [r["event_us"] for r in once]
    assert aligner.update() == [] and aligner.update() == []
    assert aligner.taps == len(scene.taps)
    # The buffers stayed bounded by their keep span, not the whole run.
    span = aligner.imu[-1][0] - aligner.imu[0][0]
    assert span <= aligner.keep_us + 1_000_000


def test_old_taps_leave_the_median():
    scene = scenario(1)
    aligner, results = scene.run(0, TapAligner(max_age_us=5_000_000))
    newest = int(scene.imu_t[-1])
    median = aligner.median(newest)
    # Only the taps of the last five seconds (before the IMU's newest stamp) count.
    recent = [r for r in results if r["valid"] and r["imu_onset_us"] >= newest - 5_000_000]
    assert 2 <= len(recent) <= 4
    assert median["n"] == len(recent) and not median["valid"]
    assert median["first_us"] == recent[0]["imu_onset_us"]
    assert median["lag_us"] == pytest.approx(np.median([r["lag_us"] for r in recent]))
    assert aligner.median(newest + 60_000_000)["n"] == 0


def test_aligner_rejects_bad_settings():
    for kwargs in ({"max_lag_us": 0}, {"baseline_us": 0}, {"min_gap_us": -1},
                   {"median_n": 3, "median_min": 4}, {"median_min": 0}, {"threshold": 0},
                   {"z_threshold": float("nan")}, {"confirm": -1}, {"camera_timeout_us": -1},
                   {"max_rise_us": 0}, {"max_span_us": -1.0}):
        with pytest.raises(ValueError):
            TapAligner(**kwargs)

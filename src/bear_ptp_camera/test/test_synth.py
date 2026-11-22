"""The rolling-shutter simulator against its own truth: the LED integral,
row timing, where an LED edge shows in a frame, motion, determinism."""

import math
import time
from fractions import Fraction

import numpy as np
import pytest

from bear_ptp_camera import jpeg
from bear_ptp_camera.synth import RollingShutterCamera, fraction_on, texture

REALTIME_US = 1_791_234_567_891_234   # a Unix-us stamp: float64 resolves only 0.25 us here


def flat_camera(**kwargs):
    """A camera looking at a uniform grey card, without noise: every row's
    light is exactly ambient * 0.5 + led_gain * (fraction of its exposure lit)."""
    width, height = kwargs.pop("width", 64), kwargs.pop("height", 240)
    kwargs.setdefault("noise", 0.0)
    return RollingShutterCamera(width=width, height=height,
                                scene=np.full((height, width), 0.5), **kwargs)


def crossing(profile, times, level):
    """The instant `profile` (one value per row) crosses `level`, by linear
    interpolation between the two rows around it, as a float on the times'
    scale relative to times[0] (so a realtime origin keeps its precision).
    Exactly one crossing is expected."""
    profile = np.asarray(profile, dtype=np.float64)
    above = profile >= level
    flips = np.flatnonzero(above[1:] != above[:-1])
    assert len(flips) == 1, "expected one crossing, found %d" % len(flips)
    i = flips[0]
    r = i + (level - profile[i]) / (profile[i + 1] - profile[i])
    rel = np.asarray(times, dtype=np.float64) - times[0]
    return rel[i] + (r - i) * (rel[i + 1] - rel[i])


def reference_fraction(edges, t0, t1):
    """fraction_on by brute force with exact rationals: the level is
    piecewise constant, so integrate it over every piece between the
    interval's ends and the edges inside it."""
    state = (not edges[0][1]) if edges else False
    if t0 == t1:
        for t, on in edges:
            if t <= t0:
                state = on
        return float(state)
    points = sorted({Fraction(t0), Fraction(t1)} | {Fraction(t) for t, _ in edges
                                                    if t0 < t < t1})
    total = Fraction(0)
    for a, b in zip(points, points[1:]):
        mid = (a + b) / 2
        level = state
        for t, on in edges:
            if Fraction(t) <= mid:
                level = on
        total += (b - a) * level
    return float(total / (Fraction(t1) - Fraction(t0)))


# -- fraction_on --------------------------------------------------------------------------

EDGES = [(100, True), (130, False), (200, True), (260, False)]


@pytest.mark.parametrize("t0, t1, expected", [
    (0, 50, 0.0),             # before the first edge: off (the first edge turns it on)
    (110, 120, 1.0),
    (90, 110, 0.5),
    (100, 130, 1.0),          # exactly one on-span
    (130, 200, 0.0),
    (0, 300, 90 / 300),
    (120, 210, 20 / 90),
    (250, 1000, 10 / 750),
    (300, 400, 0.0),
    (115, 115, 1.0),          # an instant: the level then
    (100, 100, 1.0),          # an edge at that instant has been taken
    (130, 130, 0.0),
    (50, 50, 0.0),
])
def test_fraction_on_known_values(t0, t1, expected):
    assert fraction_on(EDGES, t0, t1) == pytest.approx(expected, abs=1e-15)


def test_fraction_on_is_exact_for_integer_stamps():
    assert fraction_on([(1, True), (4, False)], 0, 7) == 3 / 7
    edges = [(REALTIME_US + 1, True), (REALTIME_US + 4, False)]
    assert fraction_on(edges, REALTIME_US, REALTIME_US + 7) == 3 / 7


def test_fraction_on_first_edge_falling_means_on_before():
    assert fraction_on([(100, False)], 0, 50) == 1.0
    assert fraction_on([(100, False)], 50, 150) == 0.5
    assert fraction_on([(100, False)], 150, 250) == 0.0


def test_fraction_on_without_edges_is_off():
    assert fraction_on([], 0, 1000) == 0.0
    assert fraction_on([], 5, 5) == 0.0


def test_fraction_on_repeated_and_simultaneous_edges():
    # On twice in a row stays on; an off and an on at the same instant
    # leave the later one in force.
    assert fraction_on([(0, True), (10, True), (20, False)], 0, 40) == 0.5
    assert fraction_on([(0, True), (10, False), (10, True), (20, False)], 0, 40) == 0.5
    assert fraction_on([(0, True), (10, False), (10, True)], 10, 10) == 1.0


def test_fraction_on_accepts_float_stamps_and_truthy_levels():
    assert fraction_on([(0.5, 1), (1.5, 0)], 0.0, 2.0) == pytest.approx(0.5)


def test_fraction_on_rejects_bad_input():
    with pytest.raises(ValueError):
        fraction_on(EDGES, 10, 5)
    with pytest.raises(ValueError):
        fraction_on([(20, True), (10, False)], 0, 30)


def test_fraction_on_against_an_exact_reference():
    rng = np.random.default_rng(7)
    for _ in range(300):
        times = sorted(int(t) for t in rng.integers(0, 1000, rng.integers(0, 8)))
        edges = [(t, bool(on)) for t, on in zip(times, rng.integers(0, 2, len(times)))]
        t0 = int(rng.integers(-50, 1050))
        t1 = t0 + int(rng.integers(0, 400))
        assert fraction_on(edges, t0, t1) == pytest.approx(reference_fraction(edges, t0, t1),
                                                           abs=1e-12)


# -- row timing ---------------------------------------------------------------------------

def test_frame_and_row_times():
    cam = RollingShutterCamera(width=8, height=241, period_us=33333.0, readout_us=30000.0,
                               first_frame_us=1_000_000)
    assert cam.frame_time_us(0) == 1_000_000
    assert cam.frame_time_us(3) == 1_000_000 + 3 * 33333.0
    assert cam.row_time_us() == 30000.0 / 240
    rows = cam.row_times_us(3)
    assert rows.shape == (241,) and rows.dtype == np.float64
    assert rows[120] == cam.frame_time_us(3)            # the middle row is the stamp
    assert rows[0] == pytest.approx(cam.frame_time_us(3) - 15000.0, abs=1e-6)
    assert rows[-1] - rows[0] == pytest.approx(30000.0, abs=1e-6)
    np.testing.assert_allclose(np.diff(rows), cam.row_time_us(), rtol=1e-9)


def test_even_height_centres_on_the_frame_time():
    cam = RollingShutterCamera(width=8, height=240, readout_us=23900.0)
    rows = cam.row_times_us(5)
    assert rows.mean() == pytest.approx(cam.frame_time_us(5), abs=1e-6)
    assert rows[119] < cam.frame_time_us(5) < rows[120]


def test_flip_rows_reads_the_bottom_row_first():
    straight = RollingShutterCamera(width=8, height=100, readout_us=9900.0)
    flipped = RollingShutterCamera(width=8, height=100, readout_us=9900.0, flip_rows=True)
    np.testing.assert_array_equal(flipped.row_times_us(2), straight.row_times_us(2)[::-1])
    assert flipped.row_times_us(2)[-1] < flipped.row_times_us(2)[0]


def test_a_single_row_and_a_global_shutter():
    one = RollingShutterCamera(width=8, height=1)
    assert one.row_time_us() == 0.0
    assert list(one.row_times_us(2)) == [one.frame_time_us(2)]
    global_shutter = RollingShutterCamera(width=8, height=50, readout_us=0.0)
    assert np.all(global_shutter.row_times_us(1) == global_shutter.frame_time_us(1))


def test_realtime_origin_keeps_row_precision():
    cam = RollingShutterCamera(width=8, height=240, first_frame_us=REALTIME_US)
    rel = cam.row_times_us(4) - REALTIME_US
    near = RollingShutterCamera(width=8, height=240).row_times_us(4)
    np.testing.assert_allclose(rel, near, atol=0.5)   # absolute floats: 0.25 us resolution
    with pytest.raises(AttributeError):
        cam.first_frame_us = 0


@pytest.mark.parametrize("kwargs", [
    dict(width=0), dict(height=0), dict(period_us=0.0), dict(readout_us=-1.0),
    dict(exposure_us=-1.0), dict(gamma=0.0), dict(noise=-0.1),
    dict(scene=np.zeros((10, 10))), dict(led_edges=[(5, True), (1, False)]),
])
def test_constructor_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        RollingShutterCamera(**kwargs)


# -- the LED, row by row --------------------------------------------------------------------

def edge_instant(cam, k, rows_from_middle):
    """An edge instant inside frame k's readout, between rows (not on one)."""
    return cam.frame_time_us(k) + (rows_from_middle + 0.37) * cam.row_time_us()


@pytest.mark.parametrize("flip_rows", [False, True])
@pytest.mark.parametrize("rising", [True, False])
@pytest.mark.parametrize("exposure_us", [300.0, 1000.0, 5000.0])
@pytest.mark.parametrize("origin", [0, REALTIME_US])
def test_led_half_way_row_is_the_edge_instant(flip_rows, rising, exposure_us, origin):
    # With an exposure of at least two row times the rows next to the
    # crossing both lie on the linear ramp, so interpolating between them
    # finds the edge exactly (up to rounding), before any gamma or noise.
    # At a realtime origin the absolute float64 row times themselves
    # resolve only 0.25 us (the LED integral inside is exact either way:
    # see the next test).
    tolerance = 1e-6 if origin == 0 else 0.5
    cam = flat_camera(exposure_us=exposure_us, first_frame_us=origin, flip_rows=flip_rows)
    assert exposure_us >= 2 * cam.row_time_us()
    k = 7
    edge = edge_instant(cam, k, -31)
    if isinstance(origin, int) and origin:
        edge = origin + int(round(edge - origin))   # an integer stamp, like a real one
    cam.set_led_edges([(edge - 10_000_000, not rising), (edge, rising)])
    times = cam.row_times_us(k)
    truth = float(edge - times[0])

    fraction = cam.led_fraction(k)
    assert crossing(fraction, times, 0.5) == pytest.approx(truth, abs=tolerance)
    # The same in the float32 light, between the off and on levels.
    light = cam.light(k).mean(axis=1)
    off, on = 0.5 * cam.ambient, 0.5 * cam.ambient + cam.led_gain
    assert crossing(light, times, (off + on) / 2) == pytest.approx(truth, abs=tolerance + 0.02)


def test_led_integral_loses_nothing_at_a_realtime_origin():
    # Edges are kept relative to first_frame_us, so the same relative edge
    # lights exactly the same fraction of every row at either origin.
    edges = [(1_000, True), (21_337, False), (40_001, True)]
    near = flat_camera(exposure_us=777.0, led_edges=edges)
    far = flat_camera(exposure_us=777.0, first_frame_us=REALTIME_US,
                      led_edges=[(REALTIME_US + t, on) for t, on in edges])
    for k in (0, 1):
        np.testing.assert_allclose(far.led_fraction(k), near.led_fraction(k), rtol=0, atol=1e-9)


@pytest.mark.parametrize("exposure_us", [0.0, 20.0, 100.0])
def test_short_exposure_puts_the_edge_within_half_a_row(exposure_us):
    cam = flat_camera(exposure_us=exposure_us)
    assert exposure_us < cam.row_time_us()
    for offset in (-80, -3, 0, 41):
        edge = edge_instant(cam, 2, offset)
        cam.set_led_edges([(edge, True)])
        times = cam.row_times_us(2)
        found = crossing(cam.led_fraction(2), times, 0.5)
        assert abs(found - (edge - times[0])) <= cam.row_time_us() / 2 + 1e-9


@pytest.mark.parametrize("exposure_us", [500.0, 1000.0, 2500.0, 6000.0])
def test_exposure_widens_the_ramp_to_exposure_over_row_time_rows(exposure_us):
    cam = flat_camera(exposure_us=exposure_us)
    edge = edge_instant(cam, 1, 0)
    cam.set_led_edges([(edge, True)])
    f = cam.led_fraction(1)
    ramp = np.flatnonzero((f > 0) & (f < 1))
    width_rows = exposure_us / cam.row_time_us()
    assert abs(len(ramp) - width_rows) <= 1
    # On the ramp the lit fraction grows by row_time / exposure per row.
    np.testing.assert_allclose(np.diff(f[ramp]), cam.row_time_us() / exposure_us, rtol=1e-9)
    # A brief pulse: rows whose exposure holds the whole pulse see pulse / E.
    cam.set_led_edges([(edge, True), (edge + 100, False)])
    assert cam.led_fraction(1).max() == pytest.approx(100 / exposure_us, rel=1e-9)


def test_flip_rows_reverses_the_frame():
    straight = flat_camera(exposure_us=800.0)
    flipped = flat_camera(exposure_us=800.0, flip_rows=True)
    edge = edge_instant(straight, 3, 50)
    for cam in (straight, flipped):
        cam.set_led_edges([(edge, True)])
    np.testing.assert_array_equal(flipped.light(3), straight.light(3)[::-1])
    # A rising edge lights the rows read after it: the bottom ones normally,
    # the top ones on an upside-down sensor.
    assert straight.led_fraction(3)[-1] == 1.0 and straight.led_fraction(3)[0] == 0.0
    assert flipped.led_fraction(3)[0] == 1.0 and flipped.led_fraction(3)[-1] == 0.0


def test_vectorised_led_matches_fraction_on_for_every_row():
    rng = np.random.default_rng(11)
    times = np.sort(rng.integers(0, 200_000, 30))
    edges = [(int(t), bool(i % 2 == 0)) for i, t in enumerate(times)]
    for exposure in (0.0, 50.0, 1234.5, 9000.0):
        cam = flat_camera(height=97, exposure_us=exposure, led_edges=edges, first_frame_us=0)
        for k in (0, 1, 3, 5):
            got = cam.led_fraction(k)
            rows = cam.row_times_us(k)
            want = [fraction_on(edges, t - exposure / 2, t + exposure / 2) for t in rows]
            np.testing.assert_allclose(got, want, atol=1e-12)


def test_an_edge_in_the_vertical_blanking_shows_in_no_row():
    # Readout 30 ms of a 33.3 ms period, 1 ms exposure: between the last
    # row of frame k and the first of frame k + 1 no row is exposing.
    cam = flat_camera(exposure_us=1000.0)
    edge = cam.frame_time_us(4) + cam.period_us / 2
    cam.set_led_edges([(edge, True)])
    assert np.all(cam.led_fraction(4) == 0.0)
    assert np.all(cam.led_fraction(5) == 1.0)


def test_add_led_edge_keeps_order():
    cam = flat_camera()
    cam.add_led_edge(1000, True)
    cam.add_led_edge(1000, False)
    cam.add_led_edge(5000, True)
    assert cam.led_edges == [(1000, True), (1000, False), (5000, True)]
    with pytest.raises(ValueError):
        cam.add_led_edge(4000, False)
    assert cam.led_fraction(0)[0] == fraction_on(cam.led_edges, cam.row_times_us(0)[0] - 500,
                                                 cam.row_times_us(0)[0] + 500)


def test_led_edge_survives_gamma_jpeg_and_linearize():
    # The whole path the LED calibration takes: render (gamma, 8 bits),
    # MJPEG, decode, linearize. Off and on reference frames normalise each
    # row, which cancels the textured scene; the edge stays within a small
    # fraction of a row.
    cam = RollingShutterCamera(width=160, height=240, exposure_us=1500.0, noise=0.0)
    k = 6
    edge = edge_instant(cam, k, 10)
    cam.set_led_edges([(edge - 1e6, False), (edge, True)])
    cam_off = RollingShutterCamera(width=160, height=240, exposure_us=1500.0, noise=0.0)
    cam_on = RollingShutterCamera(width=160, height=240, exposure_us=1500.0, noise=0.0,
                                  led_edges=[(0, True)])

    def profile(c, color):
        return jpeg.linearize(jpeg.decode_gray(c.jpeg(k, quality=95, color=color))).mean(axis=1)

    for color in (True, False):
        off, on, during = profile(cam_off, color), profile(cam_on, color), profile(cam, color)
        f = (during - off) / (on - off)
        times = cam.row_times_us(k)
        found = crossing(f, times, 0.5)
        assert abs(found - (edge - times[0])) < 0.2 * cam.row_time_us()


# -- the scene and motion -------------------------------------------------------------------

def test_texture():
    a = texture(320, 240, seed=1)
    assert a.shape == (240, 320) and a.dtype == np.float32
    assert a.min() >= 0.05 and a.max() <= 0.95
    np.testing.assert_array_equal(a, texture(320, 240, seed=1))
    assert not np.array_equal(a, texture(320, 240, seed=2))
    # Structure both ways, and smooth: neighbours are much closer than
    # random pixels.
    dx = np.abs(np.diff(a, axis=1)).mean()
    dy = np.abs(np.diff(a, axis=0)).mean()
    assert 0.5 < dx / dy < 2.0
    assert dx < 0.5 * np.abs(a - np.roll(a, (97, 131), axis=(0, 1))).mean()
    # Periodic: the wrap is as smooth as anywhere else.
    assert np.abs(a[:, 0] - a[:, -1]).mean() < 2 * dx
    assert texture(1, 1).shape == (1, 1)


def test_motion_is_visible_in_every_row_band():
    # The tap calibration measures motion per horizontal band of rows: a
    # one-pixel move must change every band of the default scene well
    # above the noise.
    cam = RollingShutterCamera(width=320, height=240, noise=0.0)
    still = cam.light(0)
    cam.shift = lambda t: 1.0
    moved = cam.light(0)
    bands = np.abs(moved - still).reshape(32, -1).mean(axis=1)
    assert bands.min() > 0.003   # vs 0.3 full-scale ambient: ~1% of the image's light


@pytest.mark.parametrize("pixels", [0, 1, 7, -3, 64 + 5, -64 * 2 - 1])
def test_whole_pixel_shift_moves_the_content_exactly(pixels):
    cam = RollingShutterCamera(width=64, height=48, noise=0.0)
    still = cam.light(2)
    cam.shift = lambda t: float(pixels)
    np.testing.assert_array_equal(cam.light(2), np.roll(still, pixels, axis=1))


@pytest.mark.parametrize("pixels", [0.25, 2.5, -1.75])
def test_sub_pixel_shift_interpolates(pixels):
    cam = RollingShutterCamera(width=64, height=48, noise=0.0, exposure_us=3000.0)
    still = cam.light(0)
    cam.shift = lambda t: pixels
    whole = math.floor(pixels)
    frac = pixels - whole
    want = (1 - frac) * np.roll(still, whole, axis=1) + frac * np.roll(still, whole + 1, axis=1)
    np.testing.assert_allclose(cam.light(0), want, atol=1e-6)


def test_rolling_shutter_skew():
    # Moving at v px/us with an instantaneous exposure, each row shows the
    # scene displaced by v times its own instant: the rows read later have
    # moved further, which is what a tap looks like row by row.
    cam = RollingShutterCamera(width=96, height=60, noise=0.0, exposure_us=0.0,
                               first_frame_us=REALTIME_US)
    velocity = 3e-4
    start = cam.frame_time_us(0) - 20_000
    cam.shift = lambda t: velocity * (t - start)
    got = cam.light(1)
    columns = np.arange(96)
    for r, t in enumerate(cam.row_times_us(1)):
        d = velocity * (t - start)
        want = np.interp(columns - d, np.arange(-96, 192),
                         np.tile(cam.scene[r], 3)) * cam.ambient
        np.testing.assert_allclose(got[r], want, atol=2e-6)


def test_motion_blur_spreads_a_sharp_edge_over_the_travel():
    # A card with one dark-to-bright step (and the wrap-around step back):
    # moving 4 px during the exposure turns each step into a 4-px ramp; an
    # instantaneous exposure keeps it at most a pixel wide.
    scene = np.full((8, 64), 0.2)
    scene[:, 32:] = 0.8
    velocity = 1e-3                                   # px per us: 4 px in 4 ms

    def ramp_columns(exposure_us):
        cam = RollingShutterCamera(width=64, height=8, noise=0.0, scene=scene, readout_us=0.0,
                                   exposure_us=exposure_us, shift=lambda t: velocity * t + 0.5)
        row = cam.light(3)[0] / cam.ambient
        return int(np.count_nonzero((row > 0.201) & (row < 0.799)))

    assert ramp_columns(0.0) <= 2                     # two steps, one mixed pixel each
    assert 2 * 3 <= ramp_columns(4000.0) <= 2 * 5


def test_motion_blur_averages_across_the_exposure():
    cam = RollingShutterCamera(width=128, height=40, noise=0.0, exposure_us=4000.0)
    velocity = 1e-3                                   # 4 px during one exposure
    cam.shift = lambda t: velocity * t
    blurred = cam.light(0)
    sharp_cam = RollingShutterCamera(width=128, height=40, noise=0.0, exposure_us=0.0)
    # The mean of the frame over the exposure: compare with 64 instants
    # (each an instantaneous frame).
    fine = np.zeros_like(blurred)
    for j in range(64):
        offset = ((j + 0.5) / 64 - 0.5) * 4000.0
        sharp_cam.shift = lambda t, o=offset: velocity * (t + o)
        fine += sharp_cam.light(0) / 64
    assert np.abs(blurred - fine).max() < 0.01 * cam.ambient
    # A constant displacement blurs nothing, however long the exposure.
    cam.shift = lambda t: 2.0
    still = RollingShutterCamera(width=128, height=40, noise=0.0, exposure_us=4000.0)
    np.testing.assert_array_equal(cam.light(0), np.roll(still.light(0), 2, axis=1))


def test_shift_written_for_scalars_works():
    vector = RollingShutterCamera(width=64, height=48, noise=0.0,
                                  shift=lambda t: np.where(t > 10_000, 3.0, 0.0))
    scalar = RollingShutterCamera(width=64, height=48, noise=0.0,
                                  shift=lambda t: 3.0 if t > 10_000 else 0.0)
    trig = RollingShutterCamera(width=64, height=48, noise=0.0,
                                shift=lambda t: 2.0 * math.sin(t / 5000.0))
    for k in (0, 1):
        np.testing.assert_array_equal(scalar.light(k), vector.light(k))
    assert trig.light(1).shape == (48, 64)


# -- render, jpeg, determinism ---------------------------------------------------------------

def test_render_is_the_gamma_encoded_light():
    cam = RollingShutterCamera(width=80, height=60, noise=0.0, led_edges=[(-50_000, True)])
    out = cam.render(0)
    assert out.dtype == np.uint8 and out.shape == (60, 80)
    want = np.rint(255.0 * np.clip(cam.light(0), 0, 1).astype(np.float64) ** (1 / 2.2))
    assert np.abs(out.astype(int) - want).max() <= 1
    np.testing.assert_allclose(jpeg.linearize(out), cam.light(0), atol=2.2 / 255)


def test_render_clips_overexposure():
    cam = RollingShutterCamera(width=16, height=16, noise=0.0, led_gain=5.0,
                               led_edges=[(-50_000, True)])
    assert np.all(cam.render(0) == 255)
    dark = RollingShutterCamera(width=16, height=16, noise=0.0, ambient=0.0)
    assert np.all(dark.render(0) == 0)


def test_noise_has_the_stated_size():
    # On a uniform card at linear 0.5: d(code)/d(light) is known there, so
    # the code's spread gives the noise's.
    quiet = flat_camera(width=200, height=200, ambient=1.0, led_gain=0.0)
    noisy = flat_camera(width=200, height=200, ambient=1.0, led_gain=0.0, noise=0.01)
    slope = 255.0 / 2.2 * 0.5 ** (1 / 2.2 - 1)
    spread = (noisy.render(0).astype(float) - quiet.render(0)).std() / slope
    assert spread == pytest.approx(0.01, rel=0.05)


def test_frames_are_deterministic():
    a = RollingShutterCamera(seed=5, led_edges=[(10_000, True)])
    b = RollingShutterCamera(seed=5, led_edges=[(10_000, True)])
    late = b.render(9)                          # call order does not matter
    np.testing.assert_array_equal(a.render(3), b.render(3))
    np.testing.assert_array_equal(a.render(9), late)
    assert a.jpeg(3) == b.jpeg(3)
    assert not np.array_equal(a.render(3), a.render(4))      # fresh noise per frame
    other = RollingShutterCamera(seed=6, led_edges=[(10_000, True)])
    assert not np.array_equal(other.scene, a.scene)
    assert not np.array_equal(other.render(3), a.render(3))
    assert RollingShutterCamera(seed=-1).render(-2).shape == (240, 320)


def test_jpeg_is_an_elp_like_mjpeg_frame():
    cam = RollingShutterCamera(width=160, height=120)
    data = cam.jpeg(0)
    assert jpeg.is_jpeg(data) and jpeg.has_dht(data)
    sof = [bytes(data[s:e]) for m, s, e in jpeg.segments(data) if m == 0xC0][0]
    assert sof[9] == 3 and sof[11] == 0x21          # three components, Y sampled 2x1 (4:2:2)
    # The default noise is pixel to pixel, which JPEG smooths a little.
    decoded = jpeg.decode_gray(data)
    assert np.abs(decoded - cam.render(0)).mean() < 3.0
    gray = cam.jpeg(0, color=False)
    assert len(gray) < len(data)
    assert np.abs(jpeg.decode_gray(gray) - cam.render(0)).mean() < 3.0


def test_render_speed():
    # Vectorised, not a Python loop over the pixels, which would take seconds
    # a frame. A 640x480 frame renders in ~2 ms still and ~2.5 ms moving on an
    # M4; a Raspberry Pi 4 is roughly 8 to 12 times slower (jpeg.py's
    # estimate; not measured on one), more with the camera and IMU services
    # running beside the tests, so 20 ms was within reach of its ordinary
    # speed. Whether FakeSource keeps up with 30 fps depends on the host:
    # the bounds leave the Pi ~5x over its projected times and catch only a
    # gross regression.
    cam = RollingShutterCamera(width=640, height=480, led_edges=[(5_000, True)])
    moving = RollingShutterCamera(width=640, height=480, shift=lambda t: 1e-3 * t)
    for c in (cam, moving):
        c.render(0)
    best = {}
    for name, c in (("still", cam), ("moving", moving)):
        best[name] = min(_timed(c.render, k) for k in range(5))
    assert best["still"] < 0.1 and best["moving"] < 0.25, best


def _timed(fn, *args):
    start = time.perf_counter()
    fn(*args)
    return time.perf_counter() - start

"""The LED calibration's analysis against a rolling-shutter camera whose truth is exact.

synth.RollingShutterCamera renders frames whose every row's exposure window
is known; the LED edges are put on its clock; each frame is stamped the way
the camera node would stamp it with some delay_used while the camera's true
delay is d_true (stamp = true middle-row mid-exposure + d_true - d_used),
and goes through the ELP's MJPEG (4:2:2, restart markers), the decoder and
the gamma curve before the analysis sees it. The measured delay must come
back within 20 us of d_true and the row time within 1 %, whatever delay
the stamps were made with.

Frames are decoded only when their stamp + delay_used lies within max_lag
of an edge, as the node decides it, so the frames rendered are the ones the
node would decode.
"""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from bear_ptp_camera import jpeg
from bear_ptp_camera.led_analysis import (AT_WINDOW_EDGE, BETWEEN_FRAMES, DROPPED,
                                          FEW_CONTRAST_ROWS, FIT_RESTARTED, FIT_SETTLED,
                                          IMAGE_EDGE, IMPRECISE, MISSING_FRAME, NO_CONTRAST,
                                          NO_LED_CHANGE, NO_SUPPORT, POOR_FIT, TOO_FEW_FRAMES,
                                          UNSTEADY, WRONG_DIRECTION, Edge, EdgeMeasurement,
                                          FitWatch, FrameRows, LedCalibrator, fit_transition,
                                          robust_line, transition_row)
from bear_ptp_camera.synth import RollingShutterCamera
from bear_ptp_camera.timing import FrameClock, frame_stamp_us

T0 = 1_791_234_567_000_000      # a realtime-clock origin (float64 resolves 0.25 us here)
PERIOD_US = 1e6 / 30            # 30 fps
READOUT_US = 30_000.0           # first to last row: 3.3 ms of vertical blanking at 30 fps


# -- helpers -----------------------------------------------------------------------------------

def ramp(n, r0, w, rising=True, direction=1, off=0.2, on=0.7):
    """Exact profiles of a frame catching an edge at row r0, ramp w rows
    wide: (off, during, on). direction +1: the new state grows with the row."""
    r = np.arange(n, dtype=np.float64)
    g = np.clip(0.5 + direction * (r - r0) / w, 0.0, 1.0)     # fraction in the new state
    f = g if rising else 1.0 - g                               # fraction LED on
    off_p = np.full(n, off)
    on_p = np.full(n, on)
    return off_p, off_p + f * (on_p - off_p), on_p


def led_edges(n, seed, start_us=T0 + 300_000, spacing_us=500_000, jitter_us=50_000):
    """led_sync's pattern: on, off, on, ... every spacing + uniform(0, jitter)."""
    rng = random.Random(seed)
    t, on, out = start_us, False, []
    for _ in range(n):
        t += spacing_us + rng.randint(0, jitter_us)
        on = not on
        out.append((t, on))
    return out


def in_blanking(k, readout_us=READOUT_US, period_us=PERIOD_US):
    """An instant in the vertical blanking after frame k (no row of frame k
    or k + 1 is exposing then, for exposures under the blanking)."""
    return int(round(T0 + k * period_us + readout_us / 2 + (period_us - readout_us) / 2))


def simulate(d_true, d_used, *, width=320, height=270, readout_us=READOUT_US,
             period_us=PERIOD_US, exposure_us=1000.0, n_edges=40, seed=1, edges=None,
             flip_rows=False, reduce=1, noise=0.01, quality=90, camera_gamma=2.2, gamma=2.2,
             led_gain=0.6, ambient=0.3, source="jpeg", imprecise=(), invert=False,
             drop_frames=(), stamp_errors=None, exposure_known=True, min_edges=20,
             max_lag_us=150_000, calibrator=None):
    """Run the calibration on synthetic frames. Returns the camera, the
    calibrator, its result and the edges (t_us, on).

    source: "jpeg" (the full path: MJPEG encode, decode at `reduce`,
    linearize), or "light" (the rendered linear light itself, row blocks
    averaged as a decode at `reduce` would: no noise, gamma or JPEG)."""
    edges = edges if edges is not None else led_edges(n_edges, seed)
    cam = RollingShutterCamera(width=width, height=height, period_us=period_us,
                               readout_us=readout_us, exposure_us=exposure_us,
                               first_frame_us=T0, led_edges=edges, led_gain=led_gain,
                               ambient=ambient, gamma=camera_gamma, noise=noise, seed=seed,
                               flip_rows=flip_rows)
    cal = calibrator or LedCalibrator(min_edges=min_edges, max_lag_us=max_lag_us)
    for i, (t, on) in enumerate(edges):
        cal.add_edge(Edge(t, on != invert, precise=i not in imprecise))
    stamp_errors = stamp_errors or {}
    last = max(t for t, _ in edges) + max_lag_us + 3 * period_us + abs(d_true)
    decoded = []
    for k in range(int((last - T0) / period_us) + 1):
        stamp = int(round(cam.frame_time_us(k) + d_true - d_used)) + stamp_errors.get(k, 0)
        key = stamp + d_used
        if k in drop_frames:
            continue
        if not any(abs(key - t) <= max_lag_us for t, _ in edges):
            cal.poll(latest_us=key)      # the node's "tick": frames have got this far
            continue
        if source == "jpeg":
            gray = jpeg.decode_gray(cam.jpeg(k, quality=quality), reduce)
            profile = jpeg.linearize(gray, gamma).mean(axis=1)
        else:
            light = cam.light(k).mean(axis=1, dtype=np.float64)
            rows = height // reduce
            profile = light[:rows * reduce].reshape(rows, reduce).mean(axis=1)
        cal.add_frame(FrameRows(stamp, float(d_used), exposure_us, exposure_known, height,
                                profile, reduce))
        decoded.append(k)
        cal.poll()
    cal.poll(flush=True)
    return SimpleNamespace(cam=cam, cal=cal, result=cal.result(), edges=edges,
                           decoded=decoded, d_true=d_true, d_used=d_used)


def true_row_time(height=270, readout_us=READOUT_US):
    return readout_us / (height - 1)


def assert_calibrated(run, row_time, delay_tol=20.0, row_tol=0.01):
    r = run.result
    assert r["valid"], r
    assert abs(r["delay_us"] - run.d_true) <= delay_tol, r
    assert abs(r["row_time_us"] - row_time) <= row_tol * abs(row_time), r
    assert r["lag_us"] == pytest.approx(r["delay_us"] - r["delay_used_us"])
    assert r["delay_used_us"] == run.d_used
    assert abs(r["lag_us"] - (run.d_true - run.d_used)) <= delay_tol
    assert r["readout_us"] == pytest.approx(abs(r["row_time_us"]) * (r["height"] - 1))
    assert r["offset_us"] == pytest.approx(-r["delay_us"])


# -- transition_row: one frame ------------------------------------------------------------------

@pytest.mark.parametrize("r0, w", [(100.0, 9.0), (123.37, 33.0), (57.6, 1.5), (150.2, 120.0),
                                   (12.0, 33.0), (226.5, 33.0)])
@pytest.mark.parametrize("rising", [True, False])
@pytest.mark.parametrize("direction", [1, -1])
def test_transition_row_finds_an_exact_ramp(r0, w, rising, direction):
    # Ramps cut by the first or last row (12.0 and 226.5 with w 33) still
    # have their visible part on the line, and so their centre.
    off, during, on = ramp(240, r0, w, rising, direction)
    row, reason, width = transition_row(off, during, on, rising)
    assert reason == ""
    assert row == pytest.approx(r0, abs=1e-6)
    assert width == pytest.approx(w, rel=1e-6)
    fit = fit_transition(off, during, on, rising)
    assert fit.direction == direction
    assert fit.rms < 1e-9
    assert fit.contrast == pytest.approx(0.5)


def test_transition_row_step_sharper_than_a_row():
    # 50 us of exposure at 111 us a row: at most one row is mixed. The
    # width cannot be measured (it stays a row or so), the centre still can.
    for r0 in (100.05, 100.4, 100.5, 100.93):
        off, during, on = ramp(200, r0, 0.45, True)
        row, reason, width = transition_row(off, during, on, True)
        assert reason == ""
        assert abs(row - r0) <= 0.5, (r0, row)
        assert 1.0 <= width <= 2.0


def test_transition_row_noise_averages_out():
    # Row noise of 0.4 % of the LED's contrast: each centre within a tenth
    # of a row, no bias over many frames.
    rng = np.random.default_rng(3)
    errors = []
    for _ in range(200):
        r0 = rng.uniform(40, 200)
        off, during, on = ramp(240, r0, 20.0, True)
        noisy = [p + rng.normal(0, 0.002, p.size) for p in (off, during, on)]
        row, reason, _ = transition_row(*noisy, True)
        assert reason == ""
        errors.append(row - r0)
    errors = np.array(errors)
    assert np.abs(errors).max() < 0.1
    assert abs(errors.mean()) < 0.01


def test_transition_row_uses_only_the_rows_the_led_lights():
    # The LED lights rows 60..180 only: the others (no contrast, would be
    # 0/0) are left out, and the ramp inside is found exactly.
    n = 240
    off, during, on = ramp(n, 111.3, 15.0, False)
    dark = np.r_[0:60, 181:n]
    for p in (during, on):
        p[dark] = off[dark]
    fit = fit_transition(off, during, on, False)
    assert fit.reason == ""
    assert fit.rows == 121
    assert fit.r0 == pytest.approx(111.3, abs=1e-6)


def test_min_contrast_is_relative_to_the_best_row():
    n = 200
    off, during, on = ramp(n, 100.0, 10.0, True)
    on = on.copy()
    on[:20] = off[:20] + 0.03 * 0.5        # rows the LED barely reaches: 3 % of the best
    during = off + np.clip(0.5 + (np.arange(n) - 100.0) / 10.0, 0, 1) * (on - off)
    assert fit_transition(off, during, on, True, min_contrast=0.05).rows == n - 20
    assert fit_transition(off, during, on, True, min_contrast=0.01).rows == n


def test_transition_in_rows_the_led_does_not_light():
    # Two lit bands, the edge's ramp in the unlit rows between them: the old
    # state above, the new below, but nothing says where in between.
    n = 240
    off, during, on = ramp(n, 110.0, 6.0, True)
    dark = np.r_[0:20, 61:160, 201:n]
    for p in (during, on):
        p[dark] = off[dark]
    row, reason, _ = transition_row(off, during, on, True)
    assert row is None and reason == NO_SUPPORT


@pytest.mark.parametrize("which", ["off", "on", "ramp beyond the last row",
                                   "ramp before the first row"])
def test_between_frames(which):
    n = 240
    if which == "off":
        off, _, on = ramp(n, 100.0, 9.0)
        during = off.copy()
    elif which == "on":
        off, _, on = ramp(n, 100.0, 9.0)
        during = on.copy()
    elif which == "ramp beyond the last row":
        off, during, on = ramp(n, n + 2.0, 9.0)       # last rows a third lit at most
    else:
        off, during, on = ramp(n, -2.0, 9.0)
    row, reason, _ = transition_row(off, during, on, True)
    assert row is None and reason == BETWEEN_FRAMES


def test_ramp_centre_at_the_image_edge():
    off, during, on = ramp(100, 1.0, 1.5)
    assert transition_row(off, during, on, True)[:2] == (None, IMAGE_EDGE)
    off, during, on = ramp(100, 97.6, 1.5)
    assert transition_row(off, during, on, True)[:2] == (None, IMAGE_EDGE)
    # margin_rows 0 takes them.
    row, reason, _ = transition_row(off, during, on, True, margin_rows=0)
    assert reason == "" and row == pytest.approx(97.6)


def test_no_contrast_and_too_few_contrast_rows():
    off = np.full(100, 0.3)
    assert transition_row(off, off, off, True)[:2] == (None, NO_CONTRAST)
    # The "on" frame darker than the "off" one: not the LED.
    assert transition_row(off, off, off - 0.1, True)[:2] == (None, NO_CONTRAST)
    on = off.copy()
    on[40:44] += 0.4                  # four rows lit
    assert transition_row(off, off, on, True)[:2] == (None, FEW_CONTRAST_ROWS)


def test_poor_fit_is_rejected():
    # Both states, but in bands (a scene that moved), not a ramp.
    n = 240
    off, _, on = ramp(n, 100.0, 9.0)
    g = (np.arange(n) // 20) % 2 == 0
    during = np.where(g, on, off)
    row, reason, _ = transition_row(off, during, on, True)
    assert row is None and reason == POOR_FIT


def test_transition_row_rejects_mismatched_profiles():
    with pytest.raises(ValueError):
        transition_row(np.zeros(10), np.zeros(11), np.zeros(10), True)
    with pytest.raises(ValueError):
        transition_row(np.zeros((2, 5)), np.zeros((2, 5)), np.zeros((2, 5)), True)


# -- robust_line ----------------------------------------------------------------------------------

def test_robust_line_recovers_slope_and_both_intercepts_through_outliers():
    rng = np.random.default_rng(1)
    x = rng.uniform(-130, 130, 60)
    rising = np.arange(60) % 2 == 0
    y = 111.5 * x + np.where(rising, 5030.0, 4970.0) + rng.normal(0, 3.0, 60)
    y[[3, 17, 40]] += [33_333.0, -33_333.0, 900.0]    # frames mismatched, a stamp hiccup
    fit = robust_line(x, y, rising)
    assert fit["slope"] == pytest.approx(111.5, abs=0.05)
    assert fit["intercept_rising"] == pytest.approx(5030.0, abs=2.0)
    assert fit["intercept_falling"] == pytest.approx(4970.0, abs=2.0)
    assert fit["offset"] == pytest.approx(5000.0, abs=1.5)
    assert not fit["inliers"][[3, 17, 40]].any()
    assert fit["inliers"].sum() == 57
    assert 2.0 < fit["rms"] < 4.0
    assert fit["r_squared"] > 0.9999
    # The standard errors describe the scatter: the truth within 4 of them.
    assert abs(fit["slope"] - 111.5) < 4 * fit["slope_stderr"]
    assert abs(fit["offset"] - 5000.0) < 4 * fit["offset_stderr"]


def test_robust_line_exact_data_keeps_every_point():
    # Residuals of zero must not make the scatter zero and reject everything.
    x = np.linspace(-100, 100, 30)
    rising = np.ones(30, dtype=bool)
    fit = robust_line(x, -30.2 * x - 16_000.0, rising)
    assert fit["inliers"].all()
    assert fit["slope"] == pytest.approx(-30.2)
    assert fit["offset"] == pytest.approx(-16_000.0)
    assert fit["intercept_falling"] is None


def test_robust_line_needs_three_points():
    assert robust_line([1.0, 2.0], [1.0, 2.0], [True, False]) is None


# -- LedCalibrator end to end: MJPEG, gamma, noise, a textured scene -----------------------------

@pytest.fixture(scope="module")
def early():
    # The ELP's bridge streaming rows as they are read: the first packet
    # leaves before the middle row is read, so the delay is negative. The
    # node used none.
    return simulate(-16_000, 0.0, seed=2)


def test_negative_delay(early):
    assert_calibrated(early, true_row_time())
    r = early.result
    assert r["lag_us"] < 0          # stamps 16 ms early: the camera is faster than assumed
    assert r["n"] >= 20 and r["n_rising"] and r["n_falling"]
    assert r["outliers"] == 0
    assert r["residual_rms_us"] < 10.0
    assert r["r_squared"] > 0.9999
    assert r["measured_exposure_us"] == pytest.approx(1000.0, rel=0.05)
    assert r["exposure_us"] == 1000.0 and r["exposure_known"] is True
    # Some of 40 random edges fall in the 3.3 ms blanking (10 % of the time).
    assert r["skipped"].get(BETWEEN_FRAMES, 0) >= 1
    assert r["n"] + sum(r["skipped"].values()) + r["outliers"] == 40
    assert r["edges"] == 40
    assert r["rows_min"] < 0.2 * 269 and r["rows_max"] > 0.8 * 269


@pytest.mark.parametrize("d_true, d_used", [(5_000, 0.0), (40_000, 0.0), (40_000, 39_000.0)])
def test_positive_delays(d_true, d_used):
    run = simulate(d_true, d_used, seed=3)
    assert_calibrated(run, true_row_time())
    assert run.result["lag_us"] > 0     # the published stamps are late


def test_delay_used_wrong_by_50_ms_still_matches_the_right_frames():
    runs = [simulate(5_000, d_used, seed=4) for d_used in (55_000.0, -45_000.0)]
    for run in runs:
        assert_calibrated(run, true_row_time())
        assert run.result["lag_us"] == pytest.approx(5_000 - run.d_used, abs=20)
        rt = true_row_time()
        for m in run.cal.measurements:
            # The frame that was used is the one that really caught the edge,
            # at the row that was really exposing then.
            k = round((m.frame_stamp_us - (run.d_true - run.d_used) - T0) / PERIOD_US)
            rows = run.cam.row_times_us(k)
            assert rows[0] - 500 <= m.edge_us <= rows[-1] + 500
            true_row = (m.edge_us - run.cam.frame_time_us(k)) / rt + (270 - 1) / 2
            assert m.row == pytest.approx(true_row, abs=0.5)
            assert m.y_us == pytest.approx(m.x_rows * rt - 5_000, abs=60)
    # The stamps differ by 100 ms between the two runs; the measurements do not.
    a, b = (r.result for r in runs)
    assert a["delay_us"] == pytest.approx(b["delay_us"], abs=1e-6)
    assert a["n"] == b["n"]


def test_1080_rows_at_the_elp_row_time():
    # 1080p30: ~30.2 us a row, 0.72 ms of blanking (narrow frames for speed:
    # the rows are what matters).
    readout = 30.2 * 1079
    run = simulate(-16_000, 0.0, width=64, height=1080, readout_us=readout, seed=5)
    assert_calibrated(run, 30.2)
    assert run.result["readout_us"] == pytest.approx(readout, rel=0.01)


def test_upside_down_sensor_gives_a_negative_row_time():
    run = simulate(5_000, 0.0, flip_rows=True, seed=6)
    assert_calibrated(run, -true_row_time())
    assert run.result["row_time_us"] < 0
    assert run.result["readout_us"] > 0


@pytest.mark.parametrize("reduce", [2, 4])
def test_decoded_at_reduce(reduce):
    run = simulate(5_000, 0.0, reduce=reduce, seed=7)
    assert_calibrated(run, true_row_time())
    assert run.result["reduce"] == reduce


@pytest.mark.parametrize("reduce", [1, 2, 4, 8])
def test_exact_light_maps_decoded_rows_to_full_rows(reduce):
    # Without JPEG, noise or gamma the analysis is exact: a decoded row at
    # reduce n is the mean of full rows j*n .. j*n + n - 1, centred at
    # j*n + (n - 1)/2.
    run = simulate(-7_000, 1_234.0, source="light", noise=0.0, reduce=reduce, seed=8,
                   n_edges=30)
    assert_calibrated(run, true_row_time(), delay_tol=1.0, row_tol=1e-4)
    assert run.result["residual_rms_us"] < 5.0
    assert run.result["rising_delay_us"] == pytest.approx(-7_000, abs=1.0)
    assert run.result["falling_delay_us"] == pytest.approx(-7_000, abs=1.0)


def test_noise_and_a_faint_led():
    run = simulate(5_000, 0.0, led_gain=0.08, noise=0.03, seed=9)
    assert_calibrated(run, true_row_time())


def test_gamma_mismatch_cancels_between_rising_and_falling():
    # The camera's curve is not the 2.2 assumed: each kind of edge is biased
    # by tens of microseconds, in opposite directions, and their mean is not.
    run = simulate(5_000, 0.0, camera_gamma=1.8, seed=10)
    assert_calibrated(run, true_row_time())
    r = run.result
    assert r["rising_delay_us"] - r["falling_delay_us"] > 20.0
    assert r["delay_us"] == pytest.approx(0.5 * (r["rising_delay_us"] + r["falling_delay_us"]))


@pytest.mark.parametrize("exposure_us", [10_000.0, 50.0])
def test_long_and_short_exposures(exposure_us):
    # 10 ms: a ramp of 90 rows, two frames partly lit when the edge is near
    # a frame's end. 50 us: under half a row, a step.
    run = simulate(5_000, 0.0, exposure_us=exposure_us, seed=11)
    assert_calibrated(run, true_row_time())
    assert run.result["measured_exposure_us"] == pytest.approx(
        max(exposure_us, true_row_time()), rel=0.1)


# -- edges that cannot be measured --------------------------------------------------------------

def test_edges_in_the_blanking_and_imprecise_ones_are_counted():
    edges = led_edges(30, seed=12)
    blank = [in_blanking(int((edges[-1][0] - T0) / PERIOD_US) + 15 * i) for i in range(1, 7)]
    edges += [(t, i % 2 == 0) for i, t in enumerate(blank)]
    imprecise = {3, 10, 21}
    run = simulate(5_000, 0.0, edges=edges, imprecise=imprecise, seed=12, min_edges=15)
    r = run.result
    assert r["skipped"][IMPRECISE] == 3
    assert r["edges"] == len(edges) - 3
    assert r["skipped"][BETWEEN_FRAMES] >= 6
    assert not any(m.edge_us in blank for m in run.cal.measurements)
    assert not any(m.edge_us == edges[i][0] for i in imprecise for m in run.cal.measurements)
    assert_calibrated(run, true_row_time())


def test_a_dropped_transition_frame_is_a_missing_frame():
    # Edges at frames' middle rows; the frames that caught three of them never arrive.
    ks = [10 + 15 * i for i in range(8)]
    edges = [(int(round(T0 + k * PERIOD_US)), i % 2 == 0) for i, k in enumerate(ks)]
    run = simulate(0, 0.0, edges=edges, drop_frames={ks[1], ks[4], ks[6]}, seed=13,
                   max_lag_us=120_000)
    assert run.result["skipped"] == {MISSING_FRAME: 3}
    assert run.result["n"] == 5


def test_no_led_in_view():
    run = simulate(5_000, 0.0, led_gain=0.0, n_edges=10, seed=14)
    r = run.result
    assert r["skipped"] == {NO_LED_CHANGE: 10}
    assert r["n"] == 0 and not r["valid"]
    assert r["delay_us"] is None
    assert r["reason"].startswith("0 of 20 edges measured; 10 skipped as no LED change")
    assert "LED in view" in r["reason"]


def test_inverted_edges_are_the_wrong_direction():
    # led_sync's active_low the wrong way round: "rising" edges darken.
    run = simulate(5_000, 0.0, invert=True, n_edges=10, seed=15)
    assert run.result["skipped"] == {WRONG_DIRECTION: 10}
    assert "active_low" in run.result["reason"]


def test_a_delay_beyond_max_lag_finds_no_step():
    # The transition is 200 ms after the edge in the frames' own time: the
    # window around the edge holds one LED state only.
    run = simulate(-200_000, 0.0, n_edges=8, seed=16)
    assert run.result["n"] == 0
    assert set(run.result["skipped"]) == {NO_LED_CHANGE}


@pytest.mark.parametrize("d_true", [120_000, -120_000])
def test_a_delay_past_the_windows_reach_is_at_the_window_edge(d_true):
    # max_lag 150 ms reaches a true delay of 150 - 33.3 (a frame) - 15 (half
    # the readout) = 101.7 ms. Past that the step between the LED's states
    # falls at the window's first or last frame, which is alone on its side
    # and so reads as clean whether it caught the edge or not. Those edges
    # are skipped as at the window edge, with a hint to raise max_lag_ms
    # (not as between frames, with one about the exposure), and raising it
    # measures them.
    run = simulate(d_true, 0.0, n_edges=40, seed=31)
    r = run.result
    assert BETWEEN_FRAMES not in r["skipped"]
    assert r["skipped"][AT_WINDOW_EDGE] >= 20 > r["n"]
    assert not r["valid"]
    assert "skipped as at the window edge" in r["reason"]
    assert "raise max_lag_ms" in r["reason"] and "exposure" not in r["reason"]
    wider = simulate(d_true, 0.0, n_edges=40, seed=31, max_lag_us=200_000)
    assert AT_WINDOW_EDGE not in wider.result["skipped"]
    assert_calibrated(wider, true_row_time())


def test_a_frame_caught_partway_alone_at_the_window_edge():
    # The window's last frame caught the edge: alone on the new side it sets
    # that side's level itself, so no frame looks partway. With the clean
    # frame after it in the window too, the same edge is measured.
    off, during, on = ramp(20, 10.0, 4.0)
    stamps = [T0 - 90_000 + i * 33_333 for i in range(7)]      # the last at +110 ms
    profiles = [off] * 5 + [during, on]
    for max_lag_us, want in ((100_000, AT_WINDOW_EDGE), (150_000, "")):
        cal = LedCalibrator(max_lag_us=max_lag_us)
        for stamp, profile in zip(stamps, profiles):
            cal.add_frame(FrameRows(stamp, 0.0, 1000.0, True, 20, profile))
        measurement, reason = cal.measure(Edge(T0, True))
        assert reason == want
        if not want:
            assert measurement.row == pytest.approx(10.0, abs=0.01)


def test_edges_closer_than_max_lag_are_unsteady():
    # An off edge 60 ms after each on edge: every window holds both.
    edges = []
    for i in range(6):
        t = T0 + 400_000 + i * 600_000 + i * 7_000
        edges += [(t, True), (t + 60_000, False)]
    run = simulate(0, 0.0, edges=edges, seed=17)
    assert run.result["n"] == 0
    assert run.result["skipped"].get(UNSTEADY, 0) >= 6


def test_a_stamp_hiccup_is_an_outlier():
    # One transition frame's stamp 3 ms off (a bad frame-period fit): that
    # edge leaves the line and the delay stands.
    edges = led_edges(30, seed=18)
    e, _ = edges[7]
    k = int(round((e - T0) / PERIOD_US))
    run = simulate(5_000, 0.0, edges=edges, seed=18,
                   stamp_errors={k - 1: 3_000, k: 3_000, k + 1: 3_000})
    assert run.result["outliers"] >= 1
    assert_calibrated(run, true_row_time())


def test_unknown_exposure_is_reported():
    run = simulate(5_000, 0.0, exposure_known=False, n_edges=25, seed=19)
    assert run.result["exposure_known"] is False
    assert run.result["valid"]


# -- LedCalibrator bookkeeping ------------------------------------------------------------------

def frame(stamp_us, level, rows=20, delay_us=0.0, height=None, reduce=0):
    return FrameRows(stamp_us, delay_us, 1000.0, True, height or rows,
                     np.full(rows, float(level)), reduce)


def test_an_edge_waits_until_frames_are_past_it():
    cal = LedCalibrator(min_edges=3, max_lag_us=100_000)
    cal.add_edge(Edge(T0 + 1_000_000, True))
    for i in range(5):
        cal.add_frame(frame(T0 + 900_000 + i * 33_333, 0.1))
    assert cal.poll() == [] and cal.pending == 1
    # A frame not decoded (far from every edge) still moves time on.
    assert cal.poll(latest_us=T0 + 1_099_999) == [] and cal.pending == 1
    cal.poll(latest_us=T0 + 1_100_000)
    assert cal.pending == 0
    assert cal.result()["skipped"] == {NO_LED_CHANGE: 1}


def test_flush_measures_what_is_waiting():
    cal = LedCalibrator(max_lag_us=100_000)
    cal.add_edge(Edge(T0, True))
    cal.add_edge(Edge(T0 + 500_000, False))
    assert cal.poll() == []
    cal.poll(flush=True)
    assert cal.pending == 0
    assert cal.result()["skipped"] == {TOO_FEW_FRAMES: 2}


def test_frames_in_any_order_give_the_same_answer():
    edges = led_edges(24, seed=20)
    cam = RollingShutterCamera(width=96, height=270, readout_us=READOUT_US, exposure_us=1000.0,
                               first_frame_us=T0, led_edges=edges, noise=0.0)
    frames = []
    for k in range(int((edges[-1][0] - T0 + 300_000) / PERIOD_US)):
        stamp = int(round(cam.frame_time_us(k)))
        if any(abs(stamp - t) <= 150_000 for t, _ in edges):
            frames.append(FrameRows(stamp, 0.0, 1000.0, True, 270,
                                    cam.light(k).mean(axis=1, dtype=np.float64)))
    results = []
    for order in (frames, frames[::-1], random.Random(1).sample(frames, len(frames))):
        cal = LedCalibrator(min_edges=10)
        for t, on in edges:
            cal.add_edge(Edge(t, on))
        for f in order:
            cal.add_frame(f)
        cal.poll(flush=True)
        results.append(cal.result())
    assert results[0]["n"] >= 15
    for r in results[1:]:
        assert r["n"] == results[0]["n"]
        assert r["delay_us"] == pytest.approx(results[0]["delay_us"], abs=1e-6)


def test_duplicate_frames_and_edges_are_taken_once():
    cal = LedCalibrator()
    cal.add_frame(frame(T0, 0.1))
    cal.add_frame(frame(T0, 0.1))
    assert cal.frames == 1 and cal.duplicates == 1
    cal.add_edge(Edge(T0 + 10, True))
    cal.add_edge(Edge(T0 + 10, True))
    assert cal.pending == 1 and cal.edges == 1


def test_another_frame_size_starts_over():
    cal = LedCalibrator()
    cal.add_frame(frame(T0, 0.1, rows=20))
    cal.add_edge(Edge(T0 + 50_000, True))
    cal.add_frame(frame(T0 + 33_333, 0.1, rows=40))
    assert cal.resets == 1
    assert cal.frames == 1 and cal.pending == 0
    assert cal.height == 40
    assert cal.result()["resets"] == 1


def test_frame_validation():
    cal = LedCalibrator()
    with pytest.raises(ValueError):
        cal.add_frame(FrameRows(T0, 0.0, 1000.0, True, 20, np.zeros((4, 5))))
    with pytest.raises(ValueError):
        cal.add_frame(FrameRows(T0, 0.0, 1000.0, True, 20, np.zeros(0)))
    with pytest.raises(ValueError):
        # 20 rows at reduce 2 are 10 decoded rows, not 7.
        cal.add_frame(FrameRows(T0, 0.0, 1000.0, True, 20, np.zeros(7), 2))
    with pytest.raises(ValueError):
        cal.add_frame(FrameRows(T0, 0.0, 1000.0, True, 4, np.array([0.1, math.nan, 0, 0])))
    with pytest.raises(ValueError):
        cal.add_frame(FrameRows(T0, math.inf, 1000.0, True, 4, np.zeros(4)))
    # reduce inferred from the sizes: 1080 rows decoded at 8 are 135.
    cal.add_frame(FrameRows(T0, 0.0, 1000.0, True, 1080, np.zeros(135)))
    assert cal.reduce == 8


@pytest.mark.parametrize("kwargs", [dict(min_edges=1), dict(max_lag_us=0),
                                    dict(reject_sigma=0), dict(min_contrast=1.0),
                                    dict(margin_rows=-1)])
def test_calibrator_settings_are_checked(kwargs):
    with pytest.raises(ValueError):
        LedCalibrator(**kwargs)


def test_waiting_edges_and_frames_are_bounded():
    cal = LedCalibrator(max_pending=3, max_frames=50, max_lag_us=100_000)
    for i in range(5):
        cal.add_edge(Edge(T0 + i * 1_000_000, True))
    assert cal.pending == 3
    assert cal.result()["skipped"] == {DROPPED: 2}
    # Hours of frames with no edge near them: only a few seconds are kept.
    cal = LedCalibrator(max_lag_us=100_000)
    for i in range(3000):
        cal.add_frame(frame(T0 + i * 33_333, 0.1))
        cal.poll()
    assert cal.frames <= int((100_000 + 2_000_000) / 33_333) + 2


def test_result_before_and_below_min_edges():
    cal = LedCalibrator(min_edges=20)
    r = cal.result()
    assert r["valid"] is False and r["n"] == 0 and r["delay_us"] is None
    assert r["reason"] == "0 of 20 edges measured"
    run = simulate(5_000, 0.0, n_edges=12, seed=21)
    r = run.result
    assert not r["valid"]
    assert r["reason"] == "%d of 20 edges measured" % r["n"]    # no hint: most were measured
    assert abs(r["delay_us"] - 5_000) <= 20      # the numbers are there, just not yet trusted


def test_edges_on_too_few_rows_do_not_fit_a_row_time():
    # Every edge at the same row (a period locked to the frame rate).
    cal = LedCalibrator(min_edges=5)
    for i in range(10):
        cal._measurements.append(EdgeMeasurement(
            edge_us=T0 + i, rising=i % 2 == 0, frame_stamp_us=T0, row=100.0 + i * 0.1,
            x_rows=-34.0 + i * 0.1, y_us=-5000.0, width_rows=9.0, contrast=0.5))
    cal.height = 270
    r = cal.result()
    assert not r["valid"] and "rows" in r["reason"]


def test_only_one_kind_of_edge_is_valid_with_a_note():
    cal = LedCalibrator(min_edges=5)
    cal.height = 270
    for i in range(10):
        x = -120.0 + 25.0 * i
        cal._measurements.append(EdgeMeasurement(
            edge_us=T0 + i, rising=True, frame_stamp_us=T0, row=x + 134.5, x_rows=x,
            y_us=111.5 * x - 5000.0, width_rows=9.0, contrast=0.5, delay_used_us=100.0))
    r = cal.result()
    assert r["valid"] and "only rising" in r["reason"]
    assert r["falling_delay_us"] is None
    assert r["delay_us"] == pytest.approx(5000.0) == r["rising_delay_us"]
    assert r["lag_us"] == pytest.approx(4900.0)


# -- FitWatch: only frames of a settled frame-period fit ------------------------------------------

def test_fit_watch_settles_when_the_camera_says_its_fit_holds():
    # A fixed wait is not enough: a camera near its URB lock needs up to
    # twice its URB phase cycle, and one closer never gets there. Only
    # uvc_camera knows the cycle, and FrameTiming.fit_settled says it.
    P = PERIOD_US
    watch = FitWatch()
    assert watch.settle_us == 0.0
    assert watch.waiting() == "waiting for the camera's FrameTiming"
    # Not ready (the stamps are the driver's own).
    assert watch.update(False, False, 0, P, T0) == []
    assert watch.waiting() == "waiting for the camera's frame fit to be ready"
    # Ready, for five minutes, far past the 120 s a fixed wait gave, but
    # not settled: nothing counts.
    for k in range(30, 9001, 30):
        assert watch.update(True, False, k, P, T0 + k * P) == []
    assert watch.waiting() == (
        "waiting for the camera's frame fit to settle (FrameTiming.fit_settled): it has run "
        "300 s since it (re)started; \"uvc_camera: timing\" in /diagnostics says how long it "
        "still needs, or which fit_window_s would hold it")
    assert not watch.settled and not watch.accepts_frame(T0 + 9000 * P)
    assert not watch.accepts_edge(T0 + 9100 * P, 100_000)
    # fit_settled without fit_ready is not a settled fit (the node never
    # sends that).
    assert watch.update(False, True, 9001, P, T0 + 9001 * P) == [FIT_RESTARTED]
    assert watch.update(True, False, 9002, P, T0 + 9002 * P) == []
    # Settled: measured from this frame on.
    assert watch.update(True, True, 9003, P, T0 + 9003 * P) == [FIT_SETTLED]
    assert watch.settled and watch.since_us == T0 + 9003 * P and watch.waiting() == ""
    assert watch.accepts_frame(T0 + 9003 * P) and not watch.accepts_frame(T0 + 9003 * P - 1)
    # An edge counts once every frame within max_lag of it is the settled fit's.
    assert watch.accepts_edge(T0 + 9003 * P + 100_000, 100_000)
    assert not watch.accepts_edge(T0 + 9003 * P + 99_999, 100_000)
    assert watch.update(True, True, 9004, P, T0 + 9004 * P) == []
    assert watch.restarts == 1 and watch.reason == "fit_ready dropped at index 9001"


def test_fit_watch_settle_us_is_a_wait_on_top_of_fit_settled():
    P = PERIOD_US
    watch = FitWatch(10e6)
    assert watch.update(True, False, 30, P, T0 + 30 * P) == []
    assert watch.update(True, True, 60, P, T0 + 60 * P) == []
    assert watch.waiting() == ("waiting for the camera's frame fit to settle: it is settled, but "
                               "has run 2 of the 10 s settle_s asks for since it (re)started")
    assert watch.update(True, True, 299, P, T0 + 9_966_667) == []
    assert watch.update(True, True, 300, P, T0 + 10_000_000) == [FIT_SETTLED]
    assert watch.since_us == T0 + 10_000_000 and watch.waiting() == ""
    # Run long enough but not settled: still waits.
    late = FitWatch(10e6)
    assert late.update(True, False, 600, P, T0) == []
    assert late.update(True, True, 601, P, T0 + P) == [FIT_SETTLED]


def test_fit_watch_starts_over_when_the_fit_does():
    P = PERIOD_US
    watch = FitWatch()
    for k in range(100):
        watch.update(True, True, 1000 + k, P, T0 + k * P)
    assert watch.settled
    # fit_ready drops: the fit restarted (index 0), or the camera reopened.
    assert watch.update(False, False, 0, P, T0 + 100 * P) == [FIT_RESTARTED]
    assert not watch.settled and watch.since_us is None and watch.restarts == 1
    assert watch.reason == "fit_ready dropped at index 0"
    assert not watch.accepts_frame(T0 + 100 * P)
    # Ready from index 30 (1 s), settled from 60.
    events = [watch.update(k >= 30, k >= 60, k, P, T0 + (100 + k) * P) for k in range(1, 61)]
    assert events[-1] == [FIT_SETTLED] and sum(events, []) == [FIT_SETTLED]
    assert watch.since_us == T0 + 160 * P
    for k in range(61, 2001):
        assert watch.update(True, True, k, P, T0 + (100 + k) * P) == []
    # The index goes back by more than a second of frames with fit_ready
    # still true (the FrameTimings of a restart missed): a restart too.
    # This frame says the new fit is settled: measured from here.
    assert watch.update(True, True, 900, P, T0 + 2101 * P) == [FIT_RESTARTED, FIT_SETTLED]
    assert watch.reason == "its frame index went back from 2000 to 900"
    assert watch.restarts == 2 and watch.since_us == T0 + 2101 * P


def test_fit_watch_takes_a_drop_of_fit_settled_for_a_restart():
    # uvc_camera's verdict stopped holding with the fit still ready: the
    # stamps may be moving again, and what was measured on them goes.
    P = PERIOD_US
    watch = FitWatch()
    assert watch.update(True, True, 4000, P, T0) == [FIT_SETTLED]
    for k in range(1, 100):
        assert watch.update(True, True, 4000 + k, P, T0 + k * P) == []
    assert watch.update(True, False, 4100, P, T0 + 100 * P) == [FIT_RESTARTED]
    assert watch.reason == "fit_settled dropped at index 4100"
    assert not watch.settled and watch.since_us is None and watch.restarts == 1
    assert not watch.accepts_frame(T0 + 100 * P)
    assert watch.waiting().startswith("waiting for the camera's frame fit to settle "
                                      "(FrameTiming.fit_settled): it has run 137 s")
    # Not settled again is not another restart; settled again starts anew.
    assert watch.update(True, False, 4101, P, T0 + 101 * P) == []
    assert watch.update(True, True, 4400, P, T0 + 400 * P) == [FIT_SETTLED]
    assert watch.restarts == 1 and watch.since_us == T0 + 400 * P


def test_fit_watch_ignores_an_index_given_twice():
    # Placed by time (timing.FrameClock's fallback when the driver's
    # sequence runs ahead) a frame delivered late takes the index after a
    # skip, and is moved back when the next one turns out to be that
    # frame: the next one may repeat its index. Only more than a second
    # back is a restart.
    P = PERIOD_US
    watch = FitWatch()
    assert watch.update(True, True, 500, P, T0) == [FIT_SETTLED]
    assert watch.update(True, True, 502, P, T0 + 2 * P) == []
    assert watch.update(True, True, 502, P, T0 + 3 * P) == []
    assert watch.update(True, True, 501, P, T0 + 4 * P) == []
    assert watch.update(True, True, 472, P, T0 + 5 * P) == []         # 29 frames back: < 1 s
    assert watch.restarts == 0 and watch.settled
    assert watch.update(True, True, 441, P, T0 + 6 * P) == [FIT_RESTARTED, FIT_SETTLED]


def test_fit_watch_says_when_the_fit_never_gets_ready():
    watch = FitWatch()
    watch.update(False, False, 600, PERIOD_US, T0)    # 20 s of frames, never ready: dejitter off
    assert watch.waiting() == ("waiting for the camera's frame fit: not ready 20 s after it "
                               "started (is uvc_camera's dejitter off?)")
    for bad in (math.nan, 0.0, -1.0):
        assert FitWatch(0.0).update(True, True, 100, bad, T0) == [FIT_SETTLED]   # 0 s >= 0 s
        assert FitWatch(1.0).update(True, True, 100, bad, T0) == []    # never, with no period


def test_fit_watch_starts_over_when_the_clock_steps_back_past_the_settling():
    # The realtime clock stepped back an hour: the fit (on the raw clock)
    # goes on, but every frame would now look older than the settling.
    P = PERIOD_US
    watch = FitWatch()
    assert watch.update(True, True, 100, P, T0) == [FIT_SETTLED]
    for k in range(1, 301):
        assert watch.update(True, True, 100 + k, P, T0 + k * P) == []
    # Half a second back, still after the settling: the frames still count.
    assert watch.update(True, True, 401, P, T0 + 301 * P - 500_000) == []
    events = watch.update(True, True, 402, P, T0 + 302 * P - 3_600e6)
    assert events == [FIT_RESTARTED, FIT_SETTLED]
    assert watch.reason.startswith("the frames' stamps went back 3599.5 s")
    assert watch.since_us == T0 + 302 * P - 3_600e6
    assert watch.accepts_frame(T0 + 303 * P - 3_600e6)


@pytest.mark.parametrize("settle_us", [-1.0, math.nan, math.inf])
def test_fit_watch_settle_must_be_finite_and_not_negative(settle_us):
    with pytest.raises(ValueError):
        FitWatch(settle_us)


def test_fit_watch_follows_the_camera_nodes_frame_clock():
    # The real fit, fed the driver's sequence as uvc_camera feeds it, on a
    # camera 100 ppm fast (a URB phase cycle of 1333 / 100 = 13 s) with
    # 0..4 ms URB lag, and every 97th frame a 100 ms stall that delivers
    # the frames behind it in a burst: no restart is seen while the fit
    # runs, it settles when FrameFit.settled says so (max(window, 2 C) +
    # 10 s here), and a gap of more than max_gap_frames (30) restarts both.
    rng = np.random.default_rng(4)
    period = PERIOD_US / (1 + 100e-6)
    clock = FrameClock(PERIOD_US, window_s=20.0)
    watch = FitWatch()
    settled_at, last = None, 0
    for k in range(1500):
        lag = 4000.0 * rng.random() + (100_000.0 if k % 97 == 50 else 0.0)
        last = max(last + 300, int(T0 + k * period + lag))
        fit = clock.add(last, k)
        events = watch.update(fit.ready, fit.settled, fit.index, fit.period_us, fit.fitted_us)
        assert watch.settled == fit.settled
        if events:
            assert events == [FIT_SETTLED] and settled_at is None
            settled_at = k
    assert clock.resets == 0 and clock.skipped == 0 and watch.restarts == 0
    cycle_s = (4000.0 / 3) / 100.0                  # m = 3 at 30 fps, 100 ppm off the lock
    assert settled_at == pytest.approx((2 * cycle_s + 10.0) * 1e6 / period, abs=10)
    fit = clock.add(int(T0 + 1540 * period), 1540)          # 39 frames missing
    assert fit.reset and fit.index == 0
    assert watch.update(fit.ready, fit.settled, fit.index, fit.period_us,
                        fit.fitted_us) == [FIT_RESTARTED]


def uvc_like_stamps(ideal_us, seed, phase_us, irq_us=30.0, stall_p=0.002):
    """uvcvideo's driver stamps for frames whose first packet is ready at
    ideal_us: the end of the 4 ms URB that carries it (URBs end at phase_us
    + n * 4000 on the host's clock), plus interrupt latency and now and
    then a 1-3 ms stall; whole microseconds, increasing."""
    rng = np.random.default_rng(seed)
    end = phase_us + 4000.0 * np.ceil((ideal_us - phase_us) / 4000.0)
    late = end + rng.exponential(irq_us, ideal_us.size)
    late += np.where(rng.random(ideal_us.size) < stall_p,
                     rng.uniform(1000.0, 3000.0, ideal_us.size), 0.0)
    out = np.floor(np.maximum.accumulate(late)).astype(np.int64)
    for i in range(1, out.size):
        out[i] = max(out[i], out[i - 1] + 1)
    return out


@pytest.mark.parametrize("ppm, urb_phase_us, seed, total_s", [(12.0, 2600.0, 3, 260.0),
                                                              (-15.0, 300.0, 5, 215.0)])
def test_never_valid_on_a_fit_that_does_not_yet_hold_the_true_line(
        ppm, urb_phase_us, seed, total_s):
    # camera_led_calib as it gates the calibration, on the camera node's
    # own fit (timing.FrameClock, uvc_camera's settings, fed the driver's
    # sequence) over uvcvideo-like stamps of a 30 fps camera 12 or 15 ppm
    # from its URB lock (cycles of 111 and 89 s). Its fit holds the true
    # line only after twice the cycle; until then its stamps are up to a
    # millisecond off. Gated by a fixed 120 s (settle_s), this calibration
    # said "valid" at 135-140 s, 960 us (+12 ppm) and -770 us (-15 ppm)
    # off. Gated by FrameTiming.fit_settled it waits, and every valid
    # result is the true delay.
    d_true, exposure_us, height = -16_000.0, 1000.0, 270
    period = PERIOD_US / (1 + ppm * 1e-6)
    n = int(total_s * 1e6 / period)
    rng = np.random.default_rng(seed)
    t, on, edges = T0 + 1_500_000, False, []
    while t < T0 + (total_s + 1) * 1e6:
        t += 500_000 + int(rng.integers(0, 50_000))
        on = not on
        edges.append((t, on))
    cam = RollingShutterCamera(width=16, height=height, period_us=period,
                               readout_us=READOUT_US, exposure_us=exposure_us,
                               first_frame_us=T0, led_edges=edges, noise=0.0, seed=seed)
    truth = T0 + np.arange(n) * period
    kernel = uvc_like_stamps(truth + exposure_us / 2 + d_true, seed + 77, urb_phase_us)
    clock = FrameClock(PERIOD_US, window_s=120.0, min_frames=30, min_span_s=1.0,
                       early_reset_us=1000)
    cal = LedCalibrator(min_edges=20, max_lag_us=150_000)
    watch = FitWatch()
    next_edge, results, settled_s = 0, [], None
    for k in range(n):
        fit = clock.add(int(kernel[k]), k)
        stamp = frame_stamp_us(fit.fitted_us, 0.0, exposure_us)
        if watch.update(fit.ready, fit.settled, fit.index, fit.period_us, stamp):
            cal.reset()
            if watch.settled and settled_s is None:
                settled_s = (truth[k] - T0) / 1e6
        while next_edge < len(edges) and edges[next_edge][0] <= kernel[k]:
            if watch.accepts_edge(edges[next_edge][0], 150_000):
                cal.add_edge(Edge(*edges[next_edge]))
            next_edge += 1
        if watch.accepts_frame(stamp) and not fit.provisional:
            nearby = edges[max(0, next_edge - 3):next_edge + 3]
            if any(abs(stamp - e) <= 150_000 for e, _ in nearby):
                cal.add_frame(FrameRows(stamp, 0.0, exposure_us, True, height,
                                        cam.light(k).mean(axis=1, dtype=np.float64), 1))
                cal.poll()
            else:
                cal.poll(latest_us=stamp)
        if k % 150 == 0 or k == n - 1:            # every 5 s, as the node reports
            if watch.settled:
                results.append(((truth[k] - T0) / 1e6, cal.result()))
    assert clock.resets == 0 and watch.restarts == 0
    # Far past the fixed 120 s (2 C + 10 s: 232 and 188 s).
    assert settled_s is not None and settled_s > 180.0
    valid = [(t_s, r) for t_s, r in results if r["valid"]]
    for t_s, r in valid:
        assert abs(r["delay_us"] - d_true) <= 50.0, (t_s, r["delay_us"] - d_true)
    assert valid and valid[-1][0] >= total_s - 5.0 and valid[-1][1]["n"] >= 20

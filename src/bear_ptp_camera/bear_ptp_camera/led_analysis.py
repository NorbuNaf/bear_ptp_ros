"""The camera's delay from an LED switched at known instants, seen row by row.

What is measured
----------------
led_sync switches an LED and publishes each edge's instant e on the
realtime clock, to a few microseconds. A rolling shutter exposes its rows
one after another, so the edge shows partway down one frame: rows whose
exposure ended before e saw the old state, rows whose exposure began after
it the new one, and the rows in between saw the new state for a fraction of
their exposure, a linear ramp across E / row_time rows (E = exposure). The
ramp's centre r0 is the row whose MID-exposure was the edge instant.

The camera node stamps every frame with T = F - delay_used - E / 2 (the
middle row's mid-exposure, if delay_used is right), and row r was
mid-exposure at T_true + (r - (H - 1) / 2) * row_time. So for each edge,
with x = r0 - (H - 1) / 2 and

    y = e - (T + delay_used)  =  x * row_time - delay_true

(T + delay_used = F - E / 2 does not depend on the delay the node used, so
neither does y). A straight line through (x, y) over many edges gives the
row time as its slope (negative when the bottom row is read first: an
upside-down sensor) and -delay_true as its intercept, at the middle row.
The measured delay is minus the intercept, and

    lag_us = delay_us (measured) - delay_used_us

is how late the published stamps are now (> 0: a stamp is later than the
instant it names; set the camera's delay_us parameter to the measured delay
and it becomes ~0). delay_true may be negative (a bridge chip that streams
rows as they are read sends a frame's first packet before its middle row is
read), and nothing here assumes otherwise.

Why rising and falling edges are fitted apart
---------------------------------------------
The rows' values are linearised with an assumed gamma (jpeg.linearize). Any
mismatch with the camera's real curve bends the ramp, moving its 0.5 point
one way for a rising edge and the other way for a falling one. So the two
kinds share the slope but get their own intercepts, and the delay is the
mean of the two (the bias cancels to first order); both are reported, and
their difference shows how large the bias was.

How an edge finds its frame
---------------------------
Frames are not chosen by their stamps alone: until calibrated, the stamps
are wrong by the very delay being measured. The candidates for an edge are
the frames whose T + delay_used (= F - E / 2, the driver's time of the
frame) lies within max_lag_us of it; their mean levels step from the old
LED state to the new one, the step is found where a two-level fit splits
them best, and the frame caught partway (normalised level 0.02..0.98) is
the transition frame. Its nearest clean neighbours on either side are the
per-row references for the old and new states, and they too must lie in
the window. The transition frame's F - E / 2 is the edge plus delay_true,
give or take half a readout (the row it caught), and its neighbours are a
frame period further out, so the camera's true delay (a frame's readout to
its driver stamp) must lie within about

    max_lag_us - frame period - readout / 2

of zero (~100 ms at the default 150 ms, 1080p30 with a 32.6 ms readout);
edges whose step falls at the window's first or last frame are skipped as
"at the window edge". The delay the node currently uses plays no part in
the matching: a delay_us wrong by any amount costs nothing.

Edges are skipped (and counted by reason) when the LED changed between two
frames (in the vertical blanking, or so near a frame's end that the ramp is
not inside it), when the transition frame was dropped, when the step is at
the edge of the window, when the levels around the edge were not steady
(the scene or the exposure changed, or another edge was within
max_lag_us), and when the ramp does not fit. Edges whose clock bracket was
wide (led_sync status 1) are ignored.

The frames' stamps must come from a frame-period fit that has settled
(FitWatch, FrameTiming.fit_settled): until it has, they may be up to
2 x 4000/m us off, m the URB phases the frames sample (2.7 ms at 30 fps;
about 1.1-1.3 ms seen in simulation), and an edge measured on them is off
by as much. Frames the camera node marks provisional
(FrameTiming.provisional: their place on the fit's grid, and with it their
stamp, may still be found a period or more off; every frame within 1 s of
a frame drop the driver's sequence did not show is) are left out by the
caller; an edge that needed one is skipped as a missing frame, or
measured from the frames beside it.

Everything is integer microseconds for instants and float microseconds for
fitted quantities; no ROS, numpy only.
"""

import bisect
import collections
import math
from dataclasses import dataclass

import numpy as np

# -- why an edge was not measured (keys of LedCalibrator.result()["skipped"]) --------------
IMPRECISE = "imprecise"                # led_sync could not bracket the edge tightly
TOO_FEW_FRAMES = "too few frames"      # nothing (or almost nothing) within max_lag_us of it
NO_LED_CHANGE = "no LED change"        # the frames' levels did not step: LED not in view?
WRONG_DIRECTION = "wrong direction"    # brighter on a falling edge: active_low the wrong way?
# Levels moved away from the edge too: the scene or the exposure changed, or
# another edge was in the window.
UNSTEADY = "unsteady light"
MISSING_FRAME = "missing frame"        # the frame that would show the edge never arrived
BETWEEN_FRAMES = "between frames"      # the edge fell between two frames' exposures (blanking)
# The step between the LED's states is at the first or last frame within
# max_lag_us of the edge: no frame beyond it to tell a clean frame from one
# caught partway. The camera's delay is near the reach (see LedCalibrator).
AT_WINDOW_EDGE = "at the window edge"
NO_REFERENCE = "no reference frame"    # no clean frame before or after the transition frame
NO_CONTRAST = "no contrast"            # the LED does not change the rows' light at all
FEW_CONTRAST_ROWS = "too few contrast rows"
IMAGE_EDGE = "at the image edge"       # the ramp's centre within margin_rows of the first/last row
NO_SUPPORT = "no contrast at the transition"   # the ramp lies in rows the LED does not light
POOR_FIT = "poor fit"                  # the rows are not a clipped ramp
DROPPED = "dropped"                    # too many edges waiting for frames: the oldest went

# What to check when most edges are skipped for one reason (result()["reason"]).
HINTS = {
    NO_LED_CHANGE: "the frames do not change at the edges: is the LED in view, and is the "
                   "camera's delay within max_lag?",
    WRONG_DIRECTION: "the light drops on rising edges: is led_sync's active_low the right "
                     "way round?",
    BETWEEN_FRAMES: "the edges fall between frames: is the exposure much longer than the "
                    "vertical blanking allows (or the camera a global shutter)?",
    AT_WINDOW_EDGE: "the LED's step falls at the edge of the +-max_lag window: the camera's "
                    "delay is near or beyond max_lag_ms less a frame period and half the "
                    "readout; raise max_lag_ms (and keep led_sync's period_s above twice it)",
    NO_REFERENCE: "no clean frame on one side of the frame that caught the edge: a "
                  "flickering scene, or the camera's delay near max_lag_ms less a frame "
                  "period and half the readout (raise max_lag_ms)?",
    UNSTEADY: "the light around the edges is not steady: a moving scene, auto exposure, or "
              "edges closer together than twice max_lag?",
    TOO_FEW_FRAMES: "no frames near the edges: are the frames and the edges on one clock?",
    NO_CONTRAST: "the LED does not change any row's light",
    POOR_FIT: "the rows do not show a clean ramp: a moving scene or flickering light?",
}

# Frame levels (fraction of the frame in the new state) that make it the
# transition frame: in between, by at least this much at either end.
MIXED_MIN = 0.02
MIXED_MAX = 0.98
# Frames away from the transition must sit within this of their state's level.
STEADY_TOLERANCE = 0.1
# The level step must exceed this (linear light, full scale 1) and this many
# times the frames' own scatter about their levels.
MIN_LEVEL_STEP = 0.002
STEP_SNR = 8.0
# A gap between the frames around the step wider than this many median
# frame spacings means a frame is missing there.
GAP_FACTOR = 1.5

# transition_row: the LED must change some row by at least this (linear light).
MIN_ROW_CONTRAST = 0.002
MIN_CONTRAST_ROWS = 6
# Rows that count as "old state" / "new state" for the both-states check.
STATE_LOW = 0.25
STATE_HIGH = 0.75
# The ramp is never fitted narrower than this many FULL rows: a step sharper
# than the row spacing has no width to measure, only a position.
W_MIN = 1.0
MAX_FIT_ITERATIONS = 100
# Ramp widths (profile rows) every fit also starts from.
START_WIDTHS = (1.0, 4.0)
# Weighted rms of the fit, in units of the LED's contrast.
MAX_FIT_RMS = 0.1

# The regression.
MIN_SIGMA_US = 2.0          # floor of the robust scatter (stamps are whole microseconds)
MAX_REJECT_ITERATIONS = 20
MAX_THEIL_SEN_POINTS = 200  # per edge kind, for the robust starting line
MIN_ROW_SPREAD = 0.25       # the edges must cover this fraction of the rows
MAX_RESIDUAL_RMS_US = 300.0

# Memory bounds.
RETAIN_US = 2_000_000       # frames kept this long past the window, for edges arriving late
MAX_FRAMES = 4000
MAX_PENDING_EDGES = 1000
MAX_MEASUREMENTS = 20000


@dataclass(frozen=True)
class Edge:
    """One LED edge: when (realtime, integer us), which way, and whether
    led_sync bracketed it tightly enough to use."""

    stamp_us: int
    rising: bool
    precise: bool = True


@dataclass(frozen=True, eq=False)
class FrameRows:
    """One decoded frame, reduced to what the calibration needs.

    stamp_us        the frame's header stamp T (integer us)
    delay_us        the delay the camera node subtracted for that stamp (FrameTiming.delay_us)
    exposure_us     the exposure time the node used (half of it was subtracted)
    exposure_known  False when the node guessed it (auto exposure, not reported)
    height          the frame's FULL-resolution rows
    profile         linear light averaged over each decoded row (jpeg.linearize, then the
                    mean along the row); decoded rows = height // reduce
    reduce          the decode's scale (1, 2, 4, 8); 0 = infer it from height and profile
    """

    stamp_us: int
    delay_us: float
    exposure_us: float
    exposure_known: bool
    height: int
    profile: np.ndarray
    reduce: int = 0


@dataclass(frozen=True)
class EdgeMeasurement:
    """Where one edge showed in its frame.

    row         full-resolution row whose mid-exposure was the edge (0 = first in the image)
    x_rows      row - (height - 1) / 2
    y_us        edge_us - (frame_stamp_us + delay_used_us)
    width_rows  the ramp's width, full-resolution rows (= exposure / |row time|)
    contrast    the LED's largest change of a row's light (linear, full scale 1)
    """

    edge_us: int
    rising: bool
    frame_stamp_us: int
    row: float
    x_rows: float
    y_us: float
    width_rows: float
    contrast: float
    delay_used_us: float = 0.0
    exposure_us: float = 0.0
    exposure_known: bool = True


# -- one frame: where is the ramp ----------------------------------------------------------

@dataclass
class RampFit:
    """transition_row's full answer. r0 and width in the profile's rows."""

    r0: float = None
    reason: str = ""
    width: float = 0.0
    direction: int = 0        # +1: the new state grows with the row index, -1: shrinks
    rms: float = None         # weighted rms of the fit, in units of the contrast
    contrast: float = 0.0     # largest on - off of a row
    rows: int = 0             # rows with enough contrast


def _sub_rows(reduce):
    """Where the `reduce` full rows of one decoded row sit, in decoded rows
    relative to its centre: decoded row j is full rows j*n .. j*n + n - 1,
    and full row f is at decoded coordinate (f - (n - 1) / 2) / n."""
    n = int(reduce)
    return (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) / n


def _model(sub, a, b):
    """The ramp clip(a + b * r, 0, 1) averaged over each row's sub-rows
    (sub: rows x reduce positions), and which sub-rows are on the slope."""
    z = a + b * sub
    act = (z > 0.0) & (z < 1.0)
    return np.clip(z, 0.0, 1.0).mean(axis=1), act


def _fit_ramp(sub, g, wt, s, r0, w, w_min):
    """Weighted least squares of g ~ mean over sub-rows of clip(a + b * r, 0, 1)
    with sign(b) = s and w_min <= 1 / |b| <= twice the rows, from the ramp
    centred at r0, w rows wide. Returns (a, b, weighted sse).

    Gauss-Newton: on the sub-rows inside the ramp the model is linear in
    (a, b), outside it is flat, so the Jacobian of a row is the mean of
    (1, r) over its sub-rows on the slope. At reduce 1 each step is the
    weighted straight line through the rows inside the ramp. A step that
    does not lower the true (clipped) sum of squares is halved until it
    does; none that does ends the fit. Started narrower than the truth it
    lands in a step or two (the rows inside are all on the ramp); started
    wider, the clipped rows it takes in pull it narrower every step. With
    fewer than two rows on the slope (a step sharper than a row) only the
    position moves: the width cannot be measured."""
    span = float(sub.max() - sub.min()) + 1.0
    b_min = 1.0 / (2.0 * span)
    b_max = 1.0 / w_min

    def bound(b):
        return s * min(max(abs(b), b_min), b_max) if b * s > 0 else s * b_min

    b = bound(s / max(float(w), w_min))
    a = 0.5 - b * float(r0)
    z, act = _model(sub, a, b)
    d = g - z
    sse = float(np.dot(wt, d * d))
    for _ in range(MAX_FIT_ITERATIONS):
        ja = act.mean(axis=1)
        jb = (act * sub).mean(axis=1)
        on_slope = ja > 0
        if not on_slope.any():
            break
        # The weighted normal equations of the step.
        saa = float(np.dot(wt, ja * ja))
        sab = float(np.dot(wt, ja * jb))
        sbb = float(np.dot(wt, jb * jb))
        sad = float(np.dot(wt, ja * d))
        sbd = float(np.dot(wt, jb * d))
        det = saa * sbb - sab * sab
        if np.count_nonzero(on_slope) >= 2 and det > 1e-12 * saa * sbb:
            da = (sbb * sad - sab * sbd) / det
            db = (saa * sbd - sab * sad) / det
        else:
            da, db = sad / saa, 0.0
        accepted = False
        step = 1.0
        for _ in range(20):
            ta, tb = a + step * da, b + step * db
            if bound(tb) != tb:
                # The width out of range: hold it at the bound, and keep the
                # centre the step asked for (the current one if the step
                # turned the ramp round, which has no centre to keep).
                centre = (0.5 - ta) / tb if tb * s > 0 else (0.5 - a) / b
                tb = bound(tb)
                ta = 0.5 - tb * centre
            tz, tact = _model(sub, ta, tb)
            td = g - tz
            t_sse = float(np.dot(wt, td * td))
            if t_sse < sse:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        moved = abs((0.5 - ta) / tb - (0.5 - a) / b) + abs(1.0 / tb - 1.0 / b)
        a, b, sse, act, d = ta, tb, t_sse, tact, td
        if moved < 1e-7:
            break
    return a, b, sse


def _start(r, g, s, w_min):
    """A starting centre and width for orientation s: the centre with as many
    contrast rows before it as there are rows on the side of 0.5 that comes
    first (below it when the new state grows with the row, above it
    otherwise), which is robust to noise and needs no crossing; the width
    from the rows in between, on the narrow side."""
    first = (g < 0.5) if s > 0 else (g > 0.5)
    k = int(np.count_nonzero(first))
    k = min(max(k, 1), r.size - 1)
    r0 = 0.5 * (r[k - 1] + r[k])
    mid = int(np.count_nonzero((g > 0.2) & (g < 0.8)))
    return r0, max(w_min, 0.75 * mid / 0.6)


def fit_transition(off, during, on, rising, min_contrast=0.05, margin_rows=2, reduce=1):
    """Where a frame caught an LED edge: a RampFit (see transition_row)."""
    reduce = int(reduce)
    if reduce < 1:
        raise ValueError("reduce must be >= 1, not %r" % reduce)
    off = np.asarray(off, dtype=np.float64)
    during = np.asarray(during, dtype=np.float64)
    on = np.asarray(on, dtype=np.float64)
    if off.ndim != 1 or off.shape != during.shape or off.shape != on.shape:
        raise ValueError("off, during and on must be 1-D profiles of one length, not %s %s %s"
                         % (off.shape, during.shape, on.shape))
    n = off.size
    contrast = on - off
    peak = float(np.max(contrast)) if n else 0.0
    fit = RampFit(contrast=peak if math.isfinite(peak) else 0.0)
    if not (peak >= MIN_ROW_CONTRAST):
        fit.reason = NO_CONTRAST
        return fit
    # Rows the LED lights well enough to normalise: relative to the best
    # row, so an LED filling part of the view still works.
    rows = np.flatnonzero(contrast >= float(min_contrast) * peak)
    fit.rows = int(rows.size)
    if rows.size < MIN_CONTRAST_ROWS:
        fit.reason = FEW_CONTRAST_ROWS
        return fit
    c = contrast[rows]
    f = (during[rows] - off[rows]) / c          # fraction of the exposure the LED was on
    g = f if rising else 1.0 - f                # ... in the NEW state
    if not (np.any(g < STATE_LOW) and np.any(g > STATE_HIGH)):
        # The whole frame (its lit rows) is in one state, give or take a
        # partial ramp at one end: the edge was not inside this exposure.
        fit.reason = BETWEEN_FRAMES
        return fit
    # Weight each row by its contrast squared: the residual of a row's light
    # is (during - off) - model * (on - off), so this is least squares in
    # light, where the noise is, not in the normalised level.
    wt = c * c
    wt = wt / wt.sum()
    r = rows.astype(np.float64)
    sub = r[:, None] + _sub_rows(reduce)[None, :]
    w_min = W_MIN / reduce
    best = None
    for s in (1, -1):
        r0, w = _start(r, g, s, w_min)
        # A ramp narrower than a row moves only its centre (its width is not
        # measurable), so a start far too narrow could stay there when the
        # rows are decoded at reduce > 1 and the truth is a row or two:
        # start from a few widths and keep the best.
        for w0 in sorted({w, max(w_min, START_WIDTHS[0]), max(w_min, START_WIDTHS[1])}):
            a, b, sse = _fit_ramp(sub, g, wt, s, r0, w0, w_min)
            if best is None or sse < best[2]:
                best = (a, b, sse, s)
    a, b, sse, s = best
    fit.r0 = (0.5 - a) / b
    fit.width = 1.0 / abs(b)
    fit.direction = s
    fit.rms = math.sqrt(max(sse, 0.0))
    if not (margin_rows <= fit.r0 <= n - 1 - margin_rows):
        fit.reason = IMAGE_EDGE
    elif np.count_nonzero(np.abs(r - fit.r0) <= 0.5 * fit.width + 1.0) < 2:
        fit.reason = NO_SUPPORT
    elif fit.rms > MAX_FIT_RMS:
        fit.reason = POOR_FIT
    if fit.reason:
        fit.r0 = None
    return fit


def transition_row(off, during, on, rising, min_contrast=0.05, margin_rows=2, reduce=1):
    """The row of `during` whose mid-exposure was the LED's edge.

    off, on     per-row linear light of a frame with the LED off / on all through
    during      the frame that caught the edge
    rising      True if the LED turned on, False if off
    reduce      full rows averaged into each profile row (the decode's scale)
    Rows and widths are those of the profiles (decoded rows); the caller
    scales them (full row = r0 * reduce + (reduce - 1) / 2).

    Each row with enough contrast (on - off >= min_contrast times the
    largest row's, so an LED lighting part of the view works) is
    normalised to f = (during - off) / (on - off), the fraction of its
    exposure the LED was on. A rolling shutter makes that a clipped ramp
    across the rows: g(r) = clip(0.5 + s * (r - r0) / w, 0, 1), g = the
    fraction in the NEW state, s = +1 when that grows with the row (top row
    read first) and -1 otherwise, w = exposure / row time. Both orientations
    are fitted by weighted least squares and the better kept. At reduce > 1
    each profile row is modelled as the mean of the ramp over its full rows,
    which rounds the ramp's corners: fitting a sharp-cornered ramp instead
    would move its centre by up to a few hundredths of a decoded row,
    depending on where the edge fell on the decoded grid, and widen it.

    Returns (r0, "", w), or (None, reason, w) when rejected: "no contrast",
    "too few contrast rows", "between frames" (the rows do not hold both
    states: the edge was outside this exposure), "at the image edge" (the
    centre within margin_rows of the first or last row), "no contrast at the
    transition" (the ramp lies in rows the LED does not reach), "poor fit"."""
    fit = fit_transition(off, during, on, rising, min_contrast, margin_rows, reduce)
    return fit.r0, fit.reason, fit.width


# -- many edges: the delay ------------------------------------------------------------------

@dataclass
class _Frame:
    key: float                # stamp + delay_used: F - E/2, independent of the delay used
    rows: FrameRows
    level: float              # mean linear light


def _median(values):
    return float(np.median(values)) if len(values) else None


def _scatter(values):
    """Robust standard deviation (1.4826 * MAD) of a few numbers; 0 for fewer than 2."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2:
        return 0.0
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def _lstsq(x, y, rising):
    """Least squares y = slope * x + (b_rise if rising else b_fall). Returns
    (slope, b_rise | None, b_fall | None, covariance, columns) with the
    covariance scaled by the residual variance (None if n <= parameters)."""
    has_r = bool(rising.any())
    has_f = bool((~rising).any())
    cols = [x]
    if has_r:
        cols.append(rising.astype(np.float64))
    if has_f:
        cols.append((~rising).astype(np.float64))
    a = np.column_stack(cols)
    coef, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    slope = float(coef[0])
    b_r = float(coef[1]) if has_r else None
    b_f = float(coef[1 + int(has_r)]) if has_f else None
    cov = None
    dof = y.size - a.shape[1]
    if dof > 0 and rank == a.shape[1]:
        res = y - a @ coef
        cov = np.linalg.inv(a.T @ a) * (float(res @ res) / dof)
    return slope, b_r, b_f, cov, (has_r, has_f)


def _predict(x, rising, slope, b_r, b_f):
    """The line's y; an edge kind without its own intercept takes the other's."""
    b_r = b_f if b_r is None else b_r
    b_f = b_r if b_f is None else b_f
    return slope * x + np.where(rising, b_r, b_f)


def _theil_sen(x, y, rising):
    """A starting line no outlier can drag: the median of the pairwise
    slopes within each edge kind, then each kind's median intercept."""
    slopes = []
    for group in (rising, ~rising):
        idx = np.flatnonzero(group)
        if idx.size > MAX_THEIL_SEN_POINTS:
            idx = idx[np.linspace(0, idx.size - 1, MAX_THEIL_SEN_POINTS).astype(np.int64)]
        if idx.size < 2:
            continue
        dx = x[idx][:, None] - x[idx][None, :]
        dy = y[idx][:, None] - y[idx][None, :]
        upper = np.triu(np.abs(dx) > 1.0, k=1)
        if upper.any():
            slopes.append(dy[upper] / dx[upper])
    slope = float(np.median(np.concatenate(slopes))) if slopes else 0.0
    b_r = _median(y[rising] - slope * x[rising]) if rising.any() else None
    b_f = _median(y[~rising] - slope * x[~rising]) if (~rising).any() else None
    return slope, b_r, b_f


def robust_line(x, y, rising, reject_sigma=4.0):
    """y = slope * x + intercept (one per edge kind), outliers rejected.

    Starts from a Theil-Sen line, then alternates least squares on the
    inliers with re-selecting them: a point is an inlier while its residual
    is within reject_sigma robust standard deviations (1.4826 * MAD of the
    inliers' residuals, at least MIN_SIGMA_US) of their median. Stops when
    the inliers no longer change. Returns a dict (see LedCalibrator.result
    for the fields it feeds) or None with fewer than 3 points."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rising = np.asarray(rising, dtype=bool)
    if x.size < 3:
        return None
    slope, b_r, b_f = _theil_sen(x, y, rising)
    res = y - _predict(x, rising, slope, b_r, b_f)
    inl = np.ones(x.size, dtype=bool)
    sigma = max(_scatter(res), MIN_SIGMA_US)
    inl = np.abs(res - np.median(res)) <= reject_sigma * sigma
    fit = None
    for _ in range(MAX_REJECT_ITERATIONS):
        if inl.sum() < 3:
            break
        fit = _lstsq(x[inl], y[inl], rising[inl])
        res = y - _predict(x, rising, fit[0], fit[1], fit[2])
        centre = float(np.median(res[inl]))
        sigma = max(_scatter(res[inl]), MIN_SIGMA_US)
        new = np.abs(res - centre) <= reject_sigma * sigma
        if new.sum() < 3 or np.array_equal(new, inl):
            break
        inl = new
    if inl.sum() < 3:
        return None
    slope, b_r, b_f, cov, (has_r, has_f) = _lstsq(x[inl], y[inl], rising[inl])
    xi, yi, ri = x[inl], y[inl], rising[inl]
    res = yi - _predict(xi, ri, slope, b_r, b_f)
    ss_res = float(res @ res)
    ss_tot = float(((yi - yi.mean()) ** 2).sum())
    if b_r is not None and b_f is not None:
        offset = 0.5 * (b_r + b_f)
    else:
        offset = b_r if b_r is not None else b_f
    slope_se = offset_se = None
    if cov is not None:
        slope_se = math.sqrt(max(float(cov[0, 0]), 0.0))
        if has_r and has_f:
            var = 0.25 * (cov[1, 1] + cov[2, 2] + 2.0 * cov[1, 2])
        else:
            var = cov[1, 1]
        offset_se = math.sqrt(max(float(var), 0.0))
    return {
        "slope": slope, "intercept_rising": b_r, "intercept_falling": b_f,
        "offset": offset, "slope_stderr": slope_se, "offset_stderr": offset_se,
        "inliers": inl, "rms": math.sqrt(ss_res / inl.sum()),
        "r_squared": (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0,
    }


class LedCalibrator:
    """LED edges and decoded frames in, the camera's delay and row time out.

    add_edge() every edge from led_sync (imprecise ones are counted and
    ignored), add_frame() the frames around them (in any order; normally
    stamp order), poll() to measure the edges whose frames are all in:
    an edge is ready once a frame (or poll's latest_us) is past it by
    max_lag_us. result() fits the line through every measurement so far.

    max_lag_us bounds how far the camera's TRUE delay (its middle row's
    readout to the driver's stamp) may be from zero, less half a readout
    and a frame for the reference frames (max_lag_us - period - readout / 2;
    beyond it edges are skipped as "at the window edge"): the window is
    placed by T + delay_used = F - E / 2, which no delay setting moves.
    Edges closer together than about twice max_lag_us can share a window
    and are then skipped as unsteady.

    A frame of another size (the camera's mode changed) starts over: rows
    of two modes do not share a row time.
    """

    def __init__(self, min_edges=20, max_lag_us=150_000, reject_sigma=4.0, min_contrast=0.05,
                 margin_rows=2, max_frames=MAX_FRAMES, max_pending=MAX_PENDING_EDGES,
                 max_measurements=MAX_MEASUREMENTS):
        self.min_edges = int(min_edges)
        self.max_lag_us = int(max_lag_us)
        self.reject_sigma = float(reject_sigma)
        self.min_contrast = float(min_contrast)
        self.margin_rows = float(margin_rows)
        self.max_frames = int(max_frames)
        self.max_pending = int(max_pending)
        self.max_measurements = int(max_measurements)
        for name, ok in (("min_edges", self.min_edges >= 2),
                         ("max_lag_us", self.max_lag_us > 0),
                         ("reject_sigma", self.reject_sigma > 0),
                         ("min_contrast", 0 < self.min_contrast < 1),
                         ("margin_rows", self.margin_rows >= 0),
                         ("max_frames", self.max_frames >= 3),
                         ("max_pending", self.max_pending >= 1),
                         ("max_measurements", self.max_measurements >= 3)):
            if not ok:
                raise ValueError("LedCalibrator: %s out of range" % name)
        self.resets = 0
        self.edges = 0             # precise edges taken
        self.frames_added = 0
        self.duplicates = 0
        self.skipped = collections.Counter()
        self._measurements = collections.deque(maxlen=self.max_measurements)
        self._clear()

    def _clear(self):
        self._keys = []            # sorted frame keys
        self._frames = []          # _Frame, in key order
        self._pending = []         # precise edges waiting, sorted by stamp
        self._latest = None        # newest frame key seen
        self.height = None
        self.profile_rows = None
        self.reduce = None

    def reset(self):
        """Forget every frame, edge and measurement (counters of skipped edges too)."""
        self._clear()
        self._measurements.clear()
        self.skipped.clear()
        self.edges = 0

    @property
    def measurements(self):
        return list(self._measurements)

    @property
    def pending(self):
        return len(self._pending)

    @property
    def frames(self):
        return len(self._frames)

    # -- input -----------------------------------------------------------------------------

    def add_edge(self, edge):
        if not edge.precise:
            self.skipped[IMPRECISE] += 1
            return
        stamp = int(edge.stamp_us)
        if self._pending and stamp > self._pending[-1].stamp_us:
            i = len(self._pending)       # the usual case: after every edge waiting
        else:
            i = bisect.bisect_left([e.stamp_us for e in self._pending], stamp)
            if i < len(self._pending) and self._pending[i].stamp_us == stamp:
                return                   # the same edge twice
        self._pending.insert(i, Edge(stamp, bool(edge.rising), True))
        self.edges += 1
        while len(self._pending) > self.max_pending:
            self._pending.pop(0)
            self.skipped[DROPPED] += 1

    def add_frame(self, frame):
        profile = np.asarray(frame.profile, dtype=np.float64)
        if profile.ndim != 1 or profile.size < 1:
            raise ValueError("a frame's profile must be a non-empty 1-D array")
        height = int(frame.height)
        reduce = int(frame.reduce) or max(1, height // profile.size)
        if height < 1 or height // reduce != profile.size:
            raise ValueError("a %d-row profile is not a %d-row frame decoded at reduce %d" % (
                profile.size, height, reduce))
        if not np.all(np.isfinite(profile)):
            raise ValueError("a frame's profile must be finite")
        if self.height is not None and (height, profile.size) != (self.height, self.profile_rows):
            # Another mode, or another reduce: the rows mean something else.
            self.resets += 1
            self._clear()
            self._measurements.clear()
        if self.height is None:
            self.height, self.profile_rows, self.reduce = height, profile.size, reduce
        if profile is not frame.profile:
            frame = FrameRows(int(frame.stamp_us), float(frame.delay_us),
                              float(frame.exposure_us), bool(frame.exposure_known), height,
                              profile, reduce)
        key = int(frame.stamp_us) + float(frame.delay_us)
        if not math.isfinite(key):
            raise ValueError("a frame needs a finite stamp and delay")
        i = bisect.bisect_left(self._keys, key)
        if i < len(self._keys) and self._keys[i] == key:
            self.duplicates += 1
            return
        self._keys.insert(i, key)
        self._frames.insert(i, _Frame(key, frame, float(profile.mean())))
        self.frames_added += 1
        if self._latest is None or key > self._latest:
            self._latest = key
        if len(self._frames) > self.max_frames:
            del self._keys[0]
            del self._frames[0]

    # -- measuring -------------------------------------------------------------------------

    def poll(self, latest_us=None, flush=False):
        """Measure every edge whose window is complete; return the new
        measurements. latest_us: the newest frame time (stamp + delay) the
        caller has seen, decoded or not, so an edge with no frame decoded
        after it still completes. flush: measure every waiting edge now,
        with whatever frames there are (the end of a recording)."""
        if latest_us is not None and (self._latest is None or latest_us > self._latest):
            self._latest = float(latest_us)
        out = []
        while self._pending:
            edge = self._pending[0]
            if not flush and (self._latest is None
                              or self._latest < edge.stamp_us + self.max_lag_us):
                break
            self._pending.pop(0)
            measurement, reason = self.measure(edge)
            if measurement is None:
                self.skipped[reason] += 1
            else:
                self._measurements.append(measurement)
                out.append(measurement)
        self._prune()
        return out

    def _prune(self):
        if self._latest is None or not self._keys:
            return
        start = self._pending[0].stamp_us if self._pending else self._latest
        horizon = min(start, self._latest) - self.max_lag_us - RETAIN_US
        cut = bisect.bisect_left(self._keys, horizon)
        if cut:
            del self._keys[:cut]
            del self._frames[:cut]

    def measure(self, edge):
        """(EdgeMeasurement, "") for one edge from the frames held now, or
        (None, reason). Does not record anything (poll does)."""
        e = int(edge.stamp_us)
        lo = bisect.bisect_left(self._keys, e - self.max_lag_us)
        hi = bisect.bisect_right(self._keys, e + self.max_lag_us)
        window = self._frames[lo:hi]
        n = len(window)
        if n < 3:
            return None, TOO_FEW_FRAMES
        levels = np.array([f.level for f in window])
        # The step: the split of the frames (in time) into two runs that
        # leaves the least scatter about each run's mean. A frame caught
        # partway lands on whichever side its level is nearer.
        best_j, best_sse = 1, math.inf
        for j in range(1, n):
            a, b = levels[:j], levels[j:]
            sse = float(((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum())
            if sse < best_sse:
                best_j, best_sse = j, sse
        j = best_j
        old_lvl = float(np.median(levels[:j]))
        new_lvl = float(np.median(levels[j:]))
        if new_lvl == old_lvl:
            return None, NO_LED_CHANGE
        frac = (levels - old_lvl) / (new_lvl - old_lvl)
        # The levels again without the frames caught partway, which the
        # first medians (with as few as one frame a side) may lean towards.
        mixed = (frac > MIXED_MIN) & (frac < MIXED_MAX)
        old_core = [k for k in range(j) if not mixed[k]]
        new_core = [k for k in range(j, n) if not mixed[k]]
        if not old_core or not new_core:
            return None, NO_REFERENCE
        old_lvl = float(np.median(levels[old_core]))
        new_lvl = float(np.median(levels[new_core]))
        step = new_lvl - old_lvl
        noise = _scatter(np.concatenate((levels[old_core] - old_lvl,
                                         levels[new_core] - new_lvl)))
        if abs(step) < max(MIN_LEVEL_STEP, STEP_SNR * noise):
            return None, NO_LED_CHANGE
        if (step > 0) != edge.rising:
            return None, WRONG_DIRECTION
        frac = (levels - old_lvl) / step
        away = [k for k in range(n) if k not in (j - 1, j)]
        for k in away:
            target = 0.0 if k < j else 1.0
            if abs(frac[k] - target) > STEADY_TOLERANCE:
                return None, UNSTEADY
        mixed = [k for k in (j - 1, j) if MIXED_MIN < frac[k] < MIXED_MAX]
        if not mixed:
            if j in (1, n - 1):
                # A frame alone on its side of the step set that side's
                # level itself, so it reads as clean whether it is or was
                # caught partway: with no frame beyond it in the window,
                # neither the blanking nor a missing frame can be told
                # from an edge just past the window's reach.
                return None, AT_WINDOW_EDGE
            spacing = np.diff([f.key for f in window])
            typical = float(np.median(spacing)) if spacing.size else 0.0
            if typical > 0 and window[j].key - window[j - 1].key > GAP_FACTOR * typical:
                return None, MISSING_FRAME
            return None, BETWEEN_FRAMES
        t = min(mixed, key=lambda k: abs(frac[k] - 0.5))
        before = [k for k in range(t - 1, -1, -1) if frac[k] <= MIXED_MIN]
        after = [k for k in range(t + 1, n) if frac[k] >= MIXED_MAX]
        if not before or not after:
            return None, NO_REFERENCE
        old_ref = window[before[0]].rows.profile
        new_ref = window[after[0]].rows.profile
        during = window[t].rows
        off, on = (old_ref, new_ref) if edge.rising else (new_ref, old_ref)
        fit = fit_transition(off, during.profile, on, edge.rising, self.min_contrast,
                             self.margin_rows, self.reduce)
        if fit.r0 is None:
            return None, fit.reason
        reduce = self.reduce
        # Decoded row j is full rows j*reduce .. j*reduce + reduce - 1:
        # its value is their mean, at their centre on a linear ramp.
        row = fit.r0 * reduce + (reduce - 1) / 2.0
        x = row - (during.height - 1) / 2.0
        y = e - (int(during.stamp_us) + float(during.delay_us))
        return EdgeMeasurement(
            edge_us=e, rising=bool(edge.rising), frame_stamp_us=int(during.stamp_us),
            row=float(row), x_rows=float(x), y_us=float(y), width_rows=float(fit.width * reduce),
            contrast=float(fit.contrast), delay_used_us=float(during.delay_us),
            exposure_us=float(during.exposure_us),
            exposure_known=bool(during.exposure_known)), ""

    # -- the answer ------------------------------------------------------------------------

    def _hint(self, measured):
        """What to check, when one reason has skipped more edges than were
        measured (and at least three)."""
        if not self.skipped:
            return ""
        reason, count = max(self.skipped.items(), key=lambda item: item[1])
        if count < 3 or count <= measured or reason not in HINTS:
            return ""
        return "%d skipped as %s: %s" % (count, reason, HINTS[reason])

    def result(self):
        """The line through every measurement so far, as a dict:

        n, n_rising, n_falling   edges in the fit (outliers excluded); outliers
        edges                    precise edges taken; skipped: reason -> count
        row_time_us              the slope: us per row, negative when the bottom row is read first
        readout_us               |row_time_us| * (height - 1): set the camera's readout_us to it
        offset_us                the intercept at the middle row (rising and falling averaged)
        delay_us                 -offset_us: set the camera's delay_us to it
        delay_used_us            the delay the node used (median over the frames measured)
        lag_us                   delay_us - delay_used_us: how late the published stamps are
        rising_delay_us, falling_delay_us   each kind's own intercept, negated
        residual_rms_us, r_squared, row_time_stderr_us, offset_stderr_us
        rows_min, rows_max       the rows the edges landed on (full resolution)
        exposure_us              median exposure of the frames measured
        exposure_known           every one of them reported by the camera
        measured_exposure_us     median ramp width * |row time|: the exposure the rows show
        valid, reason
        """
        out = {
            "n": 0, "n_rising": 0, "n_falling": 0, "outliers": 0, "edges": self.edges,
            "skipped": dict(self.skipped), "height": self.height, "reduce": self.reduce,
            "resets": self.resets, "row_time_us": None, "readout_us": None, "offset_us": None,
            "delay_us": None, "delay_used_us": None, "lag_us": None, "rising_delay_us": None,
            "falling_delay_us": None, "residual_rms_us": None, "r_squared": None,
            "row_time_stderr_us": None, "offset_stderr_us": None, "rows_min": None,
            "rows_max": None, "exposure_us": None, "exposure_known": None,
            "measured_exposure_us": None, "first_edge_us": None, "last_edge_us": None,
            "valid": False, "reason": "",
        }
        ms = list(self._measurements)
        if len(ms) < 3:
            out["reason"] = "%d of %d edges measured" % (len(ms), self.min_edges)
            hint = self._hint(len(ms))
            if hint:
                out["reason"] += "; " + hint
            return out
        x = np.array([m.x_rows for m in ms])
        y = np.array([m.y_us for m in ms])
        rising = np.array([m.rising for m in ms], dtype=bool)
        fit = robust_line(x, y, rising, self.reject_sigma)
        if fit is None:
            out["reason"] = "no line through the edges"
            return out
        inl = fit["inliers"]
        used = [m for m, keep in zip(ms, inl) if keep]
        slope = fit["slope"]
        out.update({
            "n": len(used),
            "n_rising": int(np.count_nonzero(rising[inl])),
            "n_falling": int(np.count_nonzero(~rising[inl])),
            "outliers": int(np.count_nonzero(~inl)),
            "row_time_us": slope,
            "readout_us": abs(slope) * (self.height - 1) if self.height else None,
            "offset_us": fit["offset"],
            "delay_us": -fit["offset"],
            "delay_used_us": _median([m.delay_used_us for m in used]),
            "rising_delay_us": (None if fit["intercept_rising"] is None
                                else -fit["intercept_rising"]),
            "falling_delay_us": (None if fit["intercept_falling"] is None
                                 else -fit["intercept_falling"]),
            "residual_rms_us": fit["rms"],
            "r_squared": fit["r_squared"],
            "row_time_stderr_us": fit["slope_stderr"],
            "offset_stderr_us": fit["offset_stderr"],
            "rows_min": min(m.row for m in used),
            "rows_max": max(m.row for m in used),
            "exposure_us": _median([m.exposure_us for m in used]),
            "exposure_known": all(m.exposure_known for m in used),
            "measured_exposure_us": _median([m.width_rows for m in used]) * abs(slope),
            "first_edge_us": min(m.edge_us for m in used),
            "last_edge_us": max(m.edge_us for m in used),
        })
        out["lag_us"] = out["delay_us"] - out["delay_used_us"]
        span = out["rows_max"] - out["rows_min"]
        if out["n"] < self.min_edges:
            out["reason"] = "%d of %d edges measured" % (out["n"], self.min_edges)
            hint = self._hint(len(ms))
            if hint:
                out["reason"] += "; " + hint
        elif self.height and self.height > 1 and span < MIN_ROW_SPREAD * (self.height - 1):
            out["reason"] = ("the edges landed on rows %.0f..%.0f only: too few rows to fit "
                             "the row time" % (out["rows_min"], out["rows_max"]))
        elif not out["residual_rms_us"] <= MAX_RESIDUAL_RMS_US:
            out["reason"] = ("residual rms %.0f us is too large: are the frame stamps "
                             "de-jittered, and the exposure fixed?" % out["residual_rms_us"])
        else:
            out["valid"] = True
            if not out["n_rising"] or not out["n_falling"]:
                out["reason"] = ("only %s edges: the gamma bias does not cancel" %
                                 ("rising" if out["n_rising"] else "falling"))
        return out


# -- which frames: the camera's frame-period fit -------------------------------------------------

# FitWatch.update's events.
FIT_RESTARTED = "restarted"
FIT_SETTLED = "settled"
# A frame index this much (in frame periods' time) below the last one is the
# fit starting over. With the driver's sequence (uvc_camera always has it)
# timing.FrameClock never gives a frame an index at or below the one
# before it within one fit: after a drop the sequence did not count the
# index jumps forward. Placed by time (its fallback, when the sequence runs
# ahead of the frames) a frame may take the index of the one before it (a
# late frame moved back into the gap it was taken to follow), never one a
# second's worth back.
FIT_BACKWARDS_US = 1_000_000
# Still not ready this long after the fit (re)started: the camera node's
# dejitter is off (it is ready after 1 s of frames otherwise).
FIT_NOT_READY_US = 10_000_000


class FitWatch:
    """Whether the camera node's frame-period fit has settled, from its FrameTimings.

    Until the fit is ready (FrameTiming.fit_ready) the stamps are the
    driver's own, 0..4 ms late by the URB lag. Once ready it follows the
    lower envelope of the frames' times, but that envelope is only the true
    line once the fit's slope has spanned two bottoms of the URB phase
    cycle and its window has held one: before that it may sit up to
    2 x 4000/m us off where it settles (m the URB phases the frames
    sample: 2.7 ms at 30 fps; about 1.1-1.3 ms seen in simulation) and
    drifts as the camera's crystal beats against the host's
    (timing.FrameClock). An edge measured on those stamps is off by as
    much, and while such edges are the majority the robust line keeps them
    (simulated: "valid" 10-15 s after the start, 0.5-1.2 ms off). How long
    that takes depends on the camera: max(window, 2 C) for a URB phase
    cycle of C s, 120 s for a 30 fps camera 22 ppm or more from its URB
    lock (the default 120 s window), 222 s at 12 ppm, never when C is
    longer than the window (11 ppm and closer). A fixed wait of a window
    started measuring up to 1.1 ms off for the cameras in between
    (simulated at 12-18 ppm: "valid" and 0.5-1.1 ms off 20 s after a 120 s
    wait). The camera node knows C from its fit and says when the fit
    holds the true line: FrameTiming.fit_settled
    (timing.FrameFit.settled, which has held for 10 s before it says so).
    So frames and edges count only once fit_settled is true, and the fit
    has run at least settle_us since it (re)started (index * period_us: the
    index counts the frames since the fit started, skipped ones included;
    0 = as soon as it is settled). What was measured goes when the fit
    starts over or stops holding: fit_ready drops (the camera node's fit
    restarted after a gap, a stall or a rate change, or the camera was
    reopened: either begins again at index 0, not ready), fit_settled drops
    (the fit's verdict stopped holding; the stamps may be moving again),
    or the index goes back by more than FIT_BACKWARDS_US of frames. A
    realtime clock stepped back to before the settling is taken as a
    restart too (the fit itself runs on the raw clock and goes on). A
    frame drop the driver's sequence did not show is none of these: the
    index jumps forward, fit_settled stays true, and the camera node marks
    the frames of the next second provisional instead, which the caller
    leaves out.

    update(fit_ready, fit_settled, index, period_us, key_us) per
    FrameTiming, in the order they were published (key_us = its stamp +
    delay_us; provisional ones too: a restart must not be missed for want
    of a frame that counts); returns the events it saw, in order:
    FIT_RESTARTED (the fit started over: drop what was measured),
    FIT_SETTLED (this frame is the first of a settled fit: measure from
    here). accepts_frame / accepts_edge say what may be used.
    """

    def __init__(self, settle_us=0.0):
        self.settle_us = float(settle_us)
        if not (math.isfinite(self.settle_us) and self.settle_us >= 0):
            raise ValueError("FitWatch: settle_us must be >= 0, not %r" % settle_us)
        self.settled = False
        self.since_us = None       # key of the first frame of the settled fit
        self.ready = False         # the latest FrameTiming's fit_ready
        self.fit_settled = False   # ... and its fit_settled (with fit_ready)
        self.span_us = 0.0         # its index * period_us: how long the fit has run
        self.timings = 0
        self.restarts = 0          # fit restarts seen
        self.reason = ""           # why the latest one was taken for a restart
        self._index = None
        self._period_us = 0.0
        self._key_us = None

    def update(self, fit_ready, fit_settled, index, period_us, key_us):
        ready = bool(fit_ready)
        # The camera node sets fit_settled only with fit_ready; a message
        # that says otherwise is not taken for a settled fit.
        holds = ready and bool(fit_settled)
        index = int(index)
        period = float(period_us)
        if not (math.isfinite(period) and period > 0):
            period = 0.0
        events = []
        restart = ""
        if self.ready and not ready:
            restart = "fit_ready dropped at index %d" % index
        elif self._index is not None and \
                (self._index - index) * max(period, self._period_us) > FIT_BACKWARDS_US:
            restart = "its frame index went back from %d to %d" % (self._index, index)
        elif self.fit_settled and not holds:
            # uvc_camera's verdict that the fit holds the true line stopped
            # holding (not seen in simulation once given, but then the
            # stamps may be drifting again): what was measured may be off.
            restart = "fit_settled dropped at index %d" % index
        elif self.settled and key_us < self.since_us:
            # Every frame from here on would be taken for one from before
            # the settling, until the clock got back there.
            restart = ("the frames' stamps went back %.1f s, to before the fit settled (the "
                       "realtime clock stepped?)" % ((self._key_us - key_us) / 1e6))
        self.timings += 1
        self.ready, self.fit_settled = ready, holds
        self._index, self._period_us = index, period
        self._key_us = float(key_us)
        self.span_us = index * period
        if restart:
            self.restarts += 1
            self.reason = restart
            self.settled, self.since_us = False, None
            events.append(FIT_RESTARTED)
        if not self.settled and holds and self.span_us >= self.settle_us:
            self.settled, self.since_us = True, float(key_us)
            events.append(FIT_SETTLED)
        return events

    def accepts_frame(self, key_us):
        """Whether a frame (its stamp + delay_us) is one of the settled fit's."""
        return self.settled and key_us >= self.since_us

    def accepts_edge(self, stamp_us, max_lag_us):
        """Whether every frame within max_lag_us of an edge is one of the settled fit's."""
        return self.settled and stamp_us - max_lag_us >= self.since_us

    def waiting(self):
        """What the calibration waits for: "" once the fit has settled."""
        if self.settled:
            return ""
        if not self.timings:
            return "waiting for the camera's FrameTiming"
        if not self.ready:
            if self.span_us >= FIT_NOT_READY_US:
                return ("waiting for the camera's frame fit: not ready %.0f s after it "
                        "started (is uvc_camera's dejitter off?)" % (self.span_us / 1e6))
            return "waiting for the camera's frame fit to be ready"
        if not self.fit_settled:
            # How long is uvc_camera's to say: it knows the URB phase
            # cycle, and names the fit_window_s that would hold a camera
            # whose cycle is longer than the window (it never settles).
            return ("waiting for the camera's frame fit to settle (FrameTiming.fit_settled): "
                    "it has run %.0f s since it (re)started; \"uvc_camera: timing\" in "
                    "/diagnostics says how long it still needs, or which fit_window_s "
                    "would hold it" % (self.span_us / 1e6))
        return ("waiting for the camera's frame fit to settle: it is settled, but has run "
                "%.0f of the %.0f s settle_s asks for since it (re)started" % (
                    self.span_us / 1e6, self.settle_us / 1e6))

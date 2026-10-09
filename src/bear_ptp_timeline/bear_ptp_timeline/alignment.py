"""Measure, from the signals themselves, how far apart two streams' stamps sit.

Two accelerometers bolted to the same body feel the same shakes. If both
stamp their samples correctly on the shared clock, the same shake carries
the same stamp in both; if one stream's stamps run late by L, its copy of
every shake appears L later. Cross-correlating the two signals finds L
without trusting either clock, which makes it the end-to-end check of the
whole chain (mesh sync, PC seed, host clock fit, USB stamping).

The magnitude |a| is compared rather than the axes because it does not
depend on how each board is mounted. The two sensors sample at different,
jittery rates (100 Hz MPU6050, ~127 Hz BNO085), so both are first resampled
onto one common grid by linear interpolation at their exact stamps;
gravity and slow drift are removed with a straight-line fit so only the
shakes correlate. The peak of the normalised cross-correlation is then
refined between grid points with a parabola, which is why a 500 us grid
can resolve lags of tens of us: the correlation of a band-limited signal is
smooth and very nearly a parabola that close to its peak.

lag_us > 0 means `other` is stamped LATE relative to `reference`, the sign
convention of bear_ptp_msgs/AlignmentEstimate.
"""

import math

import numpy as np

MIN_SAMPLES = 20          # per stream; fewer cannot describe a shake
MIN_CORRELATION = 0.5     # below this the peak is as likely noise as signal
MIN_OVERLAP_GRID = 64     # grid points both streams must cover at every lag


def _as_sorted(t_us, v):
    t = np.asarray(t_us, dtype=np.int64)
    v = np.asarray(v, dtype=np.float64)
    if t.shape != v.shape or t.ndim != 1:
        raise ValueError("stamps and values must be 1-D and the same length")
    # Stable sort: late samples can reach a buffer out of order, and equal
    # stamps keep their arrival order, as on the timeline.
    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def _detrend(y):
    # Least-squares straight line out: removes gravity (the mean) and any
    # slow drift (temperature, a board slowly tilting) that would otherwise
    # dominate the correlation and pull its peak toward zero lag.
    x = np.arange(y.size, dtype=np.float64)
    x -= x.mean()
    y = y - y.mean()
    denom = float(np.dot(x, x))
    if denom > 0:
        y = y - x * (float(np.dot(x, y)) / denom)
    return y


def estimate_lag(ref_t_us, ref_v, oth_t_us, oth_v, max_lag_us, grid_us=500,
                 min_correlation=MIN_CORRELATION):
    """Lag (us) that best lines `oth` up with `ref`, searched over ±max_lag_us.

    Returns dict(lag_us, correlation, n_ref, n_other, valid, reason):
    correlation is the peak normalised correlation (Pearson, -1..1); valid is
    False when there is too little data, too little overlap, the peak sits
    on the edge of the search range, or the correlation is below
    min_correlation. `reason` says why ("" when valid).
    """
    ref_t, ref_v = _as_sorted(ref_t_us, ref_v)
    oth_t, oth_v = _as_sorted(oth_t_us, oth_v)
    result = {"lag_us": 0.0, "correlation": 0.0, "n_ref": int(ref_t.size),
              "n_other": int(oth_t.size), "valid": False, "reason": ""}
    if ref_t.size < MIN_SAMPLES or oth_t.size < MIN_SAMPLES:
        result["reason"] = "too few samples"
        return result
    grid_us = int(grid_us)
    if grid_us <= 0:
        raise ValueError("grid_us must be positive")
    k = max(1, int(math.ceil(float(max_lag_us) / grid_us)))

    # Work in microseconds relative to an integer anchor: Unix microseconds
    # are ~1.8e15, and subtracting in int64 first keeps every stamp exact
    # before anything turns into a float.
    anchor = int(ref_t[0])
    rt = (ref_t - anchor).astype(np.float64)
    ot = (oth_t - anchor).astype(np.float64)

    # The reference grid is the part of the reference span for which the
    # other stream has data at every candidate lag, so each lag is scored
    # over exactly the same reference samples.
    start = max(rt[0], ot[0] + k * grid_us)
    stop = min(rt[-1], ot[-1] - k * grid_us)
    if stop <= start:
        result["reason"] = "streams do not overlap"
        return result
    n = int((stop - start) // grid_us) + 1
    if n < MIN_OVERLAP_GRID:
        result["reason"] = "overlap too short"
        return result
    grid = start + grid_us * np.arange(n, dtype=np.float64)
    ext = start + grid_us * np.arange(-k, n + k, dtype=np.float64)

    r = _detrend(np.interp(grid, rt, ref_v))
    o = _detrend(np.interp(ext, ot, oth_v))
    r_norm = math.sqrt(float(np.dot(r, r)))
    if r_norm == 0.0:
        result["reason"] = "reference is flat"
        return result

    # Numerator for lag j - k: sum_i r[i] * o[i + j]. r has neither mean
    # nor slope, so the other segment's own mean and slope drop out of it.
    # They must drop out of the denominator too, or a slow drift that
    # changes from lag to lag tilts the correlation curve and moves its
    # peak (tens of us on a 10 s window): the segment's spread about its
    # own straight line comes from running sums, one set for all lags.
    num = np.correlate(o, r, mode="valid")              # length 2k + 1
    m = np.arange(o.size, dtype=np.float64)
    c1 = np.concatenate(([0.0], np.cumsum(o)))
    c2 = np.concatenate(([0.0], np.cumsum(o * o)))
    cm = np.concatenate(([0.0], np.cumsum(m * o)))
    j = np.arange(2 * k + 1, dtype=np.float64)
    s1 = c1[n:] - c1[:-n]
    s2 = c2[n:] - c2[:-n]
    # sum over the segment of (i - centre) * o, i counted from its start
    sxy = (cm[n:] - cm[:-n]) - j * s1 - 0.5 * (n - 1) * s1
    sxx = n * (n * n - 1) / 12.0
    var = np.maximum(s2 - s1 * s1 / n - sxy * sxy / sxx, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(var > 0, num / (r_norm * np.sqrt(var)), 0.0)

    p = int(np.argmax(corr))
    peak = float(corr[p])
    offset = 0.0
    if 0 < p < corr.size - 1:
        y0, y1, y2 = float(corr[p - 1]), peak, float(corr[p + 1])
        curve = y0 - 2.0 * y1 + y2
        if curve < 0:
            offset = 0.5 * (y0 - y2) / curve
            peak = y1 - 0.25 * (y0 - y2) * offset
    result["lag_us"] = float((p - k + offset) * grid_us)
    result["correlation"] = float(min(peak, 1.0))
    if p == 0 or p == corr.size - 1:
        result["reason"] = "peak at the edge of the lag range"
    elif peak < min_correlation:
        result["reason"] = "correlation too low"
    else:
        result["valid"] = True
    return result

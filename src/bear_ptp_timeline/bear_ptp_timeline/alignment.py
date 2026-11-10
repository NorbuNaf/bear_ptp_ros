"""Measure, from the signals themselves, how far apart two streams' stamps sit.

Two accelerometers bolted to the same body feel the same shakes. If both
stamp their samples correctly on the shared clock, the same shake carries
the same stamp in both; if one stream's stamps run late by L, its copy of
every shake appears L later. Cross-correlating the two signals finds L
without trusting either clock, which makes it the end-to-end check of the
whole chain (mesh sync, PC seed, host clock fit, USB stamping).

The magnitude |a| is compared rather than the axes because it does not
depend on how each board is mounted. The two sensors sample at different,
jittery rates (e.g. 500 Hz MPU6050, ~500 Hz BNO085), so both are first resampled
onto one common grid by linear interpolation at their exact stamps;
gravity and slow drift are removed with a straight-line fit so only the
shakes correlate. The peak of the normalised cross-correlation is then
refined between grid points with a parabola, which is why a 500 us grid
can resolve lags of tens of us: the correlation of a band-limited signal is
smooth and very nearly a parabola that close to its peak.

lag_us > 0 means `other` is stamped LATE relative to `reference`, the sign
convention of bear_ptp_msgs/AlignmentEstimate.

Over a long window the largest shake decides the lag: the correlation
weighs every event by its squared size. On hardware (2026-10-30, a mesh
MPU6050 against a direct BNO085) gentle bumps agreed to ±0.8 ms, but a
hard knock, whose energy sits near both sensors' Nyquist frequency, moved
an 8 s window's lag by up to ±4 ms on its own, and every window that held
it (four, at a 2 s period) reported the same number. So EventAligner finds
each bump in the reference (find_events), estimates the lag in a short
window centred on it, and reports the running median of the last few.

Besides too little data, an estimate is invalid when its peak sits on the
edge of the lag range, when its correlation is below min_correlation, when
another lag outside the main peak scores within min_peak_margin of it (two
candidate alignments, no one answer), or when the reference's shake energy
within edge_guard_us of either end of the window is more than
max_edge_ratio times its average density: an event cut by the window edge
can be matched against the wrong part of the other stream, which on that
bench gave a "valid" -127 ms at r 0.66. The extra checks are off unless
asked for.
"""

import math
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MIN_SAMPLES = 20          # per stream; fewer cannot describe a shake
MIN_CORRELATION = 0.5     # below this the peak is as likely noise as signal
MIN_OVERLAP_GRID = 64     # grid points both streams must cover at every lag
HIGHPASS_US = 100_000     # edge check: the reference less its 100 ms running mean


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


def _running_mean(y, width):
    """Mean of y over `width` samples centred on each (fewer at the ends)."""
    if width <= 1:
        return y.copy()
    c = np.concatenate(([0.0], np.cumsum(y)))
    i = np.arange(y.size)
    lo = np.clip(i - width // 2, 0, y.size)
    hi = np.clip(i + width // 2 + 1, 0, y.size)
    return (c[hi] - c[lo]) / (hi - lo)


def _edge_ratio(r, grid_us, edge_guard_us):
    """Shake energy of the gridded reference within edge_guard_us of either
    end of the window, per unit time, over its average per unit time: 1 for
    energy spread evenly, large when an event sits on an edge. 0 when the
    guard is off or covers the whole window."""
    g = int(edge_guard_us // grid_us)
    if g <= 0 or 2 * g >= r.size:
        return 0.0
    hp = r - _running_mean(r, max(1, int(HIGHPASS_US // grid_us)))
    e = hp * hp
    total = float(e.sum())
    if total <= 0.0:
        return 0.0
    return float((e[:g].sum() + e[-g:].sum()) / total) * r.size / (2.0 * g)


def _second_peak(corr, p, margin):
    """Best correlation outside the peak at p. The peak's lobe runs out from
    p on each side while the correlation keeps falling or stays within
    `margin` of the peak; whatever lies beyond is another candidate. -1
    when the lobe covers the whole lag range."""
    top = float(corr[p]) - margin
    lo = p
    while lo > 0 and (corr[lo - 1] <= corr[lo] or corr[lo - 1] >= top):
        lo -= 1
    hi = p
    while hi < corr.size - 1 and (corr[hi + 1] <= corr[hi] or corr[hi + 1] >= top):
        hi += 1
    outside = np.concatenate((corr[:lo], corr[hi + 1:]))
    return float(outside.max()) if outside.size else -1.0


def estimate_lag(ref_t_us, ref_v, oth_t_us, oth_v, max_lag_us, grid_us=500,
                 min_correlation=MIN_CORRELATION, min_peak_margin=0.0,
                 edge_guard_us=0, max_edge_ratio=0.0):
    """Lag (us) that best lines `oth` up with `ref`, searched over ±max_lag_us.

    Returns dict(lag_us, correlation, n_ref, n_other, valid, reason,
    second_correlation, edge_ratio): correlation is the peak normalised
    correlation (Pearson, -1..1); valid is False when there is too little
    data, too little overlap, the peak sits on the edge of the search range,
    the correlation is below min_correlation, another lag outside the peak
    scores within min_peak_margin of it (when min_peak_margin > 0), or the
    reference's shake energy within edge_guard_us of either end is more than
    max_edge_ratio times its average density (when both are > 0). `reason`
    says why ("" when valid).
    """
    ref_t, ref_v = _as_sorted(ref_t_us, ref_v)
    oth_t, oth_v = _as_sorted(oth_t_us, oth_v)
    result = {"lag_us": 0.0, "correlation": 0.0, "n_ref": int(ref_t.size),
              "n_other": int(oth_t.size), "valid": False, "reason": "",
              "second_correlation": -1.0, "edge_ratio": 0.0}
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
    second = _second_peak(corr, p, min_peak_margin)
    offset = 0.0
    if 0 < p < corr.size - 1:
        y0, y1, y2 = float(corr[p - 1]), peak, float(corr[p + 1])
        curve = y0 - 2.0 * y1 + y2
        if curve < 0:
            offset = 0.5 * (y0 - y2) / curve
            peak = y1 - 0.25 * (y0 - y2) * offset
    result["lag_us"] = float((p - k + offset) * grid_us)
    result["correlation"] = float(min(peak, 1.0))
    result["second_correlation"] = second
    result["edge_ratio"] = _edge_ratio(r, grid_us, edge_guard_us)
    if p == 0 or p == corr.size - 1:
        result["reason"] = "peak at the edge of the lag range"
    elif peak < min_correlation:
        result["reason"] = "correlation too low"
    elif min_peak_margin > 0 and float(corr[p]) - second < min_peak_margin:
        result["reason"] = "peak not unique (another lag scores %.3f)" % second
    elif max_edge_ratio > 0 and result["edge_ratio"] > max_edge_ratio:
        result["reason"] = "event at the window edge (edge energy x%.1f)" % result["edge_ratio"]
    else:
        result["valid"] = True
    return result


def find_events(t_us, a, threshold, min_gap_us=300_000, baseline_us=1_000_000):
    """Bumps in one stream's |a|, oldest first, as (stamp_us, size).

    size is the deviation of |a| from its running median over about
    baseline_us (gravity and slow tilts), either sign: an impact pushes |a|
    up, a drop pulls it toward zero. Every sample deviating by more than
    `threshold` is a candidate; candidates are taken largest first and each
    suppresses any other within min_gap_us, so a bump that rings yields one
    event, at its largest sample. An event within min_gap_us of the newest
    sample may still be overtaken by a larger one; EventAligner waits for it.
    """
    t, v = _as_sorted(t_us, a)
    if t.size < 3:
        return []
    spacing = float(np.median(np.diff(t))) or 1.0
    width = min(max(3, int(baseline_us / spacing)) | 1, t.size if t.size % 2 else t.size - 1)
    padded = np.pad(v, width // 2, mode="edge")
    dev = v - np.median(sliding_window_view(padded, width), axis=1)
    candidates = np.flatnonzero(np.abs(dev) > threshold)
    taken = []
    for i in candidates[np.argsort(-np.abs(dev[candidates]), kind="stable")]:
        if all(abs(int(t[i]) - int(t[j])) >= min_gap_us for j in taken):
            taken.append(i)
    return [(int(t[i]), float(dev[i])) for i in sorted(taken)]


class EventAligner:
    """Per-bump lags of one stream against the reference, and their median.

    update() is called with the two streams' recent (stamp_us, |a|) samples,
    as often as convenient. Each bump of the reference (find_events) is
    estimated once, with estimate_lag over half_window_us either side of it,
    as soon as both streams cover that window and the bump can no longer be
    overtaken by a larger one. The headline is the median of the last
    median_n valid bump lags no older than max_age_us, valid once there are
    median_min of them. Bumps too small or too unlike each other to measure
    (most invalid ones) leave it alone; but median_min bumps in a row whose
    best match is at the edge of the lag range mean the lag itself has moved
    out of it (a clock step), and clear it, so the headline goes invalid
    rather than keep reporting the old lag.
    """

    def __init__(self, max_lag_us, grid_us=500, half_window_us=500_000, threshold=0.5,
                 min_gap_us=300_000, baseline_us=1_000_000, median_n=10, median_min=5,
                 max_age_us=300_000_000, min_correlation=MIN_CORRELATION, min_peak_margin=0.0,
                 edge_guard_us=0, max_edge_ratio=0.0):
        self.max_lag_us = int(max_lag_us)
        self.grid_us = int(grid_us)
        self.half_window_us = int(half_window_us)
        self.threshold = float(threshold)
        self.min_gap_us = int(min_gap_us)
        self.baseline_us = int(baseline_us)
        self.median_min = int(median_min)
        self.max_age_us = int(max_age_us)
        self.checks = {"min_correlation": min_correlation, "min_peak_margin": min_peak_margin,
                       "edge_guard_us": edge_guard_us, "max_edge_ratio": max_edge_ratio}
        self.done_us = None                      # the newest bump already estimated
        self.recent = deque(maxlen=int(median_n))  # (stamp_us, lag_us, correlation), valid only
        self.off_range = 0                       # bumps in a row matched at the lag range's edge
        self.cleared = False                     # the last clear was for that

    def update(self, ref, oth):
        """New bump estimates since the last call (estimate_lag dicts plus
        event_us and size), oldest first."""
        if len(ref) < MIN_SAMPLES or len(oth) < MIN_SAMPLES:
            return []
        rt = np.fromiter((t for t, _ in ref), dtype=np.int64, count=len(ref))
        rv = np.fromiter((v for _, v in ref), dtype=np.float64, count=len(ref))
        ot = np.fromiter((t for t, _ in oth), dtype=np.int64, count=len(oth))
        ov = np.fromiter((v for _, v in oth), dtype=np.float64, count=len(oth))
        span = self.half_window_us + self.max_lag_us
        newest_ref = int(rt.max())
        ready_us = min(newest_ref - self.min_gap_us, int(ot.max()) - span, newest_ref - span)
        oldest_us = max(int(rt.min()), int(ot.min())) + span
        out = []
        for event_us, size in find_events(rt, rv, self.threshold, self.min_gap_us,
                                          self.baseline_us):
            # One bump suppresses smaller ones within min_gap_us, the newest
            # estimated one included.
            if self.done_us is not None and event_us < self.done_us + self.min_gap_us:
                continue
            if event_us > ready_us:
                break
            self.done_us = event_us
            if event_us < oldest_us:
                continue        # its window is no longer whole in the buffers
            lo, hi = event_us - self.half_window_us, event_us + self.half_window_us
            r_in = (rt >= lo) & (rt <= hi)
            o_in = (ot >= lo - self.max_lag_us) & (ot <= hi + self.max_lag_us)
            result = estimate_lag(rt[r_in], rv[r_in], ot[o_in], ov[o_in], self.max_lag_us,
                                  self.grid_us, **self.checks)
            result["event_us"] = event_us
            result["size"] = size
            if result["valid"]:
                self.recent.append((event_us, result["lag_us"], result["correlation"]))
                self.off_range = 0
                self.cleared = False
            elif result["reason"] == "peak at the edge of the lag range":
                self.off_range += 1
                if self.off_range >= self.median_min:
                    self.recent.clear()
                    self.cleared = True
            out.append(result)
        return out

    def median(self, now_us=None):
        """dict(lag_us, correlation, n, first_us, last_us, valid, reason) of
        the last valid bump lags no older than max_age_us before now_us (the
        newest stamp; None keeps them all); lag 0 and invalid with fewer than
        median_min."""
        if now_us is not None:
            while self.recent and self.recent[0][0] < now_us - self.max_age_us:
                self.recent.popleft()
        n = len(self.recent)
        result = {"lag_us": 0.0, "correlation": 0.0, "n": n, "first_us": 0, "last_us": 0,
                  "valid": n >= self.median_min, "reason": ""}
        if not result["valid"]:
            result["reason"] = (
                "the last %d bumps matched at the edge of the lag range" % self.off_range
                if self.cleared else "%d valid bumps in the last %.0f s, %d needed" % (
                    n, self.max_age_us / 1e6, self.median_min))
        if n:
            result["lag_us"] = float(np.median([lag for _, lag, _ in self.recent]))
            result["correlation"] = float(np.median([c for _, _, c in self.recent]))
            result["first_us"] = self.recent[0][0]
            result["last_us"] = self.recent[-1][0]
        return result

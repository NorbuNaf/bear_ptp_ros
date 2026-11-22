"""Taps seen by an IMU and by the camera: how late the camera's stamps are against the IMU's.

Tap the rig that holds both the camera and an IMU. The IMU feels the impact
as a spike in |a|; the camera sees the image jump as the rig rings. If both
are stamped right on the same clock, the two onsets carry the same stamp;
if the camera's stamps run late by L, its onset appears L later. This is the
end-to-end check of the camera's stamps against the sensors they are meant
to be fused with, in the stitcher's terms: lag_us > 0 means the camera is
stamped LATE relative to the IMU (bear_ptp_msgs/AlignmentEstimate).

The IMU side (imu_onsets). Bumps are found exactly as the stitcher finds
them (bear_ptp_timeline.alignment.find_events: the deviation of |a| from its
running median over baseline_us, suppressed within min_gap_us of a larger
one). A bump's peak sample is not its onset: the onset is the instant the
deviation rose through onset_fraction of the peak's, interpolated between
the last sample below that level and the first at or above it, walking back
from the peak. A hard tap's spike lasts a few ms, about one sample period of
a 200 Hz IMU, so where the samples fall on it moves this estimate by up to a
sample period either way from tap to tap; over taps at random phases that
scatter mostly averages out in the median (the synthetic tests measure it).
What does not average out is whatever latency the IMU's own stamps leave
in, which belongs to the IMU, not to the camera: for the BNO085, its
accelerometer report's own. Node 2's MPU6050 is stamped at its data-ready
edge less BEAR_MPU6050_LAG_US, its filter's delay as calibrated against the
direct BNO085 (Bear_PTP's defaults: 500 Hz, DLPF 1, 2200 us), so built that
way it reads with the BNO085; built with another DLPF or rate it is off by
the difference.

The camera side (BandMotion, camera_onset). A rolling shutter samples the
scene row by row: row r of a frame was exposed at its own instant
(timing.row_stamp_us), ~30 us after the row above it at 1080p30. So each
frame is cut into `bands` horizontal bands, and each band gives one sample
of "how much did the image change", at the mid-exposure instant of its
centre row: the mean |gray - previous frame's gray| over the band. That is
a sample of the displacement between the band's two exposures, one frame
period apart, so it rises as soon as the rig has moved by the time that band
was exposed, and a frame gives ~bands samples a readout_us / bands apart
instead of one per frame. Bands differ in texture (a white wall changes
less than a bookshelf when it moves), so each is z-scored against its OWN
recent history: its median and MAD over the last baseline_frames frames.
Values standing out of that history (z > reject_z: motion) are kept out of
it, so a tap still ringing does not raise the baseline the next tap is
judged against. camera_onset is then the first instant inside the tap's
window where a band's z rises through z_threshold (and the next `confirm`
samples stay above it: one band flickering is not the rig moving),
interpolated between that sample and the one before it.

The camera onset is off by its detection delay, and by its exposure. The
image has to move far enough for a band's change to stand z_threshold
robust sigmas out of its noise before the onset is seen, and that takes
time after the impact, the detection delay x: more for a gentle tap, a
smooth or dim scene, a short lens; less for a hard tap on a textured scene.
A row integrates the light of its whole exposure E, from t - E/2 to
t + E/2, and is stamped at the middle t, so motion that starts at t0
already changes the rows stamped from t0 - E/2 on. For a linear start the
onset comes out x late when x >= E/2, and sqrt(2 x E) - E/2 when not:
earlier, down to E/2 EARLY for a tap seen at once. Against that, a long
exposure blurs the moving image, which weakens a band's change and delays
a gentle tap's onset. So under a long exposure a hard tap reads early and
a gentle one later, by amounts that depend on the tap as much as on the
camera; only a short exposure (E/2 under x) leaves the plain detection
delay, and the check wants a manual exposure of a millisecond or two
(camera_tap_calib.launch.py sets 2 ms).

A tap landing in the vertical blanking between two frames (the last row
read out to the next frame's first row) is seen only by the next frame's
first rows; the interpolation spreads that gap but cannot see into it. A
frame missing at the onset (dropped by a decoder that fell behind, lost on
a best-effort topic, corrupt, or left out by camera_tap_calib because its
FrameTiming is provisional: its stamp may be a whole number of periods off)
leaves a gap a whole period wider per frame, in which the onset could be
anywhere. BandMotion compares the frame after the gap with the one before
it, so motion that started in the gap mostly shows from that frame's first
band on, and the crossing spans the gap; but a ringing image passes back
through where it rested, so it can also read as still there and cross
again half a ringing cycle later. So a tap with a gap wider than TapAligner.max_span_us
(max_onset_span_us) anywhere between the start of its window and its
camera onset goes out invalid, and one whose window has such a gap but no
onset goes out as frames missing, not as "no camera motion".

The synthetic tests (test_tap_analysis.py) quantify the biases for one
setting: 320x240, 30 fps, 30 ms readout, 2 ms exposure, the image ringing
3 px at 10 Hz after each tap, z_threshold 6. Over 16 taps at random
phases, in five scenes, the camera onset was 1.9..2.1 ms late on the median
(single taps 0.2..3.3 ms); for a 1 px ringing, 6.6 ms (5..10 ms). On the
IMU side (a 200 Hz IMU, a spike peaking 1.5 ms after the tap) the onset was
within 1.3 ms of the tap on the median, mostly early (the interpolation
from the last quiet sample cuts the corner of the steep rise), single taps
up to 3.3 ms either way. The measured lag came out 2.0..3.6 ms above the
true one, and 7 ms for the 1 px ringing. With a 30 ms exposure instead,
the 3 px ringing's onset read 2.8 ms EARLY on the median (the lag 1.2..
1.9 ms below the true one) and the 1 px one's 8..9 ms late. So treat the
tap lag, taken with a short exposure, as an end-to-end check good to a few
milliseconds, which reads LATE by roughly the camera's detection delay, and
as a hint for the sign and rough size of a mistake; the LED calibration
(led_analysis, camera_led_calib) measures the camera's delay to well under
a millisecond and is what delay_us should come from.

TapAligner puts the two together on streams of samples, as EventAligner
does for two IMUs: each IMU bump is measured once, when it can no longer be
overtaken by a larger bump and the camera's samples cover its window (or
the camera has fallen camera_timeout_us behind, when it goes out invalid);
the headline is the median of the last median_n valid taps.

Pure numpy, no ROS; stamps in integer microseconds, band sample instants in
float microseconds on the same clock.
"""

import math
import warnings
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from bear_ptp_timeline.alignment import find_events

from .timing import row_stamp_us

# A robust sigma from a median absolute deviation (Gaussian noise).
MAD_TO_SIGMA = 1.4826
# Smallest spread a band's motion is z-scored with, in gray levels (0..255)
# of mean absolute frame difference: a perfectly still, noiseless band
# (synthetic frames, a black image) would otherwise divide by zero, and any
# change at all would be "infinitely" significant.
MIN_SCALE = 0.02
# Longest an IMU bump may take from its onset to its peak and still be a
# tap: an impact's spike rises within a sample or two (a few ms); a push or
# a tilt takes tens to hundreds of ms.
MAX_RISE_US = 50_000
# Samples after a camera crossing that must stay above z_threshold.
CONFIRM_SAMPLES = 2
# How long a tap waits for the camera's samples to cover its window before
# it goes out invalid (the camera stopped, or its frames stopped decoding).
CAMERA_TIMEOUT_US = 5_000_000
# Most samples a TapAligner buffers per stream, whatever their span.
MAX_BUFFER = 200_000


def _sorted(t_us, v):
    t = np.asarray(t_us, dtype=np.int64)
    v = np.asarray(v, dtype=np.float64)
    if t.shape != v.shape or t.ndim != 1:
        raise ValueError("stamps and values must be 1-D and the same length")
    # Stable, as find_events sorts: equal stamps keep their order, so an
    # index here is the same sample there.
    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def _deviation(t, v, baseline_us):
    """v less its running median, exactly as find_events computes it (same
    window width, same edge padding), so the peak's deviation here is the
    size find_events reports."""
    spacing = float(np.median(np.diff(t))) or 1.0
    width = min(max(3, int(baseline_us / spacing)) | 1, t.size if t.size % 2 else t.size - 1)
    padded = np.pad(v, width // 2, mode="edge")
    return v - np.median(sliding_window_view(padded, width), axis=1)


def imu_onsets(t_us, a_mag, threshold, min_gap_us=300_000, baseline_us=1_000_000,
               onset_fraction=0.3, max_rise_us=MAX_RISE_US):
    """Bumps in an IMU's |a|, oldest first, as (peak_us, onset_us, size).

    peak_us and size are find_events' (the largest sample's stamp and its
    deviation from the running median, m/s^2, either sign). onset_us is when
    the bump began: walking back from the peak through the samples whose
    deviation (taken with the peak's sign) is at least onset_fraction of the
    peak's, to the last one below that level, the crossing is interpolated
    linearly between the two (integer us). The walk stops at the first sample
    below the level, so a bump that rings starts at its largest swing's own
    rise, not at an earlier smaller swing of the other sign.

    Left out: a bump whose onset is more than max_rise_us before its peak,
    or whose crossing falls in a gap in the data that long: a push or a
    tilt, not a tap. (find_events cuts a long bump into pieces min_gap_us
    apart, each its own event; a piece's rise is the whole push before it.)

    Near the start of the data the running median is padded with the first
    sample (as find_events pads it), so a bump within baseline_us / 2 of the
    first sample is measured against a baseline partly made of itself: its
    size comes out short and its onset is not to be trusted. TapAligner
    marks those taps invalid.
    """
    t, v = _sorted(t_us, a_mag)
    if t.size < 3:
        return []
    fraction = float(onset_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("onset_fraction must be between 0 and 1, not %r" % onset_fraction)
    events = find_events(t, v, threshold, min_gap_us, baseline_us)
    if not events:
        return []
    dev = _deviation(t, v, baseline_us)
    out = []
    for peak_us, size in events:
        # The peak's index: the sample at that stamp with that deviation
        # (several samples can share a stamp).
        same = np.flatnonzero(t == peak_us)
        p = int(same[np.argmin(np.abs(dev[same] - size))])
        sign = 1.0 if size >= 0 else -1.0
        level = fraction * abs(size)
        i = p
        while i > 0 and sign * dev[i - 1] >= level and peak_us - int(t[i - 1]) <= min_gap_us:
            i -= 1
        if i == 0 or sign * dev[i - 1] >= level:
            # No quiet sample before it within min_gap_us. (i == 0 cannot
            # happen through find_events, whose padding makes the first
            # sample its own baseline, deviation 0; kept as a guard.)
            continue
        below, above = sign * dev[i - 1], sign * dev[i]
        t0, t1 = int(t[i - 1]), int(t[i])
        if t1 - t0 > max_rise_us:
            continue
        onset = t0 + (level - below) / (above - below) * (t1 - t0)
        if peak_us - onset > max_rise_us:
            continue
        out.append((int(peak_us), int(round(onset)), float(size)))
    return out


class BandMotion:
    """Per horizontal band of each frame, how much the image changed since the
    previous frame, as a z-score against that band's own recent history,
    sampled at the band centre row's mid-exposure instant (see the module
    docstring).

    bands            horizontal bands per frame (fewer when the image has
                     fewer rows: one row each then)
    baseline_frames  frames of history each band's median and MAD come from
    min_frames       values a band needs in its history before it gives
                     samples (default half of baseline_frames, at least 3)
    reject_z         a value scoring above this is motion and stays out of the
                     history; a band whose history runs below min_frames
                     values takes every value again (the scene changed for
                     good, not for a tap: it re-learns)
    min_scale        smallest spread (gray levels) a band is scored with
    """

    def __init__(self, bands=32, baseline_frames=30, min_frames=None, reject_z=4.0,
                 min_scale=MIN_SCALE):
        self.bands = int(bands)
        self.baseline_frames = int(baseline_frames)
        if self.bands < 1 or self.baseline_frames < 3:
            raise ValueError("bands must be >= 1 and baseline_frames >= 3")
        self.min_frames = (max(3, self.baseline_frames // 2) if min_frames is None
                           else int(min_frames))
        if not 1 <= self.min_frames <= self.baseline_frames:
            raise ValueError("min_frames must be 1..baseline_frames")
        self.reject_z = float(reject_z)
        self.min_scale = float(min_scale)
        if not self.min_scale > 0:
            raise ValueError("min_scale must be > 0")
        self.reset()

    def reset(self):
        """Forget the previous frame and every band's history."""
        self.previous = None
        self.previous_stamp_us = None
        self._edges = None          # band boundaries in decoded rows
        self._history = None        # (baseline_frames, n_bands) motion values, NaN = left out
        self._next = 0              # the history row the next frame writes
        self.frames = 0             # frames added since the last reset
        self.restarts = 0           # times a frame could not follow the previous one

    def band_edges(self, rows):
        """Boundaries of the bands over `rows` decoded rows: n_bands + 1 ints,
        bands as even as whole rows allow."""
        n = min(self.bands, int(rows))
        return np.round(np.linspace(0, int(rows), n + 1)).astype(np.int64)

    def add(self, stamp_us, gray, height, readout_us):
        """One frame, in stamp order. Returns [(t_us, z), ...], one per band
        in readout order (first read out first), or [] for a frame that has
        no previous one to compare with (the first, one after a resolution
        change or a stamp that does not advance) and while the bands'
        histories fill.

        stamp_us    the frame's header stamp: its middle row's mid-exposure
        gray        the decoded luminance (jpeg.decode_gray, any reduce),
                    gray levels 0..255; decoded row i covers full-resolution
                    rows i*s .. i*s + s - 1 with s = height // decoded rows
        height      full-resolution rows (FrameTiming.height)
        readout_us  first to last row's readout span (0: unknown, every band
                    then gets the frame's stamp)
        """
        gray = np.asarray(gray, dtype=np.float32)
        if gray.ndim != 2 or gray.shape[0] < 1 or gray.shape[1] < 1:
            raise ValueError("gray must be a 2-D image, not shape %s" % (gray.shape,))
        height = int(height)
        if height < gray.shape[0]:
            raise ValueError("height %d is less than the image's %d rows" % (
                height, gray.shape[0]))
        previous, previous_stamp = self.previous, self.previous_stamp_us
        self.previous, self.previous_stamp_us = gray, stamp_us
        self.frames += 1
        if previous is None:
            return []
        if previous.shape != gray.shape:
            # A new mode: the bands mean other rows now.
            self.restarts += 1
            self._edges = self._history = None
            return []
        if stamp_us <= previous_stamp:
            # Out of order or repeated: no time passed between the two, so
            # their difference says nothing about when anything moved.
            self.restarts += 1
            return []
        if self._edges is None:
            self._edges = self.band_edges(gray.shape[0])
            n = len(self._edges) - 1
            self._history = np.full((self.baseline_frames, n), np.nan)
            self._next = 0
        edges = self._edges
        row_motion = np.abs(gray - previous).mean(axis=1, dtype=np.float64)
        motion = np.add.reduceat(row_motion, edges[:-1]) / np.diff(edges)

        history = self._history
        counts = np.count_nonzero(~np.isnan(history), axis=0)
        with warnings.catch_warnings():
            # A band whose history is empty has an all-NaN column: no median
            # (NaN), which the count check below leaves out anyway.
            warnings.simplefilter("ignore", RuntimeWarning)
            centre = np.nanmedian(history, axis=0)
            spread = np.nanmedian(np.abs(history - centre), axis=0)
        scale = np.maximum(MAD_TO_SIGMA * np.nan_to_num(spread), self.min_scale)
        ready = counts >= self.min_frames
        z = np.where(ready, (motion - np.nan_to_num(centre)) / scale, np.nan)
        # Into the history: everything while a band is still learning, only
        # the unremarkable values once it scores them.
        keep = ~ready | (z <= self.reject_z)
        history[self._next] = np.where(keep, motion, np.nan)
        self._next = (self._next + 1) % self.baseline_frames

        # Full-resolution row at each band's centre: decoded rows [a, b)
        # are full rows [a*s, b*s), centred at (a + b) * s / 2 - 0.5.
        scale_rows = max(1, height // gray.shape[0])
        out = []
        for b in range(len(edges) - 1):
            if not ready[b]:
                continue
            row = (edges[b] + edges[b + 1]) * scale_rows / 2.0 - 0.5
            out.append((float(row_stamp_us(stamp_us, row, height, readout_us)), float(z[b])))
        out.sort(key=lambda sample: sample[0])
        return out


def _as_arrays(samples):
    """(t, z) float64 arrays of [(t_us, z), ...] in time order (stable)."""
    pairs = list(samples)
    t = np.fromiter((p[0] for p in pairs), dtype=np.float64, count=len(pairs))
    z = np.fromiter((p[1] for p in pairs), dtype=np.float64, count=len(pairs))
    order = np.argsort(t, kind="stable")
    return t[order], z[order]


def max_onset_span_us(period_us, readout_us, bands):
    """The widest gap between two camera samples a crossing may be
    interpolated across (us), for frames period_us apart, each read out
    over readout_us and cut into `bands` bands; None when the period is
    unknown (not > 0).

    Two consecutive frames' samples are at most the vertical blanking plus
    one band apart: period - readout + readout / bands (a whole period with
    one band, or with readout 0, when every band carries the frame's
    stamp). A frame missing between them (dropped by a decoder that fell
    behind, lost on a best-effort topic, corrupt, skipped by the camera,
    left out as provisional) widens that gap by a whole period, each further
    one by another, and the onset could then be anywhere in it. Half a
    period above the normal gap tells the two apart with half a period to
    spare either way, whatever the readout and the number of bands."""
    period_us = float(period_us)
    if not period_us > 0:
        return None
    readout_us = min(max(float(readout_us), 0.0), period_us)
    return 1.5 * period_us - readout_us + readout_us / max(1, int(bands))


def _find_onset(t, z, start_us, end_us, z_threshold, confirm, max_span_us=None):
    """The camera's onset in [start_us, end_us] of time-ordered samples (t, z).

    Returns (onset_us | None, reason, span_us, peak_z): reason is "" when an
    onset was found; span_us is the gap the crossing was interpolated
    across, or the too-wide gap that made it invalid (0 for none); peak_z
    the largest z in the window (None without samples).

    max_span_us (None: any) is the widest gap between samples that is not a
    missing frame. A crossing with a wider gap anywhere between the last
    sample before the window and itself gives no onset ("camera frame
    missing at the onset"): the camera was still before the window and is
    moving at the crossing, so it started somewhere in between, maybe in
    the missing frames. Quiet samples after the gap do not clear it: a
    ringing image passes back through where it rested (twice a cycle), so
    motion that began in the gap can read as still for a band or a frame
    after it and then cross again, a ringing half-cycle later than the
    start. A window without an onset that has such a gap, or a wider
    stretch from its last sample to its end, gives "camera frames missing
    in the window" rather than "no camera motion": the motion may have
    come and gone in the hole (several frames of provisional ones, say).
    """
    i0 = int(np.searchsorted(t, start_us, side="left"))
    i1 = int(np.searchsorted(t, end_us, side="right"))
    if i1 <= i0:
        return None, "no camera frames in the window", 0.0, None
    peak_z = float(np.max(z[i0:i1]))
    if i0 == 0:
        # Nothing before the window: the camera may have been moving already.
        return None, "camera samples begin inside the window", 0.0, peak_z
    if z[i0 - 1] >= z_threshold:
        return None, "camera already moving before the window (z %.1f)" % z[i0 - 1], 0.0, peak_z
    for i in range(i0, i1):
        if z[i] < z_threshold or z[i - 1] >= z_threshold:
            continue
        after = z[i + 1:i + 1 + confirm]
        if after.size < confirm or np.any(after < z_threshold):
            continue    # one band flickering, or not followed (yet)
        below, above = z[i - 1], z[i]
        span = float(t[i] - t[i - 1])
        if max_span_us is not None:
            widest = float(np.max(np.diff(t[i0 - 1:i + 1])))
            if widest > max_span_us:
                return None, "camera frame missing at the onset (gap %.1f ms)" % (
                    widest / 1e3), widest, peak_z
        onset = float(t[i - 1] + (z_threshold - below) / (above - below) * span)
        return onset, "", span, peak_z
    if max_span_us is not None:
        # The widest stretch of the window without a sample: between two
        # samples (the one before the window included), or from the last
        # one in it to the end when later samples show the camera went on.
        edges = t[i0 - 1:min(i1 + 1, t.size)]
        widest = float(np.max(np.minimum(edges[1:], end_us) - np.maximum(edges[:-1], start_us)))
        if widest > max_span_us:
            return None, "camera frames missing in the window (gap %.1f ms)" % (
                widest / 1e3), widest, peak_z
    if peak_z >= z_threshold:
        return None, "camera motion in the window but no clean onset (peak z %.1f)" % peak_z, \
            0.0, peak_z
    return None, "no camera motion in the window (peak z %.1f < %.1f)" % (
        peak_z, z_threshold), 0.0, peak_z


def camera_onset(samples, start_us, end_us, z_threshold, confirm=CONFIRM_SAMPLES,
                 max_span_us=None):
    """When the camera started to move inside [start_us, end_us]: the first
    instant a band's z rises through z_threshold there, interpolated linearly
    between that sample and the one before it, float us; None when there is
    no such rise, when the samples begin inside the window, when the camera
    was already above the threshold just before it (still moving from
    something else), or when a gap between samples wider than max_span_us
    (a frame missing; None: any gap) lies anywhere between the last sample
    before the window and the rise: the motion may have begun in it
    (_find_onset). A crossing counts only if the next `confirm` samples
    stay at or above the threshold.

    samples: [(t_us, z), ...] (BandMotion.add's output, several frames' worth,
    any order)."""
    t, z = _as_arrays(samples)
    onset, _, _, _ = _find_onset(t, z, float(start_us), float(end_us), float(z_threshold),
                                 int(confirm), None if max_span_us is None else float(max_span_us))
    return onset


class TapAligner:
    """Per-tap lags of the camera against an IMU, and their median.

    add_imu() takes the IMU's |a| samples, add_camera() BandMotion's
    samples, in any amounts; update() measures every IMU bump (imu_onsets)
    that is ready: no longer within min_gap_us of the newest IMU sample (a
    larger bump could still take its place) and either covered by the
    camera's samples up to its onset + max_lag_us, or camera_timeout_us
    older than that (then it goes out invalid rather than wait forever).
    Each is measured once. The camera's onset is looked for within
    +-max_lag_us of the IMU's onset; lag_us = camera onset - IMU onset, > 0
    when the camera is stamped late. max_span_us (None: no limit; an
    attribute the caller may change as the frames' period and readout
    become known, see max_onset_span_us) is the widest gap between camera
    samples that is not a frame missing: a tap with a wider one between the
    start of its window and its camera onset goes out invalid ("camera
    frame missing at the onset"), and one without an onset whose window has
    a wider one goes out as "camera frames missing", which, unlike "no
    camera motion", does not count towards clearing the median.

    The headline (median) is the median of the last median_n valid taps no
    older than max_age_us, valid once there are median_min of them. As
    EventAligner clears its median when the lag leaves its range, median_min
    taps in a row with no camera motion in their window clear this one: the
    lag has moved beyond max_lag_us (a clock step), or the camera no longer
    sees the taps, and either way the old number is no longer the answer.
    """

    def __init__(self, max_lag_us=100_000, threshold=2.0, z_threshold=6.0, min_gap_us=300_000,
                 baseline_us=1_000_000, median_n=10, median_min=5, onset_fraction=0.3,
                 max_age_us=300_000_000, confirm=CONFIRM_SAMPLES,
                 camera_timeout_us=CAMERA_TIMEOUT_US, max_rise_us=MAX_RISE_US,
                 max_span_us=None):
        self.max_lag_us = int(max_lag_us)
        self.threshold = float(threshold)
        self.z_threshold = float(z_threshold)
        self.min_gap_us = int(min_gap_us)
        self.baseline_us = int(baseline_us)
        self.median_min = int(median_min)
        self.onset_fraction = float(onset_fraction)
        self.max_age_us = int(max_age_us)
        self.confirm = int(confirm)
        self.camera_timeout_us = int(camera_timeout_us)
        self.max_rise_us = int(max_rise_us)
        if self.max_lag_us <= 0 or self.min_gap_us < 0 or self.baseline_us <= 0:
            raise ValueError("max_lag_us and baseline_us must be > 0, min_gap_us >= 0")
        if int(median_n) < 1 or not 1 <= self.median_min <= int(median_n):
            raise ValueError("need 1 <= median_min <= median_n")
        if not self.threshold > 0 or not math.isfinite(self.z_threshold):
            raise ValueError("threshold must be > 0 and z_threshold finite")
        if self.confirm < 0 or self.camera_timeout_us < 0 or self.max_rise_us <= 0:
            raise ValueError("confirm and camera_timeout_us must be >= 0, max_rise_us > 0")
        self.max_span_us = None if max_span_us is None else float(max_span_us)
        if self.max_span_us is not None and not self.max_span_us > 0:
            raise ValueError("max_span_us must be > 0 (or None)")
        # Behind the newest sample a buffer must still hold: the running
        # median before a bump, the bump's suppression gap, its window, and
        # the time it may wait for the camera.
        self.keep_us = (self.baseline_us + self.min_gap_us + 2 * self.max_lag_us
                        + self.camera_timeout_us)
        self.imu = deque(maxlen=MAX_BUFFER)       # (t_us int, |a|)
        self.camera = deque(maxlen=MAX_BUFFER)    # (t_us float, z)
        self.newest_imu_us = None
        self.newest_camera_us = None
        self.done_us = None                       # the newest bump already measured
        self.recent = deque(maxlen=int(median_n))  # (imu_onset_us, lag_us), valid only
        self.taps = 0                             # bumps measured
        self.valid_taps = 0
        self.no_motion = 0                        # taps in a row without camera motion
        self.cleared = False                      # the last clear was for that

    # -- inputs -------------------------------------------------------------------

    def add_imu(self, t_us, a_mag):
        """One |a| sample (m/s^2) stamped t_us, or sequences of them."""
        if np.ndim(t_us) == 0:
            pairs = [(int(t_us), float(a_mag))]
        else:
            pairs = [(int(t), float(a)) for t, a in zip(t_us, a_mag)]
        for t, a in pairs:
            self.imu.append((t, a))
            if self.newest_imu_us is None or t > self.newest_imu_us:
                self.newest_imu_us = t
        self._trim()

    def add_camera(self, samples):
        """BandMotion samples [(t_us, z), ...]."""
        for t, z in samples:
            t = float(t)
            self.camera.append((t, float(z)))
            if self.newest_camera_us is None or t > self.newest_camera_us:
                self.newest_camera_us = t
        self._trim()

    def _trim(self):
        # Each stream against its own newest stamp, so neither grows while
        # the other is silent. keep_us covers a camera running up to
        # camera_timeout_us behind the IMU (frames wait to be decoded); a
        # stream further behind than that finds the other's samples gone,
        # and its taps go out invalid, as they would by the timeout anyway.
        if self.newest_imu_us is not None:
            oldest = self.newest_imu_us - self.keep_us
            while self.imu and self.imu[0][0] < oldest:
                self.imu.popleft()
        if self.newest_camera_us is not None:
            oldest = self.newest_camera_us - self.keep_us
            while self.camera and self.camera[0][0] < oldest:
                self.camera.popleft()

    # -- measuring ----------------------------------------------------------------

    def update(self):
        """The taps measured since the last call, oldest first, as dicts:
        event_us (the IMU peak), size (m/s^2), imu_onset_us, camera_onset_us
        (float, None if not found), lag_us (camera onset - IMU onset, None
        if not found), camera_z (largest z in the window), span_us (the
        camera gap the onset was interpolated across, or the too-wide gap
        it fell in), imu_samples and
        camera_samples (in the window), valid, reason ("" when valid)."""
        if len(self.imu) < 3:
            return []
        t, v = _sorted([s[0] for s in self.imu], [s[1] for s in self.imu])
        newest_imu = int(t[-1])
        # Before the first bump is measured the buffer still begins where the
        # IMU's data did: a bump closer to that than half the running
        # median's window was measured against a baseline made of itself.
        first_imu = int(t[0]) if self.done_us is None else None
        if self.done_us is not None:
            # Only what can still hold a new bump, plus the running median's
            # reach before it and the last measured bump itself (it suppresses
            # its own ringing, as it did when it was found).
            keep = t >= self.done_us - self.baseline_us
            t, v = t[keep], v[keep]
        events = imu_onsets(t, v, self.threshold, self.min_gap_us, self.baseline_us,
                            self.onset_fraction, self.max_rise_us)
        if not events:
            return []
        ct, cz = _as_arrays(self.camera) if self.camera else (np.empty(0), np.empty(0))
        newest_cam = self.newest_camera_us
        out = []
        for peak_us, onset_us, size in events:
            if self.done_us is not None and peak_us < self.done_us + self.min_gap_us:
                continue
            if peak_us > newest_imu - self.min_gap_us:
                break
            end_us = onset_us + self.max_lag_us
            covered = newest_cam is not None and newest_cam >= end_us
            if not covered and newest_imu < end_us + self.camera_timeout_us:
                break
            self.done_us = peak_us
            result = self._measure(peak_us, onset_us, size, t, ct, cz, covered)
            if first_imu is not None and peak_us - first_imu < self.baseline_us // 2:
                result.update(valid=False, reason="IMU data begins too close before the tap")
            self._count(result)
            out.append(result)
        self._trim()
        return out

    def _measure(self, peak_us, onset_us, size, imu_t, ct, cz, covered):
        start_us, end_us = onset_us - self.max_lag_us, onset_us + self.max_lag_us
        result = {"event_us": int(peak_us), "size": float(size), "imu_onset_us": int(onset_us),
                  "camera_onset_us": None, "lag_us": None, "camera_z": None, "span_us": 0.0,
                  "imu_samples": int(np.count_nonzero((imu_t >= start_us) & (imu_t <= end_us))),
                  "camera_samples": int(np.count_nonzero((ct >= start_us) & (ct <= end_us))),
                  "valid": False, "reason": ""}
        onset, reason, span, peak_z = _find_onset(ct, cz, float(start_us), float(end_us),
                                                  self.z_threshold, self.confirm,
                                                  self.max_span_us)
        result["camera_z"] = peak_z
        result["span_us"] = span
        window = "+-%.0f ms of the tap" % (self.max_lag_us / 1e3)
        if onset is None:
            if reason.startswith("no camera frames"):
                reason = "no camera frames within " + window
            elif reason.startswith(("no camera motion", "camera frames missing")):
                reason = reason.replace("in the window", "within " + window)
            if not covered:
                reason += " (camera frames stopped before the window ended)"
            result["reason"] = reason
            return result
        result.update(camera_onset_us=onset, lag_us=onset - onset_us, valid=True)
        return result

    def _count(self, result):
        self.taps += 1
        if result["valid"]:
            self.valid_taps += 1
            self.recent.append((result["imu_onset_us"], result["lag_us"]))
            self.no_motion = 0
            self.cleared = False
        elif result["reason"].startswith("no camera motion"):
            self.no_motion += 1
            if self.no_motion >= self.median_min:
                self.recent.clear()
                self.cleared = True

    def median(self, now_us=None):
        """dict(lag_us, correlation, n, first_us, last_us, spread_us, valid,
        reason) of the last valid taps no older than max_age_us before now_us
        (None keeps them all), as EventAligner.median. correlation is 0.0: a
        tap is timed by its onsets, nothing is correlated. spread_us is the
        taps' robust sigma (1.4826 * MAD) about the median: how far a single
        tap scatters."""
        if now_us is not None:
            while self.recent and self.recent[0][0] < now_us - self.max_age_us:
                self.recent.popleft()
        n = len(self.recent)
        result = {"lag_us": 0.0, "correlation": 0.0, "n": n, "first_us": 0, "last_us": 0,
                  "spread_us": 0.0, "valid": n >= self.median_min, "reason": ""}
        if not result["valid"]:
            result["reason"] = (
                "the last %d taps showed no camera motion within +-%.0f ms" % (
                    self.no_motion, self.max_lag_us / 1e3)
                if self.cleared else "%d valid taps in the last %.0f s, %d needed" % (
                    n, self.max_age_us / 1e6, self.median_min))
        if n:
            lags = np.array([lag for _, lag in self.recent], dtype=np.float64)
            centre = float(np.median(lags))
            result["lag_us"] = centre
            result["spread_us"] = float(MAD_TO_SIGMA * np.median(np.abs(lags - centre)))
            result["first_us"] = int(self.recent[0][0])
            result["last_us"] = int(self.recent[-1][0])
        return result

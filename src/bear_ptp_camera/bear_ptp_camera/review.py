"""Review a recording: the camera's frames against an IMU, bump by bump.

    ros2 run bear_ptp_camera camera_review <bag> [<bag> ...] [--imu direct_imu:0:1]

Reads one or more bags (ros2 bag record; the camera's and the IMU's topics
may be in different bags, recorded on different hosts) holding
/camera/image_raw/compressed, /camera/frame_timing and one or more
SensorSample topics (/direct_imu/samples, /bear_ptp/samples), and answers
"is the frame the IMU says a bump happened in the frame the image moves
in?":

1. Every frame is written once to <first bag>_review/frames/<stamp>.jpg as
   the camera sent it (a cache: a second run reuses it) and decoded small
   to measure the image's motion, as camera_tap_calib does: per horizontal
   band of rows, how much it changed since the frame before, as a z-score
   against that band's own history, at the band's own exposure instant (a
   rolling shutter exposes the rows one after another, ~30 us apart at
   1080p30). That gives a camera "motion" trace at ~1 ms resolution on the
   IMU's time axis.
2. Each bump in the reference IMU's |a| is found (tap_analysis.imu_onsets)
   and timed from its FIRST swing (first_motion_us: a knock on a table rings,
   a dip before a larger swing, and the larger swing's rise can come tens of
   ms after the knock), and the camera's onset looked for within
   +-max_lag_ms of it (TapAligner, as camera_tap_calib). A camera onset
   more than 10 ms before the IMU's is not the camera jolted by the tap
   (something in view moved first, the hand on its way): flagged, not used. For both onsets
   the frame and the row exposed at that instant are worked out from the
   frames' stamps and readout_us.
3. A table, one line per bump, printed and written to taps.csv next to the
   frames: the IMU onset (time of day), the frame and row it falls in, the
   camera's onset frame and row, how many frames apart they are, and the
   lag in ms (> 0: the camera saw it later).
4. A window (unless --no-gui): the frame, its difference from the frame
   before (where the image moved, row by row: a rolling shutter shows a
   bump partway down the first frame that catches it), with the IMU
   onset's row drawn across both in cyan and the camera onset's in
   magenta when they fall in that frame; below, on one time axis, every
   accelerometer's |a| (less its baseline) and the camera's motion trace,
   the bumps' onsets as dashed lines, and the frame on screen's readout
   (its first row to its last) shaded.

Below the frame, a filmstrip of the 7 frames around it, each titled with
its time from the nearby bump's IMU onset; the frame the onset fell in is
outlined cyan with the onset's row drawn on it (the camera onset's frame
magenta). The window opens on the first bump. Buttons under the plot (they
need no keyboard focus): previous/next bump, previous/next frame, play
(~7 frames a second, a quarter of real time) and the whole recording,
and a frame slider. Keys,
with the window focused: Right/Left one frame (Shift: 10); Up/Down or N/P
the next/previous bump (zoomed to +-150 ms around it); Space play/pause; F
the whole recording. A click on the time axis or a thumbnail shows that
frame. The toolbar's zoom and pan work as usual.

What to expect: with the camera's delay calibrated (delay_us, readout_us in
camera.yaml) and both clocks on the mesh, the camera's onset lands in the
same frame as the IMU's, a few rows lower (it shows once the image has
moved a few pixels: ~2 ms after a hard tap with a short exposure), or in
the next frame when the bump came at the end of a frame's readout or in the
blanking between two frames. A whole frame or more apart is a mistake:
delay_us, the clocks, or a frame the stamps put a period off. The numbers
behind it are the tap check's (README, "The tap test"): good to a few ms,
the camera onset reading late by its detection delay, more for a soft tap
or a long exposure (record with a short manual exposure: exposure_us 1000
to 2000 in camera.yaml, or the tap check's launch).

Frames FrameTiming marks provisional (their stamp may be a period off) are
shown but left out of the motion trace; frames before the camera's fit
settled (~2.5 min after it starts) are marked in the title, and a bump
among them is flagged in the table.
"""

import argparse
import csv
import datetime as dt
import io
import math
import os
import sys

import numpy as np

from .tap_analysis import (MAD_TO_SIGMA, MAX_RISE_US, BandMotion, TapAligner, _deviation,
                           max_onset_span_us)
from .timing import time_fields_to_us

ACCEL_UNIT = "m/s^2"
SAMPLE_TYPE = "bear_ptp_msgs/msg/SensorSample"
BANDS = 32
REDUCE = 4
TAP_VIEW_US = 150_000
# A camera onset this much before the IMU's is not the tap jolting the
# camera (with delay_us calibrated it lags the IMU by its detection delay,
# and reads early only across the ~3.5 ms blanking): something in view moved
# first, typically the hand on its way to the tap.
EARLY_LIMIT_US = 10_000


def clock_text(us, ms=True):
    t = dt.datetime.fromtimestamp(us / 1e6)
    return t.strftime("%H:%M:%S") + (".%03d" % (t.microsecond // 1000) if ms else "")


def stamp_name(stamp_us):
    return "%d.%06d.jpg" % (stamp_us // 1_000_000, stamp_us % 1_000_000)


class Frame:
    __slots__ = ("stamp_us", "path", "width", "height", "readout_us", "exposure_us",
                 "settled", "provisional", "sequence", "timed", "corrupt")

    def __init__(self, stamp_us, path):
        self.stamp_us = int(stamp_us)
        self.path = path
        self.width = self.height = 0
        self.readout_us = 0.0
        self.exposure_us = 0.0
        self.settled = False
        self.provisional = False
        self.sequence = -1
        self.timed = False          # a FrameTiming was found for it
        self.corrupt = False        # its JPEG does not decode

    def first_row_us(self):
        return self.stamp_us - self.readout_us / 2.0

    def last_row_us(self):
        return self.stamp_us + self.readout_us / 2.0

    def row_at(self, t_us):
        """The row (float, 0 = first read out) exposed at t_us, if any."""
        if self.readout_us <= 0 or self.height < 2:
            return None
        return (t_us - self.first_row_us()) / self.readout_us * (self.height - 1)


# -- reading ----------------------------------------------------------------------------------

def _messages(path, topics):
    """(topic, message) from one bag, the given topics only, in bag order."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=""),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = {name: get_message(kind) for name, kind in types.items() if topics(name, kind)}
    if not wanted:
        return
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(wanted)))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        yield topic, deserialize_message(data, wanted[topic])


def read_bags(paths, out_dir, image_topic="/camera/image_raw/compressed",
              timing_topic="/camera/frame_timing", log=print):
    """Frames (sorted, their JPEGs in out_dir/frames) and accelerometer
    streams {stream id: (t_us int64 array, |a| array)} from the bags."""
    from bear_ptp_timeline.csvlog import stream_id

    frame_dir = os.path.join(out_dir, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    frames = {}
    timings = {}
    accel = {}
    other = set()

    def topics(name, kind):
        return name in (image_topic, timing_topic) or kind == SAMPLE_TYPE

    for path in paths:
        n_before = len(frames)
        for topic, msg in _messages(path, topics):
            if topic == image_topic:
                stamp = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
                name = os.path.join(frame_dir, stamp_name(stamp))
                data = bytes(msg.data)
                if not os.path.exists(name) or os.path.getsize(name) != len(data):
                    # Through a temporary file: an interrupted run leaves no
                    # half-written frame for the next run to trust.
                    with open(name + ".part", "wb") as f:
                        f.write(data)
                    os.replace(name + ".part", name)
                frames[stamp] = Frame(stamp, name)
            elif topic == timing_topic:
                stamp = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
                timings[stamp] = msg
            else:
                sid = stream_id(msg.source, msg.node, msg.report)
                if msg.unit != ACCEL_UNIT or len(msg.values) < 3:
                    other.add(sid)
                    continue
                t = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
                v = msg.values
                accel.setdefault(sid, ([], []))
                accel[sid][0].append(t)
                accel[sid][1].append(math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
        log("%s: %d frames" % (path, len(frames) - n_before))

    out = sorted(frames.values(), key=lambda f: f.stamp_us)
    for f in out:
        ft = timings.get(f.stamp_us)
        if ft is not None:
            f.timed = True
            f.width, f.height = int(ft.width), int(ft.height)
            f.readout_us = float(ft.readout_us)
            f.exposure_us = float(ft.exposure_us)
            f.settled = bool(ft.fit_settled)
            f.provisional = bool(ft.provisional)
            f.sequence = int(ft.sequence)
    streams = {}
    for sid, (t, a) in accel.items():
        t = np.asarray(t, dtype=np.int64)
        a = np.asarray(a, dtype=np.float64)
        order = np.argsort(t, kind="stable")
        streams[sid] = (t[order], a[order])
    return out, streams


# -- analysis ---------------------------------------------------------------------------------

def fill_untimed(frames):
    """Frames without a FrameTiming take their size from the JPEG and the
    readout of the timed frames (their median), so rows can still be timed."""
    readouts = [f.readout_us for f in frames if f.timed and f.readout_us > 0]
    readout = float(np.median(readouts)) if readouts else 0.0
    for f in frames:
        if not f.timed:
            if not f.height:
                from PIL import Image
                try:
                    with Image.open(f.path) as image:
                        f.width, f.height = image.size
                except (OSError, ValueError, SyntaxError):
                    f.corrupt = True
            f.readout_us = readout


def frame_period_us(frames):
    if len(frames) < 2:
        return 0.0
    return float(np.median(np.diff([f.stamp_us for f in frames])))


def camera_motion(frames, reduce=REDUCE, bands=BANDS, log=print):
    """BandMotion over the frames: [(t_us, z), ...] and the largest z per frame
    (NaN where none: the first frames, provisional ones)."""
    from . import jpeg

    motion = BandMotion(bands=bands)
    samples = []
    peak = np.full(len(frames), np.nan)
    corrupt = 0
    for i, f in enumerate(frames):
        if f.provisional:
            continue
        try:
            with open(f.path, "rb") as fh:
                gray = jpeg.decode_gray(fh.read(), reduce=reduce)
        except (OSError, ValueError, SyntaxError):
            # A truncated or corrupt frame: left out as a provisional one is
            # (the next frame is compared with the last one decoded).
            f.corrupt = True
            corrupt += 1
            continue
        out = motion.add(f.stamp_us, gray, f.height or gray.shape[0] * reduce, f.readout_us)
        samples.extend(out)
        if out:
            peak[i] = max(z for _, z in out)
        if log and i and i % 600 == 0:
            log("  motion: %d / %d frames" % (i, len(frames)))
    if corrupt and log:
        log("  %d corrupt frame(s) left out of the motion trace" % corrupt)
    return samples, peak


def locate(frames, starts, t_us):
    """(frame index, row, note) of the instant t_us: the frame whose readout
    spans it, or the next frame's first row when it fell in the blanking
    between two frames ("blanking"); (None, None, why) outside the frames."""
    if t_us is None or not frames:
        return None, None, "-"
    i = int(np.searchsorted(starts, t_us, side="right")) - 1
    if i < 0:
        return None, None, "before the first frame"
    f = frames[i]
    if t_us <= f.last_row_us() or f.readout_us <= 0:
        row = f.row_at(t_us)
        return i, (None if row is None else max(0.0, min(row, f.height - 1))), ""
    if i + 1 < len(frames):
        return i + 1, 0.0, "blanking"
    return None, None, "after the last frame"


def first_motion_us(t_us, a, peak_us, size, max_back_us=MAX_RISE_US, quiet_us=20_000,
                    baseline_us=1_000_000, detect_sigmas=6.0, start_sigmas=3.0,
                    min_fraction=0.1, noise_us=300_000):
    """When a bump's FIRST swing began, either sign; None when it cannot be
    told (no quiet stretch before it within max_back_us of the peak).

    tap_analysis.imu_onsets times the rise of the bump's largest swing, which
    for a tap that rings (a knock on a table: a dip, then a larger swing)
    can be tens of ms after the knock began: almost a frame at 30 fps. Which
    frame a bump happened in wants its first swing, however small.

    On |a|'s deviation from its running median: the noise is the robust sigma
    of the deviation over the noise_us before the look-back window. The first
    swing is the first sample within max_back_us before the peak at least
    max(detect_sigmas * noise, min_fraction * |size|) out, with the quiet_us
    before it below that; its start is where the deviation last stood under
    max(start_sigmas * noise, ...) walking back from there, interpolated
    between that sample and the next. A level set from the noise rather than
    from the peak catches a first swing a quarter of the peak or less, and
    timing from where the swing leaves the noise rather than where it crosses
    a fixed share of the peak takes ~3 ms off a slow rise (both measured on
    real knocks, 2026-11-22)."""
    t_us = np.asarray(t_us)
    keep = (t_us >= peak_us - baseline_us - max_back_us - noise_us) & \
        (t_us <= peak_us + baseline_us // 2)
    t = t_us[keep].astype(np.int64)
    if t.size < 5:
        return None
    dev = np.abs(_deviation(t, np.asarray(a)[keep], baseline_us))
    lead = (t >= peak_us - max_back_us - noise_us) & (t < peak_us - max_back_us)
    noise = MAD_TO_SIGMA * float(np.median(dev[lead])) if np.count_nonzero(lead) >= 10 else 0.0
    level = max(detect_sigmas * noise, min_fraction * abs(size))
    start_level = min(level, max(start_sigmas * noise, 0.5 * min_fraction * abs(size)))
    hits = np.flatnonzero((t >= peak_us - max_back_us) & (t <= peak_us) & (dev >= level))
    if hits.size == 0 or hits[0] == 0:
        return None
    i = int(hits[0])
    if np.any(dev[(t >= t[i] - quiet_us) & (t < t[i])] >= level):
        return None
    j = i
    while j > 0 and dev[j - 1] >= start_level:
        j -= 1
    if j == 0:
        return None
    d0, d1 = dev[j - 1], dev[j]
    t0, t1 = int(t[j - 1]), int(t[j])
    return int(round(t0 + (start_level - d0) / (d1 - d0) * (t1 - t0))) if d1 > d0 else t1


def find_taps(frames, streams, reference, threshold=2.0, z_threshold=6.0, max_lag_ms=100.0,
              reduce=REDUCE, bands=BANDS, log=print):
    """The bumps in `reference`'s |a| with their camera onsets, frames and rows.

    Returns (taps, camera samples, per-frame peak z)."""
    samples, peak = camera_motion(frames, reduce, bands, log)
    period = frame_period_us(frames)
    readouts = [f.readout_us for f in frames if f.readout_us > 0]
    readout = float(np.median(readouts)) if readouts else 0.0
    aligner = TapAligner(max_lag_us=int(max_lag_ms * 1000), threshold=threshold,
                         z_threshold=z_threshold,
                         max_span_us=max_onset_span_us(period, readout, bands))
    t_imu, a_imu = streams[reference]
    cam = sorted(samples)
    cam_t = np.array([s[0] for s in cam]) if cam else np.empty(0)
    results = []
    if t_imu.size:
        # In time order, a second at a time, as the live node gets them.
        step = 1_000_000
        start = int(min(t_imu[0], cam_t[0] if cam_t.size else t_imu[0]))
        end = int(max(t_imu[-1], cam_t[-1] if cam_t.size else t_imu[-1]))
        i_imu = i_cam = 0
        for edge in range(start + step, end + 2 * step, step):
            j_imu = int(np.searchsorted(t_imu, edge, side="left"))
            j_cam = int(np.searchsorted(cam_t, edge, side="left"))
            if j_imu > i_imu:
                aligner.add_imu(t_imu[i_imu:j_imu], a_imu[i_imu:j_imu])
            if j_cam > i_cam:
                aligner.add_camera(cam[i_cam:j_cam])
            i_imu, i_cam = j_imu, j_cam
            results.extend(aligner.update())

    starts = np.array([f.first_row_us() for f in frames])
    taps = []
    for r in results:
        # Time the bump from its first swing (first_motion_us), and the lag with it.
        r = dict(r, largest_swing_onset_us=r["imu_onset_us"])
        first = first_motion_us(t_imu, a_imu, r["event_us"], r["size"])
        if first is not None and first < r["imu_onset_us"]:
            r["imu_onset_us"] = first
            if r["camera_onset_us"] is not None:
                r["lag_us"] = r["camera_onset_us"] - first
        k_imu, row_imu, note_imu = locate(frames, starts, r["imu_onset_us"])
        k_cam, row_cam, note_cam = locate(frames, starts, r["camera_onset_us"])
        reason = r["reason"]
        valid = r["valid"]
        if valid and r["lag_us"] < -EARLY_LIMIT_US:
            valid = False
            reason = ("camera motion began %.0f ms before the bump: something moving in view "
                      "(the hand?), not the camera jolted by the tap" % (-r["lag_us"] / 1000.0))
        elif valid and k_imu is not None and not frames[k_imu].settled:
            reason = "camera's frame fit not settled yet: stamps may be a few ms off"
        taps.append(dict(r, valid=valid, imu_frame=k_imu, imu_row=row_imu, imu_note=note_imu,
                         camera_frame=k_cam, camera_row=row_cam, camera_note=note_cam,
                         frames_apart=(None if k_imu is None or k_cam is None
                                       else k_cam - k_imu),
                         note=reason))
    return taps, samples, peak


# -- the report -------------------------------------------------------------------------------

def _row_text(k, row, note):
    if k is None:
        return note
    text = "%d" % k + ("" if row is None else " row %d" % round(row))
    return text + (" (%s)" % note if note else "")


def report_lines(taps, frames):
    lines = ["%3s  %-12s  %7s  %-24s  %-24s  %6s  %8s  %s" % (
        "#", "IMU onset", "size", "frame at IMU onset", "camera onset frame",
        "apart", "lag ms", "note")]
    for n, t in enumerate(taps, 1):
        lines.append("%3d  %-12s  %7.1f  %-24s  %-24s  %6s  %8s  %s" % (
            n, clock_text(t["imu_onset_us"]), t["size"],
            _row_text(t["imu_frame"], t["imu_row"], t["imu_note"]),
            _row_text(t["camera_frame"], t["camera_row"], t["camera_note"])
            if t["camera_onset_us"] is not None else "-",
            "-" if t["frames_apart"] is None else "%+d" % t["frames_apart"],
            "-" if t["lag_us"] is None else "%+.1f" % (t["lag_us"] / 1000.0),
            t["note"] or ("ok" if t["valid"] else "")))
    valid = [t for t in taps if t["valid"] and t["frames_apart"] is not None]
    if valid:
        apart = [t["frames_apart"] for t in valid]
        lags = [t["lag_us"] / 1000.0 for t in valid]
        lines.append("%d bumps, %d with a camera onset: same frame %d, next frame %d, "
                     "other %d; lag median %+.1f ms (range %+.1f..%+.1f)" % (
                         len(taps), len(valid), apart.count(0), apart.count(1),
                         len(apart) - apart.count(0) - apart.count(1),
                         float(np.median(lags)), min(lags), max(lags)))
    else:
        lines.append("%d bumps, none with a camera onset" % len(taps))
    still = sum(1 for t in taps if t["note"].startswith(("no camera motion",
                                                         "camera motion in the window",
                                                         "camera motion began")))
    if taps and 2 * still >= len(taps):
        lines.append(
            "note: at %d of %d bumps the camera did not jolt with the IMU. The automatic "
            "camera onset needs the camera on the same rigid mount as the IMU, so that a tap "
            "shakes the whole image, with the hand out of view. When the camera films the "
            "tap itself instead, judge the frames by eye: the window's filmstrip shows the "
            "frames around each bump, the IMU onset's frame outlined in cyan."
            % (still, len(taps)))
    return lines


def write_csv(path, taps, frames):
    fields = ["n", "imu_onset_us", "imu_onset_time", "size", "imu_frame", "imu_frame_file",
              "imu_row", "imu_note", "camera_onset_us", "camera_frame", "camera_frame_file",
              "camera_row", "camera_note", "frames_apart", "lag_ms", "valid", "note"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for n, t in enumerate(taps, 1):
            def name(k):
                return "" if k is None else os.path.basename(frames[k].path)

            w.writerow([n, t["imu_onset_us"], clock_text(t["imu_onset_us"]), "%.3f" % t["size"],
                        "" if t["imu_frame"] is None else t["imu_frame"], name(t["imu_frame"]),
                        "" if t["imu_row"] is None else "%.0f" % t["imu_row"], t["imu_note"],
                        "" if t["camera_onset_us"] is None else "%.0f" % t["camera_onset_us"],
                        "" if t["camera_frame"] is None else t["camera_frame"],
                        name(t["camera_frame"]),
                        "" if t["camera_row"] is None else "%.0f" % t["camera_row"],
                        t["camera_note"],
                        "" if t["frames_apart"] is None else t["frames_apart"],
                        "" if t["lag_us"] is None else "%.3f" % (t["lag_us"] / 1000.0),
                        int(bool(t["valid"])), t["note"]])


def baseline_removed(t_us, a, window_us=1_000_000):
    """|a| less a running baseline (the median of each window, interpolated):
    what a bump adds, for drawing. Cheap on long recordings."""
    if t_us.size == 0:
        return a
    edges = np.arange(t_us[0], t_us[-1] + window_us, window_us)
    idx = np.searchsorted(t_us, edges)
    centres, medians = [], []
    for i0, i1 in zip(idx[:-1], idx[1:]):
        if i1 > i0:
            centres.append(0.5 * (t_us[i0] + t_us[i1 - 1]))
            medians.append(float(np.median(a[i0:i1])))
    if not centres:
        return a - np.median(a)
    return a - np.interp(t_us, centres, medians)


# -- the window -------------------------------------------------------------------------------

STRIP = 7                   # frames in the filmstrip
STRIP_CACHE = 600           # thumbnails kept decoded
# Playback asks for a frame every 0.1 s; a full redraw takes ~0.1-0.15 s at
# 1080p on a desktop (more in the whole view of a long recording), so it
# runs at ~7 frames a second, a quarter of real time at 30 fps.
PLAY_INTERVAL_MS = 100
NEAR_TAP_US = 1_000_000     # a bump this close to the frame on screen is "the" bump
INFO_WIDTH = 170            # characters a line of the status text holds
HELP = ("buttons or keys: <-/-> frame (shift: 10)   up/down or n/p: bump   space: play/pause   "
        "f: whole recording   click the plot or a thumbnail: that frame")


class Review:
    def __init__(self, plt, frames, streams, reference, taps, samples, reduce=REDUCE):
        import matplotlib
        from matplotlib.widgets import Button, Slider
        from PIL import Image  # noqa: F401  (fails early without Pillow)

        self.plt = plt
        self.frames = frames
        self.taps = taps
        self.reduce = reduce
        self.t0 = frames[0].stamp_us
        self.starts = np.array([f.first_row_us() for f in frames])
        self.k = 0
        self.tap_i = -1             # the bump last gone to with go_tap
        self.playing = False
        self._syncing = False
        self._thumbs = {}

        self.fig = plt.figure(figsize=(14, 10))
        # matplotlib holds the callbacks of mpl_connect and of the widgets
        # only weakly: without a strong reference from the figure, a caller
        # that drops this object (main did) gets a window whose keys,
        # buttons and slider all go dead at the next garbage collection.
        self.fig.bear_review = self
        self.fig.canvas.manager.set_window_title("Bear_PTP camera review")
        outer = self.fig.add_gridspec(4, 1, height_ratios=[3.0, 1.05, 2.2, 0.32], hspace=0.32,
                                      left=0.05, right=0.95, top=0.94, bottom=0.085)
        top = outer[0].subgridspec(1, 2, wspace=0.04)
        self.ax_img = self.fig.add_subplot(top[0, 0])
        self.ax_diff = self.fig.add_subplot(top[0, 1])
        strip = outer[1].subgridspec(1, STRIP, wspace=0.06)
        self.ax_strip = [self.fig.add_subplot(strip[0, i]) for i in range(STRIP)]
        self.strip_k = [None] * STRIP
        self.strip_img = [None] * STRIP
        self.strip_lines = []
        self.ax_t = self.fig.add_subplot(outer[2])
        self.ax_z = self.ax_t.twinx()
        # The IMU traces over the camera's: the twin axes is drawn first.
        self.ax_t.set_zorder(self.ax_z.get_zorder() + 1)
        self.ax_t.patch.set_visible(False)
        for ax in [self.ax_img, self.ax_diff] + self.ax_strip:
            ax.set_xticks([])
            ax.set_yticks([])
        self.ax_img.set_title("frame", fontsize=9)
        self.ax_diff.set_title("change since the frame before", fontsize=9)

        colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
        for n, (sid, (t, a)) in enumerate(sorted(streams.items())):
            if t.size == 0:
                continue
            width = 1.4 if sid == reference else 0.8
            self.ax_t.plot((t - self.t0) / 1e6, baseline_removed(t, a), lw=width,
                           color=colors[n % len(colors)],
                           label="%s |a|%s" % (sid, " (reference)" if sid == reference else ""))
        if samples:
            cam = np.array(sorted(samples))
            self.ax_z.plot((cam[:, 0] - self.t0) / 1e6, np.clip(cam[:, 1], -5, 60), lw=0.8,
                           color="0.55", alpha=0.8, label="camera motion (z, by row band)")
        self.ax_t.set_xlabel("s from the first frame (%s)" % clock_text(self.t0))
        self.ax_t.set_ylabel("|a| - baseline, m/s^2")
        self.ax_z.set_ylabel("camera motion, z")
        for t in taps:
            self.ax_t.axvline((t["imu_onset_us"] - self.t0) / 1e6, color="c", ls="--", lw=1)
            if t["camera_onset_us"] is not None:
                self.ax_t.axvline((t["camera_onset_us"] - self.t0) / 1e6, color="m", ls="--",
                                  lw=1, alpha=1.0 if t["valid"] else 0.4)
        handles = (self.ax_t.get_legend_handles_labels()[0]
                   + self.ax_z.get_legend_handles_labels()[0])
        labels = (self.ax_t.get_legend_handles_labels()[1]
                  + self.ax_z.get_legend_handles_labels()[1])
        from matplotlib.lines import Line2D
        handles += [Line2D([], [], color="c", ls="--"), Line2D([], [], color="m", ls="--")]
        labels += ["IMU onset", "camera onset"]
        self.ax_t.legend(handles, labels, loc="upper right", fontsize=8)
        self.span = None
        self.img = self.diff = None
        self.row_lines = []

        # Controls: they work without keyboard focus, which a window does not
        # always get (keys go to whatever the window manager gave focus to).
        bar = outer[3].subgridspec(1, 7, width_ratios=[1, 1, 1, 1, 1, 1, 7], wspace=0.12)
        specs = [("|< bump", lambda: self.go_tap(-1)), ("< frame", lambda: self.step(-1)),
                 ("play", self.toggle_play), ("frame >", lambda: self.step(1)),
                 ("bump >|", lambda: self.go_tap(1)), ("whole", self.whole)]
        self.buttons = []
        for i, (label, action) in enumerate(specs):
            button = Button(self.fig.add_subplot(bar[0, i]), label)
            button.label.set_fontsize(9)
            button.on_clicked(lambda event, action=action: action())
            self.buttons.append(button)
        self.play_button = self.buttons[2]
        self.slider = Slider(self.fig.add_subplot(bar[0, 6]), "", 0,
                             max(1, len(frames) - 1), valinit=0, valstep=1, valfmt="%d")
        self.slider.on_changed(self._slid)
        self.control_axes = [b.ax for b in self.buttons] + [self.slider.ax]

        self.timer = self.fig.canvas.new_timer(interval=PLAY_INTERVAL_MS)
        self.timer.add_callback(self._tick)
        self.info = self.fig.text(0.05, 0.008, "", fontsize=9, family="monospace")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.full_view()
        self.show_frame(taps[0]["imu_frame"] if taps and taps[0]["imu_frame"] is not None
                        else 0)

    # -- drawing --

    def _blank_shape(self, f, scale):
        w = f.width or self.frames[0].width or 640
        h = f.height or self.frames[0].height or 480
        return max(1, h // scale), max(1, w // scale)

    def _rgb(self, f, scale=2):
        from PIL import Image
        try:
            with Image.open(f.path) as image:
                image.draft("RGB", (image.size[0] // scale, image.size[1] // scale))
                return np.asarray(image.convert("RGB"))
        except (OSError, ValueError, SyntaxError):
            f.corrupt = True
            return np.zeros(self._blank_shape(f, scale) + (3,), dtype=np.uint8)

    def _gray(self, f):
        from . import jpeg
        try:
            with open(f.path, "rb") as fh:
                return jpeg.decode_gray(fh.read(), reduce=self.reduce)
        except (OSError, ValueError, SyntaxError):
            f.corrupt = True
            return np.zeros(self._blank_shape(f, self.reduce), dtype=np.float32)

    def _thumb(self, k):
        thumb = self._thumbs.get(k)
        if thumb is None:
            thumb = self._rgb(self.frames[k], scale=8)
            if len(self._thumbs) >= STRIP_CACHE:
                self._thumbs.pop(next(iter(self._thumbs)))
            self._thumbs[k] = thumb
        return thumb

    def nearest_tap(self, k):
        """(index, tap) of the bump whose IMU onset is nearest frame k's stamp,
        within NEAR_TAP_US; None when there is none that close."""
        stamp = self.frames[k].stamp_us
        best = None
        for n, t in enumerate(self.taps):
            d = abs(t["imu_onset_us"] - stamp)
            if d <= NEAR_TAP_US and (best is None or d < best[0]):
                best = (d, n, t)
        return None if best is None else best[1:]

    def _row_line(self, ax, rows, f, row, color):
        frac = row / max(1, f.height - 1)
        return ax.axhline(frac * (rows - 1), color=color, lw=1.2)

    def show_frame(self, k):
        k = max(0, min(int(k), len(self.frames) - 1))
        self.k = k
        f = self.frames[k]
        rgb = self._rgb(f)
        if self.img is None or self.img.get_array().shape != rgb.shape:
            if self.img is not None:
                self.img.remove()
            self.img = self.ax_img.imshow(rgb, interpolation="bilinear")
        else:
            self.img.set_data(rgb)
        gray = self._gray(f)
        change = np.zeros_like(gray)
        if k > 0 and not self.frames[k - 1].provisional:
            before = self._gray(self.frames[k - 1])
            if before.shape == gray.shape and not (f.corrupt or self.frames[k - 1].corrupt):
                change = np.abs(gray - before)      # (a new mode, or a corrupt frame: none)
        if self.diff is None or self.diff.get_array().shape != change.shape:
            if self.diff is not None:
                self.diff.remove()
            self.diff = self.ax_diff.imshow(change, cmap="magma", vmin=0, vmax=40,
                                            interpolation="nearest")
        else:
            self.diff.set_data(change)

        for line in self.row_lines:
            line.remove()
        self.row_lines = []
        notes = []
        for t in self.taps:
            for key, color, what in (("imu", "c", "IMU onset"), ("camera", "m", "camera onset")):
                if t[key + "_frame"] == k and t[key + "_row"] is not None:
                    for ax, rows in ((self.ax_img, rgb.shape[0]), (self.ax_diff, change.shape[0])):
                        self.row_lines.append(self._row_line(ax, rows, f, t[key + "_row"], color))
                    notes.append("%s row %d" % (what, round(t[key + "_row"])))

        near = self.nearest_tap(k)
        self._draw_strip(k, near)

        if self.span is not None:
            self.span.remove()
        self.span = self.ax_t.axvspan((f.first_row_us() - self.t0) / 1e6,
                                      (f.last_row_us() - self.t0) / 1e6,
                                      color="gold", alpha=0.35, lw=0)
        self._follow(f)
        flags = []
        if not f.timed:
            flags.append("no FrameTiming")
        elif not f.settled:
            flags.append("fit NOT settled")
        if f.provisional:
            flags.append("provisional")
        if f.corrupt:
            flags.append("CORRUPT frame")
        since = ""
        if near is not None:
            since = "   %+.1f ms from bump %d's IMU onset" % (
                (f.stamp_us - near[1]["imu_onset_us"]) / 1000.0, near[0] + 1)
        self.fig.suptitle("frame %d / %d   %s   (+%.3f s)%s   %s" % (
            k, len(self.frames) - 1, clock_text(f.stamp_us), (f.stamp_us - self.t0) / 1e6,
            since, ", ".join(flags) or "fit settled"), fontsize=11, family="monospace")
        text = "   ".join(notes)
        if near is not None:
            n, t = near
            text = ("bump %d of %d: IMU onset in frame %s, camera onset in frame %s, "
                    "%s frames apart, lag %s ms%s   %s" % (
                        n + 1, len(self.taps),
                        _row_text(t["imu_frame"], t["imu_row"], t["imu_note"]),
                        _row_text(t["camera_frame"], t["camera_row"], t["camera_note"])
                        if t["camera_onset_us"] is not None else "-",
                        "-" if t["frames_apart"] is None else "%+d" % t["frames_apart"],
                        "-" if t["lag_us"] is None else "%+.1f" % (t["lag_us"] / 1000.0),
                        "" if t["valid"] else " (%s)" % t["note"], text))
        import textwrap
        self.info.set_text(textwrap.fill(text, INFO_WIDTH, subsequent_indent="  ")
                           + "\n" + HELP)
        if not self._syncing and int(self.slider.val) != k:
            self._syncing = True
            try:
                self.slider.set_val(k)
            finally:
                self._syncing = False
        self.fig.canvas.draw_idle()

    def _draw_strip(self, k, near):
        """STRIP frames around k: the IMU onset's frame outlined cyan (its row
        drawn), the camera onset's magenta, the frame on screen gold; each
        titled with its time from the nearby bump's IMU onset."""
        for line in self.strip_lines:
            line.remove()
        self.strip_lines = []
        first = max(0, min(k - STRIP // 2, len(self.frames) - STRIP))
        tap = near[1] if near is not None else None
        for i, ax in enumerate(self.ax_strip):
            j = first + i
            if j >= len(self.frames):
                self.strip_k[i] = None
                ax.set_visible(False)
                continue
            ax.set_visible(True)
            self.strip_k[i] = j
            thumb = self._thumb(j)
            if self.strip_img[i] is None or self.strip_img[i].get_array().shape != thumb.shape:
                if self.strip_img[i] is not None:
                    self.strip_img[i].remove()
                self.strip_img[i] = ax.imshow(thumb, interpolation="bilinear")
            else:
                self.strip_img[i].set_data(thumb)
            f = self.frames[j]
            color, width = "0.7", 0.8
            if tap is not None and tap["camera_frame"] == j:
                color, width = "m", 3.0
            if tap is not None and tap["imu_frame"] == j:
                color, width = "c", 3.0
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(width)
            if tap is not None:
                for key, c in (("imu", "c"), ("camera", "m")):
                    if tap[key + "_frame"] == j and tap[key + "_row"] is not None:
                        self.strip_lines.append(
                            self._row_line(ax, thumb.shape[0], f, tap[key + "_row"], c))
                label = "%d   %+.0f ms" % (j, (f.stamp_us - tap["imu_onset_us"]) / 1000.0)
            else:
                label = "%d   +%.2f s" % (j, (f.stamp_us - self.t0) / 1e6)
            ax.set_title(label, fontsize=8, family="monospace",
                         fontweight="bold" if j == k else "normal",
                         color="goldenrod" if j == k else "black")

    def _follow(self, f):
        """Keep the shown frame inside the time axis (playing, stepping)."""
        lo, hi = self.ax_t.get_xlim()
        a = (f.first_row_us() - self.t0) / 1e6
        b = (f.last_row_us() - self.t0) / 1e6
        if a < lo or b > hi:
            width = hi - lo
            self.ax_t.set_xlim(a - 0.25 * width, a + 0.75 * width)

    def full_view(self):
        self.ax_t.set_xlim(-0.2, (self.frames[-1].stamp_us - self.t0) / 1e6 + 0.2)

    def whole(self):
        self.full_view()
        self.fig.canvas.draw_idle()

    def step(self, n):
        self.show_frame(self.k + n)

    def go_tap(self, step):
        """To the next bump after the frame on screen (step > 0) or the last
        one before it, wrapping round; the frame its IMU onset falls in, the
        time axis +-150 ms around it."""
        if not self.taps:
            return
        stamp = self.frames[self.k].stamp_us
        # The bump whose onset falls in the frame on screen is "here", not next.
        here = 0.5 * max(frame_period_us(self.frames), self.frames[self.k].readout_us) + 1000
        onsets = [t["imu_onset_us"] for t in self.taps]
        if step > 0:
            ahead = [i for i, o in enumerate(onsets) if o > stamp + here]
            i = ahead[0] if ahead else 0
        else:
            behind = [i for i, o in enumerate(onsets) if o < stamp - here]
            i = behind[-1] if behind else len(onsets) - 1
        self.tap_i = i
        t = self.taps[i]
        centre = (t["imu_onset_us"] - self.t0) / 1e6
        self.ax_t.set_xlim(centre - TAP_VIEW_US / 1e6, centre + TAP_VIEW_US / 1e6)
        k = t["imu_frame"] if t["imu_frame"] is not None else self.frame_at(t["imu_onset_us"])
        self.show_frame(k)

    def frame_at(self, t_us):
        k, _, _ = locate(self.frames, self.starts, t_us)
        if k is None:
            return 0 if t_us < self.t0 else len(self.frames) - 1
        return k

    # -- playback --

    def toggle_play(self):
        self.playing = not self.playing
        self.play_button.label.set_text("pause" if self.playing else "play")
        if self.playing:
            if self.k >= len(self.frames) - 1:
                self.show_frame(0)
            self.timer.start()
        else:
            self.timer.stop()
        self.fig.canvas.draw_idle()

    def _tick(self):
        if not self.playing:
            return
        if self.k >= len(self.frames) - 1:
            self.toggle_play()
            return
        self.show_frame(self.k + 1)

    # -- input --

    def _slid(self, value):
        if not self._syncing:
            self._syncing = True
            try:
                self.show_frame(int(round(value)))
            finally:
                self._syncing = False

    def on_key(self, event):
        key = event.key or ""
        if key in ("right", "left", "shift+right", "shift+left"):
            n = 10 if key.startswith("shift") else 1
            self.step(n if key.endswith("right") else -n)
        elif key in ("up", "n"):
            self.go_tap(1)
        elif key in ("down", "p"):
            self.go_tap(-1)
        elif key == " ":
            self.toggle_play()
        elif key == "f":
            self.whole()

    def on_click(self, event):
        if event.inaxes is None or event.inaxes in self.control_axes or event.button != 1:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return          # zooming or panning
        if event.inaxes in self.ax_strip:
            j = self.strip_k[self.ax_strip.index(event.inaxes)]
            if j is not None:
                self.show_frame(j)
        elif event.inaxes in (self.ax_t, self.ax_z) and event.xdata is not None:
            self.show_frame(self.frame_at(self.t0 + event.xdata * 1e6))


# Keys the window uses that matplotlib binds by default.
FREED_KEYMAPS = ("keymap.back", "keymap.forward", "keymap.fullscreen", "keymap.pan")
# matplotlib has no default binding for space, n, p, up or down.


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Review a recording: the camera's frames against an IMU, bump by bump")
    parser.add_argument("bags", nargs="+", help="bag directories (ros2 bag record -o ...)")
    parser.add_argument("--imu", default="",
                        help="the reference accelerometer stream, source:node:report "
                             "(default: direct_imu:0:1 if recorded, else the first)")
    parser.add_argument("--out", default="", help="where the frames and taps.csv go "
                        "(default: <first bag>_review)")
    parser.add_argument("--threshold", type=float, default=2.0,
                        help="IMU bump size, m/s^2 (default 2)")
    parser.add_argument("--z-threshold", type=float, default=6.0,
                        help="camera motion onset, robust sigmas (default 6)")
    parser.add_argument("--max-lag-ms", type=float, default=100.0,
                        help="camera onsets looked for within this of the IMU's (default 100)")
    parser.add_argument("--image-topic", default="/camera/image_raw/compressed")
    parser.add_argument("--timing-topic", default="/camera/frame_timing")
    parser.add_argument("--no-gui", action="store_true", help="the table only")
    args = parser.parse_args(argv)

    out = args.out or args.bags[0].rstrip("/") + "_review"
    frames, streams = read_bags(args.bags, out, args.image_topic, args.timing_topic)
    if len(frames) < 3:
        print("no camera frames on %s in %s" % (args.image_topic, ", ".join(args.bags)),
              file=sys.stderr)
        return 1
    if not any(f.timed for f in frames):
        print("note: no %s in the bags: rows are timed with readout 0 (whole frames)"
              % args.timing_topic, file=sys.stderr)
    fill_untimed(frames)
    if not streams:
        print("no accelerometer (m/s^2) SensorSample topic in %s: record the IMU's topic too "
              "(/direct_imu/samples or /bear_ptp/samples)" % ", ".join(args.bags),
              file=sys.stderr)
        return 1
    reference = args.imu or ("direct_imu:0:1" if "direct_imu:0:1" in streams
                             else sorted(streams)[0])
    if reference not in streams:
        print("no stream %s; recorded: %s" % (reference, ", ".join(sorted(streams))),
              file=sys.stderr)
        return 1
    span = (frames[-1].stamp_us - frames[0].stamp_us) / 1e6
    print("%d frames over %.1f s (%.2f fps), %d not settled, %d provisional; "
          "accelerometers: %s; reference %s" % (
              len(frames), span, (len(frames) - 1) / span if span else 0,
              sum(1 for f in frames if not f.settled), sum(1 for f in frames if f.provisional),
              ", ".join("%s (%d)" % (s, streams[s][0].size) for s in sorted(streams)),
              reference))
    taps, samples, _ = find_taps(frames, streams, reference, args.threshold, args.z_threshold,
                                 args.max_lag_ms)
    for line in report_lines(taps, frames):
        print(line)
    csv_path = os.path.join(out, "taps.csv")
    write_csv(csv_path, taps, frames)
    print("frames in %s, the table in %s" % (os.path.join(out, "frames"), csv_path))
    if args.no_gui:
        return 0

    import matplotlib
    import matplotlib.pyplot as plt
    backend = matplotlib.get_backend().lower()
    if backend in ("agg", "pdf", "pgf", "ps", "svg", "cairo", "template") or \
            backend.startswith("module://"):
        print("no display for the window (matplotlib backend %r); the table is above"
              % backend, file=sys.stderr)
        return 0
    for key in FREED_KEYMAPS:
        if key in matplotlib.rcParams:
            matplotlib.rcParams[key] = []
    print(HELP)
    window = Review(plt, frames, streams, reference, taps, samples)  # noqa: F841  (kept alive)
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())

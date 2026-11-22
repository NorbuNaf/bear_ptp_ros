"""Node camera_tap_calib: how late the camera's stamps are against an IMU, from taps on the rig.

Tap the rig that holds the camera and an IMU, a few dozen times, a second or
more apart. Each tap is a spike in the IMU's |a| and a jolt in the image;
the lag between the two onsets is how much later the camera stamps the same
instant than the IMU does (tap_analysis has the method and its limits).

Inputs:
  - image_topic + "/compressed" (sensor_msgs/CompressedImage, best effort:
    hears a reliable camera too). EVERY frame is decoded, at reduce 4 by
    default (a quarter of the rows and columns, which libjpeg does while
    decoding), on a worker thread, so the executor keeps taking IMU samples
    meanwhile: Huffman decoding dominates whatever the reduce, and a
    Raspberry Pi 4 probably needs tens of ms per 1080p frame (not measured
    here; a 320x240 frame takes 0.15 ms on an M4). Frames queue for it in
    arrival order; when it falls DECODE_QUEUE frames behind, the oldest
    waiting frame is dropped and counted (decode_dropped), and the next
    frame is compared with the last one decoded. A tap with the gap a
    missing frame leaves between the start of its window and its camera
    onset goes out invalid ("camera frame missing at the onset": the onset
    may lie in it). What counts as such a gap, the aligner's max_span_us,
    follows the frames' period and readout (tap_analysis.max_onset_span_us).
  - timing_topic (bear_ptp_msgs/FrameTiming, reliable), matched to its image
    by the exact header stamp: the frame's readout span (readout_us), height
    and the delay_us its stamp was made with. A frame waits for its
    FrameTiming, which can come well after it: images and FrameTimings come
    on separate queues (best effort depth 10 against reliable depth 100),
    so a busy executor or a resend holds the FrameTimings back. It goes on
    without one only once a later frame's FrameTiming has come: they come
    in the order published, so its own was lost, and every restart of the
    camera's frame fit before it is known by then. A frame for which
    neither came within TIMING_WAIT_US (of frame stamps), or PENDING_FRAMES
    frames, is left out, since whether the fit held for it is unknown, and
    counted: in timing_late, with a warning and a WARN in /diagnostics
    (FrameTimings that late, or stopped), or in frames_before_fit while no
    FrameTiming has come at all. A tap among such frames goes out invalid
    for want of camera frames. Every FrameTiming also gives the frames'
    exposure and clock (below), and the state of the camera's frame fit
    (fit_ready, fit_settled, index: see "When it measures" below). A frame
    whose FrameTiming is provisional (uvc_camera may yet find its index,
    and so its stamp, a whole number of periods off: a frame delivered
    late, or the frames after a drop the driver did not count) is left out
    before the decoder and counted (provisional_skipped): its bands would
    be sampled at the wrong instants, and a tap seen in it would read a
    period or more off. The next frame is compared with the last one
    decoded, as after a dropped frame, so a tap whose onset may lie in the
    hole goes out invalid ("camera frame missing at the onset", or "camera
    frames missing" when the hole leaves its window without an onset).
  - `inputs` (bear_ptp_msgs/SensorSample topics), of which only the stream
    `reference` ("<source>:<node>:<report>", the stitcher's naming) is used:
    |a| = the norm of its first three values, accelerometer samples (unit
    m/s^2) only.

When it measures: only on frames of a settled frame fit. uvc_camera sets
FrameTiming.fit_settled once its frame-period fit holds the true line,
max(fit_window_s, 2 URB phase cycles) + 10 s after it starts or its fit
restarts: 130 s or more with the default fit_window_s 120, about 230 s for
a 30 fps camera 12 ppm from its URB lock, never for one whose cycle is
longer than the window ("uvc_camera: timing" says which, and names a
fit_window_s that would hold it). Before that its stamps may be up to
2 x 4000/m us off, m the URB phases the frames sample (2.7 ms at 30 fps;
about 1.1-1.3 ms seen in simulation), which a check good to a few ms can
see. led_analysis.FitWatch follows the fit, as in camera_led_calib
(settle_s 0): a frame of an unsettled fit, or of one that restarted
(fit_ready or fit_settled dropped, the index went back, the stamps went
back to before the settling), never reaches the decoder and is counted
(frames_before_fit), so no onset is interpolated from its stamp. A settled
stretch of the fit ends 1 us after the last frame whose FrameTiming said
it held: a frame after that whose FrameTiming was lost may be the one it
restarted at. A frame that went on without its FrameTiming counts when its
stamp lies within a settled stretch; with no FrameTiming at all nothing is
measured. A tap whose window (+-max_lag_ms of the IMU's onset) begins
before the first frame of a settled fit, or reaches past the end of its
stretch, is not measured either: it goes out invalid with reason
FIT_WAIT_REASON ("waiting for the camera's frame fit to settle ..."), is
logged as NOT USED with what the fit still waits for, and is counted
(taps_before_fit), not in `taps` and never in the median. The user taps by
hand, so the node says all this at start, logs when the fit is settling (a
warning when it restarted) and when it has settled, and WARNs in
/diagnostics while it waits.

Taps measured before a restart were measured on a settled fit, but the
frames just before a restart can go out off and not provisional (a falling
frame rate, or a lasting step in the camera's frame timing: README, Known
limits), and a tap measured on them reads off by as much (simulated: +7.5
ms for a true +23.5 ms). So when the fit restarts, every valid tap whose
window ended within withdraw_span_us (WITHDRAW_FRAMES periods and
WITHDRAW_MARGIN_US: 2.0 s at 30 fps) before the end of its stretch is
taken out of the median, which goes out again; a warning says which, and
taps_withdrawn counts them. Its own AlignmentEstimate and csv row went out
valid and stay as they were. A tap in that last stretch measured once the
restart is known goes out invalid with reason WITHDRAWN_REASON, its lag
logged, and counts in taps_withdrawn too. The taps before that stay in the
median.

Where each image row was in time needs the frame's readout span: FrameTiming
.readout_us when the camera node knows it (its readout_us parameter, from
the LED calibration), else this node's readout_us parameter, else 0.9 of
the frame period (a rolling shutter reads most of a period; the ELP's
1080p30 reads 32.6 ms of 33.3), with a warning, once.

Output on alignment_topic (bear_ptp_msgs/AlignmentEstimate), the
stitcher's convention: reference = the IMU's stream id, lag_us > 0 = the
camera is stamped LATE. Every tap as "camera:<frame_id> (tap)", stamped at
the end of its window (IMU onset + max_lag); the median of the last
median_n valid taps as "camera:<frame_id>" after each new tap and every
REPORT_PERIOD_S, invalid until there are median_min valid taps. The
correlation field is 0: a tap is timed by its onsets, nothing is
correlated (trust `valid`). Each tap is logged, and the median with what it
means for delay_us: stamps late by L are fixed by adding L to the camera
node's delay_us, but with a short exposure the tap lag also reads late by
the camera's detection delay (a few ms), so take delay_us from the LED
calibration and use this to check it. csv_path, if set, is (re)written with
one row per tap; a write that fails (a full disk, a removed stick) is
logged and ends the file, not the node.

Two setups make the lag mean something else, and the node says so (a
warning once, WARN in /diagnostics, and the median's log line leaves out
the delay_us advice):
  - A long or unknown exposure (over LONG_EXPOSURE_US, or auto exposure the
    camera does not report): a row integrates its whole exposure and is
    stamped at its middle, so a hard tap's onset reads EARLY by up to half
    the exposure and a gentle one's later (tap_analysis). The launch file
    sets a manual 2 ms.
  - The IMU's stamps on another clock than the camera's, for certain:
    SensorSample.clock CLOCK_MESH_FIT (a direct IMU stamped through a mesh
    child of its own, direct_imu's mesh_clock_port, which leaves the system
    clock alone and cannot share the child's port with
    bear-mesh-time.service), FrameTiming.clock a host's realtime clock
    (CLOCK_HOST). The lag then includes how far that host's clock is from
    the mesh, which no delay_us can fix: the camera's host must keep its
    system clock on the mesh (bear-mesh-time.service, mesh_clock_port
    empty) instead.

An IMU that is a mesh child (CLOCK_MESH_SYNCED, CLOCK_MESH_CONVERGED) is on
the mesh's clock too, and the camera on its host's: the two agree to tens
of us when bear-mesh-time.service keeps that host on the mesh (the setup
the README recommends), and were 1.37 ms apart with chrony alone over
Wi-Fi (2026-11-02). This node cannot tell which, so it says so once at
info level, shows it in the "clocks" value of /diagnostics (OK), and adds
it to the median's log line, keeping the delay_us advice.

/diagnostics at 1 Hz: "camera_tap_calib: taps" (frames, decode errors and
drops, provisional frames left out, frames left out for want of their
FrameTiming, the camera's frame fit, the frames and taps left out before
it settled and the taps withdrawn before a restart, the readout and the
exposure, both streams' clocks, IMU samples, taps, the median, csv rows).
"""

import os

# Before anything imports numpy (rclpy's message modules do), as the
# stitcher does: numpy's OpenBLAS otherwise starts a spinning worker per
# core for the small array operations made here every frame.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import collections  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import math  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402

from bear_ptp_msgs.msg import AlignmentEstimate, FrameTiming, SensorSample  # noqa: E402

from . import jpeg  # noqa: E402
from .common import (DIAGNOSTICS_PERIOD_S, OK, WARN, declare_bool, declare_number,  # noqa: E402
                     declare_string, qos, refuse_sim_time, run, set_stamp, status,
                     string_list, system_clock)
from .led_analysis import FIT_RESTARTED, FIT_SETTLED, FitWatch  # noqa: E402
from .tap_analysis import BandMotion, TapAligner, max_onset_span_us  # noqa: E402
from .timing import time_fields_to_us  # noqa: E402

TAP_SUFFIX = " (tap)"             # as the stitcher's " (bump)"
ACCEL_UNIT = "m/s^2"
# How often the taps are looked for (s), and the longest the median goes
# without being published (s).
UPDATE_PERIOD_S = 0.5
REPORT_PERIOD_S = 2.0
# Frames waiting for the decoder before the oldest is dropped.
DECODE_QUEUE = 60
# How long (in frame stamps) an image waits for its FrameTiming, or a later
# frame's that shows its own was lost, before it is left out (timing_late).
# The FrameTimings can lag their images by many frames (their queue holds
# 100, the images' 10, so an executor that falls behind takes old
# FrameTimings with new images), and a frame sent on before its FrameTiming
# came could be one of a fit that had restarted meanwhile.
TIMING_WAIT_US = 2_000_000
# At most this many images wait for their FrameTiming (beyond it the oldest
# is left out, as above): TIMING_WAIT_US of 120 fps frames. A 1080p MJPEG
# frame is some 300 kB, so the 2 s of a 30 fps camera hold about 18 MB.
PENDING_FRAMES = 240
# For this long (s) after a frame was left out for want of its FrameTiming
# /diagnostics WARNs; the warning in the log comes again only after a
# frame so left out this long after the last one.
TIMING_LATE_WARN_S = 10.0
# FrameTimings kept for matching (a few seconds of frames).
TIMINGS_KEPT = 300
# Frame intervals the period estimate (for the readout fallback) is taken over.
PERIOD_FRAMES = 31
# The readout fallback: this fraction of the frame period.
READOUT_OF_PERIOD = 0.9
# An input silent this long is reported (s).
STALE_S = 2.0
# How long close() waits for the decoder (s): one frame's decode.
JOIN_TIMEOUT_S = 2.0
REDUCES = (1, 2, 4, 8)
# Longest exposure (us) the tap lag is taken at face value with: half of it
# is how early a hard tap's onset can read (tap_analysis), and the plain
# detection delay of a few ms hides a millisecond or two of that at most.
LONG_EXPOSURE_US = 5_000.0
# Frames whose exposure the median exposure is taken over (3 s at 30 fps).
EXPOSURE_FRAMES = 90
# The reason a tap goes out with when it is not measured because the
# camera's frame fit had not settled for every frame its window needs.
FIT_WAIT_REASON = "waiting for the camera's frame fit to settle (FrameTiming.fit_settled)"
# Roughly how long the fit takes to settle, for the log and the
# diagnostics: max(fit_window_s, 2 URB phase cycles) + 10 s (uvc_camera
# knows the cycle; "uvc_camera: timing" says how long it still needs).
SETTLE_HINT = ("130 s or more after uvc_camera starts or its fit restarts, with its default "
               "fit_window_s 120")
# Settled stretches of the camera's fit kept for judging taps and frames
# that went on without their FrameTiming: each restart adds one, and a tap
# is judged within seconds of its frames.
SETTLED_STRETCHES = 16
# Frames before a restart of the camera's frame fit that may have gone out
# off and not provisional (README, Known limits): up to 41 while a 30 fps
# camera's rate falls to 25-29.5 fps, and late_reset_frames (15) for a
# lasting step in its frame timing, with drop_confirm_frames (8) to spare. A
# valid tap whose window ended within these periods and WITHDRAW_MARGIN_US
# (us) before the end of its settled stretch is taken out of the median:
# the margin covers the lag between the IMU's clock and the camera's stamps
# and half a frame's readout.
WITHDRAW_FRAMES = 45
WITHDRAW_MARGIN_US = 500_000
# The reason a tap goes out with when it was measured on the frames just
# before a restart of the camera's frame fit, once that restart is known.
WITHDRAWN_REASON = ("the camera's frame fit restarted soon after the tap, and the frames just "
                    "before a restart can be off without being provisional")

# SensorSample.CLOCK_* by the clock a stamp is on: the mesh's (a mesh child,
# or a direct device mapped through a mesh child of its own), or the
# realtime clock of the host that owns the device (the camera's, always).
MESH_CLOCKS = (SensorSample.CLOCK_MESH_SYNCED, SensorSample.CLOCK_MESH_CONVERGED,
               SensorSample.CLOCK_MESH_FIT)
HOST_CLOCKS = (SensorSample.CLOCK_HOST_FIT, SensorSample.CLOCK_HOST)

CSV_FIELDS = ("event_utc", "event_us", "size_mps2", "imu_onset_us", "camera_onset_us", "lag_us",
              "valid", "reason", "camera_z", "span_us", "imu_samples", "camera_samples",
              "delay_us", "readout_us", "readout_source", "exposure_us", "exposure_known")


def stream_id(source, node, report):
    """The stitcher's stream id: "<source>:<node>:<report>"."""
    return "%s:%d:%d" % (source, int(node), int(report))


def clock_kind(clock):
    """"mesh" or "host" for a SensorSample.CLOCK_* value (the clock its
    stamps are on), None for CLOCK_UNKNOWN, anything else, or None."""
    if clock in MESH_CLOCKS:
        return "mesh"
    if clock in HOST_CLOCKS:
        return "host"
    return None


def clocks_differ(imu_clock, camera_clock):
    """Whether the IMU's stamps (SensorSample.clock) and the camera's
    (FrameTiming.clock) are on different kinds of clock: one on the mesh's,
    the other on a host's realtime clock, which agree only as well as that
    host follows the mesh. Unknown (None, CLOCK_UNKNOWN) is not different.
    Two host clocks are taken as one: on one host they are, and on two the
    README's caveat about the hosts' offset applies."""
    imu, camera = clock_kind(imu_clock), clock_kind(camera_clock)
    return imu is not None and camera is not None and imu != camera


def clocks_certainly_differ(imu_clock, camera_clock):
    """Whether the IMU's stamps are on another clock than the camera's for
    certain: the IMU on CLOCK_MESH_FIT (direct_imu's mesh_clock_port, a mesh
    child of the IMU node's own, which leaves the system clock alone and
    cannot share the child's port with bear-mesh-time.service), the camera
    on a host's realtime clock (FrameTiming.clock is CLOCK_HOST). A mesh
    child IMU (CLOCK_MESH_SYNCED, _CONVERGED) against the camera is not: the
    camera host's clock is on the mesh too when bear-mesh-time.service runs
    there, which nothing in the messages tells."""
    return imu_clock == SensorSample.CLOCK_MESH_FIT and clock_kind(camera_clock) == "host"


def utc_text(us):
    """Unix microseconds as ISO-8601 UTC with all six decimals."""
    us = int(us)
    seconds = datetime.datetime.fromtimestamp(us // 1_000_000, tz=datetime.timezone.utc)
    return seconds.strftime("%Y-%m-%dT%H:%M:%S") + ".%06dZ" % (us % 1_000_000)


def ms(us):
    """Microseconds as milliseconds for a log line; None -> '-'."""
    return "-" if us is None else "%+.1f ms" % (us / 1e3)


def withdraw_span_us(period_us):
    """How long (us) before the end of a settled stretch of the camera's
    frame fit a valid tap's window may end and still be taken out of the
    median when the fit restarts: WITHDRAW_FRAMES periods of period_us (the
    settled fit's, us; 0 or less: unknown, the margin alone) and
    WITHDRAW_MARGIN_US. 2.0 s at 30 fps."""
    period = float(period_us) if period_us and period_us > 0 else 0.0
    return WITHDRAW_FRAMES * period + WITHDRAW_MARGIN_US


class Timing:
    """What a frame's FrameTiming says about it that matters here.

    settled: the frame is one of the camera's settled frame fit: fit_ready
    and fit_settled. TapCalib.on_timing sets it again from its FitWatch,
    which gives the same verdict for the message it was just fed (with no
    settle_s, a restart for an index or stamps going back is followed at
    once by a new settling when the message says the fit holds). epoch:
    which settled stretch of the fit the frame belongs to (TapCalib counts
    the settlings; 0 until on_timing sets it), so the decoder knows where
    one stretch ends and the next begins."""

    __slots__ = ("readout_us", "height", "period_us", "delay_us", "exposure_us",
                 "exposure_known", "clock", "provisional", "settled", "epoch")

    def __init__(self, msg):
        self.readout_us = float(msg.readout_us)
        self.height = int(msg.height)
        self.period_us = float(msg.period_us)
        self.delay_us = float(msg.delay_us)
        self.exposure_us = float(msg.exposure_us)
        self.exposure_known = bool(msg.exposure_known)
        self.clock = int(msg.clock)
        self.provisional = bool(msg.provisional)
        self.settled = bool(msg.fit_ready) and bool(msg.fit_settled)
        self.epoch = 0


class SettledTapAligner(TapAligner):
    """A TapAligner that measures only taps whose frames are all of a settled
    frame fit of the camera (the module docstring has why).

    The caller says where the settled stretches of the fit begin and end,
    by the frames' header stamps: fit_settled(since_us, epoch) at the first
    frame of a settled fit (led_analysis.FitWatch's FIT_SETTLED), and
    fit_restarted(until_us, withdraw_us) when it restarted or stopped
    holding (FIT_RESTARTED), which ends the open stretch at until_us: 1 us
    after the last frame known to be of the settled fit (or the restart's
    own stamp, when the realtime clock stepped back). A tap whose window
    (onset +- max_lag_us) does not lie within one stretch, from its first
    frame's stamp up to (not including) until_us, is not measured: it goes
    out invalid with reason FIT_WAIT_REASON and before_fit True, and counts
    in before_fit, not in taps, valid_taps or the run of taps without camera
    motion. This hooks TapAligner's _measure and _count, which update()
    calls once per tap.

    The frames just before a restart can be off without being provisional
    (module docstring), so fit_restarted also takes out of the median every
    valid tap of the stretch whose window ended within withdraw_us before
    until_us, and returns them; a valid tap measured there later goes out
    invalid with reason WITHDRAWN_REASON and withdrawn True (its lag kept).
    Both count in withdrawn.

    The camera's samples come only from a settled fit's frames (the caller
    leaves the others out), so the measured taps' onsets never see an
    unsettled stamp. tick(t_us) tells it that frames up to t_us came but were
    left out, so a tap among them goes out at once, as not measured, rather
    than after camera_timeout_us; restart_camera() forgets the camera's
    samples when a new stretch begins, so none from an earlier stretch sits
    before (or, after the realtime clock stepped back, among) the new one's.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # [since, until, epoch, withdraw_from]: until and withdraw_from None
        # while the stretch is open.
        self.stretches = collections.deque(maxlen=SETTLED_STRETCHES)
        self.before_fit = 0            # taps not measured: FIT_WAIT_REASON
        self.withdrawn = 0             # valid taps kept out: measured just before a restart

    def fit_settled(self, since_us, epoch):
        """A settled stretch begins at the frame stamped since_us."""
        self.stretches.append([float(since_us), None, epoch, None])

    def fit_restarted(self, until_us, withdraw_us):
        """The open stretch, if any, ends at until_us. Returns the valid taps
        taken out of the median, [(imu_onset_us, lag_us), ...], oldest first:
        those of the stretch whose window ended within withdraw_us of it."""
        if not self.stretches or self.stretches[-1][1] is not None:
            return []
        stretch = self.stretches[-1]
        stretch[1] = float(until_us)
        stretch[3] = stretch[1] - float(withdraw_us)
        out = [tap for tap in self.recent if self._withdrawn_in(stretch, tap[0])]
        if out:
            kept = [tap for tap in self.recent if not self._withdrawn_in(stretch, tap[0])]
            self.recent.clear()
            self.recent.extend(kept)
            self.withdrawn += len(out)
        return out

    def _withdrawn_in(self, stretch, onset_us):
        """Whether a tap whose IMU onset is onset_us lies in the stretch and
        its window ends in the stretch's last withdraw_us."""
        since, until, _, withdraw_from = stretch
        end_us = onset_us + self.max_lag_us
        return (withdraw_from is not None and since <= onset_us - self.max_lag_us
                and withdraw_from <= end_us < until)

    def epoch_at(self, t_us):
        """The epoch of the newest settled stretch that holds t_us, else None."""
        for since, until, epoch, _ in reversed(self.stretches):
            if since <= t_us and (until is None or t_us < until):
                return epoch
        return None

    def stretch_over(self, start_us, end_us):
        """The newest settled stretch [start_us, end_us] lies within, else None."""
        for stretch in reversed(self.stretches):
            since, until = stretch[0], stretch[1]
            if since <= start_us and (until is None or end_us < until):
                return stretch
        return None

    def settled_over(self, start_us, end_us):
        """Whether [start_us, end_us] lies within one settled stretch."""
        return self.stretch_over(start_us, end_us) is not None

    def tick(self, t_us):
        """Frames came up to t_us, none of them usable."""
        t = float(t_us)
        if self.newest_camera_us is None or t > self.newest_camera_us:
            self.newest_camera_us = t
        self._trim()

    def restart_camera(self):
        """Forget the camera's samples (a new settled stretch begins)."""
        self.camera.clear()
        self.newest_camera_us = None

    def _measure(self, peak_us, onset_us, size, imu_t, ct, cz, covered):
        result = super()._measure(peak_us, onset_us, size, imu_t, ct, cz, covered)
        stretch = self.stretch_over(onset_us - self.max_lag_us, onset_us + self.max_lag_us)
        if stretch is None:
            result.update(camera_onset_us=None, lag_us=None, camera_z=None, span_us=0.0,
                          valid=False, reason=FIT_WAIT_REASON, before_fit=True)
        elif result["valid"] and self._withdrawn_in(stretch, onset_us):
            # Measured on the frames just before a restart, already known:
            # its lag is logged, but it does not go into the median.
            result.update(valid=False, reason=WITHDRAWN_REASON, withdrawn=True)
        return result

    def _count(self, result):
        if result.get("before_fit"):
            # update() may have put its own reason on it since (IMU data
            # beginning too close before the tap): the fit's comes first,
            # since this tap would not be measured anyway.
            result.update(valid=False, reason=FIT_WAIT_REASON)
            self.before_fit += 1
            return
        if result.get("withdrawn") and result["reason"] == WITHDRAWN_REASON:
            self.withdrawn += 1
        super()._count(result)


class TapCalib(Node):
    """decode(data, reduce) -> gray image is injectable (tests); default
    jpeg.decode_gray."""

    def __init__(self, decode=None, **kwargs):
        super().__init__("camera_tap_calib", **kwargs)
        refuse_sim_time(self, "camera_tap_calib")
        self.image_topic = declare_string(self, "image_topic", "/camera/image_raw",
                                          "frames are read from this + \"/compressed\"")
        self.timing_topic = declare_string(self, "timing_topic", "/camera/frame_timing")
        self.inputs = string_list(self, "inputs", ["/direct_imu/samples"],
                                  "SensorSample topics; the stream `reference` is the IMU")
        self.reference = declare_string(self, "reference", "direct_imu:0:1",
                                        "the IMU's stream id, <source>:<node>:<report>").strip()
        self.alignment_topic = declare_string(self, "alignment_topic", "/camera/alignment")
        threshold = declare_number(self, "threshold", 2.0, float,
                                   "a tap is |a| this far (m/s^2) from its running median")
        z_threshold = declare_number(self, "z_threshold", 6.0, float,
                                     "the camera moved when a band's change is this many robust "
                                     "sigmas above its own recent level")
        bands = declare_number(self, "bands", 32, int, "horizontal bands per frame")
        self.reduce = declare_number(self, "reduce", 4, int,
                                     "decode at 1/reduce of the rows and columns (1, 2, 4, 8)")
        max_lag_ms = declare_number(self, "max_lag_ms", 100.0, float,
                                    "the camera's onset is looked for this far either side of "
                                    "the IMU's (ms)")
        median_n = declare_number(self, "median_n", 10, int, "taps in the published median")
        median_min = declare_number(self, "median_min", 5, int,
                                    "valid taps before the median is valid")
        self.readout_param_us = declare_number(
            self, "readout_us", 0.0, float,
            "first to last row's readout (us) when FrameTiming has none; 0 = 0.9 x period")
        self.csv_path = declare_string(self, "csv_path", "", "one row per tap; \"\" = none")
        inputs_reliable = declare_bool(
            self, "inputs_reliable", True,
            "subscribe to `inputs` reliably (as the bridges publish); false hears "
            "best-effort publishers too")
        for name, value, ok, need in (
                ("threshold", threshold, math.isfinite(threshold) and threshold > 0, "> 0"),
                ("z_threshold", z_threshold, math.isfinite(z_threshold) and z_threshold > 0,
                 "> 0"),
                ("bands", bands, bands >= 1, ">= 1"),
                ("reduce", self.reduce, self.reduce in REDUCES, "one of 1, 2, 4, 8"),
                ("max_lag_ms", max_lag_ms, math.isfinite(max_lag_ms) and max_lag_ms > 0, "> 0"),
                ("median_n", median_n, median_n >= 1, ">= 1"),
                ("median_min", median_min, 1 <= median_min <= median_n, "1..median_n"),
                ("readout_us", self.readout_param_us,
                 math.isfinite(self.readout_param_us) and self.readout_param_us >= 0, ">= 0")):
            if not ok:
                raise ValueError("parameter %s: %r must be %s" % (name, value, need))
        if self.reference.count(":") != 2:
            raise ValueError("parameter reference: %r is not a stream id "
                             "<source>:<node>:<report>" % self.reference)
        if decode is None:
            try:
                import PIL  # noqa: F401  (jpeg imports it lazily; say so now, not per frame)
            except ImportError:
                raise ValueError("camera_tap_calib decodes the camera's JPEG frames and needs "
                                 "Pillow (python3-pil)") from None
            decode = jpeg.decode_gray
        self.decode = decode
        self.max_lag_us = int(round(max_lag_ms * 1000.0))

        self.lock = threading.Lock()          # everything below shared with the decoder
        self.motion = BandMotion(bands=bands)
        self.aligner = SettledTapAligner(max_lag_us=self.max_lag_us, threshold=threshold,
                                         z_threshold=z_threshold, median_n=median_n,
                                         median_min=median_min)
        # The camera's frame fit, from every FrameTiming in the order
        # published; _epoch counts its settlings (Timing.epoch), and
        # _decoder_epoch is the one the decoder's frames are of.
        self.fit = FitWatch()
        self._epoch = 0
        self._decoder_epoch = 0
        self._fit_heard = False
        # The stamp of the last FrameTiming heard (they come in the order
        # published), and of the last one of a settled fit, with its period.
        self.last_timing_us = None
        self._settled_us = None
        self._settled_period_us = 0.0
        self._republish = False                # the median changed outside update()
        self.pending = collections.deque()     # (stamp_us, frame_id, data) awaiting timing
        self.timings = collections.OrderedDict()   # stamp_us -> Timing
        # (stamp_us, frame_id, data, Timing | None, epoch); data None: frames
        # of an unsettled fit went by up to stamp_us (SettledTapAligner.tick).
        self.queue = collections.deque()
        self.wake = threading.Condition(self.lock)
        self.newest_image_us = None
        self.released_us = collections.deque(maxlen=PERIOD_FRAMES + 1)  # stamps sent to decode
        self.frame_id = None
        # Counters.
        self.images = 0
        self.unstamped_images = 0
        self.timed = 0                # frames decoded with their FrameTiming
        self.untimed = 0              # frames that went on without one
        self.decoded = 0
        self.corrupt = 0
        self.decode_dropped = 0
        self.provisional_skipped = 0  # frames left out: FrameTiming.provisional
        self.frames_before_fit = 0    # ... the camera's frame fit had not settled for them
        self.timing_late = 0          # ... neither their FrameTiming nor a later one came
        self._late_mono = None        # when the last of those was left out (time.monotonic)
        self.decode_ms = collections.deque(maxlen=100)
        self.last_decode_error = None
        self.imu_samples = 0
        self.imu_unstamped = 0
        self.imu_not_accel = 0
        self.other_samples = collections.Counter()   # stream id -> samples ignored
        self.imu_clock = None         # the reference's last SensorSample.clock
        self.camera_clock = None      # the last FrameTiming.clock
        self.exposures = collections.deque(maxlen=EXPOSURE_FRAMES)   # FrameTiming.exposure_us
        self.exposure_known = None    # the last FrameTiming's exposure_known
        self.readout_us = None        # the last frame's readout, and where it came from
        self.readout_source = None
        self.delay_us = None          # the last FrameTiming's delay_us
        self.csv_rows = 0
        self.csv_error = None         # why the csv was given up, if it was
        self.taps = 0
        self.valid_taps = 0
        self.last_tap = None
        self.median = self.aligner.median()
        self.last_image_mono = None
        self.last_imu_mono = None
        self._warned = set()
        self._last_report_mono = time.monotonic()
        self._headline_valid = None
        self._closed = False
        self._system_clock = system_clock()

        self.csv_file = self.csv_writer = None
        if self.csv_path:
            path = os.path.expanduser(self.csv_path)
            try:
                self.csv_file = open(path, "w", newline="", encoding="utf-8")
                self.csv_writer = csv.writer(self.csv_file)
                self.csv_writer.writerow(CSV_FIELDS)
                self.csv_file.flush()
            except OSError as error:
                self._close_csv()
                self.destroy_node()
                raise ValueError("parameter csv_path: cannot write %s: %s" % (path, error)) \
                    from None

        self.qos_images = qos(10, False)       # best effort hears either kind of camera
        self.qos_timing = qos(100, True)
        self.qos_inputs = qos(1000, inputs_reliable)
        self.qos_out = qos(100, True)
        self.alignment_pub = self.create_publisher(AlignmentEstimate, self.alignment_topic,
                                                   self.qos_out)
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.image_sub = self.create_subscription(
            CompressedImage, self.image_topic + "/compressed", self.on_image, self.qos_images)
        self.timing_sub = self.create_subscription(
            FrameTiming, self.timing_topic, self.on_timing, self.qos_timing)
        self.input_subs = [self.create_subscription(SensorSample, topic, self.on_sample,
                                                    self.qos_inputs)
                           for topic in dict.fromkeys(self.inputs)]
        self.update_timer = self.create_timer(UPDATE_PERIOD_S, self.update)
        self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S, self.publish_diagnostics)

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run_decoder, daemon=True,
                                        name="camera_tap_calib_decode")
        self._thread.start()
        self.get_logger().info(
            "tap calibration: frames %s/compressed (+ %s), IMU %s on %s; reduce %d, %d bands, "
            "|a| threshold %.2f m/s^2, z threshold %.1f, lag range +-%.0f ms, median of %d "
            "(valid from %d) -> %s%s" % (
                self.image_topic, self.timing_topic, self.reference,
                ", ".join(self.inputs) or "(no inputs)", self.reduce, bands, threshold,
                z_threshold, max_lag_ms, median_n, median_min, self.alignment_topic,
                ", csv " + self.csv_path if self.csv_path else ""))
        self.get_logger().info(
            "taps count only once the camera's frame fit has settled (FrameTiming.fit_settled), "
            "%s: until then its stamps may be up to 2.7 ms off (30 fps). A tap before then is "
            "logged as NOT USED and counted (taps_before_fit in /diagnostics); \"uvc_camera: "
            "timing\" says how long the fit still needs" % SETTLE_HINT)
        if not self.inputs:
            self.get_logger().warn("no inputs: there is no IMU to compare the camera with")

    # -- inputs -------------------------------------------------------------------------

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def on_image(self, msg):
        stamp_us = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        mono = time.monotonic()
        with self.lock:
            self.last_image_mono = mono
            if stamp_us <= 0:
                self.unstamped_images += 1
                return
            self.images += 1
            self.frame_id = msg.header.frame_id or "camera"
            self.pending.append((stamp_us, self.frame_id, bytes(msg.data)))
            if self.newest_image_us is None or stamp_us > self.newest_image_us:
                self.newest_image_us = stamp_us
            late = self._release()
        if late is not None:
            self.get_logger().warn(late)

    def on_timing(self, msg):
        stamp_us = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        timing = Timing(msg)
        with self.lock:
            # Every FrameTiming, whether its image comes or not, in the order
            # published: a restart of the fit must not be missed for want of
            # an image.
            key_us = stamp_us + timing.delay_us
            events = self.fit.update(msg.fit_ready, msg.fit_settled, msg.index, msg.period_us,
                                     key_us)
            withdrawn, span_us = [], 0.0
            for event in events:
                if event == FIT_RESTARTED and self._settled_us is not None:
                    # The stretch ends just after its last frame known to be
                    # of the settled fit, not at this one: a frame between
                    # the two went without its FrameTiming (lost), and may be
                    # the one the fit restarted at. A realtime clock stepped
                    # back puts this one before that frame (before the
                    # stretch began, when the step is the restart), and the
                    # stretch ends here: the frames and taps after the step
                    # would otherwise lie among its own. It is then empty
                    # and nothing is withdrawn (its frames were not off).
                    span_us = withdraw_span_us(self._settled_period_us)
                    until_us = min(self._settled_us + 1, stamp_us)
                    withdrawn += self.aligner.fit_restarted(until_us, span_us)
                elif event == FIT_SETTLED:
                    self._epoch += 1
                    self.aligner.fit_settled(stamp_us, self._epoch)
            timing.settled = self.fit.accepts_frame(key_us)
            timing.epoch = self._epoch
            if timing.settled:
                self._settled_us, self._settled_period_us = stamp_us, timing.period_us
            self.last_timing_us = stamp_us
            lines = self._fit_lines(events, first=not self._fit_heard)
            if withdrawn:
                lines.append((True, self._withdrawn_text(withdrawn, span_us)))
                self._republish = True
            self._fit_heard = True
            self.camera_clock = timing.clock
            self.exposures.append(timing.exposure_us)
            self.exposure_known = timing.exposure_known
            self.timings[stamp_us] = timing
            while len(self.timings) > TIMINGS_KEPT:
                self.timings.popitem(last=False)
            late = self._release()
        if late is not None:
            lines.append((True, late))
        for warn, text in lines:
            if warn:
                self.get_logger().warn(text)
            else:
                self.get_logger().info(text)

    def _fit_lines(self, events, first):
        """[(warn, text), ...] to log for what the camera's frame fit did at a
        FrameTiming: it restarted (a warning), it has settled, or, at the
        first FrameTiming heard, it is still settling. (Call under self.lock,
        right after self.fit.update.)"""
        lines = []
        for event in events:
            if event == FIT_RESTARTED:
                lines.append((True, (
                    "the camera's frame fit restarted or stopped holding (%s): taps are NOT USED "
                    "again until it has settled, %s" % (self.fit.reason, SETTLE_HINT))))
            elif event == FIT_SETTLED:
                lines.append((False, (
                    "the camera's frame fit has settled, %.0f s after it (re)started: taps count "
                    "from here" % (self.fit.span_us / 1e6))))
        if first and not self.fit.settled:
            lines.append((False, "%s: taps are NOT USED until it has settled, %s" % (
                self.fit.waiting(), SETTLE_HINT)))
        return lines

    @staticmethod
    def _withdrawn_text(withdrawn, span_us):
        """The warning for valid taps taken out of the median at a restart of
        the camera's frame fit: SettledTapAligner.fit_restarted's list, and
        the span (us) before the restart it took them from."""
        return (
            "took %d tap%s out of the median (%s): %s within %.1f s before the camera's frame "
            "fit restarted, and the frames just before a restart can go out off without being "
            "provisional (a falling frame rate, or a lasting step in the camera's frame timing: "
            "README, Known limits); taps_withdrawn in /diagnostics counts them" % (
                len(withdrawn), "" if len(withdrawn) == 1 else "s",
                "; ".join("lag %s, IMU onset %s" % (ms(lag), utc_text(onset))
                          for onset, lag in withdrawn),
                "its window ended" if len(withdrawn) == 1 else "their windows ended",
                span_us / 1e6))

    def _late_text(self):
        """The warning when a frame is left out for want of its FrameTiming
        (timing_late). (Call under self.lock.)"""
        return (
            "a frame went without its FrameTiming: neither it nor a later frame's came within "
            "%.1f s of frames (or %d frames), so whether the camera's frame fit held for it is "
            "unknown, and it was left out (timing_late in /diagnostics; a tap among such frames "
            "goes out invalid for want of camera frames). FrameTimings on %s come that late or "
            "have stopped: is uvc_camera publishing them, and this node keeping up?" % (
                TIMING_WAIT_US / 1e6, PENDING_FRAMES, self.timing_topic))

    def _release(self):
        """Pass waiting frames to the decoder in arrival order: each once its
        FrameTiming is here, or without it once a later frame's has come
        (FrameTimings come in the order published, so its own was lost, and
        every restart of the fit before it is known). A frame for which
        neither came within TIMING_WAIT_US of newer frames, or PENDING_FRAMES
        frames, is left out and counted (timing_late; frames_before_fit
        while no FrameTiming has come). A frame not of a settled frame fit
        (its FrameTiming's verdict; without one, whether its stamp lies
        within a settled stretch) is left out and counted, and only tells the
        aligner how far the frames have got. A frame whose FrameTiming is
        provisional is left out and counted: its stamp may be a whole number
        of periods off, and the hole it leaves is one the onset check rejects
        (module docstring). Returns the warning to log, once the lock is
        released, when frames were left out for want of their FrameTiming
        and none had been for TIMING_LATE_WARN_S; else None. (Call under
        self.lock.)"""
        warning = None
        while self.pending:
            stamp_us = self.pending[0][0]
            timing = self.timings.pop(stamp_us, None)
            late = False
            if timing is None and (self.last_timing_us is None
                                   or self.last_timing_us <= stamp_us):
                if (self.newest_image_us - stamp_us < TIMING_WAIT_US
                        and len(self.pending) <= PENDING_FRAMES):
                    return warning
                late = True
            stamp_us, frame_id, data = self.pending.popleft()
            if late:
                if self.last_timing_us is None:
                    # No FrameTiming at all yet: the fit is unknown, as
                    # before it settles.
                    self.frames_before_fit += 1
                else:
                    self.timing_late += 1
                    now = time.monotonic()
                    if self._late_mono is None or now - self._late_mono > TIMING_LATE_WARN_S:
                        warning = self._late_text()
                    self._late_mono = now
                self._tick(stamp_us)
                continue
            if timing is not None:
                epoch = timing.epoch if timing.settled else None
            else:
                epoch = self.aligner.epoch_at(stamp_us)
            if epoch is None:
                self.frames_before_fit += 1
                self._tick(stamp_us)
                continue
            if timing is not None and timing.provisional:
                self.provisional_skipped += 1
                continue
            self._enqueue((stamp_us, frame_id, data, timing, epoch))
            self.released_us.append(stamp_us)
        return warning

    def _tick(self, stamp_us):
        """Tell the decoder (and so the aligner) that frames came up to
        stamp_us that were left out. (Call under self.lock.)"""
        if self.queue and self.queue[-1][2] is None:
            # One tick for a run of such frames: the newest.
            self.queue[-1] = (max(self.queue[-1][0], stamp_us), None, None, None, None)
        else:
            self._enqueue((stamp_us, None, None, None, None))

    def _enqueue(self, item):
        """Queue an item for the decoder, dropping the oldest waiting one when
        DECODE_QUEUE are (counted when it is a frame). (Call under self.lock.)"""
        if len(self.queue) >= DECODE_QUEUE:
            if self.queue.popleft()[2] is not None:
                self.decode_dropped += 1
        self.queue.append(item)
        self.wake.notify()

    def on_sample(self, msg):
        stream = stream_id(msg.source, msg.node, msg.report)
        if stream != self.reference:
            with self.lock:
                self.other_samples[stream] += 1
            return
        stamp_us = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        values = list(msg.values)
        with self.lock:
            self.last_imu_mono = time.monotonic()
            self.imu_clock = int(msg.clock)
            if stamp_us <= 0:
                self.imu_unstamped += 1
                return
            if msg.unit != ACCEL_UNIT or len(values) < 3:
                self.imu_not_accel += 1
                warn = "not_accel" not in self._warned
                self._warned.add("not_accel")
            else:
                warn = False
                self.imu_samples += 1
                self.aligner.add_imu(stamp_us, math.sqrt(sum(v * v for v in values[:3])))
        if warn:
            self.get_logger().warn(
                "%s: a sample in %r with %d values is not an accelerometer reading (%s, 3 "
                "values); such samples are skipped: is `reference` the IMU's accelerometer?" % (
                    stream, msg.unit, len(values), ACCEL_UNIT))

    # -- the decoder ----------------------------------------------------------------------

    def _period_us(self, timing):
        """The frame period: FrameTiming's, else the median interval between
        the frames sent to the decoder (0.0 when unknown)."""
        if timing is not None and timing.period_us > 0:
            return timing.period_us
        stamps = sorted(self.released_us)
        gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b > a)
        return float(gaps[len(gaps) // 2]) if gaps else 0.0

    def readout_for(self, timing):
        """(readout_us, source) for a frame (call under self.lock)."""
        if timing is not None and timing.readout_us > 0:
            return timing.readout_us, "frame_timing"
        if self.readout_param_us > 0:
            return self.readout_param_us, "parameter"
        period = self._period_us(timing)
        if period > 0:
            return READOUT_OF_PERIOD * period, "%.1f x period" % READOUT_OF_PERIOD
        return 0.0, "unknown"

    def _run_decoder(self):
        while True:
            with self.lock:
                while not self.queue and not self._stop.is_set():
                    self.wake.wait(0.1)
                if self._stop.is_set():
                    return
                stamp_us, frame_id, data, timing, epoch = self.queue.popleft()
                if data is None:
                    # Frames of an unsettled fit went by: the taps among
                    # them need not wait for samples that will not come.
                    self.aligner.tick(stamp_us)
                    continue
                if epoch < self._decoder_epoch:
                    # Of a settled stretch that a newer one has followed
                    # (seen only if images come out of order).
                    self.frames_before_fit += 1
                    continue
                new_stretch = epoch > self._decoder_epoch
                if new_stretch:
                    # The first frame of a newly settled fit: nothing of an
                    # earlier stretch's frames is compared with it.
                    self._decoder_epoch = epoch
                    self.aligner.restart_camera()
                readout_us, source = self.readout_for(timing)
                period_us = self._period_us(timing)
            if new_stretch:
                self.motion.reset()
            start = time.monotonic()
            try:
                gray = self.decode(data, self.reduce)
            except Exception as error:
                # Anything a broken frame makes the decoder raise (OSError for a
                # truncated JPEG, ValueError for not one at all, Pillow's own
                # for worse) is that frame's problem: counted, and the thread
                # goes on to the next one.
                with self.lock:
                    self.corrupt += 1
                    self.last_decode_error = "%s: %s" % (type(error).__name__, error)
                continue
            elapsed_ms = (time.monotonic() - start) * 1e3
            height = timing.height if timing is not None and timing.height > 0 else (
                gray.shape[0] * self.reduce)
            try:
                samples = self.motion.add(stamp_us, gray, height, readout_us)
            except ValueError as error:      # a FrameTiming height that does not fit the image
                with self.lock:
                    self.corrupt += 1
                    self.last_decode_error = "ValueError: %s" % error
                continue
            warn = None
            with self.lock:
                # The widest sample gap an onset may be interpolated across,
                # for these frames: a frame dropped or left out as
                # provisional in _release (or lost before it got here)
                # leaves a gap a period wider, and a tap whose onset falls in
                # it goes out invalid instead of anywhere in it.
                self.aligner.max_span_us = max_onset_span_us(
                    period_us, readout_us, min(self.motion.bands, len(gray)))
                self.aligner.add_camera(samples)
                self.decoded += 1
                self.decode_ms.append(elapsed_ms)
                if timing is not None:
                    self.timed += 1
                    self.delay_us = timing.delay_us
                else:
                    self.untimed += 1
                self.readout_us, self.readout_source = readout_us, source
                # "unknown" is only the first frame or two, decoded before
                # its FrameTiming matched and before two frames give a
                # period: not worth a warning that the next frame replaces
                # (the diagnostics still show it if it lasts).
                if (source not in ("frame_timing", "unknown")
                        and source not in self._warned):
                    self._warned.add(source)
                    warn = source
            if warn == "parameter":
                self.get_logger().info(
                    "frames come without a readout span: using readout_us %.0f us" % readout_us)
            elif warn is not None:
                self.get_logger().warn(
                    "frames come without a readout span (FrameTiming.readout_us 0, or no "
                    "FrameTiming) and readout_us is 0: assuming %s = %.0f us. Each band's "
                    "instant is off by up to half the difference from the true readout; set "
                    "readout_us (the LED calibration measures it)" % (warn, readout_us))

    # -- taps ----------------------------------------------------------------------------

    def _estimate(self, other, end_us, window_s, lag_us, ref_samples, other_samples, valid):
        msg = AlignmentEstimate()
        set_stamp(msg.header.stamp, end_us)
        msg.reference = self.reference
        msg.other = other
        msg.lag_us = float(lag_us)
        msg.correlation = 0.0
        msg.window_s = float(window_s)
        msg.reference_samples = int(ref_samples) & 0xFFFFFFFF
        msg.other_samples = int(other_samples) & 0xFFFFFFFF
        msg.valid = bool(valid)
        return msg

    def update(self):
        """Measure the taps that are ready, publish each and the median."""
        if self._closed:
            return
        with self.lock:
            taps = self.aligner.update()
            newest = self.aligner.newest_imu_us
            median = self.aligner.median(newest)
            self.median = median
            frame_id = self.frame_id or "camera"
            delay_us, readout_us, source = self.delay_us, self.readout_us, self.readout_source
            exposure_known = self.exposure_known
            exposure_us = self._exposure_median() if exposure_known else None
            exposure, clocks = self._exposure_problem(), self._clock_problem()
            clock_note = self._clock_note()
            imu_clock, camera_clock = self.imu_clock, self.camera_clock
            n_imu, n_camera = len(self.aligner.imu), len(self.aligner.camera)
            self.taps = self.aligner.taps
            self.valid_taps = self.aligner.valid_taps
            if taps:
                self.last_tap = taps[-1]
            not_used = (self._not_used_text() if any(tap.get("before_fit") for tap in taps)
                        else None)
            # Taps taken out of the median at a restart of the camera's fit
            # (on_timing): the median goes out again, and its line.
            republish, self._republish = self._republish, False
            warn = [key for key, problem in (("clocks", clocks), ("exposure", exposure),
                                             ("clock_note", clock_note))
                    if problem is not None and key not in self._warned]
            self._warned.update(warn)
        if "clocks" in warn:
            self.get_logger().warn(self._clocks_warning(imu_clock, camera_clock))
        if "clock_note" in warn:
            self.get_logger().info(self._clock_note_text(imu_clock, camera_clock))
        if "exposure" in warn:
            self.get_logger().warn(
                "frames are exposed %s: a row integrates its whole exposure and is stamped at "
                "its middle, so a hard tap's onset reads EARLY by up to half the exposure and a "
                "gentle one's later (tap_analysis), and the lag with it. For this check set a "
                "short manual exposure (camera_tap_calib.launch.py's exposure_us, 2000 us by "
                "default)" % (
                    "%.1f ms (median)" % (exposure_us / 1e3) if exposure_us is not None
                    else "for an unknown time (auto exposure the camera does not report)"))
        camera = "camera:" + frame_id
        for tap in taps:
            self.alignment_pub.publish(self._estimate(
                camera + TAP_SUFFIX, tap["imu_onset_us"] + self.max_lag_us,
                2 * self.max_lag_us / 1e6, tap["lag_us"] or 0.0, tap["imu_samples"],
                tap["camera_samples"], tap["valid"]))
            if tap.get("before_fit"):
                outcome = "NOT USED, " + not_used
            elif tap["valid"]:
                outcome = "camera lag %s (camera z %.0f)" % (ms(tap["lag_us"]), tap["camera_z"])
            else:
                outcome = "INVALID: " + tap["reason"] + (
                    "" if tap["lag_us"] is None else " (lag %s)" % ms(tap["lag_us"]))
            self.get_logger().info("tap at %s (%+.1f m/s^2): %s" % (
                utc_text(tap["event_us"]), tap["size"], outcome))
            self._write_csv(tap, delay_us, readout_us, source, exposure_us, exposure_known)
        now = time.monotonic()
        if not taps and not republish and now - self._last_report_mono < REPORT_PERIOD_S:
            return
        self._last_report_mono = now
        if median["n"]:
            end_us = median["last_us"] + self.max_lag_us
            span_s = (median["last_us"] - median["first_us"] + 2 * self.max_lag_us) / 1e6
        else:
            end_us = newest if newest is not None else self.now_us()
            span_s = 2 * self.max_lag_us / 1e6
        self.alignment_pub.publish(self._estimate(camera, end_us, span_s, median["lag_us"],
                                                  n_imu, n_camera, median["valid"]))
        if taps or republish or median["valid"] != self._headline_valid:
            self.get_logger().info(self._median_text(camera, median, delay_us, exposure_us,
                                                     exposure, clocks, clock_note))
        self._headline_valid = median["valid"]

    def _median_text(self, camera, median, delay_us, exposure_us=None, exposure=None,
                     clocks=None, clock_note=None):
        """The median's log line. exposure_us is the frames' median exposure
        (None: unknown); exposure and clocks are _exposure_problem's and
        _clock_problem's texts (None: no problem). Either takes the place of
        the delay_us advice: the lag then says how far apart two clocks are,
        or reads early by up to half an exposure, neither of which is the
        camera's delay. clock_note (_clock_note's text, None: none) is added
        after the advice, which stands: the two clocks it names agree to
        tens of us in the setup the README recommends."""
        if not median["valid"]:
            return "%s vs %s: no lag yet: %s" % (camera, self.reference, median["reason"])
        text = "%s vs %s: median lag %s over the last %d valid taps (single taps scatter %.1f " \
               "ms%s): the camera's stamps are %s" % (
                   camera, self.reference, ms(median["lag_us"]), median["n"],
                   median["spread_us"] / 1e3,
                   "" if exposure_us is None else ", frames exposed %.1f ms" % (exposure_us / 1e3),
                   "late" if median["lag_us"] > 0 else "early")
        caveats = []
        if clocks is not None:
            caveats.append("%s: this lag includes the offset between those two clocks, so do NOT "
                           "fold it into delay_us" % clocks)
        if exposure is not None:
            caveats.append("%s: a hard tap's onset reads early by up to half of it (a gentle "
                           "one's later), so do not take delay_us from this lag; repeat with a "
                           "short manual exposure" % exposure)
        if caveats:
            text += "; but " + "; and ".join(caveats)
        elif delay_us is not None:
            text += "; the camera node's delay_us %.0f + this lag = %.0f would line them " \
                    "up, less the camera's detection delay (at this exposure its onset reads " \
                    "late by that, a few ms): take delay_us from camera_led_calib and use this " \
                    "to check it" % (delay_us, delay_us + median["lag_us"])
        if clock_note is not None:
            text += "; note that %s" % clock_note
        return text

    def _write_csv(self, tap, delay_us, readout_us, source, exposure_us, exposure_known):
        if self.csv_writer is None:
            return
        try:
            self.csv_writer.writerow([
                utc_text(tap["event_us"]), tap["event_us"], "%.3f" % tap["size"],
                tap["imu_onset_us"],
                "" if tap["camera_onset_us"] is None else "%.1f" % tap["camera_onset_us"],
                "" if tap["lag_us"] is None else "%.1f" % tap["lag_us"],
                int(tap["valid"]), tap["reason"],
                "" if tap["camera_z"] is None else "%.2f" % tap["camera_z"],
                "%.1f" % tap["span_us"], tap["imu_samples"], tap["camera_samples"],
                "" if delay_us is None else "%.1f" % delay_us,
                "" if readout_us is None else "%.1f" % readout_us, source or "",
                "" if exposure_us is None else "%.1f" % exposure_us,
                "" if exposure_known is None else int(exposure_known)])
            self.csv_file.flush()
        except (OSError, ValueError) as error:
            # A full disk, a pulled stick, a network share gone: the file is
            # lost, the measurement is not. Raised from here it would leave
            # the update() timer, rclpy.spin and the node with it, taps,
            # median and all.
            with self.lock:
                self.csv_error = "%s: %s" % (type(error).__name__, error)
            self.get_logger().error("writing %s failed, no more rows: %s" % (
                self.csv_path, error))
            self._close_csv()
            return
        with self.lock:
            self.csv_rows += 1

    def _close_csv(self):
        csv_file, self.csv_file, self.csv_writer = self.csv_file, None, None
        if csv_file is not None:
            try:
                csv_file.close()
            except (OSError, ValueError):   # its last flush failing, as the write did
                pass

    # -- the camera's frame fit ----------------------------------------------------------------

    def _not_used_text(self):
        """Why a tap was not measured (SettledTapAligner's before_fit), for its
        log line: the reason, and what the fit waits for now. (Call under
        self.lock.)"""
        waiting = self.fit.waiting()
        if not waiting:
            # It settled (again) after the tap's frames.
            return ("%s: the tap's frames came before the fit settled, or as it restarted; it "
                    "has settled since, and taps from here on count" % FIT_WAIT_REASON)
        return "%s; taps count once it has settled, %s" % (waiting, SETTLE_HINT)

    def _fit_problem(self):
        """The diagnostics' text while the camera's frame fit has not settled
        (None once it has): what it waits for, that taps are not used until
        then, and roughly how long that takes. (Call under self.lock.)"""
        if self.fit.settled:
            return None
        return "%s; taps until then are NOT USED (it settles %s)" % (
            self.fit.waiting(), SETTLE_HINT)

    # -- the frames' exposure and clocks --------------------------------------------------------

    def _exposure_median(self):
        """The median exposure (us) of the last EXPOSURE_FRAMES FrameTimings,
        None before the first. (Call under self.lock.)"""
        exposures = sorted(self.exposures)
        return exposures[len(exposures) // 2] if exposures else None

    def _exposure_problem(self):
        """A short text when the frames' exposure makes the tap lag read off by
        up to half of it: unknown (auto exposure the camera does not report)
        or over LONG_EXPOSURE_US; None when short, or before any FrameTiming.
        (Call under self.lock.)"""
        if not self.exposures:
            return None
        if not self.exposure_known:
            return "the exposure is unknown (auto exposure, not reported)"
        median = self._exposure_median()
        if median > LONG_EXPOSURE_US:
            return "frames exposed %.1f ms (over %.0f ms)" % (median / 1e3,
                                                              LONG_EXPOSURE_US / 1e3)
        return None

    def _clocks_named(self):
        """"the IMU is stamped on clock I (kind), the camera on clock C
        (kind)" for the last clocks heard. (Call under self.lock, with both
        clocks of a known kind.)"""
        names = {"mesh": "the mesh's", "host": "its host's realtime clock"}
        return "the IMU is stamped on clock %d (%s), the camera on clock %d (%s)" % (
            self.imu_clock, names[clock_kind(self.imu_clock)], self.camera_clock,
            names[clock_kind(self.camera_clock)])

    def _clock_problem(self):
        """A short text when the IMU's stamps are on another clock than the
        camera's for certain (clocks_certainly_differ), else None: WARN, and
        the median's line drops the delay_us advice. (Call under self.lock.)"""
        if not clocks_certainly_differ(self.imu_clock, self.camera_clock):
            return None
        return self._clocks_named()

    def _clock_note(self):
        """A short text when the IMU's stamps and the camera's are on two kinds
        of clock (clocks_differ) that may yet agree: a mesh child IMU against
        the camera's host clock, which bear-mesh-time.service keeps on the
        mesh to tens of us. None otherwise, and when _clock_problem has a
        text. Logged once at info level, and the median's line keeps the
        delay_us advice. (Call under self.lock.)"""
        if (not clocks_differ(self.imu_clock, self.camera_clock)
                or clocks_certainly_differ(self.imu_clock, self.camera_clock)):
            return None
        return self._clocks_named() + (
            ": the lag also includes how far that host's clock is from the mesh, tens of us "
            "with bear-mesh-time.service on it, 1.37 ms with chrony alone over Wi-Fi")

    def _clocks_value(self):
        """The "clocks" diagnostics value: which clock each stream is
        stamped on and what that means for the lag; None until both have
        been heard. (Call under self.lock.)"""
        if self.imu_clock is None or self.camera_clock is None:
            return None
        pair = "IMU %d, camera %d" % (self.imu_clock, self.camera_clock)
        imu, camera = clock_kind(self.imu_clock), clock_kind(self.camera_clock)
        if imu is None or camera is None:
            return pair + ": unknown"
        if clocks_certainly_differ(self.imu_clock, self.camera_clock):
            return pair + ": two clocks (mesh_clock_port), the lag includes their offset"
        if imu != camera:
            return pair + (": one the mesh's, one a host's, apart by that host's offset "
                           "from the mesh (tens of us with bear-mesh-time.service)")
        return pair + (": both a host's realtime clock" if imu == "host"
                       else ": both the mesh's")

    def _clocks_warning(self, imu_clock, camera_clock):
        """The warning, once, when clocks_certainly_differ: an IMU stamped on
        the mesh's clock through a mesh child of its own, and a camera on
        its host's realtime clock, with the way out."""
        return (
            "%s is stamped on the mesh's clock (SensorSample.clock %d: a mesh child of the IMU "
            "node's own, direct_imu's mesh_clock_port, which leaves the system clock alone) "
            "and the camera on its host's realtime clock (FrameTiming.clock %d): the two are "
            "apart by however far that host's clock is from the mesh (chrony alone over "
            "Wi-Fi was 1.37 ms off on 2026-11-02; bear-mesh-time.service keeps it within tens "
            "of us), and every lag here includes it. Do NOT fold it into delay_us: keep the "
            "camera host's system clock on the mesh (bear-mesh-time.service, and "
            "mesh_clock_port empty) instead" % (self.reference, imu_clock, camera_clock))

    def _clock_note_text(self, imu_clock, camera_clock):
        """The info line, once, for _clock_note: an IMU on the mesh's clock and
        a camera on its host's (the only way round while FrameTiming.clock is
        always CLOCK_HOST). The two agree when the camera's host runs
        bear-mesh-time.service, which this node cannot see."""
        return (
            "%s is stamped on the mesh's clock (SensorSample.clock %d) and the camera on its "
            "host's realtime clock (FrameTiming.clock %d): every lag here includes how far "
            "that host's clock is from the mesh. With bear-mesh-time.service on the camera's "
            "host that is tens of us, and the lag checks delay_us; with chrony alone over "
            "Wi-Fi it was 1.37 ms (2026-11-02). This node cannot tell which: `journalctl -u "
            "bear-mesh-time` on the camera's host shows \"mesh - host\"" % (
                self.reference, imu_clock, camera_clock))

    # -- diagnostics -----------------------------------------------------------------------

    def publish_diagnostics(self):
        if self._closed:
            return None
        array = DiagnosticArray()
        set_stamp(array.header.stamp, self.now_us())
        with self.lock:
            array.status = [self.taps_status(time.monotonic())]
        try:
            self.diag_pub.publish(array)
        except Exception:  # shutting down under us
            pass
        return array

    def taps_status(self, now_mono):
        """The "camera_tap_calib: taps" DiagnosticStatus (call under self.lock)."""
        median = self.median
        decode_ms = sorted(self.decode_ms)
        image_age = None if self.last_image_mono is None else now_mono - self.last_image_mono
        imu_age = None if self.last_imu_mono is None else now_mono - self.last_imu_mono
        last = self.last_tap
        values = [
            ("image_topic", self.image_topic + "/compressed"),
            ("timing_topic", self.timing_topic),
            ("reference", self.reference),
            ("inputs", ", ".join(self.inputs)),
            ("frame_id", self.frame_id),
            ("images", self.images),
            ("images_unstamped", self.unstamped_images),
            ("decoded", self.decoded),
            ("timed", self.timed),
            ("untimed", self.untimed),
            ("corrupt", self.corrupt),
            ("decode_dropped", self.decode_dropped),
            ("provisional_skipped", self.provisional_skipped),
            ("timing_late", self.timing_late),
            ("fit_settled", self.fit.settled),
            ("fit_ready", self.fit.ready),
            ("fit_run_s", self.fit.span_us / 1e6),
            ("fit_restarts", self.fit.restarts),
            ("frames_before_fit", self.frames_before_fit),
            ("taps_before_fit", self.aligner.before_fit),
            ("taps_withdrawn", self.aligner.withdrawn),
            ("decode_queue", len(self.queue)),
            ("decode_ms_p50", decode_ms[len(decode_ms) // 2] if decode_ms else None),
            ("reduce", self.reduce),
            ("readout_us", self.readout_us),
            ("readout_source", self.readout_source),
            ("delay_us", self.delay_us),
            ("exposure_us_p50", self._exposure_median()),
            ("exposure_known", self.exposure_known),
            ("max_span_us", self.aligner.max_span_us),
            ("camera_clock", self.camera_clock),
            ("imu_samples", self.imu_samples),
            ("imu_unstamped", self.imu_unstamped),
            ("imu_not_accel", self.imu_not_accel),
            ("imu_clock", self.imu_clock),
            ("clocks", self._clocks_value()),
            ("other_streams", ", ".join("%s (%d)" % kv for kv in sorted(
                self.other_samples.items())) or "-"),
            ("taps", self.taps),
            ("valid_taps", self.valid_taps),
            ("last_tap_lag_us", None if last is None else last["lag_us"]),
            ("last_tap_reason", None if last is None else (last["reason"] or "valid")),
            ("median_lag_us", median["lag_us"] if median["n"] else None),
            ("median_spread_us", median["spread_us"] if median["n"] else None),
            ("median_n", median["n"]),
            ("median_valid", median["valid"]),
            ("median_reason", median["reason"] or "-"),
            ("max_lag_us", self.max_lag_us),
            ("last_decode_error", self.last_decode_error),
            ("csv_rows", self.csv_rows),
            ("csv_error", self.csv_error),
        ]
        problems = []
        if image_age is None:
            problems.append("no frames on %s/compressed" % self.image_topic)
        elif image_age > STALE_S:
            problems.append("no frames for %.1f s" % image_age)
        if imu_age is None:
            problems.append("no samples of %s" % self.reference)
        elif imu_age > STALE_S:
            problems.append("no samples of %s for %.1f s" % (self.reference, imu_age))
        fit = self._fit_problem()
        if fit is not None:
            problems.append(fit)
        if self._late_mono is not None and now_mono - self._late_mono <= TIMING_LATE_WARN_S:
            problems.append("frames left out for want of their FrameTiming (timing_late %d): "
                            "FrameTimings over %.1f s late, or stopped" % (
                                self.timing_late, TIMING_WAIT_US / 1e6))
        if self.images and not self.decoded and self.corrupt:
            problems.append("no frame decodes (%s)" % self.last_decode_error)
        if self.readout_source not in (None, "frame_timing", "parameter"):
            problems.append("readout %s" % self.readout_source)
        clocks = self._clock_problem()
        if clocks is not None:
            problems.append(clocks + ": the lag includes their offset")
        exposure = self._exposure_problem()
        if exposure is not None:
            problems.append(exposure + ": the onset reads off by up to half of it")
        if self.csv_error is not None:
            problems.append("csv given up (%s)" % self.csv_error)
        if median["valid"]:
            message = "median lag %s over %d taps (scatter %.1f ms)" % (
                ms(median["lag_us"]), median["n"], median["spread_us"] / 1e3)
        else:
            message = "no lag yet: " + median["reason"]
        level = WARN if problems else OK
        if problems:
            message = "; ".join(problems) + "; " + message
        return status("camera_tap_calib: taps", level, message, self.reference, values)

    # -- shutdown ----------------------------------------------------------------------------

    def close(self):
        """Stop the decoder and close the csv. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        with self.lock:
            self.wake.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(JOIN_TIMEOUT_S)
        self._close_csv()


def main(args=None):
    return run(TapCalib, "camera_tap_calib", args)


if __name__ == "__main__":
    raise SystemExit(main())

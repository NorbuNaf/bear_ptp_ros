"""Camera frame timing: the host's clocks, the frame-period fit, the stamp convention.

The stamp convention
--------------------
Every frame goes out stamped with T, the instant its MIDDLE row was
mid-exposure, on the system realtime clock of the host that owns the camera
(the clock a direct IMU on that host stamps on, unless the IMU has a mesh
child of its own: camera_node's docstring), in integer microseconds:

    T = F - delay_us - exposure_us / 2

F is the frame's driver timestamp, de-jittered by the frame-period fit
(FrameClock) and mapped onto the realtime clock. For uvcvideo with its
default module parameters that timestamp is NOT the start of exposure its
buffer flags claim: it is CLOCK_MONOTONIC, in microseconds, at the moment
the URB-completion softirq parsed the first USB packet of the frame. That is
after the exposure, after the first rows were read out, JPEG-encoded and
buffered by the camera's bridge chip, and 0..4 ms after that packet crossed
the bus, because the driver's isochronous URBs carry 32 microframes of
125 us and complete only after the last one. The URB lag is a deterministic
sawtooth (a 3-frame pattern at 30 fps) plus interrupt and scheduling delay:
it only ever adds delay, so the frames delivered with the least of it lie on
a line, and FrameClock follows that line (the lower envelope of the frames'
times) instead of their average.

delay_us is the constant from the middle row's readout (the end of its
exposure) to F, measured by the LED calibration (camera_led_calib); half the
exposure then takes the end of the middle row's exposure back to its middle.
delay_us may be NEGATIVE: a bridge chip that streams rows as they are read
sends the frame's first packet before the middle row is read. A rolling
shutter reads its rows one after another, so row r (0 = the first read out)
was mid-exposure at

    T + (r - (H - 1) / 2) * readout_us / (H - 1)

(row_stamp_us), when the first-to-last readout span readout_us is known.

Why the fit runs on CLOCK_MONOTONIC_RAW
---------------------------------------
The driver stamps on CLOCK_MONOTONIC, which the kernel slews along with the
realtime clock whenever chrony adjusts the frequency or phase. A line fitted
on it bends while chrony slews (by up to its maximum slew rate for as long
as a correction lasts), and a straight-line fit lags or overshoots a bent
line. CLOCK_MONOTONIC_RAW is the host's oscillator alone: never slewed,
never stepped. So each frame's stamp is moved onto the raw clock with the
(raw - monotonic) offset read right after the frame was dequeued, the fit
runs there, and the fitted instant is moved onto the realtime clock with the
(realtime - raw) offset read at the same moment (ClockSnapshot). The frame
was captured some tens of milliseconds before that read; ordinary slewing
(tens of ppm) moves the offsets by well under a microsecond in that time
(a large correction at chrony's full slew rate could move them by more, for
as long as it lasts). A step of the realtime clock shows in the very next
frame's stamp without touching the fit: the same idea as the direct IMU's
bear_ptp_host.hostclock.realtime_minus_free_running_us.

Everything here is integer microseconds until the very end
(us_to_time_fields), and nothing imports ROS.
"""

import math
import time
from collections import deque
from dataclasses import dataclass
from itertools import islice

import numpy as np

# bear_ptp_msgs/SensorSample.CLOCK_HOST, repeated so this module needs no ROS:
# stamped on the owning host's realtime clock directly (a kernel timestamp,
# or a clock read at the instant itself).
CLOCK_HOST = 5

# builtin_interfaces/Time.sec is an int32: the last representable second.
TIME_SEC_MAX = 0x7FFFFFFF

# Clock ids from the time module. CLOCK_MONOTONIC_RAW exists on Linux (and on
# macOS, where the tests run); a platform without it falls back to
# CLOCK_MONOTONIC, the closest thing it has.
CLOCK_MONOTONIC = time.CLOCK_MONOTONIC
CLOCK_MONOTONIC_RAW = getattr(time, "CLOCK_MONOTONIC_RAW", time.CLOCK_MONOTONIC)
CLOCK_REALTIME = time.CLOCK_REALTIME

# FrameClock's constants (see its docstring for what each one is for).
INDEX_TOLERANCE = 0.25      # periods a frame may be early and still take a grid point
LATE_FRACTION = 1.0 - INDEX_TOLERANCE   # periods late from which a frame may be the next one's
TAIL_FRAMES = 8             # how many of the latest frames a later one may move back
BINS_PER_WINDOW = 48        # the window is kept as this many runs of frames
EARLY_RESET_FRAMES = 2      # frames in a row more than early_reset_us early: restart
GUESS_MARGIN = 1.05         # period guess after a late reset: their mean interval * this
REPICK_US = 2.0             # a run picks its lowest frame again past this much slope change
SLOPE_WINDOWS = 4           # the slope is drawn through this many windows of runs
LATE_MARGIN_US = 500.0      # beyond 4000/m us early for a grid point: the frame before it, late
# With the driver's frame sequence: late frames in a row (and at least
# DROP_CONFIRM_US of them) that are frames the camera dropped unseen, not a
# stalled softirq, which can hold back at most the ~24 ms of frames whose
# first packets fit uvcvideo's 5 queued 4 ms URBs plus the one in progress.
DROP_CONFIRM_FRAMES = 8
DROP_CONFIRM_US = 50_000.0
RUN_KEEP = 4                # a late run keeps its latest RUN_KEEP * drop_confirm_frames frames
# For this long after an unseen drop (by time, after a skip leaves the tail),
# frames are checked against the line it was found on as well as the
# refitted one (see FrameClock), with an allowance for that line's slope,
# which is not refitted, and go out provisional: until latency of whole
# periods ends it looks the same as a drop.
DROP_PROBATION_US = 1_000_000.0
# How far below a settled line (FrameFit.settled) a frame of its grid point
# can come, us: simulated with a 120 s window, at most 28 us with a steady
# crystal (m = 1..12, stalls), and, as the URB phase wraps, up to 245 us
# with a crystal drifting 10 ppm in 10 minutes (315-374 us at 20 ppm, up to
# 870 us at 60 ppm in 10 minutes). Once the fit has settled, a late run
# that could be latency (less late than URB_QUEUE_US) must be whole periods
# late to within this to be an unseen drop, where a young fit allows the
# whole URB phase wrap: latency a little short of a period then passes for
# a drop less often (at 120 fps about half as often). See FrameClock for
# what a faster drift costs.
SETTLED_BELOW_US = 250.0
SEQUENCE_AHEAD_LIMIT = 3    # frames in one fit the sequence put too far ahead: ignore it
SEQUENCE_MODULO = 1 << 32   # v4l2_buffer.sequence is a __u32
# The fit counts as settled (FrameFit.settled) once urb_wander has said it
# holds the true line for this long of frame time in a row: its verdict
# rests on a cycle estimated from the hull, which can say "held" for a few
# seconds just before the hull takes in a new bottom.
SETTLE_CONFIRM_S = 10.0

# uvcvideo's isochronous URB, us: 32 microframes of 125 us. Frames whose
# period is close to a multiple of URB_US / m sample only m phases of it;
# past MAX_URB_PHASES the phases are too close together to matter (333 us).
URB_US = 4000.0
MAX_URB_PHASES = 12
# How late uvcvideo can deliver frames without losing data, us: the first
# packets of the frames a stalled softirq holds back must fit in its 5 queued
# URBs plus the one in progress (UVC_URBS, UVC_MAX_PACKETS microframes).
# Frames later than that for a while are not latency.
URB_QUEUE_US = 6 * URB_US
# How close (in URBs over m frames) the period must be to such a multiple:
# 0.01, a URB phase cycle longer than 100 frames (a shorter one is held by
# any window).
URB_LOCK_TOLERANCE = 0.01


def us_to_time_fields(us):
    """Integer microseconds -> (sec, nanosec) for builtin_interfaces/Time,
    exactly (floor division, so nanosec is always 0..999_999_000)."""
    us = int(us)
    return us // 1_000_000, (us % 1_000_000) * 1000


def time_fields_to_us(sec, nanosec):
    """builtin_interfaces/Time fields -> integer microseconds, exactly."""
    return int(sec) * 1_000_000 + int(nanosec) // 1000


def stampable(us):
    """Whether a Unix-us stamp fits a builtin_interfaces/Time."""
    return type(us) is int and 0 <= us and us // 1_000_000 <= TIME_SEC_MAX


def _div_round(ns):
    """Integer nanoseconds -> the nearest integer microsecond (halves up)."""
    return (ns + 500) // 1000


# -- the three clocks ---------------------------------------------------------------------

@dataclass(frozen=True)
class ClockSnapshot:
    """The host's three clocks at one instant, integer microseconds.

    Taken right after a frame is dequeued; the conversions shift an instant
    from one clock to another by the offset between them at that moment."""

    mono_us: int    # CLOCK_MONOTONIC: the V4L2 buffer timestamps are on it (slewed by chrony)
    raw_us: int     # CLOCK_MONOTONIC_RAW: the free-running oscillator the fit runs on
    real_us: int    # CLOCK_REALTIME: what the stamps are published on

    def mono_to_raw(self, mono_us):
        return int(mono_us) - self.mono_us + self.raw_us

    def raw_to_real(self, raw_us):
        return int(raw_us) - self.raw_us + self.real_us

    def mono_to_real(self, mono_us):
        return int(mono_us) - self.mono_us + self.real_us


def read_clocks(gettime_ns=None, tries=3):
    """A ClockSnapshot of now.

    Reads monotonic, raw, realtime, raw, monotonic (ns) and takes the
    midpoints of the two monotonic and the two raw reads, so all three refer
    to the instant of the realtime read: a preemption between two reads then
    costs half its length instead of all of it. The sequence is read `tries`
    times and the one whose reads spanned the least time is kept (each read
    is a vDSO call of tens of ns, so three tries cost well under a
    microsecond). The offsets between the clocks are rounded to the nearest
    microsecond once, from nanoseconds, rather than flooring each clock.

    gettime_ns(clock_id) -> int ns defaults to time.clock_gettime_ns; tests
    pass their own."""
    gettime = time.clock_gettime_ns if gettime_ns is None else gettime_ns
    best = None
    for _ in range(max(1, int(tries))):
        mono_before = gettime(CLOCK_MONOTONIC)
        raw_before = gettime(CLOCK_MONOTONIC_RAW)
        real = gettime(CLOCK_REALTIME)
        raw_after = gettime(CLOCK_MONOTONIC_RAW)
        mono_after = gettime(CLOCK_MONOTONIC)
        span = mono_after - mono_before
        if best is None or span < best[0]:
            best = (span, (mono_before + mono_after) // 2, (raw_before + raw_after) // 2, real)
    _, mono, raw, real = best
    raw_us = raw // 1000
    return ClockSnapshot(mono_us=raw_us + _div_round(mono - raw), raw_us=raw_us,
                         real_us=raw_us + _div_round(real - raw))


# -- the frame-period fit -------------------------------------------------------------------

@dataclass(frozen=True)
class FrameFit:
    """What FrameClock.add made of one frame's time."""

    # Frame number on the fit's grid since it (re)started, skipped frames included.
    index: int
    gap: int            # frames skipped right before this one (as judged when it arrived)
    # On the input's clock; == the input while not ready. Always at least
    # 1 us after the previous frame's (FrameClock.bumped counts the frames
    # moved for that), unless the input itself went backwards.
    fitted_us: int
    residual_us: int    # input - fitted (0 while not ready); >= 0 by construction once ready
    ready: bool
    period_us: float    # the fit's period (the nominal one, or a re-estimate, until ready)
    reset: str          # "" or why the fit restarted at this frame
    # The index (and with it fitted_us) may still be found wrong by the
    # frames to come. By time (no sequence): a gap is still among the last
    # TAIL_FRAMES frames, so this frame may yet move back into it; its index
    # is then up to that gap too high and fitted_us that many periods late.
    # By sequence: delivered at least LATE_FRACTION of a period after its
    # grid point while it is open whether the camera dropped frames the
    # driver did not count (then the index is too low and fitted_us early
    # by as many periods), or placed by time because the sequence ran ahead.
    # Either way: placed within DROP_PROBATION_US of an unseen drop (by
    # time, of a skip), when latency of whole periods would look the same
    # until it ended, and every frame since would then be a period late.
    provisional: bool = False
    # The fit holds the true line: ready, and for SETTLE_CONFIRM_S of frame
    # time in a row urb_wander gave (0.0, False) (with no URB lock: the
    # slope spanned the window). See FrameClock's docstring.
    settled: bool = False


class FrameClock:
    """Removes delivery jitter from a camera's frame times by fitting the
    frame period.

    A camera's frames come from its own crystal at a fixed period, so their
    true times lie on a line t = a + b * index. The times the host sees are
    that line plus a delay that is never negative: for uvcvideo the 0..4 ms
    URB sawtooth, interrupt latency, and the occasional scheduling delay of a
    few ms. A least-squares line would sit in the middle of that delay and
    move with it; this one follows the LOWER ENVELOPE instead (the frames
    delivered with the least delay), which is the true line plus a constant
    that delay_us absorbs.

    add(t_us, sequence=None) per frame, in order: t_us on a free-running
    clock (CLOCK_MONOTONIC_RAW, see the module docstring), sequence the
    driver's frame counter (v4l2_buffer.sequence, taken mod 2**32) for a
    source that has one.

    - Index, by sequence. uvcvideo counts every frame the camera starts (a
      toggle of the FID bit in the payload headers) in
      uvc_video_decode_start(), whether or not it has a buffer for it,
      before it stamps the frame, and STREAMON starts the count again
      (sequence -1, so the first frame is 0). So the sequence step from the
      previous frame is how many frames the camera sent, however late the
      URB-completion softirq got to them: a frame takes the grid point its
      step gives, and a frame delivered a period or more late keeps its own
      index and goes out on its own grid point (min(line, t) = line), not
      on the next frame's. Steps over one are frames the driver had no
      buffer for or the caller did not feed (a damaged frame): gaps,
      counted as skipped at once. The frames' times still check the count:
      - A frame the camera never sent toggles nothing, so the count misses
        it, and so it does a whole frame lost on the bus (two toggles that
        cancel). The frames after such a drop all come at least a period
        after the grid point their step gives. One delivered LATE_FRACTION
        (3/4) of a period or more after it is open (FrameFit.provisional):
        late, or after an unseen drop. A stall cannot keep that up for
        long: the softirq stamps a frame late only while the frames behind
        it wait in completed URBs, and uvcvideo queues 5 URBs of 4 ms
        (UVC_URBS, UVC_MAX_PACKETS microframes), so the first packets of
        all the frames a stall holds back fit in about 24 ms; what came
        later was lost, and the first frame after the stall is near the
        line. The run of late frames is an unseen drop once all of this
        holds:
        - this frame is less than steady_us later than the least late of
          the latest drop_confirm_frames. After a drop the lateness varies
          only by the URB sawtooth and interrupt delay; when the frame rate
          falls, each frame is later than the one before. A frame a stall
          held back, and the burst behind it, is later than the floor that
          the frames after the burst show again, so the test waits for
          those instead of for the burst to leave the run (lateness only
          adds: the floor under a frame is at most the lateness of any
          frame after it);
        - the least lateness is whole periods: at least shift periods less
          the 4000/m + LATE_MARGIN_US the URB phase wrap can take off
          (_sequence_margin_us; the rule of the index by time, with m from
          the nominal period when a young fit's misses the lock), where
          shift is floor(least / period + 1/4) (not round: lateness only
          adds, so rounding up from half a period would put frames below
          the envelope). Once the fit has settled, SETTLED_BELOW_US
          (250 us) replaces that margin wherever the run could be latency
          (shift periods less the margin within URB_QUEUE_US, 24 ms: at
          60 and 120 fps; at 30 fps never). A run less late than that is
          latency: URB completions handled 0.6 to 1 period late for a
          while, which uvcvideo's 20 ms of queued URBs allows at 60 and
          120 fps without losing a frame. It stays open, and its frames
          provisional on their own grid points;
        - drop_confirm_frames of its frames (at least DROP_CONFIRM_FRAMES,
          and DROP_CONFIRM_US of frames) are after the drop (below).
        The frames after the drop are those from the first one late by at
        least shift periods less that margin and less than steady_us above
        the least, but not a first one that, moved on, would sit below the
        line and below every frame after it (less late than whole periods,
        and than each of them): that may be a frame held back just short
        of a period right before the drop, and moved it would pull the line
        down for as long as it stayed in the window. (If it did come after
        the drop, it sits a period above the line in the history, where it
        cannot move it; it went out provisional, late_frames misses it, and
        the drop is confirmed a frame later. Not every frame short of whole
        periods is left: a young line can sit above all the frames after a
        drop, and the drop would never be confirmed.) The frames before
        those in the run keep their places: such a frame, or a stall burst
        from before the drop (a stall long enough to lose frames holds back
        the frames ahead of the loss); only frames at least whole periods
        late, less that margin, are moved. The run keeps all its frames
        since it opened (up to RUN_KEEP * drop_confirm_frames), not only
        the latest drop_confirm_frames, so none of the frames after the
        drop is left behind on its old index. (A burst's frames are
        delivered together, so where the drop lies among them cannot be
        seen. When the camera dropped a frame unseen right before a stall
        that held the next frame back by steady_us or more, that frame is
        taken for one of a burst from before the drop: it keeps an index
        one too low in the history (a period above the line, where it
        cannot move it), it went out provisional, and late_frames does not
        count it.) Frames before those, a smaller whole number of periods
        late (at least one), followed an earlier drop the run had not
        confirmed yet: each drop adds a period, where the frames of a burst
        are less late one after another. Each of them moves on by its own
        number of periods, back to the first that, moved, would sit below
        the line and below every frame after it (before a drop of two
        frames, a frame held back just short of a period looks like the
        last one after an earlier drop of one); the drops count as skipped
        (and unseen_skips), the frames moved before this one, which went
        out provisional on a grid point too early, as late_frames, and the
        fit goes on.
        Latency that, with the URB sawtooth on top, comes to a whole period
        less that margin for drop_confirm_frames frames cannot be told from
        a drop, and is taken for one. Simulated on a settled fit with
        latency of L periods (+-0.5 ms) for 70-200 ms, 24 bursts per level:
        at 120 fps (whose sawtooth spans 0.44 of a period) 2 taken for a
        drop at L = 0.8, 9 at 0.85, 9 at 0.9, 20 at 0.95 (with the young
        fit's margin: 9, 18, 20, 22); at 60 fps none up to 0.9, 2 at 0.95,
        7 at 1.0; never at 30 fps, where a run must last 8 frames (267 ms)
        and latency of 3/4 of a period (25 ms) is more than uvcvideo's
        20 ms of queued URBs can hold without losing data. From the frame
        that confirms it until the latency ends, frames go out on the next
        grid point, about a period late. They are provisional: every frame
        placed within DROP_PROBATION_US of an unseen drop is, as nothing
        tells such latency from a drop until it ends. That costs a real
        unseen drop a second of provisional frames (30, 60 or 120) after
        the drop_confirm_frames - 1 before it. fit_settled stays true: the
        line itself is not in doubt, and a consumer that drops what it has
        measured when fit_settled drops (camera_led_calib, camera_tap_calib)
        would lose its whole settled run to every real unseen drop. When
        the latency ends at once, the next frame comes about a period early
        for its grid point, earlier than any frame of it can be, and the
        fit restarts at that frame (below), so fit_settled drops. A latency
        that fades out over several frames instead would pull the line down
        a frame at a time, as each frame becomes its run's lowest; so for
        DROP_PROBATION_US after an unseen drop the frames are also checked
        against the line it was found on (allowing for that line's slope:
        2 * 4000/m us over the span it was drawn from), and the fit
        restarts as soon as one is that early against it. (A crystal
        drifting fast can need the young fit's margin once settled: at
        20-60 ppm in 10 minutes a settled line can sit 0.3-0.9 ms above
        the frames of the lowest URB phase for a while. A drop in such a
        stretch at 60 fps is never confirmed, and 15 late frames restart
        the fit (simulated with drops placed in those stretches: 91 of 96;
        with drops at random times under the same drift, 0 of 1512); at
        120 fps it is confirmed up to 7 frames late (81 of 81); at 30 fps
        as usual (171 of 171). The frames until then are provisional.)
      - A frame more than a quarter period early for the grid point of a
        step over one means the count ran ahead of the frames: uvcvideo
        before upstream f078966ca1fb ("media: uvcvideo: Fix sequence number
        when no EOF", 2026) counts a camera that ends its frames by the FID
        toggle alone (no EOF bit) twice per frame: decode_start increments
        the count, returns -EAGAIN for the finished buffer, and is called
        again. The fix is in the stable releases 6.12.97, 6.6.145, 6.1.183
        and 5.15.216, and Raspberry Pi's rpi-6.12.y has it from 6.12.97
        (so its 6.12 kernels from then on count right); its older
        rpi-6.6.y (6.6.78) does not. uname -r tells which applies, but a
        distribution kernel may carry backports: what shows it at run time
        is that such a frame is placed by time (provisional), and after
        SEQUENCE_AHEAD_LIMIT of them in one fit the sequence is ignored for
        good and the fit restarts (stats: index_source "time",
        sequence_ahead; uvc_camera WARNs).
      - What neither the count nor the times can show: before the
        companion fix, upstream 2f24ac8dd879 ("media: uvcvideo: Fix buffer
        sequence in frame gaps"; in 6.12.97, 6.6.145, 6.1.178 and 5.15.212,
        and rpi-6.12.y from 6.12.97; not in rpi-6.6.y 6.6.78), a frame
        that follows an empty one (a FID toggle with no data, header only)
        carries the empty frame's sequence and timestamp: its buffer
        started at the empty frame's header, and an empty buffer does not
        end a frame. It goes out on that frame's grid point, a period early
        for its image, by sequence and by time alike, and the gap shows
        after it.
      Once ready, a frame more than _sequence_margin_us + early_reset_us
      early for the grid point its sequence gives restarts the fit at
      once: no frame of that grid point can come that early, so the frame
      rate rose or the mode changed, or a run taken for an unseen drop was
      latency. (One frame is enough, where by time it takes two unless the
      frame is forced onto the grid point after the latest: the sequence
      leaves no quarter-period tolerance to absorb it, and a frame taken
      for that grid point would refit the line at once, as its run's
      lowest, and tilt it. Simulated over 3.2 million frames at 15 to 120 fps, with
      crystals up to 60 ppm off, interrupt delays of 10-100 us on average,
      stalls of 0.03-3 periods and seen and unseen drops, from each fit's
      first frame on, no frame restarted it: the earliest came 0.73 of
      that far below the line, at the 4 ms wrap at 25 and 50 fps. A step
      of the realtime clock cannot set it off, as the fit runs on
      CLOCK_MONOTONIC_RAW.) A frame early by less,
      but by more than early_reset_us, counts toward a restart as below.
      The sequence restarting (a step back) restarts the fit.

    - Index, by time (no sequence). A frame takes the latest grid point of
      the current line that it is at most a quarter period early for
      (INDEX_TOLERANCE): delivery only ever makes a frame late, so one that
      arrives up to 3/4 of a period after the line expected it is still
      that frame, and one later than that is taken to come after a skipped
      frame. (Rounding the time since the previous frame instead puts every
      frame at 120 fps at the top of the URB sawtooth plus a millisecond of
      scheduling delay a whole period off.) Once the fit is ready, a frame
      that would land after a gap but is more than 4000/m + LATE_MARGIN_US
      us early for that grid point (m below, from the fitted period; 12
      with no URB lock) takes the one before it instead: no frame of that
      grid point can be that early (the URB phase wrap brings one at most
      4000/m us below the line), so it is the frame before, delivered over
      3/4 of a period late. A frame delayed by more than 3/4 of a period
      but less early than that is still taken for one after a skip, but
      the frame after it then lands on the same grid point; it keeps that
      point, and the frames before it, up to TAIL_FRAMES of them, move back
      into the gap (a stall that delivers several frames at once is sorted
      out the same way; `late_frames` counts the frames moved, which went
      out with an index too high and a time up to that many periods late).
      So a skip is only counted (`skipped`) once the frame after it is
      TAIL_FRAMES frames old; FrameFit.gap is the gap as it looked when the
      frame arrived, and every frame is provisional while a gap is still in
      the tail.
      Latency of 3/4 of a period or more that outlasts the tail is taken
      for skips the same way (at 60 and 120 fps; this is the fallback for
      kernels that count twice per frame, above), and its frames, a little
      early for the grid point after the gap, each refit the line as their
      run's lowest and walk it down. Two checks catch it. Once ready, a
      frame that would take the latest frame's grid point or one before
      it, with no gap left in the tail to move back into, goes on the next
      one; if it is more than 4000/m + LATE_MARGIN_US + early_reset_us
      early for that, the fit restarts at it (frames taken for ones after a
      skip only came late, or the frame rate rose): taken for that grid
      point it would refit the line onto the wrong grid at once, and the
      frame after it would no longer look early. And for DROP_PROBATION_US
      after a skip leaves the tail (from the frame TAIL_FRAMES on), the
      frames are checked against the line from before the first gap in
      the tail as well, as by sequence after an unseen drop, and go out
      provisional, which catches a latency that fades out. (Simulated with
      one burst of 0.75-1.05 of a period for 70-200 ms on a settled fit at
      60 and 120 fps, ending at once or fading over 20-60 frames: no
      settled, non-provisional frame more than 100 us off, where before
      there were 4806-26,374, up to 16 ms off, for 58-81 s after it. On
      8.2 million frames with stalls and drops but no latency, neither
      check restarted the fit.) A latency that takes longer than
      DROP_PROBATION_US to fade out could still walk the line down after
      that (not seen in simulation; a burst of 3/4 of a period lasting
      late_reset_frames frames restarts the fit first, below).

    Either way FrameFit.fitted_us is at least 1 us after the previous
    frame's (a frame the line would put on or before it is moved, and
    counted in `bumped`; its residual stays >= 0, as the previous fitted
    time is at most the previous input, which is before this one).

    - Fit. History (index, t) over the last window_s, kept as
      BINS_PER_WINDOW runs of frames with each run's lowest frame. The
      slope is that of the lower convex hull of the runs' lowest frames
      over SLOPE_WINDOWS windows (a run's lowest frame is kept that long
      after the run leaves the window), read at the centre of that span;
      the line is then the one of that slope through the lowest frame in
      the window: of the lines below every frame of the window, the one
      highest at its centre (the linear-programming estimate of Moon,
      Skelly and Towsley, "Estimation and removal of clock skew from network
      delay measurements", 1999, with the slope taken over a longer span:
      see "How long a window" for why). Unlike a least-squares slope it is
      not tilted by the URB sawtooth, and it needs no outlier rejection,
      because only frames on the envelope matter. Runs start short and grow
      to window_s / BINS_PER_WINDOW, and a run whose slope has moved since
      it picked its lowest frame picks again (REPICK_US, see _refit). Ready
      once the window holds min_frames frames spanning min_span_s; until
      then the line has the period guess (the nominal one) through the
      lowest frame and the output is the input. A frame that becomes its
      run's lowest below the line refits it at once; otherwise the line is
      refitted once per run, and not while a frame in the tail may still
      move back. Every frame's fitted time is min(line, its own time), so
      its residual is >= 0.

    - Resets. The fit starts over, AT the frame that triggers it (index 0,
      not ready), when the frame time does not advance, more than
      max_gap_frames frames are missing, or, once ready, EARLY_RESET_FRAMES
      frames in a row are each more than early_reset_us early (the frame
      rate rose, or the mode changed; one frame is enough by sequence when
      it is more than _sequence_margin_us + early_reset_us early, see
      "Index, by sequence", and by time when it is more than
      4000/m + LATE_MARGIN_US + early_reset_us early for the grid point
      after the latest with no gap to move back into, or, within
      DROP_PROBATION_US of a skip, that early against the line from before
      it, see "Index, by time"). One early frame alone is not enough:
      when the URB phase wraps (below), one frame in three at 30 fps comes
      up to 1.33 ms below the line, and that is the envelope moving, not the
      camera. (A frame rate whose frames all share one URB phase -- 25 or
      50 fps against 4 ms URBs -- moves every frame down by up to 4 ms when
      the phase wraps; early_reset_us above 4000 keeps that from restarting
      the fit.) Early frames are not counted while a frame in the tail may
      still move back. A frame-rate DROP makes frames late, or (judged by time alone)
      skip grid points: such frames are counted up (by sequence only the
      late ones: a gap there is a frame the driver dropped), others counted
      down (never below 0), and late_reset_frames of them -- in a row, or as a
      lasting majority -- restart the fit at their mean interval * 1.05
      (GUESS_MARGIN: a guess above the true period cannot make a frame look
      like it skipped one, a guess below it can). So a camera that halves
      its frame rate in the dark (exposure_dynamic_framerate) is refitted at
      its new period instead of being reported as dropping every other
      frame. Other resets start again from the nominal period. reset(reason)
      starts over at the next frame (e.g. after the stream restarts).
      Latency over half a period (URB sawtooth included) that lasts
      late_reset_frames frames counts the same, by sequence as by time,
      and restarts the fit too: every simulated 200 ms burst of 0.5-0.75
      of a period at 120 fps (15 frames are 125 ms), none at 60 fps or
      slower, where 200 ms is 12 frames or fewer. Each costs fit_settled
      for a window or more, but no stamp: by sequence such frames keep
      their grid points. By sequence a falling rate makes the lateness
      grow and latency does not, but waiting for growth was tried and left
      out: at 120 fps the sawtooth spreads the frames over half a period,
      so a fall of a percent or two shows no growth until its frames are
      nearly a period late and pass for an unseen drop, again and again
      (simulated, waiting until the frames' mean interval grew by more
      than the sawtooth: 120 -> 119 fps gave 32 false drops in 30 s and no
      restart, 30 -> 29.8 fps 6; and at 120 fps a lasting step of 0.55 or
      0.65 of a period in the camera's frame timing never restarted it,
      leaving 700-1500 settled frames more than 1 ms off).

    How long a window: when the frame period is close to a multiple of
    1/m of the 4 ms URB (urb_phases: 30 fps: m = 3; 60 fps: 6; 120 fps: 12;
    25 and 50 fps: 1), the frames sample only m phases of the URB, and the
    least-delayed of them climbs through 4000/m us (1.33 ms at 30 fps) and
    drops back as the camera's crystal beats against the host's: a cycle
    of C = (4000/m) / (the frame rate's offset from that URB lock, ppm)
    seconds (33 s for a 30 fps camera 40 ppm off; urb_beat). The frames at
    the bottom of each cycle lie on the true line; between bottoms the
    least-delayed frames lie on the URB lock's own line. A hull holding
    two bottoms has the true slope; one holding a single bottom tilts
    toward the lock or away from it, and a line through a single window
    wanders by up to twice 4000/m us. So the slope comes from SLOPE_WINDOWS
    windows, which hold two bottoms once the fit has run 2C (if
    2C <= SLOPE_WINDOWS * window_s), and the intercept from the window,
    which holds a bottom whenever C <= window_s. With both, the fitted times
    sit within a few tens of us of the true line plus a constant (simulated:
    under 50 us at 30, 60 and 120 fps; test_timing.py): a 120 s window
    does this for a frame rate at least (4000/m) / 120 ppm from its URB
    lock (11 ppm at 30 fps, 5.6 at 60, 2.8 at 120, 33 at 25 or 50), after
    the first 2C. Closer to the lock (C > window_s), the stamps wander by
    up to (4000/m) * (1 - window_s / C) us while 2C fits the slope span,
    and by about 4000/m us (1.33 ms at 30 fps; simulated 1.42 ms at 3 ppm;
    at most (4000/m) * (1 + 1 / SLOPE_WINDOWS)) once not even that holds;
    while a fit has run less than 2C (or a window) they can wander by up
    to twice 4000/m. urb_wander gives these bounds, and
    stats() m, the offset from the lock and C, from the fitted period, for
    the node to warn with. FrameFit.settled is that verdict, (0.0, False),
    held for SETTLE_CONFIRM_S of frame time in a row, or, for a period that
    samples no URB lock, a slope spanning the window held as long; it drops
    when the verdict does, and with a restart. The hold is there because C
    comes from the hull, and a hull that holds one bottom estimates it
    short: simulated at 30 fps 10-18 ppm from the lock, the bare verdict
    said "held" for a second or two at the first 2C, up to 1.1 ms off,
    just before the hull took in the next bottom. (With slope_windows=1 the slope and the
    intercept come from one window, which then holds the fit only for
    C <= window_s / 2: 22 ppm at 30 fps for 120 s; closer, the stamps
    wandered by 1.5-2.5 ms in simulation.) Simulated at 30 fps after
    10 minutes, peak to peak: 15 ppm 20 us (one window: 1.8 ms), 8 ppm
    380 us (2.2 ms), 5 ppm 1.33 ms (2.4 ms). A slope over several windows
    costs a little when the crystals drift: a 40 ppm camera drifting
    2 ppm in 10 minutes 50 us (one window: 50-90 us), 5 ppm in 10 minutes
    up to 120 us (60 us). The default window_s is 10 s; 120 s (uvc_camera's
    default) is the better choice for a UVC camera.

    add() is O(1) for most frames (FrameFit.settled too: the URB beat is
    worked out at each refit): a refit (once per run, or when a frame
    sets a new low) is O(SLOPE_WINDOWS * BINS_PER_WINDOW) in Python, plus a
    numpy pass over the runs that pick again. A few microseconds per frame
    on average on an Apple M-series core (by time 3.5 us at 30 fps, 3.3 at
    120; by sequence 3.7 and 3.5).
    """

    def __init__(self, nominal_period_us, window_s=10.0, min_frames=30, min_span_s=1.0,
                 early_reset_us=1000, late_reset_us=None, late_reset_frames=15,
                 max_gap_frames=30, slope_windows=SLOPE_WINDOWS):
        self.nominal_period_us = _positive(nominal_period_us, "nominal_period_us")
        self.window_us = _positive(window_s, "window_s") * 1e6
        self.slope_windows = _positive(slope_windows, "slope_windows")
        if self.slope_windows < 1:
            raise ValueError("slope_windows must be >= 1 (the slope's span includes the window)")
        self.min_frames = int(min_frames)
        if self.min_frames < 2:
            raise ValueError("min_frames must be >= 2 (a line needs two frames)")
        self.min_span_us = float(min_span_s) * 1e6
        if not 0 <= self.min_span_us <= self.window_us:
            raise ValueError("min_span_s must be between 0 and window_s, or the fit is never ready")
        self.early_reset_us = float(early_reset_us)
        if not (self.early_reset_us >= 0 and math.isfinite(self.early_reset_us)):
            raise ValueError("early_reset_us must be >= 0")
        self.late_reset_us = (None if late_reset_us is None
                              else _positive(late_reset_us, "late_reset_us"))
        self.late_reset_frames = int(late_reset_frames)
        if self.late_reset_frames < 1:
            raise ValueError("late_reset_frames must be >= 1")
        self.max_gap_frames = int(max_gap_frames)
        if self.max_gap_frames < 0:
            raise ValueError("max_gap_frames must be >= 0")

        # Counts since construction.
        self.resets = 0            # fit restarts
        self.last_reset = ""       # why the latest one happened
        self.skipped = 0           # frames that never arrived
        # Frames that went out on a grid point found wrong later (all of
        # them provisional when they did): by time, placed after a gap and
        # moved back into it; by sequence, placed while a run of late
        # frames was open that turned out to follow an unseen drop.
        self.late_frames = 0
        self.frames = 0            # frames added
        self.provisional_frames = 0  # frames returned provisional
        # Of them: placed within DROP_PROBATION_US of an unseen drop (by
        # time: a skip), provisional for that alone or more.
        self.probation_frames = 0
        self.unseen_skips = 0      # of skipped: drops the frame sequence did not count
        self.sequence_ahead = 0    # frames the sequence put more than a quarter period too late
        self.bumped = 0            # fitted times moved to 1 us after the previous one
        self._sequence_trusted = True   # False once the sequence ran ahead too often
        self._pending_reason = ""  # reset(reason): reported by the next frame
        self._guess_us = self.nominal_period_us  # the period used until the fit is ready

        # The window's frames in two growing arrays, by absolute frame number
        # since the fit started (slot = number - _base): index and time
        # relative to the fit's first frame, both whole numbers.
        capacity = max(64, int(2 * self.window_us / self.nominal_period_us) + 8)
        self._xs = np.zeros(capacity, dtype=np.int64)
        self._ys = np.zeros(capacity, dtype=np.int64)
        self._clear()

    # -- state ----------------------------------------------------------------------------

    def _clear(self):
        self._origin = None        # the fit's first frame time, us (None: no fit running)
        self._base = 0             # absolute frame number of array slot 0
        self._head = 0             # absolute number of the oldest frame in the window
        self._next = 0             # absolute number the next frame gets
        self._sum_x = 0            # sum of the window's indices (for its centre)
        # Runs of frames: [first, last, x, y, slope, length]: the absolute
        # numbers of the run's first and last frame, its lowest frame (lowest
        # in t - slope * index, the slope when the run began), its full length.
        self._bins = deque()
        self._bin_frames = max(2, int(round(
            self.window_us / BINS_PER_WINDOW / self._guess_us)))
        # The lowest frames (x, y) of runs that have left the window, kept
        # for the slope until slope_windows windows old.
        self._retired = deque()
        # The latest frames: [absolute number, gap before it, moved back yet]
        self._tail = deque()
        self._tail_gaps = 0
        self._refit_due = False
        self._last_x = 0
        self._last_t = None
        self._a = 0.0              # line: t - origin = a + b * index
        self._b = self._guess_us
        self._fitted = False       # the line is the envelope fit (else: the guess)
        self._ready = False
        self._early = 0            # frames in a row more than early_reset_us early
        self._off_grid = 0         # late / after-a-gap frames, counted up and down
        self._recent = deque(maxlen=self.late_reset_frames + 1)
        self._last_fitted = None   # the latest frame's fitted time (strictly increasing)
        # The sequence: the latest frame's (None: placing by time), frames
        # it ran ahead in this fit, and the frames of the run of frames at
        # least LATE_FRACTION of a period late since it began, as (absolute
        # number, lateness us), up to RUN_KEEP * drop_confirm_frames of them.
        self._last_seq = None
        self._by_sequence = False
        self._ahead = 0
        self._run = deque()
        # The line an unseen drop (by time: a skip) was found on: (a, b,
        # y then, until, slope error us/us), for DROP_PROBATION_US after it
        # (None: none). By time, the line from before the first gap still
        # in the tail, as (a, b, y then, slope error us/us).
        self._probation = None
        self._gap_line = None
        # Settled: urb_beat of the fitted period (None: no URB lock), the
        # frame time (us since the origin) since which urb_wander has said
        # the fit holds (None: it does not), and whether that is long enough.
        self._beat = None
        self._held_since = None
        self._settled = False

    @property
    def ready(self):
        return self._ready and self._fitted

    @property
    def period_us(self):
        """The fit's period, or the one used until it is ready."""
        return self._b if self._fitted else self._guess_us

    def reset(self, reason):
        """Start over at the next frame, which reports `reason`."""
        self.skipped += self._tail_gaps
        self.resets += 1
        self.last_reset = self._pending_reason = str(reason)
        self._guess_us = self.nominal_period_us
        self._clear()

    def _restart(self, t, reason, guess_us=None, seq=None):
        self.skipped += self._tail_gaps
        self.resets += 1
        self.last_reset = reason
        self._guess_us = self.nominal_period_us if guess_us is None else guess_us
        self._clear()
        return self._begin(t, reason, seq)

    def _begin(self, t, reason, seq=None):
        self._origin = t
        self._last_seq = seq
        self._by_sequence = seq is not None
        self._recent.append(t)
        self._commit(0, 0, t, 0, 0.0)
        self._last_fitted = t
        return FrameFit(index=0, gap=0, fitted_us=t, residual_us=0, ready=False,
                        period_us=self._guess_us, reset=reason)

    # -- frames ------------------------------------------------------------------------------

    def add(self, t_us, sequence=None):
        """Place one frame (its time on a free-running clock, integer us,
        and the driver's frame sequence number, if the source has one) and
        return its FrameFit."""
        t = int(t_us)
        self.frames += 1
        seq = (int(sequence) % SEQUENCE_MODULO
               if sequence is not None and self._sequence_trusted else None)
        if self._origin is None:
            reason, self._pending_reason = self._pending_reason, ""
            return self._begin(t, reason, seq)

        dt = t - self._last_t
        if dt < 0:
            return self._restart(t, "frame time went backwards by %d us" % -dt, seq=seq)
        if dt == 0:
            return self._restart(t, "frame time did not advance", seq=seq)
        step = None
        if seq is not None and self._last_seq is not None:
            step = (seq - self._last_seq) % SEQUENCE_MODULO
            if step == 0 or step >= SEQUENCE_MODULO // 2:
                return self._restart(t, "frame sequence went from %d to %d" % (
                    self._last_seq, seq), seq=seq)

        y = t - self._origin
        a, b = self._a, self._b
        # By time: the latest grid point this frame is at most a quarter period early for.
        x = math.floor((y - a) / b + INDEX_TOLERANCE)
        ahead = False
        if step is not None:
            if step > 1 and x < self._last_x + step:
                # The count ran ahead of the frames (see the class docstring).
                self.sequence_ahead += 1
                self._ahead += 1
                if self._ahead >= SEQUENCE_AHEAD_LIMIT:
                    self._sequence_trusted = False
                    return self._restart(
                        t, "the frame sequence ran ahead of the frame times %d times: "
                           "placing frames by time from now on" % self._ahead)
                ahead = True
                x = max(x, self._last_x + 1)
            else:
                x = self._last_x + step
        elif x <= self._last_x:
            # On or before the latest frame's grid point: either that frame
            # (and maybe some before it) came late enough to be taken for
            # one after a skip, or this one is early.
            need = self._last_x - x + 1
            if need <= self._tail_gaps:
                self._move_back(need)
            else:
                x = self._last_x + 1
                early = a + b * x - y
                if (self.ready and early > self.early_reset_us
                        and early > self._late_margin_us(b) + self.early_reset_us):
                    # No gap left to move back into, and earlier for the
                    # grid point after the latest than any frame of it can
                    # be: frames taken for ones after a skip only came late,
                    # or the frame rate rose. As its run's lowest it would
                    # refit the line onto the wrong grid at once (and the
                    # next frame would not look early); restart instead.
                    return self._restart(
                        t, "a frame %d us early for the grid point after the latest: frames "
                           "taken for ones after a skip only came late, or the frame rate or "
                           "mode changed" % round(early), seq=seq)
        elif x > self._last_x + 1 and self.ready and y < a + b * x - self._late_margin_us(b):
            # After a gap, but earlier for this grid point than any frame of
            # it can be: the frame before it, over 3/4 of a period late.
            x -= 1
        gap = x - self._last_x - 1
        if gap > self.max_gap_frames:
            self.skipped += gap
            return self._restart(t, "gap of %d frames" % gap, seq=seq)

        residual = y - (a + b * x)
        open_run = False
        if self._probation is not None and y > self._probation[3]:
            self._probation = None
        if step is None and self._probation is not None and not self._tail_gaps:
            # By time, within DROP_PROBATION_US of a skip, against the line
            # from before it too: latency of 3/4 of a period or more that
            # outlasts the tail is taken for a skip, and its frames, each
            # its run's lowest, walk the line down onto the wrong grid.
            # (Not while a gap is in the tail: this frame may be one of a
            # stall's burst that has yet to move back.)
            a0, b0, y0, _, drift = self._probation
            early = a0 + b0 * x - y - drift * (y - y0)
            if (self.ready and early > self.early_reset_us
                    and early > self._late_margin_us(b) + self.early_reset_us):
                return self._restart(
                    t, "a frame %d us early for its grid point on the line from before a "
                       "skip: frames taken for ones after a skip only came late, or the "
                       "frame rate or mode changed" % round(early), seq=seq)
        if step is None and gap > 0 and self._gap_line is None:
            self._gap_line = (a, b, y, self._drift_per_us(b))
        if step is not None and not ahead:
            residual, open_run, restart = self._late_run(gap, residual, a, b, y)
            if restart:
                return self._restart(t, restart, seq=seq)
            x = self._last_x + step
            early = -residual
            if self._probation is not None:
                # Within DROP_PROBATION_US of an unseen drop, against the
                # line it was found on too: a latency that fades out slowly
                # would otherwise pull the line down a frame at a time.
                a0, b0, y0, _, drift = self._probation
                early = max(early, a0 + b0 * x - y - drift * (y - y0))
            # (early_reset_us alone first: it spares nearly every frame the
            # margin's URB lookup.)
            if (self.ready and early > self.early_reset_us
                    and early > self._sequence_margin_us(b) + self.early_reset_us):
                # Earlier than any frame of its grid point can come (see
                # "Index, by sequence"): restart before this frame, as its
                # run's lowest, refits the line onto a wrong grid.
                return self._restart(
                    t, "a frame %d us early for the grid point its sequence gives: the frame "
                       "rate or mode changed, or frames taken for ones after an unseen drop "
                       "only came late" % round(early), seq=seq)
        # Early counts only while every frame in the tail is settled: with a
        # gap there this frame may be one that came late and will move back.
        if self.ready and residual < -self.early_reset_us and not self._tail_gaps:
            self._early += 1
            if self._early >= EARLY_RESET_FRAMES:
                return self._restart(t, "%d frames in a row more than %d us early "
                                        "(%d us): the frame rate or mode changed" % (
                                            EARLY_RESET_FRAMES, self.early_reset_us,
                                            round(-residual)), seq=seq)
        else:
            self._early = 0

        late_limit = self.late_reset_us if self.late_reset_us is not None else b / 2
        if residual > late_limit or (step is None and gap > 0):
            self._off_grid += 1
        elif self._off_grid:
            self._off_grid -= 1
        self._recent.append(t)
        if self._off_grid >= self.late_reset_frames:
            intervals = len(self._recent) - 1
            guess = (GUESS_MARGIN * (self._recent[-1] - self._recent[0]) / intervals
                     if intervals else None)
            return self._restart(
                t, "%d frames late or after a gap: the frame rate changed (now about %.0f us)" % (
                    self.late_reset_frames, guess / GUESS_MARGIN if guess else b),
                guess_us=guess, seq=seq)

        self._last_seq = seq
        self._by_sequence = step is not None
        self._commit(x, y, t, gap, residual, final=step is not None)
        provisional = (open_run or ahead) if step is not None else self._tail_gaps > 0
        if self._probation is not None:
            # Within DROP_PROBATION_US of an unseen drop (by time: a skip),
            # latency that came to whole periods looks the same until it
            # ends, and then every frame since was a period off.
            self.probation_frames += 1
            provisional = True
        if provisional:
            self.provisional_frames += 1
        ready = self.ready
        fitted = min(self._origin + round(self._a + self._b * x), t) if ready else t
        if fitted <= self._last_fitted:
            fitted = self._last_fitted + 1
            self.bumped += 1
        self._last_fitted = fitted
        self._update_settled(y)
        return FrameFit(index=x, gap=gap, fitted_us=fitted, residual_us=t - fitted if ready else 0,
                        ready=ready, period_us=self.period_us, reset="", provisional=provisional,
                        settled=self._settled)

    def drop_confirm_frames(self, period_us=None):
        """How many late frames in a row (by sequence) are an unseen drop:
        DROP_CONFIRM_FRAMES, and at least DROP_CONFIRM_US of frames."""
        period = self._b if period_us is None else float(period_us)
        return max(DROP_CONFIRM_FRAMES, int(math.ceil(DROP_CONFIRM_US / period)))

    @staticmethod
    def steady_us(period_us):
        """How much the lateness of the frames after an unseen drop may
        vary: the URB sawtooth (URB_US) and interrupt delay
        (LATE_MARGIN_US), or half a period if that is more. A frame rate
        that dropped makes each frame later than the one before by the
        period's growth instead, and a frame of a stall burst is a period
        or more later than the frames after the burst."""
        return max(float(period_us) / 2.0, URB_US + LATE_MARGIN_US)

    def _late_run(self, gap, residual, a, b, y):
        """By sequence: follow the run of frames at least LATE_FRACTION of
        a period after their grid points, and move its frames on past an
        unseen drop once the run shows one (the class docstring, "Index,
        by sequence"). (a, b) is the line the residual is from, y this
        frame's time (us since the origin). Returns (this frame's residual,
        whether it is in a run still open, a restart reason or "")."""
        run = self._run
        if residual < LATE_FRACTION * b:
            run.clear()
            return residual, False, ""
        frames = self.drop_confirm_frames(b)
        run.append((self._next, residual))
        if len(run) > RUN_KEEP * frames:
            run.popleft()
        if len(run) < frames:
            return residual, True, ""
        steady = self.steady_us(b)
        least = min(late for _, late in islice(run, len(run) - frames, None))
        if residual - least >= steady:
            # A stall's frame (or the burst behind it), which the frames
            # after the burst show, or a frame rate that fell.
            return residual, True, ""
        # Lateness only ever adds, so the drop is the latest whole number
        # of periods the least late frame is at most a quarter period
        # early for (as the index by time): never below the envelope.
        shift = max(1, math.floor(least / b + INDEX_TOLERANCE))
        # How far below the line a frame of its grid point can come: the
        # URB phase wrap, or for a settled line SETTLED_BELOW_US, which keeps
        # latency a little short of whole periods from passing for a drop.
        # A run that late can be latency only while it fits uvcvideo's
        # queued URBs; past that (at 30 fps, every run) the wide allowance
        # costs nothing, and spares a drop under a fast-drifting crystal.
        below = self._sequence_margin_us(b)
        if self._settled and shift * b - below < URB_QUEUE_US:
            below = SETTLED_BELOW_US
        floor_us = shift * b - below
        if least < floor_us:
            # Not whole periods late: latency, which ends by itself. (The
            # count of frames after the drop below holds every one of them
            # to floor_us as well; this is the quick way out.)
            return residual, True, ""
        # The frames after the drop: back from this one while they are as
        # late as that, then on past a stall burst from before the drop;
        # drop_confirm_frames of them.
        start = len(run) - 1
        while start and run[start - 1][1] >= floor_us:
            start -= 1
        while run[start][1] - least >= steady:
            start += 1
        # A leading frame that, moved on, would sit below the line and below
        # every frame after it (less late than whole periods, and than each
        # of them) may be one held back just short of them before the
        # drop: moved, it would be the lowest frame there and pull the line
        # down for as long as it stays in the window. Left in place, a
        # frame from after the drop sits a period above the line, where it
        # cannot move it (late_frames misses it), and the drop is confirmed
        # a frame later. (Not every frame short of whole periods: a young
        # line can sit above every frame after a drop by more than their
        # delivery delay, and the drop would never be confirmed.)
        while (start < len(run) - 1 and run[start][1] < shift * b
               and run[start][1] < min(late for _, late in islice(run, start + 1, None))):
            start += 1
        if len(run) - start < frames:
            return residual, True, ""
        if shift > self.max_gap_frames:
            self.skipped += gap + shift
            return residual, False, "gap of %d frames the frame sequence did not count" % shift
        # Before them, frames fewer whole periods late (at least one) came
        # after an earlier drop the run had not confirmed yet: each drop
        # adds a period, where a stall burst's frames are less late one
        # after another. Those move by their own number of periods, but
        # not one that would then sit below the line and below every frame
        # after it, moved (the rule above): before a drop of two frames or
        # more, a frame held back just short of a period looks like the
        # last one after an earlier drop of one.
        steps = [(run[start][0], shift)]
        level = shift - 1
        lowest = min(late for _, late in islice(run, start, None)) - shift * b
        while start:
            late = run[start - 1][1]
            periods = math.floor(late / b + INDEX_TOLERANCE)
            if not 1 <= periods <= level or late < periods * b - below:
                break
            moved = late - periods * b
            if moved < 0 and moved < lowest:
                break
            lowest = min(lowest, moved)
            start -= 1
            level = periods
            if periods == steps[0][1]:
                steps[0] = (run[start][0], periods)
            else:
                steps.insert(0, (run[start][0], periods))
        # Those but this one went out on grid points too early.
        self.late_frames += self._next - steps[0][0]
        self.skipped += shift
        self.unseen_skips += shift
        self._shift_run(steps)
        self._probation = (a, b, y, y + DROP_PROBATION_US, self._drift_per_us(b))
        residual -= shift * b
        run.clear()
        if residual >= LATE_FRACTION * b:
            run.append((self._next, residual))
        return residual, bool(run), ""

    def _drift_per_us(self, period_us):
        """How far the current line's slope may be off, us per us, for the
        probation after an unseen drop or a skip: its envelope is uncertain
        by up to the URB step (4000/m us) at either end of the span it was
        drawn from (simulated just after the fit is ready: a slope up to
        about 1000 ppm off, at 15 fps)."""
        span = self._span_us()
        return 2.0 * self._urb_step_us(period_us) / span if span > 0 else math.inf

    @staticmethod
    def _late_margin_us(period_us):
        """How far below the line a frame of a grid point can come: the
        URB phase wrap's 4000/m us (m from the fitted period; 4000/12 when
        there is no such lock), plus LATE_MARGIN_US for noise and wander."""
        m = urb_phases(period_us) or MAX_URB_PHASES
        return URB_US / m + LATE_MARGIN_US

    def _urb_step_us(self, period_us):
        """By sequence, the URB phase wrap's 4000/m us: m from the fitted
        period, or, when that samples no URB lock, from the period guess
        (the nominal one, unless a late reset re-estimated it), 4000/12
        when neither does. (A young fit's slope can be off by a part per
        thousand, enough to miss the lock: simulated, in 0.1 % of the
        frames of the first 30 s at 120 fps, up to 3 % at 15 fps; the
        index by time keeps _late_margin_us as it was.)"""
        m = urb_phases(period_us) or urb_phases(self._guess_us) or MAX_URB_PHASES
        return URB_US / m

    def _sequence_margin_us(self, period_us):
        """By sequence, how far below the line a frame of a grid point can
        come: _urb_step_us plus LATE_MARGIN_US."""
        return self._urb_step_us(period_us) + LATE_MARGIN_US

    def _commit(self, x, y, t, gap, residual, final=False):
        """Add a placed frame to the history and refit when that can change
        the line. final: its gap is certain (counted the frame sequence),
        so it is counted now and never moved back into."""
        number = self._next
        self._append(x, y)
        if final:
            self.skipped += gap
            gap = 0
        self._tail.append([number, gap, False])
        self._tail_gaps += gap
        if len(self._tail) > TAIL_FRAMES:
            self._confirm_oldest()
        self._last_x, self._last_t = x, t
        self._prune(y)

        lowest = False
        run = self._bins[-1] if self._bins else None
        if run is not None and number - run[0] < run[5]:
            run[1] = number
            if y - run[4] * x < run[3] - run[4] * run[2]:
                run[2], run[3] = x, y
                lowest = True
            closed = False
        else:
            # Runs start short and grow to their full length, so a fit that
            # has just become ready already has a few of them to draw a line through.
            length = max(2, min(self._bin_frames, (number + 1) // 16))
            self._bins.append([number, number, x, y, self._b, length])
            lowest = True
            closed = run is not None

        count = self._next - self._head
        span = y - int(self._ys[self._head - self._base])
        self._ready = count >= self.min_frames and span >= self.min_span_us
        if not self._fitted:
            # Until ready: the guessed period through the lowest frame so far.
            self._a = min(self._a, y - self._b * x)
            if self._ready and not self._tail_gaps:
                self._first_fit()
        elif closed or self._refit_due or (lowest and residual < 0):
            if self._tail_gaps:
                # A frame in the tail may yet move back: refit once it is settled.
                self._refit_due = True
            else:
                self._refit()

    def _append(self, x, y):
        slot = self._next - self._base
        if slot == len(self._xs):
            live = self._next - self._head
            start = self._head - self._base
            if live <= len(self._xs) // 2:
                # Slide the window back to the start (once per window's worth of frames).
                self._xs[:live] = self._xs[start:slot]
                self._ys[:live] = self._ys[start:slot]
            else:
                xs = np.zeros(2 * len(self._xs), dtype=np.int64)
                ys = np.zeros(2 * len(self._ys), dtype=np.int64)
                xs[:live] = self._xs[start:slot]
                ys[:live] = self._ys[start:slot]
                self._xs, self._ys = xs, ys
            self._base = self._head
            slot = live
        self._xs[slot] = x
        self._ys[slot] = y
        self._next += 1
        self._sum_x += x

    def _prune(self, y):
        oldest = y - self.window_us
        while self._next - self._head > 1 and self._ys[self._head - self._base] < oldest:
            self._sum_x -= int(self._xs[self._head - self._base])
            self._head += 1
        while self._tail and self._tail[0][0] < self._head:
            self._confirm_oldest()
        while len(self._bins) > 1 and self._bins[0][1] < self._head:
            run = self._bins.popleft()
            self._retired.append((run[2], run[3]))
        horizon = y - self.slope_windows * self.window_us
        while self._retired and self._retired[0][1] < horizon:
            self._retired.popleft()

    def _confirm_oldest(self):
        """The oldest tail frame can no longer move: its gap was a skip.
        By time that starts the probation (DROP_PROBATION_US from the
        latest frame) against the line from before the skip."""
        _, gap, _ = self._tail.popleft()
        self._tail_gaps -= gap
        self.skipped += gap
        if gap and self._gap_line is not None:
            until = int(self._ys[self._next - 1 - self._base]) + DROP_PROBATION_US
            if self._probation is None:
                a0, b0, y0, drift = self._gap_line
                self._probation = (a0, b0, y0, until, drift)
            else:
                self._probation = self._probation[:3] + (until,) + self._probation[4:]
            if not self._tail_gaps:
                self._gap_line = None

    def _move_back(self, need):
        """Move the latest frames `need` grid points back into the gaps
        before them, the latest first."""
        remaining = need
        first = self._next
        for entry in reversed(self._tail):
            first = entry[0]
            self._xs[first - self._base] -= remaining
            self._sum_x -= remaining
            if not entry[2]:
                # Already published on the grid point it leaves.
                entry[2] = True
                self.late_frames += 1
            take = min(entry[1], remaining)
            entry[1] -= take
            self._tail_gaps -= take
            remaining -= take
            if not remaining:
                break
        self._last_x -= need
        if not self._tail_gaps:
            self._gap_line = None       # no skip after all
        self._moved(first)

    def _shift_run(self, steps):
        """By sequence: steps is [(first, shift), ...], first (absolute
        frame number) and shift increasing. Move the frames from each
        first on (all placed already) to `shift` grid points later than
        their sequence put them: the camera dropped that many frames before
        them, which its count did not see."""
        hi = self._next - self._base
        done = 0
        for first, shift in steps:
            lo = max(first, self._head) - self._base
            if hi > lo:
                self._xs[lo:hi] += shift - done
                self._sum_x += (shift - done) * (hi - lo)
            done = shift
        self._last_x += done
        self._moved(max(steps[0][0], self._head))

    def _moved(self, first):
        """Frames from absolute number `first` on changed index: the runs
        holding them pick their lowest frame again, and the line follows."""
        for run in reversed(self._bins):
            if run[1] < first:
                break
            self._lowest_again(run)
        if self._fitted:
            self._refit_due = True
        else:
            lo, hi = self._head - self._base, self._next - self._base
            self._a = float(np.min(self._ys[lo:hi] - self._b * self._xs[lo:hi]))

    def _update_settled(self, y):
        """FrameFit.settled after the frame at y (us since the origin): O(1),
        from the URB beat of the latest refit and the slope's span."""
        held = False
        if self.ready:
            span_s = self._span_us() / 1e6
            window_s = self.window_us / 1e6
            if self._beat is None:
                held = span_s >= 0.99 * window_s
            else:
                held = urb_wander(self._beat[0], self._beat[2], window_s, span_s,
                                  self.slope_windows) == (0.0, False)
        if not held:
            self._held_since = None
            self._settled = False
            return
        if self._held_since is None:
            self._held_since = y
        self._settled = y - self._held_since >= SETTLE_CONFIRM_S * 1e6

    @property
    def settled(self):
        """The latest frame's FrameFit.settled."""
        return self._settled

    @property
    def index_source(self):
        """How the latest frame was placed: "sequence" or "time"."""
        return "sequence" if self._by_sequence else "time"

    @property
    def sequence_trusted(self):
        """False once the sequence ran ahead of the frame times
        SEQUENCE_AHEAD_LIMIT times in one fit: ignored from then on."""
        return self._sequence_trusted

    def _lowest_again(self, run, slope=None):
        """Find a run's lowest frame again (its frames moved, or the slope changed)."""
        if slope is not None:
            run[4] = slope
        lo = max(run[0], self._head) - self._base
        hi = run[1] + 1 - self._base
        xs, ys = self._xs[lo:hi], self._ys[lo:hi]
        i = int(np.argmin(ys - run[4] * xs))
        run[2], run[3] = int(xs[i]), int(ys[i])

    def _first_fit(self):
        # The runs' lowest frames were picked against the guessed period;
        # _refit picks them again against the fitted one.
        self._refit()
        self._fitted = True

    def _refit(self):
        """The envelope line through the runs' lowest frames.

        A run's lowest frame is the lowest in t - slope * index for the slope
        when the run began. Before the fit has seen a whole cycle of the URB
        phase that slope can be tens of ppm off, which across a run of a
        few seconds picks a frame up to ~100 us above the run's true lowest
        and tilts the line through it; so the runs whose slope has moved by
        more than REPICK_US across their length pick again, and the line is
        drawn again through the new picks."""
        a, b = self._line(self._b)
        stale = [run for run in self._bins
                 if abs(b - run[4]) * (run[1] - run[0] + 1) > REPICK_US]
        if stale:
            for run in stale:
                self._lowest_again(run, b)
            a, b = self._line(b)
        self._a, self._b = a, b
        self._beat = urb_beat(b)
        self._refit_due = False

    def _line(self, slope):
        """(a, b): the slope of the lower hull over the retired runs and the
        window's, at the centre of their span; the intercept of the line of
        that slope through the window's lowest frame. With nothing retired
        yet, the window's hull edge above its own centre (the same line)."""
        window = [(run[2], run[3]) for run in self._bins]
        if not self._retired:
            centre = self._sum_x / (self._next - self._head)
            return _envelope_line(window, centre, slope)
        # x strictly increasing: a retired frame the tail moved back into
        # the window's range (a window shorter than the tail) is left out.
        first = window[0][0]
        points = [p for p in self._retired if p[0] < first]
        points.extend(window)
        _, b = _envelope_line(points, (points[0][0] + self._last_x) / 2.0, slope)
        return min(y - b * x for x, y in window), b

    def _span_us(self):
        """How long the slope's frames span: the oldest retired run's lowest
        frame (or the window's oldest frame) to the latest frame."""
        if self._origin is None or self._next == self._head:
            return 0.0
        latest = int(self._ys[self._next - 1 - self._base])
        oldest = (self._retired[0][1] if self._retired
                  else int(self._ys[self._head - self._base]))
        return float(latest - oldest)

    def stats(self):
        """The fit's state for diagnostics. Residuals are against the current
        line over the window (0 = on the lower envelope); None while not ready.

        urb_*: the frame period against uvcvideo's URB (urb_beat): the
        phases m (from the period in use), and from the fitted period its
        offset from the URB lock (ppm, > 0 = frames faster than the lock)
        and the cycle of the least-delayed URB phase, s (inf on the lock
        itself). The fit holds the true line once its slope has spanned two
        cycles and a window (slope_span_s), if one cycle fits in the window:
        urb_wander says how far from it the stamps may be until then, and
        when it never does (see the class docstring); settled is the latest
        frame's FrameFit.settled, held_s how long the verdict behind it has
        held (None: it does not). late_frames: frames that went out on a
        grid point found wrong later (see the class docstring);
        provisional_frames: frames that went out provisional, of them
        probation_frames placed within DROP_PROBATION_US of an unseen drop
        (by time, of a skip), and on_probation whether the latest frame
        was; unseen_skips: the part of skipped the frame sequence did not
        count;
        sequence_ahead: frames placed by time because the sequence put
        them too late; bumped: fitted times moved to 1 us after the
        previous frame's; index_source: how the latest frame was placed
        ("sequence" or "time"), sequence_trusted: False once the sequence
        ran ahead too often."""
        count = self._next - self._head if self._origin is not None else 0
        lo, hi = self._head - self._base, self._next - self._base
        xs, ys = self._xs[lo:hi], self._ys[lo:hi]
        ready = self.ready
        held_s = None
        if self._held_since is not None and count:
            held_s = float(ys[-1] - self._held_since) / 1e6
        out = {
            "ready": ready,
            "settled": self._settled,
            "held_s": held_s,
            "frames": count,
            "span_s": float(ys[-1] - ys[0]) / 1e6 if count else 0.0,
            "slope_span_s": self._span_us() / 1e6,
            "period_us": self.period_us,
            "nominal_period_us": self.nominal_period_us,
            # Frame RATE against nominal: > 0 = the camera's frames come faster.
            "rate_ppm": None,
            "urb_phases": urb_phases(self.period_us),
            "urb_lock_ppm": None,
            "urb_cycle_s": None,
            "residual_p50_us": None,
            "residual_p95_us": None,
            "residual_max_us": None,
            "resets": self.resets,
            "last_reset": self.last_reset,
            "skipped": self.skipped,
            "late_frames": self.late_frames,
            "provisional_frames": self.provisional_frames,
            "probation_frames": self.probation_frames,
            "on_probation": self._probation is not None,
            "unseen_skips": self.unseen_skips,
            "sequence_ahead": self.sequence_ahead,
            "bumped": self.bumped,
            "index_source": self.index_source,
            "sequence_trusted": self._sequence_trusted,
        }
        if ready and count:
            residuals = ys - (self._a + self._b * xs)
            p50, p95 = np.percentile(residuals, [50, 95])
            out.update(rate_ppm=(self.nominal_period_us / self._b - 1.0) * 1e6,
                       residual_p50_us=float(p50), residual_p95_us=float(p95),
                       residual_max_us=float(residuals.max()))
            beat = urb_beat(self._b)
            if beat is not None:
                out.update(urb_phases=beat[0], urb_lock_ppm=beat[1], urb_cycle_s=beat[2])
        return out


def _envelope_line(points, centre, slope):
    """The line below every point that is highest at x = centre: the edge of
    the points' lower convex hull above the centre, as (a, b) of y = a + b x.
    points: (x, y) integers, x strictly increasing. One point (or one hull
    vertex) keeps `slope` through it."""
    hull = []
    for p in points:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            # Exact integer cross product: drop the middle point when it is
            # on or above the segment from the one before to p.
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    if len(hull) < 2:
        x0, y0 = hull[0]
        return y0 - slope * x0, slope
    i = 1
    while i < len(hull) - 1 and hull[i][0] < centre:
        i += 1
    (x1, y1), (x2, y2) = hull[i - 1], hull[i]
    b = (y2 - y1) / (x2 - x1)
    return y1 - b * x1, b


def _positive(value, name):
    number = float(value)
    if not (number > 0 and math.isfinite(number)):
        raise ValueError("%s must be a positive number, not %r" % (name, value))
    return number


# -- the URB lock ---------------------------------------------------------------------------

def urb_phases(period_us):
    """m: the fewest frames (1..MAX_URB_PHASES) that span a whole number of
    4 ms URBs, to within URB_LOCK_TOLERANCE of one (30 fps: 3, 60: 6,
    120: 12, 25 and 50: 1, 15: 3); None when no m up to MAX_URB_PHASES
    does. Such frames sample only m phases of the URB, URB_US / m apart."""
    period = float(period_us)
    if not (period > 0 and math.isfinite(period)):
        return None
    for m in range(1, MAX_URB_PHASES + 1):
        urbs = period * m / URB_US
        if abs(urbs - round(urbs)) < URB_LOCK_TOLERANCE:
            return m
    return None


def urb_beat(period_us):
    """How a frame period beats against the URB: (m, offset_ppm, cycle_s),
    or None when it samples more than MAX_URB_PHASES phases.

    The lock is the period of m frames per whole number of URBs; offset_ppm
    is the frame rate's offset from it (> 0 = faster), and cycle_s how long
    the least-delayed phase takes to climb through URB_US / m us and drop
    back: (URB_US / m) / |offset_ppm| seconds (inf on the lock itself)."""
    m = urb_phases(period_us)
    if m is None:
        return None
    period = float(period_us)
    lock = round(period * m / URB_US) * URB_US / m
    beat_us = lock - period                        # per frame; > 0 = frames come early
    offset_ppm = beat_us / period * 1e6
    cycle_s = (URB_US / m) / abs(beat_us) * period / 1e6 if beat_us else math.inf
    return m, offset_ppm, cycle_s


def urb_wander(m, cycle_s, window_s, span_s, slope_windows=SLOPE_WINDOWS):
    """(wander_us, settling): how far a FrameClock's fitted times may still
    be from the true line plus a constant because the frames sample only m
    phases of the URB, cycling every cycle_s (urb_beat), with a window of
    window_s whose slope has so far spanned span_s (stats()["slope_span_s"]).

    (0.0, False) once it holds the true line: one cycle fits the window and
    the slope's span holds two. While the span is still short of that (or
    of the whole slope span, if two cycles never fit), or of one window,
    the fit is settling: up to twice 4000/m. (The window, because a hull
    that holds a single bottom tilts away from the lock, which shortens
    the cycle as estimated from its slope: in simulation, settling at 2C
    alone said "held" while the stamps were still 1-3 ms off in 0.2 % of
    the seconds judged, after a window as well in 0.04 %, all of them
    within seconds of the 2C mark.) After that, a cycle longer than the
    window leaves (4000/m) * (1 - window_s / cycle_s) when two still fit
    the slope span, and up to (4000/m) * (1 + 1 / slope_windows) when they
    do not (the slope may tilt as far as toward the lock, and the line is
    read up to a window from where the tilt is pinned; simulated at 30 fps:
    1.42 ms at 3 ppm with 4 windows, 2.5 ms with 1). The class docstring
    has why."""
    step = URB_US / m
    window = float(window_s)
    cycle = float(cycle_s)
    horizon = slope_windows * window
    # (1 % short of it is enough: a full window spans one period less.)
    if span_s < 0.99 * max(window, min(2.0 * cycle, horizon)):
        return 2.0 * step, True
    if 2.0 * cycle > horizon:
        return step * (1.0 + window / horizon), False
    if cycle > window:
        return step * (1.0 - window / cycle), False
    return 0.0, False


# -- the stamp ------------------------------------------------------------------------------

def frame_stamp_us(fitted_real_us, delay_us, exposure_us):
    """T = F - delay_us - exposure_us / 2, to the nearest microsecond: the
    middle row's mid-exposure instant from the fitted driver stamp F
    (realtime, integer us). delay_us may be negative (see the module
    docstring); the exposure may not."""
    exposure = float(exposure_us)
    if exposure < 0:
        raise ValueError("exposure_us must be >= 0, not %r" % exposure_us)
    correction = float(delay_us) + exposure / 2.0
    if not math.isfinite(correction):
        raise ValueError("delay_us %r and exposure_us %r give no stamp" % (delay_us, exposure_us))
    return int(fitted_real_us) - round(correction)


def row_time_us(readout_us, height):
    """Microseconds from one row's readout to the next, from the first-to-last
    readout span; 0.0 when that is unknown (readout_us <= 0) or there is only
    one row."""
    readout = float(readout_us)
    height = int(height)
    if not (readout > 0 and math.isfinite(readout)) or height < 2:
        return 0.0
    return readout / (height - 1)


def row_stamp_us(stamp_us, row, height, readout_us):
    """When row `row` (0 = the first read out) was mid-exposure, given the
    frame's stamp (its middle row's): float us on the stamp's clock. Every
    row gets the frame's stamp when the readout span is unknown."""
    return stamp_us + (row - (int(height) - 1) / 2.0) * row_time_us(readout_us, height)

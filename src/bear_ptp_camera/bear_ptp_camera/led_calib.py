"""Node camera_led_calib: the camera's delay and row time from an LED's edges.

The edges come from led_sync (a Pi GPIO line blinking the LED, stamped on
the camera host's clock: the calibration of delay_us), or from a touch
sensor that lights the LED and is wired to a Pico's GP27 (report 0x83,
stamped on the IMUs' clock: the end-to-end check, "Which clock" below).

Point the camera at the LED (close enough that it lights a good part of the
view: the analysis normalises row by row, so it need not fill it), fix the
exposure (auto exposure changes the very term the stamp subtracts), run
led_sync and this node, and read the log: once the camera's frame-period
fit has settled (FrameTiming.fit_settled: 130 s or more after the camera
starts, see below) and min_edges usable edges after that, it says what to
put in camera.yaml as uvc_camera's delay_us and readout_us (the parameters
are read-only: the camera node takes them at its next start), and how late
the stamps it publishes now are. led_analysis has the method; this node
only feeds it.

What it listens to
------------------
image_topic + "/compressed" (CompressedImage, best effort: it hears a
reliable publisher too), timing_topic (FrameTiming, reliable) and
edges_topic (one SensorSample per edge, reliable, edges_qos_depth deep).
edge_stream "" takes every SensorSample on edges_topic as an edge (led_sync's
topic carries nothing else); "<source>:<node>:<report>" takes that stream's
samples only, e.g. "bear_ptp:2:131" for the touch edges of mesh node 2 on
/bear_ptp/samples, and counts the rest by stream (other_streams in the
diagnostics) before anything else is done with them: that topic carries
every IMU sample of the mesh too (500+ a second, hence edges_qos_depth 1000
in camera_touch_calib.launch.py). An edge is values[0] > 0.5 for a rising
one (the level after it) and status 0 for a precise one; with edge_stream
set, values[1], when there, is the stream's 16-bit edge counter (the
firmware's touch driver counts every edge it saw), and a jump of more than
one is counted as edges_lost. An image and its
FrameTiming carry the same header, so they are paired by their exact stamp;
an image whose FrameTiming never comes (or the reverse) is dropped and
counted. The FrameTiming gives what the analysis needs that the image does
not: the delay the camera node subtracted for that stamp, the exposure and
the full-resolution height, and the state of the frame-period fit.

When it measures
----------------
Only once the camera node says its frame-period fit holds the true line:
FrameTiming.fit_settled, which uvc_camera sets once one URB phase cycle
(C s) fits its fit window and the fit's slope has spanned the window and
two cycles, for 10 s in a row (max(fit_window_s, 2 C) + 10 s after the fit
(re)started: 130 s for a 30 fps camera 22 ppm or more from its URB lock,
about 230 s at 12 ppm, never for one whose cycle is longer than the
window; "uvc_camera: timing" says which, and names a fit_window_s that
would hold it). Before that the stamps are the driver's own (0..4 ms of
URB lag) or follow an envelope that is not yet the true line (up to
2 x 4000/m us off, m the URB phases the frames sample: 2.7 ms at 30 fps;
about 1.1-1.3 ms seen in simulation), and edges measured on them pass for
a valid result ~1 ms off (led_analysis.FitWatch: a fixed wait of 120 s gave
"valid" 0.5-1.1 ms off for cameras 12-18 ppm from the lock). settle_s, 0
by default, adds a wait: the fit must also have run that long since it
(re)started (FrameTiming.index * period_us). Frames
of an unsettled fit, and edges whose max_lag_ms window reaches back to
them, are counted (frames_before_fit, edges_before_fit) and left out. So
are frames marked provisional (frames_provisional): their place on the
fit's grid, and with it their stamp, may still be found a period or more
off (a stall, or a drop the driver's sequence did not count, and every
frame within 1 s of such a drop, while latency of whole periods would
look the same); an edge that needed one is skipped ("missing frame") or
measured from the frames beside it. So an unseen drop costs about a
second of edges, and fit_settled, and with it what was measured, stays.
When the fit starts over or stops holding (fit_ready or fit_settled
drops, its index goes back: a gap, a stall, a rate change, the camera
reopened), everything measured is dropped and the wait begins again. That
also drops what was measured on the few frames that can go out off, and
not provisional, just before a restart (while the frame rate falls, or
after a lasting step in the camera's frame timing: the README's "Camera:
known limits"). While it waits, the log, the AlignmentEstimate (not
valid) and the diagnostics say what for.

What it decodes
---------------
Only frames that can show an edge: those whose stamp + delay_us lies within
max_lag_ms of an edge's instant (the window led_analysis searches). The
last ring_s of compressed frames is kept, so an edge that arrives after the
frames around it still finds them. Decoding (jpeg.decode_gray at `reduce`
to 8 bits, linearised at `gamma` through a 256-entry table, then each row's
mean) runs on a worker thread, in arrival order, so the executor never
waits for Pillow; a frame not worth decoding still tells the analysis how
far the frames have got (an edge is measured once frames are past it by
max_lag_ms). With led_sync's defaults that is ~9 frames an edge, ~17 a
second. Each decoded row at reduce n spans n row times, which the ramp fit
models (simulated: the delay within 20 us at reduce 1, 2 and 4 alike);
scaled decoding saves little of the Huffman decoding, but the rest shrinks
by n^2: on an M4 a 1080p frame takes 6.2 ms at reduce 1 and 3.3 ms at
reduce 2. A Raspberry Pi 4 is roughly 8-12x slower (projected, not
measured), so at reduce 1 the worker may fall behind there:
decode_mean_ms and decode_dropped in the diagnostics show it, and reduce 2
is the remedy.

What it publishes
-----------------
Every report_period_s, a bear_ptp_msgs/AlignmentEstimate on alignment_topic:
reference = the edges' stream (edge_stream when set, else the last edge's:
"led_sync:0:0"), other = "camera:<frame_id>",
lag_us = how late the camera's stamps are against the LED (the measured
delay minus the delay the camera node used: > 0 means late, and setting
delay_us to the measured delay makes it ~0), correlation = R^2 of the
row-time line, window_s = the span of the edges measured, reference_samples
= precise edges taken, other_samples = edges measured in frames, valid. And
a log line: the delay_us to put in camera.yaml (edges on the mesh's clock:
how late the frames are end to end instead, "Which clock"), how late the
stamps are now, the row time and the readout_us to put there, rising and
falling apart, the fit's rms, the edges skipped by reason, and the edges
that came within 2 max_lag_ms of the one before (edges_too_close: both are
then skipped as unsteady, so touches must be held and paused that long) or
were lost on the way (edges_lost). /diagnostics at 1 Hz: "camera_led_calib:
calibration". csv_path, if set, gets one line per measured edge.

Which clock
-----------
The analysis measures the frames against the edges' stamps, so the result
is the camera's delay only when both are on one clock. led_sync stamps on
its host's realtime clock (SensorSample.clock CLOCK_HOST, 5): run it on the
host that owns the camera (FrameTiming.clock CLOCK_HOST), and the measured
delay is what delay_us should be. Touch edges come stamped on the mesh's
clock (a mesh child: clock 1 or 2; a direct IMU mapped through a mesh child
of its own, direct_imu's mesh_clock_port: 4), the IMUs' clock: the lag is
then end to end, the camera's delay error plus how far the camera host's
clock is from the mesh (host - mesh: a host ahead of the mesh makes the lag
positive; bear-mesh-time logs "mesh - host", the opposite sign), which is
what a recording's camera-vs-IMU alignment
is and what the LED calibration cannot see. The node says so (once at info
level, in the "clocks" diagnostics value, and in the result line, which
then does not tell to put the delay in delay_us: that comes from led_sync's
calibration; with it in camera.yaml the lag left here is the host's offset
from the mesh plus the calibration's residual). Clock 4 against the camera
is two clocks for certain (the child's port cannot also serve
bear-mesh-time.service): a warning once and WARN in the diagnostics, as
camera_tap_calib does. Touch edges from a direct IMU without a mesh clock
(clock 3, its host's realtime clock through the PING fit) count as the
camera's own clock, as in camera_tap_calib: on the camera's host they are,
and the result is then a delay_us like led_sync's (plus the fit's error).
The row time and readout_us do not depend on the clock and are advised
either way.
"""

import array
import collections
import functools
import math
import os
import queue
import sys
import threading
import time

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from bear_ptp_msgs.msg import AlignmentEstimate, FrameTiming, SensorSample

from . import jpeg
from .common import (CLOCK_KIND_NAMES, DIAGNOSTICS_PERIOD_S, OK, WARN, clock_kind,
                     clocks_certainly_differ, clocks_differ, declare_number, declare_string,
                     parse_stream_id, qos, refuse_sim_time, run, set_stamp, status, stream_id,
                     system_clock)
from .led_analysis import FIT_RESTARTED, Edge, FitWatch, FrameRows, LedCalibrator
from .timing import time_fields_to_us

NAME = "camera_led_calib"
DIAG = "camera_led_calib: calibration"
DEFAULT_REFERENCE = "led_sync:0:0"   # led_sync's stream id, until an edge says otherwise
REDUCES = (1, 2, 4, 8)
STATUS_PRECISE = 0                   # led_sync's SensorSample.status for a tight bracket
# With edge_stream set, values[1] is the stream's edge counter: 16 bits,
# wrapping. A step back by half its range or more is a restart, not a loss.
EDGE_COUNTER_MOD = 1 << 16

# QoS: images as the calibration tools take them (best effort hears either
# kind of publisher); timing and edges reliable, deep enough for a second.
# EDGES_QOS_DEPTH is edges_qos_depth's default (led_sync's topic carries
# edges only; /bear_ptp/samples carries the IMUs too and wants 1000).
IMAGE_QOS_DEPTH = 10
TIMING_QOS_DEPTH = 100
EDGES_QOS_DEPTH = 100
ALIGNMENT_QOS_DEPTH = 10
# Images and FrameTimings waiting for their other half, at most: about a
# second of images (a 1080p frame is ~300 KB, and a missing timing topic
# must not fill a Pi's memory), a few seconds of timings.
UNPAIRED_IMAGES_MAX = 30
UNPAIRED_TIMINGS_MAX = 120
# Recent precise edges kept for choosing which frames to decode.
EDGE_MEMORY = 64
# Decode jobs waiting beyond this: further frames are not decoded (counted).
MAX_QUEUED_DECODES = 240
# How long close() waits for the worker (s).
JOIN_TIMEOUT_S = 5.0
# No frame or edge for this long: diagnostics say so (us).
QUIET_US = 3_000_000

CSV_FIELDS = ("edge_us", "rising", "frame_stamp_us", "delay_used_us", "exposure_us",
              "exposure_known", "row", "x_rows", "y_us", "width_rows", "contrast")


@functools.lru_cache(maxsize=8)
def linear_table(gamma):
    """jpeg.linearize of every 8-bit value 0..255 (float32, 256 entries).

    Built by linearize itself, so a lookup gives the very float32 it would
    have computed for that value."""
    table = jpeg.linearize(np.arange(256, dtype=np.float32), gamma)
    table.flags.writeable = False      # shared between calls
    return table


def decode_profile(data, reduce, gamma):
    """A compressed frame -> linear light averaged along each decoded row
    (float64, H // reduce values).

    The decoder's 8-bit values are looked up in linear_table rather than
    run through jpeg.linearize: the same numbers, without a float32 copy of
    the frame and a power per pixel (2 M of them at 1080p), which cost
    more than the decoding itself. On an M4, for a 1080p ELP-like frame:
    11.4 ms before, 6.2 ms with the table (3.1 of it decoding)."""
    gray = jpeg.decode_gray(data, reduce, dtype=np.uint8)
    return linear_table(float(gamma))[gray].mean(axis=1, dtype=np.float64)


def as_bytes(data):
    """A uint8[] field's contents as bytes (rclpy hands over an array.array)."""
    if isinstance(data, array.array):
        return data.tobytes()
    return bytes(data)


class _Frame:
    """A compressed frame paired with its FrameTiming, waiting in the ring."""

    __slots__ = ("stamp_us", "key_us", "data", "delay_us", "exposure_us", "exposure_known",
                 "height", "queued")

    def __init__(self, stamp_us, data, timing):
        self.stamp_us = stamp_us
        self.delay_us = float(timing.delay_us)
        self.key_us = stamp_us + self.delay_us     # F - E/2: where led_analysis looks for it
        self.data = data
        self.exposure_us = float(timing.exposure_us)
        self.exposure_known = bool(timing.exposure_known)
        self.height = int(timing.height)
        self.queued = False


class LedCalib(Node):
    """decoder(data_bytes, reduce, gamma) -> per-row linear light (tests);
    default decode_profile."""

    def __init__(self, decoder=None, **kwargs):
        super().__init__(NAME, **kwargs)
        refuse_sim_time(self, NAME)
        self._system_clock = system_clock()
        self.image_topic = declare_string(self, "image_topic", "/camera/image_raw",
                                          "the camera's image base topic; \"/compressed\" "
                                          "is appended")
        self.timing_topic = declare_string(self, "timing_topic", "/camera/frame_timing")
        self.edges_topic = declare_string(self, "edges_topic", "/led_sync/edges")
        self.edge_stream = declare_string(self, "edge_stream", "",
                                          "the edges' stream id <source>:<node>:<report> on "
                                          "edges_topic (e.g. bear_ptp:2:131, a touch sensor "
                                          "on GP27); \"\" = every sample on it is an edge").strip()
        self.edges_qos_depth = declare_number(self, "edges_qos_depth", EDGES_QOS_DEPTH, int,
                                              "edges_topic's queue depth (reliable); 1000 for "
                                              "a topic that carries IMU samples too")
        self.alignment_topic = declare_string(self, "alignment_topic", "/camera/alignment")
        self.reduce = declare_number(self, "reduce", 1, int,
                                     "decode scale: 1, 2, 4 or 8 (each decoded row spans that "
                                     "many row times)")
        self.gamma = declare_number(self, "gamma", 2.2, float,
                                    "the camera's encoding exponent, undone before the rows "
                                    "are compared")
        self.min_edges = declare_number(self, "min_edges", 20, int,
                                        "edges measured before the result counts as valid")
        self.max_lag_ms = declare_number(self, "max_lag_ms", 150.0, float,
                                         "how far from an edge (stamp + delay_us) frames are "
                                         "searched for it (ms)")
        self.min_contrast = declare_number(self, "min_contrast", 0.05, float,
                                           "rows the LED changes by less than this fraction of "
                                           "the best row's change are left out")
        self.reject_sigma = declare_number(self, "reject_sigma", 4.0, float,
                                           "edges further than this many robust sigmas from "
                                           "the line are outliers")
        self.report_period_s = declare_number(self, "report_period_s", 5.0, float,
                                              "how often the estimate is published and logged (s)")
        self.ring_s = declare_number(self, "ring_s", 2.0, float,
                                     "compressed frames kept for edges that arrive late (s)")
        # The wait itself is FrameTiming.fit_settled (led_analysis.FitWatch):
        # a fixed time cannot know the camera's URB phase cycle, which sets
        # how long the fit needs. This only adds to it, for whoever wants more.
        self.settle_s = declare_number(self, "settle_s", 0.0, float,
                                       "frames and edges count once the camera's frame fit "
                                       "has settled (FrameTiming.fit_settled) and has also "
                                       "run at least this long since it (re)started (s); "
                                       "0 = as soon as it has settled")
        self.csv_path = declare_string(self, "csv_path", "",
                                       "file for one line per measured edge; \"\" = none").strip()
        for name, value, ok, need in (
                ("reduce", self.reduce, self.reduce in REDUCES, "1, 2, 4 or 8"),
                ("gamma", self.gamma, math.isfinite(self.gamma) and self.gamma > 0, "> 0"),
                ("min_edges", self.min_edges, self.min_edges >= 3, ">= 3"),
                ("max_lag_ms", self.max_lag_ms,
                 math.isfinite(self.max_lag_ms) and self.max_lag_ms > 0, "> 0"),
                ("min_contrast", self.min_contrast, 0 < self.min_contrast < 1, "in (0, 1)"),
                ("reject_sigma", self.reject_sigma,
                 math.isfinite(self.reject_sigma) and self.reject_sigma > 0, "> 0"),
                ("report_period_s", self.report_period_s,
                 math.isfinite(self.report_period_s) and self.report_period_s > 0, "> 0"),
                ("ring_s", self.ring_s, math.isfinite(self.ring_s) and self.ring_s >= 0, ">= 0"),
                ("settle_s", self.settle_s,
                 math.isfinite(self.settle_s) and self.settle_s >= 0, ">= 0"),
                ("edges_qos_depth", self.edges_qos_depth, self.edges_qos_depth >= 1, ">= 1")):
            if not ok:
                raise ValueError("parameter %s: %r must be %s" % (name, value, need))
        if self.edge_stream:
            self.edge_stream = parse_stream_id("edge_stream", self.edge_stream)
        self.max_lag_us = int(round(self.max_lag_ms * 1000.0))
        self.calibrator = LedCalibrator(min_edges=self.min_edges, max_lag_us=self.max_lag_us,
                                        reject_sigma=self.reject_sigma,
                                        min_contrast=self.min_contrast)
        # Never fed: its result() is the empty one reported while waiting.
        self._blank = LedCalibrator(min_edges=self.min_edges, max_lag_us=self.max_lag_us)
        self._decode = decoder or decode_profile

        # Executor thread only: pairing, the ring, the recent edges, the
        # camera's fit. _epoch counts the fit's settlings and restarts, each
        # of which sends the worker a reset.
        self._images = collections.OrderedDict()     # stamp -> CompressedImage data
        self._timings = collections.OrderedDict()    # stamp -> FrameTiming
        self._ring = collections.deque()             # _Frame, arrival order
        self._edge_times = collections.deque(maxlen=EDGE_MEMORY)
        self.fit = FitWatch(self.settle_s * 1e6)
        self._epoch = 0
        self.frame_id = None
        # edge_stream when set; else the last edge's stream, led_sync's until one comes.
        self.reference = self.edge_stream or DEFAULT_REFERENCE
        self._last_edge_stamp = None    # the last edge's stamp (us), for edges_too_close
        self._last_counter = None       # the last edge's counter (values[1]), for edges_lost

        # Shared with the worker: everything below, under self.lock.
        self.lock = threading.Lock()
        self.images = 0
        self.timings = 0
        self.frames = 0                 # images paired with their FrameTiming
        self.frames_before_fit = 0      # ... left out: the camera's fit had not settled
        self.frames_provisional = 0     # ... left out: FrameTiming.provisional (settled fit)
        self.unpaired_images = 0        # dropped waiting for a FrameTiming
        self.unpaired_timings = 0       # dropped waiting for an image
        self.not_jpeg = 0
        self.decoded = 0
        self.decode_errors = 0
        self.decode_dropped = 0         # the worker was too far behind
        self.decode_last_ms = None
        self.decode_total_ms = 0.0
        self.last_error = None
        self.edges = 0
        self.edges_before_fit = 0       # left out: within max_lag of an unsettled fit's frames
        self.imprecise = 0
        self.malformed = 0
        self.edges_too_close = 0        # within 2 max_lag of the edge before (fed edges)
        self.edges_lost = 0             # edges the stream's counter says never came
        self.other_samples = collections.Counter()   # stream id -> samples not edge_stream's
        self.edge_clock = None          # the edges' last SensorSample.clock
        self.camera_clock = None        # the last FrameTiming.clock
        self._warned = set()            # the clock messages already logged once
        self.measured = 0
        self.csv_rows = 0
        self.last_frame_us = None       # realtime clock, when the last pair completed
        self.last_edge_us = None
        self.last_result = None
        self._calibrator_epoch = 0      # the _epoch the worker last reset the calibrator for
        self._started_us = self.now_us()

        self._jobs = queue.Queue()
        self._queued_decodes = 0
        self._closed = False
        self._close_lock = threading.Lock()
        self._csv = None

        # Topics first: a name rclpy refuses is a configuration error (one
        # line from run(), not a traceback), and nothing is running yet.
        self.image_sub = self._topic("image_topic", lambda: self.create_subscription(
            CompressedImage, self.image_topic.rstrip("/") + "/compressed", self.on_image,
            qos(IMAGE_QOS_DEPTH, False)))
        self.timing_sub = self._topic("timing_topic", lambda: self.create_subscription(
            FrameTiming, self.timing_topic, self.on_timing, qos(TIMING_QOS_DEPTH, True)))
        self.edges_sub = self._topic("edges_topic", lambda: self.create_subscription(
            SensorSample, self.edges_topic, self.on_edge, qos(self.edges_qos_depth, True)))
        self.alignment_pub = self._topic("alignment_topic", lambda: self.create_publisher(
            AlignmentEstimate, self.alignment_topic, qos(ALIGNMENT_QOS_DEPTH, True)))
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)

        if self.csv_path:
            try:
                new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
                self._csv = open(self.csv_path, "a", encoding="utf-8")
                if new:
                    self._csv.write(",".join(CSV_FIELDS) + "\n")
                    self._csv.flush()
            except OSError as error:
                self._close_csv()
                self.destroy_node()
                raise ValueError("parameter csv_path: cannot write %s: %s" % (
                    self.csv_path, error)) from error

        self._worker = threading.Thread(target=self._work, daemon=True, name=NAME + "_decode")
        self._worker.start()
        self.report_timer = self.create_timer(self.report_period_s, self.report)
        self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S, self.publish_diagnostics)

        self.get_logger().info(
            "LED calibration: frames %s/compressed + %s, edges %s%s -> %s every %.1f s; "
            "measuring once the camera's frame fit has settled (FrameTiming.fit_settled)%s, "
            "decoding frames within %.0f ms of an edge at reduce %d, gamma %.2f; valid after "
            "%d edges%s" % (
                self.image_topic.rstrip("/"), self.timing_topic, self.edges_topic,
                " (stream %s only)" % self.edge_stream if self.edge_stream else "",
                self.alignment_topic, self.report_period_s, self._settle_text(),
                self.max_lag_ms, self.reduce, self.gamma, self.min_edges,
                "; per-edge lines to %s" % self.csv_path if self.csv_path else ""))

    def _settle_text(self):
        return " and run %.0f s" % self.settle_s if self.settle_s > 0 else ""

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def _topic(self, param, make):
        try:
            return make()
        except Exception as error:   # rclpy's name validation exceptions
            self.destroy_node()
            raise ValueError("parameter %s: %s" % (param, error)) from error

    # -- input (executor thread) ----------------------------------------------------------

    def on_image(self, msg):
        stamp = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        fmt = (msg.format or "").lower()
        with self.lock:
            self.images += 1
            if fmt and "jpeg" not in fmt and "jpg" not in fmt:
                self.not_jpeg += 1
                return
        if msg.header.frame_id:
            self.frame_id = msg.header.frame_id
        timing = self._timings.pop(stamp, None)
        if timing is not None:
            self._pair(stamp, msg.data, timing)
            return
        self._images[stamp] = msg.data
        while len(self._images) > UNPAIRED_IMAGES_MAX:
            self._images.popitem(last=False)
            with self.lock:
                self.unpaired_images += 1

    def on_timing(self, msg):
        stamp = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        with self.lock:
            self.timings += 1
            self.camera_clock = int(msg.clock)
        if self.frame_id is None and msg.header.frame_id:
            self.frame_id = msg.header.frame_id
        # Every FrameTiming, paired or not, provisional or not, and in the
        # order published: the fit's restarts must not be missed for want
        # of an image.
        for event in self.fit.update(msg.fit_ready, msg.fit_settled, msg.index, msg.period_us,
                                     stamp + float(msg.delay_us)):
            self._start_over(event)
        data = self._images.pop(stamp, None)
        if data is not None:
            self._pair(stamp, data, msg)
            return
        self._timings[stamp] = msg
        while len(self._timings) > UNPAIRED_TIMINGS_MAX:
            self._timings.popitem(last=False)
            with self.lock:
                self.unpaired_timings += 1

    def _start_over(self, event):
        """The camera's fit restarted, or has settled: what the calibration
        holds was measured on stamps that are not the settled fit's. The
        reset goes through the worker's queue, behind the jobs already in
        it, so none of those lands after it."""
        self._epoch += 1
        self._ring.clear()
        self._edge_times.clear()
        self._jobs.put(("reset", self._epoch))
        if event == FIT_RESTARTED:
            self.get_logger().warn(
                "the camera's frame fit restarted or stopped holding (%s): measuring again, "
                "from nothing, once it has settled%s" % (self.fit.reason, self._settle_text()))
        else:
            self.get_logger().info(
                "the camera's frame fit has settled, %.0f s after it (re)started: measuring "
                "from here" % (self.fit.span_us / 1e6))

    def _pair(self, stamp, data, timing):
        frame = _Frame(stamp, data, timing)
        with self.lock:
            self.frames += 1
            self.last_frame_us = self.now_us()
            if not self.fit.accepts_frame(frame.key_us):
                # Stamped by an unsettled fit (or one since restarted).
                self.frames_before_fit += 1
                return
            if timing.provisional:
                # Its grid point is still open: a frame delivered late (its
                # stamp right) or one after a drop the sequence missed (its
                # stamp a period or more early), one within 1 s of such a
                # drop (latency of whole periods looks the same until it
                # ends), or placed by time (up to periods late). Measured on
                # it, an edge would be that far off; without it, the edge is
                # skipped or measured from the frames beside it.
                self.frames_provisional += 1
                return
        self._ring.append(frame)
        horizon = frame.key_us - self.ring_s * 1e6
        while self._ring and self._ring[0].key_us < horizon:
            self._ring.popleft()
        if self._near_edge(frame.key_us):
            self._queue_decode(frame)
        else:
            # Not worth decoding, but it tells the analysis the frames have
            # got this far (an edge is measured once they are past it).
            self._jobs.put(("tick", frame.key_us))

    def _near_edge(self, key_us):
        return any(abs(key_us - e) <= self.max_lag_us for e in self._edge_times)

    def _queue_decode(self, frame):
        frame.queued = True
        with self.lock:
            if self._queued_decodes >= MAX_QUEUED_DECODES:
                self.decode_dropped += 1
                drop = True
            else:
                self._queued_decodes += 1
                drop = False
        if drop:
            self._jobs.put(("tick", frame.key_us))
        else:
            self._jobs.put(("frame", frame))

    def on_edge(self, msg):
        stream = stream_id(msg.source, msg.node, msg.report)
        if self.edge_stream and stream != self.edge_stream:
            # Another stream on the topic (the IMUs on /bear_ptp/samples):
            # counted, and nothing else.
            with self.lock:
                self.other_samples[stream] += 1
            return
        if len(msg.values) < 1:
            with self.lock:
                self.malformed += 1
            return
        stamp = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        precise = int(msg.status) == STATUS_PRECISE
        edge = Edge(stamp, float(msg.values[0]) > 0.5, precise)
        self.reference = self.edge_stream or stream
        counter = edge_counter(msg.values) if self.edge_stream else None
        with self.lock:
            self.edges += 1
            self.edge_clock = int(msg.clock)
            if counter is not None:
                if self._last_counter is not None:
                    jump = (counter - self._last_counter) % EDGE_COUNTER_MOD
                    if 1 < jump < EDGE_COUNTER_MOD // 2:
                        self.edges_lost += jump - 1
                self._last_counter = counter
            previous, self._last_edge_stamp = self._last_edge_stamp, stamp
            if not precise:
                self.imprecise += 1
            self.last_edge_us = self.now_us()
            if not self.fit.accepts_edge(stamp, self.max_lag_us):
                # Its window reaches frames of an unsettled fit: not fed to
                # the calibrator, whose counts then speak of settled frames only.
                self.edges_before_fit += 1
                return
            # Two edges this close share frames of each other's +-max_lag
            # window once the camera's delay is added, and the analysis
            # then skips both as unsteady (a touch released too soon, or
            # touched again too soon).
            if previous is not None and abs(stamp - previous) < 2 * self.max_lag_us:
                self.edges_too_close += 1
        if precise:
            self._edge_times.append(stamp)
            # Frames already in that this edge needs, oldest first, ahead of
            # the edge itself: the analysis must have them before it is
            # told the edge (or it would measure it without them).
            for frame in self._ring:
                if not frame.queued and abs(frame.key_us - stamp) <= self.max_lag_us:
                    self._queue_decode(frame)
        self._jobs.put(("edge", edge))

    # -- the worker -----------------------------------------------------------------------

    def _work(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            kind, item = job
            try:
                if kind == "frame":
                    self._decode_frame(item)
                elif kind == "reset":
                    with self.lock:
                        self.calibrator.reset()
                        self._calibrator_epoch = item
                elif kind == "tick":
                    with self.lock:
                        new = self.calibrator.poll(latest_us=item)
                    self._record(new)
                else:
                    with self.lock:
                        self.calibrator.add_edge(item)
                        new = self.calibrator.poll()
                    self._record(new)
            except Exception as error:   # never let one bad job stop the worker
                with self.lock:
                    self.last_error = "%s: %s" % (type(error).__name__, error)
                self.get_logger().error("LED calibration worker: %s" % self.last_error)

    def _decode_frame(self, frame):
        with self.lock:
            self._queued_decodes -= 1
        started = time.monotonic()
        try:
            profile = self._decode(as_bytes(frame.data), self.reduce, self.gamma)
            height = frame.height if frame.height > 0 else len(profile) * self.reduce
            rows = FrameRows(frame.stamp_us, frame.delay_us, frame.exposure_us,
                             frame.exposure_known, height, profile, self.reduce)
            with self.lock:
                self.calibrator.add_frame(rows)
        except (OSError, ValueError) as error:
            with self.lock:
                self.decode_errors += 1
                self.last_error = "frame %d: %s: %s" % (frame.stamp_us, type(error).__name__,
                                                        error)
                first = self.decode_errors == 1
                new = self.calibrator.poll(latest_us=frame.key_us)
            if first:
                self.get_logger().warn("cannot use a frame: %s" % self.last_error)
            self._record(new)
            return
        finally:
            frame.data = None        # decoded or not, the bytes are done with
        elapsed_ms = (time.monotonic() - started) * 1e3
        with self.lock:
            self.decoded += 1
            self.decode_last_ms = elapsed_ms
            self.decode_total_ms += elapsed_ms
            new = self.calibrator.poll()
        self._record(new)

    def _record(self, measurements):
        if not measurements:
            return
        with self.lock:
            self.measured += len(measurements)
        if self._csv is None:
            return
        try:
            for m in measurements:
                self._csv.write("%d,%d,%d,%.3f,%.3f,%d,%.4f,%.4f,%.3f,%.4f,%.6f\n" % (
                    m.edge_us, int(m.rising), m.frame_stamp_us, m.delay_used_us,
                    m.exposure_us, int(m.exposure_known), m.row, m.x_rows, m.y_us,
                    m.width_rows, m.contrast))
            self._csv.flush()
            with self.lock:
                self.csv_rows += len(measurements)
        except (OSError, ValueError) as error:
            self.get_logger().error("writing %s failed, no more lines: %s" % (
                self.csv_path, error))
            self._close_csv()

    # -- output (executor thread) ---------------------------------------------------------

    def other(self):
        return "camera:%s" % (self.frame_id or "camera")

    def _result(self):
        """Under the lock: the calibrator's result, or the empty one with what
        it waits for while the camera's fit has not settled (or the worker
        has not yet started over for it)."""
        if self.fit.settled and self._calibrator_epoch == self._epoch:
            return self.calibrator.result(), True
        result = self._blank.result()
        result["reason"] = self.fit.waiting() or "the camera's frame fit has settled: starting"
        return result, False

    def report(self):
        """Publish the estimate and log it. Returns (message, result)."""
        if self._closed:
            return None, None
        with self.lock:
            result, _ = self._result()
            self.last_result = result
            edge_clock, camera_clock = self.edge_clock, self.camera_clock
            warn = []
            if clocks_certainly_differ(edge_clock, camera_clock):
                warn = ["certain"]
            elif clocks_differ(edge_clock, camera_clock):
                warn = ["end_to_end"]
            warn = [key for key in warn if key not in self._warned]
            self._warned.update(warn)
        if "certain" in warn:
            self.get_logger().warn(self._clocks_warning(edge_clock, camera_clock))
        if "end_to_end" in warn:
            self.get_logger().info(self._end_to_end_text(edge_clock, camera_clock))
        msg = AlignmentEstimate()
        end_us = result["last_edge_us"] or self.now_us()
        set_stamp(msg.header.stamp, end_us)
        msg.header.frame_id = self.frame_id or ""
        msg.reference = self.reference
        msg.other = self.other()
        msg.lag_us = float(result["lag_us"]) if result["lag_us"] is not None else 0.0
        r2 = result["r_squared"]
        msg.correlation = float(min(max(r2, 0.0), 1.0)) if r2 is not None else 0.0
        if result["first_edge_us"] is not None:
            msg.window_s = (result["last_edge_us"] - result["first_edge_us"]) / 1e6
        msg.reference_samples = int(result["edges"]) & 0xFFFFFFFF
        msg.other_samples = int(result["n"]) & 0xFFFFFFFF
        msg.valid = bool(result["valid"])
        try:
            self.alignment_pub.publish(msg)
        except Exception:   # shutting down under us
            return msg, result
        self.get_logger().info(self.describe(result))
        return msg, result

    def describe(self, result):
        """The log line for a result."""
        skipped = ", ".join("%s %d" % (reason, count)
                            for reason, count in sorted(result["skipped"].items())) or "none"
        with self.lock:
            notes = self._edge_notes()
            edge_clock, camera_clock = self.edge_clock, self.camera_clock
        if result["delay_us"] is None:
            return "%s vs %s: %s; %d frames, %d edges so far; skipped: %s%s" % (
                self.other(), self.reference, result["reason"], self.frames, self.edges,
                skipped, notes)
        lag = result["lag_us"]
        if clocks_differ(edge_clock, camera_clock):
            return self._describe_end_to_end(result, skipped, notes, edge_clock, camera_clock)
        # The camera node's parameters are read-only (common.descriptor):
        # a value takes effect from the config at its next start.
        line = (
            "%s vs %s: %s%s. Measured delay %+.1f us: put delay_us: %.0f in camera.yaml "
            "(uvc_camera) and restart it (now %.0f; the stamps are %.1f us %s). Row time "
            "%.4f us (%s), readout %.0f us: put readout_us: %.0f there too. Rising %s, "
            "falling %s; rms %.1f us, R^2 %.6f; %d edges (%d rising, %d falling, %d "
            "outliers), exposure %s us (the ramps say %.0f); skipped: %s" % (
                self.other(), self.reference,
                "valid" if result["valid"] else "not valid yet",
                (": " + result["reason"]) if result["reason"] else "",
                result["delay_us"], result["delay_us"], result["delay_used_us"], abs(lag),
                "late" if lag > 0 else "early",
                result["row_time_us"],
                "top row first" if result["row_time_us"] >= 0 else "bottom row first",
                result["readout_us"], result["readout_us"],
                _signed(result["rising_delay_us"]), _signed(result["falling_delay_us"]),
                result["residual_rms_us"], result["r_squared"], result["n"],
                result["n_rising"], result["n_falling"], result["outliers"],
                "%.0f%s" % (result["exposure_us"],
                            "" if result["exposure_known"] else " (guessed)"),
                result["measured_exposure_us"], skipped)) + notes
        return line

    def _describe_end_to_end(self, result, skipped, notes, edge_clock, camera_clock):
        """The log line for a result whose edges are on the mesh's clock and
        frames on the camera host's (clocks_differ): how late the frames are
        against the IMUs' clock, end to end. Not a delay_us to put in
        camera.yaml: the lag includes the host's offset from the mesh, and
        delay_us comes from the LED calibration (one clock). The row time
        and readout_us do not depend on the clock."""
        lag = result["lag_us"]
        if clocks_certainly_differ(edge_clock, camera_clock):
            why = (
                "two clocks for certain (direct_imu's mesh_clock_port leaves the system clock "
                "alone), so this lag includes how far apart they are: do NOT fold it into "
                "delay_us; take delay_us from the LED calibration (led_sync, one clock) and "
                "keep the camera host's system clock on the mesh (bear-mesh-time.service, and "
                "mesh_clock_port empty)")
        else:
            why = (
                "so this lag is the camera's delay error plus that host's offset from the "
                "mesh. Take delay_us from the LED calibration (led_sync: LED and frames on "
                "one clock), not from here; with led_sync's delay_us already in camera.yaml, "
                "the lag left here is the camera host's offset from the mesh plus the "
                "calibration's residual (`journalctl -u bear-mesh-time` on the camera's host "
                "shows \"mesh - host\", the same offset with the opposite sign: host ahead "
                "of the mesh makes the lag positive)")
        return (
            "%s vs %s: %s%s. End to end against the IMUs' clock: the camera's frames are "
            "stamped %.1f us %s (measured delay %+.1f us, delay_us now %.0f). The edges are on "
            "the mesh's clock (SensorSample.clock %d), the frames on the camera host's "
            "realtime clock (FrameTiming.clock %d): %s. Row time %.4f us (%s), readout %.0f "
            "us: put readout_us: %.0f in camera.yaml (uvc_camera; the row time does not "
            "depend on the clock). Rising %s, falling %s; rms %.1f us, R^2 %.6f; %d edges (%d "
            "rising, %d falling, %d outliers), exposure %s us (the ramps say %.0f); skipped: "
            "%s%s" % (
                self.other(), self.reference,
                "valid" if result["valid"] else "not valid yet",
                (": " + result["reason"]) if result["reason"] else "",
                abs(lag), "late" if lag > 0 else "early", result["delay_us"],
                result["delay_used_us"], edge_clock, camera_clock, why,
                result["row_time_us"],
                "top row first" if result["row_time_us"] >= 0 else "bottom row first",
                result["readout_us"], result["readout_us"],
                _signed(result["rising_delay_us"]), _signed(result["falling_delay_us"]),
                result["residual_rms_us"], result["r_squared"], result["n"],
                result["n_rising"], result["n_falling"], result["outliers"],
                "%.0f%s" % (result["exposure_us"],
                            "" if result["exposure_known"] else " (guessed)"),
                result["measured_exposure_us"], skipped, notes))

    def _edge_notes(self):
        """What the result line adds about the edges themselves: those that
        came too close to the one before, and those lost on the way.
        (Call under self.lock.)"""
        notes = ""
        if self.edges_too_close:
            if self.edge_stream:
                advice = ("hold each touch at least ~%.0f ms and pause as long between "
                          "touches" % (2 * self.max_lag_ms))
            else:
                advice = "keep led_sync's period_s above twice max_lag_ms"
            notes += ("; %d edges came within %.0f ms (2 x max_lag_ms) of the edge before, "
                      "which skips both as unsteady: %s" % (
                          self.edges_too_close, 2 * self.max_lag_ms, advice))
        if self.edges_lost:
            notes += ("; %d edges lost on the way (the stream's edge counter skipped them)"
                      % self.edges_lost)
        return notes

    def _clocks_value(self):
        """The "clocks" diagnostics value: which clock the edges and the
        frames are stamped on and what that makes the lag; None until both
        have been heard. (Call under self.lock.)"""
        if self.edge_clock is None or self.camera_clock is None:
            return None
        pair = "edges %d, camera %d" % (self.edge_clock, self.camera_clock)
        edges, camera = clock_kind(self.edge_clock), clock_kind(self.camera_clock)
        if edges is None or camera is None:
            return pair + ": unknown"
        if clocks_certainly_differ(self.edge_clock, self.camera_clock):
            return pair + (": two clocks (mesh_clock_port): the lag is end to end and includes "
                           "their offset, do not fold it into delay_us")
        if edges != camera:
            return pair + (": %s and %s: the lag is end to end, the camera's delay error plus "
                           "that host's offset from the mesh" % (
                               CLOCK_KIND_NAMES[edges], CLOCK_KIND_NAMES[camera]))
        return pair + (": both a host's realtime clock" if edges == "host"
                       else ": both the mesh's")

    def _end_to_end_text(self, edge_clock, camera_clock):
        """The info line, once, when the edges are on the mesh's clock and
        the frames on the camera host's (the touch check)."""
        return (
            "%s is stamped on the mesh's clock (SensorSample.clock %d) and the camera on its "
            "host's realtime clock (FrameTiming.clock %d): this is the end-to-end check. The "
            "lag measured here is how late the camera's frames are against the IMUs' clock: "
            "the camera's delay error plus how far that host's clock is from the mesh (tens "
            "of us with bear-mesh-time.service on the camera's host, 1.37 ms with chrony "
            "alone over Wi-Fi on 2026-11-02). delay_us comes from the LED calibration "
            "(led_sync, one clock), not from here; `journalctl -u bear-mesh-time` on the "
            "camera's host shows \"mesh - host\", the same offset with the opposite sign "
            "(host ahead of the mesh makes the lag positive)" % (
                self.reference, edge_clock, camera_clock))

    def _clocks_warning(self, edge_clock, camera_clock):
        """The warning, once, when clocks_certainly_differ: edges stamped on
        the mesh's clock through a direct IMU's mesh child of its own, the
        camera on its host's realtime clock."""
        return (
            "%s is stamped on the mesh's clock (SensorSample.clock %d: a mesh child of the IMU "
            "node's own, direct_imu's mesh_clock_port, which leaves the system clock alone) "
            "and the camera on its host's realtime clock (FrameTiming.clock %d): the two are "
            "apart by however far that host's clock is from the mesh (chrony alone over "
            "Wi-Fi was 1.37 ms off on 2026-11-02; bear-mesh-time.service keeps it within tens "
            "of us), and every lag here includes it. Do NOT fold it into delay_us: keep the "
            "camera host's system clock on the mesh (bear-mesh-time.service, and "
            "mesh_clock_port empty) instead" % (self.reference, edge_clock, camera_clock))

    def publish_diagnostics(self):
        if self._closed:
            return None
        array_msg = DiagnosticArray()
        now = self.now_us()
        set_stamp(array_msg.header.stamp, now)
        array_msg.status = [self.calibration_status(now)]
        try:
            self.diag_pub.publish(array_msg)
        except Exception:   # shutting down under us
            pass
        return array_msg

    def calibration_status(self, now_us):
        with self.lock:
            result, measuring = self._result()
            frames_held = self.calibrator.frames
            pending = self.calibrator.pending
            values = [
                ("images", self.images), ("timings", self.timings), ("frames", self.frames),
                ("frames_before_fit", self.frames_before_fit),
                ("frames_provisional", self.frames_provisional),
                ("unpaired_images", self.unpaired_images),
                ("unpaired_timings", self.unpaired_timings), ("not_jpeg", self.not_jpeg),
                ("decoded", self.decoded), ("decode_errors", self.decode_errors),
                ("decode_dropped", self.decode_dropped),
                ("decode_queue", self._queued_decodes),
                ("decode_last_ms", self.decode_last_ms),
                ("decode_mean_ms", (self.decode_total_ms / self.decoded) if self.decoded
                 else None),
                ("edges", self.edges), ("edges_before_fit", self.edges_before_fit),
                ("imprecise", self.imprecise),
                ("malformed", self.malformed), ("edges_too_close", self.edges_too_close),
                ("edges_lost", self.edges_lost), ("measured", self.measured),
                ("csv_rows", self.csv_rows), ("last_error", self.last_error),
            ]
            values += [
                ("edge_stream", self.edge_stream or "-"),
                ("edge_clock", self.edge_clock), ("camera_clock", self.camera_clock),
                ("clocks", self._clocks_value()),
                ("other_streams", ", ".join("%s (%d)" % kv for kv in sorted(
                    self.other_samples.items())) or "-"),
            ]
            last_frame, last_edge = self.last_frame_us, self.last_edge_us
            decode_errors, decoded = self.decode_errors, self.decoded
            images, timings = self.images, self.timings
            edge_clock, camera_clock = self.edge_clock, self.camera_clock
            other_streams = len(self.other_samples)
        values += [
            ("fit_settled", self.fit.settled), ("fit_ready", self.fit.ready),
            ("fit_run_s", self.fit.span_us / 1e6), ("settle_s", self.settle_s),
            ("fit_restarts", self.fit.restarts),
            ("frames_held", frames_held), ("edges_waiting", pending),
            ("reference", self.reference), ("other", self.other()),
            ("n", result["n"]), ("valid", result["valid"]), ("reason", result["reason"]),
            ("delay_us", result["delay_us"]), ("delay_used_us", result["delay_used_us"]),
            ("lag_us", result["lag_us"]), ("row_time_us", result["row_time_us"]),
            ("readout_us", result["readout_us"]),
            ("rising_delay_us", result["rising_delay_us"]),
            ("falling_delay_us", result["falling_delay_us"]),
            ("residual_rms_us", result["residual_rms_us"]),
            ("outliers", result["outliers"]), ("max_lag_ms", self.max_lag_ms),
            ("reduce", self.reduce), ("gamma", self.gamma),
        ]
        values += [("skipped: " + reason, count)
                   for reason, count in sorted(result["skipped"].items())]
        quiet_frames = (now_us - (last_frame or self._started_us)) > QUIET_US
        quiet_edges = (now_us - (last_edge or self._started_us)) > QUIET_US
        if quiet_frames and images and not timings:
            level = WARN
            message = "images but no FrameTiming on %s" % self.timing_topic
        elif quiet_frames and timings and not images:
            level = WARN
            message = "FrameTiming but no images on %s/compressed" % (
                self.image_topic.rstrip("/"))
        elif quiet_frames:
            level = WARN
            message = "no frames on %s/compressed + %s" % (self.image_topic.rstrip("/"),
                                                           self.timing_topic)
        elif quiet_edges and self.edge_stream:
            level, message = WARN, "no edges of %s on %s%s" % (
                self.edge_stream, self.edges_topic,
                " (%d other streams there: is edge_stream right?)" % other_streams
                if other_streams else "")
        elif quiet_edges:
            level, message = WARN, "no LED edges on %s" % self.edges_topic
        elif not measuring:
            level, message = WARN, result["reason"]
        elif result["valid"] and clocks_certainly_differ(edge_clock, camera_clock):
            level = WARN
            message = ("end to end, frames %+.1f us late against the edges' clock, row time "
                       "%.4f us (%d edges); two clocks for certain (edges clock %d, camera %d): "
                       "the lag includes their offset" % (
                           result["lag_us"], result["row_time_us"], result["n"], edge_clock,
                           camera_clock))
        elif result["valid"] and clocks_differ(edge_clock, camera_clock):
            level = OK
            message = ("end to end, frames %+.1f us late against the edges' clock (the mesh's), "
                       "row time %.4f us (%d edges)" % (
                           result["lag_us"], result["row_time_us"], result["n"]))
        elif result["valid"]:
            level = OK
            message = "delay %.1f us, stamps %+.1f us late, row time %.4f us (%d edges)" % (
                result["delay_us"], result["lag_us"], result["row_time_us"], result["n"])
        elif decode_errors and not decoded:
            level, message = WARN, "frames cannot be decoded"
        else:
            level, message = WARN, "measuring: " + result["reason"]
        return status(DIAG, level, message, self.other(), values)

    # -- shutdown -------------------------------------------------------------------------

    def _close_csv(self):
        csv, self._csv = self._csv, None
        if csv is not None:
            try:
                csv.close()
            except OSError:
                pass

    def close(self):
        """Stop the worker and close the csv file. Safe to call twice."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._jobs.put(None)
        if self._worker is not threading.current_thread():
            self._worker.join(JOIN_TIMEOUT_S)
        self._close_csv()


def _signed(value):
    return "-" if value is None else "%+.1f us" % value


def edge_counter(values):
    """An edge sample's counter (values[1], 16 bits; the wire's int16 read
    back as unsigned), or None when there is none or it is not a number."""
    if len(values) < 2:
        return None
    value = float(values[1])
    if not math.isfinite(value):
        return None
    return int(round(value)) % EDGE_COUNTER_MOD


def main(args=None):
    return run(LedCalib, NAME, args)


if __name__ == "__main__":
    sys.exit(main())

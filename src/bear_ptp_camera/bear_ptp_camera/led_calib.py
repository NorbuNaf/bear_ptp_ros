"""Node camera_led_calib: the camera's delay and row time from an LED blinked by led_sync.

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
edges_topic (led_sync's SensorSample per edge, reliable). An image and its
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
reference = the LED's stream ("led_sync:0:0"), other = "camera:<frame_id>",
lag_us = how late the camera's stamps are against the LED (the measured
delay minus the delay the camera node used: > 0 means late, and setting
delay_us to the measured delay makes it ~0), correlation = R^2 of the
row-time line, window_s = the span of the edges measured, reference_samples
= precise edges taken, other_samples = edges measured in frames, valid. And
a log line: the delay_us to put in camera.yaml, how late the stamps are
now, the row time and the readout_us to put there, rising and falling
apart, the fit's rms, and the edges skipped by reason. /diagnostics at 1 Hz: "camera_led_calib:
calibration". csv_path, if set, gets one line per measured edge.

The LED's edges and the frames must be stamped on the same clock: run
led_sync on the host that owns the camera (or on one chrony keeps within a
few microseconds of it, and then the measured delay includes their offset).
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
from .common import (DIAGNOSTICS_PERIOD_S, OK, WARN, declare_number, declare_string, qos,
                     refuse_sim_time, run, set_stamp, status, system_clock)
from .led_analysis import FIT_RESTARTED, Edge, FitWatch, FrameRows, LedCalibrator
from .timing import time_fields_to_us

NAME = "camera_led_calib"
DIAG = "camera_led_calib: calibration"
DEFAULT_REFERENCE = "led_sync:0:0"   # led_sync's stream id, until an edge says otherwise
REDUCES = (1, 2, 4, 8)
STATUS_PRECISE = 0                   # led_sync's SensorSample.status for a tight bracket

# QoS: images as the calibration tools take them (best effort hears either
# kind of publisher); timing and edges reliable, deep enough for a second.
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
                 math.isfinite(self.settle_s) and self.settle_s >= 0, ">= 0")):
            if not ok:
                raise ValueError("parameter %s: %r must be %s" % (name, value, need))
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
        self.reference = DEFAULT_REFERENCE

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
            SensorSample, self.edges_topic, self.on_edge, qos(EDGES_QOS_DEPTH, True)))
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
            "LED calibration: frames %s/compressed + %s, edges %s -> %s every %.1f s; "
            "measuring once the camera's frame fit has settled (FrameTiming.fit_settled)%s, "
            "decoding frames within %.0f ms of an edge at reduce %d, gamma %.2f; valid after "
            "%d edges%s" % (
                self.image_topic.rstrip("/"), self.timing_topic, self.edges_topic,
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
        if len(msg.values) < 1:
            with self.lock:
                self.malformed += 1
            return
        stamp = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        precise = int(msg.status) == STATUS_PRECISE
        edge = Edge(stamp, float(msg.values[0]) > 0.5, precise)
        self.reference = "%s:%d:%d" % (msg.source, msg.node, msg.report)
        with self.lock:
            self.edges += 1
            if not precise:
                self.imprecise += 1
            self.last_edge_us = self.now_us()
            if not self.fit.accepts_edge(stamp, self.max_lag_us):
                # Its window reaches frames of an unsettled fit: not fed to
                # the calibrator, whose counts then speak of settled frames only.
                self.edges_before_fit += 1
                return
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
        if result["delay_us"] is None:
            return "%s vs %s: %s; %d frames, %d edges so far; skipped: %s" % (
                self.other(), self.reference, result["reason"], self.frames, self.edges,
                skipped)
        lag = result["lag_us"]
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
                result["measured_exposure_us"], skipped))
        return line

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
                ("malformed", self.malformed), ("measured", self.measured),
                ("csv_rows", self.csv_rows), ("last_error", self.last_error),
            ]
            last_frame, last_edge = self.last_frame_us, self.last_edge_us
            decode_errors, decoded = self.decode_errors, self.decoded
            images, timings = self.images, self.timings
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
        elif quiet_edges:
            level, message = WARN, "no LED edges on %s" % self.edges_topic
        elif not measuring:
            level, message = WARN, result["reason"]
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


def main(args=None):
    return run(LedCalib, NAME, args)


if __name__ == "__main__":
    sys.exit(main())

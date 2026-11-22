"""Node uvc_camera: a UVC camera's frames on ROS, each stamped with the instant it was exposed.

Every frame goes out stamped with T, the instant its MIDDLE row was
mid-exposure, on this host's system realtime clock (FrameTiming.clock
CLOCK_HOST): the clock a direct IMU on this host stamps its samples on, and
with bear-mesh-time.service (a mesh child steering chrony) the radio
mesh's clock. Then a frame and an IMU sample with the same stamp saw the
same instant, to within what the camera's delay calibration leaves. Not
so when the direct IMU has a mesh child of its own (mesh_clock_port,
MESH_CLOCK_PORT in docker/.env): it then stamps on its own fit of the
mesh's clock (CLOCK_MESH_FIT) and leaves the system clock alone, so its
samples and these frames are on two clocks, apart by this host's offset
from the mesh (1.37 ms over Wi-Fi with chrony, as measured in the README),
and the LED calibration cannot see that offset (the LED's edges are
stamped on this host's clock too). On a host that runs the camera, put
the system clock on the mesh (bear-mesh-time.service) instead. Per frame
(timing.py has the reasons):

    k_raw  = the driver's stamp (CLOCK_MONOTONIC) moved onto the free-running
             clock (CLOCK_MONOTONIC_RAW) with the offset read right after
             the frame was dequeued
    F      = k_raw de-jittered by the frame-period fit (timing.FrameClock,
             the lower envelope of a line through the frames' times; with
             dejitter off, k_raw itself), moved onto the realtime clock with
             the offset read at the same moment
    stamp  = F - delay_us - exposure_us / 2       (timing.frame_stamp_us)

The fit places each frame on its grid by the driver's frame sequence
number (v4l2_buffer.sequence: uvcvideo counts every frame the camera sends,
however late the USB interrupt handling stamped it), so a frame delivered a
period or more late still goes out on its own grid point; FrameTiming's
provisional marks the frames whose place is still open (timing.FrameClock).
The stamps of a stream are strictly increasing: one that would not be
later than the stream's previous stamp (the clock offsets are rounded to
the microsecond per frame) goes out 1 us after it, unless it is a period or
more earlier, which only a step of the system clock does (then it goes out
as it is, and is counted in stamp_steps_back).

delay_us is the camera's pipeline delay from the middle row's readout to the
driver's stamp: a constant for a camera, mode and driver setting, measured
by camera_led_calib (or roughly by camera_tap_calib), and possibly
negative. Until it is set (0) the stamps are late by that delay, and
/diagnostics says "not calibrated". exposure_us is the exposure the camera
was set to (manual) or reports (auto: polled at exposure_poll_hz); half of
it takes the end of the middle row's exposure back to its middle. Under
auto exposure a value is known (FrameTiming.exposure_known) only while the
polls keep it fresh: with exposure_poll_hz 0 it is read once, when the
camera opens, and every frame's exposure is a guess.

Every parameter is read once, at start (they are declared read-only, so
`ros2 param set` is refused rather than accepted and ignored): change
camera.yaml or the launch arguments and restart the node.

Published, every frame with the same header (stamp and frame_id):
  image_topic + "/compressed"  sensor_msgs/CompressedImage, format "jpeg": the
                               camera's MJPEG frame as it came, with the
                               standard Huffman tables inserted when the
                               camera left them out (insert_dht)
  image_topic                  sensor_msgs/Image, only with publish_raw: rgb8
                               decoded from MJPEG (Pillow), or yuv422_yuy2 as
                               the camera sent it
  camera_info_topic            sensor_msgs/CameraInfo (camera_info_path, else
                               uncalibrated zeros of the frame's size);
                               image_transport matches it to the image by
                               the exact stamp
  timing_topic                 bear_ptp_msgs/FrameTiming: how the stamp was
                               made (driver stamp, fitted stamp, delay,
                               exposure, sequence, skips), so the timing can
                               be checked and calibrated without decoding
                               an image
/diagnostics at 1 Hz: "uvc_camera: device" (ERROR while the camera is
down; WARN while the exposure is unknown or stale) and "uvc_camera:
timing" (WARN while delay_us is 0, the fit is not ready, the fit is ready
but not settled -- exactly while FrameTiming.fit_settled is false: it has
not yet held the true line for 10 s, or cannot, because the frame rate is
too close to the USB URB lock for fit_window_s -- or frames were skipped,
went out on a grid point later found wrong, or went out provisional within
a second of a drop the frame sequence did not show, in the last second; or
the frame sequence counts twice per frame).

Threads:
- capture: opens the camera (capture.make_source; again every retry_s
  after a failure, each new failure logged once), reads frames, computes
  each stamp right away and hands the frame to the publisher through a
  queue of QUEUE_FRAMES. When the queue is full the OLDEST frame is
  dropped (and counted): a slow publisher (a raw decode, a congested
  network) costs frames, never the capture thread's place in the stream;
  the driver would otherwise run out of buffers and drop frames itself.
- publisher: builds and publishes the messages. Every uint8[] field is
  filled with an array.array('B') (never bytes: the generated setter then
  checks each byte in Python, ~10 ms per 300 KB frame on an M4).
- the executor: diagnostics, and the exposure poll under auto exposure.

Counters are touched by more than one thread, so they live under one lock.
"""

import array
import collections
import math
import sys
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header

from bear_ptp_msgs.msg import FrameTiming

from . import jpeg
from .camera_info import blank_camera_info, load_camera_info
from .capture import FAKE_DEVICE, JPEG_FORMATS, CameraSettings, make_source
from .common import (DIAGNOSTICS_PERIOD_S, ERROR, OK, WARN, declare_bool, declare_number,
                     declare_string, qos, refuse_sim_time, run, set_stamp, status, string_list,
                     system_clock, worst)
from .timing import (CLOCK_HOST, DROP_PROBATION_US, SETTLE_CONFIRM_S, SLOPE_WINDOWS, FrameClock,
                     frame_stamp_us, stampable, urb_wander)

# Frames waiting for the publisher; when full, the oldest is dropped.
QUEUE_FRAMES = 4
# How long one read waits for a frame (s): the capture thread notices a
# stop request at least this often.
READ_TIMEOUT_S = 0.2
# No frame for this many periods (and at least STALL_MIN_S): the stream is
# taken for dead and the camera opened again.
STALL_PERIODS = 30
STALL_MIN_S = 2.0
# How long close() waits for each thread (s): an open() of a USB camera
# can take a second.
JOIN_TIMEOUT_S = 3.0
# FrameClock's min_span_s (s): the fit is ready once its frames span this
# much (or the whole window, if that is shorter).
FIT_MIN_SPAN_S = 1.0
# Under auto exposure, a value read back is current for this many polls
# (and at least EXPOSURE_FRESH_MIN_S): after that FrameTiming says the
# exposure is not known. Two, so that one late poll does not flip it.
EXPOSURE_FRESH_POLLS = 2
EXPOSURE_FRESH_MIN_S = 0.5
# The longest fit_window_s the URB warning suggests (s): a cycle longer
# than this is a camera on the URB lock, which no practical window holds.
SUGGEST_WINDOW_MAX_S = 1800.0
UINT32 = 0xFFFFFFFF
# FrameClock's counters, summed over the streams (a fresh fit per open).
FIT_COUNTERS = ("skipped", "late_frames", "provisional_frames", "probation_frames",
                "unseen_skips", "sequence_ahead", "bumped")


class CameraStalled(RuntimeError):
    """The camera stopped delivering frames without an error."""


def uint8_array(data):
    """A uint8[] field's value without the generated setter's per-byte
    check: array.array('B') is stored as it is (one memcpy here)."""
    out = array.array("B")
    out.frombytes(data)
    return out


class DropOldestQueue:
    """A bounded queue that makes room by dropping its OLDEST item."""

    def __init__(self, size):
        self._items = collections.deque()
        self._size = int(size)
        self._cond = threading.Condition()
        self._closed = False
        self.dropped = 0

    def put(self, item):
        """Queue item; True when an older one was dropped for it."""
        with self._cond:
            dropped = len(self._items) >= self._size
            if dropped:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._cond.notify()
            return dropped

    def get(self):
        """The oldest item, waiting for one; None once closed."""
        with self._cond:
            while not self._items and not self._closed:
                self._cond.wait()
            if self._closed:
                return None
            return self._items.popleft()

    def close(self):
        with self._cond:
            self._closed = True
            self._items.clear()
            self._cond.notify_all()

    def __len__(self):
        with self._cond:
            return len(self._items)


class _Stamped:
    """A frame and everything worked out for it on the capture thread."""

    __slots__ = ("frame", "stamp_us", "kernel_real_us", "fitted_real_us", "fit", "fit_ready",
                 "fit_settled", "exposure_us", "exposure_known", "skipped", "jpeg_ok")

    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


class UvcCamera(Node):
    """source_factory(settings) -> a capture source (open/read/exposure/
    close, as capture.V4l2Source), used instead of capture.make_source
    (tests)."""

    def __init__(self, source_factory=None, **kwargs):
        super().__init__("uvc_camera", **kwargs)
        refuse_sim_time(self, "uvc_camera")
        self._source_factory = source_factory or make_source

        device = declare_string(
            self, "device", "",
            "camera: a path (prefer /dev/v4l/by-path or by-id), \"\" = the first capture device "
            "offering pixel_format, \"fake\" = a synthetic camera").strip()
        width = declare_number(self, "width", 1920, int, "image width, pixels")
        height = declare_number(self, "height", 1080, int, "image height, pixels")
        fps = declare_number(self, "fps", 30.0, float, "frame rate (the camera's nearest mode)")
        pixel_format = declare_string(self, "pixel_format", "MJPG",
                                      "fourcc: MJPG (passed through) or YUYV").strip()
        buffers = declare_number(
            self, "buffers", 4, int,
            "driver buffers, 1-32 (4 or more keeps one free when a frame starts: uvcvideo "
            "drops a frame that finds none)")
        exposure_us = declare_number(self, "exposure_us", 0.0, float,
                                     "exposure time, us; 0 = auto exposure")
        dynamic_framerate = declare_bool(
            self, "dynamic_framerate", False,
            "let the camera lower its frame rate in the dark (exposure_dynamic_framerate)")
        controls = string_list(self, "controls", [],
                               "extra V4L2 controls as key=value, set last (e.g. gain=10)")
        self.delay_us = declare_number(
            self, "delay_us", 0.0, float,
            "pipeline delay from the middle row's readout to the driver's stamp, us "
            "(camera_led_calib measures it; may be negative)")
        self.readout_us = declare_number(
            self, "readout_us", 0.0, float,
            "first to last row's readout span, us (0 = unknown); published in FrameTiming")
        self.exposure_poll_hz = declare_number(
            self, "exposure_poll_hz", 5.0, float,
            "how often the exposure is read under auto exposure, Hz (0 = only when the "
            "camera opens, and then FrameTiming.exposure_known is false: a guess)")
        self.dejitter = declare_bool(self, "dejitter", True,
                                     "remove delivery jitter with the frame-period fit")
        # 120 s, not FrameClock's 10: the frames sample only m phases of
        # uvcvideo's 4 ms URB (3 at 30 fps), and the least-delayed of them
        # climbs through 4000/m us (1.33 ms at 30 fps) and drops back once
        # every (4000/m) / (ppm off the URB lock) s: 33 s for a 30 fps
        # camera 40 ppm off. A 10 s window follows that drift (stamps wander
        # by up to ~1.33 ms). The fit takes its slope over SLOPE_WINDOWS
        # windows and the line through the window's lowest frame, which
        # holds it within 50 us of the true line plus a constant once one
        # cycle fits in the window, after two cycles (timing.FrameClock):
        # with 120 s, a 30 fps camera at least 11 ppm off the lock (5.6 at
        # 60 fps, 2.8 at 120, 33 at 25 or 50 fps). The timing diagnostics
        # say when the fit is still settling, or when the camera is closer
        # to the lock than the window can hold.
        self.fit_window_s = declare_number(self, "fit_window_s", 120.0, float,
                                           "frame-period fit window, s: holds the stamps on "
                                           "the true line once one URB phase cycle fits in it "
                                           "(/diagnostics says when not)")
        self.fit_min_frames = declare_number(
            self, "fit_min_frames", 30, int,
            "frames (spanning 1 s, or the whole window if shorter) before the fit is used")
        self.fit_early_reset_us = declare_number(
            self, "fit_early_reset_us", 1000, float,
            "frames this much earlier than the fit, twice in a row, restart it; so does one "
            "frame this much more than 4000/m + 500 us early: for the grid point the driver's "
            "sequence gives, or (placed by time) for the grid point after the latest with no "
            "skip to move back into, or, within %g s of an unseen drop or skip, for its grid "
            "point on the line from before it, us" % (DROP_PROBATION_US / 1e6))
        self.frame_id = declare_string(self, "frame_id", "camera")
        self.image_topic = declare_string(self, "image_topic", "/camera/image_raw").strip()
        self.camera_info_topic = declare_string(self, "camera_info_topic",
                                                "/camera/camera_info").strip()
        self.timing_topic = declare_string(self, "timing_topic", "/camera/frame_timing").strip()
        self.publish_compressed = declare_bool(self, "publish_compressed", True)
        self.publish_raw = declare_bool(
            self, "publish_raw", False,
            "also publish sensor_msgs/Image on image_topic (MJPEG decoded to rgb8: costly)")
        self.insert_dht = declare_bool(
            self, "insert_dht", True,
            "add the standard Huffman tables to MJPEG frames that leave them out")
        self.camera_info_path = declare_string(
            self, "camera_info_path", "", "camera_calibration yaml; \"\" = uncalibrated").strip()
        image_qos_depth = declare_number(self, "image_qos_depth", 2, int)
        image_reliable = declare_bool(self, "image_reliable", True,
                                      "false = best effort (a lossy Wi-Fi link)")
        timing_qos_depth = declare_number(self, "timing_qos_depth", 100, int)
        timing_reliable = declare_bool(self, "timing_reliable", True)
        self.retry_s = declare_number(self, "retry_s", 2.0, float,
                                      "seconds between attempts to open the camera")

        for name, value, ok, need in (
                ("delay_us", self.delay_us, math.isfinite(self.delay_us), "finite"),
                ("readout_us", self.readout_us,
                 math.isfinite(self.readout_us) and self.readout_us >= 0, ">= 0"),
                ("exposure_poll_hz", self.exposure_poll_hz,
                 math.isfinite(self.exposure_poll_hz) and self.exposure_poll_hz >= 0,
                 ">= 0 (0 = never)"),
                ("image_qos_depth", image_qos_depth, image_qos_depth >= 1, ">= 1"),
                ("timing_qos_depth", timing_qos_depth, timing_qos_depth >= 1, ">= 1"),
                ("retry_s", self.retry_s, math.isfinite(self.retry_s) and self.retry_s > 0,
                 "> 0"),
                ("image_topic", self.image_topic, bool(self.image_topic), "a topic name"),
                ("camera_info_topic", self.camera_info_topic, bool(self.camera_info_topic),
                 "a topic name"),
                ("timing_topic", self.timing_topic, bool(self.timing_topic), "a topic name")):
            if not ok:
                raise ValueError("parameter %s: %r must be %s" % (name, value, need))
        try:
            self.settings = CameraSettings(
                device=device, width=width, height=height, fps=fps, pixel_format=pixel_format,
                buffers=buffers, exposure_us=exposure_us, dynamic_framerate=dynamic_framerate,
                controls=tuple(controls))
        except ValueError as exc:
            raise ValueError("camera parameters: %s" % exc) from None
        # The fit's parameters, checked now by building one (FrameClock
        # names what is wrong); a fresh one is built at every open.
        try:
            self._new_clock(self.settings.period_us)
        except ValueError as exc:
            raise ValueError("fit parameters (fit_window_s, fit_min_frames, "
                             "fit_early_reset_us): %s" % exc) from None
        if self.publish_raw and self.settings.pixel_format in JPEG_FORMATS:
            try:
                import PIL.Image  # noqa: F401  (decode_rgb needs it, every frame)
            except ImportError:
                raise ValueError("parameter publish_raw: decoding MJPEG needs Pillow "
                                 "(python3-pil)") from None
        self.calibration = None
        if self.camera_info_path:
            try:
                self.calibration = load_camera_info(self.camera_info_path)
            except OSError as exc:
                raise ValueError("parameter camera_info_path: cannot read %s: %s" % (
                    self.camera_info_path, exc.strerror or exc)) from None
            except ValueError as exc:
                raise ValueError("parameter camera_info_path: %s" % exc) from None

        self.lock = threading.Lock()
        self.source = None            # the open source (None while down)
        self.opened = None            # its OpenedCamera (the last one, kept while down)
        self.clock = None             # FrameClock of the current stream
        self.link_error = None        # why the camera is down, None while up
        self.link_errors = 0
        self.opens = 0
        self.frames = 0               # frames read from the camera
        self.published = 0            # frames published
        self.corrupt = 0              # error-flagged, empty, or not a JPEG: not published
        self.driver_dropped = 0       # sequence-number gaps: frames the driver dropped
        self.unstampable = 0          # stamps outside what a Time can hold
        self.publish_errors = 0
        self.raw_errors = 0
        self.dht_inserted = 0
        # FrameClock counters (FIT_COUNTERS) of the fits of earlier streams.
        self._fit_before = dict.fromkeys(FIT_COUNTERS, 0)
        self._prev_seq = None
        self._last_stamp = None       # the stream's latest stamp queued (capture thread)
        self.stamps_bumped = 0        # stamps moved to 1 us after the previous one
        self.stamp_steps_back = 0     # stamps a period or more before the previous one
        # Exposure for the stamps: the last value known (or the parameter, a
        # guess until the camera says), whether the camera said it, and when
        # (time.monotonic(); under auto exposure it is current only while
        # the polls keep it fresh: _exposure_current).
        self._exposure_us = self.settings.exposure_us
        self._exposure_known = False
        self._exposure_read_at = None
        self._window_fit = dict.fromkeys(FIT_COUNTERS, 0)   # the totals at the previous array
        # The diagnostics window (since the previous array).
        self._window_start = time.monotonic()
        self._window_frames = 0
        self._window_latency = []
        self._window_driver_dropped = 0
        self._capture_cpu_ns = 0
        self._capture_cpu_frames = 0
        self._publish_cpu_ns = 0
        self._publish_cpu_frames = 0
        self._last_logged_error = None
        self._warned = 0              # warnings of the current OpenedCamera already logged
        self._info_cache = {}         # (width, height) -> CameraInfo (header set per frame)
        self._system_clock = system_clock()

        self._stop = threading.Event()
        self._closing = False
        self._closed = False
        self._close_lock = threading.Lock()
        self._queue = DropOldestQueue(QUEUE_FRAMES)

        self.image_qos = qos(image_qos_depth, image_reliable)
        self.timing_qos = qos(timing_qos_depth, timing_reliable)
        self.compressed_topic = self.image_topic.rstrip("/") + "/compressed"
        self.compressed_pub = (self.create_publisher(CompressedImage, self.compressed_topic,
                                                     self.image_qos)
                               if self.publish_compressed else None)
        self.raw_pub = (self.create_publisher(Image, self.image_topic, self.image_qos)
                        if self.publish_raw else None)
        self.info_pub = self.create_publisher(CameraInfo, self.camera_info_topic, self.image_qos)
        self.timing_pub = self.create_publisher(FrameTiming, self.timing_topic, self.timing_qos)
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)

        s = self.settings
        self.get_logger().info(
            "camera %s: %dx%d %s at %g fps, exposure %s, delay_us %g%s, readout_us %g, dejitter "
            "%s; -> %s%s, %s, %s (images %s depth %d)" % (
                s.device or "auto (the first capture device offering %s)" % s.pixel_format,
                s.width, s.height, s.pixel_format, s.fps,
                "%g us (manual)" % s.exposure_us if s.exposure_us > 0 else
                "auto (polled at %g Hz)" % self.exposure_poll_hz,
                self.delay_us, " (NOT CALIBRATED)" if self.delay_us == 0 else "",
                self.readout_us,
                "on (window %g s)" % self.fit_window_s if self.dejitter else "off",
                self.compressed_topic if self.publish_compressed else "(no compressed images)",
                ", " + self.image_topic if self.publish_raw else "",
                self.camera_info_topic, self.timing_topic,
                "reliable" if image_reliable else "best effort", image_qos_depth))
        if s.device == FAKE_DEVICE:
            self.get_logger().warn("device \"fake\": synthetic frames, no camera")
        if s.exposure_us == 0 and self.exposure_poll_hz == 0:
            self.get_logger().warn(
                "auto exposure with exposure_poll_hz 0: the exposure is read only when the "
                "camera opens, and the stamps keep that value after auto exposure changes it "
                "(FrameTiming.exposure_known false); set exposure_us for timed work")
        if not self.publish_compressed and not self.publish_raw:
            self.get_logger().warn("publish_compressed and publish_raw are both false: only "
                                   "CameraInfo and FrameTiming go out")
        if self.calibration is not None:
            self.get_logger().info("camera info from %s: %dx%d %s" % (
                self.camera_info_path, self.calibration["width"], self.calibration["height"],
                self.calibration["camera_name"] or "(unnamed)"))

        self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S, self.publish_diagnostics)
        self.exposure_timer = None
        if s.exposure_us == 0 and self.exposure_poll_hz > 0:
            self.exposure_timer = self.create_timer(1.0 / self.exposure_poll_hz,
                                                    self.poll_exposure)
        self._publisher = threading.Thread(target=self._publish_loop, daemon=True,
                                           name="uvc_camera_publish")
        self._capture = threading.Thread(target=self._capture_loop, daemon=True,
                                         name="uvc_camera_capture")
        self._publisher.start()
        self._capture.start()

    def _new_clock(self, period_us):
        return FrameClock(period_us, window_s=self.fit_window_s,
                          min_frames=self.fit_min_frames,
                          min_span_s=min(FIT_MIN_SPAN_S, self.fit_window_s),
                          early_reset_us=self.fit_early_reset_us)

    # -- the capture thread ---------------------------------------------------------------

    def _capture_loop(self):
        while not self._stop.is_set():
            source = None
            try:
                source = self._source_factory(self.settings)
                opened = source.open()
            except Exception as exc:
                if source is not None:
                    self._close_source(source)
                self._failed(exc)
                self._stop.wait(self.retry_s)
                continue
            try:
                self._started(source, opened)
                self._stream(source, opened)
            except Exception as exc:
                if not self._stop.is_set():
                    self._failed(exc)
            finally:
                with self.lock:
                    if self.source is source:
                        self.source = None
                self._close_source(source)
            if not self._stop.is_set():
                self._stop.wait(self.retry_s)

    @staticmethod
    def _close_source(source):
        try:
            source.close()
        except Exception:
            pass

    def _failed(self, exc):
        message = "%s: %s" % (type(exc).__name__, exc)
        with self.lock:
            self.link_error = message
            self.link_errors += 1
        if self._closing:
            return
        # Retried every retry_s: each new failure is logged once, the same
        # one repeating (a camera still unplugged) only at debug level.
        if message != self._last_logged_error:
            self._last_logged_error = message
            self.get_logger().error("camera %s: %s; retrying every %.1f s" % (
                self.settings.device or "(auto)", message, self.retry_s))
        else:
            self.get_logger().debug("camera still failing: %s" % message)
        self.publish_diagnostics()

    def _started(self, source, opened):
        clock = self._new_clock(opened.period_us)
        try:
            exposure, known = source.exposure()
        except Exception:
            exposure, known = None, False
        read_at = time.monotonic()
        with self.lock:
            if self.clock is not None:
                for key in FIT_COUNTERS:
                    self._fit_before[key] += getattr(self.clock, key)
            self.clock = clock
            self.source = source
            self.opened = opened
            self.opens += 1
            was_down = self.link_error is not None
            self.link_error = None
            self._prev_seq = None
            self._set_exposure(exposure, known, read_at)
            self._warned = len(opened.warnings)
        # A new stream: its stamps need only increase from its own first one.
        self._last_stamp = None
        self._last_logged_error = None
        log = self.get_logger()
        log.info("camera %s%s: %s (%s, %s), %dx%d %s at %.3f fps (period %.1f us), exposure %s; "
                 "set: %s" % (
                     opened.path, " again" if was_down else "", opened.card, opened.driver,
                     opened.bus_info or "-", opened.width, opened.height, opened.pixel_format,
                     opened.fps, opened.period_us, _exposure_text(opened),
                     ", ".join(opened.applied) or "nothing"))
        for warning in opened.warnings:
            log.warn("camera %s: %s" % (opened.path, warning))
        if self.publish_compressed and not opened.jpeg:
            log.warn("the camera delivers %s, not MJPEG: no CompressedImage is published" %
                     opened.pixel_format)
        if self.publish_raw and not opened.jpeg and opened.pixel_format != "YUYV":
            log.warn("no raw Image for %s frames (MJPG and YUYV only)" % opened.pixel_format)

    def _stream(self, source, opened):
        stall_s = max(STALL_MIN_S, STALL_PERIODS * opened.period_us / 1e6)
        last = time.monotonic()
        cpu_mark = time.thread_time_ns()
        while not self._stop.is_set():
            frame = source.read(READ_TIMEOUT_S)
            now = time.monotonic()
            if frame is None:
                if now - last > stall_s:
                    raise CameraStalled("no frame for %.1f s" % (now - last))
                continue
            last = now
            self._frame(frame, opened)
            if len(opened.warnings) > self._warned:
                for warning in opened.warnings[self._warned:]:
                    self.get_logger().warn("camera %s: %s" % (opened.path, warning))
                self._warned = len(opened.warnings)
            cpu = time.thread_time_ns()
            with self.lock:
                self._capture_cpu_ns += cpu - cpu_mark
                self._capture_cpu_frames += 1
            cpu_mark = cpu

    def _frame(self, frame, opened):
        """Stamp one frame and queue it for the publisher (capture thread)."""
        clocks = frame.clocks
        sequence = int(frame.sequence) & UINT32
        jpeg_ok = frame.pixel_format in JPEG_FORMATS and jpeg.is_jpeg(frame.data)
        bad = frame.error or frame.empty or (frame.pixel_format in JPEG_FORMATS and not jpeg_ok)
        with self.lock:
            self.frames += 1
            self._window_frames += 1
            # A sequence the fit no longer trusts counts more than frames:
            # its gaps are not drops.
            if self._prev_seq is not None and self.clock.sequence_trusted:
                gap = (sequence - self._prev_seq - 1) & UINT32
                if 0 < gap < 1 << 31:   # a backwards jump is a restarted counter, not a gap
                    self.driver_dropped += gap
                    self._window_driver_dropped += gap
            self._prev_seq = sequence
            if bad:
                # Not fed to the fit either: its sequence number is a gap
                # there, a skipped frame.
                self.corrupt += 1
                return

        if frame.kernel_clock == "monotonic":
            k_raw = clocks.mono_to_raw(frame.kernel_us)
        elif frame.kernel_clock == "realtime":
            k_raw = int(frame.kernel_us) - clocks.real_us + clocks.raw_us
        else:   # "dequeue": no usable driver stamp
            k_raw = clocks.raw_us
        with self.lock:
            fit = self.clock.add(k_raw, sequence)
            skipped = self._fit_before["skipped"] + self.clock.skipped
            exposure = self._exposure_us
            known = self._exposure_known and self._exposure_current(time.monotonic())
        fitted_raw = fit.fitted_us if self.dejitter else k_raw
        fitted_real = clocks.raw_to_real(fitted_raw)
        kernel_real = clocks.raw_to_real(k_raw)
        stamp = frame_stamp_us(fitted_real, self.delay_us, exposure)
        stamp, back_us = self._increasing(stamp, opened.period_us)
        if back_us:
            self.get_logger().warn(
                "frame %d's stamp is %.3f s before the previous frame's: the system clock "
                "stepped back? (published as it is)" % (sequence, back_us / 1e6))
        if not all(map(stampable, (stamp, kernel_real, fitted_real, clocks.real_us))):
            with self.lock:
                self.unstampable += 1
            return
        self._last_stamp = stamp
        self._queue.put(_Stamped(frame=frame, stamp_us=stamp, kernel_real_us=kernel_real,
                                 fitted_real_us=fitted_real, fit=fit,
                                 fit_ready=bool(self.dejitter and fit.ready),
                                 fit_settled=bool(self.dejitter and fit.settled),
                                 exposure_us=exposure, exposure_known=known, skipped=skipped,
                                 jpeg_ok=jpeg_ok))

    def _increasing(self, stamp, period_us):
        """(stamp, back_us): the stamp, moved to 1 us after the stream's
        previous one when it is not later than that (capture thread).

        The fit's times are strictly increasing, but the realtime offset is
        rounded to the microsecond per frame, chrony slews it between
        frames, and the exposure (half of which is subtracted) may grow
        between two frames the fit put 1 us apart: each can leave a stamp
        on or a few microseconds before the previous one, which would pair
        two images with one stamp downstream. A stamp a period or more
        before the previous one is a step of the system clock, which every
        stamp on that clock takes (the IMU's too); it goes out as it is,
        back_us says by how much, and the order starts again from it."""
        last = self._last_stamp
        if last is None or stamp > last:
            return stamp, 0
        if last - stamp < period_us:
            with self.lock:
                self.stamps_bumped += 1
            return last + 1, 0
        with self.lock:
            self.stamp_steps_back += 1
        return stamp, last - stamp

    # -- the exposure (executor) ----------------------------------------------------------

    def _set_exposure(self, value, known, read_at):
        """Under the lock. An unknown value keeps the last one as the guess;
        a known one was read at read_at (time.monotonic())."""
        if value is not None:
            self._exposure_us = float(value)
        self._exposure_known = bool(known and value is not None)
        if self._exposure_known:
            self._exposure_read_at = read_at

    def _exposure_current(self, now):
        """Under the lock. Whether the exposure last read is still the
        camera's: always for a manual (or no) exposure control, which only
        changes when the node sets it; under auto exposure only while the
        polls keep it fresh, so never with exposure_poll_hz 0 (auto exposure
        moves it, and the stamps would keep the value read at the open)."""
        opened = self.opened
        if opened is None or opened.exposure_mode != "auto":
            return True
        if self.exposure_poll_hz <= 0 or self._exposure_read_at is None:
            return False
        fresh_s = max(EXPOSURE_FRESH_POLLS / self.exposure_poll_hz, EXPOSURE_FRESH_MIN_S)
        return now - self._exposure_read_at <= fresh_s

    def poll_exposure(self):
        """Read the camera's current exposure (auto exposure only)."""
        with self.lock:
            source, opened = self.source, self.opened
        if source is None or opened is None or opened.exposure_mode != "auto":
            return
        try:
            value, known = source.exposure()
        except Exception:
            value, known = None, False
        read_at = time.monotonic()
        with self.lock:
            if self.source is source:
                self._set_exposure(value, known, read_at)

    # -- the publisher thread -------------------------------------------------------------

    def _publish_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._closing:
                continue
            cpu = time.thread_time_ns()
            try:
                self._publish(item)
            except Exception as exc:
                with self.lock:
                    self.publish_errors += 1
                    first = self.publish_errors == 1
                # A publish racing shutdown is not an error worth reporting.
                if not self._closing and self.context.ok():
                    log = self.get_logger().error if first else self.get_logger().debug
                    log("publishing frame %d failed: %s: %s" % (
                        item.frame.sequence, type(exc).__name__, exc))
            cpu = time.thread_time_ns() - cpu
            with self.lock:
                self._publish_cpu_ns += cpu
                self._publish_cpu_frames += 1

    def _publish(self, item):
        frame = item.frame
        header = Header()
        set_stamp(header.stamp, item.stamp_us)
        header.frame_id = self.frame_id
        data = frame.data
        if item.jpeg_ok and (self.compressed_pub is not None or self.raw_pub is not None):
            if self.insert_dht:
                fixed = jpeg.ensure_dht(data)
                if fixed is not data:
                    data = fixed
                    with self.lock:
                        self.dht_inserted += 1
        if self.compressed_pub is not None and item.jpeg_ok:
            msg = CompressedImage()
            msg.header = header
            msg.format = "jpeg"
            msg.data = uint8_array(data)
            self.compressed_pub.publish(msg)
        if self.raw_pub is not None:
            self._publish_raw(header, frame, data)
        info = self._camera_info(frame.width, frame.height)
        info.header = header
        self.info_pub.publish(info)
        self.timing_pub.publish(self._timing(header, item))
        received = frame.clocks.real_us
        with self.lock:
            self.published += 1
            self._window_latency.append(received - item.stamp_us)

    def _publish_raw(self, header, frame, data):
        try:
            if frame.pixel_format in JPEG_FORMATS:
                pixels = jpeg.decode_rgb(data)
                height, width = int(pixels.shape[0]), int(pixels.shape[1])
                encoding, step = "rgb8", width * 3
            elif frame.pixel_format == "YUYV":
                width, height = frame.width, frame.height
                encoding, step = "yuv422_yuy2", width * 2
                pixels = data
                if len(data) != step * height:
                    raise ValueError("a %dx%d YUYV frame of %d bytes (expected %d)" % (
                        width, height, len(data), step * height))
            else:
                return
        except Exception as exc:
            with self.lock:
                self.raw_errors += 1
                first = self.raw_errors == 1
            if first:
                self.get_logger().error("raw image of frame %d: %s: %s" % (
                    frame.sequence, type(exc).__name__, exc))
            return
        msg = Image()
        msg.header = header
        msg.height = height
        msg.width = width
        msg.encoding = encoding
        msg.is_bigendian = 0
        msg.step = step
        msg.data = uint8_array(pixels)
        self.raw_pub.publish(msg)

    def _camera_info(self, width, height):
        """The CameraInfo for this frame size, built once per size (publisher
        thread only; its header is set per frame)."""
        info = self._info_cache.get((width, height))
        if info is not None:
            return info
        cal = self.calibration
        if cal is not None and (cal["width"], cal["height"]) == (width, height):
            fields = cal
        else:
            if cal is not None:
                self.get_logger().warn(
                    "%s is a calibration for %dx%d, the frames are %dx%d: publishing an "
                    "uncalibrated CameraInfo" % (self.camera_info_path, cal["width"],
                                                 cal["height"], width, height))
            fields = blank_camera_info(width, height)
        info = CameraInfo()
        info.width = int(width)
        info.height = int(height)
        info.distortion_model = fields["distortion_model"]
        info.d = [float(v) for v in fields["d"]]
        info.k = [float(v) for v in fields["k"]]
        info.r = [float(v) for v in fields["r"]]
        info.p = [float(v) for v in fields["p"]]
        self._info_cache[(width, height)] = info
        return info

    def _timing(self, header, item):
        frame, fit = item.frame, item.fit
        msg = FrameTiming()
        msg.header = header
        msg.sequence = int(frame.sequence) & UINT32
        msg.index = int(fit.index) & UINT32
        msg.skipped = int(item.skipped) & UINT32
        msg.width = int(frame.width)
        msg.height = int(frame.height)
        set_stamp(msg.kernel_stamp, item.kernel_real_us)
        set_stamp(msg.fitted_stamp, item.fitted_real_us)
        # A provisional frame keeps fit_ready: camera_led_calib takes a drop
        # of fit_ready for a restart of the fit, and an open index is not
        # one. provisional says it instead (also with dejitter off: the
        # index may still be revised, though the stamp is the driver's).
        msg.fit_ready = item.fit_ready
        msg.fit_settled = item.fit_settled
        msg.provisional = bool(fit.provisional)
        msg.fit_residual_us = float(item.kernel_real_us - item.fitted_real_us)
        msg.period_us = float(fit.period_us)
        msg.delay_us = float(self.delay_us)
        msg.exposure_us = float(item.exposure_us)
        msg.exposure_known = bool(item.exposure_known)
        msg.readout_us = float(self.readout_us)
        set_stamp(msg.received, frame.clocks.real_us)
        msg.clock = CLOCK_HOST
        return msg

    # -- diagnostics (executor) -----------------------------------------------------------

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def publish_diagnostics(self):
        if self._closing:
            return None
        msg = DiagnosticArray()
        set_stamp(msg.header.stamp, self.now_us())
        now = time.monotonic()
        with self.lock:
            elapsed = max(now - self._window_start, 1e-6)
            stats = self.clock.stats() if self.clock is not None else None
            totals = {key: self._fit_before[key] + (stats[key] if stats else 0)
                      for key in FIT_COUNTERS}
            msg.status = [self._device_status(elapsed, now),
                          self._timing_status(stats, totals)]
            # A fresh window for the next array.
            self._window_start = now
            self._window_frames = 0
            self._window_latency = []
            self._window_fit = totals
            self._window_driver_dropped = 0
            self._capture_cpu_ns = self._capture_cpu_frames = 0
            self._publish_cpu_ns = self._publish_cpu_frames = 0
        try:
            self.diag_pub.publish(msg)
        except Exception:  # shutting down under us
            pass
        return msg

    def _device_status(self, elapsed, now):
        opened = self.opened
        up = self.source is not None and self.link_error is None
        fps = self._window_frames / elapsed
        current = self._exposure_current(now)
        values = [
            ("path", opened.path if opened else self.settings.device or "auto"),
            ("card", opened.card if opened else None),
            ("driver", opened.driver if opened else None),
            ("bus_info", opened.bus_info if opened else None),
            ("format", opened.pixel_format if opened else self.settings.pixel_format),
            ("size", "%dx%d" % (opened.width, opened.height) if opened else None),
            ("fps_nominal", "%.3f" % opened.fps if opened else None),
            ("fps_measured", "%.2f" % fps),
            ("link", "up" if up else "down: " + (self.link_error or "opening")),
            ("link_errors", self.link_errors),
            ("opens", self.opens),
            ("frames", self.frames),
            ("published", self.published),
            ("corrupt", self.corrupt),
            ("publish_dropped", self._queue.dropped),
            ("driver_dropped", self.driver_dropped),
            ("unstampable", self.unstampable),
            ("publish_errors", self.publish_errors),
            ("raw_errors", self.raw_errors),
            ("dht_inserted", self.dht_inserted),
            ("publish_queue", len(self._queue)),
            ("timestamp_clock", (opened.timestamp_clock or "-") if opened else None),
            ("timestamp_source", (opened.timestamp_source or "-") if opened else None),
            ("uvcvideo_hwtimestamps", opened.hwtimestamps if opened else None),
            ("exposure_mode", opened.exposure_mode if opened else None),
            ("exposure_us", self._exposure_us),
            ("exposure_known", self._exposure_known and current),
            ("exposure_read_s_ago", "%.2f" % (now - self._exposure_read_at)
             if self._exposure_read_at is not None else None),
            ("capture_cpu_us_per_frame", _per_frame_us(self._capture_cpu_ns,
                                                       self._capture_cpu_frames)),
            ("publish_cpu_us_per_frame", _per_frame_us(self._publish_cpu_ns,
                                                       self._publish_cpu_frames)),
            ("warnings", "; ".join(opened.warnings) if opened and opened.warnings else "none"),
        ]
        hardware_id = (opened.bus_info or opened.path) if opened else self.settings.device
        if not up:
            if self.link_error:
                return status("uvc_camera: device", ERROR, "camera down: " + self.link_error,
                              hardware_id, values)
            return status("uvc_camera: device", WARN, "opening the camera", hardware_id, values)
        levels, problems = [OK], []
        if self._window_frames == 0:
            levels.append(WARN)
            problems.append("no frames in the last %.1f s" % elapsed)
        if not self._exposure_known:
            levels.append(WARN)
            problems.append("exposure unknown (%s): stamps assume %.0f us" % (
                opened.exposure_mode, self._exposure_us))
        elif not current:
            levels.append(WARN)
            if self.exposure_poll_hz <= 0:
                problems.append("exposure unknown (auto, not polled: exposure_poll_hz 0): stamps "
                                "assume %.0f us, read when the camera opened" % self._exposure_us)
            else:
                problems.append("exposure unknown (auto, not read back for %.1f s): stamps "
                                "assume %.0f us" % (now - self._exposure_read_at,
                                                    self._exposure_us))
        if opened.warnings:
            levels.append(WARN)
            problems.append("%d setup warning%s: %s" % (
                len(opened.warnings), "" if len(opened.warnings) == 1 else "s",
                opened.warnings[0]))
        if problems:
            message = "; ".join(problems)
        else:
            message = "%.1f fps, %d published, %d corrupt, %d dropped" % (
                fps, self.published, self.corrupt, self._queue.dropped + self.driver_dropped)
        return status("uvc_camera: device", worst(levels), message, hardware_id, values)

    def _timing_status(self, stats, totals):
        stats = stats or {}
        skipped, late = totals["skipped"], totals["late_frames"]
        skipped_now = skipped - self._window_fit["skipped"]
        late_now = late - self._window_fit["late_frames"]
        provisional_now = totals["provisional_frames"] - self._window_fit["provisional_frames"]
        probation_now = totals["probation_frames"] - self._window_fit["probation_frames"]
        dropped_now = self._window_driver_dropped
        latency = sorted(self._window_latency)
        floor = latency[0] if latency else None
        median = latency[len(latency) // 2] if latency else None
        ready = bool(stats.get("ready"))
        # The same state as FrameTiming.fit_settled (timing.FrameFit.settled).
        settled = bool(self.dejitter and stats.get("settled"))

        def num(key, fmt="%.1f"):
            value = stats.get(key)
            return fmt % value if isinstance(value, (int, float)) else value

        urb = self._urb_wander(stats) if self.dejitter and ready else None
        values = [
            ("dejitter", self.dejitter),
            ("fit_ready", ready),
            ("fit_settled", settled),
            ("fit_held_s", num("held_s")),
            ("fit_frames", stats.get("frames")),
            ("fit_span_s", num("span_s", "%.2f")),
            ("fit_slope_span_s", num("slope_span_s", "%.1f")),
            ("period_us", num("period_us", "%.3f")),
            ("nominal_period_us", num("nominal_period_us", "%.3f")),
            ("rate_ppm", num("rate_ppm", "%.2f")),
            ("urb_phases", stats.get("urb_phases")),
            ("urb_lock_ppm", num("urb_lock_ppm", "%.2f")),
            ("urb_cycle_s", num("urb_cycle_s", "%.0f")),
            ("urb_wander_us", "%.0f" % urb[0] if urb else None),
            ("residual_p50_us", num("residual_p50_us")),
            ("residual_p95_us", num("residual_p95_us")),
            ("residual_max_us", num("residual_max_us")),
            ("resets", stats.get("resets")),
            ("last_reset", stats.get("last_reset") or "-"),
            ("skipped", skipped),
            ("skipped_last_s", skipped_now),
            ("late_frames", late),
            ("late_frames_last_s", late_now),
            ("provisional_frames", totals["provisional_frames"]),
            ("provisional_last_s", provisional_now),
            ("probation_frames", totals["probation_frames"]),
            ("probation_last_s", probation_now),
            ("on_probation", bool(stats.get("on_probation"))),
            ("unseen_skips", totals["unseen_skips"]),
            ("index_source", stats.get("index_source")),
            ("sequence_ahead", totals["sequence_ahead"]),
            ("fit_bumped", totals["bumped"]),
            ("stamps_bumped", self.stamps_bumped),
            ("stamp_steps_back", self.stamp_steps_back),
            ("driver_dropped_last_s", dropped_now),
            ("delay_us", self.delay_us),
            ("readout_us", self.readout_us),
            ("exposure_us", self._exposure_us),
            ("latency_floor_us", floor),
            ("latency_median_us", median),
        ]
        hardware_id = (self.opened.bus_info or self.opened.path) if self.opened else ""
        levels, problems = [OK], []
        if self.delay_us == 0:
            levels.append(WARN)
            problems.append("delay_us not calibrated (0): stamps are late by the camera's "
                            "delay (run camera_led_calib)")
        if self.dejitter and not ready:
            levels.append(WARN)
            problems.append("fitting the frame period (%s frames): stamps not de-jittered yet" %
                            stats.get("frames", 0))
        if self.dejitter and ready and not settled:
            levels.append(WARN)
            problems.append(self._settling_text(stats, urb))
        if skipped_now > 0 or dropped_now > 0:
            levels.append(WARN)
            problems.append("%d frames skipped in the last second (%d dropped by the driver)" % (
                max(skipped_now, dropped_now), dropped_now))
        if late_now > 0:
            levels.append(WARN)
            problems.append("%d frame%s in the last second went out on a grid point found wrong "
                            "later, a whole number of periods off (FrameTiming.provisional "
                            "marked them)" % (late_now, "" if late_now == 1 else "s"))
        if probation_now > 0:
            levels.append(WARN)
            problems.append("%d frame%s in the last second went out provisional, within %g s of "
                            "a frame drop the driver's sequence did not show (placed by time: "
                            "of a skip): latency of whole periods would look the same until it "
                            "ended" % (probation_now, "" if probation_now == 1 else "s",
                                       DROP_PROBATION_US / 1e6))
        if not stats.get("sequence_trusted", True):
            levels.append(WARN)
            problems.append("the driver's frame sequence counted more frames than came (%d "
                            "times; uvcvideo before upstream f078966ca1fb \"media: uvcvideo: Fix "
                            "sequence number when no EOF\" counts a camera that sets no EOF bit "
                            "twice per frame; fixed in 6.12.97, 6.6.145, 6.1.183, 5.15.216 and "
                            "Raspberry Pi's 6.12 kernels from 6.12.97, not in its 6.6.78, so a "
                            "newer kernel counts right): frames are placed by time, and one "
                            "delivered 3/4 of a period late goes out on the next one's grid "
                            "point (provisional)" % totals["sequence_ahead"])
        if problems:
            message = "; ".join(problems)
        elif ready:
            message = "period %.3f us (%+.1f ppm), residual p95 %.0f us, latency floor %s us" % (
                stats["period_us"], stats.get("rate_ppm") or 0.0,
                stats.get("residual_p95_us") or 0.0, floor)
        else:
            message = "dejitter off; latency floor %s us" % floor
        return status("uvc_camera: timing", worst(levels), message, hardware_id, values)

    def _urb_wander(self, stats):
        """(wander_us, settling) of the ready fit against the URB phase
        cycle (timing.urb_wander), or None when its period samples more
        than a dozen URB phases (then nothing to hold)."""
        if stats.get("urb_cycle_s") is None or not stats.get("urb_phases"):
            return None
        return urb_wander(stats["urb_phases"], stats["urb_cycle_s"], self.fit_window_s,
                          stats.get("slope_span_s") or 0.0, SLOPE_WINDOWS)

    def _settling_text(self, stats, urb):
        """Why a ready fit is not settled (FrameTiming.fit_settled false)."""
        if urb is not None and urb[0] > 0:
            return self._urb_text(stats, *urb)
        held = stats.get("held_s")
        if held is not None:
            return ("settling: the fit holds the true line, but has for only %.0f of the %.0f s "
                    "it must before it counts as settled" % (held, SETTLE_CONFIRM_S))
        span = stats.get("slope_span_s") or 0.0
        return ("settling: the frame period samples no USB URB lock, so the fit counts as "
                "settled once its slope has spanned the %g s fit window and held %.0f s more "
                "(%.0f s to go)" % (self.fit_window_s, SETTLE_CONFIRM_S,
                                    max(0.99 * self.fit_window_s - span, 0.0) + SETTLE_CONFIRM_S))

    def _urb_text(self, stats, wander_us, settling):
        """The warning for a fit that does not (yet) hold the true line."""
        m, cycle = stats["urb_phases"], stats["urb_cycle_s"]
        lock = "frame rate %.1f ppm from its USB URB lock (%d phase%s)" % (
            abs(stats["urb_lock_ppm"]), m, "" if m == 1 else "s")
        cycle_text = "%.0f s" % cycle if math.isfinite(cycle) else "never (on the lock)"
        if cycle > self.fit_window_s:
            if cycle <= SUGGEST_WINDOW_MAX_S:
                remedy = "fit_window_s %.0f would hold it, %.0f s after a start" % (
                    math.ceil(cycle * 1.1 / 10.0) * 10.0, 2 * cycle + SETTLE_CONFIRM_S)
            else:
                remedy = "no practical fit_window_s holds it"
            return ("%s: its URB phase cycles every %s, longer than the %g s fit window, so the "
                    "stamps wander by up to %.0f us%s; %s" % (
                        lock, cycle_text, self.fit_window_s, wander_us,
                        " while the fit settles" if settling else "", remedy))
        span = stats.get("slope_span_s") or 0.0
        need = max(self.fit_window_s, 2 * cycle)
        return ("settling: the fit holds the stamps on the true line once it has spanned %.0f s "
                "(%s: its URB phase cycles every %s), and counts as settled %.0f s after that, "
                "%.0f s to go; until then they may wander by up to %.0f us" % (
                    need, lock, cycle_text, SETTLE_CONFIRM_S,
                    max(need - span, 0.0) + SETTLE_CONFIRM_S, wander_us))

    # -- shutdown -------------------------------------------------------------------------

    def close(self):
        """Stop both threads and close the camera; safe to call twice."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._closing = True
        self._stop.set()
        for timer in (self.diag_timer, self.exposure_timer):
            if timer is not None:
                try:
                    timer.cancel()
                except Exception:
                    pass
        current = threading.current_thread()
        if self._capture is not current:
            self._capture.join(JOIN_TIMEOUT_S)
        self._queue.close()
        if self._publisher is not current:
            self._publisher.join(JOIN_TIMEOUT_S)
        if self._capture.is_alive():
            # Stuck in the driver (a USB reset in progress): close it from
            # here as a last resort, so the device is released at exit.
            with self.lock:
                source = self.source
            if source is not None:
                self._close_source(source)


def _exposure_text(opened):
    if opened.exposure_mode == "manual":
        return "%s us (manual)" % ("%.0f" % opened.exposure_us
                                   if opened.exposure_us is not None else "?")
    if opened.exposure_mode == "auto":
        return "auto (%s us now)" % ("%.0f" % opened.exposure_us
                                     if opened.exposure_us is not None else "?")
    return opened.exposure_mode


def _per_frame_us(total_ns, frames):
    return "%.1f" % (total_ns / frames / 1000.0) if frames else None


def main(args=None):
    return run(UvcCamera, "uvc_camera", args)


if __name__ == "__main__":
    sys.exit(main())

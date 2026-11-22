"""A small, low-rate copy of the camera's images for watching it live from another host.

uvc_camera publishes every frame at full size (1920x1080 MJPEG, ~250-450 KB,
~7 MB/s at 30 fps). Over Wi-Fi a subscriber on the PC gets a few frames a
second of that, and the bytes it pulls hold up uvc_camera's publisher thread
until its queue drops frames, for every subscriber, a bag recording on the
Pi included (2026-11-21: 160 frames dropped while the PC watched). This node
runs on the camera's host instead, next to uvc_camera, so the full stream
never leaves the host: it keeps one frame every 1/rate_hz s (5 Hz: every
6th at 30 fps), decodes it at a fraction of its size (libjpeg scales while
decoding: draft mode), shrinks it to `width` pixels wide and publishes it
again as JPEG, ~15-30 KB, on /camera/preview/compressed. At 5 Hz that is
~100 KB/s across the link instead of ~7 MB/s.

Each preview frame carries its source frame's header unchanged (stamp and
frame_id), so it shows the instant the frame was exposed on the camera
host's clock, as the full frame does. camera_view draws it on the PC.

Both ends are best effort by default: the input, so that this node can
never hold up uvc_camera's publisher (a busy moment costs it a preview
frame, never the camera a frame), and the output, so that a slow link drops
preview frames rather than queueing them. A reliable subscriber hears
nothing from a best-effort publisher: set output_reliable for one (rviz2's
default), or subscribe best effort (camera_view does).

Parameters (config/camera.yaml, section camera_preview):
  input_topic      /camera/image_raw/compressed
  output_topic     /camera/preview/compressed
  rate_hz          5.0    preview frames per second at most
  width            480    pixels; the height keeps the frame's aspect
  quality          70     JPEG quality of the preview
  input_reliable   false
  output_reliable  false
"""

import io
import sys
import time

from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from .common import (DIAGNOSTICS_PERIOD_S, OK, WARN, declare_bool, declare_number,
                     declare_string, qos, refuse_sim_time, run, status, system_clock)
from .timing import time_fields_to_us

DIAG = "camera_preview: preview"


class RateGate:
    """Keeps frames at most about 1/rate_hz apart, by their stamps.

    A frame is kept when it is at least a period after the last one kept,
    less a tolerance for the stamps' jitter (10 % of the period, at most
    5 ms): frames 33.5 ms apart are kept every 6th for 5 Hz (201 ms, 4.98
    per second), every 15th for 2 Hz and every 30th for 1 Hz, never one
    early and never drifting a frame late. A stamp earlier than the last
    kept one (the clock stepped back) starts the gate again."""

    MAX_TOLERANCE_US = 5000.0

    def __init__(self, rate_hz):
        if not rate_hz > 0:
            raise ValueError("rate_hz must be positive, not %r" % rate_hz)
        period_us = 1e6 / float(rate_hz)
        self.min_gap_us = period_us - min(0.1 * period_us, self.MAX_TOLERANCE_US)
        self.last_us = None

    def accept(self, stamp_us):
        if self.last_us is not None and 0 <= stamp_us - self.last_us < self.min_gap_us:
            return False
        self.last_us = stamp_us
        return True


def shrink_jpeg(data, width, quality=70):
    """A JPEG frame shrunk to `width` pixels wide (aspect kept), as JPEG.

    Returns (jpeg bytes, width, height). Pillow's draft mode lets libjpeg
    decode at 1/2, 1/4 or 1/8 size, the largest of those still at least as
    big as asked, which is most of the saving: a 1080p frame to 480 wide
    decodes at 1/2 (960x540) and is then resized. A frame already no wider
    than `width` is re-encoded at its own size."""
    from PIL import Image

    width = int(width)
    if width < 16:
        raise ValueError("width must be at least 16 pixels, not %r" % width)
    image = Image.open(io.BytesIO(bytes(data)))
    full_w, full_h = image.size
    out_w = min(width, full_w)
    out_h = max(1, int(round(full_h * out_w / float(full_w))))
    image.draft("RGB", (out_w, out_h))
    image = image.convert("RGB")
    if image.size != (out_w, out_h):
        image = image.resize((out_w, out_h), Image.BILINEAR)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=int(quality))
    return out.getvalue(), out_w, out_h


class CameraPreview(Node):
    def __init__(self, **kwargs):
        super().__init__("camera_preview", **kwargs)
        refuse_sim_time(self, "camera_preview")
        self.input_topic = declare_string(self, "input_topic", "/camera/image_raw/compressed")
        self.output_topic = declare_string(self, "output_topic",
                                           "/camera/preview/compressed")
        self.rate_hz = declare_number(self, "rate_hz", 5.0, float,
                                      "preview frames per second at most")
        self.width = declare_number(self, "width", 480, int,
                                    "preview width in pixels (aspect kept)")
        self.quality = declare_number(self, "quality", 70, int, "preview JPEG quality")
        input_reliable = declare_bool(self, "input_reliable", False)
        output_reliable = declare_bool(self, "output_reliable", False)
        if not 1 <= self.quality <= 100:
            raise ValueError("quality must be 1..100, not %d" % self.quality)
        if self.width < 16:
            raise ValueError("width must be at least 16 pixels, not %d" % self.width)
        self.gate = RateGate(self.rate_hz)      # raises on a rate <= 0

        self.received = 0
        self.published = 0
        self.failed = 0
        self.last_error = ""
        self.size = (0, 0)
        self._bytes = 0
        self._work_s = 0.0
        self._window = [0, 0, 0.0]               # published, bytes, work s since last diag
        self._clock = system_clock()

        self.output_qos = qos(1, output_reliable)
        self.input_qos = qos(1, input_reliable)
        self.pub = self.create_publisher(CompressedImage, self.output_topic,
                                         self.output_qos)
        self.sub = self.create_subscription(CompressedImage, self.input_topic,
                                            self.on_image, self.input_qos)
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.diag_timer = self.create_timer(DIAGNOSTICS_PERIOD_S,
                                            self.publish_diagnostics)
        self.get_logger().info(
            "camera preview: %s -> %s, at most %.1f Hz, %d px wide, JPEG quality %d "
            "(input %s, output %s)" % (
                self.input_topic, self.output_topic, self.rate_hz, self.width,
                self.quality, "reliable" if input_reliable else "best effort",
                "reliable" if output_reliable else "best effort"))

    def on_image(self, msg):
        self.received += 1
        stamp_us = time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec)
        if not self.gate.accept(stamp_us):
            return
        start = time.perf_counter()
        try:
            data, w, h = shrink_jpeg(msg.data, self.width, self.quality)
        except Exception as error:  # a corrupt frame: skip it, say so once per kind
            self.failed += 1
            message = "%s: %s" % (type(error).__name__, error)
            if message != self.last_error:
                self.last_error = message
                self.get_logger().warn("preview: frame not decoded (%s)" % message)
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = "jpeg"
        out.data = data
        self.pub.publish(out)
        work = time.perf_counter() - start
        self.published += 1
        self.size = (w, h)
        self._window[0] += 1
        self._window[1] += len(data)
        self._window[2] += work

    def publish_diagnostics(self):
        count, nbytes, work = self._window
        self._window = [0, 0, 0.0]
        level = OK
        message = "%d preview frames/s, %.0f KB/s, %dx%d" % (
            round(count / DIAGNOSTICS_PERIOD_S), nbytes / 1024.0 / DIAGNOSTICS_PERIOD_S,
            self.size[0], self.size[1])
        if self.received == 0:
            level, message = WARN, "no frames on %s yet" % self.input_topic
        msg = DiagnosticArray()
        msg.header.stamp = self._clock.now().to_msg()
        msg.status = [status(DIAG, level, message, self.input_topic, [
            ("received", self.received),
            ("published", self.published),
            ("failed", self.failed),
            ("rate_hz", self.rate_hz),
            ("width", self.size[0]),
            ("height", self.size[1]),
            ("mean_kb", nbytes / 1024.0 / count if count else None),
            ("mean_shrink_ms", 1000.0 * work / count if count else None),
            ("last_error", self.last_error or "-"),
        ])]
        self.diag_pub.publish(msg)


def main(args=None):
    return run(CameraPreview, "camera_preview", args)


if __name__ == "__main__":
    sys.exit(main())

"""Live view of the camera on another host: a window drawing the latest preview frame.

    ros2 run bear_ptp_camera camera_view
    ros2 run bear_ptp_camera camera_view --ros-args -p topic:=/camera/image_raw/compressed

Subscribes best effort, depth 1, to camera_preview's small frames
(/camera/preview/compressed, ~5 per second) and draws the newest one
refresh_hz times a second; frames that arrive between two redraws are
skipped, never queued, so the view stays live however slow the link. The
title gives the frame's stamp as the time of day in this host's local zone
(the instant its middle row was exposed, on the camera host's clock: the
mesh's, with bear-mesh-time.service there), its age on arrival here
(this host's clock minus the stamp: the latency, plus however far the
camera host's clock is behind this one's), and the rate frames are
arriving at.

Space (or a click on the image) pauses on the current frame; again
resumes. S saves the frame on screen, as the JPEG it arrived as, to
save_dir (the current directory by default), named by its stamp.

Pointing it at the full-size stream (topic:=/camera/image_raw/compressed)
works on the camera's own host, or over a wired link; over Wi-Fi the full
stream holds up the camera's publisher and costs frames (see preview.py).

Needs a display and matplotlib (the PC's pixi environment; the Pi's image
leaves matplotlib out). Like the other nodes it refuses use_sim_time.
"""

import datetime as dt
import io
import os
import signal
import sys
import threading

import rclpy
import rclpy.logging
from rclpy.exceptions import ParameterException
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from .common import (SimTimeRefused, declare_number, declare_string, qos, refuse_sim_time,
                     system_clock)
from .timing import time_fields_to_us

# Backends that draw to a file, never to a window (as in live_plot).
NON_INTERACTIVE = ("agg", "pdf", "pgf", "ps", "svg", "cairo", "template")


def clock_text(stamp_us):
    """A stamp as the time of day in this host's local zone, to the ms."""
    t = dt.datetime.fromtimestamp(stamp_us / 1e6)
    return t.strftime("%H:%M:%S.") + "%03d" % (t.microsecond // 1000)


def title_text(frame, now_us, fps, paused=False):
    """The window's title line for a Frame (or None before the first)."""
    if frame is None:
        return "waiting for frames"
    age_ms = (frame.arrived_us - frame.stamp_us) / 1000.0
    text = "%s   age %.0f ms   %.1f fps   %dx%d" % (
        clock_text(frame.stamp_us), age_ms, fps, frame.width, frame.height)
    if paused:
        text = "PAUSED   " + text
    elif now_us - frame.arrived_us > 2_000_000:
        text += "   (no new frame for %.0f s)" % ((now_us - frame.arrived_us) / 1e6)
    return text


def save_name(stamp_us):
    return "camera_%d.%06d.jpg" % (stamp_us // 1_000_000, stamp_us % 1_000_000)


class Frame:
    __slots__ = ("data", "stamp_us", "arrived_us", "width", "height", "pixels")

    def __init__(self, data, stamp_us, arrived_us):
        self.data = data
        self.stamp_us = stamp_us
        self.arrived_us = arrived_us
        self.width = self.height = 0
        self.pixels = None

    def decode(self):
        """RGB pixels as a numpy array (decoded once, on the GUI thread)."""
        if self.pixels is None:
            import numpy as np
            from PIL import Image
            image = Image.open(io.BytesIO(self.data)).convert("RGB")
            self.pixels = np.asarray(image)
            self.width, self.height = image.size
        return self.pixels


class ArrivalRate:
    """Frames per second over the last `window_s` of arrivals."""

    def __init__(self, window_s=2.0):
        self.window_us = int(window_s * 1e6)
        self.times = []

    def add(self, arrived_us):
        self.times.append(arrived_us)
        cut = arrived_us - self.window_us
        while self.times and self.times[0] < cut:
            self.times.pop(0)

    def rate(self, now_us):
        recent = [t for t in self.times if t >= now_us - self.window_us]
        if len(recent) < 2:
            return 0.0
        span = (recent[-1] - recent[0]) / 1e6
        return (len(recent) - 1) / span if span > 0 else 0.0


class CameraView(Node):
    def __init__(self, **kwargs):
        super().__init__("camera_view", **kwargs)
        refuse_sim_time(self, "camera_view")
        self.topic = declare_string(self, "topic", "/camera/preview/compressed")
        self.refresh_hz = declare_number(self, "refresh_hz", 10.0, float, "redraws per second")
        self.save_dir = declare_string(self, "save_dir", "",
                                       "where S saves frames (empty: the current directory)")
        if not self.refresh_hz > 0:
            raise ValueError("refresh_hz must be positive, not %r" % self.refresh_hz)
        self._clock = system_clock()
        self._lock = threading.Lock()
        self.latest = None
        self.received = 0
        self.rate = ArrivalRate()
        # Best effort hears camera_preview (best effort) and uvc_camera
        # (reliable) alike; depth 1 keeps only the newest.
        self.sub = self.create_subscription(CompressedImage, self.topic, self.on_image,
                                            qos(1, False))
        self.get_logger().info("camera view: %s, %.0f Hz redraw" % (self.topic, self.refresh_hz))

    def now_us(self):
        return self._clock.now().nanoseconds // 1000

    def on_image(self, msg):
        arrived = self.now_us()
        frame = Frame(bytes(msg.data),
                      time_fields_to_us(msg.header.stamp.sec, msg.header.stamp.nanosec),
                      arrived)
        with self._lock:
            self.latest = frame
            self.received += 1
            self.rate.add(arrived)

    def snapshot(self):
        """(newest frame or None, arrival rate)."""
        with self._lock:
            return self.latest, self.rate.rate(self.now_us())

    def save(self, frame):
        path = os.path.join(self.save_dir or os.getcwd(), save_name(frame.stamp_us))
        with open(path, "wb") as f:
            f.write(frame.data)
        return path


class Window:
    """The matplotlib side: one image, its title, pause and save keys."""

    def __init__(self, plt, node):
        self.plt = plt
        self.node = node
        self.fig, self.ax = plt.subplots(figsize=(8, 4.8))
        self.fig.canvas.manager.set_window_title("Bear_PTP camera view")
        self.fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93)
        self.ax.set_axis_off()
        self.image = None
        self.shown = None
        self.paused = False
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", lambda event: self.toggle())

    def toggle(self):
        self.paused = not self.paused

    def on_key(self, event):
        if event.key == " ":
            self.toggle()
        elif event.key in ("s", "S") and self.shown is not None:
            try:
                path = self.node.save(self.shown)
                self.node.get_logger().info("saved %s" % path)
            except OSError as error:
                self.node.get_logger().error("could not save the frame: %s" % error)
        self.refresh(force=True)

    def refresh(self, force=False):
        frame, fps = self.node.snapshot()
        if not self.paused and frame is not None and frame is not self.shown:
            try:
                pixels = frame.decode()
            except Exception as error:  # a corrupt frame: keep the last one
                self.node.get_logger().warn("frame not decoded: %s" % error)
            else:
                if self.image is None or self.image.get_array().shape != pixels.shape:
                    self.ax.clear()
                    self.ax.set_axis_off()
                    self.image = self.ax.imshow(pixels, interpolation="bilinear")
                else:
                    self.image.set_data(pixels)
                self.shown = frame
                force = True
        title = title_text(self.shown, self.node.now_us(), fps, self.paused)
        if force or self.ax.get_title() != title:
            self.ax.set_title(title, fontsize=10, family="monospace")
            self.fig.canvas.draw_idle()


def main(args=None):
    stop = []

    def on_signal(signum, frame):
        stop.append(signum)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    rclpy.init(args=args)
    logger = rclpy.logging.get_logger("camera_view")
    try:
        node = CameraView()
    except (SimTimeRefused, ValueError, ParameterException) as error:
        logger.error(str(error))
        rclpy.try_shutdown()
        return 1

    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError:
        logger.error("camera_view needs matplotlib (the PC's pixi environment has it)")
        node.destroy_node()
        rclpy.try_shutdown()
        return 1
    backend = matplotlib.get_backend().lower()
    if backend in NON_INTERACTIVE or backend.startswith("module://"):
        logger.error("no display for a window (matplotlib backend %r): run on a desktop "
                     "session, or record a bag and export it with scripts/bag_to_jpeg.py"
                     % backend)
        node.destroy_node()
        rclpy.try_shutdown()
        return 1
    # The key bindings are ours: matplotlib's own "s" opens a save dialog.
    for key in ("keymap.save",):
        try:
            matplotlib.rcParams[key] = []
        except KeyError:
            pass

    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    threading.Thread(target=spin, name="camera_view_spin", daemon=True).start()
    window = Window(plt, node)

    def tick():
        if stop or not rclpy.ok():
            plt.close(window.fig)
            return
        window.refresh()

    timer = window.fig.canvas.new_timer(interval=int(1000 / node.refresh_hz))
    timer.add_callback(tick)
    timer.start()
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        timer.stop()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

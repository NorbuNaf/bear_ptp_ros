"""Live plot: every accelerometer stream by its acquisition stamp, and the lags.

The top panel draws |a| of each m/s^2 SensorSample stream over the last
window_s, placed by header.stamp (acquisition time), never by arrival: the
same shake felt by two bolted sensors should sit at the same x. The bottom
panel draws the stitcher's lag estimates (/timeline/alignment) over the
last lag_history_s; positive is "stamped late against the reference".

The x axis is seconds before "now" on THIS host's realtime clock. With every
publisher on this host that is the clock every stamp is on. With a
publisher on another host, its stamps are on that host's clock, and the
offset between the two clocks shows directly: as a shift between the
streams, as that stream's `age` in the legend (arrival here minus stamp,
see rolling.py), and as the stitcher's lag for a bolted pair.

Subscribing to the raw sample topics rather than /timeline shows each
stream as soon as it arrives; the stitcher holds /timeline back by up to
max_delay_s for ordering, which a plot does not need.

Needs a display (an X11 or Wayland session, or macOS). Like the other
nodes it refuses use_sim_time: the stamps are on the system clock.
"""

import signal
import sys
import threading

import rclpy
import rclpy.logging
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.exceptions import ParameterException
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node

from bear_ptp_msgs.msg import AlignmentEstimate, SensorSample

from .csvlog import stream_id, time_to_us
from .overlay import COLORS
from .rolling import RollingStreams
from .stitcher import SimTimeRefused, coerce_number, qos

# Backends that draw to a file, never to a window: on Linux matplotlib falls
# back to Agg without a display, and plt.show() then returns at once.
NON_INTERACTIVE = ("agg", "pdf", "pgf", "ps", "svg", "cairo", "template")


class LivePlot(Node):
    def __init__(self, **kwargs):
        super().__init__("live_plot", **kwargs)
        if self.get_parameter("use_sim_time").value:
            raise SimTimeRefused(
                "use_sim_time is true: the live plot places samples against the system "
                "realtime clock their stamps are on and cannot run on simulated time")

        self.inputs = self._string_list("inputs", ["/bear_ptp/samples", "/direct_imu/samples"])
        self.alignment_topic = self.declare_parameter(
            "alignment_topic", "/timeline/alignment").value
        self.window_s = self._number("window_s", 10.0, float, "seconds of signal drawn")
        self.lag_history_s = self._number(
            "lag_history_s", 300.0, float, "seconds of lag estimates drawn")
        self.refresh_hz = self._number("refresh_hz", 5.0, float, "redraws per second")
        qos_depth = self._number("qos_depth", 1000, int)
        inputs_reliable = bool(self.declare_parameter("inputs_reliable", True).value)
        if self.window_s <= 0 or self.lag_history_s <= 0 or self.refresh_hz <= 0:
            raise ValueError("window_s, lag_history_s and refresh_hz must be positive")

        # The system clock explicitly, as in the stitcher: it is the one the
        # stamps published on this host are on.
        self._system_clock = Clock(clock_type=ClockType.SYSTEM_TIME)
        self._lock = threading.Lock()
        self.data = RollingStreams(self.window_s, self.lag_history_s)

        self.inputs_qos = qos(qos_depth, inputs_reliable)
        self._subs = [self.create_subscription(SensorSample, topic, self.on_sample,
                                               self.inputs_qos)
                      for topic in dict.fromkeys(self.inputs)]
        # Best effort hears the stitcher whether it publishes reliably or not.
        self._subs.append(self.create_subscription(
            AlignmentEstimate, self.alignment_topic, self.on_alignment, qos(100, False)))

        self.get_logger().info(
            "live plot: %s and %s, %.0f s of signal, %.0f s of lags, %.0f Hz redraw" % (
                ", ".join(self.inputs) or "(no inputs)", self.alignment_topic,
                self.window_s, self.lag_history_s, self.refresh_hz))

    def _number(self, name, default, kind, description=""):
        value = self.declare_parameter(name, default, ParameterDescriptor(
            dynamic_typing=True, description=description)).value
        return coerce_number(name, value, kind)

    def _string_list(self, name, default):
        value = self.declare_parameter(
            name, default, ParameterDescriptor(dynamic_typing=True)).value
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        return [str(v) for v in value if str(v)]

    def now_us(self):
        return self._system_clock.now().nanoseconds // 1000

    def on_sample(self, msg):
        arrived_us = self.now_us()
        with self._lock:
            self.data.add_sample(stream_id(msg.source, msg.node, msg.report),
                                 time_to_us(msg.header.stamp), msg.unit, msg.values,
                                 arrived_us)

    def on_alignment(self, msg):
        with self._lock:
            self.data.add_alignment(msg.other, time_to_us(msg.header.stamp), msg.lag_us,
                                    msg.correlation, msg.valid)

    def snapshot(self):
        with self._lock:
            return self.data.snapshot(self.now_us())


class Figure:
    """The two panels and their lines, redrawn from a RollingStreams snapshot."""

    def __init__(self, plt, window_s, lag_history_s):
        self.window_s = window_s
        self.lag_history_s = lag_history_s
        self.fig, (self.ax, self.lag_ax) = plt.subplots(
            2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 2]},
            constrained_layout=True)
        self.lines = {}
        self.lag_lines = {}
        self.ax.set_xlabel("seconds before now on this host's clock (acquisition stamp)")
        self.ax.set_ylabel("|a| (m/s²)")
        self.ax.set_title("Acceleration magnitude per stream, by acquisition stamp")
        self.lag_ax.set_xlabel("seconds before now (end of each estimate's window)")
        self.lag_ax.set_ylabel("lag (µs)")
        self.lag_ax.set_title("Stitcher lag against the reference (positive = stamped late)")
        self.lag_ax.axhline(0.0, color="#8c8c8c", linewidth=0.8)
        for ax in (self.ax, self.lag_ax):
            ax.grid(True, color="#d9d9d9", linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    def _line(self, ax, lines, key):
        line = lines.get(key)
        if line is None:
            # Colours in order of first appearance, shared by both panels'
            # line for the same stream.
            color = COLORS[len(self.lines.keys() | self.lag_lines.keys()) % len(COLORS)]
            for other in (self.lines, self.lag_lines):
                if key in other:
                    color = other[key].get_color()
            marker = "o" if ax is self.ax else "."
            line, = ax.plot([], [], color=color, linewidth=1.2, marker=marker, markersize=2)
            lines[key] = line
        return line

    def update(self, snap):
        right = 0.0
        for stream, (x, v, age_ms) in sorted(snap["streams"].items()):
            line = self._line(self.ax, self.lines, stream)
            line.set_data(x, v)
            line.set_label("%s  age %s" % (
                stream, "-" if age_ms is None else "%+.1f ms" % age_ms))
            if x:
                right = max(right, x[-1])
        # A stream on a host whose clock is ahead lands right of 0.
        self.ax.set_xlim(-self.window_s, right + 0.05 * self.window_s)
        self.ax.relim()
        self.ax.autoscale_view(scalex=False)

        # Every compared stream the stitcher has reported on gets a line and
        # a legend entry, also one whose estimates are all invalid (a lag
        # outside max_lag_ms, no shakes): that is worth seeing too.
        for other, (lag, corr, valid) in sorted(snap["latest_lag"].items()):
            line = self._line(self.lag_ax, self.lag_lines, other)
            line.set_data(*snap["lags"].get(other, ([], [])))
            line.set_label("%s  %+.0f µs  r %.2f" % (other, lag, corr) if valid else
                           "%s  latest estimate invalid (r %.2f)" % (other, corr))
        self.lag_ax.set_xlim(-self.lag_history_s, 0.0)
        self.lag_ax.relim()
        self.lag_ax.autoscale_view(scalex=False)

        for ax, lines in ((self.ax, self.lines), (self.lag_ax, self.lag_lines)):
            if lines:
                ax.legend(loc="upper left", fontsize="small", frameon=False)


def main(args=None):
    # Ctrl-C (or the launch's SIGINT) only sets a flag: the window's own
    # timer sees it and closes the window, which ends the GUI loop cleanly.
    # A KeyboardInterrupt raised inside a GUI callback would be reported
    # and swallowed by Tk instead.
    stop = []

    def on_signal(signum, frame):
        stop.append(signum)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    rclpy.init(args=args)
    logger = rclpy.logging.get_logger("live_plot")
    try:
        node = LivePlot()
    except (SimTimeRefused, ValueError, ParameterException) as error:
        logger.error(str(error))
        rclpy.try_shutdown()
        return 1

    import matplotlib
    import matplotlib.pyplot as plt
    backend = matplotlib.get_backend().lower()
    if backend in NON_INTERACTIVE or backend.startswith("module://"):
        logger.error(
            "no display for a window (matplotlib backend %r): run on a desktop session, "
            "or record with the stitcher's csv_path and plot it afterwards with overlay"
            % backend)
        node.destroy_node()
        rclpy.try_shutdown()
        return 1

    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    spinner = threading.Thread(target=spin, name="live_plot_spin", daemon=True)
    spinner.start()

    figure = Figure(plt, node.window_s, node.lag_history_s)
    figure.fig.canvas.manager.set_window_title("Bear_PTP live plot")

    def refresh():
        if stop or not rclpy.ok():
            plt.close(figure.fig)
            return
        figure.update(node.snapshot())
        figure.fig.canvas.draw_idle()

    timer = figure.fig.canvas.new_timer(interval=int(1000 / node.refresh_hz))
    timer.add_callback(refresh)
    timer.start()
    try:
        plt.show()
    finally:
        timer.stop()
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        rclpy.try_shutdown()
        spinner.join(timeout=1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())

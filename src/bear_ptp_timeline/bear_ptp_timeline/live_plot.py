"""Live plot: every accelerometer stream by its acquisition stamp, and the lags.

The top panel draws |a| of each m/s^2 SensorSample stream over the last
window_s, placed by header.stamp (acquisition time), never by arrival: the
same shake felt by two bolted sensors should sit at the same x. The bottom
panel draws the stitcher's lag estimates (/timeline/alignment) over the
last lag_history_s; positive is "stamped late against the reference".

The x axis is wall-clock time, the time of day in this host's local zone,
read straight off each sample's stamp: a shake at 23:41:05.123 sits at
23:41:05.123, and the window follows "now" on THIS host's realtime clock.
With every publisher on this host that is the clock every stamp is on. With
a publisher on another host, its stamps are on that host's clock, and the
offset between the two clocks shows directly: as a shift between the
streams, as that stream's `age` in the legend (arrival here minus stamp,
see rolling.py), and as the stitcher's lag for a bolted pair.

Subscribing to the raw sample topics rather than /timeline shows each
stream as soon as it arrives; the stitcher holds /timeline back by up to
max_delay_s for ordering, which a plot does not need.

Edge streams (Bear_PTP's touch input, report 0x83 on GP27, and
camera_led_sync's led_sync:0:0) are drawn as vertical lines across the |a|
panel at each edge's stamp, solid where the line went on (touched, LED lit)
and dashed where it went off, so a touch can be read against the shakes it
caused and against the camera's frames; show_edges:=false leaves them out.

Space (or the Pause button) freezes the window for a closer look; the
scroll wheel zooms the time axis about the pointer, down to fractions of a
millisecond, the ticks gaining decimals as it goes (see Figure).

Needs a display (an X11 or Wayland session, or macOS). Like the other
nodes it refuses use_sim_time: the stamps are on the system clock.
"""

import os

# Before numpy is first imported: one OpenBLAS thread, as in stitcher.py
# (its per-core workers otherwise spin between the small redraws).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import bisect
import datetime as dt
import math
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
from .overlay import COLORS, EDGE_COLORS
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
        self.show_edges = bool(self.declare_parameter(
            "show_edges", True, ParameterDescriptor(
                description="draw edge streams (touch input report 0x83, led_sync:0:0) as "
                            "vertical lines across the |a| panel")).value)
        if self.window_s <= 0 or self.lag_history_s <= 0 or self.refresh_hz <= 0:
            raise ValueError("window_s, lag_history_s and refresh_hz must be positive")

        # The system clock explicitly, as in the stitcher: it is the one the
        # stamps published on this host are on.
        self._system_clock = Clock(clock_type=ClockType.SYSTEM_TIME)
        self._lock = threading.Lock()
        self.data = RollingStreams(self.window_s, self.lag_history_s, edges=self.show_edges)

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


EDGE_LABEL = "%s edges (solid: on, dashed: off)"


def edge_collections(ax, color, label):
    """Two LineCollections on ax, rises (solid) and falls (dashed), spanning
    the axes' full height at data x: kept out of the data limits and of
    ax.get_lines(), so neither autoscaling nor Figure.fit_y sees them."""
    from matplotlib.collections import LineCollection
    from matplotlib.transforms import blended_transform_factory
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    out = []
    for style, text in (("solid", label), ("dashed", "_nolegend_")):
        coll = LineCollection([], colors=color, linestyles=style, linewidths=1.1,
                              transform=transform, label=text, zorder=1.5)
        ax.add_collection(coll, autolim=False)
        out.append(coll)
    return tuple(out)


def set_edges(rise, fall, x, levels):
    """Each edge at x[i] (data units) to the rise or fall collection."""
    rise.set_segments([[(t, 0.0), (t, 1.0)] for t, v in zip(x, levels) if v])
    fall.set_segments([[(t, 0.0), (t, 1.0)] for t, v in zip(x, levels) if not v])


# Plot x coordinates are Unix seconds. A float64 near 1.8e9 resolves 0.24 µs,
# so even a 0.2 ms span keeps every sample in its place.
MAX_DECIMALS = 6


def local_time(t_s, tz=None):
    """The aware datetime of Unix second t_s (whole seconds) in tz, or in
    this host's local zone when tz is None."""
    return dt.datetime.fromtimestamp(t_s, tz=tz or dt.timezone.utc).astimezone(tz)


def wall_text(t_s, span_s, tz=None):
    """Unix time t_s as the time of day, written for the visible span: just
    enough decimals of a second that neighbouring ticks differ (a 10 s span
    reads 23:41:05, a 20 ms span 23:41:05.123, a 2 ms span 23:41:05.1234)."""
    decimals = min(MAX_DECIMALS, max(0, math.ceil(-math.log10(span_s / 10))))
    whole = math.floor(t_s)
    fraction = round((t_s - whole) * 10 ** decimals)
    if fraction >= 10 ** decimals:              # 05.9996 at 3 decimals is 06.000
        whole, fraction = whole + 1, fraction - 10 ** decimals
    text = local_time(whole, tz).strftime("%H:%M:%S")
    return text + (".%0*d" % (decimals, fraction) if decimals else "")


class Figure:
    """The two panels and their lines, redrawn from a RollingStreams snapshot.

    Space (or the Pause button) freezes both panels on the last snapshot; so
    does the scroll wheel over a panel, which zooms its time axis about the
    pointer, and choosing the toolbar's zoom or pan tool. While paused the
    data keeps arriving underneath; resuming jumps back to the live window.
    Both time axes are wall-clock time (Unix seconds underneath, written as
    the time of day in tz, this host's local zone by default); the ticks gain
    decimals of a second as the span narrows, and the upper panel's |a| axis
    rescales to what is visible, so a few-ms stretch can be read to a
    fraction of a millisecond.
    """

    ZOOM_STEP = 1.5           # per scroll notch

    def __init__(self, plt, window_s, lag_history_s, tz=None):
        from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MaxNLocator
        from matplotlib.widgets import Button

        self.window_s = window_s
        self.lag_history_s = lag_history_s
        self.tz = tz
        self.paused = False
        self.snap_now_us = None
        self.fig, (self.ax, self.lag_ax) = plt.subplots(
            2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 2]},
            constrained_layout=True)
        self.lines = {}
        self.lag_lines = {}
        self.edge_marks = {}      # edge stream -> (rise, fall) LineCollections
        self.ax.set_ylabel("|a| (m/s²)")
        self.lag_ax.set_ylabel("lag (µs)")
        self.lag_ax.set_title("Stitcher lag against the reference (positive = stamped late)")
        self.lag_ax.axhline(0.0, color="#8c8c8c", linewidth=0.8)
        for ax in (self.ax, self.lag_ax):
            ax.grid(True, color="#d9d9d9", linewidth=0.6)
            ax.grid(True, which="minor", color="#efefef", linewidth=0.4)
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in (self.ax, self.lag_ax):
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda x, pos, ax=ax: wall_text(x, self._span(ax), self.tz)))
            # The toolbar's pointer readout: the full stamp, to the µs.
            ax.fmt_xdata = lambda x: wall_text(x, 1e-5, self.tz)
            ax.callbacks.connect("xlim_changed", lambda ax: self._label_time_axis())
        # Steps of 1, 2, 3 or 6: on minutes of lag history the ticks fall on
        # whole minutes or half minutes, not every 50 s.
        self.lag_ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 3, 6, 10]))
        self._label_time_axis()
        self._set_title()

        button_ax = self.fig.add_axes([0.005, 0.955, 0.075, 0.04])
        button_ax.set_in_layout(False)
        self.button = Button(button_ax, "Pause")
        self.button.on_clicked(lambda event: self.toggle_pause())
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

    @staticmethod
    def _span(ax):
        left, right = ax.get_xlim()
        return max(abs(right - left), 1e-9)

    def _zone_and_date(self, ax):
        """'CDT, 2026-10-26' for the day at the axis's left edge."""
        when = local_time(math.floor(ax.get_xlim()[0]), self.tz)
        return "%s, %s" % (when.tzname(), when.strftime("%Y-%m-%d"))

    def _label_time_axis(self):
        self.ax.set_xlabel("time of day (%s) on this host's clock, by acquisition stamp"
                           % self._zone_and_date(self.ax))
        self.lag_ax.set_xlabel("time of day (%s), end of each estimate's window"
                               % self._zone_and_date(self.lag_ax))

    def _set_title(self):
        self.ax.set_title(
            "Acceleration magnitude per stream, by acquisition stamp" +
            ("   [PAUSED: space or button to resume; scroll or toolbar to zoom]"
             if self.paused else "   [space: pause; scroll: zoom]"))

    # -- pause and zoom ------------------------------------------------------------

    def pause(self):
        if self.paused:
            return
        self.paused = True
        self.button.label.set_text("Resume")
        self._set_title()
        self._label_time_axis()
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None:
            # The toolbar's Home/Back then return to this frozen view.
            toolbar.update()
            toolbar.push_current()
        self.fig.canvas.draw_idle()

    def resume(self):
        if not self.paused:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None:
            # Leave the zoom or pan tool, or it would pause again at once.
            mode = str(getattr(toolbar, "mode", ""))
            if mode == "zoom rect":
                toolbar.zoom()
            elif mode == "pan/zoom":
                toolbar.pan()
            toolbar.update()
        self.paused = False
        self.button.label.set_text("Pause")
        self._set_title()
        self.fig.canvas.draw_idle()

    def toggle_pause(self):
        self.resume() if self.paused else self.pause()

    def check_toolbar(self):
        """Choosing the toolbar's zoom or pan tool pauses: the live refresh
        would otherwise undo every zoom a moment later."""
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and str(getattr(toolbar, "mode", "")):
            self.pause()

    def _on_key(self, event):
        if event.key == " ":
            self.toggle_pause()

    def _on_scroll(self, event):
        if event.inaxes not in (self.ax, self.lag_ax) or event.xdata is None:
            return
        self.pause()
        self.zoom(event.inaxes, event.xdata,
                  1 / self.ZOOM_STEP if event.button == "up" else self.ZOOM_STEP)

    def zoom(self, ax, centre, factor):
        """Scale ax's time span by factor about centre, then fit |a| to it."""
        left, right = ax.get_xlim()
        ax.set_xlim(centre - (centre - left) * factor, centre + (right - centre) * factor)
        self.fit_y(ax)
        self.fig.canvas.draw_idle()

    def fit_y(self, ax):
        """The y range of what lies inside the visible time span (lines are
        drawn between samples, so the samples just outside count too)."""
        left, right = ax.get_xlim()
        low, high = math.inf, -math.inf
        for line in ax.get_lines():
            x, y = line.get_xdata(), line.get_ydata()
            if len(x) < 1 or len(x) != len(y):
                continue
            first = max(0, bisect.bisect_left(x, left) - 1)
            last = min(len(x), bisect.bisect_right(x, right) + 1)
            if first < last:
                low = min(low, min(y[first:last]))
                high = max(high, max(y[first:last]))
        if low <= high:
            pad = max(0.05 * (high - low), 1e-3)
            ax.set_ylim(low - pad, high + pad)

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
        """Redraw from snap; nothing changes while paused."""
        if self.paused:
            return
        self.snap_now_us = snap["now_us"]
        # The snapshot's times are seconds relative to now_us; the axes are
        # Unix seconds, so each point sits at its stamp's wall-clock time.
        now_s = snap["now_us"] / 1e6
        right = now_s
        for stream, (x, v, age_ms) in sorted(snap["streams"].items()):
            line = self._line(self.ax, self.lines, stream)
            line.set_data([now_s + t for t in x], v)
            line.set_label("%s  age %s" % (
                stream, "-" if age_ms is None else "%+.1f ms" % age_ms))
            if x:
                right = max(right, now_s + x[-1])
        for stream, (x, levels) in sorted(snap.get("edges", {}).items()):
            marks = self.edge_marks.get(stream)
            if marks is None:
                marks = self.edge_marks[stream] = edge_collections(
                    self.ax, EDGE_COLORS[len(self.edge_marks) % len(EDGE_COLORS)],
                    EDGE_LABEL % stream)
            set_edges(*marks, [now_s + t for t in x], levels)
            if x:
                right = max(right, now_s + x[-1])
        # A stream on a host whose clock is ahead lands right of now.
        self.ax.set_xlim(now_s - self.window_s, right + 0.05 * self.window_s)
        self.ax.relim()
        self.ax.autoscale_view(scalex=False)

        # Every compared stream the stitcher has reported on gets a line and
        # a legend entry, also one whose estimates are all invalid (a lag
        # outside max_lag_ms, no shakes): that is worth seeing too.
        for other, (lag, corr, valid) in sorted(snap["latest_lag"].items()):
            line = self._line(self.lag_ax, self.lag_lines, other)
            x, lags = snap["lags"].get(other, ([], []))
            line.set_data([now_s + t for t in x], lags)
            line.set_label("%s  %+.0f µs  r %.2f" % (other, lag, corr) if valid else
                           "%s  latest estimate invalid (r %.2f)" % (other, corr))
        self.lag_ax.set_xlim(now_s - self.lag_history_s, now_s)
        if any(len(line.get_xdata()) for line in self.lag_lines.values()):
            self.lag_ax.relim()
            self.lag_ax.autoscale_view(scalex=False)
        else:
            # Nothing valid yet: a sensible range, not one autoscaled around
            # the zero line alone (±1e-17).
            self.lag_ax.set_ylim(-1000.0, 1000.0)

        for ax, lines in ((self.ax, {**self.lines, **self.edge_marks}),
                          (self.lag_ax, self.lag_lines)):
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
        figure.check_toolbar()
        if not figure.paused:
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

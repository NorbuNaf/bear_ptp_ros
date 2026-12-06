"""The Bear_PTP mesh on ROS 2: every data frame the master prints, as a SensorSample.

The master (node 0) is on USB and seeded from this host's realtime clock
(MasterLink sends SET_TIME after a PING burst, every reseed_s; every
startup_reseed_s while the master's fit is too short to know its rate; and
early when the host clock is stepped by step_reseed_us or more, until the
master accepts the new time). Its children
stamp each sample with its acquisition time, t_us, in Unix microseconds on
that clock -- the clock the ROS graph runs on -- so the header stamp is
t_us exactly and there is nothing to map here.

Every frame goes out on one topic (default /bear_ptp/samples) the moment
its line is parsed: the link's reader thread queues it and a publisher
thread publishes it at once, with no batching, so the receive latency in
`received` is the path's, not this node's. Values are
SI, converted with the scale and unit the child announced in its
capability line (bear_ptp_host.scales.DEFAULT_STREAMS until one arrives);
the raw words and the announced scale/unit ride along.

/diagnostics at 1 Hz: the master's state, session, epoch, seeds and their
round trip, delta_us, step_us and data counters; per node the frame rate,
lost count, sequence gaps, latency floor (smallest received - stamp in the
last second) and how many stamps went backwards. A node WARNs when a window
passes without a frame, unless every stream it has sent or announced was
announced self-paced (period_us 0, such as the touch edges of GP27, report
0x83).
"""

import sys

from bear_ptp_host.link import (DEFAULT_STARTUP_RESEED_S, CapsEvent, DataEvent, MasterLink,
                                OtherEvent, SeedEvent, StatusEvent)
from bear_ptp_host.ports import pico_ports, probe_kind

from bear_ptp_msgs.msg import SensorSample

from .common import ERROR, OK, WARN, BridgeNode, fill_sample, run, sample_qos, status, worst
from .convert import (MESH_LOST_BITS, MESH_SEQ_BITS, StreamCatalog, StreamStats, counters,
                      mesh_frame_id, mesh_sample_fields, parse_frame_ids)
from .runner import DEFAULT_RETRY_S, PortFinder

# The master prints a status line every second; three missed means trouble.
STATUS_STALE_US = 3_000_000


class MeshBridge(BridgeNode):
    def __init__(self, link_factory=None, retry_s=DEFAULT_RETRY_S, **kwargs):
        super().__init__("mesh_bridge", link_factory, retry_s, **kwargs)
        self.port = str(self.declare_parameter("port", "").value)
        self.reseed_s = self.float_param("reseed_s", 60.0)
        step = self.int_param("step_reseed_us", 500)
        # 0 (or less) turns the early re-seed off.
        self.step_reseed_us = step if step > 0 else None
        # Seed spacing while the master's PC fit is too short to know its
        # rate (start, new session, moved PC clock); 0 = off.
        self.startup_reseed_s = self.float_param(
            "startup_reseed_s", DEFAULT_STARTUP_RESEED_S,
            "seconds between seeds while the master's fit has fewer than 4 seeds and "
            "so no rate (its crystal then drifts the mesh off the host); 0 = off")
        self.topic = str(self.declare_parameter("topic", "/bear_ptp/samples").value)
        self.frame_prefix = str(self.declare_parameter("frame_prefix", "bear_ptp").value)
        self.frame_ids = parse_frame_ids(self.string_list("frame_ids", []))
        qos_depth = self.int_param("qos_depth", 1000)
        reliable = bool(self.declare_parameter("reliable", True).value)
        self.qos = sample_qos(qos_depth, reliable)
        self.samples_pub = self.create_publisher(SensorSample, self.topic, self.qos)
        # Auto-detection: the first port whose status line says node 0. A
        # probe lets go of a port at its first line that says what the board
        # is (a direct IMU's, a child's), and a port the direct IMU node is
        # probing at the same moment is retried within a second.
        self.finder = PortFinder("master", "Bear_PTP master (a port printing node 0 status)",
                                 probe_kind, pico_ports)

        self.catalog = StreamCatalog()
        self.nodes = {}      # node -> StreamStats over all its frames (seq and lost are per child)
        self.streams = {}    # (node, report) -> StreamStats
        self.node_info = {}  # node -> {"addr": ..., "clock": ...} from its latest frame
        self.master_row = None
        self.master_row_mono_us = None
        self.child_row = None  # a status line from a child: this port is not the master's
        self.seeds = 0
        self.last_seed_rtt_us = None
        self.published = 0
        self.rejected = 0    # frames whose values do not fit a SensorSample

        self.get_logger().info(
            "mesh bridge: port %s, frames -> %s (%s, depth %d), reseed every %.0f s%s" % (
                self.port or "auto (node 0 among the Pico ports)", self.topic,
                "reliable" if reliable else "best effort", qos_depth, self.reseed_s,
                ", early on a host clock step >= %d us" % self.step_reseed_us
                if self.step_reseed_us else ""))
        self.start_link()

    def make_link(self):
        port = self.port
        if not port:
            port = self.finder.find()
        self.current_port = port
        return MasterLink(port, reseed_s=self.reseed_s, step_reseed_us=self.step_reseed_us,
                          startup_reseed_s=self.startup_reseed_s)

    # -- events (link thread) ---------------------------------------------------------

    def handle_event(self, event):
        if isinstance(event, DataEvent):
            self._frame(event)
        elif isinstance(event, CapsEvent):
            self._caps(event.caps)
        elif isinstance(event, StatusEvent):
            with self.lock:
                if event.row["node"] == 0:
                    self.master_row = event.row
                    self.master_row_mono_us = event.host_mono_us
                else:
                    self.child_row = event.row
        elif isinstance(event, SeedEvent):
            with self.lock:
                self.seeds += 1
                self.last_seed_rtt_us = event.rtt_us
        elif isinstance(event, OtherEvent):
            with self.lock:
                self.other_lines += 1
            self.get_logger().debug("master: %s" % event.line[:200])

    def _frame(self, event):
        frame = event.frame
        node, report = frame["node"], frame["report"]
        stream = self.catalog.describe(node, report)
        fields = mesh_sample_fields(frame, stream, event.host_unix_us,
                                    mesh_frame_id(self.frame_ids, self.frame_prefix, node, report))
        if fields is None:
            with self.lock:
                self.rejected += 1
            return
        # Published before the bookkeeping: the sample is what is late-sensitive.
        self.samples_pub.publish(fill_sample(SensorSample(), fields))
        with self.lock:
            self.published += 1
            stats = self.nodes.get(node)
            if stats is None:
                stats = self.nodes[node] = StreamStats(event.host_mono_us, MESH_SEQ_BITS,
                                                       MESH_LOST_BITS)
            stats.add(fields["stamp_us"], fields["received_us"], frame["seq"], frame["lost"])
            per_report = self.streams.get((node, report))
            if per_report is None:
                per_report = self.streams[(node, report)] = StreamStats(event.host_mono_us)
            per_report.add(fields["stamp_us"], fields["received_us"])
            self.node_info[node] = {"addr": frame["addr"], "clock": frame["clock"]}

    def _caps(self, caps):
        with self.lock:
            changed = self.catalog.announce(caps["node"], caps["report"], caps["scale"],
                                            caps["unit"], caps["label"], caps["period_us"])
        if changed:
            period = caps["period_us"]
            self.get_logger().info("node %d report 0x%02x: %s, %.9g %s per LSB%s" % (
                caps["node"], caps["report"], caps["label"], caps["scale"],
                caps["unit"] or "(unitless)",
                ", %.1f Hz nominal" % (1e6 / period) if period else ""))

    # -- diagnostics (executor thread, under the lock) -------------------------------------

    def diagnostics(self, now_mono_us):
        return [self._master_status(now_mono_us)] + [
            self._node_status(node, now_mono_us) for node in sorted(self.nodes)]

    def _master_status(self, now_mono_us):
        row = self.master_row
        values = self.link_values()
        pc = counters(row.get("pc")) if row else {}
        data = counters(row.get("data")) if row else {}
        age_us = None if row is None else now_mono_us - self.master_row_mono_us
        link = self.runner.link if self.runner else None
        values += [
            ("state", row["state"] if row else None),
            ("session", row["session"] if row else None),
            ("epoch", row.get("epoch") if row else None),
            ("delta_us", row["delta_us"] if row else None),
            ("step_us", pc.get("step_us")),
            ("status_age_s", age_us / 1e6 if age_us is not None else None),
            ("seeds", self.seeds),
            ("step_reseeds", getattr(link, "step_reseeds", None)),
            ("seed_rtt_us", self.last_seed_rtt_us),
            ("frames_published", self.published),
            ("frames_rejected", self.rejected),
            ("topic", self.topic),
        ]
        values += [("pc_" + key, value) for key, value in pc.items()]
        values += [("data_" + key, value) for key, value in data.items()]
        if self.link_error:
            level, message = ERROR, "link down: " + self.link_error
        elif row is None:
            level = WARN
            message = ("port prints child (node %d) status: not the master" % self.child_row["node"]
                       if self.child_row else "no master status line yet")
        elif age_us > STATUS_STALE_US:
            level, message = WARN, "no status line for %.1f s" % (age_us / 1e6)
        elif row["state"] != "REFERENCE":
            level, message = WARN, "%s: waiting for the host's time" % row["state"]
        else:
            level = OK
            message = "REFERENCE, session %d, epoch %s, %d seeds" % (
                row["session"], row.get("epoch", "-"), self.seeds)
        return status("mesh_bridge: master", level, message, self.current_port, values)

    def _node_status(self, node, now_mono_us):
        stats = self.nodes[node]
        window = stats.roll(now_mono_us)
        info = self.node_info.get(node, {})
        values = [
            ("rate_hz", "%.1f" % window["rate_hz"]),
            ("frames", window["samples"]),
            ("lost", window["lost"]),
            ("lost_in_window", window["lost_in_window"]),
            ("seq_gaps", window["seq_gaps"]),
            ("seq_missing", window["seq_missing"]),
            ("seq_backwards", window["seq_backwards"]),
            ("latency_floor_us", window["latency_floor_us"]),
            ("backwards_stamps", window["backwards_stamps"]),
            ("addr", "0%o" % info["addr"] if "addr" in info else None),
            ("clock", info.get("clock")),
        ]
        levels = [OK]
        paced = []                    # per report: announced self-paced (period_us 0)
        for (n, report), per_report in sorted(self.streams.items()):
            if n != node:
                continue
            rolled = per_report.roll(now_mono_us)
            stream = self.catalog.describe(node, report)
            paced.append(bool(stream.announced and not stream.period_us))
            prefix = "report_0x%02x" % report
            values += [(prefix + "_label", stream.label),
                       (prefix + "_rate_hz", "%.1f" % rolled["rate_hz"]),
                       (prefix + "_latency_floor_us", rolled["latency_floor_us"]),
                       (prefix + "_backwards_stamps", rolled["backwards_stamps"]),
                       (prefix + "_announced", stream.announced)]
        # A stream announced with a period but never heard (an IMU that has
        # not come up) is not self-paced either: its silence is a fault.
        paced += [not stream.period_us for (n, _), stream in self.catalog.streams.items()
                  if n == node]
        if window["window_samples"] == 0 and paced and all(paced):
            # Every stream of the node is self-paced (a node with only the
            # touch sensor of GP27, report 0x83): silence is normal there.
            message = "self-paced streams only: no frames in the last window"
        elif window["window_samples"] == 0:
            levels.append(WARN)
            message = "no frames in the last window"
        else:
            message = "%.0f frames/s, latency floor %s us, %d missing" % (
                window["rate_hz"], window["latency_floor_us"], window["seq_missing"])
        return status("mesh_bridge: node %d" % node, worst(levels), message,
                      "%s/node%d" % (self.frame_prefix, node), values)


def main(args=None):
    return run(MeshBridge, "mesh_bridge", args)


if __name__ == "__main__":
    sys.exit(main())

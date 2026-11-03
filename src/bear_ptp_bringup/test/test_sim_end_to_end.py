"""End to end against the protocol simulator: one clock, checked from the signals.

sim_test_setup.launch.py runs the simulator (a Bear_PTP master with node 2's
MPU6050 and node 3's BNO085, plus a direct BNO085), the mesh bridge, the
direct IMU node and the stitcher. Every simulated sensor feels the same
motion at the same true instant on this host's realtime clock; node 3's
stamps are made 300 us late, node 2's 200 us early, the direct IMU's exact.

The children's stamps are the simulated master's world clock, which the
mesh bridge seeds (PING burst, `SET_TIME <unix> AT <t2>`) as on hardware:
the master's crystal runs 25 ppm fast, and its USB legs are made unequal
here -- 700 us host -> board, 100 us back -- so the bridge's half-round-trip
assumption seeds it (100 - 700)/2 = -300 us off: every mesh stamp is 300 us
early. The direct IMU's legs are 100 us out, 300 us back, so the bridge's
PING clock fit maps its stamps +100 us late. Seeds every RESEED_S (not the
shipped 60 s) teach the master's model its rate within the run, and every
re-seed halts the children's publishing for the 1 s RECAL window, after
which their backlog arrives at once, as on the boards.

Signs: the simulator's error is "stamped late" when positive, and
AlignmentEstimate's lag_us > 0 means `other` is stamped late relative to
`reference`. With the direct IMU as the reference the stitcher must report

    lag(bear_ptp:3:1)   = (300 - 300) - (0 + 100) = -100 us
    lag(bear_ptp:2:128) = (-200 - 300) - (0 + 100) = -600 us

What this checks end to end:
- the mesh half: what the bridge sends in SET_TIME, and how it measured it,
  is in every child stamp. A seed with the rtt/2 term's sign flipped, a
  seed with no rtt/2 at all, or a seed off by the round trip would move both
  lags by 300 us or more.
- the direct half: the PING clock fit and the realtime offset added to it
  (a flipped rtt/2 sign there moves both lags by 200 us).
- the children's stamps reach /bear_ptp/samples untouched and on the
  host's clock (received - stamp is the simulated 3 ms delivery, never < 0),
  through RECAL halts (at least two are seen), and the stitcher keeps
  /timeline in stamp order across them.
What it does not check: SI scale factors (the lag comes from a normalised
correlation, which no scale or offset changes; test_convert covers them),
and real USB, whose leg asymmetry no PING exchange can measure -- only the
hardware test procedure can.

The simulator's sensor noise is turned down to 0.005 m/s^2 here. At its
default 0.02 an 8 s window pins a lag only to ~30 us rms, and an 80 us
tolerance would then fail about one run in a hundred for reasons that have
nothing to do with the stamps.

Run with the workspace sourced:
    python -m pytest src/bear_ptp_bringup/test/test_sim_end_to_end.py -s
"""

import os
import random
import shutil
import statistics
import tempfile
import time
import unittest

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
import yaml

from bear_ptp_msgs.msg import AlignmentEstimate, SensorSample

NODE_ERRORS_US = {3: 300, 2: -200}
DIRECT_ERROR_US = 0
# One-way USB delays of a PING (host -> board) and its pong (board -> host).
MASTER_USB_OUT_US, MASTER_USB_IN_US = 700, 100
DIRECT_USB_OUT_US, DIRECT_USB_IN_US = 100, 300
# The host takes a board's t2 to be half a round trip after its send; the
# board read it one out-leg after. Positive = that board's stamps come out late.
MASTER_SEED_BIAS_US = (MASTER_USB_IN_US - MASTER_USB_OUT_US) // 2    # -300
DIRECT_FIT_BIAS_US = (DIRECT_USB_IN_US - DIRECT_USB_OUT_US) // 2     # +100
REFERENCE = "direct_imu:0:1"
EXPECTED_LAG_US = {
    stream: NODE_ERRORS_US[node] + MASTER_SEED_BIAS_US - DIRECT_ERROR_US - DIRECT_FIT_BIAS_US
    for stream, node in (("bear_ptp:3:1", 3), ("bear_ptp:2:128", 2))
}
# Re-seed the master this often. The shipped 60 s would leave the model at
# rate 1 for the whole run, and a 25 ppm crystal then drifts the mesh 25 us
# every second (as on hardware between the first and second seeds); every
# 5 s it has the rate by the time any settled window starts, and the run
# sees several RECAL halts.
RESEED_S = 5.0
# The children's halt after every re-seed (Bear_PTP.c BEAR_PTP_RECAL_WINDOW_US).
# The stitcher's shipped max_delay_s and source_timeout_s must outlast it, or
# the mesh backlog comes out late and /timeline goes backwards (checked
# below with the shipped values, deliberately not overridden here).
RECAL_WINDOW_S = 1.0
SIM_ARGS = ("--usb-out-us %d --usb-in-us %d --direct-usb-out-us %d --direct-usb-in-us %d "
            "--recal-window-s %g" % (MASTER_USB_OUT_US, MASTER_USB_IN_US,
                                     DIRECT_USB_OUT_US, DIRECT_USB_IN_US, RECAL_WINDOW_S))
SIM_DELIVERY_US = 3_000     # the simulator's child acquisition -> USB line, +- 1 ms
LAG_TOLERANCE_US = 80.0
WINDOW_S = 8.0
SIM_EVENT_WINDOW_S = 1.0
PERIOD_S = 2.0
SIM_NOISE = 0.005

# The direct IMU's clock fit is within ~150 us from its third burst and
# within tens of us after ~10 s; an estimate counts as settled once its
# whole window lies past that.
SETTLE_S = 10.0
DEADLINE_S = 48.0           # the whole collection, from the first test line
STEADY_AFTER_S = 1.0        # /timeline order is checked once all streams flow

# A private DDS domain and link directory per run, so a bridge or simulator
# running on this machine and this test cannot see each other.
# Named by process, not made here: pytest imports this module just to see
# whether it is a launch test, and a directory made at import would be left
# behind whenever the test then does not run. generate_test_description
# makes it, and the post-shutdown test removes it.
# 1-101: above 101 on Linux (166 on macOS) a domain's DDS ports fall in the
# OS's ephemeral port range, and a socket there can break discovery.
DOMAIN_ID = random.Random(os.getpid()).randint(1, 101)
WORK_DIR = os.path.join(tempfile.gettempdir(), "bear_ptp_e2e_%d" % os.getpid())
LINK_DIR = os.path.join(WORK_DIR, "links")
CSV_PATH = os.path.join(WORK_DIR, "timeline.csv")
CONFIG_PATH = os.path.join(WORK_DIR, "params.yaml")


def stamp_us(stamp):
    return int(stamp.sec) * 1_000_000 + int(stamp.nanosec) // 1000


def stream_of(msg):
    return "%s:%d:%d" % (msg.source, msg.node, msg.report)


def write_config():
    # The shipped parameter file, with the stitcher's alignment settings
    # pinned to what this test asserts on.
    shutil.rmtree(WORK_DIR, ignore_errors=True)  # a killed run's, same pid
    os.makedirs(LINK_DIR)
    share = get_package_share_directory("bear_ptp_bringup")
    with open(os.path.join(share, "config", "test_setup.yaml")) as f:
        params = yaml.safe_load(f)
    stitcher = params["stitcher"]["ros__parameters"]
    # The simulator's sensors run at 100 and 127 Hz: a bump's window must
    # hold 20 samples of each, so 1 s here where the shipped file's 0.1 s
    # suits the hardware's 250 and 500 Hz.
    stitcher.update({"reference": REFERENCE, "compare": list(EXPECTED_LAG_US),
                     "window_s": WINDOW_S, "period_s": PERIOD_S,
                     "event_window_s": SIM_EVENT_WINDOW_S})
    params["mesh_bridge"]["ros__parameters"]["reseed_s"] = RESEED_S
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(params, f)


@pytest.mark.launch_test
def generate_test_description():
    write_config()
    share = get_package_share_directory("bear_ptp_bringup")
    errors = " ".join("%d=%d" % item for item in NODE_ERRORS_US.items())
    setup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, "launch", "sim_test_setup.launch.py")),
        launch_arguments={
            "link_dir": LINK_DIR,
            "node_errors": errors,
            "direct_error": str(DIRECT_ERROR_US),
            "sim_noise": str(SIM_NOISE),
            "csv_path": CSV_PATH,
            "config": CONFIG_PATH,
        }.items())
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", str(DOMAIN_ID)),
        # The simulator's USB legs and RECAL window: options the launch file
        # has no arguments for, read by the simulator from its environment.
        SetEnvironmentVariable("BEAR_PTP_SIM_ARGS", SIM_ARGS),
        setup,
        launch_testing.actions.ReadyToTest(),
    ])


class Collector:
    """Everything the test listens to, stamped with when it arrived here."""

    def __init__(self, node):
        self.node = node
        self.clock = node.get_clock()
        self.mesh = {}           # node -> [(stamp_us, received_us, here_us)]
        self.direct = []         # (stamp_us, received_us, here_us)
        self.timeline = []       # (here_us, stamp_us, stream)
        self.alignment = []      # (here_us, msg)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1000,
                         reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(SensorSample, "/bear_ptp/samples", self.on_mesh, qos)
        node.create_subscription(SensorSample, "/direct_imu/samples", self.on_direct, qos)
        node.create_subscription(SensorSample, "/timeline", self.on_timeline, qos)
        node.create_subscription(AlignmentEstimate, "/timeline/alignment", self.on_alignment, qos)

    def now_us(self):
        return time.time_ns() // 1000

    def on_mesh(self, msg):
        self.mesh.setdefault(msg.node, []).append(
            (stamp_us(msg.header.stamp), stamp_us(msg.received), self.now_us()))

    def count(self, node):
        return len(self.mesh.get(node, ()))

    def on_direct(self, msg):
        self.direct.append((stamp_us(msg.header.stamp), stamp_us(msg.received), self.now_us()))

    def on_timeline(self, msg):
        self.timeline.append((self.now_us(), stamp_us(msg.header.stamp), stream_of(msg)))

    def on_alignment(self, msg):
        self.alignment.append((self.now_us(), msg))

    def settled_estimates(self):
        """The latest valid estimate per compared stream whose window starts
        SETTLE_S after the first direct sample, or None for each missing."""
        if not self.direct:
            return {other: None for other in EXPECTED_LAG_US}
        first = self.direct[0][0]
        latest = {other: None for other in EXPECTED_LAG_US}
        for _, msg in self.alignment:
            if msg.other not in latest or not msg.valid or msg.reference != REFERENCE:
                continue
            window_start = stamp_us(msg.header.stamp) - int(msg.window_s * 1e6)
            if window_start >= first + SETTLE_S * 1e6:
                latest[msg.other] = msg
        return latest


class TestSimEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.context = rclpy.Context()
        rclpy.init(context=cls.context, domain_id=DOMAIN_ID)
        cls.node = rclpy.create_node("bear_ptp_e2e_listener", context=cls.context)
        cls.executor = SingleThreadedExecutor(context=cls.context)
        cls.executor.add_node(cls.node)

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown()
        cls.node.destroy_node()
        rclpy.try_shutdown(context=cls.context)

    def test_one_clock(self):
        got = Collector(self.node)
        start = time.monotonic()
        while time.monotonic() - start < DEADLINE_S:
            self.executor.spin_once(timeout_sec=0.05)
            if all(got.settled_estimates().values()):
                break
        elapsed = time.monotonic() - start
        self.report(got, elapsed)

        # Samples flow from both boards' nodes, and from both mesh children.
        self.assertGreater(got.count(2), 200, "node 2 frames on /bear_ptp/samples")
        self.assertGreater(got.count(3), 200, "node 3 frames on /bear_ptp/samples")
        self.assertGreater(len(got.direct), 200, "samples on /direct_imu/samples")

        # The mesh stamps are on this host's clock: a frame reaches the
        # bridge the simulated 3 +- 1 ms after acquisition, less its node's
        # error and the seed's bias; never before its own stamp. A seed on
        # the wrong clock, or off by milliseconds, fails here first.
        for node in (2, 3):
            frames = got.mesh[node]
            path = sorted((received - stamp) / 1000.0 for stamp, received, _ in frames)
            expected_ms = (SIM_DELIVERY_US - NODE_ERRORS_US[node] - MASTER_SEED_BIAS_US) / 1000.0
            self.assertGreaterEqual(path[0], 0.0, "node %d stamp after its own arrival" % node)
            self.assertGreater(path[len(path) // 10], expected_ms - 1.5,
                               "node %d received - stamp, 10th percentile, ms" % node)
            self.assertLess(path[len(path) // 10], expected_ms + 3.0,
                            "node %d received - stamp, 10th percentile, ms" % node)
            # The RECAL halts happened, and their backlog still arrived.
            arrivals = [received for _, received, _ in frames]
            halts = sum(1 for a, b in zip(arrivals, arrivals[1:])
                        if b - a > 0.6 * RECAL_WINDOW_S * 1e6)
            self.assertGreaterEqual(halts, 2, "node %d RECAL halts seen" % node)

        # The direct stream is stamped at acquisition: a little before its
        # line reached the host (the simulator delivers 2 +- 1 ms later),
        # never after, and the published message is not held back either.
        latency = sorted((received - stamp) / 1000.0 for stamp, received, _ in got.direct)
        self.assertGreaterEqual(latency[0], 0.0, "a direct stamp after its own arrival")
        self.assertLessEqual(statistics.median(latency), 5.0, "direct stamps vs received, ms")
        self.assertLessEqual(latency[int(0.95 * (len(latency) - 1))], 10.0,
                             "direct stamps vs received, 95th percentile, ms")
        here = sorted((now - stamp) / 1000.0 for stamp, _, now in got.direct)
        self.assertLessEqual(statistics.median(here), 20.0,
                             "direct stamps vs arrival at a subscriber, ms")

        # /timeline is in stamp order once every stream is flowing (before
        # that, a stream that starts after the others can only come in late).
        streams = {"bear_ptp:2:128", "bear_ptp:3:1", REFERENCE}
        seen, steady_from = set(), None
        for here_us, _, stream in got.timeline:
            seen.add(stream)
            if seen >= streams:
                steady_from = here_us + int(STEADY_AFTER_S * 1e6)
                break
        self.assertIsNotNone(steady_from, "not every stream reached /timeline")
        steady = [s for here_us, s, _ in got.timeline if here_us >= steady_from]
        self.assertGreater(len(steady), 1000)
        backwards = sum(1 for a, b in zip(steady, steady[1:]) if b < a)
        self.assertEqual(backwards, 0, "/timeline stamps went backwards")

        # The lags: the stitcher recovers each node's injected error.
        settled = got.settled_estimates()
        for other, expected in EXPECTED_LAG_US.items():
            msg = settled[other]
            self.assertIsNotNone(msg, "no settled valid estimate for %s" % other)
            self.assertAlmostEqual(msg.lag_us, expected, delta=LAG_TOLERANCE_US,
                                   msg="%s lag %+.1f us, expected %+d" % (
                                       other, msg.lag_us, expected))

    def report(self, got, elapsed):
        print("\n[e2e] domain %d, collected %.1f s: node 2 %d, node 3 %d, direct %d, "
              "timeline %d" % (DOMAIN_ID, elapsed, got.count(2), got.count(3),
                               len(got.direct), len(got.timeline)))
        for node in sorted(got.mesh):
            frames = got.mesh[node]
            path = sorted((received - stamp) / 1000.0 for stamp, received, _ in frames)
            arrivals = [received for _, received, _ in frames]
            gaps = [(b - a) / 1e6 for a, b in zip(arrivals, arrivals[1:])
                    if b - a > 0.6 * RECAL_WINDOW_S * 1e6]
            print("[e2e] node %d received - stamp, ms: min %.2f p10 %.2f median %.2f max %.1f; "
                  "halts %s" % (node, path[0], path[len(path) // 10], statistics.median(path),
                                path[-1], " ".join("%.2fs" % g for g in gaps) or "none"))
        if got.direct:
            latency = [(received - stamp) / 1000.0 for stamp, received, _ in got.direct]
            print("[e2e] direct received - stamp, ms: min %.2f median %.2f max %.2f" % (
                min(latency), statistics.median(latency), max(latency)))
        whole = [s for _, s, _ in got.timeline]
        print("[e2e] /timeline backward steps over the whole run: %d" % sum(
            1 for a, b in zip(whole, whole[1:]) if b < a))
        first = got.direct[0][0] if got.direct else None
        for _, msg in got.alignment:
            if not msg.valid and msg.reference_samples == 0:
                continue
            age = ("%5.1f s" % ((stamp_us(msg.header.stamp) - first) / 1e6)
                   if first is not None else "   ?  ")
            print("[e2e] window end %s after first direct: %-15s lag %+8.1f us corr %.3f %s" % (
                age, msg.other, msg.lag_us, msg.correlation, "" if msg.valid else "INVALID"))
        for other, msg in got.settled_estimates().items():
            print("[e2e] SETTLED %-15s %s (expected %+d)" % (
                other, "none" if msg is None else "%+.1f us" % msg.lag_us,
                EXPECTED_LAG_US[other]))


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_exit_codes(self, proc_info):
        # Every process stops cleanly on the launch's SIGINT.
        launch_testing.asserts.assertExitCodes(proc_info)

    def test_links_removed_and_csv_written(self):
        try:
            # The simulator removes its own links when it stops.
            self.assertFalse(os.path.lexists(os.path.join(LINK_DIR, "master")))
            self.assertFalse(os.path.lexists(os.path.join(LINK_DIR, "direct")))
            # The stitcher wrote its CSV, header and rows.
            with open(CSV_PATH) as f:
                header = f.readline()
                rows = sum(1 for _ in f)
            self.assertTrue(header.startswith("stamp_unix_us,"))
            self.assertGreater(rows, 1000)
        finally:
            shutil.rmtree(WORK_DIR, ignore_errors=True)

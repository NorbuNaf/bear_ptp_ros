"""The test setup against the protocol simulator: no boards needed.

    ros2 launch bear_ptp_bringup sim_test_setup.launch.py \
        node_errors:="3=300 2=-200" direct_error:=0

Starts `python -m bear_ptp_host.sim --link-dir <link_dir>`, which puts a
fake Bear_PTP master (children node 2 MPU6050 and node 3 BNO085) and a fake
direct BNO085 on pseudo-terminals and links them as <link_dir>/master and
<link_dir>/direct. Once the simulator has printed both links, the mesh
bridge, the direct IMU node and the stitcher start on them, exactly as
test_setup.launch.py would on real ports.

All simulated devices feel one body moving, sampled at the true instant on
this host's realtime clock. node_errors adds a fixed error (µs) to a child's
stamps and direct_error to the direct IMU's, positive = stamped late, so
/timeline/alignment should report lag = node error - direct error for each
child. Stopping the simulator stops the launch.
"""

import os
import shlex
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit, OnProcessIO
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

DEFAULT_LINK_DIR = "/tmp/bear_ptp_sim"


def _setup(context):
    share = get_package_share_directory("bear_ptp_bringup")
    link_dir = os.path.abspath(LaunchConfiguration("link_dir").perform(context))
    node_errors = shlex.split(LaunchConfiguration("node_errors").perform(context))
    direct_error = LaunchConfiguration("direct_error").perform(context).strip() or "0"
    seed = LaunchConfiguration("sim_seed").perform(context).strip() or "0"
    noise = LaunchConfiguration("sim_noise").perform(context).strip()

    # The interpreter running this launch file is the one with bear_ptp_host
    # installed (the pixi env, the python3 that pip installed it into, or the
    # Pi container's python3 with it on PYTHONPATH, which the child inherits).
    cmd = [sys.executable, "-u", "-m", "bear_ptp_host.sim", "--link-dir", link_dir,
           "--direct-error=" + direct_error, "--seed=" + seed]
    if noise:
        cmd.append("--noise=" + noise)
    if node_errors:
        cmd += ["--node-error"] + node_errors
    sim = ExecuteProcess(cmd=cmd, name="bear_ptp_sim", output="screen")

    nodes = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, "launch", "test_setup.launch.py")),
        launch_arguments={
            "master_port": os.path.join(link_dir, "master"),
            "direct_port": os.path.join(link_dir, "direct"),
            "csv_path": LaunchConfiguration("csv_path"),
            "config": LaunchConfiguration("config"),
        }.items())

    # Start the nodes on the simulator's own announcement of its links
    # ("master <pty> -> <link>", then "direct ..."), not on the links
    # existing: a link left by a simulator that was killed can still be
    # there, pointing at a pty nobody serves.
    seen = {"text": "", "started": False}

    def on_stdout(event):
        if seen["started"]:
            return None
        seen["text"] += event.text.decode(errors="replace")
        names = {line.split(" ", 1)[0] for line in seen["text"].splitlines() if " -> " in line}
        if {"master", "direct"} <= names:
            seen["started"] = True
            return [LogInfo(msg="simulator links ready in %s: starting the nodes" % link_dir),
                    nodes]
        return None

    return [
        RegisterEventHandler(OnProcessIO(target_action=sim, on_stdout=on_stdout)),
        RegisterEventHandler(OnProcessExit(
            target_action=sim,
            on_exit=[EmitEvent(event=Shutdown(reason="the simulator exited"))])),
        sim,
    ]


def generate_launch_description():
    config = os.path.join(get_package_share_directory("bear_ptp_bringup"),
                          "config", "test_setup.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("link_dir", default_value=DEFAULT_LINK_DIR,
                              description="directory for the simulator's master/direct links"),
        DeclareLaunchArgument("node_errors", default_value="",
                              description='stamp errors of the children, µs, e.g. "3=300 2=-200"'),
        DeclareLaunchArgument("direct_error", default_value="0",
                              description="stamp error of the direct IMU, µs"),
        DeclareLaunchArgument("sim_seed", default_value="0",
                              description="simulator motion and jitter seed"),
        DeclareLaunchArgument("sim_noise", default_value="",
                              description="sensor noise, m/s^2 rms; empty = the simulator's 0.02"),
        DeclareLaunchArgument("csv_path", default_value="",
                              description="write the timeline to this CSV; empty = no CSV"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file for all three nodes"),
        OpaqueFunction(function=_setup),
    ])

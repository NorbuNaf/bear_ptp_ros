"""The mesh host of a two-host setup: mesh bridge, stitcher and live plot.

    ros2 launch bear_ptp_bringup mesh_station.launch.py \
        master_port:=/dev/serial/by-id/usb-Raspberry_Pi_Pico_<serial>-if00 \
        csv_path:=/tmp/two_host.csv

The direct IMU runs on the other host (the Raspberry Pi 4, in its ROS 2
Humble container, docker/compose.yaml), on the same ROS_DOMAIN_ID:

    ros2 launch bear_ptp_bringup direct_imu.launch.py \
        port:=/dev/serial/by-id/usb-Raspberry_Pi_Pico_<serial>-if00

This host publishes /bear_ptp/samples, stamped on its realtime clock; the
other publishes /direct_imu/samples, stamped on ITS realtime clock. The
stitcher here merges both and measures the lag of each mesh accelerometer
against the direct one. With the two IMUs bolted together that lag is the
whole chain's error and, above all, how far apart the two hosts' clocks
are: nothing in ROS synchronises them. The live plot draws every stream by
its stamp, so that offset is visible as it happens.

max_lag_ms (default 10) is the stitcher's lag search. With chrony keeping
the two hosts within a millisecond (README, "One clock across the PC and
the Raspberry Pi") every real lag is a few ms; a wider search only lets
in far peaks that a bump cut by the window edge can produce (-127 ms at r
0.66 on the bench under the earlier 200 ms default). Two hosts on separate
NTP clients can be tens of ms apart: widen it (200) until chrony is set
up, since a lag outside the search is reported invalid rather than found.
It overrides the stitcher's max_lag_ms in the config file, and its
reference (default direct_imu:0:1, the direct BNO085's accelerometer;
direct_imu:0:128 for a direct MPU6050, whose filter delay shows in
every lag unless its BEAR_MPU6050_LAG_US matches its DLPF and rate).
plot:=false
leaves the window out (a host without a display). The port argument is
master_port: `--show-args` also lists the included mesh.launch.py's
`port`, which this file overwrites with master_port.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("bear_ptp_bringup")
    config = os.path.join(share, "config", "test_setup.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("master_port", default_value="",
                              description="Bear_PTP master serial port; empty = find node 0"),
        DeclareLaunchArgument("csv_path", default_value="",
                              description="write the timeline to this CSV; empty = no CSV"),
        DeclareLaunchArgument("max_lag_ms", default_value="10",
                              description="stitcher lag search, ± ms"),
        DeclareLaunchArgument("reference", default_value="direct_imu:0:1",
                              description="stream the mesh is measured against; "
                                          "direct_imu:0:128 for a direct MPU6050"),
        DeclareLaunchArgument("plot", default_value="true",
                              description="open the live plot window"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file for every node"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, "launch", "mesh.launch.py")),
            launch_arguments={"port": LaunchConfiguration("master_port"),
                              "config": LaunchConfiguration("config")}.items()),
        Node(
            package="bear_ptp_timeline", executable="stitcher", name="stitcher",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"csv_path": ParameterValue(LaunchConfiguration("csv_path"),
                                                    value_type=str),
                         "max_lag_ms": ParameterValue(LaunchConfiguration("max_lag_ms"),
                                                      value_type=float),
                         "reference": ParameterValue(LaunchConfiguration("reference"),
                                                     value_type=str)}],
        ),
        Node(
            package="bear_ptp_timeline", executable="live_plot", name="live_plot",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config")],
            condition=IfCondition(LaunchConfiguration("plot")),
        ),
    ])

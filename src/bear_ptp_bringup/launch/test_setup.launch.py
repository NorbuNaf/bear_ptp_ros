"""The whole test setup: mesh bridge, direct IMU and timeline stitcher.

    ros2 launch bear_ptp_bringup test_setup.launch.py \
        master_port:=/dev/ttyACM0 direct_port:=/dev/ttyACM1 csv_path:=/tmp/timeline.csv

A port given is used as is, and never probed. A port left empty is found
by auto-detection: the node opens each Pico port in turn and listens until
a line says what the board is (a master's status, a child's, a direct
IMU's), letting go of the port as soon as it does. With both ports empty
both nodes probe at the same moment, and a port the other node is
listening to is busy: it is tried again within a second (at a random
moment, so the two do not collide again), up to ten times before falling
back to the normal 2 s retry. Startup then takes a few seconds longer;
naming both ports avoids that and is what to do on a machine with other
Picos plugged in.

The stitcher merges /bear_ptp/samples and /direct_imu/samples into
/timeline in stamp order and publishes the measured lag of each mesh
accelerometer against the direct BNO085 on /timeline/alignment.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("bear_ptp_bringup")
    config = os.path.join(share, "config", "test_setup.yaml")

    def include(name, port_argument):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, "launch", name)),
            launch_arguments={"port": LaunchConfiguration(port_argument),
                              "config": LaunchConfiguration("config")}.items())

    return LaunchDescription([
        DeclareLaunchArgument("master_port", default_value="",
                              description="Bear_PTP master serial port; empty = find node 0"),
        DeclareLaunchArgument("direct_port", default_value="",
                              description="direct IMU serial port; empty = find it"),
        DeclareLaunchArgument("csv_path", default_value="",
                              description="write the timeline to this CSV; empty = no CSV"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file for all three nodes"),
        LogInfo(
            msg="master_port and direct_port are both empty: both nodes auto-detect their "
                "boards at once and may find each other's port busy for a moment (retried "
                "within a second). Name both ports to skip the probing.",
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration("master_port"), "' == '' and '",
                LaunchConfiguration("direct_port"), "' == ''"]))),
        include("mesh.launch.py", "master_port"),
        include("direct_imu.launch.py", "direct_port"),
        Node(
            package="bear_ptp_timeline", executable="stitcher", name="stitcher",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"csv_path": ParameterValue(LaunchConfiguration("csv_path"),
                                                    value_type=str)}],
        ),
    ])

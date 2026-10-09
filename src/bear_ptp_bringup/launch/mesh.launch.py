"""The Bear_PTP mesh bridge on its own.

    ros2 launch bear_ptp_bringup mesh.launch.py port:=/dev/ttyACM0

The bridge owns the master's serial port: it seeds the master from this
host's realtime clock and publishes every child's frames on
/bear_ptp/samples, stamped with their acquisition time. port:="" (the
default) finds node 0 among the Pico ports.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory("bear_ptp_bringup"),
                          "config", "test_setup.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("port", default_value="",
                              description="master serial port; empty = find node 0"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file (mesh_bridge section)"),
        Node(
            package="bear_ptp_bridge", executable="mesh_bridge", name="mesh_bridge",
            output="screen", emulate_tty=True,
            # The file first, then the port: later entries win. The port is
            # forced to a string, or an empty value would parse as YAML null.
            parameters=[LaunchConfiguration("config"),
                        {"port": ParameterValue(LaunchConfiguration("port"), value_type=str)}],
        ),
    ])

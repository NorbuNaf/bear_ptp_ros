"""The direct IMU node on its own.

    ros2 launch bear_ptp_bringup direct_imu.launch.py port:=/dev/ttyACM1

The node owns the port of a Pico running Bear_direct_imu: it fits the
board's clock to this host's from PING round trips and publishes
/direct_imu/samples and /direct_imu/imu stamped with acquisition time.
port:="" (the default) finds the first Pico printing direct-IMU lines.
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
                              description="direct IMU serial port; empty = find it"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file (direct_imu section)"),
        Node(
            package="bear_ptp_bridge", executable="direct_imu", name="direct_imu",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"port": ParameterValue(LaunchConfiguration("port"), value_type=str)}],
        ),
    ])

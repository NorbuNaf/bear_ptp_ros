"""The touch sensor's GPIO input on the camera's Pi, alone: gpio_edges.

    ros2 launch bear_ptp_bringup touch_edges.launch.py
    ros2 launch bear_ptp_bringup touch_edges.launch.py gpio_line:=22
    ros2 launch bear_ptp_bringup touch_edges.launch.py gpio_chip:=fake

A capacitive touch sensor (a TTP223 module: push-pull output, high while
touched) lights the LED the camera films, and the same output goes to
GPIO27 (header pin 13) of the Raspberry Pi that owns the camera. gpio_edges
requests that line with both edges and EVENT_CLOCK_REALTIME: the kernel
stamps every edge on CLOCK_REALTIME in the GPIO interrupt, the clock the
camera stamps its frames on, and the node publishes each one on
/touch/edges as stream touch:0:<gpio_line> (values [level after the edge
(1 touched), edge counter], clock 5). Record that topic with the camera
and the IMUs, tap the pad (mounted with the IMUs), and camera_review
(--edges auto) and live_plot (inputs including /touch/edges) mark each
edge against the frames and the IMUs' |a|.

Run it on the Pi with the camera (camera.launch.py or the camera service
running): the edges are on that host's clock. camera_touch_calib.launch.py
starts gpio_edges itself; do not run both on one line (the second finds it
busy and says who holds it). Wiring: the module's VCC to 3V3 (pin 1 or 17;
never 5 V, the Pi's GPIOs are not 5 V tolerant), GND to GND (pin 14, next
to pin 13), OUT to GPIO27 (pin 13) and through 330 ohm to 1 kohm to the
LED's anode, its cathode to GND. In the Raspberry Pi's container the GPIO
chip needs its device-cgroup rule (docker/compose.yaml), as led_sync's.

gpio_line (default 27) and, when given, gpio_chip override camera.yaml's
gpio_edges section; everything else (bias, active_low, topic, source,
report) comes from the config.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def gpio_edges_node(context):
    overrides = {"gpio_line": int(LaunchConfiguration("gpio_line").perform(context))}
    chip = LaunchConfiguration("gpio_chip").perform(context).strip()
    if chip:
        overrides["gpio_chip"] = chip
    return [Node(
        package="bear_ptp_camera", executable="gpio_edges", name="gpio_edges",
        output="screen", emulate_tty=True,
        parameters=[LaunchConfiguration("config").perform(context), overrides],
    )]


def generate_launch_description():
    config = os.path.join(get_package_share_directory("bear_ptp_bringup"),
                          "config", "camera.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("gpio_line", default_value="27",
                              description="GPIO line the touch sensor's OUT is on (BCM number "
                                          "on a Pi; 27 = header pin 13)"),
        DeclareLaunchArgument("gpio_chip", default_value="",
                              description="GPIO chip (/dev/gpiochipN, \"fake\" = no hardware); "
                                          "empty = camera.yaml's (the header's chip by label)"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file (its gpio_edges section)"),
        OpaqueFunction(function=gpio_edges_node),
    ])

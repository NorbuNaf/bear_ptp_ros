"""How late the camera's frames are against a touch sensor's edges: the touch check.

    ros2 launch bear_ptp_bringup camera_touch_calib.launch.py \
        device:=/dev/v4l/by-path/<the camera's USB port>-video-index0 \
        csv_path:=/tmp/touch_calib.csv
    ros2 launch bear_ptp_bringup camera_touch_calib.launch.py gpio_edges:=false \
        edges_topic:=/bear_ptp/samples edge_stream:=bear_ptp:2:131
    ros2 launch bear_ptp_bringup camera_touch_calib.launch.py gpio_edges:=false \
        edges_topic:=/direct_imu/samples edge_stream:=direct_imu:0:131

A capacitive touch sensor (a TTP223 module: push-pull output, high while
touched) drives an LED that the camera films, and the same output goes to
a GPIO input whose edges are stamped where they happen.

By default (gpio_edges:=true) that input is GPIO27 (header pin 13) of the
Raspberry Pi that owns the camera: this file starts gpio_edges with
uvc_camera and camera_led_calib, the kernel stamps every edge on
CLOCK_REALTIME in the GPIO interrupt (the clock the camera stamps its
frames on), and camera_led_calib reads them from /touch/edges as stream
touch:0:27 (touch:0:<gpio_line>: pass edge_stream to match when gpio_line
changes). Edges and frames are then on one clock, as with led_sync, and
the result is a delay_us measurement like the LED calibration's (human
paced, so fewer edges), with the touch pad on the rig. Wiring
(touch_edges.launch.py): the module's VCC to the Pi's 3V3 (pin 1 or 17;
never 5 V), GND to GND (pin 14), OUT to GPIO27 (pin 13) and through 330 ohm
to 1 kohm to an LED's anode, the LED's cathode to GND.

With gpio_edges:=false the edges come from a Pico's GP27 instead: its
firmware, built with the "touch" driver on that node (Bear_PTP README:
-DBEAR_SENSORS_NODE2="mpu6050;touch", or -DBEAR_DIRECT_IMU_SENSORS=
"bno085;touch" for the direct IMU), stamps every GP27 edge on its timer
in an interrupt and sends it down the IMUs' own path as report 0x83
(values [level after the edge, edge counter]), so the edges arrive stamped
on the same clock as the IMU samples: the mesh's (clock 1 or 2) on
/bear_ptp/samples, or the direct IMU's (3, or 4 with mesh_clock_port) on
/direct_imu/samples. The lag camera_led_calib reports is then end to end:
the camera's delay error plus how far the camera host's clock is from the
mesh. That is what a recording's camera-vs-IMU alignment is, and the part
of it the LED calibration (one host's clock) cannot see. The mesh bridge
(mesh.launch.py) or direct_imu runs separately, and may run on the other
host; pass edges_topic and edge_stream (bear_ptp:2:131: node 2's touch
edges) as above. edges_topic then carries every IMU sample too (500+ a
second; the edges' queue is 1000 deep here for that); the other streams
are counted (other_streams in /diagnostics) and ignored. Wiring (Bear_PTP
README, "Touch edges on GP27"): VCC to the Pico's 3V3(OUT) (pin 36), GND to
GND, OUT to GP27 (pin 32) and the LED as above.

The module's own LED is too small and dim to film. Aim the LED so it
lights a white card that fills the view, or put it behind a paper diffuser
over the lens: the analysis needs the LED to change many rows (the edges
must land on rows spanning a quarter of the image or more), and the scene
to stay still.

Technique: wait for "the camera's frame fit has settled" in the log
(FrameTiming.fit_settled: 130 s or more after the camera starts, about 230 s
for a camera 12 ppm from its URB lock; edges before that are counted as
edges_before_fit and left out). Then touch the pad, hold it 0.4 s or more,
release, pause 0.4 s or more, and again, at an uneven pace (so the edges
fall on different rows), with the hand out of the camera's view. Each edge
must stand alone in its +-max_lag_ms window (150 ms) with steady light: a
touch held or paused for less than about 2 x max_lag_ms (300 ms) spoils
both of its edges ("unsteady light"), and the log line counts such edges
(edges_too_close) and says so. A touch is two edges (on and off): the
default min_edges 20 is ten touches that measure, a minute or so with the
skips; valid results then keep improving as you go on. The edge counter in
values[1] shows edges lost on the way (edges_lost in /diagnostics and the
log line).

exposure_us (default 1000) overrides the camera's exposure from the config:
manual and short, as for the LED calibration. Do not pass 0 (auto
exposure): the light level the LED changes is what auto exposure reacts to.

What the number means: camera_led_calib logs, every report_period_s, how
late the camera's frames are stamped against the edges' clock (lag_us on
/camera/alignment, reference the edge stream, other camera:<frame_id>;
> 0 = the camera is late), the measured delay, and the row time and
readout_us (which do not depend on the clock: put readout_us in the
config as the LED calibration says). With gpio_edges' edges (clock 5, the
camera's own) the line advises delay_us as the LED calibration does. With
a Pico's edges on the mesh's clock it does NOT tell you to put the delay
in delay_us: delay_us comes from the LED calibration, on one clock. With
that delay_us in camera.yaml, the lag left here is the camera host's
offset from the mesh plus the calibration's residual: tens of us with
bear-mesh-time.service on the camera's host (`journalctl -u bear-mesh-time`
shows "mesh - host", the same offset with the opposite sign: a host ahead
of the mesh makes the lag positive), more with chrony alone over Wi-Fi
(1.37 ms on 2026-11-02). Edges on a direct IMU's own mesh child (clock 4,
mesh_clock_port) against the camera are two clocks for certain: a warning
and WARN in /diagnostics. A direct IMU without a mesh clock (clock 3) on
the camera's host is the camera's own clock, and the result is a delay_us
like the LED calibration's.

In the Raspberry Pi's container the GPIO chip needs its device-cgroup rule
(docker/compose.yaml), as for led_sync. Give csv_path a path in the checkout
(/ws/bear_ptp_ros/touch_calib.csv): the container's /tmp is deleted with a
`docker compose run --rm` container.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# /bear_ptp/samples carries every IMU sample of the mesh as well as the
# edges (500+ a second, reliable): led_sync's 100 would be 0.2 s of them.
# (Harmless for /touch/edges, which carries the edges only.)
EDGES_QOS_DEPTH = 1000


def generate_launch_description():
    config = os.path.join(get_package_share_directory("bear_ptp_bringup"),
                          "config", "camera.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value="",
                              description="camera device (/dev/v4l/by-path/...); empty = the "
                                          "first capture device offering the pixel format"),
        DeclareLaunchArgument("exposure_us", default_value="1000",
                              description="manual exposure during the check, us "
                                          "(the camera's unit is 100 us)"),
        DeclareLaunchArgument("gpio_edges", default_value="true",
                              description="start gpio_edges: the touch sensor on this Pi's "
                                          "gpio_line, on the camera's clock; false for a "
                                          "Pico's touch edges (pass edges_topic, edge_stream)"),
        DeclareLaunchArgument("gpio_line", default_value="27",
                              description="gpio_edges' line (BCM number; 27 = header pin 13); "
                                          "edge_stream must then be touch:0:<gpio_line>"),
        DeclareLaunchArgument("edge_stream", default_value="touch:0:27",
                              description="the touch edges' stream, <source>:<node>:<report>: "
                                          "touch:0:27 gpio_edges on GPIO27; bear_ptp:2:131 "
                                          "node 2's (report 131 = 0x83), direct_imu:0:131 the "
                                          "direct IMU's"),
        DeclareLaunchArgument("edges_topic", default_value="/touch/edges",
                              description="the SensorSample topic the edges come on "
                                          "(/bear_ptp/samples, /direct_imu/samples for a Pico's)"),
        DeclareLaunchArgument("min_edges", default_value="20",
                              description="edges measured before the result counts as valid "
                                          "(a touch is two)"),
        DeclareLaunchArgument("csv_path", default_value="",
                              description="one line per measured edge to this CSV; empty = none"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file for all three nodes"),
        Node(
            package="bear_ptp_camera", executable="uvc_camera", name="uvc_camera",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"device": ParameterValue(LaunchConfiguration("device"), value_type=str),
                         "exposure_us": ParameterValue(LaunchConfiguration("exposure_us"),
                                                       value_type=float)}],
        ),
        Node(
            package="bear_ptp_camera", executable="gpio_edges", name="gpio_edges",
            output="screen", emulate_tty=True,
            condition=IfCondition(LaunchConfiguration("gpio_edges")),
            parameters=[LaunchConfiguration("config"),
                        {"gpio_line": ParameterValue(LaunchConfiguration("gpio_line"),
                                                     value_type=int)}],
        ),
        Node(
            package="bear_ptp_camera", executable="camera_led_calib", name="camera_led_calib",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"edge_stream": ParameterValue(LaunchConfiguration("edge_stream"),
                                                       value_type=str),
                         "edges_topic": ParameterValue(LaunchConfiguration("edges_topic"),
                                                       value_type=str),
                         "edges_qos_depth": EDGES_QOS_DEPTH,
                         "min_edges": ParameterValue(LaunchConfiguration("min_edges"),
                                                     value_type=int),
                         "csv_path": ParameterValue(LaunchConfiguration("csv_path"),
                                                    value_type=str)}],
        ),
    ])

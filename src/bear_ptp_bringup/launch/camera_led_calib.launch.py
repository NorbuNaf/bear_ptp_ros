"""The camera's delay from an LED: camera node, LED blinker and calibration together.

    ros2 launch bear_ptp_bringup camera_led_calib.launch.py \
        device:=/dev/v4l/by-path/<the camera's USB port>-video-index0 \
        csv_path:=/tmp/led_calib.csv
    ros2 launch bear_ptp_bringup camera_led_calib.launch.py gpio_line:=27 exposure_us:=500

led_sync switches an LED on GPIO line gpio_line (BCM numbering on a
Raspberry Pi: 17 = header pin 11) at random instants about twice a second
and publishes each edge's instant on this host's realtime clock, to a few
microseconds. The camera films it: its rolling shutter catches each edge
partway down a frame, at the row being exposed at that instant.
camera_led_calib fits where the edges land against when they happened and
logs, every report_period_s (5 s), the delay_us and readout_us to put into
config/camera.yaml for this camera, mode and host ("put delay_us: N in
camera.yaml (uvc_camera) and restart it": the parameters are read-only,
so uvc_camera takes them at its next start). It starts measuring only
once uvc_camera says its frame-period fit holds the true line
(FrameTiming.fit_settled: max(fit_window_s, 2 C) + 10 s after the camera
opens or the fit restarts, C the camera's URB phase cycle; 130 s for a
30 fps camera 22 ppm or more from its URB lock, about 230 s at 12 ppm;
until then the stamps may be up to 2 x 4000/m us off, m the URB phases
the frames sample (2.7 ms at 30 fps; about 1.1-1.3 ms seen in
simulation), and the log says it is waiting), and the result is valid from
min_edges measured edges after that (20: about 10 s of edges, longer when
some are skipped). So expect the first valid line two to four minutes
after the start; if the fit restarts or stops holding (more than 30
frames missing, a rate change, the camera reopened) everything measured
is dropped and the wait begins again; that also clears what was measured
on the few frames that can go out off, and not provisional, just before
a restart. Frames uvc_camera marks provisional (FrameTiming.provisional:
a stamp that may still be a whole number of periods off, and every frame
within 1 s of a frame drop the driver's sequence did not show) are left
out, so such a drop costs about a second of edges. A camera whose URB
cycle is longer than fit_window_s (closer than about 11 ppm to the lock
at 30 fps with the 120 s window) never settles: the log keeps waiting,
and /diagnostics "uvc_camera: timing" names a fit_window_s that would
hold it (set it in the config and start again). settle_s
(camera_led_calib, 0 by default) only adds a wait on top of fit_settled.

Wiring (Pi 4): GPIO17, pin 11 -> 330 ohm to 1 kohm -> LED -> GND, pin 9.
Aim the LED so it lights a white card that fills the view, or put a
diffuser (paper) over the lens with the LED behind it: the analysis needs
the LED's light to change many rows, and the scene to stay still.

exposure_us (default 1000) overrides the camera's exposure from the config:
manual and short, so an edge spans few rows and the stamp's exposure term
is known exactly. Do not pass 0 (auto exposure): the light level the LED
changes is what auto exposure reacts to. The camera's size and rate come
from the config; calibrate each mode you use.

camera_led_calib decodes ~17 frames a second (those near an edge) on one
thread. If a Raspberry Pi 4 cannot keep up at 1080p (decode_dropped grows
in /diagnostics "camera_led_calib: calibration", or decode_mean_ms is above
~50 ms), set its reduce to 2 in the config: it measures as well and decodes
in about half the time.

All three nodes must run on the host that owns the camera: the LED's
instants and the frames' stamps must come from the same clock. In the
Raspberry Pi's container the GPIO chip needs its device-cgroup rule
(docker/compose.yaml), and csv_path a path in the checkout
(/ws/bear_ptp_ros/led_calib.csv): the container's /tmp is deleted with a
`docker compose run --rm` container. The IMU is not needed here. To see
how the frames fall against the IMUs' clock (this delay plus the camera
host's offset from the mesh), use camera_touch_calib.launch.py.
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
                          "config", "camera.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value="",
                              description="camera device (/dev/v4l/by-path/...); empty = the "
                                          "first capture device offering the pixel format"),
        DeclareLaunchArgument("gpio_line", default_value="17",
                              description="GPIO line driving the LED (BCM number on a Pi; "
                                          "17 = header pin 11)"),
        DeclareLaunchArgument("exposure_us", default_value="1000",
                              description="manual exposure during the calibration, us "
                                          "(the camera's unit is 100 us)"),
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
            package="bear_ptp_camera", executable="led_sync", name="led_sync",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"gpio_line": ParameterValue(LaunchConfiguration("gpio_line"),
                                                     value_type=int)}],
        ),
        Node(
            package="bear_ptp_camera", executable="camera_led_calib", name="camera_led_calib",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"csv_path": ParameterValue(LaunchConfiguration("csv_path"),
                                                    value_type=str)}],
        ),
    ])

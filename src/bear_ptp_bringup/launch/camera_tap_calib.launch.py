"""How late the camera's stamps are against an IMU, from taps: camera node and tap check.

    ros2 launch bear_ptp_bringup camera_tap_calib.launch.py csv_path:=/tmp/taps.csv
    ros2 launch bear_ptp_bringup camera_tap_calib.launch.py \
        inputs:=/bear_ptp/samples reference:=bear_ptp:3:1

The IMU node is started separately, on whichever host owns the IMU (the
direct IMU: direct_imu.launch.py, or the Raspberry Pi container's default
service); this file starts the camera and camera_tap_calib only. Both
hosts' clocks must agree (README, "One clock across the PC and the
Raspberry Pi"); with the camera and the IMU on one host they are one clock,
unless the IMU is stamped on the mesh's clock through a mesh child of its
own (direct_imu's mesh_clock_port, MESH_CLOCK_PORT in the Pi's container):
the camera stays on the host's system clock, and camera_tap_calib warns
(WARN in /diagnostics) that the lag then includes the offset between the
two. Put the host's system clock on the mesh with bear-mesh-time.service
instead, MESH_CLOCK_PORT empty. A mesh child's IMU (bear_ptp:3:1) is on the
mesh's clock as well, which that service keeps the camera's host on to tens
of us; camera_tap_calib cannot tell whether it runs, so it says so once
(info) and in its median line, and stays OK.

Frames uvc_camera marks provisional (FrameTiming.provisional: a stamp that
may still be a whole number of periods off) are left out; a tap whose onset
may lie in the hole they leave goes out invalid.

Taps count only once the camera's frame fit has settled
(FrameTiming.fit_settled): 130 s or more after this launch starts the
camera, with the default fit_window_s 120, about 230 s for a camera 12 ppm
from its URB lock. Until then the stamps may be up to 2 x 4000/m us off,
m the URB phases the frames sample (2.7 ms at 30 fps; about 1.1-1.3 ms
seen in simulation). camera_tap_calib says so at start, logs each tap
before then as NOT USED ("waiting for the camera's frame fit to settle"),
counts it (taps_before_fit in /diagnostics, WARN while it waits; such
taps are published invalid and never enter the median), and logs "the
camera's frame fit has settled, N s after it (re)started: taps count from
here": start tapping after that line. A tap counts only when its whole
window (+-max_lag_ms of the IMU's onset) lies in one settled stretch of
the fit, so it never measures with uvc_camera's dejitter off, without
FrameTiming, or for a camera that never settles. When the fit restarts or
stops holding (more than 30 frames missing, a rate change, the camera
reopened) it warns and the wait begins again. The taps measured before
were measured on a settled fit, but the frames just before a restart can
be off without being provisional (README, Known limits), so the taps
whose window ended within about 2 s (at 30 fps) before it are taken out
of the median, with a warning that says which, or, measured once the
restart is known, go out invalid; taps_withdrawn in /diagnostics counts
both. The others stay. "uvc_camera: timing" says how long the fit still
needs, or which fit_window_s would hold a camera that never settles.

Bolt the camera rigidly to the IMU (one plate, nothing that flexes), point
it at a still, textured scene, and tap the plate sharply a few dozen times,
a second or more apart. Each tap is a spike in the IMU's |a| and a jolt in
the image. camera_tap_calib logs each tap's lag and the median of the last
ten on /camera/alignment: lag > 0 = the camera is stamped LATE against the
IMU. With a short exposure the camera's onset reads late by its detection
delay (a few ms), so this checks delay_us for gross errors; the LED
calibration is what measures it.

exposure_us (default 2000) overrides the camera's exposure from the config:
manual and short. A row integrates its whole exposure and is stamped at its
middle, so under a long one (auto exposure indoors: 10 to 30 ms) a hard
tap's onset reads EARLY by up to half the exposure and a gentle one's
later, and camera_tap_calib warns. 0 (auto) is accepted but not
recommended; raise the light, or the camera's gain (the config's
`controls`), rather than the exposure.

inputs is a list of SensorSample topics (inputs:="[/a, /b]"; one topic
alone works too) and reference the IMU's accelerometer stream among them,
"<source>:<node>:<report>": direct_imu:0:1 is the direct BNO085,
bear_ptp:3:1 node 3's. inputs_reliable (default true) subscribes to them
reliably, as the bridges publish; false also hears a best-effort publisher.
In the Raspberry Pi's container give csv_path a path in the checkout
(/ws/bear_ptp_ros/taps.csv): the container's /tmp is deleted with a
`docker compose run --rm` container.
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
        DeclareLaunchArgument("inputs", default_value="[/direct_imu/samples]",
                              description="SensorSample topics, a yaml list (one topic alone "
                                          "works too)"),
        DeclareLaunchArgument("reference", default_value="direct_imu:0:1",
                              description="the IMU's accelerometer stream, "
                                          "<source>:<node>:<report>"),
        DeclareLaunchArgument("inputs_reliable", default_value="true",
                              description="subscribe to inputs reliably (as the bridges "
                                          "publish); false also hears best-effort publishers"),
        DeclareLaunchArgument("csv_path", default_value="",
                              description="one row per tap to this CSV; empty = none"),
        DeclareLaunchArgument("exposure_us", default_value="2000",
                              description="manual exposure during the tap check, us (the "
                                          "camera's unit is 100 us); 0 = auto, not recommended: "
                                          "a long exposure makes a hard tap's onset read early"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file for both nodes"),
        Node(
            package="bear_ptp_camera", executable="uvc_camera", name="uvc_camera",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"device": ParameterValue(LaunchConfiguration("device"), value_type=str),
                         "exposure_us": ParameterValue(LaunchConfiguration("exposure_us"),
                                                       value_type=float)}],
        ),
        Node(
            package="bear_ptp_camera", executable="camera_tap_calib", name="camera_tap_calib",
            output="screen", emulate_tty=True,
            # inputs without a value_type: the text is read as yaml, so a
            # list or a single topic both arrive as written (the node takes a
            # lone string as a one-element list).
            parameters=[LaunchConfiguration("config"),
                        {"inputs": ParameterValue(LaunchConfiguration("inputs")),
                         "reference": ParameterValue(LaunchConfiguration("reference"),
                                                     value_type=str),
                         "inputs_reliable": ParameterValue(
                             LaunchConfiguration("inputs_reliable"), value_type=bool),
                         "csv_path": ParameterValue(LaunchConfiguration("csv_path"),
                                                    value_type=str)}],
        ),
    ])

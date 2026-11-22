"""The UVC camera node on its own.

    ros2 launch bear_ptp_bringup camera.launch.py
    ros2 launch bear_ptp_bringup camera.launch.py \
        device:=/dev/v4l/by-path/<the camera's USB port>-video-index0

The node (bear_ptp_camera's uvc_camera) owns one V4L2 camera and publishes
every frame stamped with the instant its middle row was mid-exposure, on
this host's system realtime clock: the clock a direct IMU on this host
stamps on, unless that IMU has a mesh child of its own (mesh_clock_port,
MESH_CLOCK_PORT), which puts it on the mesh's clock and the camera ~1 ms or
more away over Wi-Fi; on a camera host put the system clock on the mesh
with bear-mesh-time.service instead. MJPEG frames go out as they came on
/camera/image_raw/compressed, with /camera/camera_info and
/camera/frame_timing (how each stamp was made) under the same header.

device:="" (the default) opens the first capture device offering the
configured pixel format. /dev/videoN moves with plugging order; a
/dev/v4l/by-path/ name stays with the USB port (`ls -l /dev/v4l/by-path/`).
device:=fake runs a synthetic rolling-shutter camera instead.

Every other setting (size, rate, exposure, and delay_us and readout_us
from the LED calibration) comes from config/camera.yaml, or the file given
as config:=. Every parameter is read once, at start (`ros2 param set` is
refused): edit the file and restart. Until delay_us is measured
(camera_led_calib.launch.py) the stamps are off by the camera's whole delay
and /diagnostics says "not calibrated". After every start the frame-period
fit takes a while to hold the true line (FrameTiming.fit_settled: 130 s or
more at 30 fps, never for a camera whose URB phase cycle is longer than
fit_window_s); until then "uvc_camera: timing" WARNs with what it waits
for, and the stamps may be up to 2 x 4000/m us off, m the URB phases the
frames sample (2.7 ms at 30 fps; about 1.1-1.3 ms seen in simulation).
Frames FrameTiming marks provisional may still be found a whole number of
periods off (among them every frame within 1 s of a frame drop the
driver's sequence did not show); the README's "Camera: known limits" says
what else a consumer must watch for.

preview:=true (the default) also starts camera_preview, which republishes
a small copy of every 6th frame (480 px wide, ~5 per second, ~100 KB/s) on
/camera/preview/compressed for watching the camera live from another host:
`ros2 run bear_ptp_camera camera_view` there. The full stream never
crosses the network. preview:=false leaves it out.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory("bear_ptp_bringup"),
                          "config", "camera.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value="",
                              description="camera device (/dev/v4l/by-path/...); empty = the "
                                          "first capture device offering the pixel format; "
                                          "fake = a synthetic camera"),
        DeclareLaunchArgument("config", default_value=config,
                              description="parameter file (uvc_camera and camera_preview "
                                          "sections)"),
        DeclareLaunchArgument("preview", default_value="true",
                              description="also run camera_preview: a small ~5 Hz copy of "
                                          "the images on /camera/preview/compressed"),
        Node(
            package="bear_ptp_camera", executable="uvc_camera", name="uvc_camera",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config"),
                        {"device": ParameterValue(LaunchConfiguration("device"), value_type=str)}],
        ),
        Node(
            package="bear_ptp_camera", executable="camera_preview", name="camera_preview",
            output="screen", emulate_tty=True,
            parameters=[LaunchConfiguration("config")],
            condition=IfCondition(LaunchConfiguration("preview")),
        ),
    ])

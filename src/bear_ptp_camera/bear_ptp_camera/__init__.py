"""A UVC camera on ROS 2, every frame stamped with its exposure instant on the
system realtime clock the IMUs are stamped on, and the tools that measure
the camera's delay.

    v4l2          the V4L2 ABI through ctypes, and a capture device (no ROS)
    timing        clock offsets, the frame-period fit, the stamp convention (no ROS)
    capture       a camera source: the V4L2 device, or a synthetic one (no ROS)
    jpeg          MJPEG fix-ups (missing Huffman tables) and decoding (no ROS)
    synth         a rolling-shutter camera simulator for tests and dry runs (no ROS)
    camera_info   camera_calibration yaml files -> CameraInfo fields (no ROS)
    gpio          the GPIO character device through ctypes: one output line (no ROS)
    led_analysis  LED edges seen row by row -> the camera's delay (no ROS)
    tap_analysis  taps seen by an IMU and by the camera -> their lag (no ROS)
    common        parameters, QoS and diagnostics the nodes share
    camera_node   node uvc_camera: frames -> CompressedImage, CameraInfo, FrameTiming
    led_sync      node led_sync: blinks an LED on a GPIO line, publishes each edge's instant
    led_calib     node camera_led_calib: the camera's delay from the LED edges
    tap_calib     node camera_tap_calib: the camera's lag against an IMU, from taps
"""

from setuptools import setup

package_name = "bear_ptp_camera"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    # Pure Python on purpose: V4L2 and the GPIO character device are driven
    # through ctypes and ioctl, so the Raspberry Pi's container needs no pip.
    # Pillow (JPEG decoding, calibration tools only) and numpy come from the
    # environment: pixi (matplotlib-base pulls Pillow) or apt (python3-pil).
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="NorbuNaf",
    maintainer_email="dhuparkrishiv@gmail.com",
    description="A UVC camera (V4L2) on ROS 2, each frame stamped with its exposure instant "
                "on the same clock as the IMUs, and the tools that measure its delay",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "uvc_camera = bear_ptp_camera.camera_node:main",
            "led_sync = bear_ptp_camera.led_sync:main",
            "gpio_edges = bear_ptp_camera.gpio_edges:main",
            "camera_led_calib = bear_ptp_camera.led_calib:main",
            "camera_tap_calib = bear_ptp_camera.tap_calib:main",
            "camera_preview = bear_ptp_camera.preview:main",
            "camera_view = bear_ptp_camera.camera_view:main",
            "camera_review = bear_ptp_camera.review:main",
        ],
    },
)

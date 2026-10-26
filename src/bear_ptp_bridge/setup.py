from setuptools import setup

package_name = "bear_ptp_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    # bear_ptp_host (the boards' protocol, links and clock fits) is not a ROS
    # package: the pixi environment installs it from ../Bear_PTP/host, and
    # the Raspberry Pi's container puts that directory on PYTHONPATH.
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="NorbuNaf",
    maintainer_email="dhuparkrishiv@gmail.com",
    description="Bear_PTP mesh frames and direct IMU samples on ROS 2, stamped at acquisition",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mesh_bridge = bear_ptp_bridge.mesh_bridge:main",
            "direct_imu = bear_ptp_bridge.direct_imu:main",
        ],
    },
)

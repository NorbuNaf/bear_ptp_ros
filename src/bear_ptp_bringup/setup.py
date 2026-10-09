from glob import glob

from setuptools import setup

package_name = "bear_ptp_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="NorbuNaf",
    maintainer_email="dhuparkrishiv@gmail.com",
    description="Launch files and parameters for the Bear_PTP bridge, direct IMU and timeline",
    license="MIT",
    tests_require=["pytest"],
)

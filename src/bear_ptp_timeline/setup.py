from setuptools import setup

package_name = "bear_ptp_timeline"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="NorbuNaf",
    maintainer_email="dhuparkrishiv@gmail.com",
    description="One acquisition-ordered timeline of Bear_PTP and direct IMU samples, "
                "with a signal-based check of how well their stamps line up",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "stitcher = bear_ptp_timeline.stitcher:main",
            "overlay = bear_ptp_timeline.overlay:main",
            "live_plot = bear_ptp_timeline.live_plot:main",
        ],
    },
)

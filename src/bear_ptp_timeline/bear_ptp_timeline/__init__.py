"""Acquisition-ordered timeline of Bear_PTP and direct IMU samples.

merge and alignment are pure python (numpy for alignment) and import no ROS,
so they can be used and tested offline; stitcher is the ROS node.
"""

"""ROS 2 bridges for Bear_PTP: the mesh master (mesh_bridge) and a directly
attached IMU (direct_imu), both publishing samples stamped with their
acquisition time on the system realtime clock.

    convert      frames to message fields and stream statistics (no ROS)
    runner       a link's read loop on a thread, reopened after failures (no ROS)
    common       QoS, diagnostics and the node base both bridges share
    mesh_bridge  the mesh master's port -> /bear_ptp/samples
    direct_imu   a direct IMU's port -> /direct_imu/samples and /direct_imu/imu
"""

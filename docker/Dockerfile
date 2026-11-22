# ROS 2 Humble for bear_ptp_ros on a Raspberry Pi 4 (or any arm64/amd64
# Linux host). The image holds only ROS and the Python packages the nodes
# import; both checkouts are bind-mounted by compose.yaml and the workspace
# is built inside the container (`docker compose run --rm bear_ptp build`),
# so a `git pull` on the Pi needs no image rebuild.
#
# ros:humble-ros-base is published for amd64 and arm64 only: the Pi needs a
# 64-bit OS (`uname -m` says aarch64).
FROM ros:humble-ros-base

# python3-serial: the boards' USB links (bear_ptp_host). numpy: the
# stitcher's lag estimates. pytest, launch-testing-ros, yaml: the tests.
# python-is-python3: `python` as in the pixi environment. matplotlib is left
# out: live_plot and overlay need a display and run on the PC. python3-pil
# (Pillow): JPEG decoding in the camera's calibration tools and its tests;
# the camera node passes MJPEG through and runs without it.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-serial \
        python3-numpy \
        python3-pil \
        python3-pytest \
        python3-yaml \
        python-is-python3 \
        ros-humble-sensor-msgs \
        ros-humble-diagnostic-msgs \
        ros-humble-launch-testing-ros \
    && rm -rf /var/lib/apt/lists/*

# bear_ptp_host is pure Python with pyserial as its only dependency; taking
# it from the mounted Bear_PTP checkout keeps it editable and needs no pip
# (Ubuntu 22.04's setuptools 59 cannot do an editable pyproject install
# offline). Child processes such as the simulator inherit it.
ENV PYTHONPATH=/ws/Bear_PTP/host
# The container runs as root: no root-owned __pycache__ in the checkouts.
ENV PYTHONDONTWRITEBYTECODE=1
ENV ROS_LOCALHOST_ONLY=0
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp

COPY env.sh /opt/bear_ptp/env.sh
COPY entrypoint.sh /opt/bear_ptp/entrypoint.sh
RUN chmod +x /opt/bear_ptp/entrypoint.sh \
    && echo 'source /opt/bear_ptp/env.sh' >> /root/.bashrc

WORKDIR /ws/bear_ptp_ros
ENTRYPOINT ["/opt/bear_ptp/entrypoint.sh"]
CMD ["bash"]

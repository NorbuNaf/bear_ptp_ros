# Sourced by the entrypoint and by every interactive shell in the container
# (`docker compose exec bear_ptp bash`): ROS, the workspace if built, and
# the Fast DDS unicast profile if DDS_THIS_IP and DDS_PEER_IP are set.

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
if [ -f /ws/bear_ptp_ros/install/setup.bash ]; then
    source /ws/bear_ptp_ros/install/setup.bash
fi

if [ -n "${DDS_THIS_IP:-}" ] && [ -n "${DDS_PEER_IP:-}" ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastdds_profile.xml
    bash /ws/bear_ptp_ros/scripts/fastdds_profile.sh "$DDS_THIS_IP" "$DDS_PEER_IP" \
        > "$FASTRTPS_DEFAULT_PROFILES_FILE"
fi

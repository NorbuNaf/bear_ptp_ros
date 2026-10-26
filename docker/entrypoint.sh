#!/usr/bin/env bash
# The container's entrypoint. Its first argument picks what to do:
#   build          colcon build of the workspace (into the build/install/log
#                  volumes), then exit
#   test           build, then scripts/test_all.sh
#   anything else  run it with ROS and the workspace sourced, building first
#                  if the workspace has never been built
# Bear_PTP/ next to bear_ptp_ros/ holds CMake projects (the firmware) that
# are not ROS packages, so colcon always runs from bear_ptp_ros/, never /ws.
cd /ws/bear_ptp_ros || exit 1

build() {
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
    colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
}

if [ ! -d /ws/Bear_PTP/host/bear_ptp_host ]; then
    echo "entrypoint: /ws/Bear_PTP/host not found: mount the Bear_PTP checkout" \
         "(BEAR_PTP_DIR in docker/.env)" >&2
    exit 1
fi

case "${1:-}" in
    build)
        build
        exit $?
        ;;
    test)
        build || exit $?
        source /opt/bear_ptp/env.sh
        exec bash scripts/test_all.sh
        ;;
esac

if [ ! -f install/setup.bash ]; then
    echo "entrypoint: workspace not built yet, building it first"
    build || exit $?
fi
source /opt/bear_ptp/env.sh
exec "$@"

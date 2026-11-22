#!/usr/bin/env bash
# Every test of the ROS side, run with this environment's python:
#   1. the Bear_PTP host package next door (links, clock fits, simulator);
#   2. each workspace package's own tests, from the package directory so its
#      setup.cfg applies, with the workspace sourced. bear_ptp_bringup's
#      include the end-to-end launch test against the simulator (~25 s).
#
# Runs in the pixi environment on the PC (`pixi run test`) and in the
# Raspberry Pi's container (`docker compose run --rm bear_ptp test`), whose
# python is 3.10 and has bear_ptp_host on PYTHONPATH. Some timing limits were
# set on a faster machine: the end-to-end test's (desktop CPU), and
# bear_ptp_camera's test_synth render-speed test (100 ms still, 250 ms
# moving for a 640x480 frame; ~50x an M4's time, a projected ~5x a Pi 4's).
# On a Pi 4 run them, but trust the PC's result.
#
# pytest is run directly rather than through `colcon test`: on macOS colcon
# captures each package's environment through /bin/sh, which System
# Integrity Protection starts with DYLD_LIBRARY_PATH stripped, so the
# generated message libraries cannot be loaded and every ROS test fails.
# On Linux `colcon test && colcon test-result --verbose` works as well.
#
# Every suite runs even when an earlier one fails; the summary at the end
# lists each and the exit code is non-zero if any failed.
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source install/setup.bash  # before set -u: the colcon scripts read unset variables
set -u

results=()
failed=0
run() {
    local name=$1; shift
    echo
    echo "=== $name"
    if "$@"; then
        results+=("PASS  $name")
    else
        results+=("FAIL  $name")
        failed=1
    fi
}

run "Bear_PTP host package" python -m pytest ../Bear_PTP/host/tests -q -p no:cacheprovider
for test_dir in src/*/test; do
    package=$(basename "$(dirname "$test_dir")")
    # -s for the end-to-end test only: it prints every lag estimate it saw.
    capture=""
    [ "$package" = bear_ptp_bringup ] && capture="-s"
    run "$package" bash -c "cd 'src/$package' && python -m pytest test -q $capture -p no:cacheprovider"
done

echo
echo "=== summary"
printf '%s\n' "${results[@]}"
exit $failed

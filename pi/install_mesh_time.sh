#!/bin/sh
# Put this host's clock on the Bear_PTP mesh's, for good: chrony takes the
# mesh child on this host's USB as its preferred reference clock, through
# bear-mesh-time.service. Run once, with sudo, on the host's own OS (not in
# the ROS container: containers share the host's clock and cannot set it):
#
#   sudo pi/install_mesh_time.sh /dev/serial/by-id/usb-Raspberry_Pi_Pico_<child>-if00 [BEAR_PTP_DIR]
#
# The port may be "auto" (the first Pico printing a child's status), but
# naming it never picks the wrong board. BEAR_PTP_DIR defaults to the
# Bear_PTP checkout next to this one. Needs chrony, python3 and
# python3-serial on the host. Afterwards:
#
#   journalctl -u bear-mesh-time -f     # "mesh - host" every 10 s
#   chronyc sources                     # MESH marked '*'
#
# To undo: sudo systemctl disable --now bear-mesh-time; sudo rm
# /etc/systemd/system/bear-mesh-time.service /etc/chrony/conf.d/bear-mesh.conf;
# sudo systemctl restart chrony.
set -eu
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    sed -n '2,13p' "$0" >&2
    exit 2
fi
port=$1
here=$(cd "$(dirname "$0")" && pwd)
bear=$(cd "${2:-$here/../../Bear_PTP}" && pwd)
user=${SUDO_USER:-$(id -un)}
if [ "$(id -u)" -ne 0 ]; then
    echo "run with sudo" >&2
    exit 1
fi
if [ ! -f "$bear/host/bear_ptp_host/timesource.py" ]; then
    echo "$bear/host/bear_ptp_host/timesource.py not found: give the Bear_PTP checkout" >&2
    exit 1
fi
if [ ! -d /etc/chrony/conf.d ]; then
    echo "/etc/chrony/conf.d missing: install chrony (or add 'confdir /etc/chrony/conf.d')" >&2
    exit 1
fi
python3 -c "import serial" || { echo "python3-serial missing" >&2; exit 1; }

install -m 0644 "$here/chrony-bear-mesh.conf" /etc/chrony/conf.d/bear-mesh.conf
sed -e "s|@USER@|$user|" -e "s|@HOST_DIR@|$bear/host|" -e "s|@PORT@|$port|" \
    "$here/bear-mesh-time.service.in" > /etc/systemd/system/bear-mesh-time.service
systemctl daemon-reload
systemctl restart chrony           # creates the SHM segment the service writes
systemctl enable bear-mesh-time.service
systemctl restart bear-mesh-time.service
echo "installed: bear-mesh-time.service (as $user, port $port, $bear/host)"

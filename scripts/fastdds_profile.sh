#!/usr/bin/env bash
# Prints a Fast DDS profile for one host of the two-host setup (the Linux PC
# and the Raspberry Pi on the private router):
#     scripts/fastdds_profile.sh <this host's IP> <other host's IP> > profile.xml
#     export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/profile.xml
#
# ROS 2 on this host then uses only the router network (not campus Wi-Fi,
# or Docker's 172.17.x bridge on the Pi) and announces itself straight to
# the other host (unicast) as well as by multicast: routers often drop
# multicast from a wired host to Wi-Fi clients, after which the other host
# forgets this one's subscribers within seconds and stops sending to them.
#
# THIS_IP must be an address of this host: with only this transport, a
# profile naming an address the host does not have leaves ROS silent. The
# Pi's container makes its own from DDS_THIS_IP and DDS_PEER_IP in
# docker/.env; on the PC, write it to config/ (git ignores the result):
#     mkdir -p config
#     scripts/fastdds_profile.sh <PC IP> <Pi IP> > config/fastdds_pc.xml
set -eu
if [ $# -ne 2 ]; then
    echo "usage: $0 <this host's IP> <other host's IP>" >&2
    exit 2
fi
this_ip=$1
peer_ip=$2

cat <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<!-- Made by scripts/fastdds_profile.sh $this_ip $peer_ip -->
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>lan_udp</transport_id>
      <type>UDPv4</type>
      <interfaceWhiteList>
        <address>$this_ip</address>  <!-- this host on the router -->
      </interfaceWhiteList>
      <!-- Unicast discovery tries this many participants per peer address:
           every ROS process is one (bridges, stitcher, plot, CLI tools). -->
      <maxInitialPeersRange>32</maxInitialPeersRange>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="lan_participant" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>lan_udp</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
      <builtin>
        <initialPeersList>
          <locator><udpv4><address>$peer_ip</address></udpv4></locator>  <!-- the other host -->
          <locator><udpv4><address>$this_ip</address></udpv4></locator>  <!-- this host's own processes -->
          <locator><udpv4><address>239.255.0.1</address></udpv4></locator>  <!-- multicast as well -->
        </initialPeersList>
      </builtin>
    </rtps>
  </participant>
</profiles>
EOF

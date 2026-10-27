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
#
# Reliable topics repair a lost packet only when the writer's next heartbeat
# makes the reader ask for it again, and the reader holds every later sample
# back until then to keep them in order. Fast DDS's default heartbeat is 3 s,
# so on Wi-Fi a single lost packet held the Pi's stream for up to 3 s and
# then released it all at once (measured 2026-10-26, Pi on Wi-Fi: bursts of
# 250-740 samples every 3 s, half the samples over 1 s late). A 50 ms
# heartbeat repairs the loss within about one heartbeat. The writer's
# setting is what counts, so both hosts need this profile.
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
  <!-- Repair lost packets within ~50 ms instead of the default 3 s
       heartbeat (see the comment at the top of fastdds_profile.sh). -->
  <data_writer profile_name="lan_writer" is_default_profile="true">
    <times>
      <heartbeatPeriod><sec>0</sec><nanosec>50000000</nanosec></heartbeatPeriod>
      <nackResponseDelay><sec>0</sec><nanosec>0</nanosec></nackResponseDelay>
    </times>
  </data_writer>
  <data_reader profile_name="lan_reader" is_default_profile="true">
    <times>
      <heartbeatResponseDelay><sec>0</sec><nanosec>0</nanosec></heartbeatResponseDelay>
    </times>
  </data_reader>
</profiles>
EOF

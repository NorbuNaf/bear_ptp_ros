# bear_ptp_ros — Bear_PTP and a direct IMU on ROS 2, on one clock

```
                         single time source (GPS / NTP pool / site grandmaster)
                                            │
                              chrony  or  linuxptp (ptp4l + phc2sys)
                                            │
                      ┌─────────── host CLOCK_REALTIME ───────────┐
                      │  (the PC and the Pi, disciplined to it)   │
                      │                     │                     │
           (a) SET_TIME seeds         (b) PING round trips   (c) ROS stamps
                      │                     │                     │
                      ▼                     ▼                     ▼
          Bear_PTP master (node 0)    direct IMU Pico       header.stamp of every
          over USB, mesh time         (Bear_direct_imu)     SensorSample / Imu =
                      │               prints local_us;      acquisition time on
                nRF24 mesh            host fits local →     this same clock
                      ▼               host clock
          children: t_us = acquisition
          time in Unix µs on the
          host's clock
```

This workspace puts every sample the Bear_PTP mesh and a directly attached
IMU produce onto ROS 2 Humble, stamped with the instant the sensor took it,
on the host's realtime clock. One clock: the host's `CLOCK_REALTIME`, which
chrony or PTP keeps on a single time source. The mesh master is seeded from
that clock, so the children already stamp in it; the direct IMU's own timer
is mapped onto it by the host. A stitcher merges both into one stream in
stamp order and measures, from the signals, how far apart the stamps of two
sensors on the same body really are.

It needs the Bear_PTP checkout next to it (`../Bear_PTP`): the firmware, and
`host/bear_ptp_host`, the Python package that speaks the boards' USB
protocol. The ROS nodes are thin wrappers around that package.

It runs on two machines on one private router: a Linux PC (pixi
environment) that owns the mesh master and runs the stitcher and live plot,
and a Raspberry Pi 4 that runs ROS 2 Humble in Docker and owns the direct
IMU. Either can also run everything on its own. See [Install](#install) and
[Two hosts](#two-hosts-the-mesh-on-the-pc-the-direct-imu-on-the-pi).

## Why the stamps are acquisition times

A sample's `header.stamp` is when the sensor measured it, never when its
bytes reached the host. USB and the radio add milliseconds of latency, and
not the same milliseconds for every sample: the mesh holds frames while a
child recalibrates, USB delivers in bursts, a busy host reads late. A stamp
taken at arrival would move with all of that; an acquisition stamp does not.

- **Mesh children** stamp each sample on their own clock, which the mesh
  keeps on the master's, which the bridge seeds from the host's realtime
  clock (`SET_TIME <unix_us> AT <t2>` after 8 PINGs: every 10 s until the
  master has learnt its rate, then every 60 s, and early after a host
  clock step until the master accepts it). A child's `t_us` is
  already acquisition time in Unix microseconds on the host's clock; the
  bridge copies it into the header and converts nothing.
- **The direct IMU** prints its local `time_us_64()` at acquisition. Once a
  second the host sends 8 PINGs; the fastest round trip gives one
  (local, host) pair, and a line fitted through those pairs maps local time
  onto the host's free-running clock (`CLOCK_MONOTONIC_RAW` on Linux, which
  chrony and phc2sys never slew; `time.monotonic` on macOS). At publish
  time the node adds the host's current realtime − free-running offset, so
  every step or slew of the realtime clock shows in the next stamp and
  never bends the fit.

The two halves follow the host's clock differently, and not always
equally fast: see [Clock behaviour and known limits](#clock-behaviour-and-known-limits).

`SensorSample.received` is the other time: the host's realtime clock when
the first byte of the sample's line arrived. It is there for diagnostics
(`received − stamp` is the whole sensor-to-host latency) and nothing orders
or aligns by it.

Each bridge's serial reader only stamps and parses a line and puts the
event on a queue; a publisher thread per node takes them off in order and
publishes at once (hand-off median 12 µs, p95 34 µs at 1 kHz on the
simulator). No batching, no reordering, and a slow publish never delays
the reader's next PING answer, which would lengthen a measured round trip.
`/diagnostics` shows the queue (`publish_queue`, `queue_delay_max_us`,
`queue_delay_peak_us`). The stitcher is the one place that waits, by
design (see `max_delay_s`).

## Packages

| Package | Kind | What it holds |
|---|---|---|
| `bear_ptp_msgs` | ament_cmake | `SensorSample`, `AlignmentEstimate` |
| `bear_ptp_bridge` | ament_python | nodes `mesh_bridge` and `direct_imu` |
| `bear_ptp_timeline` | ament_python | nodes `stitcher` and `live_plot`, script `overlay`, the merge and lag-estimate cores |
| `bear_ptp_bringup` | ament_python | launch files and `config/test_setup.yaml`; the end-to-end test |

## Nodes and topics

| Topic | Type | Publisher | Contents |
|---|---|---|---|
| `/bear_ptp/samples` | `bear_ptp_msgs/SensorSample` | `mesh_bridge` | every data frame of every child, SI units, `source` "bear_ptp", `frame_id` `bear_ptp/node<N>` |
| `/direct_imu/samples` | `bear_ptp_msgs/SensorSample` | `direct_imu` | every sample of the direct IMU, SI units, `source` "direct_imu", node 0, `clock` = `CLOCK_HOST_FIT` |
| `/direct_imu/imu` | `sensor_msgs/Imu` | `direct_imu` | the same samples, only the field the report gives; absent fields have covariance[0] = −1 (REP-145). Accelerometer (0x01, 0x80) → `linear_acceleration`, gyro (0x02, 0x81, rad/s) → `angular_velocity`, rotation vectors (0x05, 0x08) → `orientation`; the BNO085's gravity-free linear acceleration (0x04) and gravity (0x06) are not accelerometer readings and go out on `samples` only |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | both bridges, 1 Hz | master state, session, seeds, seed RTT, step; per child rate, lost, sequence gaps, latency floor, backwards stamps; direct clock fit points, span, ready, RTT floor, residual, drift, re-anchors; the publish queue |
| `/timeline` | `bear_ptp_msgs/SensorSample` | `stitcher` | every input sample, republished in stamp order |
| `/timeline/alignment` | `bear_ptp_msgs/AlignmentEstimate` | `stitcher` | measured lag of each compared stream against the reference: in `events` mode one estimate per bump (`other` = `<stream> (bump)`) and the median of the last `event_median_n` valid ones (`other` = the stream), once per new bump; in `window` mode one per `period_s` |

A stream is named `<source>:<node>:<report>`: `direct_imu:0:1` is the direct
BNO085's accelerometer (SH-2 report 0x01), `bear_ptp:3:1` node 3's BNO085,
`bear_ptp:2:128` node 2's MPU6050 accelerometer (report 0x80).
`AlignmentEstimate.lag_us > 0` means the other stream is stamped **late**
against the reference: the same shake carries a larger stamp in it.

`SensorSample.clock` says how a stamp was made: 1 mesh child synced, 2 mesh
child converged, 3 host fit of a direct device onto the host's realtime
clock, 4 the same carried on onto the mesh's clock through a mesh child
([the radio as the clock](#the-radio-as-the-clock-a-mesh-child-on-the-pi)),
0 unknown. `values` are SI
(g → m/s², deg/s → rad/s, µT → T); `raw`, `raw_scale` and `raw_unit` are the
words and scale exactly as the board sent them.

Every node refuses to start with `use_sim_time:=true`: the stamps are on the
system clock, and simulated time would place them nowhere.

## Parameters

`src/bear_ptp_bringup/config/test_setup.yaml` sets every parameter of the
three nodes, each with a comment on what it does; the launch files load it
and lay their own arguments (ports, CSV path) on top. Numbers may be given
with or without a decimal point (`window_s:=8` works); a value that is not
a number stops the node with one error line naming the parameter. The
defaults below are the nodes' own, used when a parameter is not set; the
yaml uses them too except where the last column says otherwise.

| Node | Parameter | Default | Effect |
|---|---|---|---|
| `mesh_bridge` | `port` | `""` | master's serial port; empty probes the Pico ports for node 0 (see below) |
| | `reseed_s` | 60.0 | seconds between seeds of the master |
| | `startup_reseed_s` | 10.0 | seconds between seeds while the master's fit holds fewer than 4 seeds and so has no rate (start, new session, a host move over 1 ms); 0 = `reseed_s` only |
| | `step_reseed_us` | 500 | re-seed early when the host's realtime clock jumps this far against the recent trend of realtime − free-running (a step, or a slew fast enough to look like one), then every 5 s until the master's status shows it took the new time; 0 = off |
| | `frame_ids` | — | `"node:report=frame"` or `"node=frame"` overrides of `frame_prefix/node<N>` |
| `direct_imu` | `port` | `""` | direct IMU's serial port; empty probes for a board printing direct-IMU lines |
| | `mesh_clock_port` | `""` | a Bear_PTP child on this host's USB to stamp on the mesh's clock through (`clock` 4); `auto` probes for a port printing a child's status; empty = this host's realtime clock (`clock` 3). See [the radio as the clock](#the-radio-as-the-clock-a-mesh-child-on-the-pi) |
| | `ping_period_s`, `burst` | 1.0, 8 | one clock-fit point per burst, from its fastest round trip (the mesh child's too) |
| | `clock_min_points`, `clock_min_span_s`, `clock_max_rms_us` | 0, 0.0, 0.0 | when the clock fit is ready and samples start to be published; 0 = bear_ptp_host's default: 5 bursts spanning 3.5 s with a residual RMS of at most 100 µs; `clock_max_rms_us` −1 = no bound |
| `stitcher` | `inputs` | both sample topics | SensorSample topics to merge (`imu_inputs` adds sensor_msgs/Imu topics; an Imu whose `linear_acceleration_covariance[0]` is −1 has no acceleration and is skipped and counted) |
| | `max_delay_s` | 1.5 | longest a sample waits for slower streams before it is released anyway; above the children's 1 s RECAL halt, so a seed does not reorder `/timeline` |
| | `source_timeout_s` | 2.0 | a stream silent this long stops holding the others back; also above the halt |
| | `max_future_s`, `max_past_s` | 5.0, 5.0 | a stamp more than `max_future_s` after its own arrival is dropped and counted (`future`); one more than `max_past_s` before it is released at once, flagged late, without holding the others back (`stale`); 0 turns a check off |
| | `reference`, `compare` | `direct_imu:0:1`, `[bear_ptp:3:1, bear_ptp:2:128]` | what the lags are measured against, and of what; accelerometer streams only |
| | `mode` | `events` | `events`: a lag per bump of the reference over `event_window_s` centred on it, and their running median; `window`: a lag over the last `window_s` every `period_s`, where the largest shake in the window decides it and every window holding it repeats it (on hardware, 2026-10-30: gentle bumps ±0.8 ms, one hard knock ±4 ms) |
| | `event_threshold`, `event_window_s`, `event_min_gap_s` | 0.5, 1.0, 0.3 | `events` mode: a bump is \|a\| this far (m/s²) from its 1 s running median; seconds of signal per bump (`test_setup.yaml`: 0.1, the impact itself, since boards on foam tape ring at different frequencies after it; needs 20 samples of each stream, 200 Hz and up); a bump suppresses smaller ones this close |
| | `event_median_n`, `event_median_min`, `event_max_age_s` | 10, 5, 300.0 | `events` mode: bumps in the published median, how many valid ones before it is valid, and how old one may be. The median is published every `period_s`; it turns invalid when too few recent bumps are valid, or when `event_median_min` bumps in a row match at the edge of the lag range (the lag has left it, e.g. a clock step) |
| | `window_s`, `period_s`, `max_lag_ms` | 10.0, 2.0, 50 | `window` mode's signal per estimate; time between looks (both modes); lags searched. `test_setup.yaml` sets `window_s` 8.0 and `max_lag_ms` 10 |
| | `min_correlation`, `min_peak_margin` | 0.8, 0.1 | an estimate is invalid below this peak correlation, or when another lag outside the peak scores within `min_peak_margin` of it (two candidate alignments; 0 = off) |
| | `edge_guard_s`, `max_edge_ratio` | 0.5, 2.0 | invalid when the reference's shake energy within `edge_guard_s` of either end of the window is more than `max_edge_ratio` times its average density: an event cut by the window edge gets matched against the wrong part of the other stream (a "valid" −127 ms at r 0.66 on the bench). A bump's 1 s window uses at most 0.125 s; 0 = off |
| | `csv_path` | `""` | write every released sample to this CSV (`overlay` plots it) |
| | `inputs_reliable`, `imu_inputs_reliable` | true, false | subscription reliability for `inputs` and `imu_inputs`. A reliable subscriber does not hear a best-effort publisher, and most IMU drivers publish best effort (SensorDataQoS); a best-effort subscriber hears both |
| `live_plot` | `inputs`, `inputs_reliable` | both sample topics, true | SensorSample topics drawn (m/s² streams), by stamp |
| | `alignment_topic` | `/timeline/alignment` | lag estimates drawn in the lower panel |
| | `window_s`, `lag_history_s`, `refresh_hz` | 10.0, 300.0, 5.0 | seconds of signal, seconds of lags, redraws per second |
| all | `qos_depth`, `reliable` | 1000, true | publisher history and reliability (the bridges' sample topics; the stitcher's `/timeline` and `/timeline/alignment`) |

`max_delay_s` costs latency only while a stream is silent: in steady flow a
sample waits for the slowest stream's newest stamp, a few ms. During a
RECAL halt the other streams wait up to about 1 s, and an unplugged board
holds them back for `source_timeout_s` once.

**Port auto-detection** (`port:=""`): each bridge probes the Pico USB ports
(RP2040 vendor ID 0x2E8A) and lets a port go at the first line that says what the board is
(a master's, a child's or a direct IMU's status), so a bridge that probes
the other bridge's board holds it for about a second at most. A port open
in another process counts as busy, not absent: when nothing was found but a
port was busy, the bridge tries again after a random 0.2–0.8 s, up to 10
rounds in a row, then at its normal retry pace. Both bridges can therefore
auto-detect at the same time, and `test_setup.launch.py` logs a note when
both ports are empty. Naming the ports (`/dev/serial/by-id/...`) is still
faster and never picks the wrong board.

## One clock across the PC and the Raspberry Pi

Each host stamps on its own realtime clock, so two hosts agree only as well
as their clocks do. Put both on one source. The PC, which can reach NTP or
a GPS, is the server; the Pi follows it over the LAN. Whatever the PC's own
clock follows (NTP pool, GPS, a site PTP grandmaster) is then the single
source for the whole system.

**On the Pi, the clock is the Pi's operating system's, not the
container's.** A container shares the kernel's `CLOCK_REALTIME` and cannot
set it, so chrony runs on the Pi's own OS (Raspberry Pi OS or Ubuntu),
never in the ROS container, and the container's stamps follow it. A Pi 4
has no battery-backed clock: it boots on a saved or wrong time, and its
stamps are useless until chrony has synchronised. If the Pi is more than
5 s off the PC, the stitcher on the PC drops every direct sample as
`future` (or releases them all as `stale`, if behind), and its 5 s stats
line says so.

### The radio as the clock: a mesh child on the Pi

The mesh already keeps every child within tens of µs of the master over the
nRF24 radio, and the master on the PC's clock. A child plugged into the
Pi's USB is therefore a clock source for the Pi, as a GPS receiver would
be: the radio carries the time, ROS carries the samples, and NTP between
the hosts no longer decides anything. This is the setup to use over Wi-Fi,
where chrony cannot see the link's asymmetry: on 2026-11-02 the Pi's chrony
reported itself within 25 µs of the PC while it was 1.37 ms behind the
mesh, and with the mesh as its reference the old NTP server read 1.3 to
4 ms off.

```
 PC ──USB── master (node 0) ┄┄ nRF24 ┄┄ node 2 + MPU6050   (data over the radio → /bear_ptp/samples)
                              ┄┄ nRF24 ┄┄ node 3, no sensor ──USB── Pi: bear-mesh-time → chrony → system clock
                                                                    └─ any driver (direct IMU, lidar, ...) → ROS
```

Any child image answers `PING <token>` on its USB with its wall time at the
instant it read the ping, `"w2"`, from the same mapping its sample frames
are stamped with (once it is `SYNCED`; Bear_PTP `src/host_time.c`).
`bear_ptp_host.timesource` owns that child's port, fits it
(`bear_ptp_host/meshtime.py` `MeshClock`: the child's timer against the
host's CLOCK_MONOTONIC_RAW from the fastest round trips, and the child's
own timer → wall time mapping, which the pong gives exactly) and once a
second hands chrony a (mesh time, system time) pair through its
shared-memory reference clock. chrony then steers the Pi's **system
clock** onto the mesh's, so every program on the Pi stamps on it: the
`direct_imu` node with no option at all (clock 3), a lidar or camera
driver, `rosbag`, every ROS node in the container (which shares the host's
clock). The sensor and its controller can be anything; the time sync is a
service of the host, not of the sensor.

On the Pi's own OS (not in the container), with chrony, python3 and
python3-serial installed, once:

```bash
sudo pi/install_mesh_time.sh /dev/serial/by-id/usb-Raspberry_Pi_Pico_<child>-if00
journalctl -u bear-mesh-time -f     # "mesh - host" every 10 s
chronyc sources                     # MESH marked '*'
```

It adds `/etc/chrony/conf.d/bear-mesh.conf` (`refclock SHM 0 ... refid MESH
... prefer`; the NTP server lines stay as the fallback while the child is
unsynced or unplugged) and `bear-mesh-time.service`, which reopens the port
after an unplug and attaches chrony's segment whenever chrony has made it.
Flash the child from any child image (one without sensors attached sends
nothing; `-DBEAR_SENSORS_NODE3=""` builds one without drivers), and leave
`MESH_CLOCK_PORT` in `docker/.env` empty: the service owns the child's
port. `python3 -m bear_ptp_host.timesource <port>` (or Bear_PTP's
`tools/mesh_time_source.py`) without `--shm` only measures how far the host
is from the mesh.

**Alternatively, per node:** `direct_imu`'s `mesh_clock_port` runs the same
`MeshClock` inside the node and stamps that one device's samples on the mesh
directly (clock 4), leaving the system clock alone. It follows a mesh step
from the next pong rather than through chrony's slew, but nothing else on
the host gets the mesh's time, and it cannot share the child's port with
the service: use one or the other.

What limits it, measured 2026-11-02 (Pi 4 on Wi-Fi, node 3 a time-only
child on its USB):

| Measurement | Result |
|---|---|
| Pi system clock against the mesh, chrony on `MESH` (service's 10 s medians) | −16 to +26 µs; single samples up to +39 µs after a mesh step |
| Service's fit of the child | residual 8–14 µs, ready 4–5 s after start |
| The same chain against node 2 on the PC, against the PC's own clock (which seeds the master) | +188 µs constant, stdev 15 µs |
| Taps, node 2's MPU6050 against the Pi's direct BNO085, on the in-node mesh clock | 30 bumps, median +678 µs |
| The same on the system clock steered by the service | 15 bumps, median +341 µs |

The constant in the third row is what a PING exchange cannot see: the
board reads `t2` only when its main loop gets to the PING, so the wait sits
on one leg, and the host takes half the round trip as the instant. It is
steady, so it reads as a fixed offset per board, not as noise. The taps
agree to well under a millisecond, but they cannot resolve the clock any
finer: the MPU6050 at 250 Hz under-samples a 2 ms impact and at ±2 g it
clipped on most taps, so single bumps scatter by ±0.4 ms whatever the
clock. A shared GPIO edge (or a PPS output from the child into the Pi's
`pps-gpio`, which would also remove the USB constant) is the test that
measures the chain itself.

In the simulator (one host, 2026-11-02), the master seeded 3 ms ahead of
the host's clock (`--seed-offset-us 3000`, a second host's clock 3 ms off),
a child on its own port (`--child 2`), noise 0.005, node 3 and the direct
IMU without error, 133 bumps after the first 40 s: node 3 against a direct
IMU on the host's clock read median **+3009 µs** (stdev 58); on the in-node
mesh clock, median **−20 µs** (stdev 54, range −210 to +401).

### chrony (any NIC, tens of µs on a quiet LAN)

The addresses below are the router's 192.168.1.0/24 with the PC at
192.168.1.27; use yours. On the PC (server), `/etc/chrony/chrony.conf`,
keeping its upstream lines:

```
allow 192.168.1.0/24       # the router's LAN
local stratum 10           # keep serving the LAN if upstream is lost
hwtimestamp *              # use NIC timestamps where the driver has them
```

On the Pi (client; `sudo apt install chrony` on its OS, which replaces
systemd-timesyncd), replace the `pool`/`server` lines with:

```
server 192.168.1.27 iburst minpoll 0 maxpoll 2 xleave
makestep 0.1 3             # step only while starting; slew afterwards
```

The Pi 4's Ethernet does not timestamp in hardware (`ethtool -T eth0` lists
software modes only), so the client has no `hwtimestamp` line.

`minpoll 0 maxpoll 2` polls every 1–4 s, which a LAN can afford and which
follows a drifting crystal closely; `xleave` (interleaved mode, both ends
chrony) takes the server's transmit timestamp after the packet left.
Make sure no other time daemon steers the client's clock: installing
chrony removes systemd-timesyncd on Debian and Ubuntu, and nothing else
(`ntpd`, `ntpdate`) may run. If the PC runs a
firewall, allow UDP 123 from the Pi (`sudo ufw allow from 192.168.1.0/24 to
any port 123 proto udp`). Restart chrony on
both (`sudo systemctl restart chrony`), then check on the client:

```
chronyc tracking           # "System time" = offset now; "RMS offset" = typical
chronyc sources -v         # the server should be marked '*'
```

### linuxptp (hardware timestamping, single µs)

Not for the Pi 4, whose Ethernet has no hardware timestamping; this is for
a client that has it, such as a Jetson Orin (a Pi 5 or a Compute Module 4
also has a PTP clock). Where both NICs timestamp in hardware, PTP does
better. Check with
`ethtool -T <iface>`: it needs `hardware-transmit`, `hardware-receive` and a
`PTP Hardware Clock` index. The Jetson Orin's eqos Ethernet MAC has them
(`ethtool -i <iface>` names the driver, so you can tell which interface it
is on your carrier board); most USB Ethernet adapters do not — use chrony
on those. Install with `sudo apt install linuxptp`. The commands below say
`eth0`; use the interface `ethtool -T` approved.

On the PC (grandmaster; its system clock drives its NIC's clock):

```
sudo ptp4l -i eth0 -m --priority1 100     # win the best-master election
sudo phc2sys -a -rr -m                    # CLOCK_REALTIME -> eth0's PHC
```

On the Jetson (slave; its NIC clock drives its system clock):

```
sudo ptp4l -i eth0 -m -s                  # slave only
sudo phc2sys -a -r -m                     # eth0's PHC -> CLOCK_REALTIME
```

Keep chrony running on the PC (it follows the upstream source) and stop it,
and systemd-timesyncd, on the Jetson (only phc2sys may steer that clock).
`-a` takes the UTC−TAI offset from ptp4l, so the realtime clocks agree in
UTC.

To run them as services, **do not enable the distribution's
`phc2sys@eth0` unit as shipped on the PC.** Debian's and Ubuntu's linuxptp
package runs `phc2sys -w -s %I` there, which makes the NIC's clock the
source and `CLOCK_REALTIME` the target: the reverse of `-a -rr`, so the
PC's system clock would follow a free-running NIC clock while chrony also
steers it. The packaged `ptp4l@.service` runs `ptp4l -f
/etc/linuxptp/ptp4l.conf -i %I`, without `--priority1 100` or `-s`, so with
the stock config both ends are at priority 128 and the Jetson can win the
election. Put the roles in the config and override phc2sys's command line
(check yours with `systemctl cat ptp4l@eth0 phc2sys@eth0` first):

```
# /etc/linuxptp/ptp4l.conf, [global] section
priority1   100      # on the PC
slaveOnly   1        # on the Jetson instead (linuxptp 4 calls it clientOnly)

# sudo systemctl edit phc2sys@eth0  -- the drop-in, on the PC:
[Service]
ExecStart=
ExecStart=/usr/sbin/phc2sys -a -rr
# ... and on the Jetson:
[Service]
ExecStart=
ExecStart=/usr/sbin/phc2sys -a -r
```

then `sudo systemctl enable --now ptp4l@eth0 phc2sys@eth0` on both.
Verify on the Jetson:

```
sudo pmc -u -b 0 'GET CURRENT_DATA_SET'   # offsetFromMaster, ns: NIC vs the PC
sudo pmc -u -b 0 'GET TIME_STATUS_NP'     # master_offset, gmIdentity
journalctl -u phc2sys@eth0 -f             # "CLOCK_REALTIME phc offset  ... s2"
```

Both offsets should sit within a few µs once `s2` (locked) shows.

None of the chrony or linuxptp instructions here has been run on this
project's machines yet; they follow the tools' documentation and the
packaged units of linuxptp 3.1 (Ubuntu 22.04, Debian 12). Check each step
as you go.

### ROS across two machines

Both hosts need the same `ROS_DOMAIN_ID` and DDS multicast on the LAN, and
the same middleware: the pixi environment and the Pi's container both set
`ROS_LOCALHOST_ONLY=0` and `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`; set them
on a native install too. The Pi's container uses the Pi's network directly
(`network_mode: host`); on Docker's default bridge network the PC would
never see its topics. If the PC runs ufw, allow the DDS ports of your
`ROS_DOMAIN_ID` from the Pi, UDP 7400 + 250·d to 7649 + 250·d for domain d
(domain 0: `sudo ufw allow from 192.168.1.0/24 proto udp to any port
7400:7649`), and UDP 49150 for the `ros2 multicast` check below.

## Install

### pixi (the Linux PC; macOS too; no system ROS)

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once; installs ~/.pixi/bin/pixi
cd bear_ptp_ros                                # next to ../Bear_PTP
pixi install                                   # ROS Humble (RoboStack), Python 3.11, bear_ptp_host editable
pixi run build
pixi run test
```

`pixi.toml` pins pytest below 9: RoboStack Humble's launch_testing still
registers its pytest hooks with an argument pytest 9 removed, and with it
installed no pytest run in the environment gets past start-up. Run things
in the environment with the workspace sourced:

```bash
pixi run bash -c 'source install/setup.bash && ros2 launch bear_ptp_bringup test_setup.launch.py ...'
```

### Raspberry Pi 4 (Docker)

The Pi runs ROS 2 Humble in a container built from `docker/`: the official
`ros:humble-ros-base` image plus pyserial, numpy and the test tools. Both
checkouts are mounted into it and the workspace is built inside it, so a
`git pull` on the Pi needs a rebuild of the workspace, not of the image.
It needs a 64-bit OS (`uname -m` says `aarch64`; the ROS images have no
32-bit Arm build) and Docker with the compose plugin.

```bash
# on the Pi, once; clone, do not copy: build/ install/ from the PC or a Mac
# do not work here
git clone https://github.com/NorbuNaf/Bear_PTP.git
git clone https://github.com/NorbuNaf/bear_ptp_ros.git
cd bear_ptp_ros/docker
cp .env.example .env                     # ROS_DOMAIN_ID, DIRECT_PORT, ...
docker compose build                     # the image
docker compose run --rm bear_ptp build   # colcon build of the workspace
docker compose up                        # direct_imu.launch.py on DIRECT_PORT
```

In another shell, `docker compose exec bear_ptp bash` opens a shell in the
running container with ROS and the workspace sourced (`ros2 topic echo
/diagnostics`, ...). `docker compose run --rm bear_ptp <command>` runs
anything else in a fresh one: `... bash` for a shell, `... test` for the
whole test suite, or another launch file, e.g. `... ros2 launch
bear_ptp_bringup test_setup.launch.py` to run everything on the Pi.
`docker compose up -d` runs in the background; add `restart:
unless-stopped` to `compose.yaml` to start it with the Pi.

What `compose.yaml` does, and why:

- **Serial ports.** It mounts the Pi's `/dev` and allows the CDC-ACM
  serial devices (major 166), rather than passing one `/dev/ttyACM0`: a
  Pico that resets or is replugged comes back under a new name, which a
  single passed-in device would never show. `/dev/serial/by-id/` (kept by
  the Pi's udev) is then visible inside, and auto-detection works as on any
  Linux host. If ModemManager runs on the Pi, it may probe a new
  `/dev/ttyACM*` and garble the first lines; disable it (`sudo systemctl
  disable --now ModemManager`).
- **Network.** `network_mode: host`, see [ROS across two
  machines](#ros-across-two-machines). With `DDS_THIS_IP` and `DDS_PEER_IP`
  set in `.env`, every process in the container uses the unicast profile
  from `scripts/fastdds_profile.sh` (see [Two
  hosts](#two-hosts-the-mesh-on-the-pc-the-direct-imu-on-the-pi)).
- **Python.** The image's python is 3.10 (the pixi environment's is 3.11).
  `bear_ptp_host` comes from the mounted `Bear_PTP/host` on `PYTHONPATH`,
  so it is editable and needs no pip. colcon's `build/`, `install/` and
  `log/` live in Docker volumes (`docker compose down -v` deletes them);
  the checkout gets only empty, root-owned mountpoints of those names, to
  remove (`sudo rm -r build install log`) before any build outside Docker
  in that checkout.
- **Stopping.** `docker compose stop` sends SIGINT, as Ctrl-C does, so the
  nodes close their ports.
- **Clock.** The container uses the Pi's clock: run chrony on the Pi's OS
  ([One clock](#one-clock-across-the-pc-and-the-raspberry-pi)) and start
  the container only once `chronyc tracking` has settled.

The Docker setup has not been run on a Pi yet. `docker compose run --rm
bear_ptp test` runs every suite there, but the end-to-end test's limits
(a 48 s deadline, ±80 µs) were set on faster machines and may fail on a
Pi 4 for that reason alone; the PC's result is the one to trust.

### Native ROS Humble (Ubuntu 22.04, or JetPack 6 on a Jetson)

From the directory that holds both checkouts (`Bear_PTP/` and
`bear_ptp_ros/` side by side):

```bash
sudo apt install ros-humble-ros-base ros-humble-sensor-msgs ros-humble-diagnostic-msgs \
    ros-humble-launch-testing-ros python3-colcon-common-extensions \
    python3-serial python3-numpy python3-matplotlib python3-pytest python3-pip
source /opt/ros/humble/setup.bash
python3 -m pip install --user -e Bear_PTP/host       # bear_ptp_host
cd bear_ptp_ros && colcon build --symlink-install && source install/setup.bash
sudo usermod -aG dialout $USER                       # serial ports; log in again
```

The native install has not been tried yet; only the pixi environment on
macOS has. On Linux, colcon's own `colcon test && colcon test-result
--verbose` should also work (untested). On macOS it does not: colcon gathers each package's environment
through `/bin/sh`, which System Integrity Protection starts without
`DYLD_LIBRARY_PATH`, so the message libraries do not load. `pixi run test`
(`scripts/test_all.sh`) runs pytest per package instead, on both.

Serial ports: `/dev/ttyACM*` on Linux (the PC, and the Pi inside its
container), `/dev/cu.usbmodem*` on macOS. The names move between boots;
`/dev/serial/by-id/usb-Raspberry_Pi_Pico_<serial>-if00` does not, and is
the one to put in a launch command.

## Running against the simulator

No boards needed. `bear_ptp_host.sim` puts a fake master (children node 2
with an MPU6050, node 3 with a BNO085) and a fake direct BNO085 on
pseudo-terminals that speak the firmware's protocol byte for byte. Every
simulated sensor feels one body's motion at the true instant on this host's
realtime clock. The master's crystal runs 25 ppm fast and the direct IMU's
40 ppm slow; a child's stamp is the simulated master's world clock (the
seeds the bridge sent, through a fit like the firmware's) at the instant of
acquisition, plus an error you choose. Every accepted re-seed halts the
children for the 1 s RECAL window, after which their backlog arrives.

```bash
pixi run sim-test-setup node_errors:="3=300 2=-200" csv_path:=/tmp/timeline.csv
# in another shell:
pixi run bash -c 'source install/setup.bash && ros2 topic echo /timeline/alignment'
```

Once the master has its rate (about 30 s: seeds at 0, 10, 20 and 30 s),
the stitcher should report node 3 about +300 µs and node 2 about −200 µs
against the direct IMU (lag = node error − direct error; `direct_error:=`
moves the reference). The first estimates read high: until then the
master runs on its crystal between seeds. The launch waits for the
simulator to print its links (`<link_dir>/master`, `<link_dir>/direct`,
default `/tmp/bear_ptp_sim`) and then starts the three nodes on them;
stopping the simulator stops the launch. `pixi run sim --node-error 3=300`
runs the simulator alone for the other launch files or the Bear_PTP tools.
Afterwards:

```bash
pixi run bash -c 'source install/setup.bash && ros2 run bear_ptp_timeline overlay /tmp/timeline.csv --align'
```

The simulator's USB legs are fixed, 200 µs each way by default. Options the
launch file has no argument for (`--usb-out-us`, `--usb-in-us`,
`--direct-usb-out-us`, `--direct-usb-in-us`, `--recal-window-s`,
`--drift-ppm`, ...; `python -m bear_ptp_host.sim --help`) reach it through
the environment: `BEAR_PTP_SIM_ARGS="--usb-out-us 700" pixi run
sim-test-setup ...`; the command line wins over the variable. Unequal legs
bias a seed or a clock fit by (in − out)/2, and no PING exchange can see
it: that is what the simulator can show and the bridge cannot correct. It
does not model USB's 1 ms frame timing or jitter on the legs, and its
master learns its rate from two seeds where the firmware needs four.

### Measured on the simulator (2026-10-08, macOS, M-series)

`src/bear_ptp_bringup/test/test_sim_end_to_end.py` runs this with node 3
at +300 µs, node 2 at −200 µs, the direct IMU at 0, window 8 s, period
2 s, sensor noise 0.005 m/s², and on purpose with unequal USB legs: the
master's 700 µs out and 100 µs back (every seed −300 µs, so every mesh stamp
300 µs early) and the direct IMU's 100 µs out and 300 µs back (its stamps
+100 µs late). It re-seeds every 5 s, so the master has its rate early and
the run sees at least two RECAL halts per child. Expected: node 3
(300 − 300) − 100 = **−100 µs**, node 2 (−200 − 300) − 100 = **−600 µs**.
It checks that both sample topics flow; that a child's `received − stamp`
is never negative and its 10th percentile sits near the simulated 3 ms
delivery; that `/timeline` never steps backwards once every stream is
flowing, with the stitcher's shipped `max_delay_s` and `source_timeout_s`,
across the halts; that direct stamps are never after their own arrival
(median within 5 ms; measured median 2.0 ms); and
that the latest estimate whose window starts 10 s after the direct clock
came up is within ±80 µs. A seed with the rtt/2 sign flipped fails it
(node 3 at −926 µs). Each run takes about 25 s.

| Run | node 3 (expected −100 µs) | node 2 (expected −600 µs) |
|---|---|---|
| 1 (`pixi run test`, clean rebuild) | −75.7 | −576.0 |
| 2 | −103.0 | −586.5 |
| 3 | −82.8 | −600.9 |
| 4 | −66.3 | −579.6 |
| 5 (`pixi run test`, clean rebuild, startup seeds added) | −92.4 | −596.9 |
| 6 | −85.1 | −615.6 |
| 7 | −96.7 | −577.8 |
| 8 | −77.4 | −586.8 |

Mean node 3 −85 µs, node 2 −590 µs; the worst run is 34 µs off, against
the ±80 µs tolerance. Every run saw three or four 1 s halts per child and
no backward step on `/timeline` once all streams flowed. Both lags sit
10–30 µs high on most runs. Node 3 and the direct IMU both
sample every 7874 µs, so their relative sample phase stays fixed for a
window and the linear resampling error does not average out
(`test_alignment.py` measures it at up to ±23 µs over 16 phases with a
smooth signal, ±42 µs with the simulator's motion); the host reader's
wake-up time also adds to the measured in-leg. At the simulator's default
noise (0.02 m/s²) an 8 s window pins a lag to about 30 µs rms, which is
why the test turns the noise down. A 75 s live run at the default noise
and default legs, after the first 30 s, read node 3 at +223 to +318 µs and
node 2 at −136 to −268 µs (expected +300 and −200).

The first version of the simulator's motion made this useless: its taps
were 3–10 ms pulses with a kink at the start, sampled by sensors at
100–127 Hz with no anti-alias filter, and the estimates wandered ±1 ms
with exact stamps. The taps now rise over 30–60 ms, as a real shake seen
through a sensor's filter does.

## Hardware test procedure

The point is to see the mesh's stamps and the host-fitted stamps agree on
real boards.

1. Flash the mesh as usual (Bear_PTP `README.md`, Build and Run): the
   master, node 2 with the MPU6050, node 3 with the BNO085. Flash
   `Bear_direct_imu` (Bear_PTP `README.md`, "Direct IMU on USB") onto a
   spare Pico with a second BNO085 on SPI1, and plug the master and the
   direct IMU into the same host.
2. Bolt the direct IMU's BNO085 rigidly to node 3's BNO085: same plate,
   no foam, short and stiff. Anything that flexes adds a mechanical delay
   the stitcher will report as lag.
3. Find the two ports (`ls /dev/serial/by-id/`) and start everything,
   naming both:
   ```bash
   ros2 launch bear_ptp_bringup test_setup.launch.py \
       master_port:=/dev/serial/by-id/...master... \
       direct_port:=/dev/serial/by-id/...direct... csv_path:=/tmp/bench.csv
   ```
   Wait until node 3 shows on `/bear_ptp/samples` (its child must be
   `SYNCED`) and the direct node logs `clock fit ready`, then give it a
   minute: the master needs about 30 s of startup seeds to learn its
   rate (see [Clock behaviour and known limits](#clock-behaviour-and-known-limits)).
   Start only once the host's clock has settled, and keep it still.
4. Shake the plate by hand for a minute: sharp taps and twists, not a slow
   rock. Watch `ros2 topic echo /timeline/alignment` for
   `other: bear_ptp:3:1`, the median of the last ten bumps (each bump on
   its own comes as `bear_ptp:3:1 (bump)`); `lag_us` is how late node 3's
   stamps are against the direct IMU's, which the host maps onto its own
   clock, with correlation near 1.
5. Compare BNO085 to BNO085 where you can. The MPU6050 (node 2) is
   stamped at its data-ready edge less `BEAR_MPU6050_LAG_US`, its filter's
   delay as calibrated against the direct BNO085 (Bear_PTP's defaults:
   500 Hz, DLPF 1, 2200 µs; on 2026-11-09 node 2 then read 0 ± 0.25 ms
   against it, per axis and band-limited, on the axis the taps excited).
   The stitcher's |a| lag for `bear_ptp:2:128` mixes all three axes and
   the mount's ringing into one number, so it scatters more than that.
   Built with another DLPF or rate, the calibration no longer holds, and
   `bear_ptp:2:128` reads off by the difference for a reason that has
   nothing to do with the clocks. Its range is ±2 g: taps that clip it
   give no usable lag.
6. Plot it: `ros2 run bear_ptp_timeline overlay /tmp/bench.csv --align`.

## Two hosts: the mesh on the PC, the direct IMU on the Pi

The Linux PC owns the mesh master and runs everything that looks at the
data (and has the display the live plot needs); the Raspberry Pi 4 owns
only the direct IMU, in its ROS container:

| Host | Launch | Publishes |
|---|---|---|
| mesh host: the PC (pixi) | `mesh_station.launch.py`: `mesh_bridge`, `stitcher` (CSV), `live_plot` | `/bear_ptp/samples` (stamped on the PC's clock); `/timeline` and the CSV, which keep each sample's own stamp, so their direct-IMU rows are on the Pi's clock; `/timeline/alignment` |
| direct host: the Pi (Docker) | `direct_imu.launch.py`, the container's default command | `/direct_imu/samples`, `/direct_imu/imu` (stamped on the Pi's clock) |

1. Put both on one network that you control (a private router; both wired
   to it if they can be), with the same `ROS_DOMAIN_ID` in every shell on
   the PC and in the Pi's `docker/.env`. Set up chrony on both
   ([One clock](#one-clock-across-the-pc-and-the-raspberry-pi)) and wait
   for it to settle on the Pi. Check discovery before any board is
   involved: `ros2 multicast receive` on one and `ros2 multicast send` on
   the other (on the Pi, inside `docker compose run --rm bear_ptp bash`),
   then `ros2 topic pub /chatter std_msgs/msg/String "{data: hi}"` on one
   and `ros2 topic echo /chatter` on the other. If the other host's topics
   show up but its data stops after a few seconds (a fresh subscriber
   gets one burst, then nothing), the router is dropping multicast to a
   Wi-Fi host, which then forgets the other's subscribers. Give ROS the
   unicast profile from `scripts/fastdds_profile.sh`: on the PC,
   ```bash
   mkdir -p config
   scripts/fastdds_profile.sh <PC IP> <Pi IP> > config/fastdds_pc.xml
   export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/config/fastdds_pc.xml   # in every shell
   ```
   and on the Pi `DDS_THIS_IP=<Pi IP>` and `DDS_PEER_IP=<PC IP>` in
   `docker/.env`. Measured 2026-10-12 with a Mac in the Pi's place, PC
   wired and Mac on Wi-Fi: without the profile the Mac's stream stopped
   within 1–20 s of every start; with it on the PC alone, 200 samples/s
   steady. Two wired hosts should not need it. Give both hosts fixed
   addresses (DHCP reservations on the router), since the profile and
   chrony name them.
2. Flash `Bear_direct_imu` onto the Pico with the second BNO085 (Bear_PTP
   `README.md`, "Direct IMU on USB"; flash the `.uf2` from the PC), plug it
   into the Pi, bolt that BNO085 to node 3's, and start, from
   `bear_ptp_ros/docker` on the Pi:
   ```bash
   docker compose up        # port from DIRECT_PORT in .env; empty = find it
   ```
   `ls /dev/serial/by-id/` on the Pi gives the name to put in
   `DIRECT_PORT` (`/dev/serial/by-id/usb-Raspberry_Pi_Pico_<serial>-if00`).
3. On the mesh host:
   ```bash
   ros2 launch bear_ptp_bringup mesh_station.launch.py \
       master_port:=/dev/serial/by-id/usb-Raspberry_Pi_Pico_<serial>-if00 \
       csv_path:=/tmp/two_host.csv
   ```
   The window draws |a| of every accelerometer stream over the last 10 s,
   placed by acquisition stamp on a wall-clock x axis (the time of day in
   the PC's local zone, so a tap stamped 23:41:05.123 sits at
   23:41:05.123), and below it, on the same clock, the stitcher's lag of
   each mesh stream against the direct IMU. Space or the Pause button
   freezes both panels (data keeps arriving underneath; resuming jumps back
   to live); the scroll wheel zooms the time axis about the pointer, and
   the ticks gain decimals of a second as the span narrows (23:41:05.1234
   on a 2 ms span), so an offset of a millisecond between two streams'
   copies of one tap can be read off directly. The toolbar's readout gives
   the pointer's time to the µs. Zooming with
   the wheel or the toolbar pauses on its own. `plot:=false` leaves the
   window out. The port
   argument is `master_port`; the `port` that `--show-args` also lists
   belongs to the included `mesh.launch.py` and is overwritten by it.
4. Afterwards, with the same lag search as the stitcher (overlay's own
   default is ±50 ms):
   `ros2 run bear_ptp_timeline overlay /tmp/two_host.csv --align --max-lag-ms 10`
   (or the `max_lag_ms` given to the launch).

**Nothing in ROS synchronises the two clocks**, unless the Pi takes the
mesh's time through a child of its own
([the radio as the clock](#the-radio-as-the-clock-a-mesh-child-on-the-pi):
`bear-mesh-time.service`, or `MESH_CLOCK_PORT`); then the lag below is the
chain's error alone, with no host offset in it. Otherwise ROS carries each stamp as
its publisher wrote it, so the direct IMU's stamps are on the direct host's
clock and the mesh's on the mesh host's. With the two BNO085s bolted
together, the stitcher's lag is therefore the offset between the two hosts'
clocks plus the chain's own error (tens of µs on one host). The legend's
`age` (arrival on the mesh host minus stamp) shows the same offset coarsely
as it happens: a few ms for a stream from this host; for the other host's
stream, its latency plus the network minus how far the other host's clock
is ahead of this one, so it reads smaller than this host's own streams by
that lead, and negative once the lead exceeds the transit time.
`mesh_station.launch.py` searches lags of ±10 ms (launch argument
`max_lag_ms`, which overrides the yaml's value): with chrony the hosts
agree to well under a millisecond, and a wider search only admits far
peaks that a cut or repeated event can produce. Two hosts on independent
NTP clients can be tens of ms apart: pass `max_lag_ms:=200` until chrony is
set up, since a lag outside the search is reported invalid, not found, and
the live plot's legend says so. To bring the clocks together, set up chrony as in
[One clock across the PC and the Raspberry Pi](#one-clock-across-the-pc-and-the-raspberry-pi),
on the Pi's own OS. Over Wi-Fi, chrony between the hosts is expected to
hold a few hundred µs idle and about a millisecond under load, not the
tens of µs of a cable; wire the Pi. Where the tightest agreement matters,
put the direct IMU on the mesh host.

Run on the simulator on one Linux host as two separate launches
(`mesh_station.launch.py` on the simulated master, `direct_imu.launch.py`
on the simulated direct IMU, node errors 3=300 and 2=−200, 2026-10-12):
node 3 settled at +295 to +339 µs and node 2 at −181 to −231 µs, as with
`sim_test_setup.launch.py`. Against the real master and node 3 (no direct
IMU yet) the live plot ran with the bridge and stitcher and all three
stopped cleanly on Ctrl-C. Run across two hosts only with a Mac in the
Pi's place; not yet with the Pi.

## Clock behaviour and known limits

On real boards, so far only the mesh side has run: on 2026-10-12 the mesh
bridge, the stitcher and the live plot ran on Linux against a real master
and node 3 (node 3 synced within ±40 µs of the master, 127 samples/s, no
backward stamps). The direct IMU firmware and node, the step re-seeding,
the two-host setup and the chrony/PTP setup above have run only against
the simulator (on macOS, and the simulator and tests on Linux too). The
Raspberry Pi's Docker setup has not run yet. On the Pi, check the direct
node's clock fit in `/diagnostics` on the first run: it publishes nothing
until the fit's residual is under 100 µs (`clock_max_rms_us`), and a Pi 4's
USB round trips have not been measured. The
[hardware test procedure](#hardware-test-procedure) is what will say how
far the two kinds of stamps really agree.

**The mesh follows the host's clock by seeds, and averages small moves.**
The mesh bridge seeds the master with `SET_TIME` every 10 s until its fit
holds four seeds and knows its rate (about 30 s after start), then every
60 s, and early after a host clock step of 500 µs or more, every 5 s until
the master's status shows it took the new time. What the master does with
a seed depends on how far it is from its model (`src/host_time.h`):

| Seed vs the master's model | Master | Mesh stamps |
|---|---|---|
| more than 1 s | held out; three in a row start a new session | follow after the third seed, about 10 s |
| 1 ms to 1 s | its fit restarts from this seed | follow in full at the next recalibration point |
| under 1 ms (`HT_JITTER_US`), once the fit has its rate | joins a least-squares fit over the last 32 seeds | move only part of the way |

The direct IMU takes any move of the host's clock at its next sample. So
after a move of the host clock under 1 ms, from a step or a slew, the mesh
lags the direct IMU for many minutes: worked through the firmware's fit, an
800 µs move leaves the mesh 705 µs behind after the next seed, 368 µs after
five, overshooting by 245 µs after twenty, and settled only after about 40
seeds (40 minutes at one a minute). The early re-seed cannot help, since
the master averages that seed too. The stitcher then reports that
difference as lag, and nothing in the stamps says so. The fix is a
firmware change that has not been made: a flag on `SET_TIME` (say
`MOVED`) that makes the master restart its fit as it does for a 1 ms move,
or the host mapping the mesh's time onto its own instead of trusting it.

Until then, keep the host's clock still while the bridges run:

- Start the bridges only once chrony or PTP has settled. With chrony,
  `chronyc waitsync 0 0.00001` waits, with no limit on tries, until the
  correction chrony still has to make is under 10 µs, and `chronyc
  tracking` shows "System time" within a few µs. Recent chrony counts
  half the root delay and the root dispersion in that bound, so on a
  client whose server is far from its own source, raise the bound to
  what `tracking` settles at. With PTP, wait until `phc2sys` shows `s2` and
  `pmc -u -b 0 'GET TIME_STATUS_NP'` shows `master_offset` within a few
  µs (nanoseconds in its output).
- Do not step the clock while running: keep `makestep` limited to start
  (`makestep 0.1 3`), and run no `date -s`, `ntpdate` or second time daemon.
- A host clock that a settled chrony or phc2sys trims by a few µs at a
  time is fine: that is a rate, and the master's fit learns rates.

**Each seed halts the children for about 1 s.** Every seed the master
takes is a recalibration point: the children stop publishing for the
RECAL window (`BEAR_PTP_RECAL_WINDOW_US`, 1 s) and then send their
backlog. Stamps are unaffected; arrival is late by up to a second. With
the startup seeds that is three halts in the first 30 s (the very first
seed does not halt anything) and then one a minute, plus any after a host
step. `/bear_ptp/samples` gets the backlog
in a burst; the stitcher's `max_delay_s` (1.5 s) and `source_timeout_s`
(2.0 s) outlast the halt, so `/timeline` stays in stamp order, and every
stream on it waits up to about 1 s while a halt lasts.

**Both boards stamp a pong's `t3` before formatting it.** `src/host_time.c`,
which answers PINGs on the master and on the direct IMU alike, reads `t3`
before it prints the pong. The printing time therefore counts as USB
delay on the way back, and both the master's seeds and the direct IMU's
clock fit place the board's time late by about half of it (estimated at
10–25 µs, not measured). It is the same code on both boards, so it
mostly cancels in the mesh-versus-direct lag. Stamps against the host's
real clock are late by that much. Reading `t3` after formatting is a
firmware change that has not been made.

**Half a round trip is an assumption.** The host places a board's `t2`
half a round trip after its PING left. USB's two legs need not be equal,
and any difference, (in − out)/2, goes into every seed and every direct
stamp. No PING exchange can measure it; the simulator can show it, and
only the hardware procedure can measure it.

**The first minute.** The direct IMU publishes once its clock fit has 5
bursts spanning 3.5 s with a residual of at most 100 µs (about 5 s after
the port opens; samples before then are dropped and counted). The mesh
needs about 30 s of startup seeds for its rate, and until then drifts from
the host by its crystal's error between seeds (up to 250 µs over 10 s
at 25 ppm). Judge lags only after the first minute.

## Other known limitations

- **Child state is not in the frames.** A data frame says synced or
  converged, but not that its child is in HOLDOVER or which session it
  belongs to. Only the master's and children's status lines carry that, and
  the bridge reads only the master's port.
- **RECAL can move stamps backwards.** When the master takes a new seed,
  every child moves with it at the recalibration point; a correction that
  goes backwards gives later samples smaller stamps than earlier ones. The
  bridge counts backwards stamps per node (diagnostics), and the stitcher
  releases such samples at once and counts them as `late` (its 5 s log line
  and the CSV's `late` column) rather than holding the timeline.
- **One report per BNO085 image.** The BNO085 driver enables one SH-2
  report (`BEAR_IMU_REPORT`, default 0x01 accelerometer), on the mesh and on
  the direct IMU alike; gyro or orientation instead means a rebuild, and
  both at once is not possible today.
- **A BNO085 stamp is a poll stamp.** Core 1 notices the chip's `INT` by
  polling, then applies the SH-2 delay fields; the stamp is as good as that
  poll interval and the chip's own delay report.
- **Units for the first seconds.** A board's lines are lost while no host
  has its port open, and the direct IMU repeats its capability line only
  every 5 s. Until the first one arrives the bridge uses the default scale
  for each report, which is right for the default build (0x01, 1/256
  m/s²) but not for every `BEAR_IMU_REPORT`.
- **One process per serial port.** Every link opens its port exclusively,
  so `mesh_monitor.py`, `serial_plotter.py` or `accel_overlay.py` cannot run
  while the bridge owns the master; stop the bridge first. Auto-detection
  (`port:=""`) lets go of a port at its first identifying line and retries
  busy ports, so the two bridges can both auto-detect; naming the ports is
  still faster.
- **Lag estimates need motion.** In `events` mode a still bench gives no
  bumps, and the median under the stream's own id turns `valid: false`
  once fewer than `event_median_min` valid bumps are under
  `event_max_age_s` old; in `window` mode a still bench gives correlation
  near 0 and `valid: false`. Slow rocking gives broad peaks and noisy lags.
  Short, sharp taps work best.

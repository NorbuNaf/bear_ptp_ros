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
| `bear_ptp_msgs` | ament_cmake | `SensorSample`, `AlignmentEstimate`, `FrameTiming` |
| `bear_ptp_bridge` | ament_python | nodes `mesh_bridge` and `direct_imu` |
| `bear_ptp_timeline` | ament_python | nodes `stitcher` and `live_plot`, script `overlay`, the merge and lag-estimate cores |
| `bear_ptp_camera` | ament_python | node `uvc_camera` (a UVC camera, every frame stamped with its exposure instant) and the tools that measure its delay: `led_sync`, `camera_led_calib`, `camera_tap_calib`; V4L2 and the GPIO character device through ctypes, the frame-period fit, the LED and tap analyses. See [Camera](#camera-uvc-on-the-same-clock) |
| `bear_ptp_bringup` | ament_python | launch files, `config/test_setup.yaml` and `config/camera.yaml`; the end-to-end test |

## Nodes and topics

| Topic | Type | Publisher | Contents |
|---|---|---|---|
| `/bear_ptp/samples` | `bear_ptp_msgs/SensorSample` | `mesh_bridge` | every data frame of every child, SI units, `source` "bear_ptp", `frame_id` `bear_ptp/node<N>` |
| `/direct_imu/samples` | `bear_ptp_msgs/SensorSample` | `direct_imu` | every sample of the direct IMU, SI units, `source` "direct_imu", node 0, `clock` = `CLOCK_HOST_FIT` |
| `/direct_imu/imu` | `sensor_msgs/Imu` | `direct_imu` | the same samples, only the field the report gives; absent fields have covariance[0] = −1 (REP-145). Accelerometer (0x01, 0x80) → `linear_acceleration`, gyro (0x02, 0x81, rad/s) → `angular_velocity`, rotation vectors (0x05, 0x08) → `orientation`; the BNO085's gravity-free linear acceleration (0x04) and gravity (0x06) are not accelerometer readings and go out on `samples` only |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | both bridges and the camera nodes, 1 Hz | master state, session, seeds, seed RTT, step; per child rate, lost, sequence gaps, latency floor, backwards stamps; direct clock fit points, span, ready, RTT floor, residual, drift, re-anchors; the publish queue. The camera's device and its timing (`uvc_camera: device`, `uvc_camera: timing`), the LED's edges (`led_sync: led`), the touch sensor's GPIO edges (`gpio_edges: <line>`), the calibrations (`camera_led_calib: calibration`, `camera_tap_calib: taps`) |
| `/timeline` | `bear_ptp_msgs/SensorSample` | `stitcher` | every input sample, republished in stamp order |
| `/timeline/alignment` | `bear_ptp_msgs/AlignmentEstimate` | `stitcher` | measured lag of each compared stream against the reference: in `events` mode one estimate per bump (`other` = `<stream> (bump)`) and the median of the last `event_median_n` valid ones (`other` = the stream), once per new bump; in `window` mode one per `period_s` |
| `/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | `uvc_camera` | every frame, the camera's MJPEG as it came (`format` "jpeg"; the standard Huffman tables added where the camera leaves them out), `header.stamp` = mid-exposure of the middle row ([Camera](#camera-uvc-on-the-same-clock)); reliable, depth 2 |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | `uvc_camera` | per frame, with the image's exact header: `camera_info_path`'s calibration, else uncalibrated zeros of the frame's size |
| `/camera/frame_timing` | `bear_ptp_msgs/FrameTiming` | `uvc_camera` | per frame, with the image's header: how the stamp was made (driver stamp, fitted stamp, fit residual, period, `delay_us`, exposure, readout), whether the fit is ready and settled (`fit_ready`, `fit_settled`), sequence, `index` and whether it is still open (`provisional`), skipped frames, `received`; reliable, depth 100 |
| `/camera/image_raw` | `sensor_msgs/Image` | `uvc_camera` | only with `publish_raw`: rgb8 decoded from MJPEG, or YUYV as it came |
| `/led_sync/edges` | `bear_ptp_msgs/SensorSample` | `led_sync` | one per LED edge, stamped with the midpoint of the clock reads around the GPIO write; stream `led_sync:0:0`, `values` [1] on and [0] off, `status` 1 = imprecise, `clock` = `CLOCK_HOST` |
| `/touch/edges` | `bear_ptp_msgs/SensorSample` | `gpio_edges` | one ON and one OFF per touch of the touch sensor on the camera Pi's GPIO27 (deglitched, `hold_us`), `header.stamp` = the kernel's `CLOCK_REALTIME` stamp from the GPIO interrupt; stream `touch:0:27`, `values` [level after the edge (1 touched), edge counter], `clock` = `CLOCK_HOST` ([the touch check](#the-touch-check-a-touch-sensors-edges-against-the-frames)) |
| `/camera/alignment` | `bear_ptp_msgs/AlignmentEstimate` | `camera_led_calib`, `camera_tap_calib` | how late the camera's stamps are: against the LED (`other` `camera:<frame_id>`, reference `led_sync:0:0`, every 5 s), against a touch sensor's edges on the camera Pi's GPIO27 (reference `touch:0:27`, the camera's own clock) or on the IMUs' clock (reference `bear_ptp:<N>:131` or `direct_imu:0:131`, the lag end to end: [the touch check](#the-touch-check-a-touch-sensors-edges-against-the-frames)), or against an IMU from taps (`camera:<frame_id> (tap)` per tap, the median of the last 10 as `camera:<frame_id>`) |

A stream is named `<source>:<node>:<report>`: `direct_imu:0:1` is the direct
BNO085's accelerometer (SH-2 report 0x01), `bear_ptp:3:1` node 3's BNO085,
`bear_ptp:2:128` node 2's MPU6050 accelerometer (report 0x80),
`bear_ptp:2:131` node 2's touch edges on GP27 (report 0x83, opt-in in the
firmware; `values` [level, edge counter], `unit` "", announced self-paced),
`touch:0:27` the same kind of edges from `gpio_edges` on the camera Pi's
GPIO27 (on the camera's clock:
[the touch check](#the-touch-check-a-touch-sensors-edges-against-the-frames)).
`AlignmentEstimate.lag_us > 0` means the other stream is stamped **late**
against the reference: the same shake carries a larger stamp in it.

`SensorSample.clock` says how a stamp was made: 1 mesh child synced, 2 mesh
child converged, 3 host fit of a direct device onto the host's realtime
clock, 4 the same carried on onto the mesh's clock through a mesh child
([the radio as the clock](#the-radio-as-the-clock-a-mesh-child-on-the-pi)),
5 stamped on the owning host's realtime clock directly (`led_sync`'s LED
edges; `FrameTiming.clock` of every camera frame), 0 unknown. `values` are SI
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
`src/bear_ptp_bringup/config/camera.yaml` does the same for the camera's
four nodes, whose parameters are listed under
[Camera parameters](#camera-parameters).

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
| | `event_margin_s` | 0.05 | an edge stream (report 0x83, `led_sync:0:0`) holds the others back only this far behind the newest stamp of another stream of its device (`source:node`), not at its last edge for `source_timeout_s`; must exceed the touch driver's poll delay (well under 1 ms). An edge stream alone on its device holds the watermark as any stream does |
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
| | `show_edges` | true | edge streams (report 0x83, `led_sync:0:0`) drawn as vertical lines across the \|a\| panel, solid on, dashed off |
| all | `qos_depth`, `reliable` | 1000, true | publisher history and reliability (the bridges' sample topics; the stitcher's `/timeline` and `/timeline/alignment`) |

`max_delay_s` costs latency only while a stream is silent: in steady flow a
sample waits for the slowest stream's newest stamp, a few ms. During a
RECAL halt the other streams wait up to about 1 s, and an unplugged board
holds them back for `source_timeout_s` once. A device that sends an edge
stream (the touch input) holds them back by `event_margin_s` more.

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
the host gets the mesh's time, the camera included (`uvc_camera` and
`led_sync` stamp on the system clock: see
[Camera](#camera-uvc-on-the-same-clock)), and it cannot share the child's
port with the service: use one or the other. On a host that runs the
camera, use the service.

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
`ros:humble-ros-base` image plus pyserial, numpy, Pillow and the test
tools. Both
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
- **Camera and GPIO.** The same way it allows video4linux devices (major
  81) and the GPIO chips (major 254 on a usual Pi 4; check `ls -l
  /dev/gpiochip0`), for the UVC camera and its LED calibration; the
  `camera` service runs the camera under the compose profile `camera`. See
  [Camera](#camera-uvc-on-the-same-clock).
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
  the container only once `chronyc tracking` has settled. With the camera,
  put that clock on the mesh with `bear-mesh-time.service` and leave
  `MESH_CLOCK_PORT` empty: the camera cannot follow a mesh child of the
  direct IMU's own.
- **Files.** Only the checkout (`/ws/bear_ptp_ros` inside), `Bear_PTP` and
  the colcon volumes outlive a `docker compose run --rm` container; its
  `/tmp` goes with it. Give a CSV a path in the checkout
  (`csv_path:=/ws/bear_ptp_ros/<name>.csv` lands in `bear_ptp_ros/` on the
  Pi, owned by root).

The Docker setup has not been run on a Pi yet. `docker compose run --rm
bear_ptp test` runs every suite there, but some limits were set on faster
machines and may fail on a Pi 4 for that reason alone: the end-to-end
test's (a 48 s deadline, ±80 µs), and `test_synth.py`'s render-speed test
(a 640×480 synthetic frame within 100 ms still and 250 ms moving, about
50× an M4's time and, projected, 5× a Pi 4's). The PC's result is the one
to trust.

### Native ROS Humble (Ubuntu 22.04, or JetPack 6 on a Jetson)

From the directory that holds both checkouts (`Bear_PTP/` and
`bear_ptp_ros/` side by side):

```bash
sudo apt install ros-humble-ros-base ros-humble-sensor-msgs ros-humble-diagnostic-msgs \
    ros-humble-launch-testing-ros python3-colcon-common-extensions \
    python3-serial python3-numpy python3-matplotlib python3-pil python3-pytest python3-pip
source /opt/ros/humble/setup.bash
python3 -m pip install --user -e Bear_PTP/host       # bear_ptp_host
cd bear_ptp_ros && colcon build --symlink-install && source install/setup.bash
sudo usermod -aG dialout $USER                       # serial ports; log in again
sudo usermod -aG video $USER                         # a UVC camera (bear_ptp_camera)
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

## Camera (UVC) on the same clock

`bear_ptp_camera`'s node `uvc_camera` owns one USB (UVC) camera and
publishes every frame stamped with the instant it was exposed, on the
system realtime clock of the host it runs on (`FrameTiming.clock` 5,
`CLOCK_HOST`): the clock a direct IMU on that host stamps on by default
(`clock` 3), and with chrony, or `bear-mesh-time.service` steering it onto
the mesh ([the radio as the clock](#the-radio-as-the-clock-a-mesh-child-on-the-pi)),
the clock of the whole system. A frame and an IMU sample with the same stamp
saw the same instant, to within what the camera's delay calibration leaves.
Two tools measure that delay: an LED on a GPIO line switched at known
instants (`led_sync` and `camera_led_calib`, the calibration), and taps
seen by the camera and an IMU together (`camera_tap_calib`, a check). A
third check films an LED lit by a touch sensor on the rig whose edges the
camera's Pi stamps in the kernel on its GPIO27 (`gpio_edges`, the camera's
clock), or a Pico stamps on the IMUs' clock (the camera against the IMUs,
end to end): `camera_led_calib` again, [the touch
check](#the-touch-check-a-touch-sensors-edges-against-the-frames).

**Not with `mesh_clock_port`.** A direct IMU with a mesh child of its own
(`direct_imu`'s `mesh_clock_port`, `MESH_CLOCK_PORT` in `docker/.env`)
stamps on its own fit of the mesh's clock (`clock` 4) and leaves the system
clock alone, and the camera has no such option. Its samples and the frames
are then on two clocks, apart by however far the host's system clock is
from the mesh: 1.37 ms with chrony following the PC over Wi-Fi
(2026-11-02, above). The LED calibration cannot see that offset (the LED's
edges are stamped on the camera's clock); `camera_tap_calib` and the touch
check warn, but cannot tell it from the camera's delay. On a host that runs the camera, put the system
clock on the mesh with `bear-mesh-time.service` and leave
`MESH_CLOCK_PORT` empty.

The defaults are for the ELP 1080p USB module (ELP-USBFHD01M family,
OmniVision OV2710, rolling shutter; USB ID 32e4:9230 or 05a3:9230) on the
Raspberry Pi 4: MJPEG 1920×1080 at 30 fps, published as the camera sent it
and never decoded by the node. Its other sensor modes are 1280×720 at 60 fps
(a centre crop) and 640×480 at 120 fps; each mode has exactly one frame
interval, and its YUYV output runs at 6–9 fps at HD sizes.

First run on hardware 2026-11-21: the ELP (32e4:9230) on the Pi 4, its
clock on the mesh through `bear-mesh-time.service`, an LED on GPIO17 behind
a paper diffuser. 1080p MJPEG at 29.83 fps (period 33521.8 µs), the fit
settled on every frame after ~2.5 min; the LED calibration gave
`delay_us` −16504 and `readout_us` 32705 (two runs 59 µs apart, now in
`camera.yaml`). Not yet run on the PC. See [Camera: known
limits](#camera-known-limits).

### The stamp

```
header.stamp = T = F − delay_us − exposure_us / 2
row r (0 = the first row read out) was mid-exposure at
               T + (r − (H − 1) / 2) × readout_us / (H − 1)
```

T is the instant the frame's **middle row** was halfway through its
exposure, in integer µs on the realtime clock. A rolling shutter exposes and
reads its rows one after another (the OV2710 datasheet's timing gives
30.2 µs a row at 1080p30, 32.6 ms from the first row to the last), so a
frame has no single instant; the middle row's is at most half the readout
from any row, and a consumer that needs a row's instant computes it from
`readout_us` with the second line.

- **F** is the frame's driver timestamp, de-jittered by the frame-period fit
  (below) and moved onto the realtime clock (`FrameTiming.fitted_stamp`).
- **delay_us** is the camera's delay from reading out its middle row (the
  end of that row's exposure) to F: a constant for one camera, mode and
  host, measured by the LED calibration. It may be negative.
- **exposure_us** is the exposure time the camera was set to (manual) or
  reports (auto; see [Exposure](#exposure) for when that is a guess); half
  of it takes the end of the middle row's exposure back to its middle.

`/camera/frame_timing` carries every term of that sum for every frame,
under the image's own header: the driver's stamp (`kernel_stamp`),
`fitted_stamp`, the fit's residual and period, whether the fit is ready
(`fit_ready`) and holds the true line (`fit_settled`), `delay_us`, the
exposure and whether it is known, `readout_us`, the driver's sequence
number, the frame's `index` on the fit's grid and whether that place is
still open (`provisional`), skipped frames, and `received`, the realtime
clock when the frame was dequeued (`received − stamp` is the whole
exposure-to-host latency). The timing can be checked, and the camera
calibrated, without decoding an image.

Within one stream the stamps are strictly increasing, so a stamp pairs one
image, one CameraInfo and one FrameTiming. A stamp that would not be later
than the previous frame's (the clock offsets are rounded to the µs per
frame, and chrony slews them between frames) goes out 1 µs after it
(`stamps_bumped` in `uvc_camera: timing`; `fit_bumped` counts the same in
the fit itself). One a period or more earlier is a step of the system
clock, which every stamp on that clock takes, the IMU's too: it goes out as
it is, is logged, and is counted in `stamp_steps_back`.

### What the driver's timestamp is, and the frame-period fit

uvcvideo's frame timestamp, with its default module parameters
(`clock=CLOCK_MONOTONIC`, `hwtimestamps=0`), on the kernels this was
researched on (Raspberry Pi OS's 6.12.115, the Pi kernel the research
found; Ubuntu 22.04's 5.15 and its 6.8 HWE kernel; `uname -r` names
yours), read from the driver's source rather than its documentation:

- It is on CLOCK_MONOTONIC, the clock chrony slews, in whole microseconds.
- It is taken in the USB completion handler (a softirq) when the frame's
  **first USB packet** is parsed: when the host processed the start of the
  frame's transfer. That is after the exposure, the start of readout, the
  camera's JPEG encoding and its buffering, and long before the frame's
  last byte. The `V4L2_BUF_FLAG_TSTAMP_SRC_SOE` ("start of exposure") flag
  the driver sets on every buffer is not true.
- It is late against that packet's arrival on the bus by 0 to 4 ms. An
  isochronous transfer (URB) holds 32 packets of one 125 µs microframe
  each, and its completion handler runs only after the last, so the stamp
  depends on which of the 32 slots the frame's first packet fell in: a
  deterministic sawtooth (at 30 fps the frames advance 10.67 microframes
  each, a 3-frame pattern), plus interrupt and softirq latency. Both only
  ever add delay.
- `hwtimestamps=1` replaces it at dequeue with a time derived from the
  camera's own clock (its PTS and SCR), but only while the driver holds
  enough clock samples, which differs by kernel (32 samples on 5.15 and
  6.8; 2 samples spanning 100 ms, or a full buffer, on 6.12.115),
  and nothing in the buffer says which kind a frame got. The node does not
  use it. It reads `/sys/module/uvcvideo/parameters/hwtimestamps` and warns
  unless it is `N` or `0`, because a `delay_us` measured with one setting
  is wrong with the other. Module parameters belong to the host's OS
  (`/etc/modprobe.d/`); the container can only read them.

The camera itself runs at a fixed period from its own crystal. So the node
fits a line, time = start + period × frame number, through the driver
stamps of the last `fit_window_s`, and puts each frame on its **lower
envelope**: the intercept is the minimum over the window of (stamp −
period × number), set by the frames delivered with the least delay. F is
the frame's point on that line. The sawtooth and the scheduling delay go;
what is left is a constant, which `delay_us` absorbs. Frames that never
arrived show as gaps of whole periods and are counted as skipped.

The fit runs on CLOCK_MONOTONIC_RAW, which nothing slews: each driver stamp
is moved there by the (monotonic − raw) offset read right after the frame
was dequeued, and F onto the realtime clock by the (realtime − raw) offset
read at the same moment, as `direct_imu` does with its clock fit. A step or
slew of the realtime clock shows in the next frame's stamp and never bends
the line.

**The window.** The frames sample only m phases of the 4 ms URB (m = 3 at
30 and 15 fps, 6 at 60, 12 at 120, 1 at 25 and 50), and the least-delayed
of them climbs through 4000/m µs (1.33 ms at 30 fps) and drops back as the
camera's crystal beats against the host's: once every C = (4000/m) / (the
frame rate's offset from its URB lock, in ppm) seconds, 33 s for a 30 fps
camera 40 ppm off, 89 s at 15 ppm. A line through a 10 s window follows
that drift, and the stamps wander by about ±1.33 ms. So the fit takes its
slope from the lower hull over 4 windows (480 s with `fit_window_s` 120)
and its intercept from the window's lowest frame. That holds the fitted
times within 50 µs of the true line plus a constant (simulated at 30, 60
and 120 fps, `test_timing.py`) once one cycle fits in the window
(C ≤ `fit_window_s`) and the fit has spanned max(`fit_window_s`, 2C). With
120 s that is a frame rate at least (4000/m) / 120 ppm from its URB lock:
11 ppm at 30 fps, 5.6 at 60, 2.8 at 120, 33 at 25 or 50 fps. For a 30 fps
camera 11–22 ppm off the lock it takes 2C, up to 4 minutes, not 2. Closer
to the lock the stamps keep a wander of up to (4000/m) × (1 −
`fit_window_s` / C) while 2C ≤ 480 s (373 µs at 8 ppm, 30 fps), and of
about 4000/m beyond that (1.33 ms at 5 ppm; at most 1.25 × 4000/m).
Simulated at 30 fps after 10 minutes, peak to peak: 15 ppm 20 µs (a single
window, as before: 1.8 ms), 8 ppm 380 µs (2.2 ms), 5 ppm 1.33 ms (2.4 ms).
The slope over 4 windows costs a little when the crystals drift: 5 ppm of
drift in 10 minutes gives up to 120 µs (a single window: 60 µs).

The fit is used from `fit_min_frames` (30) frames spanning 1 s
(`FrameTiming.fit_ready`). It counts as settled (`FrameTiming.fit_settled`)
once it has held the true line, by the bound above, for 10 s of frames in
a row: max(`fit_window_s`, 2C) + 10 s after the camera opens or the fit
restarts. That is 130 s for a 30 fps camera 22 ppm or more from its URB
lock, about 230 s at 12 ppm, and never while C > `fit_window_s` (11 ppm
and closer at 30 fps with 120 s). A frame period that samples no URB lock
settles once the fit's slope has spanned the window, plus the same 10 s.
Until it settles the stamps may be up to 2 × 4000/m µs off the true line,
m the URB phases the frames sample (2.7 ms at 30 fps; about 1.1–1.3 ms
seen in simulation).
The 10 s are there because C is estimated from the hull, and a hull that
holds a single bottom estimates it short: simulated at 30 fps 10–18 ppm
from the lock, the bare verdict said "held" for a second or two at the
first 2C while the stamps were still up to 1.1 ms off. `fit_settled` drops
again with a restart, or when the verdict stops holding.

`uvc_camera: timing` on `/diagnostics` says how far the frame rate is from
its URB lock (`urb_lock_ppm`, `urb_cycle_s`) and WARNs "settling: ..."
exactly while the fit is ready and not settled: how long it still needs,
or, when the window is too short for the cycle, "frame rate ... ppm from
its USB URB lock ..." with the wander bound and the `fit_window_s` that
would hold it. Judge the stamps once `fit_settled` is true;
`camera_led_calib` and `camera_tap_calib` wait for it by themselves ([the
LED calibration](#the-led-calibration-delay_us-readout_us), step 4; [the
tap test](#the-tap-test-a-check)). Raising
`fit_window_s` to at least the cycle holds a camera closer to the lock; it
then settles 10 s after twice the cycle.

The fit restarts, at the frame that shows it, when two frames in a row come
more than `fit_early_reset_us` (1 ms) early (the rate rose or the mode
changed); by the driver's sequence, once the fit is ready, when a single
frame comes more than 4000/m + 500 µs + `fit_early_reset_us` early for the
grid point its sequence gives (no frame of that grid point can come that
early: the URB phase wrap brings one at most 4000/m µs below the line; m
from the fitted period, else the one the fit started from, 12 near no URB
lock), so a doubled frame rate restarts it at the first frame at the new
rate; placed by time ([below](#what-the-drivers-timestamp-is-and-the-frame-period-fit)),
once the fit is ready, when a single frame comes that much early for the
grid point after the latest frame's with no skip left to move back into,
or, within 1 s of a skip, for its grid point on the line from before the
skip (a doubled rate restarts it at its first frame there too); when
frames keep coming over half a period late (the rate fell: after 15 such
frames, in a row or as a lasting majority, it refits at the new period;
placed by time, frames after a gap count too), after more than 30 missing
frames, when the driver's frame sequence goes back, and whenever the
stream restarts. `/diagnostics` counts the restarts and gives the last
reason (`last_reset`). For the single early frames it reads "a frame N us
early for the grid point its sequence gives: the frame rate or mode
changed, or frames taken for ones after an unseen drop only came late"
(by sequence, also within 1 s of an unseen drop, against the line the drop
was found on), "a frame N us early for the grid point after the latest:
frames taken for ones after a skip only came late, or the frame rate or
mode changed" and "a frame N us early for its grid point on the line from
before a skip: ..." (by time). `dejitter: false` publishes every frame on
its own driver stamp (`fit_ready` and `fit_settled` stay false).

**Which frame is which.** The fit places each frame on its grid by the
driver's frame counter (`FrameTiming.sequence`, the V4L2 buffer's
sequence). uvcvideo counts every frame the camera starts (a toggle of the
frame ID bit in the USB payload headers), also one it has no buffer for,
before it stamps it, and STREAMON starts the count at 0 (read in
`uvc_video_decode_start()` of v5.15 and v6.6). So the sequence step from
the previous frame is how many frames the camera sent (but for the two
driver bugs below), however late the USB interrupt handling got to them: a
frame delivered a period or more late (a stall) keeps its own `index` and
goes out on its own grid point, and a step over one is frames the driver
dropped (or damaged ones the node did not publish), counted as skipped at
once. Indices never repeat (after a drop the counter missed, below, they
jump forward).

What the counter cannot see is a frame the camera never sent, or one lost
whole on the bus (its two toggles cancel): the frames after such a drop all
come a period or more after the grid point their step gives. So a frame 3/4
of a period or more after its grid point goes out `provisional`: late, or
after an unseen drop, and the frames after it decide which. A stall holds
back only the frames whose first packets fit uvcvideo's 5 queued URBs of
4 ms, about 24 ms (read from the driver's source, not measured), and the
frame after it is near its grid point again. So a run of late frames
follows a drop once 8 of them in a row, spanning at least 50 ms, are late
steadily and by whole periods: the latest within half a period (or 4.5 ms,
if that is more) of the least late of the last 8, and that least lateness
at least so many whole periods less 4000/m + 500 µs, what the URB phase
wrap can take off. Once the fit has settled, a run that could still be
latency (those periods less that margin within the ~24 ms the queued URBs
hold: at 60 and 120 fps, never at 30) must be whole periods late to within
250 µs instead, how far below a settled line a frame of its own grid point
comes (simulated: at most 28 µs with a steady crystal, up to 245 µs with
one drifting 10 ppm in 10 minutes; a faster drift is in [known
limits](#camera-known-limits)). The index then moves on by those whole
periods (counted as skipped, and as `unseen_skips`), and the run's frames
after the drop, which went out provisional on a grid point too early, are
counted in `late_frames`. A stall burst in the run, before or after the
drop, and a second drop in the same run are sorted out the same way,
without a restart. A frame held back just short of whole periods right
before the drop keeps its place: the run's first frame is left where it is
when, moved on, it would sit below the line and below every frame after
it, because moved it would be the lowest frame there and pull the line
down for as long as it stayed in the window (simulated before this rule: a
frame held back 0.92–0.99 of a period right before an unseen drop left
thousands of settled frames up to 2.7 ms off for some 130 s). If it did
come after the drop, it sits a period above the line in the fit's history,
where it cannot move it; it went out provisional, `late_frames` misses it,
and the drop is confirmed a frame later. The same holds before a drop of
two frames or more. One frame is not sorted out: a frame held back by half
a period or more (or 4.5 ms, if that is more) right after an unseen drop
looks like one of a burst from before it (a burst is delivered at once),
so it keeps an index one too low in the fit's history and is not counted
in `late_frames`; it went out provisional. A stall's frames keep their
exact stamps; only their `provisional` flag says they came late (simulated
at 120 fps, flagged so: 0.7–1.4 % of the frames with stalls of 1–3
periods, about 0.1 % with 1–5 ms stalls).

A run late by less than whole periods is latency, not a drop: URB
completions handled 0.6 to 1 period late for a while, which uvcvideo's
20 ms of queued URBs allows at 60 and 120 fps without losing a frame. It
stays open: its frames go out on their own grid points, provisional only
when 3/4 of a period or more late, and no drop is counted. But latency of
over half a period (the URB sawtooth included) for 15 frames, 125 ms at
120 fps, restarts the fit as a fallen frame rate, by sequence and by time
alike: simulated at 120 fps with bursts of 0.5–0.75 of a period (±0.5 ms),
every burst that lasted 200 ms restarted it and none of 70–120 ms did;
none at 60 fps or slower, where 200 ms is 12 frames or fewer. Its frames
keep their places and stamps, but `fit_settled` drops for 130 s or more
([known limits](#camera-known-limits)).

Latency that, with the URB sawtooth on top, comes to whole periods less
that margin for 8 frames cannot be told from a drop, and is taken for one.
Simulated on a settled fit with latency of L periods (±0.5 ms) for
70–200 ms, 24 bursts per level: at 120 fps, whose sawtooth spans 0.44 of a
period, none up to L = 0.75, then 2 at 0.8, 9 at 0.85, 9 at 0.9 and 20 at
0.95 (with the margin of a fit not yet settled: 9, 18, 20 and 22); at
60 fps none up to 0.9, 2 at 0.95 and 7 at 1.0; never at 30 fps (8 frames
there are 267 ms, and 3/4 of a period, 25 ms, is more than the queued URBs
hold without losing data). From the frame that confirms it until the
latency ends, frames go out on the next grid point, about a period late,
and `provisional`: every frame placed within 1 s of an unseen drop is, as
nothing tells such latency from a drop until it ends. `fit_settled` stays
true meanwhile: the line itself is not in doubt, and `camera_led_calib` and
`camera_tap_calib` drop what they measured when it drops, which would cost
them their whole settled run at every real unseen drop. When the latency
ends at once, the next frame is about a period early for the grid point its
sequence gives and restarts the fit (above), so `fit_settled` drops then.
For the same second the frames are also checked against the line the drop
was found on (allowing for that line's slope), so a latency that fades out
over several frames restarts the fit too, instead of pulling the line down
a frame at a time. In these sweeps no settled frame that was not
provisional went out more than 100 µs off. The price is a second of
provisional frames for every real unseen drop, on top of the 7 before the
8th confirms it: 38, 68 and 128 provisional frames in all at 30, 60 and
120 fps (simulated). `uvc_camera: timing` counts them in `probation_frames`
and WARNs while they go out (below).

**Two uvcvideo bugs, and which kernels have them.** Both were fixed
upstream together (written in March 2026, committed in May 2026), and
the stable releases took them in July and August 2026:

| Fix | What it fixes | First stable release with it |
|---|---|---|
| f078966ca1fb "media: uvcvideo: Fix sequence number when no EOF" | the double count below | 6.12.97, 6.6.145, 6.1.183, 5.15.216 |
| 2f24ac8dd879 "media: uvcvideo: Fix buffer sequence in frame gaps" | the frame after an empty one | 6.12.97, 6.6.145, 6.1.178, 5.15.212 |

Raspberry Pi's kernel branch rpi-6.12.y carries both from its merge of
6.12.97, so Raspberry Pi OS's 6.12 kernels from then on are not affected
(the 6.12.115 the research found among them); its older rpi-6.6.y, which
stopped at 6.6.78, has neither. `uname -r` says which release a kernel is.
A distribution kernel may carry the fixes as backports under its own
numbering (Ubuntu's, say, or a 6.8 HWE kernel, a series no stable release
of the fix exists for), so look for the subjects above in its changelog or
source; at run time the node shows the double count itself (below), but
not the other bug.

Before 2f24ac8dd879, the sequence is also wrong for a frame that follows an
empty one (a frame ID toggle with no data, header only): it carries the
empty frame's sequence and timestamp, so it goes out on that frame's grid
point, a period early for its image and not provisional, and the gap shows
after it. Neither placement can see that ([known
limits](#camera-known-limits)).

Only without a usable sequence are frames placed by time: a frame takes the
latest grid point it is at most a quarter period early for. That is the
case for a source with no counter, and for a counter that counts more
frames than come: uvcvideo before f078966ca1fb counts a camera that ends
its frames by the frame ID toggle alone (no EOF bit) twice per frame:
`uvc_video_decode_start()` counts the toggle, returns for the finished
buffer, and is called again for the new one. After 3 frames in one fit that
came more than a quarter period early for the grid point their step gave,
the node ignores the sequence for the rest of the stream, restarts the fit,
and `uvc_camera: timing` WARNs "the driver's frame sequence counted more
frames than came ..." (`index_source` "time", `sequence_ahead`): that is
how to see whether your kernel and camera do this, whatever `uname -r`
says. The double count needs a camera that sets no EOF bit; whether the
ELP does is not checked.

By time, a frame delivered more than 3/4 of a period late looks like the
one after a skipped frame. Once the fit is ready, one more than 4000/m +
500 µs early for that later grid point (m from the fitted period; 12 when
it is near no URB lock) is put back on its own. One later still goes out on
the next grid point, an index too high and up to a period late, and the
frame after it gets the same index (with a later stamp: the stamps stay
strictly increasing). The fit then moves the frames since the gap back into
it, up to 8 frames later, and counts them in `late_frames`; they have gone
out as they were, but every frame goes out `provisional` while a gap is
among the last 8 frames.

Latency of 3/4 of a period or more that outlasts those 8 frames (at 60 and
120 fps) is taken for skips the same way, and its frames, each a little
early for the grid point after the gap, would walk the line down onto the
wrong grid. Two checks catch it. When the latency ends, the next frame
would take the latest frame's grid point or one before it with no gap left
to move back into; it goes on the next one, and when it is more than
4000/m + 500 µs + `fit_early_reset_us` early for that, the fit restarts at
it (`last_reset` "a frame N us early for the grid point after the latest:
..."). And for 1 s after a skip leaves the last 8 frames, every frame is
checked against the line from before the first gap as well, and goes out
`provisional`, as after an unseen drop by sequence; one that early against
that line restarts the fit ("a frame N us early for its grid point on the
line from before a skip: ..."), which catches a latency that fades out.
Simulated with one burst of 0.75–1.05 of a period for 70–200 ms on a
settled fit at 60 and 120 fps, ending at once or fading over 20–60 frames:
no settled frame that was not provisional went out more than 100 µs off,
where without the checks thousands did, up to 16 ms off, for 58–81 s
after the burst; on 8.2 million frames with stalls and drops but no
latency, neither check restarted the fit. A latency that takes longer than
that second to fade out could still walk the line down (not seen in
simulation: a burst of 3/4 of a period lasting 15 frames restarts the fit
first). Each real skip costs the same second of provisional frames as an
unseen drop does by sequence (38, 68 and 128 in all at 30, 60 and 120 fps,
simulated).

### Exposure

Manual exposure is the one to use for timing. `exposure_us` > 0 sets
`auto_exposure` to 1 (Manual) and `exposure_time_absolute` to it in the
camera's unit of 100 µs (the ELP takes 1 to 5000: 100 µs to 0.5 s), reads
it back, and stamps every frame with the value read back. Keep it under the
frame period (33.3 ms at 30 fps), or the camera stretches its frames; the
node warns.

`exposure_us` 0 is auto exposure: `auto_exposure` 3 (Aperture Priority, the
only automatic mode the ELP has; it refuses 0, "Auto", with ERANGE), or 0
on a camera that offers only that. The node then reads the exposure back
`exposure_poll_hz` (5) times a second, so a change reaches the stamps up to
a poll late, by half the change: auto exposure going from 10 to 20 ms
leaves the stamps 5 ms late for up to 0.2 s. A value read back is taken
as the camera's for max(2 / `exposure_poll_hz`, 0.5 s); after that, and for
every frame with `exposure_poll_hz` 0 (read only when the camera opens),
the stamps keep the last value as a guess, FrameTiming says
`exposure_known: false`, and `uvc_camera: device` WARNs "exposure unknown
(auto, not read back for X s)" or "exposure unknown (auto, not polled:
exposure_poll_hz 0)"; with `exposure_poll_hz` 0 the node also warns at
start. A camera that cannot report the exposure at all gives
`exposure_known: false` and a warning too.

Whether the ELP's read-back follows its auto exposure is not known: its
`v4l2-ctl` dumps show `exposure_absolute` as `value=157 flags=inactive`
under Aperture Priority, so it may report a fixed value, which the node
cannot tell from a steady exposure. Use a manual `exposure_us` for
anything that is timed.

`exposure_dynamic_framerate` lets auto exposure lower the frame rate in the
dark, and the ELP powers up with it on. `dynamic_framerate: false` (the
default) turns it off at every open: the fit needs a steady rate. Every
setting is written after every open and read back (a UVC camera's reported
defaults cannot be trusted), and controls are addressed by number, not
name: uvcvideo renamed them in 5.16 and 5.15.99 (`exposure_auto` →
`auto_exposure`, `exposure_absolute` → `exposure_time_absolute`,
`exposure_auto_priority` → `exposure_dynamic_framerate`). `controls`
(`"key=value"`, set last) takes either name, or the control's number; an
extra control the camera failed to describe is not set, and a warning says
so.

### Topics and QoS

Images (`/camera/image_raw/compressed`, `format` "jpeg") and CameraInfo
(`/camera/camera_info`) go out reliable with depth 2, which rviz2 and
`image_transport republish` subscribe with; a best-effort subscriber hears
them too. `image_reliable: false` makes them best effort for a lossy Wi-Fi
link, and then a reliable subscriber hears nothing. FrameTiming
(`/camera/frame_timing`) is reliable with depth 100. CameraInfo carries
each image's exact header (image_transport pairs them by it), from
`camera_info_path`'s camera_calibration file or, without one, uncalibrated
zeros of the frame's size; the ELP's field of view changes with the mode,
so one file per mode. A subscriber that wants pixels decodes the MJPEG
itself; `publish_raw` decodes every frame in the node instead (rgb8 through
Pillow), likely most of a Pi 4 core at 1080p30 (not measured).

A capture thread reads frames and stamps them; a publisher thread builds
and sends the messages; a queue of 4 frames between them drops the oldest
when full (counted as `publish_dropped`). Fed 303 KB 1080p MJPEG frames at
30 fps by a fake camera, the capture thread took 281 µs and the publisher
503 µs of CPU per frame on an Apple M4 Pro (2026-11-11,
`test_camera_node.py`). A Pi 4 has not been measured.

Pillow comes into the pixi environment with matplotlib-base and into the
Pi's image as `python3-pil` (rebuild the image once: `docker compose
build`). The camera node needs it only for `publish_raw` and
`device:=fake`; the calibration tools and the tests need it.

### Running it

On the Raspberry Pi (Docker), put the camera's device in `docker/.env`
(`CAMERA_DEVICE`, from `ls -l /dev/v4l/by-path/`: the `...-video-index0`
entry), then from `bear_ptp_ros/docker`:

```bash
docker compose --profile camera up       # the direct IMU and the camera
docker compose up camera                 # the camera alone
```

The `camera` service is the `bear_ptp` service (same image, volumes, `/dev`,
device rules and network) running `camera.launch.py`. `compose.yaml`
allows video4linux devices (major 81) and GPIO chips (major 254, the usual
one on a Pi 4: `ls -l /dev/gpiochip0` prints "254, 0"; with another, change
the rule, or opening the chip fails with "Operation not permitted"). No
privileged mode. The camera stays on the Pi's system clock whatever
`MESH_CLOCK_PORT` says: with the camera, leave that empty and put the Pi's
clock on the mesh with `bear-mesh-time.service` (see the start of this
section).

On the PC (pixi), be in the `video` group (`sudo usermod -aG video $USER`,
then log in again), and:

```bash
ls -l /dev/v4l/by-path/        # the camera's ...-video-index0 entry
pixi run bash -c 'source install/setup.bash && ros2 launch bear_ptp_bringup camera.launch.py \
    device:=/dev/v4l/by-path/<port>-video-index0'
```

`device:=""` opens the first capture device offering MJPG (skipping the
metadata node every UVC camera also gets). `/dev/videoN` numbers move with
plugging order; a `/dev/v4l/by-path/` name stays with the USB port, and is
the only way to tell two ELP cameras apart: they have no serial number, so
they share one `/dev/v4l/by-id/` name. `device:=fake` runs a synthetic
rolling-shutter camera, for a dry run without one. A camera that is
missing, unplugged or busy is retried every `retry_s` (2 s) and
`uvc_camera: device` on `/diagnostics` is ERROR ("camera down") meanwhile.

A control the camera fails to describe (`VIDIOC_QUERYCTRL` answering EIO,
EPIPE, EBUSY, EACCES and the like, which uvcvideo returns when the camera
stalls the GET_DEF, GET_MIN, GET_MAX or GET_RES request that fills its
cache; the kernel log shows "Failed to query (GET_DEF) UVC control N on
unit M") is left out with a warning in `uvc_camera: device`, and the
camera still opens. The exception is `auto_exposure`,
`exposure_time_absolute` or `exposure_dynamic_framerate`: without them the
exposure can be neither set nor known, so the open fails and is retried
every `retry_s` like a missing camera. A one-off stall clears on the next
attempt, because uvcvideo keeps an answer once it has one.

What `/diagnostics` says about the camera, once a second:

- `uvc_camera: device`: the device, mode, measured frame rate, frames,
  drops (`driver_dropped`: gaps in the driver's frame sequence, not counted
  once the fit has stopped trusting the sequence) and errors, the
  timestamp source, `exposure_mode`, `exposure_us`, `exposure_known` (false
  while the exposure is a guess, as in FrameTiming), `exposure_read_s_ago`
  (the age of the last read-back) and the setup warnings. ERROR while the
  camera is down; WARN with no frames, an unknown or stale exposure, or
  setup warnings.
- `uvc_camera: timing`: the fit (`fit_ready`; `fit_settled`, as in
  FrameTiming; `fit_held_s`, how long the verdict behind it has held, "-"
  while it does not; `fit_span_s`; `fit_slope_span_s`, how long the slope's
  frames span, s; `period_us`, `rate_ppm`, the residuals, `resets` and
  `last_reset`); the URB beat (`urb_phases`, m; `urb_lock_ppm`, the fitted
  frame rate against the nearest URB lock, > 0 = faster; `urb_cycle_s`, the
  least-delayed URB phase's cycle, inf on the lock; `urb_wander_us`, how far
  the stamps may still be from the true line, "-" when no URB lock applies
  or the fit is not ready); how frames were placed (`index_source`,
  "sequence" or "time"; `sequence_ahead`, frames the sequence put too late,
  [above](#what-the-drivers-timestamp-is-and-the-frame-period-fit));
  `skipped` (`unseen_skips` of them the sequence did not count),
  `late_frames` (frames that went out on a grid point found wrong later),
  `provisional_frames` and `probation_frames` (of those, the ones placed
  within 1 s of an unseen drop, or by time of a skip), with
  `skipped_last_s`, `late_frames_last_s`, `provisional_last_s` and
  `probation_last_s` for the last second, and `on_probation` (the latest
  frame was placed within that second); `fit_bumped`,
  `stamps_bumped` and `stamp_steps_back` (stamps moved to keep them
  increasing, and steps back of the clock); `delay_us`, `readout_us`, the
  exposure, and the latency floor and median (`received − stamp`). It
  WARNs:
  - while `delay_us` is 0 ("not calibrated") and while the fit is not
    ready;
  - exactly while the fit is ready and not settled (`fit_settled` false),
    with what it waits for: "settling: the fit holds the stamps on the true
    line once it has spanned S s (...), and counts as settled 10 s after
    that, R s to go; until then they may wander by up to N us"
    (N = 2 × 4000/m; on every start for about the first `fit_window_s` +
    10 s, longer near the URB lock: [the
    window](#what-the-drivers-timestamp-is-and-the-frame-period-fit)), then
    "settling: the fit holds the true line, but has for only N of the 10 s
    it must before it counts as settled"; for a frame period near no URB
    lock "settling: the frame period samples no USB URB lock, so the fit
    counts as settled once its slope has spanned the W s fit window and
    held 10 s more (R s to go)"; and when the window is too short for the
    cycle, "frame rate X ppm from its USB URB lock (m phases): its URB
    phase cycles every C s, longer than the W s fit window, so the stamps
    wander by up to N us; fit_window_s K would hold it, T s after a start"
    (T = 2C + 10; "no practical fit_window_s holds it" for a cycle over
    1800 s);
  - when frames were skipped in the last second;
  - "N frames in the last second went out on a grid point found wrong
    later, a whole number of periods off (FrameTiming.provisional marked
    them)";
  - "N frames in the last second went out provisional, within 1 s of a
    frame drop the driver's sequence did not show (placed by time: of a
    skip): latency of whole periods would look the same until it ended"
    ([which frame is
    which](#what-the-drivers-timestamp-is-and-the-frame-period-fit));
  - "the driver's frame sequence counted more frames than came (N times;
    uvcvideo before upstream f078966ca1fb "media: uvcvideo: Fix sequence
    number when no EOF" counts a camera that sets no EOF bit twice per
    frame; fixed in 6.12.97, 6.6.145, 6.1.183, 5.15.216 and Raspberry Pi's
    6.12 kernels from 6.12.97, not in its 6.6.78, so a newer kernel counts
    right): frames are placed by time, and one delivered 3/4 of a period
    late goes out on the next one's grid point (provisional)", for the rest
    of the stream
    ([above](#what-the-drivers-timestamp-is-and-the-frame-period-fit)).

Checking the camera, on the host's own OS (`v4l2-ctl` is in `v4l-utils`,
which the container does not have):

```bash
lsusb                                           # the ELP: 32e4:9230 or 05a3:9230
v4l2-ctl --list-devices                         # its capture node and its metadata node
ls -l /dev/v4l/by-path/                         # the name for CAMERA_DEVICE or device:=
v4l2-ctl -d <device> --list-formats-ext         # MJPG 1920x1080 at 30, 1280x720 at 60, 640x480 at 120
v4l2-ctl -d <device> --list-ctrls               # auto_exposure, exposure_time_absolute, ...
cat /sys/module/uvcvideo/parameters/hwtimestamps  # 0: the default
```

### Watching it live, and recording it

**Live, from the PC.** `camera.launch.py` (and so the `camera` service)
also starts `camera_preview` next to the camera (`preview:=false` leaves it
out). It keeps one frame every 0.2 s, shrinks it to 480×270 and publishes
it on `/camera/preview/compressed`, best effort: ~17 KB a frame, ~80 KB/s.
On the PC:

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/config/fastdds_pc.xml   # with the Pi on Wi-Fi
pixi run bash -c 'source install/setup.bash && ros2 run bear_ptp_camera camera_view'
```

The window draws the newest preview frame, titled with its stamp (the time
of day it was exposed, on the Pi's clock), its age on arrival (latency plus
however far the Pi's clock is behind the PC's) and the rate frames arrive
at. Space or a click pauses on a frame; S saves the frame on screen to the
current directory (`save_dir`), named by its stamp.

Do not watch the full-size stream (`/camera/image_raw/compressed`) from the
PC over Wi-Fi. 1080p30 is ~7 MB/s; the PC got ~6 frames a second of it,
and the bytes it pulled held up `uvc_camera`'s publisher until its queue
dropped frames for every subscriber, a recording on the Pi included: 160
in a few minutes (2026-11-21). The preview never sends the full stream
across, and its input is best effort, so it can never hold up the camera:
with the PC watching the preview for 60 s the camera dropped none of 2058
frames. Measured on the Pi 4 (2026-11-21): `camera_preview` takes 22 % of
one core (26 ms to shrink a frame, plus taking in all 30 frames a second),
`uvc_camera` 9 %; the PC received 4.4 preview frames a second over Wi-Fi
(best effort: a lost one is not resent), 74 ms after exposure.
`/diagnostics` `camera_preview: preview` gives its rate, size, frames
failed and `mean_shrink_ms`. `rate_hz`, `width` and `quality` are in
`camera.yaml`'s `camera_preview` section.

**Recording, for every frame at full size.** Nothing stores the images
unless something records them. Record on the Pi, inside the camera's
container and into the checkout (anything elsewhere in a container goes
with it), from `bear_ptp_ros/docker`:

```bash
docker compose exec camera /opt/bear_ptp/entrypoint.sh \
    ros2 bag record -o /ws/bear_ptp_ros/bags/<name> \
    /camera/image_raw/compressed /camera/frame_timing /camera/camera_info
```

Ctrl-C ends it. At 1080p30 it is ~6.8 MiB/s, ~24 GB an hour: check `df -h`
(a 32 GB card with the system on it holds about half an hour; record to a
USB SSD for longer). A 16.5 s test kept all 494 frames. The bag is owned by
root (the container's user); copy it to the PC and export the frames as
JPEG files:

```bash
rsync -a <pi>:bear_ptp_ros/bags/<name> ~/bags/
pixi run bash -c 'source install/setup.bash && python scripts/bag_to_jpeg.py ~/bags/<name>'
eog ~/bags/<name>_jpg          # arrow keys step frame by frame
```

`scripts/bag_to_jpeg.py` writes each frame as the camera sent it (no
re-encoding) as `<index>_<stamp>.jpg`, the stamp on the same clock as the
IMU samples, and `frames.csv` with each frame's stamp, driver sequence,
`fit_settled`, `provisional` and `skipped`. Frames from the camera's first
~2.5 minutes have `fit_settled` 0: their stamps may be a few ms off, so
start the camera that long before the part that matters. `--every N`,
`--start` and `--end` (s from the first frame) export a part.

### Checking a bump frame by frame (`camera_review`)

To see whether the frame the IMU says a bump happened in is the frame the
image moves in, record the camera and the IMU together, then review the
recording on the PC. The live preview cannot show it: it carries one frame
in six.

1. On the Pi, with the camera running for ~2.5 min already (its fit
   settled) and the IMU's node up (`docker compose up -d bear_ptp` for the
   direct IMU; node 2's `/bear_ptp/samples` comes from the PC's bridge),
   record everything into one bag, from `bear_ptp_ros/docker`:

   ```bash
   docker compose exec camera /opt/bear_ptp/entrypoint.sh \
       ros2 bag record -o /ws/bear_ptp_ros/bags/taps1 \
       /camera/image_raw/compressed /camera/frame_timing /camera/camera_info \
       /direct_imu/samples /bear_ptp/samples
   ```

   Tap the rig sharply, a second or more apart, then Ctrl-C. A short manual
   exposure (`exposure_us: 2000` in `camera.yaml`'s `uvc_camera`, then
   restart the camera) keeps the image sharp and the onsets honest (see
   [the tap test](#the-tap-test-a-check)); auto exposure in a dim room can
   run to tens of ms.
2. On the PC:

   ```bash
   rsync -a <pi>:bear_ptp_ros/bags/taps1 ~/bags/
   pixi run bash -c 'source install/setup.bash && ros2 run bear_ptp_camera camera_review ~/bags/taps1'
   ```

   `--imu bear_ptp:2:128` picks the reference accelerometer (default
   `direct_imu:0:1` when recorded); several bags may be given (the camera's
   from the Pi, the IMU's from the PC). The frames are written once to
   `~/bags/taps1_review/frames/` (reused next time) and decoded small to
   measure, per band of rows, how much the image moved, at each band's own
   exposure instant: the tap check's motion trace (`BandMotion`), ~1 ms
   apart on the IMU's time axis. 608 1080p frames took 3 s on the PC.

It prints, and writes to `taps1_review/taps.csv`, one line per bump in the
reference |a|: the IMU's onset, the frame and row exposed at that instant,
the frame and row where the camera's motion begins (within ±100 ms), how
many frames apart, and the lag (> 0: the camera later):

```
  #  IMU onset        size  frame at IMU onset        camera onset frame         apart    lag ms  note
  1  00:46:41.661     19.1  50 row 77                 50 row 88                     +0      +1.4  ok
  4  00:46:46.183     20.0  186 row 0 (blanking)      186 row 0 (blanking)          +0      -0.7  ok
```

(synthetic: taps at known instants, 320x240, 2 ms exposure.) A bump is
timed from its FIRST swing, from where that swing leaves the noise (6
robust sigma of the quiet baseline, or a tenth of the peak): a knock on a
table rings (a dip, then a larger swing), and the larger swing's rise came
28–30 ms after the knock on 5 of 7 real knocks (2026-11-22), almost a
frame. On those knocks the BNO085 and the MPU6050 put the onset within
0.7 ms of each other; on one, the BNO085 caught a first swing 31 ms early
that was within the MPU6050's noise, so the reference IMU matters for a
soft first swing. A camera onset more than 10 ms
before the IMU's is flagged, not used: something in view moved first (the
hand on its way), not the camera jolted by the tap.

Then a window, opened on the first bump:

- the frame, and its change since the frame before (a rolling shutter
  shows a bump partway down the first frame that catches it: still above
  the row exposed at the tap, moving below it), with the IMU onset's row
  drawn across both in cyan and the camera onset's in magenta;
- a filmstrip of the 7 frames around it, each titled with its time from
  the bump's IMU onset, the onset's frame outlined cyan with its row drawn;
- every accelerometer's |a| less its baseline, the camera's motion trace
  (z), the onsets as dashed lines, and the shown frame's readout shaded;
- buttons (previous/next bump, previous/next frame, play, whole recording)
  and a frame slider, which need no keyboard focus. Play runs at ~7 frames
  a second (a full 1080p redraw takes ~0.1–0.15 s on a desktop), a quarter
  of real time; slower in the whole view of a long recording.
  With the window focused: Right/Left a frame (Shift: 10), Up/Down or N/P
  the next or previous bump, Space play/pause, F the whole recording. A
  click on the plot or a thumbnail shows that frame.

**Two ways to use it.** With the camera bolted to the IMU's mount and the
hand out of view, a tap jolts the whole image and the table's camera onset
is the check: calibrated and on one clock, it lands in the IMU's frame a
few rows lower (its detection delay: the image must move a few pixels,
~1–3 ms after a hard tap), or at the next frame's top when the bump came at
the very end of a readout or in the ~3.5 ms blanking between frames, where
no row is exposed (the onset is then interpolated across the gap and can
read up to that much either way). A whole frame or more apart is a mistake:
`delay_us`, the clocks (`journalctl -u bear-mesh-time` on the Pi), or a
frame stamped a period off. A bump among frames whose fit had not settled
is flagged in the table.

With the camera filming the tap itself (a fist on a table, the camera not
on the IMU's mount), the image does not jolt and the table says so ("the
camera did not jolt with the IMU ..."): judge by eye in the filmstrip. Mind
the rolling shutter: the IMU's onset is an instant, which one ROW of a
frame was exposed at (the cyan line). Rows above it in that frame were
exposed before the knock, up to 33 ms before at the top. A fist in the top
rows of the cyan frame is still on its way down; it shows at contact in
the next frame. Compare the row where the fist is with the cyan row, not
only the frame numbers. In the first real recording (2026-11-22, 7 knocks,
the fist in the top third of the image) the IMU put bump 4 at frame 569
row 870, and the fist reached the table in frame 570, as the rows say it
should.

### The LED calibration (`delay_us`, `readout_us`)

`led_sync` switches an LED on a GPIO line at random instants (every
`period_s` 0.5 s plus up to `jitter_s` 0.05 s, which is wider than a frame,
so the edges land on every row rather than a few) and brackets each write
with realtime clock reads: the edge's stamp is their midpoint, and an edge
whose bracket is wider than `max_span_us` (50 µs) is marked imprecise and
left out. The rolling shutter catches each edge partway down a frame: rows
exposed before it are dark, rows after it lit, and the rows whose exposure
straddles it partly lit. `camera_led_calib` finds in each such frame the
row whose mid-exposure was the edge (a ramp fitted to the rows' linear
light against the frames before and after), and fits the edges' instants
against those rows: the slope is the row time (`readout_us` = |row time| ×
(H − 1); negative when the bottom row is read first), the value at the
middle row the delay. Rising and falling edges get their own intercepts and
the delay is their mean, which cancels a wrong gamma to first order; the
log shows both. On synthetic MJPEG frames from the simulated rolling
shutter (270 rows, and 1080 rows at the OV2710's 30.2 µs) it recovered the
delay within 20 µs and the row time within 1 %, for delays from −16 to
+40 ms. How well it does on the ELP is not known yet.

Wiring on a Pi 4:

```
GPIO17 (header pin 11) ── 330 Ω to 1 kΩ ── LED (anode → cathode) ── GND (pin 9)
```

A GPIO pin gives a few mA. For a brighter LED, switch it with a transistor:
an NPN with 1 kΩ from GPIO17 to its base and its emitter to GND, the LED
and its resistor from 5 V to the collector (or a logic-level MOSFET the same
way). An LED wired from 3.3 V to the pin lights with the pin low: set
`active_low: true`. Another line works too (`gpio_line:=`, the BCM number);
`gpio_chip` "" finds the 40-pin header's chip by its label
(`pinctrl-bcm2711` on a Pi 4, `pinctrl-rp1` on a Pi 5).

1. Aim the LED at a white card that fills the camera's view, or put a
   diffuser (paper) over the lens with the LED in front of it: the LED must
   change the light in many rows, and the scene must stay still. A dark
   room helps: mains lighting flickers at 100 or 120 Hz, which changes rows
   too.
2. Keep the exposure manual and short. The launch sets `exposure_us:=1000`
   (1 ms, about 33 rows at 1080p30), so an edge spans few rows and the
   exposure term is exact. Never 0: auto exposure reacts to the very light
   the LED changes. If the card is too dark at 1 ms, use a brighter LED or
   more gain (`controls`), not a longer exposure.
3. Run all three nodes on the host that owns the camera (the LED's instants
   and the frames' stamps must be on one clock), with no other process
   holding the camera (stop the `camera` service):
   ```bash
   ros2 launch bear_ptp_bringup camera_led_calib.launch.py \
       device:=/dev/v4l/by-path/<the camera's USB port>-video-index0 \
       csv_path:=/tmp/led_calib.csv
   ```
   On the Pi, from `bear_ptp_ros/docker`, with the CSV in the checkout (the
   container's `/tmp` is deleted with it when the run ends; this lands in
   `bear_ptp_ros/led_calib.csv` on the Pi, owned by root):
   ```bash
   docker compose run --rm bear_ptp ros2 launch bear_ptp_bringup camera_led_calib.launch.py \
       device:=/dev/v4l/by-path/<the camera's USB port>-video-index0 \
       csv_path:=/ws/bear_ptp_ros/led_calib.csv
   ```
4. Read the log, every 5 s. The node first waits until the camera node
   says its frame-period fit holds the true line (`FrameTiming.fit_settled`):
   max(`fit_window_s`, 2C) + 10 s after the camera opened or the fit
   restarted, C the camera's URB phase cycle ([the
   window](#what-the-drivers-timestamp-is-and-the-frame-period-fit)). That
   is 130 s for a 30 fps camera 22 ppm or more from its URB lock and about
   230 s at 12 ppm. Meanwhile the log and `/diagnostics` say "waiting for
   the camera's frame fit to settle (FrameTiming.fit_settled): it has run
   N s ..." and no numbers come out. From then on the result is valid from
   20 measured edges (about 10 s more; edges in the vertical blanking are
   skipped as "between frames"), so expect the first valid line two to
   four minutes after the start. If the fit restarts or stops holding
   (`fit_ready` or `fit_settled` drops, the index goes back: more than 30
   frames missing, a rate change, the camera reopened) everything measured
   is dropped and the wait begins again. A camera whose URB cycle is longer than `fit_window_s`
   (closer than about 11 ppm to the lock at 30 fps with 120 s) never
   settles, and the node keeps waiting: `uvc_camera: timing` names the
   `fit_window_s` that would hold it ("frame rate ... ppm from its USB URB
   lock ...; fit_window_s K would hold it, T s after a start"); set that in
   the `uvc_camera` section of camera.yaml and start again.
   The line says "Measured delay ... us: put delay_us: N in camera.yaml
   (uvc_camera) and restart it", how late or early the stamps are now,
   "readout ... us: put readout_us: N there too", the rising and falling
   delays, the fit's rms and R², and the skipped edges by reason. A large
   rms or a wide rising/falling split means a poor measurement: a moving
   card, too few lit rows, flicker.
5. Put `delay_us` and `readout_us` into the `uvc_camera` section of
   `src/bear_ptp_bringup/config/camera.yaml` (the installed copy is a link
   to it), then restart `uvc_camera`: every parameter is read once, at
   start, and `ros2 param set` is refused ("Trying to set a read-only
   parameter") rather than silently ignored. Run the calibration again: it
   should now report the stamps within tens of µs (`lag_us` near 0 on
   `/camera/alignment`).

Edges are skipped, and counted by reason in the log line, when they cannot
be measured: "between frames" (in the vertical blanking), "at the window
edge" (the camera's delay is near the reach of `max_lag_ms`, which is
`max_lag_ms` less a frame period and half the readout: ~100 ms at 150,
1080p30; raise `max_lag_ms` and keep `led_sync`'s `period_s` above twice
it), "no reference frame" (no steady frame either side: flicker, or again
a delay near the reach), "missing frame" (the frame that would show it
never came, or was left out as provisional), and others; the log adds a
hint for the most common reason. Frames FrameTiming marks `provisional`
are left out (`frames_provisional`): their place on the fit's grid, and so
their stamp, may still be found a period or more off. That includes every
frame within 1 s of a drop the driver's sequence did not show, so each
such drop costs the edges of about a second (about two with `led_sync`'s
defaults, skipped as "missing frame"); `fit_settled` stays true through
it, and what was measured before stays.
`camera_led_calib: calibration` on `/diagnostics` gives the result and the
counters, and also `frames_before_fit` and `edges_before_fit` (left out
while it waits), `frames_provisional`, `fit_settled` (the camera's
`fit_settled`, and `settle_s` run), `fit_ready`, `fit_run_s`, `settle_s`
and `fit_restarts` (a drop of `fit_ready` or `fit_settled`, the index going
back more than 1 s, or the clock stepping back); its message is WARN
"waiting for the camera's frame fit to settle (FrameTiming.fit_settled):
it has run N s since it (re)started; ..." until the fit has settled.
`settle_s` (0 by default) only adds a wait: with it set, the fit must also
have run that long since it (re)started.

On a Raspberry Pi 4 at 1080p, watch `decode_mean_ms` and `decode_dropped`
there. The node decodes the ~9 frames around each edge (~17 a second) on
one thread: ~6.2 ms a frame at `reduce` 1 and ~3.3 ms at `reduce` 2 on an
Apple M4, and a Pi 4 is likely 8–12× slower. If `decode_dropped` grows or
`decode_mean_ms` is above ~50 ms, set `reduce: 2` in camera.yaml (it
measures as well: simulated within 20 µs at 1, 2 and 4). Not yet measured
on the Pi: record the numbers here once it is.

One calibration holds for one camera, mode (size, rate and format) and host
(USB controller, kernel, `hwtimestamps`): measure each mode you use, on the
host that will run it, and again when any of those changes.

### The touch check (a touch sensor's edges against the frames)

A capacitive touch sensor (a TTP223 module: push-pull output, high while
touched) lights an LED that the camera films, and the same output goes to
a GPIO input that stamps every edge where it happens. Mounted on the rig
with the IMUs, a tap on the pad is a bump the IMUs feel, an LED the camera
sees and an edge with an exact stamp, all in one recording.
`camera_led_calib` measures the frames against these edges as it does
against `led_sync`'s. The sensor's own sensing delay (tens of ms on a
TTP223) comes before both the LED and the pin, so it drops out. There are
two places for the input:

- **The camera's Pi, GPIO27 (the default).** `gpio_edges` requests the
  line from the kernel with both edges and `EVENT_CLOCK_REALTIME` (GPIO
  uAPI v2, Linux 5.11+; plain `python3`, no libgpiod). The kernel stamps
  each edge on `CLOCK_REALTIME` in the GPIO interrupt, the clock the
  camera stamps its frames on, and queues it; the node reads the queue,
  makes one ON and one OFF per touch of it (`hold_us`, below) and
  publishes them on `/touch/edges` as stream `touch:0:27` (`clock` 5,
  `CLOCK_HOST`). Edges and frames are on one clock, as with `led_sync`, so
  the result is a `delay_us` measurement like the LED calibration's, made
  with the pad on the rig.
- **A Pico's GP27 (`gpio_edges:=false`).** The Pico (a mesh child, or the
  direct IMU) stamps every GP27 edge on its timer and sends it down the
  IMUs' own path as report 0x83 (131): `bear_ptp:<N>:131` on
  `/bear_ptp/samples` (clock 1 or 2) or `direct_imu:0:131` on
  `/direct_imu/samples` (clock 3, or 4 with `mesh_clock_port`). The lag is
  then end to end against the IMUs' clock: the camera's delay error plus
  the camera host's offset from the mesh, which the LED calibration cannot
  see.

`gpio_edges` publishes one `SensorSample` per edge: `header.stamp` = the
kernel's stamp to the nanosecond, `values` [level after the edge (1
touched, LED lit; 0 released), edge counter (the published edges', from 1;
with `hold_us` 0 the kernel's `line_seqno`)], `raw` [level, the counter's
low 16 bits as int16], `seq` = the counter, `lost` = events the kernel
dropped from a full queue so far (gaps in its `line_seqno`), `status` 0
(precise; 1 imprecise, below), `unit` "", `received` = when the node read
it (for an OFF, when its hold ended). It publishes from a thread of its
own, through a queue of 10000 edges: the reader only reads, filters and
queues, so a subscriber that stalls the reliable publisher (a bad Wi-Fi
link: on the first bench run edges were read 2.3 s late and 2247 of 2799
were lost from a 256-event kernel queue) no longer holds it up; a full
queue drops edges (`publish_dropped`, logged once, and a gap in the
counter). Its `/diagnostics` entry `gpio_edges: 27` counts the edges
published (`edges`, `filtered_on`, `filtered_off`, `imprecise_on`,
`imprecise_off`, `published`), the kernel's events (`raw_events`,
`rising`, `falling`, `glitches_suppressed`, `unpaired`, `lost`), how long
after the kernel's stamp they were read (`latency_*_us`, sub-ms; it does
not move the stamp) and how long they then waited to be published
(`publish_latency_*_us`, `publish_queue`, `publish_dropped`); silence is
OK, since edges are human paced. Leave `debounce_us` 0: with it the kernel
stamps an edge when its debounce period ends, so every edge goes out
imprecise (`status` 1) and `camera_led_calib` ignores it. In the tests the
node's edges, fed through a fake kernel, give `camera_led_calib` the
simulated camera's delay within 20 µs.

**A glitchy line (dips while held).** On the bench (2026-12-05) the
module's output was high while touched but dipped low for a few µs every
~2.4 ms (~410 Hz), and the kernel, which names an edge from the level its
threaded handler reads after the dip is over, reported almost every dip
as a *rising* event: one 4.6 s touch gave 1878 rising and 3 falling
events. `hold_us` (default 20000) handles it: the first kernel event of a
touch goes out as the ON, with its stamp; the events after it are glitches
(counted in `glitches_suppressed`, not published); the OFF goes out once
no event has come for `hold_us` and the line reads inactive, stamped with
the burst's last falling event, the release (within `hold_us` + 0.1 s of
it). A release with no closing falling event, or an ON after events the
kernel dropped, goes out imprecise (`status` 1), which `camera_led_calib`
ignores. A line still active after `hold_us` of quiet is a held touch: no
OFF. Touches of 18 ms come through; touches must be more than `hold_us`
apart. `hold_us` 0 publishes every kernel event as it comes.
`bear_ptp_camera.deglitch.collapse_recorded(edges, hold_us)` does the same
offline to a recording made without it (a list of (stamp ns, rising)).
To clean the line itself:

- a short common ground between the module and the Pi (GND next to the
  signal, pin 14 beside pin 13), not a long shared return;
- 100 nF across the module's supply (VCC to GND, at the module);
- drive a bright LED through a transistor (an NPN or a logic-level MOSFET,
  base or gate from OUT through ~1 kΩ) rather than straight from the
  module's output (the LED's current through the module is a likely
  source of the dips);
- optionally an RC at GPIO27 (1 kΩ in series, 10 nF to GND at the pin),
  which delays both edges by ~10 µs (roughly, not exactly, the same for
  ON and OFF: the pin's rising and falling thresholds differ).

**Wiring on the Pi.**

```
module VCC ── Pi 3V3 (pin 1 or 17; never 5 V: the Pi's GPIOs are not 5 V tolerant)
module GND ── Pi GND (pin 14) ── LED cathode
module OUT ── Pi GPIO27 (pin 13)
          └── 330 Ω to 1 kΩ ── LED anode
```

The module's own LED is too small and dim to film. As for the LED
calibration, aim the separate LED at a white card that fills the view, or
put it behind a paper diffuser over the lens. The edges must land on rows
spanning at least a quarter of the image. The line is requested with a
pull-down (`bias`), so an unconnected pin reads released; for a sensor
that is active low set `active_low: true` (the kernel then inverts levels
and edge ids, and `values[0]` 1 still means touched). In the container the
GPIO chip needs its device-cgroup rule (`docker/compose.yaml`, as for
`led_sync`). Another line: `gpio_line:=<BCM number>` and
`edge_stream:=touch:0:<that number>`.

**Running it.** On the Pi that owns the camera, with no other process
holding the camera (stop the `camera` service), from `bear_ptp_ros/docker`
(the CSV lands in `bear_ptp_ros/touch_calib.csv`, owned by root):

```bash
docker compose run --rm bear_ptp ros2 launch bear_ptp_bringup camera_touch_calib.launch.py \
    device:=/dev/v4l/by-path/<the camera's USB port>-video-index0 \
    csv_path:=/ws/bear_ptp_ros/touch_calib.csv
```

The launch starts `uvc_camera` (manual `exposure_us` 1000), `gpio_edges` on
`gpio_line` 27, and `camera_led_calib` with `edges_topic` `/touch/edges`,
`edge_stream` `touch:0:27` and `edges_qos_depth` 1000. `min_edges` stays
20 (a touch is two edges, so ten touches that measure), and the launch
argument changes it. For a Pico's edges instead, run the mesh bridge
(`mesh.launch.py` or `mesh_station.launch.py`) or `direct_imu` as usual
(on either host: the edges carry their own stamps) and pass
`gpio_edges:=false edges_topic:=/bear_ptp/samples edge_stream:=bear_ptp:2:131`
(or `edges_topic:=/direct_imu/samples edge_stream:=direct_imu:0:131`; the
firmware side is in the Bear_PTP README, "Touch edges on GP27": wiring to
GP27, pin 32, and the opt-in driver, e.g.
`-DBEAR_SENSORS_NODE2="mpu6050;touch"`). Samples of other streams on the
topic (the IMUs, 500+ a second) are counted (`other_streams` in
`/diagnostics`) and otherwise ignored.

1. Wait for "the camera's frame fit has settled" in the log, 130 s or more
   after the start. Edges before it are counted in `edges_before_fit` and
   left out.
2. Touch the pad and hold it 0.4 s or more, release, and pause 0.4 s or
   more. Repeat at an uneven pace, so the edges fall on different rows, and
   keep the hand out of the camera's view. Each edge must stand alone in
   its ±`max_lag_ms` window (150 ms) with steady light. An edge within
   2 × `max_lag_ms` (300 ms) of the one before spoils both (skipped as
   "unsteady light"). Such edges are counted in `edges_too_close`, and the
   log line says "N edges came within 300 ms (2 x max_lag_ms) of the edge
   before, which skips both as unsteady: hold each touch at least ~300 ms
   and pause as long between touches". A hand in view, or auto exposure,
   gives "unsteady light" and "poor fit" too.
3. Read the log every 5 s. With `gpio_edges`' edges (clock 5) and the
   frames (5) on one clock, the result line is the LED calibration's,
   with the `delay_us` advice, and `/camera/alignment` carries the lag with
   reference `touch:0:27`. With a Pico's edges on the mesh's clock (1 or
   2) the node says once, at info level, that this is the end-to-end
   check, and the line reads "End to end against the IMUs' clock: the
   camera's frames are stamped L us late (measured delay D us, delay_us
   now U)". It does **not** say to put D in `delay_us`: take `delay_us`
   from the LED calibration (or the Pi GPIO touch check). With that already
   in camera.yaml, the lag left here is the camera host's offset from the
   mesh plus the calibration's residual (`journalctl -u bear-mesh-time` on
   the camera's host shows "mesh − host", the same offset with the
   opposite sign: a host ahead of the mesh makes the lag positive). The row
   time and `readout_us` do not depend on the clock and are advised as in
   the LED calibration. `camera_led_calib: calibration` stays OK, with the
   message "end to end, frames +L us late against the edges' clock (the
   mesh's) ...". Its `clocks` value reads "edges 2, camera 5: the mesh's
   and its host's realtime clock: the lag is end to end, the camera's
   delay error plus that host's offset from the mesh".

**Recording with the IMUs.** To see how IMU samples line up with frames
in a recording, run `gpio_edges` alone next to the camera, on the camera's
Pi, and record `/touch/edges` with the camera and the IMUs:

```bash
docker compose run --rm bear_ptp ros2 launch bear_ptp_bringup touch_edges.launch.py
```

(`gpio_line:=` and `gpio_chip:=` as above; `gpio_chip:=fake` is a dry run
with no hardware.) Do not run it beside `camera_touch_calib.launch.py`,
which starts its own: the second finds the line busy and says who holds
it. Each tap is then a bump in the IMUs' |a|, an edge stamped on the
camera's clock, and the LED in the frames, so the review shows the
camera's host against the mesh (the edges and frames share a clock; the
IMUs are stamped on the mesh's) plus the IMUs' own response to the tap.

Edges from a direct IMU stamped through a mesh child of its own (clock 4,
`mesh_clock_port`) are on two clocks for certain, as in the tap test: a
warning once, WARN in `/diagnostics`, and the line says not to fold the
lag into `delay_us`. A direct IMU without a mesh clock (clock 3) on the
camera's host is the camera's own clock: the line is the LED calibration's,
with the `delay_us` advice, and differs from it only by the error of the
direct IMU's PING fit.

The edge counter in `values[1]` steps by one per edge. A bigger step means
edges that never arrived: for `gpio_edges` the kernel's queue
(`event_buffer`, 1024) was full or its publish queue overflowed; for a Pico the board dropped them on a
full queue, saw a glitch it did not send, or the radio lost them. These
are counted in `edges_lost` and added to the log line. A step back by
half the counter's range or more is a restarted board (or a restarted
`gpio_edges`) and is not counted. With `edge_stream` empty (`led_sync`)
the counter is not read. Neither `gpio_edges` nor the bridges WARN while
nobody touches the pad: the firmware announces the stream as self-paced
(`period_us` 0), so `direct_imu: report 0x83` reads "self-paced: no
samples in the last window", and a mesh node whose only streams are
self-paced reads "self-paced streams only".

The viewers mark the edges too. Record the camera with the edges' topic
and `camera_review` (`--edges`, default `auto`: every recorded stream with
report 131 or source `touch`, so `touch:0:27`; `led_sync:0:0` or any other
stream when named; `none`) draws each edge on the time plot in green
(solid on, dotted off), draws its row across the frame it falls on, lists
the edges in `edges.csv` with the rows they light partly, and goes edge to
edge with E / Shift+E or ] / [. It opens without an accelerometer when
there are edges. `live_plot` (`show_edges`; add `/touch/edges` to its
`inputs`) and `overlay` (`--no-edges` to leave them out) draw them as
vertical lines across the |a| panel.

How the three relate: the LED calibration (`led_sync`) gives `delay_us`
and `readout_us`, on one clock, to tens of µs. The touch check on the
Pi's GPIO27 measures the same on the same clock, from a pad on the rig.
On a Pico's GP27 it uses the same method against the IMUs' clock, so it
checks the whole chain: the camera's delay and the camera host's place on
the mesh. Its edge stamps add the interrupt's latency (µs), and on the
mesh its sync error (tens of µs). The tap test checks the same chain with
no extra hardware, but reads late by the camera's detection delay (a few
ms).

### The tap test (a check)

`camera_tap_calib` measures how late the camera's stamps are against an
IMU, end to end. Bolt the camera rigidly to the IMU (one plate, nothing that
flexes), point it at a still, textured scene, and tap the plate sharply a
few dozen times, a second or more apart. The IMU sees each tap as a spike
in |a|; the camera as a jolt in the image, measured in 32 horizontal bands,
each at its own rows' instant (from `readout_us`). A tap's lag is the
camera's onset minus the IMU's, and the median of the last 10 valid taps
goes out on `/camera/alignment` as `camera:<frame_id>` (> 0: the camera is
stamped late).

```bash
ros2 launch bear_ptp_bringup camera_tap_calib.launch.py \
    device:=/dev/v4l/by-path/<the camera's USB port>-video-index0 csv_path:=/tmp/taps.csv
```

On the Pi, as for the LED calibration, give the CSV a path in the checkout:
`docker compose run --rm bear_ptp ros2 launch bear_ptp_bringup
camera_tap_calib.launch.py device:=... csv_path:=/ws/bear_ptp_ros/taps.csv`
(`bear_ptp_ros/taps.csv` on the Pi; the container's `/tmp` goes with it).

**Wait for the settled line before tapping.** Taps count only once the
camera's frame fit has settled (`FrameTiming.fit_settled`): 130 s or more
after the launch starts the camera, with `fit_window_s` 120, about 230 s
for a 30 fps camera 12 ppm from its URB lock ([the
window](#what-the-drivers-timestamp-is-and-the-frame-period-fit)). Until
then the stamps may be up to 2 × 4000/m µs off, m the URB phases the
frames sample (2.7 ms at 30 fps; about 1.1–1.3 ms seen in simulation),
which a check good to a few ms can see. The node says so at start, and
logs "the camera's frame fit has settled, N s after it (re)started: taps
count from here": start tapping after that line
(a tap in the first half second or so after it, while the image's motion
history fills again, still goes out invalid as "camera samples begin inside
the window"). A tap before then is logged "NOT USED, waiting for the
camera's frame fit to settle ...", with what the fit still waits for; it is
published invalid, written to the CSV with the reason "waiting for the
camera's frame fit to settle (FrameTiming.fit_settled)", counted in
`taps_before_fit`, and never enters the median, and the frames of an
unsettled fit are not decoded (`frames_before_fit`). A tap counts only when
its whole window (±`max_lag_ms` of the IMU's onset) lies in one settled
stretch. When the fit restarts or stops holding (`fit_ready` or
`fit_settled` drops, the index or the stamps go back: more than 30 frames
missing, a rate change, the camera reopened) the node WARNs and the wait
begins again.

**Taps just before a restart are taken back.** The taps measured before a
restart were measured on a settled fit, but the frames just before a
restart can go out off without being provisional ([known
limits](#camera-known-limits): a falling frame rate, or a step in the
camera's frame timing), and a tap measured on them reads off by as much
(simulated on frames drifting 0.8 ms earlier each before a restart: +7.5 ms
for a true +23.5 ms). So at a restart the node takes out of the median
every valid tap whose window ended within 45 frame periods plus
0.5 s before the end of the settled stretch (2.0 s at 30 fps), logs a
warning naming them ("took N tap(s) out of the median (lag ..., IMU onset
...): ... within 2.0 s before the camera's frame fit restarted ..."), and
publishes the median again. A tap in that span measured once the restart
is known goes out invalid, with the reason "the camera's frame fit
restarted soon after the tap, and the frames just before a restart can be
off without being provisional" and its lag kept. Both count in
`taps_withdrawn`. A withdrawn tap's own AlignmentEstimate and CSV row went
out valid before the restart was known, and stay as they were. The taps
before that span stay in the median.

**Frames wait for their FrameTiming.** Images and FrameTimings come on
separate queues (images best effort, depth 10; FrameTimings reliable,
depth 100), so a busy executor or a resend can hold the FrameTimings back
behind their images. A frame waits for its own FrameTiming, and goes on
without one only once a later frame's has come: they come in the order
published, so its own was lost, and any restart of the fit before it is
known by then. It then counts only when its stamp lies in a settled
stretch, which ends 1 µs after the last frame whose FrameTiming said the
fit held. A frame for which neither came within 2 s of frames, or 240
waiting frames, is left out and counted in `timing_late`, with a warning
("a frame went without its FrameTiming: neither it nor a later frame's
came within 2.0 s of frames (or 240 frames) ...", repeated at most once
per 10 s) and a WARN; while no FrameTiming has come at all it counts in
`frames_before_fit` instead, and nothing is measured. A tap among such
frames goes out invalid for want of camera frames. As frames count only
in a settled stretch, the tap check never measures with `dejitter: false`,
nor for a camera whose URB cycle is longer than `fit_window_s`
("uvc_camera: timing" then names a `fit_window_s` that would hold it).

Every frame within 1 s of a drop the driver's sequence did not show goes
out provisional ([which frame is
which](#what-the-drivers-timestamp-is-and-the-frame-period-fit)) and is
left out, so a tap in the second after such a drop goes out invalid ("no
camera frames within +-100 ms of the tap", or near either end of that
second "camera frame missing at the onset" or "camera frames missing
..."); tap again.

The IMU node is started separately (`direct_imu.launch.py`, or the Pi's
default service). `inputs` (SensorSample topics) and `reference` (the IMU's
accelerometer stream: `direct_imu:0:1` by default, `bear_ptp:3:1` for node
3) choose it; with the IMU on the other host, the offset between the two
hosts' clocks is in the lag too. When the reference IMU's
`SensorSample.clock` is on the mesh and the camera's `FrameTiming.clock` is
`CLOCK_HOST` (5), the lag includes the offset between the camera host's
system clock and the mesh. How the node takes that depends on the IMU:

- clock 4, `direct_imu` with `mesh_clock_port` / `MESH_CLOCK_PORT`: two
  clocks for certain (that child's port cannot also steer the system
  clock). `camera_tap_calib` warns once, shows WARN in `/diagnostics`, and
  its median line says not to fold the lag into `delay_us`. Put the camera
  host's system clock on the mesh with `bear-mesh-time.service` and leave
  `MESH_CLOCK_PORT` empty.
- clock 1 or 2, a mesh child (`bear_ptp:3:1`): the camera host's clock is
  on the mesh too when `bear-mesh-time.service` runs there (tens of µs
  apart), which nothing in the messages tells. The node logs that once at
  info level, shows it in `clocks` in `/diagnostics` (OK), and its median
  line keeps the `delay_us` advice and adds "note that the IMU is stamped
  on clock N (the mesh's), the camera on clock 5 ...: the lag also
  includes how far that host's clock is from the mesh". `journalctl -u
  bear-mesh-time` on the camera's host shows that offset ("mesh − host").

With a short manual exposure (the launch's default `exposure_us` 2000) the
lag reads late by the camera's detection delay: the image must move a few
pixels before a band stands out of its noise. On synthetic frames its
median was between 0.5 and 4 ms for a 3-pixel jolt (single taps up to
6 ms) and over 2 ms more for a 1-pixel one, and the IMU's onset scatters by
up to a sample period (5 ms at 200 Hz). A row integrates its whole exposure
and is stamped at its middle, so under a long exposure a hard tap's onset
reads EARLY, by up to half the exposure, and a gentle one's later (the blur
weakens its change): at 30 ms on synthetic frames a 3-pixel ringing's onset
read 2.8–3.5 ms early (the lag 1.2–1.8 ms below the truth), a 1-pixel
one's 8–9 ms late. `camera_tap_calib` warns once, shows WARN in
`/diagnostics`, and drops the `delay_us` advice from its median log line
when the median FrameTiming exposure is over 5 ms or `exposure_known` is
false (auto exposure the camera does not report). So it catches gross
errors (no `delay_us`, the wrong mode's, a clock offset between hosts), and
the LED calibration is what measures `delay_us`. Without a `readout_us`
(FrameTiming carries 0 until the LED calibration has set it) it takes
0.9 × the frame period and warns.

Frames go missing when the decoder falls `DECODE_QUEUE` (60) frames
behind, on best-effort loss, as corrupt frames, and when FrameTiming marks
them `provisional` (their stamp may still be a period or more off): those
are left out before the decoder and counted (`provisional_skipped`), and
the next frame is compared with the last one decoded. The widest gap
between camera samples that is not a missing frame is 1.5 × period −
readout + readout / bands (about 20.9 ms at 30 fps with a 30 ms readout and
32 bands), `max_span_us` in `/diagnostics`. A wider gap anywhere between
the start of a tap's window (`max_lag_ms` before the IMU's onset) and the
camera's onset makes the tap invalid, "camera frame missing at the onset
(gap X ms)", even when the image looks still after the gap: a ringing
image passes back through where it rested, so motion that began in the
hole can read as still for a frame and then cross the threshold half a
cycle later. A window with such a gap and no onset reads "camera frames
missing within +-100 ms of the tap (gap X ms)", which, unlike "no camera
motion ...", does not count toward clearing the median.
`camera_tap_calib: taps` there also gives `provisional_skipped` and
`timing_late` (frames left out for want of their FrameTiming); the
camera's fit as the node sees it (`fit_settled`, `fit_ready`, `fit_run_s`,
how long it has run since it (re)started, and `fit_restarts`),
`frames_before_fit`, `taps_before_fit` and `taps_withdrawn` (`taps` counts
only the taps measured; `valid_taps` still counts a withdrawn one);
`exposure_us_p50` (the median of the last 90 FrameTimings),
`exposure_known`, `camera_clock`, `imu_clock` and `clocks` (what the two
mean for the lag; "-" until both are heard), `csv_rows` and `csv_error`. It
WARNs while the fit has not settled ("waiting for the camera's frame fit to
settle (FrameTiming.fit_settled): it has run N s since it (re)started; ...;
taps until then are NOT USED (it settles 130 s or more after uvc_camera
starts or its fit restarts, with its default fit_window_s 120)", or
"waiting for the camera's FrameTiming" while none has come), for 10 s after
a frame was left out for want of its FrameTiming ("frames left out for want
of their FrameTiming (timing_late N): FrameTimings over 2.0 s late, or
stopped"), for an IMU on clock 4 against the camera's 5, a long or unknown
exposure, and "csv given up (...)". The CSV has a row per tap, with `exposure_us` (empty when
unknown) and `exposure_known` (1/0) as its last two columns; a write that
fails (a full disk, a removed stick) is logged once and ends the file, not
the node.

### Camera parameters

`src/bear_ptp_bringup/config/camera.yaml` sets every one, with a comment
on what it does; the yaml uses the defaults below. The launch files lay
their arguments on top: `device` (all four camera launches); `exposure_us`
(default 1000, manual), `gpio_line` and `csv_path`
(`camera_led_calib.launch.py`); `exposure_us` (default 1000, manual),
`gpio_edges` (default true: start `gpio_edges`), `gpio_line` (27),
`edge_stream` (default `touch:0:27`), `edges_topic` (default
`/touch/edges`), `min_edges` (20) and `csv_path`, and `edges_qos_depth`
1000 fixed (`camera_touch_calib.launch.py`); `gpio_line` (27) and, when
given, `gpio_chip` (`touch_edges.launch.py`); `exposure_us` (default 2000, manual;
0 = auto, not recommended), `inputs`, `reference`, `inputs_reliable` and
`csv_path` (`camera_tap_calib.launch.py`).

Every parameter of every node here is read once, at start, and declared
read-only: `ros2 param set` is refused ("Trying to set a read-only
parameter") rather than accepted and ignored. Edit camera.yaml or the
launch arguments and restart the node.

| Node | Parameter | Default | Effect |
|---|---|---|---|
| `uvc_camera` | `device` | `""` | camera path (`/dev/v4l/by-path/...` or `by-id`); empty = the first capture device offering `pixel_format`; `fake` = a synthetic camera |
| | `width`, `height`, `fps`, `pixel_format` | 1920, 1080, 30.0, `MJPG` | the mode; the driver picks its nearest and the node warns when it differs. MJPG is passed through; YUYV is 6–9 fps at HD on the ELP |
| | `buffers` | 4 | driver buffers, 1–32; with fewer than 4 none may be free when a frame starts, and uvcvideo drops that frame |
| | `exposure_us` | 0.0 | exposure time, µs, in the camera's 100 µs steps; 0 = auto exposure (Aperture Priority on the ELP) |
| | `dynamic_framerate` | false | `exposure_dynamic_framerate`: let auto exposure lower the frame rate |
| | `controls` | `[]` | further V4L2 controls, `"key=value"` (either kernel's name, or a number), set last |
| | `delay_us` | 0.0 | the camera's delay from the middle row's readout to the de-jittered driver stamp, from `camera_led_calib`; may be negative; 0 = not calibrated |
| | `readout_us` | 0.0 | first to last row's readout, from `camera_led_calib`; published in FrameTiming for row stamps; 0 = unknown |
| | `exposure_poll_hz` | 5.0 | how often auto exposure is read back; a value counts as current for max(2 polls, 0.5 s); 0 = only when the camera opens (`exposure_known` false under auto exposure) |
| | `dejitter` | true | stamp from the frame-period fit; false = each frame's own driver stamp |
| | `fit_window_s`, `fit_min_frames`, `fit_early_reset_us` | 120.0, 30, 1000 | the fit's window, its slope taken over 4 windows: holds the stamps once one URB phase cycle fits in it, and is settled (`fit_settled`) max(window, 2 cycles) + 10 s after a start (see [the window](#what-the-drivers-timestamp-is-and-the-frame-period-fit)); frames (spanning 1 s, or the whole window if shorter) before it is used (`fit_ready`); frames this early, twice in a row, restart it; so does a single frame this much more than 4000/m + 500 µs early: for the grid point the driver's sequence gives, or (placed by time) for the grid point after the latest with no skip to move back into, or, within 1 s of an unseen drop or skip, for its grid point on the line from before it |
| | `frame_id` | `camera` | `header.frame_id` of every image, CameraInfo and FrameTiming |
| | `image_topic`, `camera_info_topic`, `timing_topic` | `/camera/image_raw`, `/camera/camera_info`, `/camera/frame_timing` | the compressed image goes on `image_topic` + `/compressed` |
| | `publish_compressed`, `publish_raw` | true, false | publish the MJPEG; also decode every frame to a `sensor_msgs/Image` |
| | `insert_dht` | true | add the JPEG standard's Huffman tables to frames that leave them out |
| | `camera_info_path` | `""` | camera_calibration yaml for CameraInfo; empty = uncalibrated |
| | `image_qos_depth`, `image_reliable` | 2, true | images and CameraInfo; false = best effort |
| | `timing_qos_depth`, `timing_reliable` | 100, true | FrameTiming |
| | `retry_s` | 2.0 | seconds between attempts to open the camera |
| `led_sync` | `gpio_chip` | `""` | empty = the Pi's header chip found by label; `/dev/gpiochipN`; `fake` = no hardware |
| | `gpio_line`, `active_low` | 17, false | the LED's line (BCM number on a Pi: 17 = pin 11); true when it lights with the pin low |
| | `period_s`, `jitter_s` | 0.5, 0.05 | an edge every `period_s` + uniform(0, `jitter_s`) |
| | `max_span_us` | 50 | edges whose clock bracket is wider go out imprecise (`status` 1) |
| | `topic`, `frame_id`, `qos_depth`, `reliable` | `/led_sync/edges`, `led_sync`, 100, true | the edges' SensorSamples |
| | `seed` | 0 | seed of the random intervals; 0 = a new one each run |
| `gpio_edges` | `gpio_chip` | `""` | as `led_sync`'s: empty = the header chip by label; `/dev/gpiochipN`; `fake` = no hardware (no edges) |
| | `gpio_line`, `active_low` | 27, false | the touch sensor's line (BCM number: 27 = pin 13); true when it is active (touched) low: levels and edge ids are then inverted by the kernel |
| | `bias` | `pull_down` | the pin's pull: `pull_down`, `pull_up`, `disabled`, `as_is` (left as it is) |
| | `debounce_us` | 0 | kernel debounce; > 0 stamps each edge when the period ends, so every edge goes out imprecise (`status` 1) |
| | `hold_us` | 20000 | deglitch: one ON per touch (stamp of its first kernel event) and one OFF (stamp of its last falling event), sent once no event came for `hold_us` and the line reads inactive; the events between are counted (`glitches_suppressed`), not published; 0 = every kernel event, raw |
| | `event_buffer` | 1024 | events the kernel queues before it drops the oldest (0 = its default, 16; 1024 is its maximum); drops are counted in `lost` (and with `hold_us` 0 show as gaps in the counter) |
| | `topic`, `frame_id`, `source`, `report`, `label` | `/touch/edges`, `touch`, `touch`, -1, `Touch` | the edges' SensorSamples, stream `<source>:0:<report>`; `report` -1 = `gpio_line` |
| | `qos_depth`, `reliable` | 100, true | the edges' publisher |
| `camera_led_calib` | `image_topic`, `timing_topic`, `edges_topic`, `alignment_topic` | `/camera/image_raw`, `/camera/frame_timing`, `/led_sync/edges`, `/camera/alignment` | inputs (images best effort, the rest reliable) and the result |
| | `edge_stream` | `""` | the edges' stream on `edges_topic`, `<source>:<node>:<report>` (`bear_ptp:2:131`: node 2's touch edges); other streams there are counted (`other_streams`) and ignored, and `values[1]` is read as the edge counter (`edges_lost`); `""` = every sample on `edges_topic` is an edge (`led_sync`) |
| | `edges_qos_depth` | 100 | queue depth of the reliable edges subscription; 1000 for `/bear_ptp/samples`, which carries the IMUs too |
| | `reduce`, `gamma` | 1, 2.2 | JPEG decode scale (1, 2, 4, 8; use 2 on a Pi 4 if `decode_dropped` grows); the encoding exponent undone before rows are compared |
| | `min_edges` | 20 | measured edges (after the fit has settled) before the result is valid |
| | `max_lag_ms` | 150.0 | frames this close to an edge (by stamp + `delay_us`) are searched for it; the true delay must be within `max_lag_ms` − frame period − readout/2 (~100 ms at 150, 1080p30); edges past it are skipped "at the window edge" |
| | `min_contrast`, `reject_sigma` | 0.05, 4.0 | rows the LED changes less (relative to the best row) are left out; outliers beyond this many robust sigmas |
| | `report_period_s`, `ring_s` | 5.0, 2.0 | seconds between results; seconds of frames kept for late edges |
| | `settle_s` | 0.0 | an extra wait: frames and edges count once `FrameTiming.fit_settled` is true and the camera's fit has also run this long since it (re)started (`index` × `period_us`); 0 = as soon as it has settled. `fit_ready` or `fit_settled` dropping, or the index going back, drops what was measured |
| | `csv_path` | `""` | one line per measured edge |
| `camera_tap_calib` | `image_topic`, `timing_topic`, `alignment_topic` | as above | |
| | `inputs`, `reference`, `inputs_reliable` | `[/direct_imu/samples]`, `direct_imu:0:1`, true | SensorSample topics, the IMU's accelerometer stream among them, and their subscription reliability |
| | `threshold`, `z_threshold` | 2.0, 6.0 | a tap is \|a\| this far (m/s²) from its running median; the camera moved when a band's change is this many robust sigmas above its own level |
| | `bands`, `reduce` | 32, 4 | horizontal bands per frame; decode scale (every frame is decoded) |
| | `max_lag_ms` | 100.0 | the camera's onset is searched for this far either side of the IMU's |
| | `median_n`, `median_min` | 10, 5 | taps in the median; valid taps before it is valid |
| | `readout_us` | 0.0 | readout when FrameTiming has none; 0 = 0.9 × the frame period, with a warning |
| | `csv_path` | `""` | one row per tap, the frames' median `exposure_us` and `exposure_known` last; a failed write ends the file, not the node |

### Camera: known limits

- **Not run on hardware.** As of 2026-11-11 nothing in `bear_ptp_camera`
  has run against a real camera, GPIO chip or LED, on any host. The V4L2 and
  GPIO structures and ioctl numbers were checked against the kernel's v6.6
  uapi headers (built with clang), not against a running kernel; in the
  tests, which ran on macOS, every ioctl, the camera, the GPIO line and the
  LED are fakes. Every timing number in this section that does not come
  from a datasheet or the kernel's source is simulated. The ELP's
  `delay_us` is not known: until it is measured the stamps are off by the
  camera's whole delay. It could be about −16 ms at 1080p30 (a bridge chip
  that sends rows as they are read sends the first packet before the
  middle row is read) or positive (one that encodes the whole frame before
  sending it, at least the 16 ms from the middle row to the last).
- **Rolling shutter.** One stamp per frame, the middle row's; at 1080p30
  the top and bottom rows are ~16 ms either side of it, and a moving scene
  is skewed. Stamp rows with `readout_us`.
- **Auto exposure** moves the stamps by half of every exposure change, up to
  a poll late, and the ELP may not report its auto exposure at all
  ([Exposure](#exposure)). Use manual exposure for anything that is timed.
- **USB bandwidth.** One 1080p30 MJPEG stream can reserve about half of a
  USB 2.0 bus's isochronous bandwidth, and all four Raspberry Pi 4 ports
  share one USB 2.0 hub. When there is not enough, starting the stream
  fails with ENOSPC and the node says why; frames the driver drops show as
  skipped frames in FrameTiming and `/diagnostics`.
- **hwtimestamps.** A `delay_us` holds only for the `hwtimestamps` setting
  it was measured with; the node warns when it is on.
- **A camera near a URB lock.** One within (4000/m) / `fit_window_s` ppm of
  a URB lock (11 ppm at 30 fps with 120 s; `urb_lock_ppm` in the timing
  diagnostics) keeps a wander of up to (4000/m) × (1 − `fit_window_s` / C),
  and up to about 4000/m (1.33 ms at 30 fps) closer still. The FrameTiming
  residuals do not show it: they are measured against the wandering line.
  `FrameTiming.fit_settled` never comes, so `camera_led_calib` and
  `camera_tap_calib` keep waiting, and `uvc_camera: timing` WARNs with the
  cycle C, the wander bound (`urb_wander_us`) and the `fit_window_s` that
  would hold it. Raise `fit_window_s` to at least the cycle; the fit then
  settles 10 s after twice the cycle.
- **Frames whose place is still open.** By the driver's sequence a frame
  delivered late keeps its own index and stamp, but one 3/4 of a period or
  more late goes out `provisional`, because only the frames after it tell
  a late frame from one after a drop the sequence did not count (a frame
  the camera never sent, or one lost whole on the bus). After such a drop
  the 7 frames before the 8th confirms it go out provisional on a grid
  point a whole number of periods too early, and every frame for 1 s after
  it goes out provisional too, because latency of whole periods would look
  the same until it ended: 38, 68 and 128 provisional frames per drop at
  30, 60 and 120 fps (simulated; placed by time, the same per skip). A
  consumer that skips provisional frames loses that second:
  `camera_led_calib` its edges, `camera_tap_calib` a tap in it (invalid,
  "no camera frames" or "camera frames missing"). The flag also costs such
  a consumer the exact stamps of frames that were merely late.
  `late_frames` can miss a few frames (one left in place as possibly held
  back before a drop; simulated: 7 in all over 25 long runs with drops and
  stalls); those went out provisional too. The ~24 ms a stall can hold
  back, on which telling the two apart rests, comes from uvcvideo's source
  (5 URBs of 32 microframes), not a measurement on the Pi or the PC.
- **Frames that go out off and not provisional.** Skipping provisional
  frames is not enough on its own. In both cases below the fit restarts
  only after such frames went out, so `fit_ready` and `fit_settled` drop
  only then: a consumer that drops what it measured when they do, as
  `camera_led_calib` does, is clear of those frames, but one that uses each
  frame as it comes is not, whatever flags it checks. `camera_tap_calib`
  takes the taps whose window ended within 45 frame periods plus 0.5 s
  (2.0 s at 30 fps) before a restart out of its median (`taps_withdrawn`),
  but their single-tap AlignmentEstimate and CSV row, published before the
  restart was known, stay valid.
  - While the frame rate falls (auto exposure in the dark with
    `dynamic_framerate`), frames go out further and further early, with
    `fit_settled` still true, until the fit restarts at the new period.
    Those 3/4 of a period or more late are provisional, but the ones less
    late are not, and their stamps can be tens of ms off. Simulated for a
    30 fps camera slowing to 29.5, 29, 28 and 25 fps: by sequence the fit
    restarted 41, 27, 20 and 16 frames after the fall, with 39, 20, 9 and 3
    such frames over 1 ms off, the worst 24.2 ms; placed by time 41, 80, 24
    and 64 frames after, with 40, 26, 11 and 4 such frames, the worst
    29.9 ms. The 80 frames (2.7 s) by time at 29 fps are longer than
    `camera_tap_calib`'s 2.0 s look-back, so a tap on the first of them can
    stay in its median. Keep `dynamic_framerate` off (the default) and the
    exposure manual wherever the stamps matter.
  - A lasting step of 0.5–0.75 of a period in the camera's frame timing
    (one frame stretched, the rest on the new phase) looks the same for 15
    frames: they go out that much early on their old grid points, the less
    late of them not provisional, until the fit restarts (simulated at 30
    and 120 fps: 3–14 such frames over 1 ms off).
- **Restarts that cost the settled fit, but no stamp.** Each restart leaves
  the stamps not de-jittered for a second and `fit_settled` false for
  130 s or more.
  - Latency of over half a period for 15 frames (125 ms at 120 fps)
    restarts the fit as a fallen frame rate, "15 frames late or after a
    gap: the frame rate changed (now about N us)", by sequence and by time
    alike. Simulated at 120 fps with bursts of 0.5–0.75 of a period: every
    burst that lasted 200 ms restarted it and none of 70–120 ms (in an
    earlier sweep at half a period, 79 of 204 bursts of 70, 100 or 200 ms,
    about the 200 ms third of them); none at 60 fps or slower, in bursts up
    to 200 ms. The frames keep their places and stamps. Telling latency
    from a falling rate by the lateness growing was tried and left out: at
    120 fps the URB sawtooth spreads the frames over about half a period
    and hides slow growth, and a fall of a percent or two then passed for
    unseen drops again and again (simulated: 120 to 119 fps, 32 false drops
    in 30 s and no restart).
  - Latency that comes to whole periods is taken for an unseen drop at 60
    and 120 fps ([which frame is
    which](#what-the-drivers-timestamp-is-and-the-frame-period-fit)); its
    frames go out provisional, and the fit restarts when it ends.
  - Under a crystal drifting 20 ppm or more in 10 minutes, a settled line
    can sit 0.3–0.9 ms above the frames of the lowest URB phase for a
    while, and at 60 fps an unseen drop in such a stretch is not confirmed:
    15 late frames restart the fit instead (simulated with drops placed in
    those stretches: 91 of 96; with drops at random times under the same
    drift: 0 of 1512). Its frames stay provisional until then. At 120 fps
    such a drop is confirmed up to 7 frames late, at 30 fps as usual.
- **Placement by time.** A camera that ends its frames without an EOF bit
  is counted twice per frame by uvcvideo before f078966ca1fb ("media:
  uvcvideo: Fix sequence number when no EOF": in 6.12.97, 6.6.145,
  6.1.183 and 5.15.216, and Raspberry Pi's 6.12 kernels from 6.12.97; not
  in its rpi-6.6.y, 6.6.78; [the
  table](#what-the-drivers-timestamp-is-and-the-frame-period-fit)). The
  node then places frames by time for the stream, with a lasting WARN
  ("the driver's frame sequence counted more frames than came ...",
  `index_source` "time", `sequence_ahead` in `uvc_camera: timing`), and a
  frame delivered nearly a period late goes out an index too high and up
  to a period late (provisional), the next frame repeating its index.
  Latency of 3/4 of a period or more that outlasts 8 frames is taken for
  skips: its frames go out provisional for 1 s after a skip leaves the
  last 8 frames, and the fit restarts when it ends; a latency that takes
  longer than that second to fade out could still walk the line down (not
  seen in simulation). Whether the ELP sets the EOF bit is not checked:
  the WARN is how to tell. `uname -r` names the kernel, but a
  distribution kernel may carry the fix as a backport.
- **An empty frame shifts the next one's sequence and stamp.** Before
  2f24ac8dd879 ("media: uvcvideo: Fix buffer sequence in frame gaps": in
  6.12.97, 6.6.145, 6.1.178 and 5.15.212, and Raspberry Pi's 6.12 kernels
  from 6.12.97; not in its rpi-6.6.y, 6.6.78), a frame that follows an
  empty, header-only one carries that frame's sequence and timestamp: it
  goes out on its grid point, a period early for its image, not
  provisional, and the sequence gap shows after it. Neither the sequence
  nor the frame times show it, so nothing in `/diagnostics` does: check
  the kernel's release (`uname -r`) or, for a distribution kernel, its
  changelog or source for the fix. Whether the ELP sends empty frames is
  not known.
- **The calibrations wait for a settled fit.** `camera_led_calib` and
  `camera_tap_calib` measure only frames of a settled fit, so neither
  measures with `dejitter: false`, without FrameTiming, or for a camera
  whose URB cycle is longer than `fit_window_s` (raise it as above).
- **The camera's clock is the host's system clock.** A direct IMU stamped
  through a mesh child of its own (`mesh_clock_port`) is on another clock;
  use `bear-mesh-time.service` on a camera host
  ([Camera](#camera-uvc-on-the-same-clock)).
- **The touch check on a Pico is not a `delay_us` calibration.** Against
  edges on the mesh's clock the lag includes the camera host's offset from
  the mesh, which moves with that host's clock discipline; folding it into
  `delay_us` would hold only while the offset stays. Take `delay_us` from
  the LED calibration (or the touch check on the camera Pi's GPIO27, on the
  camera's clock) and use the Pico's touch check to see what is left. Both
  need human-paced touches held and paused 2 × `max_lag_ms` or more, and
  have not run on hardware yet (2026-12-05).
- **A constant delay is assumed.** If the camera does not take the same time
  for every frame (it buffers some and not others), no single `delay_us`
  fits; the LED calibration's rms shows it.

## Clock behaviour and known limits

On real boards, so far only the mesh side has run: on 2026-10-12 the mesh
bridge, the stitcher and the live plot ran on Linux against a real master
and node 3 (node 3 synced within ±40 µs of the master, 127 samples/s, no
backward stamps). The direct IMU firmware and node, the step re-seeding,
the two-host setup and the chrony/PTP setup above have run only against
the simulator (on macOS, and the simulator and tests on Linux too). The
Raspberry Pi's Docker setup has not run yet. The camera package has not
run on real hardware at all ([Camera: known
limits](#camera-known-limits)). On the Pi, check the direct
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

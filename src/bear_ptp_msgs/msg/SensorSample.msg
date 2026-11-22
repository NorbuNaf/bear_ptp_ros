# One sensor sample, stamped with the instant it was ACQUIRED, on the shared clock.
#
# header.stamp is acquisition time in Unix time: on the mesh's clock for a
# mesh child (CLOCK_MESH_*) and for a direct device mapped through a mesh
# child (CLOCK_MESH_FIT), otherwise on the system realtime clock of the host
# that owns the device (CLOCK_HOST_FIT). It is never the time the bytes
# arrived: that is `received`, the receiving host's clock, kept for latency
# diagnostics only.
std_msgs/Header header

# Where the sample came from.
string source            # "bear_ptp" for the nRF24 mesh, "direct_imu" for a USB-attached Pico
uint8 node               # mesh node id; 0 for a directly attached device
uint16 addr              # RF24Mesh logical address (0 when not on the mesh)
uint8 report             # sensor report id (SH-2 id for the BNO085, 0x80/0x81 for the MPU6050)
string label             # what the device announced, e.g. "MPU6050 accel"

# The measurement, converted to SI units (REP-103) where the unit is known:
# g -> m/s^2, deg/s -> rad/s, uT -> T. Unitless values (quaternions) pass through.
string unit
float64[] values

# The words exactly as the sensor sent them, and how the device said to scale
# them: raw[i] * raw_scale is in raw_unit.
int16[] raw
float64 raw_scale
string raw_unit

# Stream health.
uint32 seq               # device sequence number (mesh frames wrap at 65536)
uint32 lost              # running count of samples the device never sent
uint8 status             # sensor status byte (BNO085: accuracy in the low 2 bits)

# How the stamp was obtained.
uint8 CLOCK_UNKNOWN = 0
uint8 CLOCK_MESH_SYNCED = 1     # mesh child with a clock fit
uint8 CLOCK_MESH_CONVERGED = 2  # mesh child whose fit has converged
uint8 CLOCK_HOST_FIT = 3        # device clock mapped by the host from PING round trips
uint8 CLOCK_MESH_FIT = 4        # as CLOCK_HOST_FIT, then onto the mesh's clock through a mesh child on the same host
uint8 CLOCK_HOST = 5            # stamped on the owning host's realtime clock directly: a kernel timestamp (camera frames) or a clock read at the instant (LED edges)
uint8 clock

# Host system time when the first byte of this sample's line arrived (diagnostic).
builtin_interfaces/Time received

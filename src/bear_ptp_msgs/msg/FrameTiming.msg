# How one camera frame's stamp was made. Published with every frame, with the
# same header as its image, so the timing can be checked (and the camera's
# delay calibrated) without decoding a single image.
#
# header.stamp is the instant the frame's MIDDLE row was mid-exposure, on the
# system realtime clock of the host that owns the camera (clock CLOCK_HOST):
# the clock a direct IMU on that host stamps on, unless the IMU has a mesh
# child of its own (direct_imu's mesh_clock_port, MESH_CLOCK_PORT). That IMU
# stamps on CLOCK_MESH_FIT and leaves the system clock alone, so its samples
# and these frames are apart by the host's offset from the mesh (1.37 ms
# over Wi-Fi with chrony, in the README), which the LED calibration cannot
# see. On a camera host put the system clock on the mesh with
# bear-mesh-time.service instead.
#
#   stamp = fitted_stamp - delay_us - exposure_us / 2
#
# A rolling shutter reads its rows one after another, so row r (0 = the first
# row read out, normally the top) was mid-exposure at
#
#   stamp + (r - (height - 1) / 2) * readout_us / (height - 1)
#
# when readout_us is known (non-zero).
#
# Within one stream the stamps are strictly increasing: a stamp that would
# not be later than the previous frame's (the clock offsets are rounded to
# the microsecond per frame) goes out 1 us after it ("stamps_bumped" in
# "uvc_camera: timing"), unless it is a period or more earlier, which only
# a step of the system clock does ("stamp_steps_back"; the stamp formula
# above then holds to that move). So no two frames of a stream in a row
# share a stamp, and a stamp pairs one image, CameraInfo and FrameTiming.
std_msgs/Header header

uint32 sequence            # the driver's frame counter (V4L2 buffer sequence)
# Frame number on the period fit's grid since it (re)started, skipped frames
# included (camera_led_calib takes index * period_us as how long the fit has
# run). It follows the driver's sequence: uvcvideo counts every frame the
# camera sends, also one it had no buffer for, so a frame delivered a period
# or more late keeps its own index and its fitted_stamp is its own grid
# point. A frame the camera never sent is not counted; the frames after it
# come a period late for their grid points. A USB stall holds back at most
# ~24 ms of frames, so once 8 of them in a row (timing.DROP_CONFIRM_FRAMES,
# and at least 50 ms of frames) are late steadily and by whole periods (the
# least late at least that many periods less 4000/m + 500 us, what the URB
# phase wrap can take off; once the fit is settled, for a run that could be
# latency, within ~24 ms: at 60 and 120 fps, less only 250 us), the index
# moves on past the drop, which counts as skipped. Until then they go out
# provisional, on a grid point too early. A frame held back just short of
# whole periods right before the drop keeps its place (one that, moved on,
# would sit below the line and every frame after it). A run less late than
# that is latency, not a drop: its frames stay on their own grid points,
# provisional only when 3/4 of a period or more late. Latency that comes to
# whole periods with the URB sawtooth cannot be told from a drop (simulated
# on a settled fit: at 120 fps from 0.8 of a period, at 60 fps from 0.95,
# never at 30 fps), so every frame within 1 s of an unseen drop goes out
# provisional, and the fit restarts when such latency ends. Before uvcvideo's
# fix 2f24ac8dd879 ("media: uvcvideo: Fix buffer sequence in frame gaps"; in
# the stable releases 6.12.97, 6.6.145, 6.1.178 and 5.15.212, and Raspberry
# Pi's rpi-6.12.y from 6.12.97, not its rpi-6.6.y at 6.6.78), a frame that
# follows an empty one carries that frame's sequence and timestamp and goes
# out a period early, unseen. Only when the sequence counts more frames than
# come -- uvcvideo before f078966ca1fb ("media: uvcvideo: Fix sequence number
# when no EOF"; in 6.12.97, 6.6.145, 6.1.183 and 5.15.216, and rpi-6.12.y
# from 6.12.97, not rpi-6.6.y) with a camera that sets no EOF bit -- are
# frames placed by time instead: one delivered over 3/4 of a period late
# takes the next grid point, provisional, and "uvc_camera: timing" warns
# (index_source "time", sequence_ahead). uname -r names the kernel; a
# distribution kernel may carry either fix as a backport.
uint32 index
# Running count of frames that never arrived: gaps in the sequence (frames
# the driver had no buffer for, or damaged ones uvc_camera did not publish)
# and drops the sequence did not count (see index).
uint32 skipped
uint32 width
uint32 height

# The driver's timestamp of this frame, mapped onto the realtime clock. For
# uvcvideo: when the host processed the frame's first USB packet, unless the
# driver's hwtimestamps option is on, in which case it is derived from the
# camera's own clock (PTS/SCR).
builtin_interfaces/Time kernel_stamp
# kernel_stamp after the frame-period fit, which removes USB and scheduling
# jitter by following the lower envelope of a line through the frames' times.
# Equal to kernel_stamp while the fit is not ready, or when dejitter is off.
builtin_interfaces/Time fitted_stamp
# The fit is ready (and dejitter on): fitted_stamp follows the lower
# envelope. camera_led_calib and camera_tap_calib take a drop of it for a
# restart of the fit.
bool fit_ready
# The fit holds the stamps on the true line (and dejitter on): fit_ready, and
# for the last 10 s of frames in a row (timing.SETTLE_CONFIRM_S)
# timing.urb_wander has said 0 us of wander -- one URB phase cycle fits the
# fit window, and the fit's slope has spanned a window and two cycles -- or,
# for a frame period that samples no URB lock, the slope has spanned the
# window. Until then fitted_stamp may still be up to 2 * 4000/m us off that
# line (2.7 ms at 30 fps; about 1.1-1.3 ms seen in simulation), and a camera
# whose cycle is longer than the window never gets here (it wanders by up to
# 4000/m us; the diagnostics name a window that holds it). False again when
# the fit restarts, or the verdict stops holding. "uvc_camera: timing" WARNs
# "settling" exactly while fit_ready is true and this is false.
# camera_led_calib and camera_tap_calib measure only frames (and LED edges or
# taps) of a settled fit. It is not a promise for every frame: while the
# frame rate falls, or for the frames after a lasting step of over half a
# period in the camera's frame timing, frames go out off with this still
# true, and it drops only at the restart that follows. It stays true
# through the second of provisional frames after an unseen drop (see
# provisional): the line is not in doubt then, and both calibration nodes
# drop what they measured when this drops.
bool fit_settled
# This frame's index, and so its fitted_stamp, may still be found wrong by
# the frames after it (whatever fit_ready says). With the driver's sequence
# (uvc_camera always has it): the frame came at least 3/4 of a period after
# its grid point, and it is still open whether it was delivered late (the
# usual case: then index and stamp are exact) or the camera dropped frames
# the sequence did not count (then it went out that many indices too low
# and periods too early, counted in late_frames); or it came within 1 s
# (timing.DROP_PROBATION_US) of an unseen drop, when latency of whole
# periods would look the same until it ended. Placed by time instead: a
# gap is among the last 8 frames, so the frame may yet move back into it
# (index too high, stamp up to that many periods late), or a skip left
# them less than 1 s before. With dejitter off the stamp is the driver's
# own and only the index may be wrong. camera_led_calib and
# camera_tap_calib skip these. Skipping them is not all a consumer that
# needs every stamp right must do: frames less than 3/4 of a period late
# while the frame rate falls, or after a lasting step in the camera's frame
# timing, go out off and not provisional until the fit restarts.
# camera_led_calib drops what it measured when fit_ready or fit_settled
# drops, which clears those too; camera_tap_calib takes the taps of the
# last ~2 s before a restart out of its median.
bool provisional
float64 fit_residual_us    # kernel_stamp - fitted_stamp: this frame's delivery delay above the fitted line (>= 0)
float64 period_us          # frame period the fit holds (the nominal one until ready)

float64 delay_us           # pipeline delay subtracted: middle row read out -> fitted_stamp (parameter delay_us)
float64 exposure_us        # exposure time; half of it is subtracted
# false when exposure_us is a guess: the camera does not report it, or (auto
# exposure) it was not read back within max(2 / exposure_poll_hz, 0.5 s),
# which is always the case with exposure_poll_hz 0.
bool exposure_known
float64 readout_us         # first to last row's readout span (parameter readout_us; 0 = unknown)

# Realtime clock when the frame was dequeued (diagnostic: received - stamp is
# the whole exposure-to-host latency).
builtin_interfaces/Time received
uint8 clock                # a SensorSample.CLOCK_* constant: CLOCK_HOST

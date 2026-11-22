"""A rolling-shutter camera simulator: frames whose every row's exposure instant is known.

The calibrations measure a camera's delay from what its rows saw: an LED
switched at known instants lights the rows that were exposing at that
moment, a tap shakes the rows exposing while the camera moved. To test
them, and to dry-run the whole pipeline without a camera (device "fake"),
this module renders frames from a model whose truth is exact:

  - frame k's MIDDLE row is mid-exposure at frame_time_us(k) =
    first_frame_us + k * period_us (the instant the stamp convention puts
    in header.stamp);
  - row r (0 = first read out) is mid-exposure row_time_us() =
    readout_us / (height - 1) later per row, so at
    frame_time_us(k) + (r - (height - 1) / 2) * row_time_us(); with
    flip_rows (an upside-down sensor) the bottom image row is read first;
  - each row integrates light over [t_r - E/2, t_r + E/2] (E =
    exposure_us): the scene, lit by `ambient`, plus the LED's light
    led_gain times the fraction of that window it was on (fraction_on,
    an exact integral over its edges), all in LINEAR light, 0..1 full
    scale;
  - shift(t_us), if given, is the image's horizontal displacement in
    pixels at instant t_us (content moves right as it grows). Each row is
    displaced by its own instant's value (the rolling-shutter skew),
    sub-pixel by linear interpolation along the row, and blurred by
    averaging several instants across its exposure when the image moves
    by more than a fraction of a pixel within it. The scene wraps
    horizontally.

render() then adds seeded Gaussian noise (std `noise`, linear full scale),
gamma-encodes (255 * light ** (1 / gamma), the inverse of
jpeg.linearize) and rounds to uint8; jpeg() compresses that like the ELP's
MJPEG (YCbCr 4:2:2, restart markers, standard Huffman tables). Everything
is vectorised: a 640x480 frame renders in about 2 ms on an M4 (3 ms
while it moves), 1920x1080 in 12-35 ms.

Times are integer or float microseconds on whatever clock the caller
uses. Internally they are kept relative to first_frame_us, so a
realtime-clock origin (~1.8e15 us, where a float64 resolves only 0.25 us)
costs no precision in the row times or the LED integral.

No ROS; numpy only (Pillow for jpeg(), through the jpeg module).
"""

import math

import numpy as np

from . import jpeg

_SEED_MASK = (1 << 64) - 1
# A second, fixed word in the seed of the default scene, so the scene and
# a frame's noise (seeded by the frame number) never share a stream.
_SCENE_STREAM = 0x5CE7E


def _edge_lists(edges):
    """(times, levels) of LED edges [(t_us, on), ...], checked to be sorted."""
    times, levels = [], []
    for t_us, on in edges:
        if times and t_us < times[-1]:
            raise ValueError("LED edges must be sorted by time (%r after %r)" % (t_us, times[-1]))
        times.append(t_us)
        levels.append(bool(on))
    return times, levels


def fraction_on(edges, t0_us, t1_us):
    """Fraction of [t0_us, t1_us] the LED was on, exactly.

    edges: (t_us, on) pairs sorted by time; the LED takes level `on` at
    t_us and keeps it until the next edge. Before the first edge it is in
    the opposite state (a first edge that turns it on means it was off
    until then); with no edges at all it is off. For an empty interval
    (t0 == t1) this is the level at that instant (1.0 or 0.0), an edge at
    exactly that instant counting as already taken. Integer stamps are
    integrated exactly; the result is a float."""
    if t1_us < t0_us:
        raise ValueError("interval ends before it starts: [%r, %r]" % (t0_us, t1_us))
    times, levels = _edge_lists(edges)
    state = (not levels[0]) if levels else False
    if t1_us == t0_us:
        for t_us, level in zip(times, levels):
            if t_us > t0_us:
                break
            state = level
        return 1.0 if state else 0.0
    on, since = 0, t0_us
    for t_us, level in zip(times, levels):
        if t_us <= t0_us:
            state = level
            continue
        if t_us >= t1_us:
            break
        if state:
            on += t_us - since
        since, state = t_us, level
    if state:
        on += t1_us - since
    return on / (t1_us - t0_us)


def texture(width, height, seed=0, scale_px=None):
    """A smooth random reflectance map (height, width), float32 in 0.05..0.95.

    White noise low-pass filtered by a Gaussian of `scale_px` pixels (default:
    1/60 of the shorter side, at least 2 px) in the frequency domain, so it is
    periodic in both directions (a horizontal shift wraps without a seam) and
    has structure along rows and columns alike: a displacement of a pixel or
    two changes every band of rows, which is what the tap calibration
    looks for, and the structure survives a decode at reduce 4."""
    width, height = int(width), int(height)
    if scale_px is None:
        scale_px = max(2.0, min(width, height) / 60.0)
    rng = np.random.default_rng([int(seed) & _SEED_MASK, _SCENE_STREAM])
    white = rng.standard_normal((height, width))
    ky = np.fft.fftfreq(height)[:, None]
    kx = np.fft.rfftfreq(width)[None, :]
    # A Gaussian of sigma s pixels has the spectrum exp(-2 pi^2 s^2 k^2), k in cycles/px.
    gain = np.exp(-2.0 * (math.pi * float(scale_px)) ** 2 * (kx ** 2 + ky ** 2))
    smooth = np.fft.irfft2(np.fft.rfft2(white) * gain, s=(height, width))
    spread = smooth.std()
    smooth = (smooth - smooth.mean()) / (spread if spread > 0 else 1.0)
    return np.clip(0.5 + 0.2 * smooth, 0.05, 0.95).astype(np.float32)


class RollingShutterCamera:
    """Frames of a rolling-shutter camera, every row's exposure window known
    (the model is in the module docstring).

    width, height    image size, pixels
    period_us        frame period
    readout_us       first row's to last row's mid-exposure (0: a global shutter)
    exposure_us      each row's exposure time E (0: an instant)
    first_frame_us   frame 0's middle row mid-exposure; the time origin
    scene            (height, width) reflectance 0..1; default texture(seed)
    led_edges        sorted (t_us, on) pairs; more can be added (add_led_edge)
    led_gain         the LED's light on a row exposed while it is on, linear
    ambient          the scene's illumination, linear
    shift            callable t_us -> horizontal displacement, pixels (or None)
    gamma            the encoding's exponent (jpeg.linearize undoes it)
    noise            std of the added noise, linear light, full scale = 1
    seed             the scene's and the noise's seed; frame k's noise
                     depends only on (seed, k), never on the call order
    flip_rows        the bottom image row is read out first
    blur_samples     most instants averaged across an exposure for motion blur

    The attributes may be changed between frames (exposure_us for an auto
    exposure, shift for a new motion), except first_frame_us, which the LED
    edges are indexed against; led edges through set_led_edges /
    add_led_edge.
    """

    def __init__(self, width=320, height=240, period_us=33333.0, readout_us=30000.0,
                 exposure_us=1000.0, first_frame_us=0, scene=None, led_edges=None,
                 led_gain=0.6, ambient=0.3, shift=None, gamma=2.2, noise=0.01, seed=0,
                 flip_rows=False, blur_samples=8):
        self.width, self.height = int(width), int(height)
        if self.width < 1 or self.height < 1:
            raise ValueError("image size must be at least 1x1")
        self.period_us = float(period_us)
        if not self.period_us > 0:
            raise ValueError("period_us must be > 0")
        self.readout_us = float(readout_us)
        self.exposure_us = float(exposure_us)
        if self.readout_us < 0 or self.exposure_us < 0:
            raise ValueError("readout_us and exposure_us must be >= 0")
        self._origin = first_frame_us
        self.led_gain = float(led_gain)
        self.ambient = float(ambient)
        self.shift = shift
        self.gamma = float(gamma)
        if not self.gamma > 0:
            raise ValueError("gamma must be > 0")
        self.noise = float(noise)
        if self.noise < 0:
            raise ValueError("noise must be >= 0")
        self.seed = int(seed)
        self.flip_rows = bool(flip_rows)
        self.blur_samples = max(1, int(blur_samples))
        if scene is None:
            self.scene = texture(self.width, self.height, self.seed)
        else:
            self.scene = np.array(scene, dtype=np.float32)
            if self.scene.shape != (self.height, self.width):
                raise ValueError("scene must be (height, width) = (%d, %d), not %s" % (
                    self.height, self.width, self.scene.shape))
        self._rows = np.arange(self.height)
        self.set_led_edges(led_edges or ())

    # -- the truth --------------------------------------------------------------

    @property
    def first_frame_us(self):
        return self._origin

    def frame_time_us(self, k):
        """TRUE mid-exposure instant of frame k's middle row (float us)."""
        return self.first_frame_us + k * self.period_us

    def row_time_us(self):
        """Mid-exposure of one row to the next in readout order, us."""
        return self.readout_us / (self.height - 1) if self.height > 1 else 0.0

    def _row_offsets_us(self):
        """Each IMAGE row's mid-exposure relative to the middle row's, us."""
        order = np.arange(self.height, dtype=np.float64)
        if self.flip_rows:
            order = order[::-1]
        return (order - (self.height - 1) / 2.0) * self.row_time_us()

    def _row_rel_us(self, k):
        """Each image row's mid-exposure relative to first_frame_us."""
        return k * self.period_us + self._row_offsets_us()

    def row_times_us(self, k):
        """TRUE mid-exposure instant of every image row of frame k, float64 (height,)."""
        return self.first_frame_us + self._row_rel_us(k)

    # -- the LED ----------------------------------------------------------------

    @property
    def led_edges(self):
        return list(zip(self._edge_times, self._edge_levels))

    def set_led_edges(self, edges):
        """Replace the LED's edges: sorted (t_us, on) pairs."""
        self._edge_times, self._edge_levels = _edge_lists(edges)
        self._index_edges()

    def add_led_edge(self, t_us, on):
        """One more edge, no earlier than the last (as a GPIO line produces them)."""
        if self._edge_times and t_us < self._edge_times[-1]:
            raise ValueError("LED edge at %r is before the last one (%r)" % (
                t_us, self._edge_times[-1]))
        self._edge_times.append(t_us)
        self._edge_levels.append(bool(on))
        self._index_edges()

    def _index_edges(self):
        """The edges relative to first_frame_us (exact for integer stamps,
        whatever their size), and the LED's cumulative on-time at each, so a
        window's on-time is a difference of two lookups."""
        origin = self._origin
        self._edge_rel = np.array([float(t - origin) for t in self._edge_times], dtype=np.float64)
        self._edge_on = np.array(self._edge_levels, dtype=np.float64)
        self._before = 0.0 if not self._edge_levels else float(not self._edge_levels[0])
        on_spans = np.diff(self._edge_rel) * self._edge_on[:-1]
        self._edge_cum = np.concatenate(([0.0], np.cumsum(on_spans)))

    def _level_at(self, t_rel):
        i = np.searchsorted(self._edge_rel, t_rel, side="right") - 1
        return np.where(i >= 0, self._edge_on[np.maximum(i, 0)], self._before)

    def _on_time_until(self, t_rel):
        """On-time from the first edge to t_rel (negative before it)."""
        i = np.searchsorted(self._edge_rel, t_rel, side="right") - 1
        j = np.maximum(i, 0)
        after = self._edge_cum[j] + (t_rel - self._edge_rel[j]) * self._edge_on[j]
        return np.where(i >= 0, after, (t_rel - self._edge_rel[0]) * self._before)

    def led_fraction(self, k):
        """Fraction of each image row's exposure the LED was on, float64 (height,)."""
        mid = self._row_rel_us(k)
        if not self._edge_times:
            return np.zeros(self.height)
        if self.exposure_us <= 0:
            return self._level_at(mid)
        half = self.exposure_us / 2.0
        on = self._on_time_until(mid + half) - self._on_time_until(mid - half)
        return np.clip(on / self.exposure_us, 0.0, 1.0)

    # -- motion -----------------------------------------------------------------

    def _displacement(self, t_us):
        """shift() at each instant of the array t_us. Tries one vectorised
        call first; a shift written for scalars (an `if` on t) falls back to
        one call per instant."""
        try:
            d = np.asarray(self.shift(t_us), dtype=np.float64)
            return np.array(np.broadcast_to(d, t_us.shape))
        except (TypeError, ValueError):
            flat = [float(self.shift(float(t))) for t in t_us.ravel()]
            return np.array(flat, dtype=np.float64).reshape(t_us.shape)

    def _moved_scene(self, k):
        """The scene as each row saw it: displaced by shift() at the row's
        instants, averaged across the exposure."""
        mid = self.row_times_us(k)
        exposure = self.exposure_us
        samples = self.blur_samples if exposure > 0 else 1
        offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * exposure
        d = self._displacement(mid[None, :] + offsets[:, None])
        travel = float((d.max(axis=0) - d.min(axis=0)).max())
        if travel < 0.05:
            # Still within the exposure (to a twentieth of a pixel): one
            # instant does, at a fraction of the cost.
            d = self._displacement(mid[None, :])
        elif samples > 1:
            # Enough instants to step at most half a pixel, up to blur_samples.
            needed = min(samples, max(2, int(math.ceil(2.0 * travel))))
            if needed < samples:
                offsets = ((np.arange(needed) + 0.5) / needed - 0.5) * exposure
                d = self._displacement(mid[None, :] + offsets[:, None])
        width = self.width
        windows = self._scene_windows()
        out = np.zeros((self.height, width), dtype=np.float32)
        for row_shift in d:
            # Image column x shows the scene at x - d: scene columns
            # x + floor(-d) and the next (wrapping), weighted by the fractional
            # part. Within one row both are a contiguous window of the doubled
            # scene starting at floor(-d) mod width.
            source = -row_shift
            whole = np.floor(source)
            frac = (source - whole).astype(np.float32)[:, None]
            start = whole.astype(np.int64) % width
            v0 = windows[self._rows, start]
            v1 = windows[self._rows, start + 1]
            out += v0 + frac * (v1 - v0)
        if len(d) > 1:
            out *= np.float32(1.0 / len(d))
        return out

    def _scene_windows(self):
        """Every width-wide window of each scene row repeated twice,
        (height, width + 1, width), a strided view of one copy: row r's
        window at s is that row rolled left by s. Built per frame (a copy
        of the scene, well under a millisecond at 640x480), so a scene
        changed in place is never stale."""
        doubled = np.concatenate((self.scene, self.scene), axis=1)
        return np.lib.stride_tricks.as_strided(
            doubled, shape=(self.height, self.width + 1, self.width),
            strides=(doubled.strides[0], doubled.strides[1], doubled.strides[1]),
            writeable=False)

    # -- frames -----------------------------------------------------------------

    def light(self, k):
        """Frame k's linear light before noise and gamma, float32 (height, width).
        Not clipped: what the sensor integrated, in full-scale units."""
        scene = self.scene if self.shift is None else self._moved_scene(k)
        out = scene * np.float32(self.ambient)
        led = self.led_fraction(k)
        if self.led_gain and led.any():
            out += (self.led_gain * led).astype(np.float32)[:, None]
        return out

    def render(self, k):
        """Frame k as the camera's 8-bit output: uint8 (height, width)."""
        light = self.light(k)
        if self.noise > 0:
            rng = np.random.default_rng([self.seed & _SEED_MASK, int(k) & _SEED_MASK])
            light += rng.standard_normal(light.shape, dtype=np.float32) * np.float32(self.noise)
        np.clip(light, 0.0, 1.0, out=light)
        encoded = np.power(light, np.float32(1.0 / self.gamma), dtype=np.float32)
        encoded *= np.float32(255.0)
        encoded += np.float32(0.5)
        return encoded.astype(np.uint8)

    def jpeg(self, k, quality=90, color=True):
        """Frame k as an MJPEG frame (bytes). color=True: YCbCr 4:2:2 with a
        restart marker every MCU row, the ELP's format (the gray image in all
        three channels, so the luminance is the rendered image); False: a
        smaller single-component JPEG."""
        gray = self.render(k)
        if color:
            return jpeg.encode_rgb(np.repeat(gray[:, :, None], 3, axis=2), quality=quality,
                                   subsampling="4:2:2", restart_rows=1)
        return jpeg.encode_gray(gray, quality=quality)

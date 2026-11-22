"""MJPEG frames: the missing Huffman tables, and decoding for the calibrations.

A UVC camera's MJPEG frame is a JPEG with one quirk: many cameras leave out
the DHT (Define Huffman Table) segment, because Motion-JPEG (the AVI1
convention) says a frame without one uses the example tables of the JPEG
standard, Annex K.3. libjpeg-turbo (behind Pillow and OpenCV) knows the
convention and decodes such a frame anyway; other decoders (a browser
showing the topic, hardware decoders, a plain libjpeg) refuse it. The
camera node therefore inserts the standard tables when they are missing
(ensure_dht): about 420 bytes, only on frames that need it, and the image
data is untouched.

The tables are written out below exactly as Annex K.3 prints them (the
BITS and HUFFVAL lists of the four tables) and packed into one DHT segment
at import, rather than pasted as an opaque hex string, so each can be read
against the standard (and the tests compare them with the tables libjpeg
itself writes).

Decoding is only for the calibration tools (the camera node passes MJPEG
through and never decodes): decode_gray gives the luminance as float32
(or as libjpeg's own uint8, for a caller that looks the values up in a
table), optionally scaled down by libjpeg itself while decoding (Pillow's
draft mode: the inverse DCT runs at 1/2, 1/4 or 1/8 size). The Huffman decoding
still runs at full cost, so scaling saves less than one might hope
(measured on an M4 for a 1080p 4:2:2 frame of ~280 KB: full gray ~2.6 ms,
1/4 ~1.9 ms; a Raspberry Pi 4 is roughly 8-12x slower). Each decoded row
at reduce n averages n sensor rows, i.e. n row times of a rolling shutter.

Pillow is imported inside the functions that need it, so the camera node
(which only calls is_jpeg / ensure_dht) runs where Pillow is not installed.
No ROS here.
"""

import io

import numpy as np

# Marker codes (the byte after 0xFF).
SOI = 0xD8   # start of image
EOI = 0xD9   # end of image
SOS = 0xDA   # start of scan: entropy-coded data follows its header
DHT = 0xC4   # define Huffman tables
DRI = 0xDD   # define restart interval
TEM = 0x01   # temporary private use, no length
RST0 = 0xD0  # RST0..RST7: restart markers inside the entropy-coded data, no length
RST7 = 0xD7

# Annex K.3: (table class, table id, BITS, HUFFVAL). Class 0 = DC, 1 = AC;
# id 0 = luminance (Y), 1 = chrominance (Cb, Cr). BITS[i] = how many codes
# are i + 1 bits long; HUFFVAL = the symbols in code order. A DC symbol is a
# magnitude category (0..11); an AC symbol is (zero run << 4) | size, with
# 0x00 = end of block and 0xF0 = sixteen zeros.
#
# Table K.3: luminance DC differences.
DC_LUMINANCE_BITS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
DC_LUMINANCE_VALUES = tuple(range(12))
# Table K.4: chrominance DC differences.
DC_CHROMINANCE_BITS = (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
DC_CHROMINANCE_VALUES = tuple(range(12))
# Table K.5: luminance AC coefficients.
AC_LUMINANCE_BITS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D)
AC_LUMINANCE_VALUES = (
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)
# Table K.6: chrominance AC coefficients.
AC_CHROMINANCE_BITS = (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77)
AC_CHROMINANCE_VALUES = (
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
    0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
    0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
    0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)

STANDARD_TABLES = (
    (0, 0, DC_LUMINANCE_BITS, DC_LUMINANCE_VALUES),
    (1, 0, AC_LUMINANCE_BITS, AC_LUMINANCE_VALUES),
    (0, 1, DC_CHROMINANCE_BITS, DC_CHROMINANCE_VALUES),
    (1, 1, AC_CHROMINANCE_BITS, AC_CHROMINANCE_VALUES),
)

# Restart markers that UVC MJPEG streams carry (the ELP's OV2710 bridge puts
# one after every MCU row) are only possible from Pillow 10.2 on; older
# Pillows ignore the option and write none.
RESTART_ROWS_OPTION = "restart_marker_rows"

SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


def dht_segment(tables):
    """One DHT marker segment (FF C4, length, then per table: class << 4 | id,
    the 16 BITS counts, the HUFFVAL symbols) holding all of `tables`
    ((class, id, bits, values) tuples). A single segment may define several
    tables (ITU-T T.81 B.2.4.2), which keeps the insertion one splice."""
    body = bytearray()
    for table_class, table_id, bits, values in tables:
        if len(bits) != 16 or sum(bits) != len(values):
            raise ValueError("Huffman table %d/%d: BITS must be 16 counts summing to "
                             "the number of values" % (table_class, table_id))
        body.append((table_class << 4) | table_id)
        body.extend(bits)
        body.extend(values)
    length = len(body) + 2   # the length field counts itself
    if length > 0xFFFF:
        raise ValueError("DHT segment too long: %d bytes" % length)
    return bytes((0xFF, DHT, length >> 8, length & 0xFF)) + bytes(body)


# The four Annex K.3 tables in one segment (420 bytes): what a Motion-JPEG
# frame without a DHT is defined to use.
STANDARD_DHT = dht_segment(STANDARD_TABLES)


def is_jpeg(data):
    """Whether `data` (any bytes-like object) starts with a JPEG SOI marker."""
    return len(data) >= 2 and data[0] == 0xFF and data[1] == SOI


def segments(data):
    """The marker segments of a JPEG's header, from SOI to the first SOS.

    Yields (marker, start, end) for each: marker is the code after 0xFF,
    data[start:end] is the whole segment (fill bytes before the marker,
    the marker, and for all but the standalone markers its length field
    and payload). The walk follows ITU-T T.81 B.1.1: any marker may be
    preceded by fill bytes 0xFF; SOI, EOI, RST0..RST7 and TEM stand alone;
    every other marker is followed by a big-endian length that counts
    itself but not the marker. It stops after SOS (entropy-coded data
    follows, where a 0xFF is a stuffed byte or a restart marker, not a
    segment), at EOI, and silently at anything malformed or truncated, so
    a corrupt frame yields fewer segments rather than raising. Nothing is
    copied: bytes, bytearray and memoryview all work."""
    n = len(data)
    if not is_jpeg(data):
        return
    yield SOI, 0, 2
    i = 2
    while i < n:
        if data[i] != 0xFF:
            return                      # not a marker where one must be
        j = i
        while j < n and data[j] == 0xFF:
            j += 1                      # fill bytes
        if j >= n:
            return
        marker = data[j]
        if marker == 0x00 or marker == SOI:
            return                      # a stuffed byte or a second SOI: not a header
        if marker == TEM or RST0 <= marker <= RST7:
            yield marker, i, j + 1
            i = j + 1
            continue
        if marker == EOI:
            yield marker, i, j + 1
            return
        if j + 2 >= n:
            return
        length = (data[j + 1] << 8) | data[j + 2]
        end = j + 1 + length
        if length < 2 or end > n:
            return
        yield marker, i, end
        if marker == SOS:
            return
        i = end


def has_dht(data):
    """Whether the frame defines Huffman tables before its first scan."""
    return any(marker == DHT for marker, _, _ in segments(data))


def ensure_dht(data):
    """`data` with the standard Huffman tables inserted right before SOS
    when it has no DHT segment (bytes); otherwise `data` itself, the same
    object, uncopied. A frame that is not a JPEG, or whose header is
    truncated before SOS, is returned unchanged too: there is nowhere
    sensible to put the tables, and the caller decides what a corrupt
    frame is worth. A frame defining only some tables (none seen from UVC
    cameras) is left as it is."""
    sos = None
    for marker, start, _ in segments(data):
        if marker == DHT:
            return data
        if marker == SOS:
            sos = start
    if sos is None:
        return data
    return b"".join((data[:sos], STANDARD_DHT, data[sos:]))


def strip_dht(data):
    """`data` without its DHT segments (bytes): a frame as a camera that
    omits the tables would send it. For tests and the synthetic camera.
    Returns `data` unchanged when it has no complete header up to SOS."""
    parts, last, sos_end = [], 0, None
    for marker, start, end in segments(data):
        if marker == DHT:
            parts.append(data[last:start])
            last = end
        if marker == SOS:
            sos_end = end
    if sos_end is None:
        return data
    parts.append(data[last:])
    return b"".join(parts)


def _open(data):
    """A Pillow image of the frame, header parsed, pixels not yet decoded."""
    if not is_jpeg(data):
        raise ValueError("not a JPEG (no SOI marker)")
    from PIL import Image   # lazily: the camera node never decodes
    return Image.open(io.BytesIO(ensure_dht(bytes(data))))


def decode_gray(data, reduce=1, dtype=np.float32):
    """The frame's luminance as float32 (H // reduce, W // reduce), 0..255.

    reduce 2, 4 or 8 asks libjpeg to scale while decoding (Pillow's draft
    mode): each output pixel is the mean of a reduce x reduce block, which
    for a rolling shutter means each output row spans `reduce` row times.
    libjpeg rounds the scaled size up (a partial last block), so the output
    is cropped to whole blocks: output row i is full-resolution rows
    i*reduce .. i*reduce + reduce - 1, centred at i*reduce + (reduce-1)/2.
    A colour (YCbCr) frame is decoded straight to its Y channel, skipping
    the colour conversion.

    dtype np.uint8 returns libjpeg's own 8-bit values instead, without the
    float32 copy (4 bytes a pixel, ~0.8 ms for a 1080p frame on an M4), for
    a caller that maps them through a 256-entry table anyway (the LED
    calibration's linearisation). It may then be a read-only view of
    Pillow's buffer. When this module averages the blocks itself (draft
    did not scale) the means are rounded to the nearest integer, which is
    what libjpeg's scaled inverse DCT does too.

    Raises ValueError for data that is not a JPEG, a reduce other than
    1, 2, 4, 8 or a dtype other than float32 and uint8, and OSError
    (Pillow's) for a corrupt or truncated frame."""
    reduce = int(reduce)
    if reduce not in (1, 2, 4, 8):
        raise ValueError("reduce must be 1, 2, 4 or 8 (libjpeg's scales), not %r" % reduce)
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.uint8):
        raise ValueError("dtype must be float32 or uint8, not %s" % dtype)
    image = _open(data)
    width, height = image.size
    out_w, out_h = width // reduce, height // reduce
    if out_w < 1 or out_h < 1:
        raise ValueError("a %dx%d frame has no whole %dx%d block" % (
            width, height, reduce, reduce))
    image.draft("L", (out_w, out_h))
    image.load()
    scaled = image.size != (width, height)
    if image.mode != "L":
        image = image.convert("L")      # e.g. a CMYK JPEG, which draft leaves alone
    average = reduce > 1 and not scaled
    gray = np.asarray(image, dtype=np.float32 if average else dtype)
    if average:
        # draft did not scale (a Pillow that cannot, or a frame it will not
        # scale): average the blocks ourselves, which is what libjpeg's
        # scaled inverse DCT approximates.
        block = gray[:out_h * reduce, :out_w * reduce]
        gray = block.reshape(out_h, reduce, out_w, reduce).mean(axis=(1, 3), dtype=np.float32)
        if dtype == np.uint8:
            # Means of 0..255 values stay in 0..255: + 0.5 and truncation round them.
            gray = (gray + np.float32(0.5)).astype(np.uint8)
    return np.ascontiguousarray(gray[:out_h, :out_w])


def decode_rgb(data):
    """The frame as uint8 RGB (H, W, 3). Raises as decode_gray."""
    image = _open(data)
    image.load()
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def _encode(image, quality, restart_rows, **options):
    quality = int(quality)
    if not 1 <= quality <= 100:
        raise ValueError("quality must be 1..100, not %d" % quality)
    restart_rows = int(restart_rows)
    if restart_rows < 0:
        raise ValueError("restart_rows must be >= 0")
    if restart_rows:
        options[RESTART_ROWS_OPTION] = restart_rows
    out = io.BytesIO()
    # optimize=False: libjpeg then codes with the Annex K.3 tables, as an
    # MJPEG camera does (and as STANDARD_DHT assumes).
    image.save(out, "JPEG", quality=quality, optimize=False, progressive=False, **options)
    return out.getvalue()


def _image(img, channels):
    from PIL import Image
    array = np.asarray(img)
    if array.dtype != np.uint8:
        raise TypeError("expected a uint8 image, got %s" % array.dtype)
    if channels == 1 and array.ndim != 2:
        raise ValueError("expected a gray image (H, W), got shape %s" % (array.shape,))
    if channels == 3 and (array.ndim != 3 or array.shape[2] != 3):
        raise ValueError("expected an RGB image (H, W, 3), got shape %s" % (array.shape,))
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("empty image")
    return Image.fromarray(np.ascontiguousarray(array))


def encode_gray(img_uint8, quality=90, restart_rows=0):
    """A single-component (grayscale) baseline JPEG of a uint8 (H, W) image,
    with the standard Huffman tables. restart_rows > 0 puts a restart
    marker every that many MCU rows (8 pixel rows) where Pillow supports
    it (10.2 and later; older ones write none)."""
    return _encode(_image(img_uint8, 1), quality, restart_rows)


def encode_rgb(img_uint8, quality=90, subsampling="4:2:2", restart_rows=0):
    """A YCbCr baseline JPEG of a uint8 (H, W, 3) RGB image, with the
    standard Huffman tables. The default 4:2:2 chroma subsampling is what
    the ELP's MJPEG uses (an MCU is 16x8 pixels); restart_rows as in
    encode_gray."""
    if subsampling not in SUBSAMPLING:
        raise ValueError("subsampling must be one of %s" % ", ".join(SUBSAMPLING))
    return _encode(_image(img_uint8, 3), quality, restart_rows,
                   subsampling=SUBSAMPLING[subsampling])


def linearize(gray, gamma=2.2):
    """Encoded 0..255 values -> linear light 0..1, as float32: (x / 255) ** gamma.

    A camera's output is gamma-encoded (roughly the inverse of this curve),
    so the mean of a row that saw the LED for half its exposure is not
    halfway between its off and on values until it is undone. The pure
    power law is an approximation of whatever curve the camera applies;
    the LED calibration's rising and falling edges are biased in opposite
    directions by any mismatch, and averaging the two cancels most of it.
    Values outside 0..255 (decoder ringing) are clipped first."""
    gamma = float(gamma)
    if not gamma > 0:
        raise ValueError("gamma must be > 0")
    x = np.clip(np.asarray(gray, dtype=np.float32), 0.0, 255.0)
    x *= np.float32(1.0 / 255.0)
    return np.power(x, np.float32(gamma), dtype=np.float32)

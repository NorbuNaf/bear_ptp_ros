"""MJPEG fix-ups and decoding without ROS: the standard Huffman tables, the
header walk, DHT insertion, scaled decoding, encoding, linearisation."""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from bear_ptp_camera import jpeg
from bear_ptp_camera.synth import texture

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def picture(height=120, width=160, seed=3):
    """A uint8 test image: a smooth texture with a few sharp edges, so the
    JPEG has busy blocks and flat ones."""
    img = texture(width, height, seed) * 255.0
    img[height // 4:height // 4 + 5, :] = 250.0
    img[:, width // 3:width // 3 + 3] = 10.0
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def colour_picture(height=120, width=160):
    gray = picture(height, width).astype(np.float32)
    rgb = np.stack([gray, 255.0 - gray, np.roll(gray, 17, axis=1)], axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def pillow_decode(data):
    """Pixels as Pillow decodes the stream itself (no ensure_dht on the way)."""
    import io

    from PIL import Image
    image = Image.open(io.BytesIO(bytes(data)))
    image.load()
    return np.asarray(image)


def dht_tables(data):
    """{(class, id): (bits, values)} of every DHT segment of a JPEG header."""
    tables = {}
    for marker, start, end in jpeg.segments(data):
        if marker != jpeg.DHT:
            continue
        body = bytes(data[start:end])
        body = body[body.index(b"\xff\xc4") + 4:]   # past fill bytes, marker, length
        while body:
            key = (body[0] >> 4, body[0] & 0x0F)
            bits = tuple(body[1:17])
            count = sum(bits)
            tables[key] = (bits, tuple(body[17:17 + count]))
            body = body[17 + count:]
    return tables


def sof_components(data):
    """[(id, horizontal, vertical sampling)] from the baseline SOF0 segment."""
    for marker, start, end in jpeg.segments(data):
        if marker == 0xC0:
            body = bytes(data[start + 4:end])
            count = body[5]
            return [(body[6 + 3 * i], body[7 + 3 * i] >> 4, body[7 + 3 * i] & 0x0F)
                    for i in range(count)]
    raise AssertionError("no SOF0")


def entropy_markers(data):
    """Marker codes inside the entropy-coded data (after SOS, before EOI);
    0xFF 0x00 is a stuffed byte, not a marker."""
    sos_end = [end for marker, _, end in jpeg.segments(data) if marker == jpeg.SOS][0]
    body = bytes(data[sos_end:])
    found, i = [], 0
    while True:
        i = body.find(b"\xff", i)
        if i < 0 or i + 1 >= len(body):
            return found
        if body[i + 1] not in (0x00, 0xFF):
            found.append(body[i + 1])
        i += 2


def insert_after_soi(data, extra):
    return bytes(data[:2]) + extra + bytes(data[2:])


def app_segment(n, payload):
    return bytes((0xFF, 0xE0 + n)) + (len(payload) + 2).to_bytes(2, "big") + payload


RESTART_SUPPORTED = b"\xff\xdd" in jpeg.encode_gray(np.zeros((16, 16), np.uint8), restart_rows=1)
needs_restart = pytest.mark.skipif(not RESTART_SUPPORTED,
                                   reason="this Pillow cannot write restart markers (< 10.2)")


# -- the standard tables ----------------------------------------------------------------

def test_standard_dht_is_one_segment_with_the_four_annex_k_tables():
    assert jpeg.STANDARD_DHT[:2] == b"\xff\xc4"
    assert int.from_bytes(jpeg.STANDARD_DHT[2:4], "big") == len(jpeg.STANDARD_DHT) - 2
    # 4 + 2 x (1 + 16 + 12) + 2 x (1 + 16 + 162)
    assert len(jpeg.STANDARD_DHT) == 420
    framed = b"\xff\xd8" + jpeg.STANDARD_DHT + b"\xff\xd9"
    tables = dht_tables(framed)
    assert set(tables) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert tables[(0, 0)] == (jpeg.DC_LUMINANCE_BITS, jpeg.DC_LUMINANCE_VALUES)
    assert tables[(1, 1)] == (jpeg.AC_CHROMINANCE_BITS, jpeg.AC_CHROMINANCE_VALUES)


@pytest.mark.parametrize("table_class, table_id, bits, values", jpeg.STANDARD_TABLES)
def test_each_table_is_a_complete_valid_huffman_code(table_class, table_id, bits, values):
    assert len(bits) == 16 and sum(bits) == len(values)
    assert len(set(values)) == len(values)
    if table_class == 0:
        # DC: one symbol per magnitude category of an 8-bit difference.
        assert sorted(values) == list(range(12))
    else:
        # AC: end of block, sixteen zeros, and every (run, size) with size 1..10.
        expected = {0x00, 0xF0} | {(run << 4) | size for run in range(16) for size in range(1, 11)}
        assert set(values) == expected and len(values) == 162
    # Kraft: a prefix code that leaves the all-ones code unused (T.81 C:
    # no code may be all 1 bits), so the sum is strictly below 1.
    kraft = sum(count * 2.0 ** -(length + 1) for length, count in enumerate(bits))
    assert kraft < 1.0
    # The canonical codes (T.81 Annex C.2) fit their lengths, all ones never used.
    code = 0
    for length, count in enumerate(bits, start=1):
        for _ in range(count):
            assert code <= (1 << length) - 2
            code += 1
        code <<= 1


def test_standard_tables_equal_the_ones_libjpeg_writes():
    # libjpeg codes with these exact tables when not optimising (jcparam.c
    # std_huff_tables, copied from Annex K.3): an independent copy to check
    # ours against, byte for byte.
    written = dht_tables(jpeg.encode_rgb(colour_picture()))
    ours = {(c, i): (tuple(bits), tuple(values)) for c, i, bits, values in jpeg.STANDARD_TABLES}
    assert written == ours


def test_dht_segment_rejects_inconsistent_tables():
    with pytest.raises(ValueError):
        jpeg.dht_segment([(0, 0, (1,) + (0,) * 15, (0, 1))])
    with pytest.raises(ValueError):
        jpeg.dht_segment([(0, 0, (1,) * 15, (0,) * 15)])


# -- recognising a JPEG and walking its header ------------------------------------------------

@pytest.mark.parametrize("data, expected", [
    (b"", False),
    (b"\xff", False),
    (b"\xff\xd8", True),
    (b"\xff\xd8\xff\xe0", True),
    (b"\xd8\xff", False),
    (b"\x89PNG\r\n\x1a\n", False),
    (bytearray(b"\xff\xd8\xff"), True),
    (memoryview(b"\xff\xd8\xff"), True),
])
def test_is_jpeg(data, expected):
    assert jpeg.is_jpeg(data) is expected


def test_segments_tile_the_header_exactly():
    data = jpeg.encode_rgb(colour_picture(), restart_rows=1)
    found = list(jpeg.segments(data))
    assert found[0] == (jpeg.SOI, 0, 2)
    assert found[-1][0] == jpeg.SOS
    for (_, _, end), (_, start, _) in zip(found, found[1:]):
        assert end == start
    markers = [marker for marker, _, _ in found]
    assert markers.count(jpeg.DHT) == 4 and 0xC0 in markers and 0xDB in markers
    if RESTART_SUPPORTED:
        assert jpeg.DRI in markers


def test_segments_take_fill_bytes_and_standalone_markers():
    data = jpeg.encode_gray(picture())
    # Fill bytes before a marker, a TEM and an RST marker (standalone: no
    # length) in the header. Not what an encoder writes, but legal to walk.
    odd = insert_after_soi(data, b"\xff\xff\xff\x01\xff\xd3")
    found = list(jpeg.segments(odd))
    assert found[1] == (jpeg.TEM, 2, 6)        # two fill bytes, then FF 01
    assert found[2] == (0xD3, 6, 8)
    assert [m for m, _, _ in found[3:]] == [m for m, _, _ in jpeg.segments(data)][1:]


@pytest.mark.parametrize("cut", [3, 4, 5, 6, 30])
def test_segments_stop_quietly_on_a_truncated_header(cut):
    data = jpeg.encode_gray(picture())
    found = list(jpeg.segments(data[:cut]))
    assert found[0] == (jpeg.SOI, 0, 2)
    assert all(end <= cut for _, _, end in found)
    assert jpeg.SOS not in [m for m, _, _ in found]


def test_segments_stop_at_garbage_and_at_eoi():
    assert list(jpeg.segments(b"\xff\xd8\x00\x00")) == [(jpeg.SOI, 0, 2)]
    assert list(jpeg.segments(b"\xff\xd8\xff\x00")) == [(jpeg.SOI, 0, 2)]
    assert list(jpeg.segments(b"\xff\xd8\xff\xd8")) == [(jpeg.SOI, 0, 2)]
    assert list(jpeg.segments(b"\xff\xd8\xff\xd9\xff\xc4")) == [(jpeg.SOI, 0, 2),
                                                                (jpeg.EOI, 2, 4)]
    # A length below 2 is not a segment.
    assert list(jpeg.segments(b"\xff\xd8\xff\xe0\x00\x01")) == [(jpeg.SOI, 0, 2)]
    assert list(jpeg.segments(b"not a jpeg")) == []


# -- has_dht ------------------------------------------------------------------------------

def test_has_dht_on_encoded_and_stripped_frames():
    for data in (jpeg.encode_gray(picture()), jpeg.encode_rgb(colour_picture())):
        assert jpeg.has_dht(data)
        stripped = jpeg.strip_dht(data)
        assert not jpeg.has_dht(stripped)
        assert len(stripped) < len(data)
        assert jpeg.is_jpeg(stripped)


@needs_restart
def test_has_dht_with_restart_markers():
    data = jpeg.encode_rgb(colour_picture(), restart_rows=1)
    # The restart markers live in the entropy-coded data, past SOS, where
    # the walk never goes: they cannot be mistaken for header segments.
    assert [m for m in entropy_markers(data) if jpeg.RST0 <= m <= jpeg.RST7]
    assert jpeg.has_dht(data)
    assert not jpeg.has_dht(jpeg.strip_dht(data))


def test_has_dht_is_not_fooled_by_an_app_payload():
    # An APP segment (EXIF thumbnails do this) carrying the bytes FF C4:
    # skipped by its length, not read as a DHT.
    stripped = jpeg.strip_dht(jpeg.encode_gray(picture()))
    decoy = app_segment(1, b"Exif\x00\x00" + b"\xff\xc4\x00\x05\x00\x00\x00" * 3)
    tricked = insert_after_soi(stripped, app_segment(0, b"AVI1\x00" + bytes(9)) + decoy)
    assert not jpeg.has_dht(tricked)
    assert jpeg.has_dht(insert_after_soi(jpeg.encode_gray(picture()), decoy))


def test_has_dht_with_fill_bytes_before_markers():
    data = jpeg.encode_gray(picture())
    padded = bytearray(data[:2])
    for marker, start, end in jpeg.segments(data):
        if marker != jpeg.SOI:
            padded += b"\xff\xff" + data[start:end]
    padded += data[end:]
    assert jpeg.has_dht(bytes(padded))
    assert not jpeg.has_dht(jpeg.strip_dht(bytes(padded)))
    assert np.array_equal(pillow_decode(padded), pillow_decode(data))


@pytest.mark.parametrize("data", [b"", b"\xff\xd8", b"GIF89a", b"\xff\xd8\xff\xc4\x01"])
def test_has_dht_on_non_jpeg_and_broken_input(data):
    assert not jpeg.has_dht(data)


def test_has_dht_accepts_any_bytes_like():
    data = jpeg.encode_gray(picture())
    assert jpeg.has_dht(bytearray(data)) and jpeg.has_dht(memoryview(data))


# -- ensure_dht ---------------------------------------------------------------------------

def test_ensure_dht_returns_the_same_object_when_tables_are_there():
    data = jpeg.encode_gray(picture())
    assert jpeg.ensure_dht(data) is data
    view = memoryview(data)
    assert jpeg.ensure_dht(view) is view


@pytest.mark.parametrize("data", [b"", b"plain text", b"\xff\xd8", b"\xff\xd8\xff\xe0\x00\x10ab"])
def test_ensure_dht_leaves_non_jpeg_and_truncated_frames_alone(data):
    assert jpeg.ensure_dht(data) is data


@pytest.mark.parametrize("encode", [
    lambda: jpeg.encode_gray(picture()),
    lambda: jpeg.encode_rgb(colour_picture(), subsampling="4:2:2", restart_rows=1),
    lambda: jpeg.encode_rgb(colour_picture(), subsampling="4:2:0"),
    lambda: jpeg.encode_rgb(colour_picture(121, 163), subsampling="4:4:4", quality=60),
], ids=["gray", "422-restart", "420", "444-odd-size"])
def test_ensure_dht_restores_exactly_the_original_pixels(encode):
    original = encode()
    stripped = jpeg.strip_dht(original)
    fixed = jpeg.ensure_dht(stripped)
    assert isinstance(fixed, bytes) and jpeg.has_dht(fixed)
    assert len(fixed) == len(stripped) + len(jpeg.STANDARD_DHT)
    # Right before SOS, everything else untouched.
    sos = [start for marker, start, _ in jpeg.segments(stripped) if marker == jpeg.SOS][0]
    assert fixed[:sos] == stripped[:sos]
    assert fixed[sos:sos + len(jpeg.STANDARD_DHT)] == jpeg.STANDARD_DHT
    assert fixed[sos + len(jpeg.STANDARD_DHT):] == stripped[sos:]
    assert np.array_equal(pillow_decode(fixed), pillow_decode(original))
    # Idempotent.
    assert jpeg.ensure_dht(fixed) is fixed


def test_the_decoder_really_uses_the_inserted_tables():
    # So the equality above means something: the same frame with the luma
    # and chroma tables swapped decodes differently (or not at all).
    original = jpeg.encode_rgb(colour_picture())
    stripped = jpeg.strip_dht(original)
    swapped = jpeg.dht_segment([(c, 1 - i, bits, values)
                                for c, i, bits, values in jpeg.STANDARD_TABLES])
    sos = [start for marker, start, _ in jpeg.segments(stripped) if marker == jpeg.SOS][0]
    wrong = stripped[:sos] + swapped + stripped[sos:]
    try:
        pixels = pillow_decode(wrong)
    except (OSError, SyntaxError, ValueError):
        return
    assert not np.array_equal(pixels, pillow_decode(original))


def test_ensure_dht_inserts_into_a_bytes_like_frame():
    stripped = bytearray(jpeg.strip_dht(jpeg.encode_gray(picture())))
    fixed = jpeg.ensure_dht(memoryview(stripped))
    assert isinstance(fixed, bytes) and jpeg.has_dht(fixed)


def test_ensure_dht_with_fill_bytes_before_sos():
    stripped = jpeg.strip_dht(jpeg.encode_gray(picture()))
    sos = [start for marker, start, _ in jpeg.segments(stripped) if marker == jpeg.SOS][0]
    padded = stripped[:sos] + b"\xff\xff\xff" + stripped[sos:]
    fixed = jpeg.ensure_dht(padded)
    assert fixed[sos:sos + len(jpeg.STANDARD_DHT)] == jpeg.STANDARD_DHT
    assert np.array_equal(pillow_decode(fixed), pillow_decode(stripped))


def test_strip_dht_leaves_a_frame_without_a_header_alone():
    assert jpeg.strip_dht(b"\xff\xd8\xff\xc4") == b"\xff\xd8\xff\xc4"
    data = jpeg.encode_gray(picture())
    stripped = jpeg.strip_dht(data)
    assert jpeg.strip_dht(stripped) == stripped


# -- decoding -----------------------------------------------------------------------------

@pytest.mark.parametrize("reduce", [1, 2, 4, 8])
@pytest.mark.parametrize("height, width", [(480, 640), (121, 163), (9, 17)])
def test_decode_gray_shapes(reduce, height, width):
    if height < reduce:
        pytest.skip("smaller than one block")
    for data in (jpeg.encode_gray(picture(height, width)),
                 jpeg.encode_rgb(colour_picture(height, width), restart_rows=1)):
        gray = jpeg.decode_gray(data, reduce)
        assert gray.dtype == np.float32
        assert gray.shape == (height // reduce, width // reduce)
        assert gray.flags.c_contiguous
        assert 0.0 <= gray.min() and gray.max() <= 255.0


def test_decode_gray_full_size_matches_the_image():
    img = picture()
    gray = jpeg.decode_gray(jpeg.encode_gray(img, quality=100))
    assert np.abs(gray - img).max() <= 3.0
    assert np.abs(gray - img).mean() < 0.6


@pytest.mark.parametrize("reduce", [2, 4, 8])
def test_decode_gray_reduced_is_the_block_mean(reduce):
    # libjpeg's scaled inverse DCT is (close to) the mean of each block;
    # row i covers full-resolution rows i*reduce .. i*reduce + reduce - 1.
    img = picture(240, 320)
    data = jpeg.encode_gray(img, quality=100)
    full = jpeg.decode_gray(data, 1)
    blocks = full.reshape(240 // reduce, reduce, 320 // reduce, reduce).mean(axis=(1, 3))
    small = jpeg.decode_gray(data, reduce)
    assert np.abs(small - blocks).mean() < 1.5


def test_decode_gray_averages_blocks_itself_when_draft_does_not_scale(monkeypatch):
    # A Pillow (or a frame) that will not scale while decoding: the same
    # shape and row mapping come out, by an exact block mean.
    from PIL import JpegImagePlugin
    data = jpeg.encode_gray(picture(121, 163), quality=95)
    full = jpeg.decode_gray(data, 1)
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", lambda self, mode, size: None)
    for reduce in (2, 4, 8):
        h, w = 121 // reduce, 163 // reduce
        want = full[:h * reduce, :w * reduce].reshape(h, reduce, w, reduce).mean(axis=(1, 3))
        got = jpeg.decode_gray(data, reduce)
        assert got.shape == (h, w) and got.dtype == np.float32
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("reduce", [1, 2, 4, 8])
def test_decode_gray_to_uint8_is_the_decoders_own_values(reduce):
    # dtype uint8: libjpeg's 8-bit output itself, the float32 result being
    # nothing but those values widened.
    for data in (jpeg.encode_gray(picture(121, 163)),
                 jpeg.encode_rgb(colour_picture(121, 163), restart_rows=1)):
        gray = jpeg.decode_gray(data, reduce, dtype=np.uint8)
        assert gray.dtype == np.uint8 and gray.flags.c_contiguous
        assert gray.shape == (121 // reduce, 163 // reduce)
        np.testing.assert_array_equal(gray.astype(np.float32), jpeg.decode_gray(data, reduce))
    # The default is unchanged.
    assert jpeg.decode_gray(data, reduce).dtype == np.float32


def test_decode_gray_to_uint8_rounds_its_own_block_means(monkeypatch):
    from PIL import JpegImagePlugin
    data = jpeg.encode_gray(picture(121, 163), quality=95)
    full = jpeg.decode_gray(data, 1)
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", lambda self, mode, size: None)
    for reduce in (2, 4, 8):
        h, w = 121 // reduce, 163 // reduce
        want = full[:h * reduce, :w * reduce].reshape(h, reduce, w, reduce).mean(axis=(1, 3))
        got = jpeg.decode_gray(data, reduce, dtype=np.uint8)
        assert got.shape == (h, w) and got.dtype == np.uint8
        assert np.abs(got - want).max() <= 0.5 + 1e-4


@pytest.mark.parametrize("dtype", [np.float64, np.int16, "uint16"])
def test_decode_gray_rejects_other_dtypes(dtype):
    with pytest.raises(ValueError, match="dtype"):
        jpeg.decode_gray(jpeg.encode_gray(picture()), 1, dtype=dtype)


def test_decode_gray_keeps_rows_in_place():
    # A bright band on full-resolution rows 64..71 lands on reduced rows
    # 64 // n .. 71 // n, whatever n is: the row mapping the LED analysis uses.
    img = np.full((240, 320), 40, np.uint8)
    img[64:72, :] = 220
    data = jpeg.encode_rgb(np.repeat(img[:, :, None], 3, axis=2), quality=95, restart_rows=1)
    for reduce in (1, 2, 4, 8):
        profile = jpeg.decode_gray(data, reduce).mean(axis=1)
        bright = np.flatnonzero(profile > 130)
        assert bright.min() == 64 // reduce and bright.max() == 71 // reduce


def test_decode_gray_of_colour_is_the_luminance():
    gray = picture()
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    a = jpeg.decode_gray(jpeg.encode_gray(gray, quality=95))
    b = jpeg.decode_gray(jpeg.encode_rgb(rgb, quality=95))
    assert np.abs(a - b).mean() < 1.0


def test_decode_gray_decodes_a_frame_without_tables():
    data = jpeg.encode_rgb(colour_picture(), restart_rows=1)
    assert np.array_equal(jpeg.decode_gray(jpeg.strip_dht(data), 2), jpeg.decode_gray(data, 2))


@pytest.mark.parametrize("reduce", [0, 3, 16, -2])
def test_decode_gray_rejects_scales_libjpeg_does_not_have(reduce):
    with pytest.raises(ValueError):
        jpeg.decode_gray(jpeg.encode_gray(picture()), reduce)


def test_decode_gray_rejects_a_frame_smaller_than_a_block():
    with pytest.raises(ValueError):
        jpeg.decode_gray(jpeg.encode_gray(np.zeros((6, 40), np.uint8)), 8)


@pytest.mark.parametrize("decode", [jpeg.decode_gray, jpeg.decode_rgb])
def test_decoders_reject_non_jpeg_and_raise_on_corrupt(decode):
    with pytest.raises(ValueError):
        decode(b"\x89PNG\r\n\x1a\n" + bytes(100))
    with pytest.raises(OSError):
        decode(jpeg.encode_gray(picture())[:200])


def test_decode_rgb():
    rgb = colour_picture()
    out = jpeg.decode_rgb(jpeg.encode_rgb(rgb, quality=95, subsampling="4:4:4"))
    assert out.dtype == np.uint8 and out.shape == rgb.shape
    assert np.abs(out.astype(int) - rgb).mean() < 2.0
    gray = jpeg.decode_rgb(jpeg.encode_gray(picture()))
    assert gray.shape == (120, 160, 3)
    assert np.array_equal(gray[:, :, 0], gray[:, :, 1])
    assert np.array_equal(gray[:, :, 0], gray[:, :, 2])


def test_decode_accepts_bytes_like():
    data = jpeg.encode_gray(picture())
    want = jpeg.decode_gray(data)
    assert np.array_equal(jpeg.decode_gray(bytearray(data)), want)
    assert np.array_equal(jpeg.decode_gray(memoryview(data)), want)


def test_decode_speed_note(capsys):
    # Not a benchmark, a note: how long a 1080p 4:2:2 frame (the ELP's
    # MJPEG) takes to decode here, to compare with the frame period. The
    # Huffman decoding dominates, so reduce saves little. The bound only
    # catches something badly wrong (a Python-level loop over pixels).
    rng = np.random.default_rng(0)
    gray = np.clip(texture(1920, 1080, 1) * 255 + rng.normal(0, 4, (1080, 1920)), 0, 255)
    data = jpeg.encode_rgb(np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2),
                           restart_rows=1)
    times = {}
    for reduce in (1, 2, 4, 8):
        jpeg.decode_gray(data, reduce)
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            jpeg.decode_gray(data, reduce)
            best = min(best, time.perf_counter() - start)
        times[reduce] = best * 1e3
    with capsys.disabled():
        print("\n1080p 4:2:2 MJPEG, %d KB: decode_gray %s" % (
            len(data) // 1024,
            ", ".join("1/%d %.1f ms" % (r, t) for r, t in times.items())))
    assert times[1] < 250 and times[4] <= times[1] * 1.2


# -- encoding -----------------------------------------------------------------------------

def test_encode_gray_is_baseline_single_component_with_standard_tables():
    data = jpeg.encode_gray(picture())
    assert jpeg.is_jpeg(data) and data.endswith(b"\xff\xd9")
    assert len(sof_components(data)) == 1
    tables = dht_tables(data)
    assert tables[(0, 0)] == (jpeg.DC_LUMINANCE_BITS, jpeg.DC_LUMINANCE_VALUES)
    assert tables[(1, 0)] == (jpeg.AC_LUMINANCE_BITS, jpeg.AC_LUMINANCE_VALUES)


def test_encode_rgb_subsampling():
    rgb = colour_picture()
    assert sof_components(jpeg.encode_rgb(rgb)) == [(1, 2, 1), (2, 1, 1), (3, 1, 1)]
    assert sof_components(jpeg.encode_rgb(rgb, subsampling="4:2:0")) == [
        (1, 2, 2), (2, 1, 1), (3, 1, 1)]
    assert sof_components(jpeg.encode_rgb(rgb, subsampling="4:4:4")) == [
        (1, 1, 1), (2, 1, 1), (3, 1, 1)]


@needs_restart
@pytest.mark.parametrize("height, width", [(120, 160), (121, 170)])
def test_restart_marker_every_mcu_row(height, width):
    data = jpeg.encode_rgb(colour_picture(height, width), restart_rows=1)
    dri = [bytes(data[s:e]) for m, s, e in jpeg.segments(data) if m == jpeg.DRI][0]
    # 4:2:2: an MCU is 16x8 pixels, so the interval is one row of MCUs.
    assert int.from_bytes(dri[4:6], "big") == -(-width // 16)
    restarts = [m for m in entropy_markers(data) if jpeg.RST0 <= m <= jpeg.RST7]
    assert len(restarts) == -(-height // 8) - 1
    # They cycle RST0..RST7.
    assert restarts[:9] == [jpeg.RST0 + i % 8 for i in range(min(9, len(restarts)))]
    assert not [m for m in entropy_markers(jpeg.encode_rgb(colour_picture()))
                if jpeg.RST0 <= m <= jpeg.RST7]


def test_quality_changes_the_size():
    img = picture()
    assert len(jpeg.encode_gray(img, quality=30)) < len(jpeg.encode_gray(img, quality=95))


@pytest.mark.parametrize("call", [
    lambda: jpeg.encode_gray(np.zeros((8, 8), np.float32)),
    lambda: jpeg.encode_gray(np.zeros((8, 8), np.int64)),
    lambda: jpeg.encode_rgb(np.zeros((8, 8), np.uint16)),
], ids=["float", "int64", "uint16"])
def test_encode_rejects_non_uint8(call):
    with pytest.raises(TypeError):
        call()


@pytest.mark.parametrize("call", [
    lambda: jpeg.encode_gray(np.zeros((8, 8, 3), np.uint8)),
    lambda: jpeg.encode_gray(np.zeros((0, 8), np.uint8)),
    lambda: jpeg.encode_rgb(np.zeros((8, 8), np.uint8)),
    lambda: jpeg.encode_rgb(np.zeros((8, 8, 4), np.uint8)),
    lambda: jpeg.encode_gray(np.zeros((8, 8), np.uint8), quality=0),
    lambda: jpeg.encode_gray(np.zeros((8, 8), np.uint8), quality=101),
    lambda: jpeg.encode_gray(np.zeros((8, 8), np.uint8), restart_rows=-1),
    lambda: jpeg.encode_rgb(np.zeros((8, 8, 3), np.uint8), subsampling="4:1:1"),
], ids=["gray-3d", "empty", "rgb-2d", "rgba", "q0", "q101", "restart-negative", "4:1:1"])
def test_encode_rejects_bad_arguments(call):
    with pytest.raises(ValueError):
        call()


def test_encode_takes_non_contiguous_input():
    img = picture(120, 320)[:, ::2]
    assert not img.flags.c_contiguous
    assert np.abs(jpeg.decode_gray(jpeg.encode_gray(img, quality=100)) - img).max() <= 3.0


# -- linearize ----------------------------------------------------------------------------

def test_linearize_values():
    x = np.array([0, 1, 64, 128, 255], np.uint8)
    out = jpeg.linearize(x)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, (x / 255.0) ** 2.2, rtol=1e-5, atol=1e-9)
    assert out[0] == 0.0 and out[-1] == 1.0
    np.testing.assert_allclose(jpeg.linearize(x, gamma=1.0), x / 255.0, rtol=1e-6)


def test_linearize_clips_and_leaves_its_input_alone():
    x = np.array([-5.0, 0.0, 300.0], np.float32)
    keep = x.copy()
    np.testing.assert_array_equal(jpeg.linearize(x), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(x, keep)


def test_linearize_undoes_the_gamma_encoding():
    light = np.linspace(0.0, 1.0, 1001)
    encoded = 255.0 * light ** (1 / 2.2)
    np.testing.assert_allclose(jpeg.linearize(encoded), light, atol=2e-6)
    # Through 8-bit rounding the error stays below the step of the curve.
    rounded = jpeg.linearize(np.rint(encoded))
    assert np.abs(rounded - light).max() < 2.2 * 0.5 / 255


@pytest.mark.parametrize("gamma", [0, -1.0, float("nan")])
def test_linearize_rejects_bad_gamma(gamma):
    with pytest.raises(ValueError):
        jpeg.linearize(np.zeros(3), gamma)


# -- no Pillow, no problem (for the camera node) ---------------------------------------------

def test_the_module_works_without_pillow_until_it_decodes():
    script = r"""
import importlib.abc, sys
class NoPillow(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no Pillow here")
sys.meta_path.insert(0, NoPillow())
from bear_ptp_camera import jpeg, synth
frame = b"\xff\xd8\xff\xdb\x00\x04\x00\x00\xff\xda\x00\x02\x00\xff\xd9"
assert jpeg.is_jpeg(frame) and not jpeg.has_dht(frame)
assert jpeg.STANDARD_DHT in jpeg.ensure_dht(frame)
synth.RollingShutterCamera(32, 24).render(0)
assert "PIL" not in sys.modules
try:
    jpeg.decode_gray(frame)
except ImportError:
    print("ok")
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=PACKAGE_ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"

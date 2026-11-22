"""The V4L2 layer without a camera: layouts, ioctl numbers, names, and the
whole capture sequence against a fake kernel.

FakeKernel stands where the kernel would (V4l2Device's `syscalls`). It
emulates an ELP OV2710 module as uvcvideo presents it, at the byte level:
each ioctl is recognised by its literal request number (the values the
research compiled from the C headers, not the module's computed ones), and
its argument is read and written at the C offsets (struct.pack_into on a
copy of the structure's bytes, copied back with ctypes.memmove only for
ioctls that return data, as the kernel's copy_to_user would). So a field in
the wrong place in v4l2.py shows up as a wrong value here, independently of
the size checks.

What only a real camera can tell (never run here: this Mac has no V4L2):
that fcntl.ioctl and mmap on a real /dev/videoN behave as the fake does,
the real ELP's control table and timing, and uvcvideo's own corner cases.
The ioctl-into-ctypes mechanism itself is checked on a real pty below.
"""

import collections
import ctypes
import errno
import mmap
import os
import random
import struct
import subprocess
import sys
import termios

import pytest

from bear_ptp_camera import v4l2
from bear_ptp_camera.v4l2 import (CONTROL_ALIASES, CTRL_NAMES, Control, DeviceGone, Frame,
                                  Syscalls, V4l2Device, V4l2Error, control_id, control_key,
                                  fourcc, fourcc_text, list_capture_devices, uvc_parameter)

# -- the C ABI, as the research's clang dump of the v6.6 headers gives it --------------

IOCTLS = {
    "VIDIOC_QUERYCAP": 0x80685600,
    "VIDIOC_ENUM_FMT": 0xC0405602,
    "VIDIOC_G_FMT": 0xC0D05604,
    "VIDIOC_S_FMT": 0xC0D05605,
    "VIDIOC_REQBUFS": 0xC0145608,
    "VIDIOC_QUERYBUF": 0xC0585609,
    "VIDIOC_QBUF": 0xC058560F,
    "VIDIOC_DQBUF": 0xC0585611,
    "VIDIOC_STREAMON": 0x40045612,
    "VIDIOC_STREAMOFF": 0x40045613,
    "VIDIOC_G_PARM": 0xC0CC5615,
    "VIDIOC_S_PARM": 0xC0CC5616,
    "VIDIOC_G_CTRL": 0xC008561B,
    "VIDIOC_S_CTRL": 0xC008561C,
    "VIDIOC_QUERYCTRL": 0xC0445624,
    "VIDIOC_QUERYMENU": 0xC02C5625,
    "VIDIOC_ENUM_FRAMESIZES": 0xC02C564A,
    "VIDIOC_ENUM_FRAMEINTERVALS": 0xC034564B,
}
REQUEST_NAMES = {number: name[len("VIDIOC_"):] for name, number in IOCTLS.items()}

SIZES = {
    "timeval": 16, "v4l2_capability": 104, "v4l2_fmtdesc": 64, "v4l2_pix_format": 48,
    "v4l2_format": 208, "v4l2_fract": 8, "v4l2_captureparm": 40, "v4l2_streamparm": 204,
    "v4l2_requestbuffers": 20, "v4l2_timecode": 16, "v4l2_buffer": 88, "v4l2_control": 8,
    "v4l2_queryctrl": 68, "v4l2_querymenu": 44, "v4l2_frmsizeenum": 44,
    "v4l2_frmivalenum": 52, "uvc_meta_buf": 12, "v4l2_window": 56,
}

# (struct, dotted field path) -> byte offset from the C dump.
OFFSETS = {
    ("v4l2_capability", "card"): 16, ("v4l2_capability", "bus_info"): 48,
    ("v4l2_capability", "version"): 80, ("v4l2_capability", "capabilities"): 84,
    ("v4l2_capability", "device_caps"): 88, ("v4l2_capability", "reserved"): 92,
    ("v4l2_fmtdesc", "description"): 12, ("v4l2_fmtdesc", "pixelformat"): 44,
    ("v4l2_fmtdesc", "mbus_code"): 48,
    ("v4l2_format", "fmt"): 8, ("v4l2_format", "fmt.pix.width"): 8,
    ("v4l2_format", "fmt.pix.pixelformat"): 16, ("v4l2_format", "fmt.pix.bytesperline"): 24,
    ("v4l2_format", "fmt.pix.sizeimage"): 28, ("v4l2_format", "fmt.pix.colorspace"): 32,
    ("v4l2_format", "fmt.pix.ycbcr_enc"): 44, ("v4l2_format", "fmt.pix.xfer_func"): 52,
    ("v4l2_streamparm", "parm"): 4,
    ("v4l2_streamparm", "parm.capture.timeperframe.numerator"): 12,
    ("v4l2_streamparm", "parm.capture.timeperframe.denominator"): 16,
    ("v4l2_requestbuffers", "capabilities"): 12, ("v4l2_requestbuffers", "flags"): 16,
    ("v4l2_buffer", "field"): 16, ("v4l2_buffer", "timestamp"): 24,
    ("v4l2_buffer", "timestamp.tv_usec"): 32, ("v4l2_buffer", "timecode"): 40,
    ("v4l2_buffer", "sequence"): 56, ("v4l2_buffer", "memory"): 60, ("v4l2_buffer", "m"): 64,
    ("v4l2_buffer", "length"): 72, ("v4l2_buffer", "reserved2"): 76,
    ("v4l2_buffer", "request_fd"): 80,
    ("v4l2_queryctrl", "name"): 8, ("v4l2_queryctrl", "minimum"): 40,
    ("v4l2_queryctrl", "default_value"): 52, ("v4l2_queryctrl", "flags"): 56,
    ("v4l2_querymenu", "name"): 8, ("v4l2_querymenu", "value"): 8,
    ("v4l2_querymenu", "reserved"): 40,
    ("v4l2_frmsizeenum", "discrete"): 12, ("v4l2_frmsizeenum", "stepwise.step_height"): 32,
    ("v4l2_frmsizeenum", "reserved"): 36,
    ("v4l2_frmivalenum", "discrete"): 20, ("v4l2_frmivalenum", "discrete.denominator"): 24,
    ("v4l2_frmivalenum", "stepwise.step"): 36, ("v4l2_frmivalenum", "reserved"): 44,
    ("uvc_meta_buf", "sof"): 8, ("uvc_meta_buf", "length"): 10, ("uvc_meta_buf", "flags"): 11,
}


def field_offset(cls, path):
    """Byte offset of a dotted field path, through anonymous unions too."""
    offset = 0
    for name in path.split("."):
        descriptor = getattr(cls, name)
        offset += descriptor.offset
        cls = dict((n, t) for n, t, *_ in _all_fields(cls))[name]
    return offset


def _all_fields(cls):
    """_fields_ plus the members of anonymous unions, with their types."""
    for entry in cls._fields_:
        name, ctype = entry[0], entry[1]
        yield name, ctype
        if name in getattr(cls, "_anonymous_", ()):
            for sub in ctype._fields_:
                yield sub[0], sub[1]


# -- byte helpers ---------------------------------------------------------------------

def u32(raw, offset):
    return struct.unpack_from("<I", raw, offset)[0]


def i32(raw, offset):
    return struct.unpack_from("<i", raw, offset)[0]


def put_u32(raw, offset, value):
    struct.pack_into("<I", raw, offset, value & 0xFFFFFFFF)


def put_i32(raw, offset, value):
    struct.pack_into("<i", raw, offset, value)


def put_i64(raw, offset, value):
    struct.pack_into("<q", raw, offset, value)


def put_text(raw, offset, size, text):
    data = text.encode()[:size - 1]
    raw[offset:offset + size] = data + bytes(size - len(data))


def os_error(code):
    return OSError(code, os.strerror(code))


def fourcc4(text):
    return struct.unpack("<I", text.encode())[0]


MJPG, YUYV, UVCH = fourcc4("MJPG"), fourcc4("YUYV"), fourcc4("UVCH")
VIDEO_CAPTURE, META_CAPTURE, MMAP = 1, 13, 1
CAP_VIDEO_CAPTURE, CAP_EXT_PIX_FORMAT = 0x1, 0x00200000
CAP_META_CAPTURE, CAP_STREAMING, CAP_DEVICE_CAPS = 0x00800000, 0x04000000, 0x80000000
FLAG_MAPPED, FLAG_QUEUED, FLAG_DONE, FLAG_ERROR = 0x1, 0x2, 0x4, 0x40
FLAG_TS_MONOTONIC, FLAG_TSTAMP_SRC_SOE = 0x2000, 0x10000
NEXT_CTRL, NEXT_COMPOUND = 0x80000000, 0x40000000
T_INTEGER, T_BOOLEAN, T_MENU, T_CLASS, T_INTEGER_MENU = 1, 2, 3, 6, 9
C_DISABLED, C_READ_ONLY, C_INACTIVE, C_WRITE_ONLY = 0x1, 0x4, 0x10, 0x40
PAGE = 4096


def simplify_fraction(numerator, denominator, n_terms=8, threshold=333):
    """uvcvideo's uvc_simplify_fraction(): a continued fraction cut at the
    first term >= threshold (or after n_terms terms)."""
    terms = []
    x, y = numerator, denominator
    n = 0
    while n < n_terms and y != 0:
        term = x // y
        terms.append(term)
        if term >= threshold:
            if n < 2:
                n += 1
            break
        x, y = y, x - term * y
        n += 1
    x, y = 0, 1
    for i in range(n, 0, -1):
        x, y = y, terms[i - 1] * y + x
    return y, x


# -- the ELP module as uvcvideo presents it ------------------------------------------

# (width, height) -> frame interval in 100 ns units (UVC dwFrameInterval); one per mode.
ELP_MJPG = [((1920, 1080), 333333), ((1280, 720), 166666), ((1024, 768), 333333),
            ((640, 480), 83263), ((800, 600), 166666), ((1280, 1024), 333333),
            ((320, 240), 83263)]
ELP_YUYV = [((1920, 1080), 1666666), ((1280, 720), 1111111), ((1024, 768), 1666666),
            ((640, 480), 333333), ((800, 600), 500000), ((1280, 1024), 1666666),
            ((320, 240), 333333)]

NEW_NAMES = {0x98090C: "White Balance, Automatic", 0x9A0901: "Auto Exposure",
             0x9A0902: "Exposure Time, Absolute", 0x9A0903: "Exposure, Dynamic Framerate"}
OLD_NAMES = {0x98090C: "White Balance Temperature, Auto", 0x9A0901: "Exposure, Auto",
             0x9A0902: "Exposure (Absolute)", 0x9A0903: "Exposure, Auto Priority"}


def elp_controls(names="new"):
    """id -> dict(name, type, min, max, step, default, flags, menu, value).
    Ranges from posted v4l2-ctl dumps of ELP 'HD USB Camera' units; the
    defaults are GET_DEF's garbage where the research saw garbage."""
    renamed = NEW_NAMES if names == "new" else OLD_NAMES

    def c(cid, name, kind, lo, hi, step=1, default=0, flags=0, menu=None, value=None):
        return cid, dict(name=renamed.get(cid, name), type=kind, min=lo, max=hi, step=step,
                         default=default, flags=flags, menu=menu or {},
                         value=default if value is None else value)
    return dict([
        c(0x980001, "User Controls", T_CLASS, 0, 0, 0, flags=C_READ_ONLY | C_WRITE_ONLY),
        c(0x980900, "Brightness", T_INTEGER, -64, 64, default=-8193, value=0),
        c(0x980901, "Contrast", T_INTEGER, 0, 64, default=32),
        c(0x980902, "Saturation", T_INTEGER, 0, 128, default=64),
        c(0x980903, "Hue", T_INTEGER, -40, 40),
        c(0x98090C, "", T_BOOLEAN, 0, 1, default=1),
        c(0x980910, "Gamma", T_INTEGER, 72, 500, default=100),
        c(0x980913, "Gain", T_INTEGER, 0, 100),
        c(0x980918, "Power Line Frequency", T_MENU, 0, 2, default=1,
          menu={0: "Disabled", 1: "50 Hz", 2: "60 Hz"}),
        c(0x98091A, "White Balance Temperature", T_INTEGER, 2800, 6500, 1, default=57343,
          value=4600),
        c(0x98091B, "Sharpness", T_INTEGER, 0, 6, default=3),
        c(0x98091C, "Backlight Compensation", T_INTEGER, 0, 2, default=1),
        c(0x9A0001, "Camera Controls", T_CLASS, 0, 0, 0, flags=C_READ_ONLY | C_WRITE_ONLY),
        # Only Manual (1) and Aperture Priority (3): QUERYMENU 0 and 2 -> EINVAL.
        c(0x9A0901, "", T_MENU, 0, 3, default=3,
          menu={1: "Manual Mode", 3: "Aperture Priority Mode"}),
        c(0x9A0902, "", T_INTEGER, 1, 5000, default=157),
        c(0x9A0903, "", T_BOOLEAN, 0, 1, default=0, value=1),   # powers up at 1
        c(0x9A090A, "Focus, Absolute", T_INTEGER, 0, 1023, flags=C_DISABLED),
    ])


class FakeBuffer:
    def __init__(self, index, length, offset):
        self.index = index
        self.length = length
        self.offset = offset
        self.mapping = None      # the mmap the process got for it
        self.state = "dequeued"  # dequeued | queued | done
        self.meta = None         # (bytesused, flags, tv_sec, tv_usec, sequence) once filled

    @property
    def mapped(self):
        return self.mapping is not None and not self.mapping.closed


class FakeCamera:
    """One UVC camera: its video node and its metadata node share it."""

    def __init__(self, card="USB 2.0 Camera: HD USB Camera", bus_info="usb-0000:01:00.0-1.3",
                 names="new", formats=None, stepwise=False, next_ctrl=True, timeperframe=True,
                 parm=True, max_buffers=32, scribble=True, extra_controls=()):
        self.card = card
        self.bus_info = bus_info
        self.version = (6 << 16) | (12 << 8) | 115
        self.formats = formats if formats is not None else [
            (MJPG, "Motion-JPEG", 1, ELP_MJPG), (YUYV, "YUYV 4:2:2", 0, ELP_YUYV)]
        self.stepwise = stepwise
        self.next_ctrl = next_ctrl
        self.timeperframe = timeperframe
        self.parm = parm
        self.max_buffers = max_buffers
        self.scribble = scribble          # the driver reuses a requeued buffer at once
        self.controls = elp_controls(names)
        for cid, ctrl in extra_controls:
            self.controls[cid] = ctrl
        code, _, _, modes = self.formats[0]
        (width, height), interval = modes[0]
        self.fmt = [code, width, height]
        self.interval = interval
        self.buffers = []
        self.owner = None                 # fd holding the queue
        self.incoming = collections.deque()
        self.done = collections.deque()
        self.streaming = False
        self.sequence = 0
        self.dropped = 0
        self.gone = False
        self.gone_errno = errno.ENODEV   # what every call answers once unplugged
        self.queue_error = False
        self.enospc = False
        self.unplug_after_dqbuf = False
        # cid -> the errno QUERYCTRL answers for that control, asked by id or
        # reached by NEXT_CTRL: uvcvideo's answer when the camera stalls the
        # GET_DEF/MIN/MAX/RES that fill its cache (EIO, EPIPE, EBUSY, ...).
        # A list is one errno per query, then the control answers.
        self.query_errors = {}
        self.queried = collections.Counter()   # cid -> QUERYCTRLs that reached it

    # -- what the tests do to it --------------------------------------------------------

    def produce(self, payload, timestamp_us, error=False):
        """The camera sends one frame: the first queued buffer gets it, or it
        is dropped when none is queued (its sequence number is used up all
        the same, so the gap shows)."""
        assert self.streaming, "frame produced while not streaming"
        sequence = self.sequence
        self.sequence += 1
        if not self.incoming:
            self.dropped += 1
            return None
        buf = self.incoming.popleft()
        assert len(payload) <= buf.length
        if buf.mapped:
            buf.mapping[:len(payload)] = payload
        flags = FLAG_TS_MONOTONIC | FLAG_TSTAMP_SRC_SOE | (FLAG_ERROR if error else 0)
        buf.meta = (len(payload), flags, timestamp_us // 1_000_000, timestamp_us % 1_000_000,
                    sequence)
        buf.state = "done"
        self.done.append(buf)
        return buf.index

    def unplug(self, code=errno.ENODEV):
        # uvcvideo answers ENODEV once disconnected; ENXIO is what some
        # other USB paths (a hub resetting the port) give.
        self.gone = True
        self.gone_errno = code

    def queued_count(self):
        return sum(1 for buf in self.buffers if buf.state in ("queued", "done"))

    def mode(self, code=None, size=None):
        code = self.fmt[0] if code is None else code
        size = (self.fmt[1], self.fmt[2]) if size is None else size
        for fcc, _, _, modes in self.formats:
            if fcc == code:
                for mode_size, interval in modes:
                    if mode_size == size:
                        return interval
        return None

    def sizeimage(self):
        return self.fmt[1] * self.fmt[2] * 2


class FakeNode:
    def __init__(self, camera, kind="video"):
        self.camera = camera
        self.kind = kind          # video | meta | notv4l2


class FakeKernel:
    """The Syscalls interface over FakeNodes, keyed by path."""

    def __init__(self, nodes=None):
        self.nodes = dict(nodes or {})
        self.fds = {}
        self.next_fd = 100
        self.calls = []           # ioctl names in order (and "mmap")
        self.waits = []           # select timeouts
        self.on_wait = None       # called when select finds nothing ready
        self.denied = set()       # paths that answer EACCES
        self.spurious = 0         # selects answering readable with nothing done
        self.poll_error = None    # errno the next select raises, once

    # -- Syscalls -----------------------------------------------------------------------

    def open(self, path):
        path = str(path)
        if path in self.denied:
            raise os_error(errno.EACCES)
        node = self.nodes.get(path)
        if node is None:
            raise os_error(errno.ENOENT)
        if node.camera is not None and node.camera.gone:
            raise os_error(node.camera.gone_errno)
        fd = self.next_fd
        self.next_fd += 1
        self.fds[fd] = node
        return fd

    def close(self, fd):
        node = self.fds.pop(fd, None)
        if node is None:
            raise os_error(errno.EBADF)
        camera = node.camera
        if camera is not None and camera.owner == fd:
            # The kernel tears the queue down when its owner closes.
            camera.streaming = False
            camera.owner = None
            camera.incoming.clear()
            camera.done.clear()
            camera.buffers = []

    def mmap(self, fd, length, offset):
        node = self._node(fd)
        camera = node.camera
        self.calls.append("mmap")
        if camera.gone:
            raise os_error(camera.gone_errno)
        for buf in camera.buffers:
            if buf.offset == offset:
                if length > buf.length or buf.mapped:
                    raise os_error(errno.EINVAL)
                buf.mapping = mmap.mmap(-1, length)
                return buf.mapping
        raise os_error(errno.EINVAL)

    def select(self, fd, timeout_s):
        node = self._node(fd)
        camera = node.camera
        self.waits.append(timeout_s)
        if self.poll_error is not None:
            code, self.poll_error = self.poll_error, None
            raise os_error(code)
        if camera.gone or camera.queue_error:
            return True     # POLLERR
        if self.spurious:
            self.spurious -= 1
            return True
        if not camera.done and self.on_wait is not None:
            self.on_wait(camera)
        return bool(camera.done)

    def ioctl(self, fd, request, arg):
        node = self._node(fd)
        name = REQUEST_NAMES.get(request)
        self.calls.append(name or hex(request))
        size = ctypes.sizeof(arg)   # also refuses anything but a ctypes object
        assert size == (request >> 16) & 0x3FFF, "%s given a %d-byte argument" % (name, size)
        if node.kind == "notv4l2" or name is None:
            raise os_error(errno.ENOTTY)
        camera = node.camera
        if camera.gone:
            raise os_error(camera.gone_errno)
        raw = bytearray(ctypes.string_at(ctypes.addressof(arg), size))
        getattr(self, "_" + name.lower())(node, fd, raw)
        if (request >> 30) & 2:     # _IOR: the kernel copies its answer back
            ctypes.memmove(ctypes.addressof(arg), bytes(raw), size)
        return 0

    def _node(self, fd):
        node = self.fds.get(fd)
        if node is None:
            raise os_error(errno.EBADF)
        return node

    # -- the ioctls ---------------------------------------------------------------------

    def _querycap(self, node, fd, raw):
        camera = node.camera
        put_text(raw, 0, 16, "uvcvideo")
        put_text(raw, 16, 32, camera.card)
        put_text(raw, 48, 32, camera.bus_info)
        put_u32(raw, 80, camera.version)
        put_u32(raw, 84, CAP_VIDEO_CAPTURE | CAP_META_CAPTURE | CAP_STREAMING
                | CAP_EXT_PIX_FORMAT | CAP_DEVICE_CAPS)
        if node.kind == "meta":
            put_u32(raw, 88, CAP_META_CAPTURE | CAP_STREAMING | CAP_EXT_PIX_FORMAT)
        else:
            put_u32(raw, 88, CAP_VIDEO_CAPTURE | CAP_STREAMING | CAP_EXT_PIX_FORMAT)

    def _buffer_type(self, node):
        return META_CAPTURE if node.kind == "meta" else VIDEO_CAPTURE

    def _enum_fmt(self, node, fd, raw):
        index, kind = u32(raw, 0), u32(raw, 4)
        if kind != self._buffer_type(node):
            raise os_error(errno.EINVAL)
        formats = ([(UVCH, "UVC Payload Header Metadata", 0, [])] if node.kind == "meta"
                   else node.camera.formats)
        if index >= len(formats):
            raise os_error(errno.EINVAL)
        code, description, flags, _ = formats[index]
        put_u32(raw, 8, flags)
        put_text(raw, 12, 32, description)
        put_u32(raw, 44, code)

    def _modes(self, node, code):
        for fcc, _, _, modes in node.camera.formats:
            if fcc == code:
                return modes
        raise os_error(errno.EINVAL)

    def _enum_framesizes(self, node, fd, raw):
        index, code = u32(raw, 0), u32(raw, 4)
        modes = self._modes(node, code)
        if node.camera.stepwise:
            if index:
                raise os_error(errno.EINVAL)
            put_u32(raw, 8, 3)
            for offset, value in zip(range(12, 36, 4), (160, 1920, 16, 120, 1080, 8)):
                put_u32(raw, offset, value)
            return
        if index >= len(modes):
            raise os_error(errno.EINVAL)
        (width, height), _ = modes[index]
        put_u32(raw, 8, 1)
        put_u32(raw, 12, width)
        put_u32(raw, 16, height)

    def _enum_frameintervals(self, node, fd, raw):
        index, code, width, height = u32(raw, 0), u32(raw, 4), u32(raw, 8), u32(raw, 12)
        if node.camera.stepwise:
            if index:
                raise os_error(errno.EINVAL)
            put_u32(raw, 16, 3)
            for offset, value in zip(range(20, 44, 4), (1, 60, 1, 5, 1, 1)):
                put_u32(raw, offset, value)
            return
        intervals = [interval for size, interval in self._modes(node, code)
                     if size == (width, height)]
        if index >= len(intervals):
            raise os_error(errno.EINVAL)
        numerator, denominator = simplify_fraction(intervals[index], 10_000_000)
        put_u32(raw, 16, 1)
        put_u32(raw, 20, numerator)
        put_u32(raw, 24, denominator)

    def _write_format(self, camera, raw):
        code, width, height = camera.fmt
        put_u32(raw, 8, width)
        put_u32(raw, 12, height)
        put_u32(raw, 16, code)
        put_u32(raw, 20, 1)                                   # V4L2_FIELD_NONE
        put_u32(raw, 24, 0 if code == MJPG else width * 2)    # bytesperline
        put_u32(raw, 28, camera.sizeimage())
        put_u32(raw, 32, 8)                                   # V4L2_COLORSPACE_SRGB

    def _g_fmt(self, node, fd, raw):
        if u32(raw, 0) != VIDEO_CAPTURE or node.kind != "video":
            raise os_error(errno.EINVAL)
        self._write_format(node.camera, raw)

    def _s_fmt(self, node, fd, raw):
        camera = node.camera
        if u32(raw, 0) != VIDEO_CAPTURE or node.kind != "video":
            raise os_error(errno.EINVAL)
        if camera.streaming or (camera.buffers and camera.owner != fd):
            raise os_error(errno.EBUSY)
        width, height, code = u32(raw, 8), u32(raw, 12), u32(raw, 16)
        # uvc_v4l2_try_format: an unknown format becomes the first one, and
        # the size the nearest by uvcvideo's area measure.
        if code not in [fcc for fcc, _, _, _ in camera.formats]:
            code = camera.formats[0][0]
        best = None
        for (w, h), interval in self._modes(node, code):
            overlap = min(w, width) * min(h, height)
            distance = w * h + width * height - 2 * overlap
            if best is None or distance < best[0]:
                best = (distance, w, h, interval)
        _, w, h, interval = best
        camera.fmt = [code, w, h]
        camera.interval = interval
        self._write_format(camera, raw)

    def _write_parm(self, camera, raw):
        put_u32(raw, 4, 0x1000 if camera.timeperframe else 0)
        numerator, denominator = simplify_fraction(camera.interval, 10_000_000)
        put_u32(raw, 12, numerator)
        put_u32(raw, 16, denominator)

    def _g_parm(self, node, fd, raw):
        camera = node.camera
        if not camera.parm:
            raise os_error(errno.ENOTTY)
        if u32(raw, 0) != VIDEO_CAPTURE:
            raise os_error(errno.EINVAL)
        self._write_parm(camera, raw)

    def _s_parm(self, node, fd, raw):
        camera = node.camera
        if not camera.parm:
            raise os_error(errno.ENOTTY)
        assert camera.timeperframe, "S_PARM sent to a driver without V4L2_CAP_TIMEPERFRAME"
        if u32(raw, 0) != VIDEO_CAPTURE:
            raise os_error(errno.EINVAL)
        if camera.streaming:
            raise os_error(errno.EBUSY)
        numerator, denominator = u32(raw, 12), u32(raw, 16)
        wanted = numerator * 10_000_000 // denominator
        choices = [interval for size, interval in self._modes(node, camera.fmt[0])
                   if size == (camera.fmt[1], camera.fmt[2])]
        camera.interval = min(choices, key=lambda interval: abs(interval - wanted))
        self._write_parm(camera, raw)

    def _reqbufs(self, node, fd, raw):
        camera = node.camera
        count, kind, memory = u32(raw, 0), u32(raw, 4), u32(raw, 8)
        if kind != self._buffer_type(node) or memory != MMAP:
            raise os_error(errno.EINVAL)
        if camera.owner is not None and camera.owner != fd:
            raise os_error(errno.EBUSY)
        if camera.streaming:
            raise os_error(errno.EBUSY)
        if any(buf.mapped for buf in camera.buffers):
            raise os_error(errno.EBUSY)    # vb2: memory in use, cannot free
        camera.buffers = []
        camera.incoming.clear()
        camera.done.clear()
        count = min(count, camera.max_buffers)
        length = camera.sizeimage()
        stride = -(-length // PAGE) * PAGE
        camera.buffers = [FakeBuffer(i, length, i * stride) for i in range(count)]
        camera.owner = fd if count else None
        put_u32(raw, 0, count)
        put_u32(raw, 12, 0x1)               # V4L2_BUF_CAP_SUPPORTS_MMAP

    def _buffer(self, node, raw):
        camera = node.camera
        index, kind, memory = u32(raw, 0), u32(raw, 4), u32(raw, 60)
        if kind != self._buffer_type(node) or memory != MMAP:
            raise os_error(errno.EINVAL)
        if index >= len(camera.buffers):
            raise os_error(errno.EINVAL)
        return camera.buffers[index]

    def _write_buffer(self, buf, raw):
        put_u32(raw, 0, buf.index)
        flags = FLAG_TS_MONOTONIC | FLAG_TSTAMP_SRC_SOE
        flags |= FLAG_MAPPED if buf.mapped else 0
        flags |= FLAG_QUEUED if buf.state == "queued" else 0
        flags |= FLAG_DONE if buf.state == "done" else 0
        put_u32(raw, 12, flags)
        put_u32(raw, 60, MMAP)
        put_u32(raw, 64, buf.offset)
        put_u32(raw, 72, buf.length)

    def _querybuf(self, node, fd, raw):
        self._write_buffer(self._buffer(node, raw), raw)

    def _qbuf(self, node, fd, raw):
        camera = node.camera
        buf = self._buffer(node, raw)
        if camera.owner != fd or buf.state != "dequeued":
            raise os_error(errno.EINVAL)
        if camera.scribble and buf.mapped:
            # What a driver reusing the buffer at once would leave in it:
            # anything read from the buffer after QBUF is not the frame.
            buf.mapping[:] = b"\xEE" * buf.length
        buf.state = "queued"
        camera.incoming.append(buf)
        self._write_buffer(buf, raw)

    def _dqbuf(self, node, fd, raw):
        camera = node.camera
        if u32(raw, 4) != self._buffer_type(node) or u32(raw, 60) != MMAP:
            raise os_error(errno.EINVAL)
        if not camera.streaming or camera.owner != fd:
            raise os_error(errno.EINVAL)
        if camera.queue_error:
            raise os_error(errno.EIO)
        if not camera.done:
            raise os_error(errno.EAGAIN)
        buf = camera.done.popleft()
        buf.state = "dequeued"
        bytesused, flags, tv_sec, tv_usec, sequence = buf.meta
        self._write_buffer(buf, raw)
        put_u32(raw, 8, bytesused)
        put_u32(raw, 12, flags | (FLAG_MAPPED if buf.mapped else 0))
        put_u32(raw, 16, 1)                                   # V4L2_FIELD_NONE
        put_i64(raw, 24, tv_sec)
        put_i64(raw, 32, tv_usec)
        put_u32(raw, 56, sequence)
        if camera.unplug_after_dqbuf:
            camera.gone = True

    def _streamon(self, node, fd, raw):
        camera = node.camera
        if i32(raw, 0) != self._buffer_type(node) or camera.owner != fd:
            raise os_error(errno.EINVAL)
        if not camera.buffers:
            raise os_error(errno.EINVAL)
        if camera.enospc:
            raise os_error(errno.ENOSPC)
        camera.streaming = True

    def _streamoff(self, node, fd, raw):
        camera = node.camera
        if i32(raw, 0) != self._buffer_type(node) or camera.owner != fd:
            raise os_error(errno.EINVAL)
        camera.streaming = False
        camera.incoming.clear()
        camera.done.clear()
        for buf in camera.buffers:
            buf.state = "dequeued"

    # -- controls -----------------------------------------------------------------------

    def _write_queryctrl(self, camera, cid, raw):
        ctrl = camera.controls[cid]
        flags = ctrl["flags"]
        if cid == 0x9A0902 and camera.controls[0x9A0901]["value"] != 1:
            flags |= C_INACTIVE
        if cid == 0x98091A and camera.controls[0x98090C]["value"]:
            flags |= C_INACTIVE
        put_u32(raw, 0, cid)
        put_u32(raw, 4, ctrl["type"])
        put_text(raw, 8, 32, ctrl["name"])
        put_i32(raw, 40, ctrl["min"])
        put_i32(raw, 44, ctrl["max"])
        put_i32(raw, 48, ctrl["step"])
        put_i32(raw, 52, ctrl["default"])
        put_u32(raw, 56, flags)

    def _queryctrl(self, node, fd, raw):
        camera = node.camera
        wanted = u32(raw, 0)
        if wanted & (NEXT_CTRL | NEXT_COMPOUND):
            if not camera.next_ctrl:
                raise os_error(errno.EINVAL)
            base = wanted & ~(NEXT_CTRL | NEXT_COMPOUND)
            later = sorted(cid for cid in camera.controls if cid > base)
            if not later:
                raise os_error(errno.EINVAL)
            cid = later[0]
        elif wanted in camera.controls:
            cid = wanted
        else:
            raise os_error(errno.EINVAL)    # no such control: no USB request, no fault
        camera.queried[cid] += 1
        # As uvcvideo: the error comes back instead of the control, with
        # NEXT_CTRL too, so the caller never learns the failing id that way.
        fault = camera.query_errors.get(cid)
        if isinstance(fault, list):
            fault = fault.pop(0) if fault else None
        if fault:
            raise os_error(fault)
        self._write_queryctrl(camera, cid, raw)

    def _querymenu(self, node, fd, raw):
        camera = node.camera
        cid, index = u32(raw, 0), u32(raw, 4)
        ctrl = camera.controls.get(cid)
        if ctrl is None or ctrl["type"] not in (T_MENU, T_INTEGER_MENU):
            raise os_error(errno.EINVAL)
        if index not in ctrl["menu"]:
            raise os_error(errno.EINVAL)
        if ctrl["type"] == T_MENU:
            put_text(raw, 8, 32, ctrl["menu"][index])
        else:
            put_i64(raw, 8, ctrl["menu"][index])

    def _control(self, camera, cid):
        ctrl = camera.controls.get(cid)
        if ctrl is None or ctrl["type"] == T_CLASS or ctrl["flags"] & C_DISABLED:
            raise os_error(errno.EINVAL)
        return ctrl

    def _g_ctrl(self, node, fd, raw):
        ctrl = self._control(node.camera, u32(raw, 0))
        if ctrl["flags"] & C_WRITE_ONLY:
            raise os_error(errno.EACCES)
        put_i32(raw, 4, ctrl["value"])

    def _s_ctrl(self, node, fd, raw):
        camera = node.camera
        cid, value = u32(raw, 0), i32(raw, 4)
        ctrl = self._control(camera, cid)
        if ctrl["flags"] & C_READ_ONLY:
            raise os_error(errno.EACCES)
        if cid == 0x9A0902 and camera.controls[0x9A0901]["value"] != 1:
            raise os_error(errno.EACCES)      # uvc_ctrl_is_accessible: not in manual mode
        if ctrl["type"] in (T_MENU, T_INTEGER_MENU):
            if value not in ctrl["menu"]:
                raise os_error(errno.ERANGE)  # the ELP's answer to auto_exposure 0
        else:
            lo, hi, step = ctrl["min"], ctrl["max"], max(1, ctrl["step"])
            value = min(max(value, lo), hi)
            value = lo + (value - lo + step // 2) // step * step
        ctrl["value"] = value
        put_i32(raw, 4, value)


def elp_kernel(**camera_options):
    camera = FakeCamera(**camera_options)
    kernel = FakeKernel({"/dev/video0": FakeNode(camera), "/dev/video1": FakeNode(camera, "meta")})
    return kernel, camera


def opened(**camera_options):
    kernel, camera = elp_kernel(**camera_options)
    device = V4l2Device("/dev/video0", kernel).open()
    return kernel, camera, device


def payload(rng, size):
    return b"\xFF\xD8" + rng.randbytes(max(0, size - 4)) + b"\xFF\xD9"


T0_US = 1_234_567_891_011   # a CLOCK_MONOTONIC instant (14 days of uptime), us


# -- layouts and numbers -----------------------------------------------------------------

@pytest.mark.parametrize("name, size", sorted(SIZES.items()))
def test_struct_sizes_match_the_c_headers(name, size):
    assert ctypes.sizeof(getattr(v4l2, name)) == size


@pytest.mark.parametrize("key, offset", sorted(OFFSETS.items()))
def test_field_offsets_match_the_c_headers(key, offset):
    struct_name, path = key
    assert field_offset(getattr(v4l2, struct_name), path) == offset


def test_alignment_that_moves_offsets():
    # The two places a naive ctypes port goes wrong.
    assert ctypes.alignment(v4l2.v4l2_format) == 8      # pointer-bearing union
    assert ctypes.alignment(v4l2.v4l2_buffer) == 8      # timeval and the m union
    assert ctypes.alignment(v4l2.v4l2_querymenu) == 1   # packed
    assert ctypes.alignment(v4l2.uvc_meta_buf) == 1


@pytest.mark.parametrize("name, number", sorted(IOCTLS.items()))
def test_ioctl_numbers_match_the_c_headers(name, number):
    assert getattr(v4l2, name) == number
    assert v4l2.IOCTL_NAMES[number] == name


def test_ioc_fields_decode():
    assert v4l2.ioc_size(v4l2.VIDIOC_DQBUF) == 88
    assert v4l2.ioc_dir(v4l2.VIDIOC_DQBUF) == v4l2.IOC_READ | v4l2.IOC_WRITE
    assert v4l2.ioc_dir(v4l2.VIDIOC_QUERYCAP) == v4l2.IOC_READ
    assert v4l2.ioc_dir(v4l2.VIDIOC_STREAMON) == v4l2.IOC_WRITE
    assert v4l2.ioc_size(v4l2.VIDIOC_STREAMON) == 4
    with pytest.raises(ValueError):
        v4l2._IOC(v4l2.IOC_READ, "V", 0, 1 << 14)


def test_constants_match_the_headers():
    assert v4l2.V4L2_CID_EXPOSURE_AUTO == 0x9A0901
    assert v4l2.V4L2_CID_EXPOSURE_ABSOLUTE == 0x9A0902
    assert v4l2.V4L2_CID_EXPOSURE_AUTO_PRIORITY == 0x9A0903
    assert (v4l2.V4L2_CID_BRIGHTNESS, v4l2.V4L2_CID_CONTRAST, v4l2.V4L2_CID_SATURATION) == (
        0x980900, 0x980901, 0x980902)
    assert (v4l2.V4L2_CID_GAIN, v4l2.V4L2_CID_AUTO_WHITE_BALANCE,
            v4l2.V4L2_CID_WHITE_BALANCE_TEMPERATURE) == (0x980913, 0x98090C, 0x98091A)
    assert (v4l2.V4L2_CID_POWER_LINE_FREQUENCY, v4l2.V4L2_CID_BACKLIGHT_COMPENSATION,
            v4l2.V4L2_CID_SHARPNESS) == (0x980918, 0x98091C, 0x98091B)
    assert (v4l2.V4L2_EXPOSURE_AUTO, v4l2.V4L2_EXPOSURE_MANUAL,
            v4l2.V4L2_EXPOSURE_SHUTTER_PRIORITY, v4l2.V4L2_EXPOSURE_APERTURE_PRIORITY) == (
        0, 1, 2, 3)
    assert v4l2.V4L2_PIX_FMT_MJPEG == 0x47504A4D and v4l2.V4L2_PIX_FMT_YUYV == 0x56595559
    assert v4l2.V4L2_META_FMT_UVC == 0x48435655
    assert v4l2.V4L2_BUF_FLAG_ERROR == 0x40 and v4l2.V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC == 0x2000
    assert v4l2.V4L2_BUF_FLAG_TSTAMP_SRC_SOE == 0x10000
    assert v4l2.V4L2_CTRL_FLAG_NEXT_CTRL == 0x80000000 and v4l2.V4L2_CTRL_TYPE_CTRL_CLASS == 6
    assert v4l2.V4L2_CAP_TIMEPERFRAME == 0x1000 and v4l2.V4L2_CAP_META_CAPTURE == 0x00800000


def test_short_names_are_the_kernel_names():
    assert v4l2.CID_EXPOSURE_AUTO is v4l2.V4L2_CID_EXPOSURE_AUTO
    assert v4l2.CID_EXPOSURE_ABSOLUTE == 0x9A0902
    assert (v4l2.EXPOSURE_AUTO, v4l2.EXPOSURE_MANUAL, v4l2.EXPOSURE_SHUTTER_PRIORITY,
            v4l2.EXPOSURE_APERTURE_PRIORITY) == (0, 1, 2, 3)
    assert v4l2.BUF_FLAG_ERROR == 0x40 and v4l2.BUF_TYPE_VIDEO_CAPTURE == 1
    assert v4l2.MEMORY_MMAP == 1 and v4l2.CAP_VIDEO_CAPTURE == 1
    assert v4l2.CTRL_TYPE_MENU == 3 and v4l2.CTRL_FLAG_INACTIVE == 0x10
    for name in dir(v4l2):
        if name.startswith("V4L2_"):
            assert getattr(v4l2, name[5:]) == getattr(v4l2, name), name


def test_uvc_meta_buf_header():
    record = v4l2.uvc_meta_buf.from_buffer_copy(
        struct.pack("<QHBB", 123_456_789_000, 0x7FF, 12, 0x8D))
    assert (record.ns, record.sof, record.length, record.flags) == (123_456_789_000, 0x7FF,
                                                                    12, 0x8D)


# -- fourcc ----------------------------------------------------------------------------

@pytest.mark.parametrize("text, value", [("MJPG", 0x47504A4D), ("YUYV", 0x56595559),
                                         ("JPEG", 0x4745504A), ("UVCH", 0x48435655)])
def test_fourcc_round_trip(text, value):
    assert fourcc(text) == value
    assert fourcc_text(value) == text
    assert fourcc(value) == value     # an int passes through


def test_fourcc_short_codes_pad_with_spaces():
    assert fourcc("Y8") == fourcc("Y8  ") == 0x20203859
    assert fourcc_text(fourcc("Y8")) == "Y8"
    assert fourcc(fourcc_text(fourcc("Y16"))) == fourcc("Y16 ")


def test_fourcc_text_odd_values():
    assert fourcc_text(fourcc("YUYV") | (1 << 31)) == "YUYV-BE"
    assert fourcc_text(0) == "...."
    assert fourcc_text(0x01020304) == "...."


@pytest.mark.parametrize("bad", ["", "MJPEG", "MJéG", "M\nPG", None, True, b"MJPG",
                                 -1, 1 << 32])
def test_fourcc_rejects(bad):
    with pytest.raises(ValueError):
        fourcc(bad)


# -- control names ----------------------------------------------------------------------

def test_control_key_reproduces_every_known_key():
    for names in CTRL_NAMES.values():
        for name, key in names:
            assert control_key(name) == key


@pytest.mark.parametrize("name, key", [
    ("Exposure Time, Absolute", "exposure_time_absolute"),
    ("Exposure (Absolute)", "exposure_absolute"),
    ("  --Gain--  ", "gain"),
    ("White Balance Component, Auto", "white_balance_component_auto"),
    ("H.264 I-Frame Period", "h_264_i_frame_period"),
    ("LED1 Mode", "led1_mode"),
    ("Café Mode", "caf_mode"),
    (b"Auto Exposure", "auto_exposure"),
    ("", ""),
    (",;", ""),
])
def test_control_key_like_v4l2_ctl(name, key):
    assert control_key(name) == key


def test_aliases_cover_both_kernel_generations():
    pairs = [("auto_exposure", "exposure_auto", 0x9A0901),
             ("exposure_time_absolute", "exposure_absolute", 0x9A0902),
             ("exposure_dynamic_framerate", "exposure_auto_priority", 0x9A0903),
             ("white_balance_automatic", "white_balance_temperature_auto", 0x98090C)]
    for new, old, cid in pairs:
        assert CONTROL_ALIASES[new] == CONTROL_ALIASES[old] == cid
    assert CONTROL_ALIASES["white_balance_component_auto"] == 0x98090C
    for key in ("brightness", "contrast", "saturation", "gain", "white_balance_temperature",
                "power_line_frequency", "backlight_compensation", "sharpness"):
        assert CONTROL_ALIASES[key] == getattr(v4l2, "CID_" + key.upper())


@pytest.mark.parametrize("given, cid", [
    (0x9A0902, 0x9A0902), ("0x9a0902", 0x9A0902), ("0X9A0902", 0x9A0902),
    ("10094850", 10094850), (" exposure_absolute ", 0x9A0902),
    ("Exposure Time, Absolute", 0x9A0902), ("Auto Exposure", 0x9A0901),
    ("no_such_control", None), ("", None),
])
def test_control_id(given, cid):
    assert control_id(given) == cid


def test_control_id_refuses_bool():
    with pytest.raises(TypeError):
        control_id(True)


def test_control_clamp():
    exposure = Control(0x9A0902, "Exposure Time, Absolute", "exposure_time_absolute",
                       v4l2.CTRL_TYPE_INTEGER, 1, 5000, 1, 157, 0)
    assert [exposure.clamp(v) for v in (-5, 0, 1, 333, 333.4, 333.6, 5000, 9999)] == [
        1, 1, 1, 333, 333, 334, 5000, 5000]
    stepped = Control(1, "x", "x", v4l2.CTRL_TYPE_INTEGER, 10, 47, 5, 10, 0)
    # The grid is 10, 15, ..., 45 (47 is the maximum but off the grid).
    assert [stepped.clamp(v) for v in (0, 12, 13, 44, 47, 100)] == [10, 10, 15, 45, 45, 45]
    menu = Control(0x9A0901, "Auto Exposure", "auto_exposure", v4l2.CTRL_TYPE_MENU, 0, 3, 1,
                   3, 0, {1: "Manual Mode", 3: "Aperture Priority Mode"})
    assert menu.clamp(3) == 3
    with pytest.raises(ValueError):
        menu.clamp(0)
    assert hash(menu) == hash(menu)    # frozen, and hashable despite the menu dict


# -- the capture sequence -----------------------------------------------------------------

def test_capability_and_modes_of_the_elp():
    kernel, camera, device = opened()
    caps = device.capability()
    assert caps["driver"] == "uvcvideo"
    assert caps["card"] == "USB 2.0 Camera: HD USB Camera"
    assert caps["bus_info"] == "usb-0000:01:00.0-1.3"
    assert caps["version_text"] == "6.12.115"
    assert caps["device_caps"] & v4l2.CAP_VIDEO_CAPTURE
    assert not caps["device_caps"] & v4l2.CAP_META_CAPTURE
    assert device.formats() == [("MJPG", "Motion-JPEG"), ("YUYV", "YUYV 4:2:2")]
    sizes = device.frame_sizes("MJPG")
    assert sizes[:4] == [(1920, 1080), (1280, 720), (1024, 768), (640, 480)]
    assert len(sizes) == 7
    assert device.frame_intervals("MJPG", 1920, 1080) == [(1, 30)]
    assert device.frame_intervals("MJPG", 1280, 720) == [(1, 60)]
    (num, den), = device.frame_intervals("MJPG", 640, 480)
    assert round(den / num, 3) == 120.101           # v4l2-ctl's "120.101 fps"
    assert device.frame_intervals(v4l2.PIX_FMT_YUYV, 1920, 1080) == [(1, 6)]
    assert device.frame_intervals("MJPG", 1000, 1000) == []
    device.close()


def test_frame_sizes_of_an_unknown_format_are_empty():
    kernel, camera, device = opened()
    # The fake answers EINVAL for a format it does not have, as uvcvideo does:
    # the enumeration simply ends.
    assert device.frame_sizes("H264") == []


def test_stepwise_ranges_come_back_as_their_ends():
    kernel, camera, device = opened(stepwise=True)
    assert device.frame_sizes("MJPG") == [(160, 120), (1920, 1080)]
    assert device.frame_intervals("MJPG", 640, 480) == [(1, 60), (1, 5)]


def test_set_format_and_rate_report_what_the_driver_chose():
    kernel, camera, device = opened()
    actual = device.set_format(1280, 720, "MJPG")
    assert actual == {"width": 1280, "height": 720, "fourcc": "MJPG", "bytesperline": 0,
                      "sizeimage": 1280 * 720 * 2, "field": 1, "colorspace": 8}
    assert device.format() == actual
    assert device.frame_interval() == (1, 60)
    assert device.set_frame_interval(1, 60) == (1, 60)
    # A size it does not have: the nearest; a format it does not have: its first.
    assert device.set_format(1900, 1000, "H264")["fourcc"] == "MJPG"
    assert (camera.fmt[1], camera.fmt[2]) == (1920, 1080)
    # One interval per mode: asking for 60 fps at 1080p gets 30.
    assert device.set_frame_interval(1, 60) == (1, 30)
    yuyv = device.set_format(640, 480, "YUYV")
    assert (yuyv["fourcc"], yuyv["bytesperline"]) == ("YUYV", 1280)
    assert device.set_frame_interval(1, 30) == (1, 30)
    with pytest.raises(ValueError):
        device.set_frame_interval(0, 30)


def test_frame_interval_without_timeperframe_is_only_read():
    kernel, camera, device = opened(timeperframe=False)
    assert device.set_frame_interval(1, 60) == (1, 30)
    assert "S_PARM" not in kernel.calls


def test_frame_interval_unknown_when_the_driver_has_no_parm():
    kernel, camera, device = opened(parm=False)
    assert device.frame_interval() == (0, 0)
    assert device.set_frame_interval(1, 30) == (0, 0)


def test_whole_capture_sequence():
    kernel, camera, device = opened()
    device.set_format(1920, 1080, "MJPG")
    device.set_frame_interval(1, 30)
    del kernel.calls[:]
    assert device.start(4) == 4
    assert device.streaming and device.buffer_count == 4
    assert kernel.calls == (["REQBUFS"] + ["QUERYBUF", "mmap"] * 4 + ["QBUF"] * 4
                            + ["STREAMON"])
    assert camera.queued_count() == 4 and all(buf.mapped for buf in camera.buffers)

    rng = random.Random(1)
    sent = []
    for k in range(3):
        data = payload(rng, 200_000 + k)
        stamp = T0_US + k * 33_333
        camera.produce(data, stamp)
        sent.append((data, stamp))
    for k, (data, stamp) in enumerate(sent):
        frame = device.dequeue(0.5)
        assert isinstance(frame, Frame)
        assert type(frame.data) is bytes and frame.data == data
        assert (frame.index, frame.sequence, frame.bytesused) == (k, k, len(data))
        assert frame.timestamp_us == stamp
        assert frame.timestamp_clock == "monotonic"
        assert frame.timestamp_source == "start of exposure"
        assert not frame.error and not frame.empty
        assert camera.queued_count() == 4       # back with the driver already
    assert device.dequeue(0.0) is None           # nothing more
    assert kernel.waits[-1] == 0.0

    del kernel.calls[:]
    device.stop()
    assert kernel.calls == ["STREAMOFF", "REQBUFS"]
    assert not device.streaming and device.buffer_count == 0
    assert camera.buffers == [] and camera.owner is None
    device.close()
    assert kernel.fds == {}


def test_buffers_recycle_over_many_frames():
    kernel, camera, device = opened()
    device.set_format(640, 480, "MJPG")
    device.start(4)
    rng = random.Random(7)
    sizeimage = camera.sizeimage()
    expected = collections.deque()
    received = 0
    indices = set()
    stamp = T0_US
    for _ in range(2000):
        # The camera may run up to three frames ahead of the reader.
        for _ in range(rng.choice((0, 1, 1, 1, 2, 3))):
            if len(expected) < 4:
                data = payload(rng, rng.randrange(4, sizeimage // 8))
                stamp += 8326
                index = camera.produce(data, stamp, error=rng.random() < 0.01)
                assert index is not None
                expected.append((data, stamp, camera.sequence - 1, index))
        frame = device.dequeue(0.0)
        if not expected:
            assert frame is None
            continue
        data, sent_stamp, sequence, index = expected.popleft()
        assert frame.data == data and frame.timestamp_us == sent_stamp
        assert (frame.sequence, frame.index) == (sequence, index)
        assert camera.queued_count() == 4
        indices.add(frame.index)
        received += 1
    assert received > 1000 and camera.dropped == 0
    assert indices == {0, 1, 2, 3}                # every buffer came round, many times
    mappings = [buf.mapping for buf in camera.buffers]
    device.close()
    # Unmapped on the way out (a copy still holding the mapping would make
    # close() raise BufferError and REQBUFS 0 answer EBUSY).
    assert all(mapping.closed for mapping in mappings) and camera.buffers == []


def test_a_full_queue_drops_frames_and_the_sequence_shows_it():
    kernel, camera, device = opened()
    device.start(4)
    rng = random.Random(3)
    for k in range(6):
        camera.produce(payload(rng, 100), T0_US + k * 33_333)
    assert camera.dropped == 2                    # no buffer free for frames 4 and 5
    sequences = [device.dequeue(0.0).sequence for _ in range(4)]
    assert sequences == [0, 1, 2, 3]
    camera.produce(payload(rng, 100), T0_US + 6 * 33_333)
    assert device.dequeue(0.0).sequence == 6      # 4 and 5 never arrived


def test_error_flagged_and_empty_buffers_are_returned_and_requeued():
    kernel, camera, device = opened()
    device.start(4)
    camera.produce(b"\xFF\xD8broken", T0_US, error=True)
    camera.produce(b"", T0_US + 33_333)
    camera.produce(b"\xFF\xD8\xFF\xD9", T0_US + 66_666)
    broken = device.dequeue(0.0)
    assert broken.error and broken.data == b"\xFF\xD8broken"
    assert broken.flags & v4l2.BUF_FLAG_ERROR
    assert camera.queued_count() == 4
    empty = device.dequeue(0.0)
    assert empty.empty and empty.data == b"" and empty.bytesused == 0 and not empty.error
    assert camera.queued_count() == 4
    good = device.dequeue(0.0)
    assert good.data == b"\xFF\xD8\xFF\xD9" and not good.error


def test_the_buffer_goes_back_even_when_copying_fails():
    kernel, camera, device = opened()
    device.start(2)
    camera.produce(b"\xFF\xD8\xFF\xD9", T0_US)
    device._maps[0].close()     # the copy out of buffer 0 will fail
    with pytest.raises(ValueError):
        device.dequeue(0.0)
    assert camera.buffers[0].state == "queued"


@pytest.mark.parametrize("tv_us", [
    0, 999_999, 1_000_000, T0_US, 1_791_234_567_891_234, (1 << 62) + 999_999])
def test_timestamp_is_exact_integer_microseconds(tv_us):
    kernel, camera, device = opened()
    device.start(4)
    camera.produce(b"x", tv_us)
    frame = device.dequeue(0.0)
    assert type(frame.timestamp_us) is int and frame.timestamp_us == tv_us


def test_dequeue_waits_with_the_timeout_and_frames_can_arrive_meanwhile():
    kernel, camera, device = opened()
    device.start(4)
    assert device.dequeue(0.25) is None
    assert kernel.waits == [0.25]
    kernel.on_wait = lambda cam: cam.produce(b"late", T0_US)
    frame = device.dequeue(0.25)
    assert frame.data == b"late"


def test_a_spurious_wakeup_is_no_frame():
    kernel, camera, device = opened()
    device.start(4)
    kernel.spurious = 1
    assert device.dequeue(0.1) is None
    assert kernel.calls[-1] == "DQBUF"


def test_dequeue_before_start_is_an_error():
    kernel, camera, device = opened()
    with pytest.raises(V4l2Error):
        device.dequeue(0.0)


def test_start_twice_and_restart():
    kernel, camera, device = opened()
    assert device.start(4) == 4
    calls = len(kernel.calls)
    assert device.start(4) == 4                   # already streaming: nothing
    assert len(kernel.calls) == calls
    device.stop()
    device.stop()                                 # twice is fine
    assert device.start(3) == 3
    camera.produce(b"again", T0_US)
    assert device.dequeue(0.0).data == b"again"


def test_the_driver_may_grant_fewer_buffers():
    kernel, camera, device = opened(max_buffers=2)
    assert device.start(8) == 2
    assert camera.queued_count() == 2


def test_no_buffers_granted():
    kernel, camera, device = opened(max_buffers=0)
    with pytest.raises(V4l2Error) as error:
        device.start(4)
    assert error.value.errno == errno.ENOMEM
    assert not device.streaming


@pytest.mark.parametrize("bad", [0, -1, 33])
def test_buffer_count_is_checked(bad):
    kernel, camera, device = opened()
    with pytest.raises(ValueError):
        device.start(bad)


def test_streamon_enospc_says_usb_bandwidth_and_cleans_up():
    kernel, camera, device = opened()
    camera.enospc = True
    with pytest.raises(V4l2Error) as error:
        device.start(4)
    assert not isinstance(error.value, DeviceGone)
    assert error.value.errno == errno.ENOSPC
    assert "isochronous USB bandwidth" in str(error.value)
    assert "VIDIOC_STREAMON" in str(error.value)
    # Nothing left behind: unmapped and freed, so a retry can work.
    assert not device.streaming and device.buffer_count == 0
    assert camera.buffers == [] and kernel.calls[-1] == "REQBUFS"
    camera.enospc = False
    assert device.start(4) == 4


def test_settings_are_refused_while_streaming():
    kernel, camera, device = opened()
    device.start(4)
    with pytest.raises(V4l2Error) as error:
        device.set_format(1280, 720, "MJPG")
    assert error.value.errno == errno.EBUSY
    with pytest.raises(V4l2Error) as error:
        device.set_frame_interval(1, 60)
    assert error.value.errno == errno.EBUSY


# -- the camera going away ----------------------------------------------------------------

def test_unplug_while_waiting_is_device_gone():
    kernel, camera, device = opened()
    device.start(4)
    camera.unplug()
    with pytest.raises(DeviceGone) as error:
        device.dequeue(1.0)
    assert isinstance(error.value, V4l2Error) and isinstance(error.value, OSError)
    assert error.value.errno == errno.ENODEV
    assert "/dev/video0" in str(error.value)
    mappings = [buf.mapping for buf in camera.buffers]
    device.close()                                # no exception on the way out
    assert all(mapping.closed for mapping in mappings)
    assert kernel.fds == {}
    device.close()


@pytest.mark.parametrize("code", [errno.ENODEV, errno.ENXIO])
def test_both_unplug_errnos_are_device_gone_everywhere(code):
    # While streaming (poll says readable, DQBUF fails), and for any call after.
    kernel, camera, device = opened()
    device.start(4)
    camera.unplug(code)
    with pytest.raises(DeviceGone) as error:
        device.dequeue(0.0)
    assert error.value.errno == code
    for call in (device.capability, device.controls, lambda: device.get_control("gain")):
        with pytest.raises(DeviceGone) as error:
            call()
        assert error.value.errno == code
    device.close()
    assert kernel.fds == {}
    with pytest.raises(DeviceGone):
        V4l2Device("/dev/video0", kernel).open()


@pytest.mark.parametrize("code, gone", [(errno.EBADF, True), (errno.ENODEV, True),
                                        (errno.ENOMEM, False)])
def test_a_failing_poll(code, gone):
    # EBADF from poll means the descriptor went with the device; anything
    # else (out of memory) is an error, not a reason to reopen.
    kernel, camera, device = opened()
    device.start(4)
    kernel.poll_error = code
    with pytest.raises(V4l2Error) as error:
        device.dequeue(0.1)
    assert isinstance(error.value, DeviceGone) is gone
    assert error.value.errno == code and "poll" in str(error.value)
    assert "DQBUF" not in kernel.calls          # never reached
    camera.produce(b"still fine", T0_US)         # the stream itself was untouched
    assert device.dequeue(0.0).data == b"still fine"


def test_bytesused_beyond_the_buffer_is_clamped_to_it():
    # A driver claiming more than the buffer holds must not make the copy
    # read past the mapping; the claim itself is reported as is.
    kernel, camera, device = opened()
    device.set_format(320, 240, "MJPG")
    device.start(2)
    length = camera.buffers[0].length
    camera.produce(b"\xFF\xD8" + b"\x11" * 100, T0_US)
    buf = camera.done[-1]
    buf.meta = (length + 4096,) + buf.meta[1:]
    frame = device.dequeue(0.0)
    assert frame.bytesused == length + 4096
    assert len(frame.data) == length and frame.data[:102] == b"\xFF\xD8" + b"\x11" * 100
    assert camera.queued_count() == 2


def test_unplug_between_dequeue_and_requeue_is_device_gone():
    kernel, camera, device = opened()
    device.start(4)
    camera.produce(b"last", T0_US)
    camera.unplug_after_dqbuf = True
    with pytest.raises(DeviceGone):
        device.dequeue(0.0)


def test_a_failed_queue_is_device_gone():
    kernel, camera, device = opened()
    device.start(4)
    camera.queue_error = True
    with pytest.raises(DeviceGone) as error:
        device.dequeue(0.0)
    assert error.value.errno == errno.EIO
    assert "disconnected" in str(error.value)


def test_other_failures_are_not_device_gone():
    kernel, camera, device = opened()
    device.start(4)
    camera.owner = 12345            # the queue now belongs to someone else: EINVAL
    camera.produce(b"x", T0_US)
    with pytest.raises(V4l2Error) as error:
        device.dequeue(0.0)
    assert not isinstance(error.value, DeviceGone)
    assert error.value.errno == errno.EINVAL


def test_ioctls_after_unplug_are_device_gone():
    kernel, camera, device = opened()
    camera.unplug()
    with pytest.raises(DeviceGone):
        device.capability()
    with pytest.raises(DeviceGone):
        device.start(4)


# -- opening ------------------------------------------------------------------------------

def test_the_metadata_node_is_refused_with_a_hint():
    kernel, camera = elp_kernel()
    device = V4l2Device("/dev/video1", kernel)
    with pytest.raises(V4l2Error) as error:
        device.open()
    assert "metadata" in str(error.value) and "/dev/video1" in str(error.value)
    assert kernel.fds == {} and device.fd is None
    # Asked for what it is, it answers.
    device.open(require_capture=False)
    assert device.capability()["device_caps"] & v4l2.CAP_META_CAPTURE
    assert device.formats() == []    # no VIDEO_CAPTURE formats on it
    device.close()


@pytest.mark.parametrize("setup, code, cls, text", [
    ("missing", errno.ENOENT, V4l2Error, "no such device"),
    ("denied", errno.EACCES, V4l2Error, "c 81:* rmw"),
    ("gone", errno.ENODEV, DeviceGone, "/dev/video0"),
])
def test_open_failures(setup, code, cls, text):
    kernel, camera = elp_kernel()
    path = "/dev/video0"
    if setup == "missing":
        path = "/dev/video7"
    elif setup == "denied":
        kernel.denied.add(path)
    else:
        camera.unplug()
    with pytest.raises(cls) as error:
        V4l2Device(path, kernel).open()
    assert error.value.errno == code and text in str(error.value)


def test_not_a_v4l2_device():
    kernel = FakeKernel({"/dev/video3": FakeNode(None, "notv4l2")})
    with pytest.raises(V4l2Error) as error:
        V4l2Device("/dev/video3", kernel).open()
    assert error.value.errno == errno.ENOTTY
    assert kernel.fds == {}


def test_a_32_bit_python_is_refused(monkeypatch):
    kernel, camera = elp_kernel()
    monkeypatch.setattr(v4l2, "LP64", False)
    with pytest.raises(V4l2Error) as error:
        V4l2Device("/dev/video0", kernel).open()
    assert "64-bit" in str(error.value) and kernel.fds == {}


def test_open_close_fileno_and_context_manager():
    kernel, camera = elp_kernel()
    device = V4l2Device("/dev/video0", kernel)
    with pytest.raises(V4l2Error):
        device.fileno()
    with pytest.raises(V4l2Error) as error:
        device.capability()
    assert error.value.errno == errno.EBADF
    with device as same:
        assert same is device and device.fileno() in kernel.fds
        assert device.open() is device             # opening twice: the same fd
        assert len(kernel.fds) == 1
    assert device.fd is None and kernel.fds == {}


# -- controls -----------------------------------------------------------------------------

def test_controls_enumerate_with_menus_skipping_classes_and_disabled():
    kernel, camera, device = opened()
    controls = device.controls()
    assert list(controls) == [
        "brightness", "contrast", "saturation", "hue", "white_balance_automatic", "gamma",
        "gain", "power_line_frequency", "white_balance_temperature", "sharpness",
        "backlight_compensation", "auto_exposure", "exposure_time_absolute",
        "exposure_dynamic_framerate"]
    auto = controls["auto_exposure"]
    assert auto.id == v4l2.CID_EXPOSURE_AUTO and auto.type == v4l2.CTRL_TYPE_MENU
    assert auto.menu == {1: "Manual Mode", 3: "Aperture Priority Mode"}
    assert controls["power_line_frequency"].menu == {0: "Disabled", 1: "50 Hz", 2: "60 Hz"}
    exposure = controls["exposure_time_absolute"]
    assert (exposure.minimum, exposure.maximum, exposure.step) == (1, 5000, 1)
    assert exposure.inactive                     # auto exposure at power-up
    assert controls["brightness"].default == -8193    # GET_DEF garbage, reported as is
    assert controls["brightness"].menu == {}
    assert not controls["gain"].read_only


def test_controls_on_a_kernel_with_the_old_names():
    kernel, camera, device = opened(names="old")
    controls = device.controls()
    assert {"exposure_auto", "exposure_absolute", "exposure_auto_priority",
            "white_balance_temperature_auto"} <= set(controls)
    assert "auto_exposure" not in controls
    # Found by either name, by id, by id text, or by the device's own name.
    for key in ("auto_exposure", "exposure_auto", 0x9A0901, "0x9a0901", "Exposure, Auto"):
        assert device.find_control(key).id == 0x9A0901
    assert device.find_control("exposure_time_absolute").key == "exposure_absolute"


def test_find_control_on_a_new_kernel_by_old_name():
    kernel, camera, device = opened()
    assert device.find_control("exposure_auto_priority").key == "exposure_dynamic_framerate"
    assert device.find_control("white_balance_temperature_auto").id == 0x98090C
    assert device.find_control("no_such_control") is None
    assert device.find_control(0x9A090A) is None       # disabled: not usable
    assert device.find_control(0x12345678) is None


def test_get_and_set_controls_like_uvcvideo():
    kernel, camera, device = opened()
    assert device.get_control(v4l2.CID_EXPOSURE_AUTO_PRIORITY) == 1     # powers up at 1
    assert device.set_control(v4l2.CID_EXPOSURE_AUTO_PRIORITY, 0) == 0
    # The exposure time is refused until the mode is manual.
    with pytest.raises(V4l2Error) as error:
        device.set_control(v4l2.CID_EXPOSURE_ABSOLUTE, 50)
    assert error.value.errno == errno.EACCES and "0x009a0902" in str(error.value)
    # Mode 0 (Auto) does not exist on the ELP.
    with pytest.raises(V4l2Error) as error:
        device.set_control("auto_exposure", v4l2.EXPOSURE_AUTO)
    assert error.value.errno == errno.ERANGE
    assert device.set_control("exposure_auto", v4l2.EXPOSURE_MANUAL) == 1
    assert not device.find_control("exposure_time_absolute").inactive
    assert device.set_control("exposure_time_absolute", 333) == 333
    assert device.get_control("exposure_absolute") == 333
    assert device.set_control(v4l2.CID_EXPOSURE_ABSOLUTE, 0) == 1        # clamped by the driver
    assert device.set_control(v4l2.CID_EXPOSURE_ABSOLUTE, 99999) == 5000
    assert device.set_control("0x9a0901", v4l2.EXPOSURE_APERTURE_PRIORITY) == 3
    with pytest.raises(V4l2Error) as error:
        device.get_control("no_such_control")
    assert error.value.errno == errno.EINVAL
    with pytest.raises(V4l2Error):
        device.get_control(0x12345678)
    with pytest.raises(ValueError):
        device.set_control(v4l2.CID_GAIN, 1 << 31)
    assert device.set_control(v4l2.CID_GAIN, -(1 << 31)) == 0            # clamped to 0..100


def test_controls_of_a_driver_without_next_ctrl():
    kernel, camera, device = opened(next_ctrl=False)
    controls = device.controls()
    assert controls["auto_exposure"].menu == {1: "Manual Mode", 3: "Aperture Priority Mode"}
    assert {"brightness", "gain", "exposure_time_absolute"} <= set(controls)
    assert "focus_absolute" not in controls


def test_two_controls_of_one_name_are_both_kept():
    twin = (0x009A0920, dict(name="Gain", type=T_INTEGER, min=0, max=10, step=1, default=0,
                             flags=0, menu={}, value=0))
    kernel, camera, device = opened(extra_controls=[twin])
    controls = device.controls()
    assert controls["gain"].id == 0x980913
    assert controls["gain_0x009a0920"].id == 0x009A0920


def test_integer_menus_name_entries_by_value():
    menu = (0x009A0921, dict(name="Link Frequency", type=T_INTEGER_MENU, min=0, max=1, step=1,
                             default=0, flags=0, menu={0: 420_000_000, 1: 840_000_000}, value=0))
    kernel, camera, device = opened(extra_controls=[menu])
    assert device.controls()["link_frequency"].menu == {0: "420000000", 1: "840000000"}


# A camera that cannot describe one of its controls. uvcvideo fills a
# control's default, minimum, maximum and step from the camera at its first
# QUERYCTRL; a camera that stalls one of those requests turns that QUERYCTRL
# into EIO, EPIPE, EBUSY, EACCES, ... instead of an answer, and with
# NEXT_CTRL the walk gets the error, not the failing control's id.

ELP_KEYS = [
    "brightness", "contrast", "saturation", "hue", "white_balance_automatic", "gamma", "gain",
    "power_line_frequency", "white_balance_temperature", "sharpness", "backlight_compensation",
    "auto_exposure", "exposure_time_absolute", "exposure_dynamic_framerate"]
HUE = 0x980903
XU = 0x0A046D01     # a vendor extension unit's control, mapped past every standard id


def xu_control():
    return XU, dict(name="LED1 Mode", type=T_INTEGER, min=0, max=3, step=1, default=0, flags=0,
                    menu={}, value=0)


@pytest.mark.parametrize("code", [errno.EIO, errno.EPIPE, errno.EACCES, errno.ENOTTY])
def test_a_control_the_camera_cannot_describe_is_left_out_and_reported(code):
    kernel, camera, device = opened()
    camera.query_errors[HUE] = code
    controls = device.controls()
    # Every other control, the ones after Hue included, menus and all.
    assert list(controls) == [key for key in ELP_KEYS if key != "hue"]
    assert controls["auto_exposure"].menu == {1: "Manual Mode", 3: "Aperture Priority Mode"}
    assert controls["exposure_time_absolute"].maximum == 5000
    # The walk's error (which cannot say which control), then Hue's own, by id.
    (walk_id, walk_error), (cid, error) = device.control_errors
    assert walk_id is None and cid == HUE
    for exc in (walk_error, error):
        assert isinstance(exc, V4l2Error) and not isinstance(exc, DeviceGone)
        assert exc.errno == code and "/dev/video0" in str(exc)
    assert "after 0x00980902" in str(walk_error) and "QUERYCTRL 0x00980903" in str(error)
    assert camera.queried[HUE] == 2      # once by the walk, once by id: no more
    # The device is still usable, and each call starts a fresh list.
    assert device.find_control("exposure_auto").id == v4l2.CID_EXPOSURE_AUTO
    assert device.set_control("exposure_auto", v4l2.EXPOSURE_MANUAL) == 1
    camera.query_errors.clear()
    assert list(device.controls()) == ELP_KEYS and device.control_errors == []


def test_a_control_that_fails_once_is_found_by_id():
    # uvcvideo keeps what a successful query read, so a one-off stall costs
    # only the walk.
    kernel, camera, device = opened()
    camera.query_errors[HUE] = [errno.EIO]
    assert list(device.controls()) == ELP_KEYS
    assert [cid for cid, _ in device.control_errors] == [None]


def test_after_a_failure_the_standard_ids_are_asked_and_the_walk_carries_on():
    focus_auto = (0x9A090C, dict(name="Focus, Automatic Continuous", type=T_BOOLEAN, min=0,
                                 max=1, step=1, default=1, flags=0, menu={}, value=1))
    kernel, camera, device = opened(extra_controls=[focus_auto, xu_control()])
    camera.query_errors[HUE] = errno.EIO
    controls = device.controls()
    assert "hue" not in controls
    assert controls["focus_automatic_continuous"].id == 0x9A090C   # standard, no alias here
    assert controls["led1_mode"].id == XU                          # past them: walked to
    assert [cid for cid, _ in device.control_errors] == [None, HUE]
    assert camera.queried[XU] == 1


def test_a_failing_control_past_the_standard_ids_is_met_once():
    kernel, camera, device = opened(extra_controls=[xu_control()])
    camera.query_errors[XU] = errno.EPIPE
    assert list(device.controls()) == ELP_KEYS
    (cid, error), = device.control_errors
    assert cid is None and error.errno == errno.EPIPE and "after 0x009a090a" in str(error)
    # No standard id lies between: walking on after them would stall on it again.
    assert camera.queried[XU] == 1


def test_a_failing_control_on_a_driver_without_next_ctrl():
    kernel, camera, device = opened(next_ctrl=False)
    camera.query_errors[HUE] = errno.EIO
    assert list(device.controls()) == [key for key in ELP_KEYS if key != "hue"]
    assert [cid for cid, _ in device.control_errors] == [HUE]


@pytest.mark.parametrize("code", [errno.ENODEV, errno.ENXIO])
def test_the_camera_going_away_while_controls_are_listed_is_device_gone(code):
    kernel, camera, device = opened()
    camera.query_errors[HUE] = code             # during the walk
    with pytest.raises(DeviceGone) as error:
        device.controls()
    assert error.value.errno == code
    camera.query_errors.update({HUE: errno.EIO, v4l2.CID_EXPOSURE_ABSOLUTE: code})
    with pytest.raises(DeviceGone) as error:   # during the queries by id after it
        device.controls()
    assert error.value.errno == code and "0x009a0902" in str(error.value)


# -- discovery ----------------------------------------------------------------------------

def test_list_capture_devices_skips_metadata_nodes(tmp_path):
    elp = FakeCamera()
    laptop = FakeCamera(card="Integrated Camera", bus_info="usb-0000:00:14.0-8",
                        formats=[(YUYV, "YUYV 4:2:2", 0, ELP_YUYV)])
    nodes = {"video0": FakeNode(elp), "video1": FakeNode(elp, "meta"),
             "video2": FakeNode(laptop), "video3": FakeNode(laptop, "meta"),
             "video10": FakeNode(None, "notv4l2"), "video11": FakeNode(elp)}
    for name in list(nodes) + ["video", "videoX", "vbi0", "media0"]:
        (tmp_path / name).write_bytes(b"")
    by_id = tmp_path / "v4l" / "by-id"
    by_id.mkdir(parents=True)
    os.symlink("../../video0", by_id / "usb-HD_USB_Camera_HD_USB_Camera-video-index0")
    os.symlink("../../video1", by_id / "usb-HD_USB_Camera_HD_USB_Camera-video-index1")
    kernel = FakeKernel({str(tmp_path / name): node for name, node in nodes.items()})
    kernel.denied.add(str(tmp_path / "video11"))
    errors = []
    found = list_capture_devices(str(tmp_path), kernel, errors)
    assert [entry["path"] for entry in found] == [str(tmp_path / "video0"),
                                                  str(tmp_path / "video2")]
    assert found[0]["card"] == "USB 2.0 Camera: HD USB Camera"
    assert found[0]["driver"] == "uvcvideo" and found[0]["bus_info"] == "usb-0000:01:00.0-1.3"
    assert found[0]["formats"] == ["MJPG", "YUYV"]
    assert found[0]["links"] == [str(by_id / "usb-HD_USB_Camera_HD_USB_Camera-video-index0")]
    assert found[1]["formats"] == ["YUYV"] and found[1]["links"] == []
    # video10 is not V4L2 at all, video11 is not ours to open: both said why.
    assert [path for path, _ in errors] == [str(tmp_path / "video10"),
                                            str(tmp_path / "video11")]
    assert "permission denied" in errors[1][1]
    assert kernel.fds == {}
    assert list_capture_devices(str(tmp_path), kernel) == found   # errors are optional


def test_list_capture_devices_without_a_dev_dir(tmp_path):
    assert list_capture_devices(str(tmp_path / "nowhere"), FakeKernel()) == []
    assert list_capture_devices(str(tmp_path), FakeKernel()) == []


def test_uvc_parameter(tmp_path):
    folder = tmp_path / "module" / "uvcvideo" / "parameters"
    folder.mkdir(parents=True)
    (folder / "clock").write_text("CLOCK_MONOTONIC\n")
    (folder / "hwtimestamps").write_text("0\n")
    assert uvc_parameter("clock", str(tmp_path)) == "CLOCK_MONOTONIC"
    assert uvc_parameter("hwtimestamps", str(tmp_path)) == "0"
    assert uvc_parameter("nodrop", str(tmp_path)) is None
    assert uvc_parameter("clock", str(tmp_path / "elsewhere")) is None
    for bad in ("", ".", "..", "../clock", "a/b"):
        with pytest.raises(ValueError):
            uvc_parameter(bad, str(tmp_path))


# -- frames -------------------------------------------------------------------------------

@pytest.mark.parametrize("flags, clock, source", [
    (0x2000 | 0x10000, "monotonic", "start of exposure"),
    (0x2000, "monotonic", "end of frame"),
    (0x4000, "copy", "end of frame"),
    (0x0000, "unknown", "end of frame"),
    (0x6000 | 0x20000, "unknown", "?"),
])
def test_frame_timestamp_flags(flags, clock, source):
    frame = Frame(data=b"", index=0, sequence=0, timestamp_us=0, flags=flags, bytesused=0)
    assert (frame.timestamp_clock, frame.timestamp_source) == (clock, source)
    assert v4l2.timestamp_clock(flags) == clock and v4l2.timestamp_source(flags) == source


# -- the real kernel's mechanics (on this machine's own devices) ---------------------------

class winsize(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_ushort), ("cols", ctypes.c_ushort),
                ("xpixel", ctypes.c_ushort), ("ypixel", ctypes.c_ushort)]


def test_syscalls_ioctl_writes_into_the_ctypes_structure():
    # The mechanism every V4L2 call relies on, on a real kernel: the answer
    # lands in the structure passed in.
    master, slave = os.openpty()
    try:
        calls = Syscalls()
        calls.ioctl(slave, termios.TIOCSWINSZ, winsize(37, 101, 0, 0))
        answer = winsize()
        assert calls.ioctl(slave, termios.TIOCGWINSZ, answer) == 0
        assert (answer.rows, answer.cols) == (37, 101)
        # A request number with bit 31 set is an int like any other: the
        # pty just does not know it.
        with pytest.raises(OSError) as error:
            calls.ioctl(slave, v4l2.VIDIOC_DQBUF, v4l2.v4l2_buffer())
        assert error.value.errno == errno.ENOTTY
    finally:
        os.close(master)
        os.close(slave)


def test_syscalls_ioctl_retries_after_a_signal(monkeypatch):
    attempts = []

    def interrupted(fd, request, arg, mutate):
        attempts.append((fd, request, mutate))
        if len(attempts) < 3:
            raise InterruptedError(errno.EINTR, "Interrupted system call")
        return 0
    monkeypatch.setattr(v4l2.fcntl, "ioctl", interrupted)
    assert Syscalls().ioctl(5, v4l2.VIDIOC_QBUF, v4l2.v4l2_buffer()) == 0
    assert attempts == [(5, v4l2.VIDIOC_QBUF, True)] * 3


def test_syscalls_ioctl_passes_other_errors(monkeypatch):
    def busy(fd, request, arg, mutate):
        raise OSError(errno.EBUSY, "Device or resource busy")
    monkeypatch.setattr(v4l2.fcntl, "ioctl", busy)
    with pytest.raises(OSError) as error:
        Syscalls().ioctl(5, v4l2.VIDIOC_S_FMT, v4l2.v4l2_format())
    assert error.value.errno == errno.EBUSY


def test_syscalls_open_flags(monkeypatch):
    seen = []
    monkeypatch.setattr(v4l2.os, "open", lambda path, flags: seen.append((path, flags)) or 42)
    assert Syscalls().open("/dev/video0") == 42
    path, flags = seen[0]
    assert path == "/dev/video0"
    assert flags & os.O_RDWR and flags & os.O_NONBLOCK and flags & os.O_CLOEXEC


def test_syscalls_mmap_is_shared_and_writable(monkeypatch):
    seen = []

    def fake_mmap(fd, length, flags, prot, offset=0):
        seen.append((fd, length, flags, prot, offset))
        return "mapping"
    monkeypatch.setattr(v4l2.mmap, "mmap", fake_mmap)
    assert Syscalls().mmap(7, 4_147_200, 3 * 4_149_248) == "mapping"
    assert seen == [(7, 4_147_200, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                     3 * 4_149_248)]


def test_syscalls_select_on_a_pipe():
    read_end, write_end = os.pipe()
    try:
        calls = Syscalls()
        assert calls.select(read_end, 0.0) is False
        assert calls.select(read_end, 0.01) is False
        os.write(write_end, b"x")
        assert calls.select(read_end, 0.0) is True
        assert calls.select(read_end, None) is True
    finally:
        os.close(read_end)
        os.close(write_end)


def test_syscalls_select_falls_back_to_select(monkeypatch):
    monkeypatch.delattr(v4l2.select, "poll", raising=False)
    read_end, write_end = os.pipe()
    try:
        assert Syscalls().select(read_end, 0.0) is False
        os.write(write_end, b"x")
        assert Syscalls().select(read_end, 0.0) is True
    finally:
        os.close(read_end)
        os.close(write_end)


def test_module_imports_cleanly_with_warnings_as_errors():
    # A fresh interpreter, so a DeprecationWarning at import (ctypes' _pack_
    # without _layout_ on Python 3.14+, say) fails here and not on a Pi.
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run([sys.executable, "-W", "error", "-c", "import bear_ptp_camera.v4l2"],
                            cwd=package_root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

"""The V4L2 capture interface through ctypes, and a capture device on it (no ROS).

A UVC camera is driven here the way any V4L2 client drives it: open the
node, pick a format and a frame interval, set the controls, map a handful of
kernel buffers, and then dequeue a filled buffer, copy the frame out and
queue the buffer straight back. Doing it in pure Python (ctypes structures
passed to fcntl.ioctl, buffers mapped with mmap) keeps the Raspberry Pi's
container free of OpenCV, libv4l and pip packages, and lets the kernel's
own frame timestamp and sequence number through untouched, which the
timing depends on.

The layouts are those of include/uapi/linux/videodev2.h for 64-bit Linux
(x86_64 and aarch64: long and pointers 8 bytes, struct timeval 16). Every
size, offset, ioctl number and constant below was checked against the v6.6
and v5.15 headers compiled with clang (the research notes); the tests assert
the ioctl numbers against those literal values. The numbers are computed
from ctypes.sizeof as the C macros compute them from sizeof, so a struct
laid out wrongly shows up as a wrong ioctl number in the tests instead of
ENOTTY on the Pi. A 32-bit Python lays these out differently (and the
kernel would need its compat ioctls), so V4l2Device.open refuses one;
importing still works everywhere, macOS included, for the tests.

What the kernel's frame timestamp means for uvcvideo (the research):
CLOCK_MONOTONIC at microsecond resolution, taken when the host processed
the first USB packet of the frame, 0..4 ms after the packet arrived (32
packet URBs). The buffer says TSTAMP_SRC_SOE, start of exposure; that is not
true. This module only reports the stamp and its flags; timing.FrameClock
and the calibrated delay turn it into an exposure instant.

Everything Linux-only (ioctl, mmap, poll) goes through a Syscalls object,
so the tests can stand a fake kernel in its place.
"""

import ctypes
import errno
import fcntl
import mmap
import os
import re
import select
from ctypes import (Structure, Union, c_char, c_int, c_int32, c_int64, c_long, c_uint8, c_uint16,
                    c_uint32, c_uint64, c_ulong, c_void_p, sizeof)
from dataclasses import dataclass, field

# The layouts below hold for LP64 only (see the module docstring).
LP64 = sizeof(c_long) == 8 and sizeof(c_void_p) == 8

# ------------------------------------------------------------------------------ ioctl encoding
# include/uapi/asm-generic/ioctl.h, which both x86_64 and arm64 use: the
# request number packs a direction (2 bits), the argument's size (14 bits),
# a type letter ('V' for V4L2) and a number.
_IOC_NRBITS, _IOC_TYPEBITS, _IOC_SIZEBITS, _IOC_DIRBITS = 8, 8, 14, 2
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS      # 8
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS  # 16
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS   # 30
IOC_NONE, IOC_WRITE, IOC_READ = 0, 1, 2


def _IOC(direction, letter, number, size):
    if not 0 <= size < (1 << _IOC_SIZEBITS):
        raise ValueError("ioctl argument of %d bytes does not fit the size field" % size)
    return ((direction << _IOC_DIRSHIFT) | (ord(letter) << _IOC_TYPESHIFT)
            | (number << _IOC_NRSHIFT) | (size << _IOC_SIZESHIFT))


def _IOR(letter, number, ctype):
    return _IOC(IOC_READ, letter, number, sizeof(ctype))


def _IOW(letter, number, ctype):
    return _IOC(IOC_WRITE, letter, number, sizeof(ctype))


def _IOWR(letter, number, ctype):
    return _IOC(IOC_READ | IOC_WRITE, letter, number, sizeof(ctype))


def ioc_size(request):
    """The argument size (bytes) a request number was made for."""
    return (request >> _IOC_SIZESHIFT) & ((1 << _IOC_SIZEBITS) - 1)


def ioc_dir(request):
    """IOC_NONE, IOC_WRITE (user -> kernel), IOC_READ (kernel -> user) or both."""
    return (request >> _IOC_DIRSHIFT) & ((1 << _IOC_DIRBITS) - 1)


# ------------------------------------------------------------------------------ fourcc

def fourcc(code):
    """'MJPG' -> 0x47504A4D, as the kernel's v4l2_fourcc(): the first
    character in the lowest byte. Codes shorter than four characters are
    padded with spaces, as the kernel's own ('Y8  ' is GREY's cousin)."""
    if isinstance(code, int) and not isinstance(code, bool):
        if not 0 <= code <= 0xFFFFFFFF:
            raise ValueError("fourcc %#x does not fit 32 bits" % code)
        return code
    if not isinstance(code, str) or not 1 <= len(code) <= 4 or not all(
            32 <= ord(ch) < 127 for ch in code):
        raise ValueError("fourcc %r: need 1 to 4 printable ASCII characters" % (code,))
    text = code.ljust(4)
    return ord(text[0]) | (ord(text[1]) << 8) | (ord(text[2]) << 16) | (ord(text[3]) << 24)


def fourcc_text(value):
    """0x47504A4D -> 'MJPG'. Trailing padding spaces are dropped (fourcc()
    puts them back); an unprintable byte shows as '.'; bit 31 (the kernel's
    big-endian variant flag) adds '-BE' as v4l2-ctl prints it."""
    value = int(value)
    chars = []
    for i in range(4):
        byte = (value >> (8 * i)) & 0xFF
        if i == 3:
            byte &= 0x7F
        chars.append(chr(byte) if 32 <= byte < 127 else ".")
    text = "".join(chars).rstrip(" ")
    return text + "-BE" if value & (1 << 31) else text


# ------------------------------------------------------------------------------ structures

class timeval(Structure):                      # glibc LP64: time_t and suseconds_t are long
    _fields_ = [("tv_sec", c_long), ("tv_usec", c_long)]                       # 16, align 8


class v4l2_capability(Structure):              # 104
    _fields_ = [("driver", c_char * 16), ("card", c_char * 32), ("bus_info", c_char * 32),
                ("version", c_uint32), ("capabilities", c_uint32), ("device_caps", c_uint32),
                ("reserved", c_uint32 * 3)]


class v4l2_fmtdesc(Structure):                 # 64
    _fields_ = [("index", c_uint32), ("type", c_uint32), ("flags", c_uint32),
                ("description", c_char * 32), ("pixelformat", c_uint32), ("mbus_code", c_uint32),
                ("reserved", c_uint32 * 3)]


class _v4l2_pix_format_enc(Union):
    _fields_ = [("ycbcr_enc", c_uint32), ("hsv_enc", c_uint32)]


class v4l2_pix_format(Structure):              # 48
    _anonymous_ = ("_enc",)
    _fields_ = [("width", c_uint32), ("height", c_uint32), ("pixelformat", c_uint32),
                ("field", c_uint32), ("bytesperline", c_uint32), ("sizeimage", c_uint32),
                ("colorspace", c_uint32), ("priv", c_uint32), ("flags", c_uint32),
                ("_enc", _v4l2_pix_format_enc), ("quantization", c_uint32),
                ("xfer_func", c_uint32)]


class v4l2_rect(Structure):                    # 16
    _fields_ = [("left", c_int32), ("top", c_int32), ("width", c_uint32), ("height", c_uint32)]


class v4l2_clip(Structure):                    # 24, align 8
    pass


v4l2_clip._fields_ = [("c", v4l2_rect), ("next", ctypes.POINTER(v4l2_clip))]


class v4l2_window(Structure):                  # 56, align 8
    # Never used for capture, but it must be in the union below: its
    # pointers make the union 8-byte aligned, which puts v4l2_format.fmt at
    # offset 8 (not 4) and the struct at 208 bytes. Without it S_FMT/G_FMT
    # get the wrong ioctl numbers and the kernel answers ENOTTY.
    _fields_ = [("w", v4l2_rect), ("field", c_uint32), ("chromakey", c_uint32),
                ("clips", ctypes.POINTER(v4l2_clip)), ("clipcount", c_uint32),
                ("bitmap", c_void_p), ("global_alpha", c_uint8)]


class _v4l2_format_fmt(Union):                 # 200, align 8
    # pix_mp/vbi/sliced/sdr/meta omitted: all are <= 200 bytes, align <= 8.
    _fields_ = [("pix", v4l2_pix_format), ("win", v4l2_window), ("raw_data", c_uint8 * 200)]


class v4l2_format(Structure):                  # 208, align 8; fmt at offset 8
    _fields_ = [("type", c_uint32), ("fmt", _v4l2_format_fmt)]


class v4l2_fract(Structure):                   # 8
    _fields_ = [("numerator", c_uint32), ("denominator", c_uint32)]


class v4l2_captureparm(Structure):             # 40
    _fields_ = [("capability", c_uint32), ("capturemode", c_uint32), ("timeperframe", v4l2_fract),
                ("extendedmode", c_uint32), ("readbuffers", c_uint32), ("reserved", c_uint32 * 4)]


class v4l2_outputparm(Structure):              # 40
    _fields_ = [("capability", c_uint32), ("outputmode", c_uint32), ("timeperframe", v4l2_fract),
                ("extendedmode", c_uint32), ("writebuffers", c_uint32), ("reserved", c_uint32 * 4)]


class _v4l2_streamparm_parm(Union):            # 200, align 4
    _fields_ = [("capture", v4l2_captureparm), ("output", v4l2_outputparm),
                ("raw_data", c_uint8 * 200)]


class v4l2_streamparm(Structure):              # 204, align 4; parm at offset 4
    _fields_ = [("type", c_uint32), ("parm", _v4l2_streamparm_parm)]


class v4l2_requestbuffers(Structure):          # 20
    # v6.6 layout. v5.15 has `__u32 reserved[1]` where flags + reserved[3]
    # are: same size and ioctl number, and zero (ctypes' default) is right
    # for both.
    _fields_ = [("count", c_uint32), ("type", c_uint32), ("memory", c_uint32),
                ("capabilities", c_uint32), ("flags", c_uint8), ("reserved", c_uint8 * 3)]


class v4l2_timecode(Structure):                # 16
    _fields_ = [("type", c_uint32), ("flags", c_uint32), ("frames", c_uint8), ("seconds", c_uint8),
                ("minutes", c_uint8), ("hours", c_uint8), ("userbits", c_uint8 * 4)]


class _v4l2_buffer_m(Union):                   # 8, align 8
    _fields_ = [("offset", c_uint32), ("userptr", c_ulong), ("planes", c_void_p), ("fd", c_int32)]


class _v4l2_buffer_req(Union):
    _fields_ = [("request_fd", c_int32), ("reserved", c_uint32)]


class v4l2_buffer(Structure):                  # 88, align 8; timestamp at 24, m at 64
    _anonymous_ = ("_req",)
    _fields_ = [("index", c_uint32), ("type", c_uint32), ("bytesused", c_uint32),
                ("flags", c_uint32), ("field", c_uint32), ("timestamp", timeval),
                ("timecode", v4l2_timecode),
                ("sequence", c_uint32), ("memory", c_uint32), ("m", _v4l2_buffer_m),
                ("length", c_uint32), ("reserved2", c_uint32), ("_req", _v4l2_buffer_req)]


class v4l2_control(Structure):                 # 8
    _fields_ = [("id", c_uint32), ("value", c_int32)]


class v4l2_queryctrl(Structure):               # 68
    _fields_ = [("id", c_uint32), ("type", c_uint32), ("name", c_char * 32), ("minimum", c_int32),
                ("maximum", c_int32), ("step", c_int32), ("default_value", c_int32),
                ("flags", c_uint32), ("reserved", c_uint32 * 2)]


class _v4l2_querymenu_u(Union):
    _fields_ = [("name", c_char * 32), ("value", c_int64)]


class v4l2_querymenu(Structure):               # 44, align 1: __attribute__((packed))
    # Packed in the header; unpacked it would be 48 bytes and QUERYMENU
    # would get 0xC0305625 instead of 0xC02C5625. _layout_ "ms" is what
    # Python 3.14+ wants alongside _pack_ (older versions ignore it).
    _pack_ = 1
    _layout_ = "ms"
    _anonymous_ = ("_u",)
    _fields_ = [("id", c_uint32), ("index", c_uint32), ("_u", _v4l2_querymenu_u),
                ("reserved", c_uint32)]


class v4l2_frmsize_discrete(Structure):        # 8
    _fields_ = [("width", c_uint32), ("height", c_uint32)]


class v4l2_frmsize_stepwise(Structure):        # 24
    _fields_ = [("min_width", c_uint32), ("max_width", c_uint32), ("step_width", c_uint32),
                ("min_height", c_uint32), ("max_height", c_uint32), ("step_height", c_uint32)]


class _v4l2_frmsizeenum_u(Union):
    _fields_ = [("discrete", v4l2_frmsize_discrete), ("stepwise", v4l2_frmsize_stepwise)]


class v4l2_frmsizeenum(Structure):             # 44
    _anonymous_ = ("_u",)
    _fields_ = [("index", c_uint32), ("pixel_format", c_uint32), ("type", c_uint32),
                ("_u", _v4l2_frmsizeenum_u), ("reserved", c_uint32 * 2)]


class v4l2_frmival_stepwise(Structure):        # 24
    _fields_ = [("min", v4l2_fract), ("max", v4l2_fract), ("step", v4l2_fract)]


class _v4l2_frmivalenum_u(Union):
    _fields_ = [("discrete", v4l2_fract), ("stepwise", v4l2_frmival_stepwise)]


class v4l2_frmivalenum(Structure):             # 52
    _anonymous_ = ("_u",)
    _fields_ = [("index", c_uint32), ("pixel_format", c_uint32), ("width", c_uint32),
                ("height", c_uint32), ("type", c_uint32), ("_u", _v4l2_frmivalenum_u),
                ("reserved", c_uint32 * 2)]


class uvc_meta_buf(Structure):                 # 12, packed
    # One record in a buffer of the camera's UVC metadata node
    # (V4L2_META_FMT_UVC; include/uapi/linux/uvcvideo.h): the host's
    # timestamp of a payload (ns), the USB frame number, then a copy of the
    # UVC payload header starting at its length byte. Records are NOT
    # 12 + length bytes apart: `length` counts the length and flags bytes,
    # and for this format the kernel copies only the standard part of the
    # header, so the next record starts 10 + (2 + 4 if PTS + 6 if SCR)
    # bytes on. Not used by the capture (PTS/SCR clock recovery is out of
    # scope); kept so the layout lives with the others.
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [("ns", c_uint64), ("sof", c_uint16), ("length", c_uint8), ("flags", c_uint8)]


# ------------------------------------------------------------------------------ ioctl numbers

VIDIOC_QUERYCAP = _IOR("V", 0, v4l2_capability)                 # 0x80685600
VIDIOC_ENUM_FMT = _IOWR("V", 2, v4l2_fmtdesc)                   # 0xC0405602
VIDIOC_G_FMT = _IOWR("V", 4, v4l2_format)                       # 0xC0D05604
VIDIOC_S_FMT = _IOWR("V", 5, v4l2_format)                       # 0xC0D05605
VIDIOC_REQBUFS = _IOWR("V", 8, v4l2_requestbuffers)             # 0xC0145608
VIDIOC_QUERYBUF = _IOWR("V", 9, v4l2_buffer)                    # 0xC0585609
VIDIOC_QBUF = _IOWR("V", 15, v4l2_buffer)                       # 0xC058560F
VIDIOC_DQBUF = _IOWR("V", 17, v4l2_buffer)                      # 0xC0585611
VIDIOC_STREAMON = _IOW("V", 18, c_int)                          # 0x40045612
VIDIOC_STREAMOFF = _IOW("V", 19, c_int)                         # 0x40045613
VIDIOC_G_PARM = _IOWR("V", 21, v4l2_streamparm)                 # 0xC0CC5615
VIDIOC_S_PARM = _IOWR("V", 22, v4l2_streamparm)                 # 0xC0CC5616
VIDIOC_G_CTRL = _IOWR("V", 27, v4l2_control)                    # 0xC008561B
VIDIOC_S_CTRL = _IOWR("V", 28, v4l2_control)                    # 0xC008561C
VIDIOC_QUERYCTRL = _IOWR("V", 36, v4l2_queryctrl)               # 0xC0445624
VIDIOC_QUERYMENU = _IOWR("V", 37, v4l2_querymenu)               # 0xC02C5625
VIDIOC_ENUM_FRAMESIZES = _IOWR("V", 74, v4l2_frmsizeenum)       # 0xC02C564A
VIDIOC_ENUM_FRAMEINTERVALS = _IOWR("V", 75, v4l2_frmivalenum)   # 0xC034564B

IOCTL_NAMES = {value: name for name, value in globals().items() if name.startswith("VIDIOC_")}

# ------------------------------------------------------------------------------ constants

VIDEO_MAX_FRAME = 32
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_BUF_TYPE_META_CAPTURE = 13
V4L2_MEMORY_MMAP, V4L2_MEMORY_USERPTR, V4L2_MEMORY_DMABUF = 1, 2, 4
V4L2_FIELD_ANY, V4L2_FIELD_NONE = 0, 1

V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_EXT_PIX_FORMAT = 0x00200000
V4L2_CAP_META_CAPTURE = 0x00800000
V4L2_CAP_READWRITE = 0x01000000
V4L2_CAP_STREAMING = 0x04000000
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_CAP_TIMEPERFRAME = 0x1000        # in v4l2_captureparm.capability: S_PARM sets the rate
V4L2_MODE_HIGHQUALITY = 0x0001

V4L2_PIX_FMT_MJPEG = fourcc("MJPG")   # 0x47504A4D
V4L2_PIX_FMT_JPEG = fourcc("JPEG")    # 0x4745504A
V4L2_PIX_FMT_YUYV = fourcc("YUYV")    # 0x56595559
V4L2_META_FMT_UVC = fourcc("UVCH")    # 0x48435655
V4L2_FMT_FLAG_COMPRESSED = 0x0001
V4L2_COLORSPACE_DEFAULT, V4L2_COLORSPACE_JPEG, V4L2_COLORSPACE_SRGB = 0, 7, 8

V4L2_BUF_FLAG_MAPPED = 0x00000001
V4L2_BUF_FLAG_QUEUED = 0x00000002
V4L2_BUF_FLAG_DONE = 0x00000004
V4L2_BUF_FLAG_ERROR = 0x00000040
V4L2_BUF_FLAG_TIMECODE = 0x00000100
V4L2_BUF_FLAG_PREPARED = 0x00000400
V4L2_BUF_FLAG_TIMESTAMP_MASK = 0x0000E000
V4L2_BUF_FLAG_TIMESTAMP_UNKNOWN = 0x00000000
V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC = 0x00002000
V4L2_BUF_FLAG_TIMESTAMP_COPY = 0x00004000
V4L2_BUF_FLAG_TSTAMP_SRC_MASK = 0x00070000
V4L2_BUF_FLAG_TSTAMP_SRC_EOF = 0x00000000
V4L2_BUF_FLAG_TSTAMP_SRC_SOE = 0x00010000
V4L2_BUF_FLAG_LAST = 0x00100000
V4L2_BUF_FLAG_REQUEST_FD = 0x00800000

V4L2_CTRL_FLAG_DISABLED = 0x0001
V4L2_CTRL_FLAG_GRABBED = 0x0002
V4L2_CTRL_FLAG_READ_ONLY = 0x0004
V4L2_CTRL_FLAG_UPDATE = 0x0008
V4L2_CTRL_FLAG_INACTIVE = 0x0010
V4L2_CTRL_FLAG_SLIDER = 0x0020
V4L2_CTRL_FLAG_WRITE_ONLY = 0x0040
V4L2_CTRL_FLAG_VOLATILE = 0x0080
V4L2_CTRL_FLAG_NEXT_CTRL = 0x80000000
V4L2_CTRL_FLAG_NEXT_COMPOUND = 0x40000000
V4L2_CTRL_ID_MASK = 0x0FFFFFFF

V4L2_CTRL_TYPE_INTEGER = 1
V4L2_CTRL_TYPE_BOOLEAN = 2
V4L2_CTRL_TYPE_MENU = 3
V4L2_CTRL_TYPE_BUTTON = 4
V4L2_CTRL_TYPE_INTEGER64 = 5
V4L2_CTRL_TYPE_CTRL_CLASS = 6
V4L2_CTRL_TYPE_STRING = 7
V4L2_CTRL_TYPE_BITMASK = 8
V4L2_CTRL_TYPE_INTEGER_MENU = 9

V4L2_FRMSIZE_TYPE_DISCRETE, V4L2_FRMSIZE_TYPE_CONTINUOUS, V4L2_FRMSIZE_TYPE_STEPWISE = 1, 2, 3
V4L2_FRMIVAL_TYPE_DISCRETE, V4L2_FRMIVAL_TYPE_CONTINUOUS, V4L2_FRMIVAL_TYPE_STEPWISE = 1, 2, 3

# Control IDs (include/uapi/linux/v4l2-controls.h; the same in v5.15 and v6.6).
V4L2_CTRL_CLASS_USER = 0x00980000
V4L2_CTRL_CLASS_CAMERA = 0x009A0000
V4L2_CID_BASE = V4L2_CTRL_CLASS_USER | 0x900                    # 0x980900
V4L2_CID_USER_CLASS = V4L2_CTRL_CLASS_USER | 1
V4L2_CID_BRIGHTNESS = V4L2_CID_BASE + 0                         # 0x980900
V4L2_CID_CONTRAST = V4L2_CID_BASE + 1                           # 0x980901
V4L2_CID_SATURATION = V4L2_CID_BASE + 2                         # 0x980902
V4L2_CID_HUE = V4L2_CID_BASE + 3                                # 0x980903
V4L2_CID_AUTO_WHITE_BALANCE = V4L2_CID_BASE + 12                # 0x98090C
V4L2_CID_GAMMA = V4L2_CID_BASE + 16                             # 0x980910
V4L2_CID_EXPOSURE = V4L2_CID_BASE + 17                          # 0x980911 (not uvcvideo's)
V4L2_CID_AUTOGAIN = V4L2_CID_BASE + 18                          # 0x980912
V4L2_CID_GAIN = V4L2_CID_BASE + 19                              # 0x980913
V4L2_CID_POWER_LINE_FREQUENCY = V4L2_CID_BASE + 24              # 0x980918 (menu)
V4L2_CID_HUE_AUTO = V4L2_CID_BASE + 25                          # 0x980919
V4L2_CID_WHITE_BALANCE_TEMPERATURE = V4L2_CID_BASE + 26         # 0x98091A (kelvin)
V4L2_CID_SHARPNESS = V4L2_CID_BASE + 27                         # 0x98091B
V4L2_CID_BACKLIGHT_COMPENSATION = V4L2_CID_BASE + 28            # 0x98091C
V4L2_CID_POWER_LINE_FREQUENCY_DISABLED = 0
V4L2_CID_POWER_LINE_FREQUENCY_50HZ = 1
V4L2_CID_POWER_LINE_FREQUENCY_60HZ = 2
V4L2_CID_POWER_LINE_FREQUENCY_AUTO = 3

V4L2_CID_CAMERA_CLASS_BASE = V4L2_CTRL_CLASS_CAMERA | 0x900     # 0x9A0900
V4L2_CID_CAMERA_CLASS = V4L2_CTRL_CLASS_CAMERA | 1
V4L2_CID_EXPOSURE_AUTO = V4L2_CID_CAMERA_CLASS_BASE + 1         # 0x9A0901 (menu, below)
V4L2_CID_EXPOSURE_ABSOLUTE = V4L2_CID_CAMERA_CLASS_BASE + 2     # 0x9A0902, units of 100 us
V4L2_CID_EXPOSURE_AUTO_PRIORITY = V4L2_CID_CAMERA_CLASS_BASE + 3  # 0x9A0903 (bool)
V4L2_CID_FOCUS_ABSOLUTE = V4L2_CID_CAMERA_CLASS_BASE + 10
V4L2_CID_FOCUS_AUTO = V4L2_CID_CAMERA_CLASS_BASE + 12
# V4L2_CID_EXPOSURE_AUTO's menu. Which entries exist is the camera's
# choice: the ELP offers only MANUAL and APERTURE_PRIORITY (0 -> ERANGE).
V4L2_EXPOSURE_AUTO = 0
V4L2_EXPOSURE_MANUAL = 1
V4L2_EXPOSURE_SHUTTER_PRIORITY = 2
V4L2_EXPOSURE_APERTURE_PRIORITY = 3
# What V4L2_CID_EXPOSURE_ABSOLUTE counts in.
EXPOSURE_ABSOLUTE_UNIT_US = 100

# UVC payload-header flag bits (include/uapi/linux/usb/video.h), as in uvc_meta_buf.flags.
UVC_STREAM_EOH, UVC_STREAM_ERR, UVC_STREAM_STI = 0x80, 0x40, 0x20
UVC_STREAM_SCR, UVC_STREAM_PTS, UVC_STREAM_EOF, UVC_STREAM_FID = 0x08, 0x04, 0x02, 0x01

# Every V4L2_X above is also available as plain X (v4l2.CID_GAIN,
# v4l2.BUF_FLAG_ERROR, v4l2.EXPOSURE_MANUAL), which reads better from the
# other modules; the kernel's names stay for grepping against the headers.
for _name in [_n for _n in globals() if _n.startswith("V4L2_")]:
    globals()[_name[len("V4L2_"):]] = globals()[_name]
del _name

# ------------------------------------------------------------------------------ control names

# The name a UVC camera reports in v4l2_queryctrl.name, and v4l2-ctl's
# snake_case of it, changed when uvcvideo switched from its own strings to
# the V4L2 framework's: v5.16, and backported to 5.15.y at 5.15.99 (current
# Ubuntu 22.04 kernels report the new names too). So the same control can be
# "auto_exposure" on one host and "exposure_auto" on another: address
# controls by ID, and accept either name.
#   CID: (framework name, v4l2-ctl key), (old uvcvideo name, v4l2-ctl key)
CTRL_NAMES = {
    V4L2_CID_BRIGHTNESS: (("Brightness", "brightness"), ("Brightness", "brightness")),
    V4L2_CID_CONTRAST: (("Contrast", "contrast"), ("Contrast", "contrast")),
    V4L2_CID_SATURATION: (("Saturation", "saturation"), ("Saturation", "saturation")),
    V4L2_CID_HUE: (("Hue", "hue"), ("Hue", "hue")),
    V4L2_CID_GAMMA: (("Gamma", "gamma"), ("Gamma", "gamma")),
    V4L2_CID_GAIN: (("Gain", "gain"), ("Gain", "gain")),
    V4L2_CID_SHARPNESS: (("Sharpness", "sharpness"), ("Sharpness", "sharpness")),
    V4L2_CID_BACKLIGHT_COMPENSATION: (("Backlight Compensation", "backlight_compensation"),
                                      ("Backlight Compensation", "backlight_compensation")),
    V4L2_CID_POWER_LINE_FREQUENCY: (("Power Line Frequency", "power_line_frequency"),
                                    ("Power Line Frequency", "power_line_frequency")),
    V4L2_CID_HUE_AUTO: (("Hue, Automatic", "hue_automatic"), ("Hue, Auto", "hue_auto")),
    V4L2_CID_AUTO_WHITE_BALANCE: (("White Balance, Automatic", "white_balance_automatic"),
                                  ("White Balance Temperature, Auto",
                                   "white_balance_temperature_auto")),
    V4L2_CID_WHITE_BALANCE_TEMPERATURE: (
        ("White Balance Temperature", "white_balance_temperature"),
        ("White Balance Temperature", "white_balance_temperature")),
    V4L2_CID_EXPOSURE_AUTO: (("Auto Exposure", "auto_exposure"),
                             ("Exposure, Auto", "exposure_auto")),
    V4L2_CID_EXPOSURE_ABSOLUTE: (("Exposure Time, Absolute", "exposure_time_absolute"),
                                 ("Exposure (Absolute)", "exposure_absolute")),
    V4L2_CID_EXPOSURE_AUTO_PRIORITY: (
        ("Exposure, Dynamic Framerate", "exposure_dynamic_framerate"),
        ("Exposure, Auto Priority", "exposure_auto_priority")),
}

# key (either generation's) -> CID, for the controls these tools set.
CONTROL_ALIASES = {}
for _cid, _names in CTRL_NAMES.items():
    for _label, _key in _names:
        CONTROL_ALIASES[_key] = _cid
# Old kernels also map the processing unit's white-balance-component auto
# control onto AUTO_WHITE_BALANCE, under its own name.
CONTROL_ALIASES["white_balance_component_auto"] = V4L2_CID_AUTO_WHITE_BALANCE
del _cid, _names, _label, _key

# The ids V4l2Device.controls asks for one at a time when the NEXT_CTRL walk
# cannot list the controls: every id of the user and camera classes'
# standard ranges (v4l2-controls.h defines fewer than 64 in each, and
# uvcvideo maps the standard UVC controls onto them) and the ones this
# package sets. uvcvideo answers an id it lacks with EINVAL at once, without
# a USB request, so asking for all of them costs little.
STANDARD_CIDS = tuple(sorted(
    set(range(V4L2_CID_BASE, V4L2_CID_BASE + 64))
    | set(range(V4L2_CID_CAMERA_CLASS_BASE + 1, V4L2_CID_CAMERA_CLASS_BASE + 64))
    | set(CONTROL_ALIASES.values())))


def control_key(name):
    """A control's name as v4l2-ctl spells it: "Exposure Time, Absolute" ->
    "exposure_time_absolute". ASCII letters and digits are lowercased, every
    run of anything else becomes one '_', never leading or trailing (v4l-utils
    name2var())."""
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    out = []
    pending = False
    for ch in str(name):
        if ch.isascii() and ch.isalnum():
            if pending:
                out.append("_")
                pending = False
            out.append(ch.lower())
        elif out:
            pending = True
    return "".join(out)


_ID_TEXT = re.compile(r"^(0[xX][0-9a-fA-F]+|[0-9]+)$")


def control_id(key_or_id):
    """A control's CID from an int, an id written as text ("0x9a0902" or
    "10094850"), or a known key/name of either kernel generation
    ("exposure_absolute", "Exposure Time, Absolute"). None when the key is
    not one of CONTROL_ALIASES: then only the device's own names can say
    (V4l2Device.find_control)."""
    if isinstance(key_or_id, bool):
        raise TypeError("a control is named by its id or key, not %r" % (key_or_id,))
    if isinstance(key_or_id, int):
        return key_or_id
    text = str(key_or_id).strip()
    if _ID_TEXT.match(text):
        return int(text, 0) if text[:2].lower() == "0x" else int(text, 10)
    return CONTROL_ALIASES.get(control_key(text))


# ------------------------------------------------------------------------------ errors

class V4l2Error(OSError):
    """A V4L2 call failed. errno is the kernel's; the message names the
    call, the device and what it means where that is not obvious."""


class DeviceGone(V4l2Error):
    """The device went away (unplugged, reset, or its queue failed): close
    it and open it again, by its stable name if it has one."""


# A call failing with one of these means the device itself is gone.
GONE_ERRNOS = (errno.ENODEV, errno.ENXIO)
# ...and while streaming, these too: a vb2 queue goes into its error state
# (EIO from DQBUF) when uvcvideo cancels it on disconnect, and nothing but a
# fresh stream recovers it; EBADF means our descriptor is gone.
STREAM_GONE_ERRNOS = GONE_ERRNOS + (errno.EIO, errno.EBADF)

BANDWIDTH_HINT = (
    "not enough isochronous USB bandwidth for this mode: one 1080p30 MJPEG stream can "
    "take about half of a USB 2.0 bus, and all four Raspberry Pi 4 USB-2 ports share one "
    "hub. Unplug other cameras or busy devices on that bus, use a smaller mode, or move "
    "the camera to another USB controller")


def _oserror(cls, code, message):
    return cls(code, message) if code else cls(message)


def _strerror(exc):
    code = getattr(exc, "errno", None)
    if code:
        try:
            return os.strerror(code)
        except ValueError:
            pass
    return str(exc)


# ------------------------------------------------------------------------------ the kernel

class Syscalls:
    """The real kernel. Tests pass an object with the same methods."""

    def open(self, path):
        # Non-blocking so DQBUF answers EAGAIN instead of sleeping in the
        # kernel (dequeue() waits in poll, with a timeout); close-on-exec
        # so a child process does not keep the camera busy.
        return os.open(path, os.O_RDWR | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))

    def close(self, fd):
        os.close(fd)

    def ioctl(self, fd, request, arg):
        """fcntl.ioctl writing the kernel's answer back into the ctypes
        structure `arg` in place; retried when a signal interrupts it."""
        while True:
            try:
                return fcntl.ioctl(fd, request, arg, True)
            except InterruptedError:
                continue

    def mmap(self, fd, length, offset):
        # Shared so the pages are the driver's buffer itself, not a copy;
        # PROT_WRITE because vb2 refuses a read-only mapping of a capture
        # buffer on some kernels and it costs nothing.
        return mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                         offset=offset)

    def select(self, fd, timeout_s):
        """Whether fd is readable (a filled buffer waits, or the device
        failed) within timeout_s seconds; None waits for ever. poll where
        there is one: select() cannot take a descriptor above 1023, which a
        busy ROS process can reach."""
        if hasattr(select, "poll"):
            poller = select.poll()
            poller.register(fd, select.POLLIN | select.POLLPRI | select.POLLERR | select.POLLHUP)
            timeout_ms = None if timeout_s is None else max(0, int(round(timeout_s * 1000)))
            return bool(poller.poll(timeout_ms))
        timeout = None if timeout_s is None else max(0.0, timeout_s)
        readable, _, failed = select.select([fd], [], [fd], timeout)
        return bool(readable or failed)


# ------------------------------------------------------------------------------ records

def _text(raw):
    if isinstance(raw, bytes):
        return raw.split(b"\0", 1)[0].decode("utf-8", "replace")
    return str(raw)


def timestamp_clock(flags):
    """Which clock a buffer's timestamp is on, from its flags: "monotonic"
    (CLOCK_MONOTONIC), "copy" (copied from an output buffer) or "unknown".
    uvcvideo says monotonic even with its clock=realtime parameter; that
    parameter is read separately (uvc_parameter)."""
    kind = flags & V4L2_BUF_FLAG_TIMESTAMP_MASK
    if kind == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC:
        return "monotonic"
    if kind == V4L2_BUF_FLAG_TIMESTAMP_COPY:
        return "copy"
    return "unknown"


def timestamp_source(flags):
    """What instant the driver claims its timestamp is: "start of exposure",
    "end of frame", or "?" for a value the header does not define. uvcvideo
    claims start of exposure and is wrong (the module docstring)."""
    source = flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK
    if source == V4L2_BUF_FLAG_TSTAMP_SRC_SOE:
        return "start of exposure"
    if source == V4L2_BUF_FLAG_TSTAMP_SRC_EOF:
        return "end of frame"
    return "?"


@dataclass(frozen=True)
class Control:
    """One control as QUERYCTRL describes it. key is v4l2-ctl's name for it
    on this kernel; menu maps each menu index the camera supports to its
    name (an integer menu's value as text)."""
    id: int
    name: str
    key: str
    type: int
    minimum: int
    maximum: int
    step: int
    default: int     # GET_DEF of a UVC camera can be garbage (the ELP's is): never rely on it
    flags: int
    menu: dict = field(default_factory=dict, hash=False)

    @property
    def inactive(self):
        """Settable but without effect now (exposure time under auto exposure)."""
        return bool(self.flags & V4L2_CTRL_FLAG_INACTIVE)

    @property
    def read_only(self):
        return bool(self.flags & V4L2_CTRL_FLAG_READ_ONLY)

    def clamp(self, value):
        """value moved into the control's range and onto its step grid
        (counted from minimum), the nearest valid one; a menu value must be
        one of the camera's own entries (ValueError otherwise)."""
        value = int(round(value))
        if self.type in (V4L2_CTRL_TYPE_MENU, V4L2_CTRL_TYPE_INTEGER_MENU):
            if self.menu and value not in self.menu:
                raise ValueError("%s: %d is not one of the menu entries %s" % (
                    self.key, value, sorted(self.menu)))
            return value
        value = min(max(value, self.minimum), self.maximum)
        step = self.step if self.step and self.step > 0 else 1
        steps = (value - self.minimum + step // 2) // step
        value = self.minimum + steps * step
        while value > self.maximum:
            value -= step
        return value


@dataclass(frozen=True)
class Frame:
    """One dequeued buffer. data is a copy of its first bytesused bytes
    (the buffer itself is back with the driver by the time this exists).

    timestamp_us is the driver's stamp, tv_sec * 1_000_000 + tv_usec,
    exactly: CLOCK_MONOTONIC for uvcvideo (see timestamp_clock), already
    truncated to the microsecond by the kernel. sequence is the driver's
    frame counter: a gap is frames it dropped. flags & BUF_FLAG_ERROR marks
    a frame the driver knows is damaged; bytesused 0 is an empty buffer.
    Both are still returned, so the caller can count them."""
    data: bytes
    index: int
    sequence: int
    timestamp_us: int
    flags: int
    bytesused: int

    @property
    def error(self):
        return bool(self.flags & V4L2_BUF_FLAG_ERROR)

    @property
    def empty(self):
        return self.bytesused == 0

    @property
    def timestamp_clock(self):
        return timestamp_clock(self.flags)

    @property
    def timestamp_source(self):
        return timestamp_source(self.flags)


def _range_pairs(kind, discrete, low, high):
    """An enumeration answer as pairs: a discrete one as itself; a
    stepwise or continuous range as its two ends (anything between, on the
    step, is accepted). UVC cameras are always discrete."""
    if kind == V4L2_FRMSIZE_TYPE_DISCRETE:
        return [discrete]
    return [low, high] if low != high else [low]


# ------------------------------------------------------------------------------ the device

class V4l2Device:
    """One V4L2 capture node, opened read-write and non-blocking.

    Not thread safe: one thread opens, configures, streams and closes it.
    Every failure is a V4l2Error carrying the kernel's errno; DeviceGone
    when the camera itself went away."""

    def __init__(self, path, syscalls=None):
        self.path = str(path)
        self.syscalls = syscalls if syscalls is not None else Syscalls()
        self.fd = None
        self.buffer_type = V4L2_BUF_TYPE_VIDEO_CAPTURE
        self._maps = []          # per buffer index: the mapping of the driver's buffer
        self._requested = False  # the driver holds buffers for us (REQBUFS granted some)
        self._streaming = False
        self.control_errors = []  # what the last controls() could not query (see there)

    # -- open / close -------------------------------------------------------------------

    def open(self, require_capture=True):
        """Open the node and check it is a streaming video capture device:
        a UVC camera also has a metadata node, which opens fine and fails
        later in confusing ways."""
        if self.fd is not None:
            return self
        if not LP64:
            raise V4l2Error("%s: the V4L2 layouts here are for 64-bit Linux; this Python "
                            "has %d-byte longs" % (self.path, sizeof(c_long)))
        try:
            self.fd = self.syscalls.open(self.path)
        except OSError as exc:
            raise self._open_error(exc) from exc
        if require_capture:
            try:
                caps = self.capability()
                device_caps = caps["device_caps"]
                if not device_caps & V4L2_CAP_VIDEO_CAPTURE:
                    what = (" (a UVC metadata node: the camera's image node is usually the "
                            "one numbered just below it)" if device_caps & V4L2_CAP_META_CAPTURE
                            else "")
                    raise V4l2Error(errno.EINVAL, "%s (%s) is not a video capture device%s" % (
                        self.path, caps["card"], what))
                if not device_caps & V4L2_CAP_STREAMING:
                    raise V4l2Error(errno.EINVAL, "%s (%s) cannot stream (no mmap "
                                    "buffers)" % (self.path, caps["card"]))
            except BaseException:
                self.close()
                raise
        return self

    def _open_error(self, exc):
        code = exc.errno
        if code in (errno.EACCES, errno.EPERM):
            hint = ("permission denied: add the user to the 'video' group, or in Docker "
                    "give the container the device cgroup rule 'c 81:* rmw'")
        elif code == errno.ENOENT:
            hint = "no such device (unplugged, or another name: see /dev/v4l/by-id)"
        elif code == errno.EBUSY:
            hint = "busy: another program has it open"
        else:
            hint = _strerror(exc)
        cls = DeviceGone if code in GONE_ERRNOS else V4l2Error
        return _oserror(cls, code, "open %s: %s" % (self.path, hint))

    def close(self):
        """Stop streaming and close; safe to call twice, and after the
        device went away."""
        if self.fd is None:
            return
        try:
            self.stop()
        finally:
            fd, self.fd = self.fd, None
            try:
                self.syscalls.close(fd)
            except OSError:
                pass

    def fileno(self):
        if self.fd is None:
            raise V4l2Error(errno.EBADF, "%s is not open" % self.path)
        return self.fd

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc_info):
        self.close()

    @property
    def streaming(self):
        return self._streaming

    @property
    def buffer_count(self):
        return len(self._maps)

    # -- ioctl plumbing -----------------------------------------------------------------

    def _ioctl(self, request, arg, what=None, gone=GONE_ERRNOS):
        if self.fd is None:
            raise V4l2Error(errno.EBADF, "%s on %s: the device is not open" % (
                what or IOCTL_NAMES.get(request, hex(request)), self.path))
        try:
            return self.syscalls.ioctl(self.fd, request, arg)
        except OSError as exc:
            raise self._error(exc, what or IOCTL_NAMES.get(request, hex(request)),
                              gone) from exc

    def _error(self, exc, what, gone=GONE_ERRNOS, detail=None):
        code = exc.errno
        cls = DeviceGone if code in gone else V4l2Error
        return _oserror(cls, code, "%s on %s: %s" % (what, self.path, detail or _strerror(exc)))

    def _enumerate(self, request, make):
        """Call `request` with index 0, 1, ... until EINVAL (the end of the
        list), yielding each answered structure."""
        for index in range(4096):
            arg = make(index)
            try:
                self._ioctl(request, arg)
            except V4l2Error as exc:
                if exc.errno == errno.EINVAL:
                    return
                raise
            yield arg

    # -- what it is ---------------------------------------------------------------------

    def capability(self):
        """QUERYCAP: driver, card, bus_info, version (and version_text,
        "6.12.115": the kernel's for an in-tree driver), capabilities (the
        whole physical device's), device_caps (this node's: what matters)."""
        cap = v4l2_capability()
        self._ioctl(VIDIOC_QUERYCAP, cap)
        version = cap.version
        device_caps = (cap.device_caps if cap.capabilities & V4L2_CAP_DEVICE_CAPS
                       else cap.capabilities)
        return {
            "driver": _text(cap.driver),
            "card": _text(cap.card),
            "bus_info": _text(cap.bus_info),
            "version": version,
            "version_text": "%d.%d.%d" % (version >> 16, (version >> 8) & 0xFF, version & 0xFF),
            "capabilities": cap.capabilities,
            "device_caps": device_caps,
        }

    def formats(self):
        """[(fourcc, description)], e.g. [("MJPG", "Motion-JPEG"), ("YUYV", "YUYV 4:2:2")]."""
        def make(index):
            return v4l2_fmtdesc(index=index, type=self.buffer_type)
        return [(fourcc_text(desc.pixelformat), _text(desc.description))
                for desc in self._enumerate(VIDIOC_ENUM_FMT, make)]

    def frame_sizes(self, pixel_format):
        """[(width, height)] the camera offers for a format, in its order."""
        code = fourcc(pixel_format)
        sizes = []

        def make(index):
            return v4l2_frmsizeenum(index=index, pixel_format=code)
        for size in self._enumerate(VIDIOC_ENUM_FRAMESIZES, make):
            step = size.stepwise
            sizes += _range_pairs(size.type, (size.discrete.width, size.discrete.height),
                                  (step.min_width, step.min_height),
                                  (step.max_width, step.max_height))
            if size.type != V4L2_FRMSIZE_TYPE_DISCRETE:
                break   # a range is the whole answer
        return sizes

    def frame_intervals(self, pixel_format, width, height):
        """[(numerator, denominator)] seconds per frame for one format and
        size: (1, 30) is 30 fps. The ELP has exactly one per mode."""
        code = fourcc(pixel_format)
        intervals = []

        def make(index):
            return v4l2_frmivalenum(index=index, pixel_format=code, width=int(width),
                                    height=int(height))
        for ival in self._enumerate(VIDIOC_ENUM_FRAMEINTERVALS, make):
            step = ival.stepwise
            intervals += _range_pairs(
                ival.type, (ival.discrete.numerator, ival.discrete.denominator),
                (step.min.numerator, step.min.denominator),
                (step.max.numerator, step.max.denominator))
            if ival.type != V4L2_FRMIVAL_TYPE_DISCRETE:
                break
        return intervals

    # -- format and rate ----------------------------------------------------------------

    @staticmethod
    def _format_dict(fmt):
        pix = fmt.fmt.pix
        return {"width": pix.width, "height": pix.height,
                "fourcc": fourcc_text(pix.pixelformat), "bytesperline": pix.bytesperline,
                "sizeimage": pix.sizeimage, "field": pix.field, "colorspace": pix.colorspace}

    def format(self):
        """G_FMT: the current format, as set_format returns it."""
        fmt = v4l2_format(type=self.buffer_type)
        self._ioctl(VIDIOC_G_FMT, fmt)
        return self._format_dict(fmt)

    def set_format(self, width, height, pixel_format):
        """S_FMT. Returns what the driver actually chose (width, height,
        fourcc, bytesperline, sizeimage, field, colorspace): uvcvideo picks
        the nearest size it has and its first format when the asked one is
        missing, without an error. Not while streaming (EBUSY)."""
        fmt = v4l2_format(type=self.buffer_type)
        fmt.fmt.pix.width = int(width)
        fmt.fmt.pix.height = int(height)
        fmt.fmt.pix.pixelformat = fourcc(pixel_format)
        fmt.fmt.pix.field = V4L2_FIELD_ANY
        self._ioctl(VIDIOC_S_FMT, fmt)
        return self._format_dict(fmt)

    def _parm(self):
        parm = v4l2_streamparm(type=self.buffer_type)
        try:
            self._ioctl(VIDIOC_G_PARM, parm)
        except V4l2Error as exc:
            if exc.errno in (errno.ENOTTY, errno.EINVAL):
                return None   # the driver has no notion of a frame interval
            raise
        return parm

    def frame_interval(self):
        """G_PARM: (numerator, denominator) seconds per frame; (0, 0) when
        the driver does not say."""
        parm = self._parm()
        if parm is None:
            return (0, 0)
        tpf = parm.parm.capture.timeperframe
        return (tpf.numerator, tpf.denominator)

    def set_frame_interval(self, numerator, denominator):
        """S_PARM, when the driver sets V4L2_CAP_TIMEPERFRAME (uvcvideo
        always does). Returns the interval actually in force: uvcvideo
        picks the nearest one the current mode offers. Without the
        capability, the current interval, unchanged. Before start():
        uvcvideo refuses while streaming (EBUSY)."""
        numerator, denominator = int(numerator), int(denominator)
        if numerator <= 0 or denominator <= 0:
            raise ValueError("frame interval %d/%d: both must be > 0" % (numerator, denominator))
        parm = self._parm()
        if parm is None:
            return (0, 0)
        if not parm.parm.capture.capability & V4L2_CAP_TIMEPERFRAME:
            tpf = parm.parm.capture.timeperframe
            return (tpf.numerator, tpf.denominator)
        parm = v4l2_streamparm(type=self.buffer_type)
        parm.parm.capture.timeperframe.numerator = numerator
        parm.parm.capture.timeperframe.denominator = denominator
        self._ioctl(VIDIOC_S_PARM, parm)
        tpf = parm.parm.capture.timeperframe
        return (tpf.numerator, tpf.denominator)

    # -- controls -----------------------------------------------------------------------

    def _menu(self, qc):
        menu = {}
        if qc.type not in (V4L2_CTRL_TYPE_MENU, V4L2_CTRL_TYPE_INTEGER_MENU):
            return menu
        # A camera lists only the entries it supports: QUERYMENU answers
        # EINVAL for the others (the ELP's auto_exposure has 1 and 3 only),
        # so a gap is skipped, not the end. Bounded against a driver
        # announcing a silly range.
        for index in range(qc.minimum, min(qc.maximum, qc.minimum + 255) + 1):
            item = v4l2_querymenu(id=qc.id, index=index)
            try:
                self._ioctl(VIDIOC_QUERYMENU, item)
            except V4l2Error as exc:
                if exc.errno == errno.EINVAL:
                    continue
                raise
            menu[index] = (_text(item.name) if qc.type == V4L2_CTRL_TYPE_MENU
                           else str(item.value))
        return menu

    def _control(self, qc):
        name = _text(qc.name)
        key = control_key(name) or "control_0x%08x" % qc.id
        return Control(id=qc.id, name=name, key=key, type=qc.type, minimum=qc.minimum,
                       maximum=qc.maximum, step=qc.step, default=qc.default_value,
                       flags=qc.flags, menu=self._menu(qc))

    def _query_control(self, cid):
        """QUERYCTRL of the control `cid`, or with NEXT_CTRL in it of the
        first control after it: the answered structure, or None for EINVAL
        (no such control, the end of the list). Any other error is raised,
        naming the id asked about."""
        qc = v4l2_queryctrl(id=cid)
        if cid & V4L2_CTRL_FLAG_NEXT_CTRL:
            after = cid & V4L2_CTRL_ID_MASK
            what = ("VIDIOC_QUERYCTRL (the control after 0x%08x)" % after if after
                    else "VIDIOC_QUERYCTRL (the first control)")
        else:
            what = "VIDIOC_QUERYCTRL 0x%08x" % cid
        try:
            self._ioctl(VIDIOC_QUERYCTRL, qc, what)
        except V4l2Error as exc:
            if exc.errno == errno.EINVAL:
                return None
            raise
        return qc

    def _walk(self, after, found, errors):
        """QUERYCTRL with NEXT_CTRL from the control after id `after` (0:
        from the first) to the end of the list, into found {id: answer}.
        None when the list ended; when a query failed instead, the last id
        answered (`after` if none) and the error in errors as (None, error):
        the kernel answers the error and not the failing control's id, so
        there is no stepping over it. DeviceGone is raised."""
        last = after
        for _ in range(4096):
            try:
                qc = self._query_control(last | V4L2_CTRL_FLAG_NEXT_CTRL)
            except DeviceGone:
                raise
            except V4l2Error as exc:
                errors.append((None, exc))
                return last
            if qc is None or qc.id <= last:   # the end, or a driver going round in circles
                return None
            last = qc.id
            found[qc.id] = qc
        return None

    def controls(self):
        """{key: Control} of every usable control, in id order (the
        driver's: QUERYCTRL with NEXT_CTRL walks them), disabled ones and
        the class headings ("Camera Controls") left out, menus filled in.
        Queried afresh each time: flags such as INACTIVE follow the mode.

        Every id of STANDARD_CIDS is asked for by itself instead when the
        driver has no NEXT_CTRL (EINVAL at once), and when the camera cannot
        describe one control. uvcvideo reads a control's default, minimum,
        maximum and step from the camera at its first QUERYCTRL, and a
        camera that stalls one of those requests makes that QUERYCTRL fail
        with EIO, EPIPE, EBUSY or the like instead of EINVAL. With NEXT_CTRL
        the error comes back instead of the failing control's id, so the
        walk stops there; the standard ids are then asked for one by one
        (the failing control, if standard, fails again by its id, and only
        it is lost), and the walk carries on past them. Each failure lands
        in control_errors as (id, V4l2Error), id None for the walk's, and
        the control is left out: one broken control (Hue, a vendor
        extension unit's) no longer keeps the camera from opening. Whether
        a missing control matters is the caller's to decide
        (capture.V4l2Source does not open without its exposure controls).
        DeviceGone (ENODEV, ENXIO) is raised as everywhere."""
        errors = []
        self.control_errors = errors
        found = {}
        broke_after = self._walk(0, found, errors)
        if broke_after is not None or not found:
            for cid in STANDARD_CIDS:
                if cid in found:
                    continue
                try:
                    qc = self._query_control(cid)
                except DeviceGone:
                    raise
                except V4l2Error as exc:
                    errors.append((cid, exc))
                    continue
                if qc is not None:
                    found[qc.id] = qc
            # The failing control is the first one after broke_after. A
            # standard control after broke_after (found, or failed by its
            # id) means the failing one is no later than it, so the walk
            # can carry on after the last standard id. Without one, the
            # failing control lies past the standard ids, and walking on
            # would only stall on it again.
            last_standard = STANDARD_CIDS[-1]
            seen = list(found) + [cid for cid, _ in errors if cid is not None]
            if broke_after is not None and any(
                    broke_after < cid <= last_standard for cid in seen):
                self._walk(last_standard, found, errors)
        controls = {}
        for qc in (found[cid] for cid in sorted(found)):
            if qc.flags & V4L2_CTRL_FLAG_DISABLED or qc.type == V4L2_CTRL_TYPE_CTRL_CLASS:
                continue
            control = self._control(qc)
            key = control.key
            if key in controls:   # two controls of one name: keep both
                key = "%s_0x%08x" % (key, control.id)
            controls[key] = control
        return controls

    def find_control(self, key_or_id):
        """The Control for an id (int or "0x..." text), a key of either
        kernel generation ("exposure_auto" finds "auto_exposure"), or the
        device's own name for it; None if the camera has no such control."""
        controls = self.controls()
        cid = control_id(key_or_id)
        if cid is not None:
            for control in controls.values():
                if control.id == cid:
                    return control
        if isinstance(key_or_id, int):
            return None
        return controls.get(control_key(str(key_or_id)))

    def _cid(self, key_or_id):
        cid = control_id(key_or_id)
        if cid is not None:
            return cid
        control = self.find_control(key_or_id)
        if control is None:
            raise V4l2Error(errno.EINVAL, "%s has no control %r" % (self.path, key_or_id))
        return control.id

    def get_control(self, key_or_id):
        """G_CTRL: the control's current value."""
        cid = self._cid(key_or_id)
        ctrl = v4l2_control(id=cid)
        self._ioctl(VIDIOC_G_CTRL, ctrl, "VIDIOC_G_CTRL 0x%08x" % cid)
        return ctrl.value

    def set_control(self, key_or_id, value):
        """S_CTRL. Returns the value the driver wrote back (uvcvideo clamps
        an integer into range). Fails, among others, with ERANGE for a menu
        entry the camera lacks and EACCES for the exposure time while not
        in manual exposure: set auto_exposure first."""
        cid = self._cid(key_or_id)
        value = int(value)
        if not -(1 << 31) <= value < (1 << 31):
            raise ValueError("control 0x%08x: %d does not fit 32 bits" % (cid, value))
        ctrl = v4l2_control(id=cid, value=value)
        self._ioctl(VIDIOC_S_CTRL, ctrl, "VIDIOC_S_CTRL 0x%08x = %d" % (cid, value))
        return ctrl.value

    # -- streaming ----------------------------------------------------------------------

    def start(self, buffers=4):
        """REQBUFS (mmap), map each buffer, queue them all, STREAMON.
        Returns how many buffers the driver granted (it may change the
        number). Four or more, so one is always free when a frame starts:
        uvcvideo drops a frame that finds none."""
        if self._streaming:
            return len(self._maps)
        buffers = int(buffers)
        if not 1 <= buffers <= VIDEO_MAX_FRAME:
            raise ValueError("buffers must be 1..%d, not %d" % (VIDEO_MAX_FRAME, buffers))
        req = v4l2_requestbuffers(count=buffers, type=self.buffer_type, memory=V4L2_MEMORY_MMAP)
        self._ioctl(VIDIOC_REQBUFS, req)
        self._requested = True
        try:
            if req.count < 1:
                raise V4l2Error(errno.ENOMEM, "VIDIOC_REQBUFS on %s: the driver granted no "
                                "buffers" % self.path)
            for index in range(req.count):
                buf = v4l2_buffer(index=index, type=self.buffer_type, memory=V4L2_MEMORY_MMAP)
                self._ioctl(VIDIOC_QUERYBUF, buf)
                try:
                    mapping = self.syscalls.mmap(self.fd, buf.length, buf.m.offset)
                except OSError as exc:
                    raise self._error(exc, "mmap of buffer %d (%d bytes)" % (
                        index, buf.length)) from exc
                self._maps.append(mapping)
            for index in range(req.count):
                self._queue(index)
            stream_type = c_int(self.buffer_type)
            try:
                self.syscalls.ioctl(self.fd, VIDIOC_STREAMON, stream_type)
            except OSError as exc:
                detail = BANDWIDTH_HINT if exc.errno == errno.ENOSPC else None
                raise self._error(exc, "VIDIOC_STREAMON", detail=detail) from exc
        except BaseException:
            self._release_buffers()
            raise
        self._streaming = True
        return len(self._maps)

    def stop(self):
        """STREAMOFF, unmap, REQBUFS 0 (in that order: vb2 will not free a
        buffer still mapped). Failures are ignored: this is the way out,
        and a device that is gone has nothing left to stop."""
        if self._streaming and self.fd is not None:
            try:
                self.syscalls.ioctl(self.fd, VIDIOC_STREAMOFF, c_int(self.buffer_type))
            except OSError:
                pass
        self._streaming = False
        self._release_buffers()

    def _release_buffers(self):
        maps, self._maps = self._maps, []
        for mapping in maps:
            try:
                mapping.close()
            except (BufferError, OSError, ValueError):
                pass
        requested, self._requested = self._requested, False
        if requested and self.fd is not None:
            req = v4l2_requestbuffers(count=0, type=self.buffer_type, memory=V4L2_MEMORY_MMAP)
            try:
                self.syscalls.ioctl(self.fd, VIDIOC_REQBUFS, req)
            except OSError:
                pass

    def _queue(self, index, what="VIDIOC_QBUF", gone=GONE_ERRNOS):
        buf = v4l2_buffer(index=index, type=self.buffer_type, memory=V4L2_MEMORY_MMAP)
        self._ioctl(VIDIOC_QBUF, buf, "%s (buffer %d)" % (what, index), gone)

    def dequeue(self, timeout_s):
        """The next filled frame, or None if none arrived within timeout_s
        seconds (None: wait for ever).

        The buffer goes back to the driver before this returns, whatever
        it held: an empty or error-flagged buffer kept here would starve
        the queue. Its bytes are copied out once, into the Frame, first.
        DeviceGone when the camera went away."""
        if not self._streaming:
            raise V4l2Error(errno.EINVAL, "%s: dequeue() before start()" % self.path)
        try:
            ready = self.syscalls.select(self.fd, timeout_s)
        except OSError as exc:
            raise self._error(exc, "poll", STREAM_GONE_ERRNOS) from exc
        if not ready:
            return None
        buf = v4l2_buffer(type=self.buffer_type, memory=V4L2_MEMORY_MMAP)
        try:
            self.syscalls.ioctl(self.fd, VIDIOC_DQBUF, buf)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return None   # readable, but someone was quicker (or a spurious wakeup)
            detail = None
            if exc.errno == errno.EIO:
                detail = "the stream failed (the camera was disconnected or reset)"
            raise self._error(exc, "VIDIOC_DQBUF", STREAM_GONE_ERRNOS, detail) from exc
        index = buf.index
        try:
            if index >= len(self._maps):
                raise V4l2Error(errno.EIO, "VIDIOC_DQBUF on %s: buffer %d of %d" % (
                    self.path, index, len(self._maps)))
            data = _copy_out(self._maps[index], buf.bytesused)
        finally:
            self._queue(index, "VIDIOC_QBUF (requeue)", STREAM_GONE_ERRNOS)
        return Frame(data=data, index=index, sequence=buf.sequence,
                     timestamp_us=buf.timestamp.tv_sec * 1_000_000 + buf.timestamp.tv_usec,
                     flags=buf.flags, bytesused=buf.bytesused)


def _copy_out(mapping, nbytes):
    """The first nbytes of a buffer mapping as bytes, in one copy: the
    memoryview slice copies nothing, bytes() copies once. Clamped to the
    mapping (a driver reporting more than the buffer holds)."""
    with memoryview(mapping) as view:
        nbytes = max(0, min(int(nbytes), len(view)))
        return bytes(view[:nbytes])


# ------------------------------------------------------------------------------ discovery

_VIDEO_NODE = re.compile(r"^video([0-9]+)$")


def _v4l_links(dev_dir):
    """/dev/v4l/by-id and by-path names, by the node they point at: the
    names that survive replugging and renumbering."""
    links = {}
    for kind in ("by-id", "by-path"):
        folder = os.path.join(dev_dir, "v4l", kind)
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            link = os.path.join(folder, name)
            links.setdefault(os.path.realpath(link), []).append(link)
    return links


def list_capture_devices(dev_dir="/dev", syscalls=None, errors=None):
    """The video capture nodes under dev_dir, in number order, as dicts:
    path, card, driver, bus_info, formats (fourcc texts), device_caps, links
    (their /dev/v4l names). Nodes without VIDEO_CAPTURE in device_caps (every
    UVC camera's metadata node) are left out. A node that cannot be opened or
    asked is left out too; pass a list as `errors` to collect (path,
    message) for those, so "no camera" can say "permission denied" instead."""
    try:
        names = [name for name in os.listdir(dev_dir) if _VIDEO_NODE.match(name)]
    except OSError:
        return []
    names.sort(key=lambda name: int(_VIDEO_NODE.match(name).group(1)))
    links = _v4l_links(dev_dir)
    found = []
    for name in names:
        path = os.path.join(dev_dir, name)
        device = V4l2Device(path, syscalls)
        try:
            device.open(require_capture=False)
            caps = device.capability()
            if not caps["device_caps"] & V4L2_CAP_VIDEO_CAPTURE:
                continue
            found.append({
                "path": path, "card": caps["card"], "driver": caps["driver"],
                "bus_info": caps["bus_info"],
                "formats": [code for code, _ in device.formats()],
                "device_caps": caps["device_caps"],
                "links": links.get(os.path.realpath(path), []),
            })
        except OSError as exc:
            if errors is not None:
                errors.append((path, str(exc)))
        finally:
            device.close()
    return found


def uvc_parameter(name, sysfs_root="/sys"):
    """A uvcvideo module parameter as text (/sys/module/uvcvideo/parameters/
    <name>: "clock" -> "CLOCK_MONOTONIC", "hwtimestamps" -> "0"), or None
    when it cannot be read (module not loaded, not Linux). They are the
    host's: inside the Pi's container /sys is read-only but readable."""
    name = str(name)
    if not name or "/" in name or name in (".", ".."):
        raise ValueError("not a module parameter name: %r" % name)
    path = os.path.join(sysfs_root, "module", "uvcvideo", "parameters", name)
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None

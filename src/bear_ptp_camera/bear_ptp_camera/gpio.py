"""One GPIO output line through the Linux GPIO character device (uAPI v2), in pure Python.

The LED calibration needs to know, to a few microseconds, when the LED
changed. The character device gives that directly: the line is requested
once as an output (GPIO_V2_GET_LINE_IOCTL on /dev/gpiochipN returns a line
fd), and each change is one GPIO_V2_LINE_SET_VALUES_IOCTL on that fd. On a
Raspberry Pi 4 (pinctrl-bcm2835 driver, can_sleep = false) the GPSET0 or
GPCLR0 register write happens inside that ioctl, before it returns, so the
edge lies between a realtime clock read right before the call and one right
after it. set() returns exactly that bracket; the edge's stamp is its
midpoint and its uncertainty half its width. The scheduled instant is never
the stamp: a sleep can overshoot by milliseconds, the bracket cannot lie.

No libgpiod and no pip packages: ctypes structures mirroring
include/uapi/linux/gpio.h (checked byte for byte against the v6.6 header
built with clang for aarch64 and x86_64) and fcntl.ioctl, so the Pi's
container needs nothing beyond python3. The legacy sysfs interface
(/sys/class/gpio) is not used: it is deprecated, and since kernel 6.6 on the
Pi its numbers are 512 + the BCM number.

Every system call goes through a `syscalls` object (Syscalls for the real
kernel) so the tests drive a fake chip on any OS, and importing this module
touches no hardware.

Which chip: on a Pi 4 the 40-pin header is /dev/gpiochip0, label
"pinctrl-bcm2711" (58 lines, line offset = BCM GPIO number: BCM17 = header
pin 11); on a Pi 5 it is "pinctrl-rp1", which a 2024 kernel moved from
gpiochip4 to gpiochip0. So an empty chip path means: find the chip by those
labels, never by number.

Raspberry Pi kernels keep a line's last value when it is released (unlike
upstream), so close() drives the LED off before letting go of the line.

The other direction, GpioEdgeInput: one line requested as an input with
both edges and GPIO_V2_LINE_FLAG_EVENT_CLOCK_REALTIME (Linux 5.11+). The
kernel then stamps each edge itself, on CLOCK_REALTIME, in the GPIO
interrupt's hard handler (without debounce), and queues it on the line fd as
a 48-byte struct gpio_v2_line_event; read_events() polls the fd and reads
them. That stamp is the edge's to the interrupt latency (microseconds),
however late the reading thread runs: what gpio_edges publishes for a touch
sensor that also lights the LED the camera films.
"""

import collections
import ctypes
import errno
import os
import re
import select
import threading
import time

try:
    import fcntl
except ImportError:  # not a POSIX system: only the fakes can be used
    fcntl = None

# -- constants (include/uapi/linux/gpio.h) -------------------------------------------------

GPIO_MAX_NAME_SIZE = 32
GPIO_V2_LINES_MAX = 64
GPIO_V2_LINE_NUM_ATTRS_MAX = 10

# enum gpio_v2_line_flag: _BITULL(n)
GPIO_V2_LINE_FLAG_USED = 1 << 0
GPIO_V2_LINE_FLAG_ACTIVE_LOW = 1 << 1
GPIO_V2_LINE_FLAG_INPUT = 1 << 2
GPIO_V2_LINE_FLAG_OUTPUT = 1 << 3
GPIO_V2_LINE_FLAG_EDGE_RISING = 1 << 4
GPIO_V2_LINE_FLAG_EDGE_FALLING = 1 << 5
GPIO_V2_LINE_FLAG_OPEN_DRAIN = 1 << 6
GPIO_V2_LINE_FLAG_OPEN_SOURCE = 1 << 7
GPIO_V2_LINE_FLAG_BIAS_PULL_UP = 1 << 8
GPIO_V2_LINE_FLAG_BIAS_PULL_DOWN = 1 << 9
GPIO_V2_LINE_FLAG_BIAS_DISABLED = 1 << 10
GPIO_V2_LINE_FLAG_EVENT_CLOCK_REALTIME = 1 << 11
GPIO_V2_LINE_FLAG_EVENT_CLOCK_HTE = 1 << 12

# enum gpio_v2_line_attr_id
GPIO_V2_LINE_ATTR_ID_FLAGS = 1
GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES = 2
GPIO_V2_LINE_ATTR_ID_DEBOUNCE = 3

# enum gpio_v2_line_event_id: struct gpio_v2_line_event.id. Logical: with
# ACTIVE_LOW, RISING means the line became active (the pin went low).
GPIO_V2_LINE_EVENT_RISING_EDGE = 1
GPIO_V2_LINE_EVENT_FALLING_EDGE = 2

# The kernel's event buffer per request: 16 events a line when the request
# asks for 0, at most GPIO_V2_LINES_MAX * 16 (gpiolib-cdev.c). When it is
# full the oldest event is dropped, which shows as a gap in the seqnos.
EVENT_BUFFER_DEFAULT = 16
EVENT_BUFFER_MAX = GPIO_V2_LINES_MAX * 16

# Bias of an input line, by the name gpio_edges' `bias` parameter takes.
# "as_is" leaves the pin's pull as it is (no flag: the kernel then does not
# touch it).
BIAS_FLAGS = {
    "pull_down": GPIO_V2_LINE_FLAG_BIAS_PULL_DOWN,
    "pull_up": GPIO_V2_LINE_FLAG_BIAS_PULL_UP,
    "disabled": GPIO_V2_LINE_FLAG_BIAS_DISABLED,
    "as_is": 0,
}

# The chips whose lines are the 40-pin header: Pi 4, Pi 0-3, Pi 5.
HEADER_CHIP_LABELS = ("pinctrl-bcm2711", "pinctrl-bcm2835", "pinctrl-rp1")

DEFAULT_CONSUMER = "bear_ptp_led"          # led_sync's output line
EDGE_CONSUMER = "bear_ptp_edges"           # gpio_edges' input line
# What a busy line's consumer label says about who holds it.
CONSUMER_HINTS = {DEFAULT_CONSUMER: "led_sync, running on this line?",
                  EDGE_CONSUMER: "another gpio_edges, running on this line?"}
# chip_path that means "no hardware": FakeGpioOutput, FakeGpioEdgeInput.
FAKE_CHIP = "fake"

c_u32 = ctypes.c_uint32
c_u64 = ctypes.c_uint64   # 8-byte aligned on every 64-bit ABI, as the header's __aligned_u64


# -- structures (byte offsets on the right, as the v6.6 header lays them out) ------------

class gpiochip_info(ctypes.Structure):            # 68 bytes
    _fields_ = [
        ("name", ctypes.c_char * GPIO_MAX_NAME_SIZE),    # 0  "gpiochip0"
        ("label", ctypes.c_char * GPIO_MAX_NAME_SIZE),   # 32 "pinctrl-bcm2711"
        ("lines", c_u32),                                # 64
    ]


class gpio_v2_line_values(ctypes.Structure):      # 16 bytes
    _fields_ = [
        ("bits", c_u64),   # 0  bit i = the value of request.offsets[i] (NOT the chip offset)
        ("mask", c_u64),   # 8  bit i selects request.offsets[i]
    ]


class _gpio_v2_line_attribute_value(ctypes.Union):   # 8 bytes
    _fields_ = [
        ("flags", c_u64),
        ("values", c_u64),
        ("debounce_period_us", c_u32),
    ]


class gpio_v2_line_attribute(ctypes.Structure):   # 16 bytes
    _anonymous_ = ("u",)
    _fields_ = [
        ("id", c_u32),                            # 0  GPIO_V2_LINE_ATTR_ID_*
        ("padding", c_u32),                       # 4  zero
        ("u", _gpio_v2_line_attribute_value),     # 8  flags | values | debounce_period_us
    ]


class gpio_v2_line_config_attribute(ctypes.Structure):   # 24 bytes
    _fields_ = [
        ("attr", gpio_v2_line_attribute),   # 0
        ("mask", c_u64),                    # 16 bit i -> request.offsets[i]
    ]


class gpio_v2_line_config(ctypes.Structure):      # 272 bytes
    _fields_ = [
        ("flags", c_u64),                   # 0  flags of every line no attribute overrides
        ("num_attrs", c_u32),               # 8
        ("padding", c_u32 * 5),             # 12 zero, or the kernel says EINVAL
        ("attrs", gpio_v2_line_config_attribute * GPIO_V2_LINE_NUM_ATTRS_MAX),   # 32
    ]


class gpio_v2_line_request(ctypes.Structure):     # 592 bytes
    _fields_ = [
        ("offsets", c_u32 * GPIO_V2_LINES_MAX),              # 0   chip line offsets
        ("consumer", ctypes.c_char * GPIO_MAX_NAME_SIZE),    # 256 shown by gpioinfo
        ("config", gpio_v2_line_config),                     # 288
        ("num_lines", c_u32),                                # 560
        ("event_buffer_size", c_u32),                        # 564
        ("padding", c_u32 * 5),                              # 568 zero, or EINVAL
        ("fd", ctypes.c_int32),                              # 588 OUT: the line fd
    ]


class gpio_v2_line_info(ctypes.Structure):        # 256 bytes
    _fields_ = [
        ("name", ctypes.c_char * GPIO_MAX_NAME_SIZE),        # 0  "GPIO17"
        ("consumer", ctypes.c_char * GPIO_MAX_NAME_SIZE),    # 32 who holds it, if anyone
        ("offset", c_u32),                                   # 64 IN: the chip offset
        ("num_attrs", c_u32),                                # 68
        ("flags", c_u64),                                    # 72 GPIO_V2_LINE_FLAG_*
        ("attrs", gpio_v2_line_attribute * GPIO_V2_LINE_NUM_ATTRS_MAX),   # 80
        ("padding", c_u32 * 4),                              # 240 zero on input
    ]


class gpio_v2_line_event(ctypes.Structure):       # 48 bytes, read() from the line fd
    _fields_ = [
        ("timestamp_ns", c_u64),   # 0  CLOCK_REALTIME with EVENT_CLOCK_REALTIME
        ("id", c_u32),             # 8  GPIO_V2_LINE_EVENT_RISING_EDGE | _FALLING_EDGE
        ("offset", c_u32),         # 12 the chip offset of the line
        ("seqno", c_u32),          # 16 of all the request's lines (= line_seqno for one)
        ("line_seqno", c_u32),     # 20 of this line, from 1
        ("padding", c_u32 * 6),    # 24
    ]


# -- ioctl numbers (asm-generic encoding: arm64 and x86_64 alike) --------------------------

_IOC_NRSHIFT, _IOC_TYPESHIFT, _IOC_SIZESHIFT, _IOC_DIRSHIFT = 0, 8, 16, 30
_IOC_WRITE, _IOC_READ = 1, 2
GPIO_IOCTL_TYPE = 0xB4


def _IOC(direction, type_, nr, size):
    return ((direction << _IOC_DIRSHIFT) | (type_ << _IOC_TYPESHIFT) | (nr << _IOC_NRSHIFT)
            | (size << _IOC_SIZESHIFT))


def _IOR(type_, nr, ctype):
    return _IOC(_IOC_READ, type_, nr, ctypes.sizeof(ctype))


def _IOWR(type_, nr, ctype):
    return _IOC(_IOC_READ | _IOC_WRITE, type_, nr, ctypes.sizeof(ctype))


GPIO_GET_CHIPINFO_IOCTL = _IOR(GPIO_IOCTL_TYPE, 0x01, gpiochip_info)                 # 0x8044B401
GPIO_V2_GET_LINEINFO_IOCTL = _IOWR(GPIO_IOCTL_TYPE, 0x05, gpio_v2_line_info)         # 0xC100B405
GPIO_V2_GET_LINE_IOCTL = _IOWR(GPIO_IOCTL_TYPE, 0x07, gpio_v2_line_request)          # 0xC250B407
GPIO_V2_LINE_SET_CONFIG_IOCTL = _IOWR(GPIO_IOCTL_TYPE, 0x0D, gpio_v2_line_config)    # 0xC110B40D
GPIO_V2_LINE_GET_VALUES_IOCTL = _IOWR(GPIO_IOCTL_TYPE, 0x0E, gpio_v2_line_values)    # 0xC010B40E
GPIO_V2_LINE_SET_VALUES_IOCTL = _IOWR(GPIO_IOCTL_TYPE, 0x0F, gpio_v2_line_values)    # 0xC010B40F

# What the kernel header says, for layout_problems().
EXPECTED_SIZES = {
    "gpiochip_info": 68, "gpio_v2_line_values": 16, "gpio_v2_line_attribute": 16,
    "gpio_v2_line_config_attribute": 24, "gpio_v2_line_config": 272,
    "gpio_v2_line_request": 592, "gpio_v2_line_info": 256, "gpio_v2_line_event": 48,
}
EXPECTED_IOCTLS = {
    "GPIO_GET_CHIPINFO_IOCTL": 0x8044B401, "GPIO_V2_GET_LINEINFO_IOCTL": 0xC100B405,
    "GPIO_V2_GET_LINE_IOCTL": 0xC250B407, "GPIO_V2_LINE_SET_CONFIG_IOCTL": 0xC110B40D,
    "GPIO_V2_LINE_GET_VALUES_IOCTL": 0xC010B40E, "GPIO_V2_LINE_SET_VALUES_IOCTL": 0xC010B40F,
}


def layout_problems():
    """How ctypes' layout differs from the kernel header's (empty: none).

    Checked when a line is opened rather than asserted at import: a wrong
    size would make every ioctl number wrong and the kernel would see
    garbage, so opening refuses, but merely importing the module (on a
    laptop, in a test) must never fail."""
    problems = []
    for name, size in EXPECTED_SIZES.items():
        actual = ctypes.sizeof(globals()[name])
        if actual != size:
            problems.append("sizeof(%s) = %d, the kernel's is %d" % (name, actual, size))
    for name, number in EXPECTED_IOCTLS.items():
        if globals()[name] != number:
            problems.append("%s = 0x%08X, the kernel's is 0x%08X" % (name, globals()[name], number))
    if gpio_v2_line_request.fd.offset != 588 or gpio_v2_line_request.config.offset != 288:
        problems.append("gpio_v2_line_request fields are not where the kernel puts them")
    event = gpio_v2_line_event
    if (event.id.offset, event.offset.offset, event.seqno.offset, event.line_seqno.offset,
            event.padding.offset) != (8, 12, 16, 20, 24):
        problems.append("gpio_v2_line_event fields are not where the kernel puts them")
    return problems


class GpioError(OSError):
    """A GPIO chip or line that cannot be used: none found, a line out of
    range or held by another process, a request the kernel refused. A
    permission problem is raised as PermissionError instead (see
    permission_error), because its cure is different."""


def permission_error(error, path):
    """A PermissionError that says what to fix. In the Pi's container the
    usual cause is a missing device-cgroup rule for the gpiochip major (the
    node is visible through the /dev bind mount, but opening it is denied);
    on the host, a user outside the gpio group."""
    return PermissionError(
        error.errno or errno.EACCES,
        "permission denied opening %s (in Docker: device_cgroup_rules \"c <major>:* rmw\" with "
        "the major from `ls -l %s`, typically 254; on the host: the gpio group)" % (path, path))


class Syscalls:
    """The real kernel. Tests pass an object with the same methods."""

    def open(self, path):
        return os.open(path, os.O_RDWR | os.O_CLOEXEC)

    def close(self, fd):
        os.close(fd)

    def ioctl(self, fd, request, arg):
        # mutate_flag=True on a writable buffer (a ctypes structure or a
        # bytearray): no failed parse as a read-only buffer first, and no new
        # bytes object made for the result. That halves fcntl.ioctl's own
        # cost, which for SET_VALUES lies inside the edge's timing bracket.
        # Python retries neither ioctl nor its EINTR.
        while True:
            try:
                return fcntl.ioctl(fd, request, arg, True)
            except InterruptedError:
                continue

    def read(self, fd, size):
        """Up to `size` bytes from fd (a line fd: whole events). Python
        retries EINTR itself (PEP 475)."""
        return os.read(fd, size)

    def wait_readable(self, fd, timeout_s):
        """True once fd has something to read (or an error to report: the
        read then raises it), False after timeout_s seconds without."""
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLPRI)
        return bool(poller.poll(max(0, int(timeout_s * 1000))))

    def chips(self, dev_dir="/dev"):
        """The GPIO character devices' paths, in any order."""
        try:
            names = os.listdir(dev_dir)
        except OSError:
            return []
        return [os.path.join(dev_dir, name) for name in names if CHIP_NAME.match(name)]


CHIP_NAME = re.compile(r"^gpiochip(\d+)$")


def _chip_number(path):
    match = CHIP_NAME.match(os.path.basename(path))
    return int(match.group(1)) if match else 1 << 30


def _text(raw):
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def _chip_info(syscalls, fd):
    info = gpiochip_info()
    syscalls.ioctl(fd, GPIO_GET_CHIPINFO_IOCTL, info)
    return {"name": _text(info.name), "label": _text(info.label), "lines": int(info.lines)}


def _line_info(syscalls, fd, offset):
    info = gpio_v2_line_info()   # zeroed: the kernel wants the padding zero on input
    info.offset = offset
    syscalls.ioctl(fd, GPIO_V2_GET_LINEINFO_IOCTL, info)
    return {"name": _text(info.name), "consumer": _text(info.consumer), "flags": int(info.flags)}


def _open_chip(syscalls, path):
    try:
        return syscalls.open(path)
    except PermissionError as error:
        raise permission_error(error, path) from error
    except FileNotFoundError as error:
        raise GpioError(errno.ENOENT, "no GPIO chip %s" % path) from error


def chip_info(path, syscalls=None):
    """{name, label, lines} of the chip at `path`."""
    syscalls = syscalls or Syscalls()
    fd = _open_chip(syscalls, path)
    try:
        return _chip_info(syscalls, fd)
    finally:
        syscalls.close(fd)


def find_header_chip(labels=HEADER_CHIP_LABELS, syscalls=None, dev_dir="/dev"):
    """The path of the first /dev/gpiochipN (lowest N) whose label is one of
    `labels`.

    A chip that cannot be opened for lack of permission does not count as
    "not this one": when no readable chip matches, the PermissionError is
    raised, so a missing container rule is reported as that and not as
    "no such chip"."""
    syscalls = syscalls or Syscalls()
    paths = sorted(syscalls.chips(dev_dir), key=lambda p: (_chip_number(p), p))
    if not paths:
        raise GpioError(errno.ENOENT, "no GPIO character devices in %s (not a Raspberry Pi, or "
                                      "/dev not bind-mounted into the container)" % dev_dir)
    seen, denied = [], None
    for path in paths:
        try:
            info = chip_info(path, syscalls)
        except PermissionError as error:
            denied = denied or error
            continue
        except OSError as error:
            seen.append("%s (%s)" % (path, error.strerror or error))
            continue
        if info["label"] in labels:
            return path
        seen.append("%s [%s]" % (path, info["label"]))
    if denied is not None:
        raise denied
    raise GpioError(errno.ENOENT, "no GPIO chip labelled %s: found %s; name the chip with "
                                  "gpio_chip" % (" or ".join(labels), ", ".join(seen)))


def output_request(line, initial=False, active_low=False, consumer=DEFAULT_CONSUMER):
    """The GPIO_V2_GET_LINE_IOCTL argument for one push-pull output line.

    The structure comes zeroed from ctypes, and every padding field must stay
    zero (the kernel answers EINVAL otherwise). The line is index 0 of the
    request, so bit 0 of every mask and value refers to it. The initial
    level goes in an OUTPUT_VALUES attribute: the kernel sets the output
    level before it switches the pin to output, so the LED never flashes
    on at startup. Values are logical: with ACTIVE_LOW, 1 drives the pin low
    (the kernel inverts), so "on" means on however the LED is wired."""
    request = gpio_v2_line_request()
    request.offsets[0] = line
    request.num_lines = 1
    request.consumer = consumer.encode("utf-8")[:GPIO_MAX_NAME_SIZE - 1]   # keeps the NUL
    request.config.flags = GPIO_V2_LINE_FLAG_OUTPUT | (
        GPIO_V2_LINE_FLAG_ACTIVE_LOW if active_low else 0)
    request.config.num_attrs = 1
    attribute = request.config.attrs[0]
    attribute.attr.id = GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES
    attribute.attr.values = 1 if initial else 0
    attribute.mask = 1
    return request


def input_request(line, bias="pull_down", debounce_us=0, active_low=False,
                  event_buffer=256, consumer=EDGE_CONSUMER):
    """The GPIO_V2_GET_LINE_IOCTL argument for one input line reporting both
    edges, stamped by the kernel on CLOCK_REALTIME.

    Flags: INPUT | EDGE_RISING | EDGE_FALLING | EVENT_CLOCK_REALTIME, the
    bias (BIAS_FLAGS) and ACTIVE_LOW if asked. With ACTIVE_LOW the kernel
    reports levels and edge ids logically: RISING = became active (the pin
    went low). debounce_us > 0 adds a DEBOUNCE attribute for the line (the
    kernel then stamps an edge when the debounce period ends, not at the
    edge: see GpioEdgeInput). event_buffer: events the kernel holds for the
    line before it drops the oldest (0 = its default, 16)."""
    if bias not in BIAS_FLAGS:
        raise ValueError("bias must be one of %s, not %r" % (", ".join(BIAS_FLAGS), bias))
    if type(debounce_us) is not int or not 0 <= debounce_us <= 0xFFFFFFFF:
        raise ValueError("debounce_us must be a whole number of us >= 0, not %r" % (debounce_us,))
    if type(event_buffer) is not int or not 0 <= event_buffer <= EVENT_BUFFER_MAX:
        raise ValueError("event_buffer must be 0..%d events, not %r" % (
            EVENT_BUFFER_MAX, event_buffer))
    request = gpio_v2_line_request()
    request.offsets[0] = line
    request.num_lines = 1
    request.consumer = consumer.encode("utf-8")[:GPIO_MAX_NAME_SIZE - 1]   # keeps the NUL
    request.event_buffer_size = event_buffer
    request.config.flags = (GPIO_V2_LINE_FLAG_INPUT | GPIO_V2_LINE_FLAG_EDGE_RISING
                            | GPIO_V2_LINE_FLAG_EDGE_FALLING
                            | GPIO_V2_LINE_FLAG_EVENT_CLOCK_REALTIME | BIAS_FLAGS[bias]
                            | (GPIO_V2_LINE_FLAG_ACTIVE_LOW if active_low else 0))
    if debounce_us:
        request.config.num_attrs = 1
        attribute = request.config.attrs[0]
        attribute.attr.id = GPIO_V2_LINE_ATTR_ID_DEBOUNCE
        attribute.attr.debounce_period_us = debounce_us
        attribute.mask = 1
    return request


def ceil_us(ns):
    return -(-ns // 1000)


def _check_layout():
    problems = layout_problems()
    if problems:
        raise GpioError(errno.EINVAL, "ctypes does not lay out the GPIO structures as the "
                                      "kernel does: " + "; ".join(problems))


def _held_by(consumer):
    """Who holds a busy line, from its consumer label, for an error message."""
    if not consumer:
        return "another process"
    hint = CONSUMER_HINTS.get(consumer)
    return "%r (%s)" % (consumer, hint) if hint else repr(consumer)


def _request_line(syscalls, chip_path, offset, request, what, refused_hint=None):
    """Find the chip (chip_path "" = the header chip by label), check the
    line, and hand it `request` (GPIO_V2_GET_LINE_IOCTL). Returns (path,
    chip info, line info, line fd); the chip fd is closed whatever happens.
    `what` ("an output") goes into the error messages; refused_hint(errno)
    may add a cause to a refused request's message."""
    path = chip_path or find_header_chip(syscalls=syscalls)
    chip_fd = _open_chip(syscalls, path)
    try:
        try:
            chip = _chip_info(syscalls, chip_fd)
        except OSError as error:
            # ENOTTY: a path that is not a GPIO character device.
            raise GpioError(error.errno, "%s is not a GPIO chip: %s" % (
                path, error.strerror or error)) from error
        if offset >= chip["lines"]:
            raise GpioError(errno.EINVAL, "%s (%s) has lines 0..%d, not %d" % (
                path, chip["label"], chip["lines"] - 1, offset))
        try:
            line = _line_info(syscalls, chip_fd, offset)
        except OSError as error:
            raise GpioError(error.errno, "reading line %d of %s: %s" % (
                offset, path, error.strerror or error)) from error
        try:
            syscalls.ioctl(chip_fd, GPIO_V2_GET_LINE_IOCTL, request)
        except PermissionError as error:
            raise permission_error(error, path) from error
        except OSError as error:
            if error.errno == errno.EBUSY:
                raise GpioError(errno.EBUSY, "line %d (%s) of %s is in use by %s" % (
                    offset, line["name"] or "unnamed", path, _held_by(line["consumer"])),
                ) from error
            hint = refused_hint(error.errno) if refused_hint else None
            raise GpioError(error.errno, "requesting line %d of %s as %s: %s%s" % (
                offset, path, what, error.strerror or error,
                " (%s)" % hint if hint else "")) from error
    finally:
        syscalls.close(chip_fd)
    # The line fd outlives the chip fd: the request holds its own
    # reference to the chip. Zero or negative means the kernel failed.
    if request.fd <= 0:
        raise GpioError(errno.EIO, "GPIO_V2_GET_LINE_IOCTL on %s returned fd %d" % (
            path, request.fd))
    return path, chip, line, int(request.fd)


class GpioOutput:
    """One line of a GPIO chip, requested as an output.

    chip_path "" finds the header chip by label (find_header_chip).
    active_low: the LED is wired from 3.3 V to the pin (on when the pin is
    low); "on" stays logical.
    clock_ns: the realtime clock, in integer ns, read around each write.

    Not thread-safe: one thread drives the line (led_sync's edge thread,
    with close() serialised against it by the node)."""

    def __init__(self, chip_path="", line=17, active_low=False, consumer=DEFAULT_CONSUMER,
                 syscalls=None, clock_ns=time.time_ns):
        if type(line) is not int or line < 0:
            raise ValueError("GPIO line must be a non-negative integer, not %r" % (line,))
        self.chip_path = chip_path or ""
        self.line = line
        self.active_low = bool(active_low)
        self.consumer = consumer
        self._syscalls = syscalls or Syscalls()
        self._clock_ns = clock_ns
        self._fd = None
        self.info = None     # what open() returned
        self.level = None    # the logical level last written; None while closed

    def fileno(self):
        return self._fd

    @property
    def opened(self):
        return self._fd is not None

    def open(self, initial=False):
        """Request the line as an output at `initial`; return what was opened:
        {path, name, label, lines, line, line_name, consumer, active_low}."""
        if self._fd is not None:
            raise GpioError(errno.EBUSY, "GPIO line %d is already open" % self.line)
        _check_layout()
        syscalls = self._syscalls
        request = output_request(self.line, initial, self.active_low, self.consumer)
        path, chip, line, fd = _request_line(syscalls, self.chip_path, self.line, request,
                                             "an output")
        self._fd = fd
        # Both SET_VALUES arguments allocated once, as writable buffers (see
        # Syscalls.ioctl): nothing is built between the two clock reads.
        self._on = bytearray(gpio_v2_line_values(bits=1, mask=1))
        self._off = bytearray(gpio_v2_line_values(bits=0, mask=1))
        self._ioctl = syscalls.ioctl
        self.level = bool(initial)
        self.info = {"path": path, "name": chip["name"], "label": chip["label"],
                     "lines": chip["lines"], "line": self.line, "line_name": line["name"],
                     "consumer": self.consumer, "active_low": self.active_low}
        return dict(self.info)

    def set(self, on):
        """Drive the line on (True) or off; return (before_us, after_us): the
        realtime clock right before and right after the write, in integer us.

        `before` is rounded down and `after` up, so the bracket in us still
        holds the instant the pin changed. Its width is the uncertainty: a
        few us on a Pi 4, much more when the thread lost the CPU or the GIL
        inside it (the caller judges, see led_sync's max_span_us)."""
        fd = self._fd
        if fd is None:
            raise GpioError(errno.EBADF, "GPIO line %d is not open" % self.line)
        value = self._on if on else self._off
        ioctl = self._ioctl
        clock = self._clock_ns
        before = clock()
        try:
            ioctl(fd, GPIO_V2_LINE_SET_VALUES_IOCTL, value)
        except OSError as error:
            self.level = None   # unknown now
            raise GpioError(error.errno, "setting GPIO line %d: %s" % (
                self.line, error.strerror or error)) from error
        after = clock()
        self.level = bool(on)
        return before // 1000, ceil_us(after)

    def close(self):
        """Drive the line off, then release it. Safe to call twice.

        Off first: Raspberry Pi kernels leave a released line at its last
        level, so an LED left on would stay lit after the node exits. The
        line is released even when that write fails, and the failure is
        raised afterwards."""
        fd = self._fd
        if fd is None:
            return
        failure = None
        try:
            self.set(False)
        except OSError as error:
            failure = error
        finally:
            self._fd = None
            self.level = None
            self._syscalls.close(fd)
        if failure is not None:
            raise failure

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeGpioOutput:
    """GpioOutput's interface without hardware (chip_path "fake"), for tests
    and for dry runs of the LED node on a machine with no GPIO.

    `writes` records every set() as (before_us, after_us, on); `level` is the
    logical level of the pin (None before open; after close, the level it
    was left at). set_hook(on), when given, runs between the two clock
    reads, so a test can make a write slow, or fail."""

    def __init__(self, chip_path=FAKE_CHIP, line=17, active_low=False, consumer=DEFAULT_CONSUMER,
                 syscalls=None, clock_ns=time.time_ns, set_hook=None, lines=64):
        if type(line) is not int or line < 0:
            raise ValueError("GPIO line must be a non-negative integer, not %r" % (line,))
        self.chip_path = chip_path or FAKE_CHIP
        self.line = line
        self.active_low = bool(active_low)
        self.consumer = consumer
        self._clock_ns = clock_ns
        self._lines = lines
        self.set_hook = set_hook
        self.info = None
        self.level = None
        self.opened = False
        self.closed = False
        self.initial = None
        self.writes = []

    def fileno(self):
        return None

    def open(self, initial=False):
        if self.opened:
            raise GpioError(errno.EBUSY, "GPIO line %d is already open" % self.line)
        if self.line >= self._lines:
            raise GpioError(errno.EINVAL, "%s has lines 0..%d, not %d" % (
                self.chip_path, self._lines - 1, self.line))
        self.opened, self.closed = True, False
        self.initial = self.level = bool(initial)
        self.info = {"path": self.chip_path, "name": FAKE_CHIP, "label": FAKE_CHIP,
                     "lines": self._lines, "line": self.line, "line_name": "FAKE%d" % self.line,
                     "consumer": self.consumer, "active_low": self.active_low}
        return dict(self.info)

    def set(self, on):
        if not self.opened:
            raise GpioError(errno.EBADF, "GPIO line %d is not open" % self.line)
        before = self._clock_ns()
        if self.set_hook is not None:
            self.set_hook(bool(on))
        self.level = bool(on)
        after = self._clock_ns()
        bracket = (before // 1000, ceil_us(after))
        self.writes.append(bracket + (bool(on),))
        return bracket

    def close(self):
        """Off, then released; `level` keeps the pin's last level, as a
        Raspberry Pi kernel does after release."""
        if not self.opened:
            return
        try:
            self.set(False)
        finally:
            self.opened, self.closed = False, True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_gpio(chip_path="", line=17, active_low=False, consumer=DEFAULT_CONSUMER, **kwargs):
    """FakeGpioOutput for chip_path "fake", GpioOutput otherwise."""
    if chip_path == FAKE_CHIP:
        return FakeGpioOutput(chip_path, line, active_low, consumer, **kwargs)
    return GpioOutput(chip_path, line, active_low, consumer, **kwargs)


# -- one input line, its edges stamped by the kernel -----------------------------------------

EVENT_SIZE = ctypes.sizeof(gpio_v2_line_event)   # 48
# Events asked for per read(): more than the kernel ever queues at a human pace.
READ_EVENTS = 64

# One edge as read_events() gives it: the kernel's CLOCK_REALTIME stamp
# (ns), whether the line became active (logical: "touched", "LED lit"), the
# line's event number (from 1; a gap = events the kernel dropped from a
# full buffer) and the request's.
Edge = collections.namedtuple("Edge", "timestamp_ns rising line_seqno seqno")


def parse_events(data):
    """The Edges in a read() of whole struct gpio_v2_line_events."""
    if len(data) % EVENT_SIZE:
        raise GpioError(errno.EIO, "read %d bytes from a GPIO line, not a whole number of "
                                   "%d-byte events" % (len(data), EVENT_SIZE))
    edges = []
    for start in range(0, len(data), EVENT_SIZE):
        event = gpio_v2_line_event.from_buffer_copy(data, start)
        if event.id not in (GPIO_V2_LINE_EVENT_RISING_EDGE, GPIO_V2_LINE_EVENT_FALLING_EDGE):
            raise GpioError(errno.EIO, "GPIO line event with unknown id %d" % event.id)
        edges.append(Edge(int(event.timestamp_ns), event.id == GPIO_V2_LINE_EVENT_RISING_EDGE,
                          int(event.line_seqno), int(event.seqno)))
    return edges


def _refused_input_hint(code):
    if code == errno.EINVAL:
        return ("EVENT_CLOCK_REALTIME needs Linux 5.11 or later; a bias needs 5.5 or later; "
                "check `uname -r`")
    return None


class GpioEdgeInput:
    """One line of a GPIO chip, requested as an input whose edges the kernel
    stamps on CLOCK_REALTIME and queues on the line fd.

    The stamp is taken in the GPIO interrupt's hard handler, so it lags the
    edge by the interrupt latency only (microseconds on a Pi 4), however
    late the reading thread runs. The edge's direction is not: with both
    edges requested the kernel reads the line's level in its threaded
    handler to name it, so two edges closer together than that handler's
    latency (a glitch, contact bounce) come out with the same id, and the
    caller sees two risings in a row, or as one event (the line's
    interrupt stays masked until the threaded handler is done, and
    line_seqno is counted there: no gap shows it). With debounce_us > 0 the kernel
    debounces in software and stamps each edge when the debounce period
    ends, on a workqueue (late by debounce_us rounded up to a scheduler
    tick, plus the workqueue's delay): no longer the edge's instant.

    chip_path "" finds the header chip by label (find_header_chip).
    Levels and edge ids are logical: with active_low, rising = the line
    became active (the pin went low), value() True = active.

    Not thread-safe: one thread reads (gpio_edges' reader); value() may be
    called from another, and close() only after the reader has stopped."""

    def __init__(self, chip_path="", line=27, active_low=False, consumer=EDGE_CONSUMER,
                 syscalls=None):
        if type(line) is not int or line < 0:
            raise ValueError("GPIO line must be a non-negative integer, not %r" % (line,))
        self.chip_path = chip_path or ""
        self.line = line
        self.active_low = bool(active_low)
        self.consumer = consumer
        self._syscalls = syscalls or Syscalls()
        self._fd = None
        self.info = None     # what open() returned

    def fileno(self):
        return self._fd

    @property
    def opened(self):
        return self._fd is not None

    def open(self, bias="pull_down", debounce_us=0, event_buffer=256):
        """Request the line; return what was opened: {path, name, label,
        lines, line, line_name, consumer, active_low, bias, debounce_us,
        event_buffer}."""
        if self._fd is not None:
            raise GpioError(errno.EBUSY, "GPIO line %d is already open" % self.line)
        _check_layout()
        request = input_request(self.line, bias, debounce_us, self.active_low, event_buffer,
                                self.consumer)
        path, chip, line, fd = _request_line(self._syscalls, self.chip_path, self.line,
                                             request, "an edge input", _refused_input_hint)
        self._fd = fd
        self.info = {"path": path, "name": chip["name"], "label": chip["label"],
                     "lines": chip["lines"], "line": self.line, "line_name": line["name"],
                     "consumer": self.consumer, "active_low": self.active_low, "bias": bias,
                     "debounce_us": debounce_us, "event_buffer": event_buffer}
        return dict(self.info)

    def read_events(self, timeout_s):
        """The edges queued on the line, oldest first, waiting up to
        timeout_s for the first; [] when none came."""
        fd = self._fd
        if fd is None:
            raise GpioError(errno.EBADF, "GPIO line %d is not open" % self.line)
        try:
            if not self._syscalls.wait_readable(fd, timeout_s):
                return []
            data = self._syscalls.read(fd, EVENT_SIZE * READ_EVENTS)
        except OSError as error:
            raise GpioError(error.errno, "reading edges of GPIO line %d: %s" % (
                self.line, error.strerror or error)) from error
        return parse_events(data)

    def value(self):
        """The line's logical level now (True = active)."""
        fd = self._fd
        if fd is None:
            raise GpioError(errno.EBADF, "GPIO line %d is not open" % self.line)
        values = bytearray(gpio_v2_line_values(bits=0, mask=1))
        try:
            self._syscalls.ioctl(fd, GPIO_V2_LINE_GET_VALUES_IOCTL, values)
        except OSError as error:
            raise GpioError(error.errno, "reading GPIO line %d: %s" % (
                self.line, error.strerror or error)) from error
        return bool(gpio_v2_line_values.from_buffer(values).bits & 1)

    def close(self):
        """Release the line. Safe to call twice."""
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        self._syscalls.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeGpioEdgeInput:
    """GpioEdgeInput's interface without hardware (chip_path "fake"), for
    tests and dry runs of gpio_edges on a machine with no GPIO.

    Nothing happens on its own: feed() queues an edge (stamped now on
    clock_ns unless given, numbered on unless line_seqno is given, so a
    test can leave a gap), fail() makes the next read_events() raise.
    read_events() waits for a fed edge up to its timeout, as the real
    one waits on the fd."""

    def __init__(self, chip_path=FAKE_CHIP, line=27, active_low=False, consumer=EDGE_CONSUMER,
                 syscalls=None, clock_ns=time.time_ns, lines=64, level=False):
        if type(line) is not int or line < 0:
            raise ValueError("GPIO line must be a non-negative integer, not %r" % (line,))
        self.chip_path = chip_path or FAKE_CHIP
        self.line = line
        self.active_low = bool(active_low)
        self.consumer = consumer
        self._clock_ns = clock_ns
        self._lines = lines
        self._cond = threading.Condition()
        self._queue = collections.deque()
        self._error = None
        self.level = bool(level)     # the logical level value() reads
        self.line_seqno = 0
        self.info = None
        self.opened = False
        self.closed = False
        self.reads = 0

    def fileno(self):
        return None

    def open(self, bias="pull_down", debounce_us=0, event_buffer=256):
        if self.opened:
            raise GpioError(errno.EBUSY, "GPIO line %d is already open" % self.line)
        input_request(self.line, bias, debounce_us, self.active_low, event_buffer)  # validates
        if self.line >= self._lines:
            raise GpioError(errno.EINVAL, "%s has lines 0..%d, not %d" % (
                self.chip_path, self._lines - 1, self.line))
        self.opened, self.closed = True, False
        self.info = {"path": self.chip_path, "name": FAKE_CHIP, "label": FAKE_CHIP,
                     "lines": self._lines, "line": self.line, "line_name": "FAKE%d" % self.line,
                     "consumer": self.consumer, "active_low": self.active_low, "bias": bias,
                     "debounce_us": debounce_us, "event_buffer": event_buffer}
        return dict(self.info)

    def feed(self, rising, timestamp_ns=None, line_seqno=None):
        """Queue one edge; returns it."""
        with self._cond:
            self.line_seqno = self.line_seqno + 1 if line_seqno is None else int(line_seqno)
            edge = Edge(self._clock_ns() if timestamp_ns is None else int(timestamp_ns),
                        bool(rising), self.line_seqno, self.line_seqno)
            self.level = bool(rising)
            self._queue.append(edge)
            self._cond.notify_all()
        return edge

    def fail(self, error):
        with self._cond:
            self._error = error
            self._cond.notify_all()

    def read_events(self, timeout_s):
        with self._cond:
            if not self.opened:
                raise GpioError(errno.EBADF, "GPIO line %d is not open" % self.line)
            self._cond.wait_for(lambda: self._queue or self._error is not None or not self.opened,
                                timeout_s)
            self.reads += 1
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            edges = list(self._queue)
            self._queue.clear()
            return edges

    def value(self):
        if not self.opened:
            raise GpioError(errno.EBADF, "GPIO line %d is not open" % self.line)
        return self.level

    def close(self):
        with self._cond:
            if not self.opened:
                return
            self.opened, self.closed = False, True
            self._cond.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_edge_input(chip_path="", line=27, active_low=False, consumer=EDGE_CONSUMER, **kwargs):
    """FakeGpioEdgeInput for chip_path "fake", GpioEdgeInput otherwise."""
    if chip_path == FAKE_CHIP:
        return FakeGpioEdgeInput(chip_path, line, active_low, consumer, **kwargs)
    return GpioEdgeInput(chip_path, line, active_low, consumer, **kwargs)

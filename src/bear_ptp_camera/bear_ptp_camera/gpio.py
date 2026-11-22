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
"""

import ctypes
import errno
import os
import re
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

# The chips whose lines are the 40-pin header: Pi 4, Pi 0-3, Pi 5.
HEADER_CHIP_LABELS = ("pinctrl-bcm2711", "pinctrl-bcm2835", "pinctrl-rp1")

DEFAULT_CONSUMER = "bear_ptp_led"
# chip_path that means "no hardware": FakeGpioOutput.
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
    "gpio_v2_line_request": 592, "gpio_v2_line_info": 256,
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


def ceil_us(ns):
    return -(-ns // 1000)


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
        problems = layout_problems()
        if problems:
            raise GpioError(errno.EINVAL, "ctypes does not lay out the GPIO structures as the "
                                          "kernel does: " + "; ".join(problems))
        syscalls = self._syscalls
        path = self.chip_path or find_header_chip(syscalls=syscalls)
        chip_fd = _open_chip(syscalls, path)
        try:
            try:
                chip = _chip_info(syscalls, chip_fd)
            except OSError as error:
                # ENOTTY: a path that is not a GPIO character device.
                raise GpioError(error.errno, "%s is not a GPIO chip: %s" % (
                    path, error.strerror or error)) from error
            if self.line >= chip["lines"]:
                raise GpioError(errno.EINVAL, "%s (%s) has lines 0..%d, not %d" % (
                    path, chip["label"], chip["lines"] - 1, self.line))
            try:
                line = _line_info(syscalls, chip_fd, self.line)
            except OSError as error:
                raise GpioError(error.errno, "reading line %d of %s: %s" % (
                    self.line, path, error.strerror or error)) from error
            request = output_request(self.line, initial, self.active_low, self.consumer)
            try:
                syscalls.ioctl(chip_fd, GPIO_V2_GET_LINE_IOCTL, request)
            except PermissionError as error:
                raise permission_error(error, path) from error
            except OSError as error:
                if error.errno == errno.EBUSY:
                    raise GpioError(errno.EBUSY, "line %d (%s) of %s is in use by %s" % (
                        self.line, line["name"] or "unnamed", path,
                        repr(line["consumer"]) if line["consumer"] else "another process"),
                    ) from error
                raise GpioError(error.errno, "requesting line %d of %s as an output: %s" % (
                    self.line, path, error.strerror or error)) from error
        finally:
            syscalls.close(chip_fd)
        # The line fd outlives the chip fd: the request holds its own
        # reference to the chip. Zero or negative means the kernel failed.
        if request.fd <= 0:
            raise GpioError(errno.EIO, "GPIO_V2_GET_LINE_IOCTL on %s returned fd %d" % (
                path, request.fd))
        self._fd = int(request.fd)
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

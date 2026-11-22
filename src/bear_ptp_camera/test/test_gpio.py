"""gpio: the v2 character-device ABI and one output line, against a fake kernel.

The fake checks every request byte for byte against an image packed here
with struct from the offsets in include/uapi/linux/gpio.h (v6.6), not from
the module's ctypes classes, so a layout mistake cannot hide behind itself.
No test touches GPIO hardware: what the real kernel does with these bytes
was verified separately (research) and has to be seen on the Pi.
"""

import ctypes
import errno
import os
import struct

import pytest

from bear_ptp_camera import gpio
from bear_ptp_camera.gpio import (FakeGpioOutput, GpioError, GpioOutput, Syscalls,
                                  find_header_chip, make_gpio, output_request)

CHIPINFO = 0x8044B401
LINEINFO = 0xC100B405
GET_LINE = 0xC250B407
SET_VALUES = 0xC010B40F


def request_image(line, initial=False, active_low=False, consumer=b"bear_ptp_led", fd=0):
    """struct gpio_v2_line_request for one output line, packed by hand:
    offsets[64] @0, consumer[32] @256, config @288 (flags u64, num_attrs u32,
    padding[5], attrs[10] of {id u32, padding u32, values u64, mask u64}),
    num_lines @560, event_buffer_size @564, padding[5] @568, fd @588."""
    flags = 0x8 | (0x2 if active_low else 0)          # OUTPUT | ACTIVE_LOW
    attrs = [2, 0, 1 if initial else 0, 1] + [0, 0, 0, 0] * 9   # OUTPUT_VALUES, mask bit 0
    image = struct.pack("<64I32sQI5I" + "IIQQ" * 10 + "II5Ii",
                        *([line] + [0] * 63), consumer, flags, 1, *([0] * 5), *attrs,
                        1, 0, *([0] * 5), fd)
    assert len(image) == 592
    return image


def poke(arg, offset, data):
    """Write bytes into the caller's buffer, as copy_to_user would."""
    if isinstance(arg, bytearray):
        arg[offset:offset + len(data)] = data
    else:
        ctypes.memmove(ctypes.addressof(arg) + offset, data, len(data))


def chip(label, lines, name="", line_names=None, used=None, open_error=None):
    return {"label": label, "lines": lines, "name": name, "line_names": line_names or {},
            "used": dict(used or {}), "open_error": open_error}


PI4 = {"/dev/gpiochip0": chip("pinctrl-bcm2711", 58, "gpiochip0", {17: "GPIO17"}),
       "/dev/gpiochip1": chip("raspberrypi-exp-gpio", 8, "gpiochip1")}


class FakeKernel:
    """The GPIO character device as seen through Syscalls: chips by path,
    fds, the four ioctls the module uses. Lines keep their level after
    release, as on a Raspberry Pi kernel."""

    def __init__(self, chips=None):
        chips = PI4 if chips is None else chips
        self.table = {path: dict(c, used=dict(c["used"])) for path, c in chips.items()}
        self.fds = {}             # fd -> ("chip", path) | ("line", path, offset, active_low)
        self.next_fd = 10
        self.log = []             # ioctl numbers in call order (and "clock" from a clock)
        self.requests = []        # raw bytes of each GET_LINE argument as received
        self.expect = None        # if set, the exact GET_LINE image required
        self.writes = []          # (fd, bits, mask) per SET_VALUES
        self.value_buffers = []   # the SET_VALUES argument objects
        self.levels = {}          # (path, offset) -> physical level (0/1)
        self.fail = {}            # ioctl number -> OSError to raise
        self.line_fd = None       # override the fd the kernel hands back
        self.closed = []

    def chips(self, dev_dir="/dev"):
        return list(self.table)

    def open(self, path):
        if path not in self.table:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        if self.table[path]["open_error"] is not None:
            raise self.table[path]["open_error"]
        fd, self.next_fd = self.next_fd, self.next_fd + 1
        self.fds[fd] = ("chip", path)
        return fd

    def close(self, fd):
        kind = self.fds.pop(fd)   # KeyError: closing an fd twice, or one never opened
        if kind[0] == "line":
            del self.table[kind[1]]["used"][kind[2]]
        self.closed.append(fd)

    def ioctl(self, fd, request, arg):
        if fd not in self.fds:
            raise OSError(errno.EBADF, "Bad file descriptor")
        self.log.append(request)
        if request in self.fail:
            raise self.fail[request]
        kind = self.fds[fd]
        if request == CHIPINFO:
            assert kind[0] == "chip" and len(bytes(arg)) == 68 and bytes(arg) == bytes(68)
            c = self.table[kind[1]]
            poke(arg, 0, struct.pack("<32s32sI", c["name"].encode(), c["label"].encode(),
                                     c["lines"]))
        elif request == LINEINFO:
            raw = bytes(arg)
            assert kind[0] == "chip" and len(raw) == 256
            # Only the offset is input; everything else (padding too) must be zero.
            assert raw[:64] == bytes(64) and raw[68:] == bytes(188)
            offset = struct.unpack_from("<I", raw, 64)[0]
            c = self.table[kind[1]]
            if offset >= c["lines"]:
                raise OSError(errno.EINVAL, "Invalid argument")
            consumer = c["used"].get(offset, "")
            poke(arg, 0, struct.pack("<32s32s", c["line_names"].get(offset, "").encode(),
                                     consumer.encode()))
            poke(arg, 72, struct.pack("<Q", 0x1 if consumer else 0))
        elif request == GET_LINE:
            raw = bytes(arg)
            assert kind[0] == "chip" and len(raw) == 592
            self.requests.append(raw)
            if self.expect is not None:
                assert raw == self.expect
            # What the kernel validates whatever the expectation.
            assert raw[300:320] == bytes(20), "config padding not zero"
            assert raw[568:592] == bytes(24), "request padding (or fd) not zero"
            num_lines, = struct.unpack_from("<I", raw, 560)
            assert num_lines == 1
            offset, = struct.unpack_from("<I", raw, 0)
            flags, num_attrs = struct.unpack_from("<QI", raw, 288)
            attr_id, _, values, mask = struct.unpack_from("<IIQQ", raw, 320)
            c = self.table[kind[1]]
            if offset >= c["lines"]:
                raise OSError(errno.EINVAL, "Invalid argument")
            if offset in c["used"]:
                raise OSError(errno.EBUSY, "Device or resource busy")
            active_low = bool(flags & 0x2)
            initial = values & 1 if (num_attrs and attr_id == 2 and mask & 1) else 0
            line_fd, self.next_fd = self.next_fd, self.next_fd + 1
            self.fds[line_fd] = ("line", kind[1], offset, active_low)
            c["used"][offset] = raw[256:288].split(b"\0", 1)[0].decode()
            self.levels[(kind[1], offset)] = initial ^ active_low
            poke(arg, 588, struct.pack("<i", line_fd if self.line_fd is None else self.line_fd))
        elif request == SET_VALUES:
            assert kind[0] == "line"
            # Pre-allocated and writable (see Syscalls.ioctl), never bytes.
            assert type(arg) is bytearray and len(arg) == 16
            self.value_buffers.append(arg)
            bits, mask = struct.unpack("<QQ", bytes(arg))
            self.writes.append((fd, bits, mask))
            if mask & ~1 or not mask:
                raise OSError(errno.EINVAL, "Invalid argument")
            _, path, offset, active_low = kind
            self.levels[(path, offset)] = (bits & 1) ^ active_low
        else:
            raise OSError(errno.ENOTTY, "Inappropriate ioctl for device")
        return 0


class ListClock:
    """A clock_ns returning the given values in turn, logging each read."""

    def __init__(self, kernel, values):
        self.kernel = kernel
        self.values = list(values)

    def __call__(self):
        self.kernel.log.append("clock")
        return self.values.pop(0)


def line_fds(kernel):
    return [fd for fd, kind in kernel.fds.items() if kind[0] == "line"]


# -- the ABI ----------------------------------------------------------------------------------

def test_ioctl_numbers_match_the_kernel_header():
    assert gpio.GPIO_GET_CHIPINFO_IOCTL == 0x8044B401
    assert gpio.GPIO_V2_GET_LINEINFO_IOCTL == 0xC100B405
    assert gpio.GPIO_V2_GET_LINE_IOCTL == 0xC250B407
    assert gpio.GPIO_V2_LINE_SET_CONFIG_IOCTL == 0xC110B40D
    assert gpio.GPIO_V2_LINE_GET_VALUES_IOCTL == 0xC010B40E
    assert gpio.GPIO_V2_LINE_SET_VALUES_IOCTL == 0xC010B40F
    # The helpers encode direction, size, type and number as asm-generic does.
    assert gpio._IOC(3, 0xB4, 0x07, 592) == 0xC250B407
    assert gpio._IOR(0xB4, 0x01, gpio.gpiochip_info) == (2 << 30) | (68 << 16) | 0xB401


def test_structure_sizes_and_offsets_match_the_kernel_header():
    sizes = {name: ctypes.sizeof(getattr(gpio, name)) for name in gpio.EXPECTED_SIZES}
    assert sizes == {"gpiochip_info": 68, "gpio_v2_line_values": 16,
                     "gpio_v2_line_attribute": 16, "gpio_v2_line_config_attribute": 24,
                     "gpio_v2_line_config": 272, "gpio_v2_line_request": 592,
                     "gpio_v2_line_info": 256}
    r = gpio.gpio_v2_line_request
    assert (r.offsets.offset, r.consumer.offset, r.config.offset, r.num_lines.offset,
            r.event_buffer_size.offset, r.padding.offset, r.fd.offset) == \
        (0, 256, 288, 560, 564, 568, 588)
    c = gpio.gpio_v2_line_config
    assert (c.flags.offset, c.num_attrs.offset, c.padding.offset, c.attrs.offset) == (0, 8, 12, 32)
    a = gpio.gpio_v2_line_attribute
    assert (a.id.offset, a.padding.offset, a.u.offset) == (0, 4, 8)
    assert gpio.gpio_v2_line_config_attribute.mask.offset == 16
    i = gpio.gpio_v2_line_info
    assert (i.offset.offset, i.num_attrs.offset, i.flags.offset, i.attrs.offset,
            i.padding.offset) == (64, 68, 72, 80, 240)
    assert (gpio.gpiochip_info.label.offset, gpio.gpiochip_info.lines.offset) == (32, 64)
    assert (gpio.gpio_v2_line_values.bits.offset, gpio.gpio_v2_line_values.mask.offset) == (0, 8)
    assert gpio.layout_problems() == []


def test_flag_and_attribute_constants():
    assert (gpio.GPIO_V2_LINE_FLAG_USED, gpio.GPIO_V2_LINE_FLAG_ACTIVE_LOW,
            gpio.GPIO_V2_LINE_FLAG_INPUT, gpio.GPIO_V2_LINE_FLAG_OUTPUT,
            gpio.GPIO_V2_LINE_FLAG_EVENT_CLOCK_REALTIME) == (0x1, 0x2, 0x4, 0x8, 0x800)
    assert (gpio.GPIO_V2_LINE_ATTR_ID_FLAGS, gpio.GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES,
            gpio.GPIO_V2_LINE_ATTR_ID_DEBOUNCE) == (1, 2, 3)
    assert (gpio.GPIO_MAX_NAME_SIZE, gpio.GPIO_V2_LINES_MAX,
            gpio.GPIO_V2_LINE_NUM_ATTRS_MAX) == (32, 64, 10)


def test_a_layout_mismatch_refuses_to_open_before_touching_the_kernel(monkeypatch):
    monkeypatch.setitem(gpio.EXPECTED_SIZES, "gpio_v2_line_request", 600)
    problems = gpio.layout_problems()
    assert problems and "gpio_v2_line_request" in problems[0]
    kernel = FakeKernel()
    with pytest.raises(GpioError) as raised:
        GpioOutput("/dev/gpiochip0", syscalls=kernel).open()
    assert raised.value.errno == errno.EINVAL and "kernel" in str(raised.value)
    assert kernel.log == [] and kernel.fds == {}


@pytest.mark.parametrize("line,initial,active_low,consumer", [
    (17, False, False, "bear_ptp_led"), (4, True, True, "x"), (57, False, True, ""),
    (0, True, False, "led on BCM0")])
def test_output_request_is_byte_exact(line, initial, active_low, consumer):
    request = output_request(line, initial, active_low, consumer)
    assert bytes(request) == request_image(line, initial, active_low, consumer.encode())


def test_a_long_consumer_is_cut_to_31_bytes_keeping_the_nul():
    raw = bytes(output_request(17, consumer="a" * 40))
    assert raw[256:288] == b"a" * 31 + b"\0"


# -- one output line ----------------------------------------------------------------------------

def test_open_requests_the_line_as_an_output_starting_off():
    kernel = FakeKernel()
    kernel.expect = request_image(17)
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    info = out.open()
    assert info == {"path": "/dev/gpiochip0", "name": "gpiochip0", "label": "pinctrl-bcm2711",
                    "lines": 58, "line": 17, "line_name": "GPIO17", "consumer": "bear_ptp_led",
                    "active_low": False}
    assert kernel.log == [CHIPINFO, LINEINFO, GET_LINE]
    assert len(kernel.requests) == 1
    # The chip fd is closed; only the line fd (the kernel's answer) is held.
    assert list(kernel.fds) == [out.fileno()] and line_fds(kernel) == [out.fileno()]
    assert out.opened and out.level is False
    assert kernel.levels[("/dev/gpiochip0", 17)] == 0
    assert kernel.table["/dev/gpiochip0"]["used"] == {17: "bear_ptp_led"}
    out.close()


def test_set_writes_bit_0_through_preallocated_buffers_inside_the_clock_bracket():
    kernel = FakeKernel()
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel,
                     clock_ns=ListClock(kernel, [1_000_000_000 + 10 * k for k in range(10)]))
    out.open()
    fd = out.fileno()
    kernel.log.clear()
    assert out.set(True) == (1_000_000, 1_000_001)
    assert kernel.levels[("/dev/gpiochip0", 17)] == 1 and out.level is True
    out.set(False)
    out.set(True)
    out.set(False)
    assert kernel.writes == [(fd, 1, 1), (fd, 0, 1), (fd, 1, 1), (fd, 0, 1)]
    # The ioctl sits between the two clock reads, nothing else does.
    assert kernel.log == ["clock", SET_VALUES, "clock"] * 4
    # Two buffers, allocated at open() and reused for every write.
    assert len({id(b) for b in kernel.value_buffers}) == 2
    assert kernel.value_buffers[0] is kernel.value_buffers[2]


@pytest.mark.parametrize("before_ns,after_ns,bracket", [
    (1_000_000_500, 1_000_003_200, (1_000_000, 1_000_004)),   # rounded outwards
    (5_000_000_000, 5_000_002_000, (5_000_000, 5_000_002)),   # whole us stay put
    (7_000_000_999, 7_000_001_001, (7_000_000, 7_000_002)),
    (1_794_000_000_123_456_789, 1_794_000_000_123_461_001,
     (1_794_000_000_123_456, 1_794_000_000_123_462)),
])
def test_the_bracket_in_us_contains_the_bracket_in_ns(before_ns, after_ns, bracket):
    kernel = FakeKernel()
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel,
                     clock_ns=ListClock(kernel, [before_ns, after_ns, 0, 0]))
    out.open()
    before, after = out.set(True)
    assert (before, after) == bracket
    assert before * 1000 <= before_ns and after * 1000 >= after_ns
    assert after - before <= (after_ns - before_ns) // 1000 + 2
    # The edge's stamp (the midpoint) lies inside it.
    assert before <= (before + after) // 2 <= after


def test_active_low_is_inverted_by_the_kernel_not_by_set():
    kernel = FakeKernel()
    kernel.expect = request_image(17, active_low=True)
    out = GpioOutput("/dev/gpiochip0", 17, active_low=True, syscalls=kernel)
    assert out.open()["active_low"] is True
    assert kernel.levels[("/dev/gpiochip0", 17)] == 1        # LED to 3.3 V: off = pin high
    out.set(True)
    assert kernel.writes[-1][1:] == (1, 1)                   # logical on
    assert kernel.levels[("/dev/gpiochip0", 17)] == 0        # pin low: LED on
    out.close()
    assert kernel.writes[-1][1:] == (0, 1)
    assert kernel.levels[("/dev/gpiochip0", 17)] == 1        # left off after release


def test_open_with_the_line_initially_on():
    kernel = FakeKernel()
    kernel.expect = request_image(17, initial=True)
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    out.open(initial=True)
    assert out.level is True and kernel.levels[("/dev/gpiochip0", 17)] == 1
    out.close()
    assert kernel.writes[-1][1:] == (0, 1) and kernel.levels[("/dev/gpiochip0", 17)] == 0


def test_close_drives_off_then_releases_and_is_safe_twice():
    kernel = FakeKernel()
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    out.open()
    out.set(True)
    fd = out.fileno()
    kernel.log.clear()
    out.close()
    assert kernel.log == [SET_VALUES]                     # the off write, then close()
    assert kernel.writes[-1] == (fd, 0, 1) and kernel.closed[-1] == fd
    assert kernel.fds == {} and kernel.table["/dev/gpiochip0"]["used"] == {}
    assert kernel.levels[("/dev/gpiochip0", 17)] == 0
    assert not out.opened and out.level is None and out.fileno() is None
    writes = len(kernel.writes)
    out.close()                                           # nothing left to do
    assert len(kernel.writes) == writes
    with pytest.raises(GpioError) as raised:
        out.set(True)
    assert raised.value.errno == errno.EBADF


def test_close_always_writes_off_even_when_never_turned_on():
    # The level after a failed write is unknown, so close() never trusts it.
    kernel = FakeKernel()
    with GpioOutput("/dev/gpiochip0", 17, syscalls=kernel) as out:
        out.open()
    assert [w[1:] for w in kernel.writes] == [(0, 1)] and kernel.fds == {}


def test_close_releases_the_line_even_when_the_off_write_fails():
    kernel = FakeKernel()
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    out.open()
    out.set(True)
    kernel.fail[SET_VALUES] = OSError(errno.EIO, "Input/output error")
    with pytest.raises(GpioError) as raised:
        out.close()
    assert raised.value.errno == errno.EIO
    assert kernel.fds == {} and not out.opened
    out.close()   # still safe


def test_a_failed_write_is_a_gpio_error_and_leaves_the_level_unknown():
    kernel = FakeKernel()
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    out.open()
    kernel.fail[SET_VALUES] = OSError(errno.EPERM, "Operation not permitted")
    with pytest.raises(GpioError) as raised:
        out.set(True)
    assert raised.value.errno == errno.EPERM and "line 17" in str(raised.value)
    assert out.level is None
    del kernel.fail[SET_VALUES]
    out.close()
    assert kernel.writes[-1][1:] == (0, 1)


def test_open_twice_is_refused():
    kernel = FakeKernel()
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    out.open()
    with pytest.raises(GpioError) as raised:
        out.open()
    assert raised.value.errno == errno.EBUSY and len(kernel.requests) == 1
    out.close()


def test_a_line_beyond_the_chip_is_refused_without_a_request():
    kernel = FakeKernel()
    with pytest.raises(GpioError) as raised:
        GpioOutput("/dev/gpiochip0", 58, syscalls=kernel).open()
    assert raised.value.errno == errno.EINVAL and "0..57" in str(raised.value)
    assert kernel.requests == [] and kernel.fds == {}


def test_a_busy_line_names_who_holds_it():
    chips = {"/dev/gpiochip0": chip("pinctrl-bcm2711", 58, "gpiochip0", {17: "GPIO17"},
                                    used={17: "gpiozero"})}
    kernel = FakeKernel(chips)
    with pytest.raises(GpioError) as raised:
        GpioOutput("/dev/gpiochip0", 17, syscalls=kernel).open()
    assert raised.value.errno == errno.EBUSY
    assert "gpiozero" in str(raised.value) and "GPIO17" in str(raised.value)
    assert kernel.fds == {}


def test_permission_denied_on_the_chip_is_a_permission_error():
    chips = {"/dev/gpiochip0": chip("pinctrl-bcm2711", 58, open_error=PermissionError(
        errno.EPERM, "Operation not permitted", "/dev/gpiochip0"))}
    with pytest.raises(PermissionError) as raised:
        GpioOutput("/dev/gpiochip0", 17, syscalls=FakeKernel(chips)).open()
    assert not isinstance(raised.value, GpioError)
    assert raised.value.errno == errno.EPERM
    assert "device_cgroup_rules" in str(raised.value) and "/dev/gpiochip0" in str(raised.value)


def test_permission_denied_on_the_request_is_a_permission_error():
    kernel = FakeKernel()
    kernel.fail[GET_LINE] = PermissionError(errno.EACCES, "Permission denied")
    with pytest.raises(PermissionError) as raised:
        GpioOutput("/dev/gpiochip0", 17, syscalls=kernel).open()
    assert raised.value.errno == errno.EACCES and kernel.fds == {}


def test_a_refused_request_is_a_gpio_error_and_closes_the_chip():
    kernel = FakeKernel()
    kernel.fail[GET_LINE] = OSError(errno.EINVAL, "Invalid argument")
    with pytest.raises(GpioError) as raised:
        GpioOutput("/dev/gpiochip0", 17, syscalls=kernel).open()
    assert raised.value.errno == errno.EINVAL and kernel.fds == {}


def test_a_missing_chip_is_not_found():
    with pytest.raises(GpioError) as raised:
        GpioOutput("/dev/gpiochip7", 17, syscalls=FakeKernel()).open()
    assert raised.value.errno == errno.ENOENT and "/dev/gpiochip7" in str(raised.value)


def test_a_path_that_is_not_a_gpio_chip():
    kernel = FakeKernel()
    kernel.fail[CHIPINFO] = OSError(errno.ENOTTY, "Inappropriate ioctl for device")
    with pytest.raises(GpioError) as raised:
        GpioOutput("/dev/gpiochip0", 17, syscalls=kernel).open()
    assert raised.value.errno == errno.ENOTTY and "not a GPIO chip" in str(raised.value)
    assert kernel.fds == {}


@pytest.mark.parametrize("bad_fd", [0, -1])
def test_no_line_fd_from_the_kernel_is_an_error(bad_fd):
    kernel = FakeKernel()
    kernel.line_fd = bad_fd
    out = GpioOutput("/dev/gpiochip0", 17, syscalls=kernel)
    with pytest.raises(GpioError):
        out.open()
    assert not out.opened and all(kind[0] != "chip" for kind in kernel.fds.values())


@pytest.mark.parametrize("line", [-1, "17", True, 1.0, None])
def test_bad_line_numbers_are_a_value_error(line):
    with pytest.raises(ValueError):
        GpioOutput("/dev/gpiochip0", line, syscalls=FakeKernel())
    with pytest.raises(ValueError):
        FakeGpioOutput("fake", line)


# -- finding the header chip -----------------------------------------------------------------

def test_find_header_chip_on_a_pi_4():
    assert find_header_chip(syscalls=FakeKernel(PI4)) == "/dev/gpiochip0"


def test_find_header_chip_on_a_pi_5_before_and_after_the_2024_renumbering():
    brcm = {"/dev/gpiochip%d" % n: chip("gpio-brcmstb@107d508500", 32) for n in range(4)}
    old = dict(brcm, **{"/dev/gpiochip4": chip("pinctrl-rp1", 54)})
    assert find_header_chip(syscalls=FakeKernel(old)) == "/dev/gpiochip4"
    new = {"/dev/gpiochip%d" % n: chip("gpio-brcmstb@107d508500", 32) for n in range(10, 14)}
    new["/dev/gpiochip0"] = chip("pinctrl-rp1", 54)
    assert find_header_chip(syscalls=FakeKernel(new)) == "/dev/gpiochip0"


def test_find_header_chip_orders_chips_by_number_not_by_text():
    chips = {"/dev/gpiochip10": chip("pinctrl-rp1", 54), "/dev/gpiochip2": chip("pinctrl-rp1", 54),
             "/dev/gpiochip1": chip("other", 8)}
    assert find_header_chip(syscalls=FakeKernel(chips)) == "/dev/gpiochip2"


def test_find_header_chip_takes_any_of_the_labels_given():
    assert find_header_chip(labels=("raspberrypi-exp-gpio",),
                            syscalls=FakeKernel(PI4)) == "/dev/gpiochip1"


def test_no_gpio_chips_at_all():
    with pytest.raises(GpioError) as raised:
        find_header_chip(syscalls=FakeKernel({}))
    assert raised.value.errno == errno.ENOENT and "no GPIO character devices" in str(raised.value)


def test_no_chip_with_a_header_label_lists_what_was_found():
    chips = {"/dev/gpiochip0": chip("gpio-mockup-A", 8),
             "/dev/gpiochip1": chip("broken", 8, open_error=OSError(errno.EIO, "I/O error"))}
    with pytest.raises(GpioError) as raised:
        find_header_chip(syscalls=FakeKernel(chips))
    text = str(raised.value)
    assert raised.value.errno == errno.ENOENT
    assert "gpio-mockup-A" in text and "/dev/gpiochip1" in text and "pinctrl-bcm2711" in text


def test_permission_denied_while_searching_is_not_reported_as_not_found():
    denied = PermissionError(errno.EPERM, "Operation not permitted", "/dev/gpiochip0")
    chips = {"/dev/gpiochip0": chip("pinctrl-bcm2711", 58, open_error=denied),
             "/dev/gpiochip1": chip("raspberrypi-exp-gpio", 8)}
    with pytest.raises(PermissionError) as raised:
        find_header_chip(syscalls=FakeKernel(chips))
    assert not isinstance(raised.value, GpioError)
    assert "device_cgroup_rules" in str(raised.value)
    # A readable chip with the right label still wins over an unreadable one.
    chips["/dev/gpiochip1"] = chip("pinctrl-bcm2711", 58)
    assert find_header_chip(syscalls=FakeKernel(chips)) == "/dev/gpiochip1"


def test_an_empty_chip_path_finds_the_header_chip_by_label():
    brcm = {"/dev/gpiochip%d" % n: chip("gpio-brcmstb@107d508500", 32) for n in range(4)}
    kernel = FakeKernel(dict(brcm, **{"/dev/gpiochip4": chip("pinctrl-rp1", 54, "gpiochip4")}))
    out = GpioOutput("", 17, syscalls=kernel)
    info = out.open()
    assert info["path"] == "/dev/gpiochip4" and info["label"] == "pinctrl-rp1"
    out.close()
    assert kernel.fds == {}


# -- the real Syscalls, as far as a machine without GPIO can go ------------------------------

def test_syscalls_lists_only_gpiochip_nodes(tmp_path):
    for name in ("gpiochip0", "gpiochip12", "gpiochipX", "gpiochip", "ttyACM0", "gpiochip3x"):
        (tmp_path / name).write_bytes(b"")
    found = sorted(os.path.basename(p) for p in Syscalls().chips(str(tmp_path)))
    assert found == ["gpiochip0", "gpiochip12"]
    assert Syscalls().chips(str(tmp_path / "missing")) == []


def test_real_ioctl_on_a_file_that_is_no_chip(tmp_path):
    # fcntl.ioctl takes the unsigned request numbers and the ctypes argument;
    # a regular file answers ENOTTY, which open() reports as no GPIO chip.
    path = tmp_path / "gpiochip0"
    path.write_bytes(b"")
    syscalls = Syscalls()
    fd = syscalls.open(str(path))
    try:
        with pytest.raises(OSError) as raised:
            syscalls.ioctl(fd, gpio.GPIO_GET_CHIPINFO_IOCTL, gpio.gpiochip_info())
        assert raised.value.errno == errno.ENOTTY
    finally:
        syscalls.close(fd)
    with pytest.raises(GpioError) as raised:
        GpioOutput(str(path), 17).open()
    assert "not a GPIO chip" in str(raised.value)
    with pytest.raises(GpioError) as raised:
        find_header_chip(dev_dir=str(tmp_path))
    assert "gpiochip0" in str(raised.value)
    with pytest.raises(GpioError):
        find_header_chip(dev_dir=str(tmp_path / "missing"))


def test_syscalls_ioctl_retries_eintr_and_asks_for_the_buffer_back(monkeypatch):
    calls = []

    class Fcntl:
        @staticmethod
        def ioctl(fd, request, arg, mutate):
            calls.append((fd, request, mutate))
            if len(calls) == 1:
                raise InterruptedError(errno.EINTR, "Interrupted system call")
            return 0

    monkeypatch.setattr(gpio, "fcntl", Fcntl)
    assert Syscalls().ioctl(5, SET_VALUES, bytearray(16)) == 0
    assert calls == [(5, SET_VALUES, True)] * 2


# -- the fake line ------------------------------------------------------------------------------

def test_fake_output_records_levels_and_brackets():
    times = iter(range(1_000_000_000, 1_000_100_000, 1500))
    fake = FakeGpioOutput("fake", 17, clock_ns=lambda: next(times))
    with pytest.raises(GpioError):
        fake.set(True)
    info = fake.open()
    assert info["path"] == "fake" and info["line"] == 17 and fake.level is False
    assert fake.set(True) == (1_000_000, 1_000_002)        # 1_000_000_000 .. 1_000_001_500 ns
    fake.set(False)
    assert [w[2] for w in fake.writes] == [True, False]
    assert all(b <= a for b, a, _ in fake.writes)
    with pytest.raises(GpioError):
        fake.open()
    fake.set(True)
    fake.close()
    assert fake.writes[-1][2] is False and fake.level is False and fake.closed
    count = len(fake.writes)
    fake.close()
    assert len(fake.writes) == count
    with pytest.raises(GpioError):
        fake.set(True)


def test_fake_output_set_hook_runs_inside_the_bracket():
    order = []

    def clock():
        order.append("clock")
        return 2_000_000_000 + 1000 * len(order)

    fake = FakeGpioOutput("fake", 3, clock_ns=clock, set_hook=lambda on: order.append(on))
    fake.open(initial=True)
    assert fake.level is True and fake.initial is True
    fake.set(False)
    assert order == ["clock", False, "clock"]


def test_fake_output_refuses_a_line_beyond_its_chip():
    with pytest.raises(GpioError):
        FakeGpioOutput("fake", 64).open()


def test_make_gpio_picks_the_fake_only_for_fake():
    assert isinstance(make_gpio("fake", 17), FakeGpioOutput)
    real = make_gpio("", 17, syscalls=FakeKernel())
    assert isinstance(real, GpioOutput) and not isinstance(real, FakeGpioOutput)
    assert make_gpio("/dev/gpiochip0", 5, True, "x").active_low is True

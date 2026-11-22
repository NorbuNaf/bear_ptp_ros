"""What the camera package's nodes share under ROS: parameters, QoS,
diagnostics and main().

These are small copies of bear_ptp_bridge.common's helpers rather than
imports of it: that module needs bear_ptp_host (the boards' serial
protocol), which a camera has nothing to do with, and the stitcher keeps its
own copies for the same reason.
"""

import signal

import rclpy
import rclpy.logging
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.exceptions import ParameterException
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from .timing import us_to_time_fields

OK = DiagnosticStatus.OK
WARN = DiagnosticStatus.WARN
ERROR = DiagnosticStatus.ERROR
DIAGNOSTICS_PERIOD_S = 1.0


class SimTimeRefused(RuntimeError):
    pass


def refuse_sim_time(node, what):
    """Every stamp these nodes publish is on the system realtime clock. Under
    use_sim_time the rest of the graph would read a bag's clock and every
    frame would look years off, so the node will not start."""
    if node.get_parameter("use_sim_time").value:
        raise SimTimeRefused(
            "use_sim_time is true: %s stamps on the system realtime clock "
            "and cannot run on simulated time" % what)


def coerce_number(name, value, kind):
    """A numeric parameter's value as `kind` (float or int).

    ROS types a parameter by how its value was written: `delay_us:=-8000` or
    `delay_us: -8000` in a yaml is an INTEGER, and Humble refuses an INTEGER
    for a parameter declared DOUBLE. The parameters are declared dynamically
    typed instead and converted here: an int is a fine float, an integral
    float (or numeric text) a fine int. Anything else raises ValueError naming
    the parameter, which run() turns into one clean error line."""
    if isinstance(value, bool) or value is None:
        raise ValueError("parameter %s: %r is not a number" % (name, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("parameter %s: %r is not a number" % (name, value)) from None
    if kind is float:
        return number
    if number != int(number):
        raise ValueError("parameter %s: %r is not a whole number" % (name, value))
    return int(number)


def descriptor(description=""):
    """How every parameter here is declared: dynamically typed (see
    coerce_number), and read-only. Each node reads its parameters once, at
    start, into attributes, threads and the camera's settings; a later
    `ros2 param set` would be accepted, stored and reported as set while
    the node went on with the old value (a calibration result such as
    camera_led_calib's delay_us invites exactly that). Read-only, the set
    is refused ("Trying to set a read-only parameter"), and
    camera_led_calib says where the value goes instead ("put delay_us: N in
    camera.yaml (uvc_camera) and restart it"). Launch arguments, a yaml and
    parameter_overrides still apply: they are given at declaration."""
    return ParameterDescriptor(dynamic_typing=True, read_only=True, description=description)


def declare_number(node, name, default, kind=float, description=""):
    """Declare a numeric parameter that accepts an integer or a float as
    written, and return its value as `kind` (see coerce_number)."""
    value = node.declare_parameter(name, default, descriptor(description)).value
    return coerce_number(name, value, kind)


def declare_bool(node, name, default, description=""):
    """A boolean parameter; "true"/"false" text (a launch argument) is accepted too."""
    value = node.declare_parameter(name, bool(default), descriptor(description)).value
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError("parameter %s: %r is not true or false" % (name, value))


def declare_string(node, name, default, description=""):
    value = node.declare_parameter(name, str(default), descriptor(description)).value
    return "" if value is None else str(value)


def string_list(node, name, default, description=""):
    """A list-of-strings parameter. Typed dynamically: an empty list default
    would otherwise be declared BYTE_ARRAY and a later string list from a
    launch file or the command line rejected as the wrong type. A single
    string is taken as a one-element list."""
    value = node.declare_parameter(name, list(default), descriptor(description)).value
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    return [str(v) for v in value if str(v)]


def qos(depth, reliable):
    """KEEP_LAST, VOLATILE, reliable or best effort. A reliable subscriber
    does not hear a best-effort publisher; a best-effort subscriber hears
    both."""
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=int(depth),
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE)


def system_clock():
    # The system clock explicitly, not the node's ROS clock: they agree
    # without sim time, and this one cannot be redirected.
    return Clock(clock_type=ClockType.SYSTEM_TIME)


def set_stamp(time_msg, us):
    """Write integer microseconds into a builtin_interfaces/Time, exactly."""
    time_msg.sec, time_msg.nanosec = us_to_time_fields(us)
    return time_msg


def text(value):
    """A diagnostic value as text; None -> '-', floats to 6 significant digits."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "%.6g" % value
    return str(value)


def status(name, level, message, hardware_id, values):
    """A DiagnosticStatus; `values` is a list of (key, value) pairs."""
    msg = DiagnosticStatus()
    msg.name = name
    msg.level = level
    msg.message = message
    msg.hardware_id = hardware_id or ""
    msg.values = [KeyValue(key=key, value=value if isinstance(value, str) else text(value))
                  for key, value in values]
    return msg


def worst(levels):
    """The most severe of some DiagnosticStatus levels (bytes in Humble)."""
    return max(levels, key=lambda level: level[0] if isinstance(level, bytes) else level,
               default=OK)


def ignore_further_interrupts():
    """Once shutting down, let it finish: Ctrl-C in a terminal signals the
    whole process group and `ros2 launch` forwards one more SIGINT, which
    would otherwise land in close() and die with a traceback instead of
    releasing the camera or the GPIO line."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except ValueError:  # not the main thread (tests)
        pass


def run(node_factory, name, args=None):
    """main() for every executable here: build the node, spin it until
    Ctrl-C or shutdown, then call its close() (if it has one) and tear down."""
    rclpy.init(args=args)
    try:
        node = node_factory()
    except (SimTimeRefused, ValueError, ParameterException) as error:
        rclpy.logging.get_logger(name).error(str(error))
        rclpy.try_shutdown()
        return 1
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ignore_further_interrupts()
        close = getattr(node, "close", None)
        if close is not None:
            close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0

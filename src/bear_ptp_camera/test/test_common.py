"""The parameter helpers every node in this package declares its parameters
with (common.py): values as written are taken at declaration, and a later
set is refused, because every node reads its parameters once, at start.
And the stream-id and clock helpers camera_led_calib and camera_tap_calib
share.

Needs the workspace sourced (rclpy importable); skipped otherwise, by a
mark rather than at import (the launch_testing pytest plugin imports every
test file in this directory). Each test runs a plain node on a private
context and its own domain, so nothing else on this machine sees it.
"""

import os
import random

import pytest

try:
    import rclpy
    from rcl_interfaces.srv import SetParameters
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    from bear_ptp_camera import common, tap_calib
    from bear_ptp_camera.common import (declare_bool, declare_number, declare_string,
                                        parse_stream_id, stream_id, string_list)
except ImportError as error:
    ROS_MISSING = "needs the workspace sourced: %s" % error
else:
    ROS_MISSING = ""

pytestmark = pytest.mark.skipif(bool(ROS_MISSING), reason=ROS_MISSING)


def domain_id():
    return random.Random(os.getpid() + 71).randint(1, 101)


@pytest.fixture
def context():
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain_id())
    yield ctx
    rclpy.try_shutdown(context=ctx)


@pytest.fixture
def node(context):
    # What a launch file or camera.yaml gives: an INTEGER for a float, text
    # for a bool, a single string for a list.
    made = rclpy.create_node("params_under_test", context=context, parameter_overrides=[
        Parameter("delay_us", value=-8000), Parameter("enabled", value="true"),
        Parameter("name", value="elp"), Parameter("controls", value=["gain=3"])])
    yield made
    made.destroy_node()


def declare_all(node):
    return (declare_number(node, "delay_us", 0.0, float, "us"),
            declare_bool(node, "enabled", False),
            declare_string(node, "name", ""),
            string_list(node, "controls", []))


def test_overrides_apply_at_declaration(node):
    assert declare_all(node) == (-8000.0, True, "elp", ["gain=3"])
    assert node.get_parameter("delay_us").value == -8000


@pytest.mark.parametrize("name, value", [("delay_us", -15800.0), ("delay_us", -15800),
                                         ("enabled", False), ("name", "other"),
                                         ("controls", ["gain=9"])])
def test_a_later_set_is_refused_not_ignored(node, name, value):
    # `ros2 param set` on a value the node read at start: it used to be
    # reported as set, and stored, while the node went on with the old one.
    declare_all(node)
    before = node.get_parameter(name).value
    result = node.set_parameters([Parameter(name, value=value)])[0]
    assert not result.successful
    assert "read-only" in result.reason
    assert node.get_parameter(name).value == before


def test_the_set_parameters_service_refuses_too(context, node):
    # The path `ros2 param set /node delay_us -15800` takes.
    declare_all(node)
    client_node = rclpy.create_node("param_cli", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    executor.add_node(client_node)
    try:
        client = client_node.create_client(SetParameters, "/params_under_test/set_parameters")
        assert client.wait_for_service(timeout_sec=5.0)
        request = SetParameters.Request()
        request.parameters = [Parameter("delay_us", value=-15800).to_parameter_msg()]
        future = client.call_async(request)
        executor.spin_until_future_complete(future, timeout_sec=5.0)
        result = future.result().results[0]
        assert not result.successful and "read-only" in result.reason
        assert node.get_parameter("delay_us").value == -8000
    finally:
        executor.shutdown()
        client_node.destroy_node()


def test_stream_ids():
    assert stream_id("bear_ptp", 2, 131) == "bear_ptp:2:131"
    assert parse_stream_id("p", "bear_ptp:2:131") == "bear_ptp:2:131"
    assert parse_stream_id("p", " direct_imu:00:131 ") == "direct_imu:0:131"
    for bad in ("", "bear_ptp", "bear_ptp:2", ":2:131", "bear_ptp:two:131",
                "bear_ptp:2:256", "bear_ptp:-1:131", "a:1:2:3"):
        with pytest.raises(ValueError, match="parameter p"):
            parse_stream_id("p", bad)


def test_clock_helpers_are_shared():
    # Moved here from tap_calib, which imports them back by name.
    for name in ("MESH_CLOCKS", "HOST_CLOCKS", "CLOCK_KIND_NAMES", "clock_kind",
                 "clocks_differ", "clocks_certainly_differ", "stream_id"):
        assert getattr(tap_calib, name) is getattr(common, name), name
    assert common.MESH_CLOCKS == (1, 2, 4) and common.HOST_CLOCKS == (3, 5)
    assert common.CLOCK_KIND_NAMES[common.clock_kind(2)] == "the mesh's"

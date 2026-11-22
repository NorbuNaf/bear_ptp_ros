"""camera_calibration yaml -> CameraInfo fields: the files camera_calibration
and camera_calibration_parsers (yaml-cpp) really write, the blank info of
an uncalibrated camera, and every way a file can be unusable."""

import textwrap

import pytest

from bear_ptp_camera.camera_info import (CameraInfoError, blank_camera_info, load_camera_info,
                                         parse_camera_info)

# What cameracalibrator saves as ost.yaml (Python formatting: "0." floats,
# matrices wrapped over several lines).
OST_YAML = textwrap.dedent("""\
    image_width: 1920
    image_height: 1080
    camera_name: elp_1080p
    camera_matrix:
      rows: 3
      cols: 3
      data: [1043.51923,    0.     ,  961.25417,
                0.     , 1044.75116,  539.50311,
                0.     ,    0.     ,    1.     ]
    distortion_model: plumb_bob
    distortion_coefficients:
      rows: 1
      cols: 5
      data: [-0.331207, 0.119848, -0.000318, 0.000527, 0.000000]
    rectification_matrix:
      rows: 3
      cols: 3
      data: [1., 0., 0.,
             0., 1., 0.,
             0., 0., 1.]
    projection_matrix:
      rows: 3
      cols: 4
      data: [ 800.53125,    0.     ,  960.12115,    0.     ,
                0.     ,  801.25488,  540.33521,    0.     ,
                0.     ,    0.     ,    1.     ,    0.     ]
    """)

# What camera_calibration_parsers (yaml-cpp) writes when a camera driver
# stores the calibration through set_camera_info: integers as integers, and
# exponents without a decimal point, which PyYAML reads as STRINGS.
YAML_CPP = textwrap.dedent("""\
    image_width: 640
    image_height: 480
    camera_name: elp_vga
    camera_matrix:
      rows: 3
      cols: 3
      data: [520, 0, 320.5, 0, 521, 240, 0, 0, 1]
    distortion_model: rational_polynomial
    distortion_coefficients:
      rows: 1
      cols: 8
      data: [-0.25, 0.07, 1e-05, -2e-05, 0, 0, 0, 0]
    rectification_matrix:
      rows: 3
      cols: 3
      data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
    projection_matrix:
      rows: 3
      cols: 4
      data: [430, 0, 321, 0, 0, 431, 241, 0, 0, 0, 1, 0]
    """)


def write(tmp_path, text, name="ost.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def all_floats(values):
    return all(type(v) is float for v in values)


# -- real files -----------------------------------------------------------------------------

def test_camera_calibration_ost_yaml(tmp_path):
    info = load_camera_info(write(tmp_path, OST_YAML))
    assert list(info) == ["width", "height", "camera_name", "distortion_model", "d", "k", "r", "p"]
    assert (info["width"], info["height"]) == (1920, 1080)
    assert type(info["width"]) is int and type(info["height"]) is int
    assert info["camera_name"] == "elp_1080p"
    assert info["distortion_model"] == "plumb_bob"
    assert info["k"] == [1043.51923, 0.0, 961.25417, 0.0, 1044.75116, 539.50311, 0.0, 0.0, 1.0]
    assert info["d"] == [-0.331207, 0.119848, -0.000318, 0.000527, 0.0]
    assert info["r"] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert info["p"][:3] == [800.53125, 0.0, 960.12115] and len(info["p"]) == 12
    for key in "dkrp":
        assert all_floats(info[key]), key


def test_yaml_cpp_integers_and_bare_exponents_become_floats(tmp_path):
    info = load_camera_info(write(tmp_path, YAML_CPP))
    assert (info["width"], info["height"]) == (640, 480)
    assert info["distortion_model"] == "rational_polynomial"
    assert info["k"] == [520.0, 0.0, 320.5, 0.0, 521.0, 240.0, 0.0, 0.0, 1.0]
    assert info["d"] == [-0.25, 0.07, 1e-05, -2e-05, 0.0, 0.0, 0.0, 0.0]
    assert info["r"] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert info["p"] == [430.0, 0.0, 321.0, 0.0, 0.0, 431.0, 241.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    for key in "dkrp":
        assert all_floats(info[key]), key


def test_the_fields_go_straight_into_a_camera_info_message(tmp_path):
    msg_module = pytest.importorskip("sensor_msgs.msg")
    import yaml
    info = load_camera_info(write(tmp_path, YAML_CPP))
    msg = msg_module.CameraInfo()
    msg.width, msg.height = info["width"], info["height"]
    msg.distortion_model = info["distortion_model"]
    msg.d, msg.k, msg.r, msg.p = info["d"], info["k"], info["r"], info["p"]
    assert list(msg.k) == info["k"] and list(msg.d) == info["d"]
    # ...which the yaml's own lists would not: the reason this module exists.
    with pytest.raises(AssertionError):
        msg.k = yaml.safe_load(YAML_CPP)["camera_matrix"]["data"]


def test_optional_keys_take_camera_calibration_parsers_defaults(tmp_path):
    text = "\n".join(line for line in YAML_CPP.splitlines()
                     if not line.startswith(("camera_name", "distortion_model")))
    info = load_camera_info(write(tmp_path, text))
    assert info["camera_name"] == ""
    assert info["distortion_model"] == "plumb_bob"


def test_distortion_may_be_empty_or_a_column(tmp_path):
    empty = YAML_CPP.replace("rows: 1\n  cols: 8\n  data: [-0.25, 0.07, 1e-05, -2e-05, 0, 0, 0, 0]",
                             "rows: 1\n  cols: 0\n  data: []")
    assert empty != YAML_CPP
    assert load_camera_info(write(tmp_path, empty, "empty.yaml"))["d"] == []
    column = YAML_CPP.replace("rows: 1\n  cols: 8", "rows: 8\n  cols: 1")
    assert load_camera_info(write(tmp_path, column, "column.yaml"))["d"][2] == 1e-05


def test_bare_lists_and_text_numbers_are_accepted():
    doc = {
        "image_width": "1280", "image_height": 720.0,
        "camera_matrix": [900, 0, 640, 0, 900, 360, 0, 0, 1],
        "distortion_coefficients": {"rows": "1", "cols": "5", "data": ["0.1", 0, 0, 0, 0]},
        "rectification_matrix": {"rows": 3, "cols": 3, "data": [1, 0, 0, 0, 1, 0, 0, 0, 1]},
        "projection_matrix": {"rows": 3, "cols": 4, "data": [900, 0, 640, 0, 0, 900, 360, 0,
                                                            0, 0, 1, 0]},
    }
    info = parse_camera_info(doc)
    assert (info["width"], info["height"]) == (1280, 720)
    assert info["d"] == [0.1, 0.0, 0.0, 0.0, 0.0]
    assert all_floats(info["k"])


# -- blank ----------------------------------------------------------------------------------

def test_blank_camera_info():
    info = blank_camera_info(1920, 1080)
    assert info == {"width": 1920, "height": 1080, "camera_name": "", "distortion_model": "plumb_bob",
                    "d": [], "k": [0.0] * 9, "r": [0.0] * 9, "p": [0.0] * 12}
    for key in "krp":
        assert all_floats(info[key])
    # Every call gets its own lists.
    info["k"][0] = 1.0
    assert blank_camera_info(1920, 1080)["k"][0] == 0.0


@pytest.mark.parametrize("width, height", [(0, 480), (640, -1), (640.5, 480), ("wide", 480)])
def test_blank_camera_info_rejects_bad_sizes(width, height):
    with pytest.raises(CameraInfoError):
        blank_camera_info(width, height)


# -- unusable files -------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["image_width", "image_height", "camera_matrix",
                                 "distortion_coefficients", "rectification_matrix",
                                 "projection_matrix"])
def test_missing_key(tmp_path, key):
    lines = YAML_CPP.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(key + ":"))
    end = start + 1
    while end < len(lines) and lines[end].startswith("  "):
        end += 1
    path = write(tmp_path, "\n".join(lines[:start] + lines[end:]))
    with pytest.raises(CameraInfoError, match="missing %s" % key) as raised:
        load_camera_info(path)
    assert str(path) in str(raised.value)


@pytest.mark.parametrize("old, new, message", [
    ("data: [520, 0, 320.5, 0, 521, 240, 0, 0, 1]", "data: [520, 0, 320.5, 0, 521, 240, 0, 0]",
     "camera_matrix is 3x3 but holds 8 values"),
    ("rows: 3\n  cols: 4\n  data: [430, 0, 321, 0, 0, 431, 241, 0, 0, 0, 1, 0]",
     "rows: 4\n  cols: 3\n  data: [430, 0, 321, 0, 0, 431, 241, 0, 0, 0, 1, 0]",
     "projection_matrix must be 3x4"),
    ("rows: 3\n  cols: 4\n  data: [430, 0, 321, 0, 0, 431, 241, 0, 0, 0, 1, 0]",
     "rows: 3\n  cols: 3\n  data: [430, 0, 321, 0, 0, 431, 241, 0, 0]",
     "projection_matrix must be 3x4"),
    ("rows: 1\n  cols: 8", "rows: 2\n  cols: 4", "distortion_coefficients must be one row or one column"),
    ("rows: 1\n  cols: 8", "rows: 1\n  cols: 7", "distortion_coefficients is 1x7 but holds 8 values"),
    ("data: [1, 0, 0, 0, 1, 0, 0, 0, 1]", "data: [1, 0, 0, 0, one, 0, 0, 0, 1]",
     r"rectification_matrix\[4\] is 'one', not a number"),
    ("data: [1, 0, 0, 0, 1, 0, 0, 0, 1]", "data: [1, 0, 0, 0, .nan, 0, 0, 0, 1]",
     r"rectification_matrix\[4\] is nan"),
    ("data: [1, 0, 0, 0, 1, 0, 0, 0, 1]", "data: [1, 0, 0, 0, true, 0, 0, 0, 1]",
     r"rectification_matrix\[4\] is True, not a number"),
    ("data: [1, 0, 0, 0, 1, 0, 0, 0, 1]", "data: 1", "rectification_matrix data is not a list"),
    ("rows: 3\n  cols: 3\n  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]", "rows: 3\n  cols: 3",
     "rectification_matrix has no data"),
    ("rows: 3\n  cols: 3\n  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]",
     "rows: three\n  cols: 3\n  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]",
     "rectification_matrix has rows 'three'"),
    ("image_width: 640", "image_width: 0", "image_width must be a positive whole number"),
    ("image_height: 480", "image_height: 479.5", "image_height must be a positive whole number"),
    ("camera_name: elp_vga", "camera_name: [a, b]", "camera_name must be text"),
])
def test_unusable_values(tmp_path, old, new, message):
    assert old in YAML_CPP
    path = write(tmp_path, YAML_CPP.replace(old, new, 1))
    with pytest.raises(CameraInfoError, match=message):
        load_camera_info(path)


@pytest.mark.parametrize("text, message", [
    ("", "expected a mapping"),
    ("- 1\n- 2\n", "expected a mapping"),
    ("image_width: [1, 2\n", "not valid yaml"),
])
def test_not_a_calibration_file(tmp_path, text, message):
    with pytest.raises(CameraInfoError, match=message):
        load_camera_info(write(tmp_path, text))


def test_errors_are_value_errors_and_missing_files_are_os_errors(tmp_path):
    assert issubclass(CameraInfoError, ValueError)
    with pytest.raises(FileNotFoundError):
        load_camera_info(tmp_path / "nope.yaml")

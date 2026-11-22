"""camera_calibration yaml files -> the fields of a sensor_msgs/CameraInfo.

ROS's camera_calibration (cameracalibrator, "Commit" or the ost.yaml in its
tarball) and camera_calibration_parsers write the intrinsics as

    image_width: 1920
    image_height: 1080
    camera_name: elp
    camera_matrix: {rows: 3, cols: 3, data: [fx, 0, cx, 0, fy, cy, 0, 0, 1]}
    distortion_model: plumb_bob
    distortion_coefficients: {rows: 1, cols: 5, data: [k1, k2, t1, t2, k3]}
    rectification_matrix: {rows: 3, cols: 3, data: [...]}
    projection_matrix: {rows: 3, cols: 4, data: [...]}

The file is parsed here with PyYAML and every number converted with float().
camera_info_manager_py would do this, but it is not in RoboStack (the PC's
pixi environment), and its loader hands the yaml lists straight to
CameraInfo.k/d/r/p, whose setters refuse ints -- and yaml-cpp writes 0 and 1
as plain "0" and "1". PyYAML also reads an exponent without a decimal point
("1e-05") as a string, which float() takes as well.

The result is a plain dict, so this module needs no ROS:

    width, height      int, the calibrated image size
    camera_name        str ("" when the file has none)
    distortion_model   str ("plumb_bob" when the file has none, as
                       camera_calibration_parsers assumes)
    d                  list of float (any length, possibly empty)
    k, r, p            lists of 9, 9 and 12 floats, row-major

Intrinsics hold for one resolution (and, on the ELP, one sensor mode: 720p
is a centre crop, VGA a subsampled one), so the node compares width and
height with what the camera delivers.
"""

import math

# The matrices a calibration file must hold: key -> (rows, cols, CameraInfo field).
MATRICES = (
    ("camera_matrix", 3, 3, "k"),
    ("rectification_matrix", 3, 3, "r"),
    ("projection_matrix", 3, 4, "p"),
)
DISTORTION = "distortion_coefficients"
DEFAULT_DISTORTION_MODEL = "plumb_bob"


class CameraInfoError(ValueError):
    """A calibration file that cannot be used, with the file and key named."""


def blank_camera_info(width, height):
    """CameraInfo fields of an uncalibrated camera: the image size, every
    matrix zero (sensor_msgs/CameraInfo: K = 0 means "not calibrated"), no
    distortion coefficients."""
    return {
        "width": _size(width, "width"),
        "height": _size(height, "height"),
        "camera_name": "",
        "distortion_model": DEFAULT_DISTORTION_MODEL,
        "d": [],
        "k": [0.0] * 9,
        "r": [0.0] * 9,
        "p": [0.0] * 12,
    }


def load_camera_info(path):
    """Read a camera_calibration yaml file; see the module docstring for
    the dict it returns. Raises OSError when the file cannot be read and
    CameraInfoError (a ValueError) when its content is not a calibration:
    not yaml, a key missing, a matrix of the wrong size, a value that is not
    a finite number."""
    import yaml   # here, so the rest of the package runs where PyYAML is missing

    with open(path, "r", encoding="utf-8") as stream:
        text = stream.read()
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise CameraInfoError("%s: not valid yaml: %s" % (path, exc)) from None
    return parse_camera_info(doc, source=str(path))


def parse_camera_info(doc, source="camera info"):
    """The same, from an already-parsed yaml document (a dict)."""
    if not isinstance(doc, dict):
        raise CameraInfoError("%s: expected a mapping of calibration keys, got %s" % (
            source, type(doc).__name__))
    for key in ("image_width", "image_height"):
        if key not in doc:
            raise CameraInfoError("%s: missing %s" % (source, key))
    info = {
        "width": _size(doc["image_width"], "image_width", source),
        "height": _size(doc["image_height"], "image_height", source),
        "camera_name": _text(doc.get("camera_name"), "camera_name", source, ""),
        "distortion_model": _text(doc.get("distortion_model"), "distortion_model", source,
                                  DEFAULT_DISTORTION_MODEL),
    }
    for key, rows, cols, field in MATRICES:
        info[field] = _matrix(doc, key, source, rows, cols)
    info["d"] = _matrix(doc, DISTORTION, source)
    # Field order as in CameraInfo, for readable logs.
    return {key: info[key] for key in ("width", "height", "camera_name", "distortion_model",
                                       "d", "k", "r", "p")}


def _matrix(doc, key, source, rows=None, cols=None):
    """A {rows, cols, data} entry as a flat list of floats. With rows/cols
    given the shape must be exactly that; without (the distortion
    coefficients) one row or one column of any length. A bare list is
    taken as the data."""
    if key not in doc:
        raise CameraInfoError("%s: missing %s" % (source, key))
    node = doc[key]
    if isinstance(node, dict):
        if "data" not in node:
            raise CameraInfoError("%s: %s has no data" % (source, key))
        data = node["data"]
        shape = (node.get("rows"), node.get("cols"))
    else:
        data, shape = node, (None, None)
    if data is None:
        data = []
    if not isinstance(data, (list, tuple)):
        raise CameraInfoError("%s: %s data is not a list" % (source, key))
    values = [_number(v, "%s[%d]" % (key, i), source) for i, v in enumerate(data)]

    if shape != (None, None):
        try:
            declared = (int(shape[0]), int(shape[1]))
        except (TypeError, ValueError):
            raise CameraInfoError("%s: %s has rows %r, cols %r" % (
                source, key, shape[0], shape[1])) from None
        if declared[0] * declared[1] != len(values):
            raise CameraInfoError("%s: %s is %dx%d but holds %d values" % (
                source, key, declared[0], declared[1], len(values)))
    else:
        declared = None
    if rows is not None:
        if len(values) != rows * cols or (declared is not None and declared != (rows, cols)):
            raise CameraInfoError("%s: %s must be %dx%d (%d values), not %s" % (
                source, key, rows, cols, rows * cols,
                "%dx%d" % declared if declared else "%d values" % len(values)))
    elif declared is not None and 1 not in declared and values:
        raise CameraInfoError("%s: %s must be one row or one column, not %dx%d" % (
            source, key, declared[0], declared[1]))
    return values


def _number(value, what, source):
    if isinstance(value, bool):
        raise CameraInfoError("%s: %s is %r, not a number" % (source, what, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise CameraInfoError("%s: %s is %r, not a number" % (source, what, value)) from None
    if not math.isfinite(number):
        raise CameraInfoError("%s: %s is %r" % (source, what, value))
    return number


def _size(value, what, source="camera info"):
    number = _number(value, what, source)
    if number != int(number) or number < 1:
        raise CameraInfoError("%s: %s must be a positive whole number, not %r" % (
            source, what, value))
    return int(number)


def _text(value, what, source, default):
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        raise CameraInfoError("%s: %s must be text, not %r" % (source, what, value))
    return str(value)

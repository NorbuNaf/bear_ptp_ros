#!/usr/bin/env python3
"""Export a recorded bag's camera frames as JPEG files, to look at after a test.

    python scripts/bag_to_jpeg.py <bag dir> [out dir] [--topic T] [--every N] [--start S] [--end S]

The camera's frames are MJPEG as the camera sent them, so each one is
written out byte for byte (no re-encoding): <out>/<index>_<stamp>.jpg,
<stamp> the frame's header stamp (s.us on the host's clock, the clock the
IMU samples share). frames.csv next to them lists every exported frame with
its stamp, and, when the bag has /camera/frame_timing, the driver sequence,
fit_settled, provisional and skipped, matched by stamp. Open the folder in
any image viewer (eog <out>, arrow keys step a frame).

--every N keeps every Nth frame; --start/--end (seconds from the first
frame) cut a window. Needs rosbag2_py and rclpy, and the workspace sourced
for FrameTiming (without it the frames are still exported): on the PC,

    pixi run bash -c 'source install/setup.bash && python scripts/bag_to_jpeg.py <bag>'

or in the Pi's container (entrypoint.sh sources it).

Record on the Pi, inside the camera's container, into the checkout so the
bag outlives the container:

    docker compose -p bear_ptp_nrf exec camera /opt/bear_ptp/entrypoint.sh \
        ros2 bag record -o /ws/bear_ptp_ros/bags/<name> \
        /camera/image_raw/compressed /camera/frame_timing /camera/camera_info
"""

import argparse
import csv
import os
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def stamp_us(stamp):
    return stamp.sec * 1_000_000 + stamp.nanosec // 1000


def open_reader(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=""),
                rosbag2_py.ConverterOptions("", ""))
    return reader


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bag", help="bag directory (ros2 bag record -o ...)")
    parser.add_argument("out", nargs="?", help="output directory (default: <bag>_jpg)")
    parser.add_argument("--topic", default="/camera/image_raw/compressed")
    parser.add_argument("--timing-topic", default="/camera/frame_timing")
    parser.add_argument("--every", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--start", type=float, default=None, help="s after the first frame")
    parser.add_argument("--end", type=float, default=None, help="s after the first frame")
    args = parser.parse_args(argv)
    bag = args.bag.rstrip("/")
    out = args.out or bag + "_jpg"

    reader = open_reader(bag)
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if args.topic not in types:
        sys.exit("%s: no topic %s (has: %s)" % (bag, args.topic, ", ".join(sorted(types))))
    image_type = get_message(types[args.topic])
    timing_type = None
    if args.timing_topic in types:
        try:
            timing_type = get_message(types[args.timing_topic])
        except (ModuleNotFoundError, AttributeError, ValueError):
            print("note: %s not importable (source install/setup.bash); exporting the frames "
                  "without it" % types[args.timing_topic], file=sys.stderr)
    reader.set_filter(rosbag2_py.StorageFilter(
        topics=[args.topic] + ([args.timing_topic] if timing_type else [])))

    os.makedirs(out, exist_ok=True)
    timing = {}                  # stamp_us -> FrameTiming
    frames = []                  # (stamp_us, data, format)
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == args.topic:
            msg = deserialize_message(data, image_type)
            frames.append((stamp_us(msg.header.stamp), bytes(msg.data), msg.format))
        else:
            msg = deserialize_message(data, timing_type)
            timing[stamp_us(msg.header.stamp)] = msg
    if not frames:
        sys.exit("%s: no frames on %s" % (bag, args.topic))

    frames.sort(key=lambda f: f[0])
    first = frames[0][0]
    written = 0
    with open(os.path.join(out, "frames.csv"), "w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["file", "stamp_s", "t_from_first_s", "sequence", "fit_settled",
                       "provisional", "skipped"])
        for i, (stamp, data, fmt) in enumerate(frames):
            t = (stamp - first) / 1e6
            if args.start is not None and t < args.start:
                continue
            if args.end is not None and t > args.end:
                break
            if i % args.every:
                continue
            ext = "png" if "png" in fmt.lower() else "jpg"
            name = "%06d_%d.%06d.%s" % (i, stamp // 1_000_000, stamp % 1_000_000, ext)
            with open(os.path.join(out, name), "wb") as image:
                image.write(data)
            ft = timing.get(stamp)
            rows.writerow([name, "%d.%06d" % (stamp // 1_000_000, stamp % 1_000_000),
                           "%.6f" % t,
                           ft.sequence if ft else "", int(ft.fit_settled) if ft else "",
                           int(ft.provisional) if ft else "", ft.skipped if ft else ""])
            written += 1
    span = (frames[-1][0] - first) / 1e6
    print("%s: %d frames over %.1f s (%.2f fps); wrote %d to %s (index: frames.csv)"
          % (bag, len(frames), span, (len(frames) - 1) / span if span else 0.0, written, out))


if __name__ == "__main__":
    main()

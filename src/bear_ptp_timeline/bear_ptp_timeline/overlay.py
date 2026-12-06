"""Every accelerometer in a stitcher CSV on one time axis.

Offline companion to the stitcher: reads the CSV it writes (csv_path) and
draws |a| of each m/s^2 stream against its acquisition stamp, so the same
shake seen by a mesh child and a directly attached IMU can be compared by
eye. |a| rather than the axes, because it does not depend on how each board
is mounted. Every sample is marked, so once zoomed in (toolbar) the
cadences of the sensors and the offset of an event between them can be read
directly.

--align runs the stitcher's own estimate (bear_ptp_timeline.alignment)
over the plotted span for each stream against --reference and prints the
lags; --shift also redraws each valid stream moved back by its lag, to show
what the alignment would look like with that offset taken out.

Edge streams in the CSV (Bear_PTP's touch input, report 0x83, v0 the
level after the edge; camera_led_sync's led_sync:0:0) are drawn as
vertical lines at each edge's stamp, solid where the line went on and
dashed where it went off; --no-edges leaves them out.

    ros2 run bear_ptp_timeline overlay timeline.csv
    ros2 run bear_ptp_timeline overlay timeline.csv --start 12 --duration 0.5 --align --save knock.png
"""

import argparse
import math
import sys

from .alignment import estimate_lag
from .csvlog import is_edge_stream, read_rows, utc_text

ACCEL_UNIT = "m/s^2"
# Fixed categorical order, assigned to streams in sorted order so a stream
# keeps its colour between runs of the same recording.
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
# Edge streams' markers: dark neutrals and a purple, apart from COLORS.
EDGE_COLORS = ("#3d3d3d", "#8a3ffc", "#8c6d1f")


def load_streams(path, streams=None):
    """stream id -> (stamps_us, |a|) for every m/s^2 stream, sorted by stamp."""
    data = {}
    for row in read_rows(path):
        if row.get("unit") != ACCEL_UNIT or not row["values"]:
            continue
        stream = row.get("stream", "")
        if streams and stream not in streams:
            continue
        t, v = data.setdefault(stream, ([], []))
        t.append(row["stamp_unix_us"])
        v.append(math.sqrt(sum(x * x for x in row["values"][:3])))
    for stream, (t, v) in data.items():
        order = sorted(range(len(t)), key=t.__getitem__)
        data[stream] = ([t[i] for i in order], [v[i] for i in order])
    return data


def load_edges(path, streams=None):
    """edge stream id -> [(stamp_us, level 0/1), ...] sorted by stamp, for
    every edge stream (report 0x83, led_sync:0:0) in the CSV."""
    edges = {}
    for row in read_rows(path):
        stream = row.get("stream", "")
        if not row["values"] or not is_edge_stream(stream):
            continue
        if streams and stream not in streams:
            continue
        edges.setdefault(stream, []).append(
            (row["stamp_unix_us"], 1 if row["values"][0] > 0.5 else 0))
    return {stream: sorted(e) for stream, e in edges.items()}


def clip_edges(edges, start_us, stop_us):
    out = {}
    for stream, e in edges.items():
        keep = [p for p in e if start_us <= p[0] <= stop_us]
        if keep:
            out[stream] = keep
    return out


def clip(data, start_us, stop_us):
    out = {}
    for stream, (t, v) in data.items():
        keep = [i for i, s in enumerate(t) if start_us <= s <= stop_us]
        if keep:
            out[stream] = ([t[i] for i in keep], [v[i] for i in keep])
    return out


def alignments(data, reference, max_lag_us, grid_us):
    if reference not in data:
        return {}
    rt, rv = data[reference]
    return {stream: estimate_lag(rt, rv, t, v, max_lag_us, grid_us)
            for stream, (t, v) in data.items() if stream != reference}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", help="CSV written by the stitcher (csv_path)")
    parser.add_argument("--streams", default="",
                        help="comma-separated stream ids to draw (default: every m/s^2 stream)")
    parser.add_argument("--start", type=float, default=0.0,
                        help="seconds after the first stamp to start at (default 0)")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="seconds to draw (default: to the end)")
    parser.add_argument("--align", action="store_true",
                        help="estimate each stream's lag against --reference over the drawn span")
    parser.add_argument("--reference", default="direct_imu:0:1",
                        help="reference stream for --align (default direct_imu:0:1)")
    parser.add_argument("--max-lag-ms", type=float, default=50.0)
    parser.add_argument("--grid-us", type=int, default=500)
    parser.add_argument("--shift", action="store_true",
                        help="with --align, also draw each valid stream moved back by its lag")
    parser.add_argument("--no-edges", action="store_true",
                        help="leave out the edge streams' markers (touch input report 0x83, "
                             "led_sync:0:0)")
    parser.add_argument("--save", default="", help="write the figure to this file instead of showing it")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    wanted = [s for s in args.streams.split(",") if s]
    data = load_streams(args.csv, wanted)
    edges = {} if args.no_edges else load_edges(args.csv, wanted)
    if not data and not edges:
        print("no m/s^2 samples in %s" % args.csv, file=sys.stderr)
        return 1
    stamps = [t for t, _ in data.values()] + [[p[0] for p in e] for e in edges.values()]
    first = min(t[0] for t in stamps)
    start_us = first + int(args.start * 1e6)
    stop_us = start_us + int(args.duration * 1e6) if args.duration > 0 else max(
        t[-1] for t in stamps)
    data = clip(data, start_us, stop_us)
    edges = clip_edges(edges, start_us, stop_us)
    if not data and not edges:
        print("no samples between --start and --duration", file=sys.stderr)
        return 1

    lags = {}
    if args.align:
        lags = alignments(data, args.reference, args.max_lag_ms * 1000.0, args.grid_us)
        if not lags:
            print("--align: reference %s has no samples in the span" % args.reference,
                  file=sys.stderr)
        for stream, r in sorted(lags.items()):
            print("%s vs %s: lag %+.1f us corr %.3f (%d/%d samples)%s" % (
                stream, args.reference, r["lag_us"], r["correlation"], r["n_other"],
                r["n_ref"], "" if r["valid"] else " INVALID: " + r.get("reason", "")))

    import matplotlib
    if args.save:
        matplotlib.use("Agg")  # no display needed to write a file
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, stream in enumerate(sorted(data)):
        t, v = data[stream]
        color = COLORS[i % len(COLORS)]
        label = stream
        r = lags.get(stream)
        if r is not None:
            label += "  lag %+.0f us (r %.2f)%s" % (r["lag_us"], r["correlation"],
                                                   "" if r["valid"] else " invalid")
        x = [(s - start_us) / 1e6 for s in t]
        ax.plot(x, v, color=color, linewidth=1.5, marker="o", markersize=2.5, label=label)
        if args.shift and r is not None and r["valid"]:
            xs = [(s - r["lag_us"] - start_us) / 1e6 for s in t]
            ax.plot(xs, v, color=color, linewidth=1.0, linestyle="--", alpha=0.7,
                    label="%s moved %+.0f us" % (stream, -r["lag_us"]))
    for i, stream in enumerate(sorted(edges)):
        color = EDGE_COLORS[i % len(EDGE_COLORS)]
        for n, (stamp, level) in enumerate(edges[stream]):
            ax.axvline((stamp - start_us) / 1e6, color=color, linewidth=1.1,
                       linestyle="-" if level else "--",
                       label=("%s edges (solid: on, dashed: off)" % stream) if n == 0
                       else "_nolegend_")
    ax.set_xlabel("seconds after %s (acquisition stamp)" % utc_text(start_us))
    ax.set_ylabel("|a| (m/s²)")
    ax.grid(True, color="#d9d9d9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # Below the axis, so it never sits on top of the samples being compared.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False,
              fontsize="small")
    ax.set_title("Acceleration magnitude per stream, on the shared clock")
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print("wrote %s" % args.save)
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())

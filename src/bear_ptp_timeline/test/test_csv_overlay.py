"""The stitcher CSV round trip and the offline overlay, without ROS."""

import types

import numpy as np
import pytest

from bear_ptp_timeline import overlay
from bear_ptp_timeline.csvlog import (CSV_FIELDS, TimelineCsv, read_rows, time_to_us,
                                      us_to_time_fields, utc_text)

T0 = 1_790_000_000_123_456


def fake_sample(source, node, report, values, received_us=0, unit="m/s^2"):
    sec, nanosec = us_to_time_fields(received_us)
    return types.SimpleNamespace(
        source=source, node=node, report=report, label="test", unit=unit,
        values=list(values), received=types.SimpleNamespace(sec=sec, nanosec=nanosec))


def test_time_conversions_are_exact():
    sec, nanosec = us_to_time_fields(T0)
    assert (sec, nanosec) == (1_790_000_000, 123_456_000)
    assert time_to_us(types.SimpleNamespace(sec=sec, nanosec=nanosec + 999)) == T0
    assert utc_text(T0) == "2026-09-21T14:13:20.123456Z"


def test_csv_round_trip(tmp_path):
    path = tmp_path / "t.csv"
    log = TimelineCsv(str(path))
    log.write(T0, "bear_ptp:2:128", fake_sample("bear_ptp", 2, 128, [0.1, 0.2, 9.8],
                                                 received_us=T0 + 3_100))
    log.write(T0 + 5, "direct_imu:0:5", fake_sample("direct_imu", 0, 5, [1, 0, 0, 0, 7],
                                                     unit=""), late=True)
    log.close()
    header = path.read_text().splitlines()[0].split(",")
    assert tuple(header) == CSV_FIELDS
    rows = list(read_rows(str(path)))
    assert rows[0]["stamp_unix_us"] == T0 and rows[0]["latency_us"] == "3100"
    assert rows[0]["values"] == [0.1, 0.2, 9.8] and rows[0]["late"] is False
    # At most four words are written; no `received` means blank, not a number.
    assert rows[1]["values"] == [1.0, 0.0, 0.0, 0.0] and rows[1]["late"] is True
    assert rows[1]["received_unix_us"] == "" and rows[1]["latency_us"] == ""


def test_overlay_aligns_and_saves(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(3)
    path = tmp_path / "t.csv"

    def motion(t_us):
        t = (np.asarray(t_us) - T0) / 1e6
        return 9.81 + np.sin(2 * np.pi * 3.1 * t) + 0.7 * np.sin(2 * np.pi * 7.3 * t + 1.0) \
            + 0.4 * np.sin(2 * np.pi * 1.3 * t + 2.0)

    rows = []
    for stream, rate, lag in (("direct_imu:0:1", 127.0, 0), ("bear_ptp:2:128", 100.0, 2_000)):
        n = int(6 * rate)
        t = np.round(T0 + 1e6 / rate * (np.arange(n) + rng.uniform(-0.1, 0.1, n))).astype(np.int64)
        source, node, report = stream.split(":")
        for ti, ai in zip(t, motion(t)):
            rows.append((int(ti) + lag, stream,
                         fake_sample(source, int(node), int(report), [0.0, 0.0, float(ai)])))
    rows.sort(key=lambda r: r[0])
    log = TimelineCsv(str(path))
    for stamp, stream, s in rows:
        log.write(stamp, stream, s)
    log.close()

    out_png = tmp_path / "overlay.png"
    assert overlay.main([str(path), "--align", "--shift", "--save", str(out_png)]) == 0
    assert out_png.stat().st_size > 10_000
    printed = capsys.readouterr().out
    assert "bear_ptp:2:128 vs direct_imu:0:1" in printed
    lag = overlay.alignments(overlay.load_streams(str(path)), "direct_imu:0:1", 50_000, 500)
    assert abs(lag["bear_ptp:2:128"]["lag_us"] - 2_000) < 20


def test_overlay_marks_the_edge_streams(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    path = tmp_path / "t.csv"
    log = TimelineCsv(str(path))
    for i in range(600):
        stamp = T0 + 2_000 * i
        log.write(stamp, "bear_ptp:2:128", fake_sample("bear_ptp", 2, 128, [0.0, 0.0, 9.81]))
        if i in (100, 300):
            # The touch input's edge on the same node: [level, counter], no unit.
            level = 1.0 if i == 100 else 0.0
            log.write(stamp + 7, "bear_ptp:2:131",
                      fake_sample("bear_ptp", 2, 131, [level, i // 100], unit=""))
    log.write(T0 + 1_000_000, "led_sync:0:0", fake_sample("led_sync", 0, 0, [1.0], unit=""))
    log.close()
    edges = overlay.load_edges(str(path))
    assert edges == {"bear_ptp:2:131": [(T0 + 200_007, 1), (T0 + 600_007, 0)],
                     "led_sync:0:0": [(T0 + 1_000_000, 1)]}
    # Not accelerometers: left out of |a|.
    assert set(overlay.load_streams(str(path))) == {"bear_ptp:2:128"}
    assert overlay.clip_edges(edges, T0, T0 + 500_000) == {
        "bear_ptp:2:131": [(T0 + 200_007, 1)]}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    drawn = {}
    monkeypatch.setattr(plt.Figure, "savefig",
                        lambda fig, *a, **k: drawn.setdefault("fig", fig))
    assert overlay.main([str(path), "--save", str(tmp_path / "o.png")]) == 0
    ax = drawn["fig"].axes[0]
    vertical = [line for line in ax.get_lines() if len(set(line.get_xdata())) == 1]
    assert [line.get_xdata()[0] for line in vertical] == pytest.approx([0.200007, 0.600007, 1.0])
    assert [line.get_linestyle() for line in vertical] == ["-", "--", "-"]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "bear_ptp:2:131 edges (solid: on, dashed: off)" in labels
    plt.close(drawn["fig"])
    drawn.clear()
    assert overlay.main([str(path), "--no-edges", "--save", str(tmp_path / "o.png")]) == 0
    assert not [line for line in drawn["fig"].axes[0].get_lines()
                if len(set(line.get_xdata())) == 1]
    plt.close(drawn["fig"])

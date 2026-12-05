#!/usr/bin/env python3
"""Validate the complete matrix and emit scalar CSV/Markdown summaries."""
import csv
import itertools
import json
import math
from pathlib import Path
import statistics
import sys


def summarize(root):
    manifest = json.loads((root / "matrix-manifest.json").read_text())
    cells = []
    streams = 0
    output_ids = {}
    for (w, h), sampling, dri, mode, rate, concurrency in itertools.product(
        [(1920, 1080), (3840, 2160)], ["420", "444"], [0, 1, 4],
        ["buffered", "rgb", "planar"], [10, 100, 500, 0], [1, 4, 16]
    ):
        key = f"{w}x{h}-{sampling}-d{dri}-{mode}-r{rate}-c{concurrency}"
        meta = json.loads((root / "matrix" / (key + ".meta.json")).read_text())
        rows = [json.loads(s) for s in (root / "matrix" / (key + ".jsonl")).read_text().splitlines()]
        if meta["binary_sha256"] != manifest["binary_sha256"] or len(rows) != concurrency:
            raise ValueError("cell identity/count disagrees: " + key)
        if not all(r["oracle_zune"] and r["oracle_jpeg_decoder"] and math.isfinite(r["ssim2"]) for r in rows):
            raise ValueError("oracle/score failure: " + key)
        if w == 3840 and rate == 10 and mode != "buffered":
            if max(r["upload_fraction_at_entropy"] for r in rows) >= .5:
                raise ValueError("early entropy failure: " + key)
        group = (w, h, sampling, dri, mode)
        output_ids.setdefault(group, set()).update(r["output_sha256"] for r in rows)
        for metric in ["mp_s", "in_mb_s", "out_mb_s"]:
            if len({r[metric] for r in rows}) != 1:
                raise ValueError("batch metric varies within cell: " + key)
        cell = {k: rows[0][k] for k in ["width", "height", "sampling", "input_dri", "mode", "rate_mb_s", "concurrency", "mp_s", "in_mb_s", "out_mb_s", "ssim2", "input_sha256", "output_sha256"]}
        cell.update(cell=key, rss_gib=meta["run_heavy_peak_rss_gib"],
                    t_min=min(r["threads_min"] for r in rows),
                    t_median=statistics.median(r["threads_median"] for r in rows),
                    t_max=max(r["threads_max"] for r in rows),
                    decode_workers_max=max(r["decode_workers_max"] for r in rows),
                    oracle_streams=len(rows))
        for metric in ["ttfb_ms", "entropy_ttfb_ms", "elapsed_ms", "upload_ms", "upload_fraction_at_entropy"]:
            cell[metric] = statistics.median(r[metric] for r in rows)
            cell[metric + "_min"] = min(r[metric] for r in rows)
            cell[metric + "_max"] = max(r[metric] for r in rows)
        cells.append(cell)
        streams += len(rows)
    if len(cells) != 432 or streams != 3024:
        raise ValueError("incomplete matrix")
    if any(len(ids) != 1 for ids in output_ids.values()):
        raise ValueError("output bytes vary across rate/concurrency: " + str(output_ids))
    with (root / "cells.csv").open("w") as file:
        writer = csv.DictWriter(file, list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    (root / "cells.json").write_text(json.dumps(cells, indent=2) + "\n")
    lines = ["# Full HTTP matrix", "", "All 432 cells; 3,024/3,024 response streams passed zune-jpeg and jpeg-decoder. "
             "Times are per-connection medians; throughput is the concurrent batch aggregate. "
             "T is minimum observed / median of per-stream medians / maximum observed across decode and encode. "
             "Dmax is actual maximum decode workers. RSS is complete-cell run-heavy peak, including source/calibration/oracles. "
             "SSIM2 is fast-ssim2 0.8.2 against the independent decode of the input JPEG. "
             "Rate 0 means unthrottled. MB/s is decimal. InDRI is MCU rows (0 disables restarts).", "",
             "| Size | Sampling | InDRI | Mode | Rate MB/s | C | MP/s | In MB/s | Out MB/s | TTFB ms | Entropy ms | Latency ms | T min/med/max | Dmax | RSS GiB | SSIM2 |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for c in cells:
        lines.append(f"| {c['width']}×{c['height']} | {c['sampling']} | {c['input_dri']} | {c['mode']} | {c['rate_mb_s']} | {c['concurrency']} | {c['mp_s']:.2f} | {c['in_mb_s']:.2f} | {c['out_mb_s']:.2f} | {c['ttfb_ms']:.2f} | {c['entropy_ttfb_ms']:.2f} | {c['elapsed_ms']:.2f} | {c['t_min']}/{c['t_median']:g}/{c['t_max']} | {c['decode_workers_max']} | {c['rss_gib']:.2f} | {c['ssim2']:.3f} |")
    (root / "full-matrix.md").write_text("\n".join(lines) + "\n")
    summary = {"cells": len(cells), "streams": streams,
               "binary_sha256": manifest["binary_sha256"],
               "unique_response_sha256": len({c["output_sha256"] for c in cells}),
               "stable_geometry_mode_groups": len(output_ids),
               "max_rss_gib": max(c["rss_gib"] for c in cells),
               "peak_throughput_cell": max(cells, key=lambda c: c["mp_s"])}
    early = [c for c in cells if c["width"] == 3840 and c["rate_mb_s"] == 10 and c["mode"] != "buffered"]
    summary["max_early_upload_fraction"] = max(c["upload_fraction_at_entropy_max"] for c in early)
    summary["early_cells"] = len(early)
    summary["early_streams"] = sum(c["oracle_streams"] for c in early)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))

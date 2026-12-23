#!/usr/bin/env python3
"""Classify a recording file.

    python3 run_file.py recording.csv
    python3 run_file.py demo_data/*.csv --json results.json     # see make_demo_data.py
    python3 run_file.py recording.csv --tta --precision fp32

Input: raw mV, 100 Hz, columns I,II,V1 (or all 12 leads, in PTB-XL order).
Nothing should be pre-filtered — the pipeline does that.

Longer than 10 s is scored as overlapping windows and the per-window verdicts are
summarised at the end.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_edge import Classifier                                  # noqa: E402
from ecg_edge.sources import read_recording                      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Classify an ECG recording file.")
    ap.add_argument("files", nargs="+", help="recording(s): .csv or .npy")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--backend", default="auto",
                    help="auto | trt | ort-trt | ort-cuda | ort-cpu")
    ap.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--tta", action="store_true",
                    help="average 5 circular shifts (5x compute, ~equal macro-F1)")
    ap.add_argument("--no-calibration", action="store_true",
                    help="use raw sigmoid + uncalibrated thresholds")
    ap.add_argument("--stride", type=float, default=5.0,
                    help="seconds between windows for recordings >10 s")
    ap.add_argument("--json", default=None, help="write results to this JSON file")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    paths: list[str] = []
    for f in args.files:
        hits = sorted(glob.glob(f))
        paths.extend(hits if hits else [f])
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        print(f"error: not found: {', '.join(missing)}", file=sys.stderr)
        return 2

    clf = Classifier(model_dir=args.model_dir, backend=args.backend,
                     precision=args.precision, tta=args.tta,
                     use_calibration=not args.no_calibration,
                     verbose=not args.quiet)
    cfg = clf.cfg
    out = []

    for path in paths:
        data, _ = read_recording(path)
        n = len(data)
        print(f"\n{'='*74}\n{Path(path).name}  —  {n} samples "
              f"({n/cfg.fs_hz:.1f} s @ {cfg.fs_hz:g} Hz), {data.shape[1]} lead(s)"
              f"\n{'='*74}")

        if n < cfg.window:
            print(f"note: shorter than the {cfg.window_seconds:g} s window — "
                  f"zero-padded at the end, as at training time.")
            windows = [(0.0, data)]
        elif n == cfg.window:
            windows = [(0.0, data)]
        else:
            step = max(1, int(round(args.stride * cfg.fs_hz)))
            starts = list(range(0, n - cfg.window + 1, step))
            if starts[-1] != n - cfg.window:
                starts.append(n - cfg.window)
            windows = [(s / cfg.fs_hz, data[s:s + cfg.window]) for s in starts]
            print(f"{len(windows)} overlapping windows, {args.stride:g} s stride")

        results = []
        for t, w in windows:
            res = clf.classify(w)
            results.append((t, res))
            if len(windows) > 1:
                flags = ",".join(res.positives) or "-"
                print(f"  t={t:6.1f}s  {res.verdict:<12} {flags:<18} "
                      f"NORM={res.by_name('NORM').probability:.3f}  "
                      f"{res.latency_ms['total']:.1f} ms")

        if len(windows) == 1:
            print()
            print(results[0][1].summary())
        else:
            verdicts = [r.verdict for _, r in results]
            abn = verdicts.count("ABNORMAL")
            print(f"\nSummary: {abn}/{len(results)} windows ABNORMAL")
            worst = max(results, key=lambda tr: tr[1].max_pathology_probability)[1]
            print(f"Strongest window:\n{worst.summary()}")

        out.append({"file": str(path),
                    "windows": [{"t_s": t, **r.to_dict()} for t, r in results]})

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, default=float))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

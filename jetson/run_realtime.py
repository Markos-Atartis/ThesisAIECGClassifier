#!/usr/bin/env python3
"""Real-time streaming classification.

    # no data, no hardware: check that the pipeline runs
    python3 run_realtime.py --source synthetic --duration 30

    # replay a recording at wall-clock speed, looping
    python3 run_realtime.py --source demo_data/demo_03_arrhythmia.csv --loop

    # live front end on a serial port, optionally with a baud rate
    python3 run_realtime.py --source serial:/dev/ttyTHS1:115200

Timing model. The band-pass is zero-phase, so a window must be COMPLETE before it
can be filtered: the first verdict appears only after the 10 s buffer fills, and
after that a new verdict appears every `--stride` seconds. Compute latency per
window comes on top and is far smaller (see benchmark.py).
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_edge import Classifier                                  # noqa: E402
from ecg_edge.sources import make_source                         # noqa: E402
from ecg_edge.stream import Stream                               # noqa: E402

BOLD, DIM, RED, GREEN, YELLOW, RESET = (
    "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[0m")
VERDICT_COLOUR = {"NORMAL": GREEN, "ABNORMAL": RED,
                  "INDETERMINATE": YELLOW, "UNRELIABLE — SIGNAL QUALITY": YELLOW}


def compact(ev, names, colour: bool) -> str:
    r = ev.result
    c = VERDICT_COLOUR.get(r.verdict, "") if colour else ""
    e = RESET if colour else ""
    probs = " ".join(f"{n}={r.by_name(n).probability:5.3f}" for n in names)
    flags = ",".join(r.positives) if r.positives else "-"
    return (f"t={ev.t_stream_s:7.1f}s  {c}{r.verdict:<12}{e} "
            f"[{flags:<16}] {probs}  {r.latency_ms['total']:5.1f} ms")


def panel(ev, colour: bool) -> str:
    r = ev.result
    c = VERDICT_COLOUR.get(r.verdict, "") if colour else ""
    e = RESET if colour else ""
    b = BOLD if colour else ""
    lines = ["\033[2J\033[H" if colour else "",
             f"{b}3-LEAD ECG MONITOR{e}   t = {ev.t_stream_s:.1f} s   "
             f"window {ev.index + 1}",
             "-" * 72,
             f"  {c}{b}{r.verdict}{e}",
             f"  {r.headline}",
             "-" * 72]
    for f in r.findings:
        bar = "#" * int(round(f.probability * 30))
        mark = "*" if f.positive else " "
        lines.append(f" {mark}{f.name:<5}{f.probability:6.3f} |{bar:<30}| "
                     f"thr {f.threshold:.2f}  {f.confidence_band}")
    lines += ["-" * 72,
              f"  inference {r.latency_ms['inference']:.1f} ms · "
              f"total {r.latency_ms['total']:.1f} ms · {r.backend}"]
    for w in r.warnings:
        lines.append(f"  ! {w}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-time 3-lead ECG classification.")
    ap.add_argument("--source", default="synthetic",
                    help="recording path | 'synthetic' | 'serial:<port>[:<baud>]'")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--tta", action="store_true", help="5x compute, rarely worth it")
    ap.add_argument("--no-calibration", action="store_true")
    ap.add_argument("--stride", type=float, default=1.0,
                    help="seconds between verdicts (default 1.0)")
    ap.add_argument("--block", type=float, default=0.1,
                    help="acquisition block size in seconds (default 0.1)")
    ap.add_argument("--duration", type=float, default=None,
                    help="stop after this many stream-seconds")
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--loop", action="store_true", help="replay files endlessly")
    ap.add_argument("--fast", action="store_true",
                    help="replay files as fast as possible instead of real time")
    ap.add_argument("--panel", action="store_true", help="full-screen redraw")
    ap.add_argument("--jsonl", default=None, help="append one JSON object per verdict")
    ap.add_argument("--no-colour", action="store_true")
    args = ap.parse_args()

    colour = not args.no_colour and sys.stdout.isatty()

    clf = Classifier(model_dir=args.model_dir, backend=args.backend,
                     precision=args.precision, tta=args.tta,
                     use_calibration=not args.no_calibration)
    cfg = clf.cfg

    try:
        src = make_source(args.source, fs_hz=cfg.fs_hz,
                          realtime=not args.fast, loop=args.loop)
    except FileNotFoundError:
        print(f"error: source not found: {args.source}", file=sys.stderr)
        return 2
    except ImportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    stream = Stream(clf, src, stride_s=args.stride, block_s=args.block)

    print(f"[source] {src.name} · {src.fs_hz:g} Hz · {src.n_leads} lead(s)")
    if args.source == "synthetic":
        print("[NOTE  ] The synthetic waveform only tests the pipeline. Its verdict is "
              "MEANINGLESS, because\n"
              "[NOTE  ] the model was trained on real ECG. Use recordings to check "
              "classification.")
    print(f"[stream] {cfg.window_seconds:g} s window, {args.stride:g} s stride — "
          f"first verdict after {cfg.window_seconds:g} s of signal")
    if getattr(src, "realtime", False):
        print("[stream] replaying at wall-clock speed; Ctrl-C to stop")
    print()

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *a: stop.__setitem__("now", True))

    jsonl = open(args.jsonl, "a", encoding="utf-8") if args.jsonl else None
    n_abnormal = 0
    lat = []
    t_wall = time.perf_counter()
    try:
        for ev in stream.run(max_events=args.max_events):
            print(panel(ev, colour) if args.panel
                  else compact(ev, cfg.class_names, colour), flush=True)
            if jsonl:
                jsonl.write(json.dumps(
                    {"t_stream_s": ev.t_stream_s, "index": ev.index,
                     **ev.result.to_dict()}, default=float) + "\n")
                jsonl.flush()
            n_abnormal += ev.result.verdict == "ABNORMAL"
            lat.append(ev.result.latency_ms["total"])
            if stop["now"]:
                print("\ninterrupted")
                break
            if args.duration is not None and ev.t_stream_s >= args.duration:
                break
    finally:
        src.close()
        if jsonl:
            jsonl.close()

    wall = time.perf_counter() - t_wall
    if lat:
        import statistics
        print(f"\n{stream.n_events} verdicts in {wall:.1f} s wall-clock · "
              f"{n_abnormal} ABNORMAL · "
              f"latency median {statistics.median(lat):.1f} ms, "
              f"max {max(lat):.1f} ms")
    else:
        print(f"\nno verdicts — source ended before the "
              f"{cfg.window_seconds:g} s buffer filled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

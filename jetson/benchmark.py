#!/usr/bin/env python3
"""Latency and throughput on this device.

    python3 benchmark.py                        # every backend that is available
    python3 benchmark.py --backend ort-cpu --n 500
    python3 benchmark.py --json bench_jetson.json

Reports inference alone and the full path (preprocess + inference + reporting), because
the band-pass is part of the cost. With a new verdict every second, compare the full-path
time with that 1000 ms budget; the last lines print the share it uses.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_edge import Classifier, load_config                     # noqa: E402
from ecg_edge.engine import Engine, available_backends           # noqa: E402


def device_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version()}
    # Jetson exposes its model string here; on anything else this is simply absent.
    for p, key in [("/proc/device-tree/model", "device_model"),
                   ("/etc/nv_tegra_release", "jetpack")]:
        try:
            info[key] = Path(p).read_text(errors="replace").strip("\x00\n ")
        except Exception:
            pass
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["ort_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import tensorrt as trt
        info["tensorrt"] = trt.__version__
    except Exception:
        pass
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark inference on this device.")
    ap.add_argument("--backend", default=None, help="default: try all available")
    ap.add_argument("--precision", default=None, choices=["int8", "fp32"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batches", default="1,4",
                    help="comma-separated batch sizes for the engine-only test")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cfg = load_config(args.model_dir)
    backends = [args.backend] if args.backend else available_backends()
    precisions = [args.precision] if args.precision else ["int8", "fp32"]
    batches = [int(b) for b in args.batches.split(",")]

    print(f"device: {platform.platform()} · {platform.machine()}")
    info = device_info()
    if "device_model" in info:
        print(f"model:  {info['device_model']}")
    print(f"available backends: {', '.join(available_backends()) or 'none'}")
    print(f"contract: {cfg.describe()}\n")

    rows = []
    print(f"{'backend':<10}{'prec':<6}{'batch':>6}{'mean':>9}{'median':>9}"
          f"{'p95':>9}{'p99':>9}{'max':>9}{'win/s':>9}")
    print("-" * 76)
    for be in backends:
        for prec in precisions:
            path = cfg.model_dir / f"lightx3ecg_{prec}.onnx"
            if be == "trt" and not path.with_suffix(".plan").exists():
                continue
            if be != "trt" and not path.exists():
                continue
            try:
                eng = Engine(cfg, backend=be, precision=prec, verbose=False)
            except Exception as e:
                print(f"{be:<10}{prec:<6}  unavailable: {str(e)[:44]}")
                continue
            for bs in batches:
                try:
                    r = eng.benchmark(n=args.n, batch=bs)
                except Exception as e:
                    print(f"{be:<10}{prec:<6}{bs:>6}  failed: {str(e)[:40]}")
                    continue
                rows.append(r)
                print(f"{be:<10}{prec:<6}{bs:>6}{r['mean_ms']:>8.2f}m"
                      f"{r['median_ms']:>8.2f}m{r['p95_ms']:>8.2f}m"
                      f"{r['p99_ms']:>8.2f}m{r['max_ms']:>8.2f}m"
                      f"{bs*1000/r['mean_ms']:>9.0f}")

    if not rows:
        print("\nno backend could be benchmarked")
        return 1

    # Full path, including the band-pass.
    print("\nfull path (preprocess + inference + reporting), batch 1:")
    best = min(rows, key=lambda r: r["mean_ms"])
    full = {}
    for tta in (False, True):
        clf = Classifier(model_dir=args.model_dir, backend=best["backend"],
                         precision=best["precision"], tta=tta, verbose=False)
        x = np.random.randn(cfg.window, cfg.n_leads) * 0.15
        clf.classify(x)
        ts = []
        for _ in range(max(30, args.n // 4)):
            t0 = time.perf_counter()
            clf.classify(x)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.asarray(ts)
        key = "tta5" if tta else "single"
        full[key] = {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)),
                     "p95_ms": float(np.percentile(ts, 95)), "max_ms": float(ts.max()),
                     "backend": best["backend"], "precision": best["precision"]}
        print(f"  {key:<8} mean {ts.mean():6.2f} ms · median {np.median(ts):6.2f} ms "
              f"· p95 {np.percentile(ts, 95):6.2f} ms · max {ts.max():6.2f} ms")

    stride_ms = 1000.0
    duty = full["single"]["mean_ms"] / stride_ms * 100
    print(f"\nAt a 1.0 s stride the full path uses {duty:.2f}% of the budget "
          f"({full['single']['mean_ms']:.1f} ms of {stride_ms:.0f} ms).")
    print(f"Headroom: ~{int(stride_ms / max(full['single']['mean_ms'], 1e-6))} "
          f"windows per stride. The 10 s window, not compute, limits how fast the "
          f"system responds.")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"device": info, "contract": cfg.describe(),
             "engine_only": rows, "full_path": full,
             "stride_budget_ms": stride_ms, "duty_cycle_percent": duty},
            indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

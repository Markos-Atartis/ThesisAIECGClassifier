#!/usr/bin/env python3
"""Build a TensorRT engine. RUN THIS ON THE JETSON, not on the host.

    python3 build_trt_engine.py                 # INT8 from the QDQ graph
    python3 build_trt_engine.py --precision fp16
    python3 build_trt_engine.py --max-batch 8 --verbose

A .plan is tied to the exact GPU, TensorRT version, CUDA version and JetPack build
that produced it, which is why one is never shipped pre-built. Building takes a few
minutes; the result is written next to the ONNX as `<name>.plan` and is picked up
automatically by `--backend auto`.

INT8 note: `lightx3ecg_int8.onnx` is a QDQ graph, so TensorRT reads the quantisation
scales straight out of the Q/DQ nodes (explicit quantisation). The scales were fixed on the
host from 500 training records (quantise.py), so no calibration pass is needed here.

Status: the native `trt` backend that loads the engine has not been verified on a Jetson.
The ONNX Runtime backends do not need this script.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a TensorRT engine on-device.")
    ap.add_argument("--precision", default="int8", choices=["int8", "fp16", "fp32"])
    ap.add_argument("--onnx", default=None, help="override the source graph")
    ap.add_argument("--out", default=None, help="override the output .plan")
    ap.add_argument("--max-batch", type=int, default=4)
    ap.add_argument("--workspace-mb", type=int, default=1024)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    try:
        import tensorrt as trt
    except ImportError:
        print("error: tensorrt not importable.\n"
              "  On JetPack it ships with the OS image; make sure you are using the\n"
              "  system python3 (/usr/bin/python3) and not a venv that hides it,\n"
              "  or create the venv with --system-site-packages.", file=sys.stderr)
        return 2

    model_dir = HERE / "model"
    if args.onnx:
        onnx_path = Path(args.onnx)
    elif args.precision == "int8":
        onnx_path = model_dir / "lightx3ecg_int8.onnx"
    else:
        onnx_path = model_dir / "lightx3ecg_fp32.onnx"
    if not onnx_path.exists():
        print(f"error: {onnx_path} not found", file=sys.stderr)
        return 2
    out_path = Path(args.out) if args.out else onnx_path.with_suffix(".plan")

    print(f"TensorRT {trt.__version__}")
    print(f"  source     {onnx_path.name} ({onnx_path.stat().st_size/1e6:.2f} MB)")
    print(f"  precision  {args.precision}")
    print(f"  max batch  {args.max_batch}")

    logger = trt.Logger(trt.Logger.VERBOSE if args.verbose else trt.Logger.INFO)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_path.read_bytes()):
        for i in range(parser.num_errors):
            print(f"  parser error: {parser.get_error(i)}", file=sys.stderr)
        return 1

    config = builder.create_builder_config()
    ws = args.workspace_mb * 1024 * 1024
    try:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws)
    except AttributeError:                      # TensorRT < 8.4
        config.max_workspace_size = ws

    if args.precision == "int8":
        if not builder.platform_has_fast_int8:
            print("  warning: this platform reports no fast INT8 path")
        config.set_flag(trt.BuilderFlag.INT8)
        # The graph is QDQ, so INT8 scales come from it. FP16 stays enabled for the
        # layers TensorRT chooses not to run in INT8.
        config.set_flag(trt.BuilderFlag.FP16)
    elif args.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print("  warning: this platform reports no fast FP16 path")
        config.set_flag(trt.BuilderFlag.FP16)

    inp = network.get_input(0)
    shape = list(inp.shape)
    print(f"  input      {inp.name} {shape}")
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name,
                      min=(1, *shape[1:]),
                      opt=(1, *shape[1:]),          # one window at a time, live
                      max=(args.max_batch, *shape[1:]))
    config.add_optimization_profile(profile)

    print("\nbuilding (this takes a few minutes) ...")
    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    dt = time.perf_counter() - t0
    if plan is None:
        print("error: engine build failed; re-run with --verbose", file=sys.stderr)
        return 1

    out_path.write_bytes(plan)
    print(f"\nbuilt in {dt/60:.1f} min")
    print(f"wrote {out_path}  ({out_path.stat().st_size/1e6:.2f} MB)")
    print("\n`--backend auto` will now pick this engine up. Verify with:\n"
          "  python3 self_test.py\n"
          "  python3 benchmark.py --backend trt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

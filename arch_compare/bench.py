# =============================================================
# Size and latency of each architecture's final (seed 0) model, of the deployed design
# retrained in this pipeline and, if its checkpoint exists, of results/final_500hz.
#
#   python arch_compare/bench.py
#
# ONNX Runtime CPUExecutionProvider, batch 1, real test records, 50 warm-up passes, then N
# timed with time.perf_counter. Measured twice: default threads, and intra/inter-op = 1 thread
# (a crude stand-in for a small embedded CPU core). PyTorch eager CPU is also timed. Needs the
# checkpoints that final.py writes. Run it on an idle machine: concurrent training distorts
# CPU timings.
# =============================================================
import argparse, json, os, platform, sys, time, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
import numpy as np
import torch
import onnxruntime as ort

from common import OUT_ROOT, ROOT, load_data, n_params
from models import build, count_macs, LightX3ECG


def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        else:
            name = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                        if l.startswith("model name"))
    except (OSError, StopIteration):
        name = platform.processor() or platform.machine()
    return f"{name} ({os.cpu_count()} threads)"


def latency(fn, xs, warm=50, n=1000):
    for i in range(warm):
        fn(xs[i % len(xs)])
    ts = np.empty(n)
    for i in range(n):
        x = xs[i % len(xs)]
        t0 = time.perf_counter(); fn(x); ts[i] = (time.perf_counter() - t0) * 1e3
    return ts


def summ(ts):
    return {"median_ms": float(np.median(ts)), "mean_ms": float(ts.mean()),
            "p95_ms": float(np.percentile(ts, 95)), "p99_ms": float(np.percentile(ts, 99))}


def bench_one(name, model, xs, out):
    model.eval()
    onnx_path = out / f"{name}_fp32.onnx"
    torch.onnx.export(model, torch.from_numpy(xs[0]), str(onnx_path), opset_version=17,
                      input_names=["ecg"], output_names=["logits"],
                      dynamic_axes={"ecg": {0: "batch"}, "logits": {0: "batch"}})
    r = {"name": name, "params": n_params(model), "macs": count_macs(model),
         "weights_fp32_mb": n_params(model) * 4 / 1e6,
         "weights_int8_mb": n_params(model) / 1e6,
         "onnx_fp32_mb": os.path.getsize(onnx_path) / 1e6}

    # numerical check, ONNX vs PyTorch, 32 records
    s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    xb = np.concatenate(xs[:32])
    with torch.no_grad():
        ref = model(torch.from_numpy(xb)).numpy()
    r["onnx_max_abs_diff"] = float(np.abs(s.run(None, {"ecg": xb})[0] - ref).max())

    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s1 = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    r["ort_default_threads"] = summ(latency(lambda x: s.run(None, {"ecg": x}), xs))
    r["ort_1_thread"]        = summ(latency(lambda x: s1.run(None, {"ecg": x}), xs))
    with torch.no_grad():
        r["torch_eager"] = summ(latency(lambda x: model(torch.from_numpy(x)), xs, n=300))
    print(f"  {name:<12} params={r['params']:>9,} MACs={r['macs']/1e6:7.1f}M "
          f"onnx={r['onnx_fp32_mb']:.2f}MB  ORT {r['ort_default_threads']['median_ms']:.2f} ms "
          f"(1 thr {r['ort_1_thread']['median_ms']:.2f})  torch {r['torch_eager']['median_ms']:.2f} ms "
          f"diff={r['onnx_max_abs_diff']:.1e}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="final")
    ap.add_argument("--out", default="bench")
    ap.add_argument("--n", type=int, default=1000, help="timed ORT iterations")
    a = ap.parse_args()
    global latency
    _lat = latency
    latency = lambda fn, xs, warm=50, n=a.n: _lat(fn, xs, warm, min(n, a.n))

    out = OUT_ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    data = load_data()
    xs = [data["X_test"][i:i + 1].copy() for i in range(1050)]
    del data
    torch.set_num_threads(os.cpu_count())
    res = []
    for arch in ("resnet", "cnn", "cnnlstm"):
        ck = torch.load(OUT_ROOT / a.final / arch / "best_seed0.pt", map_location="cpu",
                        weights_only=False)
        m = build(arch, ck["params"]); m.load_state_dict(ck["model_state_dict"])
        res.append({"arch": arch, **bench_one(arch, m, xs, out)})

    ref = ROOT / "results" / "final_500hz" / "best_seed0.pt"
    if ref.exists():
        ck = torch.load(ref, map_location="cpu", weights_only=False); p = ck["params"]
        m = LightX3ECG(5, p["kernel_size"], p["block_dropout"], p["classifier_dropout"],
                       p["stem_stride"], p.get("stem_pool", 2))
        m.load_state_dict(ck["model_state_dict"])
        res.append({"arch": "resnet_v4_ref", **bench_one("resnet_v4_ref", m, xs, out)})

    # the deployed design retrained in this pipeline (final.py --src sweeps_deployed --out final_deployed)
    dep = OUT_ROOT / "final_deployed" / "resnet" / "best_seed0.pt"
    if dep.exists():
        ck = torch.load(dep, map_location="cpu", weights_only=False)
        m = build("resnet", ck["params"]); m.load_state_dict(ck["model_state_dict"])
        res.append({"arch": "resnet_deployed", **bench_one("resnet_deployed", m, xs, out)})

    env = {"cpu": cpu_name(), "onnxruntime": ort.__version__,
           "torch": torch.__version__, "batch": 1, "warmup": 50, "timed_ort": a.n,
           "timed_torch": 300}
    json.dump({"env": env, "results": res}, open(out / "bench.json", "w"), indent=2)
    print(f"wrote {out / 'bench.json'}")


if __name__ == "__main__":
    main()

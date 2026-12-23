"""Quantise the exported network and score every variant on the test fold.

    python quantise.py                       # rebuild the published model's variants
    python quantise.py --run my_run_100hz    # quantise what Block 8 of the notebook exported

FP16 is a plain conversion. INT8 is static quantisation (QDQ format, per-channel weights) with
activation ranges from the first 500 training records. Each variant is then scored on the raw
test records through jetson/ecg_edge, the code that runs on the device: one model, no
test-time shifts.

Without --run, the input is the FP32 graph in jetson/model/ and the output goes to
results/quantisation/. With --run, both are results/<run>/. To deploy that model, copy its
lightx3ecg_fp32.onnx, lightx3ecg_int8.onnx and deploy_config.json to jetson/model/.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from prepare_data import (CLASS_ORDER, RESULTS_DIR, ROOT, SETS, labelled_records, load_cache,
                          read_signal)

sys.path.insert(0, str(ROOT / "jetson"))
from ecg_edge import Engine, Preprocessor, load_config

SIGNALS = "100hz_3lead"
N_CALIB = 500
IR_VERSION = 7          # loads on onnxruntime >= 1.6, so also on older Jetson wheels
SHIPPED = ROOT / "jetson" / "model"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def test_records():
    """Raw, unfiltered test-fold signals in mV, shape (records, samples, 3), and their labels."""
    te = labelled_records()
    te = te[te["strat_fold"] == 10]
    spec = SETS[SIGNALS]
    with ThreadPoolExecutor(8) as pool:
        raw = np.stack(list(pool.map(lambda f: read_signal(f, spec), te[spec["file_col"]])))
    return raw, np.array([[c in s for c in CLASS_ORDER] for s in te["superclass"]], dtype=int)


def calibration_tensors(cfg):
    """The first 500 training records, preprocessed as at inference."""
    fold = labelled_records()["strat_fold"].values
    X, _ = load_cache(SIGNALS, mmap=True)
    x = np.asarray(X[np.flatnonzero(fold <= 8)[:N_CALIB]])
    x = (x - cfg.norm_mean_mv) / cfg.norm_std_mv
    return np.clip(x, -cfg.clip_sd, cfg.clip_sd).astype(np.float32)


def convert(fp32, out_dir, calib):
    """Write the FP16 and INT8 versions of `fp32` into `out_dir`."""
    from onnxconverter_common import float16
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([calib[i:i + 16] for i in range(0, len(calib), 16)])

        def get_next(self):
            x = next(self.batches, None)
            return None if x is None else {"input": x}

    out = {"fp16": out_dir / "lightx3ecg_fp16.onnx", "int8": out_dir / "lightx3ecg_int8.onnx"}
    onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True), out["fp16"])
    quantize_static(str(fp32), str(out["int8"]), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8)
    for path in out.values():
        m = onnx.load(path)
        m.ir_version = IR_VERSION
        onnx.checker.check_model(m)
        onnx.save(m, path)
    return out


def run_model(cfg, path, X):
    engine = Engine(cfg, backend="ort-cpu", model_path=path, verbose=False)
    return np.concatenate([engine.predict_logits(X[i:i + 128]) for i in range(0, len(X), 128)])


def score(logits, y, cfg):
    """Metrics with the exported model's own thresholds, without calibration."""
    p = sigmoid(logits)
    f1 = f1_score(y, p > cfg.thresholds, average=None, zero_division=0)
    return {"f1_macro": float(f1.mean()),
            "auroc_macro": float(roc_auc_score(y, p, average="macro")),
            "ap_macro": float(average_precision_score(y, p, average="macro")),
            "per_class_f1": {c: float(v) for c, v in zip(cfg.class_names, f1)}}


def score_calibrated(logits, y, cfg):
    """Metrics of the runtime's default path: Platt scaling with its own thresholds."""
    p = sigmoid(cfg.calib_scale_a * logits + cfg.calib_shift_b)
    return {"f1_macro": float(f1_score(y, p > cfg.thresholds_calibrated, average="macro")),
            "brier_uncalibrated": float(np.mean((sigmoid(logits) - y) ** 2)),
            "brier_calibrated": float(np.mean((p - y) ** 2))}


def main():
    ap = argparse.ArgumentParser(description="Quantise the exported network and score it.")
    ap.add_argument("--run", default=None, metavar="NAME",
                    help="results/<NAME>/ from the notebook (default: the published model)")
    args = ap.parse_args()

    model_dir = RESULTS_DIR / args.run if args.run else SHIPPED
    out_dir = model_dir if args.run else RESULTS_DIR / "quantisation"
    fp32 = model_dir / "lightx3ecg_fp32.onnx"
    if not fp32.exists():
        raise SystemExit(f"{fp32} not found. Block 8 of train_lightx3ecg.ipynb writes it.")
    out_dir.mkdir(exist_ok=True, parents=True)
    cfg = load_config(model_dir)

    print(f"calibrating on the first {N_CALIB} training records")
    paths = {"fp32": fp32, **convert(fp32, out_dir, calibration_tensors(cfg))}
    if not args.run:
        paths["int8_shipped"] = SHIPPED / "lightx3ecg_int8.onnx"

    raw, y = test_records()
    pre = Preprocessor(cfg)
    X = np.concatenate([pre(r) for r in raw])
    print(f"scoring on {len(X)} test records\n")
    print(f"  {'variant':<14}{'MB':>7}{'F1':>9}{'AUROC':>9}{'AP':>9}{'decisions changed':>20}")

    variants, reference = {}, None
    for name, path in paths.items():
        logits = run_model(cfg, path, X)
        if reference is None:
            reference = logits
        changed = int(((sigmoid(logits) > cfg.thresholds)
                       != (sigmoid(reference) > cfg.thresholds)).sum())
        m = score(logits, y, cfg)
        variants[name] = {"file": path.relative_to(ROOT).as_posix(),
                          "size_bytes": path.stat().st_size, **m,
                          "decisions_changed_vs_fp32": changed,
                          "calibrated_path": score_calibrated(logits, y, cfg)}
        print(f"  {name:<14}{path.stat().st_size / 1e6:>7.3f}{m['f1_macro']:>9.4f}"
              f"{m['auroc_macro']:>9.4f}{m['ap_macro']:>9.4f}{changed:>11} of {logits.size}")

    report = {"test_records": len(X), "calibration_records": N_CALIB,
              "thresholds": dict(zip(cfg.class_names, map(float, cfg.thresholds))),
              "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__},
              "variants": variants}
    path = out_dir / "quantisation_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

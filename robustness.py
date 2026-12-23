"""How much do acquisition faults cost the deployed model?

    python robustness.py          # writes results/robustness.json

Each fault is applied to every raw test record. The records then go through the code that runs
on the device (jetson/ecg_edge) and are scored like in quantise.py. Thresholds stay as deployed.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import lfilter

from quantise import SHIPPED, run_model, score, test_records
from prepare_data import RESULTS_DIR, ROOT

from ecg_edge import Preprocessor, load_config

PRECISIONS = ("fp32", "int8")


def main():
    cfg = load_config()
    pre = Preprocessor(cfg)
    raw, y = test_records()
    n, samples, _ = raw.shape
    rng = np.random.default_rng(0)

    def causal(x):
        """The same band-pass run forwards only, as a sample-by-sample filter would."""
        x = (lfilter(pre.b, pre.a, x, axis=0) - cfg.norm_mean_mv) / cfg.norm_std_mv
        return np.clip(x, -cfg.clip_sd, cfg.clip_sd).astype(np.float32)[None]

    def lead(i, values):
        x = raw.copy()
        x[:, :, i] = values
        return x

    def mains(hz, mv):
        """Interference sampled at 100 Hz without an anti-alias filter, random phase."""
        phase = rng.uniform(0, 2 * np.pi, (n, 1, 1))
        t = np.arange(samples)[None, :, None] / cfg.fs_hz
        return raw + mv * np.sin(2 * np.pi * hz * t + phase)

    faults = {"none": (raw, pre)}
    for i, name in enumerate(cfg.lead_names):
        faults[f"lead {name} flat"] = (lead(i, 0.0), pre)
    for i, name in enumerate(cfg.lead_names):
        faults[f"lead {name} replaced by 0.5 mV noise"] = (
            lead(i, rng.normal(0, 0.5, (n, samples))), pre)
    faults["lead I inverted"] = (raw * [-1, 1, 1], pre)
    faults["all leads inverted"] = (-raw, pre)
    faults["leads I and II swapped"] = (raw[:, :, [1, 0, 2]], pre)
    faults["50 Hz mains, 0.5 mV"] = (mains(50, 0.5), pre)
    faults["60 Hz mains, 0.5 mV (aliases to 40 Hz)"] = (mains(60, 0.5), pre)
    faults["causal instead of zero-phase filter"] = (raw, causal)

    print(f"{n} test records; change against no fault\n")
    print(f"  {'fault':<42}" + "".join(f"{p + ' F1':>10}{'':>9}{p + ' AUROC':>12}" for p in PRECISIONS))
    out = {}
    for fault, (x, chain) in faults.items():
        with ThreadPoolExecutor(4) as pool:
            X = np.concatenate(list(pool.map(chain, x)))
            logits = dict(zip(PRECISIONS, pool.map(
                lambda p: run_model(cfg, SHIPPED / f"lightx3ecg_{p}.onnx", X), PRECISIONS)))
        row = {}
        for p in PRECISIONS:
            m = score(logits[p], y, cfg)
            base = out["none"][p] if out else m
            row[p] = {"f1_macro": m["f1_macro"], "auroc_macro": m["auroc_macro"],
                      "f1_change": m["f1_macro"] - base["f1_macro"]}
        out[fault] = row
        print(f"  {fault:<42}" + "".join(
            f"{row[p]['f1_macro']:>10.4f} {row[p]['f1_change']:>+8.4f}{row[p]['auroc_macro']:>12.4f}"
            for p in PRECISIONS), flush=True)

    path = RESULTS_DIR / "robustness.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

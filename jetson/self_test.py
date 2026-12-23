#!/usr/bin/env python3
"""Acceptance test. Run this first on a new device.

    python3 self_test.py

Checks, in order:
  1. the deployment contract loads and its invariants hold
  2. the band-pass this device designs matches the one the model was trained with
  3. the pure-numpy filtfilt fallback matches scipy (skipped if scipy is absent)
  4. the model file loads and produces the right output shape
  5. INT8 and FP32 graphs agree to the tolerance measured on the host
  6. the demo recordings produce their expected verdicts (skipped until
     make_demo_data.py has written them)
  7. the streaming path produces verdicts from a replayed signal

Exit code 0 means that no check failed. Anything else means do not trust the output
until the failure is understood.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results = []


def check(name):
    def deco(fn):
        def run():
            try:
                msg = fn()
                if msg is None:
                    results.append((PASS, name, ""))
                elif isinstance(msg, tuple):
                    results.append((msg[0], name, msg[1]))
                else:
                    results.append((PASS, name, msg))
            except Exception as e:
                results.append((FAIL, name, f"{type(e).__name__}: {e}"))
                if "-v" in sys.argv:
                    traceback.print_exc()
        return run
    return deco


@check("contract loads and is self-consistent")
def t1():
    from ecg_edge import load_config
    cfg = load_config()
    globals()["CFG"] = cfg
    return cfg.describe()


@check("band-pass design matches the trained filter")
def t2():
    from ecg_edge.preprocess import design_bandpass, _PINNED_B, _PINNED_A
    b, a = design_bandpass(CFG.fs_hz, *CFG.bandpass_hz, CFG.bandpass_order)
    d = max(np.abs(b - _PINNED_B).max(), np.abs(a - _PINNED_A).max())
    assert d < 1e-9, f"coefficient drift {d:.2e}"
    return f"max coefficient drift {d:.1e}"


@check("numpy filtfilt fallback matches scipy")
def t3():
    try:
        from scipy.signal import filtfilt
    except ImportError:
        return (SKIP, "scipy not installed — the numpy fallback will be used")
    from ecg_edge.preprocess import numpy_filtfilt, design_bandpass
    b, a = design_bandpass(CFG.fs_hz, *CFG.bandpass_hz, CFG.bandpass_order)
    x = np.random.default_rng(0).standard_normal((CFG.window, CFG.n_leads)) * 0.2
    d = float(np.abs(filtfilt(b, a, x, axis=0) - numpy_filtfilt(b, a, x)).max())
    assert d < 1e-9, f"fallback differs by {d:.2e}"
    return f"max difference {d:.1e}"


@check("model loads and produces the right shape")
def t4():
    from ecg_edge.engine import Engine, available_backends
    if not available_backends():
        return (FAIL, "no inference backend — install onnxruntime")
    eng = Engine(CFG, verbose=False)
    globals()["ENG"] = eng
    z = eng.predict_logits(np.zeros((2, CFG.window, CFG.n_leads), np.float32))
    assert z.shape == (2, len(CFG.class_names)), z.shape
    assert np.isfinite(z).all(), "non-finite logits"
    return f"{eng.backend} · output {z.shape}"


@check("INT8 agrees with FP32 within host tolerance")
def t5():
    from ecg_edge.engine import Engine
    fp32 = CFG.model_dir / "lightx3ecg_fp32.onnx"
    if not fp32.exists():
        return (SKIP, "fp32 graph not shipped")
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((16, CFG.window, CFG.n_leads)) * 1.0).astype(np.float32)
    a = Engine(CFG, precision="fp32", verbose=False).predict_logits(x)
    b = Engine(CFG, precision="int8", verbose=False).predict_logits(x)
    sig = lambda z: 1 / (1 + np.exp(-z))
    dp = float(np.abs(sig(a) - sig(b)).max())
    # Random noise is off-distribution, so allow headroom; anything near 1.0 means a
    # broken graph.
    assert dp < 0.35, f"INT8 diverges from FP32 (max |dprob| {dp:.3f})"
    return f"max |dprob| {dp:.3f} on random input"


@check("demo recordings give their expected verdicts")
def t6():
    import json
    from ecg_edge import Classifier
    from ecg_edge.sources import read_recording
    demo = HERE / "demo_data"
    man = json.loads((demo / "manifest.json").read_text(encoding="utf-8"))
    if not all((demo / rec["file"]).exists() for rec in man["records"]):
        return (SKIP, "demo recordings missing — run make_demo_data.py where PTB-XL is")
    clf = Classifier(verbose=False)
    bad = []
    for rec in man["records"]:
        x, _ = read_recording(demo / rec["file"])
        res = clf.classify(x)
        ok = res.verdict == rec["expected_verdict"]
        if ok and rec["expected_superclass"] != "NORM":
            ok = rec["expected_superclass"] in res.positives
        if not ok:
            bad.append(f"{rec['file']}: got {res.verdict} {res.positives}, "
                       f"expected {rec['expected_verdict']} "
                       f"{rec['expected_superclass']}")
    assert not bad, "; ".join(bad)
    return f"{len(man['records'])}/{len(man['records'])} correct"


@check("streaming path produces verdicts")
def t7():
    from ecg_edge import Classifier
    from ecg_edge.sources import FileSource, SyntheticSource
    from ecg_edge.stream import Stream
    rec = HERE / "demo_data" / "demo_03_arrhythmia.csv"
    if rec.exists():
        src = FileSource(rec, fs_hz=CFG.fs_hz, realtime=False, loop=True)
    else:
        src = SyntheticSource(fs_hz=CFG.fs_hz)
    st = Stream(Classifier(verbose=False), src, stride_s=1.0, block_s=0.1)
    evs = list(st.run(max_events=3))
    assert len(evs) == 3, f"expected 3 events, got {len(evs)}"
    if rec.exists():
        assert all(e.result.verdict == "ABNORMAL" for e in evs), \
            f"verdicts {[e.result.verdict for e in evs]}"
    ms = np.median([e.result.latency_ms["total"] for e in evs])
    return f"3 windows from {src.name}, median {ms:.1f} ms"


def main() -> int:
    print("=" * 74)
    print("3-lead ECG classifier: self-test")
    print("=" * 74)
    for t in (t1, t2, t3, t4, t5, t6, t7):
        t()
        status, name, msg = results[-1]
        colour = {"PASS": "\033[32m", "FAIL": "\033[31m",
                  "SKIP": "\033[33m"}.get(status, "")
        end = "\033[0m" if colour and sys.stdout.isatty() else ""
        colour = colour if sys.stdout.isatty() else ""
        print(f"{colour}[{status}]{end} {name}" + (f"\n       {msg}" if msg else ""))
        if status == FAIL and name.startswith(("contract", "model")):
            break

    n_fail = sum(1 for s, _, _ in results if s == FAIL)
    n_skip = sum(1 for s, _, _ in results if s == SKIP)
    print("=" * 74)
    print(f"{len(results) - n_fail - n_skip} passed · {n_skip} skipped · "
          f"{n_fail} failed")
    if n_fail == 0 and n_skip == 0:
        print("This device reproduces the host.")
    elif n_fail == 0:
        print("No check failed, but the skipped ones were not verified on this device.")
    else:
        print("Do not trust this deployment until the failures above are resolved.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

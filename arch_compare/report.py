# =============================================================
# Aggregate sweeps + final runs + bench into REPORT.md, results.json and figs/*.png, all in
# arch_compare/. Needs no dataset: it reads only the files committed there.
#
#   python arch_compare/report.py
# =============================================================
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from common import OUT_ROOT, CLASS_ORDER, DEFAULTS, tune_thresholds, compute_metrics
from sweep import (shared_space, arch_space, LSTM_FRONTENDS, KERNELS, STEM_KERNELS, MAX_GMACS,
                   TRIAL0_RECIPE, SEED_ARCH)

ARCHS = ["resnet", "cnn", "cnnlstm"]
# "resnet_dep" = the published LightX3ECG design with the recipe of ResNet sweep trial 0, retrained by
# final.py --src sweeps_deployed --out final_deployed. Same family as "resnet", so same hue, hollow / dashed.
DEP = "resnet_dep"
REFS = ["resnet_dep", "resnet"]             # the ResNet configurations a verdict is given for
LABEL = {"resnet": "ResNet-1D (LightX3ECG), sweep best", "resnet_dep": "ResNet-1D (LightX3ECG), deployed design",
         "cnn": "CNN-1D", "cnnlstm": "CNN-LSTM"}
SHORT = {"resnet": "ResNet (sweep best)", "resnet_dep": "ResNet (deployed)", "cnn": "CNN", "cnnlstm": "CNN-LSTM"}
COLOR = {"resnet": "#2a78d6", "resnet_dep": "#2a78d6", "cnn": "#eb6834", "cnnlstm": "#1baf7a"}
MARK  = {"resnet": "o", "resnet_dep": "o", "cnn": "s", "cnnlstm": "^"}
HOLLOW = {DEP}
LS = {"resnet": "-", "resnet_dep": "--", "cnn": "-", "cnnlstm": "-"}
BKEY = {"resnet": "resnet", "resnet_dep": "resnet_deployed", "cnn": "cnn", "cnnlstm": "cnnlstm"}
SW  = {"resnet": "ResNet", "cnn": "CNN", "cnnlstm": "CNN-LSTM"}             # names in the sweep sections
SWL = {"resnet": "ResNet-1D (LightX3ECG)", "cnn": "CNN-1D", "cnnlstm": "CNN-LSTM"}
N_BOOT = 2000
# Decision criteria, fixed before the results were read (see §1 of the report).
NI_F1, NI_AUROC = 0.01, 0.005


# ---------------------------------------------------------------- loading
def load_sweep(d, arch):
    st = optuna.load_study(study_name=f"arch500v2_{arch}", storage=f"sqlite:///{d / f'{arch}.db'}")
    rows = []
    for t in st.trials:
        ua = t.user_attrs
        kind = ("rejected" if ua.get("rejected") else "diverged" if ua.get("diverged")
                else t.state.name.lower())
        v = t.value if t.state == optuna.trial.TrialState.COMPLETE else (
            max(t.intermediate_values.values()) if t.intermediate_values else None)
        mins = ((t.datetime_complete - t.datetime_start).total_seconds() / 60
                if t.datetime_complete and t.datetime_start else 0.0)
        rows.append({"trial": t.number, "kind": kind, "val_f1": v, "params": ua.get("params"),
                     "macs": ua.get("macs"), "minutes": mins, "config": t.params,
                     "epochs_run": len(t.intermediate_values),
                     "start": t.datetime_start, "end": t.datetime_complete})
    imp_p = d / f"{arch}_importance.json"
    starts = [r["start"] for r in rows if r["start"]]; ends = [r["end"] for r in rows if r["end"]]
    return {"rows": rows, "best": json.load(open(d / f"{arch}_best.json")),
            "importance": json.load(open(imp_p)) if imp_p.exists() else {},
            "gpu_hours": sum(r["minutes"] for r in rows) / 60,
            "wall_hours": (max(ends) - min(starts)).total_seconds() / 3600 if ends else 0.0,
            "span": (min(starts).strftime("%Y-%m-%d %H:%M"), max(ends).strftime("%Y-%m-%d %H:%M")) if ends else ("", "")}


def load_final(d, arch):
    lab = np.load(d / arch / "labels.npz")
    seeds = [np.load(p) for p in sorted((d / arch).glob("probs_seed*.npz"))]
    hists = [json.load(open(p)) for p in sorted((d / arch).glob("history_seed*.json"))]
    return lab["y_val"], lab["y_test"], seeds, hists


def macro_f1_fixed(p, y, th):
    pr = p > th
    tp = (pr & (y > 0.5)).sum(0); den = pr.sum(0) + (y > 0.5).sum(0)
    return float(np.mean(2 * tp / np.maximum(den, 1)))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default="sweeps"); ap.add_argument("--final", default="final")
    ap.add_argument("--bench", default="bench"); ap.add_argument("--md", default="REPORT.md")
    ap.add_argument("--figs", default="figs"); ap.add_argument("--final_dep", default="final_deployed")
    a = ap.parse_args()
    figs = OUT_ROOT / a.figs; figs.mkdir(exist_ok=True)

    R = {"sweeps": {}, "final": {}, "bootstrap": {}, "criteria": {"ni_f1": NI_F1, "ni_auroc": NI_AUROC}}
    probs, hist = {}, {}
    finals = [(arch, OUT_ROOT / a.final, arch) for arch in ARCHS]
    if (OUT_ROOT / a.final_dep / "resnet" / "labels.npz").exists():
        finals.append((DEP, OUT_ROOT / a.final_dep, "resnet"))
    for arch in ARCHS:
        R["sweeps"][arch] = load_sweep(OUT_ROOT / a.sweeps, arch)
    for arch, fdir, sub in finals:
        y_val, y_test, seeds, hists = load_final(fdir, sub)
        hist[arch] = hists
        per = []
        for z in seeds:
            th = tune_thresholds(z["val_probs"], y_val)
            m = compute_metrics(z["test_probs"], y_test, th)
            per.append({"f1_macro": m["f1_macro"], "auroc_macro": m["auroc_macro"],
                        "ap_macro": m["ap_macro"], "fmax_macro": m["fmax_macro"],
                        "brier": m["brier_score"], "best_epoch": int(z["best_epoch"]) + 1,
                        "best_val_f1": float(z["best_val_f1"]),
                        "minutes": float(z["minutes"]), "per_class": m["per_class"], "th": th})
        vp = np.mean([z["val_probs"] for z in seeds], 0); tp = np.mean([z["test_probs"] for z in seeds], 0)
        ens = compute_metrics(tp, y_test, tune_thresholds(vp, y_val))
        f = lambda k: [s[k] for s in per]
        sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        R["final"][arch] = {
            "n_seeds": len(per), "per_seed": [{k: v for k, v in s.items() if k != "th"} for s in per],
            "f1_mean": float(np.mean(f("f1_macro"))), "f1_sd": sd(f("f1_macro")),
            "auroc_mean": float(np.mean(f("auroc_macro"))), "auroc_sd": sd(f("auroc_macro")),
            "ap_mean": float(np.mean(f("ap_macro"))), "fmax_mean": float(np.mean(f("fmax_macro"))),
            "brier_mean": float(np.mean(f("brier"))),
            "ensemble": {k: ens[k] for k in ("f1_macro", "auroc_macro", "ap_macro", "fmax_macro")},
            "per_class_f1_mean": {c: float(np.mean([s["per_class"][c]["f1"] for s in per])) for c in CLASS_ORDER},
            "per_class_auroc_mean": {c: float(np.mean([s["per_class"][c]["auroc"] for s in per])) for c in CLASS_ORDER},
            "training": training_summary(hists),
        }
        probs[arch] = [(z["test_probs"], s["th"]) for z, s in zip(seeds, per)]

    # paired bootstrap over test records: resnet minus other, seed-mean single-model metric
    rng = np.random.default_rng(0)
    n = len(y_test)
    idxs = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    def stat(arch, ix):
        y = y_test[ix]
        return (np.mean([macro_f1_fixed(p[ix], y, th) for p, th in probs[arch]]),
                np.mean([roc_auc_score(y, p[ix], average="macro") for p, th in probs[arch]]))
    boot = {arch: np.array([stat(arch, ix) for ix in idxs]) for arch in probs}
    refs = [r for r in REFS if r in probs]
    pairs = [(ref, o) for ref in refs for o in ("cnn", "cnnlstm")]
    if len(refs) == 2:
        pairs.append(("resnet_dep", "resnet"))      # does the ResNet sweep beat the deployed recipe?
    for ref, o in pairs:
        d = boot[ref] - boot[o]
        R["bootstrap"].setdefault(ref, {})[o] = {
            m: {"delta": float(np.mean(d[:, j])),
                "ci95": [float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))],
                "p_resnet_better": float(np.mean(d[:, j] > 0))}
            for j, m in enumerate(("f1_macro", "auroc_macro"))}

    bench = json.load(open(OUT_ROOT / a.bench / "bench.json"))
    B = {a_: next(r for r in bench["results"] if r["arch"] == BKEY[a_]) for a_ in probs
         if any(r["arch"] == BKEY[a_] for r in bench["results"])}
    if DEP in probs and DEP not in B:
        raise SystemExit("bench.json has no resnet_deployed row - re-run arch_compare/bench.py first")
    R["cols"] = [c for c in ("resnet_dep", "resnet", "cnn", "cnnlstm") if c in probs]
    R["bench"] = bench
    R["verdict"] = verdict(R, B)
    json.dump(R, open(OUT_ROOT / "results.json", "w"), indent=2, default=str)
    make_figs(R, B, hist, figs)
    (OUT_ROOT / a.md).write_text(write_md(R, B, hist, a), encoding="utf8", newline="\n")
    print(f"wrote arch_compare/{a.md}, arch_compare/results.json, arch_compare/{a.figs}/")


def training_summary(hists):
    out = []
    for h in hists:
        f1 = np.array([e["val_f1"] for e in h]); best = int(f1.argmax())
        out.append({"epochs_run": len(h), "best_epoch": best + 1,
                    "epoch_to_95pct": int(np.argmax(f1 >= 0.95 * f1.max())) + 1,
                    "epoch_to_99pct": int(np.argmax(f1 >= 0.99 * f1.max())) + 1,
                    "sec_per_epoch": float(np.mean([e["train_sec"] for e in h])),
                    "min_to_best": float(sum(e["sec"] for e in h[:best + 1]) / 60),
                    "final_train_loss": h[-1]["train_loss"], "best_val_loss": float(min(e["val_loss"] for e in h)),
                    "val_loss_epoch_min": int(np.argmin([e["val_loss"] for e in h])) + 1,
                    "f1_last_minus_best": float(f1[-1] - f1.max())})
    return out


def verdict(R, B):
    """Apply the §1 criteria mechanically."""
    v = {}
    for ref, others in R["bootstrap"].items():
        for o, b in others.items():
            f1_lo, au_lo = b["f1_macro"]["ci95"][0], b["auroc_macro"]["ci95"][0]
            f1_hi, au_hi = b["f1_macro"]["ci95"][1], b["auroc_macro"]["ci95"][1]
            acc = ("superior" if f1_lo > 0 and au_lo > 0 else
                   "non-inferior" if f1_lo > -NI_F1 and au_lo > -NI_AUROC else
                   "inferior" if f1_hi < 0 or au_hi < 0 else "inconclusive")
            eff = {k: B[o][k] / B[ref][k] for k in ("params", "macs", "onnx_fp32_mb")}
            eff["lat_1t"] = B[o]["ort_1_thread"]["median_ms"] / B[ref]["ort_1_thread"]["median_ms"]
            eff["lat_16t"] = B[o]["ort_default_threads"]["median_ms"] / B[ref]["ort_default_threads"]["median_ms"]
            cheaper = eff["lat_1t"] > 1 and eff["onnx_fp32_mb"] > 1
            v.setdefault(ref, {})[o] = {
                "accuracy": acc, "ratios_other_over_resnet": eff, "resnet_cheaper_on_latency_and_size": cheaper,
                "resnet_justified": acc in ("superior", "non-inferior") and (cheaper or acc == "superior")}
    return v


# ---------------------------------------------------------------- figures
def make_figs(R, B, hist, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "savefig.facecolor": "#fcfcfb", "legend.frameon": False})
    S, F = R["sweeps"], R["final"]

    # 1. every sweep trial: val F1 vs MACs
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for a in ARCHS:
        rows = [r for r in S[a]["rows"] if r["val_f1"] is not None and r["kind"] in ("complete", "pruned")]
        for kind, fill in (("complete", True), ("pruned", False)):
            rr = [r for r in rows if r["kind"] == kind]
            if rr:
                ax.scatter([r["macs"] / 1e6 for r in rr], [r["val_f1"] for r in rr], s=34, marker=MARK[a],
                           facecolors=COLOR[a] if fill else "none", edgecolors="#fcfcfb" if fill else COLOR[a],
                           linewidths=0.8 if fill else 1.1, zorder=3,
                           label=(f"{SW[a]}, complete (best {S[a]['best']['val_f1']:.3f})" if fill
                                  else f"{SW[a]}, pruned (best epoch)"))
    ax.set_xscale("log"); ax.set_xlabel("MACs per inference (millions, log scale)")
    ax.set_ylabel("Validation macro-F1 (fold 9)")
    ax.set_title("Sweep landscape: every trial, accuracy vs compute", loc="left", fontsize=11)
    fig.legend(fontsize=8, ncol=3, loc="lower center"); fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(figs / "sweep_f1_vs_macs.png", dpi=200); plt.close(fig)

    # 2. sweep convergence: best-so-far vs trial number
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for a in ARCHS:
        rows = sorted([r for r in S[a]["rows"] if r["kind"] == "complete"], key=lambda r: r["trial"])
        if not rows: continue
        x = [r["trial"] for r in rows]; y = np.maximum.accumulate([r["val_f1"] for r in rows])
        ax.step(x, y, where="post", color=COLOR[a], lw=2, label=SW[a])
        ax.annotate(f"{SW[a]} {y[-1]:.4f}", (x[-1], y[-1]), xytext=(4, 3), textcoords="offset points",
                    fontsize=8.5, color="#0b0b0b")
    ax.set_xlabel("Trial number"); ax.set_ylabel("Best validation macro-F1 so far")
    ax.set_title("Sweep convergence", loc="left", fontsize=11); ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(figs / "sweep_convergence.png", dpi=200); plt.close(fig)

    # 3. training curves of the final (best-config) models, all seeds
    keys = [("train_loss", "Training loss (each arch's own objective)"), ("val_loss", "Validation BCE (unweighted)"),
            ("val_f1", "Validation macro-F1"), ("val_auroc", "Validation macro-AUROC")]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6))
    C = R["cols"]
    for ax, (k, t) in zip(axs.flat, keys):
        for a in C:
            for i, h in enumerate(hist[a]):
                ax.plot([e["epoch"] + 1 for e in h], [e[k] for e in h], color=COLOR[a], ls=LS[a],
                        lw=2 if i == 0 else 1, alpha=1 if i == 0 else 0.45,
                        label=SHORT[a] if i == 0 else None)
        ax.set_title(t, loc="left", fontsize=10); ax.set_xlabel("Epoch")
    axs[0, 0].legend(fontsize=9)
    fig.suptitle("Training of the final configurations (seed 0 bold, seeds 1–2 thin)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(figs / "final_training_curves.png", dpi=200); plt.close(fig)

    # 4. accuracy vs latency
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.9))
    for ax, (mk, ml) in zip(axs, (("f1", "Test macro-F1"), ("auroc", "Test macro-AUROC"))):
        for a in C:
            x = B[a]["ort_1_thread"]["median_ms"]
            ax.errorbar(x, F[a][f"{mk}_mean"], yerr=F[a][f"{mk}_sd"], fmt=MARK[a], ms=8, color=COLOR[a],
                        mfc="#fcfcfb" if a in HOLLOW else COLOR[a], mec=COLOR[a] if a in HOLLOW else "#fcfcfb",
                        mew=1.6 if a in HOLLOW else 1, capsize=3, lw=1.2, zorder=3)
            ax.annotate(SHORT[a], (x, F[a][f"{mk}_mean"]), xytext=(7, -3), textcoords="offset points", fontsize=9)
        ax.set_xlabel("CPU latency, 1 thread, batch 1 (ms, median)"); ax.set_ylabel(ml)
        ax.set_xlim(0, max(B[a]["ort_1_thread"]["median_ms"] for a in C) * 1.35)
    axs[0].set_title("Accuracy vs latency (3 seeds, mean ± sd)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(figs / "final_accuracy_vs_latency.png", dpi=200); plt.close(fig)

    # 5. per-class F1
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    w = 0.8 / len(C); x = np.arange(len(CLASS_ORDER))
    for i, a in enumerate(C):
        ax.bar(x + (i - (len(C) - 1) / 2) * w, [F[a]["per_class_f1_mean"][c] for c in CLASS_ORDER], w - 0.02,
               color="#fcfcfb" if a in HOLLOW else COLOR[a], edgecolor=COLOR[a], linewidth=1.4 if a in HOLLOW else 0,
               hatch="////" if a in HOLLOW else None, label=SHORT[a], zorder=3)
    ax.set_xticks(x, CLASS_ORDER); ax.set_ylabel("Test F1 (mean of 3 seeds)"); ax.set_ylim(0.3, 0.95)
    ax.grid(axis="x", visible=False); ax.legend(ncol=2, fontsize=9, loc="upper right")
    ax.set_title("Per-class test F1", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(figs / "final_per_class_f1.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- markdown
def space_rows():
    """Describe the search spaces by sampling nothing: introspect via a recording trial."""
    class Rec:
        def __init__(self): self.d = {}
        def suggest_float(self, n, lo, hi, log=False): self.d[n] = f"{lo:g} – {hi:g}{' (log)' if log else ''}"; return lo
        def suggest_int(self, n, lo, hi): self.d[n] = f"{lo} – {hi} (int)"; return lo
        def suggest_categorical(self, n, c): self.d[n] = ", ".join(str(x) for x in c); return c[0]
    sh = Rec(); shared_space(sh)
    ar = {}
    for a in ARCHS:
        r = Rec(); arch_space(a, r); ar[a] = r.d
    return sh.d, ar


def fmt_cfg(c, keys):
    return ", ".join(f"{k}={c[k]:.4g}" if isinstance(c.get(k), float) else f"{k}={c.get(k)}" for k in keys if k in c)


def write_md(R, B, hist, args):
    S, F, BS, V, C = R["sweeps"], R["final"], R["bootstrap"], R["verdict"], R["cols"]
    L = []; w = L.append
    refs = [r for r in REFS if r in BS]
    has_dep = DEP in C

    w("# Architecture comparison: ResNet-1D, CNN-1D and CNN-LSTM at 500 Hz\n")
    w("**Question.** The published model is a ResNet (LightX3ECG). How do its accuracy and cost compare with two other "
      "common families for ECG classification, a plain CNN and a CNN-LSTM hybrid, when all three get the same data, the "
      "same training pipeline and an equally large hyperparameter search?\n")
    w("Generated by `python arch_compare/report.py`. The numbers are computed from the committed sweep databases, "
      "predictions and benchmark file. *Deployed design* means the network that runs on the Jetson, in its 500 Hz "
      "configuration (15-tap kernels, stem stride and pooling of 2). The model on the Jetson itself runs at 100 Hz.\n")

    # ---- verdict up front
    w("## Summary\n")
    for ref in refs:
        w(f"**{LABEL[ref]}** ({B[ref]['params']:,} parameters, {B[ref]['macs']/1e6:.0f} M MACs, "
          f"{B[ref]['ort_1_thread']['median_ms']:.2f} ms 1-thread; test macro-F1 {F[ref]['f1_mean']:.4f}, "
          f"macro-AUROC {F[ref]['auroc_mean']:.4f})\n")
        for o in ("cnn", "cnnlstm"):
            b, v = BS[ref][o], V[ref][o]; r = v["ratios_other_over_resnet"]
            w(f"* **vs {LABEL[o]}: accuracy {v['accuracy']}** — Δ macro-F1 {b['f1_macro']['delta']:+.4f} "
              f"[{b['f1_macro']['ci95'][0]:+.4f}, {b['f1_macro']['ci95'][1]:+.4f}], Δ macro-AUROC "
              f"{b['auroc_macro']['delta']:+.4f} [{b['auroc_macro']['ci95'][0]:+.4f}, {b['auroc_macro']['ci95'][1]:+.4f}] "
              f"(ResNet − {SHORT[o]}, 95% paired bootstrap). The {SHORT[o]} is **{r['params']:.2f}×** the parameters, "
              f"**{r['macs']:.2f}×** the MACs, **{r['onnx_fp32_mb']:.2f}×** the ONNX size and **{r['lat_1t']:.2f}×** the "
              f"1-thread latency of this ResNet. Criteria for choosing the ResNet met: "
              f"**{'YES' if v['resnet_justified'] else 'NO'}**.")
        w("")
    if has_dep:
        b = BS[DEP]["resnet"]
        w(f"*Deployed design vs ResNet sweep best:* Δ macro-F1 {b['f1_macro']['delta']:+.4f} "
          f"[{b['f1_macro']['ci95'][0]:+.4f}, {b['f1_macro']['ci95'][1]:+.4f}], Δ macro-AUROC "
          f"{b['auroc_macro']['delta']:+.4f} [{b['auroc_macro']['ci95'][0]:+.4f}, {b['auroc_macro']['ci95'][1]:+.4f}] "
          f"(deployed − sweep best). The sweep best takes "
          f"{B['resnet']['ort_1_thread']['median_ms'] / B[DEP]['ort_1_thread']['median_ms']:.1f}× the 1-thread latency.\n")
        dl = {o: B[o]["ort_1_thread"]["median_ms"] / B[DEP]["ort_1_thread"]["median_ms"] for o in ("cnn", "cnnlstm")}
        dm = {o: B[o]["macs"] / B[DEP]["macs"] for o in ("cnn", "cnnlstm")}
        df = {o: F[DEP]["f1_mean"] - F[o]["f1_mean"] for o in ("cnn", "cnnlstm")}
        w(f"**In short:** against the best of 80 trials of each alternative, the deployed design's test "
          f"macro-F1 differs by {df['cnn']:+.3f} (vs CNN) and {df['cnnlstm']:+.3f} (vs CNN-LSTM), while each "
          f"alternative takes {dl['cnn']:.1f}× / {dl['cnnlstm']:.1f}× its 1-thread CPU latency and "
          f"{dm['cnn']:.1f}× / {dm['cnnlstm']:.1f}× its MACs.\n")
    w("Ratios above 1× mean the alternative is bigger or slower than the ResNet. The criteria are defined in §1.\n")

    # ---- criteria
    w("## 1 · Comparison criteria (fixed before results were read)\n")
    w("| criterion | metric | how it is measured |")
    w("|---|---|---|")
    w("| Accuracy (primary) | **test macro-F1** | fold 10 (n = 2163), per-class thresholds tuned on fold 9 (plateau-median rule), single model, mean ± sd over 3 seeds |")
    w("| Accuracy (primary) | **test macro-AUROC** | threshold-free; same seeds |")
    w("| Accuracy (supporting) | macro-AP, Fmax, per-class F1/AUROC, 3-seed ensemble | as above |")
    w("| Significance | Δ = ResNet − other | paired bootstrap over test records, 2000 resamples, seed-mean metric, thresholds held fixed |")
    w("| Size | **parameters**, ONNX FP32 file, INT8 weight bytes | counted / measured on the exported graph |")
    w("| Compute | MACs per 10 s inference | Conv1d + Linear + LSTM multiply-accumulates |")
    w("| **Latency** | median and p95, batch 1 | ONNX Runtime CPU, 1 thread (embedded proxy) and default threading (all cores); 50 warm-up + 1000 timed on real test records |")
    w("| Training cost | min/epoch, epochs-to-best, GPU-hours of sweep | logged |")
    w("")
    w(f"**Decision rule.** The ResNet choice is *justified* against an alternative if its accuracy is **superior** "
      f"(both Δ 95% CIs above 0) or **non-inferior** (lower CI bound above −{NI_F1} macro-F1 and above −{NI_AUROC} "
      f"macro-AUROC) **and** it is cheaper on both 1-thread latency and model size. For scale, {NI_F1} macro-F1 is "
      "about 12× the change seen when an earlier 500 Hz LightX3ECG ensemble was retrained with the same seeds (0.0008).\n")
    if has_dep:
        w("**Two ResNet references (the second was added after the first report was read).** The criteria above were "
          "fixed for the ResNet *sweep best*. That configuration turned out to be a wider variant (width 1.5, no stem "
          "pooling) of the deployed design, so it does not answer whether the deployed design was a good choice. The "
          "deployed design was therefore retrained with the same three seeds and pipeline, using the recipe of ResNet "
          "sweep trial 0, and is reported as a second reference. The rule, margins and bootstrap are unchanged.\n")
        w("That recipe is the one behind `results/final_500hz/`, except that its shift, noise, time-mask and lead-drop "
          f"probabilities are 1.2× higher ({TRIAL0_RECIPE['p_shift']:.3f}/{TRIAL0_RECIPE['p_noise']:.3f}/"
          f"{TRIAL0_RECIPE['p_time_mask']:.3f}/{TRIAL0_RECIPE['p_lead_drop']:.3f} against {DEFAULTS['p_shift']:.3f}/"
          f"{DEFAULTS['p_noise']:.3f}/{DEFAULTS['p_time_mask']:.3f}/{DEFAULTS['p_lead_drop']:.3f}).\n")

    # ---- architectures
    w("## 2 · The three architectures\n")
    w("| | ResNet-1D (LightX3ECG) | CNN-1D | CNN-LSTM |")
    w("|---|---|---|---|")
    w("| lead handling | three separate per-lead backbones, fused by learned lead-wise attention | 3 leads as input channels of one network | 3 leads as input channels |")
    w("| feature extractor | stem conv → 3 SE-residual blocks (depthwise-separable convs, squeeze-excitation, 1×1 projection shortcut), stride 2 each | stem conv → N blocks of 1–3 × (Conv-BN-ReLU), max-pool 2, dropout; **no skip connections** | stem conv → N × (Conv-BN-ReLU, max-pool 2, dropout) |")
    w("| sequence model | none (global average pool) | none (global avg + max pool) | **bidirectional LSTM** over the downsampled sequence, mean + max pool over time |")
    w("| head | dropout → linear (5 sigmoids) | dropout → linear | dropout → linear |")
    w("| code | `LightX3ECG` in [`models.py`](models.py), the network of `train_lightx3ecg.ipynb` plus the searched `width` and `stem_kernel` | `PlainCNN1D` | `CNNLSTM` |")
    w("")

    # ---- pipeline
    w("## 3 · Shared pipeline (identical for all three)\n")
    w("* Data: PTB-XL v1.0.1, 21,430 records with ≥1 diagnostic superclass, leads I, II, V1, **500 Hz, 5000 samples**, "
      "zero-phase Butterworth-4 band-pass 0.5–45 Hz (`prepare_data.py`, set `500hz_3lead`).\n"
      "* Splits: official `strat_fold` — train 1–8 (17,111), val 9 (2,156), test 10 (2,163); patient-disjoint.\n"
      "* Normalisation: global per-lead mean/std from train folds only, clip ±20 SD.\n"
      "* Training loop: `train_model` in [`common.py`](common.py) — warm-up + cosine LR, "
      "optional EMA shadow (evaluated and checkpointed), gradient clipping, early stopping on val macro-F1 "
      "(patience 10), 25 epochs, augmentation applied on-device and never in-place.\n"
      "* Evaluation: per-class plateau-median thresholds on validation, 5-shift TTA (±2%, ±1%, 0) for final test numbers.\n"
      "* Hardware: AMD RX 9070 XT via DirectML (training), Ryzen 7 7800X3D (latency).\n")

    # ---- sweep protocol
    sh, ar = space_rows()
    w("## 4 · Hyperparameter sweeps\n")
    w("### 4.1 Protocol\n")
    w(f"* Each trial runs in a fresh Python process (torch-directml never returns host memory, so a "
      f"long-lived process ratchets up); the TPE sampler is re-seeded 42 + number of stored trials in each "
      f"process, which keeps the sequence reproducible without repeating random draws.\n"
      f"* Optuna TPE (multivariate, **20 random start-up trials**) + MedianPruner (10 start-up trials, 10 "
      f"warm-up epochs, checked every 2 epochs); **80 counted trials per architecture**; objective = best validation "
      f"macro-F1 over 25 epochs; init seed 1337 every trial (compares settings, not luck).\n"
      f"* The **same 18 training-recipe dimensions with the same ranges** for every architecture, plus each "
      f"architecture's own structural dimensions.\n"
      f"* **Trial 0 of every study is a known-good recipe** (see §1) on a mid-size instance of that architecture, so no "
      f"search starts cold. For the ResNet, that instance is the deployed design.\n"
      f"* Configurations above **{MAX_GMACS:g} GMAC** per inference, about {MAX_GMACS * 1e3 / 90.6:.0f}× the deployed 100 Hz "
      f"model, are rejected before training and do not count toward the 80. Trials whose validation outputs go "
      f"non-finite are recorded as *diverged* and pruned.\n"
      f"* The three studies ran concurrently on one GPU, so wall-clock per epoch is shared-GPU time.\n"
      f"* Trials whose process died are recorded as *failed* and do not count toward the 80: one per study when the "
      f"machine restarted, plus one large ResNet configuration that ran out of GPU memory.\n")
    w("### 4.2 Search space — shared training recipe (all architectures)\n")
    w("| parameter | range / choices | trial 0 |"); w("|---|---|---|")
    for k, v in sh.items():
        w(f"| `{k}` | {v} | {TRIAL0_RECIPE.get(k)} |")
    w("")
    w("Fixed: shift ≤5% of window, amplitude jitter ±8%, noise σ 0.05, time-mask 10% of window; epochs 25, patience 10. "
      "`pos_weight = ((N − n_c)/n_c) ** pos_weight_power`; `bce` ignores it, `bce_pw`/`focal*` use it; "
      "`ema_decay = 0` means no EMA.\n")
    w("### 4.3 Search space — architecture-specific\n")
    for a in ARCHS:
        w(f"**{SWL[a]}** (trial 0: `{json.dumps(SEED_ARCH[a])}`)\n")
        w("| parameter | range / choices |"); w("|---|---|")
        for k, v in ar[a].items():
            w(f"| `{k}` | {v} |")
        if a == "cnnlstm":
            w("| *(frontend → stem_stride, n_conv)* | " + ", ".join(f"{k} → {v}" for k, v in LSTM_FRONTENDS.items()) + " |")
        w("")
    w("### 4.4 Sweep results\n")
    w("| arch | counted | complete | pruned | diverged | rejected (> cap, not counted) | failed (not counted) | GPU-hours | wall span | best val macro-F1 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for a in ARCHS:
        rows = S[a]["rows"]; c = lambda k: sum(r["kind"] == k for r in rows)
        w(f"| {SW[a]} | {c('complete') + c('pruned') + c('diverged')} | {c('complete')} | {c('pruned')} | "
          f"{c('diverged')} | {c('rejected')} | {c('fail')} | {S[a]['gpu_hours']:.1f} | {S[a]['span'][0]} → {S[a]['span'][1]} | "
          f"**{S[a]['best']['val_f1']:.4f}** (t{S[a]['best']['trial']}) |")
    w("")
    w(f"![sweep convergence]({args.figs}/sweep_convergence.png)\n")
    w(f"![sweep landscape]({args.figs}/sweep_f1_vs_macs.png)\n")
    t0 = {a: next((r for r in S[a]["rows"] if r["trial"] == 0), None) for a in ARCHS}
    w("**Gain from sweeping** (best trial vs trial 0): " + "; ".join(
        f"{SW[a]} {t0[a]['val_f1']:.4f} → {S[a]['best']['val_f1']:.4f} ({S[a]['best']['val_f1'] - t0[a]['val_f1']:+.4f})"
        for a in ARCHS if t0[a] and t0[a]["val_f1"] is not None) + ".\n")
    w("### 4.5 Hyperparameter importance (fANOVA, top 8)\n")
    w("| rank | " + " | ".join(SW[a] for a in ARCHS) + " |"); w("|---|" + "---|" * len(ARCHS))
    imps = {a: list(S[a]["importance"].items())[:8] for a in ARCHS}
    for i in range(8):
        w(f"| {i+1} | " + " | ".join(f"`{imps[a][i][0]}` {imps[a][i][1]:.3f}" if i < len(imps[a]) else "" for a in ARCHS) + " |")
    w("")
    w("### 4.6 Top 10 completed trials per architecture\n")
    common_keys = ["lr", "batch_size", "loss", "ema_decay", "mixup_alpha", "classifier_dropout"]
    akeys = {"resnet": ["kernel_size", "stem_kernel", "stem_stride", "stem_pool", "width"],
             "cnn": ["n_blocks", "convs_per_block", "base_width", "max_width", "kernel_size", "stem_stride"],
             "cnnlstm": ["frontend", "base_width", "kernel_size", "lstm_hidden", "lstm_layers"]}
    for a in ARCHS:
        w(f"**{SWL[a]}**\n")
        w("| rank | trial | val F1 | params | MACs | architecture | recipe |"); w("|---|---|---|---|---|---|---|")
        top = sorted([r for r in S[a]["rows"] if r["kind"] == "complete"], key=lambda r: -r["val_f1"])[:10]
        for i, r in enumerate(top, 1):
            w(f"| {i} | t{r['trial']} | {r['val_f1']:.4f} | {r['params']:,} | {r['macs']/1e6:.0f} M | "
              f"{fmt_cfg(r['config'], akeys[a])} | {fmt_cfg(r['config'], common_keys)} |")
        w("")
        w(f"Winning configuration (t{S[a]['best']['trial']}), full:\n\n```json\n{json.dumps(S[a]['best']['params'], indent=1)}\n```\n")
    boundary = []
    for a in ARCHS:
        c = S[a]["best"]["params"]
        for k, v in {**sh, **ar[a]}.items():
            if k in c and "–" in v and "(int)" not in v:
                lo, hi = [float(s.split()[0]) for s in v.replace(" (log)", "").split(" – ")]
                if abs(float(c[k]) - lo) < 0.03 * (hi - lo) or abs(float(c[k]) - hi) < 0.03 * (hi - lo):
                    boundary.append(f"{SW[a]} `{k}`={c[k]:.3g}")
    w("**Boundary check:** " + (", ".join(boundary) + " sit within 3% of a range edge — the optimum may lie outside the searched range."
                                 if boundary else "no winning continuous parameter sits within 3% of a range edge.") + "\n")

    # ---- training of the best models
    w("## 5 · Training of the best configuration of each architecture\n")
    w("Each winning configuration was retrained from scratch with three pure seeds (1337, 2337, 3337; no per-seed "
      "structural variants, so the spread is seed noise only)"
      + (", and so was the deployed design (dashed / hollow in the figures)" if has_dep else "")
      + ".\n")
    w(f"![training curves]({args.figs}/final_training_curves.png)\n")
    w("| | " + " | ".join(SHORT[a] for a in C) + " |"); w("|---|" + "---|" * len(C))
    T = {a: F[a]["training"] for a in C}
    mean = lambda a, k: np.mean([t[k] for t in T[a]])
    for lbl, k, fm in [("epochs run (mean)", "epochs_run", "{:.1f}"), ("best epoch (mean)", "best_epoch", "{:.1f}"),
                       ("epoch reaching 95% of best val F1", "epoch_to_95pct", "{:.1f}"),
                       ("epoch reaching 99% of best val F1", "epoch_to_99pct", "{:.1f}"),
                       ("GPU seconds per epoch (training only)", "sec_per_epoch", "{:.0f}"),
                       ("minutes to best epoch", "min_to_best", "{:.1f}"),
                       ("epoch of minimum val loss", "val_loss_epoch_min", "{:.1f}"),
                       ("final-epoch val F1 − best val F1", "f1_last_minus_best", "{:+.4f}")]:
        w(f"| {lbl} | " + " | ".join(fm.format(mean(a, k)) for a in C) + " |")
    w(f"| best val macro-F1 (mean ± sd) | " + " | ".join(
        f"{np.mean([s['best_val_f1'] for s in F[a]['per_seed']]):.4f} ± {np.std([s['best_val_f1'] for s in F[a]['per_seed']], ddof=1) if len(F[a]['per_seed'])>1 else 0:.4f}"
        for a in C) + " |")
    w("")
    w("*Training loss is each model's own objective (loss type, smoothing and mixup differ by winning recipe), so compare "
      "its shape, not its level. Validation BCE is unweighted and comparable across architectures.*\n")
    w("### 5.1 Per-epoch history, seed 0\n")
    for a in C:
        if not hist[a]: continue
        w(f"**{LABEL[a]}**\n")
        w("| ep | train loss | val BCE | val F1 | val AUROC | lr | s |"); w("|---|---|---|---|---|---|---|")
        h = hist[a][0]; best = int(np.argmax([e["val_f1"] for e in h]))
        for e in h:
            star = " **★**" if e["epoch"] == best else ""
            w(f"| {e['epoch']+1} | {e['train_loss']:.4f} | {e['val_loss']:.4f} | {e['val_f1']:.4f}{star} | "
              f"{e['val_auroc']:.4f} | {e['lr']:.2e} | {e['sec']:.0f} |")
        w("")

    # ---- test results
    w("## 6 · Test-set accuracy (fold 10, n = 2163, 5-shift TTA)\n")
    w("| | " + " | ".join(LABEL[a] for a in C) + " |"); w("|---|" + "---|" * len(C))
    for lbl, fn in [("**macro-F1**, single model, mean ± sd", lambda a: f"**{F[a]['f1_mean']:.4f} ± {F[a]['f1_sd']:.4f}**"),
                    ("**macro-AUROC**, mean ± sd", lambda a: f"**{F[a]['auroc_mean']:.4f} ± {F[a]['auroc_sd']:.4f}**"),
                    ("macro-AP (mean)", lambda a: f"{F[a]['ap_mean']:.4f}"),
                    ("Fmax, macro (mean)", lambda a: f"{F[a]['fmax_mean']:.4f}"),
                    ("Brier (mean, lower better)", lambda a: f"{F[a]['brier_mean']:.4f}"),
                    ("3-seed ensemble macro-F1", lambda a: f"{F[a]['ensemble']['f1_macro']:.4f}"),
                    ("3-seed ensemble macro-AUROC", lambda a: f"{F[a]['ensemble']['auroc_macro']:.4f}")]:
        w(f"| {lbl} | " + " | ".join(fn(a) for a in C) + " |")
    w("")
    w("**Per class (mean of 3 seeds)**\n")
    w("| class | " + " | ".join(f"{SHORT[a]} F1" for a in C) + " | " + " | ".join(f"{SHORT[a]} AUROC" for a in C) + " |")
    w("|---|" + "---|" * (2 * len(C)))
    for c in CLASS_ORDER:
        w(f"| {c} | " + " | ".join(f"{F[a]['per_class_f1_mean'][c]:.4f}" for a in C) + " | "
          + " | ".join(f"{F[a]['per_class_auroc_mean'][c]:.4f}" for a in C) + " |")
    w("")
    w(f"![per-class F1]({args.figs}/final_per_class_f1.png)\n")
    w("**Per seed**\n")
    w("| arch | seed | best epoch | val F1 | test macro-F1 | test macro-AUROC | test macro-AP | train min |")
    w("|---|---|---|---|---|---|---|---|")
    for a in C:
        for k, s in enumerate(F[a]["per_seed"]):
            w(f"| {SHORT[a]} | {k} | {s['best_epoch']} | {s['best_val_f1']:.4f} | {s['f1_macro']:.4f} | "
              f"{s['auroc_macro']:.4f} | {s['ap_macro']:.4f} | {s['minutes']:.1f} |")
    w("")

    # ---- efficiency
    env = R["bench"]["env"]
    w("## 7 · Size and latency\n")
    w(f"Host: {env['cpu']}, ONNX Runtime {env['onnxruntime']}, torch {env['torch']}; batch 1, {env['warmup']} warm-up, "
      f"{env['timed_ort']} timed ONNX passes over real test records. **These are not Jetson measurements.** The 1-thread row is the "
      "closer proxy for an embedded core, and only the ordering should be read from it.\n")
    cols = C
    nm = LABEL
    w("| | " + " | ".join(nm[c] for c in cols) + " |"); w("|---|" + "---|" * len(cols))
    for lbl, fn in [("**parameters**", lambda c: f"**{B[c]['params']:,}**"),
                    ("MACs / inference", lambda c: f"{B[c]['macs']/1e6:.1f} M"),
                    ("**ONNX FP32 file**", lambda c: f"**{B[c]['onnx_fp32_mb']:.2f} MB**"),
                    ("weights at INT8", lambda c: f"{B[c]['weights_int8_mb']:.2f} MB"),
                    ("**latency, 1 thread** median / p95", lambda c: f"**{B[c]['ort_1_thread']['median_ms']:.2f}** / {B[c]['ort_1_thread']['p95_ms']:.2f} ms"),
                    ("latency, default threads median / p95", lambda c: f"{B[c]['ort_default_threads']['median_ms']:.2f} / {B[c]['ort_default_threads']['p95_ms']:.2f} ms"),
                    ("PyTorch eager CPU median", lambda c: f"{B[c]['torch_eager']['median_ms']:.2f} ms"),
                    ("largest logit difference, ONNX vs PyTorch", lambda c: f"{B[c]['onnx_max_abs_diff']:.1e}")]:
        w(f"| {lbl} | " + " | ".join(fn(c) for c in cols) + " |")
    w("")
    w(f"![accuracy vs latency]({args.figs}/final_accuracy_vs_latency.png)\n")

    # ---- head to head
    w("## 8 · ResNet head-to-head\n")
    w("Δ = ResNet − other (positive favours the ResNet). Ratios = other ÷ ResNet (above 1× the alternative is bigger/slower).\n")
    w("| ResNet | vs | Δ macro-F1 [95% CI] | P(ResNet better) | Δ macro-AUROC [95% CI] | P(ResNet better) | accuracy verdict | params | MACs | ONNX | latency 1 thr | latency default thr | ResNet justified |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ref, o in [(ref, o) for ref in refs for o in BS[ref]]:
        b, v = BS[ref][o], V[ref][o]; r = v["ratios_other_over_resnet"]
        w(f"| {SHORT[ref]} | {SHORT[o]} | {b['f1_macro']['delta']:+.4f} [{b['f1_macro']['ci95'][0]:+.4f}, {b['f1_macro']['ci95'][1]:+.4f}] | "
          f"{b['f1_macro']['p_resnet_better']:.3f} | {b['auroc_macro']['delta']:+.4f} [{b['auroc_macro']['ci95'][0]:+.4f}, "
          f"{b['auroc_macro']['ci95'][1]:+.4f}] | {b['auroc_macro']['p_resnet_better']:.3f} | {v['accuracy']} | "
          f"{r['params']:.2f}× | {r['macs']:.2f}× | {r['onnx_fp32_mb']:.2f}× | {r['lat_1t']:.2f}× | {r['lat_16t']:.2f}× | "
          f"**{'yes' if v['resnet_justified'] else 'no'}** |")
    w("")

    # ---- caveats
    w("## 9 · Limitations\n")
    w("* **500 Hz, not the deployed 100 Hz.** The comparison ran at PTB-XL's native rate. For LightX3ECG itself, the "
      "100 Hz and 500 Hz ensembles do not differ significantly (Block 7 of `train_lightx3ecg.ipynb`). Whether the ranking "
      "of the three families holds at 100 Hz was not tested.\n"
      "* **Latency is host CPU, not Jetson.** Recurrent layers are sequential and parallelise poorly on a GPU, so the "
      "CNN-LSTM may cost relatively more on a Jetson GPU. That has not been measured.\n"
      "* **LSTM training device.** torch-directml has no LSTM kernel, so during training only the CNN-LSTM's LSTM ran on the "
      "CPU, with the convolutions on the GPU. This changes training time, not the mathematics; export and latency use one "
      "device and the standard ONNX LSTM operator.\n"
      "* **Optimiser implementation.** On DirectML, Adam and AdamW ran with `capturable=True` (step counter kept on the "
      "device), because the default path leaks host memory on torch-directml.\n"
      f"* **Compute cap.** Configurations above {MAX_GMACS:g} GMAC were never trained, so the result is the best model "
      "within that budget.\n"
      "* **Search depth is equal, not exhaustive.** 80 trials per architecture with the same sampler, pruner and recipe "
      "ranges. With 23–25 dimensions, TPE is not guaranteed to find the optimum of any family.\n"
      "* **The deployed design had a head start.** Its recipe came from earlier LightX3ECG searches, so it has had more "
      "total search than 80 trials. This biases the comparison *towards* the ResNet.\n"
      "* **Seeds.** Three seeds per final model. The bootstrap interval covers test-set sampling; the seed standard "
      "deviation covers training noise.\n")

    # ---- files
    w("## 10 · Files\n")
    w("Retraining also writes checkpoints, ONNX graphs and logs. They are not in the repository.\n")
    w("| file | contents |"); w("|---|---|")
    for p, t in [("models.py", "architecture definitions, MAC counter"),
                 ("common.py", "data, normalisation, augmentation, loss, training loop, metrics"),
                 ("sweep.py", "search spaces and sweep protocol"),
                 (f"{args.sweeps}/<arch>.db", "every trial (Optuna SQLite), with per-epoch values and histories"),
                 (f"{args.sweeps}/<arch>_best.json, <arch>_importance.json", "winning configurations, fANOVA importances"),
                 (f"{args.final}/<arch>/", "validation and test probabilities, labels and per-epoch histories, 3 seeds"),
                 (f"{args.final_dep}/resnet/, sweeps_deployed/resnet_best.json", "the same for the deployed design"),
                 (f"{args.bench}/bench.json", "size and latency measurements"),
                 ("results.json", "every number in this report")]:
        w(f"| `{p}` | {t} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()

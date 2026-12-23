"""Print-style versions of the architecture-comparison figures (serif, readable in greyscale),
plus ROC and precision-recall curves and per-class confusion counts. Run report.py first.

    python arch_compare/figures.py        # writes arch_compare/figs_print/
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score

AC = Path(__file__).resolve().parent
sys.path.insert(0, str(AC))
from common import tune_thresholds, CLASS_ORDER          # noqa: E402

OUT = AC / "figs_print"; OUT.mkdir(exist_ok=True)
R = json.load(open(AC / "results.json"))
B = {r["arch"]: r for r in R["bench"]["results"]}
BK = {"resnet_dep": "resnet_deployed", "resnet": "resnet", "cnn": "cnn", "cnnlstm": "cnnlstm"}
FDIR = {"resnet_dep": AC / "final_deployed" / "resnet", "resnet": AC / "final" / "resnet",
        "cnn": AC / "final" / "cnn", "cnnlstm": AC / "final" / "cnnlstm"}
ORDER = ["resnet_dep", "resnet", "cnn", "cnnlstm"]

# palette + per-series secondary encodings
NAVY, BLUE, LIGHT, GREY, GRID = "#1f3b57", "#2e6da4", "#a9c4de", "#808080", "#eaeaea"
STY = {
    "resnet_dep": dict(c=NAVY, m="o", ls="-", fill=True, label="SE-ResNet, deployed design"),
    "resnet":     dict(c=NAVY, m="o", ls="--", fill=False, label="SE-ResNet, sweep best"),
    "cnn":        dict(c=BLUE, m="s", ls="-", fill=True, label="CNN-1D"),
    "cnnlstm":    dict(c=GREY, m="^", ls=":", fill=True, label="CNN-LSTM"),
}
SW = {"resnet": ("SE-ResNet", NAVY, "o", "-"), "cnn": ("CNN-1D", BLUE, "s", "-"), "cnnlstm": ("CNN-LSTM", GREY, "^", ":")}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 10.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#000000",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": "#000000", "ytick.color": "#000000", "legend.frameon": False, "legend.fontsize": 8.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})


def panel(ax, letter, title):
    ax.set_title(title, loc="center", pad=8)
    ax.text(-0.13, 1.06, f"({letter})", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- 1. sweeps
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
for a in ("resnet", "cnn", "cnnlstm"):
    name, col, mk, ls = SW[a]
    rows = sorted([r for r in R["sweeps"][a]["rows"] if r["kind"] == "complete"], key=lambda r: r["trial"])
    x = [r["trial"] for r in rows]; y = np.maximum.accumulate([r["val_f1"] for r in rows])
    a1.step(x, y, where="post", color=col, ls=ls, lw=1.8, label=name)
    a1.annotate(f"{y[-1]:.4f}", (x[-1], y[-1]), xytext=(3, {"resnet": 2, "cnn": 3, "cnnlstm": -9}[a]), textcoords="offset points", fontsize=8.5)
    allr = [r for r in R["sweeps"][a]["rows"] if r["val_f1"] is not None and r["kind"] in ("complete", "pruned")]
    for kind in ("pruned", "complete"):
        rr = [r for r in allr if r["kind"] == kind]
        a2.scatter([r["macs"] / 1e6 for r in rr], [r["val_f1"] for r in rr], s=18 if kind == "complete" else 14,
                   marker=mk, facecolors=col if kind == "complete" else "none", edgecolors=col if kind == "pruned" else "white",
                   linewidths=0.8 if kind == "pruned" else 0.4, zorder=3,
                   label=f"{name}" if kind == "complete" else None)
a1.set_xlabel("Trial number"); a1.set_ylabel("Best validation macro-F1 so far")
a1.set_xlim(0, 96); a1.legend(loc="center left", bbox_to_anchor=(0.0, 0.42))
panel(a1, "a", "Sweep convergence")
a2.set_xscale("log"); a2.set_xlabel("MACs per inference (millions, log scale)"); a2.set_ylabel("Validation macro-F1")
a2.set_ylim(0.615, 0.75)
hidden = sum(r["val_f1"] < 0.615 for s in R["sweeps"].values() for r in s["rows"]
             if r["val_f1"] is not None and r["kind"] in ("complete", "pruned"))
dep = next(r for r in R["sweeps"]["resnet"]["rows"] if r["trial"] == 0)
a2.scatter([dep["macs"] / 1e6], [dep["val_f1"]], s=120, facecolors="none", edgecolors="#000000", linewidths=1.1,
            zorder=4, label="deployed design (trial 0)")
panel(a2, "b", "Accuracy vs compute")
h, l = a2.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.62, 0.0), handletextpad=0.3,
           columnspacing=1.0, title="(b) filled: complete trial; hollow: pruned trial (best epoch before pruning); "
                 f"{hidden} trials below 0.615 not shown",
           title_fontsize=7.5)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2.2); fig.savefig(OUT / "ac_sweeps.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. training curves (seed mean, min-max band)
H = {a: [json.load(open(p)) for p in sorted(FDIR[a].glob("history_seed*.json"))] for a in ORDER}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.8))
for ax, key, lab in ((a1, "val_loss", "Validation BCE (unweighted)"), (a2, "val_f1", "Validation macro-F1")):
    for a in ORDER:
        s = STY[a]; n = min(len(h) for h in H[a])
        Y = np.array([[e[key] for e in h[:n]] for h in H[a]]); x = np.arange(1, n + 1)
        ax.fill_between(x, Y.min(0), Y.max(0), color=s["c"], alpha=0.12, lw=0)
        ax.plot(x, Y.mean(0), color=s["c"], ls=s["ls"], lw=1.6, label=s["label"])
    ax.set_xlabel("Epoch"); ax.set_ylabel(lab)
a1.set_ylim(0.28, 0.55); a2.set_ylim(0.64, 0.75)
panel(a1, "a", "Validation loss"); panel(a2, "b", "Validation macro-F1")
a2.legend(loc="lower right", fontsize=7.8)
fig.tight_layout(w_pad=2.2); fig.savefig(OUT / "ac_training.png"); plt.close(fig)

# ---------------------------------------------------------------- 3. accuracy vs latency
F = R["final"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.8))
for ax, mk, lab in ((a1, "f1", "Test macro-F1"), (a2, "auroc", "Test macro-AUROC")):
    for a in ORDER:
        s = STY[a]; x = B[BK[a]]["ort_1_thread"]["median_ms"]
        ax.errorbar(x, F[a][f"{mk}_mean"], yerr=F[a][f"{mk}_sd"], fmt=s["m"], ms=7, color=s["c"],
                    mfc=s["c"] if s["fill"] else "white", mec=s["c"], mew=1.3, capsize=3, lw=1.1, zorder=3)
    ax.set_xlim(0, 23); ax.set_xlabel("CPU latency, 1 thread, batch 1 (ms)"); ax.set_ylabel(lab)
lab_off = {"f1": {"resnet_dep": (7, -3), "resnet": (9, 0), "cnn": (-9, 7), "cnnlstm": (7, -10)}, "auroc": {"resnet_dep": (7, -3), "resnet": (9, 0), "cnn": (9, 4), "cnnlstm": (-9, 0)}}
short = {"resnet_dep": "SE-ResNet\n(deployed)", "resnet": "SE-ResNet\n(sweep best)", "cnn": "CNN-1D", "cnnlstm": "CNN-LSTM"}
for ax, mk in ((a1, "f1"), (a2, "auroc")):
    for a in ORDER:
        x = B[BK[a]]["ort_1_thread"]["median_ms"]; y = F[a][f"{mk}_mean"]
        dx, dy = lab_off[mk][a]
        ax.annotate(short[a], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    ha="right" if dx < 0 else "left", va="center")
a1.set_ylim(0.708, 0.734); a2.set_ylim(0.908, 0.923)
panel(a1, "a", "Macro-F1 vs latency"); panel(a2, "b", "Macro-AUROC vs latency")
fig.tight_layout(w_pad=2.2); fig.savefig(OUT / "ac_acc_latency.png"); plt.close(fig)

# ---------------------------------------------------------------- 4. per-class F1 and AUROC
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.8))
w = 0.2; x = np.arange(len(CLASS_ORDER))
for ax, key, lab, lo in ((a1, "per_class_f1_mean", "Test F1 (mean of 3 seeds)", 0.45),
                         (a2, "per_class_auroc_mean", "Test AUROC (mean of 3 seeds)", 0.85)):
    for i, a in enumerate(ORDER):
        s = STY[a]
        ax.bar(x + (i - 1.5) * w, [F[a][key][c] for c in CLASS_ORDER], w * 0.92,
               color=s["c"] if s["fill"] else "white", edgecolor=s["c"] if not s["fill"] else "#000000",
               linewidth=1.1 if not s["fill"] else 0.5, hatch="///" if not s["fill"] else None,
               label=s["label"], zorder=3)
    ax.set_xticks(x, CLASS_ORDER); ax.set_ylabel(lab); ax.set_ylim(lo, 0.88 if lo < 0.5 else 0.96); ax.grid(axis="x", visible=False)
panel(a1, "a", "Per-class F1"); panel(a2, "b", "Per-class AUROC")
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.2); fig.savefig(OUT / "ac_per_class.png"); plt.close(fig)

# ---------------------------------------------------------------- 5. ROC + PR, confusion counts
appx = {"confusion": {}, "auc": {}}
ens = {}
for a in ORDER:
    lab = np.load(FDIR[a] / "labels.npz")
    seeds = [np.load(p) for p in sorted(FDIR[a].glob("probs_seed*.npz"))]
    vp = np.mean([z["val_probs"] for z in seeds], 0); tp = np.mean([z["test_probs"] for z in seeds], 0)
    th = tune_thresholds(vp, lab["y_val"]); y = lab["y_test"]
    ens[a] = (tp, y)
    pr = tp > th
    appx["confusion"][a] = {c: {"threshold": float(th[i]),
                                "TP": int((pr[:, i] & (y[:, i] > .5)).sum()), "FP": int((pr[:, i] & (y[:, i] < .5)).sum()),
                                "FN": int((~pr[:, i] & (y[:, i] > .5)).sum()), "TN": int((~pr[:, i] & (y[:, i] < .5)).sum())}
                            for i, c in enumerate(CLASS_ORDER)}
    appx["auc"][a] = {c: {"auroc": float(roc_auc_score(y[:, i], tp[:, i])),
                          "ap": float(average_precision_score(y[:, i], tp[:, i]))} for i, c in enumerate(CLASS_ORDER)}
for kind in ("roc", "pr"):
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.3))
    for i, c in enumerate(CLASS_ORDER):
        ax = axs.flat[i]
        for a in ORDER:
            tp, y = ens[a]; s = STY[a]
            if kind == "roc":
                fx, fy, _ = roc_curve(y[:, i], tp[:, i]); val = appx["auc"][a][c]["auroc"]
            else:
                pp, rr, _ = precision_recall_curve(y[:, i], tp[:, i]); fx, fy = rr, pp; val = appx["auc"][a][c]["ap"]
            ax.plot(fx, fy, color=s["c"], ls=s["ls"], lw=1.1, label=f"{val:.3f}")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="#c6c6c6", lw=0.7, zorder=0)
        ax.set_title(c, fontsize=10); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right" if kind == "roc" else "lower left", fontsize=7, title="AUROC" if kind == "roc" else "AP",
                  title_fontsize=7, handlelength=1.6)
        ax.tick_params(labelsize=8)
        if i % 3 == 0: ax.set_ylabel("True positive rate" if kind == "roc" else "Precision", fontsize=9)
        if i >= 2: ax.set_xlabel("False positive rate" if kind == "roc" else "Recall", fontsize=9)
    leg = axs.flat[5]; leg.axis("off")
    for a in ORDER:
        s = STY[a]; leg.plot([], [], color=s["c"], ls=s["ls"], lw=1.6, label=s["label"])
    leg.legend(loc="center", fontsize=8.5, title="3-seed ensemble, test fold", title_fontsize=8.5)
    fig.tight_layout(h_pad=1.2, w_pad=1.0); fig.savefig(OUT / f"ac_{kind}.png"); plt.close(fig)

json.dump(appx, open(OUT / "per_class_counts.json", "w"), indent=1)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))

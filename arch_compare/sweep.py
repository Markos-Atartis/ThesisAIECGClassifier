# =============================================================
# Per-architecture Optuna sweep at 500 Hz.
#
#   python arch_compare/sweep.py --arch resnet  --trials 80
#   python arch_compare/sweep.py --arch cnn     --trials 80
#   python arch_compare/sweep.py --arch cnnlstm --trials 80
#
# Identical protocol for all three architectures:
#   * TPE(seed=42, multivariate, 20 random start-up trials); MedianPruner(10 start-up trials,
#     10 warm-up epochs, check every 2); 25 epochs; objective = best validation macro-F1
#     (plateau-median thresholds); init seed 1337 every trial.
#   * The SAME 18 training-recipe dimensions and ranges for every architecture: loss,
#     pos-weight power, label smoothing, mixup, optimiser, lr, weight decay, batch, warm-up,
#     grad clip, EMA (incl. off), two dropouts and the five augmentation probabilities.
#   * Plus each architecture's own structural / capacity dimensions.
#   * Trial 0 of every study is a known-good recipe (TRIAL0_RECIPE) on a mid-size instance
#     of that architecture, so no search starts cold.
#   * Configurations above MAX_GMACS are rejected before training (not deployable, and
#     they would dominate the GPU budget); rejected trials do not count toward --trials.
# SQLite-backed: interrupt and re-run the same command to resume.
# =============================================================
import argparse, json, sys, time, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message=".*aten::roll.*")
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from common import OUT_ROOT, SEED0, get_device, load_data, train_model, n_params
from models import build, count_macs

MAX_GMACS = 5.0     # about 55x the deployed 100 Hz model (0.0906 GMAC)


def shared_space(trial):
    return {
        "lr":                 trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay":       trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size":         trial.suggest_categorical("batch_size", [32, 64, 128]),
        "optimizer":          trial.suggest_categorical("optimizer", ["adamw", "adam"]),
        "warmup_epochs":      trial.suggest_int("warmup_epochs", 0, 5),
        "grad_clip":          trial.suggest_float("grad_clip", 0.0, 5.0),
        "loss":               trial.suggest_categorical("loss", ["bce", "bce_pw", "focal1", "focal2"]),
        "pos_weight_power":   trial.suggest_categorical("pos_weight_power", [0.5, 1.0]),
        "label_smoothing":    trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1]),
        "mixup_alpha":        trial.suggest_categorical("mixup_alpha", [0.0, 0.2, 0.4]),
        "ema_decay":          trial.suggest_categorical("ema_decay", [0.0, 0.995, 0.999, 0.9995]),
        "classifier_dropout": trial.suggest_float("classifier_dropout", 0.10, 0.70),
        "block_dropout":      trial.suggest_float("block_dropout", 0.0, 0.40),
        "p_shift":            trial.suggest_float("p_shift", 0.0, 0.95),
        "p_scale":            trial.suggest_float("p_scale", 0.0, 0.30),
        "p_noise":            trial.suggest_float("p_noise", 0.0, 0.70),
        "p_time_mask":        trial.suggest_float("p_time_mask", 0.0, 0.70),
        "p_lead_drop":        trial.suggest_float("p_lead_drop", 0.0, 0.30),
    }


# CNN-LSTM front-end: (stem_stride, n_conv); downsampling before the LSTM is
# stem_stride * 2**n_conv -> LSTM length 312 / 156 / 78 / 39 at 16x / 32x / 64x / 128x.
LSTM_FRONTENDS = {"ds16_ss1_n4": (1, 4), "ds16_ss2_n3": (2, 3),
                  "ds32_ss1_n5": (1, 5), "ds32_ss2_n4": (2, 4), "ds32_ss4_n3": (4, 3),
                  "ds64_ss2_n5": (2, 5), "ds64_ss4_n4": (4, 4), "ds64_ss8_n3": (8, 3),
                  "ds128_ss4_n5": (4, 5), "ds128_ss8_n4": (8, 4)}
KERNELS = [3, 5, 7, 9, 11, 15, 21, 31]
STEM_KERNELS = [7, 15, 25, 41]


def arch_space(arch, trial):
    if arch == "resnet":           # LightX3ECG; width 1.0 + stem_kernel 15 = published design
        return {"kernel_size": trial.suggest_categorical("kernel_size", KERNELS),
                "stem_kernel": trial.suggest_categorical("stem_kernel", STEM_KERNELS),
                "stem_stride": trial.suggest_categorical("stem_stride", [1, 2, 4]),
                "stem_pool":   trial.suggest_categorical("stem_pool", [1, 2]),
                "width":       trial.suggest_categorical("width", [0.5, 0.75, 1.0, 1.5])}
    if arch == "cnn":
        return {"n_blocks":        trial.suggest_int("n_blocks", 3, 8),
                "convs_per_block": trial.suggest_int("convs_per_block", 1, 3),
                "base_width":      trial.suggest_categorical("base_width", [16, 32, 64]),
                "max_width":       trial.suggest_categorical("max_width", [128, 256, 512]),
                "kernel_size":     trial.suggest_categorical("kernel_size", KERNELS),
                "stem_kernel":     trial.suggest_categorical("stem_kernel", STEM_KERNELS),
                "stem_stride":     trial.suggest_categorical("stem_stride", [1, 2, 4])}
    if arch == "cnnlstm":
        fe = trial.suggest_categorical("frontend", list(LSTM_FRONTENDS))
        ss, n = LSTM_FRONTENDS[fe]
        return {"stem_stride": ss, "n_conv": n,
                "base_width":  trial.suggest_categorical("base_width", [16, 32, 64]),
                "max_width":   trial.suggest_categorical("max_width", [128, 256]),
                "kernel_size": trial.suggest_categorical("kernel_size", KERNELS),
                "stem_kernel": trial.suggest_categorical("stem_kernel", STEM_KERNELS),
                "lstm_hidden": trial.suggest_categorical("lstm_hidden", [32, 64, 128, 256]),
                "lstm_layers": trial.suggest_int("lstm_layers", 1, 3)}
    raise ValueError(arch)


# Trial 0 per study: the recipe of the published 500 Hz reference (DEFAULTS in common.py),
# except that the shift, noise, time-mask and lead-drop probabilities are 1.2x higher.
TRIAL0_RECIPE = {"lr": 1.628864e-3, "weight_decay": 1.3211357e-3, "batch_size": 32,
                 "optimizer": "adamw", "warmup_epochs": 3, "grad_clip": 1.0, "loss": "bce_pw",
                 "pos_weight_power": 0.5, "label_smoothing": 0.0, "mixup_alpha": 0.0,
                 "ema_decay": 0.995, "classifier_dropout": 0.435635, "block_dropout": 0.058487,
                 "p_shift": 0.7154, "p_scale": 0.10, "p_noise": 0.4295, "p_time_mask": 0.4295,
                 "p_lead_drop": 0.1436}
SEED_ARCH = {
    "resnet":  {"kernel_size": 15, "stem_kernel": 15, "stem_stride": 2, "stem_pool": 2, "width": 1.0},
    "cnn":     {"n_blocks": 6, "convs_per_block": 2, "base_width": 32, "max_width": 256,
                "kernel_size": 7, "stem_kernel": 15, "stem_stride": 2},
    "cnnlstm": {"frontend": "ds32_ss2_n4", "base_width": 32, "max_width": 128, "kernel_size": 7,
                "stem_kernel": 15, "lstm_hidden": 64, "lstm_layers": 2},
}


def params_from_trial(arch, params):
    """Rebuild the full model/training dict from a stored trial's params."""
    p = dict(params)
    if arch == "cnnlstm":
        p["stem_stride"], p["n_conv"] = LSTM_FRONTENDS[p.pop("frontend")]
    return p


def counted(study):
    return [t for t in study.trials
            if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            and not t.user_attrs.get("rejected")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["resnet", "cnn", "cnnlstm"])
    ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="sweeps", help="output sub-folder (use another for smoke tests)")
    ap.add_argument("--max_new", type=int, default=0,
                    help="run at most this many trials, then exit (0 = until done). run_all.ps1 "
                         "uses 1 so every trial gets a fresh process: torch-directml never returns "
                         "host memory, so a long-lived process ratchets up across trials.")
    a = ap.parse_args()

    out = OUT_ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"{a.arch}_log.txt", "a", encoding="utf8", buffering=1)
    def log(s):
        print(s, flush=True); logf.write(s + "\n")

    device = get_device()
    t0 = time.time()
    data = load_data()
    log(f"[{a.arch}] data loaded in {time.time()-t0:.0f}s  train={len(data['X_train'])} "
        f"val={len(data['X_val'])} test={len(data['X_test'])}")

    def objective(trial):
        p = {**shared_space(trial), **arch_space(a.arch, trial)}
        m = build(a.arch, p)
        npar, macs = n_params(m), count_macs(m)
        del m
        trial.set_user_attr("params", npar); trial.set_user_attr("macs", macs)
        if macs > MAX_GMACS * 1e9:
            trial.set_user_attr("rejected", True)
            log(f"\n[{a.arch}] t{trial.number:02d} REJECTED {macs/1e9:.1f} GMACs > {MAX_GMACS}")
            raise optuna.TrialPruned()
        log(f"\n[{a.arch}] t{trial.number:02d} params={npar:,} MACs={macs/1e6:.1f}M  {json.dumps(p)}")
        hist = []
        def on_epoch(ep, f1):
            trial.report(f1, step=ep)
            if trial.should_prune():
                log(f"  t{trial.number:02d} PRUNED at epoch {ep+1}")
                raise optuna.TrialPruned()
        ts = time.time()
        try:
            _, info = train_model(lambda: build(a.arch, p), p, data, device, SEED0,
                                  epochs=a.epochs, on_epoch=on_epoch, log=log)
        except FloatingPointError as e:
            trial.set_user_attr("diverged", True)
            log(f"  t{trial.number:02d} DIVERGED ({e}) -> pruned")
            raise optuna.TrialPruned()
        h = info["history"][info["best_epoch"]]
        trial.set_user_attr("best_epoch", info["best_epoch"])
        trial.set_user_attr("val_auroc_at_best", h["val_auroc"])
        trial.set_user_attr("minutes", (time.time() - ts) / 60)
        trial.set_user_attr("history", info["history"])
        log(f"  t{trial.number:02d} DONE best val_f1={info['best_val_f1']:.4f} "
            f"(ep {info['best_epoch']+1}, auroc {h['val_auroc']:.4f}) "
            f"{(time.time()-ts)/60:.1f} min")
        return info["best_val_f1"]

    storage = f"sqlite:///{out / f'{a.arch}.db'}"
    name = f"arch500v2_{a.arch}"
    # The sampler is re-created in every process (one trial per process), so seed it by the
    # number of trials already stored: reproducible, and no repeated random start-up draws.
    n_prev = len(optuna.create_study(study_name=name, storage=storage, direction="maximize",
                                     load_if_exists=True).trials)
    study = optuna.create_study(
        study_name=name, storage=storage, direction="maximize", load_if_exists=True,
        sampler=TPESampler(seed=42 + n_prev, multivariate=True, n_startup_trials=20),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=10, interval_steps=2))
    # A trial left RUNNING by an interrupted process is marked failed so it is not counted.
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial({**TRIAL0_RECIPE, **SEED_ARCH[a.arch]})

    def stop_when_done(st, _t):
        if len(counted(st)) >= a.trials:
            st.stop()
    log(f"[{a.arch}] {len(counted(study))}/{a.trials} trials already counted")
    if len(counted(study)) < a.trials:
        study.optimize(objective, n_trials=a.max_new or 10 * a.trials, gc_after_trial=True,
                       callbacks=[stop_when_done])
    if len(counted(study)) < a.trials:
        return                                   # more to do; caller re-invokes

    best = study.best_trial
    rec = {"arch": a.arch, "trial": best.number, "val_f1": best.value,
           "params": params_from_trial(a.arch, best.params),
           "user_attrs": {k: v for k, v in best.user_attrs.items() if k != "history"}}
    json.dump(rec, open(out / f"{a.arch}_best.json", "w"), indent=2)
    log(f"\n[{a.arch}] BEST t{best.number} val_f1={best.value:.4f} -> {a.arch}_best.json")
    try:
        imp = optuna.importance.get_param_importances(study)
        json.dump(imp, open(out / f"{a.arch}_importance.json", "w"), indent=2)
        for k, v in imp.items():
            log(f"    {k:<20}{v:6.3f}")
    except Exception as e:
        log(f"  (importance unavailable: {e})")


if __name__ == "__main__":
    main()

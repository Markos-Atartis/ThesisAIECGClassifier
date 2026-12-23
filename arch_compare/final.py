# =============================================================
# Retrain each architecture's best sweep configuration with 3 seeds and evaluate on
# the held-out test fold (fold 10) with 5 test-time shifts.
#
#   python arch_compare/final.py --arch resnet
#   python arch_compare/final.py --arch resnet --src sweeps_deployed --out final_deployed
#
# Pure seed replicates (1337, 2337, 3337) with NO per-seed structural variants, so the
# spread is seed noise only and the three architectures are compared like for like.
# Per-seed probabilities are cached; re-running resumes.
# =============================================================
import argparse, json, sys, time, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message=".*aten::roll.*")
import numpy as np
from torch.utils.data import DataLoader

from common import (OUT_ROOT, SEED0, TTA_SHIFTS, get_device, load_data, train_model,
                    evaluate, ECGDataset, n_params)
from models import build, count_macs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["resnet", "cnn", "cnnlstm"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--src", default="sweeps", help="folder with <arch>_best.json")
    ap.add_argument("--out", default="final", help="output folder")
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--one", action="store_true",
                    help="train only the first uncached seed, then exit (fresh process per seed)")
    a = ap.parse_args()

    best = json.load(open(OUT_ROOT / a.src / f"{a.arch}_best.json"))
    p = best["params"]
    out = OUT_ROOT / a.out / a.arch; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf8", buffering=1)
    def log(s):
        print(s, flush=True); logf.write(s + "\n")

    m = build(a.arch, p)
    log(f"[{a.arch}] sweep t{best['trial']} val_f1={best['val_f1']:.4f}  "
        f"params={n_params(m):,}  MACs={count_macs(m)/1e6:.1f}M\n  {json.dumps(p)}")
    del m

    device = get_device()
    data = load_data()
    vl = DataLoader(ECGDataset(data["X_val"], data["y_val"]), batch_size=256)
    sl = DataLoader(ECGDataset(data["X_test"], data["y_test"]), batch_size=256)
    for k in range(a.seeds):
        seed, npz = SEED0 + 1000 * k, out / f"probs_seed{k}.npz"
        if npz.exists():
            log(f"[{a.arch}] seed{k} cached"); continue
        log(f"\n[{a.arch}] seed{k} ({seed})")
        t0 = time.time()
        ema, info = train_model(lambda: build(a.arch, p), p, data, device, seed,
                                epochs=a.epochs, ckpt=out / f"best_seed{k}.pt", log=log)
        vp, _ = evaluate(ema, vl, device, TTA_SHIFTS)
        tp, _ = evaluate(ema, sl, device, TTA_SHIFTS)
        np.savez(npz, val_probs=vp, test_probs=tp, best_val_f1=info["best_val_f1"],
                 best_epoch=info["best_epoch"], minutes=(time.time() - t0) / 60)
        json.dump(info["history"], open(out / f"history_seed{k}.json", "w"), indent=1)
        log(f"[{a.arch}] seed{k} best ep {info['best_epoch']+1} val_f1={info['best_val_f1']:.4f} "
            f"{(time.time()-t0)/60:.1f} min")
        if a.one:
            break
    np.savez(out / "labels.npz", y_val=data["y_val"], y_test=data["y_test"],
             test_ids=data["test_ids"])
    log(f"[{a.arch}] done")


if __name__ == "__main__":
    main()

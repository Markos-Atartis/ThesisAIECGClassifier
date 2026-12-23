# =============================================================
# Shared pipeline for the 500 Hz architecture comparison.
#
# This is the pipeline of train_lightx3ecg.ipynb (Blocks 0-3 and 5) at 500 Hz. All three
# architectures share signals, labels, folds, normalisation, clipping, augmentation,
# threshold rule and test-time shifts. Each gets its own training recipe, tuned over the
# same search space (sweep.py).
# =============================================================
import copy, json, math, random, sys, time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score, accuracy_score,
    hamming_loss, precision_score, recall_score, matthews_corrcoef,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

ROOT     = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "arch_compare"
sys.path.insert(0, str(ROOT))
from prepare_data import CLASS_ORDER, SETS, get_device, labelled_records, load_cache

SIGNALS = "500hz_3lead"
CFG = {
    "sampling": "500hz", "fs": SETS[SIGNALS]["fs"], "window": SETS[SIGNALS]["window"],
    "leads": SETS[SIGNALS]["leads"], "bp_low": SETS[SIGNALS]["band"][0],
    "bp_high": SETS[SIGNALS]["band"][1], "clip_sd": 20.0,
    "tta_frac": (-0.02, -0.01, 0.0, 0.01, 0.02),
}
TTA_SHIFTS = tuple(int(round(f * CFG["window"])) for f in CFG["tta_frac"])

SEED0 = 1337

# The training recipe of the published 500 Hz reference (results/final_500hz). A trial
# overrides any of these keys; whatever it does not set falls back to them.
DEFAULTS = {
    "lr": 1.6289e-3, "weight_decay": 1.3211e-3, "batch_size": 32, "optimizer": "adamw",
    "warmup_epochs": 3, "grad_clip": 1.0, "epochs": 25, "patience": 10,
    "loss": "bce_pw", "pos_weight_power": 0.5, "label_smoothing": 0.0, "mixup_alpha": 0.0,
    "ema_decay": 0.995, "block_dropout": 0.058, "classifier_dropout": 0.436,
    "p_shift": 0.598, "p_scale": 0.10, "p_noise": 0.359, "p_time_mask": 0.359,
    "p_lead_drop": 0.120,
}
AUG_FIXED = {"max_shift_frac": 0.05, "scale_frac": 0.08, "noise_std": 0.05, "mask_frac": 0.10}


class LossFn(nn.Module):
    """bce | bce_pw (pos_weight ** power) | focal1 / focal2 (gamma 1/2, with the same
    pos_weight). Label smoothing pulls targets toward 0.5."""
    def __init__(self, kind, pos_weight, label_smoothing=0.0):
        super().__init__()
        self.kind, self.ls = kind, label_smoothing
        self.register_buffer("pw", pos_weight if kind != "bce" else torch.ones_like(pos_weight))
        self.gamma = {"focal1": 1.0, "focal2": 2.0}.get(kind, 0.0)
    def forward(self, logits, y):
        if self.ls > 0:
            y = y * (1 - self.ls) + 0.5 * self.ls
        l = F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pw, reduction="none")
        if self.gamma > 0:
            p = torch.sigmoid(logits)
            pt = p * y + (1 - p) * (1 - y)
            l = l * (1 - pt).clamp_min(0).pow(self.gamma)
        return l.mean()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def aug_from(p):
    return {**{k: float(p[k]) for k in ("p_shift", "p_scale", "p_noise", "p_time_mask",
                                        "p_lead_drop")}, **AUG_FIXED}


# ---------------- data (Blocks 1-2) ----------------
def load_data():
    valid = labelled_records()
    # Memory-mapped: only the three normalised split copies (1.29 GB total) live in RAM,
    # instead of the full cache plus the split copies (2.6 GB peak per process).
    X_all, ids = load_cache(SIGNALS, mmap=True)
    fold = valid["strat_fold"].values
    tr, va, te = fold <= 8, fold == 9, fold == 10

    # global per-lead mean/std from TRAIN folds only, chunked
    L = X_all.shape[2]
    idx = np.where(tr)[0]
    s1 = np.zeros(L); s2 = np.zeros(L); n = 0
    for i0 in range(0, len(idx), 512):
        ch = X_all[idx[i0:i0 + 512]].astype(np.float64)
        s1 += ch.sum(axis=(0, 1)); s2 += (ch ** 2).sum(axis=(0, 1)); n += ch.shape[0] * ch.shape[1]
    mu = (s1 / n).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-12)).astype(np.float32)
    def split(mask):
        x = np.asarray(X_all[np.where(mask)[0]], dtype=np.float32)   # copy out of the mmap
        x -= mu; x /= sd
        np.clip(x, -CFG["clip_sd"], CFG["clip_sd"], out=x)
        return x

    sc = valid["superclass"].values
    mlb = MultiLabelBinarizer(classes=CLASS_ORDER)
    d = {
        "X_train": split(tr), "X_val": split(va), "X_test": split(te),
        "y_train": mlb.fit_transform(sc[tr]).astype(np.float32),
        "y_val":   mlb.transform(sc[va]).astype(np.float32),
        "y_test":  mlb.transform(sc[te]).astype(np.float32),
        "norm_mu": mu, "norm_sd": sd, "test_ids": ids[te],
    }
    del X_all
    return d


# ---------------- Block 3 pieces ----------------
class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    def __len__(self):  return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


class ECGAugment:
    """Never mutates its input."""
    def __init__(self, p_shift, p_scale, p_noise, p_time_mask, p_lead_drop,
                 max_shift_frac=0.05, scale_frac=0.08, noise_std=0.05, mask_frac=0.10):
        self.p_shift, self.p_scale, self.p_noise = p_shift, p_scale, p_noise
        self.p_time_mask, self.p_lead_drop = p_time_mask, p_lead_drop
        self.max_shift_frac, self.scale_frac = max_shift_frac, scale_frac
        self.noise_std, self.mask_frac = noise_std, mask_frac
    def __call__(self, x):
        x = x.clone()
        B, T, C = x.shape
        dev = x.device
        if self.p_shift > 0:
            ms = max(1, int(T * self.max_shift_frac))
            do = (torch.rand(B) < self.p_shift).tolist()
            sh = torch.randint(-ms, ms + 1, (B,)).tolist()
            for i in range(B):
                if do[i] and sh[i]:
                    x[i] = torch.roll(x[i], shifts=sh[i], dims=0)
        if self.p_scale > 0:
            m = (torch.rand(B, device=dev) < self.p_scale).float()
            s = 1.0 + (torch.rand(B, device=dev) * 2 - 1) * self.scale_frac
            x = x * ((1 - m) + s * m).view(B, 1, 1)
        if self.p_noise > 0:
            m = (torch.rand(B, device=dev) < self.p_noise).float().view(B, 1, 1)
            x = x + m * torch.randn_like(x) * self.noise_std
        if self.p_time_mask > 0:
            ml = max(1, int(T * self.mask_frac))
            do = (torch.rand(B) < self.p_time_mask).tolist()
            st = torch.randint(0, T - ml + 1, (B,)).tolist()
            for i in range(B):
                if do[i]:
                    x[i, st[i]:st[i] + ml, :] = 0
        if self.p_lead_drop > 0:
            do = (torch.rand(B) < self.p_lead_drop).tolist()
            ld = torch.randint(0, C, (B,)).tolist()
            for i in range(B):
                if do[i]:
                    x[i, :, ld[i]] = 0
        return x


def make_pos_weight(y_enc, power=1.0, device="cpu"):
    pos = y_enc.sum(axis=0)
    return torch.FloatTensor(((len(y_enc) - pos) / np.maximum(pos, 1)) ** power).to(device)


def _f1_curve(p, t, grid):
    preds = p[None, :] > grid[:, None]
    tp = (preds & (t[None, :] > 0.5)).sum(axis=1)
    return 2.0 * tp / np.maximum(preds.sum(axis=1) + int((t > 0.5).sum()), 1)


def tune_thresholds(probs, targets, grid=None, tol=0.995):
    grid = np.arange(0.05, 0.9501, 0.01) if grid is None else grid
    out = np.full(probs.shape[1], 0.5)
    for c in range(probs.shape[1]):
        sc = _f1_curve(probs[:, c], targets[:, c], grid)
        peak = sc.max()
        if peak <= 0:
            continue
        k = int(sc.argmax()); lo = hi = k
        while lo > 0 and sc[lo - 1] >= peak * tol:            lo -= 1
        while hi < len(grid) - 1 and sc[hi + 1] >= peak * tol: hi += 1
        out[c] = float(np.median(grid[lo:hi + 1]))
    return out


def fmax(probs, targets, grid=None):
    grid = np.arange(0.01, 0.991, 0.01) if grid is None else grid
    G, C = len(grid), probs.shape[1]
    tp, pp = np.zeros((G, C)), np.zeros((G, C))
    ap = (targets > 0.5).sum(axis=0)
    for c in range(C):
        preds = probs[:, c][None, :] > grid[:, None]
        tp[:, c] = (preds & (targets[:, c][None, :] > 0.5)).sum(axis=1)
        pp[:, c] = preds.sum(axis=1)
    macro = (2 * tp / np.maximum(pp + ap[None, :], 1)).mean(axis=1).max()
    micro = (2 * tp.sum(1) / np.maximum(pp.sum(1) + ap.sum(), 1)).max()
    return float(macro), float(micro)


def compute_metrics(probs, targets, thresholds, class_names=CLASS_ORDER):
    preds = (probs > thresholds).astype(int)
    fmax_ma, fmax_mi = fmax(probs, targets)
    m = {
        "f1_macro":        float(f1_score(targets, preds, average="macro", zero_division=0)),
        "f1_micro":        float(f1_score(targets, preds, average="micro", zero_division=0)),
        "fmax_macro":      fmax_ma, "fmax_micro": fmax_mi,
        "precision_macro": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "recall_macro":    float(recall_score(targets, preds, average="macro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(targets, preds)),
        "hamming_accuracy": float(1.0 - hamming_loss(targets, preds)),
        "brier_score":     float(np.mean((probs - targets) ** 2)),
        "auroc_macro":     float(roc_auc_score(targets, probs, average="macro")),
        "auroc_micro":     float(roc_auc_score(targets, probs, average="micro")),
        "ap_macro":        float(average_precision_score(targets, probs, average="macro")),
        "mcc_macro":       float(np.nanmean([matthews_corrcoef(targets[:, c], preds[:, c])
                                             for c in range(probs.shape[1])])),
    }
    f1p = f1_score(targets, preds, average=None, zero_division=0)
    m["per_class"] = {n: {"f1": float(f1p[i]),
                          "auroc": float(roc_auc_score(targets[:, i], probs[:, i])),
                          "threshold": float(thresholds[i])}
                      for i, n in enumerate(class_names)}
    return m


def evaluate(model, loader, device, tta_shifts=(0,)):
    model.eval()
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            acc = None
            for s in tta_shifts:
                p = torch.sigmoid(model(xb if s == 0 else torch.roll(xb, int(s), dims=1)))
                acc = p if acc is None else acc + p
            P.append((acc / len(tta_shifts)).float().cpu().numpy()); T.append(yb.numpy())
    return np.concatenate(P), np.concatenate(T)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------- training loop (Block 5, generalised over model and recipe) ----------------
def mixup(x, y, alpha):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.shape[0]).to(x.device)
    return lam * x + (1 - lam) * x[idx], lam * y + (1 - lam) * y[idx]


def train_model(build_fn, p, data, device, seed, epochs=None, on_epoch=None, ckpt=None,
                log=print):
    """Train one model with the recipe `p`, which overrides DEFAULTS. `build_fn()` returns an nn.Module taking (B, T, 3). `on_epoch(epoch,
    val_f1)` may raise to prune. Returns the evaluated model (the EMA shadow when
    ema_decay > 0, else the raw model) at its best validation epoch, plus its history."""
    from models import to_device
    p = {**DEFAULTS, **p}
    set_seed(seed)
    E  = epochs or p["epochs"]
    wu = int(p["warmup_epochs"])
    aug = ECGAugment(**aug_from(p))
    pw  = make_pos_weight(data["y_train"], p["pos_weight_power"], device)
    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(ECGDataset(data["X_train"], data["y_train"]), batch_size=int(p["batch_size"]),
                    shuffle=True, generator=g)
    vl = DataLoader(ECGDataset(data["X_val"], data["y_val"]), batch_size=256)

    model = to_device(build_fn(), device)
    criterion = LossFn(p["loss"], pw, p["label_smoothing"]).to(device)
    # One optimiser per device. On DirectML, Adam/AdamW must be capturable=True: the default
    # path keeps the step counter on the CPU and leaks ~0.25 MB of host memory per step
    # (measured; ~2.4 GB/h per process). Capturable matches CPU AdamW to fp32 rounding.
    # Capturable is not allowed for CPU tensors (the CNN-LSTM's LSTM), so that group uses
    # the default path - which does not leak on the CPU.
    Opt = optim.AdamW if p["optimizer"] == "adamw" else optim.Adam
    groups = {}
    for q in model.parameters():
        groups.setdefault(q.device.type, []).append(q)
    opts = [Opt(ps, lr=p["lr"], weight_decay=p["weight_decay"], capturable=(dt != "cpu"))
            for dt, ps in groups.items()]
    lr_lambda = (lambda e: (e + 1) / max(wu, 1) if e < wu
                 else 0.5 * (1 + math.cos(math.pi * (e - wu) / max(E - wu, 1))))
    scheds = [optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in opts]
    opt = opts[0]
    d = float(p["ema_decay"])
    ema = copy.deepcopy(model).eval() if d > 0 else model
    if d > 0:
        for q in ema.parameters():
            q.requires_grad_(False)

    best_f1, best_ep, best_state, stale, hist = -1.0, -1, None, 0, []
    for epoch in range(E):
        t0 = time.time()
        model.train(); tot = nb = 0
        lr_now = opt.param_groups[0]["lr"]
        for xb, yb in tl:
            xb = aug(xb.to(device, non_blocking=True)); yb = yb.to(device, non_blocking=True)
            if p["mixup_alpha"] > 0:
                xb, yb = mixup(xb, yb, p["mixup_alpha"])
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if p["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), p["grad_clip"])
            for o in opts:
                o.step()
            if d > 0:
                with torch.no_grad():
                    for e_, m_ in zip(ema.parameters(), model.parameters()):
                        e_.mul_(d).add_(m_.detach(), alpha=1 - d)
                    for e_, m_ in zip(ema.buffers(), model.buffers()):
                        e_.copy_(m_)
            tot += loss.item(); nb += 1
        for s in scheds:
            s.step()
        t_train = time.time() - t0

        vp, vt = evaluate(ema, vl, device)
        if not np.all(np.isfinite(vp)):
            raise FloatingPointError("non-finite validation probabilities (diverged)")
        th = tune_thresholds(vp, vt)
        f1 = float(f1_score(vt, (vp > th).astype(int), average="macro", zero_division=0))
        auc = float(roc_auc_score(vt, vp, average="macro"))
        pc = np.clip(vp, 1e-7, 1 - 1e-7)
        vloss = float(-np.mean(vt * np.log(pc) + (1 - vt) * np.log(1 - pc)))   # plain BCE
        hist.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_loss": vloss,
                     "val_f1": f1, "val_auroc": auc, "lr": lr_now,
                     "train_sec": t_train, "sec": time.time() - t0})
        note = ""
        if f1 > best_f1:
            best_f1, best_ep, stale, note = f1, epoch, 0, "*"
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        else:
            stale += 1
        log(f"    ep{epoch+1:3d}/{E} loss={tot/max(nb,1):.4f} vloss={vloss:.4f} val_f1={f1:.4f} "
            f"auroc={auc:.4f} {time.time()-t0:5.0f}s {note}")
        if on_epoch is not None:
            on_epoch(epoch, f1)
        if stale >= p["patience"]:
            log("    early stop"); break

    ema.load_state_dict(best_state)
    ema.eval()
    if ckpt is not None:
        torch.save({"model_state_dict": best_state, "params": p, "seed": seed,
                    "best_epoch": best_ep, "best_val_f1": best_f1,
                    "norm_mu": data["norm_mu"], "norm_sd": data["norm_sd"], "cfg": CFG}, ckpt)
    return ema, {"best_val_f1": best_f1, "best_epoch": best_ep, "history": hist}

"""Knowledge distillation: a 12-lead teacher for the 3-lead student.

The teacher sees all 12 leads during training, the student only I, II and V1. Both are
LightX3ECG networks, so the number of leads is the only thing that differs between them.

Three choices matter:

  * The loss is additive: hard + alpha * T^2 * KL. alpha = 0 is exactly the supervised control,
    and a positive alpha never weakens the ground-truth gradient, which the usual convex
    combination alpha * KL + (1 - alpha) * hard does.
  * The class-prior correction is applied in logit space; see kd_loss_multilabel.
  * The teacher has to beat the control measured in the same run, on macro-F1 and on AUROC, or
    the script stops. A weaker teacher has nothing to transfer.

alpha is chosen on the validation fold, and only that alpha's test result is the headline.

    python train_distillation.py --stage report                  # the published results
    python train_distillation.py --stage teacher --run my_kd     # train and gate a teacher
    python train_distillation.py --stage kd --run my_kd          # paired control/KD runs

Training needs the 12-lead cache, which is built on first use (see prepare_data.py).
"""

import argparse
import copy
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             hamming_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import MultiLabelBinarizer
from torch.utils.data import DataLoader, Dataset

from prepare_data import (CLASS_ORDER, RESULTS_DIR, ROOT, SETS, get_device, labelled_records,
                          load_cache)

DEVICE = get_device()
SIGNALS = "100hz_12lead"
CFG = {
    "student_leads": [0, 1, 6],       # I, II, V1
    "clip_sd": 20.0,
    "tta_frac": (-0.02, -0.01, 0.0, 0.01, 0.02),
}
TTA_SHIFTS = tuple(int(round(f * SETS[SIGNALS]["window"])) for f in CFG["tta_frac"])
OUT_DIR = RESULTS_DIR / "distillation"          # changed by --run

SEED0, NUM_CLASSES, N_LEADS_ALL = 1337, 5, 12

# The deployed student's configuration (search trial 41), rounded.
STUDENT_PARAMS = {
    "lr": 2.9835e-3, "weight_decay": 1.3211e-3, "batch_size": 64,
    "epochs": 25, "warmup_epochs": 3, "patience": 10, "grad_clip": 1.0,
    "kernel_size": 7, "stem_stride": 1, "stem_pool": 1,
    "block_dropout": 0.239, "classifier_dropout": 0.473,
    "pos_weight_power": 0.5, "ema_decay": 0.995,
}
AUG_PARAMS = {"p_shift": 0.845, "p_scale": 0.10, "p_noise": 0.507,
              "p_time_mask": 0.507, "p_lead_drop": 0.170,
              "max_shift_frac": 0.05, "scale_frac": 0.08,
              "noise_std": 0.05, "mask_frac": 0.10}

# Teacher: the same network with 12 lead-backbones, trained slightly longer at a lower rate.
TEACHER_PARAMS = dict(STUDENT_PARAMS)
TEACHER_PARAMS.update({"lr": 2.0e-3, "epochs": 30, "patience": 12})
TEACHER_AUG = dict(AUG_PARAMS)
TEACHER_AUG.update({"p_lead_drop": 0.30})   # 12 leads: dropping one is mild


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# =============================================================================
# Data
# =============================================================================
def load_data():
    valid_df = labelled_records()
    X12, _ = load_cache(SIGNALS)
    print(f"12-lead array: {X12.shape}  {X12.nbytes/1e9:.2f} GB")

    fold = valid_df['strat_fold'].values
    tr_m, va_m, te_m = fold <= 8, fold == 9, fold == 10

    idx = np.where(tr_m)[0]
    s1 = np.zeros(N_LEADS_ALL); s2 = np.zeros(N_LEADS_ALL); n = 0
    for i0 in range(0, len(idx), 256):
        ch = X12[idx[i0:i0 + 256]].astype(np.float64)
        s1 += ch.sum(axis=(0, 1)); s2 += (ch ** 2).sum(axis=(0, 1))
        n += ch.shape[0] * ch.shape[1]
    mu = (s1 / n).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-12)).astype(np.float32)
    X12 -= mu; X12 /= sd
    np.clip(X12, -CFG["clip_sd"], CFG["clip_sd"], out=X12)

    sc = valid_df['superclass'].values
    mlb = MultiLabelBinarizer(classes=CLASS_ORDER)
    y_tr = mlb.fit_transform(sc[tr_m]).astype(np.float32)
    y_va = mlb.transform(sc[va_m]).astype(np.float32)
    y_te = mlb.transform(sc[te_m]).astype(np.float32)

    d = {
        "X12_train": X12[tr_m], "X12_val": X12[va_m], "X12_test": X12[te_m],
        "y_train": y_tr, "y_val": y_va, "y_test": y_te,
        "class_names": list(mlb.classes_),
    }
    SL = CFG["student_leads"]
    d["X_train"] = d["X12_train"][:, :, SL]
    d["X_val"] = d["X12_val"][:, :, SL]
    d["X_test"] = d["X12_test"][:, :, SL]
    print(f"  train {len(y_tr)}  val {len(y_va)}  test {len(y_te)}")
    for j, c in enumerate(d["class_names"]):
        print(f"  {c:<6}{int(y_tr[:,j].sum()):>7}{int(y_va[:,j].sum()):>6}{int(y_te[:,j].sum()):>6}")
    return d


# =============================================================================
# Architecture: the network of train_lightx3ecg.ipynb, generalised to n_leads
# =============================================================================
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv1d(in_c, in_c, k, stride, padding, groups=in_c, bias=False)
        self.pointwise = nn.Conv1d(in_c, out_c, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class SEBlock1D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(ch, max(ch // r, 4), bias=False), nn.ReLU(inplace=True),
            nn.Linear(max(ch // r, 4), ch, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _ = x.size()
        return x * self.excitation(self.squeeze(x).view(b, c)).view(b, c, 1)


class SEResNetBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1, kernel_size=7, block_dropout=0.0):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = DepthwiseSeparableConv1d(in_c, out_c, kernel_size, stride, pad)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = DepthwiseSeparableConv1d(out_c, out_c, kernel_size, 1, pad)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.se = SEBlock1D(out_c)
        self.dropout = nn.Dropout(block_dropout) if block_dropout > 0 else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm1d(out_c))

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.se(self.bn2(self.conv2(x)))
        return F.relu(self.dropout(x) + residual)


class SEResNetBackbone(nn.Module):
    def __init__(self, kernel_size=15, block_dropout=0.0, stem_stride=2, stem_pool=2):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, 15, stem_stride, 7, bias=False), nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stem_pool, 1) if stem_pool > 1 else nn.Identity())
        self.layer1 = SEResNetBlock(32, 64, 2, kernel_size, block_dropout)
        self.layer2 = SEResNetBlock(64, 128, 2, kernel_size, block_dropout)
        self.layer3 = SEResNetBlock(128, 256, 2, kernel_size, block_dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.init_conv(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.pool(x).flatten(1)


class LeadWiseAttention(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(feature_dim, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, x):
        w = torch.softmax(self.attention(x), dim=1)
        return torch.sum(x * w, dim=1), w


class LightX3ECG(nn.Module):
    """n_leads=3 is the deployed student. n_leads=12 is the teacher: one backbone per lead,
    same fusion, same head."""

    def __init__(self, num_classes=5, kernel_size=15, block_dropout=0.0,
                 classifier_dropout=0.5, stem_stride=2, stem_pool=2, n_leads=3):
        super().__init__()
        self.n_leads = n_leads
        self.backbones = nn.ModuleList([
            SEResNetBackbone(kernel_size, block_dropout, stem_stride, stem_pool)
            for _ in range(n_leads)])
        self.lead_attention = LeadWiseAttention(256)
        self.classifier = nn.Sequential(nn.Dropout(classifier_dropout),
                                        nn.Linear(256, num_classes))

    def forward(self, x):                       # x: (B, T, n_leads)
        x = x.transpose(1, 2)                   # (B, n_leads, T)
        f = torch.stack([self.backbones[i](x[:, i:i + 1, :])
                         for i in range(self.n_leads)], dim=1)
        fused, _ = self.lead_attention(f)
        return self.classifier(fused)


class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class ECGAugment:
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


# =============================================================================
# Metrics: the same functions as in train_lightx3ecg.ipynb
# =============================================================================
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
        while lo > 0 and sc[lo - 1] >= peak * tol:
            lo -= 1
        while hi < len(grid) - 1 and sc[hi + 1] >= peak * tol:
            hi += 1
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


def compute_metrics(probs, targets, thresholds, class_names):
    preds = (probs > thresholds).astype(int)
    n = probs.shape[1]
    fmax_ma, fmax_mi = fmax(probs, targets)
    m = {
        "f1_macro": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(targets, preds, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(targets, preds, average="weighted", zero_division=0)),
        "fmax_macro": fmax_ma,
        "fmax_micro": fmax_mi,
        "precision_macro": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, preds, average="macro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(targets, preds)),
        "hamming_accuracy": float(1.0 - hamming_loss(targets, preds)),
        "brier_score": float(np.mean((probs - targets) ** 2)),
    }
    for key, fn in [("auroc", roc_auc_score), ("ap", average_precision_score)]:
        for avg in ("macro", "micro"):
            try:
                m[f"{key}_{avg}"] = float(fn(targets, probs, average=avg))
            except ValueError:
                m[f"{key}_{avg}"] = float("nan")
    m["mcc_macro"] = float(np.nanmean([matthews_corrcoef(targets[:, c], preds[:, c])
                                       for c in range(n)]))
    f1p = f1_score(targets, preds, average=None, zero_division=0)
    pp = precision_score(targets, preds, average=None, zero_division=0)
    rp = recall_score(targets, preds, average=None, zero_division=0)
    per = {}
    for i, name in enumerate(class_names):
        tp = int(((preds[:, i] == 1) & (targets[:, i] == 1)).sum())
        tn = int(((preds[:, i] == 0) & (targets[:, i] == 0)).sum())
        fp = int(((preds[:, i] == 1) & (targets[:, i] == 0)).sum())
        fn = int(((preds[:, i] == 0) & (targets[:, i] == 1)).sum())
        d = {"f1": float(f1p[i]), "precision": float(pp[i]), "recall": float(rp[i]),
             "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
             "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
             "tp": tp, "tn": tn, "fp": fp, "fn": fn,
             "brier_score": float(np.mean((probs[:, i] - targets[:, i]) ** 2)),
             "threshold": float(thresholds[i]), "support": int(targets[:, i].sum()),
             "predicted_positives": int(preds[:, i].sum())}
        try:
            d["auroc"] = float(roc_auc_score(targets[:, i], probs[:, i]))
            d["ap"] = float(average_precision_score(targets[:, i], probs[:, i]))
            d["mcc"] = float(matthews_corrcoef(targets[:, i], preds[:, i]))
        except ValueError:
            d["auroc"] = d["ap"] = d["mcc"] = float("nan")
        per[name] = d
    m["per_class"] = per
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
            P.append((acc / len(tta_shifts)).float().cpu().numpy())
            T.append(yb.numpy())
    return np.concatenate(P), np.concatenate(T)


# =============================================================================
# Distillation loss
# =============================================================================
def kd_loss_multilabel(s_logits, t_logits, T, pos_weight=None):
    """Per-class binary KL(teacher || student) at temperature T, scaled by T^2.

    BCEWithLogitsLoss(pos_weight=w) is minimised where the student logit sits at t + log(w).
    The teacher's logits are therefore shifted by log(w) first, which gives this term the
    same optimum at every T. Weighting the positive part of the softened KL by w instead
    would move its optimum to t + T * log(w), and the two loss terms would pull against each
    other by (T - 1) * log(w), most strongly on the rarest classes.
    """
    eps = 1e-7
    if pos_weight is not None:
        t_logits = t_logits + torch.log(pos_weight).view(1, -1)
    pt = torch.sigmoid(t_logits / T).clamp(eps, 1 - eps)
    ps = torch.sigmoid(s_logits / T).clamp(eps, 1 - eps)
    kl = pt * torch.log(pt / ps) + (1 - pt) * torch.log((1 - pt) / (1 - ps))
    return (T * T) * kl.mean()


class Paired12Dataset(Dataset):
    """Yields the full 12-lead record; the student's slice is taken after augmentation."""

    def __init__(self, X12, y):
        self.X = torch.from_numpy(np.ascontiguousarray(X12, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# =============================================================================
# Training
# =============================================================================
def _make_sched(opt, E, wu):
    return optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / max(wu, 1) if e < wu
        else 0.5 * (1 + math.cos(math.pi * (e - wu) / max(E - wu, 1))))


def train_teacher(D, params=TEACHER_PARAMS, seed=SEED0, force=False):
    """The 12-lead LightX3ECG."""
    ck = OUT_DIR / "teacher12.pt"
    if ck.exists() and not force:
        print(f"Reusing {ck}")
        return torch.load(ck, map_location="cpu", weights_only=False)

    set_seed(seed)
    p = params
    net = LightX3ECG(NUM_CLASSES, p["kernel_size"], p["block_dropout"],
                     p["classifier_dropout"], p["stem_stride"], p["stem_pool"],
                     n_leads=12).to(DEVICE)
    print(f"  teacher parameters: {sum(q.numel() for q in net.parameters()):,}")
    aug = ECGAugment(**TEACHER_AUG)
    pw = make_pos_weight(D["y_train"], p["pos_weight_power"], DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = _make_sched(opt, p["epochs"], p["warmup_epochs"])

    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(ECGDataset(D["X12_train"], D["y_train"]),
                    batch_size=p["batch_size"], shuffle=True, generator=g)
    vl = DataLoader(ECGDataset(D["X12_val"], D["y_val"]), batch_size=256)

    ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    d = p["ema_decay"]

    best, best_ep, stale = 0.0, -1, 0
    print(f"\n{'ep':>4}{'loss':>10}{'val_f1':>9}{'val_auroc':>11}{'lr':>11}  note")
    for ep in range(p["epochs"]):
        net.train(); tot = nb = 0
        t_ep = time.time()
        for xb, yb in tl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = aug(xb)
            opt.zero_grad(set_to_none=True)
            loss = crit(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), p["grad_clip"])
            opt.step()
            with torch.no_grad():
                for e_, m_ in zip(ema.parameters(), net.parameters()):
                    e_.mul_(d).add_(m_.detach(), alpha=1 - d)
                for e_, m_ in zip(ema.buffers(), net.buffers()):
                    e_.copy_(m_)
            tot += float(loss); nb += 1
        sched.step()
        vp, vt = evaluate(ema, vl, DEVICE)
        m = compute_metrics(vp, vt, tune_thresholds(vp, vt), D["class_names"])
        note = ""
        if m["f1_macro"] > best:
            best, best_ep, stale, note = m["f1_macro"], ep, 0, "*"
            torch.save({"state_dict": ema.state_dict(), "params": p, "epoch": ep,
                        "val_metrics": m}, ck)
        else:
            stale += 1
        print(f"{ep+1:4d}{tot/max(nb,1):10.4f}{m['f1_macro']:9.4f}{m['auroc_macro']:11.4f}"
              f"{opt.param_groups[0]['lr']:11.2e}  {note} ({time.time()-t_ep:.0f}s)",
              flush=True)
        if stale >= p["patience"]:
            print("  early stop")
            break
    print(f"\n  best epoch {best_ep+1}/{p['epochs']}  val macro-F1 {best:.4f}")
    return torch.load(ck, map_location="cpu", weights_only=False)


def train_student(D, tag, alpha, T=3.0, seed=SEED0, params=STUDENT_PARAMS,
                  teacher=None):
    """alpha=0 is the pure supervised control, alpha>0 is distilled."""
    set_seed(seed)
    p = params
    net = LightX3ECG(NUM_CLASSES, p["kernel_size"], p["block_dropout"],
                     p["classifier_dropout"], p["stem_stride"], p["stem_pool"],
                     n_leads=3).to(DEVICE)
    aug = ECGAugment(**AUG_PARAMS)
    pw = make_pos_weight(D["y_train"], p["pos_weight_power"], DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = _make_sched(opt, p["epochs"], p["warmup_epochs"])

    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(Paired12Dataset(D["X12_train"], D["y_train"]),
                    batch_size=p["batch_size"], shuffle=True, generator=g)
    vl = DataLoader(ECGDataset(D["X_val"], D["y_val"]), batch_size=256)
    sl = DataLoader(ECGDataset(D["X_test"], D["y_test"]), batch_size=256)

    ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    d = p["ema_decay"]

    ck = OUT_DIR / f"student_{tag}.pt"
    best, best_ep, stale, hist = 0.0, -1, 0, []
    hdr = f"{'ep':>4}{'loss':>10}{'hard':>9}{'kd':>9}{'val_f1':>9}{'val_auroc':>11}{'lr':>11}  note"
    print(f"\n{'='*len(hdr)}\n[{tag}] alpha={alpha}  T={T}  seed={seed}\n{'='*len(hdr)}\n{hdr}",
          flush=True)

    for ep in range(p["epochs"]):
        net.train(); tot = th = tk = nb = 0
        t_ep = time.time()
        for xb12, yb in tl:
            xb12 = xb12.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            xb12 = aug(xb12)                          # augment ONCE, 12 leads
            xb_s = xb12[:, :, CFG["student_leads"]]   # student sees the same view
            opt.zero_grad(set_to_none=True)
            s_logits = net(xb_s)
            hard = crit(s_logits, yb)
            if alpha > 0:
                with torch.no_grad():
                    t_logits = teacher(xb12)
                soft = kd_loss_multilabel(s_logits, t_logits, T, pos_weight=pw)
                loss = hard + alpha * soft        # additive, not convex
                tk += float(soft)
            else:
                loss = hard
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), p["grad_clip"])
            opt.step()
            with torch.no_grad():
                for e_, m_ in zip(ema.parameters(), net.parameters()):
                    e_.mul_(d).add_(m_.detach(), alpha=1 - d)
                for e_, m_ in zip(ema.buffers(), net.buffers()):
                    e_.copy_(m_)
            tot += float(loss); th += float(hard); nb += 1
        sched.step()

        vp, vt = evaluate(ema, vl, DEVICE)
        m = compute_metrics(vp, vt, tune_thresholds(vp, vt), D["class_names"])
        note = ""
        if m["f1_macro"] > best:
            best, best_ep, stale, note = m["f1_macro"], ep, 0, "*"
            torch.save({"model_state_dict": ema.state_dict(), "params": p,
                        "alpha": alpha, "T": T, "seed": seed}, ck)
        else:
            stale += 1
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "hard": th / max(nb, 1),
                     "kd": tk / max(nb, 1), "val_f1": m["f1_macro"]})
        print(f"{ep+1:4d}{tot/max(nb,1):10.4f}{th/max(nb,1):9.4f}{tk/max(nb,1):9.4f}"
              f"{m['f1_macro']:9.4f}{m['auroc_macro']:11.4f}"
              f"{opt.param_groups[0]['lr']:11.2e}  {note} ({time.time()-t_ep:.0f}s)",
              flush=True)
        if stale >= p["patience"]:
            print("  early stop")
            break

    ema.load_state_dict(torch.load(ck, map_location=DEVICE,
                                   weights_only=False)["model_state_dict"])
    vp, _ = evaluate(ema, vl, DEVICE, TTA_SHIFTS)
    tp_, _ = evaluate(ema, sl, DEVICE, TTA_SHIFTS)
    mm = compute_metrics(tp_, D["y_test"], tune_thresholds(vp, D["y_val"]), D["class_names"])
    print(f"[{tag}] best_ep={best_ep+1} val={best:.4f} test={mm['f1_macro']:.4f} "
          f"auroc={mm['auroc_macro']:.4f}", flush=True)
    return {"tag": tag, "alpha": alpha, "T": T, "seed": seed, "best_val_f1": best,
            "best_epoch": best_ep, "metrics": mm, "history": hist}


def load_teacher(D):
    ck = OUT_DIR / "teacher12.pt"
    assert ck.exists(), "teacher12.pt missing - run --stage teacher first"
    net = LightX3ECG(NUM_CLASSES, TEACHER_PARAMS["kernel_size"],
                     TEACHER_PARAMS["block_dropout"], TEACHER_PARAMS["classifier_dropout"],
                     TEACHER_PARAMS["stem_stride"], TEACHER_PARAMS["stem_pool"], n_leads=12)
    net.load_state_dict(torch.load(ck, map_location="cpu",
                                   weights_only=False)["state_dict"])
    net = net.to(DEVICE).eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return net


def teacher_test_metrics(D, teacher):
    vl = DataLoader(ECGDataset(D["X12_val"], D["y_val"]), batch_size=256)
    sl = DataLoader(ECGDataset(D["X12_test"], D["y_test"]), batch_size=256)
    vp, vt = evaluate(teacher, vl, DEVICE, TTA_SHIFTS)
    tp_, tt = evaluate(teacher, sl, DEVICE, TTA_SHIFTS)
    return compute_metrics(tp_, tt, tune_thresholds(vp, vt), D["class_names"])


# =============================================================================
# Stages
# =============================================================================
def stage_teacher(args):
    if (OUT_DIR / "kd_runs.json").exists() and not (OUT_DIR / "teacher12.pt").exists():
        raise SystemExit(f"{OUT_DIR.relative_to(ROOT)} holds finished runs made with another teacher. "
                         "Pass --run NAME to start a new experiment.")
    D = load_data()
    t0 = time.time()
    train_teacher(D, force=args.force)
    teacher = load_teacher(D)
    tm = teacher_test_metrics(D, teacher)
    print(f"\nteacher trained in {(time.time()-t0)/60:.1f} min")

    # The control the teacher has to beat is measured in this run, not a stored constant.
    cpath = OUT_DIR / "control_seed1337.json"
    if cpath.exists():
        ctrl = json.load(open(cpath))["metrics"]
    else:
        r = train_student(D, "control_s1337", 0.0, seed=SEED0)
        json.dump(r, open(cpath, "w"), indent=2, default=str)
        ctrl = r["metrics"]

    json.dump({"teacher_metrics": tm, "teacher_params": TEACHER_PARAMS,
               "control_metrics": ctrl},
              open(OUT_DIR / "teacher_gate.json", "w"), indent=2, default=str)

    print(f"\n{'='*70}\nDISTILLATION HEADROOM (test set)\n{'='*70}")
    print(f"  {'':<24}{'macro-F1':>10}{'AUROC':>10}{'AP':>10}{'Brier':>10}")
    for lbl, m in [("teacher (12 leads)", tm), ("control (3 leads)", ctrl)]:
        print(f"  {lbl:<24}{m['f1_macro']:>10.4f}{m['auroc_macro']:>10.4f}"
              f"{m['ap_macro']:>10.4f}{m['brier_score']:>10.4f}")
    print(f"  {'headroom':<24}{tm['f1_macro']-ctrl['f1_macro']:>+10.4f}"
          f"{tm['auroc_macro']-ctrl['auroc_macro']:>+10.4f}"
          f"{tm['ap_macro']-ctrl['ap_macro']:>+10.4f}")

    # A teacher that loses to the student makes the experiment uninterpretable, so stop.
    assert tm["f1_macro"] > ctrl["f1_macro"] and tm["auroc_macro"] > ctrl["auroc_macro"], (
        f"GATE FAILED: teacher {tm['f1_macro']:.4f}/{tm['auroc_macro']:.4f} does not beat "
        f"control {ctrl['f1_macro']:.4f}/{ctrl['auroc_macro']:.4f}. "
        "Distillation has nothing to transfer; fix the teacher before running KD.")
    print("\n  GATE PASSED - the teacher is ahead on both F1 and AUROC.")


def stage_kd(args):
    D = load_data()
    teacher = load_teacher(D)
    gate = json.load(open(OUT_DIR / "teacher_gate.json"))
    tm = gate["teacher_metrics"]

    seeds = [int(s) for s in args.seeds.split(",")]
    alphas = [float(a) for a in args.alphas.split(",")]
    results_path = OUT_DIR / "kd_runs.json"
    runs = json.load(open(results_path)) if results_path.exists() else {}

    for seed in seeds:
        for alpha in [0.0] + alphas:
            tag = f"a{alpha}_s{seed}_T{args.T}"
            if tag in runs and not args.force:
                print(f"[{tag}] cached  test={runs[tag]['metrics']['f1_macro']:.4f}")
                continue
            r = train_student(D, tag, alpha, T=args.T, seed=seed, teacher=teacher)
            runs[tag] = r
            json.dump(runs, open(results_path, "w"), indent=2, default=str)

    _report(runs, tm, args.T, alphas, seeds)


def _paired_stats(ctrl, kd):
    dl = [b - a for a, b in zip(ctrl, kd)]
    n = len(dl)
    mu = sum(dl) / n
    if n < 2:
        return mu, float("nan"), float("nan"), dl
    sd = math.sqrt(sum((x - mu) ** 2 for x in dl) / (n - 1))
    t = mu / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    return mu, sd, t, dl


def _report(runs, tm, T, alphas, seeds):
    """Alpha is selected on VALIDATION, then that one alpha's TEST delta is the
    headline result.  Picking the best alpha by test macro-F1 and quoting it would
    be selection on the evaluation set."""
    print(f"\n{'='*92}\nDISTILLATION RESULT\n{'='*92}")

    def grab(a, field):
        return [runs[f"a{a}_s{s}_T{T}"][field] for s in seeds if f"a{a}_s{s}_T{T}" in runs]

    ctrl_te = [m["f1_macro"] for m in grab(0.0, "metrics")]
    ctrl_va = grab(0.0, "best_val_f1")
    print(f"  {'alpha':>7}{'val F1':>9}{'val d':>9}  |{'test F1':>10}{'sd':>8}{'test d':>9}"
          f"{'d sd':>8}{'t':>7}  per-seed test delta")
    print(f"  {0.0:>7.2f}{np.mean(ctrl_va):>9.4f}{'-':>9}  |{np.mean(ctrl_te):>10.4f}"
          f"{np.std(ctrl_te, ddof=1):>8.4f}{'-':>9}{'-':>8}{'-':>7}  (control)")
    rows = {}
    for a in alphas:
        kd_te = [m["f1_macro"] for m in grab(a, "metrics")]
        kd_va = grab(a, "best_val_f1")
        if len(kd_te) != len(ctrl_te):
            continue
        mu, sd, t, dl = _paired_stats(ctrl_te, kd_te)
        vmu, _, _, _ = _paired_stats(ctrl_va, kd_va)
        rows[a] = {"val_delta": vmu, "test_delta": mu, "t": t, "test_sd": sd,
                   "per_seed": dl, "val_mean": float(np.mean(kd_va)),
                   "test_mean": float(np.mean(kd_te))}
        print(f"  {a:>7.2f}{np.mean(kd_va):>9.4f}{vmu:>+9.4f}  |{np.mean(kd_te):>10.4f}"
              f"{np.std(kd_te, ddof=1):>8.4f}{mu:>+9.4f}{sd:>8.4f}{t:>7.2f}"
              f"  {[round(x,4) for x in dl]}")

    print(f"\n  teacher (12-lead): {tm['f1_macro']:.4f} F1 / {tm['auroc_macro']:.4f} AUROC")
    crit = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262}.get(len(seeds) - 1, float("nan"))
    print(f"  n={len(seeds)} seeds, two-sided t crit(.05, df={len(seeds)-1}) = {crit}")

    if rows:
        best = max(rows, key=lambda a: rows[a]["val_delta"])
        r = rows[best]
        print(f"\n  {'-'*88}\n  HEADLINE (alpha chosen on validation, reported on test)")
        print(f"    alpha*            = {best}  (val delta {r['val_delta']:+.4f})")
        print(f"    test delta        = {r['test_delta']:+.4f} +- {r['test_sd']:.4f}  "
              f"(t = {r['t']:.2f}, crit {crit})")
        verdict = ("SIGNIFICANT" if abs(r["t"]) > crit else
                   "NOT significant - within seed noise")
        print(f"    verdict           = {verdict}")
        if r["test_delta"] > 0 and abs(r["t"]) <= crit:
            print("    NOTE: positive mean but inside the noise band. This is 'no measurable")
            print("          effect', NOT 'KD helps'. More seeds are needed to call it.")
        json.dump({"alphas": {str(k): v for k, v in rows.items()}, "best_alpha_by_val": best,
                   "T": T, "seeds": seeds, "t_crit": crit,
                   "teacher_metrics": tm},
                  open(OUT_DIR / "kd_summary.json", "w"), indent=2, default=str)


def stage_report(args):
    runs = json.load(open(OUT_DIR / "kd_runs.json"))
    gate = json.load(open(OUT_DIR / "teacher_gate.json"))
    seeds = [int(s) for s in args.seeds.split(",")]
    alphas = [float(a) for a in args.alphas.split(",")]
    _report(runs, gate["teacher_metrics"], args.T, alphas, seeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="12-lead teacher -> 3-lead student distillation.")
    ap.add_argument("--stage", required=True, choices=["teacher", "kd", "report"])
    ap.add_argument("--seeds", default="1337,2337,3337")
    ap.add_argument("--alphas", default="0.1,0.3,1.0")
    ap.add_argument("--T", type=float, default=3.0, help="distillation temperature")
    ap.add_argument("--force", action="store_true", help="retrain even if a result exists")
    ap.add_argument("--run", default="distillation",
                    help="results/<run>/ holds everything; finished runs in it are reloaded, "
                         "so pass a new name to train from scratch")
    args = ap.parse_args()
    OUT_DIR = RESULTS_DIR / args.run
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"device: {DEVICE}   out: {OUT_DIR.relative_to(ROOT).as_posix()}")
    {"teacher": stage_teacher, "kd": stage_kd, "report": stage_report}[args.stage](args)

"""Deployment contract.

`deploy_config.json` is the single source of truth shared by the training host and
the device. If the device and the host ever disagree about a number, they disagree
about this file — not about code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PKG_ROOT / "model"


@dataclass
class DeployConfig:
    """Everything the runtime needs, loaded from deploy_config.json."""

    fs_hz: float
    window: int
    n_leads: int
    lead_names: List[str]
    lead_indices: List[int]
    bandpass_hz: List[float]
    bandpass_order: int
    norm_mean_mv: np.ndarray
    norm_std_mv: np.ndarray
    clip_sd: float
    class_names: List[str]
    thresholds: np.ndarray
    calib_scale_a: Optional[np.ndarray] = None
    calib_shift_b: Optional[np.ndarray] = None
    thresholds_calibrated: Optional[np.ndarray] = None
    tta_shift_fracs: List[float] = field(
        default_factory=lambda: [-0.02, -0.01, 0.0, 0.01, 0.02])
    model_dir: Path = DEFAULT_MODEL_DIR
    raw: dict = field(default_factory=dict)

    # -- derived ------------------------------------------------------------
    @property
    def window_seconds(self) -> float:
        return self.window / self.fs_hz

    @property
    def tta_shifts(self) -> List[int]:
        return [int(round(f * self.window)) for f in self.tta_shift_fracs]

    def describe(self) -> str:
        lo, hi = self.bandpass_hz
        return (
            f"{self.fs_hz:g} Hz · {self.window} samples ({self.window_seconds:g} s) · "
            f"leads {'/'.join(self.lead_names)} · band-pass {lo:g}-{hi:g} Hz "
            f"order {self.bandpass_order} zero-phase · clip ±{self.clip_sd:g} SD · "
            f"{len(self.class_names)} classes"
        )


def load_config(model_dir: str | Path | None = None) -> DeployConfig:
    """Read deploy_config.json out of `model_dir` (default: ./model)."""
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    path = model_dir / "deploy_config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"deployment contract not found: {path}\n"
            f"Expected the model/ directory next to this package.")
    d = json.loads(path.read_text())

    shape = d["input_shape"]            # [1, window, n_leads]
    thresholds = np.asarray(d["thresholds_single"], dtype=np.float32)

    def arr(key):
        return np.asarray(d[key], dtype=np.float32) if key in d else None

    cfg = DeployConfig(
        fs_hz=float(d["fs_hz"]),
        window=int(shape[1]),
        n_leads=int(shape[2]),
        lead_names=list(d["lead_names"]),
        lead_indices=list(d["lead_indices"]),
        bandpass_hz=[float(x) for x in d["bandpass_hz"]],
        bandpass_order=int(d["bandpass_order"]),
        norm_mean_mv=np.asarray(d["norm_mean_mv"], dtype=np.float32),
        norm_std_mv=np.asarray(d["norm_std_mv"], dtype=np.float32),
        clip_sd=float(d["clip_sd"]),
        class_names=list(d["class_names"]),
        thresholds=thresholds,
        calib_scale_a=arr("calibration_scale_a"),
        calib_shift_b=arr("calibration_shift_b"),
        thresholds_calibrated=arr("thresholds_calibrated"),
        model_dir=model_dir,
        raw=d,
    )

    # Contract invariants. These are cheap and they catch a mis-copied config
    # before it silently produces plausible-looking nonsense on a patient signal.
    assert len(cfg.lead_names) == cfg.n_leads, "lead_names vs input_shape mismatch"
    assert len(cfg.lead_indices) == cfg.n_leads, "lead_indices vs input_shape mismatch"
    assert cfg.norm_mean_mv.shape == (cfg.n_leads,), "norm_mean_mv wrong length"
    assert cfg.norm_std_mv.shape == (cfg.n_leads,), "norm_std_mv wrong length"
    assert thresholds.shape == (len(cfg.class_names),), "thresholds wrong length"
    assert np.all(cfg.norm_std_mv > 0), "norm_std_mv must be positive"
    assert d.get("bandpass_type") == "butterworth_filtfilt_zero_phase", (
        f"unexpected bandpass_type {d.get('bandpass_type')!r} — the device must not "
        f"substitute a causal filter (see preprocess.py)")
    return cfg

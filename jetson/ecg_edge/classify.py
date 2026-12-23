"""Classification and confidence reporting.

The model is MULTI-LABEL: five independent sigmoids, not a softmax over five
mutually exclusive classes. 24% of PTB-XL records carry more than one superclass, so
"probabilities" here do not sum to 1 and must not be renormalised to. Each class is
its own yes/no question with its own tuned threshold.

Three numbers are reported per class, and they mean different things:

  probability             raw sigmoid of the logit. Ranks well (macro-AUROC 0.910)
                          but is not a calibrated risk.
  calibrated_probability  per-class Platt scaling, p' = sigma(a*z + b). It lowers this
                          model's Brier score on the test fold from 0.095 to 0.090, so
                          use this one if you show a number to a person. The constants
                          were fitted on the validation predictions of the five-member
                          ensemble, not of this single model.
  confidence              how far the decision sits from its own threshold, mapped to
                          0..1. This is confidence in the CALL (positive or negative),
                          not the probability of disease. A negative call far below
                          threshold is high-confidence too.

Thresholds are per-class and tuned on the validation fold; they are not 0.5. With
calibrated probabilities, 0.5 everywhere would lower test macro-F1 from 0.713 to 0.698,
mostly on HYP and MI.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np

from .config import DeployConfig, load_config
from .engine import Engine
from .preprocess import Preprocessor

CLASS_DESCRIPTIONS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}
PATHOLOGY_CLASSES = ("MI", "STTC", "CD", "HYP")

DISCLAIMER = ("Research prototype. Not a medical device and not for diagnostic use. "
              "Outputs are screening scores from a 3-lead model, not a clinical read.")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _confidence(p: float, thr: float) -> float:
    """Distance from the threshold, normalised to 0..1 on the side actually chosen."""
    if p >= thr:
        return float((p - thr) / max(1.0 - thr, 1e-9))
    return float((thr - p) / max(thr, 1e-9))


def _band(c: float) -> str:
    return "HIGH" if c >= 0.66 else ("MODERATE" if c >= 0.33 else "LOW")


@dataclass
class ClassFinding:
    name: str
    description: str
    probability: float
    calibrated_probability: Optional[float]
    threshold: float
    positive: bool
    margin: float
    confidence: float
    confidence_band: str

    def line(self) -> str:
        mark = "POSITIVE" if self.positive else "negative"
        cal = ("" if self.calibrated_probability is None
               else f" (cal {self.calibrated_probability:.3f})")
        return (f"  {self.name:<5} {self.description:<24} "
                f"p={self.probability:.3f}{cal}  thr={self.threshold:.3f}  "
                f"{mark:<8} conf {self.confidence:.2f} {self.confidence_band}")


@dataclass
class Result:
    findings: List[ClassFinding]
    verdict: str
    headline: str
    positives: List[str]
    max_pathology_probability: float
    latency_ms: Dict[str, float]
    signal_quality: Optional[dict] = None
    warnings: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    tta: bool = False
    backend: str = ""

    def by_name(self, name: str) -> ClassFinding:
        for f in self.findings:
            if f.name == name:
                return f
        raise KeyError(name)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["findings"] = [asdict(f) for f in self.findings]
        return d

    def summary(self, show_disclaimer: bool = True) -> str:
        lines = [
            f"VERDICT: {self.verdict}",
            f"  {self.headline}",
            "",
            "Per-class detail (multi-label: independent yes/no per class)",
        ]
        lines += [f.line() for f in self.findings]
        t = self.latency_ms
        lines += ["", f"Latency: preprocess {t.get('preprocess', 0):.1f} ms · "
                      f"inference {t.get('inference', 0):.1f} ms · "
                      f"total {t.get('total', 0):.1f} ms"
                      f"{'  (TTA x5)' if self.tta else ''}"
                      f"{'  [' + self.backend + ']' if self.backend else ''}"]
        if self.warnings:
            lines.append("")
            lines += [f"! {w}" for w in self.warnings]
        if show_disclaimer:
            lines += ["", DISCLAIMER]
        return "\n".join(lines)


class Classifier:
    """Load once, then call `classify(window_mv)` per 10 s window."""

    def __init__(self, model_dir=None, backend: str = "auto",
                 precision: str = "int8", use_calibration: bool = True,
                 tta: bool = False, verbose: bool = True,
                 cfg: Optional[DeployConfig] = None):
        self.cfg = cfg if cfg is not None else load_config(model_dir)
        self.pre = Preprocessor(self.cfg)
        self.engine = Engine(self.cfg, backend=backend, precision=precision,
                             verbose=verbose)
        self.tta = tta
        self.use_calibration = bool(
            use_calibration and self.cfg.calib_scale_a is not None)
        # Platt scaling moves the operating point, so it carries its own thresholds.
        self.thresholds = (self.cfg.thresholds_calibrated
                           if self.use_calibration
                           and self.cfg.thresholds_calibrated is not None
                           else self.cfg.thresholds)
        if verbose:
            print(f"[model ] {self.cfg.describe()}")
            print(f"[thresh] " + "  ".join(
                f"{n}={t:.3f}" for n, t in zip(self.cfg.class_names, self.thresholds))
                + ("  (calibrated)" if self.use_calibration else ""))
        self.engine.warmup(4)

    # -- core ---------------------------------------------------------------
    def logits(self, tensor: np.ndarray) -> np.ndarray:
        """`tensor`: (1, window, leads). Applies TTA if enabled."""
        if not self.tta:
            return self.engine.predict_logits(tensor)[0]
        shifts = self.cfg.tta_shifts
        batch = np.concatenate([np.roll(tensor, s, axis=1) for s in shifts], axis=0)
        probs = _sigmoid(self.engine.predict_logits(batch)).mean(axis=0)
        # Return to logit space so downstream handling is uniform.
        p = np.clip(probs, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)).astype(np.float32)

    def classify(self, window_mv: np.ndarray,
                 check_quality: bool = True) -> Result:
        """`window_mv`: (samples, 3 or 12) RAW mV at fs_hz. Nothing pre-filtered."""
        t0 = time.perf_counter()
        quality = self.pre.signal_quality(window_mv) if check_quality else None
        tensor = self.pre(window_mv)
        t1 = time.perf_counter()
        z = self.logits(tensor)
        t2 = time.perf_counter()

        probs = _sigmoid(z)
        if self.use_calibration:
            cal = _sigmoid(self.cfg.calib_scale_a * z + self.cfg.calib_shift_b)
            decision = cal
        else:
            cal = None
            decision = probs

        findings: List[ClassFinding] = []
        for i, name in enumerate(self.cfg.class_names):
            thr = float(self.thresholds[i])
            p = float(decision[i])
            findings.append(ClassFinding(
                name=name,
                description=CLASS_DESCRIPTIONS.get(name, name),
                probability=float(probs[i]),
                calibrated_probability=None if cal is None else float(cal[i]),
                threshold=thr,
                positive=bool(p >= thr),
                margin=float(p - thr),
                confidence=_confidence(p, thr),
                confidence_band=_band(_confidence(p, thr)),
            ))

        verdict, headline, warns = self._verdict(findings)
        if quality is not None and quality["notes"]:
            warns = warns + quality["notes"]
            if not quality["usable"]:
                verdict = "UNRELIABLE — SIGNAL QUALITY"
                headline = ("A lead is flat or disconnected; the classification below "
                            "should not be trusted.")

        t3 = time.perf_counter()
        return Result(
            findings=findings,
            verdict=verdict,
            headline=headline,
            positives=[f.name for f in findings
                       if f.positive and f.name != "NORM"],
            max_pathology_probability=float(max(
                f.probability for f in findings if f.name in PATHOLOGY_CLASSES)),
            latency_ms={"preprocess": (t1 - t0) * 1e3,
                        "inference": (t2 - t1) * 1e3,
                        "total": (t3 - t0) * 1e3},
            signal_quality=quality,
            warnings=warns,
            tta=self.tta,
            backend=self.engine.backend,
        )

    # -- verdict logic ------------------------------------------------------
    def _verdict(self, findings: List[ClassFinding]):
        pos = {f.name: f for f in findings if f.positive}
        path = [f for n, f in pos.items() if n in PATHOLOGY_CLASSES]
        norm = pos.get("NORM")
        warns: List[str] = []

        if not pos:
            best = max(findings, key=lambda f: f.probability / max(f.threshold, 1e-9))
            return ("INDETERMINATE",
                    f"No class reached its threshold. Closest was {best.name} "
                    f"({best.description}) at p={best.probability:.3f} vs "
                    f"threshold {best.threshold:.3f}.",
                    ["No class above threshold — treat as an inconclusive recording."])

        if path:
            path.sort(key=lambda f: -f.confidence)
            names = ", ".join(f"{f.name} ({f.description}, p={f.probability:.3f})"
                              for f in path)
            if norm is not None:
                warns.append(
                    "NORM and a pathology both exceeded threshold — the labels are "
                    "independent, so this means the model is genuinely undecided.")
            lead = path[0]
            return ("ABNORMAL",
                    f"{len(path)} finding(s) above threshold: {names}. "
                    f"Strongest: {lead.name} at {lead.confidence_band} confidence "
                    f"({lead.confidence:.2f}).",
                    warns)

        return ("NORMAL",
                f"NORM above threshold (p={norm.probability:.3f}, "
                f"{norm.confidence_band} confidence {norm.confidence:.2f}) and no "
                f"pathology class reached its threshold.",
                warns)

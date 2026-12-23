"""The preprocessing contract, reproduced exactly as trained.

Order is fixed by `deploy_config.json["preprocessing_order"]` and must not be
rearranged on the device:

    1. select leads I, II, V1                (already done if the input is 3-lead)
    2. band-pass 0.5-40 Hz, Butterworth order 4, ZERO-PHASE (filtfilt)
    3. subtract per-lead training mean (mV)
    4. divide by per-lead training SD (mV)
    5. clip to +/- 20 SD
    6. NaN / +-inf -> 0, then pad or truncate to 1000 samples

Two things that look like details and are not:

* Step 2 is `filtfilt`, not `lfilter`. Zero-phase filtering is non-causal, so it can
  only be applied to a COMPLETE window — which is why the real-time path classifies a
  filled 10 s ring buffer rather than streaming sample-by-sample. Running the same filter
  forwards only distorts the waveform the model was trained on: macro-F1 on the test fold
  drops from 0.713 to 0.530 (robustness.py).

* Steps 3-4 use GLOBAL training-fold constants, not per-record statistics. Per-record
  z-scoring deletes absolute mV amplitude and the inter-lead amplitude ratios. A model
  trained that way lost 0.015 macro-F1 overall and 0.057 F1 on HYP (one seed, 500 Hz).
"""
from __future__ import annotations

import numpy as np

from .config import DeployConfig

try:                                                  # pragma: no cover
    from scipy.signal import butter, filtfilt as _scipy_filtfilt
    HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    HAVE_SCIPY = False


# ---------------------------------------------------------------------------
# Pinned coefficients for the shipped configuration (fs=100, 0.5-40 Hz, order 4).
# scipy designs these at import time when available; these values are the reference
# the design is checked against, and the fallback used when scipy is absent.
# ---------------------------------------------------------------------------
_PINNED_B = np.array([
    0.4143345084293455, 0.0, -1.657338033717382, 0.0, 2.486007050576073,
    0.0, -1.657338033717382, 0.0, 0.4143345084293455])
_PINNED_A = np.array([
    1.0, -1.5531413924368365, -1.2001834773273905, 1.8641081944818034,
    1.382401905539973, -1.1805056337537856, -0.750590630607623,
    0.26621212842669784, 0.17170549898199286])
_PINNED_KEY = (100.0, 0.5, 40.0, 4)


def design_bandpass(fs: float, lo: float, hi: float, order: int):
    """Butterworth band-pass coefficients.

    The low-pass edge is capped at 0.4*fs: at 100 Hz a configured 45 Hz would sit at
    0.9x Nyquist and the design becomes numerically unstable.
    """
    hi = min(hi, 0.4 * fs)
    if HAVE_SCIPY:
        b, a = butter(order, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band")
        if (fs, lo, hi, order) == _PINNED_KEY:
            drift = max(np.abs(b - _PINNED_B).max(), np.abs(a - _PINNED_A).max())
            assert drift < 1e-9, (
                f"scipy designed a different filter than the one this model was "
                f"trained with (max coefficient drift {drift:.2e}). Refusing to run.")
        return np.asarray(b, float), np.asarray(a, float)
    if (fs, lo, hi, order) != _PINNED_KEY:
        raise RuntimeError(
            f"scipy is unavailable and no pinned coefficients exist for "
            f"fs={fs} band=[{lo},{hi}] order={order}. Install scipy.")
    return _PINNED_B.copy(), _PINNED_A.copy()


# ---------------------------------------------------------------------------
# Pure-numpy filtfilt, byte-compatible with scipy's default (padtype='odd').
# Kept so the runtime still works on a minimal Jetson image with no scipy wheel.
# ---------------------------------------------------------------------------
def _lfilter_zi(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    n = max(len(a), len(b))
    a = np.r_[a, np.zeros(n - len(a))]
    b = np.r_[b, np.zeros(n - len(b))]
    companion = np.zeros((n - 1, n - 1))
    companion[0] = -a[1:] / a[0]
    companion[1:, :-1] = np.eye(n - 2)
    return np.linalg.solve(np.eye(n - 1) - companion.T, b[1:] - a[1:] * b[0])


def _lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray, zi: np.ndarray):
    """Direct-form II transposed, vectorised across the trailing (lead) axis."""
    n = len(b)
    # Column vectors so the length-(n-1) state broadcasts against the lead axis.
    bc = b[1:n - 1, None]
    ac = a[1:n - 1, None]
    y = np.empty_like(x)
    z = zi.copy()
    for m in range(x.shape[0]):
        xm = x[m]
        ym = b[0] * xm + z[0]
        y[m] = ym
        z[:-1] = bc * xm + z[1:] - ac * ym
        z[-1] = b[n - 1] * xm - a[n - 1] * ym
    return y, z


def _odd_ext(x: np.ndarray, n: int) -> np.ndarray:
    left = 2 * x[0] - x[n:0:-1]
    right = 2 * x[-1] - x[-2:-(n + 2):-1]
    return np.concatenate([left, x, right], axis=0)


def numpy_filtfilt(b, a, x: np.ndarray) -> np.ndarray:
    """Zero-phase filter along axis 0 of `x` (samples, leads)."""
    b = np.asarray(b, float)
    a = np.asarray(a, float)
    padlen = 3 * max(len(a), len(b))
    if x.shape[0] <= padlen:
        raise ValueError(f"signal too short to filter: {x.shape[0]} <= {padlen}")
    ext = _odd_ext(np.asarray(x, float), padlen)
    zi = _lfilter_zi(b, a)[:, None]
    y, _ = _lfilter(b, a, ext, zi * ext[0])
    y, _ = _lfilter(b, a, y[::-1], zi * y[-1])
    return y[::-1][padlen:-padlen]


def zero_phase_bandpass(x: np.ndarray, b, a, force_numpy: bool = False) -> np.ndarray:
    if HAVE_SCIPY and not force_numpy:
        return _scipy_filtfilt(b, a, np.asarray(x, float), axis=0)
    return numpy_filtfilt(b, a, x)


# ---------------------------------------------------------------------------
class Preprocessor:
    """Raw mV window -> normalised tensor the graph accepts."""

    def __init__(self, cfg: DeployConfig, force_numpy_filter: bool = False):
        self.cfg = cfg
        self.force_numpy_filter = force_numpy_filter
        lo, hi = cfg.bandpass_hz
        self.b, self.a = design_bandpass(cfg.fs_hz, lo, hi, cfg.bandpass_order)
        self.min_samples = 3 * max(len(self.a), len(self.b)) + 1

    # -- step 1 -------------------------------------------------------------
    def select_leads(self, x: np.ndarray) -> np.ndarray:
        """Take I, II, V1 out of a 12-lead frame; pass a 3-lead frame through."""
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError(f"expected (samples, leads), got shape {x.shape}")
        if x.shape[1] == self.cfg.n_leads:
            return x
        if x.shape[1] == 12:
            return x[:, self.cfg.lead_indices]
        raise ValueError(
            f"expected {self.cfg.n_leads} leads ({'/'.join(self.cfg.lead_names)}) "
            f"or all 12, got {x.shape[1]}")

    # -- steps 2-6 ----------------------------------------------------------
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """`x`: (samples, 3 or 12) raw mV at fs_hz. Returns (1, window, 3) float32."""
        x = self.select_leads(x).astype(np.float64, copy=True)

        # Guard before filtering: filtfilt on all-NaN input silently yields all-NaN.
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if x.shape[0] < self.min_samples:
            raise ValueError(
                f"need at least {self.min_samples} samples to filter, got {x.shape[0]}")

        x = zero_phase_bandpass(x, self.b, self.a, self.force_numpy_filter)
        x = (x - self.cfg.norm_mean_mv) / self.cfg.norm_std_mv
        np.clip(x, -self.cfg.clip_sd, self.cfg.clip_sd, out=x)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        w = self.cfg.window
        if x.shape[0] < w:                       # zero-pad at the END, as trained
            x = np.pad(x, ((0, w - x.shape[0]), (0, 0)))
        elif x.shape[0] > w:
            x = x[:w]
        return x.astype(np.float32)[None, ...]

    # -- diagnostics --------------------------------------------------------
    def signal_quality(self, x_raw: np.ndarray) -> dict:
        """Cheap acquisition sanity checks on the RAW window, before filtering.

        These do not gate the classification; they annotate it, so an operator can
        see that a confident-looking output came from a flat or railed electrode.
        """
        x = self.select_leads(np.asarray(x_raw, float))
        finite = np.isfinite(x)
        xf = np.where(finite, x, 0.0)
        sd = xf.std(axis=0)
        ptp = xf.max(axis=0) - xf.min(axis=0)
        flat = sd < 1e-4
        # 20 SD is where the model's own clip sits, so this is the same yardstick.
        railed = (np.abs((xf - self.cfg.norm_mean_mv) / self.cfg.norm_std_mv)
                  > self.cfg.clip_sd).mean(axis=0)
        notes = []
        for i, name in enumerate(self.cfg.lead_names):
            if flat[i]:
                notes.append(f"lead {name} is flat (SD {sd[i]:.2e} mV) — check electrode")
            elif sd[i] > 2.0:
                notes.append(f"lead {name} SD {sd[i]:.2f} mV is implausibly large")
            if railed[i] > 0.01:
                notes.append(f"lead {name} clipped on {railed[i]*100:.1f}% of samples")
        if not finite.all():
            notes.append(f"{(~finite).sum()} non-finite sample(s) replaced with 0")
        return {
            "sd_mv": {n: float(sd[i]) for i, n in enumerate(self.cfg.lead_names)},
            "ptp_mv": {n: float(ptp[i]) for i, n in enumerate(self.cfg.lead_names)},
            "clipped_fraction": {n: float(railed[i])
                                 for i, n in enumerate(self.cfg.lead_names)},
            "usable": not bool(flat.any()),
            "notes": notes,
        }

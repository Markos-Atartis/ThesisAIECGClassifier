"""Signal sources.

A source yields blocks of raw mV samples, shape (n, n_leads). The streaming loop
does not care where they come from, so the same code path serves a replayed
recording today and a live front end once the acquisition hardware is wired.

  FileSource       replay a .csv / .npy recording, optionally in real time
  SyntheticSource  a generated ECG-like signal — smoke-tests the whole chain with
                   no data and no hardware
  SerialSource     line-oriented ASCII or packed binary over a serial port, for a live
                   front end (not tested with hardware)

Every source declares `fs_hz` and `n_leads`, and the runtime asserts they match the
deployment contract rather than silently resampling.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np


class Source:
    """Base: iterate blocks of shape (n, n_leads) in mV."""

    fs_hz: float = 100.0
    n_leads: int = 3
    lead_names: List[str] = ["I", "II", "V1"]
    name: str = "source"
    finite: bool = True

    def blocks(self, block_size: int) -> Iterator[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
def read_recording(path: str | Path) -> tuple[np.ndarray, Optional[List[str]]]:
    """Load a recording as (samples, leads) float64 mV, plus column names if given.

    Accepts .npy, or text/.csv with optional '#' comment lines and an optional
    single header row naming the leads.
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        a = np.load(path)
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2:
            raise ValueError(f"{path}: expected 2-D (samples, leads), got {a.shape}")
        # Tolerate a transposed (leads, samples) array; ECG windows are always longer
        # in time than in leads.
        if a.shape[0] < a.shape[1]:
            a = a.T
        return a.astype(np.float64), None

    names: Optional[List[str]] = None
    rows: List[List[float]] = []
    # errors='replace': a stray byte in a comment line must not stop a recording
    # from being read. Numeric rows are ASCII, so data is never silently corrupted.
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in line.replace("\t", ",").split(",") if p != ""]
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                if names is None and not rows:
                    names = [p.strip() for p in parts]
                    continue
                raise ValueError(f"{path}: cannot parse line: {line[:80]!r}")
    if not rows:
        raise ValueError(f"{path}: no numeric rows found")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        bad = next(i for i, r in enumerate(rows) if len(r) != width)
        raise ValueError(f"{path}: row {bad} has {len(rows[bad])} columns, "
                         f"expected {width}")
    return np.asarray(rows, dtype=np.float64), names


class FileSource(Source):
    """Replay a recording from disk."""

    def __init__(self, path: str | Path, fs_hz: float = 100.0,
                 realtime: bool = False, loop: bool = False,
                 lead_names: Optional[List[str]] = None):
        self.path = Path(path)
        self.data, hdr = read_recording(self.path)
        self.fs_hz = fs_hz
        self.n_leads = self.data.shape[1]
        self.lead_names = lead_names or hdr or [f"ch{i}" for i in range(self.n_leads)]
        self.realtime = realtime
        self.loop = loop
        self.finite = not loop
        self.name = self.path.name

    @property
    def duration_s(self) -> float:
        return len(self.data) / self.fs_hz

    def blocks(self, block_size: int) -> Iterator[np.ndarray]:
        dt = block_size / self.fs_hz
        i = 0
        next_due = time.perf_counter()
        while True:
            if i >= len(self.data):
                if not self.loop:
                    return
                i = 0
            blk = self.data[i:i + block_size]
            i += block_size
            if self.realtime:
                next_due += dt
                lag = next_due - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
                else:
                    next_due = time.perf_counter()   # fell behind; resynchronise
            yield blk


# ---------------------------------------------------------------------------
class SyntheticSource(Source):
    """A crude but plausible ECG, for wiring up the pipeline with no data at all.

    NOT a physiological model and NOT a test of classification accuracy — use the
    demo recordings for that. This exists so `run_realtime.py --source synthetic`
    proves the ring buffer, the engine and the display all work.
    """

    def __init__(self, fs_hz: float = 100.0, bpm: float = 68.0,
                 noise_mv: float = 0.02, n_leads: int = 3,
                 lead_names: Optional[List[str]] = None, seed: int = 0):
        self.fs_hz = fs_hz
        self.bpm = bpm
        self.noise_mv = noise_mv
        self.n_leads = n_leads
        self.lead_names = lead_names or ["I", "II", "V1"][:n_leads]
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.finite = False
        self.name = f"synthetic {bpm:g} bpm"
        # Per-lead amplitude scaling, loosely matching PTB-XL lead SDs.
        self.gain = np.array([1.0, 1.0, 1.4])[:n_leads]

    @staticmethod
    def _beat(phase: np.ndarray) -> np.ndarray:
        """One cardiac cycle on phase in [0, 1): P, QRS, T."""
        def g(c, w, a):
            return a * np.exp(-0.5 * ((phase - c) / w) ** 2)
        return (g(0.16, 0.022, 0.12)            # P
                - g(0.242, 0.007, 0.15)         # Q
                + g(0.25, 0.008, 1.00)          # R
                - g(0.262, 0.009, 0.25)         # S
                + g(0.40, 0.040, 0.25))         # T

    def blocks(self, block_size: int) -> Iterator[np.ndarray]:
        period = 60.0 / self.bpm
        while True:
            t = self.t + np.arange(block_size) / self.fs_hz
            self.t = t[-1] + 1.0 / self.fs_hz
            beat = self._beat((t % period) / period)
            sig = beat[:, None] * self.gain[None, :]
            sig = sig + 0.05 * np.sin(2 * np.pi * 0.25 * t)[:, None]   # baseline sway
            sig = sig + self.rng.normal(0, self.noise_mv, sig.shape)
            yield sig


# ---------------------------------------------------------------------------
class SerialSource(Source):
    """Live acquisition over a serial port. Not tested with hardware.

    Two wire formats, both little-endian and both one frame per sample:

      ascii   one line per sample: "<lead0>,<lead1>,<lead2>\\n" in mV or in ADC
              counts (set `counts_to_mv`). Simplest to bring up. About 2 kB/s at
              100 Hz x 3 leads, so use 38400 baud or more.
      binary  `struct` format `fmt` per frame, e.g. "<3h" for three int16 counts.
              Use this if the MCU is already packing frames.

    The front end must deliver samples at exactly `fs_hz`; the model was trained at
    100 Hz and this class does not resample. If the MCU samples faster (e.g. 500 Hz
    to keep an anti-alias margin), decimate on the MCU with a proper low-pass, not by
    dropping samples here.
    """

    def __init__(self, port: str, baud: int = 115200, fs_hz: float = 100.0,
                 n_leads: int = 3, fmt: str = "ascii",
                 counts_to_mv: float = 1.0, binary_fmt: str = "<3h",
                 timeout: float = 2.0, lead_names: Optional[List[str]] = None):
        try:
            import serial
        except ImportError as e:                       # pragma: no cover
            raise ImportError(
                "SerialSource needs pyserial:  pip install pyserial") from e
        self.fs_hz = fs_hz
        self.n_leads = n_leads
        self.lead_names = lead_names or ["I", "II", "V1"][:n_leads]
        self.fmt = fmt
        self.counts_to_mv = counts_to_mv
        self.binary_fmt = binary_fmt
        self.name = f"serial {port}@{baud}"
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.dropped = 0

    def blocks(self, block_size: int) -> Iterator[np.ndarray]:
        import struct
        frame = struct.calcsize(self.binary_fmt) if self.fmt == "binary" else 0
        buf: List[List[float]] = []
        while True:
            if self.fmt == "ascii":
                raw = self.ser.readline().decode("ascii", "ignore").strip()
                if not raw:
                    self.dropped += 1
                    continue
                try:
                    vals = [float(v) * self.counts_to_mv
                            for v in raw.replace(";", ",").split(",")]
                except ValueError:
                    self.dropped += 1
                    continue
            else:
                pkt = self.ser.read(frame)
                if len(pkt) != frame:
                    self.dropped += 1
                    continue
                vals = [v * self.counts_to_mv
                        for v in struct.unpack(self.binary_fmt, pkt)]
            if len(vals) != self.n_leads:
                self.dropped += 1
                continue
            buf.append(vals)
            if len(buf) >= block_size:
                yield np.asarray(buf, dtype=np.float64)
                buf = []

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


def make_source(spec: str, fs_hz: float = 100.0, realtime: bool = True,
                loop: bool = False, **kw) -> Source:
    """`spec` is 'synthetic', 'serial:<port>[:<baud>]', or a path to a recording."""
    if spec == "synthetic":
        return SyntheticSource(fs_hz=fs_hz, **kw)
    if spec.startswith("serial:"):
        parts = spec.split(":")
        port = parts[1]
        baud = int(parts[2]) if len(parts) > 2 else 115200
        return SerialSource(port, baud, fs_hz=fs_hz, **kw)
    return FileSource(spec, fs_hz=fs_hz, realtime=realtime, loop=loop, **kw)

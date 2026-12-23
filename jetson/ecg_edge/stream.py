"""Real-time windowing.

The model consumes a complete 10 s window, because the band-pass is zero-phase
(`filtfilt`) and therefore non-causal — it cannot be applied to a partially filled
buffer. So the real-time behaviour is not "classify every sample", it is:

    fill a 10 s ring buffer  ->  every `stride` seconds, classify the whole buffer

with overlapping windows. At the default 1 s stride each 10 s window is re-scored
ten times as it passes through, and a new verdict appears once per second after an
initial 10 s fill.

The 10 s fill follows from the design: the model needs the whole window. It is separate
from compute latency, which benchmark.py measures.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import numpy as np

from .classify import Classifier, Result
from .sources import Source


class RingBuffer:
    """Fixed-length most-recent-samples buffer, (capacity, n_leads)."""

    def __init__(self, capacity: int, n_leads: int):
        self.capacity = capacity
        self.n_leads = n_leads
        self._buf = np.zeros((capacity, n_leads), dtype=np.float64)
        self._filled = 0
        self.total_samples = 0

    @property
    def is_full(self) -> bool:
        return self._filled >= self.capacity

    @property
    def fill_fraction(self) -> float:
        return min(1.0, self._filled / self.capacity)

    def push(self, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=np.float64)
        if block.ndim == 1:
            block = block[:, None]
        if block.shape[1] != self.n_leads:
            raise ValueError(f"source gives {block.shape[1]} leads, "
                             f"model expects {self.n_leads}")
        n = len(block)
        self.total_samples += n
        if n >= self.capacity:
            self._buf[:] = block[-self.capacity:]
            self._filled = self.capacity
            return
        self._buf[:-n] = self._buf[n:]
        self._buf[-n:] = block
        self._filled = min(self.capacity, self._filled + n)

    def window(self) -> np.ndarray:
        """Most recent `capacity` samples. Zero-padded at the FRONT until full."""
        return self._buf.copy()


@dataclass
class StreamEvent:
    index: int
    t_stream_s: float
    result: Result
    fill_fraction: float
    samples_seen: int


class Stream:
    """Drive a Classifier from a Source, emitting one event per stride."""

    def __init__(self, clf: Classifier, source: Source,
                 stride_s: float = 1.0, block_s: float = 0.1,
                 require_full: bool = True):
        cfg = clf.cfg
        if abs(source.fs_hz - cfg.fs_hz) > 1e-6:
            raise ValueError(
                f"source is {source.fs_hz:g} Hz but the model contract is "
                f"{cfg.fs_hz:g} Hz. Resample at the acquisition end, not here.")
        if source.n_leads not in (cfg.n_leads, 12):
            raise ValueError(
                f"source gives {source.n_leads} leads; expected {cfg.n_leads} "
                f"({'/'.join(cfg.lead_names)}) or all 12")
        self.clf = clf
        self.source = source
        self.stride = max(1, int(round(stride_s * cfg.fs_hz)))
        self.block = max(1, int(round(block_s * cfg.fs_hz)))
        self.require_full = require_full
        self.ring = RingBuffer(cfg.window, source.n_leads)
        self.n_events = 0

    def run(self, max_events: Optional[int] = None,
            on_event: Optional[Callable[[StreamEvent], None]] = None
            ) -> Iterator[StreamEvent]:
        since = 0
        for blk in self.source.blocks(self.block):
            self.ring.push(blk)
            since += len(blk)
            if since < self.stride:
                continue
            since = 0
            if self.require_full and not self.ring.is_full:
                continue
            res = self.clf.classify(self.ring.window())
            ev = StreamEvent(index=self.n_events,
                             t_stream_s=self.ring.total_samples / self.source.fs_hz,
                             result=res,
                             fill_fraction=self.ring.fill_fraction,
                             samples_seen=self.ring.total_samples)
            self.n_events += 1
            if on_event is not None:
                on_event(ev)
            yield ev
            if max_events is not None and self.n_events >= max_events:
                return

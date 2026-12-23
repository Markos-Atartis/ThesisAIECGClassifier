"""Inference backend.

Backend selection, best first:

  trt      a TensorRT engine (.plan) built ON THIS DEVICE by build_trt_engine.py.
           Fastest. Engines are specific to the GPU, TensorRT version and JetPack
           build, so one is never shipped pre-built — it is always built on target.
  ort-trt  onnxruntime with TensorrtExecutionProvider (JIT-compiles the graph; the
           first inference is slow, subsequent ones are fast).
  ort-cuda onnxruntime with CUDAExecutionProvider.
  ort-cpu  onnxruntime on the CPU cores. Always available.

The INT8 ONNX graph is the default weights file. It is a QDQ graph, so ORT-CPU runs
genuine int8 kernels and TensorRT reads the Q/DQ nodes as its quantisation scales
rather than needing a separate calibration pass.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import DeployConfig

_ORT_PROVIDER = {
    "ort-trt": "TensorrtExecutionProvider",
    "ort-cuda": "CUDAExecutionProvider",
    "ort-cpu": "CPUExecutionProvider",
}


def available_backends() -> List[str]:
    """Backends usable right now, best first."""
    out: List[str] = []
    try:
        import tensorrt  # noqa: F401
        import pycuda.driver  # noqa: F401
        out.append("trt")
    except Exception:
        pass
    try:
        import onnxruntime as ort
        have = set(ort.get_available_providers())
        for name, prov in _ORT_PROVIDER.items():
            if prov in have:
                out.append(name)
    except Exception:
        pass
    return out


class Engine:
    """Uniform `predict_logits(batch) -> (n, n_classes)` over every backend."""

    def __init__(self, cfg: DeployConfig, backend: str = "auto",
                 precision: str = "int8", model_path: Optional[str] = None,
                 verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose
        self.precision = precision

        if model_path is not None:
            self.model_path = Path(model_path)
        elif precision == "int8":
            self.model_path = cfg.model_dir / "lightx3ecg_int8.onnx"
        elif precision == "fp32":
            self.model_path = cfg.model_dir / "lightx3ecg_fp32.onnx"
        else:
            raise ValueError(f"precision must be 'int8' or 'fp32', got {precision!r}")

        avail = available_backends()
        if backend == "auto":
            # A prebuilt .plan beats everything, but only if it exists for this model.
            plan = self.model_path.with_suffix(".plan")
            if "trt" in avail and plan.exists():
                backend, self.model_path = "trt", plan
            elif avail:
                backend = avail[0] if avail[0] != "trt" else (
                    avail[1] if len(avail) > 1 else "ort-cpu")
            else:
                raise RuntimeError(
                    "no inference backend available — install onnxruntime "
                    "(see requirements.txt / jetson_setup.sh)")
        self.backend = backend

        if backend == "trt":
            self._init_trt()
        elif backend in _ORT_PROVIDER:
            self._init_ort()
        else:
            raise ValueError(f"unknown backend {backend!r}; available: {avail}")

        if self.verbose:
            print(f"[engine] {self.backend} · {self.model_path.name} "
                  f"({self.model_path.stat().st_size/1e6:.2f} MB)")

    # -- onnxruntime --------------------------------------------------------
    def _init_ort(self):
        import onnxruntime as ort
        if not self.model_path.exists():
            raise FileNotFoundError(f"model not found: {self.model_path}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # One window at a time: fewer threads beats more, and keeps latency stable.
        opts.intra_op_num_threads = 4
        providers = [_ORT_PROVIDER[self.backend]]
        if self.backend != "ort-cpu":
            providers.append("CPUExecutionProvider")   # fall back per-node
        self.sess = ort.InferenceSession(str(self.model_path), opts,
                                         providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self._trt = None

    # -- native TensorRT ----------------------------------------------------
    def _init_trt(self):                                   # pragma: no cover
        import tensorrt as trt
        import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
        import pycuda.driver as cuda

        logger = trt.Logger(trt.Logger.WARNING)
        with open(self.model_path, "rb") as f, trt.Runtime(logger) as rt:
            self.trt_engine = rt.deserialize_cuda_engine(f.read())
        if self.trt_engine is None:
            raise RuntimeError(
                f"could not deserialize {self.model_path}. A .plan is tied to the "
                f"GPU and TensorRT version that built it — rebuild with "
                f"build_trt_engine.py on this device.")
        self.context = self.trt_engine.create_execution_context()
        self.cuda = cuda
        self.trt = trt
        self._trt = True
        self._trt_bufs = {}

    def _trt_run(self, batch: np.ndarray) -> np.ndarray:    # pragma: no cover
        trt, cuda = self.trt, self.cuda
        n = batch.shape[0]
        in_name = self.trt_engine.get_tensor_name(0)
        out_name = self.trt_engine.get_tensor_name(1)
        self.context.set_input_shape(in_name, batch.shape)
        out_shape = tuple(self.context.get_tensor_shape(out_name))

        key = (n,)
        if key not in self._trt_bufs:
            d_in = cuda.mem_alloc(int(np.prod(batch.shape)) * 4)
            d_out = cuda.mem_alloc(int(np.prod(out_shape)) * 4)
            self._trt_bufs[key] = (d_in, d_out,
                                   np.empty(out_shape, dtype=np.float32))
        d_in, d_out, host_out = self._trt_bufs[key]

        stream = cuda.Stream()
        cuda.memcpy_htod_async(d_in, np.ascontiguousarray(batch, np.float32), stream)
        self.context.set_tensor_address(in_name, int(d_in))
        self.context.set_tensor_address(out_name, int(d_out))
        self.context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(host_out, d_out, stream)
        stream.synchronize()
        return host_out.copy()

    # -- public -------------------------------------------------------------
    def predict_logits(self, batch: np.ndarray) -> np.ndarray:
        """`batch`: (n, window, n_leads) float32 -> (n, n_classes) logits."""
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        if batch.ndim != 3 or batch.shape[1:] != (self.cfg.window, self.cfg.n_leads):
            raise ValueError(
                f"expected (n, {self.cfg.window}, {self.cfg.n_leads}), "
                f"got {batch.shape}")
        if self._trt:
            return self._trt_run(batch)
        return self.sess.run([self.output_name], {self.input_name: batch})[0]

    def warmup(self, n: int = 8) -> float:
        """Run the graph a few times so the first real window is not the slow one."""
        x = np.zeros((1, self.cfg.window, self.cfg.n_leads), dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(n):
            self.predict_logits(x)
        dt = time.perf_counter() - t0
        if self.verbose:
            print(f"[engine] warmup {n} passes in {dt*1e3:.0f} ms")
        return dt

    def benchmark(self, n: int = 200, batch: int = 1) -> dict:
        x = np.random.randn(batch, self.cfg.window,
                            self.cfg.n_leads).astype(np.float32)
        self.predict_logits(x)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.predict_logits(x)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.asarray(ts)
        return {
            "backend": self.backend, "precision": self.precision, "batch": batch,
            "n": n, "mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)),
            "sd_ms": float(ts.std()), "min_ms": float(ts.min()),
            "p95_ms": float(np.percentile(ts, 95)),
            "p99_ms": float(np.percentile(ts, 99)), "max_ms": float(ts.max()),
        }

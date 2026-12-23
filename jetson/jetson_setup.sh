#!/usr/bin/env bash
# One-time setup on a Jetson (JetPack 5.x / 6.x, Ubuntu 20.04/22.04).
#
#   chmod +x jetson_setup.sh && ./jetson_setup.sh
#
# Deliberately uses the SYSTEM python3, because TensorRT, CUDA and cuDNN are
# installed system-wide by JetPack and are invisible inside a plain venv. If you want
# a venv:  python3 -m venv --system-site-packages .venv
set -euo pipefail

cd "$(dirname "$0")"
echo "=== 3-lead ECG classifier: Jetson setup ==="

if [ -r /proc/device-tree/model ]; then
  echo "device: $(tr -d '\0' < /proc/device-tree/model)"
else
  echo "device: not a Jetson (that is fine — everything here runs on CPU too)"
fi
echo "python: $(python3 --version)  arch: $(uname -m)"

echo
echo "--- system packages ---"
sudo apt-get update -qq
sudo apt-get install -y python3-pip python3-numpy python3-scipy

echo
echo "--- inference backend ---"
if python3 -c "import onnxruntime" 2>/dev/null; then
  echo "onnxruntime $(python3 -c 'import onnxruntime;print(onnxruntime.__version__)') already present"
else
  # The PyPI onnxruntime-gpu wheel is x86_64 only. On aarch64 install the plain CPU
  # wheel here, and swap in an onnxruntime-gpu wheel built for your JetPack later if
  # you want the CUDA/TensorRT execution providers:
  #   https://elinux.org/Jetson_Zoo#ONNX_Runtime
  python3 -m pip install --user "onnxruntime>=1.15" || {
    echo "pip install failed — try: sudo apt-get install python3-onnxruntime"; exit 1; }
fi

echo
echo "--- optional: native TensorRT ---"
if python3 -c "import tensorrt" 2>/dev/null; then
  echo "tensorrt $(python3 -c 'import tensorrt;print(tensorrt.__version__)') available"
  python3 -c "import pycuda" 2>/dev/null || {
    echo "installing pycuda (needed for the native TRT backend)"
    python3 -m pip install --user pycuda || echo "  pycuda failed — the ORT backends still work"; }
  echo
  echo "To build an engine (a few minutes, must run on this device):"
  echo "    python3 build_trt_engine.py --precision int8"
else
  echo "tensorrt not importable — skipping. The ONNX Runtime backends still work."
fi

echo
echo "--- performance mode ---"
if command -v nvpmodel >/dev/null 2>&1; then
  echo "For repeatable benchmarks, pin the clocks first:"
  echo "    sudo nvpmodel -m 0 && sudo jetson_clocks"
fi

echo
echo "--- acceptance test ---"
python3 self_test.py

echo
echo "=== setup complete ==="
echo "Try:"
echo "    python3 run_realtime.py --source synthetic --duration 30"
echo "    python3 run_file.py recording.csv"
echo "    python3 benchmark.py --json bench_jetson.json"

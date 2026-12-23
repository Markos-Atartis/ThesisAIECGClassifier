"""3-lead ECG classification: the runtime for an NVIDIA Jetson or any other computer.

A small, dependency-light package that reproduces the training-time preprocessing
contract exactly and runs the quantised LightX3ECG graph.

    from ecg_edge import Classifier
    clf = Classifier()                      # loads model/ + deploy_config.json
    result = clf.classify(window_mv)        # (1000, 3) float32, raw mV, 100 Hz
    print(result.summary())

Everything the device needs to agree with the host is in `model/deploy_config.json`;
nothing in this package hard-codes a constant that the config also carries.
"""

from .config import DeployConfig, load_config
from .preprocess import Preprocessor
from .engine import Engine, available_backends
from .classify import Classifier, Result, ClassFinding

__version__ = "1.0.0"
__all__ = [
    "DeployConfig", "load_config", "Preprocessor", "Engine",
    "available_backends", "Classifier", "Result", "ClassFinding",
]

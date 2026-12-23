"""Build the band-pass-filtered signal caches that the rest of the repository reads.

    python prepare_data.py                  # 100 Hz, leads I/II/V1 - the main model
    python prepare_data.py 100hz_12lead     # all 12 leads - the distillation teacher
    python prepare_data.py 500hz_3lead      # 500 Hz reference and architecture comparison
    python prepare_data.py all

PTB-XL v1.0.1 is expected in data/ptb-xl/, or wherever the PTBXL_DIR environment variable
points. A cache holds every record that has at least one diagnostic superclass, filtered but
NOT normalised: the normalisation constants come from the training folds, so each script
applies them after splitting.

This module also holds what the scripts share: paths, class order, label mapping and the
choice of compute device.
"""
import argparse
import ast
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PTBXL_DIR", ROOT / "data" / "ptb-xl"))
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

CLASS_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]
N_LABELLED = 21430          # records with a diagnostic superclass in PTB-XL v1.0.1

# PTB-XL lead order is I II III aVR aVL aVF V1..V6, so I/II/V1 are columns 0, 1 and 6.
# The upper band edge drops to 40 Hz at 100 Hz sampling because 45 Hz would sit at
# 0.9 x Nyquist, where the filter design is numerically unstable.
SETS = {
    "100hz_3lead":  {"fs": 100.0, "window": 1000, "file_col": "filename_lr",
                     "leads": [0, 1, 6], "band": (0.5, 40.0)},
    "100hz_12lead": {"fs": 100.0, "window": 1000, "file_col": "filename_lr",
                     "leads": list(range(12)), "band": (0.5, 40.0)},
    "500hz_3lead":  {"fs": 500.0, "window": 5000, "file_col": "filename_hr",
                     "leads": [0, 1, 6], "band": (0.5, 45.0)},
}


# ---------------------------------------------------------------- shared helpers
def get_device():
    """CUDA if present, else DirectML (AMD/Intel GPUs on Windows), else the CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        return torch_directml.device()
    except ImportError:
        return torch.device("cpu")


def load_metadata(min_likelihood=0.0):
    """PTB-XL metadata with a `superclass` column: a sorted list, empty if none applies.

    The values in `scp_codes` are likelihoods, and 0 means "not assigned" rather than
    "absent". The default therefore applies no likelihood filter, like the official
    PTB-XL benchmark.
    """
    if not (DATA_DIR / "ptbxl_database.csv").exists():
        raise SystemExit(f"PTB-XL not found in {DATA_DIR}\n"
                         "Download v1.0.1 from https://physionet.org/content/ptb-xl/1.0.1/ and "
                         "unpack it there, or set PTBXL_DIR to the folder that holds "
                         "ptbxl_database.csv.")
    df = pd.read_csv(DATA_DIR / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(DATA_DIR / "scp_statements.csv", index_col=0)
    to_class = scp[scp.diagnostic == 1.0]["diagnostic_class"].dropna().to_dict()
    df["superclass"] = df["scp_codes"].apply(
        lambda s: sorted({to_class[c] for c, lik in ast.literal_eval(s).items()
                          if c in to_class and lik >= min_likelihood}))
    return df


def labelled_records():
    """The records the study uses: every one with at least one diagnostic superclass."""
    df = load_metadata()
    df = df[df["superclass"].map(len) > 0].copy()
    if len(df) != N_LABELLED:
        print(f"WARNING: {len(df)} labelled records, expected {N_LABELLED}. This is not "
              "PTB-XL v1.0.1, so results will differ from the published ones.")
    return df


def read_signal(filename, spec):
    """One record's raw signal in mV, shape (samples, leads)."""
    import wfdb
    return wfdb.rdrecord(str(DATA_DIR / filename)).p_signal[:, spec["leads"]]


def bandpass(sig, spec):
    """Order-4 Butterworth, zero-phase, then fitted to the window (zero-padded at the end)."""
    nyq = 0.5 * spec["fs"]
    b, a = butter(4, [spec["band"][0] / nyq, spec["band"][1] / nyq], btype="band")
    sig = np.nan_to_num(filtfilt(b, a, sig, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    if len(sig) < spec["window"]:
        sig = np.pad(sig, ((0, spec["window"] - len(sig)), (0, 0)))
    return sig[:spec["window"]]


# ---------------------------------------------------------------- caches
def cache_paths(name):
    return CACHE_DIR / f"{name}.npy", CACHE_DIR / f"{name}_ids.npy"


def load_cache(name, mmap=False):
    """Signals (records, window, leads) as float32 mV and their ecg_ids. Built on first use."""
    x_path, id_path = cache_paths(name)
    if not (x_path.exists() and id_path.exists()):
        build(name)
    ids = np.load(id_path)
    if not np.array_equal(ids, labelled_records().index.values):
        raise RuntimeError(f"{id_path} does not match the PTB-XL metadata in {DATA_DIR}; "
                           f"delete {x_path} and rebuild it")
    return np.load(x_path, mmap_mode="r" if mmap else None), ids


def _fill(path, name, start, files):
    X = np.load(path, mmap_mode="r+")
    for i, fn in enumerate(files, start):
        X[i] = bandpass(read_signal(fn, SETS[name]), SETS[name])
    X.flush()
    return len(files)


def build(name, workers=None):
    from tqdm import tqdm
    spec, df = SETS[name], labelled_records()
    files = df[spec["file_col"]].tolist()
    x_path, id_path = cache_paths(name)
    CACHE_DIR.mkdir(exist_ok=True)
    shape = (len(files), spec["window"], len(spec["leads"]))
    print(f"{name}: {shape}, {spec['band'][0]}-{spec['band'][1]} Hz -> {x_path}")

    # Written under a temporary name, so an interrupted build never looks finished.
    tmp = x_path.with_suffix(".partial.npy")
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape).flush()
    step = 256
    with ProcessPoolExecutor(workers or min(8, os.cpu_count() or 1)) as pool:
        jobs = [pool.submit(_fill, tmp, name, i, files[i:i + step])
                for i in range(0, len(files), step)]
        with tqdm(total=len(files), unit="rec") as bar:
            for job in as_completed(jobs):
                bar.update(job.result())
    np.save(id_path, df.index.values)
    os.replace(tmp, x_path)


def main():
    ap = argparse.ArgumentParser(description="Build the filtered PTB-XL signal caches.")
    ap.add_argument("sets", nargs="*", default=["100hz_3lead"], metavar="SET",
                    help=f"{', '.join(SETS)} or all (default: 100hz_3lead)")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: up to 8)")
    args = ap.parse_args()
    names = list(SETS) if "all" in args.sets else args.sets
    unknown = [n for n in names if n not in SETS]
    if unknown:
        ap.error(f"unknown set {unknown[0]!r}; choose from {', '.join(SETS)} or all")
    for name in names:
        if cache_paths(name)[0].exists():
            print(f"{name}: already built")
        else:
            build(name, args.workers)


if __name__ == "__main__":
    main()

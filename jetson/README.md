# Runtime for the Jetson

Takes 10 s of raw 3-lead ECG (I, II, V1) at 100 Hz and reports five independent findings:
normal (NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance (CD) and
hypertrophy (HYP). It needs only NumPy and ONNX Runtime, so it also runs on a PC. SciPy makes the
filter faster.

> **Research prototype. Not a medical device and not for diagnostic use.**

All timings below come from a PC. The [paper](../README.md) reports latency and power on a Jetson Orin
Nano Super. The native TensorRT backend (`trt`) in this folder has not been rerun on a device in its
current form. `benchmark.py` measures the device you run it on.

## Quick start

Copy this folder to the device, then:

```bash
./jetson_setup.sh                                          # once: installs packages, runs the self-test
python3 self_test.py
python3 run_realtime.py --source synthetic --duration 30   # needs no data and no hardware
python3 run_file.py recording.csv                          # classify a recording
python3 benchmark.py --json bench_jetson.json              # latency on this device
```

`self_test.py` can also check the results on three real recordings. They come from PTB-XL and are not
in the repository. To create them, run `python jetson/make_demo_data.py` on the computer that has the
dataset (see the [main README](../README.md)) before you copy the folder.

| File | Purpose |
|---|---|
| `model/` | FP32 and INT8 networks, and `deploy_config.json` with every constant the runtime needs |
| `ecg_edge/` | the package: preprocessing, inference backends, thresholds, signal sources, streaming |
| `run_file.py`, `run_realtime.py` | classify a file, or a live or replayed stream |
| `self_test.py`, `benchmark.py` | acceptance test, latency measurement |
| `build_trt_engine.py` | build a TensorRT engine on the device |
| `make_demo_data.py` | write the demo recordings from PTB-XL |

## The model

One LightX3ECG network with 622,214 parameters (90.6 million multiply-accumulates per window): the
first of the five ensemble members, without test-time shifts. Scores on the 2,163 records of the
PTB-XL test fold, from `../quantise.py`:

| | File | Macro-F1 | Macro-AUROC | Macro-AP | Decisions changed |
|---|---|---|---|---|---|
| FP32 | 2.55 MB | 0.7144 | 0.9098 | 0.7837 | – |
| INT8 (default) | 0.92 MB | 0.7129 | 0.9098 | 0.7799 | 120 of 10,815 |

INT8 costs hypertrophy the most: its F1 drops from 0.542 to 0.530.

## Input

| | |
|---|---|
| Sampling rate | exactly 100 Hz; the runtime does not resample |
| Window | 1000 samples (10 s). Shorter files are zero-padded at the end, longer ones split into overlapping windows |
| Leads | I, II, V1 in that order, or all 12 in PTB-XL order |
| Units | millivolts, **raw**: no filtering, scaling or automatic gain |
| Files | `.csv` with one row per sample and optional `#` comments and header, or `.npy` |

## Preprocessing

`model/deploy_config.json` fixes the steps and their order. The runtime applies them exactly as in
training:

1. select leads I, II and V1
2. band-pass 0.5–40 Hz, Butterworth order 4, **zero-phase** (forwards and backwards)
3. subtract the training mean of each lead and divide by its standard deviation
4. clip at ±20 standard deviations, replace invalid values by 0, fit to 1000 samples

Two of these are easy to get wrong:

* **The filter needs the complete window.** That is why the runtime scores a full 10 s buffer instead
  of single samples. Running the same filter forwards only lowers macro-F1 from 0.713 to 0.530.
* **The constants in step 3 are global.** Normalising each record by itself removes the amplitude,
  which hypertrophy is diagnosed from. In an ablation at 500 Hz it cost 0.015 macro-F1 and 0.057 F1 on
  HYP.

## Output

```
VERDICT: ABNORMAL
  1 finding(s) above threshold: CD (Conduction disturbance, p=1.000). Strongest: CD at HIGH confidence (1.00).

Per-class detail (multi-label: independent yes/no per class)
  NORM  Normal ECG               p=0.001 (cal 0.003)  thr=0.425  negative conf 0.99 HIGH
  MI    Myocardial infarction    p=0.004 (cal 0.005)  thr=0.375  negative conf 0.99 HIGH
  STTC  ST/T change              p=0.018 (cal 0.025)  thr=0.360  negative conf 0.93 HIGH
  CD    Conduction disturbance   p=1.000 (cal 1.000)  thr=0.345  POSITIVE conf 1.00 HIGH
  HYP   Hypertrophy              p=0.136 (cal 0.130)  thr=0.305  negative conf 0.57 MODERATE
```

The five classes are separate yes/no questions, so the probabilities do not add up to 1.

| Field | Meaning |
|---|---|
| `probability` | sigmoid output of the network |
| `calibrated_probability` | the same after per-class Platt scaling. Show this one to people |
| `threshold`, `positive` | the class's own threshold and the resulting decision |
| `confidence` | distance from the threshold, 0 to 1. It is confidence in the *decision*, not a probability of disease: a clear negative also scores high |

The scaling constants and their thresholds were fitted on the validation predictions of the
five-member ensemble, not of this single model. On the test fold they still improve this model's Brier
score from 0.095 to 0.090 at the same macro-F1 (0.713).

The verdict is `NORMAL`, `ABNORMAL`, `INDETERMINATE` (no class reached its threshold) or
`UNRELIABLE — SIGNAL QUALITY` (a lead is flat). If NORM and a pathology both exceed their thresholds,
the verdict is `ABNORMAL` with a warning.

`run_file.py --json` and `run_realtime.py --jsonl` write every field. From Python:

```python
from ecg_edge import Classifier

clf = Classifier()                  # load once, then reuse
result = clf.classify(window_mv)    # (1000, 3) array of raw mV at 100 Hz
print(result.verdict, result.positives, result.by_name("HYP").calibrated_probability)
```

## Timing

The first verdict appears after 10 s, when the window is full. After that there is one per second
(`--stride`). Computing adds little: on a desktop PC (Ryzen 7 7800X3D, ONNX Runtime on the CPU), one
window takes about 2 ms from raw signal to verdict. On that CPU, INT8 is slower than FP32 (1.6 ms
against 1.1 ms for the network alone), so its benefit there is file size, not speed.

## Acquisition faults

`../robustness.py` applies faults to every test record. Macro-F1 of the INT8 model, 0.713 without a
fault:

| Fault | Macro-F1 | Change |
|---|---|---|
| Lead I / II / V1 flat | 0.677 / 0.628 / 0.662 | −0.036 / −0.085 / −0.051 |
| Lead I / II / V1 replaced by 0.5 mV noise | 0.462 / 0.380 / 0.515 | −0.251 / −0.333 / −0.197 |
| Lead I inverted | 0.403 | −0.310 |
| Leads I and II swapped | 0.641 | −0.072 |
| 50 Hz mains, 0.5 mV | 0.714 | +0.001 |
| 60 Hz mains, 0.5 mV, sampled at 100 Hz | 0.353 | −0.360 |

Flat leads are flagged as `UNRELIABLE`. **The runtime does not detect inverted or swapped electrodes.**

## Connecting a front end

The three leads need electrodes RA, LA, LL and V1 plus the reference RL:
I = LA − RA, II = LL − RA, V1 = V1 electrode − (RA + LA + LL) / 3.

* **Avoid aliasing.** Sampled at 100 Hz, 60 Hz mains appears at 40 Hz, inside the pass band, with the
  effect shown above. A third-order 40 Hz analogue filter attenuates it by only about 11 dB. Sample
  faster, for example at 500 Hz, then low-pass and decimate to 100 Hz before the runtime. Do not apply
  your own 0.5–40 Hz band-pass as well.
* **Check polarity.** In lead II the QRS complex should point up. In 94% of the normal test records
  the largest positive value exceeds the largest negative one.
* **Serial port:** `--source serial:/dev/ttyTHS1:115200` reads one line `I,II,V1` in mV per sample and
  needs `pyserial`. `SerialSource` in `ecg_edge/sources.py` also reads binary frames and converts ADC
  counts. It has been tested with simulated data only.

## Backends

`--backend auto` uses the first one available:

| Backend | Runs on |
|---|---|
| `trt` | a TensorRT engine that `build_trt_engine.py` built on this device; needs `pycuda` |
| `ort-trt`, `ort-cuda` | the GPU through ONNX Runtime. PyPI has no GPU build for the Jetson, so install one made for your JetPack version |
| `ort-cpu` | the CPU, always available |

A TensorRT engine works only with the GPU and TensorRT version that built it, so none is included.

## Limitations

* Three leads leave the anterior and lateral chest leads (V2–V6) unobserved.
* Hypertrophy is the weakest class (F1 0.530) and the most sensitive to amplitude errors.
* The model was trained and tested on PTB-XL only, not on recordings from other devices.

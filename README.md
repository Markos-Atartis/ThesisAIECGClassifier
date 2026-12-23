# 3-lead ECG classification for edge devices

A compact neural network that reads 10 seconds of ECG from three leads (I, II and V1) and reports five
diagnostic groups: normal, myocardial infarction, ST/T change, conduction disturbance and hypertrophy.
The deployed model has 622,214 parameters and is a 0.92 MB INT8 ONNX file.

This repository contains the code and results for training it on
[PTB-XL](https://physionet.org/content/ptb-xl/1.0.1/), testing the main design choices, and running it
on an NVIDIA Jetson. It accompanies the paper:

> M. Atartis, L. Atartis and K. Y. Chan, "Recovering Diagnostic Information from Simplified Hardware: A
> Low-Cost, Real-Time 3-Lead ECG AI Classification System on an Embedded Edge Device", submitted to
> *Sensors* (manuscript sensors-4830225, under review), 2026.

> **Research prototype. Not a medical device and not for diagnostic use.**

## Results

Scores on the PTB-XL test fold: 2,163 records from patients who appear in neither the training nor the
validation folds.

| Model | Macro-F1 | Macro-AUROC |
|---|---|---|
| Ensemble of five models, averaged over five small time shifts | 0.7218 | 0.9142 |
| The five models on their own, mean ± SD | 0.7181 ± 0.0008 | 0.9116 ± 0.0008 |
| Deployed model (one of the five, no time shifts), FP32, 2.55 MB | 0.7144 | 0.9098 |
| Deployed model, INT8, 0.92 MB | 0.7129 | 0.9098 |

| Class | Test records | Ensemble F1 | Ensemble AUROC | Deployed INT8 F1 |
|---|---|---|---|---|
| Normal (NORM) | 964 | 0.851 | 0.943 | 0.850 |
| Myocardial infarction (MI) | 553 | 0.707 | 0.902 | 0.702 |
| ST/T change (STTC) | 523 | 0.733 | 0.924 | 0.728 |
| Conduction disturbance (CD) | 498 | 0.759 | 0.928 | 0.755 |
| Hypertrophy (HYP) | 263 | 0.559 | 0.874 | 0.530 |

For context, the best **12-lead** network in the PTB-XL benchmark [3] reaches a macro-AUROC of 0.930 on
the same five classes.

### What the experiments showed

| Question | Finding |
|---|---|
| Does 100 Hz sampling cost accuracy compared with 500 Hz? | No significant difference (macro-F1 +0.003, 95% CI −0.005 to +0.011), with 24% less computation. |
| Should each record be normalised by itself? | No. It cost 0.015 macro-F1, and 0.057 F1 on hypertrophy, which is diagnosed from amplitude (one model each, 500 Hz). Comparing the five-model ensemble with a single per-record model instead gives 0.023 and 0.070. |
| Is the chosen network more accurate than a plain CNN or a CNN-LSTM? | **No.** At 500 Hz the CNN reached a significantly higher macro-AUROC (0.919 against 0.912). The chosen design needs 4.7 to 5.9 times less computation, but it missed the criteria set in advance for preferring it. See the [full comparison](arch_compare/REPORT.md). |
| Does a 12-lead teacher network improve the 3-lead model? | No significant change with the setting chosen on the validation fold (macro-F1 −0.003 ± 0.004 over three seeds). Another setting gained 0.002, but was picked after seeing the test scores. |
| Does self-supervised pre-training help? | No measurable gain in one run each (macro-F1 0.719 with, 0.717 without; macro-AUROC 0.910 for both). |
| Which recording faults hurt most? | Inverted electrodes, noisy leads and 60 Hz mains sampled without an anti-alias filter: each costs 0.2 to 0.5 macro-F1. See the [fault table](jetson/README.md#acquisition-faults). |

## Contents

| Path | Contents |
|---|---|
| `prepare_data.py` | reads PTB-XL, maps the labels, filters the signals |
| `train_lightx3ecg.ipynb` | main experiment: hyperparameter search, training, evaluation, calibration, ONNX export |
| `quantise.py` | INT8 and FP16 conversion, scores of the deployed model |
| `robustness.py` | effect of acquisition faults on the deployed model |
| `train_distillation.py` | 12-lead teacher, 3-lead student |
| `arch_compare/` | ResNet, CNN and CNN-LSTM compared with equal search budgets |
| `jetson/` | the deployed models and the [runtime](jetson/README.md) for the Jetson or a PC |
| `results/` | saved predictions, metrics and search databases behind the numbers above |

Not included: the PTB-XL recordings, the PyTorch checkpoints and the code of the pre-training
experiment (only its results are here).

## Setup

You need Python 3.12.

```bash
git clone https://github.com/Markos-Atartis/ThesisAIECGClassifier.git
cd ThesisAIECGClassifier
pip install -r requirements.txt
```

Open the notebook in VS Code or in Jupyter (`pip install jupyterlab`).

Training uses an NVIDIA GPU if PyTorch finds one, otherwise an AMD or Intel GPU on Windows through
DirectML (`pip install torch-directml==0.2.5.dev240914`), otherwise the CPU. The published models were
trained with DirectML on an AMD RX 9070 XT. Training on an NVIDIA GPU has not been tested.

**Data.** Download PTB-XL **v1.0.1** from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.1/) and
unpack it so that `data/ptb-xl/ptbxl_database.csv` exists, or set the environment variable `PTBXL_DIR`
to the folder that holds that file. Then filter the signals once, which takes a minute or two:

```bash
python prepare_data.py
```

## Reproducing the results

The saved predictions make most results reproducible without training.

| To reproduce | Run | Needs |
|---|---|---|
| Ensemble scores, calibration, 100 Hz against 500 Hz | `train_lightx3ecg.ipynb`, unchanged | PTB-XL |
| The deployed INT8 model and its scores | `python quantise.py` | PTB-XL |
| Effect of acquisition faults | `python robustness.py` | PTB-XL |
| Architecture comparison: report and figures | `python arch_compare/report.py` | – |
| Distillation result | `python train_distillation.py --stage report` | – |

To train from scratch:

| Experiment | Run |
|---|---|
| Main ensemble | set `run_tag` in Block 0 of the notebook to a new name, then run it |
| Distillation | `python train_distillation.py --stage teacher --run NAME`, then the same with `--stage kd` |
| Architecture comparison | `pwsh arch_compare/run_all.ps1` (about 60 hours on the GPU above; see the note in the script) |

Retraining on DirectML does not give bit-identical results. Expect changes of about 0.001 in macro-F1.

To run the deployed model on your own recordings, see [`jetson/README.md`](jetson/README.md). That needs
neither PyTorch nor PTB-XL.

## Method

* **Labels.** PTB-XL's diagnostic codes are mapped to the five groups without a likelihood filter, as in
  the benchmark [3]. That gives 21,430 of the 21,837 records at least one label. 24% have several, so the
  network has five independent outputs.
* **Split.** The official patient-disjoint folds: 1–8 for training (17,111 records), 9 for validation
  (2,156), 10 for testing (2,163).
* **Preprocessing.** Zero-phase Butterworth band-pass (0.5–40 Hz), then normalisation with one mean and
  standard deviation per lead from the training folds, which preserves amplitude.
* **Network.** LightX3ECG [2]: one small residual network per lead with squeeze-and-excitation, combined
  by attention over the leads. Kernel size and stem were tuned again for 100 Hz.
* **Evaluation.** Decision thresholds are tuned per class on the validation fold and applied unchanged to
  the test fold.

## Limitations

* The model was trained and tested on one dataset, not on recordings from other hospitals or devices.
* Three leads leave most of the chest leads unobserved.
* Hypertrophy is clearly the weakest class.
* The timings in this repository come from a desktop PC. The paper reports latency and power on a Jetson
  Orin Nano Super; its measurement logs and the Arduino replay code are not included here.

## Licence

The code and the trained models are released under the [MIT licence](LICENSE). The labels and record
numbers in `results/` and `arch_compare/` come from PTB-XL (CC BY 4.0).

## Citation

If you use this code, please cite the paper named at the top; [`CITATION.cff`](CITATION.cff) has the
details. It builds on these works:

1. P. Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset", *Scientific Data*
   7, 154 (2020). [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6). Dataset,
   version 1.0.1: [doi:10.13026/x4td-x982](https://doi.org/10.13026/x4td-x982).
2. K. H. Le et al., "LightX3ECG: A lightweight and explainable deep learning system for 3-lead
   electrocardiogram classification", *Biomedical Signal Processing and Control* 85, 104963 (2023).
   [doi:10.1016/j.bspc.2023.104963](https://doi.org/10.1016/j.bspc.2023.104963)
3. N. Strodthoff et al., "Deep learning for ECG analysis: Benchmarks and insights from PTB-XL", *IEEE
   Journal of Biomedical and Health Informatics* 25(5), 1519–1528 (2021).
   [doi:10.1109/JBHI.2020.3022989](https://doi.org/10.1109/JBHI.2020.3022989)

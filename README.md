# CSL7620 Machine Learning — Assignment 3


**Sahil Sihag** · Roll number **M26MAC008** · Seed **26008** (all digits of the roll number, in order)

A reproducible, modular implementation of the assignment experiments using CIFAR-10. All question scripts share the same dataset split, models, preprocessing, training utilities, metrics, plotting, checkpoint and output helpers.

## Repository layout

```text
cifar10_assignment_repo/
├── config.py                   # seed, device, paths, options
├── q1_mlp.py                   # MLP/CNN comparison + noisy-label memorisation
├── q2_cnn_vs_mlp.py             # clean / pixel-permuted / block-shuffled tests
├── q3_autoencoders.py            # reconstruction, denoising, representation probes
├── q4_svm_clustering.py          # kernel SVM, hard pairs, clustering (bonus)
├── smoke_test.py                # fast checks; no download/full training
├── common/
│   ├── data.py                  # CIFAR-10 split, transforms, noise
│   ├── models.py                # MLP, CNN, convolutional AE
│   ├── training.py              # training/evaluation loops
│   ├── metrics.py               # accuracy, confidence, ECE, confusion matrix
│   ├── plotting.py               # plots and image grids
│   └── utils.py                  # logging, JSON, checkpoints, timers
├── data/                         # downloaded dataset (ignored by git)
└── outputs/                      # results, plots, logs, checkpoints (ignored)
```

## Setup

Python 3.10+ is recommended.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installing PyTorch for a CUDA GPU, follow the official PyTorch install selector for the correct CUDA wheel first, then install the remaining requirements.

## Configure the seed

Set `ROLL_SEED` to the numeric part of your roll number, or edit the `SEED` fallback in `config.py`. The seed is used for split construction, model initialization, transformations and probe selection.

PowerShell:

```powershell
$env:ROLL_SEED="26008"
```

Bash:

```bash
export ROLL_SEED=26008
```

## Check the repository before running

```bash
python smoke_test.py
```

This tests imports, transformations, forward passes, parameter matching, and a tiny training loop. It does not download CIFAR-10.

## Run experiments

Run from the repository root, in order:

```bash
python q1_mlp.py
python q2_cnn_vs_mlp.py
python q3_autoencoders.py
python q4_svm_clustering.py   # bonus
```

Or run a chosen sequence using the helper:

```bash
python run_all.py --questions q1 q2 q3 q4
```

- Q1 and Q2 download CIFAR-10 automatically if it is not present.
- Q3 requires the selected clean CNN checkpoint created by Q2(a).
- Q4 requires the selected autoencoder checkpoint and Q3(a) results.
- The data split is stratified: 45,000 train / 5,000 validation (500/class); official 10,000-image test set is held for final evaluation.
- Scripts write progress logs, JSON metrics, figures and checkpoints beneath `outputs/`.
- Q2 and Q3 training runs are cached so completed runs can be reused if a run is interrupted.
- `QUICK_TEST=1` reduces Q4's SVM training subset to 1,000 images (stratified); otherwise it uses 10,000.

## Outputs

```text
outputs/
├── q1.log / q2.log / q3.log / q4.log
├── checkpoints/                 # model weights and run caches
├── plots/q1/ ... plots/q4/      # PNG figures
└── results/q1/ ... results/q4/  # JSON summaries
```

## Experiment protocol notes

- Validation data is used for hyperparameter/model selection; test reporting is done after choices are fixed.
- Q2 uses a fixed global pixel permutation and 8×8 block shuffling; the diagnostic block-size sweep is test-time-only.
- Q3 autoencoders use reconstruction MSE. DAE training receives fresh Gaussian noise; validation/test corruption is fixed by seed. The Q2 clean CNN is reused frozen for classification.
- Q3 probes are trained on frozen features; probe hyperparameters are selected using validation codes.
- Q4 SVMs use a stratified subset. Cluster selection is by validation silhouette without labels; test labels are used only for final ARI/NMI and contingency analysis.

## Reproducibility caveat

The smoke test verifies code paths on synthetic data, not a full experiment. Full CIFAR-10 training is compute-intensive and must be run on your machine to produce the actual experiment numbers. Do not report placeholder or unrun metrics as experimental results. Review the generated JSON, logs and plots before writing conclusions.

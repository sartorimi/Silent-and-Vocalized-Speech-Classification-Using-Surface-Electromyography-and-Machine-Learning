# Silent and Vocalized Speech Classification Using Surface Electromyography and Machine Learning

Classification of silent and vocalized speech commands from surface EMG (sEMG) signals, using classical machine learning classifiers (LDA, SVM, Random Forest) evaluated under Leave-One-Subject-Out (LOSO) and Leave-One-Trial-Out (LOTO) cross-validation, with a feature ablation study (13 vs. 10 time-domain features per channel).

This repository contains the code accompanying the paper *"Silent and Vocalized Speech Classification Using Surface Electromyography and Machine Learning"*, submitted to ENIAC 2026.

## Overview

Communication impairments caused by conditions such as laryngectomies, tracheostomies, or neurological disorders motivate the search for alternative, silent communication interfaces. This work investigates whether classical time-domain sEMG features are sufficient to classify spoken commands under both silent and vocalized speech conditions, using the [SilentWear dataset](https://huggingface.co/datasets/PulpBio/SilentWear) (Spacone et al., 2026).

## Repository structure

```
.
├── dimensionality_reduction.py   # PCA, UMAP and t-SNE visualization of the feature space
├── classification.py             # Feature extraction, feature ablation, and LOSO/LOTO classification pipeline
├── requirements.txt
└── README.md
```

Running `classification.py` generates `classifiers_results_all_folds.csv`, containing per-fold results for every combination of classifier, feature set, mode, scenario, and cross-validation protocol.

## Dataset

This project uses the **SilentWear** dataset (Spacone et al., 2026): four subjects, eight HMI commands (`up`, `down`, `left`, `right`, `start`, `stop`, `forward`, `backward`) plus a `rest` condition, recorded with a 14-channel differential sEMG wearable, in both silent and vocalized speech modes.

The dataset is **not included** in this repository and must be downloaded separately from [Hugging Face](https://huggingface.co/datasets/PulpBio/SilentWear). After downloading, update the `base_path` variable at the top of both scripts to point to your local copy of `data_raw_and_filt`.

## Method summary

- **Segmentation:** event-based (not fixed-length windows) — consecutive samples sharing the same label are treated as a single event; events shorter than 200 samples (400 ms at 500 Hz) are discarded.
- **Normalization:** per-channel z-score normalization computed independently within each event.
- **Feature extraction:** 13 time-domain features per channel — RMS, MAV, STD, WL, ZC, SSC, IAV, VAR, DASDV, MSR, MFL, WAMP, LS — across 14 channels, yielding a 182-dimensional feature vector.
- **Feature ablation:** a reduced, 140-dimensional (10-feature) representation excluding RMS, STD, and VAR, to test whether these lose discriminative power after per-event normalization.
- **Classifiers:** LDA, SVM (RBF kernel), and Random Forest, all with scikit-learn default hyperparameters (no tuning).
- **Cross-validation:** LOSO and LOTO, with outlier removal (99th percentile of max abs. feature value) and standardization computed independently within each fold, using training data only.
- **Scenarios:** (1) speech vs. rest, (2) between speech commands only, (3) all classes combined — each evaluated with and without the `start` protocol cue.

## Installation

```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

## Usage

1. Download the SilentWear dataset and update `base_path` in `dimensionality_reduction.py` and `classification.py`.
2. Run the visualization script (optional, for exploratory analysis):
   ```bash
   python dimensionality_reduction.py
   ```
3. Run the full classification pipeline:
   ```bash
   python classification.py
   ```
   This prints per-fold and summary metrics (accuracy, macro-F1) and saves the complete results to `classifiers_results_all_folds.csv`.

## Results

Full results tables are reported in the paper. The best overall result was obtained with LDA on vocalized speech, without the protocol cue, under LOTO cross-validation.


## Authors

Millena Sartori de Oliveira, Rafael Gomes Mantovani, Daniel Prado de Campos


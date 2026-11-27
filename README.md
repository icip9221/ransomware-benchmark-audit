# What a Family-Disjoint Ransomware Benchmark Measures

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![Paper: submitted](https://img.shields.io/badge/Paper-submitted%20to%20JISA-orange.svg)](#citation)

This repository contains the complete replication package, analysis tools, and empirical results for the research paper:

> **What a Family-Disjoint Ransomware Benchmark Measures: Collection Shift, Validation Gaps and the Published Detector**  
> Nguyen Nguyen Chuong, Tran Quoc An, Nguyen Phuoc Sang, Le Viet Hoang Thien, Nguyen Gia Thieu, and Vu Ngoc Thanh Sang.  
> Manuscript submitted to the *Journal of Information Security and Applications (JISA)*, Elsevier.

---

## 📌 Executive Summary

Family-disjoint ransomware benchmarks are designed to evaluate whether static detectors generalize to unseen malware families. However, partitioning datasets across different collection batches often introduces substantial collection-shift artifacts.

This paper presents an extensive empirical and forensic audit of the **Ransomware Combined Structural Feature Dataset** ([Moreira et al., 2024](https://doi.org/10.17632/yzhcvn7sj5.3)), cross-validated on the independent **BODMAS** corpus ([Yang et al., 2021](https://whyisyoung.github.io/BODMAS/)). 

**Key Findings:**
1. **Benign-only Batch Separability (RQ3):** Classifiers trained solely on *benign* files (with no ransomware labels) separate training and test partitions at **AUROC 0.90–0.96** ($p < 0.001$), driven by source discrepancies (e.g., PortableApps packages).
2. **Decomposing the Validation Gap (RQ2):** Single-view Leave-One-Family-Out (LOFO) validation exceeds holdout MCC by a median of **0.226**. Against a leave-15-families-out protocol on training data alone, the gap shrinks to **0.095**, showing that 0.141 is lost simply from holding out multiple families under a single decision rule.
3. **Dead-on-Test Features (RQ1):** Removing features that become constant on held-out families does not reliably improve detection (8 significant losses vs. 2 gains for Oracle-A).
4. **Matched Random Controls (RQ4):** Removing designated batch artifacts degrades detector performance, but matched random column removals yield equivalent drops ($p = 0.25 - 0.34$), qualifying causal interpretations.
5. **Reproducing the Published Detector (RQ5):** We successfully reproduce Moreira et al.'s soft-voting ensemble (**97.92% accuracy** vs. 97.53% published) and explain why its LOFO-to-holdout gap is only **0.010 MCC**.
6. **Cross-Corpus Validation on BODMAS (RQ6):** Separating family novelty from temporal shift in a $2 \times 2$ crossed design confirms that the family-by-time interaction is minimal ($\le 0.05$ MCC).

---

## 📂 Repository Structure

```text
├── effdim/                 # Core Python package (feature filters, metrics, models, taxonomies)
│   ├── audit.py            # Diagnostic tests, benign-only batch separability, leak detection
│   ├── effdim.py           # Effective dimensionality algorithms
│   ├── filters.py          # Feature selectors (MFS, Chi2, MI, L1-LR, DF, Variance)
│   ├── load.py             # Dataset loading and split validation
│   ├── lofo.py             # Leave-One-Family-Out and Leave-k-Families-Out cross-validation
│   ├── metrics.py          # Evaluation metrics (MCC, AUROC, AUPR, Wilson intervals)
│   └── models.py           # Model definitions (RF, LogReg, LightGBM, Linear SVM, kNN)
├── experiments/            # Reproducibility scripts for Research Questions (RQ1–RQ6)
│   ├── audit_split.py      # Standalone CLI tool to audit any security benchmark
│   ├── report_figures.py   # Regenerates the 13 paper figures into figures/v2/
│   ├── pipeline_*.py       # Core pipeline: LOFO grid (M1), parameter locking, one-shot holdout (M3)
│   ├── rq1_*.py            # RQ1: Dead-feature taxonomy & selection experiments
│   ├── rq2_*.py            # RQ2: Validation gap, threshold vs ranking, duplicate analyses
│   ├── rq3_*.py            # RQ3: Benign-only batch prediction (PE structure & opcodes)
│   ├── rq4_*.py            # RQ4: Feature ablation against matched random controls
│   ├── rq5_*.py            # RQ5: Exact reproduction of Moreira et al. detector
│   ├── rq6_*.py            # RQ6: BODMAS family-by-time 2x2 and crossed designs
│   └── stats_*.py, tool_*.py # Bootstrap/equivalence statistics; audit_split regression checks
├── configs/                # Locked selector parameters (locked.yaml, locked_selfirst.yaml)
├── results/                # Complete frozen experimental results (CSVs & manifests)
│   ├── m3_manifest.json    # Provenance record of the one-shot holdout run
│   ├── m3_results.csv      # Primary holdout evaluation records
│   ├── e3/                 # M1 LOFO grid, one file per view x filter x model
│   ├── m3_posthoc/         # Every later analysis that re-read the holdout, with its manifest
│   └── p6/ ... p18/        # Per-phase outputs behind the paper and supplementary tables
├── figures/                # The 13 paper figures (fig_*.pdf, fig_*.png)
├── tests/                  # Unit and regression test suite (53 tests)
├── dataset/                # Placeholder and instructions for external datasets
│   └── README.md           # Dataset download and placement instructions
├── inventory_train.txt     # Complete inventory of training samples
├── inventory_test.txt      # Complete inventory of test samples
├── CITATION.cff            # Citation metadata for GitHub
├── requirements.txt        # Pinned Python package dependencies
└── LICENSE                 # GNU General Public License v3.0 (with CC BY-NC-SA for data)
```

---

## 🚀 Quick Start

### 1. Environment Setup

Python 3.10+ is recommended. Set up a virtual environment and install dependencies:

```bash
# Clone the repository
git clone https://github.com/icip9221/ransomware-benchmark-audit.git
cd ransomware-benchmark-audit

# Create and activate virtual environment
python3 -m venv env
source env/bin/activate

# Install pinned dependencies
pip install -r requirements.txt

# Run the test suite to verify installation
pytest -q
```

Without the raw datasets, 19 tests run and the 34 that read the Moreira et al. views are reported as skipped. Once the CSVs are in place (Option B, step 1), all 53 run.

---

## 📊 Reproducing Results

### Option A: From Stored Results (Instant — No Raw Data Required)

All intermediate and final experimental predictions, bootstrap distributions, and permutation null draws are archived in `results/`. The paper figures can be regenerated from them without downloading the raw datasets:

```bash
# Regenerate the 13 paper figures into figures/v2/ (identical to those in figures/)
python experiments/report_figures.py
```

Several per-RQ scripts can also redraw their working figures from the stored results (`--plot-only` in `rq1_feature_taxonomy.py`, `rq1_predict_dead_features.py` and `rq1_per_family_recall_full.py`; `--stage plot` in `rq2_leave_k_families_out.py` and `rq6_bodmas_family_time.py`).

The `git_commit` / `commit` fields in the manifests under `results/` refer to the development repository in which the experiments were run; this repository is a snapshot of that work, so those hashes do not resolve here.

### Option B: Running from Raw Datasets

To re-run the analyses from the raw data:

#### 1. Download Datasets
Follow the instructions in [`dataset/README.md`](dataset/README.md):
- **Moreira et al. (2024)**: Download CSVs from [Mendeley Data DOI: 10.17632/yzhcvn7sj5.3](https://doi.org/10.17632/yzhcvn7sj5.3) into `dataset/CSVs/Individual/` and `dataset/CSVs/Combined/`.
- **BODMAS**: Download `bodmas.npz` and `bodmas_metadata.csv` from [BODMAS Project](https://whyisyoung.github.io/BODMAS/) into `dataset/bodmas/`.

#### 2. Execute Pipeline Steps

The core pipeline runs in this order: `pipeline_lofo_m1.py` (LOFO grid on the training split, written to `results/e3/`), `pipeline_lock_params.py` (fixes the selector parameters in `configs/locked.yaml`) and `pipeline_holdout_m3.py --i-am-sure` (the holdout, designed to be scored once). Each script's docstring gives its exact arguments. The per-RQ analyses below build on those outputs. When an output file already exists, a re-run writes a timestamped copy beside it instead of overwriting the frozen result.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# RQ1: Taxonomy and Dead-on-Test features
python experiments/rq1_feature_taxonomy.py
python experiments/rq1_effective_dimension.py

# RQ2: Validation gaps & Leave-k-Families-Out
python experiments/rq2_leave_k_families_out.py
python experiments/rq2_threshold_vs_ranking.py
python experiments/rq2_duplicate_vectors.py

# RQ3: Benign-only batch prediction
python experiments/rq3_batch_null_and_debug_ablation.py
python experiments/rq3_opcode_batch.py

# RQ4: Artifact ablation against matched random controls
python experiments/rq4_ablation_curve.py
python experiments/rq4_random_removal_null_500.py

# RQ5: Published detector reproduction
python experiments/rq5_published_detector.py

# RQ6: BODMAS family/time separation
python experiments/rq6_bodmas_benign_batch.py
python experiments/rq6_bodmas_family_time.py --stage run
python experiments/rq6_bodmas_crossed.py --stage run
```

---

## 🛠️ Reusable Audit Tool (`audit_split.py`)

We release `experiments/audit_split.py` as a standalone diagnostic tool to audit **any** new or existing malware detection benchmark before deploying classifiers.

Inputs are row-aligned `.npy`, `.npz` or `.csv` files: the feature matrix (`--X`), the malware label (`--y`, 0/1), the collection batch, which doubles as the split (`--batch`, 0 = training, 1 = held out), and optionally the family label (`--family`):

```bash
python experiments/audit_split.py --X X.npy --y y.npy --batch batch.npy \
  --family family.npy --out-dir results/my_dataset \
  --models rf lightgbm logreg --n-perm 200 --lofo
```

This writes the split summary, holdout metrics, per-family AUROC, threshold decomposition, benign-only batch test, duplicate-vector table, LOFO gap and a readable `audit_report.md` to `--out-dir`. `python experiments/audit_split.py --help` lists every option (within-source batch test, leave-k-families-out, matched random ablation).

---

## 📜 License

Copyright (C) 2026 Nguyen Nguyen Chuong, Tran Quoc An, Nguyen Phuoc Sang, Le Viet Hoang Thien, Nguyen Gia Thieu, and Vu Ngoc Thanh Sang (ICIP Lab, Saigon University).

- **Source Code:** Licensed under the [GNU General Public License v3.0 (GPL-3.0)](LICENSE).
- **Data Summaries & Documentation:** Licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).

---

## 📖 Citation

If you use this repository, the `audit_split` tool, or findings from this study in your research, please cite our paper (the entry will be updated once the paper is published):

```bibtex
@misc{chuong2026familydisjoint,
  title={What a Family-Disjoint Ransomware Benchmark Measures: Collection Shift, Validation Gaps and the Published Detector},
  author={Nguyen, Nguyen Chuong and Tran, Quoc An and Nguyen, Phuoc Sang and Le, Viet Hoang Thien and Nguyen, Gia Thieu and Vu, Ngoc Thanh Sang},
  year={2026},
  note={Manuscript submitted to the Journal of Information Security and Applications}
}
```

For questions or inquiries, please contact:  
**Dr. Vu Ngoc Thanh Sang** (`vntsang@gmail.com`), ICIP Lab, Saigon University, Vietnam.

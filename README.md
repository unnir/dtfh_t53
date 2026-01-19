# DTFH Task T5.3

This repository contains reproducible experiments for missing data imputation and
bias correction on the UCI Heart Disease dataset.

## What's Included

- `dtfh_t5_3.py`: runnable experiments for
  - imputation comparisons (mean/median/most-frequent/zero/KNN/CTGAN/TVAE)
  - bias correction using synthetic data and fairness metrics
- `results/`: generated plots and CSVs (created when you run the script)

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or use conda:

```bash
conda env create -f environment.yml
conda activate dtfh-t53
```

## Run

Imputation experiments:

```bash
python dtfh_t5_3.py --task imputation --output-dir results
```

Bias correction experiments:

```bash
python dtfh_t5_3.py --task bias --output-dir results
```

Run everything:

```bash
python dtfh_t5_3.py --task all --output-dir results
```

## Notes

- The dataset is pulled from the UCI Heart Disease CSV hosted on GitHub.
- Results (plots and CSVs) are saved into the output directory you provide.
# dtfh_t53

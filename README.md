# Code

This directory contains the reproducible EM-GMM experiments for the CSMATH 2026
final report.

## Setup

Create a fresh conda environment:

```bash
conda create -n em-gmm python=3.10 -y
conda activate em-gmm
pip install -r requirements.txt
```


## Run Experiments


```bash
python run_experiments.py
```

## Expected Outputs

The script writes figures and tables under `results/`:

- `results/figures/e1_well_separated_fit.pdf`
- `results/figures/e1_likelihood_curve.pdf`
- `results/tables/e1_summary.csv`
- `results/figures/e2_initialization_boxplot.pdf`
- `results/tables/e2_initialization_summary.csv`
- `results/figures/e3_anisotropic_overlap.pdf`
- `results/tables/e3_geometry_summary.csv`
- `results/figures/e4_wrong_k_fit.pdf`
- `results/tables/e4_wrong_k_summary.csv`
- `results/figures/e5_overspecified_fit.pdf`
- `results/tables/e5_overspecified_summary.csv`
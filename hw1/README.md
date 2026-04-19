# FTEC 6910 ML4Finance — Homework 1

## Linear Models for Stock Return Prediction

### Task
Predict **individual stock monthly returns** (`RET`) using **94 firm characteristics** from Gu, Kelly & Xiu (2020), via OLS, Lasso, and Ridge regression.

### Dataset
- **Source**: `GKX_20201231.csv` (not included due to size; ~4 GB)
- **Rows**: 3,760,033 stock-month observations
- **Period**: 1957-03 to 2016-12 (718 months)
- **Predictors**: 94 firm characteristics

### Repository Structure

```
hw1/
├── README.md
├── run_hw1_analysis.py           # Main analysis script
├── hw1_solution_template.tex     # LaTeX solution report (source)
├── hw1_solution_template.pdf     # Compiled solution report
└── output/
    ├── data/                     # CSV results & metadata
    │   ├── coefficients.csv
    │   ├── economic_value.csv
    │   ├── economic_value_monthly.csv
    │   ├── fold_metrics.csv
    │   ├── model_summary.csv
    │   ├── group_selection.csv
    │   ├── group_lasso_summary.csv
    │   ├── feature_group_mapping.csv
    │   └── results.json
    ├── figures/                   # Visualization outputs
    │   ├── ret_distribution.png
    │   ├── yearly_missing_heatmap.png
    │   ├── coefficient_comparison.png
    │   ├── cumulative_returns.png
    │   ├── fold_performance.png
    │   └── group_norms.png
    └── tables/                   # LaTeX table snippets
        ├── model_summary*.tex
        ├── economic_value*.tex
        ├── fold_metrics*.tex
        ├── sample_summary*.tex
        ├── group_selection*.tex
        └── ...
```

### Key Results

| Model | Test MSE | Test R² | Ann. Return | Sharpe |
|-------|----------|---------|-------------|--------|
| **Lasso** | **0.0335** | −0.00 | **24.2%** | 1.71 |
| Ridge | 0.0348 | −0.035 | 23.8% | **2.00** |
| OLS | 0.0347 | −0.034 | 23.7% | 1.98 |

### Methodology
1. **Two-step missing value imputation** (monthly median → training median per fold)
2. **Recursive expanding-window CV** (5 folds, ~10% val, ~10% test)
3. **StandardScaler** fitted on training data only (no data leakage)
4. **Hyperparameter tuning**: α ∈ `np.logspace(-4, 1, 15)`, selected by validation MSE

### How to Run

```bash
# Requires: numpy, pandas, scikit-learn, matplotlib, seaborn
python run_hw1_analysis.py
```

> **Note**: The raw dataset `GKX_20201231.csv` must be placed in the parent directory. It is not included in this repository due to its large size (~4 GB).

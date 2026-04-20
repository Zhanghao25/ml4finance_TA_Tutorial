# FTEC 6910 ML4Finance — TA Tutorial

This repository contains the **complete solution code, reports, and results** for the two homework assignments of FTEC 6910 Machine Learning for Finance (HKUST).

---

## 📁 Repository Structure

```
ml4finance_TA_Tutorial/
├── hw1/                              # Homework 1: Return Prediction
│   ├── run_hw1_analysis.py           # Full pipeline (with detailed comments)
│   ├── hw1_solution_template.tex     # LaTeX solution report
│   ├── hw1_solution_template.pdf     # Compiled report
│   └── output/                       # Figures, tables, CSV data
│       ├── figures/
│       ├── tables/
│       └── data/
│
├── hw2/                              # Homework 2: DeepLOB
│   ├── code/                         # All Python scripts & notebook
│   │   ├── run_deeplob_gpu_v2.py     # Final version (bug-fixed + regularization)
│   │   ├── run_bonus.py              # Bonus: multi-horizon & asset-specific
│   │   └── ...
│   ├── report/                       # LaTeX report & compiled PDF
│   └── output/                       # Figures, tables, CSV data
│       ├── figures/
│       ├── tables/
│       └── data/
│
└── README.md                         # This file
```

---

## HW1 — Linear Models for Stock Return Prediction

**Task**: Predict individual stock monthly returns using 94 firm characteristics from Gu, Kelly & Xiu (2020).

| Model | Test MSE | Ann. Return | Sharpe |
|-------|----------|-------------|--------|
| **Lasso** | **0.0335** | **24.2%** | 1.71 |
| Ridge | 0.0348 | 23.8% | **2.00** |
| OLS | 0.0347 | 23.7% | 1.98 |

**Key features**:
- Two-step missing value imputation (monthly median → training median)
- Recursive expanding-window CV (5 folds)
- Bonus: Group Lasso with 14 macro predictors

👉 See [`hw1/README.md`](hw1/README.md) for full details.

---

## HW2 — DeepLOB for Limit Order Book Prediction

**Task**: Replicate the DeepLOB model (Zhang et al., 2019) on the FI-2010 benchmark dataset for mid-price movement prediction.

| Version | Key Change | Accuracy | Macro F1 |
|---------|-----------|----------|----------|
| v0 (baseline) | Double softmax bug | 73.22% | 73.27% |
| v2-old | + Dropout, WD, LR sched (\`k=4\`) | 79.33% | 79.30% |
| **v2 (final)** | **Fix $k$ index to 0 ($k=10$)** | **83.11%** | **72.35%** |
| Paper | Zhang et al. (2019) | 84.47% | 83.40% |

**Key features**:
- Bug discovery & fixes (double softmax, incorrect $k$ index)
- GPU training with dropout, weight decay, LR scheduling
- Bonus: Multi-horizon (k=1,2,3,5,10) & asset-specific analysis

👉 See [`hw2/README.md`](hw2/README.md) for full details.

---

## 📦 Data

Raw datasets are **not included** due to their large size:
- **HW1**: `GKX_20201231.csv` (~4 GB) — Gu, Kelly & Xiu (2020) firm characteristics
- **HW2**: FI-2010 dataset (~1.8 GB) — [Download from Fairdata](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649)

## 📄 References

- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB: Deep Convolutional Neural Networks for Limit Order Books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.

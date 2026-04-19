# FTEC 6910 ML4Finance — Homework 2

## Replicating DeepLOB on FI-2010

This repository contains the complete code, report, and results for **Homework 2**: replicating the DeepLOB model (Zhang et al., 2019) on the FI-2010 benchmark dataset.

---

## 📁 Directory Structure

```
hw2/
├── README.md
├── .gitignore
├── code/                          # All source code
│   ├── run_deeplob_gpu_v2.py      # ✅ Final version (GPU, bug-fixed + regularization)
│   ├── run_deeplob_gpu.py         # GPU v1 (bug-fixed, no regularization)
│   ├── run_hw2_deeplob.py         # CPU baseline (with double-softmax bug)
│   ├── run_bonus.py               # Bonus tasks: multi-horizon & asset-specific
│   ├── 0318.py                    # Utility / exploration script
│   └── 0316hw2.ipynb              # Jupyter notebook (initial exploration)
├── report/                        # LaTeX report
│   ├── hw2_report.tex             # Report source
│   └── hw2_report.pdf             # Compiled PDF
├── slides/                        # Tutorial slides
│   ├── main.tex                   # Beamer source
│   └── main.pdf                   # Compiled PDF
└── output/                        # All results
    ├── figures/                   # Plots and visualizations
    │   ├── deeplob_architecture.png
    │   ├── training_history_gpu.png
    │   ├── confusion_matrix_gpu.png
    │   ├── classification_metrics_gpu.png
    │   ├── roc_curves_gpu.png
    │   ├── multi_horizon.png
    │   ├── asset_vs_universal.png
    │   ├── classification_metrics_v0.png  # v0 baseline
    │   ├── confusion_matrix_v0.png        # v0 baseline
    │   └── roc_curve_v0.png               # v0 baseline
    ├── tables/                    # LaTeX tables (included by report)
    │   ├── test_results.tex
    │   ├── paper_comparison.tex
    │   ├── split_summary.tex
    │   ├── multi_horizon.tex
    │   └── asset_vs_universal.tex
    └── data/                      # Raw result data
        ├── results.json
        ├── comparison.csv
        ├── history.csv
        ├── horizon_results.csv
        ├── asset_specific_results.csv
        └── asset_vs_universal.csv
```

## 🔬 Main Results

| Version | Key Change | Accuracy | Macro F1 |
|---------|-----------|----------|----------|
| v0 (baseline) | Double softmax bug | 73.22% | 73.27% |
| v1 (fix) | Remove softmax, no regularization | 72.85% | 72.83% |
| **v2 (final)** | **+ Dropout, WD, LR scheduler** | **79.33%** | **79.30%** |
| Paper | Zhang et al. (2019) | 84.47% | 83.40% |

## 📊 Bonus Tasks

### Bonus 1: Multi-horizon Predictability
Trained separate models for k ∈ {1, 2, 3, 5, 10}. Key finding: k=2 is the hardest to predict; k=10 achieves the best macro F1.

### Bonus 2: Asset-specific vs Universal
Universal model outperforms asset-specific models on all 5 stocks (+11.32pp avg F1), benefiting from cross-asset transfer learning.

## 📦 Data

The FI-2010 dataset files are **not included** due to their large size (~1.8 GB). Download from:
- [FI-2010 Dataset](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649)

Required files:
- `Train_Dst_NoAuction_ZScore_CF_7.txt`
- `Test_Dst_NoAuction_ZScore_CF_{7,8,9}.txt`

## 🛠️ Environment

- Python 3.x, PyTorch
- GPU: NVIDIA RTX A6000 (48 GB)
- Training time: ~48s per epoch

## 📄 References

- Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB: Deep Convolutional Neural Networks for Limit Order Books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.
- Ntakaris, A., et al. (2018). Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods. *Journal of Forecasting*, 37(8), 852–866.

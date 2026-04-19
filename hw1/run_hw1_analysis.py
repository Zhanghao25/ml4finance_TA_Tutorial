"""FTEC 6910 ML4Finance — Homework 1: Full Analysis Pipeline
===========================================================

This script implements the complete solution for HW1, which asks students to
predict **individual stock monthly returns** using 94 firm characteristics
from Gu, Kelly & Xiu (2020). The pipeline covers:

    1. Data loading & EDA (return distribution, missing-value heatmap)
    2. Two-step missing-value imputation (cross-sectional median → training median)
    3. Recursive expanding-window cross-validation (5 folds)
    4. Model fitting: OLS, Lasso (via coordinate-descent path), Ridge (closed-form)
    5. Statistical evaluation (MSE, R²) and economic evaluation (long-short portfolio)
    6. Bonus: Group Lasso with macro predictors
    7. Output: LaTeX tables, PNG figures, CSV data files, and a JSON summary

Usage
-----
    python run_hw1_analysis.py --project-dir /path/containing/GKX_20201231.csv

Dependencies
------------
    numpy, pandas, scikit-learn, matplotlib, seaborn, group-lasso
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from group_lasso import GroupLasso          # For the bonus question (Group Lasso)
from sklearn.linear_model import lasso_path  # Efficient Lasso via coordinate-descent path
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ============================================================================
# Global constants
# ============================================================================

# Date range of the GKX dataset used in this assignment
DATE_START = pd.Timestamp("1957-03-01")
DATE_END = pd.Timestamp("2016-12-31")

# Columns to drop from the raw CSV: identifiers and auxiliary fields
# that are NOT part of the 94 predictive characteristics
DROP_COLS = {"permno", "prc", "SHROUT", "mve0", "sic2"}

# Regularization strength grid for Lasso and Ridge, searched on a log-scale
ALPHAS = np.logspace(-4, 1, 15)  # 15 values from 1e-4 to 10

# Group regularization grid for the Group Lasso bonus question
GROUP_REG_GRID = np.logspace(-4, -1, 6)

# Random seed for reproducibility throughout the pipeline
RANDOM_SEED = 42


# ============================================================================
# Feature group taxonomy (for Group Lasso bonus question)
# ============================================================================
# The 94 firm characteristics are categorized into 7 economic groups following
# the literature (Gu, Kelly & Xiu, 2020). An 8th group ("macro") is added at
# runtime when macro predictors from PredictorData2020.xlsx are joined.
#
# Group Lasso applies a group-level penalty that can zero out entire groups,
# revealing which economic categories are most important for return prediction.

GROUP_FEATURES = {
    # ---------- Group 1: Momentum / Price Trend & Reversal ----------
    # Short- and long-term momentum signals, earnings announcements, etc.
    "price_trend_reversal": [
        "chmom",        # Change in 6-month momentum
        "indmom",       # Industry momentum
        "mom1m",        # 1-month momentum (short-term reversal)
        "mom6m",        # 6-month momentum
        "mom12m",       # 12-month momentum
        "mom36m",       # 36-month momentum
        "maxret",       # Maximum daily return in the past month
        "ear",          # Earnings announcement return
        "rsup",         # Revenue surprise
        "pricedelay",   # Price delay (how quickly price incorporates news)
    ],
    # ---------- Group 2: Liquidity & Size ----------
    # Market cap, trading volume, turnover, bid-ask spread, etc.
    "liquidity_size": [
        "mvel1",        # Market value of equity (log)
        "dolvol",       # Dollar trading volume
        "turn",         # Share turnover
        "mve_ia",       # Market equity (industry-adjusted)
        "baspread",     # Bid-ask spread
        "ill",          # Amihud illiquidity ratio
        "std_dolvol",   # Volatility of dollar volume
        "std_turn",     # Volatility of turnover
        "zerotrade",    # Number of zero-trading days
        "age",          # Firm age (months since first CRSP listing)
        "herf",         # Industry Herfindahl index
    ],
    # ---------- Group 3: Risk ----------
    # Market beta, idiosyncratic volatility, earnings volatility, etc.
    "risk": [
        "beta",         # CAPM beta
        "betasq",       # Squared CAPM beta
        "idiovol",      # Idiosyncratic volatility (CAPM residual std)
        "aeavol",       # Abnormal earnings announcement volume
        "retvol",       # Return volatility
        "roavol",       # ROA volatility
        "sin",          # Sin-stock indicator
    ],
    # ---------- Group 4: Valuation ----------
    # Price-to-fundamentals ratios: book-to-market, earnings yield, etc.
    "valuation": [
        "cashpr",       # Cash productivity
        "cfp",          # Cash flow-to-price
        "cfp_ia",       # Cash flow-to-price (industry-adjusted)
        "dy",           # Dividend yield
        "ep",           # Earnings-to-price
        "bm",           # Book-to-market
        "bm_ia",        # Book-to-market (industry-adjusted)
        "ps",           # Price-to-sales
        "sp",           # Sales-to-price
        "divi",         # Dividend initiation indicator
        "divo",         # Dividend omission indicator
    ],
    # ---------- Group 5: Profitability ----------
    # ROA, ROE, gross margins, R&D intensity, etc.
    "profitability": [
        "cashdebt",     # Cash-to-debt
        "chatoia",      # Change in asset turnover (industry-adjusted)
        "chempia",      # Change in employees (industry-adjusted)
        "chpmia",       # Change in profit margin (industry-adjusted)
        "depr",         # Depreciation / PP&E
        "egr",          # Equity growth
        "gma",          # Gross profitability
        "operprof",     # Operating profitability
        "orgcap",       # Organizational capital
        "pchdepr",      # % change in depreciation
        "pchgm_pchsale",# % change (gross margin) − % change (sales)
        "rd",           # R&D expenditure
        "rd_mve",       # R&D-to-market equity
        "rd_sale",      # R&D-to-sales
        "roic",         # Return on invested capital
        "roaq",         # Return on assets (quarterly)
        "roeq",         # Return on equity (quarterly)
        "salecash",     # Sales-to-cash
        "salerec",      # Sales-to-receivables
        "tb",           # Tax burden (tax income / pre-tax income)
    ],
    # ---------- Group 6: Investment & Growth ----------
    # Asset growth, CAPEX growth, inventory changes, hiring, etc.
    "investment_growth": [
        "agr",          # Asset growth
        "chinv",        # Change in inventory
        "cinvest",      # Corporate investment
        "grcapx",       # Growth in capital expenditures
        "grltnoa",      # Growth in long-term net operating assets
        "hire",         # Employee growth rate
        "invest",       # Capital expenditures / total assets
        "pchcapx_ia",   # % change CAPEX (industry-adjusted)
        "pchsaleinv",   # % change (sales) − % change (inventory)
        "saleinv",      # Sales-to-inventory
        "realestate",   # Real-estate holdings
        "sgr",          # Sales growth
        "nincr",        # Number of consecutive earnings increases
    ],
    # ---------- Group 7: Financing & Accruals Quality ----------
    # Leverage, accruals, liquidity ratios, share issuance, etc.
    "financing_quality": [
        "absacc",       # Absolute accruals
        "acc",          # Working capital accruals
        "cash",         # Cash holdings
        "chtx",         # Change in tax expense
        "chcsho",       # Change in shares outstanding
        "convind",      # Convertible debt indicator
        "currat",       # Current ratio
        "lev",          # Leverage
        "lgr",          # Liability growth
        "ms",           # Moody's financial strength
        "pctacc",       # Percent accruals
        "pchcurrat",    # % change in current ratio
        "pchquick",     # % change in quick ratio
        "pchsale_pchinvt",  # % change (sales) − % change (inventory)
        "pchsale_pchrect",  # % change (sales) − % change (receivables)
        "pchsale_pchxsga",  # % change (sales) − % change (SG&A)
        "quick",        # Quick ratio
        "secured",      # Secured debt
        "securedind",   # Secured-debt indicator
        "stdacc",       # Accrual volatility
        "stdcf",        # Cash-flow volatility
        "tang",         # Tangibility (net PP&E / total assets)
    ],
}


# Columns to exclude from the Welch & Goyal (2008) macro predictor spreadsheet;
# these are either date identifiers or market return series, not macro predictors.
MACRO_DROP = {"yyyymm", "Index", "CRSP_SPvw", "CRSP_SPvwx"}


@dataclass
class FoldSpec:
    """Specification for one fold of the expanding-window cross-validation.

    Each fold defines train / validation / test date ranges and their sizes
    (in number of months). The training window grows across folds while
    validation and test windows remain roughly constant (~10% of total).
    """
    fold: int              # Fold index (1-based)
    train_start: str       # E.g. '1957-03'
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    train_months: int      # Number of calendar months in train set
    val_months: int
    test_months: int


# ============================================================================
# CLI & Directory Setup
# ============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    --project-dir : root directory containing GKX_20201231.csv and
                    PredictorData2020.xlsx. Defaults to the script's own folder.
    --max-rows    : optional row cap (for quick smoke tests on a subset).
    """
    parser = argparse.ArgumentParser(description="Run the TA solution pipeline for Homework 1.")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory that contains GKX_20201231.csv and the LaTeX template.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap after date filtering for smoke tests.",
    )
    return parser.parse_args()


def ensure_dirs(base_dir: Path) -> dict[str, Path]:
    """Create the output directory tree and return a dict of Path objects.

    Directory layout:
        <base_dir>/output/hw1/
            figures/   ← PNG plots
            tables/    ← LaTeX table snippets
            data/      ← CSV and JSON results
        <base_dir>/output/pdf/  ← compiled LaTeX PDFs (unused by this script)
    """
    output_dir = base_dir / "output" / "hw1"
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    data_dir = output_dir / "data"
    pdf_dir = base_dir / "output" / "pdf"
    for directory in (output_dir, figures_dir, tables_dir, data_dir, pdf_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return {
        "output": output_dir,
        "figures": figures_dir,
        "tables": tables_dir,
        "data": data_dir,
        "pdf": pdf_dir,
    }


# ============================================================================
# Data Loading & Exploratory Data Analysis (EDA)
# ============================================================================

def load_gkx(project_dir: Path, max_rows: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Load the GKX (Gu, Kelly & Xiu) stock characteristics dataset.

    Steps:
        1. Read column headers to determine which ones to keep (drop IDs).
        2. Use float32 for all numeric columns to reduce memory (~4 GB → ~1.5 GB).
        3. Parse the integer DATE column (YYYYMMDD) into datetime.
        4. Filter to the assignment date range [1957-03, 2016-12].
        5. Optionally truncate for quick testing (--max-rows).

    Returns:
        (df, feature_cols):  the cleaned DataFrame and the list of 94 predictor names.
    """
    csv_path = project_dir / "GKX_20201231.csv"

    # Read only the header row to discover column names
    header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()

    # Exclude identifier columns; keep DATE, RET, and 94 characteristics
    usecols = [col for col in header_cols if col not in DROP_COLS]

    # Use float32 for all feature columns to cut memory usage in half
    dtypes: dict[str, str] = {
        col: "float32" for col in usecols if col not in {"DATE"}
    }
    dtypes["DATE"] = "int32"  # DATE is stored as YYYYMMDD integer

    df = pd.read_csv(csv_path, usecols=usecols, dtype=dtypes)

    # Convert integer date (e.g., 19570329) to pandas Timestamp
    df["DATE"] = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d")

    # Keep only rows within the assignment date range
    df = df.loc[(df["DATE"] >= DATE_START) & (df["DATE"] <= DATE_END)].copy()

    if max_rows is not None:
        df = df.head(max_rows).copy()

    # Ensure chronological order (stable sort preserves original stock order within a month)
    df.sort_values("DATE", kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # feature_cols = all columns except DATE and the target variable RET
    feature_cols = [col for col in df.columns if col not in {"DATE", "RET"}]
    return df, feature_cols


def build_sample_summary(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Compute summary statistics for the dataset (used in Section 1 of the report).

    Includes row count, column count, date range, and the key moments of RET
    (mean, median, std, skewness, excess kurtosis converted to raw kurtosis).
    """
    ret = df["RET"].astype(np.float64)  # Promote to float64 for precise moments
    return pd.DataFrame(
        [
            ("Rows", len(df)),
            ("Columns", df.shape[1]),
            ("Predictors", len(feature_cols)),
            ("Unique months", df["DATE"].nunique()),
            ("Start", df["DATE"].min().strftime("%Y-%m")),
            ("End", df["DATE"].max().strftime("%Y-%m")),
            ("Mean RET", ret.mean()),
            ("Median RET", ret.median()),
            ("Std RET", ret.std()),
            ("Skewness", ret.skew()),
            ("Kurtosis", ret.kurt() + 3.0),  # pandas .kurt() gives EXCESS kurtosis; add 3
            ("1st pct RET", ret.quantile(0.01)),
            ("99th pct RET", ret.quantile(0.99)),
        ],
        columns=["Statistic", "Value"],
    )


def build_yearly_missing(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Compute the year-by-feature missing rate (%) for the in-memory DataFrame.

    This is a fast version that operates on the already-filtered data.
    For the full-history heatmap, see `build_yearly_missing_full_history`.
    """
    years = df["DATE"].dt.year
    yearly_missing = df[feature_cols].isna().groupby(years).mean() * 100
    yearly_missing.index.name = "year"
    return yearly_missing


def build_yearly_missing_full_history(
    project_dir: Path,
    feature_cols: list[str],
    *,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Compute year-by-feature missing rates from the FULL CSV (all years).

    Because the raw CSV is ~4 GB, we process it in chunks to avoid loading
    the entire file into memory. The output spans all years present in the
    file, not just the assignment date range.

    Algorithm:
        For each chunk, accumulate (a) the count of NaN values per year-feature
        and (b) the total row count per year. Finally divide (a)/(b)*100.
    """
    csv_path = project_dir / "GKX_20201231.csv"
    missing_sums: pd.DataFrame | None = None  # Accumulator for NaN counts
    row_counts: pd.Series | None = None       # Accumulator for row counts

    for chunk in pd.read_csv(
        csv_path,
        usecols=["DATE", *feature_cols],
        dtype={"DATE": "int32", **{col: "float32" for col in feature_cols}},
        chunksize=chunksize,
    ):
        years = pd.to_datetime(chunk["DATE"].astype(str), format="%Y%m%d").dt.year
        grouped_missing = chunk[feature_cols].isna().groupby(years).sum()
        grouped_rows = years.value_counts().sort_index()

        if missing_sums is None:
            missing_sums = grouped_missing.astype(np.float64)
            row_counts = grouped_rows.astype(np.float64)
        else:
            missing_sums = missing_sums.add(grouped_missing, fill_value=0.0)
            row_counts = row_counts.add(grouped_rows, fill_value=0.0)

    assert missing_sums is not None and row_counts is not None
    yearly_missing = missing_sums.div(row_counts, axis=0) * 100.0
    yearly_missing.index.name = "year"
    return yearly_missing.sort_index()


# ============================================================================
# Missing-Value Imputation (Step 1 of 2)
# ============================================================================

def monthly_median_fill(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """STEP 1 of imputation: fill NaN with the cross-sectional median of each month.

    For each calendar month, compute the median of each feature across all
    stocks in that month, then fill missing values with those medians.

    - This is safe because it only uses contemporaneous cross-sectional info.
    - If an entire month-feature is NaN (e.g., a feature did not exist yet),
      the median is NaN and the cell stays NaN (handled in Step 2).

    Also produces a before/after comparison table for the report.
    """
    # Record missing rates BEFORE filling (for the comparison table)
    missing_before = df[feature_cols].isna().mean().sort_values(ascending=False)

    # Cross-sectional median fill: for each month, fill NaN with that month's median
    monthly_medians = df.groupby("DATE")[feature_cols].transform("median")
    df.loc[:, feature_cols] = df[feature_cols].fillna(monthly_medians)

    # Record missing rates AFTER filling
    missing_after = df[feature_cols].isna().mean().sort_values(ascending=False)

    compare = pd.DataFrame(
        {
            "feature": missing_before.index,
            "missing_before_pct": missing_before.mul(100).values,
            "missing_after_pct": missing_after.reindex(missing_before.index).mul(100).values,
        }
    )
    return df, compare


# ============================================================================
# Cross-Validation Fold Construction
# ============================================================================

def build_folds(months: pd.PeriodIndex) -> list[FoldSpec]:
    """Construct 5 expanding-window CV folds from the sorted month index.

    Design:
        - Total months ≈ 718 (1957-03 to 2016-12).
        - Validation window ≈ 10% of total months (~72 months).
        - Test window ≈ 10% of total months (~72 months).
        - Training window starts at ~40% and grows to ~80% across 5 folds.
        - Fold 5's test set extends to the very last month (may be slightly larger).

    This is a "recursive expanding-window" scheme: the training set grows
    over folds while the validation and test windows slide forward in time.
    Random K-fold is FORBIDDEN for time-series data because it causes
    look-ahead bias (training on future data).
    """
    total_months = len(months)
    val_size = int(0.1 * total_months)       # ~72 months
    test_size = int(0.1 * total_months)      # ~72 months
    min_train = int(0.4 * total_months)      # ~287 months for fold 1
    max_train = int(0.8 * total_months)      # ~574 months for fold 5
    growth = (max_train - min_train) / 4     # Linear growth per fold
    train_sizes = [min(int(min_train + fold_idx * growth), max_train) for fold_idx in range(5)]

    folds: list[FoldSpec] = []
    for fold_idx, train_size in enumerate(train_sizes, start=1):
        val_end_idx = train_size + val_size
        # Fold 5: test extends to the end of the data
        test_end_idx = total_months if fold_idx == 5 else val_end_idx + test_size
        train_slice = months[:train_size]
        val_slice = months[train_size:val_end_idx]
        test_slice = months[val_end_idx:test_end_idx]
        folds.append(
            FoldSpec(
                fold=fold_idx,
                train_start=train_slice[0].strftime("%Y-%m"),
                train_end=train_slice[-1].strftime("%Y-%m"),
                val_start=val_slice[0].strftime("%Y-%m"),
                val_end=val_slice[-1].strftime("%Y-%m"),
                test_start=test_slice[0].strftime("%Y-%m"),
                test_end=test_slice[-1].strftime("%Y-%m"),
                train_months=len(train_slice),
                val_months=len(val_slice),
                test_months=len(test_slice),
            )
        )
    return folds


# ============================================================================
# Model Helpers
# ============================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute MSE and R² for a set of predictions. Returns (mse, r2)."""
    return float(mean_squared_error(y_true, y_pred)), float(r2_score(y_true, y_pred))


def safe_fill(frame: pd.DataFrame, medians: pd.Series) -> np.ndarray:
    """STEP 2 of imputation (per fold): fill remaining NaN with training-set medians.

    After monthly-median fill (Step 1), some cells may still be NaN (e.g. a feature
    that was entirely missing for some early months). Here we fill those with the
    median computed on the TRAINING data of the current fold.

    Any cells still NaN after that (edge case) are set to 0.0 as a safety net.

    IMPORTANT: The training median is computed ONLY on the training split to avoid
    data leakage. The same medians are applied to val and test splits.
    """
    filled = frame.fillna(medians)
    return filled.fillna(0.0).to_numpy(dtype=np.float64, copy=False)


def fit_lasso_path(
    x_train: np.ndarray,
    y_train_centered: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    gram: np.ndarray,
    xy: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Fit Lasso regression for all alpha values at once using coordinate-descent path.

    sklearn's `lasso_path` solves the Lasso problem along the full alpha grid
    in a single pass (warm-starting from the previous alpha), which is much
    faster than fitting 15 separate Lasso models.

    Args:
        x_train:           Standardized training features, shape (n_train, p).
        y_train_centered:  Mean-centered training target, shape (n_train,).
        x_val:             Standardized validation features.
        y_val:             Raw validation target (NOT centered).
        gram:              Pre-computed Gram matrix X_train^T @ X_train.
        xy:                Pre-computed X_train^T @ y_train_centered.

    Returns:
        (best_alpha, best_coef):  the alpha with lowest validation MSE and
                                   its corresponding coefficient vector.
    """
    # lasso_path expects alphas sorted in descending order
    path_alphas = np.sort(ALPHAS)[::-1]
    alphas, coefs, _ = lasso_path(
        x_train,
        y_train_centered,
        alphas=path_alphas,
        precompute=gram,       # Pass pre-computed Gram matrix for speed
        Xy=xy,                 # Pass pre-computed X^T y for speed
        max_iter=5000,
        tol=1e-4,
    )
    # coefs has shape (p, n_alphas); compute val predictions for all alphas at once
    val_preds = x_val @ coefs                          # (n_val, n_alphas)
    val_mse = np.mean((y_val[:, None] - val_preds) ** 2, axis=0)  # MSE per alpha
    best_idx = int(np.argmin(val_mse))                 # Select alpha with lowest val MSE
    return float(alphas[best_idx]), coefs[:, best_idx]


def fit_ridge(
    gram: np.ndarray,
    xy: np.ndarray,
    x_val: np.ndarray,
    y_val_centered: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Fit Ridge regression using the closed-form normal-equation solution.

    Ridge has a closed-form solution:
        beta = (X^T X + alpha * I)^{-1} X^T y

    We iterate over each candidate alpha, solve the system, compute validation
    MSE, and keep the alpha with the lowest validation MSE.

    Using `np.linalg.solve` instead of explicit matrix inversion is both
    faster and more numerically stable.
    """
    eye = np.eye(gram.shape[0])  # Identity matrix for the L2 penalty term
    best_alpha = None
    best_coef = None
    best_mse = np.inf
    for alpha in ALPHAS:
        # Solve (X^T X + alpha * I) beta = X^T y
        coef = np.linalg.solve(gram + alpha * eye, xy)
        val_pred = x_val @ coef
        val_mse = float(np.mean((y_val_centered - val_pred) ** 2))
        if val_mse < best_mse:
            best_mse = val_mse
            best_alpha = float(alpha)
            best_coef = coef
    assert best_alpha is not None and best_coef is not None
    return best_alpha, best_coef


def top_features(coef: np.ndarray, feature_cols: list[str], limit: int = 12) -> pd.DataFrame:
    """Return the features with the largest absolute coefficients (for reporting)."""
    coef_df = pd.DataFrame({"feature": feature_cols, "coefficient": coef})
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coefficient", ascending=False).head(limit)
    return coef_df.drop(columns="abs_coefficient")


def build_feature_group_mapping(feature_cols: list[str], macro_cols: list[str]) -> pd.DataFrame:
    """Build a DataFrame mapping each feature to its economic group.

    The 94 firm characteristics are mapped via GROUP_FEATURES (defined above).
    Macro predictors (from PredictorData2020.xlsx) are assigned to a single
    'macro' group. Raises an error if any firm characteristic is not assigned.
    """
    mapping_rows: list[tuple[str, str]] = []
    assigned: set[str] = set()
    for group_name, features in GROUP_FEATURES.items():
        for feature in features:
            mapping_rows.append((feature, group_name))
            assigned.add(feature)
    # Safety check: all 94 characteristics must be assigned to some group
    missing = sorted(set(feature_cols) - assigned)
    if missing:
        raise ValueError(f"Unassigned firm characteristics: {missing}")
    # Add macro predictors as a single group
    for macro_feature in macro_cols:
        mapping_rows.append((macro_feature, "macro"))
    mapping = pd.DataFrame(mapping_rows, columns=["feature", "group"])
    return mapping.sort_values(["group", "feature"]).reset_index(drop=True)


# ============================================================================
# Main Model Evaluation Loop
# ============================================================================

def evaluate_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    folds: list[FoldSpec],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, object]]:
    """Run OLS, Lasso, and Ridge across all 5 expanding-window folds.

    For EACH fold:
        1. Split data into train / val / test by date range.
        2. Impute remaining NaN using training-set median (Step 2 of imputation).
        3. Standardize features using StandardScaler fitted on training data ONLY.
        4. Center the target (y_train - mean) for intercept-free formulation.
        5. Pre-compute Gram matrix (X^T X) and X^T y for efficiency.
        6. Fit OLS (via least-squares), Lasso (via coordinate-descent path),
           and Ridge (via closed-form normal equation).
        7. Record fold-level metrics (MSE, R²) and test-set predictions.

    Returns:
        fold_metrics:   DataFrame with per-fold, per-model metrics.
        model_summary:  DataFrame with 5-fold average metrics (sorted by test MSE).
        pred_frames:    Dict mapping model name → DataFrame of test predictions.
        final_payload:  Dict containing the last fold's trained objects (for bonus).
    """
    fold_rows: list[dict[str, object]] = []
    predictions = {"OLS": [], "Lasso": [], "Ridge": []}
    final_payload: dict[str, object] = {}

    # Build a sorted index of all unique months for efficient date-range filtering
    month_lookup = pd.PeriodIndex(sorted(df["DATE"].dt.to_period("M").unique()), freq="M")
    month_values = df["DATE"].dt.to_period("M")

    for fold in folds:
        print(f"Running fold {fold.fold}: {fold.train_start} -> {fold.test_end}")

        # --- 1. Date-range splitting ---
        train_months = month_lookup[
            (month_lookup >= pd.Period(fold.train_start, freq="M"))
            & (month_lookup <= pd.Period(fold.train_end, freq="M"))
        ]
        val_months = month_lookup[
            (month_lookup >= pd.Period(fold.val_start, freq="M"))
            & (month_lookup <= pd.Period(fold.val_end, freq="M"))
        ]
        test_months = month_lookup[
            (month_lookup >= pd.Period(fold.test_start, freq="M"))
            & (month_lookup <= pd.Period(fold.test_end, freq="M"))
        ]

        train_mask = month_values.isin(train_months)
        val_mask = month_values.isin(val_months)
        test_mask = month_values.isin(test_months)

        x_train_df = df.loc[train_mask, feature_cols]
        x_val_df = df.loc[val_mask, feature_cols]
        x_test_df = df.loc[test_mask, feature_cols]
        y_train = df.loc[train_mask, "RET"].to_numpy(dtype=np.float64, copy=False)
        y_val = df.loc[val_mask, "RET"].to_numpy(dtype=np.float64, copy=False)
        y_test = df.loc[test_mask, "RET"].to_numpy(dtype=np.float64, copy=False)

        # --- 2. Imputation Step 2: fill remaining NaN with TRAINING median ---
        train_medians = x_train_df.median(numeric_only=True)
        x_train = safe_fill(x_train_df, train_medians)
        x_val = safe_fill(x_val_df, train_medians)    # Use TRAIN medians (no leakage)
        x_test = safe_fill(x_test_df, train_medians)   # Use TRAIN medians (no leakage)

        # --- 3. Standardization: fit on TRAIN, transform val & test ---
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_val_scaled = scaler.transform(x_val)
        x_test_scaled = scaler.transform(x_test)

        # --- 4. Center the target so we don't need an intercept term ---
        y_mean = float(y_train.mean())
        y_train_centered = y_train - y_mean
        y_val_centered = y_val - y_mean
        y_test_centered = y_test - y_mean

        # --- 5. Pre-compute Gram matrix and X^T y for Lasso path & Ridge ---
        gram = x_train_scaled.T @ x_train_scaled   # (p, p) Gram matrix
        xy = x_train_scaled.T @ y_train_centered    # (p,)   X^T y

        # --- 6. Fit the three models ---
        # OLS: ordinary least squares via numpy (no regularization)
        ols_coef, *_ = np.linalg.lstsq(x_train_scaled, y_train_centered, rcond=None)

        # Lasso: L1-regularized, alpha tuned by validation MSE
        lasso_alpha, lasso_coef = fit_lasso_path(
            x_train_scaled,
            y_train_centered,
            x_val_scaled,
            y_val_centered,
            gram,
            xy,
        )

        # Ridge: L2-regularized, alpha tuned by validation MSE
        ridge_alpha, ridge_coef = fit_ridge(
            gram,
            xy,
            x_val_scaled,
            y_val_centered,
        )

        model_payload = {
            "OLS": {"coef": ols_coef, "alpha": np.nan},
            "Lasso": {"coef": lasso_coef, "alpha": lasso_alpha},
            "Ridge": {"coef": ridge_coef, "alpha": ridge_alpha},
        }

        # --- 7. Evaluate each model on train / val / test ---
        for model_name, payload in model_payload.items():
            coef = payload["coef"]
            # Prediction = X @ beta + y_mean (add back the subtracted mean)
            train_pred = x_train_scaled @ coef + y_mean
            val_pred = x_val_scaled @ coef + y_mean
            test_pred = x_test_scaled @ coef + y_mean
            train_mse, train_r2 = regression_metrics(y_train, train_pred)
            val_mse, val_r2 = regression_metrics(y_val, val_pred)
            test_mse, test_r2 = regression_metrics(y_test, test_pred)
            fold_rows.append(
                {
                    "fold": fold.fold,
                    "model": model_name,
                    "alpha": payload["alpha"],
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "test_mse": test_mse,
                    "train_r2": train_r2,
                    "val_r2": val_r2,
                    "test_r2": test_r2,
                }
            )
            # Save test predictions for computing long-short portfolio returns later
            predictions[model_name].append(
                pd.DataFrame(
                    {
                        "DATE": df.loc[test_mask, "DATE"].to_numpy(),
                        "actual": y_test,
                        "prediction": test_pred,
                        "fold": fold.fold,
                    }
                )
            )

        # Save the last fold's trained objects for the Group Lasso bonus
        if fold.fold == 5:
            final_payload = {
                "feature_cols": feature_cols,
                "train_months": train_months,
                "val_months": val_months,
                "test_months": test_months,
                "train_medians": train_medians,
                "models": model_payload,
                "fold_df": df.loc[train_mask | val_mask | test_mask, ["DATE", "RET", *feature_cols]].copy(),
            }

        # Free large arrays to keep memory usage manageable
        del x_train, x_val, x_test, x_train_scaled, x_val_scaled, x_test_scaled, gram, xy
        gc.collect()

    # Aggregate fold-level results
    fold_metrics = pd.DataFrame(fold_rows)
    model_summary = (
        fold_metrics.groupby("model", as_index=False)[
            ["train_mse", "val_mse", "test_mse", "train_r2", "val_r2", "test_r2"]
        ]
        .mean()                   # 5-fold average
        .sort_values("test_mse")  # Best model first
    )
    pred_frames = {model: pd.concat(frames, ignore_index=True) for model, frames in predictions.items()}
    return fold_metrics, model_summary, pred_frames, final_payload


# ============================================================================
# Economic Value Assessment (Long-Short Portfolio)
# ============================================================================

def build_economic_value(predictions: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the economic value of each model's predictions.

    For each model and each test month:
        1. Sort all stocks by predicted return (highest to lowest).
        2. Go LONG the top 10% of stocks, SHORT the bottom 10%.
        3. Compute the monthly long-short spread return.

    Then aggregate across all months to compute:
        - Mean monthly spread return
        - Annualized return: (1 + r_monthly)^12 - 1
        - Annualized Sharpe ratio: sqrt(12) * mean / std

    This tests whether the model can *rank* stocks well, which matters more
    for portfolio construction than point-prediction R².
    """
    summary_rows: list[dict[str, object]] = []
    monthly_rows: list[dict[str, object]] = []

    for model_name, frame in predictions.items():
        model_months = []
        for date, month_df in frame.groupby("DATE", sort=True):
            # Sort by predicted return to identify top and bottom deciles
            ranked = month_df.sort_values("prediction", ascending=False)
            cutoff = max(int(np.floor(len(ranked) * 0.1)), 1)  # Top/bottom 10%

            # Long portfolio: average actual return of top-decile stocks
            long_ret = float(ranked.head(cutoff)["actual"].mean())
            # Short portfolio: profit from shorting bottom-decile stocks
            short_profit = float(-ranked.tail(cutoff)["actual"].mean())
            spread = long_ret + short_profit  # Total long-short spread

            monthly_rows.append(
                {
                    "model": model_name,
                    "DATE": date,
                    "long_return": long_ret,
                    "short_profit": short_profit,
                    "spread_return": spread,
                }
            )
            model_months.append(spread)

        # Annualize the performance metrics
        model_monthly = pd.Series(model_months, dtype=float)
        mean_monthly = float(model_monthly.mean())
        ann_return = float((1 + mean_monthly) ** 12 - 1)
        ann_sharpe = float(np.sqrt(12) * mean_monthly / model_monthly.std(ddof=1))
        summary_rows.append(
            {
                "model": model_name,
                "monthly_long_short": mean_monthly,
                "annualized_return": ann_return,
                "annualized_sharpe": ann_sharpe,
                "months": len(model_monthly),
            }
        )

    monthly_df = pd.DataFrame(monthly_rows).sort_values(["DATE", "model"])
    summary_df = pd.DataFrame(summary_rows).sort_values("annualized_sharpe", ascending=False)
    return summary_df, monthly_df


# ============================================================================
# Bonus: Group Lasso with Macro Predictors
# ============================================================================

def load_macro(project_dir: Path) -> pd.DataFrame:
    """Load the Welch & Goyal (2008) macro predictor data.

    The spreadsheet contains monthly macro-economic variables (e.g. dividend
    yield, T-bill rate, inflation) that can augment the 94 firm characteristics.
    We drop non-predictor columns (date, index returns) and keep only the
    14 macro features.
    """
    macro = pd.read_excel(project_dir / "PredictorData2020.xlsx", sheet_name="Monthly")
    macro_cols = [col for col in macro.columns if col not in MACRO_DROP]
    macro = macro[["yyyymm", *macro_cols]].copy()
    macro["yyyymm"] = macro["yyyymm"].astype(int)
    return macro


def sample_rows_by_month(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    """Subsample rows to at most `max_rows` while preserving monthly balance.

    Used to keep the Group Lasso training set manageable (~200k-700k rows)
    without losing temporal representativeness.
    """
    if len(frame) <= max_rows:
        return frame
    frac = min(max_rows / len(frame), 1.0)
    sampled = (
        frame.groupby("DATE", group_keys=False)
        .apply(lambda part: part.sample(max(int(len(part) * frac), 1), random_state=RANDOM_SEED))
        .reset_index(drop=True)
    )
    return sampled


def run_group_lasso_bonus(
    project_dir: Path,
    final_payload: dict[str, object],
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bonus question: Group Lasso with 94 firm characteristics + 14 macro predictors.

    Group Lasso imposes a group-level L2 penalty on blocks of features belonging
    to the same economic category. It can zero out entire groups, revealing which
    categories contribute the most to predicting stock returns.

    Steps:
        1. Merge macro predictors with fold-5 stock data by YYYYMM.
        2. Build the feature-to-group mapping (8 groups total).
        3. Subsample for computational feasibility.
        4. Standardize and impute (same protocol as the main pipeline).
        5. Grid-search over group_reg values, selecting by validation MSE.
        6. Report per-group coefficient norms (norm = 0 → group is eliminated).

    Returns:
        group_summary:   DataFrame with best hyperparameters and test metrics.
        group_selection:  DataFrame with per-group norms and selection status.
        mapping:          DataFrame mapping each feature to its group.
    """
    # --- 1. Merge macro data ---
    fold_df = final_payload["fold_df"].copy()
    fold_df["yyyymm"] = fold_df["DATE"].dt.year * 100 + fold_df["DATE"].dt.month
    macro = load_macro(project_dir)
    macro_cols = [col for col in macro.columns if col != "yyyymm"]
    merged = fold_df.merge(macro, on="yyyymm", how="left")

    # --- 2. Build feature → group mapping ---
    mapping = build_feature_group_mapping(feature_cols, macro_cols)

    # Assign an integer group ID to each feature for the GroupLasso API
    group_ids = {group_name: idx for idx, group_name in enumerate(mapping["group"].unique())}
    feature_order = feature_cols + macro_cols  # 94 firm chars + 14 macro = 108 features
    group_vector = np.array(
        [group_ids[mapping.set_index("feature").loc[col, "group"]] for col in feature_order],
        dtype=int,
    )

    # --- 3. Split using the same date ranges as fold 5 ---
    month_values = merged["DATE"].dt.to_period("M")
    train_months = set(final_payload["train_months"])
    val_months = set(final_payload["val_months"])
    test_months = set(final_payload["test_months"])

    train_df = merged.loc[month_values.isin(train_months)].copy()
    val_df = merged.loc[month_values.isin(val_months)].copy()
    test_df = merged.loc[month_values.isin(test_months)].copy()

    # Subsample to keep training manageable (Group Lasso is slower than Lasso)
    train_df = sample_rows_by_month(train_df, max_rows=700_000)
    val_df = sample_rows_by_month(val_df, max_rows=180_000)
    test_df = sample_rows_by_month(test_df, max_rows=180_000)

    # --- 4. Impute & standardize (same protocol as main pipeline) ---
    train_medians = train_df[feature_order].median(numeric_only=True)
    x_train = safe_fill(train_df[feature_order], train_medians)
    x_val = safe_fill(val_df[feature_order], train_medians)
    x_test = safe_fill(test_df[feature_order], train_medians)
    y_train = train_df["RET"].to_numpy(dtype=np.float64, copy=False)
    y_val = val_df["RET"].to_numpy(dtype=np.float64, copy=False)
    y_test = test_df["RET"].to_numpy(dtype=np.float64, copy=False)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    # --- 5. Grid search over group regularization strength ---
    best_reg = None
    best_model = None
    best_val_mse = np.inf
    subsample_rows = min(len(train_df), 200_000)  # GroupLasso internal subsampling
    for group_reg in GROUP_REG_GRID:
        model = GroupLasso(
            groups=group_vector,
            group_reg=float(group_reg),
            l1_reg=0.0,                          # Pure group penalty, no extra L1
            n_iter=150,
            tol=1e-3,
            scale_reg="inverse_group_size",       # Larger groups get weaker penalty
            subsampling_scheme=subsample_rows,
            frobenius_lipschitz=False,
            random_state=RANDOM_SEED,
            supress_warning=True,
        )
        model.fit(x_train_scaled, y_train)
        val_pred = model.predict(x_val_scaled).ravel()
        val_mse = float(mean_squared_error(y_val, val_pred))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_reg = float(group_reg)
            best_model = model

    assert best_model is not None and best_reg is not None
    test_pred = best_model.predict(x_test_scaled).ravel()
    group_coef = best_model.coef_.ravel()

    # --- 6. Compute per-group coefficient norms ---
    # If a group's norm is 0 (or near 0), Group Lasso has eliminated that group entirely.
    selected_rows = []
    for group_name, group_id in group_ids.items():
        mask = group_vector == group_id
        norm = float(np.linalg.norm(group_coef[mask]))  # L2 norm of group coefficients
        selected_rows.append(
            {
                "group": group_name,
                "selected": "Yes" if norm > 1e-6 else "No",
                "nonzero_features": int(np.sum(np.abs(group_coef[mask]) > 1e-6)),
                "group_norm": norm,
            }
        )
    group_selection = pd.DataFrame(selected_rows).sort_values(
        ["selected", "group_norm"], ascending=[False, False]
    )

    group_summary = pd.DataFrame(
        [
            {
                "best_group_reg": best_reg,
                "validation_mse": best_val_mse,
                "test_mse": float(mean_squared_error(y_test, test_pred)),
                "test_r2": float(r2_score(y_test, test_pred)),
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "test_rows": len(test_df),
            }
        ]
    )
    return group_summary, group_selection, mapping


# ============================================================================
# Output Helpers
# ============================================================================

def save_table(
    df: pd.DataFrame,
    path: Path,
    *,
    float_fmt: str = "%.4f",
    escape: bool = False,
    longtable: bool = False,
) -> None:
    """Export a DataFrame as a LaTeX table snippet (for \\input{} in the report)."""
    latex = df.to_latex(
        index=False,
        escape=escape,
        float_format=float_fmt.__mod__,
        longtable=longtable,
    )
    path.write_text(latex, encoding="utf-8")


# ============================================================================
# Visualization Functions
# ============================================================================

def plot_return_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Plot a histogram of monthly returns, clipped to [-1, 1] for readability.

    A vertical dashed red line marks the mean return.
    This figure goes into Section 1 (EDA) of the report.
    """
    clipped_ret = df["RET"].clip(lower=-1.0, upper=1.0)
    plt.figure(figsize=(8, 4.5))
    plt.hist(clipped_ret, bins=120, color="#4267ac", alpha=0.85)
    plt.axvline(df["RET"].mean(), color="#c33c54", linestyle="--", linewidth=1.2)
    plt.xlabel("Monthly return (clipped to [-1, 1])")
    plt.ylabel("Count")
    plt.title("Distribution of RET (clipped for readability)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_missing_heatmap(yearly_missing: pd.DataFrame, output_path: Path) -> None:
    """Plot a heatmap of yearly missing rates for the 20 most-missing features.

    Uses the full-history data (all years in the CSV) so the user can see
    which characteristics only became available in later decades.
    """
    top_features = yearly_missing.mean().sort_values(ascending=False).head(20).index
    plt.figure(figsize=(12, 7))
    sns.heatmap(yearly_missing[top_features].T, cmap="YlOrRd", cbar_kws={"label": "Missing %"})
    plt.title("Full-History Yearly Missing Rates for the 20 Most Missing Characteristics")
    plt.xlabel("Year")
    plt.ylabel("Characteristic")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_fold_performance(fold_metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot test MSE and test R² across folds for all three models.

    This visualization helps students see how model performance varies with
    the growing training window and different time periods.
    """
    plot_df = fold_metrics[["fold", "model", "test_mse", "test_r2"]].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.lineplot(data=plot_df, x="fold", y="test_mse", hue="model", marker="o", ax=axes[0])
    sns.lineplot(data=plot_df, x="fold", y="test_r2", hue="model", marker="o", ax=axes[1])
    axes[0].set_title("Test MSE Across Folds")
    axes[1].set_title("Test R2 Across Folds")
    for ax in axes:
        ax.set_xlabel("Fold")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_coefficients(final_payload: dict[str, object], output_path: Path) -> pd.DataFrame:
    """Bar chart comparing OLS, Lasso, and Ridge coefficients for the top 12 features.

    Features are ranked by absolute Lasso coefficient (since Lasso performs
    variable selection, its top features are the most interpretable).
    Also returns the full coefficient DataFrame for CSV export.
    """
    feature_cols = final_payload["feature_cols"]
    coef_frames = []
    for model_name, payload in final_payload["models"].items():
        coef_frames.append(
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "model": model_name,
                    "coefficient": payload["coef"],
                }
            )
        )
    coef_df = pd.concat(coef_frames, ignore_index=True)

    # Select top 12 features by absolute Lasso coefficient
    top_lasso = (
        coef_df.loc[coef_df["model"] == "Lasso"]
        .assign(abs_coef=lambda frame: frame["coefficient"].abs())
        .sort_values("abs_coef", ascending=False)
        .head(12)["feature"]
        .tolist()
    )
    plot_df = coef_df[coef_df["feature"].isin(top_lasso)].copy()
    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_df, x="coefficient", y="feature", hue="model")
    plt.title("Top 12 Features by Absolute Lasso Coefficient")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()
    return coef_df


def plot_cumulative_returns(monthly_spread: pd.DataFrame, output_path: Path) -> None:
    """Plot the cumulative wealth index for the long-short portfolio of each model.

    Starting with $1, compound each month's spread return to show how the
    portfolio grows (or shrinks) over the test period.
    """
    plot_df = monthly_spread.copy()
    plot_df["wealth"] = plot_df.groupby("model")["spread_return"].transform(lambda s: (1 + s).cumprod())
    plt.figure(figsize=(10, 4.8))
    sns.lineplot(data=plot_df, x="DATE", y="wealth", hue="model")
    plt.title("Cumulative Long-Short Wealth")
    plt.xlabel("Date")
    plt.ylabel("Wealth index")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_group_norms(group_selection: pd.DataFrame, output_path: Path) -> None:
    """Horizontal bar chart of Group Lasso coefficient norms per economic group.

    Groups with norm = 0 have been completely eliminated by the penalty.
    This reveals the most important feature categories for return prediction.
    """
    plt.figure(figsize=(8, 4.8))
    ordered = group_selection.sort_values("group_norm", ascending=True)
    plt.barh(ordered["group"], ordered["group_norm"], color="#3c7a89")
    plt.xlabel("Group coefficient norm")
    plt.ylabel("Group")
    plt.title("Group Lasso Group Norms")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def build_results_json(
    sample_summary: pd.DataFrame,
    folds: list[FoldSpec],
    model_summary: pd.DataFrame,
    econ_summary: pd.DataFrame,
    group_summary: pd.DataFrame,
) -> dict[str, object]:
    """Bundle all key results into a single dict for JSON serialization."""
    return {
        "sample_summary": sample_summary.to_dict(orient="records"),
        "folds": [asdict(fold) for fold in folds],
        "model_summary": model_summary.to_dict(orient="records"),
        "economic_value": econ_summary.to_dict(orient="records"),
        "group_lasso": group_summary.to_dict(orient="records"),
    }


# ============================================================================
# Main Entry Point
# ============================================================================

def main() -> None:
    """Execute the full HW1 analysis pipeline.

    High-level flow:
        1. Parse CLI args and create output directories.
        2. Load GKX data, compute EDA statistics.
        3. Impute missing values (Step 1: monthly median).
        4. Build expanding-window CV folds.
        5. Fit OLS, Lasso, Ridge across folds; record metrics.
        6. Compute long-short portfolio economic value.
        7. Run Group Lasso bonus with macro predictors.
        8. Save all tables (LaTeX), figures (PNG), and data (CSV/JSON).
    """
    args = parse_args()
    project_dir = args.project_dir.resolve()
    output_paths = ensure_dirs(project_dir)

    sns.set_theme(style="whitegrid")  # Clean plot style

    # ---- Step 1: Load data & EDA ----
    print("Loading GKX data ...")
    df, feature_cols = load_gkx(project_dir, max_rows=args.max_rows)
    sample_summary = build_sample_summary(df, feature_cols)
    yearly_missing = build_yearly_missing(df, feature_cols)
    yearly_missing_full = build_yearly_missing_full_history(project_dir, feature_cols)

    # ---- Step 2: Impute missing values (cross-sectional median) ----
    df, missing_compare = monthly_median_fill(df, feature_cols)

    # ---- Step 3: Build 5 expanding-window CV folds ----
    folds = build_folds(pd.PeriodIndex(sorted(df["DATE"].dt.to_period("M").unique()), freq="M"))

    # ---- Step 4: Evaluate models across folds ----
    print("Evaluating OLS, Lasso, and Ridge ...")
    fold_metrics, model_summary, predictions, final_payload = evaluate_models(df, feature_cols, folds)

    # ---- Step 5: Economic value (long-short portfolio) ----
    print("Computing economic value ...")
    econ_summary, econ_monthly = build_economic_value(predictions)

    # ---- Step 6: Bonus — Group Lasso with macros ----
    print("Running macro merge and group lasso bonus ...")
    group_summary, group_selection, feature_group_mapping = run_group_lasso_bonus(
        project_dir,
        final_payload,
        feature_cols,
    )

    # ---- Step 7: Save all outputs ----
    print("Saving tables and figures ...")

    # LaTeX table snippets (for \input{} in the solution report)
    save_table(sample_summary, output_paths["tables"] / "sample_summary.tex", float_fmt="%.6f")
    save_table(
        missing_compare.head(15),
        output_paths["tables"] / "missing_compare_top15.tex",
        float_fmt="%.2f",
        escape=True,
    )
    save_table(fold_metrics, output_paths["tables"] / "fold_metrics.tex", float_fmt="%.6f")
    save_table(model_summary, output_paths["tables"] / "model_summary.tex", float_fmt="%.6f")
    save_table(econ_summary, output_paths["tables"] / "economic_value.tex", float_fmt="%.4f")
    save_table(group_summary, output_paths["tables"] / "group_lasso_summary.tex", float_fmt="%.6f")
    save_table(group_selection, output_paths["tables"] / "group_selection.tex", float_fmt="%.4f")
    save_table(
        feature_group_mapping,
        output_paths["tables"] / "feature_group_mapping.tex",
        escape=True,
        longtable=True,
    )

    # PNG figures
    plot_return_distribution(df, output_paths["figures"] / "ret_distribution.png")
    plot_missing_heatmap(yearly_missing_full, output_paths["figures"] / "yearly_missing_heatmap.png")
    plot_fold_performance(fold_metrics, output_paths["figures"] / "fold_performance.png")
    coefficient_frame = plot_coefficients(final_payload, output_paths["figures"] / "coefficient_comparison.png")
    plot_cumulative_returns(econ_monthly, output_paths["figures"] / "cumulative_returns.png")
    plot_group_norms(group_selection, output_paths["figures"] / "group_norms.png")

    # CSV data files
    fold_metrics.to_csv(output_paths["data"] / "fold_metrics.csv", index=False)
    model_summary.to_csv(output_paths["data"] / "model_summary.csv", index=False)
    econ_summary.to_csv(output_paths["data"] / "economic_value.csv", index=False)
    econ_monthly.to_csv(output_paths["data"] / "economic_value_monthly.csv", index=False)
    group_summary.to_csv(output_paths["data"] / "group_lasso_summary.csv", index=False)
    group_selection.to_csv(output_paths["data"] / "group_selection.csv", index=False)
    feature_group_mapping.to_csv(output_paths["data"] / "feature_group_mapping.csv", index=False)
    coefficient_frame.to_csv(output_paths["data"] / "coefficients.csv", index=False)

    # JSON summary (all key results in one file)
    results_json = build_results_json(sample_summary, folds, model_summary, econ_summary, group_summary)
    (output_paths["data"] / "results.json").write_text(
        json.dumps(results_json, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )

    print("Pipeline completed.")


if __name__ == "__main__":
    main()

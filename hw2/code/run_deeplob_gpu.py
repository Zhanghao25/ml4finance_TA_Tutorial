"""
DeepLOB — Optimized GPU Training Script
========================================
Fixes applied:
  1. Removed softmax from forward() — CrossEntropyLoss already includes log_softmax
  2. No padding in Conv(4,1) layers — matches the original paper architecture
  3. Added early stopping with patience
  4. GPU training with proper device handling
  5. Comprehensive metrics, confusion matrix, ROC curves, and training curves
"""

import os
import json
import time
import random
import math
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from tqdm.auto import tqdm

# ── Configuration ───────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-4
EPOCHS = 50
PATIENCE = 5
K_VALUE = 4          # index into label rows: 0→k1, 1→k2, 2→k3, 3→k5, 4→k10
WINDOW_SIZE = 100
NUM_FEATURES = 40
DEVICE = "cuda:0"

OUTPUT_DIR = BASE_DIR / "output_gpu"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
DATA_DIR = OUTPUT_DIR / "data"

for d in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Data Loading ────────────────────────────────────────────
def prepare_x(data):
    """Extract top-40 features and transpose to (events, features)."""
    return data[:NUM_FEATURES, :].T.astype(np.float32)


def get_label(data):
    """Extract last 5 label rows and transpose to (events, 5)."""
    return data[-5:, :].T


def data_classification(X, Y, T):
    """Build sliding windows of length T."""
    N, D = X.shape
    dataY = Y[T - 1:N]
    dataX = np.zeros((N - T + 1, T, D), dtype=np.float32)
    for i in range(T, N + 1):
        dataX[i - T] = X[i - T:i, :]
    return dataX, dataY


class LOBDataset(Dataset):
    def __init__(self, data, k, T=WINDOW_SIZE):
        x = prepare_x(data)
        y = get_label(data)
        x, y = data_classification(x, y, T)
        y = y[:, k].astype(np.int64) - 1  # convert 1,2,3 → 0,1,2
        self.length = len(x)
        self.x = torch.from_numpy(x).unsqueeze(1)  # add channel dim → (N, 1, T, D)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ── Model ───────────────────────────────────────────────────
class DeepLOB(nn.Module):
    """
    DeepLOB (Zhang et al., 2019)
    - Conv blocks WITHOUT padding on (4,1) kernels → time dim naturally shrinks
    - Forward returns raw logits (NO softmax) — use with CrossEntropyLoss
    """
    def __init__(self, num_classes=3):
        super().__init__()
        # Conv block 1: LeakyReLU
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),           # NO padding
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),           # NO padding
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
        )
        # Conv block 2: Tanh
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),           # NO padding
            nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),           # NO padding
            nn.Tanh(), nn.BatchNorm2d(32),
        )
        # Conv block 3: LeakyReLU
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 10)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),           # NO padding
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),           # NO padding
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
        )
        # Inception branches
        self.inp1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        # LSTM + FC
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # Convolutional feature extraction
        x = self.conv1(x)   # [B,32,94,20]
        x = self.conv2(x)   # [B,32,88,10]
        x = self.conv3(x)   # [B,32,82,1]
        # Inception
        x = torch.cat([self.inp1(x), self.inp2(x), self.inp3(x)], dim=1)  # [B,192,82,1]
        # Reshape for LSTM
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)    # [B,82,192]
        x, _ = self.lstm(x)
        x = x[:, -1, :]     # last timestep → [B,64]
        # ✅ Return RAW LOGITS — no softmax here!
        return self.fc(x)    # [B,3]


# ── Training ────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []

    for inputs, targets in loader:
        inputs = inputs.to(device, dtype=torch.float32)
        targets = targets.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets, all_probs = [], [], []

    for inputs, targets in loader:
        inputs = inputs.to(device, dtype=torch.float32)
        targets = targets.to(device, dtype=torch.long)

        logits = model(inputs)
        loss = criterion(logits, targets)

        total_loss += loss.item() * inputs.size(0)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_probs = np.concatenate(all_probs)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }, y_true, y_pred, y_probs


# ── Visualization ───────────────────────────────────────────
def plot_training_history(history, save_path):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = [h["epoch"] for h in history]

    # Loss
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", label="Train", lw=2)
    axes[0].plot(epochs, [h["val_loss"] for h in history], "s-", label="Validation", lw=2)
    axes[0].set_title("Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-Entropy")
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, [h["train_acc"] for h in history], "o-", label="Train", lw=2)
    axes[1].plot(epochs, [h["val_acc"] for h in history], "s-", label="Validation", lw=2)
    axes[1].set_title("Accuracy", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    # Macro F1
    axes[2].plot(epochs, [h["train_f1"] for h in history], "o-", label="Train", lw=2)
    axes[2].plot(epochs, [h["val_f1"] for h in history], "s-", label="Validation", lw=2)
    axes[2].set_title("Macro F1", fontsize=14, fontweight="bold")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Macro F1")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path):
    classes = ["Down", "Stationary", "Up"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Test Confusion Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {save_path}")


def plot_classification_metrics(y_true, y_pred, save_path):
    classes = ["Down", "Stationary", "Up"]
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    metrics = ["precision", "recall", "f1-score"]
    df = pd.DataFrame(report).T.iloc[:3][metrics]

    fig, ax = plt.subplots(figsize=(8, 5))
    df.plot(kind="bar", ax=ax)
    ax.set_title("Performance Metrics by Class", fontsize=14, fontweight="bold")
    ax.set_xlabel("Class"); ax.set_ylabel("Score")
    ax.set_ylim([0, 1]); ax.legend(fontsize=11)
    ax.set_xticklabels(classes, rotation=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {save_path}")


def plot_roc_curves(y_true, y_probs, save_path):
    classes = ["Down", "Stationary", "Up"]
    y_bin = label_binarize(y_true, classes=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(8, 7))
    for i in range(3):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=2)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Multi-class ROC Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {save_path}")


# ── Main ────────────────────────────────────────────────────
def main():
    set_seed(SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"🖥  Device: {device}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(device)}")
        print(f"    VRAM: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")

    # ── Load data ───────────────────────────────────────────
    print("\n📂 Loading data...")
    t0 = time.time()

    zscore_data = np.loadtxt(BASE_DIR / "Train_Dst_NoAuction_ZScore_CF_7.txt")
    split_idx = int(math.floor(zscore_data.shape[1] * 0.8))
    zscore_train = zscore_data[:, :split_idx]
    zscore_val = zscore_data[:, split_idx:]

    zscore_test1 = np.loadtxt(BASE_DIR / "Test_Dst_NoAuction_ZScore_CF_7.txt")
    zscore_test2 = np.loadtxt(BASE_DIR / "Test_Dst_NoAuction_ZScore_CF_8.txt")
    zscore_test3 = np.loadtxt(BASE_DIR / "Test_Dst_NoAuction_ZScore_CF_9.txt")
    zscore_test = np.hstack((zscore_test1, zscore_test2, zscore_test3))

    print(f"    Train: {zscore_train.shape}, Val: {zscore_val.shape}, Test: {zscore_test.shape}")
    print(f"    Loaded in {time.time() - t0:.1f}s")

    # ── Create datasets and loaders ─────────────────────────
    print("\n🔧 Building datasets (k_index={}, horizon=k10)...".format(K_VALUE))
    dataset_train = LOBDataset(zscore_train, k=K_VALUE)
    dataset_val = LOBDataset(zscore_val, k=K_VALUE)
    dataset_test = LOBDataset(zscore_test, k=K_VALUE)

    print(f"    Train: {len(dataset_train)} windows")
    print(f"    Val:   {len(dataset_val)} windows")
    print(f"    Test:  {len(dataset_test)} windows")

    # Label distribution
    train_labels = dataset_train.y.numpy()
    counts = np.bincount(train_labels, minlength=3)
    print(f"    Label dist: Down={counts[0]}, Stat={counts[1]}, Up={counts[2]}")

    train_loader = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(dataset_val, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)
    test_loader = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, pin_memory=True)

    # ── Model ───────────────────────────────────────────────
    model = DeepLOB(num_classes=3).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 Model: DeepLOB ({param_count:,} parameters)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ── Training loop ───────────────────────────────────────
    print(f"\n🚀 Training: {EPOCHS} epochs, patience={PATIENCE}, lr={LEARNING_RATE}")
    print("=" * 90)

    history = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        t_start = time.time()

        train_m = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_m, _, _, _ = evaluate(model, val_loader, criterion, device)

        elapsed = time.time() - t_start

        row = {
            "epoch": epoch,
            "train_loss": train_m["loss"], "val_loss": val_m["loss"],
            "train_acc": train_m["accuracy"], "val_acc": val_m["accuracy"],
            "train_f1": train_m["f1_macro"], "val_f1": val_m["f1_macro"],
            "seconds": elapsed,
        }
        history.append(row)

        improved = "✓ BEST" if val_m["loss"] < best_val_loss else ""
        print(f"  Epoch {epoch:>2}/{EPOCHS}  "
              f"train_loss={train_m['loss']:.4f}  val_loss={val_m['loss']:.4f}  "
              f"train_f1={train_m['f1_macro']:.4f}  val_f1={val_m['f1_macro']:.4f}  "
              f"time={elapsed:.1f}s  {improved}")

        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n  ⏹ Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

    print("=" * 90)
    print(f"  Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")

    # ── Save checkpoint ─────────────────────────────────────
    ckpt_path = DATA_DIR / "best_model_gpu.pt"
    torch.save(best_state, ckpt_path)
    print(f"  💾 Checkpoint: {ckpt_path}")

    # ── Load best & evaluate on test set ────────────────────
    model.load_state_dict(best_state)

    print("\n📈 Evaluating on test set...")
    test_m, y_true, y_pred, y_probs = evaluate(model, test_loader, criterion, device)

    print(f"\n{'='*60}")
    print(f"  TEST RESULTS (best epoch = {best_epoch})")
    print(f"{'='*60}")
    print(f"  Accuracy:        {test_m['accuracy']:.4f}")
    print(f"  Precision(macro): {test_m['precision_macro']:.4f}")
    print(f"  Recall(macro):    {test_m['recall_macro']:.4f}")
    print(f"  F1(macro):        {test_m['f1_macro']:.4f}")
    print(f"  Test Loss:        {test_m['loss']:.4f}")
    print(f"{'='*60}")

    # Classification report
    classes = ["Down", "Stationary", "Up"]
    print("\n" + classification_report(y_true, y_pred, target_names=classes))

    # ── Save history ────────────────────────────────────────
    history_df = pd.DataFrame(history)
    history_df.to_csv(DATA_DIR / "training_history.csv", index=False)

    # ── Save results JSON ───────────────────────────────────
    results = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_metrics": test_m,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "config": {
            "epochs": EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
            "lr": LEARNING_RATE, "seed": SEED, "device": str(device),
            "k_index": K_VALUE, "window_size": WINDOW_SIZE,
        }
    }
    (DATA_DIR / "results.json").write_text(json.dumps(results, indent=2))

    # ── Plots ───────────────────────────────────────────────
    print("\n🎨 Generating plots...")
    plot_training_history(history, FIGURES_DIR / "training_history.png")
    plot_confusion_matrix(y_true, y_pred, FIGURES_DIR / "confusion_matrix.png")
    plot_classification_metrics(y_true, y_pred, FIGURES_DIR / "classification_metrics.png")
    plot_roc_curves(y_true, y_probs, FIGURES_DIR / "roc_curves.png")

    # ── Comparison table ────────────────────────────────────
    paper_acc = 84.47   # from paper Table II, k=10
    paper_f1 = 83.40
    our_acc = test_m["accuracy"] * 100
    our_f1 = test_m["f1_macro"] * 100

    compare = pd.DataFrame([{
        "Run": "Previous CPU (6ep, double-softmax)",
        "Accuracy %": 73.22, "Macro F1 %": 73.27,
    }, {
        "Run": "Previous GPU (50ep, double-softmax)",
        "Accuracy %": 74.88, "Macro F1 %": 75.00,
    }, {
        "Run": f"This run (GPU, {best_epoch}ep, fixed)",
        "Accuracy %": round(our_acc, 2), "Macro F1 %": round(our_f1, 2),
    }, {
        "Run": "Paper benchmark (Zhang 2019)",
        "Accuracy %": paper_acc, "Macro F1 %": paper_f1,
    }])
    compare.to_csv(DATA_DIR / "comparison.csv", index=False)
    print(f"\n📋 Comparison table:")
    print(compare.to_string(index=False))

    # Save LaTeX table
    tex = compare.to_latex(index=False, float_format="%.2f")
    (TABLES_DIR / "comparison.tex").write_text(tex)

    total_time = sum(h["seconds"] for h in history)
    print(f"\n✅ Done! Total training time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"   All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

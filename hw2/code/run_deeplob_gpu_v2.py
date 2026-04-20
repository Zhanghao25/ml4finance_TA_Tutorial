"""
DeepLOB — Optimized GPU Training Script v2
===========================================
Improvements over v1:
  1. Larger patience (10) to avoid premature early stopping
  2. Weight decay (L2 regularization) to combat overfitting
  3. Learning rate scheduler (ReduceLROnPlateau) 
  4. Dropout before FC layer
  5. Best model saved by BEST val F1 (not val loss) — more aligned with final metric
"""

import os, json, time, random, math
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

# ── Configuration ───────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 100
PATIENCE = 10          # patience on val F1 (generously longer)
K_VALUE = 0            # index into label rows → k=10 horizon
WINDOW_SIZE = 100
NUM_FEATURES = 40
DEVICE = "cuda:0"
DROPOUT = 0.2

OUTPUT_DIR = BASE_DIR / "output_gpu_v2"
FIGURES_DIR = OUTPUT_DIR / "figures"
DATA_DIR = OUTPUT_DIR / "data"
for d in [FIGURES_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


# ── Data ────────────────────────────────────────────────────
def prepare_x(data):
    return data[:NUM_FEATURES, :].T.astype(np.float32)

def get_label(data):
    return data[-5:, :].T

def data_classification(X, Y, T):
    N, D = X.shape
    dataY = Y[T-1:N]
    dataX = np.zeros((N-T+1, T, D), dtype=np.float32)
    for i in range(T, N+1):
        dataX[i-T] = X[i-T:i, :]
    return dataX, dataY

class LOBDataset(Dataset):
    def __init__(self, data, k, T=WINDOW_SIZE):
        x = prepare_x(data)
        y = get_label(data)
        x, y = data_classification(x, y, T)
        y = y[:, k].astype(np.int64) - 1
        self.length = len(x)
        self.x = torch.from_numpy(x).unsqueeze(1)
        self.y = torch.from_numpy(y)
    def __len__(self): return self.length
    def __getitem__(self, idx): return self.x[idx], self.y[idx]


# ── Model ───────────────────────────────────────────────────
class DeepLOB(nn.Module):
    """
    DeepLOB — fixed version:
    - No padding on Conv(4,1) kernels
    - Raw logits output (no softmax)
    - Dropout before FC
    """
    def __init__(self, num_classes=3, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, (1,2), stride=(1,2)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, (1,2), stride=(1,2)),
            nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)), nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)), nn.Tanh(), nn.BatchNorm2d(32),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, (1,10)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
        )
        self.inp1 = nn.Sequential(
            nn.Conv2d(32, 64, (1,1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, (3,1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(32, 64, (1,1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, (5,1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3,1), stride=(1,1), padding=(1,0)),
            nn.Conv2d(32, 64, (1,1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.cat([self.inp1(x), self.inp2(x), self.inp3(x)], dim=1)
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.dropout(x)
        return self.fc(x)   # raw logits


# ── Train / Eval ────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    all_p, all_t = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device, dtype=torch.float32), yb.to(device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward(); optimizer.step()
        loss_sum += loss.item()*xb.size(0)
        p = logits.argmax(1)
        correct += (p==yb).sum().item()
        total += yb.size(0)
        all_p.append(p.cpu().numpy()); all_t.append(yb.cpu().numpy())
    yt, yp = np.concatenate(all_t), np.concatenate(all_p)
    return {"loss": loss_sum/total, "acc": correct/total,
            "f1": f1_score(yt,yp,average="macro",zero_division=0)}

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    all_p, all_t, all_prob = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device, dtype=torch.float32), yb.to(device, dtype=torch.long)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss_sum += loss.item()*xb.size(0)
        prob = torch.softmax(logits, dim=1)
        p = logits.argmax(1)
        correct += (p==yb).sum().item()
        total += yb.size(0)
        all_p.append(p.cpu().numpy()); all_t.append(yb.cpu().numpy())
        all_prob.append(prob.cpu().numpy())
    yt, yp = np.concatenate(all_t), np.concatenate(all_p)
    yprob = np.concatenate(all_prob)
    return {"loss": loss_sum/total, "acc": correct/total,
            "f1": f1_score(yt,yp,average="macro",zero_division=0),
            "prec": precision_score(yt,yp,average="macro",zero_division=0),
            "rec": recall_score(yt,yp,average="macro",zero_division=0)}, yt, yp, yprob


# ── Plots ───────────────────────────────────────────────────
def plot_history(hist, save):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1,3,figsize=(18,5))
    ep = [h["ep"] for h in hist]
    lr_vals = [h.get("lr") for h in hist]

    axes[0].plot(ep, [h["t_loss"] for h in hist], "o-", label="Train", lw=2)
    axes[0].plot(ep, [h["v_loss"] for h in hist], "s-", label="Val", lw=2)
    axes[0].set_title("Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("CE Loss"); axes[0].legend()

    axes[1].plot(ep, [h["t_acc"] for h in hist], "o-", label="Train", lw=2)
    axes[1].plot(ep, [h["v_acc"] for h in hist], "s-", label="Val", lw=2)
    axes[1].set_title("Accuracy", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Acc"); axes[1].legend()

    axes[2].plot(ep, [h["t_f1"] for h in hist], "o-", label="Train", lw=2)
    axes[2].plot(ep, [h["v_f1"] for h in hist], "s-", label="Val", lw=2)
    axes[2].set_title("Macro F1", fontsize=14, fontweight="bold")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("F1"); axes[2].legend()

    fig.tight_layout(); fig.savefig(save, dpi=200, bbox_inches="tight"); plt.close(fig)

def plot_cm(yt, yp, save):
    cm = confusion_matrix(yt, yp, labels=[0,1,2])
    fig, ax = plt.subplots(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Down","Stat","Up"], yticklabels=["Down","Stat","Up"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Test Confusion Matrix", fontweight="bold")
    fig.tight_layout(); fig.savefig(save, dpi=200, bbox_inches="tight"); plt.close(fig)

def plot_metrics(yt, yp, save):
    rp = classification_report(yt, yp, target_names=["Down","Stat","Up"], output_dict=True)
    df = pd.DataFrame(rp).T.iloc[:3][["precision","recall","f1-score"]]
    fig, ax = plt.subplots(figsize=(8,5))
    df.plot(kind="bar", ax=ax); ax.set_ylim([0,1]); ax.set_xticklabels(["Down","Stat","Up"], rotation=0)
    ax.set_title("Per-class Metrics", fontweight="bold"); ax.legend(fontsize=11)
    fig.tight_layout(); fig.savefig(save, dpi=200, bbox_inches="tight"); plt.close(fig)

def plot_roc(yt, yprob, save):
    ybin = label_binarize(yt, classes=[0,1,2])
    fig, ax = plt.subplots(figsize=(8,7))
    for i, c in enumerate(["Down","Stat","Up"]):
        fpr, tpr, _ = roc_curve(ybin[:,i], yprob[:,i])
        ax.plot(fpr, tpr, lw=2, label=f"{c} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],"k--",lw=2)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curves", fontweight="bold"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(save, dpi=200, bbox_inches="tight"); plt.close(fig)


# ── Main ────────────────────────────────────────────────────
def main():
    set_seed(SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"🖥  Device: {device}  ({torch.cuda.get_device_name(device)})")

    # ── Data ────────────────────────────────────────────────
    print("\n📂 Loading data...")
    t0 = time.time()
    raw = np.loadtxt(BASE_DIR / "Train_Dst_NoAuction_ZScore_CF_7.txt")
    split = int(math.floor(raw.shape[1] * 0.8))
    train_data, val_data = raw[:, :split], raw[:, split:]

    test1 = np.loadtxt(BASE_DIR / "Test_Dst_NoAuction_ZScore_CF_7.txt")
    test2 = np.loadtxt(BASE_DIR / "Test_Dst_NoAuction_ZScore_CF_8.txt")
    test3 = np.loadtxt(BASE_DIR / "Test_Dst_NoAuction_ZScore_CF_9.txt")
    test_data = np.hstack((test1, test2, test3))
    print(f"    Train={train_data.shape} Val={val_data.shape} Test={test_data.shape}  ({time.time()-t0:.1f}s)")

    ds_train = LOBDataset(train_data, K_VALUE)
    ds_val = LOBDataset(val_data, K_VALUE)
    ds_test = LOBDataset(test_data, K_VALUE)

    ld_train = DataLoader(ds_train, BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    ld_val   = DataLoader(ds_val,   BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    ld_test  = DataLoader(ds_test,  BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    counts = np.bincount(ds_train.y.numpy(), minlength=3)
    print(f"    Train: {len(ds_train)} | Val: {len(ds_val)} | Test: {len(ds_test)}")
    print(f"    Labels: Down={counts[0]:,}  Stat={counts[1]:,}  Up={counts[2]:,}")

    # ── Model ───────────────────────────────────────────────
    model = DeepLOB(num_classes=3, dropout=DROPOUT).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 DeepLOB: {nparams:,} params, dropout={DROPOUT}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, verbose=True)

    # ── Training ────────────────────────────────────────────
    print(f"\n🚀 Training: max {EPOCHS} epochs, patience={PATIENCE}, lr={LEARNING_RATE}")
    print(f"   weight_decay={WEIGHT_DECAY}, scheduler=ReduceLROnPlateau(patience=3, factor=0.5)")
    print("="*100)

    hist = []
    best_val_f1 = 0.0
    best_state = None
    best_ep = 0
    no_improve = 0

    for ep in range(1, EPOCHS+1):
        t_s = time.time()
        tm = train_epoch(model, ld_train, criterion, optimizer, device)
        vm, _, _, _ = evaluate(model, ld_val, criterion, device)
        elapsed = time.time() - t_s

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(vm["f1"])

        hist.append({"ep": ep, "t_loss": tm["loss"], "v_loss": vm["loss"],
                      "t_acc": tm["acc"], "v_acc": vm["acc"],
                      "t_f1": tm["f1"], "v_f1": vm["f1"], "lr": cur_lr, "sec": elapsed})

        tag = ""
        if vm["f1"] > best_val_f1:
            best_val_f1 = vm["f1"]
            best_ep = ep
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tag = " ✓ BEST"
        else:
            no_improve += 1

        print(f"  Ep {ep:>3}/{EPOCHS}  "
              f"loss={tm['loss']:.4f}/{vm['loss']:.4f}  "
              f"acc={tm['acc']:.4f}/{vm['acc']:.4f}  "
              f"f1={tm['f1']:.4f}/{vm['f1']:.4f}  "
              f"lr={cur_lr:.1e}  "
              f"{elapsed:.0f}s{tag}")

        if no_improve >= PATIENCE:
            print(f"\n  ⏹ Early stopping at epoch {ep}")
            break

    print("="*100)
    print(f"  Best val F1: {best_val_f1:.4f} at epoch {best_ep}")

    ckpt = DATA_DIR / "best_model_v2.pt"
    torch.save(best_state, ckpt)
    print(f"  💾 {ckpt}")

    # ── Test ────────────────────────────────────────────────
    model.load_state_dict(best_state)
    print("\n📈 Test evaluation...")
    tm, yt, yp, yprob = evaluate(model, ld_test, criterion, device)

    print(f"\n{'='*60}")
    print(f"  TEST  (best epoch={best_ep})")
    print(f"{'='*60}")
    print(f"  Accuracy:   {tm['acc']:.4f}")
    print(f"  Precision:  {tm['prec']:.4f}")
    print(f"  Recall:     {tm['rec']:.4f}")
    print(f"  Macro F1:   {tm['f1']:.4f}")
    print(f"  Loss:       {tm['loss']:.4f}")
    print(f"{'='*60}")
    print("\n" + classification_report(yt, yp, target_names=["Down","Stat","Up"]))

    # ── Save ────────────────────────────────────────────────
    pd.DataFrame(hist).to_csv(DATA_DIR / "history.csv", index=False)

    results = {
        "best_epoch": best_ep, "best_val_f1": best_val_f1,
        "test": tm,
        "cm": confusion_matrix(yt, yp, labels=[0,1,2]).tolist(),
        "config": {"epochs": EPOCHS, "patience": PATIENCE, "lr": LEARNING_RATE,
                    "wd": WEIGHT_DECAY, "bs": BATCH_SIZE, "dropout": DROPOUT,
                    "seed": SEED, "device": str(device), "k_idx": K_VALUE},
    }
    (DATA_DIR / "results.json").write_text(json.dumps(results, indent=2))

    # ── Plots ───────────────────────────────────────────────
    print("\n🎨 Plots...")
    plot_history(hist, FIGURES_DIR / "training_history.png")
    plot_cm(yt, yp, FIGURES_DIR / "confusion_matrix.png")
    plot_metrics(yt, yp, FIGURES_DIR / "classification_metrics.png")
    plot_roc(yt, yprob, FIGURES_DIR / "roc_curves.png")
    print(f"  Saved to {FIGURES_DIR}")

    # ── Comparison ──────────────────────────────────────────
    comp = pd.DataFrame([
        {"Run": "Previous CPU (6ep, double-softmax)",    "Acc%": 73.22, "F1%": 73.27},
        {"Run": "Previous GPU (50ep, double-softmax)",   "Acc%": 74.88, "F1%": 75.00},
        {"Run": f"v1 fixed (GPU, 5ep, no-reg)",          "Acc%": 72.85, "F1%": 72.83},
        {"Run": f"v2 fixed (GPU, {best_ep}ep, reg+sched)",
                "Acc%": round(tm['acc']*100, 2), "F1%": round(tm['f1']*100, 2)},
        {"Run": "Paper (Zhang 2019, k=10)",              "Acc%": 84.47, "F1%": 83.40},
    ])
    print(f"\n📋 Comparison:")
    print(comp.to_string(index=False))
    comp.to_csv(DATA_DIR / "comparison.csv", index=False)

    total_t = sum(h["sec"] for h in hist)
    print(f"\n✅ Done! {total_t:.0f}s ({total_t/60:.1f} min)")
    print(f"   Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

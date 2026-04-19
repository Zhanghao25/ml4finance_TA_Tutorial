"""
DeepLOB — Bonus Tasks
=====================
Bonus 1: Multi-horizon analysis (k = 1, 2, 3, 5, 10)
Bonus 2: Asset-specific vs Universal model comparison

Uses the same model architecture and training setup as the main experiment (GPU v2).
"""

import os, json, time, random, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report
)

# ── Config ──────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
SEED = 42; BS = 64; LR = 1e-3; WD = 1e-5
EPOCHS = 50; PATIENCE = 8; DROPOUT = 0.2
WINDOW = 100; NFEAT = 40; DEVICE = "cuda:0"

HORIZONS = {1: 0, 2: 1, 3: 2, 5: 3, 10: 4}  # k → label row index
STOCK_NAMES = ["Kesko", "Outokumpu", "Sampo", "Rautaruukki", "Wartsila"]

OUT = BASE / "output_bonus"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "data").mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(parents=True, exist_ok=True)


def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


# ── Data ────────────────────────────────────────────────────
class LOBDataset(Dataset):
    def __init__(self, raw, k_idx, T=WINDOW):
        x = raw[:NFEAT, :].T.astype(np.float32)
        y = raw[-5:, :].T
        N = x.shape[0]
        self.y = torch.from_numpy(y[T-1:N, k_idx].astype(np.int64) - 1)
        data = np.zeros((N-T+1, T, NFEAT), dtype=np.float32)
        for i in range(T, N+1):
            data[i-T] = x[i-T:i]
        self.x = torch.from_numpy(data).unsqueeze(1)
        self.length = len(self.y)
    def __len__(self): return self.length
    def __getitem__(self, i): return self.x[i], self.y[i]


def detect_stock_boundaries(raw):
    """Detect 5 stock boundaries in test files via price jumps."""
    ask = raw[0, :]
    diffs = np.abs(np.diff(ask))
    th = np.mean(diffs) + 5 * np.std(diffs)
    jumps = np.where(diffs > th)[0]
    bounds = [0] + list(jumps + 1) + [raw.shape[1]]
    if len(bounds) - 1 != 5:
        # Fallback: equal split
        n = raw.shape[1] // 5
        bounds = [i * n for i in range(6)]
    return bounds


# ── Model ───────────────────────────────────────────────────
class DeepLOB(nn.Module):
    def __init__(self, nc=3, dp=0.0):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1,32,(1,2),stride=(1,2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32,32,(4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32,32,(4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32))
        self.conv2 = nn.Sequential(
            nn.Conv2d(32,32,(1,2),stride=(1,2)), nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32,32,(4,1)), nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32,32,(4,1)), nn.Tanh(), nn.BatchNorm2d(32))
        self.conv3 = nn.Sequential(
            nn.Conv2d(32,32,(1,10)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32,32,(4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32,32,(4,1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32))
        self.inp1 = nn.Sequential(
            nn.Conv2d(32,64,(1,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64,64,(3,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64))
        self.inp2 = nn.Sequential(
            nn.Conv2d(32,64,(1,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64,64,(5,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64))
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3,1),stride=(1,1),padding=(1,0)),
            nn.Conv2d(32,64,(1,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(64))
        self.lstm = nn.LSTM(192, 64, 1, batch_first=True)
        self.drop = nn.Dropout(dp)
        self.fc = nn.Linear(64, nc)

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        x = torch.cat([self.inp1(x), self.inp2(x), self.inp3(x)], dim=1)
        x = x.permute(0,2,1,3).reshape(x.shape[0], x.shape[2], -1)
        x, _ = self.lstm(x)
        return self.fc(self.drop(x[:, -1, :]))


# ── Train / Eval ────────────────────────────────────────────
def train_ep(model, ld, crit, opt, dev):
    model.train(); ls, c, n = 0., 0, 0
    for xb, yb in ld:
        xb, yb = xb.to(dev, dtype=torch.float32), yb.to(dev, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        lo = model(xb); loss = crit(lo, yb); loss.backward(); opt.step()
        ls += loss.item()*xb.size(0); c += (lo.argmax(1)==yb).sum().item(); n += yb.size(0)
    return ls/n, c/n

@torch.no_grad()
def eval_ep(model, ld, crit, dev):
    model.eval(); ls, c, n = 0., 0, 0
    ap, at = [], []
    for xb, yb in ld:
        xb, yb = xb.to(dev, dtype=torch.float32), yb.to(dev, dtype=torch.long)
        lo = model(xb); loss = crit(lo, yb)
        ls += loss.item()*xb.size(0)
        p = lo.argmax(1); c += (p==yb).sum().item(); n += yb.size(0)
        ap.append(p.cpu().numpy()); at.append(yb.cpu().numpy())
    yt, yp = np.concatenate(at), np.concatenate(ap)
    return {"loss": ls/n, "acc": c/n,
            "f1": f1_score(yt,yp,average="macro",zero_division=0),
            "prec": precision_score(yt,yp,average="macro",zero_division=0),
            "rec": recall_score(yt,yp,average="macro",zero_division=0)}, yt, yp


def train_model(train_raw, val_raw, test_raw, k_idx, tag="", epochs=EPOCHS):
    """Train a DeepLOB model and return test metrics."""
    seed_all(SEED)
    dev = torch.device(DEVICE)

    ds_tr = LOBDataset(train_raw, k_idx)
    ds_va = LOBDataset(val_raw, k_idx)
    ds_te = LOBDataset(test_raw, k_idx)

    ld_tr = DataLoader(ds_tr, BS, shuffle=True,  num_workers=4, pin_memory=True)
    ld_va = DataLoader(ds_va, BS, shuffle=False, num_workers=4, pin_memory=True)
    ld_te = DataLoader(ds_te, BS, shuffle=False, num_workers=4, pin_memory=True)

    model = DeepLOB(3, DROPOUT).to(dev)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=3)

    best_f1, best_state, best_ep, no_imp = 0., None, 0, 0

    for ep in range(1, epochs+1):
        t0 = time.time()
        tl, ta = train_ep(model, ld_tr, crit, opt, dev)
        vm, _, _ = eval_ep(model, ld_va, crit, dev)
        sched.step(vm["f1"])
        dt = time.time() - t0

        mark = ""
        if vm["f1"] > best_f1:
            best_f1 = vm["f1"]; best_ep = ep; no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = " ✓"
        else:
            no_imp += 1

        print(f"    [{tag}] ep {ep:>2}  loss={tl:.4f}/{vm['loss']:.4f}  "
              f"f1={ta:.3f}/{vm['f1']:.4f}  {dt:.0f}s{mark}")

        if no_imp >= PATIENCE:
            print(f"    [{tag}] early stop at {ep}")
            break

    model.load_state_dict(best_state)
    tm, yt, yp = eval_ep(model, ld_te, crit, dev)
    print(f"    [{tag}] TEST: acc={tm['acc']:.4f} f1={tm['f1']:.4f} (best ep={best_ep})")
    return tm, yt, yp, best_ep


# ── Main ────────────────────────────────────────────────────
def main():
    dev = torch.device(DEVICE)
    print(f"🖥  {torch.cuda.get_device_name(dev)}")

    # ── Load data ───────────────────────────────────────────
    print("\n📂 Loading data...")
    full_train = np.loadtxt(BASE / "Train_Dst_NoAuction_ZScore_CF_7.txt")
    test1 = np.loadtxt(BASE / "Test_Dst_NoAuction_ZScore_CF_7.txt")
    test2 = np.loadtxt(BASE / "Test_Dst_NoAuction_ZScore_CF_8.txt")
    test3 = np.loadtxt(BASE / "Test_Dst_NoAuction_ZScore_CF_9.txt")
    test_all = np.hstack((test1, test2, test3))
    print(f"    Train: {full_train.shape}, Test: {test_all.shape}")

    # Universal train/val split (80/20)
    split = int(math.floor(full_train.shape[1] * 0.8))
    train_u = full_train[:, :split]
    val_u = full_train[:, split:]

    # ================================================================
    # BONUS 1: Multi-horizon
    # ================================================================
    print("\n" + "="*80)
    print("  BONUS 1: Multi-horizon Analysis")
    print("="*80)

    horizon_results = []
    for k, k_idx in HORIZONS.items():
        print(f"\n📊 Training for k={k} (label index {k_idx})...")
        tm, yt, yp, bep = train_model(train_u, val_u, test_all, k_idx, tag=f"k={k}")
        horizon_results.append({
            "k": k, "acc": tm["acc"], "prec": tm["prec"],
            "rec": tm["rec"], "f1": tm["f1"], "best_ep": bep
        })

    hr_df = pd.DataFrame(horizon_results)
    hr_df.to_csv(OUT / "data" / "horizon_results.csv", index=False)
    print(f"\n📋 Multi-horizon Results:")
    print(hr_df.to_string(index=False))

    # ── Plot: multi-horizon ─────────────────────────────────
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ks = hr_df["k"].values
    x_pos = range(len(ks))
    x_labels = [str(k) for k in ks]

    axes[0].bar(x_pos, hr_df["acc"]*100, color="#0984E3", alpha=0.85, width=0.6)
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(x_labels)
    axes[0].set_xlabel("Prediction Horizon k", fontsize=13)
    axes[0].set_ylabel("Test Accuracy (%)", fontsize=13)
    axes[0].set_title("Accuracy vs Horizon", fontsize=15, fontweight="bold")
    for i, v in enumerate(hr_df["acc"]*100):
        axes[0].text(i, v+0.5, f"{v:.1f}", ha="center", fontsize=11, fontweight="bold")

    axes[1].bar(x_pos, hr_df["f1"]*100, color="#E17055", alpha=0.85, width=0.6)
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(x_labels)
    axes[1].set_xlabel("Prediction Horizon k", fontsize=13)
    axes[1].set_ylabel("Test Macro F1 (%)", fontsize=13)
    axes[1].set_title("Macro F1 vs Horizon", fontsize=15, fontweight="bold")
    for i, v in enumerate(hr_df["f1"]*100):
        axes[1].text(i, v+0.5, f"{v:.1f}", ha="center", fontsize=11, fontweight="bold")

    fig.suptitle("DeepLOB Predictability Across Different Horizons", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "multi_horizon.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {OUT}/figures/multi_horizon.png")

    # ================================================================
    # BONUS 2: Asset-specific vs Universal
    # ================================================================
    print("\n" + "="*80)
    print("  BONUS 2: Asset-specific vs Universal")
    print("="*80)

    k_main = 10; k_idx_main = HORIZONS[k_main]

    # Universal result (already computed above)
    univ = [r for r in horizon_results if r["k"] == k_main][0]

    # Split training data into 5 stocks (equal 50950 each)
    n_per_stock_train = full_train.shape[1] // 5

    # Split test data into 5 stocks (detect boundaries from each test file)
    test_bounds_7 = detect_stock_boundaries(test1)
    test_bounds_8 = detect_stock_boundaries(test2)
    test_bounds_9 = detect_stock_boundaries(test3)

    print(f"\n  Train: {n_per_stock_train} events/stock")
    print(f"  Test CF7 stock sizes: {[test_bounds_7[i+1]-test_bounds_7[i] for i in range(5)]}")
    print(f"  Test CF8 stock sizes: {[test_bounds_8[i+1]-test_bounds_8[i] for i in range(5)]}")
    print(f"  Test CF9 stock sizes: {[test_bounds_9[i+1]-test_bounds_9[i] for i in range(5)]}")

    asset_results = []
    for sid in range(5):
        sname = STOCK_NAMES[sid]
        print(f"\n📊 Training asset-specific model for Stock {sid+1} ({sname})...")

        # Extract stock data from train
        s_train = full_train[:, sid*n_per_stock_train:(sid+1)*n_per_stock_train]
        s_split = int(math.floor(s_train.shape[1] * 0.8))
        s_tr = s_train[:, :s_split]
        s_va = s_train[:, s_split:]

        # Extract stock data from test (concatenate 3 days)
        s_te7 = test1[:, test_bounds_7[sid]:test_bounds_7[sid+1]]
        s_te8 = test2[:, test_bounds_8[sid]:test_bounds_8[sid+1]]
        s_te9 = test3[:, test_bounds_9[sid]:test_bounds_9[sid+1]]
        s_test = np.hstack((s_te7, s_te8, s_te9))

        print(f"    Train: {s_tr.shape[1]}, Val: {s_va.shape[1]}, Test: {s_test.shape[1]}")

        tm, yt, yp, bep = train_model(s_tr, s_va, s_test, k_idx_main,
                                       tag=sname, epochs=30)

        asset_results.append({
            "stock": sname, "acc": tm["acc"], "prec": tm["prec"],
            "rec": tm["rec"], "f1": tm["f1"], "best_ep": bep,
            "test_size": s_test.shape[1]
        })

    # Also evaluate universal model per-stock on test
    print("\n📊 Evaluating universal model per-stock on test set...")
    seed_all(SEED)
    # Re-train universal once for k=10 
    print("  (Re-training universal model for per-stock evaluation)")
    tm_univ, yt_all, yp_all, _ = train_model(train_u, val_u, test_all, k_idx_main, tag="universal")

    # Split universal predictions by stock boundaries in test
    test_stock_bounds = []
    offset = 0
    for t_data, t_bounds in [(test1, test_bounds_7), (test2, test_bounds_8), (test3, test_bounds_9)]:
        for sid in range(5):
            seg_len = t_bounds[sid+1] - t_bounds[sid] - WINDOW + 1
            test_stock_bounds.append((sid, offset, offset + seg_len))
            offset += seg_len

    # Group predictions by stock
    univ_per_stock = []
    for sid in range(5):
        stock_indices = [(s, e) for (stk, s, e) in test_stock_bounds if stk == sid]
        yt_s = np.concatenate([yt_all[s:e] for s, e in stock_indices])
        yp_s = np.concatenate([yp_all[s:e] for s, e in stock_indices])
        if len(yt_s) > 0:
            univ_per_stock.append({
                "stock": STOCK_NAMES[sid],
                "univ_acc": accuracy_score(yt_s, yp_s),
                "univ_f1": f1_score(yt_s, yp_s, average="macro", zero_division=0),
                "n": len(yt_s)
            })
        else:
            univ_per_stock.append({
                "stock": STOCK_NAMES[sid], "univ_acc": 0, "univ_f1": 0, "n": 0
            })

    # Combine asset-specific and universal results
    ar_df = pd.DataFrame(asset_results)
    ar_df.to_csv(OUT / "data" / "asset_specific_results.csv", index=False)

    # Comparison table
    comp_rows = []
    for sid in range(5):
        a = asset_results[sid]
        u = univ_per_stock[sid] if sid < len(univ_per_stock) else {"univ_acc": 0, "univ_f1": 0}
        comp_rows.append({
            "Stock": STOCK_NAMES[sid],
            "Specific Acc%": round(a["acc"]*100, 2),
            "Specific F1%": round(a["f1"]*100, 2),
            "Universal Acc%": round(u["univ_acc"]*100, 2),
            "Universal F1%": round(u["univ_f1"]*100, 2),
            "Test Samples": a["test_size"] - WINDOW + 1
        })
    comp_rows.append({
        "Stock": "Average",
        "Specific Acc%": round(np.mean([r["Specific Acc%"] for r in comp_rows]), 2),
        "Specific F1%": round(np.mean([r["Specific F1%"] for r in comp_rows]), 2),
        "Universal Acc%": round(univ["acc"]*100, 2),
        "Universal F1%": round(univ["f1"]*100, 2),
        "Test Samples": sum(r["Test Samples"] for r in comp_rows if r["Stock"] != "Average")
    })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "data" / "asset_vs_universal.csv", index=False)
    print(f"\n📋 Asset-specific vs Universal:")
    print(comp_df.to_string(index=False))

    # ── Plot: Asset-specific vs Universal ───────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(5)
    w = 0.35

    spec_acc = [r["Specific Acc%"] for r in comp_rows[:5]]
    univ_acc = [r["Universal Acc%"] for r in comp_rows[:5]]
    spec_f1 = [r["Specific F1%"] for r in comp_rows[:5]]
    univ_f1 = [r["Universal F1%"] for r in comp_rows[:5]]

    axes[0].bar(x-w/2, spec_acc, w, label="Asset-specific", color="#E17055", alpha=0.85)
    axes[0].bar(x+w/2, univ_acc, w, label="Universal", color="#0984E3", alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(STOCK_NAMES, rotation=20, ha="right")
    axes[0].set_ylabel("Accuracy (%)", fontsize=13)
    axes[0].set_title("Accuracy: Specific vs Universal", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=11)

    axes[1].bar(x-w/2, spec_f1, w, label="Asset-specific", color="#E17055", alpha=0.85)
    axes[1].bar(x+w/2, univ_f1, w, label="Universal", color="#0984E3", alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(STOCK_NAMES, rotation=20, ha="right")
    axes[1].set_ylabel("Macro F1 (%)", fontsize=13)
    axes[1].set_title("F1: Specific vs Universal", fontsize=14, fontweight="bold")
    axes[1].legend(fontsize=11)

    fig.suptitle("Asset-specific vs Universal Model (k=10)", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "asset_vs_universal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {OUT}/figures/asset_vs_universal.png")

    # ── Save LaTeX tables ───────────────────────────────────
    # Horizon table
    with open(OUT / "tables" / "multi_horizon.tex", "w") as f:
        f.write("\\begin{tabular}{ccccc}\n\\toprule\n")
        f.write("Horizon $k$ & Accuracy (\\%) & Precision (\\%) & Recall (\\%) & Macro F1 (\\%) \\\\\n")
        f.write("\\midrule\n")
        for _, r in hr_df.iterrows():
            f.write(f"{int(r['k'])} & {r['acc']*100:.2f} & {r['prec']*100:.2f} & "
                    f"{r['rec']*100:.2f} & {r['f1']*100:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # Asset table
    with open(OUT / "tables" / "asset_vs_universal.tex", "w") as f:
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Stock & \\multicolumn{2}{c}{Asset-specific} & \\multicolumn{2}{c}{Universal} \\\\\n")
        f.write("\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n")
        f.write(" & Acc (\\%) & F1 (\\%) & Acc (\\%) & F1 (\\%) \\\\\n")
        f.write("\\midrule\n")
        for r in comp_rows:
            f.write(f"{r['Stock']} & {r['Specific Acc%']:.2f} & {r['Specific F1%']:.2f} & "
                    f"{r['Universal Acc%']:.2f} & {r['Universal F1%']:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print(f"\n✅ All bonus results saved to: {OUT}")


if __name__ == "__main__":
    main()

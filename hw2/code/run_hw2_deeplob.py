from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


WINDOW_SIZE = 100
NUM_FEATURES = 40
NUM_LABELS = 5
HORIZON_TO_INDEX = {1: 0, 2: 1, 3: 2, 5: 3, 10: 4}
CLASS_NAMES = ["Down", "Stationary", "Up"]


@dataclass
class SplitSummary:
    split: str
    raw_events: int
    windows: int
    class_0: int
    class_1: int
    class_2: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DeepLOB on FI-2010 Setup 2.")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="HW2 base directory.",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[10],
        help="Prediction horizons in event counts. Supported: 1 2 3 5 10.",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split inside the first 7-day file.")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience on validation loss.")
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader workers.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device. Defaults to cpu.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-train-events",
        type=int,
        default=None,
        help="Optional cap on training raw events for smoke tests.",
    )
    parser.add_argument(
        "--max-test-events",
        type=int,
        default=None,
        help="Optional cap on concatenated test raw events for smoke tests.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dirs(base_dir: Path) -> dict[str, Path]:
    output_dir = base_dir / "output"
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    data_dir = output_dir / "data"
    checkpoints_dir = output_dir / "checkpoints"
    for directory in (output_dir, figures_dir, tables_dir, data_dir, checkpoints_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return {
        "output": output_dir,
        "figures": figures_dir,
        "tables": tables_dir,
        "data": data_dir,
        "checkpoints": checkpoints_dir,
    }


def dataset_paths(base_dir: Path) -> tuple[Path, list[Path]]:
    root = (
        base_dir
        / "data"
        / "fi2010"
        / "BenchmarkDatasets"
        / "NoAuction"
        / "1.NoAuction_Zscore"
    )
    train_path = root / "NoAuction_Zscore_Training" / "Train_Dst_NoAuction_ZScore_CF_7.txt"
    test_paths = [
        root / "NoAuction_Zscore_Testing" / "Test_Dst_NoAuction_ZScore_CF_7.txt",
        root / "NoAuction_Zscore_Testing" / "Test_Dst_NoAuction_ZScore_CF_8.txt",
        root / "NoAuction_Zscore_Testing" / "Test_Dst_NoAuction_ZScore_CF_9.txt",
    ]
    return train_path, test_paths


def load_raw_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float32)


def split_train_val(raw_train: np.ndarray, train_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    split_idx = int(math.floor(raw_train.shape[1] * train_ratio))
    train = raw_train[:, :split_idx].copy()
    val = raw_train[:, split_idx:].copy()
    return train, val


def concatenate_tests(test_paths: list[Path]) -> np.ndarray:
    return np.hstack([load_raw_matrix(path) for path in test_paths]).astype(np.float32, copy=False)


class LOBWindowDataset(Dataset):
    def __init__(self, raw_matrix: np.ndarray, horizon: int, window_size: int = WINDOW_SIZE):
        if horizon not in HORIZON_TO_INDEX:
            raise ValueError(f"Unsupported horizon: {horizon}")
        self.window_size = window_size
        self.horizon = horizon
        features = raw_matrix[:NUM_FEATURES, :].T.astype(np.float32, copy=False)
        labels = raw_matrix[-NUM_LABELS:, :].T[:, HORIZON_TO_INDEX[horizon]].astype(np.int64, copy=False) - 1
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)
        self.length = max(0, self.features.shape[0] - self.window_size + 1)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index : index + self.window_size]
        y = self.labels[index + self.window_size - 1]
        return x.unsqueeze(0), y

    @property
    def raw_events(self) -> int:
        return int(self.features.shape[0])

    def class_counts(self) -> np.ndarray:
        aligned_labels = self.labels[self.window_size - 1 :].numpy()
        return np.bincount(aligned_labels, minlength=3)


class DeepLOB(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 10)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        self.inp1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.cat((self.inp1(x), self.inp2(x), self.inp3(x)), dim=1)
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], x.shape[1])
        x, _ = self.lstm(x)
        return self.fc(x[:, -1, :])


def build_loader(dataset: LOBWindowDataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )


def summarize_dataset(dataset: LOBWindowDataset, split: str) -> SplitSummary:
    counts = dataset.class_counts()
    return SplitSummary(
        split=split,
        raw_events=dataset.raw_events,
        windows=len(dataset),
        class_0=int(counts[0]),
        class_1=int(counts[1]),
        class_2=int(counts[2]),
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    losses: list[float] = []
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for features, targets in loader:
            features = features.to(device=device, dtype=torch.float32)
            targets = targets.to(device=device, dtype=torch.long)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(features)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            losses.append(float(loss.item()))
            preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            trues.append(targets.detach().cpu().numpy())

    y_true = np.concatenate(trues)
    y_pred = np.concatenate(preds)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = float(np.mean(losses))
    return float(np.mean(losses)), metrics


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device=device, dtype=torch.float32)
            logits = model(features)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            trues.append(targets.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def plot_training_history(history: list[dict[str, float]], output_path: Path) -> None:
    history_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_f1_macro"], label="Train")
    axes[1].plot(history_df["epoch"], history_df["val_f1_macro"], label="Validation")
    axes[1].set_title("Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_class_balance(summary_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = summary_df.melt(
        id_vars=["split", "raw_events", "windows"],
        value_vars=["class_0", "class_1", "class_2"],
        var_name="class_id",
        value_name="count",
    )
    label_map = {"class_0": "Down", "class_1": "Stationary", "class_2": "Up"}
    plot_df["class_name"] = plot_df["class_id"].map(label_map)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=plot_df, x="split", y="count", hue="class_name", ax=ax)
    ax.set_title("Class Balance by Split")
    ax.set_xlabel("")
    ax.set_ylabel("Window count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_tex_table(df: pd.DataFrame, output_path: Path, float_format: str = "%.4f") -> None:
    tex = df.to_latex(index=False, escape=False, float_format=float_format.__mod__)
    output_path.write_text(tex, encoding="utf-8")


def train_single_horizon(
    horizon: int,
    train_dataset: LOBWindowDataset,
    val_dataset: LOBWindowDataset,
    test_dataset: LOBWindowDataset,
    args: argparse.Namespace,
    dirs: dict[str, Path],
    device: torch.device,
) -> dict[str, object]:
    model = DeepLOB().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    train_loader = build_loader(train_dataset, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = build_loader(val_dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = build_loader(test_dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_metrics = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, None, device)
        elapsed = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_precision_macro": train_metrics["precision_macro"],
            "train_recall_macro": train_metrics["recall_macro"],
            "train_f1_macro": train_metrics["f1_macro"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "seconds": elapsed,
        }
        history.append(row)
        print(
            f"[k={horizon}] epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_f1={val_metrics['f1_macro']:.4f} time={elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[k={horizon}] early stopping triggered at epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Model never improved on the validation set.")

    checkpoint_path = dirs["checkpoints"] / f"deeplob_k{horizon}.pt"
    torch.save(best_state, checkpoint_path)
    model.load_state_dict(best_state)

    y_true, y_pred = predict(model, test_loader, device)
    test_metrics = compute_metrics(y_true, y_pred)
    conf_mat = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    history_df = pd.DataFrame(history)
    history_path = dirs["data"] / f"history_k{horizon}.csv"
    history_df.to_csv(history_path, index=False)

    plot_training_history(history, dirs["figures"] / f"training_history_k{horizon}.png")
    plot_confusion(y_true, y_pred, dirs["figures"] / f"confusion_matrix_k{horizon}.png")

    result = {
        "horizon": horizon,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_metrics": test_metrics,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "confusion_matrix": conf_mat.tolist(),
    }
    (dirs["data"] / f"result_k{horizon}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    sns.set_theme(style="whitegrid")

    for horizon in args.horizons:
        if horizon not in HORIZON_TO_INDEX:
            raise ValueError(f"Unsupported horizon: {horizon}")

    device = torch.device(args.device)
    dirs = ensure_dirs(args.base_dir)

    train_path, test_paths = dataset_paths(args.base_dir)
    raw_train = load_raw_matrix(train_path)
    raw_test = concatenate_tests(test_paths)

    if args.max_train_events is not None:
        raw_train = raw_train[:, : args.max_train_events].copy()
    if args.max_test_events is not None:
        raw_test = raw_test[:, : args.max_test_events].copy()

    raw_train_split, raw_val_split = split_train_val(raw_train, args.train_ratio)

    all_results: list[dict[str, object]] = []
    split_summaries: list[SplitSummary] = []

    for horizon in args.horizons:
        train_dataset = LOBWindowDataset(raw_train_split, horizon=horizon)
        val_dataset = LOBWindowDataset(raw_val_split, horizon=horizon)
        test_dataset = LOBWindowDataset(raw_test, horizon=horizon)

        if not split_summaries:
            split_summaries = [
                summarize_dataset(train_dataset, "Train"),
                summarize_dataset(val_dataset, "Validation"),
                summarize_dataset(test_dataset, "Test"),
            ]

        result = train_single_horizon(
            horizon=horizon,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            args=args,
            dirs=dirs,
            device=device,
        )
        all_results.append(result)

    summary_df = pd.DataFrame([asdict(item) for item in split_summaries])
    summary_df.to_csv(dirs["data"] / "split_summary.csv", index=False)
    save_tex_table(summary_df, dirs["tables"] / "split_summary.tex", float_format="%.0f")
    plot_class_balance(summary_df, dirs["figures"] / "class_balance.png")

    results_table = pd.DataFrame(
        [
            {
                "Horizon $k$": item["horizon"],
                "Best Epoch": item["best_epoch"],
                "Validation Loss": item["best_val_loss"],
                "Accuracy": item["test_metrics"]["accuracy"],
                "Precision (macro)": item["test_metrics"]["precision_macro"],
                "Recall (macro)": item["test_metrics"]["recall_macro"],
                "F1 (macro)": item["test_metrics"]["f1_macro"],
            }
            for item in all_results
        ]
    ).sort_values("Horizon $k$")
    results_table.to_csv(dirs["data"] / "test_results.csv", index=False)
    save_tex_table(results_table, dirs["tables"] / "test_results.tex")

    paper_compare_rows = []
    for item in all_results:
        paper_f1 = 0.7770 if item["horizon"] == 10 else np.nan
        paper_acc = 0.8180 if item["horizon"] == 10 else np.nan
        paper_compare_rows.append(
            {
                "Horizon $k$": item["horizon"],
                "Our Accuracy": item["test_metrics"]["accuracy"],
                "Paper Accuracy": paper_acc,
                "Our Macro F1": item["test_metrics"]["f1_macro"],
                "Paper Macro F1": paper_f1,
                "F1 Gap": item["test_metrics"]["f1_macro"] - paper_f1 if not np.isnan(paper_f1) else np.nan,
            }
        )
    compare_df = pd.DataFrame(paper_compare_rows).sort_values("Horizon $k$")
    compare_df.to_csv(dirs["data"] / "paper_comparison.csv", index=False)
    save_tex_table(compare_df, dirs["tables"] / "paper_comparison.tex")

    metadata = {
        "train_file": str(train_path),
        "test_files": [str(path) for path in test_paths],
        "window_size": WINDOW_SIZE,
        "num_features": NUM_FEATURES,
        "train_ratio_inside_day7_file": args.train_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "device": str(device),
        "horizons": args.horizons,
    }
    (dirs["data"] / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved outputs to", dirs["output"])


if __name__ == "__main__":
    main()

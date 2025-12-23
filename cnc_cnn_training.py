"""Train a 1D CNN to predict CNC maintenance needs on the Peng dataset.

The script downloads (or reads) ``data.csv`` from
https://github.com/Shengwei-Peng/CNC-Predictive-Maintenance by default,
creates sliding time windows, and trains a binary classifier that
outputs the probability of the machine requiring maintenance.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

DATA_URL = (
    "https://raw.githubusercontent.com/Shengwei-Peng/"
    "CNC-Predictive-Maintenance/main/data/data.csv"
)


def set_seed(seed: int = 42) -> None:
    """Ensure deterministic-ish behavior for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class ColumnSelection:
    feature_columns: List[str]
    target_column: str
    time_column: str | None


def load_dataset(path: Path | None, download: bool = True) -> pd.DataFrame:
    """Load the CNC dataset from a local file or the canonical GitHub URL."""
    if path and path.exists():
        return pd.read_csv(path)

    if not download:
        raise FileNotFoundError("Dataset not found locally and download disabled.")

    return pd.read_csv(DATA_URL)


def infer_columns(df: pd.DataFrame) -> ColumnSelection:
    """Infer sensor features, target label, and time column."""
    lower_map = {c: str(c).lower() for c in df.columns}

    potential_time = [
        c for c, low in lower_map.items() if any(k in low for k in ("time", "ts", "date"))
    ]

    target_candidates = [
        c
        for c, low in lower_map.items()
        if any(k in low for k in ("maintenance", "need", "label", "target", "failure"))
    ]

    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()
    ]

    target_column = None
    for candidate in target_candidates:
        unique_vals = df[candidate].dropna().unique()
        if len(unique_vals) <= 10:
            target_column = candidate
            break

    if target_column is None:
        target_column = numeric_cols[-1]

    feature_columns = [c for c in numeric_cols if c != target_column]

    if not feature_columns:
        raise ValueError("No numeric feature columns found for training.")

    time_column = potential_time[0] if potential_time else None

    return ColumnSelection(feature_columns=feature_columns, target_column=target_column, time_column=time_column)


class CNCMaintenanceDataset(Dataset):
    """Create sliding windows from the CNC dataset for 1D CNN training."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        window_size: int = 64,
        forecast_horizon: int = 1,
    ) -> None:
        self.features = features
        self.labels = labels
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon

    def __len__(self) -> int:
        return len(self.features) - self.window_size - self.forecast_horizon + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx : idx + self.window_size]
        label_idx = idx + self.window_size + self.forecast_horizon - 1
        y = self.labels[label_idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor([y], dtype=torch.float32)


class CNCMaintenanceCNN(nn.Module):
    """A compact 1D CNN for binary maintenance classification."""

    def __init__(self, num_features: int, window_size: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

        conv_out = window_size // 2 // 2 // 2
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out * 256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (batch, window, features)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = x.permute(0, 2, 1)  # (batch, channels, seq_len)
        x = self.conv(x)
        return self.fc(x)


def build_datasets(
    df: pd.DataFrame, selection: ColumnSelection, window_size: int, horizon: int
) -> Tuple[CNCMaintenanceDataset, CNCMaintenanceDataset, MinMaxScaler]:
    """Split the dataframe and build PyTorch datasets."""
    if selection.time_column:
        df = df.sort_values(selection.time_column)

    df = df.dropna(subset=selection.feature_columns + [selection.target_column])
    features = df[selection.feature_columns].to_numpy(dtype=np.float32)
    labels = df[selection.target_column].to_numpy(dtype=np.float32)

    if len(features) < window_size + horizon:
        raise ValueError(
            "Недостаточно точек для формирования обучающих окон. "
            "Уменьшите window_size/forecast_horizon или добавьте данные."
        )

    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    train_features, test_features, train_labels, test_labels = train_test_split(
        features_scaled, labels, test_size=0.25, shuffle=selection.time_column is None, random_state=42
    )

    train_dataset = CNCMaintenanceDataset(train_features, train_labels, window_size, horizon)
    test_dataset = CNCMaintenanceDataset(test_features, test_labels, window_size, horizon)

    return train_dataset, test_dataset, scaler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / max(len(loader), 1)


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    logits: List[float] = []
    labels: List[float] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            output = model(batch_x)
            logits.extend(output.squeeze(1).cpu().numpy().tolist())
            labels.extend(batch_y.squeeze(1).cpu().numpy().tolist())

    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    labels_arr = np.array(labels)
    return float(nn.BCEWithLogitsLoss()(torch.tensor(logits), torch.tensor(labels)).item()), probs, labels_arr


def plot_training_curves(
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    output_dir: Path,
) -> None:
    sns.set_style("darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(train_losses, label="Train Loss")
    axes[0].plot(val_losses, label="Validation Loss")
    axes[0].set_title("BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    precision, recall, thresholds = precision_recall_curve(val_labels, val_probs)
    axes[1].plot(recall, precision, label="PR Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall")

    fig.tight_layout()
    fig_path = output_dir / "training_curves.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def save_artifacts(
    model: nn.Module,
    scaler: MinMaxScaler,
    selection: ColumnSelection,
    metrics: dict,
    output_dir: Path,
) -> None:
    torch.save(model.state_dict(), output_dir / "cnc_maintenance_cnn.pth")
    with open(output_dir / "feature_scaler.pkl", "wb") as f:
        torch.save(scaler, f)
    with open(output_dir / "column_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection.__dict__, f, indent=2, ensure_ascii=False)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN model for CNC maintenance prediction."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Local path to data.csv (defaults to downloading from GitHub).",
    )
    parser.add_argument("--window-size", type=int, default=64, help="Sliding window length.")
    parser.add_argument(
        "--forecast-horizon",
        type=int,
        default=1,
        help="How far ahead to use the maintenance label for supervision.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory where models and plots will be saved.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic download if the dataset is missing locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Загрузка датасета станка с ЧПУ...")
    df = load_dataset(args.data_path, download=not args.no_download)
    print(f"Размер данных: {df.shape[0]:,} строк × {df.shape[1]} столбцов")

    selection = infer_columns(df)
    print("Выбранные столбцы:")
    print(f"  Признаки: {selection.feature_columns}")
    print(f"  Целевая метка (maintenance): {selection.target_column}")
    if selection.time_column:
        print(f"  Временная ось: {selection.time_column}")

    train_dataset, test_dataset, scaler = build_datasets(
        df, selection, args.window_size, args.forecast_horizon
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используемое устройство: {device}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = CNCMaintenanceCNN(
        num_features=len(selection.feature_columns), window_size=args.window_size
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    train_losses: List[float] = []
    val_losses: List[float] = []

    print("Начинаем обучение модели CNN для техобслуживания...")
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_probs, val_labels = evaluate(model, test_loader, device)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            metrics = compute_metrics(val_probs, val_labels)
            print(
                f"[{epoch+1:03d}/{args.epochs}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val F1: {metrics['f1']:.3f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.5f}"
            )

    print("Обучение завершено. Оцениваем модель...")
    final_loss, test_probs, test_labels = evaluate(model, test_loader, device)
    test_metrics = compute_metrics(test_probs, test_labels)

    print(
        "Метрики на тестовой выборке: "
        f"Accuracy={test_metrics['accuracy']:.3f}, "
        f"Precision={test_metrics['precision']:.3f}, "
        f"Recall={test_metrics['recall']:.3f}, "
        f"F1={test_metrics['f1']:.3f}"
    )

    plot_training_curves(train_losses, val_losses, test_probs, test_labels, output_dir)
    save_artifacts(model, scaler, selection, test_metrics, output_dir)

    print(f"Артефакты сохранены в {output_dir.resolve()}")
    print("Для инференса: используйте сохранённые scaler и веса модели.")


if __name__ == "__main__":
    main()

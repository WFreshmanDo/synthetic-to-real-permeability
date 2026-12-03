"""Train the Image-only CNN or the Structure-informed CNN."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.cnn_predict_model import (
    ImageOnlyResidualPermeabilityCNN,
    ResidualPermeabilityCNN,
)
from modules.dataset_loader import (
    CORRELATION_SELECTED_FEATURE_COLUMNS,
    get_correlation_feature_train_val_test_data_loaders,
    get_train_val_test_data_loaders,
)


# Training configuration
CSV_PATH = ROOT_DIR / "data" / "synthetic" / "labels.csv"
NPY_DIR = ROOT_DIR / "data" / "synthetic" / "images"
METRICS_CSV = ROOT_DIR / "data" / "synthetic" / "model_features.csv"
MODEL_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "models" / "physics_features_residual_permeability_cnn.pth",
    "image-only": ROOT_DIR / "outputs" / "models" / "image_only_residual_permeability_cnn.pth",
}
PLOT_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "figures" / "validation" / "permeability_cnn_validation.png",
    "image-only": ROOT_DIR / "outputs" / "figures" / "validation" / "permeability_cnn_image_only_validation.png",
}
TEST_PLOT_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "figures" / "test" / "permeability_cnn_test.png",
    "image-only": ROOT_DIR / "outputs" / "figures" / "test" / "permeability_cnn_image_only_test.png",
}
HISTORY_CSV_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "tables" / "training" / "permeability_cnn_physics_features_history.csv",
    "image-only": ROOT_DIR / "outputs" / "tables" / "training" / "permeability_cnn_image_only_history.csv",
}
TEST_PREDICTION_CSV_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "tables" / "test" / "permeability_cnn_test_predictions.csv",
    "image-only": ROOT_DIR / "outputs" / "tables" / "test" / "permeability_cnn_image_only_test_predictions.csv",
}
TEST_METRICS_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "tables" / "test" / "permeability_cnn_test_metrics.json",
    "image-only": ROOT_DIR / "outputs" / "tables" / "test" / "permeability_cnn_image_only_test_metrics.json",
}
CURVE_PATHS = {
    "physics-features": ROOT_DIR / "outputs" / "figures" / "training" / "permeability_cnn_physics_features_learning_curves.png",
    "image-only": ROOT_DIR / "outputs" / "figures" / "training" / "permeability_cnn_image_only_learning_curves.png",
}
MODEL_CLASSES = {
    "physics-features": ResidualPermeabilityCNN,
    "image-only": ImageOnlyResidualPermeabilityCNN,
}
MODEL_LABELS = {
    "physics-features": "CNN + selected physics descriptors",
    "image-only": "Image-only CNN baseline",
}

EPOCHS = 400
BATCH_SIZE = 32
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
SPLIT_STRATEGY = "stratified"
STRATIFY_BINS = 4
LR = 1e-3
WEIGHT_DECAY = 1e-4
HUBER_BETA = 0.2
PATIENCE = 25
MIN_DELTA = 1e-4
SEED = 2026
MAX_GRAD_NORM = 5.0
PUBLICATION_FORMATS = ("pdf", "svg", "tiff")


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def save_publication_figure(
    fig: plt.Figure,
    path: Path,
    *,
    extra_formats: tuple[str, ...] = PUBLICATION_FORMATS,
    dpi: int = 600,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower().lstrip(".") or "png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    for file_format in extra_formats:
        if file_format == suffix:
            continue
        export_path = path.with_suffix(f".{file_format}")
        save_kwargs = {"bbox_inches": "tight"}
        if file_format in {"png", "tif", "tiff"}:
            save_kwargs["dpi"] = dpi
        fig.savefig(export_path, **save_kwargs)
    plt.close(fig)


def padded_equal_limits(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> tuple[float, float]:
    values = np.concatenate([true_values, predicted_values]).astype(float)
    low = float(values.min())
    high = float(values.max())
    padding = 0.06 * (high - low)
    if padding <= 0.0:
        padding = 0.05 * max(abs(high), 1.0)
    return low - padding, high + padding


def parse_args(
    default_model_type: str = "physics-features",
    expose_model_type: bool = True,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    if expose_model_type:
        parser.add_argument(
            "--model-type",
            choices=sorted(MODEL_CLASSES),
            default=default_model_type,
            help=(
                "'image-only' trains from pore masks. "
                "'physics-features' also uses four corrected structure descriptors."
            ),
        )
    else:
        parser.set_defaults(model_type=default_model_type)
    parser.add_argument("--csv-path", type=Path, default=CSV_PATH)
    parser.add_argument("--npy-dir", type=Path, default=NPY_DIR)
    parser.add_argument("--metrics-csv", type=Path, default=METRICS_CSV)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--plot-path", type=Path, default=None)
    parser.add_argument("--test-plot-path", type=Path, default=None)
    parser.add_argument("--history-csv-path", type=Path, default=None)
    parser.add_argument("--test-prediction-csv-path", type=Path, default=None)
    parser.add_argument("--test-metrics-path", type=Path, default=None)
    parser.add_argument("--curve-path", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    parser.add_argument(
        "--split-strategy",
        choices=("stratified", "random"),
        default=SPLIT_STRATEGY,
        help="How to choose train/validation/test samples.",
    )
    parser.add_argument(
        "--stratify-bins",
        type=int,
        default=STRATIFY_BINS,
        help="Number of log10(k) and porosity quantile bins used by stratified splitting.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=ROOT_DIR / "data" / "synthetic" / "split_manifest.csv",
        help=(
            "Optional CSV with sample_id, split, and split_position. "
            "When provided, it overrides generated random/stratified membership."
        ),
    )
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--huber-beta", type=float, default=HUBER_BETA)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def correlation_feature_startup_report(model: nn.Module) -> str:
    feature_columns = tuple(CORRELATION_SELECTED_FEATURE_COLUMNS)
    model_feature_count = int(getattr(model, "selected_feature_count", -1))
    if len(feature_columns) != model_feature_count:
        raise RuntimeError(
            "Correlation feature column count does not match model expectation: "
            f"data={len(feature_columns)}, model={model_feature_count}."
        )

    layer_norm = model.regressor[0]
    layer_norm_shape = tuple(int(value) for value in layer_norm.normalized_shape)
    if len(layer_norm_shape) != 1:
        raise RuntimeError(f"Unexpected LayerNorm shape: {layer_norm_shape}.")

    expected_input_dim = 192 * 2 + model_feature_count
    layer_norm_input_dim = layer_norm_shape[0]
    if layer_norm_input_dim != expected_input_dim:
        raise RuntimeError(
            "Correlation feature regressor input dimension is inconsistent: "
            f"LayerNorm={layer_norm_input_dim}, expected={expected_input_dim}."
        )

    lines = [
        "Correlation-selected feature diagnostics:",
        f"  feature_count: {len(feature_columns)}",
        f"  model_selected_feature_count: {model_feature_count}",
        f"  layer_norm_input_dim: {layer_norm_input_dim}",
        f"  trainable_parameters: {count_trainable_parameters(model):,}",
        "  selected_features:",
    ]
    lines.extend(
        f"    {index}. {column}"
        for index, column in enumerate(feature_columns, start=1)
    )
    return "\n".join(lines)


def copy_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def synchronized_timestamp(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(seconds, 3600.0)
    minutes, seconds = divmod(remainder, 60.0)
    if hours >= 1:
        return f"{int(hours)}h {int(minutes):02d}m {seconds:05.2f}s"
    if minutes >= 1:
        return f"{int(minutes)}m {seconds:05.2f}s"
    return f"{seconds:.2f}s"


def estimate_remaining_time_seconds(
    current_epoch: int,
    total_epochs: int,
    elapsed_time_seconds: float,
) -> float:
    if current_epoch <= 0:
        return 0.0
    average_epoch_time = max(0.0, float(elapsed_time_seconds)) / current_epoch
    remaining_epochs = max(0, int(total_epochs) - int(current_epoch))
    return average_epoch_time * remaining_epochs


def format_epoch_progress(
    current_epoch: int,
    total_epochs: int,
    epoch_time_seconds: float,
    elapsed_time_seconds: float,
) -> str:
    eta_seconds = estimate_remaining_time_seconds(
        current_epoch=current_epoch,
        total_epochs=total_epochs,
        elapsed_time_seconds=elapsed_time_seconds,
    )
    return (
        f"epoch_time={format_duration(epoch_time_seconds)} | "
        f"elapsed={format_duration(elapsed_time_seconds)} | "
        f"eta={format_duration(eta_seconds)}"
    )


def scalar_model_predictions(
    model: nn.Module,
    batch,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move a CNN scalar-regression batch to device and run the model."""
    if len(batch) == 2:
        images, labels = batch
        images = images.to(device)
        labels = labels.to(device).view(-1, 1)
        predictions = model(images)
        return images, labels, predictions
    if len(batch) == 3:
        images, features, labels = batch
        if not torch.is_tensor(features):
            raise TypeError("selected feature batches must contain a feature tensor.")
        images = images.to(device)
        features = features.to(device)
        labels = labels.to(device).view(-1, 1)
        predictions = model(images, features)
        return images, labels, predictions
    raise ValueError("CNN scalar-regression batches must contain 2 or 3 tensors.")


def run_epoch(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)

    running_loss = 0.0
    sample_count = 0

    for batch in data_loader:
        with torch.set_grad_enabled(is_training):
            images, labels, predictions = scalar_model_predictions(model, batch, device)
            loss = criterion(predictions, labels)

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        sample_count += batch_size

    return running_loss / sample_count


def collect_predictions(
    model: nn.Module,
    data_loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    true_values: list[float] = []
    predicted_values: list[float] = []

    with torch.no_grad():
        for batch in data_loader:
            _images, labels, predictions = scalar_model_predictions(model, batch, device)

            true_values.extend(labels.cpu().numpy().ravel())
            predicted_values.extend(predictions.cpu().numpy().ravel())

    return np.asarray(true_values), np.asarray(predicted_values)


def regression_metrics(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> dict[str, float]:
    errors = predicted_values - true_values
    mse = float(np.mean(errors**2))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(mse))

    total_variance = float(np.sum((true_values - true_values.mean()) ** 2))
    if total_variance <= 1e-12:
        r2 = float("nan")
    else:
        r2 = float(1.0 - np.sum(errors**2) / total_variance)

    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}


def tolerance_metrics(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> dict[str, float]:
    """Compute the fraction of errors within each log10(k) tolerance."""
    abs_error = np.abs(predicted_values - true_values)
    return {
        "within_0_10dex": float(np.mean(abs_error <= 0.10)),
        "within_0_20dex": float(np.mean(abs_error <= 0.20)),
    }


def save_validation_plot(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
    metrics: dict[str, float],
    path: Path,
    model_label: str,
    split_label: str = "Validation",
) -> None:
    set_publication_style()
    true_values = np.asarray(true_values, dtype=float)
    predicted_values = np.asarray(predicted_values, dtype=float)
    errors = predicted_values - true_values
    abs_errors = np.abs(errors)
    low, high = padded_equal_limits(true_values, predicted_values)

    fig, ax = plt.subplots(figsize=(3.35, 3.15))
    x_band = np.linspace(low, high, 200)
    ax.fill_between(
        x_band,
        x_band - 0.10,
        x_band + 0.10,
        color="#D9ECF7",
        alpha=0.9,
        linewidth=0.0,
        label=r"$\pm$0.10 dex",
        zorder=0,
    )
    ax.plot(
        [low, high],
        [low, high],
        color="#8C1D18",
        linewidth=1.1,
        label="1:1",
        zorder=1,
    )
    scatter = ax.scatter(
        true_values,
        predicted_values,
        c=abs_errors,
        cmap="viridis",
        s=18,
        alpha=0.88,
        linewidths=0.25,
        edgecolors="white",
        zorder=2,
    )

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"True $\log_{10}(k)$")
    ax.set_ylabel(r"Predicted $\log_{10}(k)$")
    ax.set_title(f"{model_label} | {split_label}", fontsize=8, pad=6)
    ax.legend(loc="lower right", handlelength=1.6, borderpad=0.2)
    ax.grid(True, color="#D0D0D0", linestyle=":", linewidth=0.55, alpha=0.8)
    ax.text(
        0.04,
        0.96,
        (
            f"n={len(true_values)}\n"
            f"RMSE={metrics['rmse']:.3f} dex\n"
            f"MAE={metrics['mae']:.3f} dex\n"
            f"$R^2$={metrics['r2']:.3f}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "#BBBBBB",
            "linewidth": 0.5,
            "alpha": 0.92,
        },
    )
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label(r"$|\Delta \log_{10}(k)|$")
    fig.tight_layout()
    save_publication_figure(fig, path)


def save_prediction_table(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
    path: Path,
    sample_ids: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = predicted_values - true_values
    if sample_ids is not None and len(sample_ids) != len(true_values):
        raise ValueError("sample_ids length must match prediction length.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "sample_id",
                "true_log10_k",
                "predicted_log10_k",
                "error_log10_k",
                "abs_error_log10_k",
                "true_k",
                "predicted_k",
                "fold_error_pred_over_true",
            ],
        )
        writer.writeheader()
        for offset, (true_value, predicted_value, error) in enumerate(
            zip(true_values, predicted_values, errors, strict=True),
        ):
            index = offset + 1
            writer.writerow(
                {
                    "index": index,
                    "sample_id": sample_ids[offset] if sample_ids is not None else "",
                    "true_log10_k": float(true_value),
                    "predicted_log10_k": float(predicted_value),
                    "error_log10_k": float(error),
                    "abs_error_log10_k": float(abs(error)),
                    "true_k": float(10.0**true_value),
                    "predicted_k": float(10.0**predicted_value),
                    "fold_error_pred_over_true": float(10.0**error),
                }
            )


def loader_sample_ids(data_loader) -> list[str] | None:
    dataset = getattr(data_loader, "dataset", None)
    indices = getattr(dataset, "indices", None)
    full_dataset = getattr(dataset, "dataset", None)
    labels_frame = getattr(full_dataset, "labels_frame", None)
    if indices is None or labels_frame is None or "sample_id" not in labels_frame:
        return None
    return [
        str(labels_frame.iloc[int(index)]["sample_id"])
        for index in indices
    ]


def save_metrics_json(
    metrics: dict[str, float],
    tolerance: dict[str, float],
    path: Path,
    *,
    split: str,
    sample_count: int,
    best_epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": split,
        "sample_count": sample_count,
        "best_epoch": best_epoch,
        "metrics": metrics,
        "tolerance": tolerance,
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def save_training_history(history: list[dict[str, float | int]], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_training_curves(
    history: list[dict[str, float | int]],
    path: Path,
    model_label: str,
) -> None:
    if not history:
        return
    set_publication_style()
    epochs = np.asarray([row["epoch"] for row in history], dtype=float)

    def series(column: str) -> np.ndarray:
        return np.asarray([row[column] for row in history], dtype=float)

    best_rows = [row for row in history if int(row.get("is_best", 0)) == 1]
    best_epoch = float(best_rows[-1]["epoch"]) if best_rows else float(epochs[-1])

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.9), constrained_layout=True)
    fig.suptitle(f"{model_label} training diagnostics", fontsize=8.5)

    axes[0, 0].plot(epochs, series("train_loss"), label="Train", color="#4D4D4D", linewidth=1.2)
    axes[0, 0].plot(epochs, series("val_loss"), label="Validation", color="#0072B2", linewidth=1.2)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Smooth L1 loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, series("lr"), color="#7B3294", linewidth=1.2)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Learning rate")
    axes[0, 1].set_yscale("log")

    axes[1, 0].plot(epochs, series("val_rmse"), label="RMSE", color="#0072B2", linewidth=1.2)
    axes[1, 0].plot(epochs, series("val_mae"), label="MAE", color="#009E73", linewidth=1.2)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel(r"Error in $\log_{10}(k)$")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, series("val_r2"), label=r"$R^2$", color="#0072B2", linewidth=1.2)
    axes[1, 1].plot(
        epochs,
        series("val_within_0_10dex"),
        label=r"Within $\pm$0.10 dex",
        color="#E69F00",
        linewidth=1.2,
    )
    axes[1, 1].plot(
        epochs,
        series("val_within_0_20dex"),
        label=r"Within $\pm$0.20 dex",
        color="#009E73",
        linewidth=1.2,
    )
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Score / fraction")
    axes[1, 1].set_ylim(0.0, 1.05)
    axes[1, 1].legend()

    panel_labels = ("a", "b", "c", "d")
    for panel_label, axis in zip(panel_labels, axes.ravel(), strict=True):
        axis.axvline(best_epoch, color="#8C1D18", linewidth=0.75, linestyle="--", alpha=0.85)
        axis.grid(True, color="#D0D0D0", linestyle=":", linewidth=0.5, alpha=0.75)
        axis.text(
            -0.16,
            1.08,
            panel_label,
            transform=axis.transAxes,
            fontweight="bold",
            fontsize=8,
            va="top",
        )

    axes[0, 0].text(
        0.98,
        0.95,
        f"best epoch {int(best_epoch)}",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="top",
        fontsize=7,
    )

    save_publication_figure(fig, path)


def main(
    default_model_type: str = "physics-features",
    expose_model_type: bool = True,
) -> None:
    args = parse_args(
        default_model_type=default_model_type,
        expose_model_type=expose_model_type,
    )
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model type: {args.model_type} | {MODEL_LABELS[args.model_type]}")

    if args.model_type == "physics-features":
        train_loader, val_loader, test_loader = get_correlation_feature_train_val_test_data_loaders(
            args.csv_path,
            args.npy_dir,
            args.metrics_csv,
            batch_size=args.batch_size,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            pin_memory=device.type == "cuda",
            split_strategy=args.split_strategy,
            stratify_bins=args.stratify_bins,
            split_manifest=args.split_manifest,
        )
    else:
        train_loader, val_loader, test_loader = get_train_val_test_data_loaders(
            args.csv_path,
            args.npy_dir,
            batch_size=args.batch_size,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            pin_memory=device.type == "cuda",
            split_strategy=args.split_strategy,
            stratify_bins=args.stratify_bins,
            split_manifest=args.split_manifest,
        )
    split_source = (
        f"manifest:{args.split_manifest.expanduser().resolve()}"
        if args.split_manifest is not None
        else args.split_strategy
    )
    print(
        "Dataset loaded | "
        f"train={len(train_loader.dataset)} | "
        f"val={len(val_loader.dataset)} | "
        f"test={len(test_loader.dataset)} | "
        f"split={split_source}"
    )

    model = MODEL_CLASSES[args.model_type]().to(device)
    if args.model_type == "physics-features":
        print(correlation_feature_startup_report(model))
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")

    criterion = nn.SmoothL1Loss(beta=args.huber_beta)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy_state_dict_to_cpu(model)
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    print("-" * 72)
    training_started_at = synchronized_timestamp(device)
    for epoch in range(1, args.epochs + 1):
        epoch_started_at = synchronized_timestamp(device)
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
        )
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        improved = val_loss < best_val_loss - args.min_delta
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy_state_dict_to_cpu(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_true, epoch_pred = collect_predictions(model, val_loader, device)
        epoch_metrics = regression_metrics(epoch_true, epoch_pred)
        epoch_tolerance = tolerance_metrics(epoch_true, epoch_pred)
        epoch_finished_at = synchronized_timestamp(device)
        epoch_time_seconds = epoch_finished_at - epoch_started_at
        elapsed_time_seconds = epoch_finished_at - training_started_at
        history.append(
            {
                "epoch": epoch,
                "epoch_time_seconds": epoch_time_seconds,
                "elapsed_time_seconds": elapsed_time_seconds,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "lr": current_lr,
                "is_best": int(improved),
                "val_mse": epoch_metrics["mse"],
                "val_rmse": epoch_metrics["rmse"],
                "val_mae": epoch_metrics["mae"],
                "val_r2": epoch_metrics["r2"],
                **{f"val_{key}": value for key, value in epoch_tolerance.items()},
            }
        )
        print(
            f"Epoch [{epoch:03d}/{args.epochs}] | "
            f"train_loss={train_loss:.5f} | "
            f"val_loss={val_loss:.5f} | "
            f"best_val={best_val_loss:.5f} @ {best_epoch:03d} | "
            f"val_rmse={epoch_metrics['rmse']:.5f} | "
            f"val_r2={epoch_metrics['r2']:.4f} | "
            f"{format_epoch_progress(epoch, args.epochs, epoch_time_seconds, elapsed_time_seconds)} | "
            f"lr={current_lr:.2e}"
        )

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    training_time_seconds = synchronized_timestamp(device) - training_started_at
    print("-" * 72)
    print(
        "Training time | "
        f"total={format_duration(training_time_seconds)} "
        f"({training_time_seconds:.2f}s) | "
        f"epochs={len(history)} | "
        f"mean_epoch={format_duration(training_time_seconds / max(len(history), 1))}"
    )
    model.load_state_dict(best_state)
    model_path = args.model_path or MODEL_PATHS[args.model_type]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Best model weights saved to: {model_path}")

    true_values, predicted_values = collect_predictions(model, val_loader, device)
    metrics = regression_metrics(true_values, predicted_values)
    tolerance = tolerance_metrics(true_values, predicted_values)
    print(
        "Validation metrics | "
        f"MSE={metrics['mse']:.5f} | "
        f"RMSE={metrics['rmse']:.5f} | "
        f"MAE={metrics['mae']:.5f} | "
        f"R2={metrics['r2']:.5f} | "
        f"within_0.10dex={tolerance['within_0_10dex']:.3f} | "
        f"within_0.20dex={tolerance['within_0_20dex']:.3f}"
    )

    plot_path = args.plot_path or PLOT_PATHS[args.model_type]
    save_validation_plot(
        true_values,
        predicted_values,
        metrics,
        plot_path,
        MODEL_LABELS[args.model_type],
        split_label="Validation",
    )
    print(f"Validation plot saved to: {plot_path}")

    test_true_values, test_predicted_values = collect_predictions(model, test_loader, device)
    test_metrics = regression_metrics(test_true_values, test_predicted_values)
    test_tolerance = tolerance_metrics(test_true_values, test_predicted_values)
    print(
        "Test metrics | "
        f"MSE={test_metrics['mse']:.5f} | "
        f"RMSE={test_metrics['rmse']:.5f} | "
        f"MAE={test_metrics['mae']:.5f} | "
        f"R2={test_metrics['r2']:.5f} | "
        f"within_0.10dex={test_tolerance['within_0_10dex']:.3f} | "
        f"within_0.20dex={test_tolerance['within_0_20dex']:.3f}"
    )

    test_plot_path = args.test_plot_path or TEST_PLOT_PATHS[args.model_type]
    save_validation_plot(
        test_true_values,
        test_predicted_values,
        test_metrics,
        test_plot_path,
        MODEL_LABELS[args.model_type],
        split_label="Test",
    )
    print(f"Test plot saved to: {test_plot_path}")

    test_prediction_csv_path = (
        args.test_prediction_csv_path or TEST_PREDICTION_CSV_PATHS[args.model_type]
    )
    test_metrics_path = args.test_metrics_path or TEST_METRICS_PATHS[args.model_type]
    save_prediction_table(
        test_true_values,
        test_predicted_values,
        test_prediction_csv_path,
        sample_ids=loader_sample_ids(test_loader),
    )
    save_metrics_json(
        test_metrics,
        test_tolerance,
        test_metrics_path,
        split="test",
        sample_count=len(test_true_values),
        best_epoch=best_epoch,
    )
    print(f"Test predictions saved to: {test_prediction_csv_path}")
    print(f"Test metrics saved to: {test_metrics_path}")

    history_csv_path = args.history_csv_path or HISTORY_CSV_PATHS[args.model_type]
    curve_path = args.curve_path or CURVE_PATHS[args.model_type]
    save_training_history(history, history_csv_path)
    save_training_curves(history, curve_path, MODEL_LABELS[args.model_type])
    print(f"Training history saved to: {history_csv_path}")
    print(f"Training curves saved to: {curve_path}")


if __name__ == "__main__":
    main()

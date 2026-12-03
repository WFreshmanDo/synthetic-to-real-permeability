"""Evaluate CNN permeability on synthetic or real-rock cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.cnn_predict_model import (  # noqa: E402
    CorrelationSelectedPhysicsFeatureCNN,
    ImageOnlyResidualPermeabilityCNN,
)
from modules.dataset_loader import (  # noqa: E402
    CORRELATION_SELECTED_FEATURE_COLUMNS,
    load_pore_mask,
    _manifest_split_indices,
    _split_sizes,
    _stratified_split_indices,
)
from models.pinn_flow_model import SteadyStateFlowPINNCNN  # noqa: E402
from scripts.train.train_prf_cnn import (  # noqa: E402
    build_flow_field_scales,
    collect_permeability_predictions as collect_pinn_permeability_predictions,
    dimensionless_pressure_value,
    resolve_domain_length,
)


SYNTHETIC_DIR = ROOT_DIR / "data" / "synthetic"
ROCK_COMSOL_DIR = ROOT_DIR / "data" / "real_rock"
DEFAULT_TABLE_DIR = ROOT_DIR / "outputs" / "evaluation" / "tables"
DEFAULT_FIGURE_DIR = ROOT_DIR / "outputs" / "evaluation" / "figures"
DEFAULT_TRAINING_LABELS_CSV = SYNTHETIC_DIR / "labels.csv"
DEFAULT_TRAINING_METRICS_CSV = SYNTHETIC_DIR / "model_features.csv"


MODEL_KEYS = ("image_only_cnn", "physics_feature_cnn", "pinn")
MODEL_LABELS = {
    "image_only_cnn": "Image-only CNN",
    "physics_feature_cnn": "Structure-informed CNN",
    "pinn": "PRF-CNN",
}
MODEL_PATHS = {
    "image_only_cnn": ROOT_DIR / "outputs" / "models" / "image_only_residual_permeability_cnn.pth",
    "physics_feature_cnn": ROOT_DIR / "outputs" / "models" / "physics_features_residual_permeability_cnn.pth",
    "pinn": ROOT_DIR / "outputs" / "models" / "steady_state_flow_pinn_cnn.pth",
}
CHECKPOINT_FOLDERS = {
    "image_only_cnn": "image_only",
    "physics_feature_cnn": "structure_informed",
    "pinn": "prf_cnn",
}
MODEL_COLORS = {
    "image_only_cnn": "#4C78A8",
    "physics_feature_cnn": "#54A24B",
    "pinn": "#F58518",
}


class RockImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, npy_dir: Path):
        self.frame = frame.reset_index(drop=True)
        self.npy_dir = Path(npy_dir)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        sample_id = row["sample_id"]
        image = load_pore_mask(self.npy_dir, sample_id)
        if image.ndim != 2:
            raise ValueError(f"{sample_id}: expected a 2D image, got {image.shape}.")
        label = float(row["log10_permeability_k"])
        return (
            torch.from_numpy(image).unsqueeze(0),
            torch.tensor(label, dtype=torch.float32),
            index,
        )


class RockCorrelationFeatureDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        npy_dir: Path,
        feature_frame: pd.DataFrame,
    ):
        self.frame = frame.reset_index(drop=True)
        self.npy_dir = Path(npy_dir)
        self.feature_frame = feature_frame.reset_index(drop=True)
        if len(self.frame) != len(self.feature_frame):
            raise ValueError("Feature rows must match label rows.")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        sample_id = row["sample_id"]
        image = load_pore_mask(self.npy_dir, sample_id)
        if image.ndim != 2:
            raise ValueError(f"{sample_id}: expected a 2D image, got {image.shape}.")
        features = self.feature_frame.iloc[index].to_numpy(dtype=np.float32, copy=True)
        label = float(row["log10_permeability_k"])
        return (
            torch.from_numpy(image).unsqueeze(0),
            torch.from_numpy(features),
            torch.tensor(label, dtype=torch.float32),
            index,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("synthetic", "real-rock"), default="synthetic")
    parser.add_argument("--labels-csv", type=Path)
    parser.add_argument("--npy-dir", "--images-dir", type=Path)
    parser.add_argument("--fields-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--metrics-csv", "--descriptors-csv", type=Path)
    parser.add_argument("--split-manifest", type=Path, default=SYNTHETIC_DIR / "split_manifest.csv")
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--output-stem")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N cases in the selected cohort.")
    parser.add_argument("--checkpoint-seed", type=int, choices=range(2026, 2031),
                        help="Load the supplied checkpoints for this training seed.")
    parser.add_argument(
        "--model-keys",
        nargs="+",
        choices=MODEL_KEYS,
        default=list(MODEL_KEYS),
        help="Models to evaluate.",
    )
    parser.add_argument("--image-only-model-path", type=Path)
    parser.add_argument(
        "--physics-feature-model-path",
        "--correlation-feature-model-path",
        dest="physics_feature_model_path",
        type=Path,
    )
    parser.add_argument("--pinn-model-path", type=Path)
    parser.add_argument("--feature-train-labels-csv", type=Path, default=DEFAULT_TRAINING_LABELS_CSV)
    parser.add_argument("--feature-train-metrics-csv", type=Path, default=DEFAULT_TRAINING_METRICS_CSV)
    parser.add_argument(
        "--feature-train-split-manifest",
        type=Path,
        default=SYNTHETIC_DIR / "split_manifest.csv",
        help="Fixed synthetic training split used to standardize descriptors.",
    )
    parser.add_argument("--feature-train-ratio", type=float, default=0.8)
    parser.add_argument("--feature-val-ratio", type=float, default=0.1)
    parser.add_argument("--feature-test-ratio", type=float, default=0.1)
    parser.add_argument("--feature-seed", type=int, default=2026)
    parser.add_argument(
        "--feature-split-strategy",
        choices=("stratified", "random"),
        default="stratified",
    )
    parser.add_argument("--feature-stratify-bins", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pinn-base-channels", type=int, default=32)
    parser.add_argument("--pinn-dropout", type=float, default=0.0)
    parser.add_argument("--pinn-no-coordinate-channels", action="store_true")
    parser.add_argument("--pinn-soft-solid-velocity", action="store_true")
    parser.add_argument("--pinn-viscosity", type=float, default=1e-3)
    parser.add_argument("--pinn-characteristic-length", type=float, default=1e-3)
    parser.add_argument("--pinn-velocity-scale", type=float, default=None)
    parser.add_argument("--pinn-pressure-scale", type=float, default=None)
    parser.add_argument("--pinn-pressure-in", type=float, default=1.0)
    parser.add_argument("--pinn-pressure-out", type=float, default=0.0)
    parser.add_argument("--pinn-domain-length", type=float, default=None)
    parser.add_argument("--pinn-pressure-drop", type=float, default=1.0)
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "pdf", "svg", "tiff"),
        default=["png"],
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for model_key, attribute in (
        ("image_only_cnn", "image_only_model_path"),
        ("physics_feature_cnn", "physics_feature_model_path"),
        ("pinn", "pinn_model_path"),
    ):
        if getattr(args, attribute) is None:
            path = MODEL_PATHS[model_key]
            if args.checkpoint_seed is not None:
                path = ROOT_DIR / "checkpoints" / CHECKPOINT_FOLDERS[model_key] / f"seed_{args.checkpoint_seed}.pth"
            setattr(args, attribute, path)
    data_dir = SYNTHETIC_DIR if args.domain == "synthetic" else ROCK_COMSOL_DIR
    args.labels_csv = args.labels_csv or data_dir / "labels.csv"
    args.npy_dir = args.npy_dir or data_dir / "images"
    args.metrics_csv = args.metrics_csv or data_dir / "model_features.csv"
    args.output_stem = args.output_stem or ("synthetic_test" if args.domain == "synthetic" else "real_rock_zero_shot")
    return args


def model_paths_from_args(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "image_only_cnn": args.image_only_model_path,
        "physics_feature_cnn": args.physics_feature_model_path,
        "pinn": args.pinn_model_path,
    }


def load_label_frame(labels_csv: Path) -> pd.DataFrame:
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
    frame = pd.read_csv(labels_csv)
    if "sample_id" not in frame.columns:
        raise ValueError("Labels CSV must contain a sample_id column.")
    if "log10_permeability_k" not in frame.columns:
        if "permeability_k" not in frame.columns:
            raise ValueError(
                "Labels CSV must contain log10_permeability_k or permeability_k."
            )
        permeability = frame["permeability_k"].astype(float)
        if (permeability <= 0.0).any():
            raise ValueError("permeability_k must be positive.")
        frame["log10_permeability_k"] = np.log10(permeability)

    frame = frame.copy()
    frame["sample_id"] = frame["sample_id"].astype(str)
    frame["log10_permeability_k"] = frame["log10_permeability_k"].astype(float)
    return frame


def read_frozen_predictions(path: Path, labels: pd.DataFrame) -> pd.DataFrame:
    """Return saved predictions in the order of the benchmark labels."""
    predictions = pd.read_csv(path).set_index("sample_id", verify_integrity=True)
    if set(predictions.index) != set(labels["sample_id"]):
        raise ValueError(f"Prediction cases differ from the benchmark: {path}")
    predictions = predictions.loc[labels["sample_id"]]
    if "true_log10_permeability_k" in predictions and not np.allclose(
        predictions["true_log10_permeability_k"], labels["log10_permeability_k"], atol=1e-6, rtol=0
    ):
        raise ValueError(f"Reference labels differ from the prediction table: {path}")
    return predictions.reset_index(drop=True)


def validate_input_files(
    frame: pd.DataFrame,
    npy_dir: Path,
    metrics_csv: Path,
    *,
    model_keys: list[str] | tuple[str, ...],
) -> None:
    missing_npy = [
        sample_id
        for sample_id in frame["sample_id"]
        if not any((npy_dir / f"{sample_id}{suffix}").is_file() for suffix in (".npy", ".png"))
    ]
    if missing_npy:
        preview = "\n".join(str(path) for path in missing_npy[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_npy)} PNG or NumPy image file(s).\n{preview}"
        )

    if "physics_feature_cnn" in model_keys:
        if not metrics_csv.exists():
            raise FileNotFoundError(f"Metrics CSV not found: {metrics_csv}")
        metrics = pd.read_csv(metrics_csv)
        required_columns = {"sample_id", *CORRELATION_SELECTED_FEATURE_COLUMNS}
        missing_columns = sorted(required_columns.difference(metrics.columns))
        if missing_columns:
            raise ValueError(f"Metrics CSV is missing columns: {missing_columns}")
        metric_ids = set(metrics["sample_id"].astype(str))
        missing_metrics = [
            sample_id
            for sample_id in frame["sample_id"].astype(str)
            if sample_id not in metric_ids
        ]
        if missing_metrics:
            preview = ", ".join(missing_metrics[:5])
            raise ValueError(
                f"Missing selected-feature metrics for {len(missing_metrics)} sample(s): "
                f"{preview}"
            )


def load_state_dict(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_feature_frame(labels_frame: pd.DataFrame, metrics_csv: Path) -> pd.DataFrame:
    metrics = pd.read_csv(metrics_csv).drop_duplicates("sample_id", keep="last")
    metrics = metrics.drop(columns=["porosity"], errors="ignore")
    labels = labels_frame[["sample_id"]].copy()
    feature_frame = labels.merge(metrics, on="sample_id", how="left", validate="one_to_one")
    missing_columns = [
        column
        for column in CORRELATION_SELECTED_FEATURE_COLUMNS
        if column not in feature_frame.columns
    ]
    if missing_columns:
        raise ValueError(f"metrics are missing required feature columns: {missing_columns}")
    if feature_frame[list(CORRELATION_SELECTED_FEATURE_COLUMNS)].isna().any(axis=None):
        missing_samples = feature_frame.loc[
            feature_frame[list(CORRELATION_SELECTED_FEATURE_COLUMNS)].isna().any(axis=1),
            "sample_id",
        ].astype(str)
        raise ValueError(
            "selected feature metrics are missing for sample ids: "
            + ", ".join(missing_samples.head(10))
        )
    return feature_frame.loc[:, list(CORRELATION_SELECTED_FEATURE_COLUMNS)].astype(float)


def _training_split_indices(
    labels_frame: pd.DataFrame,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    split_strategy: str,
    stratify_bins: int,
) -> list[int]:
    if split_strategy == "stratified":
        train_indices, _val_indices, _test_indices = _stratified_split_indices(
            labels_frame,
            train_ratio,
            val_ratio,
            test_ratio,
            seed=seed,
            stratify_bins=stratify_bins,
        )
        return train_indices
    if split_strategy == "random":
        train_size, _val_size, _test_size = _split_sizes(
            len(labels_frame),
            train_ratio,
            val_ratio,
            test_ratio,
        )
        generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(len(labels_frame), generator=generator).tolist()
        return [int(index) for index in permutation[:train_size]]
    raise ValueError("split_strategy must be 'stratified' or 'random'.")


def feature_standardization_from_training_split(
    labels_csv: Path,
    metrics_csv: Path,
    *,
    split_manifest: Path | None = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 2026,
    split_strategy: str = "stratified",
    stratify_bins: int = 5,
) -> dict[str, Any]:
    labels_frame = load_label_frame(labels_csv)
    feature_frame = _training_feature_frame(labels_frame, metrics_csv)
    if split_manifest is not None:
        train_indices, _val_indices, _test_indices = _manifest_split_indices(
            labels_frame,
            split_manifest,
            train_ratio,
            val_ratio,
            test_ratio,
        )
    else:
        train_indices = _training_split_indices(
            labels_frame,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            split_strategy=split_strategy,
            stratify_bins=stratify_bins,
        )
    # Match the training dataset's float32 feature statistics exactly.
    values = feature_frame.iloc[train_indices].to_numpy(dtype=np.float32)
    feature_mean = values.mean(axis=0)
    feature_std = values.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    return {
        "columns": list(CORRELATION_SELECTED_FEATURE_COLUMNS),
        "mean": feature_mean.tolist(),
        "std": feature_std.tolist(),
        "train_indices_count": int(len(train_indices)),
        "labels_csv": str(labels_csv),
        "metrics_csv": str(metrics_csv),
        "split_manifest": str(split_manifest) if split_manifest is not None else None,
        "train_ratio": float(train_ratio),
        "val_ratio": float(val_ratio),
        "test_ratio": float(test_ratio),
        "seed": int(seed),
        "split_strategy": "manifest" if split_manifest is not None else split_strategy,
        "stratify_bins": int(stratify_bins),
    }


def build_selected_feature_frame(
    frame: pd.DataFrame,
    metrics_csv: Path,
    standardization: dict[str, Any] | None = None,
) -> pd.DataFrame:
    feature_frame = _training_feature_frame(frame, metrics_csv)
    if standardization is None:
        return feature_frame
    columns = list(standardization["columns"])
    if columns != list(CORRELATION_SELECTED_FEATURE_COLUMNS):
        raise ValueError("Selected feature standardization columns do not match the model.")
    mean = np.asarray(standardization["mean"], dtype=np.float32)
    std = np.asarray(standardization["std"], dtype=np.float32)
    values = feature_frame[columns].to_numpy(dtype=np.float32)
    standardized = (values - mean) / std
    return pd.DataFrame(standardized, columns=columns, index=feature_frame.index)


def collect_indexed_cnn_predictions(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    sample_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    true_values = np.empty(sample_count, dtype=np.float64)
    predicted_values = np.empty(sample_count, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for images, labels, indices in data_loader:
            images = images.to(device)
            predictions = model(images).detach().cpu().numpy().reshape(-1)
            batch_indices = indices.numpy().astype(int)
            true_values[batch_indices] = labels.numpy().reshape(-1)
            predicted_values[batch_indices] = predictions
    return true_values, predicted_values


def collect_indexed_correlation_feature_predictions(
    model: CorrelationSelectedPhysicsFeatureCNN,
    data_loader: DataLoader,
    device: torch.device,
    sample_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    true_values = np.empty(sample_count, dtype=np.float64)
    predicted_values = np.empty(sample_count, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for images, features, labels, indices in data_loader:
            images = images.to(device)
            features = features.to(device)
            predictions = model(images, features).detach().cpu().numpy().reshape(-1)
            batch_indices = indices.numpy().astype(int)
            true_values[batch_indices] = labels.numpy().reshape(-1)
            predicted_values[batch_indices] = predictions
    return true_values, predicted_values


def collect_cnn_model_predictions(
    model_key: str,
    frame: pd.DataFrame,
    npy_dir: Path,
    model_path: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if model_key != "image_only_cnn":
        raise ValueError(f"Unsupported image-only CNN model key: {model_key}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model weights for {model_key}: {model_path}")
    model = ImageOnlyResidualPermeabilityCNN().to(device)
    model.load_state_dict(load_state_dict(model_path, device))
    data_loader = DataLoader(
        RockImageDataset(frame, npy_dir),
        batch_size=batch_size,
        shuffle=False,
    )
    return collect_indexed_cnn_predictions(model, data_loader, device, len(frame))


def collect_correlation_feature_model_predictions(
    frame: pd.DataFrame,
    npy_dir: Path,
    metrics_csv: Path,
    model_path: Path,
    standardization: dict[str, Any],
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model weights for physics_feature_cnn: {model_path}"
        )
    feature_frame = build_selected_feature_frame(frame, metrics_csv, standardization)
    model = CorrelationSelectedPhysicsFeatureCNN().to(device)
    model.load_state_dict(load_state_dict(model_path, device))
    data_loader = DataLoader(
        RockCorrelationFeatureDataset(frame, npy_dir, feature_frame),
        batch_size=batch_size,
        shuffle=False,
    )
    return collect_indexed_correlation_feature_predictions(
        model,
        data_loader,
        device,
        len(frame),
    )


def build_pinn_runtime_args(args: argparse.Namespace) -> argparse.Namespace:
    pinn_args = argparse.Namespace(
        characteristic_length=args.pinn_characteristic_length,
        viscosity=args.pinn_viscosity,
        pressure_scale=args.pinn_pressure_scale,
        pressure_in=args.pinn_pressure_in,
        pressure_out=args.pinn_pressure_out,
        pressure_drop=args.pinn_pressure_drop,
        velocity_scale=args.pinn_velocity_scale,
        domain_length=args.pinn_domain_length,
    )
    pinn_args.domain_length = resolve_domain_length(pinn_args)
    return pinn_args


def collect_pinn_model_predictions(
    frame: pd.DataFrame,
    npy_dir: Path,
    model_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model weights for pinn: {model_path}")
    pinn_args = build_pinn_runtime_args(args)
    scales = build_flow_field_scales(pinn_args)
    model = SteadyStateFlowPINNCNN(
        base_channels=args.pinn_base_channels,
        dropout=args.pinn_dropout,
        pressure_in=dimensionless_pressure_value(args.pinn_pressure_in, scales),
        pressure_out=dimensionless_pressure_value(args.pinn_pressure_out, scales),
        use_coordinate_channels=not args.pinn_no_coordinate_channels,
        hard_solid_velocity=not args.pinn_soft_solid_velocity,
    ).to(device)
    model.load_state_dict(load_state_dict(model_path, device))

    data_loader = DataLoader(
        RockImageDataset(frame, npy_dir),
        batch_size=args.batch_size,
        shuffle=False,
    )
    return collect_pinn_permeability_predictions(
        model,
        data_loader,
        device,
        scales,
        viscosity=args.pinn_viscosity,
        domain_length=pinn_args.domain_length,
        pressure_drop=args.pinn_pressure_drop,
    )


def regression_metrics(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> dict[str, float]:
    true_values = np.asarray(true_values, dtype=np.float64)
    predicted_values = np.asarray(predicted_values, dtype=np.float64)
    errors = predicted_values - true_values
    mse = float(np.mean(errors**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))
    bias = float(np.mean(errors))
    total = float(np.sum((true_values - true_values.mean()) ** 2))
    r2 = float("nan") if total <= 1e-12 else float(1.0 - np.sum(errors**2) / total)
    pearson = (
        float(np.corrcoef(true_values, predicted_values)[0, 1])
        if len(true_values) > 1
        else float("nan")
    )
    return {
        "n": int(len(true_values)),
        "mse_log10": mse,
        "rmse_log10": rmse,
        "mae_log10": mae,
        "median_abs_error_log10": float(np.median(np.abs(errors))),
        "bias_log10_pred_minus_true": bias,
        "r2_log10": r2,
        "pearson_log10": pearson,
        "within_0_10dex": float(np.mean(np.abs(errors) <= 0.10)),
        "within_0_20dex": float(np.mean(np.abs(errors) <= 0.20)),
        "within_0_50dex": float(np.mean(np.abs(errors) <= 0.50)),
        "geometric_mean_factor_pred_over_true": float(10.0**bias),
    }


def build_prediction_table(
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    output = frame.copy()
    true_values = output["log10_permeability_k"].to_numpy(dtype=np.float64)
    output["true_log10_permeability_k"] = true_values
    output["true_permeability_k"] = np.power(10.0, true_values)
    for model_key, predicted_values in predictions.items():
        predicted_values = np.asarray(predicted_values, dtype=np.float64)
        errors = predicted_values - true_values
        output[f"{model_key}_log10_k"] = predicted_values
        output[f"{model_key}_k"] = np.power(10.0, predicted_values)
        output[f"{model_key}_error_log10_pred_minus_true"] = errors
        output[f"{model_key}_abs_error_log10"] = np.abs(errors)
        output[f"{model_key}_fold_error_pred_over_true"] = np.power(10.0, errors)
    return output


def metrics_table(metrics: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_key, values in metrics.items():
        row = {"model_key": model_key, "model_label": MODEL_LABELS[model_key]}
        row.update(values)
        rows.append(row)
    return pd.DataFrame(rows)


def write_metrics_json(
    metrics: dict[str, dict[str, float]],
    path: Path,
    *,
    labels_csv: Path,
    npy_dir: Path,
    metrics_csv: Path,
    model_paths: dict[str, Path],
    model_hashes: dict[str, str],
    selected_feature_standardization: dict[str, Any] | None,
) -> None:
    payload = {
        "labels_csv": str(labels_csv),
        "npy_dir": str(npy_dir),
        "metrics_csv": str(metrics_csv),
        "model_paths": {key: str(value) for key, value in model_paths.items()},
        "model_hashes_sha256": model_hashes,
        "selected_feature_standardization": selected_feature_standardization,
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def save_figure(fig: plt.Figure, path_without_suffix: Path, formats: list[str]) -> None:
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    for file_format in formats:
        kwargs: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if file_format in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(path_without_suffix.with_suffix(f".{file_format}"), **kwargs)
    plt.close(fig)


def padded_limits(*arrays: np.ndarray) -> tuple[float, float]:
    values = np.concatenate([np.asarray(array, dtype=float).ravel() for array in arrays])
    low = float(values.min())
    high = float(values.max())
    pad = 0.06 * (high - low)
    if pad <= 0.0:
        pad = 0.05 * max(abs(high), 1.0)
    return low - pad, high + pad


def plot_predictions(
    prediction_table: pd.DataFrame,
    metrics: dict[str, dict[str, float]],
    path_without_suffix: Path,
    formats: list[str],
) -> None:
    true_values = prediction_table["true_log10_permeability_k"].to_numpy(dtype=float)
    predicted_arrays = [
        prediction_table[f"{model_key}_log10_k"].to_numpy(dtype=float)
        for model_key in metrics
    ]
    low, high = padded_limits(true_values, *predicted_arrays)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

    x_line = np.linspace(low, high, 200)
    axes[0].fill_between(
        x_line,
        x_line - 0.20,
        x_line + 0.20,
        color="#E6EEF7",
        linewidth=0,
        label="+/-0.20 dex",
    )
    axes[0].plot([low, high], [low, high], color="#333333", linewidth=1.0, label="1:1")
    for model_key in metrics:
        predicted = prediction_table[f"{model_key}_log10_k"].to_numpy(dtype=float)
        axes[0].scatter(
            true_values,
            predicted,
            s=15,
            alpha=0.78,
            color=MODEL_COLORS.get(model_key, "#666666"),
            label=MODEL_LABELS[model_key],
            linewidths=0.2,
            edgecolors="white",
        )
    axes[0].set_xlim(low, high)
    axes[0].set_ylim(low, high)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"COMSOL $\log_{10}(k)$")
    axes[0].set_ylabel(r"Predicted $\log_{10}(k)$")
    axes[0].legend(loc="best", fontsize=7, handlelength=1.3)

    summary = metrics_table(metrics).sort_values("rmse_log10")
    axes[1].bar(
        summary["model_label"],
        summary["rmse_log10"],
        color=[MODEL_COLORS.get(key, "#666666") for key in summary["model_key"]],
    )
    axes[1].set_ylabel(r"RMSE of $\log_{10}(k)$")
    axes[1].tick_params(axis="x", rotation=25)
    for tick in axes[1].get_xticklabels():
        tick.set_ha("right")
    for index, row in enumerate(summary.itertuples(index=False)):
        axes[1].text(
            index,
            float(row.rmse_log10),
            f"R2={float(row.r2_log10):.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    for axis in axes:
        axis.grid(True, color="#D0D0D0", linestyle=":", linewidth=0.5, alpha=0.8)
    save_figure(fig, path_without_suffix, formats)


def evaluate_models(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]], dict[str, Any] | None]:
    frame = load_label_frame(args.labels_csv)
    if args.domain == "synthetic":
        _, _, indices = _manifest_split_indices(frame, args.split_manifest, 0.8, 0.1, 0.1)
        frame = frame.iloc[indices].reset_index(drop=True)
    if args.limit is not None:
        frame = frame.head(args.limit)
    model_paths = model_paths_from_args(args)
    validate_input_files(
        frame,
        args.npy_dir,
        args.metrics_csv,
        model_keys=args.model_keys,
    )
    for model_key in args.model_keys:
        if not model_paths[model_key].exists():
            raise FileNotFoundError(
                f"Missing model weights for {model_key}: {model_paths[model_key]}"
            )

    device = choose_device(args.device)
    print(f"Using device: {device}")
    true_reference = frame["log10_permeability_k"].to_numpy(dtype=np.float64)
    predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, float]] = {}
    feature_standardization: dict[str, Any] | None = None
    prediction_frame = frame.copy()

    if "physics_feature_cnn" in args.model_keys:
        feature_standardization = feature_standardization_from_training_split(
            args.feature_train_labels_csv,
            args.feature_train_metrics_csv,
            split_manifest=args.feature_train_split_manifest,
            train_ratio=args.feature_train_ratio,
            val_ratio=args.feature_val_ratio,
            test_ratio=args.feature_test_ratio,
            seed=args.feature_seed,
            split_strategy=args.feature_split_strategy,
            stratify_bins=args.feature_stratify_bins,
        )
        raw_feature_frame = build_selected_feature_frame(
            frame,
            args.metrics_csv,
            standardization=None,
        )
        for column in raw_feature_frame.columns:
            prediction_frame[column] = raw_feature_frame[column].to_numpy(dtype=float)

    for model_key in args.model_keys:
        print(f"Evaluating {MODEL_LABELS[model_key]}...")
        if model_key == "pinn":
            true_values, predicted_values = collect_pinn_model_predictions(
                frame,
                args.npy_dir,
                model_paths[model_key],
                args,
                device,
            )
        elif model_key == "physics_feature_cnn":
            if feature_standardization is None:
                raise RuntimeError("Missing selected-feature standardization.")
            true_values, predicted_values = collect_correlation_feature_model_predictions(
                frame,
                args.npy_dir,
                args.metrics_csv,
                model_paths[model_key],
                feature_standardization,
                device,
                args.batch_size,
            )
        else:
            true_values, predicted_values = collect_cnn_model_predictions(
                model_key,
                frame,
                args.npy_dir,
                model_paths[model_key],
                device,
                args.batch_size,
            )
        if not np.allclose(true_values, true_reference, rtol=1e-6, atol=1e-6):
            raise ValueError(f"{model_key} labels are not aligned with the case table.")
        predictions[model_key] = predicted_values
        metrics[model_key] = regression_metrics(true_values, predicted_values)
        print(
            f"  RMSE={metrics[model_key]['rmse_log10']:.6f} | "
            f"MAE={metrics[model_key]['mae_log10']:.6f} | "
            f"R2={metrics[model_key]['r2_log10']:.6f} | "
            f"bias={metrics[model_key]['bias_log10_pred_minus_true']:.6f}"
        )

    prediction_table = build_prediction_table(prediction_frame, predictions)
    summary = metrics_table(metrics)
    if args.domain == "real-rock":
        source_ids = frame["source_sample_id"].to_numpy()
        source_rows = pd.DataFrame([
            {"model_key": key, **{f"source_balanced_{metric}": value for metric, value in source_balanced_metrics(true_reference, values, source_ids).items()}}
            for key, values in predictions.items()
        ])
        summary = summary.merge(source_rows, on="model_key", validate="one_to_one")
    return prediction_table, summary, metrics, feature_standardization


def source_balanced_metrics(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
    source_ids: np.ndarray,
) -> dict[str, float]:
    data = pd.DataFrame(
        {
            "true": np.asarray(true_values, dtype=float),
            "pred": np.asarray(predicted_values, dtype=float),
            "source": np.asarray(source_ids, dtype=object),
        }
    )
    counts = data.groupby("source")["source"].transform("size").to_numpy(dtype=float)
    weights = 1.0 / counts
    true = data["true"].to_numpy(dtype=float)
    pred = data["pred"].to_numpy(dtype=float)
    error = pred - true
    weight_sum = float(weights.sum())
    weighted_true_mean = float(np.sum(weights * true) / weight_sum)
    sse = float(np.sum(weights * error**2))
    sst = float(np.sum(weights * (true - weighted_true_mean) ** 2))
    return {
        "source_count": int(data["source"].nunique()),
        "rmse_log10": float(np.sqrt(sse / weight_sum)),
        "mae_log10": float(np.sum(weights * np.abs(error)) / weight_sum),
        "bias_log10_pred_minus_true": float(np.sum(weights * error) / weight_sum),
        "r2_log10": float("nan") if sst <= 1e-12 else float(1.0 - sse / sst),
        "within_0_20dex": float(np.sum(weights * (np.abs(error) <= 0.20)) / weight_sum),
    }


def main() -> None:
    args = parse_args()
    prediction_table, summary, metrics, feature_standardization = evaluate_models(args)
    model_paths = model_paths_from_args(args)
    selected_model_paths = {key: model_paths[key] for key in args.model_keys}
    model_hashes = {
        key: file_sha256(path)
        for key, path in selected_model_paths.items()
    }

    args.table_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.table_dir / f"{args.output_stem}_predictions.csv"
    summary_path = args.table_dir / f"{args.output_stem}_metrics.csv"
    metrics_json_path = args.table_dir / f"{args.output_stem}_metrics.json"
    prediction_table.to_csv(prediction_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_metrics_json(
        metrics,
        metrics_json_path,
        labels_csv=args.labels_csv,
        npy_dir=args.npy_dir,
        metrics_csv=args.metrics_csv,
        model_paths=selected_model_paths,
        model_hashes=model_hashes,
        selected_feature_standardization=feature_standardization,
    )
    if not args.no_figures:
        plot_predictions(
            prediction_table,
            metrics,
            args.figure_dir / args.output_stem,
            args.formats,
        )

    metric = "source_balanced_rmse_log10" if args.domain == "real-rock" else "rmse_log10"
    best = summary.sort_values(metric).iloc[0]
    print(f"Predictions saved to: {prediction_path}")
    print(f"Metrics saved to: {summary_path}")
    print(f"Metrics JSON saved to: {metrics_json_path}")
    if not args.no_figures:
        print(f"Figure saved to: {args.figure_dir / args.output_stem}.[{', '.join(args.formats)}]")
    print(f"Lowest {metric}: {best['model_label']} ({best[metric]:.6f})")


if __name__ == "__main__":
    main()

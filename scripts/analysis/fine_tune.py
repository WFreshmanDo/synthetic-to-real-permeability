"""Fine-tune a pre-trained network on a source-disjoint real-rock split."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.cnn_predict_model import CorrelationSelectedPhysicsFeatureCNN, ImageOnlyResidualPermeabilityCNN
from models.pinn_flow_model import SteadyStateFlowPINNCNN
from modules.dataset_loader import load_pore_mask
from scripts.evaluate.evaluate_permeability import (
    MODEL_KEYS,
    build_selected_feature_frame,
    choose_device,
    feature_standardization_from_training_split,
    load_state_dict,
    source_balanced_metrics,
)
from scripts.train.train_prf_cnn import (
    build_flow_field_scales,
    dimensionless_pressure_value,
    predicted_log10_permeability,
    resolve_domain_length,
)

@dataclass(frozen=True)
class FineTuneConfig:
    epochs: int = 5
    cnn_batch_size: int = 4
    pinn_batch_size: int = 1
    eval_batch_size: int = 4
    image_learning_rate: float = 1e-5
    physics_learning_rate: float = 1e-5
    pinn_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    huber_beta: float = 0.2
    max_grad_norm: float = 2.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pinn_runtime() -> tuple[Any, float]:
    args = argparse.Namespace(
        characteristic_length=1e-3,
        viscosity=1e-3,
        pressure_scale=None,
        pressure_in=1.0,
        pressure_out=0.0,
        pressure_drop=1.0,
        velocity_scale=None,
        domain_length=None,
    )
    return build_flow_field_scales(args), resolve_domain_length(args)


def create_model(model_key: str, device: torch.device) -> torch.nn.Module:
    if model_key == "image_only_cnn":
        return ImageOnlyResidualPermeabilityCNN().to(device)
    if model_key == "physics_feature_cnn":
        return CorrelationSelectedPhysicsFeatureCNN().to(device)
    if model_key == "pinn":
        scales, _ = pinn_runtime()
        return SteadyStateFlowPINNCNN(
            base_channels=32,
            dropout=0.0,
            pressure_in=dimensionless_pressure_value(1.0, scales),
            pressure_out=dimensionless_pressure_value(0.0, scales),
            use_coordinate_channels=True,
            hard_solid_velocity=True,
        ).to(device)
    raise ValueError(model_key)


def index_batches(indices: Iterable[int], batch_size: int) -> Iterable[np.ndarray]:
    values = np.asarray(list(indices), dtype=int)
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def predict_batch(
    model_key: str,
    model: torch.nn.Module,
    image_batch: torch.Tensor,
    feature_batch: torch.Tensor | None,
) -> torch.Tensor:
    if model_key == "image_only_cnn":
        return model(image_batch).reshape(-1)
    if model_key == "physics_feature_cnn":
        if feature_batch is None:
            raise ValueError("Physics features are required")
        return model(image_batch, feature_batch).reshape(-1)
    if model_key == "pinn":
        prediction = model(image_batch)
        scales, domain_length = pinn_runtime()
        return predicted_log10_permeability(
            prediction,
            image_batch,
            scales,
            viscosity=1e-3,
            domain_length=domain_length,
            pressure_drop=1.0,
        ).reshape(-1)
    raise ValueError(model_key)


def tensors_for_indices(
    indices: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    features: np.ndarray | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    image_batch = torch.from_numpy(images[indices]).unsqueeze(1).to(device=device, dtype=torch.float32)
    label_batch = torch.from_numpy(labels[indices]).to(device=device, dtype=torch.float32)
    feature_batch = (
        torch.from_numpy(features[indices]).to(device=device, dtype=torch.float32)
        if features is not None
        else None
    )
    return image_batch, label_batch, feature_batch


def evaluate_model(
    model_key: str,
    model: torch.nn.Module,
    indices: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    features: np.ndarray | None,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    true_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []
    with torch.no_grad():
        for batch_indices in index_batches(indices, batch_size):
            image_batch, label_batch, feature_batch = tensors_for_indices(
                batch_indices, images, labels, features, device
            )
            predicted = predict_batch(model_key, model, image_batch, feature_batch)
            true_parts.append(label_batch.detach().cpu().numpy())
            pred_parts.append(predicted.detach().cpu().numpy())
    return np.concatenate(true_parts), np.concatenate(pred_parts)


def learning_rate(model_key: str, config: FineTuneConfig) -> float:
    if model_key == "image_only_cnn":
        return config.image_learning_rate
    if model_key == "physics_feature_cnn":
        return config.physics_learning_rate
    return config.pinn_learning_rate


def batch_size(model_key: str, config: FineTuneConfig) -> int:
    return config.pinn_batch_size if model_key == "pinn" else config.cnn_batch_size


def train_one(
    *,
    base_seed: int,
    model_key: str,
    repeat: int,
    model_path: Path,
    train_indices: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    features: np.ndarray | None,
    device: torch.device,
    config: FineTuneConfig,
) -> tuple[torch.nn.Module, list[dict[str, Any]]]:
    adaptation_seed = 10_000_000 + base_seed * 100 + repeat
    set_seed(adaptation_seed)
    model = create_model(model_key, device)
    model.load_state_dict(load_state_dict(model_path, device), strict=True)
    for parameter in model.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate(model_key, config),
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(adaptation_seed)
    history: list[dict[str, Any]] = []
    for epoch in range(config.epochs):
        model.train()
        shuffled = train_indices.copy()
        rng.shuffle(shuffled)
        losses: list[float] = []
        for batch_indices in index_batches(shuffled, batch_size(model_key, config)):
            image_batch, label_batch, feature_batch = tensors_for_indices(
                batch_indices, images, labels, features, device
            )
            optimizer.zero_grad(set_to_none=True)
            predicted = predict_batch(model_key, model, image_batch, feature_batch)
            loss = F.smooth_l1_loss(predicted, label_batch, beta=config.huber_beta)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss: seed={base_seed}, model={model_key}, repeat={repeat}, epoch={epoch}"
                )
            loss.backward()
            if config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(
            {
                "training_seed": base_seed,
                "model_key": model_key,
                "repeat": repeat,
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "learning_rate": learning_rate(model_key, config),
            }
        )
    return model, history


def load_cases(frame: pd.DataFrame, images_dir: Path) -> np.ndarray:
    return np.stack([load_pore_mask(images_dir, sample) for sample in frame["sample_id"]]).astype(np.uint8)


def read_splits(frame: pd.DataFrame, path: Path):
    manifest = pd.read_csv(path)
    for repeat, plan in manifest.groupby("repeat", sort=True):
        joined = frame[["sample_id", "source_sample_id"]].merge(
            plan[["sample_id", "source_sample_id", "role"]],
            on=["sample_id", "source_sample_id"], how="outer", validate="one_to_one", sort=False,
            indicator=True,
        )
        roles = joined["role"]
        if not joined["_merge"].eq("both").all() or not roles.isin(
            ["calibration", "holdout", "excluded_same_source_direction"]
        ).all():
            raise ValueError(f"Invalid case coverage or role in split {repeat}.")
        # Get row positions in model-input order.
        role_by_id = plan.set_index("sample_id")["role"]
        roles = frame["sample_id"].map(role_by_id)
        train = np.flatnonzero(roles.eq("calibration"))
        holdout = np.flatnonzero(roles.eq("holdout"))
        excluded = np.flatnonzero(roles.eq("excluded_same_source_direction"))
        train_sources = set(frame.iloc[train]["source_sample_id"])
        holdout_sources = set(frame.iloc[holdout]["source_sample_id"])
        excluded_sources = set(frame.iloc[excluded]["source_sample_id"])
        if not len(train) or not len(holdout) or len(train_sources) != len(train):
            raise ValueError(f"Calibration needs one case per source and a nonempty holdout in split {repeat}.")
        if train_sources & holdout_sources or excluded_sources - train_sources:
            raise ValueError(f"Source leakage or inconsistent excluded directions in split {repeat}.")
        yield int(repeat), train, holdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parents[2] / "data"
    rock, syn = data / "real_rock", data / "synthetic"
    parser.add_argument("--model", choices=MODEL_KEYS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--labels-csv", type=Path, default=rock / "labels.csv")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--fields-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--descriptors-csv", type=Path, default=rock / "model_features.csv")
    parser.add_argument("--synthetic-labels", type=Path, default=syn / "labels.csv")
    parser.add_argument("--synthetic-descriptors", type=Path, default=syn / "model_features.csv")
    parser.add_argument("--synthetic-split", type=Path, default=syn / "split_manifest.csv")
    parser.add_argument("--tuning-split", type=Path, default=rock / "full_finetuning_split.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    config = FineTuneConfig(epochs=args.epochs)
    device = choose_device(args.device)
    frame = pd.read_csv(args.labels_csv)
    targets = frame["log10_permeability_k"].to_numpy(np.float32)
    plans = list(read_splits(frame, args.tuning_split))
    if not plans:
        raise ValueError("No fine-tuning split plans found.")
    images = load_cases(frame, args.images_dir)
    features = None
    if args.model == "physics_feature_cnn":
        standardization = feature_standardization_from_training_split(
            args.synthetic_labels, args.synthetic_descriptors,
            split_manifest=args.synthetic_split, seed=args.training_seed,
        )
        features = build_selected_feature_frame(
            frame, args.descriptors_csv, standardization,
        ).to_numpy(np.float32)
    baseline = create_model(args.model, device)
    baseline.load_state_dict(load_state_dict(args.checkpoint, device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores, history, predictions = [], [], []
    for repeat, train, holdout in plans:
        eval_batch_size = 1 if args.model == "pinn" else config.eval_batch_size
        true, raw = evaluate_model(
            args.model, baseline, holdout, images, targets, features, device, eval_batch_size
        )
        tuned, epochs = train_one(
            base_seed=args.training_seed, model_key=args.model, repeat=repeat,
            model_path=args.checkpoint, train_indices=train, images=images,
            labels=targets, features=features, device=device, config=config,
        )
        _, prediction = evaluate_model(
            args.model, tuned, holdout, images, targets, features, device, eval_batch_size
        )
        holdout_rows = frame.iloc[holdout]
        source_ids = holdout_rows["source_sample_id"].to_numpy()
        for variant, values in (("frozen", raw), ("fine_tuned", prediction)):
            metrics = source_balanced_metrics(true, values, source_ids)
            scores.append({"repeat": repeat, "training_seed": args.training_seed, "model_key": args.model,
                           "variant": variant, **metrics})
        predictions.append(holdout_rows[["sample_id", "source_sample_id"]].assign(
            repeat=repeat, true_log10_k=true, frozen_log10_k=raw, fine_tuned_log10_k=prediction,
        ))
        history.extend(epochs)
        if args.save_checkpoints:
            torch.save(tuned.state_dict(), args.output_dir / f"fine_tuned_repeat_{repeat}.pth")
    pd.DataFrame(scores).to_csv(args.output_dir / "fine_tuning_metrics.csv", index=False)
    pd.DataFrame(history).to_csv(args.output_dir / "fine_tuning_history.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(args.output_dir / "fine_tuning_predictions.csv", index=False)


if __name__ == "__main__":
    main()

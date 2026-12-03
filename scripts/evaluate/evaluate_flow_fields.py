"""Evaluate PRF-CNN fields and steady-flow residuals on the fixed test set."""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from modules.dataset_loader import FlowFieldDataset, _manifest_split_indices
from scripts.evaluate.evaluate_permeability import choose_device, file_sha256
from scripts.train.train_prf_cnn import eroded_fluid_mask, laplacian, sobel_gradients
from models.pinn_flow_model import SteadyStateFlowPINNCNN

def load_model(model_path: Path, device: torch.device) -> SteadyStateFlowPINNCNN:
    model = SteadyStateFlowPINNCNN(
        in_channels=1,
        base_channels=32,
        dropout=0.0,
        pressure_in=1.0,
        pressure_out=0.0,
        use_coordinate_channels=True,
        hard_solid_velocity=True,
    ).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


PRESSURE_SCALE_PA = 1.0


PRESSURE_REFERENCE_PA = 0.0


VELOCITY_SCALE_M_S = 1.0


CHARACTERISTIC_LENGTH_M = 1.0e-3


PRESSURE_GRADIENT_FACTOR = 1.0


REYNOLDS_NUMBER = 1.0


INCLUDE_CONVECTION = False


MIN_SCALE = 1.0e-12


def infer_geometry(sample_id: str) -> str:
    value = sample_id.lower().replace("-", "_")
    if "curved_voronoi" in value:
        return "Curved Voronoi"
    if "circle" in value:
        return "Circle"
    if "voronoi" in value:
        return "Voronoi"
    raise ValueError(f"Cannot infer geometry from {sample_id!r}.")


@dataclass
class PooledScalarAccumulator:
    count: int = 0
    target_sum: float = 0.0
    target_square_sum: float = 0.0
    error_square_sum: float = 0.0
    absolute_error_sum: float = 0.0
    target_min: float = math.inf
    target_max: float = -math.inf

    def update(self, target: torch.Tensor, predicted: torch.Tensor, mask: torch.Tensor) -> None:
        target_values = target.masked_select(mask).to(dtype=torch.float64)
        predicted_values = predicted.masked_select(mask).to(dtype=torch.float64)
        if target_values.numel() == 0:
            return
        errors = predicted_values - target_values
        self.count += int(target_values.numel())
        self.target_sum += float(target_values.sum().item())
        self.target_square_sum += float(target_values.square().sum().item())
        self.error_square_sum += float(errors.square().sum().item())
        self.absolute_error_sum += float(errors.abs().sum().item())
        self.target_min = min(self.target_min, float(target_values.min().item()))
        self.target_max = max(self.target_max, float(target_values.max().item()))

    def finalize(self) -> dict[str, float]:
        if self.count <= 0:
            raise ValueError("No pooled fluid pixels were accumulated.")
        denominator = float(self.count)
        rmse = math.sqrt(self.error_square_sum / denominator)
        mae = self.absolute_error_sum / denominator
        target_rms = math.sqrt(self.target_square_sum / denominator)
        target_range = self.target_max - self.target_min
        target_sst = self.target_square_sum - self.target_sum * self.target_sum / denominator
        r2 = float("nan") if target_sst <= MIN_SCALE else 1.0 - self.error_square_sum / target_sst
        return {
            "count": float(self.count),
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "target_rms": target_rms,
            "target_range": target_range,
            "relative_l2": rmse / max(target_rms, MIN_SCALE),
            "nrmse_range": rmse / max(target_range, MIN_SCALE),
        }


def residual_sums(dimensionless_fields: torch.Tensor, valid_mask: torch.Tensor) -> tuple[float, float, int]:
    pressure = dimensionless_fields[:, 0:1]
    velocity_x = dimensionless_fields[:, 1:2]
    velocity_y = dimensionless_fields[:, 2:3]
    height, width = dimensionless_fields.shape[-2:]
    dx = 1.0 / max(width - 1, 1)
    dy = 1.0 / max(height - 1, 1)

    dp_dx, dp_dy = sobel_gradients(pressure, dx, dy)
    du_dx, _du_dy = sobel_gradients(velocity_x, dx, dy)
    _dv_dx, dv_dy = sobel_gradients(velocity_y, dx, dy)
    laplace_u = laplacian(velocity_x, dx, dy)
    laplace_v = laplacian(velocity_y, dx, dy)

    continuity = du_dx + dv_dy
    momentum_x = PRESSURE_GRADIENT_FACTOR * dp_dx - laplace_u
    momentum_y = PRESSURE_GRADIENT_FACTOR * dp_dy - laplace_v
    if INCLUDE_CONVECTION:
        raise AssertionError("This audit is contractually fixed to the Stokes operator.")

    residual_mask = eroded_fluid_mask(valid_mask)
    count = int(residual_mask.sum().item())
    if count <= 0:
        raise ValueError("No pixels remain in the eroded residual mask.")
    continuity_sse = float((continuity.square() * residual_mask).sum(dtype=torch.float64).item())
    momentum_half_sse = 0.5 * float(
        ((momentum_x.square() + momentum_y.square()) * residual_mask)
        .sum(dtype=torch.float64)
        .item()
    )
    return continuity_sse, momentum_half_sse, count


def dimensionless_targets(fields: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pressure = fields["pressure"].unsqueeze(1).to(device=device, dtype=torch.float32)
    velocity_x = fields["velocity_x"].unsqueeze(1).to(device=device, dtype=torch.float32)
    velocity_y = fields["velocity_y"].unsqueeze(1).to(device=device, dtype=torch.float32)
    valid_mask = fields["valid_mask"].unsqueeze(1).to(device=device, dtype=torch.float32)
    target = torch.cat(
        [
            (pressure - PRESSURE_REFERENCE_PA) / PRESSURE_SCALE_PA,
            velocity_x / VELOCITY_SCALE_M_S,
            velocity_y / VELOCITY_SCALE_M_S,
        ],
        dim=1,
    )
    return target, valid_mask


@torch.inference_mode()
def collect_reference_residual_floor(
    subset: Subset,
    test_ids: list[str],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    continuity_sse = 0.0
    momentum_half_sse = 0.0
    residual_pixel_count = 0
    sample_manifest: list[dict[str, object]] = []
    offset = 0

    for _images, _labels, fields in loader:
        target, valid_mask = dimensionless_targets(fields, device)
        continuity_batch, momentum_batch, residual_count_batch = residual_sums(target, valid_mask)
        continuity_sse += continuity_batch
        momentum_half_sse += momentum_batch
        residual_pixel_count += residual_count_batch

        residual_mask = eroded_fluid_mask(valid_mask)
        for batch_index in range(valid_mask.shape[0]):
            sample_id = test_ids[offset]
            sample_manifest.append(
                {
                    "split_position": offset,
                    "sample_id": sample_id,
                    "geometry": infer_geometry(sample_id),
                    "valid_fluid_pixel_count": int(valid_mask[batch_index].sum().item()),
                    "residual_pixel_count": int(residual_mask[batch_index].sum().item()),
                }
            )
            offset += 1

    if offset != len(subset):
        raise ValueError(f"Reference pass evaluated {offset} samples.")
    return (
        {
            "continuity_sse": continuity_sse,
            "momentum_half_sse": momentum_half_sse,
            "residual_pixel_count": float(residual_pixel_count),
            "continuity_mse": continuity_sse / residual_pixel_count,
            "momentum_mse": momentum_half_sse / residual_pixel_count,
        },
        sample_manifest,
    )


@torch.inference_mode()
def evaluate_seed(
    seed: int,
    model_path: Path,
    subset: Subset,
    batch_size: int,
    device: torch.device,
    reference_residuals: dict[str, float],
) -> dict[str, object]:
    model = load_model(model_path, device)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    accumulators = {
        "pressure": PooledScalarAccumulator(),
        "speed": PooledScalarAccumulator(),
        "velocity_x": PooledScalarAccumulator(),
        "velocity_y": PooledScalarAccumulator(),
    }
    predicted_continuity_sse = 0.0
    predicted_momentum_half_sse = 0.0
    predicted_residual_pixel_count = 0
    sample_count = 0

    for images, _labels, fields in loader:
        images = images.to(device)
        prediction = model(images)
        target_dimensionless, valid_mask_float = dimensionless_targets(fields, device)
        valid_mask = valid_mask_float.bool()

        target_pressure = fields["pressure"].unsqueeze(1).to(device=device, dtype=prediction.dtype)
        target_u = fields["velocity_x"].unsqueeze(1).to(device=device, dtype=prediction.dtype)
        target_v = fields["velocity_y"].unsqueeze(1).to(device=device, dtype=prediction.dtype)
        predicted_pressure = prediction[:, 0:1] * PRESSURE_SCALE_PA + PRESSURE_REFERENCE_PA
        predicted_u = prediction[:, 1:2] * VELOCITY_SCALE_M_S
        predicted_v = prediction[:, 2:3] * VELOCITY_SCALE_M_S
        target_speed = torch.sqrt(target_u.square() + target_v.square())
        predicted_speed = torch.sqrt(predicted_u.square() + predicted_v.square())

        accumulators["pressure"].update(target_pressure, predicted_pressure, valid_mask)
        accumulators["speed"].update(target_speed, predicted_speed, valid_mask)
        accumulators["velocity_x"].update(target_u, predicted_u, valid_mask)
        accumulators["velocity_y"].update(target_v, predicted_v, valid_mask)

        continuity_batch, momentum_batch, residual_count_batch = residual_sums(
            prediction,
            valid_mask_float,
        )
        predicted_continuity_sse += continuity_batch
        predicted_momentum_half_sse += momentum_batch
        predicted_residual_pixel_count += residual_count_batch
        sample_count += int(images.shape[0])

    if sample_count != len(subset):
        raise ValueError(f"Seed {seed} evaluated {sample_count} samples.")
    if predicted_residual_pixel_count != int(reference_residuals["residual_pixel_count"]):
        raise ValueError(f"Seed {seed} used a different residual-pixel count.")

    pressure = accumulators["pressure"].finalize()
    speed = accumulators["speed"].finalize()
    velocity_x = accumulators["velocity_x"].finalize()
    velocity_y = accumulators["velocity_y"].finalize()
    counts = {values.count for values in accumulators.values()}
    if len(counts) != 1:
        raise ValueError(f"Seed {seed} field metrics used inconsistent fluid-pixel counts.")

    predicted_continuity_mse = predicted_continuity_sse / predicted_residual_pixel_count
    predicted_momentum_mse = predicted_momentum_half_sse / predicted_residual_pixel_count
    target_continuity_mse = float(reference_residuals["continuity_mse"])
    target_momentum_mse = float(reference_residuals["momentum_mse"])

    row: dict[str, object] = {
        "seed": seed,
        "checkpoint": str(model_path),
        "model_sha256": file_sha256(model_path),
        "n_test_samples": sample_count,
        "n_valid_fluid_pixels": int(pressure["count"]),
        "n_residual_pixels": predicted_residual_pixel_count,
        "pressure_rmse_pa": pressure["rmse"],
        "pressure_mae_pa": pressure["mae"],
        "pressure_r2": pressure["r2"],
        "pressure_target_range_pa": pressure["target_range"],
        "pressure_nrmse_global_range": pressure["nrmse_range"],
        "speed_magnitude_rmse_m_s": speed["rmse"],
        "speed_magnitude_mae_m_s": speed["mae"],
        "speed_magnitude_r2": speed["r2"],
        "speed_target_rms_m_s": speed["target_rms"],
        "speed_magnitude_relative_l2": speed["relative_l2"],
        "velocity_x_rmse_m_s": velocity_x["rmse"],
        "velocity_x_mae_m_s": velocity_x["mae"],
        "velocity_x_r2": velocity_x["r2"],
        "velocity_y_rmse_m_s": velocity_y["rmse"],
        "velocity_y_mae_m_s": velocity_y["mae"],
        "velocity_y_r2": velocity_y["r2"],
        "predicted_continuity_mse": predicted_continuity_mse,
        "target_continuity_mse": target_continuity_mse,
        "continuity_residual_ratio": predicted_continuity_mse / max(target_continuity_mse, MIN_SCALE),
        "predicted_momentum_mse": predicted_momentum_mse,
        "target_momentum_mse": target_momentum_mse,
        "momentum_residual_ratio": predicted_momentum_mse / max(target_momentum_mse, MIN_SCALE),
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


@torch.inference_mode()
def export_field_examples(dataset, by_id, samples, checkpoint, device, output) -> None:
    """Export physical fields and their valid-fluid masks for result plotting."""
    model = load_model(checkpoint, device)
    arrays = {}
    for i, sample_id in enumerate(samples, start=1):
        image, _, fields = dataset[by_id[sample_id]]
        output_tensor = model(image.unsqueeze(0).to(device))[0].cpu().numpy()
        row = f"row{i}"
        arrays.update({
            f"{row}_sample_id": np.asarray(sample_id),
            f"{row}_geometry": np.asarray(infer_geometry(sample_id)),
            f"{row}_mask": fields["valid_mask"].numpy() > 0.5,
            f"{row}_target_pressure": fields["pressure"].numpy(),
            f"{row}_predicted_pressure": output_tensor[0] * PRESSURE_SCALE_PA + PRESSURE_REFERENCE_PA,
            f"{row}_target_speed": np.hypot(fields["velocity_x"].numpy(), fields["velocity_y"].numpy()),
            f"{row}_predicted_speed": np.hypot(output_tensor[1], output_tensor[2]) * VELOCITY_SCALE_M_S,
        })
    np.savez_compressed(output, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parents[2] / "data/synthetic"
    parser.add_argument("--labels-csv", type=Path, default=data / "labels.csv")
    parser.add_argument("--images-dir", type=Path, default=data / "images")
    parser.add_argument("--fields-dir", type=Path, required=True, help="Reference COMSOL NPZ directory.")
    parser.add_argument("--split-manifest", type=Path, default=data / "split_manifest.csv")
    parser.add_argument("--checkpoint", action="append", nargs=2, required=True, metavar=("SEED", "PATH"))
    parser.add_argument("--example-samples", nargs="+", help="Optional fixed-test IDs to export for field plots.")
    parser.add_argument("--example-seed", type=int, help="Checkpoint seed used to export field examples. Defaults to the first seed.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    checkpoints = {int(seed): Path(path) for seed, path in args.checkpoint}
    if len(checkpoints) != len(args.checkpoint):
        parser.error("Each checkpoint seed must be unique")
    example_seed = args.example_seed if args.example_seed is not None else next(iter(checkpoints))
    if args.example_samples and example_seed not in checkpoints:
        parser.error("Supply a checkpoint for --example-seed")
    device = choose_device(args.device)
    labels = pd.read_csv(args.labels_csv)
    _, _, indices = _manifest_split_indices(labels, args.split_manifest, 0.8, 0.1, 0.1)
    dataset = FlowFieldDataset(args.labels_csv, args.images_dir, args.fields_dir, require_all_fields=False)
    by_id = {sample: i for i, sample in enumerate(dataset.labels_frame["sample_id"])}
    test_ids = labels.iloc[indices]["sample_id"].tolist()
    if args.example_samples and (
        len(set(args.example_samples)) != len(args.example_samples) or not set(args.example_samples) <= set(test_ids)
    ):
        parser.error("Example IDs must be unique members of the fixed test split")
    missing = [sample for sample in test_ids if sample not in by_id]
    if missing:
        raise FileNotFoundError(f"Missing reference fields for test cases {missing[:5]}")
    subset = Subset(dataset, [by_id[sample] for sample in test_ids])
    reference, manifest = collect_reference_residual_floor(subset, test_ids, args.batch_size, device)
    rows = [
        evaluate_seed(seed, path, subset, args.batch_size, device, reference)
        for seed, path in checkpoints.items()
    ]
    results = pd.DataFrame(rows)
    metrics = results.drop(columns=["seed", "checkpoint", "model_sha256"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "field_metrics.csv", index=False)
    metrics.agg(["mean", "std"]).to_csv(args.output_dir / "field_summary.csv")
    pd.DataFrame(manifest).to_csv(args.output_dir / "test_samples.csv", index=False)
    if args.example_samples:
        export_field_examples(dataset, by_id, args.example_samples, checkpoints[example_seed],
                              device, args.output_dir / "field_examples.npz")


if __name__ == "__main__":
    main()

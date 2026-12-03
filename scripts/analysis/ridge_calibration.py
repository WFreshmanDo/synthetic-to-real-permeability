"""Run source-disjoint Ridge calibration, ablation, and nested learning curves."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate.evaluate_permeability import MODEL_KEYS, read_frozen_predictions, source_balanced_metrics

DC = "directional_critical_path_bottleneck_diameter_phys"
CONNECTED_POROSITY = "connected_porosity_lr"
PREDICTION = "prediction"
VARIANTS = {
    "prediction_only": (PREDICTION,),
    "porosity_only": (CONNECTED_POROSITY,),
    "critical_bottleneck_only": (DC,),
    "prediction_plus_porosity": (PREDICTION, CONNECTED_POROSITY),
    "prediction_plus_critical_bottleneck": (PREDICTION, DC),
    "prediction_plus_porosity_plus_critical_bottleneck": (PREDICTION, CONNECTED_POROSITY, DC),
}
CURVE_VARIANTS = {
    "prediction_only",
    "critical_bottleneck_only",
    "prediction_plus_critical_bottleneck",
}

@dataclass(frozen=True)
class RidgeTransferHead:
    coefficients: np.ndarray
    intercept: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    alpha: float


def _as_feature_matrix(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must be a 2D matrix.")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("features must have at least one row and one column.")
    if not np.all(np.isfinite(features)):
        raise ValueError("features contains non-finite values.")
    return features


def _as_target_vector(target: np.ndarray, expected_rows: int) -> np.ndarray:
    target = np.asarray(target, dtype=float).reshape(-1)
    if target.shape[0] != expected_rows:
        raise ValueError("target length must match feature rows.")
    if not np.all(np.isfinite(target)):
        raise ValueError("target contains non-finite values.")
    return target


def fit_ridge_transfer_head(
    features: np.ndarray,
    target: np.ndarray,
    alpha: float = 1.0,
) -> RidgeTransferHead:
    features = _as_feature_matrix(features)
    target = _as_target_vector(target, features.shape[0])
    feature_mean = features.mean(axis=0)
    feature_scale = features.std(axis=0)
    feature_scale = np.where(feature_scale < 1e-12, 1.0, feature_scale)
    standardized = (features - feature_mean) / feature_scale
    design = np.column_stack([standardized, np.ones(features.shape[0])])

    alpha = float(alpha)
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative.")
    if alpha == 0.0:
        solution = np.linalg.lstsq(design, target, rcond=None)[0]
    else:
        penalty = np.eye(design.shape[1], dtype=float) * alpha
        penalty[-1, -1] = 0.0
        solution = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return RidgeTransferHead(
        coefficients=solution[:-1],
        intercept=float(solution[-1]),
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        alpha=alpha,
    )


def apply_transfer_head(features: np.ndarray, head: RidgeTransferHead) -> np.ndarray:
    features = _as_feature_matrix(features)
    if features.shape[1] != head.coefficients.shape[0]:
        raise ValueError("features column count does not match the transfer head.")
    standardized = (features - head.feature_mean) / head.feature_scale
    return standardized @ head.coefficients + head.intercept


def split_plans(manifest: pd.DataFrame, frame: pd.DataFrame, seed: int):
    available = manifest.loc[manifest["split_seed"].eq(seed)]
    if available.empty:
        raise ValueError(f"No calibration plans for split seed {seed}.")
    sample_index = pd.Series(np.arange(len(frame)), index=frame["sample_id"])
    for repeat, plan in available.groupby("repeat", sort=True):
        plan = plan.sort_values("nested_rank")
        train = sample_index.loc[plan["sample_id"]].to_numpy(int)
        sources = frame.iloc[train]["source_sample_id"]
        if (
            len(train) != 50
            or plan["nested_rank"].tolist() != list(range(1, 51))
            or sources.nunique() != len(train)
            or not np.array_equal(sources.to_numpy(), plan["source_sample_id"].to_numpy())
        ):
            raise ValueError(f"Invalid source-disjoint plan for seed {seed}, repeat {repeat}.")
        # All directions from the selected 50 sources stay outside the holdout
        # for every nested budget. Each selected source supplies one direction.
        holdout = np.flatnonzero(~frame["source_sample_id"].isin(sources))
        if not len(holdout):
            raise ValueError(f"Empty holdout for seed {seed}, repeat {repeat}.")
        yield int(repeat), train, holdout


def evaluate(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    manifest: pd.DataFrame,
    training_seed: int,
    split_seed: int,
    shots: tuple[int, ...],
    alpha: float,
    include_ablation: bool,
) -> pd.DataFrame:
    targets = frame["log10_permeability_k"].to_numpy(float)
    sources = frame["source_sample_id"].to_numpy()
    rows = []
    for repeat, train, holdout in split_plans(manifest, frame, split_seed):
        for model_key in MODEL_KEYS:
            raw = predictions[f"{model_key}_log10_k"].to_numpy(float)
            if not np.isfinite(raw).all():
                raise ValueError(f"Nonfinite predictions for {model_key}.")
            features = {PREDICTION: raw, CONNECTED_POROSITY: frame[CONNECTED_POROSITY], DC: frame[DC]}
            valid = {"raw_prediction": raw[holdout]}
            for shot in (0, *shots):
                if shot:
                    valid = {}
                    for variant, names in VARIANTS.items():
                        if variant not in CURVE_VARIANTS and not (include_ablation and shot == 50):
                            continue
                        values = np.column_stack([features[name] for name in names])
                        fit_indices = train[:shot]
                        # Fit the 50-shot ablation in dataset order.
                        if include_ablation and shot == 50:
                            fit_indices = np.sort(fit_indices)
                        head = fit_ridge_transfer_head(values[fit_indices], targets[fit_indices], alpha)
                        valid[variant] = apply_transfer_head(values[holdout], head)
                for variant, predicted in valid.items():
                    metrics = source_balanced_metrics(targets[holdout], predicted, sources[holdout])
                    rows.append({
                        "training_seed": training_seed, "split_seed": split_seed, "repeat": repeat,
                        "shot": shot, "model_key": model_key, "variant_key": variant,
                        "holdout_cases": len(holdout),
                        **{f"source_balanced_{key}": value for key, value in metrics.items()},
                    })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    rock = Path(__file__).resolve().parents[2] / "data/real_rock"
    parser.add_argument("--predictions", nargs=2, action="append", required=True, metavar=("TRAINING_SEED", "CSV"))
    parser.add_argument("--protocol", choices=("shared-curve", "seedwise-ablation", "shared-ablation"), default="shared-curve")
    parser.add_argument("--labels-csv", type=Path, default=rock / "labels.csv")
    parser.add_argument("--descriptors-csv", type=Path, default=rock / "descriptors.csv")
    parser.add_argument("--plan-csv", type=Path, default=rock / "ridge_calibration_plan.csv")
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    labels = pd.read_csv(args.labels_csv)
    descriptors = pd.read_csv(args.descriptors_csv, usecols=["sample_id", CONNECTED_POROSITY, DC])
    frame = labels.merge(descriptors, on="sample_id", how="left", validate="one_to_one")
    if not np.isfinite(frame[[CONNECTED_POROSITY, DC, "log10_permeability_k"]].to_numpy()).all():
        raise ValueError("Missing calibration labels, connected porosity or critical-path descriptors.")
    plans = pd.read_csv(args.plan_csv)
    results = []
    seeds = set()
    curve = args.protocol == "shared-curve"
    for seed_text, path in args.predictions:
        seed = int(seed_text)
        if seed in seeds:
            parser.error(f"Duplicate training seed {seed}")
        seeds.add(seed)
        predictions = read_frozen_predictions(Path(path), labels)
        split_seed = seed if args.protocol == "seedwise-ablation" else 2026
        results.append(evaluate(frame, predictions, plans, seed, split_seed,
                                (5, 10, 20, 30, 40, 50) if curve else (50,),
                                args.ridge_alpha, include_ablation=not curve))
    detail = pd.concat(results, ignore_index=True)
    keys = ["training_seed", "model_key", "variant_key", "shot"]
    metric = "source_balanced_rmse_log10"
    seed = detail.groupby(keys, sort=True)[metric].agg(rmse_mean="mean", rmse_sd="std", n_repeats="size")
    summary = seed["rmse_mean"].groupby(level=keys[1:]).agg(rmse_mean="mean", seed_sd="std", n_seeds="size")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.output_dir / "calibration_repeats.csv", index=False)
    seed.to_csv(args.output_dir / "calibration_by_seed.csv")
    summary.to_csv(args.output_dir / "calibration_summary.csv")


if __name__ == "__main__":
    main()

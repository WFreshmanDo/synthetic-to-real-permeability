"""Measure structural domain shift on porosity-matched cases and analyze binned generalization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from modules.dataset_loader import _manifest_split_indices
from scripts.evaluate.evaluate_permeability import MODEL_LABELS, read_frozen_predictions

FEATURES = (
    {"key": "throat_diameter", "column": "throat_width_p50_um", "seed": 20262827},
    {"key": "directional_interface_density", "column": "interface_density_x", "seed": 20263836},
    {"key": "geometric_tortuosity", "column": "left_right_tortuosity_guarded", "seed": 20264845},
    {"key": "directional_connected_porosity", "column": "connected_porosity_lr", "seed": 20265854},
)
BIN_EDGES = [-np.inf, 0.151, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, np.inf]
BIN_KEYS = ["lt_0.151", "0.151_0.20", "0.20_0.25", "0.25_0.30", "0.30_0.35", "0.35_0.40", "0.40_0.45", "ge_0.45"]
BIN_LABELS = ["<0.151", "0.151–0.20", "0.20–0.25", "0.25–0.30", "0.30–0.35", "0.35–0.40", "0.40–0.45", "≥0.45"]
MODELS = tuple({"key": key, "label": label, "error": f"{key}_error"} for key, label in MODEL_LABELS.items())

POROSITY_MATCH_CALIPER = 0.005


def build_training_real_matching(
    train: pd.DataFrame, real: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Maximum-cardinality, minimum-total-|delta phi| one-to-one matching."""
    overlap_low = max(float(train["porosity"].min()), float(real["porosity_raw"].min()))
    overlap_high = min(float(train["porosity"].max()), float(real["porosity_raw"].max()))
    train_sorted = train.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
    real_sorted = (
        real.loc[real["porosity_raw"].between(overlap_low, overlap_high, inclusive="both")]
        .sort_values("sample_id", kind="mergesort")
        .reset_index(drop=True)
    )

    delta = np.abs(
        real_sorted["porosity_raw"].to_numpy(dtype=float)[:, None]
        - train_sorted["porosity"].to_numpy(dtype=float)[None, :]
    )
    feasible = delta <= POROSITY_MATCH_CALIPER + 1e-15
    n_real, n_train = delta.shape

    # Feasible edges cost |delta phi|. Dummy assignments cost 10, exceeding the
    # sum of every possible feasible distance, so cardinality is optimized before
    # total distance. Infeasible edges cost 1,000 and can never beat a dummy.
    # The tiny identifier-rank term only resolves exact numerical ties.
    tie = (
        np.arange(n_real, dtype=float)[:, None] * n_train
        + np.arange(n_train, dtype=float)[None, :]
    ) * 1e-14
    real_training_cost = np.where(feasible, delta + tie, 1_000.0)
    dummy_cost = np.full((n_real, n_real), 10.0, dtype=float)
    dummy_cost += np.arange(n_real, dtype=float)[None, :] * 1e-14
    row_indices, column_indices = linear_sum_assignment(
        np.concatenate([real_training_cost, dummy_cost], axis=1)
    )

    records: list[dict] = []
    for real_index, column_index in zip(row_indices, column_indices):
        if column_index >= n_train or not feasible[real_index, column_index]:
            continue
        real_row = real_sorted.iloc[int(real_index)]
        train_row = train_sorted.iloc[int(column_index)]
        record = {
            "training_sample_id": str(train_row["sample_id"]),
            "real_sample_id": str(real_row["sample_id"]),
            "real_source_rock_id": str(real_row["source_sample_id"]),
            "training_total_porosity": float(train_row["porosity"]),
            "real_source_image_porosity_raw": float(real_row["porosity_raw"]),
            "real_computation_mask_porosity_comp": float(real_row["porosity_comp"]),
            "abs_delta_total_porosity": float(delta[real_index, column_index]),
        }
        for feature in FEATURES:
            key = feature["key"]
            column = feature["column"]
            training_value = float(train_row[column])
            real_value = float(real_row[column])
            record[f"training_{key}"] = training_value
            record[f"real_{key}"] = real_value
            record[f"paired_difference_real_minus_training_{key}"] = (
                real_value - training_value
            )
        records.append(record)

    matched = (
        pd.DataFrame(records)
        .sort_values(["real_source_rock_id", "real_sample_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    matched.insert(0, "match_pair_id", np.arange(1, len(matched) + 1))

    audit = {
        "comparison": "1,600 synthetic training cases versus external real-rock directional cases",
        "overlap_porosity_low": overlap_low,
        "overlap_porosity_high": overlap_high,
        "training_cases_available": int(len(train_sorted)),
        "eligible_real_directional_conditions": int(len(real_sorted)),
        "eligible_real_source_rocks": int(real_sorted["source_sample_id"].nunique()),
        "real_directional_conditions_outside_overlap": int(len(real) - len(real_sorted)),
        "matched_pairs": int(len(matched)),
        "matched_training_cases": int(matched["training_sample_id"].nunique()),
        "matched_real_source_rocks": int(matched["real_source_rock_id"].nunique()),
        "unmatched_eligible_real_conditions": int(len(real_sorted) - len(matched)),
        "real_matching_variable": "source-image total porosity phi_raw",
        "training_matching_variable": "synthetic-mask total porosity phi_total",
        "caliper_abs_delta_total_porosity": POROSITY_MATCH_CALIPER,
        "mean_abs_delta_total_porosity": float(matched["abs_delta_total_porosity"].mean()),
        "median_abs_delta_total_porosity": float(matched["abs_delta_total_porosity"].median()),
        "p95_abs_delta_total_porosity": float(matched["abs_delta_total_porosity"].quantile(0.95)),
        "max_abs_delta_total_porosity": float(matched["abs_delta_total_porosity"].max()),
        "algorithm": (
            "deterministic maximum-cardinality, minimum-total-absolute-porosity-difference "
            "one-to-one matching without replacement; identifier-ranked tie breaking"
        ),
        "independent_real_unit": "source rock",
    }
    return matched, audit


BOOTSTRAP_RESAMPLES = 10_000


BOOTSTRAP_SEED = 20260827


def cluster_metric_bootstrap(
    subset: pd.DataFrame, seed: int
) -> dict[str, dict[str, tuple[float, float]]]:
    sources = subset["source_sample_id"].drop_duplicates().tolist()
    n_sources = len(sources)
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = rng.multinomial(
        n_sources,
        np.full(n_sources, 1.0 / n_sources),
        size=BOOTSTRAP_RESAMPLES,
    )
    output: dict[str, dict[str, tuple[float, float]]] = {}
    for model in MODELS:
        source_mean = np.array(
            [
                subset.loc[subset["source_sample_id"] == source, model["error"]].mean()
                for source in sources
            ],
            dtype=float,
        )
        source_mse = np.array(
            [
                np.square(
                    subset.loc[subset["source_sample_id"] == source, model["error"]].to_numpy(
                        dtype=float
                    )
                ).mean()
                for source in sources
            ],
            dtype=float,
        )
        boot_bias = (counts @ source_mean) / n_sources
        boot_rmse = np.sqrt((counts @ source_mse) / n_sources)
        output[model["key"]] = {
            "bias": tuple(np.quantile(boot_bias, [0.025, 0.975]).astype(float)),
            "rmse": tuple(np.quantile(boot_rmse, [0.025, 0.975]).astype(float)),
        }
    return output


def prepare_panel_b(real: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for bin_index, (bin_key, bin_label) in enumerate(zip(BIN_KEYS, BIN_LABELS)):
        subset = real.loc[real["porosity_bin"] == bin_key]
        n_conditions = int(len(subset))
        n_sources = int(subset["source_sample_id"].nunique())
        if not n_sources:
            continue
        ci = cluster_metric_bootstrap(subset, BOOTSTRAP_SEED + bin_index)
        for model in MODELS:
            source_moments = (
                subset.assign(_squared_error=np.square(subset[model["error"]]))
                .groupby("source_sample_id", as_index=False)
                .agg(
                    source_mean_error=(model["error"], "mean"),
                    source_mean_squared_error=("_squared_error", "mean"),
                )
            )
            rmse = float(np.sqrt(source_moments["source_mean_squared_error"].mean()))
            bias = float(source_moments["source_mean_error"].mean())
            rows.append(
                {
                    "bin_order": bin_index,
                    "porosity_bin": bin_key,
                    "porosity_bin_label": bin_label,
                    "n_directional_conditions": n_conditions,
                    "n_source_rocks": n_sources,
                    "model_key": model["key"],
                    "model": model["label"],
                    "source_equal_RMSE_dex": rmse,
                    "rmse_ci_low": ci[model["key"]]["rmse"][0],
                    "rmse_ci_high": ci[model["key"]]["rmse"][1],
                    "source_equal_bias_prediction_minus_reference_dex": bias,
                    "bias_ci_low": ci[model["key"]]["bias"][0],
                    "bias_ci_high": ci[model["key"]]["bias"][1],
                }
            )
    return pd.DataFrame(rows)


def structural_shift(training: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURES:
        key = feature["key"]
        difference = matched.groupby("real_source_rock_id", sort=True)[
            f"paired_difference_real_minus_training_{key}"
        ].mean().to_numpy()
        scale = float(training[feature["column"]].std(ddof=0))
        if scale <= 0 or not np.isfinite(scale) or not np.isfinite(difference).all():
            raise ValueError(f"Invalid descriptor values for {key}.")
        rng = np.random.Generator(np.random.PCG64(feature["seed"]))
        counts = rng.multinomial(
            len(difference), np.full(len(difference), 1.0 / len(difference)), size=BOOTSTRAP_RESAMPLES
        )
        distribution = counts @ difference / len(difference) / scale
        low, high = np.quantile(distribution, [0.025, 0.975])
        rows.append({
            "feature": key, "descriptor_column": feature["column"],
            "standardized_source_equal_paired_mean_shift": difference.mean() / scale,
            "ci95_low": low, "ci95_high": high, "training_sd": scale,
            "n_matched_pairs": len(matched), "n_real_source_rocks": len(difference),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--predictions", type=Path, nargs="+", help="One real-rock prediction CSV per training seed.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    syn = args.data_dir / "synthetic"
    rock = args.data_dir / "real_rock"
    labels = pd.read_csv(syn / "labels.csv", float_precision="round_trip")
    indices, _, _ = _manifest_split_indices(labels, syn / "split_manifest.csv", 0.8, 0.1, 0.1)
    train = labels.iloc[indices].merge(
        pd.read_csv(syn / "descriptors.csv", float_precision="round_trip"),
        on="sample_id", how="left", validate="one_to_one",
    )
    real_labels = pd.read_csv(rock / "labels.csv", float_precision="round_trip")
    real = real_labels.merge(
        pd.read_csv(rock / "descriptors.csv", float_precision="round_trip"),
        on="sample_id", how="left", validate="one_to_one",
    ).rename(columns={"source_image_porosity": "porosity_raw", "porosity": "porosity_comp"})
    pairs, audit = build_training_real_matching(train, real)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = pairs.merge(train[["sample_id", "log10_permeability_k"]].rename(columns={
        "sample_id": "training_sample_id", "log10_permeability_k": "training_log10_k"
    }), on="training_sample_id", validate="one_to_one").merge(
        real[["sample_id", "log10_permeability_k"]].rename(columns={
            "sample_id": "real_sample_id", "log10_permeability_k": "real_log10_k"
        }), on="real_sample_id", validate="one_to_one",
    )
    pairs.to_csv(args.output_dir / "porosity_matched_pairs.csv", index=False)
    structural_shift(train, pairs).to_csv(args.output_dir / "structural_shift.csv", index=False)
    (args.output_dir / "matching_summary.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    pooled = []
    for low, high in ((0.151, 0.20), (0.20, 0.25)):
        for domain, frame, column in (("Synthetic training", train, "porosity"), ("Real rock", real, "porosity_raw")):
            part = frame.loc[frame[column].between(low, high, inclusive="left")]
            values = part["log10_permeability_k"]
            pooled.append({
                "porosity_low": low, "porosity_high": high, "domain": domain,
                "n_directional_conditions": len(part),
                "n_source_rocks": part["source_sample_id"].nunique() if domain == "Real rock" else 0,
                "median_log10_k": values.median(), "sd_log10_k": values.std(),
                "min_log10_k": values.min(), "max_log10_k": values.max(),
            })
    pd.DataFrame(pooled).to_csv(args.output_dir / "reference_by_porosity.csv", index=False)

    if args.predictions:
        predictions = [read_frozen_predictions(path, real_labels) for path in args.predictions]
        for model in MODELS:
            column = f"{model['key']}_log10_k"
            values = np.stack([p[column].to_numpy(float) for p in predictions])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite predictions in {column}.")
            real[model["error"]] = values.mean(axis=0) - real["log10_permeability_k"]
        real["porosity_bin"] = pd.cut(real["porosity_raw"], bins=BIN_EDGES, labels=BIN_KEYS, right=False)
        residual_columns = [model["error"] for model in MODELS]
        real[["sample_id", "source_sample_id", "porosity_raw", "porosity_bin", *residual_columns]].to_csv(
            args.output_dir / "zero_shot_residuals.csv", index=False
        )
        prepare_panel_b(real).to_csv(args.output_dir / "zero_shot_porosity_bins.csv", index=False)


if __name__ == "__main__":
    main()

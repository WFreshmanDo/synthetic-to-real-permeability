"""Summarize and plot synthetic tests and real-rock zero-shot results (Figs. 9, 11, 12 and Tables 1, 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from modules.dataset_loader import _manifest_split_indices
from scripts.evaluate.evaluate_permeability import (
    load_label_frame,
    read_frozen_predictions,
    regression_metrics,
    source_balanced_metrics,
)
from scripts.plot._style import DATA, GEOMETRIES, MODELS, parser_for, plt, save


def seed_results(labels: pd.DataFrame, prediction_files, real: bool):
    target = labels["log10_permeability_k"].to_numpy(dtype=float)
    if not real:
        # The synthetic evaluator returns the targets at PyTorch float32 precision.
        target = target.astype(np.float32).astype(float)
    cases = labels[["sample_id", "source_sample_id" if real else "method"]].copy()
    cases["reference_log10_k"] = target
    metrics, observations = [], []
    seeds = set()
    for seed_text, filename in prediction_files:
        seed = int(seed_text)
        if seed in seeds:
            raise ValueError(f"Duplicate training seed {seed}.")
        seeds.add(seed)
        frozen = read_frozen_predictions(Path(filename), labels)
        for model in MODELS:
            predicted = frozen[f"{model}_log10_k"].to_numpy(dtype=float)
            if not np.isfinite(predicted).all():
                raise ValueError(f"Nonfinite {model} predictions in {filename}.")
            values = (
                source_balanced_metrics(target, predicted, labels["source_sample_id"].to_numpy())
                if real else regression_metrics(target, predicted)
            )
            metrics.append({"model_key": model, "seed": seed, **values})
            observations.append(cases.assign(
                model_key=model, seed=seed, prediction_log10_k=predicted,
                absolute_error_dex=np.abs(predicted - target),
            ))
    return pd.DataFrame(metrics), pd.concat(observations, ignore_index=True)


def plot_accuracy(cases, metrics, args, stem):
    limits = [
        min(cases["reference_log10_k"].min(), cases["prediction_mean"].min()),
        max(cases["reference_log10_k"].max(), cases["prediction_mean"].max()),
    ]
    padding = max(0.07, 0.04 * (limits[1] - limits[0]))
    limits = (limits[0] - padding, limits[1] + padding)
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.75), sharex=True, sharey=True, layout="constrained")
    for ax, (model, (label, color, marker)) in zip(axes, MODELS.items(), strict=True):
        group = cases.loc[cases["model_key"].eq(model)]
        ax.plot(limits, limits, color="#9b9b9b", ls="--", lw=0.8, zorder=0)
        ax.scatter(group["reference_log10_k"], group["prediction_mean"], s=11, marker=marker,
                   c=color, alpha=0.60, linewidths=0, rasterized=True)
        ax.set(xlim=limits, ylim=limits, title=label)
    fig.supxlabel(r"Reference $\log_{10} k$ ($k$ in m$^2$)")
    fig.supylabel(r"Seed-mean prediction")
    save(fig, args, f"{stem}_predictions")

    fig, ax = plt.subplots(figsize=(4.8, 3.1), layout="constrained")
    wide = metrics.pivot(index="seed", columns="model_key", values="rmse_log10")[list(MODELS)]
    for row in wide.to_numpy():
        ax.plot(range(len(MODELS)), row, color="#b7b7b7", lw=0.7, zorder=1)
    for i, (key, (_, color, marker)) in enumerate(MODELS.items()):
        values = wide[key]
        ax.scatter(np.full(len(values), i), values, marker=marker, facecolors="white", edgecolors=color, s=20, zorder=2)
        ax.errorbar(i, values.mean(), yerr=values.std() if len(values) > 1 else None,
                    fmt=marker, color=color, capsize=3, zorder=3)
    ax.set_xticks(range(len(MODELS)), [value[0] for value in MODELS.values()])
    ax.set_ylabel("Source-equal RMSE (dex)" if args.domain == "real-rock" else "Test RMSE (dex)")
    fig.suptitle("Training seeds and mean ± SD", fontsize=8)
    save(fig, args, f"{stem}_rmse")


def geometry_results(observations, cases, args):
    per_seed = (
        observations.assign(error_squared=(observations["prediction_log10_k"] - observations["reference_log10_k"])**2)
        .groupby(["model_key", "seed", "method"], sort=False)
        .agg(n_cases=("sample_id", "size"), mse=("error_squared", "mean"), mae_dex=("absolute_error_dex", "mean"))
        .reset_index()
    )
    per_seed["rmse_dex"] = np.sqrt(per_seed.pop("mse"))
    per_seed.to_csv(args.output_dir / "geometry_metrics_by_seed.csv", index=False)
    wide = cases.pivot(index=["sample_id", "method"], columns="model_key", values="mean_absolute_error")
    keys = tuple(MODELS)
    paired = pd.concat([
        (wide[left] - wide[right]).rename("delta_absolute_error_dex").reset_index().assign(
            comparison=f"{left}_to_{right}"
        ) for left, right in zip(keys[:-1], keys[1:], strict=True)
    ], ignore_index=True)
    paired["improved"] = paired["delta_absolute_error_dex"] > 0
    paired.to_csv(args.output_dir / "geometry_paired_errors.csv", index=False)
    paired.groupby(["comparison", "method"], sort=False).agg(
        mean_delta_dex=("delta_absolute_error_dex", "mean"),
        median_delta_dex=("delta_absolute_error_dex", "median"),
        improved_fraction=("improved", "mean"), n_cases=("improved", "size"),
    ).to_csv(args.output_dir / "geometry_paired_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, layout="constrained")
    transitions = ("Image-only to structure-informed", "Structure-informed to PRF-CNN")
    for ax, (_, group), caption in zip(axes, paired.groupby("comparison", sort=False), transitions, strict=True):
        values = [group.loc[group["method"].eq(key), "delta_absolute_error_dex"] for key in GEOMETRIES]
        boxes = ax.boxplot(values, patch_artist=True, widths=0.48)
        for patch, (_, color, _) in zip(boxes["boxes"], GEOMETRIES.values(), strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        ax.axhline(0, color="#777777", ls="--", lw=0.75)
        ax.set_xticks(range(1, len(GEOMETRIES) + 1), [value[0] for value in GEOMETRIES.values()])
        ax.set_title(caption, fontsize=8)
    fig.supylabel("Paired reduction in mean absolute error (dex)")
    save(fig, args, "geometry_paired_error")


def plot_cost(metrics, args):
    timing = pd.read_csv(args.timing_csv, usecols=["model_key", "seed", "training_time_seconds"])
    keys = ["model_key", "seed"]
    matched = metrics.merge(timing, on=keys, how="left", validate="one_to_one")
    seconds = matched["training_time_seconds"].to_numpy()
    if not np.isfinite(seconds).all() or (seconds <= 0).any():
        raise ValueError("A positive training duration is required for each plotted model and seed.")
    matched["training_time_minutes"] = seconds / 60
    matched.to_csv(args.output_dir / "accuracy_and_training_cost.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.4, 3.1), layout="constrained")
    for key, (label, color, marker) in MODELS.items():
        group = matched.loc[matched["model_key"].eq(key)]
        ax.scatter(group["training_time_minutes"], group["rmse_log10"], c=color, marker=marker, label=label)
    ax.set(xlabel="Training time (min)", ylabel="Synthetic test RMSE (dex)", xscale="log")
    ax.legend(loc="best")
    save(fig, args, "accuracy_and_training_cost")


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--domain", choices=("synthetic", "real-rock"), required=True)
    parser.add_argument("--predictions", action="append", nargs=2, required=True, metavar=("SEED", "CSV"),
                        help="Repeat for each prediction CSV from evaluate_permeability.")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--timing-csv", type=Path,
                        help="Optional synthetic table with model_key, seed, and training_time_seconds.")
    args = parser.parse_args()
    real = args.domain == "real-rock"
    labels = load_label_frame(args.data_dir / ("real_rock" if real else "synthetic") / "labels.csv")
    if not real:
        _, _, indices = _manifest_split_indices(
            labels, args.data_dir / "synthetic/split_manifest.csv", 0.8, 0.1, 0.1
        )
        labels = labels.iloc[indices].reset_index(drop=True)
    elif args.timing_csv:
        parser.error("--timing-csv is for the synthetic benchmark")
    metrics, observations = seed_results(labels, args.predictions, real)
    cases = observations.groupby(
        ["model_key", "sample_id", "source_sample_id" if real else "method", "reference_log10_k"], sort=False
    ).agg(
        prediction_mean=("prediction_log10_k", "mean"),
        prediction_sd=("prediction_log10_k", "std"),
        mean_absolute_error=("absolute_error_dex", "mean"),
        n_seeds=("seed", "size"),
    ).reset_index()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "real_rock" if real else "synthetic_test"
    metrics.to_csv(args.output_dir / f"{stem}_metrics_by_seed.csv", index=False)
    columns = ["rmse_log10", "r2_log10", "bias_log10_pred_minus_true",
               "within_0_20dex" if real else "within_0_10dex"]
    grouped = metrics.groupby("model_key", sort=False)
    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{'sd' if statistic == 'std' else statistic}" for metric, statistic in summary]
    summary["n_seeds"] = grouped["seed"].size()
    summary.to_csv(args.output_dir / f"{stem}_summary.csv")
    cases.to_csv(args.output_dir / f"{stem}_case_summary.csv", index=False)
    plot_accuracy(cases, metrics, args, stem)
    if not real:
        geometry_results(observations, cases, args)
    if args.timing_csv:
        plot_cost(metrics, args)


if __name__ == "__main__":
    main()

"""Plot Ridge calibration ablations and learning curves (Figs. 15 and 16)."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.plot._style import MODELS, parser_for, plt, save

RMSE = "source_balanced_rmse_log10"
R2 = "source_balanced_r2_log10"
DC_ONLY = "critical_bottleneck_only"
VARIANTS = {
    "raw_prediction": "Zero-shot",
    "prediction_only": "Prediction-\nonly",
    "prediction_plus_porosity": "Pred. +\n" + r"$\phi_{\mathrm{conn}}$",
    "prediction_plus_critical_bottleneck": "Pred. +\n" + r"$d_c$",
    "prediction_plus_porosity_plus_critical_bottleneck": "Pred. +\n" + r"$\phi_{\mathrm{conn}} + d_c$",
}
CURVE = {
    "prediction_only": ("Prediction-only", "#667085", "o", "white"),
    "prediction_plus_critical_bottleneck": (r"Prediction + $d_c$", "#176D73", "D", "#E3F0EE"),
}


def summarize(details: pd.DataFrame, kind: str):
    dimensions = ["training_seed", "split_seed", "repeat", "shot", "model_key", "variant_key"]
    if details.duplicated(dimensions).any() or not np.isfinite(details[[RMSE, R2]].to_numpy()).all():
        raise ValueError("Expected unique calibration records with finite metrics.")
    plans = details[["training_seed", "split_seed"]].drop_duplicates()
    if plans["training_seed"].duplicated().any():
        raise ValueError("Use one split protocol for each training seed.")
    shared = plans["split_seed"].nunique() == 1
    if kind == "learning" and not shared:
        raise ValueError("The learning curve requires shared splits across training seeds.")
    expected = set(MODELS)
    if set(details["model_key"]) != expected:
        raise ValueError("All three CNNs are required in the calibration table.")
    if kind == "ablation":
        details = details.loc[
            (details["shot"].eq(50) & details["variant_key"].isin([*VARIANTS, DC_ONLY]))
            | (details["shot"].eq(0) & details["variant_key"].eq("raw_prediction"))
        ]
    else:
        details = details.loc[details["shot"].gt(0) & details["variant_key"].isin([*CURVE, DC_ONLY])]

    model_rows = details.loc[details["variant_key"].ne(DC_ONLY)]
    keys = ["model_key", "variant_key", "shot"]
    seed = model_rows.groupby(["training_seed", *keys], sort=False).agg(
        rmse=(RMSE, "mean"), r2=(R2, "mean"), n_splits=("repeat", "size")
    ).reset_index()
    required = list(VARIANTS) if kind == "ablation" else list(CURVE)
    groups = seed.groupby(["training_seed", "model_key"], sort=False)["variant_key"].agg(set)
    if len(groups) != len(plans) * len(MODELS) or any(group != set(required) for group in groups):
        raise ValueError(f"Incomplete {kind} variants. Use the matching Ridge calibration protocol.")
    cmp = model_rows.groupby(["training_seed", *keys], sort=False)["repeat"].agg(frozenset)
    for _, group in cmp.reset_index().groupby("training_seed", sort=False):
        if len(set(group["repeat"])) != 1:
            raise ValueError("Calibration comparisons must use the same repeats within a training seed.")
    if shared and len(set(cmp)) != 1:
        raise ValueError("Shared calibration requires the same repeats across training seeds.")
    model = seed.groupby(keys, sort=False).agg(
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"), n_seeds=("training_seed", "size"),
    ).reset_index()

    dc = details.loc[details["variant_key"].eq(DC_ONLY)]
    dc_keys = ["split_seed", "repeat", "shot"]
    observed = dc.groupby(dc_keys, sort=False)[[RMSE, R2]].agg(["min", "max"])
    if dc.empty or any((observed[(metric, "max")] - observed[(metric, "min")] > 1e-12).any()
                       for metric in (RMSE, R2)):
        raise ValueError("The critical-diameter-only results must depend only on the split and shot.")
    dc = dc.drop_duplicates(dc_keys)
    dc_summary = dc.groupby("shot", sort=True).agg(
        rmse_mean=(RMSE, "mean"), rmse_split_sd=(RMSE, "std"),
        r2_mean=(R2, "mean"), r2_split_sd=(R2, "std"), n_splits=("repeat", "size"),
    ).reset_index()
    if kind == "learning":
        shots = set(dc_summary["shot"])
        if any(set(group["shot"]) != shots for _, group in seed.groupby(["training_seed", "model_key", "variant_key"])):
            raise ValueError("Learning-curve checkpoints must share the same shot budgets.")
    return seed, model, dc_summary, shared


def plot_ablation(summary, reference, shared, args):
    keys = list(VARIANTS)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    for ax, metric, ylabel in zip(axes, ["rmse", "r2"], ["Source-equal RMSE (dex)", "Source-equal R²"], strict=True):
        for offset, (key, (label, color, marker)) in zip((-0.16, 0, 0.16), MODELS.items(), strict=True):
            table = summary.loc[summary["model_key"].eq(key)].set_index("variant_key").loc[keys]
            ax.errorbar(x + offset, table[f"{metric}_mean"], yerr=table[f"{metric}_sd"].fillna(0),
                        color=color, fmt=marker, capsize=2, ms=4, label=label)
        ax.axhline(reference.iloc[0][f"{metric}_mean"], color="#737373", lw=0.8, ls="--")
        ax.set_xticks(x, list(VARIANTS.values()))
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, fontsize=8)
    fig.supxlabel(("Shared" if shared else "Seed-specific")
                  + r" 50-shot splits. Bars are seed SD. Dashed line shows $d_c$ only.", fontsize=7.5)
    save(fig, args, "calibration_ablation")


def plot_learning(summary, reference, args):
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.9), sharey=True, layout="constrained")
    for ax, (model, (label, _, _)) in zip(axes, MODELS.items(), strict=True):
        for variant, (name, color, marker, face) in CURVE.items():
            group = summary.loc[summary["model_key"].eq(model) & summary["variant_key"].eq(variant)].sort_values("shot")
            ax.errorbar(group["shot"], group["rmse_mean"], yerr=group["rmse_sd"].fillna(0),
                        color=color, marker=marker, markerfacecolor=face, lw=1, ms=3,
                        capsize=2 if variant == "prediction_only" else 0, label=name)
        ax.plot(reference["shot"], reference["rmse_mean"], color="#C28A3D", marker="s",
                markerfacecolor="#F3DFC0", lw=1, ms=3, label=r"$d_c$ only")
        ax.set(title=label, xticks=reference["shot"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, fontsize=8)
    fig.supylabel("Source-equal RMSE (dex)")
    fig.supxlabel("Calibration source rocks (shared splits, error bars show seed SD)")
    save(fig, args, "calibration_learning_curve")


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--kind", choices=("ablation", "learning"), required=True)
    parser.add_argument("--repeats-csv", type=Path, required=True,
                        help="calibration_repeats.csv from ridge_calibration.")
    args = parser.parse_args()
    seed, model, reference, shared = summarize(pd.read_csv(args.repeats_csv), args.kind)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed.to_csv(args.output_dir / f"{args.kind}_by_seed.csv", index=False)
    model.to_csv(args.output_dir / f"{args.kind}_summary.csv", index=False)
    reference.to_csv(args.output_dir / f"{args.kind}_critical_diameter_only.csv", index=False)
    if args.kind == "ablation":
        plot_ablation(model, reference, shared, args)
    else:
        plot_learning(model, reference, args)


if __name__ == "__main__":
    main()

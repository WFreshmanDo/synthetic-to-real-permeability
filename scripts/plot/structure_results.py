"""Plot dataset characteristics, descriptor correlations, and structural domain shift."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from scripts.plot._style import DATA, GEOMETRIES, MODELS, parser_for, plt, save

DESCRIPTORS = {
    "porosity": "Total porosity",
    "Dp_mean": "Mean pore diameter",
    "Dp_50": "Median pore diameter",
    "Dp_90": "90th-percentile pore diameter",
    "Dt_mean": "Mean equivalent throat diameter",
    "Dt_50": "Median equivalent throat diameter",
    "Dt_90": "90th-percentile equivalent throat diameter",
    "I_total": "Total interface density",
    "I_x": "Flow-aligned interface density",
    "I_y": "Transverse interface density",
    "tau_LR": "Guarded left–right tortuosity",
    "tau_TB": "Guarded top–bottom tortuosity",
    "phi_LR": "Left–right connected porosity",
}
SHIFTS = {
    "throat_diameter": "Median equivalent throat diameter",
    "directional_interface_density": "Flow-aligned interface density",
    "geometric_tortuosity": "Guarded flow-direction tortuosity",
    "directional_connected_porosity": "Directional connected porosity",
}


def plot_dataset(labels, args):
    if not np.isfinite(labels[["porosity", "permeability_k"]].to_numpy()).all() or (labels.permeability_k <= 0).any():
        raise ValueError("Dataset scatter requires finite porosity and positive permeability.")
    grouped = labels.groupby("method", sort=False)
    stats = grouped.agg(
        n_cases=("sample_id", "size"), min_porosity=("porosity", "min"), max_porosity=("porosity", "max"),
        min_permeability_m2=("permeability_k", "min"), max_permeability_m2=("permeability_k", "max"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output_dir / "synthetic_dataset_summary.csv")
    if not set(labels["method"]).issubset(GEOMETRIES):
        raise ValueError("Unexpected geometry method in the labels table.")
    fig, ax = plt.subplots(figsize=(5.1, 3.5), layout="constrained")
    for key, (title, color, marker) in GEOMETRIES.items():
        data = labels.loc[labels["method"].eq(key)]
        ax.scatter(data["porosity"], data["permeability_k"], c=color, marker=marker,
                   s=10, alpha=0.50, linewidths=0, label=f"{title} (n={len(data):,})", rasterized=True)
    ax.set(xlabel="Total porosity", ylabel=r"Equivalent permeability (m$^2$)", yscale="log")
    ax.legend(loc="lower right")
    save(fig, args, "synthetic_porosity_and_permeability")


def plot_correlations(path, partial, args):
    column = "partial_spearman_rho" if partial else "spearman_rho"
    table = pd.read_csv(path).pivot(index="feature", columns="scope", values=column)
    scopes = ["pooled", *GEOMETRIES]
    features = [feature for feature in DESCRIPTORS if feature in table.index]
    if set(features) != set(table.index) or not set(scopes).issubset(table.columns):
        raise ValueError("Unexpected descriptor or scope in the correlation table.")
    values = table.loc[features, scopes].to_numpy()
    if np.nanmax(np.abs(values)) > 1 + 1e-12:
        raise ValueError("Rank correlations must be between −1 and 1.")
    fig, ax = plt.subplots(figsize=(5.8, 4.25), layout="constrained")
    cmap = plt.colormaps["RdBu_r"].with_extremes(bad="#e3e3e3")
    image = ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto")
    ax.set_xticks(range(len(scopes)), ["Pooled", *[value[0] for value in GEOMETRIES.values()]])
    ax.set_yticks(range(len(features)), [DESCRIPTORS[key] for key in features])
    ax.tick_params(length=0)
    for (i, j), value in np.ndenumerate(values):
        text = f"{value:.2f}" if np.isfinite(value) else "NE"
        color = "white" if np.isfinite(value) and abs(value) > 0.69 else "#262626"
        ax.text(j, i, text, color=color, ha="center", va="center", fontsize=7)
    label = "Partial Spearman ρ (controlling for porosity)" if partial else "Spearman ρ"
    fig.colorbar(image, ax=ax, label=label, shrink=0.85)
    fig.suptitle("Fixed synthetic training split. NE indicates a non-estimable coefficient.", fontsize=8)
    save(fig, args, "partial_spearman" if partial else "spearman")


def plot_interface_density_residuals(path, args):
    table = pd.read_csv(path)
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.65), sharex=True, sharey=True, layout="constrained")
    for ax, method in zip(axes, ("circle", "curved_voronoi", "voronoi"), strict=True):
        title, color, marker = GEOMETRIES[method]
        group = table.loc[table.method.eq(method)]
        if group.empty:
            raise ValueError(f"Missing rank residuals for {method}.")
        x = group.I_x_rank_residual_z.to_numpy()
        y = group.target_rank_residual_z.to_numpy()
        rho = group.partial_spearman_rho.iloc[0]
        if np.isfinite(rho):
            ax.scatter(x, y, s=8, alpha=0.45, color=color, marker=marker, linewidths=0, rasterized=True)
            endpoints = np.array([x.min(), x.max()])
            ax.plot(endpoints, np.polyval(np.polyfit(x, y, 1), endpoints), color=color)
            ax.text(0.05, 0.93, rf"$\rho$ = {rho:.2f}", transform=ax.transAxes, va="top")
        else:
            ax.text(0.5, 0.5, "Non-estimable", transform=ax.transAxes, ha="center")
        ax.set_title(f"{title} (n={len(group):,})")
    fig.supxlabel("Flow-aligned interface density rank residual (z)")
    fig.supylabel("Log permeability rank residual (z)")
    save(fig, args, "interface_density_rank_residuals")


def plot_shift(path, args):
    data = pd.read_csv(path).set_index("feature", verify_integrity=True).loc[list(SHIFTS)]
    fig, ax = plt.subplots(figsize=(5.7, 2.55), layout="constrained")
    y = np.arange(len(data))
    center = data["standardized_source_equal_paired_mean_shift"].to_numpy()
    ax.hlines(y, data["ci95_low"], data["ci95_high"], color="#4c72a0")
    ax.scatter(center, y, color="#4c72a0", s=23, zorder=3)
    ax.axvline(0, color="#999999", ls="--", lw=0.75)
    ax.set_yticks(y, list(SHIFTS.values()))
    ax.invert_yaxis()
    ax.set_xlabel("Real rock minus matched synthetic (training SD)")
    n = int(data["n_matched_pairs"].iloc[0])
    sources = int(data["n_real_source_rocks"].iloc[0])
    ax.set_title(f"{n} pairs from {sources} rocks. Bars show 95% source-cluster bootstrap intervals.", fontsize=8)
    save(fig, args, "porosity_matched_structural_shift")


def plot_binned_errors(path, args):
    data = pd.read_csv(path)
    order = data[["bin_order", "porosity_bin_label", "n_source_rocks"]].drop_duplicates().sort_values("bin_order")
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.4), sharex=True, layout="constrained")
    for ax, (point, low, high, ylab) in zip(axes, [
        ("source_equal_RMSE_dex", "rmse_ci_low", "rmse_ci_high", "Source-equal RMSE (dex)"),
        ("source_equal_bias_prediction_minus_reference_dex", "bias_ci_low", "bias_ci_high", "Source-equal bias (dex)"),
    ], strict=True):
        for shift, (key, (label, color, marker)) in zip((-0.18, 0, 0.18), MODELS.items(), strict=True):
            table = data.loc[data["model_key"].eq(key)]
            x = table["bin_order"].to_numpy() + shift
            ax.vlines(x, table[low], table[high], color=color, linewidth=0.85)
            ax.scatter(x, table[point], c=color, marker=marker, s=17, label=label)
        ax.set_ylabel(ylab)
    axes[-1].axhline(0, color="#999999", ls="--", lw=0.75, zorder=0)
    axes[-1].set_xticks(order["bin_order"],
                       [f"{label}\n(n={n})" for label, n in zip(order["porosity_bin_label"], order["n_source_rocks"])])
    axes[-1].set_xlabel("Source-image total porosity (n = source rocks)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, title="95% source-cluster bootstrap intervals",
               title_fontsize=8)
    save(fig, args, "porosity_conditioned_errors")


def plot_reference_intervals(path, args):
    data = pd.read_csv(path)
    domains = {"Synthetic training": "#4c72a0", "Real rock": "#bb6951"}
    bounds = list(data[["porosity_low", "porosity_high"]].drop_duplicates().itertuples(index=False, name=None))
    fig, ax = plt.subplots(figsize=(4.7, 3.05), layout="constrained")
    for offset, (domain, color) in zip((-0.12, 0.12), domains.items(), strict=True):
        rows = data.loc[data["domain"].eq(domain)].set_index(["porosity_low", "porosity_high"]).loc[bounds]
        positions = np.arange(len(rows)) + offset
        ax.vlines(positions, rows["min_log10_k"], rows["max_log10_k"], color=color, lw=1)
        ax.scatter(positions, rows["median_log10_k"], c=color, s=20, label=domain)
    ax.set_xticks(range(len(bounds)), [f"{low:g} to {high:g}" for low, high in bounds])
    ax.set(xlabel="Total porosity interval", ylabel=r"Reference $\log_{10} k$ ($k$ in m$^2$)")
    fig.legend(loc="outside upper center", ncols=2, title="Median and observed range")
    save(fig, args, "reference_permeability_by_porosity")


def plot_residuals(path, args):
    data = pd.read_csv(path)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.75), sharex=True, sharey=True, layout="constrained")
    for ax, (key, (label, color, marker)) in zip(axes, MODELS.items(), strict=True):
        ax.axhline(0, color="#999999", ls="--", lw=0.75)
        ax.scatter(data["porosity_raw"], data[f"{key}_error"], c=color, marker=marker,
                   s=10, alpha=0.50, linewidths=0, rasterized=True)
        ax.set_title(label)
    fig.supxlabel("Source-image total porosity")
    fig.supylabel("Seed-mean prediction error (dex)")
    save(fig, args, "real_rock_residuals_by_porosity")


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--kind", choices=("dataset", "correlation", "domain-shift"), required=True)
    parser.add_argument("--labels-csv", type=Path, default=DATA / "synthetic/labels.csv")
    parser.add_argument("--analysis-dir", type=Path,
                        help="Output directory from descriptor_correlations or structural_domain_shift.")
    args = parser.parse_args()
    if args.kind == "dataset":
        plot_dataset(pd.read_csv(args.labels_csv), args)
        return
    if args.analysis_dir is None:
        parser.error("--analysis-dir is required for correlation and domain-shift plots")
    if args.kind == "correlation":
        residuals = args.analysis_dir / "interface_density_rank_residuals.csv"
        if residuals.is_file():
            plot_interface_density_residuals(residuals, args)
        plot_correlations(args.analysis_dir / "partial_spearman.csv", True, args)
        plot_correlations(args.analysis_dir / "spearman.csv", False, args)
    else:
        plot_shift(args.analysis_dir / "structural_shift.csv", args)
        plot_reference_intervals(args.analysis_dir / "reference_by_porosity.csv", args)
        bins = args.analysis_dir / "zero_shot_porosity_bins.csv"
        residuals = args.analysis_dir / "zero_shot_residuals.csv"
        if bins.is_file() != residuals.is_file():
            raise FileNotFoundError("Supply both zero-shot residual and porosity-bin tables.")
        if bins.is_file():
            plot_binned_errors(bins, args)
            plot_residuals(residuals, args)


if __name__ == "__main__":
    main()

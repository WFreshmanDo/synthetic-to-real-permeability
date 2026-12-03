"""Plot PRF-CNN field reconstruction and residual statistics (Fig. 10)."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from scripts.plot._style import parser_for, plt, save


def plot_metrics(path: Path, args) -> None:
    metrics = pd.read_csv(path)
    groups = [
        ("field_reconstruction_r2", ["pressure_r2", "speed_magnitude_r2"], ["Pressure", "Speed"], "Pooled-fluid-pixel R²", None),
        ("field_residual_ratios", ["continuity_residual_ratio", "momentum_residual_ratio"],
         ["Continuity", "Momentum"], "Predicted / reference residual MSE", 1),
    ]
    if metrics.empty or metrics["seed"].duplicated().any():
        raise ValueError("Expected one row of field metrics per PRF-CNN training seed.")
    for title, keys, labels, y_label, benchmark in groups:
        values = metrics[keys].to_numpy(float)
        if not np.isfinite(values).all() or (benchmark is not None and (values <= 0).any()):
            raise ValueError(f"Invalid field statistics for {title}.")
        fig, ax = plt.subplots(figsize=(4.0, 2.85), layout="constrained")
        for pair in values:
            ax.plot([0, 1], pair, color="#b7b7b7", lw=0.75, zorder=1)
            ax.scatter([0, 1], pair, s=16, facecolors="white", edgecolors="#4c72a0", zorder=2)
        ax.errorbar([0, 1], values.mean(axis=0), yerr=values.std(axis=0, ddof=1) if len(values) > 1 else None,
                    fmt="D", color="#4c72a0", capsize=3, zorder=3)
        if benchmark is not None:
            ax.set_yscale("log")
            ax.axhline(benchmark, color="#777777", ls="--", lw=0.75)
        ax.set(xlim=(-0.36, 1.36), ylabel=y_label)
        ax.set_xticks([0, 1], labels)
        fig.suptitle("Training seeds and mean ± SD", fontsize=8)
        save(fig, args, title)


def plot_examples(path: Path, args) -> None:
    with np.load(path, allow_pickle=False) as data:
        rows = sorted(
            (name.removesuffix("_sample_id") for name in data.files if name.endswith("_sample_id")),
            key=lambda name: int(name.removeprefix("row")),
        )
        if not rows:
            raise ValueError("No rowN_sample_id entries in the field-example NPZ.")
        for field, description, units, scale in (
            ("pressure", "Pressure", "Pa", 1), ("speed", "Speed", "µm/s", 1e6),
        ):
            images = []
            for row in rows:
                mask = np.asarray(data[f"{row}_mask"], dtype=bool)
                reference = data[f"{row}_target_{field}"]
                predicted = data[f"{row}_predicted_{field}"]
                if mask.ndim != 2 or mask.shape != reference.shape or mask.shape != predicted.shape or not mask.any():
                    raise ValueError(f"Invalid reference field, prediction, or valid mask in {row}.")
                if not np.isfinite(reference[mask]).all() or not np.isfinite(predicted[mask]).all():
                    raise ValueError(f"Nonfinite values within the valid-fluid mask in {row}.")
                values = (reference * scale, predicted * scale, np.abs(predicted - reference) * scale)
                images.append([np.ma.array(value, mask=~mask) for value in values])
            low = min(float(value.min()) for image in images for value in image[:2])
            high = max(float(value.max()) for image in images for value in image[:2])
            error_max = max(float(image[2].max()) for image in images)
            principal = plt.colormaps["viridis"].with_extremes(bad="#ededed")
            errors = plt.colormaps["magma"].with_extremes(bad="#ededed")
            fig, axes = plt.subplots(len(rows), 3, figsize=(6.1, 1.75 * len(rows) + 0.85), squeeze=False)
            fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22 if len(rows) == 1 else 0.15,
                                top=0.91, wspace=0.10, hspace=0.15)
            for i, (row, arrays) in enumerate(zip(rows, images, strict=True)):
                for j, array in enumerate(arrays):
                    artist = axes[i, j].imshow(array, cmap=principal if j < 2 else errors,
                                              vmin=low if j < 2 else 0,
                                              vmax=max(high, low + 1e-12) if j < 2 else max(error_max, 1e-12),
                                              interpolation="nearest")
                    axes[i, j].set(xticks=[], yticks=[])
                    if j < 2:
                        field_map = artist
                    else:
                        error_map = artist
                axes[i, 0].set_ylabel(str(data[f"{row}_geometry"].item()))
            for ax, title in zip(axes[0], ("COMSOL reference", "PRF-CNN", "Absolute error"), strict=True):
                ax.set_title(title)
            # Give colorbars their own axes to preserve equal gaps in the image grid.
            y = 0.12 if len(rows) == 1 else 0.085
            value_bar = fig.add_axes([0.12, y, 0.53, 0.018], label="<colorbar>")
            error_bar = fig.add_axes([0.72, y, 0.23, 0.018], label="<colorbar>")
            fig.colorbar(field_map, cax=value_bar, orientation="horizontal",
                         label=f"{description} ({units})", ticks=MaxNLocator(nbins=5))
            fig.colorbar(error_map, cax=error_bar, orientation="horizontal",
                         label=f"Absolute error ({units})", ticks=MaxNLocator(nbins=4))
            save(fig, args, f"field_{field}_examples")


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--metrics-csv", type=Path, required=True, help="field_metrics.csv from evaluate_flow_fields.")
    parser.add_argument("--examples-npz", type=Path, help="Optional field_examples.npz from evaluate_flow_fields.")
    args = parser.parse_args()
    plot_metrics(args.metrics_csv, args)
    if args.examples_npz:
        plot_examples(args.examples_npz, args)


if __name__ == "__main__":
    main()

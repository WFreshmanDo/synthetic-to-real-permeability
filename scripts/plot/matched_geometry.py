"""Plot porosity-matched geometries and the directional critical path (Fig. 14)."""

import heapq
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from modules.critical_path import critical_path_bottleneck_diameter
from modules.dataset_loader import load_pore_mask
from scripts.plot._style import DATA, parser_for, plt, save


def _choose_spanning_component(eligible: np.ndarray) -> np.ndarray:
    labels, _ = ndimage.label(eligible, structure=np.ones((3, 3), dtype=bool))
    left = set(int(value) for value in np.unique(labels[:, 0]) if value > 0)
    right = set(int(value) for value in np.unique(labels[:, -1]) if value > 0)
    spanning = sorted(left.intersection(right))
    if not spanning:
        raise ValueError("Critical threshold does not retain a left-to-right path.")
    chosen_label = sorted(spanning, key=lambda value: (-int(np.sum(labels == value)), value))[0]
    return labels == chosen_label


def deterministic_optimal_path(
    component: np.ndarray,
    clearance_mm: np.ndarray,
    radius_mm: float,
    pixel_size_x_mm: float,
    pixel_size_y_mm: float,
) -> np.ndarray:
    """Select one maximin path using a deterministic secondary geometric cost."""
    height, width = component.shape
    source_rows = np.flatnonzero(component[:, 0])
    target_rows = set(int(value) for value in np.flatnonzero(component[:, -1]))
    if source_rows.size == 0 or not target_rows:
        raise ValueError("Spanning component lacks an inlet or outlet opening.")

    neighbours = (
        (0, 1),
        (-1, 0),
        (1, 0),
        (0, -1),
        (-1, 1),
        (1, 1),
        (-1, -1),
        (1, -1),
    )
    distances = np.full(component.shape, np.inf, dtype=float)
    previous_row = np.full(component.shape, -1, dtype=np.int32)
    previous_col = np.full(component.shape, -1, dtype=np.int32)
    heap: list[tuple[float, int, int]] = []
    centre_row = 0.5 * (height - 1)
    for row in source_rows:
        initial = abs(float(row) - centre_row) * 1e-12
        distances[row, 0] = initial
        heapq.heappush(heap, (initial, int(row), 0))

    target: tuple[int, int] | None = None
    while heap:
        distance, row, col = heapq.heappop(heap)
        if distance != distances[row, col]:
            continue
        if col == width - 1 and row in target_rows:
            target = (row, col)
            break
        for delta_row, delta_col in neighbours:
            next_row = row + delta_row
            next_col = col + delta_col
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if not component[next_row, next_col]:
                continue
            step = math.hypot(delta_col * pixel_size_x_mm, delta_row * pixel_size_y_mm)
            local_clearance = min(
                float(clearance_mm[row, col]), float(clearance_mm[next_row, next_col])
            )
            # Every eligible path is maximin-optimal. This small secondary term
            # chooses a short path while preferring greater clearance among ties.
            secondary = 1.0 + 0.02 * radius_mm / max(local_clearance, radius_mm)
            candidate = distance + step * secondary
            if candidate + 1e-15 < distances[next_row, next_col]:
                distances[next_row, next_col] = candidate
                previous_row[next_row, next_col] = row
                previous_col[next_row, next_col] = col
                heapq.heappush(heap, (candidate, next_row, next_col))
    if target is None:
        raise ValueError("Failed to reconstruct a path in the critical spanning component.")

    path: list[tuple[int, int]] = []
    row, col = target
    while row >= 0 and col >= 0:
        path.append((row, col))
        prior_row = int(previous_row[row, col])
        prior_col = int(previous_col[row, col])
        if prior_row < 0 or prior_col < 0:
            break
        row, col = prior_row, prior_col
    path.reverse()
    return np.asarray(path, dtype=int)


def choose_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    remaining = pairs
    column = "real_source_image_porosity_raw"
    for quantile in (0.2, 0.5, 0.8):
        anchor = float(pairs[column].quantile(quantile))
        distance = (remaining[column] - anchor).abs().round(12)
        row = remaining.assign(anchor_distance=distance).sort_values(
            ["anchor_distance", "abs_delta_total_porosity", "real_source_rock_id",
             "real_sample_id", "training_sample_id"], kind="mergesort"
        ).iloc[0]
        chosen.append(row.to_dict() | {"anchor_quantile": quantile, "anchor_porosity": anchor})
        remaining = remaining.loc[remaining["real_source_rock_id"].ne(row["real_source_rock_id"])]
    return pd.DataFrame(chosen)


def plot_examples(selected, labels, args):
    fig, axes = plt.subplots(3, 2, figsize=(4.0, 5.8), layout="constrained")
    for i, row in enumerate(selected.itertuples(index=False)):
        case = labels.loc[row.real_sample_id]
        synthetic = load_pore_mask(args.synthetic_images_dir, row.training_sample_id)
        rock = load_pore_mask(args.rock_source_masks_dir, row.real_source_rock_id)
        rock = np.rot90(rock, k=int(case.rotation_ccw_degrees) // 90)
        for ax, mask, porosity, permeability in (
            (axes[i, 0], synthetic, row.training_total_porosity, row.training_log10_k),
            (axes[i, 1], rock, row.real_source_image_porosity_raw, row.real_log10_k),
        ):
            if not np.isclose(mask.mean(dtype=float), porosity, atol=1e-9, rtol=0):
                raise ValueError(f"Source-mask porosity differs from the matching table at pair {row.match_pair_id}.")
            ax.imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.set_xlabel(rf"Porosity {porosity:.3f}   |   $\log_{{10}} k$ {permeability:.2f}", fontsize=7.5)
        axes[i, 0].set_ylabel(f"{row.anchor_quantile:.0%} anchor", fontsize=8)
    axes[0, 0].set_title("Synthetic training")
    axes[0, 1].set_title("Real rock")
    save(fig, args, "matched_pore_geometry")


def plot_critical_path(case_id, case, diameter_mm, args):
    mask = load_pore_mask(args.rock_images_dir, case_id) > 0.5
    dx, dy = float(case.pixel_size_x_mm), float(case.pixel_size_y_mm)
    observed = critical_path_bottleneck_diameter(mask, pixel_size_x=dx, pixel_size_y=dy)
    if not np.isclose(observed, diameter_mm, atol=1e-12, rtol=0):
        raise ValueError(f"Critical diameter differs from the stored descriptor for {case_id}.")
    radius = observed / 2
    clearance = ndimage.distance_transform_edt(mask, sampling=(dy, dx))
    component = _choose_spanning_component(clearance >= radius - 1e-15)
    path = deterministic_optimal_path(component, clearance, radius, dx, dy)
    along_path = clearance[tuple(path.T)]
    if not np.isclose(along_path.min(), radius, atol=1e-12, rtol=0):
        raise ValueError("The displayed path does not reach the critical clearance.")
    candidates = np.flatnonzero(np.isclose(along_path, radius, atol=1e-12, rtol=0))
    midpoint = (mask.shape[1] - 1) / 2
    index = candidates[np.argmin(abs(path[candidates, 1] - midpoint))]

    fig, ax = plt.subplots(figsize=(4.35, 3.6), layout="constrained")
    height, width = mask.shape
    image = ax.imshow(np.ma.array(1000 * clearance, mask=~mask),
                      extent=(-dx / 2, (width - 0.5) * dx, (height - 0.5) * dy, -dy / 2),
                      cmap=plt.colormaps["viridis"].with_extremes(bad="#e1e1e1"),
                      interpolation="nearest")
    ax.plot(path[:, 1] * dx, path[:, 0] * dy, color="white", lw=1.0)
    ax.scatter(path[index, 1] * dx, path[index, 0] * dy,
               s=22, c="#ee815c", edgecolors="white", linewidths=0.6, zorder=4)
    ax.set(xlabel="Flow direction (mm)", ylabel="Image depth (mm)",
           title=f"{case_id}   |   Critical diameter {observed * 1000:.2f} µm")
    fig.colorbar(image, ax=ax, label="Distance to solid (µm)")
    save(fig, args, "directional_critical_path")
    pd.DataFrame({
        "sample_id": case_id, "path_order": np.arange(len(path)), "row_pixel": path[:, 0],
        "column_pixel": path[:, 1], "clearance_um": 1000 * along_path, "critical_diameter_um": 1000 * observed,
    }).to_csv(args.output_dir / "displayed_critical_path.csv", index=False)


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--pairs-csv", type=Path, required=True,
                        help="porosity_matched_pairs.csv from structural_domain_shift.")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--synthetic-images-dir", type=Path)
    parser.add_argument("--rock-source-masks-dir", type=Path, required=True)
    parser.add_argument("--rock-images-dir", type=Path, required=True,
                        help="Flow-aligned computation masks from prepare_real_rock.")
    args = parser.parse_args()
    args.synthetic_images_dir = args.synthetic_images_dir or args.data_dir / "synthetic/images"
    pairs = pd.read_csv(args.pairs_csv, float_precision="round_trip")
    if pairs["real_source_rock_id"].nunique() < 3:
        raise ValueError("The illustration requires at least three matched sources.")
    selected = choose_pairs(pairs)
    labels = pd.read_csv(args.data_dir / "real_rock/labels.csv").set_index("sample_id", verify_integrity=True)
    descriptors = pd.read_csv(args.data_dir / "real_rock/descriptors.csv").set_index("sample_id", verify_integrity=True)
    dc = descriptors["directional_critical_path_bottleneck_diameter_phys"].sort_index()
    if dc.empty or not np.isfinite(dc.to_numpy()).all():
        raise ValueError("The critical-path example requires finite benchmark diameters.")
    lower_median = np.sort(dc.to_numpy())[(len(dc) - 1) // 2]
    case_id = dc.index[np.isclose(dc, lower_median, atol=1e-15, rtol=0)][0]
    plot_examples(selected, labels, args)
    selected.to_csv(args.output_dir / "displayed_matched_pairs.csv", index=False)
    plot_critical_path(case_id, labels.loc[case_id], float(dc.loc[case_id]), args)


if __name__ == "__main__":
    main()

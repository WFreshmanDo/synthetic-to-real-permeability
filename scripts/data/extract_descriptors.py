"""Extract structural measurements from binary pore masks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from modules.critical_path import critical_path_bottleneck_diameter
from modules.dataset_loader import load_pore_mask
from modules.structure_descriptors import compute_model_features, compute_structure_descriptors


def measure(job: tuple[str, Path, float, float, bool], *, model_features: bool = False) -> dict:
    sample_id, images, dx_um, dy_um, include_critical_path = job
    mask = load_pore_mask(images, sample_id)
    if model_features:
        features = compute_model_features(mask, pixel_size_x_mm=dx_um / 1000, pixel_size_y_mm=dy_um / 1000)
        return {"sample_id": sample_id, **features}
    descriptors = compute_structure_descriptors(mask, pixel_size_x_um=dx_um, pixel_size_y_um=dy_um)
    # Porosity is already supplied in the labels table.
    descriptors.pop("porosity")
    if include_critical_path:
        descriptors["directional_critical_path_bottleneck_diameter_phys"] = critical_path_bottleneck_diameter(
            mask, pixel_size_x=dx_um / 1000, pixel_size_y=dy_um / 1000
        )
    return {"sample_id": sample_id, **descriptors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("synthetic", "real-rock"), default="synthetic")
    parser.add_argument("--labels-csv", type=Path)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--pixel-size-um", type=float, default=2.5, help="Synthetic pixel spacing in micrometres.")
    parser.add_argument("--model-features", action="store_true",
                        help="Extract the four Structure-informed CNN inputs, with throat size in mm.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    rock = args.domain == "real-rock"
    data = Path(__file__).resolve().parents[2] / "data" / ("real_rock" if rock else "synthetic")
    labels = pd.read_csv(args.labels_csv or data / "labels.csv", dtype={"sample_id": str})
    if not len(labels) or labels["sample_id"].duplicated().any():
        raise ValueError("Expected nonempty, unique sample IDs.")
    images = args.images_dir or data / "images"
    jobs = [
        (row.sample_id, images,
         1000 * row.pixel_size_x_mm if rock else args.pixel_size_um,
         1000 * row.pixel_size_y_mm if rock else args.pixel_size_um, rock)
        for row in labels.itertuples(index=False)
    ]
    measure_case = partial(measure, model_features=args.model_features)
    if args.workers == 1:
        results = list(map(measure_case, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(measure_case, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        pd.DataFrame(results).to_csv(handle, index=False, float_format="%.10g" if args.model_features else None)


if __name__ == "__main__":
    main()

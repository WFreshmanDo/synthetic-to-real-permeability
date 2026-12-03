"""Prepare the paper's directional masks from independently obtained rock images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from modules.mask_geometry import export_solid_mask_dxf
from modules.mask_processing import prepare_flow_case
from scripts.data._rock_binarization import binarize_by_target_porosity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    real = Path(__file__).resolve().parents[2] / "data/real_rock"
    parser.add_argument("--source-dir", type=Path, required=True, help="Root of the upstream rock-image collection.")
    parser.add_argument("--sources-csv", type=Path, default=real / "sources.csv")
    parser.add_argument("--labels-csv", type=Path, default=real / "labels.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--export-dxf", action="store_true")
    parser.add_argument("--save-source-masks", action="store_true",
                        help="Save unrotated source masks locally for matched-geometry plots.")
    args = parser.parse_args()
    sources = pd.read_csv(args.sources_csv).set_index("source_sample_id", verify_integrity=True)
    cases = pd.read_csv(args.labels_csv).set_index("sample_id", verify_integrity=True)
    masks = {}
    source_masks = {}
    for source_id, group in cases.groupby("source_sample_id"):
        source = sources.loc[source_id]
        with Image.open(args.source_dir / source.upstream_image) as image:
            gray = np.asarray(image.convert("L"), dtype=np.uint8)
        binary = binarize_by_target_porosity(gray, source.binary_porosity, "dark")
        if args.save_source_masks:
            source_masks[source_id] = binary
        for row in group.itertuples():
            case = prepare_flow_case(
                binary, sample_id=source_id, original_flow_axis=row.original_flow_axis,
                rotation_ccw_degrees=row.rotation_ccw_degrees, remove_nonspanning=True,
            )
            if case.case_id != row.Index or not np.isclose(case.aligned_porosity_after_cleanup, row.porosity, atol=1e-9, rtol=0):
                raise ValueError(f"Prepared mask does not match the metadata for case {row.Index}.")
            masks[row.Index] = (case.aligned_matrix, row.pixel_size_x_mm, row.pixel_size_y_mm)
    images = args.output_dir / "images"
    images.mkdir(parents=True, exist_ok=False)
    if args.save_source_masks:
        source_images = args.output_dir / "source_masks"
        source_images.mkdir(exist_ok=False)
        for source_id, mask in source_masks.items():
            np.save(source_images / f"{source_id}.npy", mask)
    for sample_id, (mask, dx, dy) in masks.items():
        np.save(images / f"{sample_id}.npy", mask)
        if args.export_dxf:
            export_solid_mask_dxf(
                mask, args.output_dir / "geometry" / f"{sample_id}.dxf",
                phys_size=(mask.shape[1] * dx, mask.shape[0] * dy),
            )
    print(f"Prepared {len(masks)} flow-aligned cases.")


if __name__ == "__main__":
    main()

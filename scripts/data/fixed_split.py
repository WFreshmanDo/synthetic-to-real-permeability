"""Validate and export the frozen sample split in its recorded order."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from modules.dataset_loader import _manifest_split_indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    synthetic = Path(__file__).resolve().parents[2] / "data/synthetic"
    parser.add_argument("--labels-csv", type=Path, default=synthetic / "labels.csv")
    parser.add_argument("--split-manifest", type=Path, default=synthetic / "split_manifest.csv")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    labels = pd.read_csv(args.labels_csv, dtype={"sample_id": str})
    groups = _manifest_split_indices(labels, args.split_manifest, 0.8, 0.1, 0.1)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, indices in zip(("train", "val", "test"), groups, strict=True):
        print(f"{name}: {len(indices)} cases")
        if args.output_dir is not None:
            labels.iloc[indices].to_csv(args.output_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()

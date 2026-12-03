"""Datasets and split loaders for the three permeability models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split


CORRELATION_SELECTED_FEATURE_COLUMNS = (
    "throat_diameter_p50_phys_approx",
    "interface_density_x",
    "interface_density_y",
    "connected_porosity_lr",
)


def _validate_split_ratios(train_ratio, val_ratio, test_ratio) -> tuple[float, float, float]:
    ratios = (float(train_ratio), float(val_ratio), float(test_ratio))
    if any(ratio <= 0.0 for ratio in ratios):
        raise ValueError("train/validation/test ratios must all be positive.")
    ratio_sum = sum(ratios)
    if not np.isclose(ratio_sum, 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("train/validation/test ratios must sum to 1.0.")
    return ratios


def _split_sizes(total_size: int, train_ratio, val_ratio, test_ratio) -> tuple[int, int, int]:
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)
    train_size = int(float(train_ratio) * total_size)
    val_size = int(float(val_ratio) * total_size)
    train_size = max(1, train_size)
    val_size = max(1, val_size)
    test_size = total_size - train_size - val_size
    if test_size < 1:
        test_size = 1
        if val_size > 1:
            val_size -= 1
        elif train_size > 1:
            train_size -= 1
    if train_size + val_size + test_size != total_size:
        train_size = total_size - val_size - test_size
    return train_size, val_size, test_size


def _infer_geometry_method(sample_id: str) -> str:
    normalized = str(sample_id).lower().replace("-", "_")
    if "article_voronoi" in normalized:
        return "article_voronoi"
    if "curved_voronoi" in normalized:
        return "curved_voronoi"
    if "irregular" in normalized:
        return "irregular"
    if "circle" in normalized:
        return "circle"
    if "voronoi" in normalized:
        return "voronoi"
    return "unknown"


def _log10_permeability_series(frame: pd.DataFrame) -> pd.Series:
    if "log10_permeability_k" in frame.columns:
        return frame["log10_permeability_k"].astype(float)
    if "permeability_k" in frame.columns:
        return np.log10(frame["permeability_k"].astype(float))
    raise ValueError("labels must contain either log10_permeability_k or permeability_k.")


def _quantile_bin_labels(values: pd.Series, bin_count: int, prefix: str) -> pd.Series:
    if bin_count <= 1 or values.nunique(dropna=True) <= 1:
        return pd.Series([f"{prefix}_all"] * len(values), index=values.index)

    quantiles = min(int(bin_count), int(values.nunique(dropna=True)))
    try:
        labels = pd.qcut(values, q=quantiles, labels=False, duplicates="drop")
    except ValueError:
        ranks = values.rank(method="first")
        labels = pd.qcut(ranks, q=quantiles, labels=False, duplicates="drop")
    labels = labels.astype("Int64").astype(str).replace("<NA>", "missing")
    return prefix + "_" + labels


def _stratification_keys(labels_frame: pd.DataFrame, stratify_bins: int) -> pd.Series:
    if "sample_id" not in labels_frame.columns:
        raise ValueError("labels must contain sample_id for stratified splitting.")

    if "method" in labels_frame.columns:
        method = labels_frame["method"].fillna("unknown").astype(str)
    else:
        method = labels_frame["sample_id"].map(_infer_geometry_method)

    logk_bins = _quantile_bin_labels(
        _log10_permeability_series(labels_frame),
        stratify_bins,
        "logk",
    )
    keys = method + "|" + logk_bins
    if "porosity" in labels_frame.columns:
        porosity_bins = _quantile_bin_labels(
            labels_frame["porosity"].astype(float),
            stratify_bins,
            "phi",
        )
        keys = keys + "|" + porosity_bins
    return keys


def _allocate_group_counts(
    group_sizes: dict[str, int],
    target_count: int,
) -> dict[str, int]:
    total = sum(group_sizes.values())
    if target_count < 0 or target_count > total:
        raise ValueError("target_count must be between 0 and the grouped sample total.")
    if target_count == 0:
        return {key: 0 for key in group_sizes}

    expected = {
        key: (size * target_count / total)
        for key, size in group_sizes.items()
    }
    counts = {
        key: min(size, int(np.floor(expected[key])))
        for key, size in group_sizes.items()
    }
    remaining = target_count - sum(counts.values())
    if remaining <= 0:
        return counts

    order = sorted(
        group_sizes,
        key=lambda key: (expected[key] - np.floor(expected[key]), group_sizes[key], key),
        reverse=True,
    )
    while remaining > 0:
        changed = False
        for key in order:
            if counts[key] >= group_sizes[key]:
                continue
            counts[key] += 1
            remaining -= 1
            changed = True
            if remaining == 0:
                break
        if not changed:
            break
    return counts


def _stratified_split_indices(
    labels_frame: pd.DataFrame,
    train_ratio,
    val_ratio,
    test_ratio,
    seed=2026,
    stratify_bins: int = 5,
) -> tuple[list[int], list[int], list[int]]:
    total_size = len(labels_frame)
    train_size, val_size, test_size = _split_sizes(
        total_size,
        train_ratio,
        val_ratio,
        test_ratio,
    )
    rng = np.random.default_rng(seed)
    keys = _stratification_keys(labels_frame.reset_index(drop=True), stratify_bins)

    groups: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(str(key), []).append(index)

    for indices in groups.values():
        rng.shuffle(indices)

    group_sizes = {key: len(indices) for key, indices in groups.items()}
    test_counts = _allocate_group_counts(group_sizes, test_size)

    test_indices: list[int] = []
    remaining_groups: dict[str, list[int]] = {}
    for key, indices in groups.items():
        count = test_counts[key]
        test_indices.extend(indices[:count])
        remaining_groups[key] = indices[count:]

    val_group_sizes = {key: len(indices) for key, indices in remaining_groups.items()}
    val_counts = _allocate_group_counts(val_group_sizes, val_size)

    val_indices: list[int] = []
    train_indices: list[int] = []
    for key, indices in remaining_groups.items():
        count = val_counts[key]
        val_indices.extend(indices[:count])
        train_indices.extend(indices[count:])

    if len(train_indices) != train_size:
        raise RuntimeError(
            "Internal stratified split error: "
            f"expected {train_size} train samples, got {len(train_indices)}."
        )

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    return train_indices, val_indices, test_indices


def _manifest_split_indices(
    labels_frame: pd.DataFrame,
    split_manifest,
    train_ratio,
    val_ratio,
    test_ratio,
) -> tuple[list[int], list[int], list[int]]:
    """Load an explicit split while preserving the recorded within-split order."""

    if "sample_id" not in labels_frame.columns:
        raise ValueError("labels must contain sample_id for manifest splitting.")

    manifest_path = Path(split_manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    required_columns = {"sample_id", "split", "split_position"}
    missing_columns = sorted(required_columns - set(manifest.columns))
    if missing_columns:
        raise ValueError(
            f"Split manifest is missing required columns: {missing_columns}"
        )

    manifest = manifest.copy()
    manifest["sample_id"] = manifest["sample_id"].astype(str).str.strip()
    manifest["split"] = manifest["split"].astype(str).str.strip().str.lower()
    if manifest["sample_id"].duplicated().any():
        duplicate_id = manifest.loc[
            manifest["sample_id"].duplicated(keep=False),
            "sample_id",
        ].iloc[0]
        raise ValueError(f"Split manifest contains duplicate sample ID: {duplicate_id}")
    invalid_splits = sorted(set(manifest["split"]) - {"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"Split manifest contains invalid split: {invalid_splits[0]}")

    positions = pd.to_numeric(manifest["split_position"], errors="coerce")
    if positions.isna().any() or (positions < 0).any():
        raise ValueError("Split manifest positions must be non-negative integers.")
    integer_positions = positions.astype(np.int64)
    if not np.allclose(positions.to_numpy(), integer_positions.to_numpy()):
        raise ValueError("Split manifest positions must be non-negative integers.")
    manifest["split_position"] = integer_positions

    label_ids = labels_frame["sample_id"].astype(str).str.strip().tolist()
    if len(set(label_ids)) != len(label_ids):
        raise ValueError("labels contain duplicate sample IDs.")
    manifest_ids = set(manifest["sample_id"])
    label_id_set = set(label_ids)
    missing_ids = sorted(label_id_set - manifest_ids)
    extra_ids = sorted(manifest_ids - label_id_set)
    if missing_ids or extra_ids:
        details: list[str] = []
        if missing_ids:
            details.append(f"missing label ID: {missing_ids[0]}")
        if extra_ids:
            details.append(f"unknown manifest ID: {extra_ids[0]}")
        raise ValueError("Split manifest sample IDs do not match labels; " + "; ".join(details))

    expected_sizes = _split_sizes(
        len(label_ids),
        train_ratio,
        val_ratio,
        test_ratio,
    )
    index_by_id = {sample_id: index for index, sample_id in enumerate(label_ids)}
    indices_by_split: dict[str, list[int]] = {}
    for split_name, expected_size in zip(
        ("train", "val", "test"),
        expected_sizes,
        strict=True,
    ):
        split_rows = manifest.loc[manifest["split"] == split_name].sort_values(
            "split_position"
        )
        actual_positions = split_rows["split_position"].tolist()
        if actual_positions != list(range(len(split_rows))):
            raise ValueError(
                f"Split manifest {split_name} positions must be consecutive from 0."
            )
        if len(split_rows) != expected_size:
            raise ValueError(
                f"Split manifest {split_name} count {len(split_rows)} does not "
                f"match expected count {expected_size}."
            )
        indices_by_split[split_name] = [
            index_by_id[sample_id]
            for sample_id in split_rows["sample_id"].tolist()
        ]

    return (
        indices_by_split["train"],
        indices_by_split["val"],
        indices_by_split["test"],
    )


def load_pore_mask(image_dir: Path, sample_id: str) -> np.ndarray:
    """Read a binary PNG or a NumPy pore mask as a 2D float32 array."""
    path = image_dir / f"{sample_id}.npy"
    if path.is_file():
        image = np.load(path).astype(np.float32, copy=False)
    else:
        path = image_dir / f"{sample_id}.png"
        with Image.open(path) as mask:
            image = (np.asarray(mask.convert("L")) > 127).astype(np.float32)
    if image.ndim != 2:
        raise ValueError(f"{path} must contain a 2D pore mask, got {image.shape}.")
    return image


class PermeabilityDataset(Dataset):
    """Load binary pore images and log10(k) labels.

    Pass the image directory as npy_dir. It accepts the packaged binary
    PNG masks and NumPy masks with matching sample IDs.
    """

    def __init__(self, csv_file, npy_dir, transform=None):
        self.labels_frame = pd.read_csv(csv_file)
        self.npy_dir = Path(npy_dir)
        self.transform = transform

    def __len__(self):
        return len(self.labels_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.labels_frame.iloc[idx]
        sample_id = row["sample_id"] if "sample_id" in row else row.iloc[0]

        if "log10_permeability_k" in row:
            label_value = float(row["log10_permeability_k"])
        else:
            label_value = float(np.log10(row["permeability_k"]))

        image = load_pore_mask(self.npy_dir, sample_id)
        image = torch.from_numpy(image).unsqueeze(0)
        label = torch.tensor(label_value, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label


class CorrelationSelectedPhysicsFeatureDataset(PermeabilityDataset):
    """Permeability dataset with selected scalar structure descriptors."""

    def __init__(
        self,
        csv_file,
        npy_dir,
        metrics_csv,
        feature_columns: tuple[str, ...] = CORRELATION_SELECTED_FEATURE_COLUMNS,
        transform=None,
    ):
        super().__init__(csv_file, npy_dir, transform=transform)
        self.feature_columns = tuple(feature_columns)
        self.feature_frame = self._build_feature_frame(Path(metrics_csv))
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None

    def _build_feature_frame(self, metrics_csv: Path) -> pd.DataFrame:
        if "sample_id" not in self.labels_frame.columns:
            raise ValueError("labels are missing required columns: ['sample_id']")
        if not metrics_csv.exists():
            raise FileNotFoundError(metrics_csv)

        metrics = pd.read_csv(metrics_csv).drop_duplicates("sample_id", keep="last")
        metrics = metrics.drop(columns=["porosity"], errors="ignore")
        labels = self.labels_frame[["sample_id"]].copy()
        feature_frame = labels.merge(metrics, on="sample_id", how="left", validate="one_to_one")
        missing_features = [
            column
            for column in self.feature_columns
            if column not in feature_frame.columns
        ]
        if missing_features:
            raise ValueError(f"metrics are missing required feature columns: {missing_features}")
        if feature_frame[list(self.feature_columns)].isna().any(axis=None):
            missing_samples = feature_frame.loc[
                feature_frame[list(self.feature_columns)].isna().any(axis=1),
                "sample_id",
            ].astype(str)
            raise ValueError(
                "selected feature metrics are missing for sample ids: "
                + ", ".join(missing_samples.head(10))
            )
        for column in self.feature_columns:
            feature_frame[column] = pd.to_numeric(feature_frame[column], errors="raise")
        return feature_frame

    def set_feature_standardization_from_indices(self, indices: list[int]) -> None:
        values = self.feature_frame.iloc[indices][list(self.feature_columns)].to_numpy(
            dtype=np.float32,
        )
        self.feature_mean = values.mean(axis=0)
        self.feature_std = values.std(axis=0)
        self.feature_std[self.feature_std < 1e-8] = 1.0

    def _features_for_index(self, idx: int) -> torch.Tensor:
        values = self.feature_frame.iloc[int(idx)][list(self.feature_columns)].to_numpy(
            dtype=np.float32,
        )
        if self.feature_mean is not None and self.feature_std is not None:
            values = (values - self.feature_mean) / self.feature_std
        return torch.from_numpy(values.astype(np.float32, copy=False))

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)
        if torch.is_tensor(idx):
            idx = idx.tolist()
        features = self._features_for_index(int(idx))
        return image, features, label


class FlowFieldDataset(PermeabilityDataset):
    """Load COMSOL reference fields for the steady-state flow CNN.

    Each sample has a <sample_id>.npz file in fields_dir with the arrays
    listed in field_names.
    """

    field_names = (
        "velocity_x",
        "velocity_y",
        "pressure",
        "pressure_grad_x",
        "pressure_grad_y",
        "valid_mask",
    )

    def __init__(
        self,
        csv_file,
        npy_dir,
        fields_dir,
        transform=None,
        require_all_fields=True,
        input_mode="pore",
    ):
        super().__init__(csv_file, npy_dir, transform=transform)
        self.fields_dir = Path(fields_dir)
        self.input_mode = input_mode
        if self.input_mode not in {"pore", "pore-valid"}:
            raise ValueError("input_mode must be 'pore' or 'pore-valid'.")

        if "sample_id" not in self.labels_frame.columns:
            raise ValueError("The labels CSV must contain a 'sample_id' column.")

        field_paths = [
            self.fields_dir / f"{sample_id}.npz"
            for sample_id in self.labels_frame["sample_id"]
        ]
        missing = [
            str(path)
            for path in field_paths
            if not path.exists()
        ]
        if missing and require_all_fields:
            preview = "\n".join(missing[:5])
            raise FileNotFoundError(
                f"{self.fields_dir} is missing {len(missing)} reference field files. "
                f"First missing files:\n{preview}"
            )
        if missing:
            keep_mask = [path.exists() for path in field_paths]
            self.labels_frame = self.labels_frame.loc[keep_mask].reset_index(drop=True)
            if len(self.labels_frame) < 2:
                raise ValueError(
                    "At least two samples with reference fields are required for a train/validation split."
                )

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)

        if torch.is_tensor(idx):
            idx = idx.tolist()
        row = self.labels_frame.iloc[idx]
        sample_id = row["sample_id"]
        field_path = self.fields_dir / f"{sample_id}.npz"

        with np.load(field_path) as field_data:
            fields = {}
            for name in self.field_names:
                if name not in field_data:
                    raise KeyError(f"{field_path} is missing the '{name}' array.")
                array = field_data[name].astype(np.float32, copy=False)
                array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
                fields[name] = torch.from_numpy(array)

        if self.input_mode == "pore-valid":
            valid_mask = (fields["valid_mask"] > 0.5).to(dtype=image.dtype).unsqueeze(0)
            image = torch.cat([image, valid_mask], dim=0)

        return image, label, fields


def get_data_loaders(
    csv_path,
    npy_dir,
    batch_size=16,
    train_ratio=0.8,
    seed=2026,
    num_workers=0,
    pin_memory=False,
):
    """Return training and validation loaders for binary pore masks."""
    full_dataset = PermeabilityDataset(csv_path, npy_dir)
    if len(full_dataset) < 2:
        raise ValueError("At least two samples are required for a train/validation split.")

    train_size = int(train_ratio * len(full_dataset))
    train_size = max(1, min(train_size, len(full_dataset) - 1))
    val_size = len(full_dataset) - train_size

    split_generator = None
    loader_generator = None
    if seed is not None:
        split_generator = torch.Generator().manual_seed(seed)
        loader_generator = torch.Generator().manual_seed(seed + 1)

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=split_generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


def _train_val_test_subsets(
    full_dataset: Dataset,
    labels_frame: pd.DataFrame,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=2026,
    split_strategy="stratified",
    stratify_bins=5,
    split_manifest=None,
) -> tuple[Subset, Subset, Subset, list[int]]:
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)
    if len(full_dataset) < 3:
        raise ValueError("At least three samples are required for train/val/test split.")

    if split_manifest is not None:
        train_indices, val_indices, test_indices = _manifest_split_indices(
            labels_frame,
            split_manifest,
            train_ratio,
            val_ratio,
            test_ratio,
        )
        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)
        test_dataset = Subset(full_dataset, test_indices)
    elif split_strategy == "stratified":
        train_indices, val_indices, test_indices = _stratified_split_indices(
            labels_frame,
            train_ratio,
            val_ratio,
            test_ratio,
            seed=seed,
            stratify_bins=stratify_bins,
        )
        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)
        test_dataset = Subset(full_dataset, test_indices)
    elif split_strategy == "random":
        split_generator = None
        if seed is not None:
            split_generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset,
            _split_sizes(len(full_dataset), train_ratio, val_ratio, test_ratio),
            generator=split_generator,
        )
        train_indices = [int(index) for index in train_dataset.indices]
    else:
        raise ValueError("split_strategy must be 'stratified' or 'random'.")

    return train_dataset, val_dataset, test_dataset, [int(index) for index in train_indices]


def _loaders_from_subsets(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size=16,
    seed=2026,
    num_workers=0,
    pin_memory=False,
):
    loader_generator = None
    if seed is not None:
        loader_generator = torch.Generator().manual_seed(seed + 1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


def get_train_val_test_data_loaders(
    csv_path,
    npy_dir,
    batch_size=16,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=2026,
    num_workers=0,
    pin_memory=False,
    split_strategy="stratified",
    stratify_bins=5,
    split_manifest=None,
):
    """Split a permeability dataset into train/validation/test loaders."""
    full_dataset = PermeabilityDataset(csv_path, npy_dir)
    train_dataset, val_dataset, test_dataset, _train_indices = _train_val_test_subsets(
        full_dataset,
        full_dataset.labels_frame,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        split_strategy=split_strategy,
        stratify_bins=stratify_bins,
        split_manifest=split_manifest,
    )
    return _loaders_from_subsets(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def get_correlation_feature_train_val_test_data_loaders(
    csv_path,
    npy_dir,
    metrics_csv,
    batch_size=16,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=2026,
    num_workers=0,
    pin_memory=False,
    split_strategy="stratified",
    stratify_bins=5,
    split_manifest=None,
):
    """Split selected-feature CNN data and standardize features from train only."""
    full_dataset = CorrelationSelectedPhysicsFeatureDataset(csv_path, npy_dir, metrics_csv)
    train_dataset, val_dataset, test_dataset, train_indices = _train_val_test_subsets(
        full_dataset,
        full_dataset.labels_frame,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        split_strategy=split_strategy,
        stratify_bins=stratify_bins,
        split_manifest=split_manifest,
    )
    full_dataset.set_feature_standardization_from_indices(train_indices)
    return _loaders_from_subsets(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def get_flow_field_data_loaders(
    csv_path,
    npy_dir,
    fields_dir,
    batch_size=16,
    train_ratio=0.8,
    seed=2026,
    num_workers=0,
    pin_memory=False,
    require_all_fields=True,
    input_mode="pore",
):
    """Return training and validation loaders for COMSOL reference fields."""
    full_dataset = FlowFieldDataset(
        csv_path,
        npy_dir,
        fields_dir,
        require_all_fields=require_all_fields,
        input_mode=input_mode,
    )
    if len(full_dataset) < 2:
        raise ValueError("At least two samples are required for a train/validation split.")

    train_size = int(train_ratio * len(full_dataset))
    train_size = max(1, min(train_size, len(full_dataset) - 1))
    val_size = len(full_dataset) - train_size

    split_generator = None
    loader_generator = None
    if seed is not None:
        split_generator = torch.Generator().manual_seed(seed)
        loader_generator = torch.Generator().manual_seed(seed + 1)

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=split_generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


def get_flow_field_train_val_test_data_loaders(
    csv_path,
    npy_dir,
    fields_dir,
    batch_size=16,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=2026,
    num_workers=0,
    pin_memory=False,
    require_all_fields=True,
    input_mode="pore",
    split_strategy="stratified",
    stratify_bins=5,
    split_manifest=None,
):
    """Split COMSOL flow-field data into train/validation/test loaders."""
    full_dataset = FlowFieldDataset(
        csv_path,
        npy_dir,
        fields_dir,
        require_all_fields=require_all_fields,
        input_mode=input_mode,
    )
    train_dataset, val_dataset, test_dataset, _train_indices = (
        _train_val_test_subsets(
            full_dataset,
            full_dataset.labels_frame,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            split_strategy=split_strategy,
            stratify_bins=stratify_bins,
            split_manifest=split_manifest,
        )
    )
    return _loaders_from_subsets(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

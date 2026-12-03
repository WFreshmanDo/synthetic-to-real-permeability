"""Generate porous media, solve permeability with COMSOL, and export reference fields."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = Path(__file__).resolve().parents[2]
for import_path in (ROOT_DIR, SCRIPT_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from modules.comsol_io import (
    K_EXPRESSION,
    configure_field_export,
    configure_solid_particle_difference,
    convert_file,
    enforce_geometry_length_unit,
    find_data_export_node,
    find_import_node,
)
from modules.mask_processing import component_fraction, connected_labels, labels_touching_sides
from modules.structure_descriptors import compute_structure_descriptors

from modules.geometry_generator import (  # noqa: E402
    generate_circle_particles,
    generate_voronoi_porous_media,
    save_circle_particles_dxf,
    save_voronoi_pore_geometry_dxf,
)
from modules.article_voronoi_generator import (  # noqa: E402
    ArticleVoronoiConfig,
    generate_article_voronoi_sample,
    save_matrix_png,
    save_solid_geometry_dxf,
)


# Paths and physical configuration
DATASET_DIR = ROOT_DIR / "outputs" / "generated_data"
IMAGES_DIR = DATASET_DIR / "images"
GEOM_DIR = DATASET_DIR / "geometry"
PNG_DIR = DATASET_DIR / "png"
CSV_PATH = DATASET_DIR / "labels.csv"
METADATA_CSV_PATH = DATASET_DIR / "sample_metadata.csv"
FIELD_EXPORT_DIR = ROOT_DIR / "outputs" / "raw" / "comsol_field_exports"
FIELDS_DIR = DATASET_DIR / "fields"
FIELD_MODEL_DIR = ROOT_DIR / "comsol_model" / "PINN_comsol_model"

CURVED_VORONOI_METHOD = "curved_voronoi"
LEGACY_ARTICLE_VORONOI_METHOD = "article_voronoi"
GEOMETRY_METHODS = ("circle", "voronoi", CURVED_VORONOI_METHOD)
GEOMETRY_METHOD_ALIASES = {
    LEGACY_ARTICLE_VORONOI_METHOD: CURVED_VORONOI_METHOD,
}
GEOMETRY_METHOD_CHOICES = (*GEOMETRY_METHODS, *GEOMETRY_METHOD_ALIASES.keys(), "mixed")
SOLID_PARTICLE_METHODS = {CURVED_VORONOI_METHOD}
DEFAULT_METHOD_RATIO = "curved_voronoi=0.60,voronoi=0.25,circle=0.15"
DEFAULT_POROSITY_MIN = 0.15
DEFAULT_POROSITY_MAX = 0.45
DEFAULT_POROSITY_BIN_WIDTH = 0.05
DEFAULT_TARGET_POROSITY = (DEFAULT_POROSITY_MIN, DEFAULT_POROSITY_MAX)
DEFAULT_MIN_CONNECTED_PORE_FRACTION_LR = 0.80
DEFAULT_IMAGE_SIZE = 400
DEFAULT_IMAGE_SHAPE = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
DEFAULT_FIELD_GRID_SIZE = DEFAULT_IMAGE_SIZE
METHOD_POROSITY_LIMITS = {
    "circle": (0.25, DEFAULT_POROSITY_MAX),
    "voronoi": DEFAULT_TARGET_POROSITY,
    CURVED_VORONOI_METHOD: DEFAULT_TARGET_POROSITY,
}

COMSOL_MODEL_PATHS = {
    "circle": ROOT_DIR / "comsol_model" / "circle_base.mph",
    "voronoi": ROOT_DIR / "comsol_model" / "voronoi_base.mph",
    CURVED_VORONOI_METHOD: ROOT_DIR / "comsol_model" / "irregular_base.mph",
}

FIELD_COMSOL_MODEL_PATHS = {
    "circle": FIELD_MODEL_DIR / "circle_field_base.mph",
    "voronoi": FIELD_MODEL_DIR / "voronoi_field_base.mph",
    CURVED_VORONOI_METHOD: FIELD_MODEL_DIR / "irregular_field_base.mph",
}




# Geometry configurations
CIRCLE_CONFIG = {
    "image_size": DEFAULT_IMAGE_SHAPE,
    "phys_size": (1.0, 1.0),
    "target_circles": 360,
    "radius_range": (0.008, 0.040),
    "radius_distribution": "truncated_lognormal",
    "lognormal_sigma": 0.60,
    "radius_placement_order": "descending",
    "allow_overlap": False,
    "max_overlap_fraction": 0.0,
    "cementation_radius_growth": 0.0,
    "allow_vertical_boundary_overlap": True,
    "require_connected": True,
    "min_connected_pore_fraction_lr": DEFAULT_MIN_CONNECTED_PORE_FRACTION_LR,
    "require_target_circles": False,
    "placement_attempts_per_radius": 448,
    "min_gap": 0.0015,
    "max_attempts": 180000,
}

VORONOI_CONFIG = {
    "image_size": DEFAULT_IMAGE_SHAPE,
    "phys_size": (1.0, 1.0),
    "num_points": 108,
    "channel_width": 0.012,
    "cell_removal_probability": 0.05,
    "boundary_margin": 0.02,
    "side_buffer_width": 0.0,
    "remove_boundary_cells": False,
}

ARTICLE_VORONOI_CONFIG = {
    "image_size": DEFAULT_IMAGE_SHAPE,
    "phys_size_mm": (1.0, 1.0),
    "d_range_um": (40.0, 90.0),
    "h_range_um": (8.0, 37.5),
    "d_um": 70.0,
    "h_um": 20.0,
    "max_h_over_d": 0.75,
    "h_shrink_factor": 0.4,
    "cell_area_factor": 3.6,
    "target_particles": None,
    "min_particles": 60,
    "max_particles": 260,
    "seed_point_mode": "random",
    "min_seed_spacing_factor": 0.30,
    "point_jitter": 0.85,
    "smooth_iterations": 3,
    "min_particle_area_mm2": 1e-6,
    "porosity_min": DEFAULT_POROSITY_MIN,
    "porosity_max": DEFAULT_POROSITY_MAX,
    "porosity_bin_width": DEFAULT_POROSITY_BIN_WIDTH,
    "max_attempts_per_sample": 300,
    "allow_disconnected": False,
}

BASE_CONFIGS = {
    "circle": CIRCLE_CONFIG,
    "voronoi": VORONOI_CONFIG,
    CURVED_VORONOI_METHOD: ARTICLE_VORONOI_CONFIG,
}

METADATA_COLUMNS = [
    "sample_id",
    "method",
    "porosity",
    "porosity_bin",
    "target_porosity_min",
    "target_porosity_max",
    "generation_seed",
    "geometry_attempt",
    "comsol_attempt",
    "parameter_sampling",
    "image_height",
    "image_width",
    "phys_width",
    "phys_height",
    "target_circles",
    "radius_min",
    "radius_max",
    "radius_distribution",
    "radius_mean",
    "radius_std",
    "lognormal_sigma",
    "radius_placement_order",
    "placement_attempts_per_radius",
    "allow_overlap",
    "max_overlap_fraction",
    "cementation_radius_growth",
    "cemented_particle_count",
    "cementation_degree",
    "allow_vertical_boundary_overlap",
    "planned_radius_count",
    "planned_radius_mean",
    "planned_radius_std",
    "planned_radius_min",
    "planned_radius_max",
    "accepted_radius_count",
    "accepted_radius_mean",
    "accepted_radius_std",
    "accepted_radius_min",
    "accepted_radius_max",
    "accepted_radius_ks_distance",
    "min_gap",
    "max_attempts",
    "num_points",
    "channel_width",
    "cell_removal_probability",
    "removed_cell_count",
    "removed_cell_area",
    "removed_cell_area_fraction",
    "remove_boundary_cells",
    "boundary_margin",
    "side_buffer_width",
    "target_particles",
    "shrink_distance",
    "smoothing_iterations",
    "corner_fraction",
    "min_particle_area",
    "accepted_circles",
    "accepted_particles",
    "generator_attempts",
    "left_right_connected",
    "geometry_left_right_connected",
    "min_connected_pore_fraction_lr",
    "raster_connected_pore_fraction_lr",
    "raster_connected_porosity_lr",
    "boundary_point_contact_count",
    "particle_roundness_count",
    "particle_roundness_mean",
    "particle_roundness_std",
    "particle_roundness_area_weighted_mean",
    "particle_roundness_median",
    "particle_roundness_min",
    "particle_roundness_max",
    "arc_control_points",
    "png_path",
    "d_um",
    "h_um",
    "d_mm",
    "h_mm",
    "h_shrink_factor",
    "effective_shrink_um",
    "effective_shrink_mm",
    "cell_area_factor",
    "seed_point_mode",
    "min_seed_spacing_factor",
    "point_jitter",
    "min_particle_area_mm2",
    "permeability_k",
]


@dataclass(frozen=True)
class GenerationTask:
    method: str
    sample_id: str
    sequence_index: int
    target_porosity: tuple[float, float] | None


@dataclass(frozen=True)
class GeometryResult:
    matrix: np.ndarray
    porosity: float
    summary: str
    metadata: dict[str, Any]
    dxf_writer: Callable[[Path], None] | None = None

    def save_dxf(self, path: Path) -> None:
        if self.dxf_writer is None:
            raise RuntimeError("This geometry result does not support DXF export.")
        self.dxf_writer(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate porous media and solve permeability with COMSOL."
    )
    parser.add_argument(
        "--geometry-method",
        choices=GEOMETRY_METHOD_CHOICES,
        default="circle",
        help=(
            "Geometry family. Use 'mixed' to stratify across the three families."
        ),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of accepted samples to generate and solve.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Side length of the square binary image in pixels.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help=(
            "Dataset output root. Images, geometry, labels, metadata, PNGs, "
            "metrics, and converted fields are kept under this directory."
        ),
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="First sample index, for example 1 produces *_0001.",
    )
    parser.add_argument(
        "--sample-prefix",
        default=None,
        help=(
            "Prefix for sample files. Defaults to the method name."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for reproducible geometry sampling.",
    )
    parser.add_argument(
        "--comsol-model",
        default=None,
        help=(
            "Explicit COMSOL template for a single geometry family."
        ),
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help=(
            "Use porosity-bin rejection sampling. Enabled automatically in mixed mode."
        ),
    )
    parser.add_argument(
        "--porosity-min",
        type=float,
        default=DEFAULT_POROSITY_MIN,
        help="Lower porosity bound.",
    )
    parser.add_argument(
        "--porosity-max",
        type=float,
        default=DEFAULT_POROSITY_MAX,
        help="Upper porosity bound.",
    )
    parser.add_argument(
        "--porosity-bin-width",
        type=float,
        default=DEFAULT_POROSITY_BIN_WIDTH,
        help="Porosity-bin width.",
    )
    parser.add_argument(
        "--method-ratio",
        default=DEFAULT_METHOD_RATIO,
        help=(
            "Geometry fractions in mixed mode, for example "
            "'curved_voronoi=0.60,voronoi=0.25,circle=0.15'。"
        ),
    )
    parser.add_argument(
        "--max-geometry-retries",
        type=int,
        default=200,
        help="Maximum geometry attempts per accepted sample.",
    )
    parser.add_argument(
        "--max-comsol-retries",
        type=int,
        default=3,
        help=(
            "Maximum fresh geometries to try for one sample id when COMSOL "
            "fails to solve."
        ),
    )
    parser.add_argument(
        "--parameter-sampling",
        choices=["auto", "fixed", "random"],
        default="auto",
        help=(
            "'fixed' uses the base configuration, 'random' samples its parameter ranges, "
            "and 'auto' uses random sampling for stratified runs."
        ),
    )
    parser.add_argument(
        "--export-fields",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Export COMSOL velocity, pressure, and pressure-gradient fields from each solved sample. "
            "Without --comsol-model, select a "
            "*_field_base.mph template from --field-model-dir."
        ),
    )
    parser.add_argument(
        "--field-output-dir",
        type=Path,
        default=None,
        help="Directory for raw COMSOL field text.",
    )
    parser.add_argument(
        "--field-model-dir",
        type=Path,
        default=FIELD_MODEL_DIR,
        help="Directory containing field-export templates for the three geometries.",
    )
    parser.add_argument(
        "--field-grid-size",
        type=int,
        default=DEFAULT_FIELD_GRID_SIZE,
        help="Regular-grid size along each coordinate.",
    )
    parser.add_argument(
        "--overwrite-fields",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overwrite existing COMSOL field text and NPZ files.",
    )
    parser.add_argument(
        "--convert-fields-npz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Convert each exported field text to <sample_id>.npz. "
            "Implies --export-fields."
        ),
    )
    parser.add_argument(
        "--fields-dir",
        type=Path,
        default=None,
        help="Directory for converted PRF-CNN reference fields.",
    )
    parser.add_argument(
        "--save-png",
        action="store_true",
        default=True,
        help="Also write PNG previews of binary masks.",
    )
    parser.add_argument(
        "--no-png",
        action="store_false",
        dest="save_png",
        help="Skip PNG previews.",
    )
    parser.add_argument(
        "--png-output-dir",
        type=Path,
        default=None,
        help="Directory for PNG mask previews.",
    )
    parser.add_argument(
        "--png-polarity",
        choices=["solid-white", "pore-white"],
        default="pore-white",
        help="PNG polarity. 'solid-white' denotes solid with white pixels.",
    )
    parser.add_argument(
        "--png-scale",
        type=int,
        default=1,
        help="Integer scaling factor for PNG previews.",
    )
    parser.add_argument(
        "--microstructure-output-csv",
        type=Path,
        default=None,
        help="Write microstructure metrics to this CSV path.",
    )
    parser.add_argument(
        "--no-microstructure-metrics",
        action="store_false",
        dest="microstructure_metrics",
        help="Do not compute microstructure metrics while generating samples.",
    )
    return parser.parse_args()


def resolve_output_directories(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve every generated artifact under one selectable dataset root."""

    dataset_dir = Path(getattr(args, "dataset_dir", DATASET_DIR))
    args.dataset_dir = dataset_dir
    args.images_dir = dataset_dir / "images"
    args.geometry_dir = dataset_dir / "geometry"
    args.labels_csv = dataset_dir / "labels.csv"
    args.metadata_csv = dataset_dir / "sample_metadata.csv"

    if getattr(args, "png_output_dir", None) is None:
        args.png_output_dir = dataset_dir / "png"
    if getattr(args, "microstructure_output_csv", None) is None:
        args.microstructure_output_csv = dataset_dir / "descriptors.csv"
    if getattr(args, "fields_dir", None) is None:
        args.fields_dir = dataset_dir / "fields"
    if getattr(args, "field_output_dir", None) is None:
        if dataset_dir.resolve() == DATASET_DIR.resolve():
            args.field_output_dir = FIELD_EXPORT_DIR
        else:
            args.field_output_dir = dataset_dir / "raw_field_exports"
    return args


def default_sample_prefix(geometry_method: str) -> str:
    return geometry_method


def normalize_geometry_method(method: str) -> str:
    return GEOMETRY_METHOD_ALIASES.get(method, method)


def resolve_comsol_model_path(
    geometry_method: str,
    custom_model_path: str | None,
    use_field_template: bool = False,
    field_model_dir: Path | None = None,
) -> Path:
    geometry_method = normalize_geometry_method(geometry_method)
    if custom_model_path:
        return Path(custom_model_path).expanduser().resolve()
    if use_field_template:
        if field_model_dir is not None:
            return (
                Path(field_model_dir)
                / FIELD_COMSOL_MODEL_PATHS[geometry_method].name
            ).expanduser().resolve()
        return FIELD_COMSOL_MODEL_PATHS[geometry_method]
    return COMSOL_MODEL_PATHS[geometry_method]


def resolve_parameter_sampling(args: argparse.Namespace, use_stratified: bool) -> str:
    if args.parameter_sampling != "auto":
        return args.parameter_sampling
    return "random" if use_stratified else "fixed"


def parse_method_ratio(raw_ratio: str) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for item in raw_ratio.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid method ratio item: {item}")
        method, value = item.split("=", 1)
        method = normalize_geometry_method(method.strip())
        if method not in GEOMETRY_METHODS:
            raise ValueError(f"Unsupported method in --method-ratio: {method}")
        ratio = float(value)
        if ratio < 0:
            raise ValueError("--method-ratio values must be non-negative.")
        ratios[method] = ratios.get(method, 0.0) + ratio

    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("--method-ratio must contain at least one positive value.")
    return {method: ratios.get(method, 0.0) / total for method in GEOMETRY_METHODS}


def allocate_counts(total: int, weights: dict[Any, float]) -> dict[Any, int]:
    if total < 0:
        raise ValueError("total must be non-negative.")
    if not weights:
        return {}

    normalized_total = sum(max(0.0, float(value)) for value in weights.values())
    if normalized_total <= 0:
        raise ValueError("At least one allocation weight must be positive.")

    raw_counts = {
        key: total * max(0.0, float(value)) / normalized_total
        for key, value in weights.items()
    }
    counts = {key: int(math.floor(value)) for key, value in raw_counts.items()}
    remaining = total - sum(counts.values())

    remainders = sorted(
        raw_counts,
        key=lambda key: (raw_counts[key] - counts[key], str(key)),
        reverse=True,
    )
    for key in remainders[:remaining]:
        counts[key] += 1

    return counts


def build_porosity_bins(
    porosity_min: float,
    porosity_max: float,
    bin_width: float,
) -> list[tuple[float, float]]:
    if not (0.0 <= porosity_min < porosity_max <= 1.0):
        raise ValueError("Require 0 <= porosity-min < porosity-max <= 1.")
    if bin_width <= 0:
        raise ValueError("--porosity-bin-width must be positive.")

    bins: list[tuple[float, float]] = []
    lower = porosity_min
    while lower < porosity_max - 1e-12:
        upper = min(porosity_max, lower + bin_width)
        bins.append((lower, upper))
        lower = upper
    return bins


def porosity_bin_label(target_porosity: tuple[float, float] | None) -> str:
    if target_porosity is None:
        return ""
    lower, upper = target_porosity
    return f"{lower:.2f}-{upper:.2f}"


def target_porosity_bins_for_method(
    method: str,
    bins: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    method = normalize_geometry_method(method)
    method_min, method_max = METHOD_POROSITY_LIMITS[method]
    target_bins: list[tuple[float, float]] = []
    tolerance = 1e-12
    for lower, upper in bins:
        target_lower = max(lower, method_min)
        target_upper = min(upper, method_max)
        if target_upper > target_lower + tolerance:
            target_bins.append((target_lower, target_upper))
    if not target_bins:
        raise ValueError(
            f"No porosity bins overlap the configured feasible range for {method}: "
            f"{method_min:.2f}-{method_max:.2f}."
        )
    return target_bins


def porosity_in_bin(
    porosity: float,
    target_porosity: tuple[float, float] | None,
    all_bins: list[tuple[float, float]],
) -> bool:
    if target_porosity is None:
        return True

    lower, upper = target_porosity
    tolerance = 1e-12
    global_upper = all_bins[-1][1] if all_bins else upper
    is_last_bin = abs(upper - global_upper) <= tolerance
    if is_last_bin:
        return lower - tolerance <= porosity <= upper + tolerance
    return lower - tolerance <= porosity < upper


def estimate_circle_count_for_porosity(
    target_porosity: tuple[float, float] | None,
    radius_mean: float,
    radius_std: float,
    rng: np.random.Generator,
    cementation_radius_growth: float = 0.0,
) -> int:
    """Estimate the circle count from target porosity and expected particle area."""
    if target_porosity is None:
        return int(rng.integers(40, 221))

    lower, upper = target_porosity
    target_midpoint = 0.5 * (lower + upper)
    solid_fraction = max(0.05, min(0.85, 1.0 - target_midpoint))
    final_radius_mean = radius_mean + cementation_radius_growth
    expected_circle_area = math.pi * max(
        final_radius_mean * final_radius_mean + radius_std * radius_std,
        1e-8,
    )
    estimated_count = solid_fraction / expected_circle_area

    # Vary the size and count within each porosity bin.
    estimated_count *= float(rng.uniform(0.90, 1.10))
    return int(np.clip(round(estimated_count), 160, 1100))


def sample_wu_voronoi_parameters(
    target_porosity: tuple[float, float] | None,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Sample seed count and removed-cell probability for fixed-throat Voronoi."""
    if target_porosity is None:
        return int(rng.integers(45, 191)), float(rng.choice([0.0, 0.03, 0.06, 0.10]))

    lower, upper = target_porosity
    midpoint = 0.5 * (lower + upper)
    if midpoint < 0.25:
        return int(rng.integers(35, 111)), float(rng.uniform(0.0, 0.04))
    if midpoint < 0.35:
        return int(rng.integers(80, 181)), float(rng.uniform(0.02, 0.10))
    if midpoint < 0.45:
        return int(rng.integers(130, 241)), float(rng.uniform(0.06, 0.17))
    return int(rng.integers(180, 281)), float(rng.uniform(0.12, 0.24))


def sample_article_voronoi_parameters(
    target_porosity: tuple[float, float] | None,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Sample d, h, and h-shrink factor for curved Voronoi particles."""
    # Bias d toward the coarser end so one 1 mm domain contains sandstone-like
    # grains instead of a highly regular fine tessellation.
    d_um = float(rng.triangular(45.0, 70.0, 90.0))
    if target_porosity is None:
        h_fraction = float(rng.uniform(0.12, 0.35))
    else:
        lower, upper = target_porosity
        midpoint = 0.5 * (lower + upper)
        if midpoint < 0.30:
            h_fraction = float(rng.uniform(0.10, 0.24))
        elif midpoint < 0.40:
            h_fraction = float(rng.uniform(0.18, 0.34))
        else:
            h_fraction = float(rng.uniform(0.25, 0.45))

    h_um = float(np.clip(d_um * h_fraction, 8.0, min(37.5, 0.75 * d_um)))
    h_shrink_factor = float(rng.uniform(0.34, 0.46))
    return d_um, h_um, h_shrink_factor


def format_sample_id(
    geometry_method: str,
    method: str,
    sample_prefix: str,
    sequence_index: int,
) -> str:
    if geometry_method == "mixed":
        return f"{sample_prefix}_{method}_{sequence_index:04d}"
    return f"{sample_prefix}_{sequence_index:04d}"


def build_generation_tasks(
    args: argparse.Namespace,
    use_stratified: bool,
    rng: np.random.Generator,
) -> list[GenerationTask]:
    geometry_method = normalize_geometry_method(args.geometry_method)
    sample_prefix = args.sample_prefix or default_sample_prefix(geometry_method)

    if not use_stratified:
        return [
            GenerationTask(
                method=geometry_method,
                sample_id=format_sample_id(
                    geometry_method,
                    geometry_method,
                    sample_prefix,
                    sample_index,
                ),
                sequence_index=sample_index,
                target_porosity=None,
            )
            for sample_index in range(args.start_index, args.start_index + args.num_samples)
        ]

    bins = build_porosity_bins(
        porosity_min=args.porosity_min,
        porosity_max=args.porosity_max,
        bin_width=args.porosity_bin_width,
    )

    if geometry_method == "mixed":
        method_counts = allocate_counts(args.num_samples, parse_method_ratio(args.method_ratio))
    else:
        method_counts = {method: 0 for method in GEOMETRY_METHODS}
        method_counts[geometry_method] = args.num_samples

    tasks: list[GenerationTask] = []
    sequence_by_method = {method: args.start_index - 1 for method in GEOMETRY_METHODS}
    for method in GEOMETRY_METHODS:
        count = method_counts.get(method, 0)
        if count <= 0:
            continue

        target_bins = target_porosity_bins_for_method(method, bins)
        bin_weights = {bin_index: 1.0 for bin_index in range(len(target_bins))}
        bin_counts = allocate_counts(count, bin_weights)
        for bin_index, bin_count in bin_counts.items():
            for _ in range(bin_count):
                sequence_by_method[method] += 1
                sequence_index = sequence_by_method[method]
                tasks.append(
                    GenerationTask(
                        method=method,
                        sample_id=format_sample_id(
                            geometry_method,
                            method,
                            sample_prefix,
                            sequence_index,
                        ),
                        sequence_index=sequence_index,
                        target_porosity=target_bins[bin_index],
                    )
                )

    rng.shuffle(tasks)
    return tasks


def random_geometry_config(
    method: str,
    rng: np.random.Generator,
    parameter_sampling: str,
    target_porosity: tuple[float, float] | None = None,
) -> dict[str, Any]:
    method = normalize_geometry_method(method)
    config = copy.deepcopy(BASE_CONFIGS[method])
    if parameter_sampling == "fixed":
        return config

    if method == "circle":
        target_midpoint = (
            0.5 * (target_porosity[0] + target_porosity[1])
            if target_porosity is not None
            else 0.35
        )
        circle_min, circle_max = METHOD_POROSITY_LIMITS["circle"]
        porosity_position = float(
            np.clip(
                (target_midpoint - circle_min) / (circle_max - circle_min),
                0.0,
                1.0,
            )
        )

        def interpolate(low_porosity_value: float, high_porosity_value: float) -> float:
            return low_porosity_value + porosity_position * (
                high_porosity_value - low_porosity_value
            )

        radius_min = float(
            rng.uniform(
                interpolate(0.0075, 0.0095),
                interpolate(0.0105, 0.0135),
            )
        )
        radius_max_lower = max(
            interpolate(0.034, 0.040),
            radius_min + interpolate(0.023, 0.025),
        )
        radius_max = float(rng.uniform(radius_max_lower, interpolate(0.047, 0.058)))
        radius_median_low = 0.48
        radius_median_high = interpolate(0.64, 0.66)
        lognormal_sigma = float(
            rng.uniform(
                interpolate(0.50, 0.48),
                interpolate(0.72, 0.70),
            )
        )
        cementation_radius_growth = float(
            rng.uniform(
                interpolate(0.0010, 0.00005),
                interpolate(0.0018, 0.00020),
            )
        )
        min_gap = float(cementation_radius_growth * rng.uniform(1.15, 1.55))
        target_count_floor = int(round(interpolate(400, 220)))
        target_count_ceiling = int(round(interpolate(650, 420)))
        count_scale = float(
            rng.uniform(
                interpolate(1.05, 0.95),
                interpolate(1.35, 1.20),
            )
        )

        radius_span = radius_max - radius_min
        radius_mean = float(rng.uniform(
            radius_min + radius_median_low * radius_span,
            radius_min + radius_median_high * radius_span,
        ))
        radius_std = radius_mean * math.sqrt(
            (math.exp(lognormal_sigma * lognormal_sigma) - 1.0)
            * math.exp(lognormal_sigma * lognormal_sigma)
        )
        estimated_circle_count = estimate_circle_count_for_porosity(
            target_porosity=target_porosity,
            radius_mean=radius_mean,
            radius_std=radius_std,
            rng=rng,
            cementation_radius_growth=cementation_radius_growth,
        )
        target_circles = int(np.clip(
            round(estimated_circle_count * count_scale),
            target_count_floor,
            target_count_ceiling,
        ))
        config.update(
            {
                "target_circles": target_circles,
                "radius_range": (radius_min, radius_max),
                "radius_distribution": "truncated_lognormal",
                "radius_mean": radius_mean,
                "radius_std": radius_std,
                "lognormal_sigma": lognormal_sigma,
                "radius_placement_order": "descending",
                "placement_attempts_per_radius": 448,
                "allow_overlap": cementation_radius_growth > 0.0,
                "max_overlap_fraction": 0.0,
                "cementation_radius_growth": cementation_radius_growth,
                "allow_vertical_boundary_overlap": True,
                "min_gap": min_gap,
                "max_attempts": 180000,
                "require_connected": True,
                "min_connected_pore_fraction_lr": (
                    DEFAULT_MIN_CONNECTED_PORE_FRACTION_LR
                ),
                "require_target_circles": False,
            }
        )
    elif method == "voronoi":
        num_points, cell_removal_probability = sample_wu_voronoi_parameters(
            target_porosity,
            rng,
        )
        channel_width = float(config["channel_width"])
        config.update(
            {
                "num_points": num_points,
                "channel_width": channel_width,
                "cell_removal_probability": cell_removal_probability,
                "boundary_margin": float(rng.uniform(0.010, 0.035)),
                "side_buffer_width": 0.0,
                "remove_boundary_cells": False,
            }
        )
    elif method == CURVED_VORONOI_METHOD:
        d_um, h_um, h_shrink_factor = sample_article_voronoi_parameters(
            target_porosity,
            rng,
        )
        config.update(
            {
                "d_um": d_um,
                "h_um": h_um,
                "h_shrink_factor": h_shrink_factor,
                "cell_area_factor": float(rng.uniform(3.0, 4.4)),
                "target_particles": None,
                "min_particles": 60,
                "max_particles": 260,
                "seed_point_mode": "random",
                "min_seed_spacing_factor": float(rng.uniform(0.22, 0.38)),
                "point_jitter": float(rng.uniform(0.70, 0.95)),
                "smooth_iterations": int(rng.integers(3, 5)),
                "min_particle_area_mm2": 1e-6,
                "allow_disconnected": False,
            }
        )
    else:
        raise ValueError(f"Unsupported geometry method: {method}")

    return config


def flatten_common_config(config: dict[str, Any]) -> dict[str, Any]:
    image_height, image_width = config.get("image_size", ("", ""))
    phys_width, phys_height = config.get(
        "phys_size",
        config.get("phys_size_mm", ("", "")),
    )
    radius_range = config.get("radius_range", ("", ""))

    return {
        "image_height": image_height,
        "image_width": image_width,
        "phys_width": phys_width,
        "phys_height": phys_height,
        "radius_min": radius_range[0] if radius_range else "",
        "radius_max": radius_range[1] if radius_range else "",
        "radius_distribution": config.get("radius_distribution", ""),
        "radius_mean": config.get("radius_mean", ""),
        "radius_std": config.get("radius_std", ""),
        "radius_placement_order": config.get("radius_placement_order", ""),
        "placement_attempts_per_radius": config.get(
            "placement_attempts_per_radius",
            "",
        ),
    }


def raster_left_right_connectivity(matrix: np.ndarray) -> tuple[bool, float, float]:
    pore_mask = matrix > 0.5
    if pore_mask.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={pore_mask.shape}.")

    pore_pixel_count = int(np.count_nonzero(pore_mask))
    labels, _ = connected_labels(pore_mask)
    lr_ids = labels_touching_sides(labels, "left", "right")
    connected_fraction_lr, connected_porosity_lr = component_fraction(
        labels,
        lr_ids,
        pore_pixel_count,
    )
    return bool(lr_ids), connected_fraction_lr, connected_porosity_lr


def generate_geometry_sample(
    geometry_method: str,
    config: dict[str, Any],
    sample_seed: int | None,
    dxf_path: Path | None,
) -> GeometryResult | None:
    """Generate a geometry from an explicit configuration and seed."""
    geometry_method = normalize_geometry_method(geometry_method)
    common_metadata = flatten_common_config(config)

    if geometry_method == "circle":
        require_target_circles = bool(config.get("require_target_circles", True))
        require_connected = bool(config.get("require_connected", False))
        min_connected_pore_fraction_lr = float(
            config.get("min_connected_pore_fraction_lr", 0.0) or 0.0
        )
        pipeline_only_keys = {
            "require_target_circles",
            "min_connected_pore_fraction_lr",
        }
        generator_config = {
            key: value
            for key, value in config.items()
            if key not in pipeline_only_keys
        }
        sample = generate_circle_particles(
            **generator_config,
            dxf_save_path=None,
            seed=sample_seed,
            verbose=False,
        )

        if require_target_circles and not sample.reached_target:
            return None
        (
            raster_connected_lr,
            raster_connected_fraction_lr,
            raster_connected_porosity_lr,
        ) = raster_left_right_connectivity(sample.matrix)
        if require_connected and not raster_connected_lr:
            return None
        if (
            min_connected_pore_fraction_lr > 0.0
            and raster_connected_fraction_lr < min_connected_pore_fraction_lr
        ):
            return None

        summary = (
            f"method=circle | porosity={sample.porosity:.4f} | "
            f"particles={len(sample.circles)} | attempts={sample.attempts} | "
            f"raster_left_right_connected={raster_connected_lr} | "
            f"connected_pore_fraction_lr={raster_connected_fraction_lr:.3f}"
        )
        metadata = {
            **common_metadata,
            **sample.radius_stats,
            **sample.roundness_stats,
            "target_circles": config.get("target_circles"),
            "min_gap": config.get("min_gap"),
            "max_attempts": config.get("max_attempts", 50000),
            "allow_overlap": config.get("allow_overlap", False),
            "max_overlap_fraction": config.get("max_overlap_fraction", 0.0),
            "cementation_radius_growth": config.get(
                "cementation_radius_growth",
                0.0,
            ),
            "cemented_particle_count": sample.cemented_particle_count,
            "cementation_degree": sample.cementation_degree,
            "allow_vertical_boundary_overlap": config.get(
                "allow_vertical_boundary_overlap",
                False,
            ),
            "accepted_circles": len(sample.circles),
            "generator_attempts": sample.attempts,
            "left_right_connected": raster_connected_lr,
            "geometry_left_right_connected": sample.connects_left_right,
            "min_connected_pore_fraction_lr": min_connected_pore_fraction_lr,
            "raster_connected_pore_fraction_lr": raster_connected_fraction_lr,
            "raster_connected_porosity_lr": raster_connected_porosity_lr,
        }

        def write_dxf(path: Path) -> None:
            save_circle_particles_dxf(
                dxf_save_path=path,
                phys_size=config["phys_size"],
                circles=sample.circles,
            )

        if dxf_path is not None:
            write_dxf(dxf_path)
        return GeometryResult(
            sample.matrix,
            sample.porosity,
            summary,
            metadata,
            write_dxf,
        )

    if geometry_method == "voronoi":
        try:
            sample = generate_voronoi_porous_media(
                **config,
                dxf_save_path=None,
                seed=sample_seed,
                verbose=False,
            )
        except RuntimeError:
            return None
        summary = (
            f"method=voronoi | porosity={sample.porosity:.4f} | "
            f"seed_points={len(sample.seed_points)} | "
            f"fixed_channel_width={sample.channel_width:.4f} | "
            f"removed_cells={sample.removed_cell_count} | "
            f"cell_removal_probability={sample.cell_removal_probability:.3f} | "
            f"side_buffer_width={sample.side_buffer_width:.4f} | "
            f"left_right_connected={sample.connects_left_right} | "
            f"boundary_point_contacts={sample.boundary_point_contact_count}"
        )
        metadata = {
            **common_metadata,
            **sample.roundness_stats,
            "num_points": config.get("num_points"),
            "channel_width": sample.channel_width,
            "cell_removal_probability": sample.cell_removal_probability,
            "removed_cell_count": sample.removed_cell_count,
            "removed_cell_area": sample.removed_cell_area,
            "removed_cell_area_fraction": sample.removed_cell_area
            / (config["phys_size"][0] * config["phys_size"][1]),
            "remove_boundary_cells": config.get("remove_boundary_cells", False),
            "boundary_margin": config.get("boundary_margin"),
            "side_buffer_width": sample.side_buffer_width,
            "left_right_connected": sample.connects_left_right,
            "boundary_point_contact_count": sample.boundary_point_contact_count,
        }
        def write_dxf(path: Path) -> None:
            save_voronoi_pore_geometry_dxf(
                dxf_save_path=path,
                phys_size=config["phys_size"],
                pore_geometry=sample.pore_geometry,
            )

        if dxf_path is not None:
            write_dxf(dxf_path)
        return GeometryResult(
            sample.matrix,
            sample.porosity,
            summary,
            metadata,
            write_dxf,
        )

    if geometry_method == CURVED_VORONOI_METHOD:
        try:
            article_config = ArticleVoronoiConfig(**config)
            sample = generate_article_voronoi_sample(
                article_config,
                seed=sample_seed,
            )
        except RuntimeError:
            return None
        if not article_config.allow_disconnected and not sample.connects_left_right:
            return None

        def write_dxf(path: Path) -> None:
            save_solid_geometry_dxf(
                sample.solid_geometry,
                article_config.phys_size_mm,
                path,
                overwrite=True,
                min_area_mm2=article_config.min_particle_area_mm2,
            )

        if dxf_path is not None:
            write_dxf(dxf_path)

        summary = (
            f"method={CURVED_VORONOI_METHOD} | porosity={sample.porosity:.4f} | "
            f"particles={len(sample.particles)} | "
            f"d={sample.d_um:.2f}um | h={sample.h_um:.2f}um | "
            f"effective_shrink={sample.effective_shrink_mm:.5f}mm | "
            f"smoothing_iterations={article_config.smooth_iterations}"
        )
        metadata = {
            **common_metadata,
            "target_particles": sample.target_particles,
            "accepted_particles": len(sample.particles),
            "left_right_connected": sample.connects_left_right,
            "d_um": sample.d_um,
            "h_um": sample.h_um,
            "d_mm": sample.d_mm,
            "h_mm": sample.h_mm,
            "h_shrink_factor": article_config.h_shrink_factor,
            "effective_shrink_um": sample.effective_shrink_um,
            "effective_shrink_mm": sample.effective_shrink_mm,
            "shrink_distance": sample.effective_shrink_mm,
            "cell_area_factor": article_config.cell_area_factor,
            "seed_point_mode": article_config.seed_point_mode,
            "min_seed_spacing_factor": article_config.min_seed_spacing_factor,
            "point_jitter": article_config.point_jitter,
            "smoothing_iterations": article_config.smooth_iterations,
            "min_particle_area_mm2": article_config.min_particle_area_mm2,
        }
        return GeometryResult(
            sample.matrix,
            sample.porosity,
            summary,
            metadata,
            write_dxf,
        )

    raise ValueError(f"Unsupported geometry method: {geometry_method}")


def generation_seed(
    base_seed: int | None,
    task_index: int,
    attempt: int,
    rng: np.random.Generator,
) -> int | None:
    if base_seed is None:
        return int(rng.integers(0, np.iinfo(np.int32).max))
    return int(base_seed + task_index * 100000 + attempt)


def generate_accepted_geometry(
    task: GenerationTask,
    task_index: int,
    args: argparse.Namespace,
    parameter_sampling: str,
    all_bins: list[tuple[float, float]],
    rng: np.random.Generator,
    dxf_path: Path,
) -> tuple[GeometryResult, int, int]:
    """Repeat generation until the mask porosity is in the target interval."""
    use_rejection = (
        task.target_porosity is not None
        or bool(BASE_CONFIGS[task.method].get("require_connected", False))
        or task.method in {"voronoi", CURVED_VORONOI_METHOD}
    )
    retry_count = args.max_geometry_retries if use_rejection else 1

    for attempt in range(1, retry_count + 1):
        config = random_geometry_config(
            task.method,
            rng,
            parameter_sampling,
            target_porosity=task.target_porosity,
        )
        config["image_size"] = (args.image_size, args.image_size)
        sample_seed = generation_seed(args.seed, task_index, attempt, rng)

        candidate = generate_geometry_sample(
            geometry_method=task.method,
            config=config,
            sample_seed=sample_seed,
            dxf_path=None,
        )
        if candidate is None:
            continue

        if not porosity_in_bin(candidate.porosity, task.target_porosity, all_bins):
            continue

        candidate.save_dxf(dxf_path)
        return candidate, attempt, sample_seed if sample_seed is not None else -1

    bin_label = porosity_bin_label(task.target_porosity)
    raise RuntimeError(
        f"Could not generate accepted {task.method} sample for porosity bin "
        f"{bin_label} after {retry_count} attempts."
    )


def get_export_node(
    model,
    method: str,
    export_node_cache: dict[str, Any],
):
    if method not in export_node_cache:
        export_node_cache[method] = find_data_export_node(model)
    return export_node_cache[method]


def export_field_data(
    model,
    method: str,
    sample_id: str,
    args: argparse.Namespace,
    export_node_cache: dict[str, Any],
) -> None:
    text_path = (args.field_output_dir / f"{sample_id}_field.txt").resolve()
    npz_path = (args.fields_dir / f"{sample_id}.npz").resolve()

    if text_path.exists() and not args.overwrite_fields:
        print(f"  > Field text exists, skipped export: {text_path}")
    else:
        export_node = get_export_node(model, method, export_node_cache)
        configure_field_export(export_node, text_path, args.field_grid_size)
        export_node.run()
        if not text_path.exists() or text_path.stat().st_size == 0:
            raise RuntimeError(f"COMSOL did not write a non-empty field export: {text_path}")
        print(f"  > Field text exported: {text_path}")

    if args.convert_fields_npz:
        if npz_path.exists() and not args.overwrite_fields:
            print(f"  > Field NPZ exists, skipped conversion: {npz_path}")
            return
        convert_file(text_path, npz_path, args.field_grid_size)
        if not npz_path.exists() or npz_path.stat().st_size == 0:
            raise RuntimeError(f"Field NPZ conversion produced an empty file: {npz_path}")
        print(f"  > Field NPZ converted: {npz_path}")


def validate_permeability_value(sample_id: str, permeability_k: float) -> float:
    if not np.isfinite(permeability_k) or permeability_k <= 0.0:
        raise RuntimeError(
            f"Invalid COMSOL permeability for {sample_id}: {permeability_k!r}. "
            "The sample will be retried with a fresh accepted geometry."
        )
    return permeability_k


def ensure_directory_writable(directory: Path, label: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    probe_path = directory / f".write_probe_{os.getpid()}_{time.time_ns()}.tmp"
    try:
        with probe_path.open("w", encoding="utf-8") as handle:
            handle.write("probe")
    except OSError as exc:
        raise RuntimeError(
            f"Cannot write to {label} directory: {directory}. "
            "Choose a writable output directory before starting COMSOL."
        ) from exc
    finally:
        try:
            if probe_path.exists():
                probe_path.unlink()
        except OSError:
            pass


def preflight_output_directories(args: argparse.Namespace) -> None:
    resolve_output_directories(args)
    required_dirs = [
        (args.images_dir, "image NPY"),
        (args.geometry_dir, "geometry DXF"),
        (args.labels_csv.parent, "labels CSV"),
        (args.metadata_csv.parent, "metadata CSV"),
    ]
    if args.save_png:
        required_dirs.append((args.png_output_dir, "PNG preview"))
    if args.microstructure_metrics:
        required_dirs.append((args.microstructure_output_csv.parent, "microstructure CSV"))
    if args.export_fields:
        required_dirs.append((args.field_output_dir, "COMSOL raw field export"))
        if args.convert_fields_npz:
            required_dirs.append((args.fields_dir, "field NPZ"))

    seen: set[Path] = set()
    for directory, label in required_dirs:
        resolved = Path(directory).resolve()
        if resolved in seen:
            continue
        ensure_directory_writable(resolved, label)
        seen.add(resolved)


def sample_artifact_paths(sample_id: str, args: argparse.Namespace) -> list[Path]:
    resolve_output_directories(args)
    paths = [
        args.images_dir / f"{sample_id}.npy",
        args.geometry_dir / f"{sample_id}.dxf",
    ]
    if args.save_png:
        paths.append(args.png_output_dir / f"{sample_id}.png")
    if args.export_fields:
        paths.append(args.field_output_dir / f"{sample_id}_field.txt")
        if args.convert_fields_npz:
            paths.append(args.fields_dir / f"{sample_id}.npz")
    return [path.resolve() for path in paths]


def existing_paths(paths: list[Path]) -> set[Path]:
    return {path.resolve() for path in paths if path.exists()}


def remove_failed_attempt_artifacts(
    paths: list[Path],
    preexisting_paths: set[Path],
) -> None:
    for path in paths:
        resolved = path.resolve()
        if resolved in preexisting_paths or not resolved.exists():
            continue
        try:
            resolved.relative_to(ROOT_DIR)
        except ValueError:
            print(f"  > [warn] Not removing artifact outside workspace: {resolved}")
            continue
        try:
            resolved.unlink()
        except OSError as exc:
            print(f"  > [warn] Could not remove failed-attempt artifact {resolved}: {exc}")


def ensure_csv_header(path: Path, columns: list[str]) -> None:
    if path.exists():
        with open(path, mode="r", newline="") as f:
            reader = csv.DictReader(f)
            existing_columns = reader.fieldnames or []
            if existing_columns == columns:
                return
            rows = list(reader)

        with open(path, mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({column: row.get(column, "") for column in columns})
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)


def serialize_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        return value.item()
    return value


def append_metadata_row(
    metadata: dict[str, Any],
    path: Path = METADATA_CSV_PATH,
) -> None:
    ensure_csv_header(path, METADATA_COLUMNS)
    with open(path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        row = {
            column: serialize_csv_value(metadata.get(column, ""))
            for column in METADATA_COLUMNS
        }
        writer.writerow(row)


def load_method_model(
    client,
    method: str,
    custom_model_path: str | None,
    use_field_template: bool,
    field_model_dir: Path,
    model_cache: dict[str, Any],
    import_node_cache: dict[str, Any],
) -> tuple[Any, Any]:
    method = normalize_geometry_method(method)
    if method in model_cache:
        return model_cache[method], import_node_cache[method]

    comsol_model_path = resolve_comsol_model_path(
        method,
        custom_model_path,
        use_field_template=use_field_template,
        field_model_dir=field_model_dir,
    )
    if not comsol_model_path.exists():
        raise FileNotFoundError(f"COMSOL template not found: {comsol_model_path}")

    print(f"Loading COMSOL template for {method}: {comsol_model_path}")
    model = client.load(str(comsol_model_path))
    print(f"COMSOL template loaded for {method}.")
    enforce_geometry_length_unit(model)
    import_node = find_import_node(model)

    model_cache[method] = model
    import_node_cache[method] = import_node
    return model, import_node


def reload_method_model(
    client,
    method: str,
    custom_model_path: str | None,
    use_field_template: bool,
    field_model_dir: Path,
    model_cache: dict[str, Any],
    import_node_cache: dict[str, Any],
    export_node_cache: dict[str, Any] | None = None,
) -> None:
    method = normalize_geometry_method(method)
    model_cache.pop(method, None)
    import_node_cache.pop(method, None)
    if export_node_cache is not None:
        export_node_cache.pop(method, None)
    load_method_model(
        client,
        method,
        custom_model_path,
        use_field_template,
        field_model_dir,
        model_cache,
        import_node_cache,
    )


def main() -> None:
    args = parse_args()
    resolve_output_directories(args)
    args.geometry_method = normalize_geometry_method(args.geometry_method)
    if args.convert_fields_npz:
        args.export_fields = True
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive.")
    if args.start_index <= 0:
        raise ValueError("--start-index must be positive.")
    if args.image_size <= 0:
        raise ValueError("--image-size must be positive.")
    if args.field_grid_size <= 0:
        raise ValueError("--field-grid-size must be positive.")
    if args.max_comsol_retries <= 0:
        raise ValueError("--max-comsol-retries must be positive.")
    if args.png_scale <= 0:
        raise ValueError("--png-scale must be positive.")

    use_stratified = args.stratified or args.geometry_method == "mixed"
    parameter_sampling = resolve_parameter_sampling(args, use_stratified)

    if args.geometry_method == "mixed" and args.comsol_model:
        raise ValueError("--comsol-model is only supported for single-method runs.")

    rng = np.random.default_rng(args.seed)
    tasks = build_generation_tasks(args, use_stratified, rng)
    if len(tasks) != args.num_samples:
        raise RuntimeError(f"Expected {args.num_samples} tasks, got {len(tasks)}.")

    all_bins = (
        build_porosity_bins(
            args.porosity_min,
            args.porosity_max,
            args.porosity_bin_width,
        )
        if use_stratified
        else []
    )

    preflight_output_directories(args)
    ensure_csv_header(args.labels_csv, ["sample_id", "porosity", "permeability_k"])
    ensure_csv_header(args.metadata_csv, METADATA_COLUMNS)

    print("Starting COMSOL backend. This may take 10-30 seconds...")
    import mph

    client = mph.start()
    print("COMSOL backend started.")

    model_cache: dict[str, Any] = {}
    import_node_cache: dict[str, Any] = {}
    export_node_cache: dict[str, Any] = {}

    print("\n" + "=" * 72)
    print(
        f"Generating dataset | method={args.geometry_method} | "
        f"accepted_samples={args.num_samples} | "
        f"stratified={use_stratified} | "
        f"parameter_sampling={parameter_sampling} | "
        f"export_fields={args.export_fields}"
    )
    if use_stratified:
        print(
            "Porosity bins: "
            + ", ".join(porosity_bin_label(porosity_bin) for porosity_bin in all_bins)
        )
        if args.geometry_method == "mixed":
            print(f"Method ratio: {args.method_ratio}")
    print("=" * 72)

    try:
        for task_index, task in enumerate(tasks, start=1):
            dxf_path = (args.geometry_dir / f"{task.sample_id}.dxf").resolve()
            img_path = args.images_dir / f"{task.sample_id}.npy"
            png_path = (args.png_output_dir / f"{task.sample_id}.png").resolve()
            planned_artifacts = sample_artifact_paths(task.sample_id, args)
            preexisting_artifacts = existing_paths(planned_artifacts)

            print(
                f"\n[{task_index}/{len(tasks)}] Processing {task.sample_id} | "
                f"method={task.method} | "
                f"target_porosity={porosity_bin_label(task.target_porosity) or 'any'}"
            )

            sample_solved = False
            last_error: Exception | None = None
            for comsol_attempt in range(1, args.max_comsol_retries + 1):
                if args.max_comsol_retries > 1:
                    print(
                        f"  > Sample attempt {comsol_attempt}/"
                        f"{args.max_comsol_retries}"
                    )

                seed_task_index = task_index + (comsol_attempt - 1) * len(tasks)
                try:
                    geometry_result, geometry_attempt, sample_seed = (
                        generate_accepted_geometry(
                            task=task,
                            task_index=seed_task_index,
                            args=args,
                            parameter_sampling=parameter_sampling,
                            all_bins=all_bins,
                            rng=rng,
                            dxf_path=dxf_path,
                        )
                    )
                    np.save(img_path, geometry_result.matrix)
                    if args.save_png:
                        save_matrix_png(
                            geometry_result.matrix,
                            png_path,
                            png_polarity=args.png_polarity,
                            png_scale=args.png_scale,
                            overwrite=True,
                        )
                    print(
                        f"  > Geometry accepted | {geometry_result.summary} | "
                        f"retry={geometry_attempt}"
                    )

                except Exception as exc:
                    last_error = exc
                    print(f"  > [error] Geometry generation failed: {exc}")
                    continue

                start_time = time.time()
                try:
                    model, import_node = load_method_model(
                        client,
                        task.method,
                        args.comsol_model,
                        args.export_fields,
                        args.field_model_dir,
                        model_cache,
                        import_node_cache,
                    )
                    if args.export_fields:
                        get_export_node(model, task.method, export_node_cache)

                    import_node.property("filename", str(dxf_path))
                    if task.method in SOLID_PARTICLE_METHODS:
                        configure_solid_particle_difference(model, import_node)
                    model.build()
                    model.solve()
                    k_val = validate_permeability_value(
                        task.sample_id,
                        float(model.evaluate(K_EXPRESSION)),
                    )

                    solve_time = time.time() - start_time
                    print(
                        f"  > COMSOL solved | time={solve_time:.1f}s | "
                        f"k={k_val:.4e}"
                    )

                    if args.export_fields:
                        export_field_data(
                            model,
                            task.method,
                            task.sample_id,
                            args,
                            export_node_cache,
                        )

                    with open(args.labels_csv, mode="a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([task.sample_id, geometry_result.porosity, k_val])

                    metadata = {
                        **geometry_result.metadata,
                        "sample_id": task.sample_id,
                        "method": task.method,
                        "porosity": geometry_result.porosity,
                        "porosity_bin": porosity_bin_label(task.target_porosity),
                        "target_porosity_min": task.target_porosity[0]
                        if task.target_porosity
                        else "",
                        "target_porosity_max": task.target_porosity[1]
                        if task.target_porosity
                        else "",
                        "generation_seed": sample_seed if sample_seed >= 0 else "",
                        "geometry_attempt": geometry_attempt,
                        "comsol_attempt": comsol_attempt,
                        "parameter_sampling": parameter_sampling,
                        "png_path": str(png_path) if args.save_png else "",
                        "permeability_k": k_val,
                    }
                    append_metadata_row(metadata, args.metadata_csv)
                    if args.microstructure_metrics:
                        try:
                            phys_size = (
                                float(metadata.get("phys_width") or 1.0),
                                float(metadata.get("phys_height") or 1.0),
                            )
                            height, width = geometry_result.matrix.shape
                            descriptors = compute_structure_descriptors(
                                geometry_result.matrix,
                                pixel_size_x_um=1000 * phys_size[0] / width,
                                pixel_size_y_um=1000 * phys_size[1] / height,
                            )
                            row = {"sample_id": task.sample_id, **descriptors}
                            ensure_csv_header(args.microstructure_output_csv, list(row))
                            with args.microstructure_output_csv.open("a", newline="", encoding="utf-8") as handle:
                                csv.DictWriter(handle, fieldnames=list(row)).writerow(row)
                        except Exception as metrics_exc:
                            print(
                                "  > [warn] Microstructure metric calculation failed: "
                                f"{metrics_exc}"
                            )

                    sample_solved = True
                    break

                except Exception as exc:
                    last_error = exc
                    print(f"  > [error] COMSOL solve failed: {exc}")
                    remove_failed_attempt_artifacts(
                        planned_artifacts,
                        preexisting_artifacts,
                    )
                    print(f"  > Reloading clean COMSOL template for {task.method}...")
                    reload_method_model(
                        client,
                        task.method,
                        args.comsol_model,
                        args.export_fields,
                        args.field_model_dir,
                        model_cache,
                        import_node_cache,
                        export_node_cache,
                    )
                    if comsol_attempt < args.max_comsol_retries:
                        print("  > Retrying with a fresh accepted geometry...")

            if not sample_solved:
                print(
                    f"  > [error] Failed to produce a solved sample for "
                    f"{task.sample_id} after {args.max_comsol_retries} attempts: "
                    f"{last_error}"
                )
                continue

        print("\n" + "=" * 72)
        print(f"Pipeline finished. Dataset directory: {args.dataset_dir}")

    finally:
        if getattr(client, "port", None):
            client.disconnect()


if __name__ == "__main__":
    main()

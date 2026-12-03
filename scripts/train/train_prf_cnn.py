"""Train a steady-state CNN-PINN for porous-media flow fields.

The model predicts pressure and velocity fields from the binary pore image. The
loss follows the governing-equation idea used by deep layered machines: field
data error plus steady continuity and momentum residuals. Time derivatives are
omitted because the current project uses steady pressure-driven flow. COMSOL
field targets are nondimensionalized before the field and physics losses are
evaluated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train.train_cnn import (  # noqa: E402
    copy_state_dict_to_cpu,
    count_trainable_parameters,
    format_duration,
    format_epoch_progress,
    loader_sample_ids,
    regression_metrics,
    save_prediction_table,
    save_validation_plot,
    set_seed,
    save_metrics_json,
    synchronized_timestamp,
    tolerance_metrics,
)
from models.pinn_flow_model import SteadyStateFlowPINNCNN  # noqa: E402
from modules.dataset_loader import get_flow_field_train_val_test_data_loaders  # noqa: E402


CSV_PATH = ROOT_DIR / "data" / "synthetic" / "labels.csv"
NPY_DIR = ROOT_DIR / "data" / "synthetic" / "images"
FIELDS_DIR = ROOT_DIR / "data" / "synthetic" / "fields"
MODEL_PATH = ROOT_DIR / "outputs" / "models" / "steady_state_flow_pinn_cnn.pth"
PLOT_PATH = ROOT_DIR / "outputs" / "figures" / "validation" / "permeability_pinn_validation.png"
FIELD_PLOT_PATH = ROOT_DIR / "outputs" / "figures" / "validation" / "pinn_field_validation.png"
TEST_PLOT_PATH = ROOT_DIR / "outputs" / "figures" / "test" / "permeability_pinn_test.png"
TEST_FIELD_PLOT_PATH = ROOT_DIR / "outputs" / "figures" / "test" / "pinn_field_test.png"
HISTORY_CSV_PATH = ROOT_DIR / "outputs" / "tables" / "training" / "steady_state_pinn_history.csv"
TEST_PREDICTION_CSV_PATH = ROOT_DIR / "outputs" / "tables" / "test" / "permeability_pinn_test_predictions.csv"
TEST_METRICS_PATH = ROOT_DIR / "outputs" / "tables" / "test" / "permeability_pinn_test_metrics.json"
CURVE_PATH = ROOT_DIR / "outputs" / "figures" / "training" / "steady_state_pinn_learning_curves.png"

EPOCHS = 400
BATCH_SIZE = 32
SPLIT_STRATEGY = "stratified"
STRATIFY_BINS = 4
LR = 2e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 40
MIN_DELTA = 1e-4
SEED = 2026
MAX_GRAD_NORM = 5.0
DEFAULT_VISCOSITY = 1e-3
DEFAULT_CHARACTERISTIC_LENGTH = 1e-3
DEFAULT_PRESSURE_WEIGHT = 2.0
DEFAULT_PRESSURE_GRADIENT_WEIGHT = 0.5
DEFAULT_SPEED_WEIGHT = 1.0
DEFAULT_COMPONENT_WEIGHT = 0.5
DEFAULT_FLOW_RATE_WEIGHT = 3.0
DEFAULT_FLOW_CONTRAST_WEIGHT = 1.0
DEFAULT_CONTINUITY_WEIGHT = 2e-2
DEFAULT_MOMENTUM_WEIGHT = 2e-2
DEFAULT_MOMENTUM_START_WEIGHT = 2e-3
DEFAULT_MOMENTUM_WARMUP_EPOCHS = 30
DEFAULT_MOMENTUM_RAMP_EPOCHS = 50
DEFAULT_PRESSURE_BC_WEIGHT = 1.0
DEFAULT_FLUX_CONSERVATION_WEIGHT = 0.0
DEFAULT_INTERFACE_NO_SLIP_WEIGHT = 0.0
DEFAULT_SELECTION_METRIC = "field_score"
DEFAULT_DROPOUT = 0.0
MIN_SCALE = 1e-12
FLOW_LOSS_SCALE_PERCENTILE = 10.0
FLOW_LOSS_SCALE_FRACTION = 0.5
DEFAULT_MOMENTUM_LOSS_TRANSFORM = "log_relative"
DEFAULT_CONTINUITY_LOSS_TRANSFORM = "log_relative"
DEFAULT_CONTINUITY_LOSS_SCALE_FACTOR = 1.0
DEFAULT_MOMENTUM_LOSS_SCALE_FACTOR = 1.0
FIELD_PLOT_METHOD_ORDER = (
    "circle",
    "voronoi",
    "curved_voronoi",
    "article_voronoi",
    "irregular",
    "unknown",
)


@dataclass(frozen=True)
class FlowFieldScales:
    """Characteristic scales for the dimensionless steady flow fields."""

    length: float
    velocity: float
    pressure: float
    pressure_reference: float
    pressure_gradient_factor: float


@dataclass(frozen=True)
class TrainingDataIdentity:
    csv_path: Path
    npy_dir: Path
    fields_dir: Path
    label_count: int
    unique_sample_count: int
    matching_image_count: int
    matching_field_count: int
    image_file_count: int
    field_file_count: int
    labels_sha256: str
    method_counts: dict[str, int]
    manifest_path: Path | None
    manifest: dict[str, object] | None
    replacement_count: int | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_training_data_source(
    csv_path: Path,
    npy_dir: Path,
    fields_dir: Path,
    *,
    require_all_fields: bool,
) -> TrainingDataIdentity:
    """Resolve and validate the exact dataset selected for PINN training."""

    csv_path = Path(csv_path).expanduser().resolve()
    npy_dir = Path(npy_dir).expanduser().resolve()
    fields_dir = Path(fields_dir).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training label CSV not found: {csv_path}")
    if not npy_dir.is_dir():
        raise FileNotFoundError(f"Training image directory not found: {npy_dir}")
    if not fields_dir.is_dir():
        raise FileNotFoundError(f"Training field directory not found: {fields_dir}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sample_id" not in reader.fieldnames:
            raise ValueError(f"Training label CSV lacks sample_id: {csv_path}")
        sample_ids = [
            str(row.get("sample_id", "")).strip()
            for row in reader
            if str(row.get("sample_id", "")).strip()
        ]
    unique_sample_ids = set(sample_ids)
    if len(unique_sample_ids) != len(sample_ids):
        raise ValueError(
            f"Training label CSV contains duplicate sample IDs: {csv_path}"
        )

    matching_image_count = sum(
        any((npy_dir / f"{sample_id}{suffix}").is_file() for suffix in (".npy", ".png"))
        for sample_id in sample_ids
    )
    matching_field_count = sum(
        (fields_dir / f"{sample_id}.npz").is_file()
        for sample_id in sample_ids
    )
    if matching_image_count != len(sample_ids):
        raise FileNotFoundError(
            f"Training images are incomplete: {matching_image_count}/"
            f"{len(sample_ids)} matched under {npy_dir}"
        )
    if require_all_fields and matching_field_count != len(sample_ids):
        raise FileNotFoundError(
            f"Training fields are incomplete: {matching_field_count}/"
            f"{len(sample_ids)} matched under {fields_dir}"
        )

    method_counts: dict[str, int] = {}
    metadata_path = csv_path.parent / "sample_metadata.csv"
    if metadata_path.is_file():
        with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and {"sample_id", "method"}.issubset(
                reader.fieldnames
            ):
                methods_by_id = {
                    str(row["sample_id"]).strip(): str(row["method"]).strip()
                    for row in reader
                }
                method_counts = dict(
                    sorted(
                        Counter(
                            methods_by_id.get(sample_id, "unknown")
                            for sample_id in sample_ids
                        ).items()
                    )
                )

    manifest_path = csv_path.parent / "variant_manifest.json"
    manifest: dict[str, object] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_total = manifest.get("total_count", manifest.get("sample_count"))
        if manifest_total is not None and int(manifest_total) != len(sample_ids):
            raise ValueError(
                f"Candidate manifest total_count={manifest_total} does not match "
                f"label_count={len(sample_ids)}."
            )
        if manifest.get("audit_passed") is not True:
            raise ValueError(
                f"Candidate manifest does not report audit_passed=true: "
                f"{manifest_path}"
            )

    replacement_count: int | None = None
    provenance_path = csv_path.parent / "replacement_provenance.csv"
    if provenance_path.is_file():
        with provenance_path.open("r", newline="", encoding="utf-8-sig") as handle:
            replacement_count = sum(1 for _row in csv.DictReader(handle))

    return TrainingDataIdentity(
        csv_path=csv_path,
        npy_dir=npy_dir,
        fields_dir=fields_dir,
        label_count=len(sample_ids),
        unique_sample_count=len(unique_sample_ids),
        matching_image_count=matching_image_count,
        matching_field_count=matching_field_count,
        image_file_count=sum(path.suffix in {".npy", ".png"} for path in npy_dir.iterdir() if path.is_file()),
        field_file_count=sum(1 for _path in fields_dir.glob("*.npz")),
        labels_sha256=_sha256(csv_path),
        method_counts=method_counts,
        manifest_path=manifest_path if manifest_path.is_file() else None,
        manifest=manifest,
        replacement_count=replacement_count,
    )


def print_training_data_identity(identity: TrainingDataIdentity) -> None:
    """Log the training data identifiers."""

    print("=" * 72)
    print("TRAINING DATA SOURCE (resolved on this machine)")
    print(f"  labels_csv : {identity.csv_path}")
    print(f"  images_dir: {identity.npy_dir}")
    print(f"  fields_dir: {identity.fields_dir}")
    print(
        "  labels     : "
        f"rows={identity.label_count} | unique={identity.unique_sample_count} | "
        f"sha256={identity.labels_sha256}"
    )
    print(
        "  artifacts  : "
        f"referenced_images={identity.matching_image_count}/"
        f"{identity.label_count} | directory_images={identity.image_file_count} | "
        f"referenced_fields={identity.matching_field_count}/"
        f"{identity.label_count} | directory_fields={identity.field_file_count}"
    )
    if identity.method_counts:
        method_text = ", ".join(
            f"{method}={count}"
            for method, count in identity.method_counts.items()
        )
        print(f"  methods    : {method_text}")
    if identity.manifest_path is not None and identity.manifest is not None:
        manifest = identity.manifest
        print(f"  manifest   : {identity.manifest_path}")
        print(
            "  candidate  : "
            f"total_count={manifest.get('total_count', manifest.get('sample_count'))} | "
            f"base_count={manifest.get('base_count', 'n/a')} | "
            f"replacement_count={manifest.get('replacement_count', 'n/a')} | "
            f"audit_passed={manifest.get('audit_passed')} | "
            f"canonical_dataset_modified="
            f"{manifest.get('canonical_dataset_modified', 'n/a')}"
        )
    else:
        print("  manifest   : not found (generic dataset)")
    if identity.replacement_count is not None:
        print(f"  provenance : accepted_replacements={identity.replacement_count}")
    print("DATASET VERIFICATION: PASS")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-path", type=Path, default=CSV_PATH)
    parser.add_argument("--npy-dir", type=Path, default=NPY_DIR)
    parser.add_argument("--fields-dir", type=Path, default=FIELDS_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--plot-path", type=Path, default=PLOT_PATH)
    parser.add_argument("--field-plot-path", type=Path, default=FIELD_PLOT_PATH)
    parser.add_argument("--test-plot-path", type=Path, default=TEST_PLOT_PATH)
    parser.add_argument("--test-field-plot-path", type=Path, default=TEST_FIELD_PLOT_PATH)
    parser.add_argument("--history-csv-path", type=Path, default=HISTORY_CSV_PATH)
    parser.add_argument("--test-prediction-csv-path", type=Path, default=TEST_PREDICTION_CSV_PATH)
    parser.add_argument("--test-metrics-path", type=Path, default=TEST_METRICS_PATH)
    parser.add_argument("--curve-path", type=Path, default=CURVE_PATH)
    parser.add_argument(
        "--skip-artifacts",
        action="store_true",
        help="Run training and metrics without saving weights, plots, or CSV history.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--split-strategy",
        choices=("stratified", "random"),
        default=SPLIT_STRATEGY,
        help="How to choose train/validation/test samples.",
    )
    parser.add_argument(
        "--stratify-bins",
        type=int,
        default=STRATIFY_BINS,
        help="Number of log10(k) and porosity quantile bins used by stratified splitting.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=ROOT_DIR / "data" / "synthetic" / "split_manifest.csv",
        help=(
            "Optional CSV with sample_id, split, and split_position. "
            "When provided, it overrides generated random/stratified membership."
        ),
    )
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument(
        "--input-mode",
        choices=("pore", "pore-valid"),
        default="pore",
        help=(
            "PINN input channels. 'pore' uses the binary pore image only; "
            "'pore-valid' appends the COMSOL valid/fluid mask as a second channel."
        ),
    )
    parser.add_argument(
        "--no-coordinate-channels",
        action="store_true",
        help=(
            "Disable explicit x/y coordinate channels in the field predictor. "
            "Coordinates are enabled by default because the pressure-drop "
            "direction and impermeable top/bottom boundaries are spatially fixed."
        ),
    )
    parser.add_argument(
        "--soft-solid-velocity",
        action="store_true",
        help="Allow predicted velocities in solid pixels.",
    )
    parser.add_argument(
        "--require-all-fields",
        action="store_true",
        help="Require every row in the label CSV to have a matching field NPZ file.",
    )
    parser.add_argument(
        "--allow-inconsistent-targets",
        action="store_true",
        help=(
            "Continue even when COMSOL target fields fail the steady residual "
            "or Darcy-label scale checks."
        ),
    )
    parser.add_argument("--pressure-weight", type=float, default=DEFAULT_PRESSURE_WEIGHT)
    parser.add_argument(
        "--pressure-gradient-weight",
        type=float,
        default=DEFAULT_PRESSURE_GRADIENT_WEIGHT,
        help=(
            "Weight for matching COMSOL pressure-gradient fields. This keeps "
            "velocity predictions tied to the pressure-driven Stokes balance."
        ),
    )
    parser.add_argument("--speed-weight", type=float, default=DEFAULT_SPEED_WEIGHT)
    parser.add_argument("--component-weight", type=float, default=DEFAULT_COMPONENT_WEIGHT)
    parser.add_argument(
        "--flow-rate-weight",
        type=float,
        default=DEFAULT_FLOW_RATE_WEIGHT,
        help=(
            "Weight for the log10 Darcy flux data loss. This preserves velocity "
            "magnitude differences under fixed pressure-drop training."
        ),
    )
    parser.add_argument(
        "--flow-contrast-weight",
        type=float,
        default=DEFAULT_FLOW_CONTRAST_WEIGHT,
        help=(
            "Weight for matching pairwise log10 Darcy-flux differences within "
            "a batch. This preserves sample-to-sample permeability contrast."
        ),
    )
    parser.add_argument(
        "--flow-loss-scale",
        type=float,
        default=None,
        help=(
            "Optional dimensionless Darcy-flux scale for the asinh flow losses. "
            "When omitted it is estimated from the training target fluxes."
        ),
    )
    parser.add_argument(
        "--velocity-bias-init",
        choices=("auto", "zero"),
        default="auto",
        help=(
            "Set the initial velocity output bias from training targets (auto) or to zero."
        ),
    )
    parser.add_argument("--continuity-weight", type=float, default=DEFAULT_CONTINUITY_WEIGHT)
    parser.add_argument(
        "--continuity-loss-transform",
        choices=("raw", "log_relative"),
        default=DEFAULT_CONTINUITY_LOSS_TRANSFORM,
        help=(
            "Transform applied to the raw steady continuity residual before "
            "it is weighted in the training loss. log_relative uses the "
            "COMSOL target residual as the numerical residual floor."
        ),
    )
    parser.add_argument(
        "--continuity-loss-scale",
        type=float,
        default=None,
        help=(
            "Optional raw continuity residual scale used by "
            "--continuity-loss-transform log_relative. When omitted it is "
            "estimated from the training target fields."
        ),
    )
    parser.add_argument(
        "--continuity-loss-scale-factor",
        type=float,
        default=DEFAULT_CONTINUITY_LOSS_SCALE_FACTOR,
        help=(
            "Multiplier applied to the automatically estimated continuity "
            "residual floor."
        ),
    )
    parser.add_argument(
        "--momentum-weight",
        type=float,
        default=DEFAULT_MOMENTUM_WEIGHT,
        help=(
            "Final weight for the transformed steady momentum residual. The "
            "actual training weight can start lower and ramp up according to "
            "--momentum-start-weight, --momentum-warmup-epochs, and "
            "--momentum-ramp-epochs."
        ),
    )
    parser.add_argument(
        "--momentum-start-weight",
        type=float,
        default=DEFAULT_MOMENTUM_START_WEIGHT,
        help=(
            "Initial momentum residual weight used during the warmup period. "
            "Use the same value as --momentum-weight to disable staged physics."
        ),
    )
    parser.add_argument(
        "--momentum-warmup-epochs",
        type=int,
        default=DEFAULT_MOMENTUM_WARMUP_EPOCHS,
        help="Number of initial epochs to keep --momentum-start-weight fixed.",
    )
    parser.add_argument(
        "--momentum-ramp-epochs",
        type=int,
        default=DEFAULT_MOMENTUM_RAMP_EPOCHS,
        help=(
            "Number of epochs used to linearly ramp from "
            "--momentum-start-weight to --momentum-weight after warmup."
        ),
    )
    parser.add_argument(
        "--momentum-loss-transform",
        choices=("raw", "log_relative"),
        default=DEFAULT_MOMENTUM_LOSS_TRANSFORM,
        help=(
            "Transform applied to the raw steady momentum residual before it "
            "is weighted in the training loss. log_relative uses the COMSOL "
            "target residual as a scale so the physics term remains audible "
            "near convergence without dominating early epochs."
        ),
    )
    parser.add_argument(
        "--momentum-loss-scale",
        type=float,
        default=None,
        help=(
            "Optional raw momentum residual scale used by --momentum-loss-transform "
            "log_relative. When omitted it is estimated from the training target fields."
        ),
    )
    parser.add_argument(
        "--momentum-loss-scale-factor",
        type=float,
        default=DEFAULT_MOMENTUM_LOSS_SCALE_FACTOR,
        help="Multiplier applied to the automatically estimated momentum residual scale.",
    )
    parser.add_argument(
        "--flux-conservation-weight",
        type=float,
        default=DEFAULT_FLUX_CONSERVATION_WEIGHT,
        help="Weight for the conservation loss on predicted flux across streamwise slices.",
    )
    parser.add_argument(
        "--interface-no-slip-weight",
        type=float,
        default=DEFAULT_INTERFACE_NO_SLIP_WEIGHT,
        help=(
            "Weight for penalizing velocity in pore pixels adjacent to solid "
            "pixels, approximating no-slip behavior on pixelized pore walls."
        ),
    )
    parser.add_argument("--pressure-bc-weight", type=float, default=DEFAULT_PRESSURE_BC_WEIGHT)
    parser.add_argument("--wall-weight", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--selection-metric",
        choices=("field_score", "pinn_score", "derived_k_rmse", "val_total"),
        default=DEFAULT_SELECTION_METRIC,
        help=(
            "Metric used for checkpoint selection, LR scheduling, and early "
            "stopping. The default follows velocity-field and physics quality; "
            "derived permeability is reported separately."
        ),
    )
    parser.add_argument("--reynolds-number", type=float, default=1.0)
    parser.add_argument(
        "--include-convection",
        action="store_true",
        help="Include steady advective terms. The default is the creeping-flow Stokes form.",
    )
    parser.add_argument("--pressure-in", type=float, default=1.0)
    parser.add_argument("--pressure-out", type=float, default=0.0)
    parser.add_argument("--boundary-width", type=int, default=2)
    parser.add_argument("--viscosity", type=float, default=DEFAULT_VISCOSITY)
    parser.add_argument(
        "--characteristic-length",
        type=float,
        default=DEFAULT_CHARACTERISTIC_LENGTH,
        help=(
            "Physical characteristic length L0 in meters used to scale the "
            "steady flow fields. Current COMSOL templates use a 1 mm domain."
        ),
    )
    parser.add_argument(
        "--velocity-scale",
        type=float,
        default=None,
        help=(
            "Optional characteristic velocity U0 in m/s for the dimensionless "
            "field representation and PDE residual. When omitted it is derived "
            "from pressure_scale * L0 / viscosity."
        ),
    )
    parser.add_argument(
        "--velocity-loss-scale",
        type=float,
        default=None,
        help=(
            "Optional physical velocity scale in m/s used only to normalize "
            "velocity data losses. When omitted it is robustly estimated from "
            "the training target fields."
        ),
    )
    parser.add_argument(
        "--pressure-scale",
        type=float,
        default=None,
        help=(
            "Optional characteristic pressure P0 in Pa. When omitted the "
            "absolute inlet/outlet pressure difference is used."
        ),
    )
    parser.add_argument(
        "--domain-length",
        type=float,
        default=None,
        help=(
            "Physical domain length in meters used when deriving permeability "
            "from predicted Darcy flux. Defaults to --characteristic-length."
        ),
    )
    parser.add_argument(
        "--pressure-drop",
        type=float,
        default=1.0,
        help="Pressure drop used when deriving permeability from predicted mean velocity.",
    )
    return parser.parse_args()


def build_flow_field_scales(args: argparse.Namespace) -> FlowFieldScales:
    """Build dimensionless field scales consistent with steady momentum residuals."""
    if args.characteristic_length <= 0:
        raise ValueError("--characteristic-length must be positive.")
    if args.viscosity <= 0:
        raise ValueError("--viscosity must be positive.")

    pressure_scale = args.pressure_scale
    if pressure_scale is None:
        pressure_scale = abs(float(args.pressure_in) - float(args.pressure_out))
        if pressure_scale <= MIN_SCALE:
            pressure_scale = abs(float(args.pressure_drop))
    if pressure_scale is None or pressure_scale <= MIN_SCALE:
        raise ValueError(
            "A positive pressure scale is required. Set --pressure-scale or "
            "use different inlet/outlet pressures."
        )

    velocity_scale = args.velocity_scale
    if velocity_scale is None:
        velocity_scale = pressure_scale * args.characteristic_length / args.viscosity
    if velocity_scale <= MIN_SCALE:
        raise ValueError("--velocity-scale must be positive when provided.")

    pressure_gradient_factor = (
        pressure_scale * args.characteristic_length / (args.viscosity * velocity_scale)
    )
    return FlowFieldScales(
        length=float(args.characteristic_length),
        velocity=float(velocity_scale),
        pressure=float(pressure_scale),
        pressure_reference=float(args.pressure_out),
        pressure_gradient_factor=float(pressure_gradient_factor),
    )


def dimensionless_pressure_value(value: float, scales: FlowFieldScales) -> float:
    return (float(value) - scales.pressure_reference) / scales.pressure


def resolve_domain_length(args: argparse.Namespace) -> float:
    """Use one physical length consistently for field scaling and Darcy law."""
    domain_length = args.characteristic_length if args.domain_length is None else args.domain_length
    if domain_length <= MIN_SCALE:
        raise ValueError("--domain-length must be positive when provided.")
    return float(domain_length)


def fields_to_device(
    fields: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in fields.items()}


def field_targets(
    fields: dict[str, torch.Tensor],
    dtype: torch.dtype,
    scales: FlowFieldScales,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pressure = fields["pressure"].unsqueeze(1).to(dtype=dtype)
    pressure = (pressure - scales.pressure_reference) / scales.pressure
    velocity_x = fields["velocity_x"].unsqueeze(1).to(dtype=dtype) / scales.velocity
    velocity_y = fields["velocity_y"].unsqueeze(1).to(dtype=dtype) / scales.velocity
    valid_mask = fields["valid_mask"].unsqueeze(1).to(dtype=dtype)
    return pressure, velocity_x, velocity_y, valid_mask


def pressure_gradient_targets(
    fields: dict[str, torch.Tensor],
    dtype: torch.dtype,
    scales: FlowFieldScales,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_scale = scales.length / scales.pressure
    pressure_grad_x = fields["pressure_grad_x"].unsqueeze(1).to(dtype=dtype) * grad_scale
    pressure_grad_y = fields["pressure_grad_y"].unsqueeze(1).to(dtype=dtype) * grad_scale
    return pressure_grad_x, pressure_grad_y


def masked_average(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.shape[1] == 1 and values.shape[1] != 1:
        mask = mask.expand_as(values)
    denominator = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denominator


def masked_mean_by_sample(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denominator = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return (values * mask).sum(dim=(1, 2, 3)) / denominator


def superficial_mean_by_sample(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average a pore velocity over the full domain to obtain Darcy flux."""
    if mask.shape[1] == 1 and values.shape[1] != 1:
        mask = mask.expand_as(values)
    denominator = max(values[0].numel(), 1)
    return (values * mask).sum(dim=(1, 2, 3)) / denominator


def masked_smooth_l1(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    loss_map = F.smooth_l1_loss(predictions, targets, reduction="none")
    return masked_average(loss_map, mask)


def masked_mse(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_average(values.square(), mask)


def scheduled_momentum_weight(args: argparse.Namespace, epoch: int) -> float:
    """Return the staged momentum weight used for the current training epoch."""
    final_weight = float(args.momentum_weight)
    start_weight = float(getattr(args, "momentum_start_weight", final_weight))
    warmup_epochs = int(getattr(args, "momentum_warmup_epochs", 0))
    ramp_epochs = int(getattr(args, "momentum_ramp_epochs", 0))

    if epoch <= warmup_epochs:
        return start_weight
    if ramp_epochs <= 0:
        return final_weight

    progress = min(max((epoch - warmup_epochs) / ramp_epochs, 0.0), 1.0)
    return start_weight + progress * (final_weight - start_weight)


def active_momentum_weight(args: argparse.Namespace) -> float:
    """Training-time momentum weight, falling back to the final configured value."""
    return float(getattr(args, "active_momentum_weight", args.momentum_weight))


def transform_residual_loss(
    raw_residual_loss: torch.Tensor,
    residual_loss_scale: float | None,
    residual_loss_transform: str,
    scale_argument: str,
) -> torch.Tensor:
    """Keep raw residuals interpretable while scaling by the numerical floor."""
    if residual_loss_transform == "raw":
        return raw_residual_loss
    if residual_loss_transform != "log_relative":
        raise ValueError(f"Unsupported residual loss transform: {residual_loss_transform}")
    if residual_loss_scale is None or residual_loss_scale <= MIN_SCALE:
        raise ValueError(
            f"{scale_argument} must be positive when using "
            "a log_relative residual loss transform."
        )
    scale = raw_residual_loss.new_tensor(float(residual_loss_scale))
    return torch.log1p(raw_residual_loss / scale)


def transform_momentum_loss(
    raw_momentum_loss: torch.Tensor,
    momentum_loss_scale: float | None,
    momentum_loss_transform: str,
) -> torch.Tensor:
    return transform_residual_loss(
        raw_momentum_loss,
        momentum_loss_scale,
        momentum_loss_transform,
        "--momentum-loss-scale",
    )


def log10_abs(values: torch.Tensor, floor: float = MIN_SCALE) -> torch.Tensor:
    return torch.log10(values.abs().clamp_min(floor))


def asinh_decades(values: torch.Tensor, scale: float) -> torch.Tensor:
    """Signed log-like transform with nonzero gradient at zero flux."""
    scale = max(float(scale), MIN_SCALE)
    return torch.asinh(values / scale) / np.log(10.0)


def estimate_velocity_loss_scale(data_loader, percentile: float = 50.0) -> float:
    """Estimate a robust physical velocity scale from training target fields."""
    sample_speeds: list[float] = []
    with torch.no_grad():
        for _images, _labels, fields in data_loader:
            velocity_x = fields["velocity_x"].unsqueeze(1).to(dtype=torch.float32)
            velocity_y = fields["velocity_y"].unsqueeze(1).to(dtype=torch.float32)
            valid_mask = fields["valid_mask"].unsqueeze(1).to(dtype=torch.float32)
            speed = torch.sqrt(velocity_x.square() + velocity_y.square() + 1e-30)
            mean_speed = masked_mean_by_sample(speed, valid_mask)
            positive_speed = mean_speed[mean_speed > MIN_SCALE]
            sample_speeds.extend(positive_speed.cpu().numpy().ravel())

    if not sample_speeds:
        raise ValueError(
            "Could not estimate --velocity-loss-scale because all training "
            "target velocities are zero or invalid."
        )
    velocity_scale = float(np.percentile(np.asarray(sample_speeds), percentile))
    if velocity_scale <= MIN_SCALE:
        raise ValueError("Estimated --velocity-loss-scale is not positive.")
    return velocity_scale


def estimate_flow_loss_scale(
    data_loader,
    scales: FlowFieldScales,
    percentile: float = FLOW_LOSS_SCALE_PERCENTILE,
    fraction: float = FLOW_LOSS_SCALE_FRACTION,
) -> float:
    """Estimate a dimensionless Darcy-flux scale for stable log-like losses."""
    fluxes: list[float] = []
    with torch.no_grad():
        for _images, _labels, fields in data_loader:
            velocity_x = fields["velocity_x"].unsqueeze(1).to(dtype=torch.float32) / scales.velocity
            valid_mask = fields["valid_mask"].unsqueeze(1).to(dtype=torch.float32)
            flux = superficial_mean_by_sample(velocity_x, valid_mask).abs()
            positive_flux = flux[flux > MIN_SCALE]
            fluxes.extend(positive_flux.cpu().numpy().ravel())

    if not fluxes:
        raise ValueError(
            "Could not estimate --flow-loss-scale because all training "
            "target Darcy fluxes are zero or invalid."
        )
    flow_scale = float(np.percentile(np.asarray(fluxes), percentile)) * float(fraction)
    if flow_scale <= MIN_SCALE:
        flow_scale = float(np.min(np.asarray(fluxes)))
    if flow_scale <= MIN_SCALE:
        raise ValueError("Estimated --flow-loss-scale is not positive.")
    return flow_scale


def estimate_velocity_bias_init(
    data_loader,
    scales: FlowFieldScales,
) -> tuple[float, float]:
    """Use target field means to avoid a zero-flux dead start."""
    mean_u_values: list[float] = []
    mean_v_values: list[float] = []
    with torch.no_grad():
        for _images, _labels, fields in data_loader:
            velocity_x = fields["velocity_x"].unsqueeze(1).to(dtype=torch.float32) / scales.velocity
            velocity_y = fields["velocity_y"].unsqueeze(1).to(dtype=torch.float32) / scales.velocity
            valid_mask = fields["valid_mask"].unsqueeze(1).to(dtype=torch.float32)
            mean_u_values.extend(masked_mean_by_sample(velocity_x, valid_mask).cpu().numpy().ravel())
            mean_v_values.extend(masked_mean_by_sample(velocity_y, valid_mask).cpu().numpy().ravel())

    if not mean_u_values:
        return 0.0, 0.0
    return (
        float(np.median(np.asarray(mean_u_values, dtype=float))),
        float(np.median(np.asarray(mean_v_values, dtype=float))),
    )


def initialize_velocity_bias(
    model: SteadyStateFlowPINNCNN,
    data_loader,
    scales: FlowFieldScales,
    mode: str,
) -> tuple[float, float]:
    if mode == "zero":
        return 0.0, 0.0
    if model.head.bias is None:
        return 0.0, 0.0

    bias_u, bias_v = estimate_velocity_bias_init(data_loader, scales)
    with torch.no_grad():
        model.head.bias[1] = bias_u
        model.head.bias[2] = bias_v
    return bias_u, bias_v


def dimensionless_velocity_loss_scale(
    args: argparse.Namespace,
    scales: FlowFieldScales,
) -> float:
    """Return the velocity data-loss scale in model output units."""
    velocity_loss_scale = getattr(args, "velocity_loss_scale", None)
    if velocity_loss_scale is None:
        return 1.0
    if velocity_loss_scale <= MIN_SCALE:
        raise ValueError("--velocity-loss-scale must be positive when provided.")
    return max(float(velocity_loss_scale) / scales.velocity, MIN_SCALE)


def log_flow_rate_loss(
    predicted_u: torch.Tensor,
    target_u: torch.Tensor,
    valid_mask: torch.Tensor,
    flow_loss_scale: float = 1e-6,
) -> torch.Tensor:
    """Compare signed Darcy fluxes on a differentiable log-like scale."""
    predicted_flux = superficial_mean_by_sample(predicted_u, valid_mask)
    target_flux = superficial_mean_by_sample(target_u, valid_mask)
    return F.smooth_l1_loss(
        asinh_decades(predicted_flux, flow_loss_scale),
        asinh_decades(target_flux, flow_loss_scale),
    )


def log_flow_contrast_loss(
    predicted_u: torch.Tensor,
    target_u: torch.Tensor,
    valid_mask: torch.Tensor,
    flow_loss_scale: float = 1e-6,
) -> torch.Tensor:
    """Match sample-to-sample Darcy-flux contrast within a mini-batch."""
    predicted_log_flux = asinh_decades(
        superficial_mean_by_sample(predicted_u, valid_mask),
        flow_loss_scale,
    )
    target_log_flux = asinh_decades(
        superficial_mean_by_sample(target_u, valid_mask),
        flow_loss_scale,
    )
    batch_size = predicted_log_flux.numel()
    if batch_size < 2:
        return predicted_log_flux.new_zeros(())

    predicted_delta = predicted_log_flux[:, None] - predicted_log_flux[None, :]
    target_delta = target_log_flux[:, None] - target_log_flux[None, :]
    pair_mask = torch.triu(
        torch.ones(
            (batch_size, batch_size),
            dtype=torch.bool,
            device=predicted_log_flux.device,
        ),
        diagonal=1,
    )
    return F.smooth_l1_loss(predicted_delta[pair_mask], target_delta[pair_mask])


def column_superficial_flux(
    velocity_x: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return x-flux per column, averaged over the full image height."""
    if valid_mask.shape[1] == 1 and velocity_x.shape[1] != 1:
        valid_mask = valid_mask.expand_as(velocity_x)
    height = max(int(velocity_x.shape[-2]), 1)
    flux = (velocity_x * valid_mask).sum(dim=2) / height
    active_columns = (valid_mask.sum(dim=2) > 0.5).to(dtype=velocity_x.dtype)
    return flux, active_columns


def flux_conservation_loss(
    predicted_u: torch.Tensor,
    valid_mask: torch.Tensor,
    flow_loss_scale: float = 1e-6,
) -> torch.Tensor:
    """Penalize streamwise changes in Darcy flux for steady incompressible flow."""
    flux_profile, active_columns = column_superficial_flux(predicted_u, valid_mask)
    if active_columns.sum().item() <= 0:
        return predicted_u.new_zeros(())

    transformed = asinh_decades(flux_profile, flow_loss_scale)
    denominator = active_columns.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    mean_flux = (transformed * active_columns).sum(dim=(1, 2), keepdim=True) / denominator
    return masked_smooth_l1(
        transformed,
        mean_flux.expand_as(transformed),
        active_columns,
    )


def interface_no_slip_loss(
    predicted_u: torch.Tensor,
    predicted_v: torch.Tensor,
    valid_mask: torch.Tensor,
    velocity_scale: float,
) -> torch.Tensor:
    """Approximate no-slip on pixelized pore walls from the binary fluid mask."""
    fluid = (valid_mask > 0.5).to(dtype=predicted_u.dtype)
    solid = 1.0 - fluid
    near_solid = (F.max_pool2d(solid, kernel_size=3, stride=1, padding=1) > 0.5).to(
        dtype=predicted_u.dtype
    )
    wall_fluid = fluid * near_solid
    velocity_scale = max(float(velocity_scale), MIN_SCALE)
    scaled_u = predicted_u / velocity_scale
    scaled_v = predicted_v / velocity_scale
    return 0.5 * (
        masked_smooth_l1(scaled_u, torch.zeros_like(scaled_u), wall_fluid)
        + masked_smooth_l1(scaled_v, torch.zeros_like(scaled_v), wall_fluid)
    )


def conv3x3(field: torch.Tensor, kernel: list[list[float]], scale: float) -> torch.Tensor:
    weight = field.new_tensor(kernel).view(1, 1, 3, 3) * scale
    return F.conv2d(field, weight, padding=1)


def sobel_gradients(
    field: torch.Tensor,
    dx: float,
    dy: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = conv3x3(
        field,
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        1.0 / (8.0 * dx),
    )
    grad_y = conv3x3(
        field,
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        1.0 / (8.0 * dy),
    )
    return grad_x, grad_y


def laplacian(field: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    second_x = conv3x3(
        field,
        [[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]],
        1.0 / (dx * dx),
    )
    second_y = conv3x3(
        field,
        [[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]],
        1.0 / (dy * dy),
    )
    return second_x + second_y


def eroded_fluid_mask(mask: torch.Tensor) -> torch.Tensor:
    eroded = (F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1) > 0.999).to(mask.dtype)
    eroded = eroded.clone()
    eroded[..., 0, :] = 0.0
    eroded[..., -1, :] = 0.0
    eroded[..., :, 0] = 0.0
    eroded[..., :, -1] = 0.0
    return eroded


def boundary_losses(
    prediction: torch.Tensor,
    image: torch.Tensor,
    pressure_in: float,
    pressure_out: float,
    boundary_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pressure = prediction[:, 0:1]
    velocity_x = prediction[:, 1:2]
    velocity_y = prediction[:, 2:3]
    fluid = (image[:, 0:1] > 0.5).to(dtype=prediction.dtype)
    solid = 1.0 - fluid
    edge = max(1, min(boundary_width, image.shape[-1], image.shape[-2]))

    inlet_mask = fluid[..., :, :edge]
    outlet_mask = fluid[..., :, -edge:]
    inlet_loss = masked_smooth_l1(
        pressure[..., :, :edge],
        pressure.new_full(pressure[..., :, :edge].shape, pressure_in),
        inlet_mask,
    )
    outlet_loss = masked_smooth_l1(
        pressure[..., :, -edge:],
        pressure.new_full(pressure[..., :, -edge:].shape, pressure_out),
        outlet_mask,
    )

    solid_velocity = masked_mse(velocity_x, solid) + masked_mse(velocity_y, solid)
    top_mask = fluid[..., :edge, :]
    bottom_mask = fluid[..., -edge:, :]
    top_bottom_velocity = masked_mse(velocity_x[..., :edge, :], top_mask)
    top_bottom_velocity = top_bottom_velocity + masked_mse(
        velocity_y[..., :edge, :],
        top_mask,
    )
    top_bottom_velocity = top_bottom_velocity + masked_mse(
        velocity_x[..., -edge:, :],
        bottom_mask,
    )
    top_bottom_velocity = top_bottom_velocity + masked_mse(
        velocity_y[..., -edge:, :],
        bottom_mask,
    )
    return inlet_loss + outlet_loss, solid_velocity + top_bottom_velocity


def steady_residual_losses(
    prediction: torch.Tensor,
    valid_mask: torch.Tensor,
    scales: FlowFieldScales,
    reynolds_number: float,
    include_convection: bool,
    continuity_loss_scale: float | None = None,
    continuity_loss_transform: str = "raw",
    momentum_loss_scale: float | None = None,
    momentum_loss_transform: str = "raw",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pressure = prediction[:, 0:1]
    velocity_x = prediction[:, 1:2]
    velocity_y = prediction[:, 2:3]
    height, width = prediction.shape[-2:]
    dx = 1.0 / max(width - 1, 1)
    dy = 1.0 / max(height - 1, 1)
    reynolds = max(float(reynolds_number), 1e-8)

    dp_dx, dp_dy = sobel_gradients(pressure, dx, dy)
    du_dx, du_dy = sobel_gradients(velocity_x, dx, dy)
    dv_dx, dv_dy = sobel_gradients(velocity_y, dx, dy)
    laplace_u = laplacian(velocity_x, dx, dy)
    laplace_v = laplacian(velocity_y, dx, dy)

    continuity = du_dx + dv_dy
    if include_convection:
        advective_u = velocity_x * du_dx + velocity_y * du_dy
        advective_v = velocity_x * dv_dx + velocity_y * dv_dy
    else:
        advective_u = torch.zeros_like(velocity_x)
        advective_v = torch.zeros_like(velocity_y)

    stokes_x = scales.pressure_gradient_factor * dp_dx - laplace_u
    stokes_y = scales.pressure_gradient_factor * dp_dy - laplace_v
    if include_convection:
        momentum_x = advective_u + stokes_x / reynolds
        momentum_y = advective_v + stokes_y / reynolds
    else:
        momentum_x = stokes_x
        momentum_y = stokes_y
    residual_mask = eroded_fluid_mask(valid_mask)
    raw_continuity_loss = masked_mse(continuity, residual_mask)
    raw_momentum_loss = 0.5 * (
        masked_mse(momentum_x, residual_mask)
        + masked_mse(momentum_y, residual_mask)
    )
    continuity_loss = transform_residual_loss(
        raw_continuity_loss,
        continuity_loss_scale,
        continuity_loss_transform,
        "--continuity-loss-scale",
    )
    momentum_loss = transform_momentum_loss(
        raw_momentum_loss,
        momentum_loss_scale,
        momentum_loss_transform,
    )
    return raw_continuity_loss, raw_momentum_loss, continuity_loss, momentum_loss


def compute_losses(
    prediction: torch.Tensor,
    images: torch.Tensor,
    fields: dict[str, torch.Tensor],
    args: argparse.Namespace,
    scales: FlowFieldScales,
) -> dict[str, torch.Tensor]:
    target_pressure, target_u, target_v, valid_mask = field_targets(
        fields,
        prediction.dtype,
        scales,
    )
    predicted_pressure = prediction[:, 0:1]
    predicted_u = prediction[:, 1:2]
    predicted_v = prediction[:, 2:3]
    velocity_data_scale = dimensionless_velocity_loss_scale(args, scales)

    pressure_data = masked_smooth_l1(predicted_pressure, target_pressure, valid_mask)
    target_dp_dx, target_dp_dy = pressure_gradient_targets(
        fields,
        prediction.dtype,
        scales,
    )
    height, width = prediction.shape[-2:]
    dx = 1.0 / max(width - 1, 1)
    dy = 1.0 / max(height - 1, 1)
    predicted_dp_dx, predicted_dp_dy = sobel_gradients(predicted_pressure, dx, dy)
    gradient_mask = eroded_fluid_mask(valid_mask)
    pressure_gradient_data = 0.5 * (
        masked_smooth_l1(predicted_dp_dx, target_dp_dx, gradient_mask)
        + masked_smooth_l1(predicted_dp_dy, target_dp_dy, gradient_mask)
    )
    predicted_speed = torch.sqrt(predicted_u.square() + predicted_v.square() + 1e-12)
    target_speed = torch.sqrt(target_u.square() + target_v.square() + 1e-12)
    speed_data = masked_smooth_l1(
        predicted_speed / velocity_data_scale,
        target_speed / velocity_data_scale,
        valid_mask,
    )
    component_data = 0.5 * (
        masked_smooth_l1(
            predicted_u / velocity_data_scale,
            target_u / velocity_data_scale,
            valid_mask,
        )
        + masked_smooth_l1(
            predicted_v / velocity_data_scale,
            target_v / velocity_data_scale,
            valid_mask,
        )
    )
    flow_rate_data = log_flow_rate_loss(
        predicted_u,
        target_u,
        valid_mask,
        flow_loss_scale=args.flow_loss_scale,
    )
    flow_contrast_data = log_flow_contrast_loss(
        predicted_u,
        target_u,
        valid_mask,
        flow_loss_scale=args.flow_loss_scale,
    )
    flux_conservation = flux_conservation_loss(
        predicted_u,
        valid_mask,
        flow_loss_scale=args.flow_loss_scale,
    )
    interface_no_slip = interface_no_slip_loss(
        predicted_u,
        predicted_v,
        valid_mask,
        velocity_scale=velocity_data_scale,
    )
    continuity, momentum, continuity_loss, momentum_loss = steady_residual_losses(
        prediction,
        valid_mask,
        scales=scales,
        reynolds_number=args.reynolds_number,
        include_convection=args.include_convection,
        continuity_loss_scale=getattr(args, "continuity_loss_scale", None),
        continuity_loss_transform=getattr(args, "continuity_loss_transform", "raw"),
        momentum_loss_scale=getattr(args, "momentum_loss_scale", None),
        momentum_loss_transform=getattr(args, "momentum_loss_transform", "raw"),
    )
    pressure_bc, wall_velocity = boundary_losses(
        prediction,
        images,
        pressure_in=dimensionless_pressure_value(args.pressure_in, scales),
        pressure_out=dimensionless_pressure_value(args.pressure_out, scales),
        boundary_width=args.boundary_width,
    )

    total = (
        args.pressure_weight * pressure_data
        + args.pressure_gradient_weight * pressure_gradient_data
        + args.speed_weight * speed_data
        + args.component_weight * component_data
        + args.flow_rate_weight * flow_rate_data
        + args.flow_contrast_weight * flow_contrast_data
        + args.continuity_weight * continuity_loss
        + active_momentum_weight(args) * momentum_loss
        + getattr(args, "flux_conservation_weight", DEFAULT_FLUX_CONSERVATION_WEIGHT)
        * flux_conservation
        + getattr(args, "interface_no_slip_weight", DEFAULT_INTERFACE_NO_SLIP_WEIGHT)
        * interface_no_slip
        + args.pressure_bc_weight * pressure_bc
        + args.wall_weight * wall_velocity
    )
    return {
        "total": total,
        "pressure_data": pressure_data,
        "pressure_gradient_data": pressure_gradient_data,
        "speed_data": speed_data,
        "component_data": component_data,
        "flow_rate_data": flow_rate_data,
        "flow_contrast_data": flow_contrast_data,
        "continuity": continuity,
        "continuity_loss": continuity_loss,
        "momentum": momentum,
        "momentum_loss": momentum_loss,
        "flux_conservation": flux_conservation,
        "interface_no_slip": interface_no_slip,
        "pressure_bc": pressure_bc,
        "wall_velocity": wall_velocity,
    }


def run_epoch(
    model: nn.Module,
    data_loader,
    device: torch.device,
    args: argparse.Namespace,
    scales: FlowFieldScales,
    optimizer: optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    totals: dict[str, float] = {}
    sample_count = 0

    for images, _labels, fields in data_loader:
        images = images.to(device)
        fields = fields_to_device(fields, device)

        with torch.set_grad_enabled(is_training):
            prediction = model(images)
            losses = compute_losses(prediction, images, fields, args, scales)
            total_loss = losses["total"]

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

        batch_size = images.size(0)
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.item()) * batch_size
        sample_count += batch_size

    return {key: value / sample_count for key, value in totals.items()}


def loss_weights(
    args: argparse.Namespace | None = None,
    momentum_weight: float | None = None,
) -> dict[str, float]:
    if args is None:
        momentum_weight = (
            DEFAULT_MOMENTUM_WEIGHT
            if momentum_weight is None
            else float(momentum_weight)
        )
        return {
            "pressure_data": DEFAULT_PRESSURE_WEIGHT,
            "pressure_gradient_data": DEFAULT_PRESSURE_GRADIENT_WEIGHT,
            "speed_data": DEFAULT_SPEED_WEIGHT,
            "component_data": DEFAULT_COMPONENT_WEIGHT,
            "flow_rate_data": DEFAULT_FLOW_RATE_WEIGHT,
            "flow_contrast_data": DEFAULT_FLOW_CONTRAST_WEIGHT,
            "continuity_loss": DEFAULT_CONTINUITY_WEIGHT,
            "momentum_loss": momentum_weight,
            "flux_conservation": DEFAULT_FLUX_CONSERVATION_WEIGHT,
            "interface_no_slip": DEFAULT_INTERFACE_NO_SLIP_WEIGHT,
            "pressure_bc": DEFAULT_PRESSURE_BC_WEIGHT,
            "wall_velocity": 0.1,
        }
    momentum_weight = (
        active_momentum_weight(args)
        if momentum_weight is None
        else float(momentum_weight)
    )
    return {
        "pressure_data": args.pressure_weight,
        "pressure_gradient_data": args.pressure_gradient_weight,
        "speed_data": args.speed_weight,
        "component_data": args.component_weight,
        "flow_rate_data": args.flow_rate_weight,
        "flow_contrast_data": args.flow_contrast_weight,
        "continuity_loss": args.continuity_weight,
        "momentum_loss": momentum_weight,
        "flux_conservation": getattr(
            args,
            "flux_conservation_weight",
            DEFAULT_FLUX_CONSERVATION_WEIGHT,
        ),
        "interface_no_slip": getattr(
            args,
            "interface_no_slip_weight",
            DEFAULT_INTERFACE_NO_SLIP_WEIGHT,
        ),
        "pressure_bc": args.pressure_bc_weight,
        "wall_velocity": args.wall_weight,
    }


def weighted_loss_contributions(
    losses: dict[str, float],
    args: argparse.Namespace | None = None,
    momentum_weight: float | None = None,
) -> dict[str, float]:
    return {
        key: float(losses[key]) * weight
        for key, weight in loss_weights(args, momentum_weight=momentum_weight).items()
        if key in losses
    }


def checkpoint_selection_score(
    selection_metric: str,
    val_losses: dict[str, float],
    permeability_metrics: dict[str, float],
    args: argparse.Namespace | None = None,
) -> float:
    if selection_metric == "val_total":
        return float(val_losses["total"])
    if selection_metric == "derived_k_rmse":
        return float(permeability_metrics["rmse"])
    if selection_metric == "field_score":
        selection_momentum_weight = (
            None if args is None else float(args.momentum_weight)
        )
        weighted = weighted_loss_contributions(
            val_losses,
            args,
            momentum_weight=selection_momentum_weight,
        )
        if "continuity_loss" not in weighted and "continuity" in val_losses:
            weighted["continuity_loss"] = (
                float(val_losses["continuity"])
                * loss_weights(
                    args,
                    momentum_weight=selection_momentum_weight,
                )["continuity_loss"]
            )
        if "momentum_loss" not in weighted and "momentum" in val_losses:
            weighted["momentum_loss"] = (
                float(val_losses["momentum"])
                * loss_weights(
                    args,
                    momentum_weight=selection_momentum_weight,
                )["momentum_loss"]
            )
        field_terms = {
            "speed_data": 1.0,
            "component_data": 1.0,
            "flow_rate_data": 0.5,
            "flow_contrast_data": 0.5,
            "continuity_loss": 1.0,
            "momentum_loss": 1.0,
            "flux_conservation": 1.0,
            "interface_no_slip": 1.0,
            "wall_velocity": 1.0,
            "pressure_gradient_data": 0.25,
        }
        return float(
            sum(
                coefficient * weighted.get(key, 0.0)
                for key, coefficient in field_terms.items()
            )
        )
    if selection_metric == "pinn_score":
        continuity_for_score = val_losses.get(
            "continuity_loss",
            val_losses.get("continuity", 0.0),
        )
        momentum_for_score = val_losses.get("momentum_loss", val_losses["momentum"])
        return float(
            permeability_metrics["rmse"]
            + 0.5 * val_losses["pressure_data"]
            + 0.25 * val_losses["pressure_gradient_data"]
            + 0.25 * val_losses["pressure_bc"]
            + 0.01 * val_losses.get("flux_conservation", 0.0)
            + 0.01 * val_losses.get("interface_no_slip", 0.0)
            + 0.01 * continuity_for_score
            + 0.01 * momentum_for_score
        )
    raise ValueError(f"Unsupported selection metric: {selection_metric}")


def darcy_log10_permeability(
    dimensionless_u: torch.Tensor,
    flux_mask: torch.Tensor,
    scales: FlowFieldScales,
    viscosity: float,
    domain_length: float,
    pressure_drop: float,
) -> torch.Tensor:
    """Derive log10(k) from x-directed superficial flux under Darcy law."""
    pressure_delta = max(abs(float(pressure_drop)), MIN_SCALE)
    superficial_u_x = superficial_mean_by_sample(dimensionless_u, flux_mask).abs()
    physical_u_x = superficial_u_x * scales.velocity
    predicted_k = viscosity * physical_u_x * domain_length / pressure_delta
    return torch.log10(predicted_k.clamp_min(1e-30))


def predicted_log10_permeability(
    prediction: torch.Tensor,
    images: torch.Tensor,
    scales: FlowFieldScales,
    viscosity: float,
    domain_length: float,
    pressure_drop: float,
) -> torch.Tensor:
    """Compute log permeability from the predicted streamwise velocity."""
    pore_mask = images[:, :1] > 0.5
    return darcy_log10_permeability(
        prediction[:, 1:2], pore_mask, scales, viscosity, domain_length, pressure_drop
    )


def collect_permeability_predictions(
    model: nn.Module,
    data_loader,
    device: torch.device,
    scales: FlowFieldScales,
    viscosity: float,
    domain_length: float,
    pressure_drop: float,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    true_values: list[float] = []
    predicted_values: list[float] = []

    with torch.no_grad():
        for images, labels, *_ in data_loader:
            images = images.to(device)
            prediction = model(images)
            predicted_log10 = predicted_log10_permeability(
                prediction,
                images,
                scales,
                viscosity=viscosity,
                domain_length=domain_length,
                pressure_drop=pressure_drop,
            )

            true_values.extend(labels.cpu().numpy().ravel())
            predicted_values.extend(predicted_log10.cpu().numpy().ravel())

    return np.asarray(true_values), np.asarray(predicted_values)


def field_regression_metrics(
    true_values: list[np.ndarray],
    predicted_values: list[np.ndarray],
) -> dict[str, float]:
    true = np.concatenate(true_values).astype(float)
    predicted = np.concatenate(predicted_values).astype(float)
    errors = predicted - true
    sst = float(np.sum((true - true.mean()) ** 2))
    r2 = float("nan") if sst <= MIN_SCALE else float(1.0 - np.sum(errors**2) / sst)
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "r2": r2,
    }


def collect_field_prediction_metrics(
    model: nn.Module,
    data_loader,
    device: torch.device,
    scales: FlowFieldScales,
) -> dict[str, dict[str, float]]:
    model.eval()
    target_values: dict[str, list[np.ndarray]] = {
        "pressure": [],
        "speed": [],
        "velocity_x": [],
        "velocity_y": [],
    }
    predicted_values: dict[str, list[np.ndarray]] = {
        "pressure": [],
        "speed": [],
        "velocity_x": [],
        "velocity_y": [],
    }

    with torch.no_grad():
        for images, _labels, fields in data_loader:
            images = images.to(device)
            fields = fields_to_device(fields, device)
            prediction = model(images)
            target_pressure, target_u, target_v, valid_mask = field_targets(
                fields,
                prediction.dtype,
                scales,
            )
            predicted_speed = torch.sqrt(prediction[:, 1:2].square() + prediction[:, 2:3].square() + 1e-12)
            target_speed = torch.sqrt(target_u.square() + target_v.square() + 1e-12)
            mask = valid_mask.bool()

            field_pairs = {
                "pressure": (target_pressure, prediction[:, 0:1]),
                "speed": (target_speed, predicted_speed),
                "velocity_x": (target_u, prediction[:, 1:2]),
                "velocity_y": (target_v, prediction[:, 2:3]),
            }
            for key, (target, predicted) in field_pairs.items():
                target_values[key].append(target[mask].detach().cpu().numpy())
                predicted_values[key].append(predicted[mask].detach().cpu().numpy())

    return {
        key: field_regression_metrics(target_values[key], predicted_values[key])
        for key in target_values
    }


def permeability_calibration_metrics(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> dict[str, float]:
    if true_values.size < 2:
        return {"corr": float("nan"), "slope": float("nan"), "pred_std": float("nan"), "true_std": float("nan")}
    design = np.vstack([true_values, np.ones_like(true_values)]).T
    slope, intercept = np.linalg.lstsq(design, predicted_values, rcond=None)[0]
    return {
        "corr": float(np.corrcoef(true_values, predicted_values)[0, 1]),
        "slope": float(slope),
        "intercept": float(intercept),
        "pred_std": float(np.std(predicted_values)),
        "true_std": float(np.std(true_values)),
    }


def collect_target_field_diagnostics(
    data_loader,
    device: torch.device,
    args: argparse.Namespace,
    scales: FlowFieldScales,
) -> dict[str, float]:
    """Measure the reference residual floor and Darcy-label consistency on COMSOL's valid grid."""
    continuity_total = 0.0
    momentum_total = 0.0
    sample_count = 0
    true_log10: list[float] = []
    field_log10: list[float] = []
    log_flux_values: list[float] = []

    with torch.no_grad():
        for _images, labels, fields in data_loader:
            fields = fields_to_device(fields, device)
            target_pressure, target_u, target_v, valid_mask = field_targets(
                fields,
                torch.float32,
                scales,
            )
            target_prediction = torch.cat([target_pressure, target_u, target_v], dim=1)
            continuity, momentum, _continuity_loss, _momentum_loss = steady_residual_losses(
                target_prediction,
                valid_mask,
                scales=scales,
                reynolds_number=args.reynolds_number,
                include_convection=args.include_convection,
                continuity_loss_transform="raw",
                momentum_loss_transform="raw",
            )
            field_k_log10 = darcy_log10_permeability(
                target_u,
                valid_mask,
                scales,
                viscosity=args.viscosity,
                domain_length=args.domain_length,
                pressure_drop=args.pressure_drop,
            )
            target_log_flux = log10_abs(superficial_mean_by_sample(target_u, valid_mask))

            batch_size = labels.numel()
            continuity_total += float(continuity.item()) * batch_size
            momentum_total += float(momentum.item()) * batch_size
            sample_count += batch_size
            true_log10.extend(labels.cpu().numpy().ravel())
            field_log10.extend(field_k_log10.cpu().numpy().ravel())
            log_flux_values.extend(target_log_flux.cpu().numpy().ravel())

    if sample_count == 0:
        return {}

    metrics = regression_metrics(np.asarray(true_log10), np.asarray(field_log10))
    log_flux = np.asarray(log_flux_values, dtype=float)
    return {
        "continuity": continuity_total / sample_count,
        "momentum": momentum_total / sample_count,
        "darcy_k_rmse": metrics["rmse"],
        "darcy_k_mae": metrics["mae"],
        "log10_flux_min": float(np.nanmin(log_flux)),
        "log10_flux_max": float(np.nanmax(log_flux)),
    }


def print_target_field_diagnostics(
    split_name: str,
    diagnostics: dict[str, float],
) -> None:
    if not diagnostics:
        return
    print(
        f"Target field diagnostics ({split_name}) | "
        f"continuity={diagnostics['continuity']:.3e} | "
        f"momentum={diagnostics['momentum']:.3e} | "
        f"Darcy-label RMSE={diagnostics['darcy_k_rmse']:.3f} dex | "
        f"log10 flux range=[{diagnostics['log10_flux_min']:.2f}, "
        f"{diagnostics['log10_flux_max']:.2f}]"
    )
    if diagnostics["momentum"] > 1.0:
        print(
            "  [warn] COMSOL targets already have a large steady momentum "
            "residual under this scale. Check field units and "
            "--characteristic-length before tuning physics weights."
        )
    if diagnostics["darcy_k_rmse"] > 0.5:
        print(
            "  [warn] Darcy permeability reconstructed from target fields does "
            "not match labels. Check --domain-length, Darcy flux convention, "
            "and COMSOL template length units."
        )


def validate_target_field_diagnostics(
    diagnostics_by_split: dict[str, dict[str, float]],
    allow_inconsistent_targets: bool,
) -> None:
    failures: list[str] = []
    for split_name, diagnostics in diagnostics_by_split.items():
        if diagnostics.get("momentum", 0.0) > 1.0:
            failures.append(f"{split_name} target momentum residual")
        if diagnostics.get("darcy_k_rmse", 0.0) > 0.5:
            failures.append(f"{split_name} Darcy-label RMSE")

    if failures and not allow_inconsistent_targets:
        failure_summary = ", ".join(failures)
        raise ValueError(
            "Inconsistent PINN target scales detected before training: "
            f"{failure_summary}. Use one physical domain length/unit system "
            "for COMSOL fields and labels, or pass "
            "--allow-inconsistent-targets only for diagnostics."
        )


def save_training_history(history: list[dict[str, float | int]], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_pinn_training_curves(
    history: list[dict[str, float | int]],
    path: Path,
) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.asarray([row["epoch"] for row in history], dtype=float)

    def series(column: str) -> np.ndarray:
        return np.asarray([row[column] for row in history], dtype=float)

    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.0), constrained_layout=True)
    fig.suptitle("Steady CNN-PINN training curves", fontsize=13)

    axes[0, 0].plot(epochs, series("train_total"), label="Train total", linewidth=1.8)
    axes[0, 0].plot(epochs, series("val_total"), label="Validation total", linewidth=1.8)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Total loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, series("val_pressure_data"), label="Pressure", linewidth=1.8)
    axes[0, 1].plot(
        epochs,
        series("val_pressure_gradient_data"),
        label="Pressure gradient",
        linewidth=1.5,
    )
    axes[0, 1].plot(epochs, series("val_speed_data"), label="Speed", linewidth=1.8)
    axes[0, 1].plot(epochs, series("val_component_data"), label="Components", linewidth=1.5)
    axes[0, 1].plot(epochs, series("val_flow_rate_data"), label="Log Darcy flux", linewidth=1.5)
    axes[0, 1].plot(
        epochs,
        series("val_flow_contrast_data"),
        label="Log flux contrast",
        linewidth=1.5,
    )
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Field data loss")
    axes[0, 1].legend()

    axes[0, 2].plot(epochs, series("val_continuity"), label="Continuity", linewidth=1.8)
    if "val_continuity_loss" in history[0]:
        axes[0, 2].plot(
            epochs,
            series("val_continuity_loss"),
            label="Continuity loss",
            linewidth=1.5,
        )
    axes[0, 2].plot(epochs, series("val_momentum"), label="Momentum raw", linewidth=1.8)
    if "val_momentum_loss" in history[0]:
        axes[0, 2].plot(
            epochs,
            series("val_momentum_loss"),
            label="Momentum loss",
            linewidth=1.5,
        )
    if "val_flux_conservation" in history[0]:
        axes[0, 2].plot(
            epochs,
            series("val_flux_conservation"),
            label="Flux conservation",
            linewidth=1.5,
        )
    axes[0, 2].set_xlabel("Epoch")
    axes[0, 2].set_ylabel("Governing residual loss")
    axes[0, 2].set_yscale("log")
    axes[0, 2].legend()

    axes[1, 0].plot(epochs, series("val_pressure_bc"), label="Pressure BC", linewidth=1.8)
    axes[1, 0].plot(epochs, series("val_wall_velocity"), label="Wall velocity", linewidth=1.8)
    if "val_interface_no_slip" in history[0]:
        axes[1, 0].plot(
            epochs,
            series("val_interface_no_slip"),
            label="Interface no-slip",
            linewidth=1.5,
        )
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Boundary loss")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, series("val_rmse"), label="Validation RMSE", linewidth=1.8)
    axes[1, 1].plot(epochs, series("val_mae"), label="Validation MAE", linewidth=1.8)
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel(r"Derived $\log_{10}(k)$ error")
    axes[1, 1].legend()

    axes[1, 2].plot(epochs, series("val_r2"), label=r"Validation $R^2$", linewidth=1.8)
    axes[1, 2].plot(
        epochs,
        series("val_within_0_20dex"),
        label=r"Within $\pm$0.20 dex",
        linewidth=1.8,
    )
    axes[1, 2].set_xlabel("Epoch")
    axes[1, 2].set_ylabel("Score / fraction")
    axes[1, 2].legend()

    for axis in axes.ravel():
        axis.grid(True, linestyle=":", alpha=0.55)

    fig.savefig(path, dpi=220)
    plt.close(fig)


def robust_limits(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, [2, 98])
    if np.isclose(low, high):
        high = low + 1.0
    return float(low), float(high)


def infer_field_plot_method(sample_id: str) -> str:
    normalized = str(sample_id).lower().replace("-", "_")
    if "article_voronoi" in normalized:
        return "article_voronoi"
    if "curved_voronoi" in normalized:
        return "curved_voronoi"
    if "circle" in normalized:
        return "circle"
    if "irregular" in normalized:
        return "irregular"
    if "voronoi" in normalized:
        return "voronoi"
    return "unknown"


def representative_field_sample_positions(
    sample_ids: list[str],
    max_samples: int = 3,
) -> list[int]:
    """Select one field-plot row per geometry method, then fill any gaps."""
    if max_samples <= 0 or not sample_ids:
        return []

    first_position_by_method: dict[str, int] = {}
    for position, sample_id in enumerate(sample_ids):
        method = infer_field_plot_method(sample_id)
        if method not in first_position_by_method:
            first_position_by_method[method] = position

    positions: list[int] = []
    for method in FIELD_PLOT_METHOD_ORDER:
        if method in first_position_by_method:
            positions.append(first_position_by_method[method])
        if len(positions) >= max_samples:
            return positions[:max_samples]

    for method, position in first_position_by_method.items():
        if method not in FIELD_PLOT_METHOD_ORDER:
            positions.append(position)
        if len(positions) >= max_samples:
            return positions[:max_samples]

    for position in range(len(sample_ids)):
        if position not in positions:
            positions.append(position)
        if len(positions) >= max_samples:
            break

    return positions[:max_samples]


def save_field_prediction_plot(
    model: nn.Module,
    data_loader,
    device: torch.device,
    path: Path,
    scales: FlowFieldScales,
    max_samples: int = 3,
) -> None:
    model.eval()
    rows = []
    sample_ids = loader_sample_ids(data_loader)
    selected_positions = (
        representative_field_sample_positions(sample_ids, max_samples=max_samples)
        if sample_ids is not None
        else None
    )
    selected_position_set = set(selected_positions) if selected_positions is not None else None
    selected_order = (
        {position: order for order, position in enumerate(selected_positions)}
        if selected_positions is not None
        else {}
    )
    sample_position = 0

    with torch.no_grad():
        for images, _labels, fields in data_loader:
            images_device = images.to(device)
            fields = fields_to_device(fields, device)
            prediction = model(images_device).detach().cpu().numpy()
            pressure, target_u, target_v, valid_mask = field_targets(
                fields,
                torch.float32,
                scales,
            )
            target_pressure = pressure.detach().cpu().numpy()
            target_u = target_u.detach().cpu().numpy()
            target_v = target_v.detach().cpu().numpy()
            target_mask = valid_mask.detach().cpu().numpy().astype(bool)
            images_np = images.numpy()

            for index in range(images_np.shape[0]):
                should_select = (
                    len(rows) < max_samples
                    if selected_position_set is None
                    else sample_position in selected_position_set
                )
                if should_select:
                    sample_id = (
                        sample_ids[sample_position]
                        if sample_ids is not None and sample_position < len(sample_ids)
                        else ""
                    )
                    rows.append(
                        {
                            "position": sample_position,
                            "sample_id": sample_id,
                            "method": infer_field_plot_method(sample_id) if sample_id else "",
                            "image": images_np[index, 0],
                            "target_pressure": target_pressure[index, 0],
                            "pred_pressure": prediction[index, 0],
                            "target_speed": np.sqrt(
                                target_u[index, 0] ** 2 + target_v[index, 0] ** 2
                            ),
                            "pred_speed": np.sqrt(
                                prediction[index, 1] ** 2 + prediction[index, 2] ** 2
                            ),
                            "mask": target_mask[index, 0],
                        }
                    )
                sample_position += 1
                if selected_positions is None and len(rows) >= max_samples:
                    break
                if selected_positions is not None and len(rows) >= len(selected_positions):
                    break
            if selected_positions is None and len(rows) >= max_samples:
                break
            if selected_positions is not None and len(rows) >= len(selected_positions):
                break

    if not rows:
        return
    if selected_positions is not None:
        rows.sort(key=lambda row: selected_order[int(row["position"])])

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(rows), 5, figsize=(13.5, 2.8 * len(rows)))
    axes = np.atleast_2d(axes)
    titles = ["Geometry", "Pressure target", "Pressure prediction", "Speed target", "Speed prediction"]
    for axis, title in zip(axes[0], titles):
        axis.set_title(title)

    for row_index, row in enumerate(rows):
        mask = row["mask"]
        axes[row_index, 0].imshow(row["image"], cmap="gray", vmin=0, vmax=1)
        row_label = "\n".join(
            part
            for part in (str(row["method"]), str(row["sample_id"]))
            if part
        )
        if row_label:
            axes[row_index, 0].set_ylabel(row_label, fontsize=8)

        for col_index, key in enumerate(
            ["target_pressure", "pred_pressure", "target_speed", "pred_speed"],
            start=1,
        ):
            values = np.ma.array(row[key], mask=~mask)
            vmin, vmax = robust_limits(values.filled(np.nan))
            cmap = "viridis" if "pressure" in key else "magma"
            im = axes[row_index, col_index].imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=axes[row_index, col_index], fraction=0.045, pad=0.02)

        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.max_grad_norm <= 0:
        raise ValueError("--max-grad-norm must be positive.")
    if args.flow_loss_scale is not None and args.flow_loss_scale <= 0:
        raise ValueError("--flow-loss-scale must be positive when provided.")
    if args.momentum_weight < 0:
        raise ValueError("--momentum-weight must be non-negative.")
    if args.continuity_weight < 0:
        raise ValueError("--continuity-weight must be non-negative.")
    if args.flux_conservation_weight < 0:
        raise ValueError("--flux-conservation-weight must be non-negative.")
    if args.interface_no_slip_weight < 0:
        raise ValueError("--interface-no-slip-weight must be non-negative.")
    if args.momentum_start_weight < 0:
        raise ValueError("--momentum-start-weight must be non-negative.")
    if args.momentum_warmup_epochs < 0:
        raise ValueError("--momentum-warmup-epochs must be non-negative.")
    if args.momentum_ramp_epochs < 0:
        raise ValueError("--momentum-ramp-epochs must be non-negative.")
    if args.momentum_loss_scale is not None and args.momentum_loss_scale <= 0:
        raise ValueError("--momentum-loss-scale must be positive when provided.")
    if args.continuity_loss_scale is not None and args.continuity_loss_scale <= 0:
        raise ValueError("--continuity-loss-scale must be positive when provided.")
    if args.continuity_loss_scale_factor <= 0:
        raise ValueError("--continuity-loss-scale-factor must be positive.")
    if args.momentum_loss_scale_factor <= 0:
        raise ValueError("--momentum-loss-scale-factor must be positive.")
    args.domain_length = resolve_domain_length(args)
    scales = build_flow_field_scales(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    data_identity = inspect_training_data_source(
        args.csv_path,
        args.npy_dir,
        args.fields_dir,
        require_all_fields=args.require_all_fields,
    )
    print_training_data_identity(data_identity)
    print(
        "Dimensionless field scales | "
        f"L0={scales.length:.3e} m | "
        f"U0={scales.velocity:.3e} m/s | "
        f"P0={scales.pressure:.3e} Pa | "
        f"pressure_factor={scales.pressure_gradient_factor:.3e} | "
        f"Darcy L={args.domain_length:.3e} m"
    )
    print(
        "Steady residual: "
        f"{'Navier-Stokes' if args.include_convection else 'Stokes'} | "
        f"Re={args.reynolds_number:g}"
    )

    train_loader, val_loader, test_loader = get_flow_field_train_val_test_data_loaders(
        args.csv_path,
        args.npy_dir,
        args.fields_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        pin_memory=device.type == "cuda",
        require_all_fields=args.require_all_fields,
        input_mode=args.input_mode,
        split_strategy=args.split_strategy,
        stratify_bins=args.stratify_bins,
        split_manifest=args.split_manifest,
    )
    split_source = (
        f"manifest:{args.split_manifest.expanduser().resolve()}"
        if args.split_manifest is not None
        else args.split_strategy
    )
    print(
        "Field dataset loaded | "
        f"train={len(train_loader.dataset)} | "
        f"val={len(val_loader.dataset)} | "
        f"test={len(test_loader.dataset)} | "
        f"split={split_source}"
    )
    velocity_loss_source = "provided"
    if args.velocity_loss_scale is None:
        args.velocity_loss_scale = estimate_velocity_loss_scale(train_loader)
        velocity_loss_source = "estimated from train fields"
    else:
        dimensionless_velocity_loss_scale(args, scales)
    print(
        "Velocity data loss scale | "
        f"Vloss={args.velocity_loss_scale:.3e} m/s "
        f"({velocity_loss_source}) | "
        f"dimensionless={dimensionless_velocity_loss_scale(args, scales):.3e}"
    )
    flow_loss_source = "provided"
    if args.flow_loss_scale is None:
        args.flow_loss_scale = estimate_flow_loss_scale(train_loader, scales)
        flow_loss_source = "estimated from train fields"
    print(
        "Darcy flux loss scale | "
        f"Q0*={args.flow_loss_scale:.3e} "
        f"({flow_loss_source}) | "
        f"physical={args.flow_loss_scale * scales.velocity:.3e} m/s"
    )
    target_diagnostics = {
        "train": collect_target_field_diagnostics(train_loader, device, args, scales),
        "val": collect_target_field_diagnostics(val_loader, device, args, scales),
        "test": collect_target_field_diagnostics(test_loader, device, args, scales),
    }
    for split_name, diagnostics in target_diagnostics.items():
        print_target_field_diagnostics(split_name, diagnostics)
    validate_target_field_diagnostics(
        target_diagnostics,
        allow_inconsistent_targets=args.allow_inconsistent_targets,
    )
    continuity_scale_source = "provided"
    if args.continuity_loss_transform == "raw":
        continuity_scale_source = "unused for raw transform"
    if args.continuity_loss_transform != "raw" and args.continuity_loss_scale is None:
        args.continuity_loss_scale = max(
            float(target_diagnostics["train"]["continuity"])
            * args.continuity_loss_scale_factor,
            MIN_SCALE,
        )
        continuity_scale_source = "estimated from train target residual"
    print(
        "Continuity residual loss | "
        f"transform={args.continuity_loss_transform} | "
        f"scale={args.continuity_loss_scale if args.continuity_loss_scale is not None else float('nan'):.3e} "
        f"({continuity_scale_source}) | "
        f"weight={args.continuity_weight:.3e}"
    )
    momentum_scale_source = "provided"
    if args.momentum_loss_transform == "raw":
        momentum_scale_source = "unused for raw transform"
    if args.momentum_loss_transform != "raw" and args.momentum_loss_scale is None:
        args.momentum_loss_scale = max(
            float(target_diagnostics["train"]["momentum"])
            * args.momentum_loss_scale_factor,
            MIN_SCALE,
        )
        momentum_scale_source = "estimated from train target residual"
    print(
        "Momentum residual loss | "
        f"transform={args.momentum_loss_transform} | "
        f"scale={args.momentum_loss_scale if args.momentum_loss_scale is not None else float('nan'):.3e} "
        f"({momentum_scale_source}) | "
        f"start_weight={args.momentum_start_weight:.3e} | "
        f"final_weight={args.momentum_weight:.3e} | "
        f"warmup={args.momentum_warmup_epochs} epochs | "
        f"ramp={args.momentum_ramp_epochs} epochs"
    )
    print(
        "Additional physics losses | "
        f"flux_conservation_weight={args.flux_conservation_weight:.3e} | "
        f"interface_no_slip_weight={args.interface_no_slip_weight:.3e}"
    )

    model = SteadyStateFlowPINNCNN(
        in_channels=2 if args.input_mode == "pore-valid" else 1,
        base_channels=args.base_channels,
        dropout=args.dropout,
        pressure_in=dimensionless_pressure_value(args.pressure_in, scales),
        pressure_out=dimensionless_pressure_value(args.pressure_out, scales),
        use_coordinate_channels=not args.no_coordinate_channels,
        hard_solid_velocity=not args.soft_solid_velocity,
    ).to(device)
    bias_u, bias_v = initialize_velocity_bias(
        model,
        train_loader,
        scales,
        args.velocity_bias_init,
    )
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    print(
        "Model constraints | "
        f"input_mode={args.input_mode} | "
        f"coordinate_channels={not args.no_coordinate_channels} | "
        f"hard_solid_velocity={not args.soft_solid_velocity} | "
        f"dropout={args.dropout:g} | "
        f"velocity_bias_init={args.velocity_bias_init} "
        f"(u={bias_u:.3e}, v={bias_v:.3e}) | "
        f"max_grad_norm={args.max_grad_norm:.3e}"
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
    )

    best_score = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy_state_dict_to_cpu(model)
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    print("-" * 72)
    training_started_at = synchronized_timestamp(device)
    for epoch in range(1, args.epochs + 1):
        epoch_started_at = synchronized_timestamp(device)
        args.active_momentum_weight = scheduled_momentum_weight(args, epoch)
        train_losses = run_epoch(
            model,
            train_loader,
            device,
            args,
            scales,
            optimizer=optimizer,
        )
        val_losses = run_epoch(model, val_loader, device, args, scales)
        train_weighted = weighted_loss_contributions(train_losses, args)
        val_weighted = weighted_loss_contributions(val_losses, args)
        true_log10, pred_log10 = collect_permeability_predictions(
            model,
            val_loader,
            device,
            scales,
            viscosity=args.viscosity,
            domain_length=args.domain_length,
            pressure_drop=args.pressure_drop,
        )
        metrics = regression_metrics(true_log10, pred_log10)
        tolerance = tolerance_metrics(true_log10, pred_log10)
        current_score = checkpoint_selection_score(
            args.selection_metric,
            val_losses,
            metrics,
            args=args,
        )
        scheduler.step(current_score)

        improved = current_score < best_score - args.min_delta
        if improved:
            best_score = current_score
            best_val_loss = val_losses["total"]
            best_epoch = epoch
            best_state = copy_state_dict_to_cpu(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_finished_at = synchronized_timestamp(device)
        epoch_time_seconds = epoch_finished_at - epoch_started_at
        elapsed_time_seconds = epoch_finished_at - training_started_at
        weighted_data_loss = sum(
            val_weighted.get(key, 0.0)
            for key in (
                "pressure_data",
                "pressure_gradient_data",
                "speed_data",
                "component_data",
                "flow_rate_data",
                "flow_contrast_data",
            )
        )
        weighted_physics_loss = sum(
            val_weighted.get(key, 0.0)
            for key in (
                "continuity_loss",
                "momentum_loss",
                "flux_conservation",
                "interface_no_slip",
            )
        )
        history.append(
            {
                "epoch": epoch,
                "epoch_time_seconds": epoch_time_seconds,
                "elapsed_time_seconds": elapsed_time_seconds,
                "lr": current_lr,
                "momentum_weight": args.active_momentum_weight,
                "is_best": int(improved),
                "selection_score": current_score,
                "best_selection_score": best_score,
                "best_val_loss": best_val_loss,
                **{f"train_{key}": value for key, value in train_losses.items()},
                **{f"val_{key}": value for key, value in val_losses.items()},
                **{f"train_weighted_{key}": value for key, value in train_weighted.items()},
                **{f"val_weighted_{key}": value for key, value in val_weighted.items()},
                "val_mse": metrics["mse"],
                "val_rmse": metrics["rmse"],
                "val_mae": metrics["mae"],
                "val_r2": metrics["r2"],
                **{f"val_{key}": value for key, value in tolerance.items()},
            }
        )
        print(
            f"Epoch [{epoch:03d}/{args.epochs}] | "
            f"train_total={train_losses['total']:.5f} | "
            f"val_total={val_losses['total']:.5f} | "
            f"best_{args.selection_metric}={best_score:.5f} @ {best_epoch:03d} | "
            f"k_rmse={metrics['rmse']:.5f} | "
            f"weighted_data={weighted_data_loss:.3e} | "
            f"weighted_physics={weighted_physics_loss:.3e} | "
            f"mom_w={args.active_momentum_weight:.2e} | "
            f"{format_epoch_progress(epoch, args.epochs, epoch_time_seconds, elapsed_time_seconds)} | "
            f"lr={current_lr:.2e}"
        )

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    training_time_seconds = synchronized_timestamp(device) - training_started_at
    print("-" * 72)
    print(
        "Training time | "
        f"total={format_duration(training_time_seconds)} "
        f"({training_time_seconds:.2f}s) | "
        f"epochs={len(history)} | "
        f"mean_epoch={format_duration(training_time_seconds / max(len(history), 1))}"
    )
    model.load_state_dict(best_state)
    if not args.skip_artifacts:
        args.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.model_path)
        print(f"Best steady CNN-PINN weights saved to: {args.model_path}")
    else:
        print("Artifact saving skipped (--skip-artifacts).")

    true_log10, pred_log10 = collect_permeability_predictions(
        model,
        val_loader,
        device,
        scales,
        viscosity=args.viscosity,
        domain_length=args.domain_length,
        pressure_drop=args.pressure_drop,
    )
    metrics = regression_metrics(true_log10, pred_log10)
    calibration = permeability_calibration_metrics(true_log10, pred_log10)
    print(
        "Derived permeability metrics | "
        f"MSE={metrics['mse']:.5f} | "
        f"RMSE={metrics['rmse']:.5f} | "
        f"MAE={metrics['mae']:.5f} | "
        f"R2={metrics['r2']:.5f}"
    )
    print(
        "Derived permeability calibration | "
        f"corr={calibration['corr']:.5f} | "
        f"slope={calibration['slope']:.3f} | "
        f"pred_std={calibration['pred_std']:.3f} | "
        f"true_std={calibration['true_std']:.3f}"
    )
    field_metrics = collect_field_prediction_metrics(model, val_loader, device, scales)
    print(
        "Field validation metrics | "
        f"pressure_R2={field_metrics['pressure']['r2']:.5f} | "
        f"speed_R2={field_metrics['speed']['r2']:.5f} | "
        f"u_R2={field_metrics['velocity_x']['r2']:.5f} | "
        f"v_R2={field_metrics['velocity_y']['r2']:.5f}"
    )
    final_val_losses = run_epoch(model, val_loader, device, args, scales)
    target_val_diagnostics = target_diagnostics.get("val", {})
    continuity_floor = max(target_val_diagnostics.get("continuity", MIN_SCALE), MIN_SCALE)
    momentum_floor = max(target_val_diagnostics.get("momentum", MIN_SCALE), MIN_SCALE)
    print(
        "Physics residual ratios vs COMSOL target floor | "
        f"continuity={final_val_losses['continuity'] / continuity_floor:.2f}x | "
        f"momentum={final_val_losses['momentum'] / momentum_floor:.2f}x | "
        f"continuity_loss={final_val_losses['continuity_loss']:.3e} | "
        f"momentum_loss={final_val_losses['momentum_loss']:.3e}"
    )

    test_true_log10, test_pred_log10 = collect_permeability_predictions(
        model,
        test_loader,
        device,
        scales,
        viscosity=args.viscosity,
        domain_length=args.domain_length,
        pressure_drop=args.pressure_drop,
    )
    test_metrics = regression_metrics(test_true_log10, test_pred_log10)
    test_tolerance = tolerance_metrics(test_true_log10, test_pred_log10)
    test_calibration = permeability_calibration_metrics(test_true_log10, test_pred_log10)
    print(
        "Derived permeability test metrics | "
        f"MSE={test_metrics['mse']:.5f} | "
        f"RMSE={test_metrics['rmse']:.5f} | "
        f"MAE={test_metrics['mae']:.5f} | "
        f"R2={test_metrics['r2']:.5f} | "
        f"within_0.10dex={test_tolerance['within_0_10dex']:.3f} | "
        f"within_0.20dex={test_tolerance['within_0_20dex']:.3f}"
    )
    print(
        "Derived permeability test calibration | "
        f"corr={test_calibration['corr']:.5f} | "
        f"slope={test_calibration['slope']:.3f} | "
        f"pred_std={test_calibration['pred_std']:.3f} | "
        f"true_std={test_calibration['true_std']:.3f}"
    )

    if not args.skip_artifacts:
        save_validation_plot(
            true_log10,
            pred_log10,
            metrics,
            args.plot_path,
            "Steady CNN-PINN derived permeability",
        )
        save_field_prediction_plot(model, val_loader, device, args.field_plot_path, scales)
        save_validation_plot(
            test_true_log10,
            test_pred_log10,
            test_metrics,
            args.test_plot_path,
            "Steady CNN-PINN derived permeability",
            split_label="Test",
        )
        save_field_prediction_plot(model, test_loader, device, args.test_field_plot_path, scales)
        save_prediction_table(
            test_true_log10,
            test_pred_log10,
            args.test_prediction_csv_path,
            sample_ids=loader_sample_ids(test_loader),
        )
        save_metrics_json(
            test_metrics,
            test_tolerance,
            args.test_metrics_path,
            split="test",
            sample_count=len(test_true_log10),
            best_epoch=best_epoch,
        )
        save_training_history(history, args.history_csv_path)
        save_pinn_training_curves(history, args.curve_path)
        print(f"Derived permeability validation plot saved to: {args.plot_path}")
        print(f"Field validation plot saved to: {args.field_plot_path}")
        print(f"Derived permeability test plot saved to: {args.test_plot_path}")
        print(f"Field test plot saved to: {args.test_field_plot_path}")
        print(f"Test predictions saved to: {args.test_prediction_csv_path}")
        print(f"Test metrics saved to: {args.test_metrics_path}")
        print(f"Training history saved to: {args.history_csv_path}")
        print(f"Training curves saved to: {args.curve_path}")


if __name__ == "__main__":
    main()

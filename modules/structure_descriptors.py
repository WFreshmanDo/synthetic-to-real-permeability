"""Measure the structural descriptors provided in the data tables."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .mask_processing import connectivity_info
from .pore_throat import ExtractionConfig, extract
from .tortuosity import compute_guarded_tortuosity


def _interface_densities(mask: np.ndarray) -> dict[str, float | None]:
    height, width = mask.shape
    count_x = np.count_nonzero(mask[:, 1:] != mask[:, :-1])
    count_y = np.count_nonzero(mask[1:, :] != mask[:-1, :])
    faces_x = height * (width - 1)
    faces_y = (height - 1) * width
    return {
        "interface_density_x": float(count_x / faces_x) if faces_x else None,
        "interface_density_y": float(count_y / faces_y) if faces_y else None,
        "interface_density_total": (
            float((count_x + count_y) / (faces_x + faces_y)) if faces_x + faces_y else None
        ),
    }


def compute_model_features(
    mask: np.ndarray,
    *,
    pixel_size_x_mm: float,
    pixel_size_y_mm: float,
) -> dict[str, float | None]:
    """Compute the four inputs for the Structure-informed CNN."""
    pore = np.asarray(mask) > 0.5
    if pore.ndim != 2 or min(pore.shape) < 2 or not pore.any():
        raise ValueError("Expected a 2D mask with pore pixels and at least two rows and columns.")
    if not all(np.isfinite(size) and size > 0 for size in (pixel_size_x_mm, pixel_size_y_mm)):
        raise ValueError("Pixel sizes must be positive and finite.")

    distance = ndimage.distance_transform_edt(pore, sampling=(pixel_size_y_mm, pixel_size_x_mm))
    local_max = ndimage.maximum_filter(distance, size=3, mode="constant")
    peaks = pore & (distance > 0.0) & (distance >= local_max - 1e-12)
    widths = 2.0 * distance[peaks]
    densities = _interface_densities(pore)
    return {
        "throat_diameter_p50_phys_approx": float(np.median(widths)),
        "interface_density_x": densities["interface_density_x"],
        "interface_density_y": densities["interface_density_y"],
        "connected_porosity_lr": connectivity_info(pore).connected_porosity_lr,
    }


def compute_structure_descriptors(
    mask: np.ndarray,
    *,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    config: ExtractionConfig = ExtractionConfig(),
) -> dict[str, float | None]:
    """Return pore and throat sizes, interface densities, and tortuosity.

    One denotes pore space and zero denotes solid. Size measurements require
    square pixels. A direction with no spanning path
    has a missing tortuosity value.
    """
    mask = np.asarray(mask) > 0.5
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty two-dimensional pore mask.")
    if not all(np.isfinite(size) and size > 0 for size in (pixel_size_x_um, pixel_size_y_um)):
        raise ValueError("Pixel sizes must be positive and finite.")

    height, width = mask.shape
    info = connectivity_info(mask)
    size_summary = extract(mask, pixel_size_x_um, pixel_size_y_um, config)["summary"]
    tortuosity = compute_guarded_tortuosity(
        mask,
        phys_width=width * pixel_size_x_um,
        phys_height=height * pixel_size_y_um,
    )
    return {
        "porosity": float(mask.mean()),
        "connected_porosity_lr": info.connected_porosity_lr,
        **_interface_densities(mask),
        **{
            f"{metric}_{stat}_um": size_summary[f"{metric}_{stat}_um"]
            for metric in ("pore_inscribed", "throat_width")
            for stat in ("mean", "p50", "p90")
        },
        "left_right_tortuosity_guarded": tortuosity["left_right_tortuosity_guarded"],
        "top_bottom_tortuosity_guarded": tortuosity["top_bottom_tortuosity_guarded"],
    }

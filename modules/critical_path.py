"""Directional critical-path bottleneck diameter for calibration."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _spans_left_to_right(mask: np.ndarray) -> bool:
    if mask.ndim != 2 or mask.shape[1] == 0:
        return False
    labels, _ = ndimage.label(
        mask.astype(bool, copy=False),
        structure=np.ones((3, 3), dtype=bool),
    )
    left = set(int(value) for value in np.unique(labels[:, 0]) if value > 0)
    if not left:
        return False
    right = set(int(value) for value in np.unique(labels[:, -1]) if value > 0)
    return bool(left.intersection(right))


def critical_path_bottleneck_diameter(
    pore_mask: np.ndarray,
    *,
    pixel_size_x: float,
    pixel_size_y: float,
) -> float:
    """Return the left-to-right max-min clearance diameter in physical units.

    For a threshold radius ``r``, the eligible pore centers are pixels whose
    Euclidean distance to solid is at least ``r``.  Connectivity of this eroded
    pore space is monotone in ``r``, so binary search over the observed distance
    levels yields the largest spanning threshold exactly at raster resolution.
    """

    pore_mask = np.asarray(pore_mask, dtype=bool)
    if pore_mask.ndim != 2:
        raise ValueError(f"Expected a 2D pore mask, got shape={pore_mask.shape}.")
    if pixel_size_x <= 0.0 or pixel_size_y <= 0.0:
        raise ValueError("Pixel sizes must be positive.")
    if not _spans_left_to_right(pore_mask):
        return float("nan")

    clearance = ndimage.distance_transform_edt(
        pore_mask,
        sampling=(float(pixel_size_y), float(pixel_size_x)),
    )
    levels = np.unique(clearance[pore_mask])
    levels = levels[np.isfinite(levels) & (levels > 0.0)]
    if levels.size == 0:
        return float("nan")

    low = 0
    high = int(levels.size) - 1
    best = -1
    while low <= high:
        middle = (low + high) // 2
        threshold = float(levels[middle])
        if _spans_left_to_right(clearance >= threshold):
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if best < 0:
        return float("nan")
    return float(2.0 * levels[best])

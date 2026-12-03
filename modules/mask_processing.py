"""Four-connected pore filtering and directional case alignment."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


def connected_labels(mask: np.ndarray) -> tuple[np.ndarray, int]:
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    labels, count = ndimage.label(mask.astype(bool, copy=False), structure=structure)
    return labels.astype(np.int32, copy=False), int(count)


def labels_touching_sides(labels: np.ndarray, side_a: str, side_b: str) -> set[int]:
    edges = {
        "left": labels[:, 0],
        "right": labels[:, -1],
        "top": labels[0, :],
        "bottom": labels[-1, :],
    }
    labels_a = set(int(value) for value in np.unique(edges[side_a]) if value > 0)
    labels_b = set(int(value) for value in np.unique(edges[side_b]) if value > 0)
    return labels_a.intersection(labels_b)


def component_fraction(
    labels: np.ndarray,
    connected_ids: Iterable[int],
    pore_pixel_count: int,
) -> tuple[float, float]:
    ids = tuple(connected_ids)
    if pore_pixel_count <= 0 or not ids:
        return 0.0, 0.0
    connected_mask = np.isin(labels, ids)
    connected_pixels = int(np.count_nonzero(connected_mask))
    total_pixels = labels.size
    return connected_pixels / pore_pixel_count, connected_pixels / total_pixels


@dataclass(frozen=True)
class ConnectivityInfo:
    left_right_connected: bool
    top_bottom_connected: bool
    connected_pore_fraction_lr: float
    connected_porosity_lr: float
    connected_pore_fraction_tb: float
    connected_porosity_tb: float
    pore_pixel_count: int
    pore_component_count: int


@dataclass(frozen=True)
class FlowCase:
    case_id: str
    sample_id: str
    original_flow_axis: str
    rotation_ccw_degrees: int
    left_right_connected: bool
    top_bottom_connected: bool
    original_pore_pixels: int
    aligned_pore_pixels_before_cleanup: int
    aligned_pore_pixels_after_cleanup: int
    removed_nonspanning_pore_pixels: int
    removed_nonspanning_pore_fraction: float
    aligned_porosity_before_cleanup: float
    aligned_porosity_after_cleanup: float
    aligned_matrix: np.ndarray


def connectivity_info(matrix: np.ndarray) -> ConnectivityInfo:
    pore_mask = np.asarray(matrix) > 0
    if pore_mask.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={pore_mask.shape}.")

    labels, count = connected_labels(pore_mask)
    pore_pixel_count = int(np.count_nonzero(pore_mask))
    lr_ids = labels_touching_sides(labels, "left", "right")
    tb_ids = labels_touching_sides(labels, "top", "bottom")
    lr_fraction, lr_porosity = component_fraction(labels, lr_ids, pore_pixel_count)
    tb_fraction, tb_porosity = component_fraction(labels, tb_ids, pore_pixel_count)

    return ConnectivityInfo(
        left_right_connected=bool(lr_ids),
        top_bottom_connected=bool(tb_ids),
        connected_pore_fraction_lr=float(lr_fraction),
        connected_porosity_lr=float(lr_porosity),
        connected_pore_fraction_tb=float(tb_fraction),
        connected_porosity_tb=float(tb_porosity),
        pore_pixel_count=pore_pixel_count,
        pore_component_count=int(count),
    )


def _left_right_spanning_mask(matrix: np.ndarray) -> np.ndarray:
    pore_mask = np.asarray(matrix) > 0
    labels, _count = connected_labels(pore_mask)
    lr_ids = labels_touching_sides(labels, "left", "right")
    if not lr_ids:
        return np.zeros_like(pore_mask, dtype=bool)
    return np.isin(labels, tuple(lr_ids))


def _rotate_to_left_right(matrix: np.ndarray, rotation_ccw_degrees: int) -> np.ndarray:
    if rotation_ccw_degrees % 90 != 0:
        raise ValueError("rotation_ccw_degrees must be a multiple of 90.")
    turns = (rotation_ccw_degrees // 90) % 4
    return np.rot90(np.asarray(matrix, dtype=np.uint8), k=turns).copy()


def prepare_flow_case(
    matrix: np.ndarray,
    *,
    sample_id: str,
    original_flow_axis: str,
    rotation_ccw_degrees: int,
    remove_nonspanning: bool,
) -> FlowCase:
    if original_flow_axis not in {"x", "y"}:
        raise ValueError("original_flow_axis must be 'x' or 'y'.")

    aligned = _rotate_to_left_right(matrix, rotation_ccw_degrees)
    aligned = (aligned > 0).astype(np.uint8, copy=False)
    before_pixels = int(np.count_nonzero(aligned))
    before_porosity = float(aligned.mean())

    if remove_nonspanning:
        spanning_mask = _left_right_spanning_mask(aligned)
        aligned = spanning_mask.astype(np.uint8)

    after_pixels = int(np.count_nonzero(aligned))
    after_porosity = float(aligned.mean())
    removed_pixels = before_pixels - after_pixels
    removed_fraction = removed_pixels / before_pixels if before_pixels else 0.0
    info = connectivity_info(aligned)
    if not info.left_right_connected:
        raise ValueError(
            f"{sample_id} does not have a left-right spanning pore component "
            f"after alignment for {original_flow_axis}-flow."
        )

    return FlowCase(
        case_id=f"{sample_id}_{original_flow_axis}",
        sample_id=sample_id,
        original_flow_axis=original_flow_axis,
        rotation_ccw_degrees=rotation_ccw_degrees,
        left_right_connected=info.left_right_connected,
        top_bottom_connected=info.top_bottom_connected,
        original_pore_pixels=int(np.count_nonzero(matrix)),
        aligned_pore_pixels_before_cleanup=before_pixels,
        aligned_pore_pixels_after_cleanup=after_pixels,
        removed_nonspanning_pore_pixels=removed_pixels,
        removed_nonspanning_pore_fraction=float(removed_fraction),
        aligned_porosity_before_cleanup=before_porosity,
        aligned_porosity_after_cleanup=after_porosity,
        aligned_matrix=aligned,
    )


def build_flow_cases(
    matrix: np.ndarray,
    *,
    sample_id: str,
    bidirectional_mode: str,
    remove_nonspanning: bool,
) -> list[FlowCase]:
    if bidirectional_mode not in {"primary", "both"}:
        raise ValueError("bidirectional_mode must be 'primary' or 'both'.")

    info = connectivity_info(matrix)
    cases: list[FlowCase] = []

    if bidirectional_mode == "primary":
        if info.left_right_connected:
            return [
                prepare_flow_case(
                    matrix,
                    sample_id=sample_id,
                    original_flow_axis="x",
                    rotation_ccw_degrees=0,
                    remove_nonspanning=remove_nonspanning,
                )
            ]
        if info.top_bottom_connected:
            return [
                prepare_flow_case(
                    matrix,
                    sample_id=sample_id,
                    original_flow_axis="y",
                    rotation_ccw_degrees=90,
                    remove_nonspanning=remove_nonspanning,
                )
            ]
        return []

    if info.left_right_connected:
        cases.append(
            prepare_flow_case(
                matrix,
                sample_id=sample_id,
                original_flow_axis="x",
                rotation_ccw_degrees=0,
                remove_nonspanning=remove_nonspanning,
            )
        )
    if info.top_bottom_connected:
        cases.append(
            prepare_flow_case(
                matrix,
                sample_id=sample_id,
                original_flow_axis="y",
                rotation_ccw_degrees=90,
                remove_nonspanning=remove_nonspanning,
            )
        )
    return cases

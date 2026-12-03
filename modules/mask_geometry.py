"""DXF conversion for binary pore masks and continuous circle geometry."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import ezdxf
import numpy as np


DXF_LAYER_DOMAIN_FRAME = "DOMAIN_FRAME"


DXF_LAYER_SOLID_FEATURES = "SOLID_FEATURES"


DXF_LAYER_PORE_CHANNELS = "PORE_CHANNELS"


def _domain_frame_points(phys_size: tuple[float, float]) -> list[tuple[float, float]]:
    phys_width, phys_height = phys_size
    return [
        (0.0, 0.0),
        (phys_width, 0.0),
        (phys_width, phys_height),
        (0.0, phys_height),
    ]


def _ensure_dxf_layer(doc: ezdxf.document.Drawing, name: str, color: int) -> None:
    if name not in doc.layers:
        doc.layers.add(name=name, color=color)


def _is_collinear(
    first: tuple[float, float],
    middle: tuple[float, float],
    last: tuple[float, float],
    tolerance: float = 1e-12,
) -> bool:
    area2 = (
        (middle[0] - first[0]) * (last[1] - middle[1])
        - (middle[1] - first[1]) * (last[0] - middle[0])
    )
    return abs(area2) <= tolerance


def _remove_collinear_closed_points(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    if len(points) >= 2 and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3:
        return points

    simplified = list(points)
    changed = True
    while changed and len(simplified) >= 3:
        changed = False
        kept: list[tuple[float, float]] = []
        count = len(simplified)
        for index, point in enumerate(simplified):
            previous_point = simplified[(index - 1) % count]
            next_point = simplified[(index + 1) % count]
            if _is_collinear(previous_point, point, next_point):
                changed = True
                continue
            kept.append(point)
        simplified = kept
    return simplified


def _ring_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area2 = 0.0
    for first, second in zip(points, points[1:] + points[:1]):
        area2 += first[0] * second[1] - second[0] * first[1]
    return 0.5 * area2


def _grid_vertex_to_phys(
    vertex: tuple[int, int],
    *,
    image_shape: tuple[int, int],
    phys_size: tuple[float, float],
) -> tuple[float, float]:
    row, col = vertex
    height, width = image_shape
    phys_width, phys_height = phys_size
    x = phys_width * col / width
    y = phys_height * (1.0 - row / height)
    return float(x), float(y)


def pore_mask_boundary_rings(matrix: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace closed pixel-boundary rings around pore regions."""
    pore_mask = np.asarray(matrix) > 0
    if pore_mask.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={pore_mask.shape}.")

    height, width = pore_mask.shape
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for row in range(height):
        for col in range(width):
            if not pore_mask[row, col]:
                continue
            if row == 0 or not pore_mask[row - 1, col]:
                edges.append(((row, col), (row, col + 1)))
            if col == width - 1 or not pore_mask[row, col + 1]:
                edges.append(((row, col + 1), (row + 1, col + 1)))
            if row == height - 1 or not pore_mask[row + 1, col]:
                edges.append(((row + 1, col + 1), (row + 1, col)))
            if col == 0 or not pore_mask[row, col - 1]:
                edges.append(((row + 1, col), (row, col)))

    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for start, end in edges:
        outgoing[start].append(end)
    for vertices in outgoing.values():
        vertices.sort()

    unused = set(edges)
    rings: list[list[tuple[int, int]]] = []
    while unused:
        start, end = min(unused)
        unused.remove((start, end))
        ring = [start, end]
        current = end

        while current != start:
            candidates = [
                candidate
                for candidate in outgoing.get(current, [])
                if (current, candidate) in unused
            ]
            if not candidates:
                break
            next_vertex = candidates[0]
            unused.remove((current, next_vertex))
            ring.append(next_vertex)
            current = next_vertex

        if len(ring) >= 4 and ring[-1] == start:
            rings.append(ring)

    return rings


def export_pore_mask_dxf(
    matrix: np.ndarray,
    dxf_path: str | Path,
    *,
    phys_size: tuple[float, float] = (1.0, 1.0),
    min_area: float = 1e-12,
) -> dict[str, int]:
    """Export a binary pore mask as COMSOL-readable DXF polylines."""
    matrix = (np.asarray(matrix) > 0).astype(np.uint8)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={matrix.shape}.")

    dxf_path = Path(dxf_path)
    dxf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010")
    _ensure_dxf_layer(doc, DXF_LAYER_DOMAIN_FRAME, color=7)
    _ensure_dxf_layer(doc, DXF_LAYER_PORE_CHANNELS, color=5)
    modelspace = doc.modelspace()
    modelspace.add_lwpolyline(
        _domain_frame_points(phys_size),
        close=True,
        dxfattribs={"layer": DXF_LAYER_DOMAIN_FRAME},
    )

    boundary_count = 0
    vertex_count = 0
    for grid_ring in pore_mask_boundary_rings(matrix):
        points = [
            _grid_vertex_to_phys(
                vertex,
                image_shape=matrix.shape,
                phys_size=phys_size,
            )
            for vertex in grid_ring
        ]
        simplified = _remove_collinear_closed_points(points)
        if len(simplified) < 3 or abs(_ring_area(simplified)) < min_area:
            continue
        modelspace.add_lwpolyline(
            simplified,
            close=True,
            dxfattribs={"layer": DXF_LAYER_PORE_CHANNELS},
        )
        boundary_count += 1
        vertex_count += len(simplified)

    doc.saveas(dxf_path)
    return {
        "pore_boundary_count": boundary_count,
        "pore_vertex_count": vertex_count,
    }


def export_solid_mask_dxf(
    matrix: np.ndarray,
    dxf_path: str | Path,
    *,
    phys_size: tuple[float, float] = (1.0, 1.0),
    min_area: float = 1e-12,
) -> dict[str, int]:
    """Export solid grains as COMSOL delete-domain style DXF polylines."""
    matrix = (np.asarray(matrix) > 0).astype(np.uint8)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={matrix.shape}.")

    solid_mask = (matrix == 0).astype(np.uint8)
    dxf_path = Path(dxf_path)
    dxf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010")
    _ensure_dxf_layer(doc, DXF_LAYER_DOMAIN_FRAME, color=7)
    _ensure_dxf_layer(doc, DXF_LAYER_SOLID_FEATURES, color=1)
    modelspace = doc.modelspace()
    modelspace.add_lwpolyline(
        _domain_frame_points(phys_size),
        close=True,
        dxfattribs={"layer": DXF_LAYER_DOMAIN_FRAME},
    )

    boundary_count = 0
    vertex_count = 0
    for grid_ring in pore_mask_boundary_rings(solid_mask):
        points = [
            _grid_vertex_to_phys(
                vertex,
                image_shape=matrix.shape,
                phys_size=phys_size,
            )
            for vertex in grid_ring
        ]
        simplified = _remove_collinear_closed_points(points)
        if len(simplified) < 3 or abs(_ring_area(simplified)) < min_area:
            continue
        modelspace.add_lwpolyline(
            simplified,
            close=True,
            dxfattribs={"layer": DXF_LAYER_SOLID_FEATURES},
        )
        boundary_count += 1
        vertex_count += len(simplified)

    doc.saveas(dxf_path)
    return {
        "solid_boundary_count": boundary_count,
        "solid_vertex_count": vertex_count,
    }


def load_circle_entities(dxf_path: Path) -> list[tuple[float, float, float]]:
    if not dxf_path.exists():
        raise FileNotFoundError(dxf_path)
    modelspace = ezdxf.readfile(dxf_path).modelspace()
    circles = [
        (
            float(entity.dxf.center.x),
            float(entity.dxf.center.y),
            float(entity.dxf.radius),
        )
        for entity in modelspace.query("CIRCLE")
    ]
    if not circles:
        raise ValueError(f"No CIRCLE entities found in {dxf_path}.")
    return circles

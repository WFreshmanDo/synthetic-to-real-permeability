"""Circle and straight Voronoi geometries for two-dimensional porous media."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import ezdxf
import numpy as np
from shapely import MultiPoint, box, contains_xy, voronoi_polygons
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polylabel, unary_union


Circle = tuple[float, float, float]


DXF_LAYER_PORE_CHANNELS = "PORE_CHANNELS"


@dataclass(frozen=True)
class CircleParticleSample:
    """Generated circular particles and their pore mask.

    The matrix uses one for pores and zero for solids. Circle centres and
    radii use the same physical units as the domain.
    """

    matrix: np.ndarray
    porosity: float
    circles: list[Circle]
    attempts: int
    reached_target: bool
    connects_left_right: bool
    planned_radii: list[float]
    radius_stats: dict[str, float | int | None]
    roundness_stats: dict[str, float | int | None]
    cemented_particle_count: int = 0
    cementation_degree: float = 0.0


@dataclass(frozen=True)
class VoronoiPorousSample:
    """Generated Voronoi channels and their pore mask.

    The pore geometry combines buffered Voronoi edges with selected cells.
    The matrix uses one for pores and zero for solids.
    """

    matrix: np.ndarray
    porosity: float
    seed_points: np.ndarray
    pore_geometry: BaseGeometry
    channel_width: float
    cell_removal_probability: float
    removed_cell_count: int
    removed_cell_area: float
    side_buffer_width: float
    connects_left_right: bool
    boundary_point_contact_count: int
    roundness_stats: dict[str, float | int | None]


def _validate_circle_inputs(
    image_size: tuple[int, int],
    phys_size: tuple[float, float],
    target_circles: int,
    radius_range: tuple[float, float],
    radius_distribution: str,
    radius_mean: float | None,
    radius_std: float | None,
    lognormal_sigma: float | None,
    radius_placement_order: str,
    placement_attempts_per_radius: int | None,
    min_gap: float,
    max_attempts: int,
    allow_overlap: bool,
    max_overlap_fraction: float,
    cementation_radius_growth: float,
    allow_vertical_boundary_overlap: bool,
) -> None:
    """Validate the geometric and sampling parameters for circles."""
    height, width = image_size
    phys_width, phys_height = phys_size
    min_radius, max_radius = radius_range

    if height <= 0 or width <= 0:
        raise ValueError("image_size must contain positive integers.")
    if phys_width <= 0 or phys_height <= 0:
        raise ValueError("phys_size must contain positive values.")
    if target_circles < 0:
        raise ValueError("target_circles must be non-negative.")
    if min_radius <= 0 or max_radius <= 0 or min_radius > max_radius:
        raise ValueError("radius_range must satisfy 0 < min_radius <= max_radius.")
    if radius_distribution not in {"uniform", "truncated_normal", "truncated_lognormal"}:
        raise ValueError(
            "radius_distribution must be 'truncated_normal', 'truncated_lognormal', "
            "or 'uniform'."
        )
    if radius_mean is not None and not np.isfinite(radius_mean):
        raise ValueError("radius_mean must be finite when provided.")
    if radius_std is not None and (not np.isfinite(radius_std) or radius_std <= 0):
        raise ValueError("radius_std must be a positive finite value when provided.")
    if radius_distribution == "truncated_normal" and radius_mean is not None:
        if not min_radius <= radius_mean <= max_radius:
            raise ValueError("radius_mean must lie within radius_range.")
    if lognormal_sigma is not None and (
        not np.isfinite(lognormal_sigma) or lognormal_sigma <= 0
    ):
        raise ValueError("lognormal_sigma must be a positive finite value when provided.")
    if radius_placement_order not in {"descending", "ascending", "sampled"}:
        raise ValueError(
            "radius_placement_order must be 'descending', 'ascending', or 'sampled'."
        )
    if placement_attempts_per_radius is not None and placement_attempts_per_radius <= 0:
        raise ValueError("placement_attempts_per_radius must be positive when provided.")
    if min_gap < 0:
        raise ValueError("min_gap must be non-negative.")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")
    if not isinstance(allow_overlap, bool):
        raise ValueError("allow_overlap must be a boolean.")
    if not np.isfinite(max_overlap_fraction):
        raise ValueError("max_overlap_fraction must be finite.")
    if not 0.0 <= max_overlap_fraction < 1.0:
        raise ValueError("max_overlap_fraction must satisfy 0 <= value < 1.")
    if not allow_overlap and max_overlap_fraction != 0.0:
        raise ValueError("max_overlap_fraction must be 0 when allow_overlap is False.")
    if not np.isfinite(cementation_radius_growth) or cementation_radius_growth < 0:
        raise ValueError("cementation_radius_growth must be non-negative and finite.")
    if not isinstance(allow_vertical_boundary_overlap, bool):
        raise ValueError("allow_vertical_boundary_overlap must be a boolean.")

    # The largest final radius plus clearance must fit within the required boundaries.
    max_final_radius = max_radius + cementation_radius_growth
    if 2.0 * (max_final_radius + min_gap) >= phys_width:
        raise ValueError(
            "radius_range, cementation_radius_growth, and min_gap are too large "
            "for the physical domain width."
        )
    if (
        not allow_vertical_boundary_overlap
        and 2.0 * (max_final_radius + min_gap) >= phys_height
    ):
        raise ValueError(
            "radius_range, cementation_radius_growth, and min_gap are too large "
            "for the physical domain height."
        )


def _normalize_circle_radius_distribution(radius_distribution: str) -> str:
    normalized = radius_distribution.strip().lower().replace("-", "_")
    if normalized in {"truncnorm", "truncated_norm"}:
        return "truncated_normal"
    return normalized


def _normalize_circle_radius_placement_order(radius_placement_order: str) -> str:
    return radius_placement_order.strip().lower().replace("-", "_")


def _resolve_circle_radius_parameters(
    radius_range: tuple[float, float],
    radius_mean: float | None,
    radius_std: float | None,
) -> tuple[float, float]:
    min_radius, max_radius = radius_range
    mean = float(
        radius_mean if radius_mean is not None else 0.5 * (min_radius + max_radius)
    )
    std = float(radius_std if radius_std is not None else (max_radius - min_radius) / 4.0)
    return mean, std


def _sample_circle_radius(
    rng: np.random.Generator,
    radius_range: tuple[float, float],
    radius_distribution: str,
    radius_mean: float | None,
    radius_std: float | None,
    lognormal_sigma: float | None = None,
) -> float:
    min_radius, max_radius = radius_range
    if min_radius == max_radius:
        return float(min_radius)

    if radius_distribution == "uniform":
        return float(rng.uniform(min_radius, max_radius))

    if radius_distribution == "truncated_lognormal":
        median_radius = float(
            radius_mean if radius_mean is not None else math.sqrt(min_radius * max_radius)
        )
        median_radius = float(np.clip(median_radius, min_radius, max_radius))
        sigma = float(lognormal_sigma if lognormal_sigma is not None else 0.55)
        mu = math.log(median_radius)
        for _ in range(32):
            candidates = rng.lognormal(mean=mu, sigma=sigma, size=128)
            valid = candidates[(candidates >= min_radius) & (candidates <= max_radius)]
            if valid.size:
                return float(valid[0])
        raise RuntimeError(
            "Failed to sample a truncated-lognormal circle radius; "
            "check radius_mean/lognormal_sigma."
        )

    mean, std = _resolve_circle_radius_parameters(
        radius_range=radius_range,
        radius_mean=radius_mean,
        radius_std=radius_std,
    )

    for _ in range(32):
        candidates = rng.normal(mean, std, size=128)
        valid = candidates[(candidates >= min_radius) & (candidates <= max_radius)]
        if valid.size:
            return float(valid[0])

    raise RuntimeError(
        "Failed to sample a truncated-normal circle radius; check radius_mean/std."
    )


def _sample_circle_radii(
    rng: np.random.Generator,
    count: int,
    radius_range: tuple[float, float],
    radius_distribution: str,
    radius_mean: float | None,
    radius_std: float | None,
    lognormal_sigma: float | None = None,
) -> list[float]:
    return [
        _sample_circle_radius(
            rng=rng,
            radius_range=radius_range,
            radius_distribution=radius_distribution,
            radius_mean=radius_mean,
            radius_std=radius_std,
            lognormal_sigma=lognormal_sigma,
        )
        for _ in range(count)
    ]


def _order_circle_radii(
    radii: list[float],
    radius_placement_order: str,
) -> list[float]:
    if radius_placement_order == "descending":
        return sorted(radii, reverse=True)
    if radius_placement_order == "ascending":
        return sorted(radii)
    return list(radii)


def _normal_cdf(value: float, mean: float, std: float) -> float:
    return 0.5 * (1.0 + math.erf((value - mean) / (std * math.sqrt(2.0))))


def _circle_radius_distribution_cdf(
    value: float,
    radius_range: tuple[float, float],
    radius_distribution: str,
    radius_mean: float | None,
    radius_std: float | None,
    lognormal_sigma: float | None = None,
) -> float:
    min_radius, max_radius = radius_range
    if min_radius == max_radius:
        return 1.0 if value >= max_radius else 0.0
    if value <= min_radius:
        return 0.0
    if value >= max_radius:
        return 1.0

    if radius_distribution == "uniform":
        return (value - min_radius) / (max_radius - min_radius)

    if radius_distribution == "truncated_lognormal":
        median_radius = float(
            radius_mean if radius_mean is not None else math.sqrt(min_radius * max_radius)
        )
        median_radius = float(np.clip(median_radius, min_radius, max_radius))
        sigma = float(lognormal_sigma if lognormal_sigma is not None else 0.55)
        mu = math.log(median_radius)

        def lognormal_cdf(radius: float) -> float:
            return _normal_cdf(math.log(radius), mu, sigma)

        lower_cdf = lognormal_cdf(min_radius)
        upper_cdf = lognormal_cdf(max_radius)
        return (lognormal_cdf(value) - lower_cdf) / (upper_cdf - lower_cdf)

    mean, std = _resolve_circle_radius_parameters(
        radius_range=radius_range,
        radius_mean=radius_mean,
        radius_std=radius_std,
    )
    lower_cdf = _normal_cdf(min_radius, mean, std)
    upper_cdf = _normal_cdf(max_radius, mean, std)
    return (_normal_cdf(value, mean, std) - lower_cdf) / (upper_cdf - lower_cdf)


def _kolmogorov_smirnov_distance(
    radii: list[float],
    radius_range: tuple[float, float],
    radius_distribution: str,
    radius_mean: float | None,
    radius_std: float | None,
    lognormal_sigma: float | None = None,
) -> float | None:
    if not radii:
        return None

    sorted_radii = sorted(radii)
    count = len(sorted_radii)
    max_distance = 0.0
    for index, radius in enumerate(sorted_radii, start=1):
        target_cdf = _circle_radius_distribution_cdf(
            value=radius,
            radius_range=radius_range,
            radius_distribution=radius_distribution,
            radius_mean=radius_mean,
            radius_std=radius_std,
            lognormal_sigma=lognormal_sigma,
        )
        empirical_upper = index / count
        empirical_lower = (index - 1) / count
        max_distance = max(
            max_distance,
            abs(empirical_upper - target_cdf),
            abs(target_cdf - empirical_lower),
        )

    return float(max_distance)


def _basic_radius_stats(prefix: str, radii: list[float]) -> dict[str, float | int | None]:
    if not radii:
        return {
            f"{prefix}_radius_count": 0,
            f"{prefix}_radius_mean": None,
            f"{prefix}_radius_std": None,
            f"{prefix}_radius_min": None,
            f"{prefix}_radius_max": None,
        }

    values = np.asarray(radii, dtype=float)
    return {
        f"{prefix}_radius_count": int(values.size),
        f"{prefix}_radius_mean": float(values.mean()),
        f"{prefix}_radius_std": float(values.std(ddof=0)),
        f"{prefix}_radius_min": float(values.min()),
        f"{prefix}_radius_max": float(values.max()),
    }


def _circle_radius_stats(
    planned_radii: list[float],
    accepted_radii: list[float],
    radius_range: tuple[float, float],
    radius_distribution: str,
    radius_mean: float | None,
    radius_std: float | None,
    lognormal_sigma: float | None = None,
) -> dict[str, float | int | None]:
    resolved_mean, resolved_std = _resolve_circle_radius_parameters(
        radius_range=radius_range,
        radius_mean=radius_mean,
        radius_std=radius_std,
    )
    stats: dict[str, float | int | None] = {
        "radius_mean": resolved_mean,
        "radius_std": resolved_std,
        "lognormal_sigma": (
            float(lognormal_sigma)
            if radius_distribution == "truncated_lognormal" and lognormal_sigma is not None
            else None
        ),
    }
    stats.update(_basic_radius_stats("planned", planned_radii))
    stats.update(_basic_radius_stats("accepted", accepted_radii))
    stats["accepted_radius_ks_distance"] = _kolmogorov_smirnov_distance(
        radii=accepted_radii,
        radius_range=radius_range,
        radius_distribution=radius_distribution,
        radius_mean=radius_mean,
        radius_std=radius_std,
        lognormal_sigma=lognormal_sigma,
    )
    return stats


def _empty_roundness_stats() -> dict[str, float | int | None]:
    return {
        "particle_roundness_count": 0,
        "particle_roundness_mean": None,
        "particle_roundness_std": None,
        "particle_roundness_area_weighted_mean": None,
        "particle_roundness_median": None,
        "particle_roundness_min": None,
        "particle_roundness_max": None,
    }


def _roundness_stats_from_values(
    roundness_values: list[float],
    areas: list[float],
) -> dict[str, float | int | None]:
    if not roundness_values:
        return _empty_roundness_stats()

    values = np.asarray(roundness_values, dtype=float)
    weights = np.asarray(areas, dtype=float)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
        area_weighted_mean: float | None = None
    else:
        area_weighted_mean = float(np.average(values, weights=weights))

    return {
        "particle_roundness_count": int(values.size),
        "particle_roundness_mean": float(values.mean()),
        "particle_roundness_std": float(values.std(ddof=0)),
        "particle_roundness_area_weighted_mean": area_weighted_mean,
        "particle_roundness_median": float(np.median(values)),
        "particle_roundness_min": float(values.min()),
        "particle_roundness_max": float(values.max()),
    }


def _reference_particle_radius(polygon: Polygon) -> float:
    min_x, min_y, max_x, max_y = polygon.bounds
    tolerance = max(max_x - min_x, max_y - min_y) / 1000.0
    tolerance = max(tolerance, 1e-8)
    try:
        center = polylabel(polygon, tolerance=tolerance)
        radius = float(center.distance(polygon.boundary))
    except Exception:
        radius = 0.0

    if radius > 1e-12 and np.isfinite(radius):
        return radius
    return math.sqrt(float(polygon.area) / math.pi)


def _particle_roundness_value(
    polygon: Polygon,
    corner_radii: list[float] | None,
) -> float:
    if corner_radii is None:
        return 0.0

    valid_radii = [
        float(radius)
        for radius in corner_radii
        if np.isfinite(radius) and radius > 0.0
    ]
    if not valid_radii:
        return 0.0

    reference_radius = _reference_particle_radius(polygon)
    if reference_radius <= 1e-12:
        return 0.0

    return float(np.clip(np.mean(valid_radii) / reference_radius, 0.0, 1.0))


def compute_particle_roundness_stats(
    geometries: Iterable[BaseGeometry],
    corner_radii_by_particle: list[list[float] | None] | None = None,
    min_area: float = 1e-12,
) -> dict[str, float | int | None]:
    """Estimate roundness as mean corner radius divided by inscribed radius.

    Use polylabel to estimate the inscribed radius. Straight-sided
    polygons without rounded corners have roundness zero.
    """
    particles = list(geometries)
    if corner_radii_by_particle is None:
        corner_radii_by_particle = [None for _ in particles]

    roundness_values: list[float] = []
    areas: list[float] = []

    for index, geometry in enumerate(particles):
        corner_radii = (
            corner_radii_by_particle[index]
            if index < len(corner_radii_by_particle)
            else None
        )
        for polygon in _iter_polygons(geometry):
            area = float(polygon.area)
            if area <= min_area:
                continue
            roundness_values.append(_particle_roundness_value(polygon, corner_radii))
            areas.append(area)

    return _roundness_stats_from_values(roundness_values, areas)


def _circle_particle_roundness_stats(
    circles: list[Circle],
) -> dict[str, float | int | None]:
    if not circles:
        return _empty_roundness_stats()

    areas = [math.pi * radius * radius for _, _, radius in circles]
    roundness_values = [1.0 for _ in circles]
    return _roundness_stats_from_values(roundness_values, areas)


def _circle_cementation_stats(circles: list[Circle]) -> tuple[int, float]:
    """Count overlapping circles and compute their fraction."""
    if not circles:
        return 0, 0.0

    cemented_indices: set[int] = set()
    for first_index, (x1, y1, radius1) in enumerate(circles):
        for second_index in range(first_index + 1, len(circles)):
            x2, y2, radius2 = circles[second_index]
            distance_sq = (x1 - x2) ** 2 + (y1 - y2) ** 2
            threshold = radius1 + radius2
            if distance_sq < threshold * threshold:
                cemented_indices.add(first_index)
                cemented_indices.add(second_index)

    cemented_count = len(cemented_indices)
    return cemented_count, cemented_count / len(circles)


def _make_rng(seed: int | None) -> np.random.Generator:
    """Create a NumPy generator from the supplied seed."""
    return np.random.default_rng(seed)


def _domain_frame_points(phys_size: tuple[float, float]) -> list[tuple[float, float]]:
    phys_width, phys_height = phys_size
    return [
        (0.0, 0.0),
        (phys_width, 0.0),
        (phys_width, phys_height),
        (0.0, phys_height),
        (0.0, 0.0),
    ]


def _ensure_dxf_layer(doc: ezdxf.document.Drawing, name: str, color: int) -> None:
    if name not in doc.layers:
        doc.layers.add(name=name, color=color)


def _cell_key(x: float, y: float, cell_size: float) -> tuple[int, int]:
    return int(x // cell_size), int(y // cell_size)


def _nearby_cell_keys(
    key: tuple[int, int],
    search_radius: int = 1,
) -> Iterable[tuple[int, int]]:
    """List grid cells around a candidate circle for collision checks."""
    ix, iy = key
    for dx in range(-search_radius, search_radius + 1):
        for dy in range(-search_radius, search_radius + 1):
            yield ix + dx, iy + dy


def _is_inside_domain(
    cx: float,
    cy: float,
    radius: float,
    phys_size: tuple[float, float],
    min_gap: float,
    allow_vertical_boundary_overlap: bool = False,
) -> bool:
    """Check whether a circle satisfies the domain boundaries.

    With vertical boundary overlap enabled, its centre must lie between
    the top and bottom boundaries, but the circle may cross them.
    """
    phys_width, phys_height = phys_size
    inside_x = (
        cx - radius >= min_gap
        and cx + radius <= phys_width - min_gap
    )
    if allow_vertical_boundary_overlap:
        inside_y = 0.0 <= cy <= phys_height
    else:
        inside_y = (
            cy - radius >= min_gap
            and cy + radius <= phys_height - min_gap
        )
    return inside_x and inside_y


def _collides_with_existing(
    candidate: Circle,
    circles: list[Circle],
    spatial_grid: dict[tuple[int, int], list[int]],
    cell_size: float,
    min_gap: float,
    max_overlap_fraction: float,
) -> bool:
    """Check nearby grid cells for existing circles that overlap the candidate."""
    cx, cy, radius = candidate
    key = _cell_key(cx, cy, cell_size)

    for nearby_key in _nearby_cell_keys(key):
        for circle_index in spatial_grid.get(nearby_key, []):
            other_x, other_y, other_radius = circles[circle_index]
            radius_sum = radius + other_radius
            min_center_distance = radius_sum * (1.0 - max_overlap_fraction) + min_gap
            distance_sq = (cx - other_x) ** 2 + (cy - other_y) ** 2
            if distance_sq < min_center_distance * min_center_distance:
                return True

    return False


def _add_circle_to_grid(
    circle: Circle,
    circle_index: int,
    spatial_grid: dict[tuple[int, int], list[int]],
    cell_size: float,
) -> None:
    key = _cell_key(circle[0], circle[1], cell_size)
    spatial_grid.setdefault(key, []).append(circle_index)


def rasterize_circle_particles(
    image_size: tuple[int, int],
    phys_size: tuple[float, float],
    circles: list[Circle],
) -> np.ndarray:
    """Rasterize continuous circles at image-pixel center coordinates.

    The same floating-point centers and radii are written to DXF for COMSOL.
    Evaluating them directly at pixel centers keeps the CNN pore mask aligned
    with the regular-grid COMSOL field export. Rounding every circle to integer
    pixels instead causes boundary errors to accumulate across the hundreds of
    particles in one sample.
    """
    height, width = image_size
    phys_width, phys_height = phys_size
    if height <= 0 or width <= 0:
        raise ValueError("image_size values must be positive.")
    if phys_width <= 0.0 or phys_height <= 0.0:
        raise ValueError("phys_size values must be positive.")

    matrix = np.ones((height, width), dtype=np.uint8)
    x_coords = (np.arange(width, dtype=np.float64) + 0.5) * phys_width / width
    y_coords = (np.arange(height, dtype=np.float64) + 0.5) * phys_height / height
    xx = x_coords[None, :]
    yy = y_coords[:, None]

    for cx, cy, radius in circles:
        if radius <= 0.0:
            raise ValueError("Circle radii must be positive.")
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
        matrix[mask] = 0

    return matrix


def _rasterize_circles(
    image_size: tuple[int, int],
    phys_size: tuple[float, float],
    circles: list[Circle],
) -> np.ndarray:
    """Rasterize the circular particles."""
    return rasterize_circle_particles(image_size, phys_size, circles)


def _save_circles_as_dxf(
    dxf_save_path: str | Path,
    phys_size: tuple[float, float],
    circles: list[Circle],
) -> None:
    """Write the rectangular domain and circular solids to a COMSOL DXF."""
    dxf_path = Path(dxf_save_path)
    dxf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # The outer boundary defines the COMSOL domain.
    msp.add_lwpolyline(_domain_frame_points(phys_size), close=True)

    for cx, cy, radius in circles:
        msp.add_circle(
            center=(cx, cy),
            radius=radius,
        )

    doc.saveas(dxf_path)


def save_circle_particles_dxf(
    dxf_save_path: str | Path,
    phys_size: tuple[float, float],
    circles: list[Circle],
) -> None:
    """Public DXF export helper for an already accepted circle sample."""
    _save_circles_as_dxf(
        dxf_save_path=dxf_save_path,
        phys_size=phys_size,
        circles=circles,
    )


def _circle_pore_geometry(
    phys_size: tuple[float, float],
    circles: list[Circle],
) -> BaseGeometry:
    """Construct the pore geometry around the circular particles."""
    phys_width, phys_height = phys_size
    domain = box(0.0, 0.0, phys_width, phys_height)
    if not circles:
        return domain

    solid_particles = unary_union(
        [Point(cx, cy).buffer(radius, quad_segs=32) for cx, cy, radius in circles]
    )
    return domain.difference(solid_particles).buffer(0.0)


def _validate_voronoi_inputs(
    image_size: tuple[int, int],
    phys_size: tuple[float, float],
    num_points: int,
    channel_width: float,
    cell_removal_probability: float,
    boundary_margin: float,
    side_buffer_width: float,
) -> None:
    """Validate the channel-type Voronoi parameters."""
    height, width = image_size
    phys_width, phys_height = phys_size

    if height <= 0 or width <= 0:
        raise ValueError("image_size must contain positive integers.")
    if phys_width <= 0 or phys_height <= 0:
        raise ValueError("phys_size must contain positive values.")
    if num_points < 3:
        raise ValueError("num_points must be at least 3 for a Voronoi diagram.")
    if channel_width <= 0:
        raise ValueError("channel_width must be positive.")
    if not 0.0 <= cell_removal_probability < 1.0:
        raise ValueError("cell_removal_probability must satisfy 0 <= p < 1.")
    if boundary_margin < 0:
        raise ValueError("boundary_margin must be non-negative.")
    if side_buffer_width < 0:
        raise ValueError("side_buffer_width must be non-negative.")
    if 2.0 * boundary_margin >= min(phys_width, phys_height):
        raise ValueError("boundary_margin is too large for the physical domain.")
    if channel_width >= min(phys_width, phys_height):
        raise ValueError("channel_width is too large for the physical domain.")
    if 2.0 * side_buffer_width >= phys_width:
        raise ValueError("side_buffer_width is too large for the physical domain.")


def _resolve_side_buffer_width(
    phys_size: tuple[float, float],
    channel_width: float,
    side_buffer_width: float | None,
) -> float:
    """Resolve the optional inlet and outlet strips.

    The default omits the strips. Supply a positive width to include them.
    """
    if side_buffer_width is not None:
        return side_buffer_width
    # Use a zero-width side buffer by default.
    return 0.0


def _rasterize_pore_geometry(
    image_size: tuple[int, int],
    phys_size: tuple[float, float],
    pore_geometry: BaseGeometry,
) -> np.ndarray:
    """Rasterize pore channels as one and solids as zero."""
    height, width = image_size
    phys_width, phys_height = phys_size
    matrix = np.zeros((height, width), dtype=np.uint8)

    # Classify each pixel at its centre.
    x_coords = (np.arange(width) + 0.5) * phys_width / width
    y_coords = (np.arange(height) + 0.5) * phys_height / height
    xx, yy = np.meshgrid(x_coords, y_coords)

    pore_mask = contains_xy(pore_geometry, xx, yy)
    matrix[pore_mask] = 1
    return matrix


def _iter_polygons(geometry: BaseGeometry) -> Iterable[Polygon]:
    """Yield the polygons in a Shapely geometry for DXF export."""
    if geometry.is_empty:
        return
    if isinstance(geometry, Polygon):
        yield geometry
    elif isinstance(geometry, MultiPolygon | GeometryCollection):
        for part in geometry.geoms:
            yield from _iter_polygons(part)


def _remove_collinear_polyline_points(
    points: list[tuple[float, float]],
    tolerance: float = 1e-10,
) -> list[tuple[float, float]]:
    if len(points) <= 3:
        return points

    is_closed = points[0] == points[-1]
    ring = points[:-1] if is_closed else points[:]
    if len(ring) <= 3:
        return points

    cleaned: list[tuple[float, float]] = []
    count = len(ring)
    for index, current in enumerate(ring):
        previous = ring[index - 1] if is_closed or index > 0 else None
        next_point = ring[(index + 1) % count] if is_closed or index < count - 1 else None
        if previous is None or next_point is None:
            cleaned.append(current)
            continue

        dx1 = current[0] - previous[0]
        dy1 = current[1] - previous[1]
        dx2 = next_point[0] - current[0]
        dy2 = next_point[1] - current[1]
        cross = dx1 * dy2 - dy1 * dx2
        dot = dx1 * dx2 + dy1 * dy2
        scale = max(1.0, abs(dx1), abs(dy1), abs(dx2), abs(dy2))
        if abs(cross) <= tolerance * scale and dot >= -tolerance:
            continue
        cleaned.append(current)

    if is_closed and cleaned:
        cleaned.append(cleaned[0])
    return cleaned


def _geometry_connects_left_right(
    geometry: BaseGeometry,
    phys_size: tuple[float, float],
    tolerance: float = 1e-9,
) -> bool:
    """Test if one pore polygon touches both flow boundaries."""
    phys_width, _ = phys_size

    for polygon in _iter_polygons(geometry):
        min_x, _, max_x, _ = polygon.bounds
        touches_left = min_x <= tolerance
        touches_right = max_x >= phys_width - tolerance
        if touches_left and touches_right:
            return True

    return False


def _has_degenerate_boundary_contact(
    geometry: BaseGeometry,
    min_contact_length: float,
) -> bool:
    if geometry.is_empty:
        return False

    geom_type = geometry.geom_type
    if geom_type in {"Point", "MultiPoint"}:
        return True
    if geom_type in {"LineString", "LinearRing"}:
        return geometry.length <= min_contact_length
    if geom_type == "MultiLineString":
        return any(
            part.length <= min_contact_length
            for part in geometry.geoms
            if not part.is_empty
        )
    if isinstance(geometry, GeometryCollection):
        return any(
            _has_degenerate_boundary_contact(part, min_contact_length)
            for part in geometry.geoms
        )
    return geometry.length <= min_contact_length


def _count_boundary_point_contacts(
    solid_geometry: BaseGeometry,
    phys_size: tuple[float, float],
    min_contact_length: float = 1e-8,
) -> int:
    """Count solid particles that touch the outer frame only at points/tiny edges."""
    phys_width, phys_height = phys_size
    domain_boundary = box(0.0, 0.0, phys_width, phys_height).boundary

    count = 0
    for polygon in _iter_polygons(solid_geometry):
        contact = polygon.boundary.intersection(domain_boundary)
        if _has_degenerate_boundary_contact(contact, min_contact_length):
            count += 1
    return count


def _add_side_buffers(
    pore_geometry: BaseGeometry,
    phys_size: tuple[float, float],
    side_buffer_width: float,
) -> BaseGeometry:
    if side_buffer_width <= 0:
        return pore_geometry

    phys_width, phys_height = phys_size
    domain = box(0.0, 0.0, phys_width, phys_height)
    left_buffer = box(0.0, 0.0, side_buffer_width, phys_height)
    right_buffer = box(
        phys_width - side_buffer_width,
        0.0,
        phys_width,
        phys_height,
    )
    return (
        pore_geometry.union(left_buffer)
        .union(right_buffer)
        .intersection(domain)
        .buffer(0.0)
    )


def _sample_removed_voronoi_cells(
    voronoi_cells: BaseGeometry,
    domain: Polygon,
    rng: np.random.Generator,
    cell_removal_probability: float,
    remove_boundary_cells: bool,
    min_cell_area: float = 1e-10,
) -> list[Polygon]:
    """Select Voronoi cells to open as wider pores."""
    if cell_removal_probability <= 0:
        return []

    removed_cells: list[Polygon] = []
    domain_boundary = domain.boundary
    for cell in _iter_polygons(voronoi_cells):
        clipped = cell.intersection(domain).buffer(0.0)
        for polygon in _iter_polygons(clipped):
            if polygon.area < min_cell_area:
                continue
            if (
                not remove_boundary_cells
                and not polygon.boundary.intersection(domain_boundary).is_empty
            ):
                continue
            if rng.random() < cell_removal_probability:
                removed_cells.append(polygon)

    return removed_cells


def _save_pore_geometry_as_dxf(
    dxf_save_path: str | Path,
    phys_size: tuple[float, float],
    pore_geometry: BaseGeometry,
    min_area: float = 1e-10,
) -> None:
    """Write the domain frame and channel polygons to a COMSOL DXF.

    Import the interior polygons as fluid regions for the channel geometry.
    """
    dxf_path = Path(dxf_save_path)
    dxf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010")
    _ensure_dxf_layer(doc, DXF_LAYER_PORE_CHANNELS, color=5)
    msp = doc.modelspace()

    # The outer boundary locates the domain, inlet, and outlet.
    for polygon in _iter_polygons(pore_geometry):
        if polygon.area < min_area:
            continue

        exterior = _remove_collinear_polyline_points(
            [(float(x), float(y)) for x, y in polygon.exterior.coords]
        )
        if len(exterior) >= 4:
            msp.add_lwpolyline(
                exterior,
                close=True,
                dxfattribs={"layer": DXF_LAYER_PORE_CHANNELS},
            )

        for interior in polygon.interiors:
            interior_points = _remove_collinear_polyline_points(
                [(float(x), float(y)) for x, y in interior.coords]
            )
            if len(interior_points) >= 4:
                msp.add_lwpolyline(
                    interior_points,
                    close=True,
                    dxfattribs={"layer": DXF_LAYER_PORE_CHANNELS},
                )

    doc.saveas(dxf_path)


def save_voronoi_pore_geometry_dxf(
    dxf_save_path: str | Path,
    phys_size: tuple[float, float],
    pore_geometry: BaseGeometry,
    min_area: float = 1e-10,
) -> None:
    """Public DXF export helper for an already accepted Voronoi pore geometry."""
    _save_pore_geometry_as_dxf(
        dxf_save_path=dxf_save_path,
        phys_size=phys_size,
        pore_geometry=pore_geometry,
        min_area=min_area,
    )


def generate_voronoi_porous_media(
    image_size: tuple[int, int] = (400, 400),
    phys_size: tuple[float, float] = (1.0, 1.0),
    num_points: int = 45,
    channel_width: float = 0.012,
    cell_removal_probability: float = 0.0,
    boundary_margin: float = 0.02,
    side_buffer_width: float | None = 0.0,
    remove_boundary_cells: bool = False,
    reject_boundary_point_contacts: bool = True,
    boundary_contact_min_length: float = 1e-8,
    dxf_save_path: str | Path | None = None,
    seed: int | None = None,
    verbose: bool = True,
) -> VoronoiPorousSample:
    """Generate porous media from fixed-width Voronoi channels and opened cells.

    Seed the domain, buffer the Voronoi edges, and add selected cells as
    wider pores before rasterizing the resulting pore geometry.
    """
    resolved_side_buffer_width = _resolve_side_buffer_width(
        phys_size=phys_size,
        channel_width=channel_width,
        side_buffer_width=side_buffer_width,
    )

    _validate_voronoi_inputs(
        image_size=image_size,
        phys_size=phys_size,
        num_points=num_points,
        channel_width=channel_width,
        cell_removal_probability=cell_removal_probability,
        boundary_margin=boundary_margin,
        side_buffer_width=resolved_side_buffer_width,
    )

    rng = _make_rng(seed)
    phys_width, phys_height = phys_size
    domain = box(0.0, 0.0, phys_width, phys_height)

    seed_points = np.column_stack(
        [
            rng.uniform(boundary_margin, phys_width - boundary_margin, num_points),
            rng.uniform(boundary_margin, phys_height - boundary_margin, num_points),
        ]
    )

    # Buffer edges in an enlarged box before clipping them to the domain.
    # This keeps the buffer end caps outside the domain.
    boundary_extension = max(
        channel_width,
        resolved_side_buffer_width,
        0.05 * max(phys_width, phys_height),
    )
    extended_domain = box(
        -boundary_extension,
        -boundary_extension,
        phys_width + boundary_extension,
        phys_height + boundary_extension,
    )
    seed_multipoint = MultiPoint(seed_points)
    voronoi_edges = voronoi_polygons(
        seed_multipoint,
        extend_to=extended_domain,
        only_edges=True,
    )
    voronoi_cells = voronoi_polygons(
        seed_multipoint,
        extend_to=extended_domain,
        only_edges=False,
    )

    # Buffer the Voronoi edges into channels that reach the flow boundaries.
    throat_geometry = (
        voronoi_edges.buffer(
            channel_width / 2.0,
            cap_style="flat",
            join_style="bevel",
        )
        .intersection(domain)
        .buffer(0.0)
    )
    removed_cells = _sample_removed_voronoi_cells(
        voronoi_cells=voronoi_cells,
        domain=domain,
        rng=rng,
        cell_removal_probability=cell_removal_probability,
        remove_boundary_cells=remove_boundary_cells,
    )
    removed_cell_geometry = (
        unary_union(removed_cells).intersection(domain).buffer(0.0)
        if removed_cells
        else GeometryCollection()
    )
    pore_geometry = throat_geometry.union(removed_cell_geometry).buffer(0.0)
    pore_geometry = _add_side_buffers(
        pore_geometry=pore_geometry,
        phys_size=phys_size,
        side_buffer_width=resolved_side_buffer_width,
    )

    if pore_geometry.is_empty:
        raise RuntimeError("Voronoi pore geometry is empty; check input parameters.")

    solid_geometry = domain.difference(pore_geometry).buffer(0.0)
    roundness_stats = compute_particle_roundness_stats(
        list(_iter_polygons(solid_geometry))
    )
    boundary_point_contact_count = _count_boundary_point_contacts(
        solid_geometry=solid_geometry,
        phys_size=phys_size,
        min_contact_length=boundary_contact_min_length,
    )
    if reject_boundary_point_contacts and boundary_point_contact_count:
        raise RuntimeError(
            "Voronoi solid geometry has point/tiny-edge contacts with the "
            "outer boundary; regenerate the sample for stable COMSOL selection."
        )

    connects_left_right = _geometry_connects_left_right(pore_geometry, phys_size)
    if not connects_left_right:
        raise RuntimeError(
            "Voronoi pore channel does not connect left and right boundaries. "
            "Try increasing num_points or channel_width."
        )

    matrix = _rasterize_pore_geometry(
        image_size=image_size,
        phys_size=phys_size,
        pore_geometry=pore_geometry,
    )
    porosity = float(matrix.mean())

    if dxf_save_path is not None:
        _save_pore_geometry_as_dxf(
            dxf_save_path=dxf_save_path,
            phys_size=phys_size,
            pore_geometry=pore_geometry,
        )

    if verbose:
        print(
            "Voronoi channels generated | "
            f"Seeds: {num_points} | "
            f"Channel width: {channel_width:.4f} | "
            f"Cell opening probability: {cell_removal_probability:.3f} | "
            f"Opened cells: {len(removed_cells)} | "
            f"Porosity: {porosity:.4f}"
        )

    return VoronoiPorousSample(
        matrix=matrix,
        porosity=porosity,
        seed_points=seed_points,
        pore_geometry=pore_geometry,
        channel_width=channel_width,
        cell_removal_probability=cell_removal_probability,
        removed_cell_count=len(removed_cells),
        removed_cell_area=float(removed_cell_geometry.area),
        side_buffer_width=resolved_side_buffer_width,
        connects_left_right=connects_left_right,
        boundary_point_contact_count=boundary_point_contact_count,
        roundness_stats=roundness_stats,
    )


def generate_circle_particles(
    image_size: tuple[int, int] = (400, 400),
    phys_size: tuple[float, float] = (1.0, 1.0),
    target_circles: int = 100,
    radius_range: tuple[float, float] = (0.02, 0.08),
    radius_distribution: str = "truncated_normal",
    radius_mean: float | None = None,
    radius_std: float | None = None,
    lognormal_sigma: float | None = None,
    radius_placement_order: str = "descending",
    placement_attempts_per_radius: int | None = None,
    allow_overlap: bool = False,
    max_overlap_fraction: float = 0.0,
    cementation_radius_growth: float = 0.0,
    allow_vertical_boundary_overlap: bool = False,
    require_connected: bool = False,
    min_gap: float = 0.01,
    max_attempts: int = 50000,
    dxf_save_path: str | Path | None = None,
    seed: int | None = None,
    verbose: bool = True,
) -> CircleParticleSample:
    """Generate circular particles, a pore mask, and optionally a DXF.

    Image size is (height, width) and physical size is (width, height).
    Circle radii and gaps use the domain units. Radii are drawn from the
    selected distribution within radius_range. A spatial grid limits
    collision checks to nearby circles. The seed controls random sampling.
    """
    radius_distribution = _normalize_circle_radius_distribution(radius_distribution)
    radius_placement_order = _normalize_circle_radius_placement_order(
        radius_placement_order
    )
    _validate_circle_inputs(
        image_size=image_size,
        phys_size=phys_size,
        target_circles=target_circles,
        radius_range=radius_range,
        radius_distribution=radius_distribution,
        radius_mean=radius_mean,
        radius_std=radius_std,
        lognormal_sigma=lognormal_sigma,
        radius_placement_order=radius_placement_order,
        placement_attempts_per_radius=placement_attempts_per_radius,
        min_gap=min_gap,
        max_attempts=max_attempts,
        allow_overlap=allow_overlap,
        max_overlap_fraction=max_overlap_fraction,
        cementation_radius_growth=cementation_radius_growth,
        allow_vertical_boundary_overlap=allow_vertical_boundary_overlap,
    )

    rng = _make_rng(seed)
    circles: list[Circle] = []
    spatial_grid: dict[tuple[int, int], list[int]] = {}
    max_radius = radius_range[1]
    cell_size = 2.0 * max_radius + min_gap
    attempts = 0

    planned_radii = _sample_circle_radii(
        rng=rng,
        count=target_circles,
        radius_range=radius_range,
        radius_distribution=radius_distribution,
        radius_mean=radius_mean,
        radius_std=radius_std,
        lognormal_sigma=lognormal_sigma,
    )
    ordered_radii = _order_circle_radii(
        radii=planned_radii,
        radius_placement_order=radius_placement_order,
    )
    center_attempt_budget = (
        placement_attempts_per_radius
        if placement_attempts_per_radius is not None
        else max(128, max_attempts // max(1, target_circles))
    )
    placement_overlap_fraction = (
        0.0
        if cementation_radius_growth > 0.0
        else (max_overlap_fraction if allow_overlap else 0.0)
    )

    remaining_radii = list(ordered_radii)
    while remaining_radii and attempts < max_attempts:
        next_remaining_radii: list[float] = []

        for radius in remaining_radii:
            if attempts >= max_attempts:
                next_remaining_radii.append(radius)
                continue

            placed = False
            local_attempts = 0
            while attempts < max_attempts and local_attempts < center_attempt_budget:
                attempts += 1
                local_attempts += 1

                # Sample centres directly within the permitted range.
                boundary_radius = radius + cementation_radius_growth
                cx = float(
                    rng.uniform(
                        min_gap + boundary_radius,
                        phys_size[0] - min_gap - boundary_radius,
                    )
                )
                y_lower = (
                    0.0
                    if allow_vertical_boundary_overlap
                    else min_gap + boundary_radius
                )
                y_upper = (
                    phys_size[1]
                    if allow_vertical_boundary_overlap
                    else phys_size[1] - min_gap - boundary_radius
                )
                cy = float(rng.uniform(y_lower, y_upper))
                candidate = (cx, cy, radius)

                if not _is_inside_domain(
                    cx,
                    cy,
                    boundary_radius,
                    phys_size,
                    min_gap,
                    allow_vertical_boundary_overlap=allow_vertical_boundary_overlap,
                ):
                    continue

                if _collides_with_existing(
                    candidate=candidate,
                    circles=circles,
                    spatial_grid=spatial_grid,
                    cell_size=cell_size,
                    min_gap=min_gap,
                    max_overlap_fraction=placement_overlap_fraction,
                ):
                    continue

                circles.append(candidate)
                _add_circle_to_grid(
                    candidate,
                    len(circles) - 1,
                    spatial_grid,
                    cell_size,
                )
                placed = True
                break

            if not placed:
                next_remaining_radii.append(radius)

        if (
            len(next_remaining_radii) == len(remaining_radii)
            and attempts >= max_attempts
        ):
            break
        remaining_radii = next_remaining_radii

    base_circles = list(circles)
    if cementation_radius_growth > 0.0:
        circles = [
            (cx, cy, radius + cementation_radius_growth)
            for cx, cy, radius in circles
        ]

    matrix = _rasterize_circles(
        image_size=image_size,
        phys_size=phys_size,
        circles=circles,
    )
    porosity = float(matrix.mean())
    reached_target = len(circles) == target_circles
    pore_geometry = _circle_pore_geometry(phys_size=phys_size, circles=circles)
    connects_left_right = _geometry_connects_left_right(pore_geometry, phys_size)
    accepted_radii = [radius for _, _, radius in base_circles]
    radius_stats = _circle_radius_stats(
        planned_radii=planned_radii,
        accepted_radii=accepted_radii,
        radius_range=radius_range,
        radius_distribution=radius_distribution,
        radius_mean=radius_mean,
        radius_std=radius_std,
        lognormal_sigma=lognormal_sigma,
    )
    roundness_stats = _circle_particle_roundness_stats(circles)
    cemented_particle_count, cementation_degree = _circle_cementation_stats(circles)

    if dxf_save_path is not None:
        _save_circles_as_dxf(
            dxf_save_path=dxf_save_path,
            phys_size=phys_size,
            circles=circles,
        )

    if verbose:
        print(
            "Circular particles generated | "
            f"Overlap allowed: {allow_overlap} | "
            f"Maximum overlap fraction: {max_overlap_fraction:.2f} | "
            f"Cementation radius growth: {cementation_radius_growth:.4f} | "
            f"Cementation fraction: {cementation_degree:.3f} | "
            f"Attempts: {attempts} | "
            f"Particles: {len(circles)} / {target_circles} | "
            f"Porosity: {porosity:.4f} | "
            f"Spans left to right: {connects_left_right}"
        )
        if not reached_target:
            print(
                "Warning: Target particle count was not reached. Reduce target_circles, "
                "radius_range, or min_gap, or increase max_attempts."
            )
        if require_connected and not connects_left_right:
            print("Warning: Pore space does not span left to right.")

    return CircleParticleSample(
        matrix=matrix,
        porosity=porosity,
        circles=circles,
        attempts=attempts,
        reached_target=reached_target,
        connects_left_right=connects_left_right,
        planned_radii=planned_radii,
        radius_stats=radius_stats,
        roundness_stats=roundness_stats,
        cemented_particle_count=cemented_particle_count,
        cementation_degree=cementation_degree,
    )

"""Article-style curved Voronoi particle porous media generator.

The existing project uses ``1 mm x 1 mm`` geometry coordinates and 400 x 400
image matrices. This module follows that convention:

- geometry and DXF coordinates are in millimeters;
- matrices use ``1 = pore/fluid`` and ``0 = solid``;
- PNG previews default to ``white = solid`` and ``black = pore``.

The method is inspired by Geng et al. (2024), where particles are represented
by curved Voronoi polygons and pore throats are controlled by ``d`` and ``h``.
The default ``d/h`` ranges are scaled from the paper's 400 um domain to this
project's 1 mm domain so the relative visual scale stays comparable.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import ezdxf
import numpy as np
from PIL import Image
from shapely import MultiPoint, box, contains_xy, voronoi_polygons
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


DXF_LAYER_DOMAIN_FRAME = "DOMAIN_FRAME"
DXF_LAYER_SOLID_FEATURES = "SOLID_FEATURES"
UM_PER_MM = 1000.0


@dataclass(frozen=True)
class ArticleVoronoiConfig:
    """Parameters for the project-aligned curved Voronoi generator."""

    image_size: tuple[int, int] = (400, 400)
    phys_size_mm: tuple[float, float] = (1.0, 1.0)
    d_range_um: tuple[float, float] = (40.0, 90.0)
    h_range_um: tuple[float, float] = (8.0, 37.5)
    d_um: float | None = None
    h_um: float | None = None
    max_h_over_d: float = 0.75
    h_shrink_factor: float = 0.4
    cell_area_factor: float = 3.6
    target_particles: int | None = None
    min_particles: int = 60
    max_particles: int = 260
    seed_point_mode: str = "random"
    min_seed_spacing_factor: float = 0.30
    point_jitter: float = 0.85
    smooth_iterations: int = 3
    min_particle_area_mm2: float = 1e-6
    porosity_min: float = 0.15
    porosity_max: float = 0.45
    porosity_bin_width: float = 0.05
    max_attempts_per_sample: int = 300
    allow_disconnected: bool = False


@dataclass(frozen=True)
class ArticleVoronoiSample:
    """Generated sample with raster and vector geometry."""

    matrix: np.ndarray
    porosity: float
    d_um: float
    h_um: float
    d_mm: float
    h_mm: float
    effective_shrink_mm: float
    target_particles: int
    seed_points: np.ndarray
    particles: list[Polygon]
    solid_geometry: BaseGeometry
    fluid_geometry: BaseGeometry
    connects_left_right: bool

    @property
    def effective_shrink_um(self) -> float:
        return self.effective_shrink_mm * UM_PER_MM


def um_to_mm(value_um: float) -> float:
    return value_um / UM_PER_MM


def validate_config(config: ArticleVoronoiConfig) -> None:
    height, width = config.image_size
    phys_width, phys_height = config.phys_size_mm
    d_min, d_max = config.d_range_um
    h_min, h_max = config.h_range_um

    if height <= 0 or width <= 0:
        raise ValueError("image_size must contain positive integers.")
    if phys_width <= 0 or phys_height <= 0:
        raise ValueError("phys_size_mm must contain positive values.")
    if d_min <= 0 or d_max <= 0 or d_min > d_max:
        raise ValueError("d_range_um must satisfy 0 < min <= max.")
    if h_min <= 0 or h_max <= 0 or h_min > h_max:
        raise ValueError("h_range_um must satisfy 0 < min <= max.")
    if config.d_um is not None and config.d_um <= 0:
        raise ValueError("d_um must be positive when provided.")
    if config.h_um is not None and config.h_um <= 0:
        raise ValueError("h_um must be positive when provided.")
    if config.h_shrink_factor <= 0:
        raise ValueError("h_shrink_factor must be positive.")
    if config.cell_area_factor <= 0:
        raise ValueError("cell_area_factor must be positive.")
    if config.target_particles is not None and config.target_particles <= 0:
        raise ValueError("target_particles must be positive when provided.")
    if config.min_particles <= 0 or config.max_particles <= 0:
        raise ValueError("particle limits must be positive.")
    if config.min_particles > config.max_particles:
        raise ValueError("min_particles cannot exceed max_particles.")
    if config.seed_point_mode not in {"random", "jittered_grid"}:
        raise ValueError("seed_point_mode must be 'random' or 'jittered_grid'.")
    if config.min_seed_spacing_factor < 0:
        raise ValueError("min_seed_spacing_factor must be non-negative.")
    if not 0.0 <= config.point_jitter <= 1.0:
        raise ValueError("point_jitter must lie in [0, 1].")
    if config.smooth_iterations < 0:
        raise ValueError("smooth_iterations must be non-negative.")
    if config.min_particle_area_mm2 <= 0:
        raise ValueError("min_particle_area_mm2 must be positive.")
    if not 0.0 < config.porosity_min < config.porosity_max < 1.0:
        raise ValueError("porosity bounds must satisfy 0 < min < max < 1.")
    if config.porosity_bin_width <= 0:
        raise ValueError("porosity_bin_width must be positive.")
    if config.max_attempts_per_sample <= 0:
        raise ValueError("max_attempts_per_sample must be positive.")


def iter_polygons(geometry: BaseGeometry) -> Iterable[Polygon]:
    if geometry.is_empty:
        return
    if isinstance(geometry, Polygon):
        yield geometry
    elif isinstance(geometry, MultiPolygon | GeometryCollection):
        for part in geometry.geoms:
            yield from iter_polygons(part)


def sample_d_and_h(
    config: ArticleVoronoiConfig,
    rng: np.random.Generator,
) -> tuple[float, float]:
    d_min, d_max = config.d_range_um
    h_min, h_max = config.h_range_um
    d_um = float(config.d_um if config.d_um is not None else rng.uniform(d_min, d_max))

    capped_h_max = h_max
    if config.max_h_over_d > 0:
        capped_h_max = min(capped_h_max, d_um * config.max_h_over_d)
    if capped_h_max < h_min:
        capped_h_max = h_min

    h_um = float(config.h_um if config.h_um is not None else rng.uniform(h_min, capped_h_max))
    return d_um, h_um


def estimate_particle_count(config: ArticleVoronoiConfig, d_mm: float) -> int:
    if config.target_particles is not None:
        return int(np.clip(config.target_particles, config.min_particles, config.max_particles))

    phys_width, phys_height = config.phys_size_mm
    count = round((phys_width * phys_height) / (config.cell_area_factor * d_mm * d_mm))
    return int(np.clip(count, config.min_particles, config.max_particles))


def make_jittered_seed_points(
    config: ArticleVoronoiConfig,
    target_particles: int,
    margin_mm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    phys_width, phys_height = config.phys_size_mm
    aspect = phys_width / phys_height
    cols = max(1, math.ceil(math.sqrt(target_particles * aspect)))
    rows = max(1, math.ceil(target_particles / cols))
    cell_width = phys_width / cols
    cell_height = phys_height / rows
    margin = min(margin_mm, phys_width * 0.45, phys_height * 0.45)

    points: list[tuple[float, float]] = []
    for row in range(rows):
        for col in range(cols):
            if len(points) >= target_particles:
                break
            jitter_x = (rng.random() - 0.5) * config.point_jitter * cell_width
            jitter_y = (rng.random() - 0.5) * config.point_jitter * cell_height
            x_coord = (col + 0.5) * cell_width + jitter_x
            y_coord = (row + 0.5) * cell_height + jitter_y
            x_coord = float(np.clip(x_coord, margin, phys_width - margin))
            y_coord = float(np.clip(y_coord, margin, phys_height - margin))
            points.append((x_coord, y_coord))

    rng.shuffle(points)
    return np.asarray(points[:target_particles], dtype=float)


def make_random_seed_points(
    config: ArticleVoronoiConfig,
    target_particles: int,
    margin_mm: float,
    min_spacing_mm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample irregular Voronoi seeds with a soft minimum spacing constraint."""
    phys_width, phys_height = config.phys_size_mm
    margin = min(margin_mm, phys_width * 0.45, phys_height * 0.45)
    x_min, x_max = margin, phys_width - margin
    y_min, y_max = margin, phys_height - margin
    if x_min >= x_max or y_min >= y_max:
        raise RuntimeError("Seed point margin leaves no valid sampling area.")

    if min_spacing_mm <= 0:
        points = np.column_stack(
            [
                rng.uniform(x_min, x_max, target_particles),
                rng.uniform(y_min, y_max, target_particles),
            ]
        )
        return points.astype(float)

    for spacing_scale in (1.0, 0.85, 0.70, 0.55, 0.0):
        spacing = min_spacing_mm * spacing_scale
        spacing_sq = spacing * spacing
        points: list[tuple[float, float]] = []
        max_attempts = max(3000, target_particles * 160)

        for _ in range(max_attempts):
            x_coord = float(rng.uniform(x_min, x_max))
            y_coord = float(rng.uniform(y_min, y_max))
            if spacing > 0.0 and any(
                (x_coord - px) ** 2 + (y_coord - py) ** 2 < spacing_sq
                for px, py in points
            ):
                continue
            points.append((x_coord, y_coord))
            if len(points) >= target_particles:
                return np.asarray(points, dtype=float)

    raise RuntimeError(
        "Could not place enough random Voronoi seed points; "
        "reduce min_seed_spacing_factor or target particle count."
    )


def make_seed_points(
    config: ArticleVoronoiConfig,
    target_particles: int,
    margin_mm: float,
    d_mm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if config.seed_point_mode == "jittered_grid":
        return make_jittered_seed_points(
            config=config,
            target_particles=target_particles,
            margin_mm=margin_mm,
            rng=rng,
        )

    return make_random_seed_points(
        config=config,
        target_particles=target_particles,
        margin_mm=margin_mm,
        min_spacing_mm=config.min_seed_spacing_factor * d_mm,
        rng=rng,
    )


def chaikin_closed_ring(
    coords: list[tuple[float, float]],
    iterations: int,
) -> list[tuple[float, float]]:
    if len(coords) < 4 or iterations == 0:
        return coords

    ring = coords[:-1] if coords[0] == coords[-1] else coords[:]
    if len(ring) < 3:
        return coords

    for _ in range(iterations):
        new_ring: list[tuple[float, float]] = []
        count = len(ring)
        for index, p0 in enumerate(ring):
            p1 = ring[(index + 1) % count]
            q_point = (
                0.75 * p0[0] + 0.25 * p1[0],
                0.75 * p0[1] + 0.25 * p1[1],
            )
            r_point = (
                0.25 * p0[0] + 0.75 * p1[0],
                0.25 * p0[1] + 0.75 * p1[1],
            )
            new_ring.extend([q_point, r_point])
        ring = new_ring

    ring.append(ring[0])
    return ring


def curve_particle_polygon(
    polygon: Polygon,
    smooth_iterations: int,
    min_particle_area_mm2: float,
) -> list[Polygon]:
    base_coords = [
        (float(x_coord), float(y_coord))
        for x_coord, y_coord in polygon.exterior.coords
    ]
    smooth_coords = chaikin_closed_ring(base_coords, smooth_iterations)
    smoothed = Polygon(smooth_coords).buffer(0.0)
    return [
        part
        for part in iter_polygons(smoothed)
        if part.area >= min_particle_area_mm2
    ]


def geometry_connects_left_right(
    geometry: BaseGeometry,
    phys_size_mm: tuple[float, float],
    tolerance: float = 1e-9,
) -> bool:
    phys_width, _ = phys_size_mm
    for polygon in iter_polygons(geometry):
        min_x, _, max_x, _ = polygon.bounds
        if min_x <= tolerance and max_x >= phys_width - tolerance:
            return True
    return False


def rasterize_solid_geometry(
    image_size: tuple[int, int],
    phys_size_mm: tuple[float, float],
    solid_geometry: BaseGeometry,
) -> np.ndarray:
    height, width = image_size
    phys_width, phys_height = phys_size_mm
    matrix = np.ones((height, width), dtype=np.uint8)

    x_coords = (np.arange(width) + 0.5) * phys_width / width
    y_coords = (np.arange(height) + 0.5) * phys_height / height
    xx_grid, yy_grid = np.meshgrid(x_coords, y_coords)

    solid_mask = contains_xy(solid_geometry, xx_grid, yy_grid)
    matrix[solid_mask] = 0
    return matrix


def generate_article_voronoi_sample(
    config: ArticleVoronoiConfig | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> ArticleVoronoiSample:
    resolved_config = config or ArticleVoronoiConfig()
    validate_config(resolved_config)
    sample_rng = rng or np.random.default_rng(seed)

    d_um, h_um = sample_d_and_h(resolved_config, sample_rng)
    d_mm = um_to_mm(d_um)
    h_mm = um_to_mm(h_um)
    effective_shrink_mm = h_mm * resolved_config.h_shrink_factor
    target_particles = estimate_particle_count(resolved_config, d_mm)

    phys_width, phys_height = resolved_config.phys_size_mm
    domain = box(0.0, 0.0, phys_width, phys_height)
    seed_points = make_seed_points(
        config=resolved_config,
        target_particles=target_particles,
        margin_mm=max(effective_shrink_mm, 0.25 * d_mm),
        d_mm=d_mm,
        rng=sample_rng,
    )

    cells = voronoi_polygons(
        MultiPoint(seed_points),
        extend_to=domain,
        only_edges=False,
    )

    particles: list[Polygon] = []
    for cell in iter_polygons(cells):
        clipped_cell = cell.intersection(domain)
        for clipped_polygon in iter_polygons(clipped_cell):
            shrunken = clipped_polygon.buffer(-effective_shrink_mm, join_style="mitre")
            if shrunken.is_empty:
                continue
            for candidate in iter_polygons(shrunken):
                if candidate.area < resolved_config.min_particle_area_mm2:
                    continue
                particles.extend(
                    curve_particle_polygon(
                        candidate,
                        smooth_iterations=resolved_config.smooth_iterations,
                        min_particle_area_mm2=resolved_config.min_particle_area_mm2,
                    )
                )

    if not particles:
        raise RuntimeError("No valid particles were generated; try smaller h or larger d.")

    solid_geometry = unary_union(particles).intersection(domain).buffer(0.0)
    if solid_geometry.is_empty:
        raise RuntimeError("Generated solid geometry is empty.")

    fluid_geometry = domain.difference(solid_geometry).buffer(0.0)
    connects_left_right = geometry_connects_left_right(
        fluid_geometry,
        resolved_config.phys_size_mm,
    )
    matrix = rasterize_solid_geometry(
        image_size=resolved_config.image_size,
        phys_size_mm=resolved_config.phys_size_mm,
        solid_geometry=solid_geometry,
    )

    return ArticleVoronoiSample(
        matrix=matrix,
        porosity=float(matrix.mean()),
        d_um=d_um,
        h_um=h_um,
        d_mm=d_mm,
        h_mm=h_mm,
        effective_shrink_mm=effective_shrink_mm,
        target_particles=target_particles,
        seed_points=seed_points,
        particles=particles,
        solid_geometry=solid_geometry,
        fluid_geometry=fluid_geometry,
        connects_left_right=connects_left_right,
    )


def build_porosity_bins(config: ArticleVoronoiConfig) -> list[tuple[float, float]]:
    bins: list[tuple[float, float]] = []
    current = config.porosity_min
    while current < config.porosity_max - 1e-12:
        upper = min(config.porosity_max, current + config.porosity_bin_width)
        bins.append((current, upper))
        current = upper
    return bins


def choose_target_porosity(
    config: ArticleVoronoiConfig,
    sequence_offset: int,
    stratified: bool,
) -> tuple[float, float]:
    if not stratified:
        return config.porosity_min, config.porosity_max
    bins = build_porosity_bins(config)
    return bins[sequence_offset % len(bins)]


def save_matrix_npy(matrix: np.ndarray, path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix.astype(np.uint8))


def save_matrix_png(
    matrix: np.ndarray,
    path: Path,
    png_polarity: str = "solid-white",
    png_scale: int = 1,
    overwrite: bool = False,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if png_polarity == "solid-white":
        pixels = (1 - matrix) * 255
    elif png_polarity == "pore-white":
        pixels = matrix * 255
    else:
        raise ValueError("png_polarity must be 'solid-white' or 'pore-white'.")

    image = Image.fromarray(pixels.astype(np.uint8), mode="L")
    if png_scale != 1:
        image = image.resize(
            (image.width * png_scale, image.height * png_scale),
            Image.Resampling.NEAREST,
        )
    image.save(path)


def ensure_dxf_layer(doc: ezdxf.document.Drawing, name: str, color: int) -> None:
    if name not in doc.layers:
        doc.layers.add(name=name, color=color)


def save_solid_geometry_dxf(
    solid_geometry: BaseGeometry,
    phys_size_mm: tuple[float, float],
    path: Path,
    overwrite: bool = False,
    min_area_mm2: float = 1e-6,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)

    phys_width, phys_height = phys_size_mm
    doc = ezdxf.new("R2010")
    ensure_dxf_layer(doc, DXF_LAYER_DOMAIN_FRAME, color=7)
    ensure_dxf_layer(doc, DXF_LAYER_SOLID_FEATURES, color=1)
    modelspace = doc.modelspace()
    modelspace.add_lwpolyline(
        [(0.0, 0.0), (phys_width, 0.0), (phys_width, phys_height), (0.0, phys_height)],
        close=True,
        dxfattribs={"layer": DXF_LAYER_DOMAIN_FRAME},
    )

    for polygon in iter_polygons(solid_geometry):
        if polygon.area < min_area_mm2:
            continue
        exterior = [
            (float(x_coord), float(y_coord))
            for x_coord, y_coord in polygon.exterior.coords
        ]
        if len(exterior) >= 4:
            modelspace.add_lwpolyline(
                exterior,
                close=True,
                dxfattribs={"layer": DXF_LAYER_SOLID_FEATURES},
            )
        for interior in polygon.interiors:
            interior_points = [
                (float(x_coord), float(y_coord))
                for x_coord, y_coord in interior.coords
            ]
            if len(interior_points) >= 4:
                modelspace.add_lwpolyline(
                    interior_points,
                    close=True,
                    dxfattribs={"layer": DXF_LAYER_SOLID_FEATURES},
                )

    doc.saveas(path)


def metadata_header() -> list[str]:
    return [
        "sample_id",
        "porosity",
        "target_porosity_min",
        "target_porosity_max",
        "d_um",
        "h_um",
        "d_mm",
        "h_mm",
        "h_shrink_factor",
        "effective_shrink_um",
        "effective_shrink_mm",
        "target_particles",
        "actual_particles",
        "generation_seed",
        "attempt",
        "image_height",
        "image_width",
        "phys_width_mm",
        "phys_height_mm",
        "cell_area_factor",
        "seed_point_mode",
        "min_seed_spacing_factor",
        "point_jitter",
        "smooth_iterations",
        "left_right_connected",
        "matrix_convention",
        "png_polarity",
        "npy_path",
        "png_path",
        "dxf_path",
    ]


def write_metadata(path: Path, rows: list[dict[str, object]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata_header())
        writer.writeheader()
        writer.writerows(rows)


def generate_article_voronoi_dataset(
    output_dir: Path,
    num_samples: int,
    config: ArticleVoronoiConfig | None = None,
    *,
    start_index: int = 1,
    sample_prefix: str = "curved_voronoi",
    seed: int | None = None,
    stratified: bool = False,
    save_npy: bool = True,
    save_png: bool = True,
    save_dxf: bool = False,
    png_polarity: str = "solid-white",
    png_scale: int = 1,
    overwrite: bool = False,
    root_dir: Path | None = None,
) -> list[dict[str, object]]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if start_index <= 0:
        raise ValueError("start_index must be positive.")
    if png_scale <= 0:
        raise ValueError("png_scale must be positive.")

    resolved_config = config or ArticleVoronoiConfig()
    validate_config(resolved_config)
    rng = np.random.default_rng(seed)
    images_dir = output_dir / "images"
    png_dir = output_dir / "png"
    dxf_dir = output_dir / "geometry"
    base_root = root_dir.resolve() if root_dir is not None else None

    metadata_rows: list[dict[str, object]] = []
    for sequence_offset in range(num_samples):
        sample_number = start_index + sequence_offset
        sample_id = f"{sample_prefix}_{sample_number:04d}"
        target_porosity = choose_target_porosity(
            resolved_config,
            sequence_offset,
            stratified,
        )
        accepted: ArticleVoronoiSample | None = None
        accepted_attempt = 0
        accepted_seed = 0

        for attempt in range(1, resolved_config.max_attempts_per_sample + 1):
            generation_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            sample = generate_article_voronoi_sample(
                resolved_config,
                rng=np.random.default_rng(generation_seed),
            )
            porosity_ok = target_porosity[0] <= sample.porosity <= target_porosity[1]
            connected_ok = resolved_config.allow_disconnected or sample.connects_left_right
            if porosity_ok and connected_ok:
                accepted = sample
                accepted_attempt = attempt
                accepted_seed = generation_seed
                break

        if accepted is None:
            raise RuntimeError(
                f"Failed to generate {sample_id} in porosity range "
                f"{target_porosity[0]:.3f}-{target_porosity[1]:.3f} after "
                f"{resolved_config.max_attempts_per_sample} attempts."
            )

        npy_path = images_dir / f"{sample_id}.npy"
        png_path = png_dir / f"{sample_id}.png"
        dxf_path = dxf_dir / f"{sample_id}.dxf"

        if save_npy:
            save_matrix_npy(accepted.matrix, npy_path, overwrite)
        if save_png:
            save_matrix_png(
                accepted.matrix,
                png_path,
                png_polarity=png_polarity,
                png_scale=png_scale,
                overwrite=overwrite,
            )
        if save_dxf:
            save_solid_geometry_dxf(
                accepted.solid_geometry,
                resolved_config.phys_size_mm,
                dxf_path,
                overwrite=overwrite,
                min_area_mm2=resolved_config.min_particle_area_mm2,
            )

        row = build_metadata_row(
            sample_id=sample_id,
            sample=accepted,
            config=resolved_config,
            target_porosity=target_porosity,
            generation_seed=accepted_seed,
            attempt=accepted_attempt,
            npy_path=npy_path if save_npy else None,
            png_path=png_path if save_png else None,
            dxf_path=dxf_path if save_dxf else None,
            png_polarity=png_polarity if save_png else "",
            root_dir=base_root,
        )
        metadata_rows.append(row)
        print(
            f"{sample_id}: phi={accepted.porosity:.4f}, "
            f"d={accepted.d_um:.2f} um, h={accepted.h_um:.2f} um, "
            f"particles={len(accepted.particles)}, attempts={accepted_attempt}"
        )

    write_metadata(output_dir / "metadata.csv", metadata_rows, overwrite)
    return metadata_rows


def build_metadata_row(
    *,
    sample_id: str,
    sample: ArticleVoronoiSample,
    config: ArticleVoronoiConfig,
    target_porosity: tuple[float, float],
    generation_seed: int,
    attempt: int,
    npy_path: Path | None,
    png_path: Path | None,
    dxf_path: Path | None,
    png_polarity: str,
    root_dir: Path | None,
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "porosity": f"{sample.porosity:.8f}",
        "target_porosity_min": f"{target_porosity[0]:.8f}",
        "target_porosity_max": f"{target_porosity[1]:.8f}",
        "d_um": f"{sample.d_um:.6f}",
        "h_um": f"{sample.h_um:.6f}",
        "d_mm": f"{sample.d_mm:.8f}",
        "h_mm": f"{sample.h_mm:.8f}",
        "h_shrink_factor": f"{config.h_shrink_factor:.6f}",
        "effective_shrink_um": f"{sample.effective_shrink_um:.6f}",
        "effective_shrink_mm": f"{sample.effective_shrink_mm:.8f}",
        "target_particles": sample.target_particles,
        "actual_particles": len(sample.particles),
        "generation_seed": generation_seed,
        "attempt": attempt,
        "image_height": config.image_size[0],
        "image_width": config.image_size[1],
        "phys_width_mm": f"{config.phys_size_mm[0]:.6f}",
        "phys_height_mm": f"{config.phys_size_mm[1]:.6f}",
        "cell_area_factor": f"{config.cell_area_factor:.6f}",
        "seed_point_mode": config.seed_point_mode,
        "min_seed_spacing_factor": f"{config.min_seed_spacing_factor:.6f}",
        "point_jitter": f"{config.point_jitter:.6f}",
        "smooth_iterations": config.smooth_iterations,
        "left_right_connected": sample.connects_left_right,
        "matrix_convention": "1=pore,0=solid",
        "png_polarity": png_polarity,
        "npy_path": path_for_metadata(npy_path, root_dir),
        "png_path": path_for_metadata(png_path, root_dir),
        "dxf_path": path_for_metadata(dxf_path, root_dir),
    }


def path_for_metadata(path: Path | None, root_dir: Path | None) -> str:
    if path is None:
        return ""
    resolved = path.resolve()
    if root_dir is None:
        return str(resolved)
    try:
        return str(resolved.relative_to(root_dir))
    except ValueError:
        return str(resolved)

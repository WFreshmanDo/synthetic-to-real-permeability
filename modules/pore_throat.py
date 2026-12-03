"""Measure pore and throat objects on calibrated raster geometry.

Distances are measured to pore-solid interfaces. Four-neighbour regions
define pore membership. The global clearance field defines pore and throat
sizes.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

FOUR = ndi.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class ExtractionConfig:
    sigma_um: float = 2.0
    peak_radius_um: float = 10.0


def lattice_interior(mask: np.ndarray) -> np.ndarray:
    """Half-pixel lattice sites strictly inside the union of pore squares.

Corner-only contacts have no interior site, so they never create a connection.
"""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    inside = np.zeros((2 * h + 1, 2 * w + 1), dtype=bool)
    inside[1::2, 1::2] = mask
    inside[2:-1:2, 1::2] = mask[:-1] & mask[1:]
    inside[1::2, 2:-1:2] = mask[:, :-1] & mask[:, 1:]
    inside[2:-1:2, 2:-1:2] = (
        mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    )
    return inside


def interface_distance(
    mask: np.ndarray, dx: float, dy: float, *, close_outer: bool = False
) -> np.ndarray:
    """Distance at half-pixel lattice sites to the raster interface.

Boundary edges are seeded at their ends and midpoints. For a lattice query,
its nearest projection onto an axis-aligned pixel edge is one of these sites.
This gives the interface distance on the query lattice.
Open image cuts are ignored unless close_outer=True (isolated pore regions).
"""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or dx <= 0 or dy <= 0:
        raise ValueError("Expected a 2D mask and positive pixel sizes.")
    h, w = mask.shape
    boundary = np.zeros((2 * h + 1, 2 * w + 1), dtype=bool)
    r, c = np.nonzero(mask[:, :-1] != mask[:, 1:])
    for offset in (0, 1, 2):
        boundary[2 * r + offset, 2 * c + 2] = True
    r, c = np.nonzero(mask[:-1] != mask[1:])
    for offset in (0, 1, 2):
        boundary[2 * r + 2, 2 * c + offset] = True
    if close_outer:
        for c in np.flatnonzero(mask[0]):
            boundary[0, 2 * c:2 * c + 3] = True
        for c in np.flatnonzero(mask[-1]):
            boundary[-1, 2 * c:2 * c + 3] = True
        for r in np.flatnonzero(mask[:, 0]):
            boundary[2 * r:2 * r + 3, 0] = True
        for r in np.flatnonzero(mask[:, -1]):
            boundary[2 * r:2 * r + 3, -1] = True
    if not boundary.any():
        raise ValueError("The open-cut mask has no internal solid interface.")
    return ndi.distance_transform_edt(~boundary, sampling=(dy / 2, dx / 2))


def spanning_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    components, count = ndi.label(mask, structure=FOUR)
    left = np.unique(components[:, 0])
    right = np.unique(components[:, -1])
    ids = np.intersect1d(left[left > 0], right[right > 0])
    return np.isin(components, ids), components, int(count)


def snow_regions(mask: np.ndarray, distance_um: np.ndarray, dx: float,
                 config: ExtractionConfig) -> tuple[np.ndarray, int]:
    """Build four-connected pore regions from pruned markers.

Every disconnected pore component gets a marker. A markerless component gets
one explicitly recorded maximum-distance marker; no pore pixels are discarded.
"""
    import porespy as ps
    ps.settings.tqdm = {"disable": True}
    logging.getLogger("porespy").setLevel(logging.ERROR)
    dt_px = np.where(mask, distance_um / dx, 0.0)
    if config.sigma_um < 0 or config.peak_radius_um <= 0:
        raise ValueError("Invalid physical peak-detection parameters.")
    result = ps.filters.snow_partitioning(
        mask, dt=dt_px, sigma=config.sigma_um / dx,
        r_max=max(1, int(round(config.peak_radius_um / dx))),
    )
    # Marker regions can touch diagonally. Re-label using four neighbours.
    markers, marker_count = ndi.label(np.asarray(result.peaks) > 0, structure=FOUR)
    components, _ = ndi.label(mask, structure=FOUR)
    covered = np.unique(components[markers > 0])
    missing = np.setdiff1d(np.unique(components[mask]), covered)
    component_boxes = ndi.find_objects(components)
    for comp in missing:
        box = component_boxes[int(comp) - 1]
        local = components[box] == comp
        scores = np.where(local, distance_um[box], -np.inf)
        r, c = np.unravel_index(np.argmax(scores), scores.shape)
        marker_count += 1
        markers[box[0].start + r, box[1].start + c] = marker_count
    regions = watershed(-dt_px, markers=markers, mask=mask, connectivity=FOUR)
    # Split any same-labelled disconnected basins without dropping pixels.
    repaired = np.zeros_like(regions, dtype=np.int32)
    next_id = 0
    for label, box in enumerate(ndi.find_objects(regions), 1):
        if box is None:
            continue
        local, n = ndi.label(regions[box] == label, structure=FOUR)
        view = repaired[box]
        valid = local > 0
        view[valid] = local[valid] + next_id
        next_id += n
    if not np.array_equal(repaired > 0, mask):
        raise AssertionError("Region partition did not assign every pore pixel.")
    return repaired, int(len(missing))


def describe(values: np.ndarray, prefix: str) -> dict:
    values = np.asarray(values, dtype=float)
    if values.size and (not np.isfinite(values).all() or np.any(values <= 0)):
        raise AssertionError(f"Invalid object measurements: {prefix}")
    stats = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}
    out = {f"{prefix}_{name}_um": float(fn(values)) if values.size else np.nan
           for name, fn in stats.items()}
    out.update({f"{prefix}_p{q}_um": float(np.percentile(values, q)) if values.size else np.nan
                for q in (10, 50, 90)})
    return out


def measure_pores(regions: np.ndarray, lattice: np.ndarray, dx: float, dy: float,
                   lr_mask: np.ndarray) -> list[dict]:
    """Measure one pore-body candidate per region.

    The primary diameter is twice the maximum *global* pore-solid clearance at
    centres assigned to the region.  Artificial region interfaces constrain
    which centres belong to the pore, but are never treated as solid walls.  A
    region-boundary inscribed diameter is retained only as a diagnostic of the
    artificial-boundary truncation that affected the earlier definition.
    """
    objects = []
    h, w = regions.shape
    for label, box in enumerate(ndi.find_objects(regions), 1):
        if box is None:
            continue
        local = regions[box] == label
        rows, cols = np.nonzero(local)
        inner = lattice_interior(local)
        isolated_distance = interface_distance(local, dx, dy, close_outer=True)
        segmented_inscribed = float(2 * isolated_distance[inner].max())
        ir, ic = np.unravel_index(np.argmax(np.where(inner, isolated_distance, -np.inf)), inner.shape)
        lattice_box = (slice(2 * box[0].start, 2 * box[0].stop + 1),
                       slice(2 * box[1].start, 2 * box[1].stop + 1))
        global_distance = lattice[lattice_box]
        scored = np.where(inner, global_distance, -np.inf)
        pr, pc = np.unravel_index(np.argmax(scored), scored.shape)
        global_inscribed = float(2 * scored[pr, pc])
        touches = (box[0].start == 0 or box[1].start == 0 or
                   box[0].stop == h or box[1].stop == w)
        area = int(local.sum()) * dx * dy
        objects.append({
            "pore_id": label, "area_um2": area, "pixel_count": int(local.sum()),
            # Primary physical-scale candidate: global raster pore-solid boundary only.
            "inscribed_diameter_um": global_inscribed,
            "global_clearance_diameter_um": global_inscribed,
            # Includes region boundaries for this diagnostic.
            "segmented_region_inscribed_diameter_um": segmented_inscribed,
            "extended_diameter_um": global_inscribed,
            "equivalent_diameter_um": float(2 * np.sqrt(area / np.pi)),
            "inscribed_peak_x_um": float((pc / 2 + box[1].start) * dx),
            "inscribed_peak_y_um": float((pr / 2 + box[0].start) * dy),
            "segmented_inscribed_peak_x_um": float((ic / 2 + box[1].start) * dx),
            "segmented_inscribed_peak_y_um": float((ir / 2 + box[0].start) * dy),
            "centroid_x_um": float((cols.mean() + box[1].start + .5) * dx),
            "centroid_y_um": float((rows.mean() + box[0].start + .5) * dy),
            "peak_x_um": float((pc / 2 + box[1].start) * dx),
            "peak_y_um": float((pr / 2 + box[0].start) * dy),
            "boundary_truncated": bool(touches),
            "connected_lr": bool(lr_mask[box][local].all()),
        })
    return objects


def measure_throats(regions: np.ndarray, lattice: np.ndarray, dx: float, dy: float,
                    lr_mask: np.ndarray) -> list[dict]:
    """One aperture per connected shared interface, preserving parallel edges.

The aperture is twice the maximum pore-wall clearance along the shared
interface. Control cases and parameter sensitivity assess the influence of
region boundaries.
"""
    a, b = regions[:, :-1], regions[:, 1:]
    r1, c1 = np.nonzero((a > 0) & (b > 0) & (a != b))
    a, b = regions[:-1], regions[1:]
    r2, c2 = np.nonzero((a > 0) & (b > 0) & (a != b))
    if not len(r1) + len(r2):
        return []
    pair1 = np.sort(np.column_stack((regions[r1, c1], regions[r1, c1 + 1])), axis=1)
    pair2 = np.sort(np.column_stack((regions[r2, c2], regions[r2 + 1, c2])), axis=1)
    pairs = np.vstack((pair1, pair2))
    r = np.concatenate((2 * r1 + 1, 2 * r2 + 2))
    c = np.concatenate((2 * c1 + 2, 2 * c2 + 1))
    vertical = np.arange(len(r)) < len(r1)
    factor = int(regions.max()) + 1
    keys = pairs[:, 0].astype(np.int64) * factor + pairs[:, 1]
    order = np.argsort(keys, kind="stable")
    breaks = np.flatnonzero(np.diff(keys[order])) + 1
    objects = []
    for indices in np.split(order, breaks):
        r0, c0 = int(r[indices].min()) - 1, int(c[indices].min()) - 1
        rstop, cstop = int(r[indices].max()) + 2, int(c[indices].max()) + 2
        canvas = np.zeros((rstop-r0, cstop-c0), dtype=bool)
        rr, cc, vv = r[indices] - r0, c[indices] - c0, vertical[indices]
        canvas[rr, cc] = True
        canvas[rr[vv]-1, cc[vv]] = True
        canvas[rr[vv]+1, cc[vv]] = True
        canvas[rr[~vv], cc[~vv]-1] = True
        canvas[rr[~vv], cc[~vv]+1] = True
        canvas &= lattice[r0:rstop, c0:cstop] > 0
        parts, n = ndi.label(canvas, structure=FOUR)
        for part in range(1, n + 1):
            selected = parts[rr, cc] == part
            sites = parts == part
            subdistance = lattice[r0:rstop, c0:cstop]
            scores = np.where(sites, subdistance, -np.inf)
            pr, pc = np.unravel_index(np.argmax(scores), scores.shape)
            aperture = float(2 * scores[pr, pc])
            if aperture <= 0:
                raise AssertionError("Adjacent pore regions have a zero-width aperture.")
            pick = indices[np.flatnonzero(selected)[0]]
            source_r = int(r[pick] // 2)
            source_c = int(c[pick] // 2)
            objects.append({
                "throat_id": len(objects) + 1,
                "pore_a": int(pairs[pick, 0]), "pore_b": int(pairs[pick, 1]),
                "width_inscribed_um": aperture,
                "interface_length_um": float(np.sum(np.where(vv[selected], dy, dx))),
                "peak_x_um": float((pc + c0) * dx / 2),
                "peak_y_um": float((pr + r0) * dy / 2),
                "connected_lr": bool(lr_mask[source_r, source_c]),
            })
    return objects


def extract(mask: np.ndarray, dx_um: float, dy_um: float,
            config: ExtractionConfig = ExtractionConfig(),
            *, supplied_regions: np.ndarray | None = None) -> dict:
    if not np.isclose(dx_um, dy_um):
        raise ValueError("Marker selection requires square pixels.")
    mask = np.asarray(mask, dtype=bool)
    lr, components, count = spanning_mask(mask)
    lattice = interface_distance(mask, dx_um, dy_um)
    center_distance = lattice[1::2, 1::2]
    if supplied_regions is None:
        regions, restored = snow_regions(mask, center_distance, dx_um, config)
    else:
        regions, restored = np.asarray(supplied_regions, dtype=np.int32), 0
        if not np.array_equal(regions > 0, mask):
            raise ValueError("Supplied regions must cover exactly the pore mask.")
    pores = measure_pores(regions, lattice, dx_um, dy_um, lr)
    throats = measure_throats(regions, lattice, dx_um, dy_um, lr)
    summary = {
        "pore_count": len(pores), "throat_count": len(throats),
        "pore_component_count_4": count,
        "pore_pixel_count": int(mask.sum()), "assigned_pore_pixel_count": int((regions > 0).sum()),
        "markerless_components_restored": restored,
        "connected_porosity_lr": float(lr.mean()),
        "connected_pore_fraction_lr": float(lr.sum() / mask.sum()) if mask.any() else 0.,
        "boundary_pore_count": sum(p["boundary_truncated"] for p in pores),
        **asdict(config),
    }
    for suffix, predicate in (("", lambda p: True),
                              ("_lr", lambda p: p["connected_lr"]),
                              ("_interior", lambda p: not p["boundary_truncated"])):
        selected = [p for p in pores if predicate(p)]
        summary[f"pore_count{suffix}"] = len(selected)
        for key, prefix in (("inscribed_diameter_um", "pore_inscribed"),
                            ("global_clearance_diameter_um", "pore_global_clearance"),
                            ("segmented_region_inscribed_diameter_um", "pore_segmented_inscribed"),
                            ("extended_diameter_um", "pore_extended"),
                            ("equivalent_diameter_um", "pore_equivalent")):
            summary.update(describe(np.array([p[key] for p in selected]), prefix + suffix))
    for suffix in ("", "_lr"):
        selected = [t for t in throats if not suffix or t["connected_lr"]]
        summary[f"throat_count{suffix}"] = len(selected)
        summary.update(describe(np.array([t["width_inscribed_um"] for t in selected]),
                                "throat_width" + suffix))
    summary.update(describe(2 * center_distance[mask], "pixel_clearance_interface"))
    if sum(p["pixel_count"] for p in pores) != mask.sum():
        raise AssertionError("Pore objects do not conserve pore area.")
    return {"summary": summary, "pores": pores, "throats": throats,
            "regions": regions, "distance_um": center_distance}

"""COMSOL geometry binding and reference-field export conversion.

Model-node helpers accept a loaded MPh model. COMSOL is required to
run a solve or export. Conversion of existing text exports uses NumPy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


COMSOL_GEOMETRY_LENGTH_UNIT = "mm"
FIELD_EXPRESSIONS = ["u", "v", "p", "d(p,x)", "d(p,y)"]
K_EXPRESSION = "spf.out1.volumeFlowRate / L * mu * L / (p_in - p_out)"


def find_import_node(model):
    """Find the DXF import node in the COMSOL geometry."""
    geom_root = model / "geometries"
    geom_node = geom_root.children()[0]

    print(f"Searching import node under [{geom_node.name()}]...")
    for node in geom_node.children():
        node_name = node.name()
        print(f"  - found child node: {node_name}")
        if (
            "import" in node_name.lower()
            or "\u5bfc\u5165" in node_name
            or "imp" in node_name.lower()
        ):
            print(f"Locked import node: [{node_name}]")
            return node

    raise ValueError(
        f"No DXF import node found under {geom_node.name()}. "
        "Please check the selected COMSOL template."
    )


def enforce_geometry_length_unit(model, length_unit: str = COMSOL_GEOMETRY_LENGTH_UNIT) -> None:
    """Keep every COMSOL template on the same physical DXF length unit."""
    geom_root = model / "geometries"
    geom_node = geom_root.children()[0]
    try:
        geom_node.java.scaleUnitValue(False)
        geom_node.java.lengthUnit(length_unit)
    except Exception as exc:
        raise RuntimeError(
            f"Could not reinterpret COMSOL geometry length unit as {length_unit!r} "
            f"for {geom_node.name()}."
        ) from exc
    print(f"COMSOL geometry length unit set to {length_unit}: [{geom_node.name()}]")


def find_difference_node(model):
    """Find the Difference node used by the solid-particle template."""
    geom_root = model / "geometries"
    geom_node = geom_root.children()[0]

    for node in geom_node.children():
        node_tag = node.tag()
        node_name = node.name()
        if node_tag.lower().startswith("dif") or "\u5dee\u96c6" in node_name:
            return node

    raise ValueError(
        f"No Difference node found under {geom_node.name()}. "
        "Please check the solid-particle COMSOL template."
    )


def configure_solid_particle_difference(model, import_node) -> None:
    """Bind imported solid particles to the Difference node in COMSOL."""
    geom_root = model / "geometries"
    geom_node = geom_root.children()[0]
    diff_node = find_difference_node(model)
    import_tag = import_node.tag()

    import_node.property("grouping", "layer")
    geom_node.java.run(import_tag)
    diff_node.java.selection("input").set([f"{import_tag}(1)"])
    diff_node.java.selection("input2").set([f"{import_tag}(2)"])


def find_data_export_node(model):
    """Find the Data node under Results > Export."""
    export_root = model / "exports"
    for node in export_root.children():
        node_type = ""
        try:
            node_type = node.type().lower()
        except Exception:
            pass

        tag = node.tag().lower()
        name = node.name().lower()
        if node_type == "data" or tag.startswith("data") or "data" in name:
            return node

    raise ValueError(
        "No Data export node found. Use a *_field_base.mph template or add "
        "a Results > Export > Data node to the selected COMSOL model."
    )


def set_export_property(export_node, key: str, value: Any, essential: bool) -> None:
    try:
        export_node.property(key, value)
    except Exception as exc:
        if essential:
            raise
        print(f"  > [warn] Could not set export property {key!r}: {exc}")


def configure_field_export(export_node, output_path: Path, grid_size: int) -> None:
    """Configure the regular-grid COMSOL text export for the flow CNN."""
    properties = [
        ("data", "dset1", True),
        ("location", "regulargrid", True),
        ("regulargridlevel", "surface", True),
        ("regulargridx2", grid_size, True),
        ("regulargridy2", grid_size, True),
        ("expr", FIELD_EXPRESSIONS, True),
        ("filename", str(output_path), True),
        ("ifexists", "overwrite", False),
        ("header", True, False),
        ("fullprec", True, False),
        ("includecoords", True, False),
        ("includenan", True, False),
    ]
    for key, value, essential in properties:
        set_export_property(export_node, key, value, essential)


IMAGE_ROW_ORDER_CHOICES = ("as-exported", "y-descending")


def load_export_table(path: Path) -> np.ndarray:
    table = np.genfromtxt(path, comments="%", dtype=np.float64)
    if table.ndim == 1:
        table = table.reshape(1, -1)
    if table.shape[1] != 7:
        raise ValueError(
            f"{path} must contain 7 columns, got shape {table.shape}."
        )
    return table


def reshape_column(values: np.ndarray, grid_size: int, path: Path) -> np.ndarray:
    expected = grid_size * grid_size
    if values.size != expected:
        raise ValueError(
            f"{path} expected {expected} rows for a {grid_size}x{grid_size} grid, "
            f"got {values.size} rows."
        )
    return values.reshape(grid_size, grid_size)


def order_table_as_image_grid(table: np.ndarray, grid_size: int, path: Path) -> np.ndarray:
    expected = grid_size * grid_size
    if table.shape[0] != expected:
        raise ValueError(
            f"{path} expected {expected} rows for a {grid_size}x{grid_size} grid; "
            f"got {table.shape[0]} rows."
        )
    coordinates = table[:, :2]
    if not np.all(np.isfinite(coordinates)):
        raise ValueError(f"{path} coordinate columns contain NaN or Inf values.")

    # NumPy image rows run top-to-bottom, while COMSOL exports may be ordered
    # bottom-to-top. Canonicalize to image coordinates before reshaping.
    order = np.lexsort((table[:, 0], -table[:, 1]))
    return table[order]


def convert_file(
    input_path: Path,
    output_path: Path,
    grid_size: int,
    image_row_order: str = "as-exported",
) -> None:
    table = load_export_table(input_path)
    if image_row_order == "y-descending":
        table = order_table_as_image_grid(table, grid_size, input_path)
    elif image_row_order != "as-exported":
        raise ValueError(
            f"image_row_order must be one of {IMAGE_ROW_ORDER_CHOICES}; "
            f"got {image_row_order!r}."
        )
    arrays = {
        "x": reshape_column(table[:, 0], grid_size, input_path),
        "y": reshape_column(table[:, 1], grid_size, input_path),
        "velocity_x": reshape_column(table[:, 2], grid_size, input_path),
        "velocity_y": reshape_column(table[:, 3], grid_size, input_path),
        "pressure": reshape_column(table[:, 4], grid_size, input_path),
        "pressure_grad_x": reshape_column(table[:, 5], grid_size, input_path),
        "pressure_grad_y": reshape_column(table[:, 6], grid_size, input_path),
    }
    valid_mask = np.isfinite(arrays["velocity_x"])
    valid_mask &= np.isfinite(arrays["velocity_y"])
    valid_mask &= np.isfinite(arrays["pressure"])
    valid_mask &= np.isfinite(arrays["pressure_grad_x"])
    valid_mask &= np.isfinite(arrays["pressure_grad_y"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **arrays,
        valid_mask=valid_mask.astype(np.float32),
    )

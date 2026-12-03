"""Guarded geometric tortuosity on a binary pore mask."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra


FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def four_connected_spanning_labels(
    mask: np.ndarray, direction: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return four-connected labels and IDs touching both directional planes."""
    labels, _ = ndimage.label(mask, structure=FOUR_CONNECTED)
    if direction == "left_right":
        start, target = labels[:, 0], labels[:, -1]
    elif direction == "top_bottom":
        start, target = labels[0, :], labels[-1, :]
    else:
        raise ValueError(f"Unsupported direction: {direction}")
    start_ids = np.unique(start[start > 0])
    target_ids = np.unique(target[target > 0])
    return labels, np.intersect1d(start_ids, target_ids, assume_unique=True)


def guarded_pore_graph(
    mask: np.ndarray, pixel_size_x: float, pixel_size_y: float
) -> tuple[csr_matrix, np.ndarray, int]:
    """Build an undirected pore graph whose diagonal edges cannot cut corners."""
    mask = np.asarray(mask, dtype=bool)
    node_ids = np.full(mask.shape, -1, dtype=np.int32)
    node_ids[mask] = np.arange(np.count_nonzero(mask), dtype=np.int32)
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    weights: list[np.ndarray] = []

    def add_edges(a: np.ndarray, b: np.ndarray, valid: np.ndarray, weight: float) -> None:
        u = a[valid]
        v = b[valid]
        starts.extend((u, v))
        ends.extend((v, u))
        edge_weight = np.full(u.size, weight, dtype=float)
        weights.extend((edge_weight, edge_weight))

    horizontal = mask[:, :-1] & mask[:, 1:]
    add_edges(node_ids[:, :-1], node_ids[:, 1:], horizontal, pixel_size_x)

    vertical = mask[:-1, :] & mask[1:, :]
    add_edges(node_ids[:-1, :], node_ids[1:, :], vertical, pixel_size_y)

    # A diagonal is forbidden when both orthogonal intermediate cells are
    # solid.  Requiring at least one orthogonal pore cell guarantees that the
    # diagonal endpoints already belong to the same four-connected component;
    # the diagonal therefore improves the Euclidean metric without creating a
    # zero-width point-contact connection.  Requiring both intermediates to be
    # pore would unnecessarily turn every one-pixel-wide right-angle bend into
    # two Manhattan steps.
    diagonal_down_right = (
        mask[:-1, :-1]
        & mask[1:, 1:]
        & (mask[:-1, 1:] | mask[1:, :-1])
    )
    diagonal_down_left = (
        mask[:-1, 1:]
        & mask[1:, :-1]
        & (mask[:-1, :-1] | mask[1:, 1:])
    )
    diagonal_weight = float(np.hypot(pixel_size_x, pixel_size_y))
    add_edges(
        node_ids[:-1, :-1],
        node_ids[1:, 1:],
        diagonal_down_right,
        diagonal_weight,
    )
    add_edges(
        node_ids[:-1, 1:],
        node_ids[1:, :-1],
        diagonal_down_left,
        diagonal_weight,
    )

    n_nodes = int(np.count_nonzero(mask))
    if n_nodes == 0:
        return csr_matrix((0, 0), dtype=float), node_ids, 0
    row = np.concatenate(starts) if starts else np.asarray([], dtype=np.int32)
    col = np.concatenate(ends) if ends else np.asarray([], dtype=np.int32)
    data = np.concatenate(weights) if weights else np.asarray([], dtype=float)
    graph = coo_matrix((data, (row, col)), shape=(n_nodes, n_nodes)).tocsr()
    graph.sum_duplicates()
    return graph, node_ids, int(
        np.count_nonzero(diagonal_down_right)
        + np.count_nonzero(diagonal_down_left)
    )


def guarded_shortest_path(
    graph: csr_matrix,
    node_ids: np.ndarray,
    labels: np.ndarray,
    spanning_ids: np.ndarray,
    direction: str,
) -> float | None:
    """Find the shortest path within four-connected spanning components."""
    if spanning_ids.size == 0:
        return None
    in_spanning = np.isin(labels, spanning_ids)
    if direction == "left_right":
        source_nodes = node_ids[:, 0][in_spanning[:, 0]]
        target_nodes = node_ids[:, -1][in_spanning[:, -1]]
    elif direction == "top_bottom":
        source_nodes = node_ids[0, :][in_spanning[0, :]]
        target_nodes = node_ids[-1, :][in_spanning[-1, :]]
    else:
        raise ValueError(f"Unsupported direction: {direction}")
    distances = dijkstra(
        graph,
        directed=True,
        indices=source_nodes.astype(np.int32, copy=False),
        min_only=True,
    )
    value = float(np.min(distances[target_nodes]))
    if not np.isfinite(value):
        raise AssertionError("Four-connected spanning component has no guarded path")
    return value


def compute_guarded_tortuosity(
    mask: np.ndarray,
    *,
    phys_width: float,
    phys_height: float,
) -> dict[str, float | int | None]:
    """Compute directional fixed-grid shortest-path geometric tortuosity."""
    mask = np.asarray(mask) > 0.5
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {mask.shape}")
    height, width = mask.shape
    dx = float(phys_width) / width
    dy = float(phys_height) / height
    labels_lr, lr_ids = four_connected_spanning_labels(mask, "left_right")
    labels_tb, tb_ids = four_connected_spanning_labels(mask, "top_bottom")
    if not np.array_equal(labels_lr, labels_tb):
        raise AssertionError("Connected-component labels changed between directions")
    graph, node_ids, diagonal_edge_count = guarded_pore_graph(mask, dx, dy)
    lr_path = guarded_shortest_path(
        graph, node_ids, labels_lr, lr_ids, "left_right"
    )
    tb_path = guarded_shortest_path(
        graph, node_ids, labels_tb, tb_ids, "top_bottom"
    )
    lr_straight = max((width - 1) * dx, dx)
    tb_straight = max((height - 1) * dy, dy)
    return {
        "four_connected_lr": int(lr_ids.size > 0),
        "four_connected_tb": int(tb_ids.size > 0),
        "lr_spanning_component_count": int(lr_ids.size),
        "tb_spanning_component_count": int(tb_ids.size),
        "graph_node_count": int(graph.shape[0]),
        "guarded_diagonal_edge_count": diagonal_edge_count,
        "left_right_shortest_path_length_guarded": lr_path,
        "left_right_tortuosity_guarded": (
            None if lr_path is None else float(lr_path / lr_straight)
        ),
        "top_bottom_shortest_path_length_guarded": tb_path,
        "top_bottom_tortuosity_guarded": (
            None if tb_path is None else float(tb_path / tb_straight)
        ),
    }

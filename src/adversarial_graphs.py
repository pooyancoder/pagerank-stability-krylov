"""Synthetic adversarial graph generators for PageRank stress testing."""

from __future__ import annotations

import numpy as np


def generate_dangling_heavy_graph(
    num_nodes: int,
    dangling_fraction: float = 0.35,
    avg_out_degree: int = 4,
    seed: int = 42,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Generate a directed graph with a controlled fraction of dangling nodes.

    Returns (edges, expected_dangling_indices).
    """
    if num_nodes <= 1:
        raise ValueError("num_nodes must be > 1.")
    if not (0.0 <= dangling_fraction < 1.0):
        raise ValueError("dangling_fraction must be in [0.0, 1.0).")

    rng = np.random.default_rng(seed)
    num_dangling = int(round(num_nodes * dangling_fraction))
    perm = rng.permutation(num_nodes)
    dangling_nodes = np.sort(perm[:num_dangling])
    active_nodes = perm[num_dangling:]

    edges: list[tuple[int, int]] = []
    for u in active_nodes:
        deg = max(1, int(rng.poisson(avg_out_degree)))
        deg = min(deg, num_nodes - 1)
        targets = rng.choice(num_nodes, size=deg, replace=False)
        for v in targets:
            if v != u:
                edges.append((int(u), int(v)))

    return edges, dangling_nodes


def generate_spider_trap_graph(
    num_nodes: int,
    trap_size: int = 50,
    trap_count: int = 2,
    avg_out_degree: int = 4,
    seed: int = 42,
) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Generate a directed graph containing strongly connected spider traps.

    The main web links into the traps, while each trap is strongly connected
    internally with zero outgoing edges to the rest of the graph.
    """
    total_trap_nodes = trap_size * trap_count
    if trap_size < 2 or trap_count < 1 or total_trap_nodes >= num_nodes:
        raise ValueError("Invalid trap_size / trap_count for given num_nodes.")

    rng = np.random.default_rng(seed)
    main_count = num_nodes - total_trap_nodes
    edges: list[tuple[int, int]] = []

    # Main web component: random edges across all nodes (including into traps)
    for u in range(main_count):
        deg = max(1, int(rng.poisson(avg_out_degree)))
        deg = min(deg, num_nodes - 1)
        targets = rng.choice(num_nodes, size=deg, replace=False)
        for v in targets:
            if v != u:
                edges.append((int(u), int(v)))

    # Ensure at least a few explicit bridges from main web into each trap
    trap_groups: list[list[int]] = []
    for t_idx in range(trap_count):
        start = main_count + t_idx * trap_size
        group = list(range(start, start + trap_size))
        trap_groups.append(group)

        # Bridge edges from main web into trap
        bridges = rng.choice(main_count, size=min(5, main_count), replace=False)
        for u in bridges:
            v = int(rng.choice(group))
            edges.append((int(u), v))

        # Strongly connected backbone cycle inside the trap + internal chords
        for i in range(trap_size):
            u = group[i]
            v_next = group[(i + 1) % trap_size]
            edges.append((u, v_next))
            extra = int(rng.integers(1, min(3, trap_size)))
            for _ in range(extra):
                v = int(rng.choice(group))
                if v != u:
                    edges.append((u, v))

    return edges, trap_groups


def generate_disconnected_components_graph(
    component_sizes: list[int],
    avg_out_degree: int = 4,
    seed: int = 42,
) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Generate a graph of isolated strongly connected components."""
    if not component_sizes or any(s < 2 for s in component_sizes):
        raise ValueError("Each component must have size >= 2.")

    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    components: list[list[int]] = []

    offset = 0
    for size in component_sizes:
        nodes = list(range(offset, offset + size))
        components.append(nodes)
        for i in range(size):
            u = nodes[i]
            edges.append((u, nodes[(i + 1) % size]))
            deg = max(1, int(rng.poisson(max(1, avg_out_degree - 1))))
            targets = rng.choice(nodes, size=min(deg, size - 1), replace=False)
            for v in targets:
                if v != u:
                    edges.append((u, int(v)))
        offset += size

    return edges, components

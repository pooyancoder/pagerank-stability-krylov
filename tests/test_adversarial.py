"""Phase 2 tests for adversarial graph topologies and baseline failure modes."""

from __future__ import annotations

import numpy as np
import pytest

from src.adversarial_graphs import (
    generate_dangling_heavy_graph,
    generate_disconnected_components_graph,
    generate_spider_trap_graph,
)
from src.baseline_solver import build_transition_matrix, power_iteration_pagerank


def test_dangling_heavy_graph_structure_and_leakage():
    """Verify exact dangling fraction and probability mass leakage in naive mode."""
    n = 300
    edges, expected_dangling = generate_dangling_heavy_graph(n, dangling_fraction=0.40, seed=7)
    p_csr, d_mask = build_transition_matrix(edges, n)

    assert len(expected_dangling) == 120
    assert np.array_equal(np.where(d_mask)[0], expected_dangling)

    res_naive = power_iteration_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-8, handle_dangling=False)
    # 40% dangling nodes causes substantial mass loss without lumping
    assert res_naive.mass_history[-1] < 0.75


def test_spider_trap_absorbs_mass_at_high_alpha():
    """Verify spider traps have zero outgoing edges and absorb more mass as alpha grows."""
    n = 300
    edges, trap_groups = generate_spider_trap_graph(n, trap_size=20, trap_count=2, seed=11)
    trap_set = {u for grp in trap_groups for u in grp}

    # No edge may leave a trap back to the main component
    for u, v in edges:
        if u in trap_set:
            assert v in trap_set

    p_csr, d_mask = build_transition_matrix(edges, n)
    res_low = power_iteration_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-10)
    res_high = power_iteration_pagerank(p_csr, d_mask, alpha=0.99, tol=1e-10, max_iter=5000)

    trap_idx = np.array(sorted(trap_set), dtype=np.int64)
    mass_low = float(res_low.ranks[trap_idx].sum())
    mass_high = float(res_high.ranks[trap_idx].sum())
    assert mass_high > mass_low > (len(trap_idx) / n)


def test_disconnected_components_have_no_cross_edges():
    """Verify isolated components have zero cross-component edges."""
    edges, comps = generate_disconnected_components_graph([40, 60, 50], seed=5)
    comp_map = {}
    for cid, nodes in enumerate(comps):
        for u in nodes:
            comp_map[u] = cid

    for u, v in edges:
        assert comp_map[u] == comp_map[v]


def test_high_alpha_slowdown():
    """Verify alpha=0.99 requires dramatically more iterations than alpha=0.85 on a spider-trap graph."""
    edges, _ = generate_spider_trap_graph(400, trap_size=20, trap_count=1, seed=3)
    p_csr, d_mask = build_transition_matrix(edges, 400)

    res_85 = power_iteration_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-10, max_iter=5000)
    res_99 = power_iteration_pagerank(p_csr, d_mask, alpha=0.99, tol=1e-10, max_iter=5000)

    assert res_85.converged and res_99.converged
    assert res_99.iterations > 3 * res_85.iterations


def test_invalid_generator_params():
    """Invalid generator parameters raise ValueError."""
    with pytest.raises(ValueError):
        generate_dangling_heavy_graph(100, dangling_fraction=1.0)
    with pytest.raises(ValueError):
        generate_spider_trap_graph(50, trap_size=30, trap_count=2)
    with pytest.raises(ValueError):
        generate_disconnected_components_graph([1, 10])

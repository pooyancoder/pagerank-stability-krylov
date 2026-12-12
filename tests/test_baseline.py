"""Phase 1 validation tests for baseline CSR Power Iteration PageRank solver."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.baseline_solver import build_transition_matrix, power_iteration_pagerank


def _exact_google_eigenvector(p_dense: np.ndarray, dangling_mask: np.ndarray, alpha: float) -> np.ndarray:
    """Compute exact stationary eigenvector of the dense Google matrix A."""
    n = p_dense.shape[0]
    p_bar = p_dense.copy()
    if np.any(dangling_mask):
        p_bar[:, dangling_mask] = 1.0 / n
    google = alpha * p_bar + ((1.0 - alpha) / n) * np.ones((n, n), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eig(google)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    vec = np.real(eigvecs[:, idx])
    vec = vec / np.sum(vec)
    return vec


def test_strongly_connected_graph_matches_exact_and_networkx():
    """Validate CSR Power Iteration against exact dense eigensolver and NetworkX."""
    edges = [
        (0, 1), (0, 2),
        (1, 2),
        (2, 0), (2, 3),
        (3, 0), (3, 1),
    ]
    n = 4
    alpha = 0.85

    p_csr, dangling_mask = build_transition_matrix(edges, n)
    assert not np.any(dangling_mask)

    res = power_iteration_pagerank(p_csr, dangling_mask, alpha=alpha, tol=1e-12)
    assert res.converged
    assert np.isclose(np.sum(res.ranks), 1.0, atol=1e-12)

    exact = _exact_google_eigenvector(p_csr.toarray(), dangling_mask, alpha)
    assert np.allclose(res.ranks, exact, atol=1e-10)

    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    nx_pr = nx.pagerank(g, alpha=alpha, tol=1e-12)
    nx_vec = np.array([nx_pr[i] for i in range(n)], dtype=np.float64)
    assert np.allclose(res.ranks, nx_vec, atol=1e-10)


def test_dangling_node_handling_vs_naive_leakage():
    """Verify dangling-node fix matches NetworkX while naive iteration leaks probability mass."""
    # Node 3 has no outgoing edges (dangling node)
    edges = [
        (0, 1), (0, 2),
        (1, 2), (1, 3),
        (2, 0),
    ]
    n = 4
    alpha = 0.85

    p_csr, dangling_mask = build_transition_matrix(edges, n)
    assert np.array_equal(dangling_mask, np.array([False, False, False, True]))

    # Standard dangling-aware baseline
    res_fixed = power_iteration_pagerank(p_csr, dangling_mask, alpha=alpha, tol=1e-12, handle_dangling=True)
    assert res_fixed.converged
    assert np.isclose(res_fixed.mass_history[-1], 1.0, atol=1e-12)

    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    nx_pr = nx.pagerank(g, alpha=alpha, tol=1e-12)
    nx_vec = np.array([nx_pr[i] for i in range(n)], dtype=np.float64)
    assert np.allclose(res_fixed.ranks, nx_vec, atol=1e-10)

    # Naive iteration without dangling redistribution leaks mass (< 1.0)
    res_naive = power_iteration_pagerank(p_csr, dangling_mask, alpha=alpha, tol=1e-12, handle_dangling=False)
    assert res_naive.mass_history[-1] < 0.95


def test_directed_cycle_uniform_stationary():
    """A pure directed cycle graph must converge to a uniform stationary distribution."""
    n = 10
    edges = [(i, (i + 1) % n) for i in range(n)]
    p_csr, dangling_mask = build_transition_matrix(edges, n)

    res = power_iteration_pagerank(p_csr, dangling_mask, alpha=0.85, tol=1e-12)
    assert res.converged
    assert np.allclose(res.ranks, np.full(n, 1.0 / n), atol=1e-10)


def test_parallel_edges_and_empty_graph():
    """Duplicate edges are deduplicated and empty graph yields uniform distribution."""
    # Parallel edges (0, 1) should count once
    p_csr, dangling_mask = build_transition_matrix([(0, 1), (0, 1), (1, 0)], num_nodes=2)
    assert np.allclose(p_csr.toarray(), np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert not np.any(dangling_mask)

    # Empty graph: all nodes dangling -> uniform 1/n
    p_empty, d_empty = build_transition_matrix([], num_nodes=5)
    assert np.all(d_empty)
    res_empty = power_iteration_pagerank(p_empty, d_empty, alpha=0.85, tol=1e-12)
    assert res_empty.converged
    assert np.allclose(res_empty.ranks, np.full(5, 0.2), atol=1e-12)


def test_invalid_inputs():
    """Invalid alpha or out-of-range node indices raise ValueError."""
    with pytest.raises(ValueError):
        build_transition_matrix([(0, 5)], num_nodes=4)

    p_csr, d_mask = build_transition_matrix([(0, 1)], num_nodes=2)
    with pytest.raises(ValueError):
        power_iteration_pagerank(p_csr, d_mask, alpha=1.0)

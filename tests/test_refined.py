"""Phase 3 tests for Quadratic Extrapolation and IRAM PageRank solvers."""

from __future__ import annotations

import numpy as np
import pytest

from src.adversarial_graphs import generate_dangling_heavy_graph, generate_spider_trap_graph
from src.baseline_solver import build_transition_matrix, power_iteration_pagerank
from src.refined_solvers import iram_pagerank, quadratic_extrapolation_pagerank


def test_refined_solvers_match_baseline_on_dangling_graph():
    """Both QE and IRAM must match dangling-aware baseline on a dangling-heavy graph."""
    n = 300
    edges, _ = generate_dangling_heavy_graph(n, dangling_fraction=0.35, seed=12)
    p_csr, d_mask = build_transition_matrix(edges, n)

    base = power_iteration_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-11, handle_dangling=True)
    qe = quadratic_extrapolation_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-11)
    iram = iram_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-11)

    assert base.converged and qe.converged and iram.converged
    assert np.allclose(qe.ranks, base.ranks, atol=1e-9)
    assert np.allclose(iram.ranks, base.ranks, atol=1e-9)


def test_krylov_iram_and_qe_accelerate_high_alpha_spider_trap():
    """Verify QE and IRAM require far fewer matvecs than baseline at alpha=0.995."""
    n = 600
    edges, _ = generate_spider_trap_graph(n, trap_size=30, trap_count=2, seed=42)
    p_csr, d_mask = build_transition_matrix(edges, n)

    alpha = 0.995
    tol = 1e-10
    base = power_iteration_pagerank(p_csr, d_mask, alpha=alpha, tol=tol, max_iter=5000)
    qe = quadratic_extrapolation_pagerank(p_csr, d_mask, alpha=alpha, tol=tol, max_iter=5000)
    iram = iram_pagerank(p_csr, d_mask, alpha=alpha, tol=tol, max_iter=5000)

    assert base.converged and qe.converged and iram.converged
    assert np.allclose(qe.ranks, base.ranks, atol=1e-7)
    assert np.allclose(iram.ranks, base.ranks, atol=1e-7)
    assert qe.matvecs < base.iterations
    assert iram.matvecs < base.iterations


def test_iram_small_graph_fallback():
    """IRAM handles tiny graphs (n <= 4) cleanly without ARPACK dimension errors."""
    edges = [(0, 1), (1, 2), (2, 0), (2, 3)]
    p_csr, d_mask = build_transition_matrix(edges, 4)

    base = power_iteration_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-12)
    iram = iram_pagerank(p_csr, d_mask, alpha=0.85, tol=1e-12)

    assert iram.converged
    assert np.allclose(iram.ranks, base.ranks, atol=1e-10)


def test_invalid_refined_inputs():
    """Invalid alpha or extrap_period raises ValueError."""
    p_csr, d_mask = build_transition_matrix([(0, 1), (1, 0)], 2)
    with pytest.raises(ValueError):
        quadratic_extrapolation_pagerank(p_csr, d_mask, alpha=1.2)
    with pytest.raises(ValueError):
        quadratic_extrapolation_pagerank(p_csr, d_mask, extrap_period=2)
    with pytest.raises(ValueError):
        iram_pagerank(p_csr, d_mask, alpha=0.0)

"""Baseline PageRank solvers using scipy.sparse CSR representations."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import scipy.sparse as sp


@dataclass
class PageRankResult:
    """Container for PageRank solver outputs and convergence diagnostics."""

    ranks: np.ndarray
    iterations: int
    converged: bool
    residual_l1: float
    residual_history: list[float]
    mass_history: list[float]
    runtime_sec: float


def build_transition_matrix(
    edges: np.ndarray | list[tuple[int, int]],
    num_nodes: int,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Build column-stochastic transition matrix P (in CSR format) and dangling mask.

    Convention: edge (u, v) means a directed link from u -> v, so P[v, u] = 1 / outdegree(u).
    """
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive.")

    if len(edges) == 0:
        p_csr = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float64)
        dangling_mask = np.ones(num_nodes, dtype=bool)
        return p_csr, dangling_mask

    edge_arr = np.asarray(edges, dtype=np.int64)
    if edge_arr.ndim != 2 or edge_arr.shape[1] != 2:
        raise ValueError("edges must have shape (m, 2) with (src, dst) pairs.")

    src = edge_arr[:, 0]
    dst = edge_arr[:, 1]
    if np.any(src < 0) or np.any(src >= num_nodes) or np.any(dst < 0) or np.any(dst >= num_nodes):
        raise ValueError("Edge indices must be in [0, num_nodes - 1].")

    # Deduplicate parallel edges by constructing a binary adjacency matrix first
    adj = sp.csr_matrix(
        (np.ones(len(src), dtype=np.float64), (dst, src)),
        shape=(num_nodes, num_nodes),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0

    out_degree = np.asarray(adj.sum(axis=0)).ravel()
    dangling_mask = out_degree == 0.0

    inv_deg = np.zeros(num_nodes, dtype=np.float64)
    nonzero = ~dangling_mask
    inv_deg[nonzero] = 1.0 / out_degree[nonzero]

    # Column-scale adj: P = adj @ diag(inv_deg)
    p_csr = (adj @ sp.diags(inv_deg, format="csr")).tocsr()
    return p_csr, dangling_mask


def power_iteration_pagerank(
    p_csr: sp.csr_matrix,
    dangling_mask: np.ndarray,
    alpha: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 10000,
    handle_dangling: bool = True,
    renormalize_naive: bool = False,
) -> PageRankResult:
    """Compute PageRank via standard Power Iteration on CSR matrix P.

    Parameters
    ----------
    p_csr:
        Column-stochastic transition matrix P in CSR format (zero columns for dangling nodes).
    dangling_mask:
        Boolean array where True indicates a dangling node (out-degree 0).
    alpha:
        Damping factor in (0, 1).
    tol:
        L1 convergence tolerance on ||x^{(k+1)} - x^{(k)}||_1.
    max_iter:
        Maximum number of iterations.
    handle_dangling:
        If True, redistributes dangling node mass uniformly (standard Google matrix).
        If False, applies naive x = alpha * P @ x + (1 - alpha) / n without dangling fix,
        exposing probability mass leakage.
    renormalize_naive:
        If True (and handle_dangling=False), renormalizes x to sum to 1 after each step.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    n = p_csr.shape[0]
    x = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - alpha) / n

    residual_history: list[float] = []
    mass_history: list[float] = []
    converged = False
    residual = float("inf")

    t_start = time.perf_counter()
    iters = 0

    for iters in range(1, max_iter + 1):
        dangling_mass = float(x[dangling_mask].sum()) if (handle_dangling and np.any(dangling_mask)) else 0.0
        x_next = alpha * (p_csr @ x) + (alpha * dangling_mass / n) + teleport

        raw_mass = float(x_next.sum())
        mass_history.append(raw_mass)

        if not handle_dangling and renormalize_naive and raw_mass > 0.0:
            x_next = x_next / raw_mass

        residual = float(np.linalg.norm(x_next - x, ord=1))
        residual_history.append(residual)
        x = x_next

        if residual < tol:
            converged = True
            break

    runtime_sec = time.perf_counter() - t_start
    return PageRankResult(
        ranks=x,
        iterations=iters,
        converged=converged,
        residual_l1=residual,
        residual_history=residual_history,
        mass_history=mass_history,
        runtime_sec=runtime_sec,
    )

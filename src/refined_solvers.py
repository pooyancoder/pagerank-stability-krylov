"""Refined PageRank solvers using Dangling Node Lumping and Krylov acceleration."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class RefinedPageRankResult:
    """Container for refined PageRank solver outputs and diagnostics."""

    method: str
    ranks: np.ndarray
    iterations: int
    matvecs: int
    converged: bool
    residual_l1: float
    residual_history: list[float]
    runtime_sec: float


def google_matvec(
    p_csr: sp.csr_matrix,
    dangling_mask: np.ndarray,
    x: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute exact Google matrix-vector product A @ x without dense instantiation.

    Uses rank-one dangling-node lumping:
        A x = alpha * P x + (alpha * (d^T x) / n + (1 - alpha) * (e^T x) / n) * e
    Valid for any vector x in R^n (including Krylov basis vectors where e^T x != 1).
    """
    n = p_csr.shape[0]
    dangling_sum = float(x[dangling_mask].sum()) if np.any(dangling_mask) else 0.0
    total_sum = float(x.sum())
    shift = (alpha * dangling_sum + (1.0 - alpha) * total_sum) / n
    return alpha * (p_csr @ x) + shift


def quadratic_extrapolation_pagerank(
    p_csr: sp.csr_matrix,
    dangling_mask: np.ndarray,
    alpha: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    extrap_period: int = 20,
) -> RefinedPageRankResult:
    """Compute PageRank using Power Iteration accelerated by Quadratic Extrapolation.

    Periodically projects out the two largest subdominant eigenvector components
    (Kamvar et al., 2003) while preserving exact dangling-node lumping.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")
    if extrap_period < 4:
        raise ValueError("extrap_period must be at least 4.")

    n = p_csr.shape[0]
    x = np.full(n, 1.0 / n, dtype=np.float64)
    history_window: list[np.ndarray] = [x.copy()]
    residual_history: list[float] = []

    converged = False
    residual = float("inf")
    matvecs = 0
    iters = 0

    t_start = time.perf_counter()

    for iters in range(1, max_iter + 1):
        x_next = google_matvec(p_csr, dangling_mask, x, alpha)
        matvecs += 1

        residual = float(np.linalg.norm(x_next - x, ord=1))
        residual_history.append(residual)
        x = x_next

        if residual < tol:
            converged = True
            break

        history_window.append(x.copy())
        if len(history_window) > 4:
            history_window.pop(0)

        if iters % extrap_period == 0 and len(history_window) == 4:
            x0, x1, x2, x3 = history_window
            y1 = x1 - x0
            y2 = x2 - x1
            y3 = x3 - x2

            # Solve [y1, y2] @ [gamma0, gamma1]^T = -y3 via least squares
            mat_y = np.column_stack((y1, y2))
            try:
                gamma, _, rank, _ = np.linalg.lstsq(mat_y, -y3, rcond=None)
                if rank == 2 and np.all(np.isfinite(gamma)):
                    gamma0, gamma1 = float(gamma[0]), float(gamma[1])
                    # Since gamma0*y1 + gamma1*y2 + y3 = 0, gamma0*x1 + gamma1*x2 + x3
                    # eliminates the two dominant subdominant eigenmodes.
                    x_ext = gamma0 * x1 + gamma1 * x2 + x3
                    denom = gamma0 + gamma1 + 1.0
                    if abs(denom) > 1e-12:
                        x_ext = x_ext / denom
                        if np.all(np.isfinite(x_ext)) and np.min(x_ext) >= -1e-2:
                            x_ext = np.maximum(x_ext, 0.0)
                            s = float(x_ext.sum())
                            if s > 0.0:
                                x = x_ext / s
                                history_window = [x.copy()]
            except np.linalg.LinAlgError:
                pass

    runtime_sec = time.perf_counter() - t_start
    return RefinedPageRankResult(
        method="quadratic_extrapolation",
        ranks=x,
        iterations=iters,
        matvecs=matvecs,
        converged=converged,
        residual_l1=residual,
        residual_history=residual_history,
        runtime_sec=runtime_sec,
    )


def iram_pagerank(
    p_csr: sp.csr_matrix,
    dangling_mask: np.ndarray,
    alpha: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    ncv: int | None = None,
) -> RefinedPageRankResult:
    """Compute PageRank via Implicitly Restarted Arnoldi Method (IRAM / ARPACK).

    Operates purely through matrix-free sparse LinearOperator calls using
    exact rank-one dangling-node lumping.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    n = p_csr.shape[0]
    t_start = time.perf_counter()

    # ARPACK requires k < n - 1; for tiny graphs (n <= 4), compute exact dense eigenvector
    if n <= 4:
        basis = np.eye(n, dtype=np.float64)
        dense_a = np.column_stack([google_matvec(p_csr, dangling_mask, basis[:, j], alpha) for j in range(n)])
        eigvals, eigvecs = np.linalg.eig(dense_a)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        x = np.real(eigvecs[:, idx])
        if x.sum() < 0:
            x = -x
        x = np.maximum(x, 0.0)
        x /= x.sum()
        res = float(np.linalg.norm(google_matvec(p_csr, dangling_mask, x, alpha) - x, ord=1))
        return RefinedPageRankResult(
            method="iram",
            ranks=x,
            iterations=1,
            matvecs=n + 1,
            converged=res < tol,
            residual_l1=res,
            residual_history=[res],
            runtime_sec=time.perf_counter() - t_start,
        )

    matvec_counter = 0

    def _matvec(v: np.ndarray) -> np.ndarray:
        nonlocal matvec_counter
        matvec_counter += 1
        return google_matvec(p_csr, dangling_mask, v, alpha)

    a_op = spla.LinearOperator((n, n), matvec=_matvec, dtype=np.float64)
    v0 = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    arnoldi_ncv = min(n, ncv if ncv is not None else max(20, min(n, 30)))

    converged = True
    try:
        _, eigvecs = spla.eigs(
            a_op,
            k=1,
            which="LM",
            v0=v0,
            ncv=arnoldi_ncv,
            maxiter=max_iter,
            tol=tol / n,
        )
        x = np.real(eigvecs[:, 0])
        if x.sum() < 0:
            x = -x
        x = np.maximum(x, 0.0)
        s = float(x.sum())
        if s <= 0.0:
            raise spla.ArpackNoConvergence("Degenerate eigenvector.", np.array([]), np.array([]))
        x = x / s
    except spla.ArpackNoConvergence as exc:
        converged = False
        if exc.eigenvectors is not None and exc.eigenvectors.size >= n:
            x = np.real(exc.eigenvectors[:, 0])
            if x.sum() < 0:
                x = -x
            x = np.maximum(x, 0.0)
            x = x / float(x.sum())
        else:
            x = np.full(n, 1.0 / n, dtype=np.float64)

    residual = float(np.linalg.norm(google_matvec(p_csr, dangling_mask, x, alpha) - x, ord=1))
    matvec_counter += 1
    if residual >= tol:
        converged = False

    runtime_sec = time.perf_counter() - t_start
    return RefinedPageRankResult(
        method="iram",
        ranks=x,
        iterations=matvec_counter,
        matvecs=matvec_counter,
        converged=converged,
        residual_l1=residual,
        residual_history=[residual],
        runtime_sec=runtime_sec,
    )

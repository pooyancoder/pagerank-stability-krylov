"""Phase 4: Quantitative benchmarking of Baseline, Quadratic Extrapolation, and IRAM solvers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tracemalloc
from typing import Callable
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from src.adversarial_graphs import generate_dangling_heavy_graph, generate_spider_trap_graph
from src.baseline_solver import build_transition_matrix, power_iteration_pagerank
from src.refined_solvers import (
    google_matvec,
    iram_pagerank,
    quadratic_extrapolation_pagerank,
)


def _measure_solver(
    name: str,
    fn: Callable[[], object],
    p_csr: sp.csr_matrix,
    d_mask: np.ndarray,
    alpha: float,
) -> dict:
    """Run a solver while measuring peak Python memory (MB) and exact ||Ax - x||_1 residual."""
    tracemalloc.start()
    res = fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ranks = res.ranks
    exact_res = float(np.linalg.norm(google_matvec(p_csr, d_mask, ranks, alpha) - ranks, ord=1))
    matvecs = getattr(res, "matvecs", res.iterations)

    return {
        "solver": name,
        "iterations": int(res.iterations),
        "matvecs": int(matvecs),
        "converged": bool(res.converged),
        "runtime_sec": float(res.runtime_sec),
        "peak_memory_mb": peak_bytes / (1024.0 * 1024.0),
        "residual_ax_x_l1": exact_res,
    }


def benchmark_graph(
    topology_name: str,
    p_csr: sp.csr_matrix,
    d_mask: np.ndarray,
    alphas: tuple[float, ...],
    tol: float = 1e-10,
    max_iter: int = 5000,
) -> list[dict]:
    """Benchmark all three solvers on a single graph across multiple damping factors."""
    n = p_csr.shape[0]
    rows: list[dict] = []

    for alpha in alphas:
        solvers = [
            (
                "Baseline (Power Iter)",
                lambda a=alpha: power_iteration_pagerank(
                    p_csr, d_mask, alpha=a, tol=tol, max_iter=max_iter, handle_dangling=True
                ),
            ),
            (
                "Quadratic Extrapolation",
                lambda a=alpha: quadratic_extrapolation_pagerank(
                    p_csr, d_mask, alpha=a, tol=tol, max_iter=max_iter
                ),
            ),
            (
                "IRAM (Krylov Arnoldi)",
                lambda a=alpha: iram_pagerank(
                    p_csr, d_mask, alpha=a, tol=tol, max_iter=max_iter
                ),
            ),
        ]

        for solver_name, fn in solvers:
            metrics = _measure_solver(solver_name, fn, p_csr, d_mask, alpha)
            rows.append({"topology": topology_name, "num_nodes": n, "alpha": alpha, **metrics})

    return rows


def save_benchmark_outputs(rows: list[dict], out_dir: Path) -> None:
    """Save JSON, CSV, and Markdown summary table."""
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    json_path = logs_dir / "phase4_benchmark.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    csv_path = logs_dir / "phase4_benchmark.csv"
    fieldnames = [
        "topology",
        "num_nodes",
        "alpha",
        "solver",
        "iterations",
        "matvecs",
        "converged",
        "runtime_sec",
        "peak_memory_mb",
        "residual_ax_x_l1",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| Topology | n | alpha | Solver | Matvecs | Runtime (s) | Peak Mem (MB) | ||Ax - x||_1 | Converged |",
        "|---|---:|---:|---|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['topology']} | {r['num_nodes']} | {r['alpha']} | {r['solver']} | "
            f"{r['matvecs']} | {r['runtime_sec']:.4f} | {r['peak_memory_mb']:.3f} | "
            f"{r['residual_ax_x_l1']:.2e} | {'Yes' if r['converged'] else 'No'} |"
        )
    md_path = logs_dir / "phase4_benchmark.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def save_benchmark_plots(rows: list[dict], fig_path: Path) -> None:
    """Plot matvec count and runtime comparisons on the spider-trap alpha sweep."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    spider_rows = [r for r in rows if r["topology"] == "spider_trap_5000"]

    solvers = ["Baseline (Power Iter)", "Quadratic Extrapolation", "IRAM (Krylov Arnoldi)"]
    colors = {"Baseline (Power Iter)": "#d9534f", "Quadratic Extrapolation": "#f0ad4e", "IRAM (Krylov Arnoldi)": "#2b7bba"}
    alphas = sorted({r["alpha"] for r in spider_rows})
    alpha_labels = [str(a) for a in alphas]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Matvecs vs alpha
    for s in solvers:
        vals = [next(r["matvecs"] for r in spider_rows if r["solver"] == s and r["alpha"] == a) for a in alphas]
        axes[0].plot(alpha_labels, vals, marker="o", linewidth=2, label=s, color=colors[s])
    axes[0].set_title("Matvec Count vs. Damping Factor (n=5000)")
    axes[0].set_xlabel("Damping Factor (alpha)")
    axes[0].set_ylabel("Matrix-Vector Products")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel 2: Runtime vs alpha
    for s in solvers:
        vals = [next(r["runtime_sec"] * 1000.0 for r in spider_rows if r["solver"] == s and r["alpha"] == a) for a in alphas]
        axes[1].plot(alpha_labels, vals, marker="s", linewidth=2, label=s, color=colors[s])
    axes[1].set_title("Wall-Clock Runtime (ms)")
    axes[1].set_xlabel("Damping Factor (alpha)")
    axes[1].set_ylabel("Runtime (ms)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Peak memory at alpha=0.999
    max_alpha = max(alphas)
    mem_vals = [next(r["peak_memory_mb"] for r in spider_rows if r["solver"] == s and r["alpha"] == max_alpha) for s in solvers]
    axes[2].bar(["Baseline", "Quad Extrap", "IRAM"], mem_vals, color=[colors[s] for s in solvers])
    axes[2].set_title(f"Peak Python Memory at alpha={max_alpha}")
    axes[2].set_ylabel("Peak Memory (MB)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run full Phase 4 benchmark suite."""
    all_rows: list[dict] = []

    # 1. Spider-trap graph (n=5000) across high-alpha regimes
    edges_st, _ = generate_spider_trap_graph(5000, trap_size=100, trap_count=2, seed=42)
    p_st, d_st = build_transition_matrix(edges_st, 5000)
    all_rows.extend(benchmark_graph("spider_trap_5000", p_st, d_st, alphas=(0.85, 0.95, 0.99, 0.995, 0.999)))

    # 2. Dangling-heavy graph (n=5000, 40% dangling)
    edges_dh, _ = generate_dangling_heavy_graph(5000, dangling_fraction=0.40, seed=42)
    p_dh, d_dh = build_transition_matrix(edges_dh, 5000)
    all_rows.extend(benchmark_graph("dangling_40pct_5000", p_dh, d_dh, alphas=(0.85, 0.95, 0.99)))

    out_dir = Path("results")
    save_benchmark_outputs(all_rows, out_dir)
    save_benchmark_plots(all_rows, out_dir / "figures" / "phase4_benchmark.png")

    print("Phase 4 Quantitative Benchmark Complete.")
    print("Saved outputs to results/logs/phase4_benchmark.{json,csv,md} and results/figures/phase4_benchmark.png\n")
    print((out_dir / "logs" / "phase4_benchmark.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

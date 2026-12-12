"""Phase 4 tests for quantitative benchmarking and output serialization."""

from __future__ import annotations

from pathlib import Path

from src.adversarial_graphs import generate_spider_trap_graph
from src.baseline_solver import build_transition_matrix
from src.benchmark import benchmark_graph, save_benchmark_outputs, save_benchmark_plots


def test_benchmark_graph_and_outputs(tmp_path: Path):
    """Verify benchmark_graph collects all 4 metrics and writes JSON/CSV/MD/PNG."""
    edges, _ = generate_spider_trap_graph(300, trap_size=15, trap_count=2, seed=1)
    p_csr, d_mask = build_transition_matrix(edges, 300)

    rows = benchmark_graph("spider_trap_5000", p_csr, d_mask, alphas=(0.85, 0.99), tol=1e-10)
    assert len(rows) == 6  # 2 alphas x 3 solvers
    for row in rows:
        assert row["converged"] is True
        assert row["residual_ax_x_l1"] < 1e-8
        assert row["peak_memory_mb"] > 0.0
        assert row["matvecs"] > 0

    save_benchmark_outputs(rows, tmp_path)
    assert (tmp_path / "logs" / "phase4_benchmark.json").exists()
    assert (tmp_path / "logs" / "phase4_benchmark.csv").exists()
    assert (tmp_path / "logs" / "phase4_benchmark.md").exists()

    fig_path = tmp_path / "figures" / "phase4_benchmark.png"
    save_benchmark_plots(rows, fig_path)
    assert fig_path.exists()

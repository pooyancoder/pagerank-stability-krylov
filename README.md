# Mitigating Numerical Instability and Convergence Failure in PageRank Web Graph Centrality

**Course:** Applied Linear Algebra (4051)  
**Track:** Track 1 – Simulation & Coding (Model Flaw Detection & Refinement)  
**Team Members:**
- **Amirali Fattahpasand** (Team Lead)
- **Pooyan Mohsenian Ahangar**
- **Ali Najjari**

## Overview

This repository provides a Python simulation and benchmarking framework to expose numerical instability and convergence failures in standard **Power Iteration** for PageRank on adversarial/real-world graph topologies, and evaluates refined solvers using **Dangling Node Lumping** and **Krylov Subspace Acceleration** (**Quadratic Extrapolation** and **Implicitly Restarted Arnoldi Method — IRAM**).

### Failure Modes Investigated
1. **Dangling Nodes:** Dead-end vertices with zero out-degree that destroy column-stochasticity and cause probability mass leakage.
2. **Spider Traps & Disconnected Components:** Strongly connected subgraphs without outgoing edges that trap probability mass.
3. **High-Damping-Factor Regimes ($\alpha \to 1$):** Narrowing of the spectral gap ($1 - \alpha$), causing slow geometric convergence, residual stagnation, and floating-point precision loss.

---

## Project Structure

```text
pagerank-stability-krylov/
├── src/                    # Core solvers, graph generators, and benchmarking modules
├── tests/                  # Unit and validation tests (pytest)
├── results/                # Benchmark logs and generated figures
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Setup & Installation

```powershell
# 1. Create and activate virtual environment (Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Project Phases

- **Phase 1 – Baseline Implementation:** Classic PageRank Power Iteration using `scipy.sparse` CSR matrices and validation against exact/reference stationary vectors on small benchmark graphs.
- **Phase 2 – Vulnerability & Flaw Detection:** Stress-testing on synthetic adversarial graphs ($>30\%$ dangling nodes, spider traps, $\alpha \in [0.85, 0.999]$) and logging $L_1$ residual stagnation and iteration blowup.
- **Phase 3 – Algorithmic Refinement:** Exact rank-one dangling-node lumping, Quadratic Extrapolation, and IRAM solvers.
- **Phase 4 – Quantitative Benchmarking:** Comparison of iteration count (to $\epsilon = 10^{-10}$), wall-clock runtime, peak memory usage, and final relative residual $\|Ax - x\|_1$.

---

## References

1. Langville, A. N., & Meyer, C. D. (2006). *Deeper Inside PageRank: An In-Depth Look at the Mathematics of Search Engine Ranking Algorithms*. SIAM Review, 46(2), 293–312.
2. Kamvar, S. D., Haveliwala, T. H., Manning, C. D., & Golub, G. H. (2003). *Extrapolation Methods for Accelerating PageRank Computations*. WWW '03, 261–270.
3. Golub, G. H., & Greif, C. (2006). *An Arnoldi-type method for computing PageRank*. Computational Statistics & Data Analysis, 51(5), 2995–3006.

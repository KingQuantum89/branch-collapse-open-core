"""
Branch-Collapse Open Core v1.0
Author: King Quantum, pseudonymous author

This file provides a clean, public, reproducible open-core implementation
of the base Branch-Collapse idea for dense QUBO optimization.

It intentionally does NOT include:
- the private RQCE-derived production solver
- late-stage engineering logic
- proprietary tuning layers
- controlled validation scripts
- hidden implementation details used in private licensing work

The goal of this file is to provide a simple, understandable reference
implementation of the base method described in the public validation paper.

Energy convention:
    spin vector s in {-1, +1}^n
    energy E(s) = s^T Q s
    lower energy is better
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


Array = np.ndarray


@dataclass
class SolverResult:
    energy: float
    state: Array
    elapsed_seconds: float


def random_spin(rng: np.random.Generator, n: int) -> Array:
    """Return a random spin vector in {-1, +1}^n."""
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=n)


def generate_dense_qubo(
    n: int,
    density: float,
    seed: int,
    weight_scale: float = 1.0,
) -> Array:
    """
    Generate a symmetric dense random QUBO/Ising-style matrix.

    Diagonal entries are sampled from N(0, weight_scale).
    Off-diagonal entries are included with probability density and sampled
    from N(0, weight_scale), then symmetrized.

    This is a simple benchmark generator for reproducible experiments.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be between 0.0 and 1.0")

    rng = np.random.default_rng(seed)
    q = np.zeros((n, n), dtype=np.float64)

    diag = rng.normal(loc=0.0, scale=weight_scale, size=n)
    np.fill_diagonal(q, diag)

    upper_mask = rng.random((n, n)) < density
    upper_mask = np.triu(upper_mask, k=1)

    upper_values = rng.normal(loc=0.0, scale=weight_scale, size=(n, n))
    upper = np.where(upper_mask, upper_values, 0.0)
    q += upper + upper.T

    return q


def spin_energy(q: Array, s: Array) -> float:
    """Compute E(s) = s^T Q s."""
    return float(s @ q @ s)


def delta_flip_energy(q: Array, s: Array, i: int) -> float:
    """
    Energy change from flipping spin i.

    For E(s) = s^T Q s with symmetric Q:
        delta = E(s with s_i flipped) - E(s)
              = -4 * s_i * (Q s)_i + 4 * Q_ii

    This formula handles nonzero diagonal entries.
    """
    qs_i = float(q[i, :] @ s)
    return float(-4.0 * s[i] * qs_i + 4.0 * q[i, i])


def greedy_descent(
    q: Array,
    initial_state: Array,
    max_sweeps: int = 1000,
    tolerance: float = 1e-12,
) -> SolverResult:
    """
    Best-improvement greedy local descent using single-spin flips.

    At each sweep, all single-spin flips are evaluated and the best improving
    flip is applied. The process stops when no improving flip exists.
    """
    start = time.perf_counter()

    s = initial_state.astype(np.int8, copy=True)
    energy = spin_energy(q, s)
    n = s.size

    for _ in range(max_sweeps):
        best_i = -1
        best_delta = 0.0

        for i in range(n):
            delta = delta_flip_energy(q, s, i)
            if delta < best_delta - tolerance:
                best_delta = delta
                best_i = i

        if best_i < 0:
            break

        s[best_i] *= -1
        energy += best_delta

    elapsed = time.perf_counter() - start
    return SolverResult(energy=float(energy), state=s, elapsed_seconds=elapsed)


def branch_collapse_search(
    q: Array,
    seed: int,
    pool_size: int = 96,
    children_per_parent: int = 8,
    branch_passes: int = 12,
    flips_per_child: int = 3,
    greedy_max_sweeps: int = 1000,
) -> SolverResult:
    """
    Base Branch-Collapse search.

    Procedure:
    1. Create a random pool of spin configurations.
    2. Apply greedy descent to each configuration.
    3. Repeatedly branch each parent into perturbed children.
    4. Greedily refine each child.
    5. Collapse the expanded population to the best pool_size states.
    6. Return the best state found.

    This is intentionally a simple open-core reference implementation.
    It is not the private RQCE-derived production solver.
    """
    start = time.perf_counter()

    rng = np.random.default_rng(seed)
    n = q.shape[0]

    pool: List[Tuple[float, Array]] = []

    for _ in range(pool_size):
        s0 = random_spin(rng, n)
        result = greedy_descent(q, s0, max_sweeps=greedy_max_sweeps)
        pool.append((result.energy, result.state))

    pool.sort(key=lambda item: item[0])
    pool = pool[:pool_size]

    for _ in range(branch_passes):
        expanded: List[Tuple[float, Array]] = list(pool)

        for _, parent_state in pool:
            for _child in range(children_per_parent):
                child = parent_state.copy()

                flip_count = min(flips_per_child, n)
                flip_indices = rng.choice(n, size=flip_count, replace=False)
                child[flip_indices] *= -1

                refined = greedy_descent(q, child, max_sweeps=greedy_max_sweeps)
                expanded.append((refined.energy, refined.state))

        expanded.sort(key=lambda item: item[0])
        pool = expanded[:pool_size]

    best_energy, best_state = pool[0]
    elapsed = time.perf_counter() - start
    return SolverResult(
        energy=float(best_energy),
        state=best_state.copy(),
        elapsed_seconds=elapsed,
    )


def greedy_baseline(q: Array, seed: int) -> SolverResult:
    """Single-start greedy baseline from a deterministic random initial state."""
    rng = np.random.default_rng(seed + 10_000)
    s0 = random_spin(rng, q.shape[0])
    return greedy_descent(q, s0)


def simulated_annealing_baseline(
    q: Array,
    seed: int,
    steps: int = 20_000,
    temp_start: float = 2.0,
    temp_end: float = 0.01,
) -> SolverResult:
    """
    Simple simulated annealing baseline.

    This is included as a lightweight comparator for the open-core release.
    It is not intended to be a heavily optimized annealing implementation.
    """
    start = time.perf_counter()

    rng = np.random.default_rng(seed + 20_000)
    n = q.shape[0]
    s = random_spin(rng, n)

    energy = spin_energy(q, s)
    best_energy = energy
    best_state = s.copy()

    for step in range(steps):
        frac = step / max(1, steps - 1)
        temp = temp_start * ((temp_end / temp_start) ** frac)

        i = int(rng.integers(0, n))
        delta = delta_flip_energy(q, s, i)

        if delta < 0.0 or rng.random() < np.exp(-delta / max(temp, 1e-12)):
            s[i] *= -1
            energy += delta

            if energy < best_energy:
                best_energy = energy
                best_state = s.copy()

    elapsed = time.perf_counter() - start
    return SolverResult(
        energy=float(best_energy),
        state=best_state,
        elapsed_seconds=elapsed,
    )


def compare_energies(a: float, b: float, tolerance: float = 1e-9) -> str:
    """Return WIN/TIE/LOSS for solver energy a versus baseline energy b."""
    if a < b - tolerance:
        return "WIN"
    if a > b + tolerance:
        return "LOSS"
    return "TIE"


def run_benchmark(
    sizes: Iterable[int],
    seeds: Iterable[int],
    density: float,
    pool_size: int,
    children_per_parent: int,
    branch_passes: int,
    flips_per_child: int,
    include_sa: bool,
) -> None:
    """Run a small reproducible benchmark and print results."""
    summary: Dict[str, int] = {"WIN": 0, "LOSS": 0, "TIE": 0}

    for n in sizes:
        for seed in seeds:
            q = generate_dense_qubo(n=n, density=density, seed=seed)

            solver = branch_collapse_search(
                q=q,
                seed=seed,
                pool_size=pool_size,
                children_per_parent=children_per_parent,
                branch_passes=branch_passes,
                flips_per_child=flips_per_child,
            )

            greedy = greedy_baseline(q, seed=seed)
            result = compare_energies(solver.energy, greedy.energy)
            summary[result] += 1

            print(
                f"[n={n} seed={seed}] "
                f"greedy={greedy.energy:.6f} "
                f"branch_collapse={solver.energy:.6f} "
                f"-> {result} "
                f"(solver_time={solver.elapsed_seconds:.3f}s)"
            )

            if include_sa:
                sa = simulated_annealing_baseline(q, seed=seed)
                sa_result = compare_energies(solver.energy, sa.energy)
                print(
                    f"    vs_sa={sa.energy:.6f} "
                    f"branch_collapse={solver.energy:.6f} "
                    f"-> {sa_result} "
                    f"(sa_time={sa.elapsed_seconds:.3f}s)"
                )

    print()
    print("SUMMARY vs greedy")
    print(f"wins={summary['WIN']} losses={summary['LOSS']} ties={summary['TIE']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Branch-Collapse Open Core v1.0 for dense QUBO optimization"
    )

    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[50, 60, 70],
        help="Problem sizes to test",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1000,
        help="First benchmark seed",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=20,
        help="Number of benchmark seeds",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.40,
        help="QUBO off-diagonal density",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=96,
        help="Branch-Collapse pool size",
    )
    parser.add_argument(
        "--children-per-parent",
        type=int,
        default=8,
        help="Number of children generated per parent",
    )
    parser.add_argument(
        "--branch-passes",
        type=int,
        default=12,
        help="Number of branch/collapse passes",
    )
    parser.add_argument(
        "--flips-per-child",
        type=int,
        default=3,
        help="Number of random spin flips per child before refinement",
    )
    parser.add_argument(
        "--include-sa",
        action="store_true",
        help="Also compare against a simple simulated annealing baseline",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = range(args.seed_start, args.seed_start + args.seed_count)

    run_benchmark(
        sizes=args.sizes,
        seeds=seeds,
        density=args.density,
        pool_size=args.pool_size,
        children_per_parent=args.children_per_parent,
        branch_passes=args.branch_passes,
        flips_per_child=args.flips_per_child,
        include_sa=args.include_sa,
    )


if __name__ == "__main__":
    main()
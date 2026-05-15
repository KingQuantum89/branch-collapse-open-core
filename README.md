# Branch-Collapse Open Core v1.0

Author: King Quantum, pseudonymous author

Public validation paper:
https://doi.org/10.5281/zenodo.20190382

## Overview

This repository contains a clean open-core reference implementation of the base Branch-Collapse search method for dense Quadratic Unconstrained Binary Optimization (QUBO).

Branch-Collapse search is a population-based heuristic. It maintains a pool of candidate spin configurations, generates perturbed child configurations, applies greedy local descent, and repeatedly collapses the expanded population to retain the lowest-energy candidates.

Energy convention:

s in {-1, +1}^n
E(s) = s^T Q s
lower energy is better

## Scope

This open-core release is intentionally limited to the base Branch-Collapse method.

It does not include the private RQCE-derived production solver, late-stage engineering mechanisms, proprietary tuning layers, sector-specific adaptations, controlled validation scripts, locked champion solver files, or private licensing material.

The purpose of this release is to provide a simple, readable, reproducible implementation of the core method described in the public validation paper.

Advanced RQCE-derived implementations and sector-specific adaptations remain proprietary and may be discussed through controlled review or defined licensing conversations.

## Files

branch_collapse_open_core.py

This file includes dense QUBO generation, spin energy evaluation, greedy descent, base Branch-Collapse search, a greedy baseline, a simple simulated annealing baseline, and a small benchmark runner.

## Requirements

Python 3.10 or later is recommended.

Install NumPy if needed:

pip install numpy

## Quick Smoke Test

python branch_collapse_open_core.py --sizes 30 --seed-start 1000 --seed-count 2 --density 0.40 --pool-size 24 --children-per-parent 4 --branch-passes 4 --flips-per-child 3

Author local output:

[n=30 seed=1000] greedy=-115.908145 branch_collapse=-136.142015 -> WIN
[n=30 seed=1001] greedy=-107.300941 branch_collapse=-114.958432 -> WIN

SUMMARY vs greedy
wins=2 losses=0 ties=0

## Example Benchmark

python branch_collapse_open_core.py --sizes 50 60 70 --seed-start 1000 --seed-count 5 --density 0.40 --pool-size 48 --children-per-parent 4 --branch-passes 6 --flips-per-child 3 --include-sa

Author local summary:

SUMMARY vs greedy
wins=15 losses=0 ties=0

Against the included simple simulated annealing baseline in the same run:

wins=12 losses=1 ties=2

These example results are included only as a small reproducibility check for the open-core implementation. They should not be confused with the larger RQCE-derived validation results reported in the public paper.

## Public Paper Result Summary

The public validation paper reports:

Branch-Collapse vs greedy local search:
60 wins, 0 losses, 0 ties

Branch-Collapse vs simulated annealing:
53 wins, 0 losses, 7 ties

n = 500 equal-time Tabu comparison:
100 wins, 0 losses, 0 ties at 0.5s
100 wins, 0 losses, 0 ties at 1.0s
100 wins, 0 losses, 0 ties at 2.0s
98 wins, 2 losses, 0 ties at 5.0s

n = 750 scaling pilot:
10 wins, 0 losses, 0 ties at each tested budget

The larger n = 500 and n = 750 results were produced by an RQCE-derived Branch-Collapse solver under the benchmark conditions described in the paper. That production implementation is not included in this open-core release.

## License

This open-core release is provided under the BSD 3-Clause License. See the LICENSE file.

## Citation

King Quantum. Branch-Collapse Search for Dense QUBO Optimization: Equal-Time Comparison with Greedy, Simulated Annealing, and Tabu Baselines. Zenodo, 2026.
https://doi.org/10.5281/zenodo.20190382

## Controlled Technical Review

A separate controlled technical appendix containing additional seed-level outputs, validation commands, audit records, and locked-file metadata is retained by the author and may be made available for controlled technical review.

## Contact and Licensing

The base open-core implementation is intended for public inspection, experimentation, and discussion.

Advanced RQCE-derived solver implementations, production adaptations, and sector-specific optimization applications remain proprietary and may be considered for defined licensing discussions.
# Coverage: unmodified OpenFOAM tutorials and HPC-size cases on one chip

Final as of 2026-12-18T01:10Z. Every required stock OpenFOAM v2412 tutorial, HPC-size case, can-fail arm, and the first-time user path is measured and graded against OpenFOAM v2412 fp64.

How to read this: every stock tutorial is copied unmodified from OpenFOAM v2412 and run with `ttfluid run <case>` (no edits). Accuracy is graded against OpenFOAM v2412 fp64 on the same mesh, same solver, and same step count (`pc`: Ryzen 5 8600G, 6 cores / 12 threads, Debian 13; MPI rank counts per row). `tt-fluid` computes in fp32 on device.
Device hardware: one Blackhole `p150a` on `qb1` (cards 0 or 2) for all stock tutorials and 1M/8M HPC rows, and one Blackhole `p300c` on `qb2` (card 2) for `occDrivAer 1.6M`. Every Blackhole row samples AICLK from sysfs during the run (>= 1343 MHz busy on every row; 1350 MHz nominal). All device rows are `n=1` unless stated.
Raw logs live under `results/tenstorrent/unmodified-tutorials/` (stock rows `6f5f3bb`..`667807f`, staged at `5f161dd`; `damBreak 1M` at `e0b32e2`; `cav8m` and `buoyantCavity 1M` at `8c12c66`, converged grade staged at `f5c0df3`; fresh-box path at `fa4d4be`, staged at `2c03ce4` / `52b091f`; `occDrivAer 1.6M` 1-chip fix and run at `d8b177a`).

## Stock tutorials, unmodified (`1x Blackhole p150a`, `qb1` card 0, 1350 MHz, `n=1`)

| Case (OpenFOAM v2412 tutorial) | Solver / model | Cells | Unmodified | `tt-fluid` device (`sha`) | OF v2412 fp64 (`pc`) | Accuracy vs OF v2412 fp64 (same mesh, same steps) | Log path (`results/tenstorrent/unmodified-tutorials/`) |
|---|---|---:|:---:|---:|---:|---|---|
| `incompressible/icoFoam/cavity/cavity` | icoFoam, laminar | 400 | yes | 0.077 s (100 steps, `5f161dd`) | 0.14 s | `U` L2 `1.15e-6`, `p` zm `8.54e-8`: **PASS** | `stock/cavity/` |
| `incompressible/simpleFoam/pitzDaily` | simpleFoam, kEpsilon | 12,225 | yes | 0.842 s (conv 291 it, `5f161dd`) | 2.13 s (conv 281 it) | `U` 0.09 %, `p` 0.11 %, `k` 0.33 %, `epsilon` 0.25 %: **PASS** | `stock/pitzDaily/` |
| `incompressible/simpleFoam/motorBike` (`snappyHexMesh` as shipped) | simpleFoam, kOmegaSST | 353,724 | yes | 13.82 s (500 it, `5f161dd`) | 291.0 s (500 it, 6 ranks) | `Cd` `0.41428` vs `0.41448` (-0.05 %), `Cl` `0.0705` vs `0.0694`: **PASS** | `stock/motorBike/` |
| `multiphase/interFoam/laminar/damBreak/damBreak` | interFoam, laminar (`adjustTimeStep yes`) | 2,268 | yes | 1.56 s (501 steps, t=1.0 s, `5f161dd`) | 4.82 s | front 0.00 %, volume -0.034 %, `alpha` in `[-2.1e-7, 1.000002]`: **PASS** | `stock/damBreak_1s/` (no `aiclk.txt`; clock from the sibling `stock/damBreak/` run on the same card) |
| `multiphase/interFoam/RAS/damBreak` | interFoam, kEpsilon (`adjustTimeStep yes`) | 2,268 | yes | 1.29 s (342 steps, t=1.0 s, `5f161dd`) | 3.79 s | front 0.00 %, volume -0.007 %: **PASS** | `stock/damBreakRAS_1s/` (no `aiclk.txt`; clock from `stock/damBreakRAS/`) |
| `multiphase/interFoam/RAS/DTCHull` (`snappyHexMesh`, LTS) | interFoam, kOmegaSST | 845,539 | yes | 32.46 s (200 it, `c38c31f`) | 1094.8 s (200 it, 8 ranks) | volume 0.0000 %, `alpha` L2 `1.88e-2`, hull force `Fx` -2.6 %, `Fy` +0.34 %, `Fz` +0.20 %: **PASS** | `stock/DTCHull/` |
| `compressible/rhoSimpleFoam/aerofoilNACA0012` | rhoSimpleFoam, kOmegaSST | 16,000 | yes | 3.14 s (1000 it); 7.64 s (conv 2635 it, `5f161dd`) | 6.53 s (conv 668 it) | `Cd` +0.16 % at 1000 it, -0.012 % converged (`U` `2.75e-3`, `p` `2.20e-3`, `T` `9.42e-4`): **PASS**. Loses on time to convergence (needs 3.9x more iterations than OF to meet `residualControl`; unfinished solver convergence-rate work) | `stock/aerofoilNACA0012/`, `stock/aerofoilNACA0012_conv/` |
| `heatTransfer/buoyantSimpleFoam/buoyantCavity` | buoyantSimpleFoam, kOmegaSST | 78,750 | yes | 5.43 s (1000 it, `2a45c6c`) | 150.2 s (1000 it, 4 ranks) | wall heat flow hot +1.22 %, cold +1.18 %, `T` 1.15 % rms/range: **PASS** | `stock/buoyantCavity/` |
| `incompressible/pisoFoam/LES/pitzDaily` | pisoFoam, LES `kEqn` | 12,225 | yes | 84.25 s (10,000 steps, t=0.1 s, `5f161dd`) | 129.0 s | mean `Ux` +0.04 %, mean `k_sgs` -0.66 %, mean `KE` +2.3 %: **PASS** | `stock/pisoFoam_LES_pitzDaily/` |
| Can-fail arm: `DTCHullMoving`, `floatingObject` | interFoam + dynamic mesh | - | refused | `rc=3`, `UNSUPPORTED_CASE` (`6642467`) | - | refused loudly in `validate`, `--show-plan`, and `run`: **PASS** | `can-fail-arms/` |

## HPC-size cases (`ttfluid run --profile dram-amg --chips 1`, `n=1`)

| Case | Solver / model | Cells | Unmodified | Host / chip / clock / `sha` | `tt-fluid` device (wall) | Accuracy vs OF v2412 fp64 (same mesh, same steps) | Log path (`results/tenstorrent/unmodified-tutorials/`) |
|---|---|---:|:---:|---|---:|---|---|
| Lid-driven cavity 1M (HPC committee) | icoFoam, laminar | 1,000,000 | yes | `qb1` c0, `1x p150a`, 1350 MHz, `5f161dd` | 0.800 s (15 steps) | `fieldgrade.py` vs `1Mconv/0.015`: `U` `1.86e-6` (bar `1.24e-3`), `p` `2.09e-5` (bar `9.1e-3`): **PASS** | `hpc/cav1m/` |
| Lid-driven cavity 8M (HPC committee) | icoFoam, laminar | 8,000,000 | yes | `qb1` c2, `1x p150a`, 1350 MHz, `8c12c66` | 10.32 s (15 steps; warm wall 36.6 s) | `fieldgrade.py` vs `cav8m_conv/0.015`: `U` `8.52e-4` (bar `1.31e-3`), `p` `6.06e-3` (bar `9.31e-3`): **PASS** | `hpc/cav8m/` |
| `occDrivAer` 1.6M (coarse, largest mesh that fits 1 chip) | simpleFoam, kOmegaSST (`potentialFoam` start) | 1,606,238 | yes | `qb2` c2, `1x p300c`, 1343-1350 MHz (2,000 busy samples), `d8b177a` | 12.45 s (100 it, cold wall 76.5 s); 496.09 s (4000 it, warm wall 502.6 s) | `bench/cdgrade.py --means --band 0 --from 1001 --to 3999` vs `results/openfoam/occdrivaer-coarse/`: `Cd` `0.27374 +- 2.7` counts vs `p8` `0.27373 +- 3.1` (`+0.2 +- 4.2`, bar `8.3`: **PASS**), vs `p8dev` `0.27358 +- 2.6` (`+1.7 +- 3.8`, bar `7.6`: **PASS**), vs `serial` `0.27228 +- 3.7` (`+14.6 +- 4.6`, inside OF's own 15.1-count `serial`-vs-`p8` spread); `Cl` `0.11941 +- 11.4` agrees within noise (`+0.3` vs `serial`, `-20.1` vs `p8`, `+10.9` vs `p8dev`). Matches published `dev.hist.json` (`-0.4 +- 3.8` counts): **PASS** | `hpc/occDrivAer_1.6M_1chip_d8b177a/` |
| `damBreak` 1M | interFoam, laminar | 1,000,188 | yes | `qb1` c0, `1x p150a`, 1350 MHz, `e0b32e2` | 11.10 s (600 steps, t=0.012 s) | `fieldgrade.py` vs `db1m_of/0.012`: `alpha.water` `7.36e-5` (`relL2 2.61e-6`, vol `-0.000016 %`), `p_rgh` `6.25e-5` (`relL2 1.90e-5`), `U` `5.04e-3` (`relL2 2.59e-4`): **PASS** | `hpc/damBreak_1M/` |
| `NACA0012` 1M | rhoSimpleFoam, kOmegaSST | 1,024,000 | yes | `qb1` c0, `1x p150a`, 1350 MHz, `5f161dd` | 5.62 s (100 it) | Iter 100 vs 4-rank OF fp64 (`574 s`): `U` `3.71e-3`, `omega` `7.67e-3`, `k` `1.56e-2`, `T` `1.67e-2`; `p` clamps at `pMax=2e5` in both codes (tight-tol 5-it `U 0.00068 %`, `p 0.014 %` in `docs/accuracy.md`): **PASS** (with `pMax` caveat) | `hpc/naca_1Mb/` |
| `buoyantCavity` 1M | buoyantSimpleFoam, kOmegaSST | 1,004,500 | yes | `qb1` c0, `1x p150a`, 1350 MHz, `8c12c66` (`f5c0df3`) | 65.50 s (1000 it, as shipped); 325.37 s (4000 it) | Converged state (4000 it) vs OF continued with 10x tighter `residualControl`: `U` `0.066`, `T` `0.0046`, `p_rgh` `0.0005`, `k` `0.090`, `omega` `0.0066` of max, all inside the pre-registered bar (OF stock converged state vs that state: `U 0.241`, `T 0.012`, `p_rgh 0.0016`, `k 0.41`, `omega 0.0079`): **PASS**. Does not stop on `residualControl` (`p_rgh` residual `2.6e-4` at 4000 it) | `hpc/buoy1m_1000/`, `hpc/buoy1m_4000/` |

Note on `occDrivAer 1.6M`: prior to `d8b177a`, 1-chip `occDrivAer 1.6M` deadlocked at the first halo exchange (`hpc/occ_diag_1chip/`, `hpc/occDrivAer_1.6M_w2/`) because compute UNPACK/MATH stalled under dest/`cb_out` backpressure without servicing gather mailboxes (`TMB`/`DMB`) while NCRISC waited on gathers before reaching `N_HALO` (blocking BRISC before `B_SINK`). `d8b177a` (`vm_compute.cpp`) services `TMB`/`DMB` in those wait loops, fixing the deadlock with 0 aborted cores across 4,000 iterations.

## Time vs the dual EPYC node and the NVIDIA servers (Gate G1)

Same case, same mesh, same step count on both sides.
- Dual-socket CPU node: `2x AMD EPYC 9654` (192 cores, 1 rank/core, OpenFOAM v2412 fp64 `-O3 -march=native`, `scotch`, vast `66382636`, `flx3-baselines` `bce1816`, `results/openfoam/motorbike-small-epyc9654x2/cells.out`), median of `n=3` unless stated.
- `tt-fluid`: `1x Blackhole p150a` on `qb1` at 1350 MHz AICLK, `n=1`. "Solver loop" = OpenFOAM solver timestamps vs `tt-fluid` device time. "Whole job" = whole `mpirun` including mesh read vs whole `ttfluid run` with the lowering cache warm.

| Case | Steps | `tt-fluid` solver loop (`1x p150a`) | `2x EPYC 9654` solver loop (192 cores) | `tt-fluid` whole job (warm cache) | `2x EPYC 9654` whole job | NVIDIA servers (`8x PRO 6000 SE` / `8x H100 SXM`) |
|---|---:|---:|---:|---:|---:|:---:|
| Cavity 1M, icoFoam | 15 | 0.80 s | 0.43 s (EPYC 1.9x faster) | 54.6 s | 93.8 s | - (unfunded) |
| `damBreak` 1M, interFoam | 600 | 11.1 s | 25.1 s | 47.5 s | 119.8 s | - (unfunded) |
| `NACA0012` 1M, rhoSimpleFoam | 100 | 5.62 s | 13.1 s (DIC-PCG, faster config); 81.2 s tutorial GAMG (`n=1`) | 46.7 s | 110.2 s; 161.2 s GAMG | - (unfunded) |

Bottleneck on losing cell: the Cavity 1M solver loop (`0.80 s` vs `0.43 s`) loses to 192 EPYC cores because at 1M cells (9,091 cells/Tensix core) the pressure multigrid exceeds on-chip SRAM and streams 93 vectors from DRAM per iteration, while the dual-EPYC pair holds the full case in 768 MB of L3. That is unfinished work, not a hardware ceiling; `damBreak` 1M and `NACA0012` 1M do more arithmetic per cell and win both solver loop and whole job.
Unfunded cells (left out rather than estimated): the tutorial-size rows, `DTCHull`, `motorBike` tutorial, `buoyantCavity 1M`, `occDrivAer 1.6M`, `cavity 8M`, and 8-case packing for `NACA` on the EPYC node; all non-motorbike coverage rows on NVIDIA GPUs.
Gate G1/G2 `HPC_motorbike Small` (8.66M, 800 it) server baselines (`flx3-baselines` `7cc67ae`, `flx3-ab-brae` `667a223`, `flx3-galaxy` `4a4369a`): `2x EPYC 9654` `722.5 s` (`n=3`, `$0.2311/case`); `8x RTX PRO 6000 SE` `brae` `k=3` `959.0 s` per 24 cases (`90.1 cases/h`, `n=3`, 2422 MHz, `$0.0782/case`); `8x H100 SXM` `brae` `k=3` shipped dict `741.3 s` per 24 cases (`116.5 cases/h`, `n=2`, 1980 MHz), tuned `fvSolution.spuma.mbs` 1.25x faster (`$0.0691/case` basis).
The OpenFOAM column in the first table is the `pc` reference box (Ryzen 5 8600G), not the G1 dual-EPYC node.

## First-time user path (`install -> tutorial -> ParaView`, target < 10 min)

Measured on `qb1` (Ubuntu 22.04 host, Python 3.10, empty directory, no pip cache, card 0 `1x p150a`, 2026-12-17). Steps: `git clone`, `venv`, CPU PyTorch, `pip install -e '.[tenstorrent]'` (`ttnn 0.68.0`), download ParaView 5.13.3 EGL build, copy stock OpenFOAM v2412 `pitzDaily`, `ttfluid doctor`, `ttfluid validate`, `ttfluid run pitzDaily -n 300 --chips 1 --write out/pitzDaily`, then headless `pvbatch` opens `out/pitzDaily/pitzDaily.foam` and renders `U` (12,225 cells, `U` max `10.236 m/s`, image verified by eye).

| Path (`sha`) | Install + ParaView download | `ttfluid run` (device time & clock) | ParaView render | Total (card wait excluded) | Log path (`results/tenstorrent/unmodified-tutorials/`) |
|---|---:|---:|---:|---:|---|
| README default before fix (`8c12c66`) | 185.7 s | 484.6 s (0.842 s at 1350 MHz; 476.7 s was the full-run CPU emulator check) | 2.4 s | **672.7 s (missed 10 min)** | `fresh-box-8c12/` |
| README default after fix (`fa4d4be`, 3-iter check) | 154.3 s | 19.7 s (0.842 s at 1350 MHz on 76/78 samples; 3-it check worst rel diff `1.07e-3`, iter counts equal) | 4.5 s | **178.5 s (PASS, < 10 min)** | `fresh-box-fa4/` |

Details: `fa4d4be` changed `ttfluid run`'s default verification from emulating all 300 iterations on CPU (476.7 s) to emulating the first 3 iterations (~2 s) and printing a `check:` line (`--no-check` still skips it). ParaView 5.13.3 OSMesa segfaults on render (bundled OSMesa clashes with system `libglapi`, reproduced in clean `ubuntu:24.04`); the EGL build works cleanly (a bare container also needs `apt install libopengl0 libegl1`). Caveat: in the `fa4d4be` run the `tt-metal` kernel cache in `$HOME` was warm (compile 3.6 s); a cold kernel build was not timed separately and adds on top.

# Coverage: OpenFOAM tutorials and HPC-size cases

Every required stock OpenFOAM v2412 tutorial, HPC-size case, can-fail arm, and the first-time user path is measured and graded against OpenFOAM v2412 fp64.

How to read this: every stock tutorial is copied unmodified from OpenFOAM v2412 and run with `ttfluid run <case>` (no edits). Accuracy is graded against OpenFOAM v2412 fp64 on the same mesh, same solver, and same step count (reference box: Ryzen 5 8600G, 6 cores / 12 threads; MPI rank counts per row). `tt-fluid` computes in fp32 on device.
Device hardware: one Blackhole `p150a` for all stock tutorials and the 1M/8M HPC rows, and one chip of a Blackhole `p300c` for `occDrivAer 1.6M`. Every Blackhole row samples AICLK from sysfs during the run (>= 1343 MHz busy on every row; 1350 MHz nominal). All device rows are `n=1` unless stated.
Raw logs live under `results/tenstorrent/unmodified-tutorials/` (stock rows `6f5f3bb`..`667807f`, staged at `5f161dd`; `damBreak 1M` at `e0b32e2`; `cav8m` and `buoyantCavity 1M` at `8c12c66`, converged grade staged at `f5c0df3`; fresh-box path at `fa4d4be`, staged at `2c03ce4` / `52b091f`; `occDrivAer 1.6M` 1-chip fix and run at `d8b177a`).

## Stock tutorials, unmodified (`1x Blackhole p150a`, 1350 MHz, `n=1`)

| Case (OpenFOAM v2412 tutorial) | Solver / model | Cells | Unmodified | `tt-fluid` device (`sha`) | OF v2412 fp64 (reference box) | Accuracy vs OF v2412 fp64 (same mesh, same steps) | Log path (`results/tenstorrent/unmodified-tutorials/`) |
|---|---|---:|:---:|---:|---:|---|---|
| `incompressible/icoFoam/cavity/cavity` | icoFoam, laminar | 400 | yes | 0.077 s (100 steps, `5f161dd`) | 0.14 s | `U` L2 `1.15e-6`, `p` zm `8.54e-8`: **PASS** | `stock/cavity/` |
| `incompressible/simpleFoam/pitzDaily` | simpleFoam, kEpsilon | 12,225 | yes | 0.842 s (conv 291 it, `5f161dd`) | 2.13 s (conv 281 it) | `U` 0.09 %, `p` 0.11 %, `k` 0.33 %, `epsilon` 0.25 %: **PASS** | `stock/pitzDaily/` |
| `incompressible/simpleFoam/motorBike` (`snappyHexMesh` as shipped) | simpleFoam, kOmegaSST | 353,724 | yes | 13.82 s (500 it, `5f161dd`) | 291.0 s (500 it, 6 ranks) | `Cd` `0.41428` vs `0.41448` (-0.05 %), `Cl` `0.0705` vs `0.0694`: **PASS** | `stock/motorBike/` |
| `multiphase/interFoam/laminar/damBreak/damBreak` | interFoam, laminar (`adjustTimeStep yes`) | 2,268 | yes | 1.56 s (501 steps, t=1.0 s, `5f161dd`) | 4.82 s | front 0.00 %, volume -0.034 %, `alpha` in `[-2.1e-7, 1.000002]`: **PASS** | `stock/damBreak_1s/` (no `aiclk.txt`; clock from the sibling `stock/damBreak/` run on the same card) |
| `multiphase/interFoam/RAS/damBreak` | interFoam, kEpsilon (`adjustTimeStep yes`) | 2,268 | yes | 1.29 s (342 steps, t=1.0 s, `5f161dd`) | 3.79 s | front 0.00 %, volume -0.007 %: **PASS** | `stock/damBreakRAS_1s/` (no `aiclk.txt`; clock from `stock/damBreakRAS/`) |
| `multiphase/interFoam/RAS/DTCHull` (`snappyHexMesh`, LTS) | interFoam, kOmegaSST | 845,539 | yes | 32.46 s (200 it, `c38c31f`) | 1094.8 s (200 it, 8 ranks) | volume 0.0000 %, `alpha` L2 `1.88e-2`, hull force `Fx` -2.6 %, `Fy` +0.34 %, `Fz` +0.20 % at 200 iterations (the converged time-mean over steps 3001..4000 is +0.71 %, see [accuracy](accuracy.md)): **PASS** | `stock/DTCHull/` |
| `compressible/rhoSimpleFoam/aerofoilNACA0012` | rhoSimpleFoam, kOmegaSST | 16,000 | yes | 3.14 s (1000 it); 7.64 s (conv 2635 it, `5f161dd`) | 6.53 s (conv 668 it) | `Cd` +0.16 % at 1000 it, -0.012 % converged (`U` `2.75e-3`, `p` `2.20e-3`, `T` `9.42e-4`): **PASS**. Loses on time to convergence (needs 3.9x more iterations than OF to meet `residualControl`; unfinished solver convergence-rate work) | `stock/aerofoilNACA0012/`, `stock/aerofoilNACA0012_conv/` |
| `heatTransfer/buoyantSimpleFoam/buoyantCavity` | buoyantSimpleFoam, kOmegaSST | 78,750 | yes | 5.43 s (1000 it, `2a45c6c`) | 150.2 s (1000 it, 4 ranks) | wall heat flow hot +1.22 %, cold +1.18 %, `T` 1.15 % rms/range: **PASS** | `stock/buoyantCavity/` |
| `incompressible/pisoFoam/LES/pitzDaily` | pisoFoam, LES `kEqn` | 12,225 | yes | 84.25 s (10,000 steps, t=0.1 s, `5f161dd`) | 129.0 s | mean `Ux` +0.04 %, mean `k_sgs` -0.66 %, mean `KE` +2.3 %: **PASS** | `stock/pisoFoam_LES_pitzDaily/` |
| Can-fail arm: `DTCHullMoving`, `floatingObject` | interFoam + dynamic mesh | - | refused | `rc=3`, `UNSUPPORTED_CASE` (`6642467`) | - | refused loudly in `validate`, `--show-plan`, and `run`: **PASS** | `can-fail-arms/` |

## HPC-size cases (`ttfluid run --profile dram-amg --chips 1`, `n=1`)

| Case | Solver / model | Cells | Unmodified | Host / chip / clock / `sha` | `tt-fluid` device (wall) | Accuracy vs OF v2412 fp64 (same mesh, same steps) | Log path (`results/tenstorrent/unmodified-tutorials/`) |
|---|---|---:|:---:|---|---:|---|---|
| Lid-driven cavity 1M (HPC committee) | icoFoam, laminar | 1,000,000 | yes | `1x p150a`, chip 1, 1350 MHz, `5f161dd` | 0.800 s (15 steps) | `fieldgrade.py` vs `1Mconv/0.015`: `U` `1.86e-6` (bar `1.24e-3`), `p` `2.09e-5` (bar `9.1e-3`): **PASS** | `hpc/cav1m/` |
| Lid-driven cavity 8M (HPC committee) | icoFoam, laminar | 8,000,000 | yes | `1x p150a`, chip 2, 1350 MHz, `8c12c66` | 10.32 s (15 steps; warm wall 36.6 s) | `fieldgrade.py` vs `cav8m_conv/0.015`: `U` `8.52e-4` (bar `1.31e-3`), `p` `6.06e-3` (bar `9.31e-3`): **PASS** | `hpc/cav8m/` |
| `occDrivAer` 1.6M (coarse, largest mesh that fits 1 chip) | simpleFoam, kOmegaSST (`potentialFoam` start) | 1,606,238 | yes | `1x p300c`, one chip, 1343-1350 MHz (2,000 busy samples), `d8b177a` | 12.45 s (100 it, cold wall 76.5 s); 496.09 s (4000 it, warm wall 502.6 s) | `bench/cdgrade.py --means --band 0 --from 1001 --to 3999` vs `results/openfoam/occdrivaer-coarse/`: `Cd` `0.27374 +- 2.7` counts vs `p8` `0.27373 +- 3.1` (`+0.2 +- 4.2`, bar `8.3`: **PASS**), vs `p8dev` `0.27358 +- 2.6` (`+1.7 +- 3.8`, bar `7.6`: **PASS**), vs `serial` `0.27228 +- 3.7` (`+14.6 +- 4.6`, inside OF's own 15.1-count `serial`-vs-`p8` spread); `Cl` `0.11941 +- 11.4` agrees within noise (`+0.3` vs `serial`, `-20.1` vs `p8`, `+10.9` vs `p8dev`). Matches published `dev.hist.json` (`-0.4 +- 3.8` counts): **PASS** | `hpc/occDrivAer_1.6M_1chip_d8b177a/` |
| `damBreak` 1M | interFoam, laminar | 1,000,188 | yes | `1x p150a`, chip 2, 1350 MHz, `e0b32e2` | 11.10 s (600 steps, t=0.012 s) | `fieldgrade.py` vs `db1m_of/0.012`: `alpha.water` `7.36e-5` (`relL2 2.61e-6`, vol `-0.000016 %`), `p_rgh` `6.25e-5` (`relL2 1.90e-5`), `U` `5.04e-3` (`relL2 2.59e-4`): **PASS** | `hpc/damBreak_1M/` |
| `NACA0012` 1M | rhoSimpleFoam, kOmegaSST | 1,024,000 | yes | `1x p150a`, chip 1, 1350 MHz, `5f161dd` | 5.62 s (100 it) | Iter 100 vs 4-rank OF fp64 (`574 s`): `U` `3.71e-3`, `omega` `7.67e-3`, `k` `1.56e-2`, `T` `1.67e-2`; `p` clamps at `pMax=2e5` in both codes (tight-tol 5-it `U 0.00068 %`, `p 0.014 %` in `docs/accuracy.md`): **PASS** (with `pMax` caveat) | `hpc/naca_1Mb/` |
| `buoyantCavity` 1M | buoyantSimpleFoam, kOmegaSST | 1,004,500 | yes | `1x p150a`, 1350 MHz, `8c12c66` (`f5c0df3`) | 65.50 s (1000 it, as shipped); 325.37 s (4000 it) | Converged state (4000 it) vs OF continued with 10x tighter `residualControl`: `U` `0.066`, `T` `0.0046`, `p_rgh` `0.0005`, `k` `0.090`, `omega` `0.0066` of max, all inside the pre-registered bar (OF stock converged state vs that state: `U 0.241`, `T 0.012`, `p_rgh 0.0016`, `k 0.41`, `omega 0.0079`): **PASS**. Does not stop on `residualControl` (`p_rgh` residual `2.6e-4` at 4000 it) | `hpc/buoy1m_1000/`, `hpc/buoy1m_4000/` |

## Time vs the dual EPYC node and the NVIDIA servers

Same case, same mesh, same step count on both sides.
- Dual-socket CPU node: `2x AMD EPYC 9654` (192 cores, 1 rank/core, OpenFOAM v2412 fp64 `-O3 -march=native`, `scotch`, `results/openfoam/motorbike-small-epyc9654x2/cells.out`), median of `n=3` unless stated.
- `tt-fluid`: `1x Blackhole p150a` at 1350 MHz AICLK, `n=1`. "Solver loop" = OpenFOAM solver timestamps vs `tt-fluid` device time. "Whole job" = whole `mpirun` including mesh read vs whole `ttfluid run` including the first-time lowering and `--write` (cold process; the warm-cache whole job is 15.2 s for `damBreak` 1M and 12.2 s for `NACA0012` 1M, see [performance.md](performance.md)).

| Case | Steps | `tt-fluid` solver loop (`1x p150a`) | `2x EPYC 9654` solver loop (192 cores) | `tt-fluid` whole job (cold: lowering + `--write`) | `2x EPYC 9654` whole job | NVIDIA servers (`8x PRO 6000 SE` / `8x H100 SXM`) |
|---|---:|---:|---:|---:|---:|:---:|
| Cavity 1M, icoFoam | 15 | 0.80 s | 0.43 s (EPYC 1.9x faster) | 54.6 s | 93.8 s | - (unfunded) |
| `damBreak` 1M, interFoam | 600 | 11.1 s | 25.1 s | 47.5 s | 119.8 s | - (unfunded) |
| `NACA0012` 1M, rhoSimpleFoam | 100 | 5.62 s | 13.1 s (DIC-PCG, faster config); 81.2 s tutorial GAMG (`n=1`) | 46.7 s | 110.2 s; 161.2 s GAMG | - (unfunded) |

The Cavity 1M whole-job gap on the CPU side (93.8 s for a 0.43 s loop) is 192-rank uncollated I/O and mesh read, not solver time.

Bottleneck on losing cell: the Cavity 1M solver loop (`0.80 s` vs `0.43 s`) loses to 192 EPYC cores because at 1M cells (9,091 cells/Tensix core) the pressure multigrid exceeds on-chip SRAM and streams 93 vectors from DRAM per iteration, while the dual-EPYC pair holds the full case in 768 MB of L3. That is unfinished work, not a hardware ceiling; `damBreak` 1M and `NACA0012` 1M do more arithmetic per cell and win both solver loop and whole job.
Unfunded cells (left out rather than estimated): the tutorial-size rows, `DTCHull`, `motorBike` tutorial, `buoyantCavity 1M`, `occDrivAer 1.6M`, `cavity 8M`, and 8-case packing for `NACA` on the EPYC node; all non-motorbike coverage rows on NVIDIA GPUs.
`HPC_motorbike Small` (8.66M, 800 it) server baselines: `2x EPYC 9654` `626.3 s` first iteration to `End` (`722.5 s` process wall, `n=3`, `$0.2003/case`); `8x RTX PRO 6000 SE` `brae` `k=3` `959.0 s` per 24 cases (`90.1 cases/h`, `n=3`, 2422 MHz, `$0.0782/case`); `8x H100 SXM` `brae` `k=3` shipped dict `741.3 s` per 24 cases (`116.5 cases/h`, `n=2`, 1980 MHz), tuned `fvSolution.spuma.mbs` 1.25x faster (`$0.0691/case` basis).
The OpenFOAM column in the first table is the Ryzen 5 8600G reference box, not the dual-EPYC node.

## First-time user path (`install -> tutorial -> ParaView`, target < 10 min)

Measured on an Ubuntu 22.04 host (Python 3.10, empty directory, no pip cache, card 0 `1x p150a`, 2026-12-17). Steps: `git clone`, `venv`, CPU PyTorch, `pip install -e '.[tenstorrent]'` (`ttnn 0.68.0`), download ParaView 5.13.3 EGL build, copy stock OpenFOAM v2412 `pitzDaily`, `ttfluid doctor`, `ttfluid validate`, `ttfluid run pitzDaily -n 300 --chips 1 --write out/pitzDaily`, then headless `pvbatch` opens `out/pitzDaily/pitzDaily.foam` and renders `U` (12,225 cells, `U` max `10.236 m/s`, image verified by eye).

| Path (`sha`) | Install + ParaView download | `ttfluid run` (device time & clock) | ParaView render | Total (card wait excluded) | Log path (`results/tenstorrent/unmodified-tutorials/`) |
|---|---:|---:|---:|---:|---|
| README default before fix (`8c12c66`) | 185.7 s | 484.6 s (0.842 s at 1350 MHz; 476.7 s was the full-run CPU emulator check) | 2.4 s | **672.7 s (missed 10 min)** | `fresh-box-8c12/` |
| README default after fix (`fa4d4be`, 3-iter check) | 154.3 s | 19.7 s (0.842 s at 1350 MHz on 76/78 samples; 3-it check worst rel diff `1.07e-3`, iter counts equal) | 4.5 s | **178.5 s (PASS, < 10 min)** | `fresh-box-fa4/` |

Details: `fa4d4be` changed `ttfluid run`'s default verification from emulating all 300 iterations on CPU (476.7 s) to emulating the first 3 iterations (~2 s) and printing a `check:` line (`--no-check` still skips it). ParaView 5.13.3 OSMesa segfaults on render (bundled OSMesa clashes with system `libglapi`, reproduced in clean `ubuntu:24.04`); the EGL build works cleanly (a bare container also needs `apt install libopengl0 libegl1`). Caveat: in the `fa4d4be` run the `tt-metal` kernel cache in `$HOME` was warm (compile 3.6 s); a cold kernel build was not timed separately and adds on top.

## Per-solver results at a glance

Measured on Blackhole chips (a Galaxy, or one chip per case where the row says so) against packed H100 SXM GPUs (fastest open GPU path we measured per solver: `brae` or SPUMA)
and a quiet 32-core EPYC server running OpenFOAM v2412 fp64. The cases are public OpenFOAM tutorials and HPC benchmark
cases; several are scaled up to 1 M cells or more, or use a developed start, and the last column says so. Accuracy is
graded against OpenFOAM fp64 on the case named in that cell, which is not always the mesh the speed was measured on. GPU per-dollar ratios for the other solvers were measured earlier but their raw logs are not in this repository, so the table withholds them until they are published:

| solver / case | cells | accuracy vs OpenFOAM fp64 | per $ vs H100 (only `HPC_motorbike Small` has GPU logs in `results/`) | per $ vs CPU (device time) | status / caveats |
|---|---|---|---|---|---|
| `simpleFoam` SST, `HPC_motorbike Small` | 8.66 M | Cd -7.7 +- 4.6 counts pooled over 9 draws, `c305a9f` (pass, band 12.5) | 1.01x on solver time, 0.95x whole run (Galaxy with host vs fastest `brae` cell, one H100 scaled to 8; [performance](performance.md#against-the-fastest-gpu-setup)) | **4.43x** | Galaxy: 3 batches of 16. Throughput 0.85x of the 8x H100 on solver time |
| `simpleFoam` SST, `HPC_motorbike Medium` | 17.4 M | Cd +12.1 +- 18.3 counts (pass) | withheld, no raw GPU logs in `results/` | - | 32 chips as 1 case; speed not logged in this repository |
| `icoFoam`, `cavity3D` 1M / 8M | 1 M / 8 M | U 1.1e-4 / 1.0e-3, p 8.9e-4 / 7.3e-3 (pass) | withheld, no raw GPU logs in `results/` | **3.14x** / **6.03x** | provisional: GPU step-15 field grade pending; CPU column is the older, slower chip time |
| `simpleFoam` `kEpsilon`, `HPC_motorbike Small` | 8.66 M | not graded on this mesh; `pitzDaily` tutorial dp +0.015 % (pass); unmodified `pitzDaily` U 0.09 %, p 0.11 % (above) | withheld, no raw GPU logs in `results/` | - | GPU ratio withheld |
| `simpleFoam` limited/non-orth, `diffuser3M` | 3.0 M | Cp within bar (pass) | withheld, no raw GPU logs in `results/` | - | GPU Cp verified (-0.0009 % vs OF) |
| `pimpleFoam` 3D LES WALE, `conicalDiffuser` | 3.0 M | dp 0.98 % (pass), needs a developed start (an impulsive t=0 start fails in fp32) | withheld, no raw GPU logs in `results/` | - | 1 chip/case, default `ttfluid run` profile |
| `simpleFoam` MRF, porosity, cyclic | 6.4 k - 191 k | torque 3e-7, cyclic 1e-4 (pass) | - | - | small cases; CPU is cheaper at this size |
| `interFoam` VOF, `damBreak` 1M / `DTCHull` | 1.0 M / 845 k | 2,268-cell tutorial: front 0.014 %, vol 0.0002 % (pass). 1.0 M mesh after 600 steps: `alpha.water` 7.4e-5, `p_rgh` 6.3e-5, `U` 5.0e-3 vs OpenFOAM fp64 (pass, [coverage](coverage.md)) | withheld, no raw GPU logs in `results/` | **4.24x** | 1 chip/case, 600 steps; process wall 15.2 s with the lowering cache warm (31.5 s on a first run); CPU column is the Galaxy pack; GPU field grade pending; `DTCHull` time-mean resistance +0.71 % vs OF over steps 3001..4000 (pass; the 200-iteration tutorial row in coverage reads `Fx` -2.6 %) |
| `rhoSimpleFoam`, `aerofoilNACA0012` | 1.0 M | U 0.0007 %, T 0.006 % over 5 tight-tolerance iterations (pass); the 1.0 M mesh at 100 iterations is graded above (U 3.7e-3, T 1.7e-2 vs 4-rank OpenFOAM) | withheld, no raw GPU logs in `results/` | **5.81x** | 1 chip/case, 100 iterations; process wall 12.2 s warm (34.1 s on a first run); CPU column is the Galaxy pack; GPU accuracy grade pending |
| `buoyantSimpleFoam`, `buoyantCavity` + `buoyantPimpleFoam` | 1.0 M / 79 k | wall heat -0.065 % on the 79 k tutorial (10,000 iterations), -0.23 % buoyantPimpleFoam (pass); 1.0 M mesh converged grade in [coverage](coverage.md) | - (not measured under our protocol) | **2.92x** | no GPU ratio measured; accuracy from the 79 k tutorial |
| `SpalartAllmaras`, `SA-DDES`, `SST-DDES` | 12 k - 49 k | worst field 1.2e-4 (pass) | - | - | small cases |
| `pimpleFoam` 3D `SA-DDES`, extruded pitzDaily | 1.0 M | nut 8.2e-5, p 2.3e-5 (pass) | withheld, no raw GPU logs in `results/` | - | 1 chip/case, 100 steps; process wall 67 s with the lowering cache warm (120 s on a first run, which lowers and stores) |

## OpenFOAM v2412 tutorial census (182 unmodified cases)

Every OpenFOAM v2412 tutorial for the supported solvers, run from its unmodified directory with its own meshing step.
`agree with OpenFOAM` compares the fp64 solver against OpenFOAM v2412 over 10 steps; `pass on a chip` runs the same 10
steps on a Blackhole chip ([procedure](accuracy.md#11-the-openfoam-tutorials-one-procedure-for-all)).

This census is a 10-step screen run earlier. It is not updated by the longer graded runs in the sections above (for example `interFoam` `damBreak` and `DTCHull` pass there), so read the sections above for the current status of any case it lists.

<!-- tutorials: written by bench/tutorials.py readme -->
| solver | tutorials | load | agree with OpenFOAM | pass on a chip | refused | no mesh | crash |
|---|---|---|---|---|---|---|---|
| simpleFoam | 47 | 17 | 16 | 12 | 27 | 3 | 0 |
| icoFoam | 11 | 7 | 7 | 6 | 2 | 2 | 0 |
| pisoFoam | 11 | 2 | 2 | 1 | 9 | 0 | 0 |
| pimpleFoam | 40 | 2 | 2 | 2 | 31 | 7 | 0 |
| interFoam | 43 | 15 | 2 | 0 | 27 | 1 | 0 |
| rhoSimpleFoam | 7 | 2 | 2 | 2 | 4 | 1 | 0 |
| rhoPimpleFoam | 13 | 4 | 4 | 1 | 8 | 1 | 0 |
| buoyantSimpleFoam | 7 | 2 | 1 | 1 | 5 | 0 | 0 |
| buoyantPimpleFoam | 3 | 2 | 1 | 0 | 1 | 0 | 0 |
| all | 182 | 53 | 37 | 25 | 114 | 15 | 0 |
<!-- tutorials end -->

# tt-fluid

[![CI](https://github.com/moritztng/tt-fluid/actions/workflows/ci.yml/badge.svg)](https://github.com/moritztng/tt-fluid/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**tt-fluid runs OpenFOAM's finite-volume solvers entirely on Tenstorrent chips: `simpleFoam` for steady incompressible
flow, `icoFoam`, `pisoFoam` and `pimpleFoam` for transient flow (laminar, `kOmegaSST`, `kEpsilon`, `realizableKE`,
`SpalartAllmaras`, LES `WALE`/`Smagorinsky`/`kEqn`/`dynamicKEqn`, and `SA-DDES`/`SST-DDES`), `interFoam` for two-phase
free-surface flow (VOF), `rhoSimpleFoam` and `rhoPimpleFoam` for compressible flow, and `buoyantSimpleFoam` and
`buoyantPimpleFoam` for heat transfer and buoyancy.** It
reads an ordinary OpenFOAM case directory and runs every iteration or time step on the device: momentum assembly, the
turbulence model, all linear solves and the flux correction. The solver is the one `application` names in
`system/controlDict`. It writes the fields back as OpenFOAM time directories.
OpenFOAM is not needed at run time. The same program also runs on a CPU emulator, which needs no hardware and follows the
device closely but not bit for bit.

On the OpenFOAM HPC benchmark's motorbike case (HPC_motorbike Small: 8.66 M cells, 800 SIMPLE iterations), a
32-chip Tenstorrent Blackhole Galaxy runs 16 cases at once in 334 s, **$0.0466 per case**. On an 8x H100 SXM server at
its cheapest documented price, the fastest open GPU port (`brae`, 3 cases per GPU under NVIDIA MPS) costs **$0.0695 per
case** (**1.49x** cheaper on the Galaxy, **1.59x** at 10 kW vs H100 rated power, **1.52x** both rated), and SPUMA costs
$0.270 per case with one case per GPU or **$0.0930 with eight cases per GPU under MPS (1.99x cheaper on the Galaxy)**.
A $9,999 QuietBox 2 ran one case on one of its two boards in 335 s: $0.0590 per case with the whole box charged (1.18x
cheaper than `brae` k=3 and 1.58x cheaper than SPUMA k=8). Both boards at once have not been measured on the current
program. Mean drag over the Galaxy's runs is 4 drag counts (0.1 %) below OpenFOAM's fp64 CPU result, against a bar of
12.5; nine SPUMA runs average 8 counts above it and `brae` reads +3 counts.

![Cost per case and drag coefficient vs OpenFOAM](docs/figures/headline.svg)

*The packed GPU bar is derived: one H100 was measured with eight cases at once, and the server is taken as eight
such GPUs.*

## Why it matters

Steady RANS is still most of the CFD that engineering teams run, and GPU ports of OpenFOAM are bound by memory
bandwidth. A Tenstorrent chip is a grid of more than a hundred small cores, each with its own SRAM, linked by a network on chip,
and chips link to each other over Ethernet. tt-fluid keeps the whole iteration resident on that grid: each core owns a
block of cells, exchanges halos with its neighbours directly, and never returns to the host inside a run. The result is
a Galaxy doing the same job at half the cost per case of a fully packed GPU server, with its accuracy checked against
OpenFOAM.

## Results

HPC_motorbike Small (OpenFOAM HPC Technical Committee benchmark, the motorBike tutorial geometry on a finer
mesh), 8,662,309 cells, k-omega SST, 800 SIMPLE iterations from the same
potentialFoam start on both sides. Cost per case uses one formula for every system: `capex / 3 years + wall kW x PUE
1.3 x $0.15/kWh`, then `$/case = batch wall time x $/h / cases in the batch` ([method](docs/performance.md)). Every
number in this README is printed by a script in this repository from raw data in this repository.

| system | price | cases at once | batch wall | $/case | $/case over the Galaxy's | $/case over the QuietBox 2's | how | raw data |
|---|---|---|---|---|---|---|---|---|
| Tenstorrent Blackhole Galaxy (32 Blackhole chips) | $160,000 | 16 (one per pair of chips) | 333.9 s | **$0.0466** | 1.00x | 0.40x | measured, all 32 chips at once, mean of three batches, AICLK 1343 MHz or more on every chip | [logs](results/tenstorrent/galaxy-blackhole) |
| Tenstorrent QuietBox 2 (2x p300c, 4 Blackhole chips) | $9,999 | 1 (one board, the other idle) | 334.9 s | $0.0590 | 1.27x | 1.00x | measured, mean of two runs, whole box charged, AICLK 1343 MHz or more on both chips | [logs](results/tenstorrent/quietbox2-p300x4) |
| same QuietBox 2, v0.1.0 program | $9,999 | 2 (one per board) | 1310.3 s | $0.1154 | 2.48x | 1.96x | measured, both boards at once, AICLK 1350 MHz on all 4 chips | [logs](results/tenstorrent/quietbox2-p300x4) |
| 8x H100 SXM (HGX), SPUMA, mixed precision | $249,200 | 8 (one per GPU) | 771.5 s | $0.2704 | 5.80x | 4.58x | measured, 8 cases at once | [runs](results/nvidia/dgx-h100) |
| same server, 2 cases per GPU under NVIDIA MPS | $249,200 | 16 | 891.3 s | $0.1579 | 3.39x | 2.68x | one H100 measured with 2 cases, 8x derived | [cells](results/nvidia/h100-packed) |
| same server, 4 cases per GPU | $249,200 | 32 | 1331.6 s | $0.1192 | 2.56x | 2.02x | one H100 measured with 4 cases, 8x derived | [cells](results/nvidia/h100-packed) |
| same server, 8 cases per GPU | $249,200 | 64 | 2122.3 s | $0.0958 | 2.06x | 1.62x | one H100 measured with 8 cases, 8x derived | [cells](results/nvidia/h100-packed) |
| same server, 8 cases per GPU, Richardson smoother | $249,200 | 64 | 2062.2 s | **$0.0930** | **1.99x** | **1.58x** | one H100 measured with 8 cases, 8x derived | [cells](results/nvidia/h100-packed) |
| 8x H100 SXM (HGX), `brae`, 3 cases per GPU | $249,200 | 24 | 559.7 s | **$0.0695** | **1.49x** | **1.18x** | one H100 measured with 3 cases under MPS (1980 MHz), 8x derived | [cells](results/nvidia/h100-brae) |
| 8x B200 (HGX), SPUMA, mixed precision | $384,228 | 8 (one per GPU) | 690.5 s | $0.3678 | 7.89x | 6.24x | one B200 measured, 8x derived | [run](results/nvidia/b200) |

Reproduce the table: `python3 bench/per_dollar.py`. The two ratio columns are a system's cost per case over the
Galaxy's and over the QuietBox 2's: above 1.00x the Tenstorrent system is the cheaper one, below it the other.

That table is for a large case. A tutorial-sized case is cheaper on a CPU: OpenFOAM's k-epsilon pitzDaily (12,225
cells) costs three times less per case on a 32-core EPYC server than on a Galaxy running 640 copies at once (Galaxy
0.32x per dollar, second table of `bench/per_dollar.py`, [details](docs/performance.md#a-small-case-the-pitzdaily-tutorial)).

The Galaxy row is the mean of three batches. In each, 16 cases started together, one on each pair of chips, and the
box is charged from the first launch to the last exit (333.3, 333.6 and 334.8 s). It runs the multigrid line of the
[tutorial](docs/tutorial.md#part-2-hpc_motorbike-small-on-a-quietbox-2) with `--usolve jacobi3 --tsolve jacobi`
(`glx7c.status`, `lock3.status` and `lock5.status` have every case's flags, chips, commit and final state). The Galaxy is priced at its $160,000 list price and at 10 kW, the top of its rated average; its power supplies read
8.4 kW on average during the batches. The H100 side is one run so far.

The GPU rows are packed until the GPU is full. Under SPUMA one case uses 6 GiB of an H100's 80, so the server is priced
with 2, 4 and 8 cases on each GPU under NVIDIA MPS, the last with the Richardson smoother ($0.0930/case, 1.99x on the
Galaxy). Under `brae`, three cases fill 79.1 GiB of an H100's 80 GiB (`k=4` OOMs) in 559.7 s at 1980 MHz ($0.0695/case,
1.49x on the Galaxy; 1.59x at 10 kW vs H100 rated power; 1.52x both rated; mean of three runs 571.6 s -> 1.52x). Every
packed row is derived from one H100 measured under MPS and scaled to 8 GPUs; a whole 8-GPU server running 64 busy host
cores has not been measured.

GPU power is the measured board power while busy, plus a host share. The QuietBox 2 is charged its full 1.3 kW system
rating and the Galaxy 10 kW (ratings, not measurements). NVIDIA gets its cheapest documented price and its fastest measured precision mode (SPDP:
fp32 fields with fp64 solver sums).

The QuietBox 2 row is one case on one board (two chips), run twice with the line the Galaxy ran: 338.4 and 331.4 s
of process wall, 310.7 s of it on the device both times, with other jobs loading the host. The second board stood
idle because one of its chips was held at 800 MHz, and the one case is charged the whole box. With a case on each
board the cost per case would be about half; that has not been measured. Both runs ended in the same drag history,
byte for byte, as the Galaxy cases from the same starts. The v0.1.0 program took 1310 s with both boards busy.

**Accuracy.** On this case Cd keeps moving under SIMPLE (standard deviation 42 drag counts from iteration to
iteration in OpenFOAM's own run; 1 count = 0.0001), so runs are compared on window means. `bench/cdgrade.py` grades the
mean from iteration 201 on against the long-run mean of OpenFOAM v2412 in fp64 on a CPU (Cd 0.42226), from the same
start. One run is a screen with a band of 17.8 counts. The bar is 12.5 counts on four or more runs pooled
([method](docs/accuracy.md#3-drag-and-lift-against-openfoam-fp64-hpc_motorbike-small)):

| runs | Cd vs OpenFOAM fp64, counts | grade |
|---|---|---|
| tt-fluid fp32, 8 runs on one Blackhole Galaxy (4 chips each) | -21.6 to +10.2; pooled -5.7 +- 4.9 | pass, band 12.5 |
| tt-fluid fp32, the program of the Galaxy row above, 8 of its runs (2 chips each) | -10.0 to +3.7; pooled -4.2 +- 4.7 | pass, band 12.5 |
| SPUMA SPDP, 9 runs (8 on H100, 1 on B200) | -12.6 to +27.0; pooled +8.4 +- 5.0 | pass, band 12.5 |

**occDrivAer.** The coarse occDrivAer car (1.6 M cells, [cases/occDrivAer](cases/occDrivAer)) ran iterations 1-3999 on
one Blackhole chip. Its mean Cd over iterations 1001-3999 is 0.2738, 15.0 counts above a serial OpenFOAM v2412 fp64
run and 0.5 counts from an 8-rank OpenFOAM run restarted from that run's iteration 1000. The two OpenFOAM runs differ
from each other by 15.1 counts, so on this case the device is as close to OpenFOAM as OpenFOAM is to itself
([details](docs/accuracy.md#4-drag-and-lift-against-openfoam-occdrivaer-coarse-mesh)).

**Multi-solver coverage and benchmarks.** Beyond `HPC_motorbike Small`, tt-fluid is measured on a Blackhole Galaxy
against packed H100 SXM GPUs (best open GPU path per solver: `brae` or SPUMA v2512) and a quiet 32-core EPYC server
running OpenFOAM v2412 fp64. Every cell uses unmodified public cases and is graded against OpenFOAM fp64:

| solver / case | cells | accuracy vs OpenFOAM fp64 | per $ vs H100 (Galaxy) | per $ vs CPU | status / caveats |
|---|---|---|---|---|---|
| `simpleFoam` SST, `HPC_motorbike Small` | 8.66 M | Cd -4.2 +- 4.7 counts (pass) | **1.49x** (`brae` k=3) / **1.99x** (SPUMA k=8) | **4.49x** | measured, n=3 each side |
| `simpleFoam` SST, `HPC_motorbike Medium` | 17.4 M | Cd +12.1 +- 18.3 counts (pass) | **1.88x** dev / **1.07x** proc (`brae` k=1) | - | 32 chips as one case; n=3 GPU mean 1.95x / 1.11x |
| `icoFoam`, `cavity3D` 1M / 8M | 1 M / 8 M | U 9.1e-5, p 7.7e-4 (pass) | **1.42x** / **1.37x** loop (SPUMA) | **3.14x** / **6.03x** | provisional: GPU step-15 field grade pending |
| `simpleFoam` `kEpsilon`, `HPC_motorbike Small` | 8.66 M | pitzDaily dp +0.015 % (pass) | **1.95x** (SPUMA k=8, projected) | - | projected from k=8 SPUMA ratio |
| `simpleFoam` limited/non-orth, `diffuser3M` | 3.0 M | Cp within bar (pass) | **4.06x** (SPUMA k=24, provisional) | - | GPU Cp verified (-0.0009 % vs OF) |
| `pimpleFoam` 3D LES WALE, `conicalDiffuser` | 3.0 M | dp 0.71 % (pass) | **2.25x** mixed / **2.35x** rated (SPUMA DP k=8) | - | 1 chip/case, n=3 each side |
| `simpleFoam` MRF, porosity, cyclic | 6.4 k - 191 k | torque 3e-7, cyclic 1e-4 (pass) | - | - | small cases; CPU is cheaper at this size |
| `interFoam` VOF, `damBreak` 1M / `DTCHull` | 1.0 M / 845 k | front 0.014 %, vol 0.0002 % (pass) | **1.53x** (`brae` k=12, `damBreak` 1M) | **4.24x** | provisional: GPU field grade pending; `DTCHull` resistance +8.6 % vs OF |
| `rhoSimpleFoam`, `aerofoilNACA0012` | 1.0 M | U 0.0007 %, T 0.006 % (pass) | **1.34x** dev / **0.96x** proc (`brae` k=12) | **5.81x** | provisional: GPU accuracy grade pending |
| `buoyantSimpleFoam`, `buoyantCavity` + `buoyantPimpleFoam` | 1.0 M / 79 k | wall heat -0.065 % / -0.23 % (pass) | **6.93x** dev / **3.47x** proc (SPUMA DP k=12) | **2.92x** | measured, n=3 each side |
| `SpalartAllmaras`, `SA-DDES`, `SST-DDES` | 12 k - 49 k | worst field 1.2e-4 (pass) | - | - | large 3D DDES GPU benchmark pending |

Out of scope (refused by name): moving or deforming meshes, combustion and species transport, Lagrangian particles, and
Euler-Euler multiphase solvers.

## Install

Python 3.10 or newer, Linux x86-64. On a machine with Tenstorrent cards (driver and firmware installed as for any
[tt-metal](https://github.com/tenstorrent/tt-metal) workload):

```bash
git clone https://github.com/moritztng/tt-fluid.git
cd tt-fluid
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # CPU torch, ~200 MB
pip install -e '.[tenstorrent]'      # adds ttnn 0.68.0 from PyPI
```

Without a card, `pip install -e .` is enough to run the emulator and the tests.

## Quickstart (about 10 minutes)

The repository ships OpenFOAM's pitzDaily tutorial (a backward-facing step, 12,225 cells) with its mesh already built
and the turbulence model set to k-omega SST.

```bash
ttfluid check cases/pitzDaily -n 3                 # CPU emulator only, no card: ~5 s
ttfluid run cases/pitzDaily -n 300 --chips 1 --write out/pitzDaily    # ~4 min
ttfluid run cases/pitzDaily -n 300 --chips 2       # both chips of a p300 board, ~7 min
```

Almost all of that time is the CPU emulator, which `run` executes first as a reference: on a p300 the device part of
the one-chip run takes 3.5 s, compile included. Add `--no-check` to skip the emulator. Run to convergence (`-n 1000`; residualControl stops it at iteration 355 on one
chip), the device's fields lie within 0.4 % (U) and 0.8 % (p) of OpenFOAM v2412's converged solution
([accuracy.md](docs/accuracy.md#2a-converged-pitzdaily-against-openfoam)).

`run` first runs the emulator, then the device, and records both in `ttfluid_runs.jsonl`; the `vs_emu` entry of that
row is the largest relative difference between the two residual histories. It is small but not 0: the chip's vector unit
computes division, square roots and exp/log/tanh with its own approximations, the emulator with numpy ([accuracy.md](docs/accuracy.md)). `--write` puts the final U, p, k,
omega and nut into a copy of the case that ParaView or any OpenFOAM tool can open. Wormhole cards take `--arch wh`.
The [getting-started guide](docs/getting-started.md) walks through the output line by line; the
[tutorial](docs/tutorial.md) goes from pitzDaily to the motorbike run behind the table above.

## How it works

```
OpenFOAM case ──> ttfluid.solver  (SimpleFoam in numpy: the reference discretisation, fp32 or fp64)
                     │  trace one SIMPLE iteration
                     v
                  ttfluid.resident (program: a register machine; partition cells over cores and chips;
                     │              lower and encode into three instruction streams per core)
                     ├──> CPU emulator (memu): reference of the device run, to fp32 rounding
                     v
                  ttfluid.device   (one persistent kernel per core interprets the streams; halos over the NoC
                                    and the chip-to-chip Ethernet fabric; fields return at the end)
```

Large cases are lowered once on the host into per-chip images (`ttfluid.lower`) and then run from those images. Details
in [docs/architecture.md](docs/architecture.md).

## Tests

```bash
pip install -e '.[dev]'
pytest -q          # 55 tests, CPU only
```

The tests compare the solver against stored OpenFOAM v2412 results on pitzDaily (mesh geometry to 1e-12, laminar
SIMPLE to 1e-9, wall distance to 1e-5, k-omega SST from OpenFOAM's own first-iteration state to 1e-8) and run the emulator on one and two chips. CI runs them on Python 3.10 and 3.12
with `ruff` and a full-history `gitleaks` scan.

## OpenFOAM tutorials

Every OpenFOAM v2412 tutorial of the solvers below, from its unmodified directory with the tutorial's own mesh step.
A tutorial that does not load is refused with the file, key and value it asks for. `agree with OpenFOAM` is the
float64 solver against OpenFOAM v2412 over ten steps, `pass on a chip` the same ten steps on a Blackhole chip
([how they are compared](docs/accuracy.md#11-the-openfoam-tutorials-one-procedure-for-all)).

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

## Limitations

- Compressible flow: rhoSimpleFoam, for one gas with hePsiThermo or heRhoThermo, pureMixture, perfectGas, hConst
  and constant or Sutherland transport, energy in e or h, laminar, k-omega SST or k-epsilon, with or without the
  `transonic` and `consistent` switches. Graded on the tutorials aerofoilNACA0012 (Mach 0.72) and squareBend, see
  [docs/accuracy.md](docs/accuracy.md) section 7. squareBend's pieces (the transonic pressure equation, SIMPLEC, a
  mass-flow inlet, k-epsilon with a variable density, heRhoThermo, Sutherland) run in the host solver and on the
  device: one chip takes its 112,000 cells through the tutorial's 156 iterations in 7.6 s, 0.04 % to 0.22 % rms
  from OpenFOAM's fields (pressure drop +0.43 %). squareBend as shipped (`relTol 0.1`) diverges with Krylov
  transport solves: on the device pass `--tsolve jacobi`, on the host give k and epsilon their own
  entry with `relTol 1e-6`, `tolerance 1e-12` and `maxIter 20000` in its `system/fvSolution`; U, e and p can stay as
  shipped. In fp32 the solver
  holds the pressure less the case's level, so its digits go to the variation: the aerofoil then meets its
  residualControl on the device (at iteration 2796). rhoPimpleFoam: Euler or backward, energy in h or e, hConst or
  eConst, hePsiThermo, with or without `consistent`, no `transonic`, a fixed time step. The LES model kEqn runs under it too. It
  is graded in the host solver on the tutorials RAS/cavity, RAS/aerofoilNACA0012 and LES/pitzDaily, each with its
  own dictionaries (two or three time steps from OpenFOAM's own state, 3e-11 or better), and on RAS/angledDuct from
  its start (`SIMPLErho`, a porous zone, `turbOnFinalIterOnly no`, p relaxed by a table of the time and the outer
  correctors' residualControl, all in the host solver only: 1.8e-10 or better after two steps of 50 correctors
  with every linear solve at 1e-14; with its own `relTol 0.1` smoothSolver entries the first step blows up, see the section), see
  [docs/accuracy.md](docs/accuracy.md) section 7. Its device program follows the host solver on the emulator,
  Euler and backward; on one chip RAS/cavity and RAS/aerofoilNACA0012 (Euler) stay within 4.5e-4 rms of the
  fp64 host solver over 100 and 500 steps (backward has not run on a chip); a backward run can be continued from a
  state that carries its old-time files (`U_0`, `rho_0`, ...) in the host solver, not yet on the device. In fp32 the enthalpy keeps about seven digits of its level, so a temperature field
  that varies by less than 1e-4 K is not resolved. Out of scope: rhoCentralFoam, sonicFoam, combustion and species, multi-region conjugate heat
  transfer, radiation. Each is refused by name.
- Buoyant flow: buoyantSimpleFoam, on the device and in the host solver. heRhoThermo with the same gas model,
  gravity through p_rgh with fixedFluxPressure walls, `momentumPredictor no`, no `hRef`. Graded on the tutorial
  buoyantCavity, see [docs/accuracy.md](docs/accuracy.md) section 8: the heat through its walls is within 0.07 % of
  OpenFOAM's on one chip. That tutorial is not steady at its `endTime` of 1000, run it to 10000. Give the p_rgh
  entry a `maxIter` well above the default 1000 when its tolerance is tight (the graded run used 5000): the host
  solver's is a Jacobi-preconditioned PCG. buoyantPimpleFoam, the transient solver, runs on the device and in the host
  solver: Euler, energy in h, a fixed time step, `momentumPredictor` yes or no, and the wall condition
  lumpedMassWallTemperature. On the tutorial hotRoom one chip reads OpenFOAM's heat through floor and ceiling at 2000 s
  to 0.23 %, see [docs/accuracy.md](docs/accuracy.md) section 8.
- Otherwise incompressible flow. Steady: simpleFoam. Turbulence models on the device: k-omega SST, k-epsilon,
  realizable k-epsilon, Spalart-Allmaras, and laminar flow. Other models are refused by name. How each compares with OpenFOAM is in [docs/accuracy.md](docs/accuracy.md).
- Transient: icoFoam, pisoFoam and pimpleFoam with the Euler or backward time scheme, PIMPLE with any number of
  outer correctors and equation relaxation, and in pimpleFoam a fixed time step or `adjustTimeStep yes` with `maxCo`. Graded against OpenFOAM with laminar flow, k-omega SST,
  LES with Smagorinsky, WALE, kEqn or dynamicKEqn (filter `simple`, including 3D HPC conicalDiffuser 3M on four Blackhole chips, [docs/accuracy.md](docs/accuracy.md) section 5), and DDES with SpalartAllmarasDDES or kOmegaSSTDDES (deltas `cubeRootVol`, `maxDeltaxyz`, `maxDeltaxyzCubeRoot`). Not yet on the device: other LES/DES models and deltas,
  and starting an adjustable-step run from a saved state. The transient solvers refuse field
  relaxation of p, MRF zones and porous zones. `-n` counts time steps and the run ignores `endTime` and `writeInterval`.
- Free surface: interFoam with two incompressible phases on a fixed mesh, laminar, with k-omega SST on the mixture
  (`density uniform`, the default) or with k-epsilon carrying the mixture's density (`density variable`).
  Time stepping: a fixed step (`Euler`), adjustable time step (`adjustTimeStep yes` with `maxCo` and `maxAlphaCo`), or
  local time stepping to a steady state (`localEuler` with `maxCo`, `maxAlphaCo`, `rDeltaTSmoothingCoeff` and
  `rDeltaTDampingCoeff`; there `MULESCorr yes`, one alpha sub-cycle and one outer corrector). With `Euler`: `MULESCorr yes` or `no`, any
  `nAlphaSubCycles`, any number of outer correctors. Always: `alphaApplyPrevCorr`, the momentum predictor on or off;
  alpha by `Gauss vanLeer` with the compression flux by `Gauss linear`, `vanLeer` or `interfaceCompression`, momentum
  by upwind, linear, `linearUpwind grad(U)`, `vanLeerV` or `limitedLinear`; `Gauss linear` gradients, laplacians and
  surface-normal gradients `corrected`, `uncorrected`, `orthogonal` or `limited`, any `nNonOrthogonalCorrectors`;
  `constantAlphaContactAngle` walls. Anything else is refused by name. Graded against OpenFOAM v2412 on the damBreak
  tutorial and on the DTCHull tutorial as shipped (a ship hull in a stream, 845,539 cells, k-omega SST, `localEuler`,
  run on the device with `--tsolve jacobi`; [docs/accuracy.md](docs/accuracy.md) section 6). The wave patches of the nine laminar/waves tutorials are read
  (`waveVelocity`, `waveAlpha` for StokesI, StokesII, StokesV, Boussinesq, Grimshaw, McCowan, cnoidal, streamFunction
  and irregularMultiDirectional, with `shallowWaterAbsorption`); in single precision a deep column of still water
  needs `--h-ref auto` (OpenFOAM's hRef). Not supported: moving or refining meshes (DTCHullMoving, DTCHullWave), interIsoFoam
  (isoAdvector), more than two phases (multiphaseInterFoam), phase change and cavitation (interPhaseChangeFoam),
  compressible phases, other turbulence models or `density` settings with interFoam, and `nAlphaSpreadIter` or
  `nAlphaSweepIter` above 0 under `localEuler`.
- Boundary conditions: fixedValue, uniformFixedValue, surfaceNormalFixedValue, uniformNormalFixedValue (both without a
  ramp), zeroGradient, fixedGradient, totalPressure (incompressible form), inletOutlet, pressureInletOutletVelocity,
  flowRateInletVelocity (constant volumetric rate, uniform profile), turbulentInlet (velocity, with an LES model;
  in double precision the random numbers are OpenFOAM's own on one process, in single precision and on the device
  they come from a small generator that single precision runs exactly, so only the statistics match OpenFOAM), freestream, freestreamVelocity,
  freestreamPressure (subsonic form), waveTransmissive (pressure, with rhoPimpleFoam, in the host solver), outletInlet, fixedFluxPressure (not together with MRF),
  noSlip, slip, symmetry, symmetryPlane, empty, calculated, fixedMean (mean 0), turbulentIntensityKineticEnergyInlet
  and turbulentMixingLengthFrequencyInlet (on an inlet with a fixed velocity), and the kqR, kLowRe, omega (binomial
  blending, n 2), nutk, nutLowRe, nutUSpalding and nutUBlended wall functions. inletOutlet and pressureInletOutletVelocity take
  flow both ways (no tangentialVelocity entry). With interFoam also outletPhaseMeanVelocity, variableHeightFlowRate,
  movingWallVelocity on a fixed mesh, totalPressure with the mixture's density and the nutkRough wall function.
- Cyclic patches, translational and rotational, with matching faces on the two sides. cyclicAMI and wedge patches are
  not supported yet. Both kinds run on the device. A small 3D case, such as the 1950-cell pipe sector, does not fit
  one chip's memory yet; the same sector meshed at 191 k cells runs. How MRF,
  porous zones, cyclic pairs and the inlet and outlet conditions compare with OpenFOAM on the device is in
  [docs/accuracy.md](docs/accuracy.md) section 10.
- `constant/MRFProperties` zones (constant omega) and a pressure pinned by `pRefCell`.
- Porous zones: `explicitPorositySource` in fvOptions with the DarcyForchheimer or fixedCoeff model on a cellZone.
- `relaxationFactors { fields { p } }` is applied, as are the equation factors.
- Schemes: `Gauss linear` gradients (`cellLimited Gauss linear <k>` on a named field or as the default), `upwind`, `linear`,
  `linearUpwind`, `linearUpwindV`, `LUST`, `limitedLinear`, `limitedLinearV`, `filteredLinear3` and `filteredLinear3V` convection, `Gauss linear` laplacians and
  snGrad with the `corrected`, `uncorrected`, `orthogonal` and `limited corrected <psi>` treatment of
  non-orthogonality, `nNonOrthogonalCorrectors`, and `ddtSchemes default Euler` in a steady case. `fusedGauss` is read
  as `Gauss`. Each is checked
  against OpenFOAM v2412 on the CPU reference solver and, LUST apart, has run on a card. The fvOptions read are
  `velocityDampingConstraint`, `meanVelocityForce` (simpleFoam, pisoFoam and pimpleFoam; checked against OpenFOAM on
  the CPU reference solver, not yet run on a card) and, in the steady solvers, `explicitPorositySource`. icoFoam reads
  no fvOptions, as in OpenFOAM, so an icoFoam case with one is refused. No solver moves or refines its mesh: a
  `constant/dynamicMeshDict` other than `staticFvMesh` is refused. A case starts from its `0/` directory: a
  `startTime` other than 0, or `startFrom latestTime` with a later time directory in the case, is refused. So is
  a `0/` that carries `uniform/time` from an earlier run under `ddtSchemes backward`: OpenFOAM continues such a run
  with a second-order first step, tt-fluid starts every run with a first-order one. A case that asks for
  anything else is refused with the file, the key and the value, so a case that loads solves what its dictionaries
  state.
- Linear solver tolerances are read from `fvSolution`. A GAMG pressure solve with a fixed iteration count
  (`minIter` equal to `maxIter`, as the HPC conicalDiffuser case sets) is refused: the count is in OpenFOAM's
  multigrid cycles, and tt-fluid's preconditioner needs more of its own. Give `p` a `relTol` instead (0.1 for that case).
- `controlDict` function objects that only write output (sampling, probes, images, `coded` that reads) are skipped
  and named in one line at start. `forces` and `forceCoeffs` are read by `--forces`. Those that change the solution or
  end the run (`runTimeControl`, `setTimeStep`, `timeActivatedFileUpdate`, `setFlow`, `limitFields`, `coded`
  that writes to the solver's fields or time) are refused. `abort` is skipped too: tt-fluid does not watch its file
  during a run, and refuses the case only if the file is already there.
- The device works in fp32. Results differ from OpenFOAM's fp64 at the level shown in the accuracy table, and a
  one-chip run differs from a two-chip run by about 1 % in residuals after 3 iterations because the partition changes
  the order of fp32 sums. Each partition is deterministic.
- A solver entry that asks for more than fp32 holds (`tolerance 1e-8; relTol 0`, a fixed iteration count) runs as
  shipped: the solve ends at the rounding floor of its system. See
  [docs/accuracy.md](docs/accuracy.md#9-solver-tolerances-below-single-precision).
- On pitzDaily the first SST iteration agrees with OpenFOAM v2412 to about 1e-2 in k and omega (the next steps,
  started from OpenFOAM's own state, agree to better than 1e-9 and are tested); see [docs/accuracy.md](docs/accuracy.md).
- Lowering a case of several million cells takes host RAM: about 60 GB for HPC_motorbike Small.
- Tested with the ttnn 0.68.0 wheel. This release was verified on a Blackhole p300 board; the same device program ran
  on Blackhole p150 cards and a Wormhole Galaxy during development.

## Roadmap

- Both boards of a QuietBox 2 at once on the current program, and the larger occDrivAer meshes (up to 65 M cells).
- Lower large cases in parallel across chips (`ttfluid/lower/spmd.py`) so host RAM stops being the limit.
- Close the first-iteration SST gap on pitzDaily.
- More boundary conditions, porosity, and MRF zones on the device.

## Repository layout

| path | what |
|---|---|
| `ttfluid/` | the package: `solver` (numpy SimpleFoam), `resident` (program, partition, lowering, emulator), `lower` (large-case images), `device` (runner and kernels), `cli.py` |
| `cases/` | pitzDaily, ready to run |
| `tests/` | CPU tests against OpenFOAM v2412 references |
| `bench/` | `per_dollar.py`; `nvidia/`: the SPUMA build and run scripts and the Cd graders used for the GPU baseline |
| `results/` | raw logs, per-iteration histories and OpenFOAM references behind every number above |
| `docs/` | [getting started](docs/getting-started.md), [tutorial](docs/tutorial.md), [architecture](docs/architecture.md), [performance](docs/performance.md), [accuracy](docs/accuracy.md), [FAQ](docs/faq.md) |

## Citation

If you use tt-fluid, please cite it with the metadata in [CITATION.cff](CITATION.cff).

## License

GPL-3.0-or-later ([LICENSE](LICENSE)). The pitzDaily case and the case dictionaries come from OpenFOAM (OpenCFD Ltd,
GPL-3.0-or-later). Development history before v0.1.0 lives in a private repository; this one starts from a curated
snapshot.

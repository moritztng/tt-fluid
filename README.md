# tt-fluid

[![CI](https://github.com/moritztng/tt-fluid/actions/workflows/ci.yml/badge.svg)](https://github.com/moritztng/tt-fluid/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**tt-fluid runs OpenFOAM finite-volume CFD solvers directly on Tenstorrent chips.** Point it at a standard OpenFOAM case
directory: it reads `application` from `system/controlDict`, executes every iteration or time step on the device
(momentum assembly, turbulence, linear solves, flux correction), and writes standard OpenFOAM time directories back for
ParaView or OpenFOAM post-processing. OpenFOAM is not required at run time, and a built-in CPU emulator runs the same
program without hardware.

## Supported solvers at a glance

| physics | OpenFOAM solvers | turbulence / models |
|---|---|---|
| Steady incompressible | `simpleFoam` | laminar, `kOmegaSST`, `kEpsilon`, `realizableKE`, `SpalartAllmaras` |
| Transient incompressible | `icoFoam`, `pisoFoam`, `pimpleFoam` | laminar, RANS, LES (`WALE`, `Smagorinsky`, `kEqn`, `dynamicKEqn`), `SA-DDES`, `SST-DDES` |
| Free-surface two-phase (VOF) | `interFoam` | laminar, `kOmegaSST`, `kEpsilon`, `Euler` / `adjustTimeStep` / `localEuler` |
| Compressible | `rhoSimpleFoam`, `rhoPimpleFoam` | `hePsiThermo` / `heRhoThermo`, `perfectGas`, laminar, `kOmegaSST`, `kEpsilon`, `kEqn` |
| Buoyant heat transfer | `buoyantSimpleFoam`, `buoyantPimpleFoam` | gravity (`p_rgh`), `heRhoThermo`, `lumpedMassWallTemperature` |

Out of scope (refused by name): moving or deforming meshes, combustion and species transport, Lagrangian particles, and
Euler-Euler multiphase solvers.

## Why it matters

Finite-volume CFD on GPUs is bound by memory bandwidth. A Tenstorrent chip is a grid of more than a hundred cores, each
with local SRAM, linked by an on-chip network and chip-to-chip Ethernet. tt-fluid keeps the full iteration resident on
that grid: each core owns a block of cells, exchanges halos directly with its neighbours, and never returns to the host
inside a run. On `HPC_motorbike Small` (8.66 M cells, 800 SIMPLE iterations), a 32-chip Blackhole Galaxy delivers
**$0.0472 per case**: **1.46x** cheaper than `brae` on an H100 (tuned `fvSolution.spuma.mbs` on the `ef66d0f` build, scaled to 8 GPUs), **1.90x** cheaper than a measured 8x H100 server (`brae`, shipped dictionary) and **1.66x** cheaper than a measured 8x RTX PRO 6000 server,
with mean drag 8 counts (0.2 %) from OpenFOAM fp64. The Galaxy wall starts from a pre-lowered image (no lowering time), while the GPU walls include mesh read. Counting only the solver loop it is about 1.17x per dollar and 0.88x raw throughput against `brae` ([performance](docs/performance.md)). With real-disk `--write` of the final fields the Galaxy batch takes 460.5 s ($0.0643 per case, 1.07x vs `brae`).

## Quickstart

Linux x86-64, Python 3.10+. Without a card, `pip install -e .` is enough for the emulator and test suite.

```bash
git clone https://github.com/moritztng/tt-fluid.git && cd tt-fluid
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # CPU torch, ~200 MB
pip install -e '.[tenstorrent]'                                             # adds ttnn 0.68.0
```

Run the bundled `pitzDaily` case (12,225 cells, `kOmegaSST`):

```bash
ttfluid doctor                                                        # check environment, cards, and clocks
ttfluid validate cases/pitzDaily                                      # zero-compute preflight on dicts and BCs
ttfluid run cases/pitzDaily -n 300 --show-plan                        # preview profile, arch, memory, and flags
ttfluid check cases/pitzDaily -n 3                                    # CPU emulator only, no card (~5 s)
ttfluid run cases/pitzDaily -n 300 --chips 1 --write out/pitzDaily    # 1 Blackhole chip (3.5 s on device, compile included)
ttfluid run cases/pitzDaily -n 300 --chips 1 --no-check               # skip the 3-iteration CPU emulator check
```

`--profile auto` (the default) keeps cases up to 50k cells/chip in SRAM and switches larger cases to DRAM-streamed AMG,
while `--arch auto` detects the local Tenstorrent architecture from sysfs (`--arch wh` on Wormhole, `--chips 2` for both
chips of a p300 board). `--write` copies the case, writes final OpenFOAM fields (`U`, `p`, `k`, `omega`, `nut`), and
creates `out/pitzDaily/pitzDaily.foam` so you can open it directly in ParaView
(`paraview out/pitzDaily/pitzDaily.foam`). Pass `--resume` for idempotent reruns tracked by `.ttfluid_receipt.json`, or
inspect progress with `ttfluid status` and `ttfluid inspect`. See the [getting-started guide](docs/getting-started.md) and
the [tutorial](docs/tutorial.md) (from `pitzDaily` to `HPC_motorbike Small`).

## AI agents and automation

Every `ttfluid` subcommand supports `--json` and writes one structured JSON envelope to stdout while sending human logs
to stderr:

```bash
ttfluid schema --json                                                 # live CLI schema, solvers, BCs, exit codes
ttfluid validate cases/pitzDaily --json                               # issues, unread-key warnings, profile hint
ttfluid run cases/pitzDaily -n 300 --show-plan --json                 # resolved profile, arch, memory, runner flags
ttfluid run cases/pitzDaily -n 300 --write out/pitz --resume --json   # verdict, residuals, forces, next_actions
ttfluid status out/pitz --json                                        # read receipt and run history
```

Exit codes are deterministic across every command: `0` ok/converged, `2` usage/case error, `3` preflight/unsupported
feature, `4` hardware/clock fault, `5` diverged/parity fail (with structured divergence triage), `6` runtime error. See
[AGENTS.md](AGENTS.md) and [skills/tt-fluid/SKILL.md](skills/tt-fluid/SKILL.md).

## Benchmark results

### Headline: HPC_motorbike Small (8.66 M cells, 800 SIMPLE iterations)

OpenFOAM HPC Technical Committee benchmark (`simpleFoam`, `kOmegaSST`). The Galaxy batch starts from the same `potentialFoam` field as the GPU runs.
Cost per case uses one formula for every system: `capex / 3 years + wall kW x PUE 1.3 x $0.15/kWh`, then
`$/case = batch wall time x $/h / cases in the batch` ([methodology](docs/performance.md)). Every number below is
reproduced by `python3 bench/per_dollar.py` from raw logs in `results/`.

![Cost per case and drag coefficient vs OpenFOAM](docs/figures/headline.svg)

*GPU walls include the final field write (`writeInterval 800`) and mesh read, so the like-for-like Galaxy row is the one with write; the compute-only row is what the Galaxy does with `write=none`. The figure shows both Galaxy bars (compute only $0.0472, with final write $0.0643) next to the priced GPU and CPU rows; the right panel plots the 9 `k2main` Galaxy draws, the 8 SPUMA H100 runs and one tuned `brae` run each on H100 and RTX PRO 6000. The derived `brae` `ef66d0f` row is the bar to compare against. The SPUMA and derived `brae` rows come from single-H100 measurements under NVIDIA MPS scaled to 8 GPUs; the measured 8-GPU server row ran `brae` `cef8739` with the shipped `fvSolution`, which is 1.25x slower per case than the tuned `fvSolution.spuma.mbs` behind the bar. The Galaxy batch loads a pre-lowered image of the case, so its batch wall excludes lowering; the GPU codes read the mesh inside their wall.*

| system | price | cases at once | batch wall | $/case | vs Galaxy ($/case) | vs QuietBox 2 ($/case) | raw data |
|---|---|---|---|---|---|---|---|
| Blackhole Galaxy (32 chips), compute only (`write=none`) | $160,000 (excl. host) | 16 (2 chips/case) | 338.4 s | **$0.0472** | 1.00x | 0.80x | [logs](results/tenstorrent/galaxy-blackhole) |
| Blackhole Galaxy (32 chips), with final write to local NVMe | $160,000 (excl. host) | 16 (2 chips/case) | 460.5 s | $0.0643 | 1.00x (vs `brae` 1.07x, SPUMA 1.44x) | n/a | [logs](results/tenstorrent/galaxy-blackhole) |
| QuietBox 2 (4 chips, 1 board busy) | $9,999 | 1 (other board idle) | 334.9 s | $0.0590 | 1.25x | 1.00x | [logs](results/tenstorrent/quietbox2-p300x4) |
| 8x H100 SXM, SPUMA SPDP (8/GPU, Richardson) | $247,500 | 64 (MPS, 8x derived) | 2062.2 s | $0.0924 | 1.96x | 1.57x | [cells](results/nvidia/h100-packed) |
| 8x H100 SXM, `brae` `ef66d0f` (3/GPU), one H100 scaled to 8 | $247,500 | 24 (MPS, 8x derived) | 559.7 s | **$0.0691** | **1.46x** | **1.17x** | [cells](results/nvidia/h100-brae) |
| 8x H100 SXM server, `brae` `cef8739` (3/GPU), measured | $247,500 | 24 (MPS) | 741.3 s | $0.0897 | 1.90x | 1.52x | [cells](results/nvidia/h100-server) |
| 8x RTX PRO 6000 Server Edition, `brae` (3/GPU), measured | $163,910 | 24 (MPS) | 959.0 s | $0.0782 | 1.66x | 1.33x | [logs](results/nvidia/rtx-pro-6000-server) |
| 2x EPYC 9654 server (192 cores), OpenFOAM v2412 fp64 | $25,800 | 1 (all 192 cores) | 722.5 s | $0.2311 | 4.89x | 3.92x | [logs](results/openfoam/motorbike-small-epyc9654x2) |

Ratios above `1.00x` mean the Tenstorrent system is cheaper per case. Against the with-write Galaxy row ($0.0643, like-for-like because the GPU walls include the write): `brae` tuned 1.07x, RTX PRO 6000 server 1.22x, H100 server 1.40x, SPUMA 1.44x, 2x EPYC 3.59x. `brae` also writes ASCII fields only, so both sides write 1.76 GB per case. Unpacked one-case-per-GPU rows (H100 `5.69x`, B200 `7.79x`) and the v0.1.0 QuietBox 2 row are in [performance.md](docs/performance.md); they are not the GPU at its best. At tutorial sizes, CPUs remain cheaper:
`pitzDaily` (12,225 cells, `kEpsilon`) costs 3x less per case on a 32-core EPYC server than on a Galaxy running 640
copies at once (Galaxy `0.32x` per dollar; see [details](docs/performance.md#a-small-case-the-pitzdaily-tutorial)).

**Time to solution for one case** (one `HPC_motorbike Small` run, 800 iterations, best system for a single result):

| system | wall | Cd vs OpenFOAM fp64 | notes |
|---|---|---|---|
| Blackhole Galaxy, 16 chips (`k16pf`) | **65.0 s** | -7.3 +- 5.6 counts, 4-draw pooled, pass | pre-lowered image, `write=none`, 1343-1350 MHz |
| Blackhole Galaxy, 32 chips (`k32pf`) | **70.9 s** | -1.6 +- 5.6 counts, 4-draw pooled, pass | same; 32 chips is slightly slower than 16 on this mesh |
| Blackhole Galaxy, 2 chips (`k2main`) | 338.4 s | -7.7 +- 4.6 counts, 9-draw pooled, pass | one case of the 16-at-once batch |
| 1x H100 SXM, `brae` | 276.9 s tuned dicts ([cell](results/nvidia/h100-brae)) / 400.0 s shipped ([logs](results/nvidia/h100-1gpu)) | -1.3 counts on the shipped run, pass | wall incl. mesh read |
| 1x RTX PRO 6000, `brae` | 364.5 s tuned ([logs](results/nvidia/rtx-pro-6000-tuned)) / 436.8 s shipped ([logs](results/nvidia/rtx-pro-6000-server)) | tuned -14.6 counts, pass | same |
| 2x EPYC 9654 (192 cores), OpenFOAM v2412 fp64 | 722.5 s | reference | mean of 3, scotch, pinned |
| 8x RTX PRO 6000, SPUMA MPI np=8 | 1507.0 s | -1.0 counts, pass | one case across 8 GPUs, [logs](results/nvidia/rtx-pro-6000-server) |

The Galaxy walls start from a pre-lowered image and do not write the final fields, the GPU and CPU walls read the mesh
and include the final write (the write adds about 36 % on the Galaxy, see [performance.md](docs/performance.md)). The write cost on the Galaxy is measured at +21 s for one 2-chip case and +36 % for the 16-case batch; it is not measured at 16 or 32 chips per case. Lowering a case for the first time takes about 10 minutes (593 s for 2 chips, 43.4 GB of host RAM) and is paid once per case and chip count. `brae` still reads the mesh when warm (398.4 s warm against 400.0 s cold on one H100). The 1x H100 tuned row (276.9 s) has no committed `coefficient.dat`; its drag is graded on the shipped run (-1.3 counts) and on the tuned k=3 run (+3.2 counts). The 1507.0 s SPUMA np=8 run hit an undiagnosed driver stall (about 22 % GPU utilisation); one case across 8 H100s was not measured because `brae` runs one GPU per case.

<details>
<summary>Benchmark methodology, hardware power/pricing rules, and QuietBox 2 notes</summary>

- **Blackhole Galaxy:** Mean of three batches (338.2, 338.4, 338.7 s), 16 cases started together (2 chips per case),
  charged from first launch to last exit. Busy chips ran at AICLK 1343 to 1350 MHz (99.99 % of 30,446 samples at or above 1343; 2 ramp samples at 800) (`k2main.status`
  records flags, chips, commit `c305a9f` and final states; `k2main_r<N>.aiclk` the clock samples). Priced at $160,000 list (Galaxy only, no host; with a $25,947 host the compute-only ratio against `brae` falls from 1.46x to 1.30x and the with-write ratio to 0.96x, see [performance.md](docs/performance.md)) and 10 kW rated average
  (the wall supplies read 8.38 kW mean, 49.2 Wh per case, from the BMC). Uses the multigrid configuration in
  [docs/tutorial.md](docs/tutorial.md#part-2-hpc_motorbike-small-on-a-quietbox-2) with `--usolve jacobi1 --ucad 4 --uomega 1.0 --tsolve mr` and the matched AMG stack (full resolved flag line in `results/tenstorrent/galaxy-blackhole/k2main.status`).
- **QuietBox 2:** Mean of two runs (338.4 and 331.4 s process wall; 310.7 s device wall on both) on one p300c board
  (AICLK >= 1343 MHz), charged the full $9,999 box and full 1.3 kW rating while the second board sat idle. Running both
  boards at once on the current program has not been measured yet and would roughly halve $/case. Both runs produced
  byte-identical drag histories to the Galaxy runs from the same starts. Both ran the earlier `glx7c` program, not the `c305a9f` program of the Galaxy rows.
- **Packed H100 SXM:** Cheapest documented HGX price ($247,500) and fastest measured precision mode (SPDP: fp32 fields,
  fp64 solver sums). Power is measured busy board power plus host share. Under SPUMA, 2/4/8 cases per GPU under MPS
  cost $0.1569 / $0.1184 / $0.0952 per case ($0.0924 with Richardson smoother). Under `brae`, 3 cases fill 79.1 GiB of
  80 GiB (`k=4` OOMs). One H100 ran them in 559.7 s at 1980 MHz, but a full rented 8x H100 SXM server took 741.3 s
  (mean of two complete batches, 1980 MHz, Cd and Cl pass; a third was cut by the session deadline), so the measured
  server row is $0.0897/case (1.90x on Galaxy). That server ran `brae` `cef8739` with the shipped `fvSolution`. A same-box
  A/B on one H100 (`results/nvidia/h100-ab-brae/`) shows `ef66d0f` and `cef8739` are equal; the 1.25x gap is the tuned
  `fvSolution.spuma.mbs` used for the `ef66d0f` run. The tuned row ($0.0691/case, 1.46x) stays the bar because it is the GPU at its best.
  A tuned-dictionary server figure would be scaled, not measured: 591.6 s at the tuned busy power, $0.0730/case, 1.55x. The other packed rows scale one
  measured H100 to 8 GPUs.

</details>

### Accuracy against OpenFOAM v2412 fp64

On `HPC_motorbike Small`, `Cd` oscillates under SIMPLE (42 counts std in OpenFOAM fp64; 1 count = 0.0001), so runs are
graded by window mean from iteration 201 onward (`bench/cdgrade.py`, band 12.5 counts over 4+ pooled runs;
[method](docs/accuracy.md#3-drag-and-lift-against-openfoam-fp64-hpc_motorbike-small)):

| runs | Cd vs OpenFOAM fp64 (counts) | grade |
|---|---|---|
| tt-fluid fp32, current Galaxy program, `c305a9f` (9 draws, 2 chips each) | pooled **-7.7 +- 4.6** (Cl +1.9) | pass (band 12.5) |
| tt-fluid fp32, earlier Galaxy build `3118b32` (8 runs, 2 chips each) | -10.0 to +3.7; pooled -4.2 +- 4.7 | pass (band 12.5) |
| tt-fluid fp32, earlier 4-chip Galaxy runs (8 runs) | -21.6 to +10.2; pooled -5.7 +- 4.9 | pass (band 12.5) |
| SPUMA SPDP (9 runs: 8 on H100, 1 on B200) | -12.6 to +27.0; pooled +8.4 +- 5.0 | pass (band 12.5) |

- **occDrivAer coarse (1.6 M cells, 1 chip):** Mean `Cd` over iterations 1001-3999 is `0.2738` (+15.0 counts vs serial
  OpenFOAM fp64, 0.5 counts from 8-rank OpenFOAM; the two OpenFOAM runs differ by 15.1 counts;
  [details](docs/accuracy.md#4-drag-and-lift-against-openfoam-occdrivaer-coarse-mesh)).
- **occDrivAer fine (65.33 M cells, 32 chips):** Mean `Cd` over iterations 201-999 is `0.27144 +- 11.4` vs 16-rank
  OpenFOAM fp64 `0.27115 +- 13.6` (`+2.9 +- 17.7` counts, PASS, byte-identical across 2 repeats;
  [details](docs/accuracy.md#occdrivaer-6533-m-32-blackhole-chips)).

### Multi-solver coverage and benchmarks

Measured on Blackhole chips (a Galaxy, or one chip per case where the row says so) against packed H100 SXM GPUs (fastest open GPU path we measured per solver: `brae` or SPUMA)
and a quiet 32-core EPYC server running OpenFOAM v2412 fp64. The cases are public OpenFOAM tutorials and HPC benchmark
cases; several are scaled up to 1 M cells or more, or use a developed start, and the last column says so. Accuracy is
graded against OpenFOAM fp64 on the case named in that cell, which is not always the mesh the speed was measured on. GPU per-dollar ratios for the other solvers were measured earlier but their raw logs are not in this repository, so the table withholds them until they are published:

| solver / case | cells | accuracy vs OpenFOAM fp64 | per $ vs H100 (only `HPC_motorbike Small` has GPU logs in `results/`) | per $ vs CPU (device time) | status / caveats |
|---|---|---|---|---|---|
| `simpleFoam` SST, `HPC_motorbike Small` | 8.66 M | Cd -7.7 +- 4.6 counts pooled over 9 draws, `c305a9f` (pass, band 12.5) | **1.46x** (`brae` k=3, `ef66d0f`, one H100 scaled to 8) / **1.96x** (SPUMA k=8, derived) | **4.43x** | Galaxy: 3 batches. H100: brae and SPUMA scaled from one GPU; a measured 8x server with the shipped `fvSolution` (`cef8739`) gives 1.90x |
| `simpleFoam` SST, `HPC_motorbike Medium` | 17.4 M | Cd +12.1 +- 18.3 counts (pass) | withheld, no raw GPU logs in `results/` | - | 32 chips as 1 case; speed not logged in this repository |
| `icoFoam`, `cavity3D` 1M / 8M | 1 M / 8 M | U 1.1e-4 / 1.0e-3, p 8.9e-4 / 7.3e-3 (pass) | withheld, no raw GPU logs in `results/` | **3.14x** / **6.03x** | provisional: GPU step-15 field grade pending; CPU column is the older, slower chip time |
| `simpleFoam` `kEpsilon`, `HPC_motorbike Small` | 8.66 M | not graded on this mesh; `pitzDaily` tutorial dp +0.015 % (pass); unmodified `pitzDaily` U 0.09 %, p 0.11 % ([coverage](docs/coverage.md)) | withheld, no raw GPU logs in `results/` | - | GPU ratio withheld |
| `simpleFoam` limited/non-orth, `diffuser3M` | 3.0 M | Cp within bar (pass) | withheld, no raw GPU logs in `results/` | - | GPU Cp verified (-0.0009 % vs OF) |
| `pimpleFoam` 3D LES WALE, `conicalDiffuser` | 3.0 M | dp 0.98 % (pass), needs a developed start (an impulsive t=0 start fails in fp32) | withheld, no raw GPU logs in `results/` | - | 1 chip/case, default `ttfluid run` profile |
| `simpleFoam` MRF, porosity, cyclic | 6.4 k - 191 k | torque 3e-7, cyclic 1e-4 (pass) | - | - | small cases; CPU is cheaper at this size |
| `interFoam` VOF, `damBreak` 1M / `DTCHull` | 1.0 M / 845 k | 2,268-cell tutorial: front 0.014 %, vol 0.0002 % (pass). 1.0 M mesh after 600 steps: `alpha.water` 7.4e-5, `p_rgh` 6.3e-5, `U` 5.0e-3 vs OpenFOAM fp64 (pass, [coverage](docs/coverage.md)) | withheld, no raw GPU logs in `results/` | **4.24x** | 1 chip/case, 600 steps; process wall 15.2 s with the lowering cache warm (31.5 s on a first run); CPU column is the Galaxy pack; GPU field grade pending; `DTCHull` time-mean resistance +0.71 % vs OF over steps 3001..4000 (pass; the 200-iteration tutorial row in coverage reads `Fx` -2.6 %) |
| `rhoSimpleFoam`, `aerofoilNACA0012` | 1.0 M | U 0.0007 %, T 0.006 % over 5 tight-tolerance iterations (pass); the 1.0 M mesh at 100 iterations is graded in [coverage](docs/coverage.md) (U 3.7e-3, T 1.7e-2 vs 4-rank OpenFOAM) | withheld, no raw GPU logs in `results/` | **5.81x** | 1 chip/case, 100 iterations; process wall 12.2 s warm (34.1 s on a first run); CPU column is the Galaxy pack; GPU accuracy grade pending |
| `buoyantSimpleFoam`, `buoyantCavity` + `buoyantPimpleFoam` | 1.0 M / 79 k | wall heat -0.065 % on the 79 k tutorial (10,000 iterations), -0.23 % buoyantPimpleFoam (pass); 1.0 M mesh converged grade in [coverage](docs/coverage.md) | - (not measured under our protocol) | **2.92x** | no GPU ratio measured; accuracy from the 79 k tutorial |
| `SpalartAllmaras`, `SA-DDES`, `SST-DDES` | 12 k - 49 k | worst field 1.2e-4 (pass) | - | - | small cases |
| `pimpleFoam` 3D `SA-DDES`, extruded pitzDaily | 1.0 M | nut 8.2e-5, p 2.3e-5 (pass) | withheld, no raw GPU logs in `results/` | - | 1 chip/case, 100 steps; process wall 67 s with the lowering cache warm (120 s on a first run, which lowers and stores) |

## How it works

```
OpenFOAM case ──> ttfluid.solver   (reference finite-volume discretisation in numpy, fp32 or fp64)
                     │  trace one iteration / time step
                     v
                  ttfluid.resident (register machine; partition cells across cores and chips;
                     │              lower and encode into per-core instruction streams)
                     ├──> CPU emulator (memu): reference of the device program
                     v
                  ttfluid.device   (one persistent kernel per core; halos over NoC and Ethernet;
                                    fields return at the end)
```

Large multi-chip cases are lowered once into per-chip images (`ttfluid.lower`, with parallel `--workers`) and then run
directly from those images. See [docs/architecture.md](docs/architecture.md).

## Detailed coverage and limitations

Every stock tutorial we ran unmodified on one chip, the 1M to 8M HPC-size cases, the `occDrivAer` 1.6 M case, the refused-by-name arms and the first-time install path are in [docs/coverage.md](docs/coverage.md), each with its clock and grade.

Any unsupported dictionary entry stops the run immediately with the exact file, key, and value so a case that loads
solves what its dictionaries state. See [docs/capabilities.md](docs/capabilities.md) for the complete list of supported
solvers, schemes, boundary conditions, `fvOptions`, function objects, and fp32 precision notes.

<details>
<summary>OpenFOAM v2412 tutorial census (182 unmodified cases)</summary>

Every OpenFOAM v2412 tutorial for the supported solvers, run from its unmodified directory with its own meshing step.
`agree with OpenFOAM` compares the fp64 solver against OpenFOAM v2412 over 10 steps; `pass on a chip` runs the same 10
steps on a Blackhole chip ([procedure](docs/accuracy.md#11-the-openfoam-tutorials-one-procedure-for-all)).

This census is a 10-step screen run earlier. It is not updated by the longer graded runs in [docs/coverage.md](docs/coverage.md) (for example `interFoam` `damBreak` and `DTCHull` pass there), so read coverage.md for the current status of any case it lists.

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

</details>

## Tests

```bash
pip install -e '.[dev]'
python3 -m pytest -q
```

CPU-only test suite comparing the solver against stored OpenFOAM v2412 references (mesh geometry to `1e-12`, laminar
SIMPLE to `1e-9`, wall distance to `1e-5`, `kOmegaSST` from OpenFOAM's first-iteration state to `1e-8`) and running the
device emulator on one and two chips. CI runs on Python 3.10 and 3.12 with `ruff` and a full-history `gitleaks` scan.

## Documentation

| guide | what it covers |
|---|---|
| [Getting started](docs/getting-started.md) | install, first emulator and device runs, `ttfluid_runs.jsonl`, troubleshooting |
| [Tutorial](docs/tutorial.md) | end-to-end walkthrough from `pitzDaily` to `HPC_motorbike Small` on QuietBox 2 |
| [Performance](docs/performance.md) | cost-per-case formula, Galaxy vs packed H100/B200/CPU baselines, reproduction |
| [Accuracy](docs/accuracy.md) | fp64 OpenFOAM v2412 parity across every solver, turbulence model, and benchmark |
| [Coverage](docs/coverage.md) | every unmodified OpenFOAM tutorial and HPC-size case we ran, with clock and accuracy grade |
| [Capabilities](docs/capabilities.md) | supported solvers, schemes, boundary conditions, `fvOptions`, and fp32 notes |
| [Architecture](docs/architecture.md) | ELL layout, resident register machine, NoC/Ethernet halos, multi-chip lowering |
| [FAQ](docs/faq.md) | fp32 trade-offs, hardware sizing, emulator vs device, citation |
| [AGENTS.md](AGENTS.md) / [SKILL.md](skills/tt-fluid/SKILL.md) | JSON contract, deterministic exit codes, autonomous agent workflow |

## Roadmap

- Measure both boards of a QuietBox 2 running concurrently on the current program.
- Close the first-iteration `kOmegaSST` gap on `pitzDaily`.
- Broaden device coverage for remaining OpenFOAM boundary conditions.

## Repository layout

| path | what |
|---|---|
| `ttfluid/` | package: `solver` (numpy reference), `resident` (program, partition, lowering, emulator), `lower` (large-case images), `device` (runner and kernels), `cli.py`, `ux.py`, `ax.py` |
| `cases/` | `pitzDaily`, ready to run |
| `tests/` | CPU tests against OpenFOAM v2412 references and CLI/AX end-to-end tests |
| `bench/` | `per_dollar.py`, `cdgrade.py`, `tutorials.py`, and GPU baseline scripts under `bench/nvidia/` |
| `results/` | raw device logs, per-iteration histories, and OpenFOAM references behind every number above |
| `docs/` | guides, accuracy evidence, performance methodology, architecture, and figures |
| `skills/` | portable agent skill (`skills/tt-fluid/SKILL.md`) |

## Citation

If you use tt-fluid, please cite it using the metadata in [CITATION.cff](CITATION.cff).

## License

GPL-3.0-or-later ([LICENSE](LICENSE)). The `pitzDaily` case and case dictionaries come from OpenFOAM (OpenCFD Ltd,
GPL-3.0-or-later). Development history before v0.1.0 lives in a private repository; this repository starts from a
curated snapshot.

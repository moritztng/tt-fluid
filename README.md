# TT-Fluid

[![CI](https://github.com/moritztng/tt-fluid/actions/workflows/ci.yml/badge.svg)](https://github.com/moritztng/tt-fluid/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**TT-Fluid runs OpenFOAM finite-volume CFD solvers directly on Tenstorrent chips.** Point it at a standard OpenFOAM case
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

A Tenstorrent chip is a grid of cores with their own SRAM, linked by an on-chip network and to neighbouring chips by
Ethernet. TT-Fluid keeps every solver iteration on that grid, so one large case spreads across many chips without
returning to the host. On the 8.66 M-cell `HPC_motorbike Small` benchmark, half a Galaxy (16 Blackhole chips) runs the
800 SIMPLE iterations in 46 s of solver time (65 s process wall), and a full 32-chip Galaxy costs about the same per
case as an 8x H100 server running the fastest GPU setup we measured. Its throughput is 0.85x of that server on solver
time today (0.80x including the final write), which is the gap we are working on.

| `HPC_motorbike Small`, 800 iterations | Blackhole Galaxy, with host | 8x H100 SXM, [`brae`](https://github.com/simd-ai/brae) (one H100 measured, x8) |
|---|---|---|
| one case, solver time | 46 s on 16 chips | 151 s on one GPU (`brae` runs a case on one GPU) |
| throughput, solver time | 179 cases/h (16 at once) | 210 cases/h (24 at once) |
| cost per case: solver time / whole run with final write | $0.050 / $0.072 | $0.051 / $0.069 |
| mean drag vs OpenFOAM fp64 (1 count = 0.0001 in Cd) | -7.7 +- 4.6 counts over 9 runs, pass | +3.2 counts, one run, pass |

Solver time is the 800 iterations only on both sides; the whole run adds loading the case and writing the final fields
as ASCII on both sides. Cost is one three-year formula for both: the Galaxy at $185,947 with its host, charged its 10
kW rating, and the H100 server at $247,500 with measured board power plus a 0.15 kW per-GPU host allowance. `brae` is
an open-source GPU build of OpenFOAM's incompressible solvers; the GPU column is its fastest setup we measured
(GPU-tuned `fvSolution`, three cases per GPU). All 16 Galaxy cases share one pre-lowered image; lowering a new mesh
takes about 10 minutes on the host. Method, every other system and all caveats:
[docs/performance.md](docs/performance.md).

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

## Accuracy and coverage

Graded results are compared against OpenFOAM v2412 in fp64. TT-Fluid computes in fp32; on `HPC_motorbike Small` its mean drag over nine
runs is 7.7 counts (0.00077) below OpenFOAM's, inside the 12.5-count pass band ([method](docs/accuracy.md)). The stock
tutorials, the 1 M to 8 M cell cases and per-solver results are in [docs/coverage.md](docs/coverage.md), and the
65 M-cell `occDrivAer` drag grade is in [docs/accuracy.md](docs/accuracy.md). Of the 182 stock
OpenFOAM tutorials for the supported solvers, 25 pass a 10-step screen on a chip today and 114 use a feature that is
refused by name. For small cases a CPU server is cheaper: on the 12,225-cell `pitzDaily` tutorial a 32-core EPYC
server costs less than a third as much per case as a Galaxy with its host ([details](docs/performance.md#a-small-case-the-pitzdaily-tutorial)).

Any unsupported dictionary entry stops the run immediately with the exact file, key, and value, so a case that loads
solves what its dictionaries state. See [docs/capabilities.md](docs/capabilities.md) for the supported solvers,
schemes, boundary conditions, `fvOptions`, function objects, and fp32 precision notes.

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

- Raise `HPC_motorbike Small` throughput past the 8x H100 server (0.85x today) and take the final field write off the
  critical path.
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

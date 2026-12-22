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

## Performance

TT-Fluid runs your OpenFOAM case on Tenstorrent hardware, with the whole solve on the chips.

| OpenFOAM `HPC_motorbike Small` (8.7 M cells), against a $26k 192-core CPU server | Speed | Cost per case |
|---|---|---|
| $10k QuietBox 2, case already prepared, both boards busy | about 3x the cases per hour | about 6x lower |
| $10k QuietBox 2, new case including its one-time preparation | 0.84x | 1.5x lower |
| $186k Galaxy, 16 prepared cases at once | 1.4x faster each | 2.8x lower |

Same case and accuracy (drag within 0.13 % of OpenFOAM fp64), timed to the final fields on disk, with the CPU timed
from its first iteration, in OpenFOAM's default fp64 (TT-Fluid runs fp32). Measured on one QuietBox 2 board, the second assumed equal. The CPU server's host has unbalanced memory (10 of 12 channels on one socket), so a fully populated server may be up to about 1.2x faster and every ratio shrinks accordingly. Preparation (about 8 minutes,
repeated after any change to the mesh or dictionaries) is being made faster. Method and all results:
[docs/performance.md](docs/performance.md).

## Quickstart

Linux x86-64, Python 3.10+. A C++17 compiler with OpenMP (`g++`) is recommended: it makes lowering of large cases much faster. Without a card, `pip install -e .` is enough for the emulator and test suite.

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
65 M-cell `occDrivAer` drag grade is in [docs/accuracy.md](docs/accuracy.md). For small cases a CPU server is cheaper: on the 12,225-cell `pitzDaily` tutorial a 32-core EPYC
server costs less than a third as much per case as a Galaxy with its host ([details](docs/performance.md#a-small-case-the-pitzdaily-tutorial)).

Any unsupported dictionary entry stops the run immediately with the exact file, key, and value, so no key is silently
ignored. See [docs/capabilities.md](docs/capabilities.md) for the supported solvers,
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
| [Performance](docs/performance.md) | QuietBox 2 and Galaxy against CPU and GPU servers: method, cost formula, caveats, reproduction |
| [Accuracy](docs/accuracy.md) | fp64 OpenFOAM v2412 parity across every solver, turbulence model, and benchmark |
| [Coverage](docs/coverage.md) | every unmodified OpenFOAM tutorial and HPC-size case we ran, with clock and accuracy grade |
| [Capabilities](docs/capabilities.md) | supported solvers, schemes, boundary conditions, `fvOptions`, and fp32 notes |
| [Architecture](docs/architecture.md) | ELL layout, resident register machine, NoC/Ethernet halos, multi-chip lowering |
| [FAQ](docs/faq.md) | fp32 trade-offs, hardware sizing, emulator vs device, citation |
| [AGENTS.md](AGENTS.md) / [SKILL.md](skills/tt-fluid/SKILL.md) | JSON contract, deterministic exit codes, autonomous agent workflow |

## Roadmap

- Raise Galaxy throughput past the fastest 8x H100 setup we measured, and take the final field write off the critical
  path.
- Make the one-time preparation of a new case faster and reusable across runs.
- Close the first-iteration `kOmegaSST` gap on `pitzDaily`.
- Broaden device coverage for remaining OpenFOAM boundary conditions.

## Repository layout

| path | what |
|---|---|
| `ttfluid/` | package: `solver` (numpy reference), `resident` (program, partition, lowering, emulator), `lower` (large-case images), `device` (runner and kernels), `cli.py`, `ux.py`, `ax.py` |
| `cases/` | `pitzDaily`, `damBreak`, `cavity` ready to run, `occDrivAer` build scripts |
| `tests/` | CPU tests against OpenFOAM v2412 references and CLI/AX end-to-end tests |
| `bench/` | `per_dollar.py`, `cdgrade.py`, `tutorials.py`, and GPU baseline scripts under `bench/nvidia/` |
| `results/` | raw device logs, per-iteration histories, and OpenFOAM references behind every number above |
| `docs/` | guides, accuracy evidence, performance methodology, architecture, and figures |
| `skills/` | portable agent skill (`skills/tt-fluid/SKILL.md`) |

## Citation

If you use tt-fluid, please cite it using the metadata in [CITATION.cff](CITATION.cff).

## Related work

[OpenFOAM-TT](https://github.com/daisytuner/OpenFOAM-TT) by Daisytuner is an earlier project running OpenFOAM on Tenstorrent
hardware.

## Acknowledgements

TT-Fluid builds on OpenFOAM and its community: the solvers it reimplements, the tutorial cases and the reference
results it is tested against. Thanks to the OpenFOAM HPC Technical Committee for its benchmark suite: Roberto Da Vià
(ENEA) and Raffaele Ponzini (CINECA) for `HPC_motorbike`, and Upstream CFD, Huawei and Wikki for `occDrivAer`. Thanks to the SPUMA (CINECA) and brae teams for the open GPU solvers we compare against, and to Tenstorrent
for tt-metal and ttnn.

## License

GPL-3.0-or-later ([LICENSE](LICENSE)). The OpenFOAM tutorial cases, case dictionaries and reference results under `cases/` and
`tests/data/` come from OpenFOAM (OpenCFD Ltd, GPL-3.0-or-later), and a few solver functions are translated from
OpenFOAM's source and keep its copyright; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for every third-party
file and function and its license. This offering is not approved or endorsed by OpenCFD Limited, producer and
distributor of the OpenFOAM software via www.openfoam.com, and owner of the OPENFOAM and OpenCFD trade marks. It is
also not affiliated with or endorsed by the OpenFOAM Foundation. Development history before v0.1.0 lives in a private
repository; this repository starts from a curated snapshot.

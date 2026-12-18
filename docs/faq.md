# FAQ

**Is this OpenFOAM?**
No. tt-fluid is an independent implementation of simpleFoam's algorithm and discretisation, written in Python (numpy)
for the reference and compiled to Tenstorrent kernels for the run. It reads and writes OpenFOAM case directories and is
tested against OpenFOAM v2412 results, so OpenFOAM stays your mesher and post-processor. OpenFOAM is a trademark of
OpenCFD Ltd; this project is not affiliated with or endorsed by OpenCFD.

**Which solvers and models are supported?**
Steady incompressible SIMPLE/SIMPLEC (`simpleFoam`) on the device, with `kOmegaSST`, `kEpsilon`, `realizableKE`,
`SpalartAllmaras` or laminar flow; transient `icoFoam`, `pisoFoam` and `pimpleFoam` (including LES `WALE`, `Smagorinsky`,
`kEqn`, `dynamicKEqn`, and `SA-DDES`/`SST-DDES`); two-phase free-surface VOF (`interFoam`); steady compressible
`rhoSimpleFoam` and transient `rhoPimpleFoam` for a perfect gas with `kOmegaSST`, `kEpsilon`, `kEqn` or laminar flow;
and `buoyantSimpleFoam` and `buoyantPimpleFoam` for buoyant heat transfer. See [capabilities.md](capabilities.md) for
details and boundary conditions.

**Do I need a Tenstorrent card to try it?**
No. `pip install -e .` lets you run `ttfluid validate` (zero-compute preflight) and `ttfluid check` (the device program
on a CPU emulator). The emulator is slow (about a second per pitzDaily iteration), runs the same instruction streams as
the chip, and follows it closely, not bit for bit (the chip approximates division and the elementary functions); see
[accuracy.md](accuracy.md).

**Can I drive tt-fluid from scripts or an AI agent?**
Yes. Every `ttfluid` subcommand supports `--json` (one JSON envelope on stdout, human logs on stderr) and deterministic
exit codes (`0` ok, `2` usage/case, `3` preflight/unsupported, `4` hardware/clock, `5` diverged/parity, `6` runtime).
Run `ttfluid schema --json` for live capability discovery, and see [AGENTS.md](../AGENTS.md) and
[skills/tt-fluid/SKILL.md](../skills/tt-fluid/SKILL.md).

**Why fp32? OpenFOAM runs in fp64.**
The chip's vector unit works in fp32. The QuietBox 2 headline build additionally stores eligible streamed DRAM constants in bfloat16 and widens them to fp32 on load; the Galaxy build is fp32 throughout. On `HPC_motorbike Small`, the mean drag coefficient over nine runs on the Galaxy
build is 7.7 counts (0.00077) below OpenFOAM's fp64 result, inside the 12.5-count band, and the single-draw QuietBox 2
headline build is 11.6 counts below OpenFOAM's, inside the 17.8-count band; nine GPU runs in OpenFOAM's mixed precision
(SPUMA SPDP) pool to +8.4 counts ([accuracy.md](accuracy.md)). Mixed-precision OpenFOAM (SPDP) on GPUs makes the same trade.

**Is a single H100 faster than a QuietBox 2?**
Yes, slightly per case. One H100 SXM running `brae` finishes one 8.66 M-cell case in 277 s cold including mesh read and the final write (151 s in the
solver); one p300c board of a QuietBox 2 takes 289 s on a prepared case, also with the final write (binary on the QuietBox 2, ASCII on `brae`). A QuietBox 2 costs $9,999 with its
host, an 8-GPU H100 server $247,500, and per case the QuietBox 2 costs $0.051 prepared on one board ($0.025 projected with both boards busy; $0.073 on a first run including one-time lowering) against $0.0685 on the fastest tuned GPU setup we measured. That $0.0685 is a cold run including mesh read and ASCII write; `brae`'s solver loop alone costs $0.0509 per case, the like-for-like figure for the prepared, binary-write QuietBox 2 numbers.
The calculation and its caveats are in [performance.md](performance.md).

**How does it compare with Ansys Fluent or STAR-CCM+?**
We make no speed claim against commercial solvers. They are different solvers, and their licences restrict publishing
benchmarks. Our comparisons are against OpenFOAM itself on CPUs and against open-source GPU builds of OpenFOAM.

**How do I know the numbers are real?**
The `HPC_motorbike Small` scoreboard comes out of `bench/per_dollar.py` run on files in `results/`: the raw device logs with
clocks, the GPU runs with their per-second power and clock samples, and the OpenFOAM reference. Run them and check.
`results/` holds GPU logs for `HPC_motorbike Small` only. The GPU times behind every other per-$ ratio in the multi-solver table (`Medium`, `cavity3D`, `kEpsilon`, `diffuser3M`, `conicalDiffuser`, `damBreak`, NACA, `SA-DDES`) are not in this release, and neither are the `occDrivAer` 65 M-cell numbers. The table header in [coverage.md](coverage.md) says so.

**Can I run on a Wormhole n150/n300 or a Galaxy?**
Use `--arch wh`. `--chips` 4 to 32 map to the 2x2 to 4x8 meshes of multi-card systems and Galaxies. This release was
verified on a Blackhole p300 and a Blackhole Galaxy. The same device program ran on Wormhole Galaxy and Blackhole p150 systems during
development, but those runs are not part of this release's results.

**How big a case can I run?**
Up to 50k cells per chip stay in SRAM under `--profile auto` (the default). Larger cases automatically switch to
DRAM-streamed AMG (`--profile dram-amg`; see the [tutorial](tutorial.md)). The 8.66 M-cell motorbike runs on two chips,
and the 65.33 M-cell `occDrivAer` mesh runs across all 32 chips of one Blackhole Galaxy. Parallel lowering (`--workers`)
cuts lowering time and host memory on multi-chip runs.

**Why does a 2-chip run give slightly different residuals than a 1-chip run?**
fp32 addition is not associative, and a different partition sums in a different order. On healthy hardware each partition
gives the same answer every time (`bench/galaxy/run_galaxy_k2.sh` verifies cross-group digests automatically to catch
any outlier chip slot; see [accuracy.md](accuracy.md)).

**What happened to the development history?**
It lives in a private repository. This repository starts from a curated snapshot at v0.1.0.

**How do I cite it?**
See [CITATION.cff](../CITATION.cff).

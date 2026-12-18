# Tutorial: from pitzDaily to HPC_motorbike

Part 1 runs OpenFOAM's pitzDaily tutorial to convergence on one chip and compares it with the emulator. Part 2 is the
recipe behind the cost table in the README: an 8.66 M-cell motorbike on a QuietBox 2.

## Part 1: pitzDaily

pitzDaily is a backward-facing step: air enters at 10 m/s on the left, separates at the step and reattaches
downstream. The shipped case is OpenFOAM v2412's tutorial with the turbulence model set to kOmegaSST (the tutorial selects
kEpsilon), and with the 12,225-cell blockMesh mesh included.

### Run to convergence

`system/fvSolution` asks simpleFoam to stop when the initial residuals fall below `residualControl` (p 1e-2, U, k and
omega 1e-3). The device evaluates the same test after every iteration, so give it an upper bound and let it stop:

```bash
ttfluid run cases/pitzDaily -n 1000 --chips 1 --write out/pitzDaily
```

The emulator checks the first 3 iterations (about 5 s on one CPU core), then the device runs. The last
line of the output is the result row, also appended to `ttfluid_runs.jsonl`. `rows` is the number of iterations run before residualControl stopped it.
`vs_emu` compares the device with the emulator; it is small but not 0 (see [accuracy.md](accuracy.md)).

On one p300 chip the device stopped at iteration 394 (OpenFOAM v2412: 381). Its fields differ from OpenFOAM's at its stop by at most 0.63 % (U) and 2.4 % (p) of each field's largest value, about the spread between OpenFOAM's own stop and its 2000-iteration state ([accuracy.md](accuracy.md#2a-converged-pitzdaily-against-openfoam)).

Without a card, run the same thing on the emulator alone:

```bash
ttfluid check cases/pitzDaily -n 1000
```

On a CPU the emulator takes a few minutes and stops at iteration 394, the same stop as the device
([accuracy.md](accuracy.md#2a-converged-pitzdaily-against-openfoam)).

### Look at the result

`out/pitzDaily` is a normal OpenFOAM case with the converged fields in `out/pitzDaily/<N>/` and an auto-created
`out/pitzDaily/pitzDaily.foam` stub for ParaView:

```bash
ttfluid inspect out/pitzDaily                         # mesh, time dirs, fields, forces
ttfluid status out/pitzDaily                          # receipt summary, residuals, verdict
paraview out/pitzDaily/pitzDaily.foam                 # or: foamToVTK -case out/pitzDaily -latestTime
postProcess -case out/pitzDaily -func 'components(U)' -latestTime
```

On a headless server, render with `pvbatch` from ParaView's EGL build (for example
`ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64`). The osmesa builds of 5.12 and 5.13 crash on Ubuntu 24.04 because
their bundled OSMesa clashes with the system Mesa. A minimal container also needs `apt install libegl1 libopengl0`.

Running OpenFOAM's own `simpleFoam` on `cases/pitzDaily` gives the reference to compare against. Expect differences at
the level of fp32 arithmetic and solver tolerances: OpenFOAM's own GAMG and PCG runs of this case differ from each other
by about 0.7 % in U at convergence.

### One chip or two

```bash
ttfluid run cases/pitzDaily -n 1000 --chips 2
```

On a p300 board this splits the cells over both chips and exchanges halos over the board's Ethernet link. The answer
differs from the one-chip run in the low bits, because fp32 sums are taken in a different order (see
[accuracy.md](accuracy.md)).

### Several small cases on one chip

A 12,000 cell case does not need a whole chip. `--cores N` lowers the case for N cores, and `--pack J` runs J copies
at once, each on its own block of N cores:

```bash
ttfluid run cases/pitzDaily -n 1000 --arch bh12 --chips 1 --write out/pitz -- --cores 6 --pack 20
```

Every copy has its own state, its own row in the result file and its own written case (`out/pitz.c0` to
`out/pitz.c19`). On a Galaxy Blackhole chip, twenty copies of OpenFOAM's k-epsilon pitzDaily on 6 cores each take
7.2 s to their convergence stop, the same as one copy alone on 6 cores, and every copy ends in the same state as that
single run. The copies are the same case for now, and a core has to hold about 2,000 cells or fewer: pitzDaily on
4 cores is refused.

## Part 2: HPC_motorbike Small on a QuietBox 2

This is the largest case in the README's cost table. It needs a host with about 60 GB of free RAM for the one-time lowering
and a QuietBox 2, or any machine with p300 boards, for the run. The manual `run_mesh` recipe below is the earlier
QuietBox 2 run (`glx7c`); its exact flags are in `results/tenstorrent/quietbox2-p300x4/qb2a_runs.jsonl`. The current Galaxy
numbers in the README come from `ttfluid run --chips 2 -n 800 --no-check` (see `bench/galaxy/run_galaxy_k2.sh`; the resolved flags
are in `results/tenstorrent/galaxy-blackhole/k2main.status`).
Part 2 was not re-run from a clean clone: it needs the big-memory host and about an hour. If a step does not work as
written, please open an issue.

### 1. Get the case

The case is `incompressible/simpleFoam/HPC_motorbike/Small` of the OpenFOAM HPC Technical Committee
([develop.openfoam.com/committees/hpc](https://develop.openfoam.com/committees/hpc)). Mesh it with its own scripts
(blockMesh, snappyHexMesh) in OpenFOAM v2412, then initialise with `potentialFoam -writephi`. You now have
`constant/polyMesh`, `0/` and the potentialFoam fields.

### 2. Lower once, write per-chip images

```bash
FLAGS="--arch bh --mesh 1,2 --layout rcb --wplace 3 --gw 1 --nsh 1 --page 32 --nwin 2560 --tabstream --lsched --phase \
  --sliced --fuse --cse 4 --gbatch 1 --hlate 1 --strips --tsort 1 --l1 3 --l1-bytes 1461760 --lsplit 1 --tabdense 530 \
  --span 3 --span-homes 1 --pseg 4 --dedup 2 --tdefer 1 --deadpass 1 --kfold 1 --gcache 4 \
  --amg --amg-kind matched --amg-stack --amg-chunk 3 \
  --amg-shape agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35 \
  --forces motorbike/system/controlDict:forceCoeffsAll"
PYTHONHASHSEED=0 python -m ttfluid.device.run_mesh case 800 --case motorbike $FLAGS --images img_k2
```

This traces one SIMPLE iteration of the full case, partitions it over the two chips of one board, schedules and encodes
it, and writes one image per chip. It runs on the CPU only and takes about half an hour. It refuses to start if the
write would leave the disk with less than 200 GB free (`--min-free-gb`). `PYTHONHASHSEED=0` fixes the order of the
reductions, so two lowerings give the same images.

If you lower the same case again with other flags or after a code change, add `--cache DIR` and set `PYTHONHASHSEED`
to a fixed value. The case read, the traced program and the partition are kept in DIR and read back when nothing they
depend on has changed. The images are byte for byte the ones an uncached lowering writes. `--stages FILE` records the
seconds and peak memory of every stage of the lowering. A traced Small case is 16 to 18 GB in the cache, one entry per
set of trace flags, so give a shared cache a budget: `--cache-keep-gb N` drops the least recently used entries after a
store until DIR holds at most N GB, and leaves alone any entry a running lowering has open.

A lowering can be refused at its very end: the per-core buffers do not fit `--l1-bytes`, or the image does not fit the
disk. `--preflight` runs the lowering up to that point, writes nothing and exits 0 when the line would lower. With
`--cache` the sizes a line came to are kept, so a second attempt at a refused line stops in its first seconds, and so
does a lowering whose peak memory the host no longer has.

The pressure solve is CG preconditioned by an aggregation multigrid (`--amg --amg-kind matched --amg-stack`). Four
matching passes pair cells into aggregates of up to 16 (`agg=4`), level by level inside each chip, and one V-cycle
with Chebyshev smoothing runs per CG iteration. `--amg-shape` sets the smoothers and the weight of the coarse
correction, and `--amg-chunk 3` bounds a stacked coarse operator's chunk at three tiles, so that its products fit the
core's working tile. On this case the pressure solve takes 11.2 s of the first 100 iterations against 28.1 s with
Jacobi-preconditioned CG, the default when `--amg` is not given, and the whole run is 1.44 times faster on the device
(51.6 s against 74.1 s, both without the four assembly options named below). Multigrid changes the iterates, so the state is not bit for bit the one of the Jacobi line;
its drag is graded on its own runs in [accuracy.md](accuracy.md). Smoothed aggregation (`--amg-kind sa`, the kind
`--amg` alone selects) measured slower than Jacobi on Blackhole.

The other options move data, not values. `--tabdense 530` stores the larger gather maps as dense index tables. `--span
3` gives a gather from a vector that lives in DRAM a copy in L1 memory to read, `--span-homes 1` lets two vectors that
are never live together share a slot, `--pseg 4` makes a split gather one patched page of the stream it reads and
`--gbatch 1` groups gathers by their source. `--lsplit 1` moves a vector out of L1 for the duration of a solver loop
that does not use it, and `--cse 4` computes an interpolation or a gradient of a field once when several terms ask for
it. `--dedup 2` reads a DRAM page once when several operations of a fused run use it and keeps it in an L1 tile that is
free at that point, `--wplace 3` ranks the vectors for L1 by how often their bytes are read, solver loops counted
by their passes, `--tdefer 1` moves short vector blocks behind the full-width ones so that they do not cut a fused
run, and `--page 32` is the code ring those programs need. These
four take the first 100 iterations from 49.4 s to 43.2 s on the same build and end on the same state (legs `MG5c` and
`S5`). `--deadpass 1` skips the tile passes of a core that cannot change a live value there, and `--kfold 1` does
not stream a constant page that holds one value in every lane: the kernel fills it from a three-entry palette. Each
keeps a table in one L1 tile per core, so `--gcache 4` leaves them two of the six gather cache slots. The two take
the 43.2 s to 40.5 s, again on the same state (legs `L6c` and `L6`). [architecture.md](architecture.md) describes the
options. The first 100 iterations took 161 s on the device with
v0.1.0's line and 108 s with the line this tutorial gave before; the raw logs of all these legs are in
`results/tenstorrent/galaxy-blackhole-pair/`.

### 3. Starting state from potentialFoam

```bash
python -m ttfluid.lower.of_state img_k2 motorbike motorbike/0 state0.npz
```

### 4. Run on the device

```bash
export TT_VISIBLE_DEVICES=0,1
export TT_MESH_GRAPH_DESC_PATH=$(python -c "import ttnn, pathlib; print(pathlib.Path(ttnn.__file__).parent / \
  'tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto')")
python -m ttfluid.device.run_mesh case 800 --case motorbike $FLAGS --from-images img_k2 --state-in state0.npz \
  --noemu --runs 1 --links 0 --rlink 1 --dshare 13,13,13,12,13 --out motorbike.jsonl
```

On two Blackhole chips at 1350 MHz the first 100 iterations take 40.5 s of device time (measured on two chips of a
Blackhole Galaxy). All 800 took 335 s of process wall on one board of a QuietBox 2 with the earlier `glx7c` build;
see [performance.md](performance.md) for current timings. The second board takes a second case (`TT_VISIBLE_DEVICES=2,3`); both at once have not been timed.
The run chooses `--bpatch` from counts stored in the images.
`--dshare 13,13,13,12,13` spreads the dense gathers over all five processors of a core; without it the run uses four
(the current QuietBox 2 headline build in [performance.md](performance.md) uses `--dshare 13,13,13,13,12` with the
additional multigrid flags listed there).
It prints each choice.

`--forces` evaluates the case's `forceCoeffs` function object on the state each iteration starts from and stores Cd
and Cl in the history, which is saved with the final state in `motorbike_case_1x2_state.npz`.

### 5. Grade and price it

```bash
python3 bench/cdgrade.py --run motorbike_case_1x2_state.npz:0
python3 bench/per_dollar.py
```

`cdgrade.py` compares the mean drag over iterations 201-799 with OpenFOAM v2412 in fp64 (`results/openfoam/`, a CPU run
of the same case from the same potentialFoam start) and exits 0 on a pass. [accuracy.md](accuracy.md) explains the
windowed comparison, and [performance.md](performance.md) the cost model.

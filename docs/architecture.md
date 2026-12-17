# Architecture

tt-fluid has three layers. A numpy solver defines the discretisation, a register machine turns one SIMPLE iteration of
that solver into a program for every core, and a persistent device kernel runs the program. The CPU emulator of that
program is the bridge between the two worlds: it is checked against the numpy solver, and every device run is compared
with it.

```
OpenFOAM case
   │  ttfluid.solver.foamio      read polyMesh, 0/, constant/, system/ (fvSchemes, fvSolution, controlDict)
   v
ttfluid.solver.SimpleFoam        SIMPLE/SIMPLEC + turbulence model, numpy, fp64 or fp32
   │  ttfluid.resident.program   trace ONE outer iteration into a register-machine IR
   v
ttfluid.resident.machine         partition cells over chips and cores (RCB), schedule, lower to per-core MIR
   │  ttfluid.resident.encode    three uint32 instruction streams per core + constant tables
   ├─> ttfluid.resident.memu     CPU emulator: the reference of the device run (not bitwise)
   v
ttfluid.device.run_mesh          ttnn generic_op: kernels/vm_{brisc,ncrisc,compute}.cpp, one persistent program per core
   │                             loops over SIMPLE iterations on the device, stops on residualControl or the cap
   v
fields back to the host  ──>  OpenFOAM time directory (--write), per-iteration residual history (jsonl)
```

## The solver: one algorithm, two operator backends

`ttfluid/solver/simple.py` (SIMPLEC) and `ttfluid/solver/turbulence.py` (k-omega SST, k-epsilon, realizable k-epsilon,
Spalart-Allmaras) are written once against the operator interface in `ttfluid/solver/ops.py`: interpolate, flux, grad,
snGrad, surface integral, and the implicit `div`, `laplacian`, `Sp`, `SuSp`, which return a matrix with `relax`, `A`,
`H`, `H1`, `flux` and `solve`.

`FaceOps` implements the interface face by face, the way OpenFOAM's `fvMatrix` and `fvm`/`fvc` operators do
(`fvm.py`, `fvc.py`). It is the oracle, and the tests check it against OpenFOAM v2412.

`EllOps` implements the same interface in the layout the device runs (`ell.py`), in fp64 or fp32. Every operation is
one of four primitives:

| primitive | what it does | on the device |
|---|---|---|
| gather | `x_ext[nbr]`: the value on the other side of each face of each cell | data-movement core, from its own SRAM or a halo buffer |
| per-slot arithmetic | interpolation, fluxes, coefficient assembly, upwinding, limiters | SFPU, fp32 |
| row sum | sum over a cell's faces | SFPU |
| dot / norm | Krylov reductions, residual norms | SFPU plus a cross-core and cross-chip reduction |

### The cell-centric ELL layout

Each cell row holds one slot per face. A slot stores the index of the value across the face, the face's area vector
oriented outward from this cell, the interpolation weight, the non-orthogonal delta coefficient and the correction
vector. Interior faces appear in both adjacent rows. Boundary faces point at ghost entries that hold the patch face
values, so `x_ext = [cell values ; boundary face values]`, and a boundary condition only ever writes ghost entries and
per-slot coefficients.

- No scatter. A face loop adds each face result into two cells, which on a many-core machine means atomics or
  colouring. Here each row sums only its own slots.
- One irregular access pattern for the whole solver. Gradients, convection and diffusion assembly, the SpMV of every
  Krylov iteration and the face fluxes all gather through the same `nbr` table, so one gather path and one halo
  exchange serve everything.
- Conservation is exact. Both copies of an interior face flux use the same operands in the same order and differ only
  in the sign of the area vector, so the sum over cells telescopes as it does in OpenFOAM.
- The redundant arithmetic on interior faces is cheap SFPU work. What costs time is moving bytes, and the gather is
  needed either way.

## The resident machine

`ttfluid.resident.program.build` runs one outer iteration of `SimpleFoam` with `EllOps` on a tracer instead of numpy
arrays and records every vector operation as an instruction on named registers (cell vectors, face-slot vectors,
scalars). Linear solves become loops with device-side convergence tests, so the number of Krylov iterations is decided
on the chip exactly as OpenFOAM's `tolerance` and `relTol` would decide it.

`ttfluid.resident.machine.Machine` then:

1. partitions the cells over chips and cores with recursive coordinate bisection (`--layout rcb`), about 110 cores per
   Blackhole chip; each cut goes along the axis that cuts the fewest mesh faces, which keeps thin refinement layers
   from being sliced into parts that are almost all halo (3.3x less worst-core halo on the coarse occDrivAer);
2. turns every gather into local reads plus halo receives, and every reduction into a per-core partial sum followed by
   a tree over cores and chips;
3. schedules the instructions (`--lsched`, `--phase`), fuses chains of element-wise work (`--fuse`, `--cse`), and
   allocates SRAM. Small cases keep every vector in SRAM. Large cases home vectors in DRAM and stream them through SRAM
   pages (`--tabstream`, `--page`, `--nwin`).

On a large case most of a core's time goes into gathers: every neighbour value of every cell passes through a map
table. Two lowering options make a gathered value cheaper without changing a value or the order of a sum, so the state
stays bit-identical. Both are off by default.

- `--tabdense N` stores a map whose window and residue read one SRAM vector a second time as a dense table, one 16-bit
  source index per lane, on every core where it has at least N residue entries per tile. The kernels gather such a tile
  with eight loads followed by eight stores: 6.4 cycles a value on Blackhole, against 12.1 for the residue entry by
  entry (`ttfluid.tools.gbench` measures both on a chip).
- `--span 1` gives a gather whose source vector is homed in DRAM an SRAM copy of that vector to read. The copy lives
  in the span, one reserved slot of T tiles, and is filled by a streamed copy unless the span already holds the
  vector. The gather is then served by the dense tables, with no window read and no gather-cache miss. `--span 2`
  also turns such a gather into a single reader page when its destination is in SRAM. `--span 3` drops the extra slot
  and shares colour 0 with the Krylov loops: copies are inserted only outside innermost loops and coloured first into
  colour 0, leaving all colours free inside the Krylov loops.

Two more options, also value-preserving and off by default, keep work out of DRAM. `--lsplit 1` parks a vector that
holds an SRAM slot across a solver loop that does not use it in DRAM for the duration of the loop, so the loop's own
vectors get the slot. `--lsplit 2` does the same for the solution of the solve, which the loop touches once a pass.
`--cse 2` recognises gathers whose index arrays have the same content, so an interpolation or a gradient that several
callers ask for is computed and gathered once.

Three options cut the DRAM pages the assembly reads, again without changing a value. `--dedup 2` reads a DRAM page
once when several operations of a fused run use it, and keeps it in an L1 tile that is free at that point. `--wplace
3` gives the L1 slots to the vectors whose bytes are read most often, with a solver loop counted by its passes.
`--tdefer 1` moves short vector blocks behind the full-width ones so that they do not cut a fused run. The programs
they produce need the larger code ring of `--page 32`. On HPC_motorbike Small on two Blackhole chips the four take the
first 100 iterations of the multigrid line from 49.4 s to 43.2 s of device time and end on the same state (legs `MG5c`
and `S5` in `results/tenstorrent/galaxy-blackhole-pair/`).

The fields a run never changes (geometry, coefficients, masks) are DRAM constants, streamed like any DRAM-homed vector.
Many of their 4 KB pages hold one value in every lane: zero where a stencil slot has no neighbour, one or a half
elsewhere. `--kfold 1` never streams such a page. Each core gets a fold table in one SRAM tile: a 2-bit code per
constant page and a palette of the three uniform values that cover the most pages on that core. The reader sends
nothing for a coded page and the compute kernel fills the register from the palette, the same bits the page holds,
emitting the table check only on constants that have at least one coded page. Off by default; the state stays
bit-identical.

`--deadpass 1` skips whole tile-passes that cannot change any live state on a given core. It splits `cell_mask` loops
into full leading tiles (with the mask load and `where` removed) and the masked tail tile, and packs a per-core
live-tile bitmap into one reserved SRAM tile that compute (`C_TBEGM`), NCRISC (`N_STREAM`), and BRISC (`B_SINK`) read
together to jump over dead tiles. Under `--tabdense`, split-gather shifted loads that a dense gather overwrites on every
core are omitted as well. Off by default; the state stays bit-identical.

`--usolve jacobi3` solves the three momentum components with OpenFOAM's `smoothSolver` instead of BiCGStab: Jacobi
sweeps on all three right-hand sides at once. The components share one read of the off-diagonal matrix, one gather
table stream and one cross-core reduction per test, and only the three solution vectors live across a sweep, so the
loop runs out of L1. `--tsolve jacobi` does the same for k and omega, one right-hand side each. A solve leaves on
the true residual, tested every `--ucad` sweeps; `--uomega` is the relaxation weight (1.0, undamped). On
HPC_motorbike Small on two Blackhole chips a sweep of one component costs 0.93 ms against 2.39 ms for a BiCGStab
iteration, and the solve needs 1.8 times as many. The iterates differ from BiCGStab's, so a run does not end
on the same bits and is graded on its own drag ([accuracy.md](accuracy.md)). `bicgstab3` and `mr3` (three
right-hand sides in BiCGStab and in minimal residual) are there for comparison; `bicgstab3` is bit-identical to the
default. Images lowered for `jacobi3` on the multigrid line use `--l1 2 --lsplit 2`.

Without `--amg-global` the coarse levels of the multigrid stay inside a chip: only the finest level exchanges halo
values between chips, so the pressure solve needs more CG iterations as the chip count grows. `--amg-global` at
lowering couples the coarse levels across all chips; their halo exchanges cross the chip gateways like those of the
finest level. It matters from eight chips up, where the
per-chip hierarchy costs about 40 % more pressure iterations on HPC_motorbike Small. The iterates change, so a run
is graded on its own drag. Off by default.

On HPC_motorbike Small on two Blackhole chips the two together take the first 100 iterations of the multigrid line
from 43.2 s to 40.5 s of device time (legs `L6c` and `L6`). Their two tables need L1 memory the gather cache had, so
that line is lowered with `--gcache 4`.

`ttfluid.resident.encode` packs the result into three uint32 streams per core, one for each kernel:

- `vm_brisc.cpp` (BRISC) loads the core's arena and code, then runs the B stream: signals and waits, halo pushes with
  receiver credits, the all-to-all reduction of per-core partial sums, DRAM constant fetches and the residual history.
- `vm_ncrisc.cpp` (NCRISC) runs the N stream: gathers from the per-core map tables (own cells, halo slots, zeros),
  halo credits back to the senders, and the pages that stream DRAM-homed vectors into SRAM.
- `vm_compute.cpp` (the three TRISCs) decode the C stream together: unpack, SFPU arithmetic in fp32, pack.

The kernels are interpreters. A case changes only a few compile-time constants, and ttnn caches the build. Every wait
in them is bounded: a core that gives up records where and why, raises an abort flag that every other core checks, and
the program still reaches its end, so a bad program returns a diagnosis instead of a hung chip.

`ttfluid.resident.memu.MachineEmu` interprets the same streams on the CPU with the same fp32 rounding, in the same
order. A device run without `--no-check` first emulates the first 3 iterations, compares the device's rows with them and
records the largest difference (`vs_emu` in the result row, the `check:` line of the summary). `run_mesh --emu-rows 0`
emulates the whole run and also compares the final state. The test suite runs the emulator on pitzDaily on one and two chips.

### Time stepping

For icoFoam, pisoFoam and pimpleFoam the traced unit is one time step of `PimpleFoam` (`ttfluid/solver/pimple.py`),
which shares its assembly and its pressure corrector with `SimpleFoam`. The time loop stays on the device like the
SIMPLE loop. With the Euler scheme a step adds no state: the old velocity and flux are the step's own inputs, kept
live until the last corrector. The backward scheme keeps one more time level as state: three cell vectors for the
velocity, one vector per face slot for the flux, and one each for k and omega with k-omega SST. On the cavity with
1,000,000 cells (icoFoam, one chip) that is 9 more vectors in DRAM, 104 instead of 95, about 36 MB, and no more L1:
both programs use the same 183 tiles per core.

## Chips, boards and meshes

`--chips K` maps to a ttnn mesh: 1 = `1,1`, 2 = `1,2` (a p300 board), 4 = `2,2`, 8 = `2,4`, 32 = `4,8` (a Galaxy).
Halos and reductions between chips use the Ethernet fabric (`FABRIC_1D`) through gateway cores (`--gw`). On a p300
board `ttfluid run` picks the matching mesh graph descriptor shipped with ttnn (`p150_...` for one chip, `p300_...`
for both); set `TT_MESH_GRAPH_DESC_PATH` yourself to override.

On a Blackhole Galaxy `--chips 2` and `4` run on a block of neighbouring chips. A tray of 8 chips is wired as a
4x2 ladder (chips 0-1-2-3 over 4-5-6-7, as `TT_VISIBLE_DEVICES` numbers them) and neighbours share two Ethernet
channels. `ttfluid run` writes the block's mesh graph descriptor itself and takes chips `0,1` or `0,1,4,5`. For
another block set `TT_VISIBLE_DEVICES` to its chips, for example `2,3,6,7`. Blocks are independent, so a Galaxy runs
one case per block side by side.

## Large cases

A case of millions of cells is lowered once on the host and written as per-chip images (`ttfluid/lower/image.py`), so
the device run never holds the whole program in memory and reads only its chips' bytes:

1. `run_mesh case N ... --images DIR` lowers and writes the images, then exits. Pass `--workers N` (for example
   `--workers 8`) to lower cores and write per-chip images in parallel while keeping peak host RAM bounded. On
   `HPC_motorbike Small` (8.66 M cells, 2 chips), `--workers 8` cuts lowering wall from 42.5 min to 12.2 min (3.49x)
   with bit-identical image digests. On `occDrivAer 65.33 M` (65,334,765 cells, 32 chips, `4x8`), `--workers 8` lowers
   all 3,520 cores in 51.4 GiB peak host RAM (51 GB of per-chip images written in 150 s).
2. `lower/of_state.py` turns an OpenFOAM time directory (for example the potentialFoam result) into a starting state.
3. `run_mesh case N ... --from-images DIR --state-in STATE.npz` runs on the device. The launch reads only the bytes
   the images store: four fifths of a Small image are zero pages, and they never reach host memory. Constants and
   homes are staged in bounded chunks and cleared on the device. HPC_motorbike Small takes about 3.7 GB of host RAM
   per run on two chips and 3.9 GB on four, so eight four-chip cases share a Galaxy host in roughly 31 GB. On
   `occDrivAer 65.33 M` across all 32 chips of a Blackhole Galaxy (`4x8 --block2d --blocks --amg-global --red2-joint 1`),
   1,000 SIMPLE iterations take 227.3 s of device time (285.1 s process wall, 24.4 GiB host RSS, $0.508 device /
   $0.637 process at $8.0383/h, 79.6 % weak-scaling efficiency against Small k2).

`lower/prep.py` and `lower/spmd.py` are legacy multi-process scripts superseded by `--workers N` in `run_mesh.py`.

## Precision

The device works in fp32 on the SFPU. The matrix engine reads operands at reduced precision and is not used for solver
arithmetic. Reductions are summed per core and then over a fixed tree, so a run is deterministic for a given partition.
A different partition changes the order of fp32 sums and therefore the low bits of the result. See
[accuracy.md](accuracy.md).

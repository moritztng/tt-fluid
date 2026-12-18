# Performance methodology

The question this page answers is narrow: **how fast is one HPC_motorbike Small case on each system, and what does it cost**, when
each system runs the same physics from the same start and is graded against the same OpenFOAM reference? Everything
below is computed by `bench/per_dollar.py` from the files in `results/`.

## Headline: against a 192-core CPU server

Most OpenFOAM users run on CPUs, so the README compares against a two-socket EPYC 9654 server (192 cores) running
OpenFOAM v2412 in fp64 on every core. Both sides run the same case for 800 iterations from the same `potentialFoam`
field, up to the final fields on disk. The CPU is timed at its best: from its first iteration, so reading the mesh,
starting MPI and setting up the solver are free. The Tenstorrent side is timed from process start, so loading the
lowered image counts against it (`python3 bench/per_dollar.py`, table "Headline: QuietBox 2 against a 192-core CPU
server").

| `HPC_motorbike Small`, one case | QuietBox 2 | Blackhole Galaxy with host | 2x EPYC 9654 server |
|---|---|---|---|
| hardware used | one p300c board (2 of 4 chips), the whole box charged | 16 cases at once, 2 chips each | 192 MPI ranks, one per core |
| wall | 288.7 s (291.4, 288.1, 286.5) | 460.5 s for 16 cases (one batch) | 626.3 s (626.0, 626.7, 626.1) |
| the wall includes | process start, loading the lowered image, 800 iterations, writing the final fields (binary) | process start, loading the lowered image, 800 iterations, writing the final fields (ASCII) | 800 iterations and writing the final fields (binary), first `Time =` line to `End` |
| once per new case, outside the wall | lowering on the host, 128 s | lowering on the host, 593 s | `decomposePar`, 80 s |
| capex | $9,999 (host included) | $185,947 ($160,000 plus a $25,947 host) | $25,800 |
| wall kW charged | 1.30 (system rating) | 10.00 (rating; supplies read 8.01 kW with final write, 8.38 kW compute-only) | 0.87 (2x 360 W TDP plus 0.15 kW platform; rated, not measured) |
| $/case | 0.0508 (one board busy); 0.0254 with both boards busy, projected | 0.0722 | 0.2003 |
| against the CPU server | one board: 2.17x faster, 3.94x lower cost per case; both boards, projected: 4.34x the cases per hour (24.9 against 5.75), 7.88x lower cost per case | 1.36x faster per case with 16 at once (125.1 cases per hour against 5.75), 2.78x lower cost per case | |

Notes on this table:

- **Why the CPU's process wall is not used.** The CPU's `mpirun` start to exit is 722.5 s (721.3, 722.3, 723.8), 96 s
  more than its loop. In our setup that start-up costs about the same whatever the mesh: a 1 M-cell cavity takes 88 to
  96 s of process wall for a 0.4 s loop (`cells.out`, `cav1M`). A well-configured cluster would not pay it, so the
  headline leaves it, the mesh read and the solver set-up out. With the process wall instead, the ratios would be
  2.50x one-board speed, 5.01x two-board throughput and 9.09x two-board cost.
- **Clock and accuracy.** All three QuietBox 2 runs ran at 1350 MHz AICLK (min 1343 MHz, zero busy samples below 1300 MHz) and spent 278.2 s on the device; the rest of
  the wall (8.3 to 13.1 s, mean 10.4 s) is host work: loading the image and writing the binary fields (509 MB of binary fields).
  The device writes `U`, `p`, `k`, `omega` and `nut` in binary; the CPU writes those and `phi` in binary.
  All three reps end on the same digest (`d34b9ca65e8e4d62`, commit `560606a`, merged in `cdb2797`, flags `--ptiles --narrow 1 --amg-global --amg-shape agg=3,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=8,ac=30,w=1.65,g=2,gf=2 --dshare 13,13,13,13,12`). Mean drag over iterations 201 to 799 is 11.6
  counts (0.27 %, inside 0.28 %) below OpenFOAM's fp64 mean, inside the 17.8-count single-draw band (this build currently has a single-draw grade; the 9-draw pooled grade of -7.7 counts belongs to the Galaxy `k2main` build `c305a9f` below); the compute and fields are fp32 (this build stores eligible streamed DRAM constants in bfloat16 and widens them to fp32 on load, `--narrow 1`) and the linear
  solvers differ (multigrid on the device, OpenFOAM's GAMG on the CPU)
  (`results/tenstorrent/quietbox2-p300x4/matched/qb2A_flx4/cdgrade.txt`).
- **How the 288.7 s was run.** It uses an explicit runner flag string (`-- --ptiles --narrow 1 --amg-global --amg-shape ... --dshare ...`, full text in the reproduce table below), not the defaults `ttfluid run` picks for the dram-amg profile. The 128 s lowering figure excludes the one-time compile of the native prep accelerator (`_prep_native.cpp`, needs `g++`).
- **A new case.** Lowering is the Tenstorrent equivalent of `decomposePar`, and it takes 128 s on the QuietBox 2
  host (Ryzen 7 9700X, 72.7 GiB peak, measured while other jobs loaded the host; default `--amg-kind matched` flags took 94 s and 39.9 GiB; `results/tenstorrent/quietbox2-p300x4/matched/prep_flx4/`) against 80 s on the CPU. Value-only changes (such as inlet velocity or patch values on an unchanged mesh) reuse the lowered image in 3.2 s (`stack_stkA_warm.time`); a new mesh or solver dictionary change re-lowers once. Converting the `potentialFoam` starting field to device order (`of_state`) also runs outside the wall. The staged chain measured 30 s for that step on this case (`results/tenstorrent/quietbox2-p300x4/matched/chain.status`, STEP0); adding 30 s moves the first run from 416.5 s to about 447 s, 1.58x speed and 2.87x cost. A first run including lowering takes 416.5 s against 706.3 s: 1.70x the CPU's speed and 3.08x lower cost per
  case (one board; two lowerings at once on the host are not measured). Repeat runs of an unchanged case (restarts,
  repeated benchmarks, the same case on several boards) get the prepared-case figures.
- **Both boards (the README's first row).** The QuietBox 2 runs above used one of its two boards and are charged the
  whole box. The second board (chips 2 and 3) was out of service on the day for a clock fault on one chip, so two cases
  at once on the current program were not timed. The both-boards figures assume the second board runs a second case
  in the same 288.7 s: 2 cases per 288.7 s against 1 per 626.3 s is 4.34x the cases per hour, and $0.0254 against
  $0.2003 is 7.88x lower cost per case. Evidence: on this same QuietBox 2, both boards ran one case each at once on
  2026-10-17 with an older program and finished within 0.7 % of each other (1301.3 and 1310.3 s, 1350 MHz,
  `results/tenstorrent/quietbox2-p300x4/vq3.status`); on the Galaxy, 16 two-chip pairs side by side each spend 318.0
  to 321.4 s on the device (48 runs, build `c305a9f`, `k2main_timing_lowering.status`) against 317.8 s for one pair
  alone on the QuietBox 2 (build `66b9ed8`). Not measured: the host side for two cases at once on the QuietBox 2's
  8-core host (the QuietBox 2 run writes 509 MB binary per case with 10.4 s total host overhead on one board; on the
  Galaxy's 32-core host, 16 cases writing ASCII took 460.5 s against 338.4 s without it). The
  figure is a projection until both boards are timed together.
- **Packing on the CPU.** The CPU runs one case on all 192 cores, 45,000 cells per core; packing several smaller rank
  counts (2x96, 4x48) and `renumberMesh` were not measured for this case. On the 1 M-cell cases we measured, packing
  was slower per case, though 1 M cells fits better in L3 cache than 8.7 M cells.
- **CPU price, clock and power.** $25,800 is a quoted Dell PowerEdge R7625 with two EPYC 9654 (2026-12-17); the run
  used a 345 GiB container on a server of this class, so the priced configuration is not the one timed. The CPU's clock
  was read 5 s into the run, not during the solve. Power is a rating on both sides, not a measurement; the QuietBox 2
  is charged its full 1.3 kW system rating while its two busy chips drew about 160 W. The timed host's two NUMA nodes hold 193 and 161 GB, consistent with 10 of 12 memory channels on the second socket; a fully populated server may run this memory-bound case up to about 1.2x faster.
- **CPU precision.** The CPU runs OpenFOAM's default double precision, the build users install. OpenFOAM's mixed SPDP build was not timed on the CPU (on DRAM-bandwidth-bound CPUs, halving field precision can give a larger speedup than the 1.07 to 1.08x we measured on GPUs).
- Computed by `python3 bench/per_dollar.py` (table "Headline: QuietBox 2 against a 192-core CPU server") from
  `results/openfoam/motorbike-small-epyc9654x2/`, `results/tenstorrent/quietbox2-p300x4/matched/` and
  `results/tenstorrent/galaxy-blackhole/k2main_write.status`.

## Against the fastest GPU setup

This section compares a Blackhole Galaxy with its host against the fastest GPU setup we measured: `brae` `ef66d0f` with
the GPU-tuned `fvSolution.spuma.mbs`, three cases per H100 under MPS (cell `AB4` in `results/nvidia/h100-ab-brae/`,
dictionary md5 recorded in every case directory), measured on one H100 and scaled to an 8-GPU server. Both sides are
counted the same way, on two bases (`python3 bench/per_dollar.py`, table "Headline: Galaxy with its host against the best GPU setup measured"):

| basis | Galaxy with host, 16 cases at once | 8x H100, 24 cases at once | Galaxy per $ | Galaxy throughput |
|---|---|---|---|---|
| solver time: the 800 iterations only (Galaxy device time, slowest of 48 cases; `brae`'s own clock, slowest of 3) | 321.4 s, 179.2 cases/h, $0.0504/case | 412.0 s, 209.7 cases/h, $0.0509/case | 1.01x | 0.85x |
| whole run: start to exit, final fields written as ASCII on both sides (`brae` writes ASCII whatever `writeFormat` says, see its NOTICE in `results/nvidia/rtx-pro-6000-dev/brae_solvers_excerpt.txt`; Galaxy: one batch) | 460.5 s, 125.1 cases/h, $0.0722/case | 555.3 s, 155.6 cases/h, $0.0685/case | 0.95x | 0.80x |

What each side includes:

- **Price and power.** The Galaxy is $185,947: its $160,000 list price plus a $25,947 host of the class it ran with
  (EPYC 9354P, HPE DL345 Gen11; host record in `results/tenstorrent/galaxy-blackhole/box35_host.txt`). It is charged its 10 kW rating; its supplies read 8.38 kW while busy, so the 1.6 kW
  between the two covers the host, whose power was not measured. The H100 server is $247,500, charged measured busy
  board power divided by 0.94 plus 0.15 kW of host per GPU.
- **Scaling.** The GPU column is one H100 multiplied by eight. A full 8x H100 server measured with the shipped
  dictionary took 741.3 s, 2 to 5 % longer than one H100 with the same dictionary (728.2 s at 1830 MHz, 707.4 s at
  1980 MHz), so the scaling favours the GPU.
- **Solver time.** `brae`'s clock starts after it has read the mesh and built its multigrid (it reads 1 to 2 s at the
  first iteration). The Galaxy device time starts after the case image is loaded. The per-case device times come from
  the run's JSON logs and are summarised in `results/tenstorrent/galaxy-blackhole/k2main_timing_lowering.status`; the
  48 per-case lines are in `results/tenstorrent/galaxy-blackhole/k2main_percase.tsv`. The raw JSON logs are not in this repository.
- **Whole run.** The Galaxy loads a pre-lowered image, and all 16 cases in the batch are the same case sharing one
  image. Lowering a new mesh or dictionary set takes about 10 minutes and 43 GB of host memory once per chip count
  (593 s for 2 chips), so a sweep of 16 different meshes would pay 16 lowerings. `brae` reads the mesh every run and,
  started cold as here, also builds its multigrid; started warm it was under 1 % faster on one H100 (398.4 s against
  400.0 s, shipped dictionary). The Galaxy's final write is host-side ASCII formatting of 28.2 GB and adds 36 % to the
  batch. It is the largest part of the whole-run gap and is unfinished work.
- **One case.** Half a Galaxy (16 chips) runs one case's 800 iterations in 46.1 s of device time (65.0 s process wall,
  no write). One H100 under `brae`, which runs a case on one GPU, takes 151 s of solver time (276.9 s wall including
  mesh read and write). That single-case cell ran in the same session and setup as the 3-case run of record; its
  dictionaries were not recorded, but that run's drag history matches the tuned dictionary (cell `AB4`).

Everything below this section is context. Unless a row says otherwise, its "Galaxy advantage" is priced without the
Galaxy host (multiply the Galaxy $/case by 1.12 to add it) and compares a Galaxy batch without the final write against
GPU walls that include it.

## The case

HPC_motorbike Small from the OpenFOAM HPC Technical Committee benchmark set
(`incompressible/simpleFoam/HPC_motorbike/Small`: OpenFOAM's motorBike geometry meshed with snappyHexMesh to
8,662,309 cells), steady incompressible
simpleFoam with k-omega SST, 800 SIMPLE iterations from a potentialFoam initialisation, the case's own
convergence tolerances (p: 1e-7, relTol 0.01; U, k, omega: 1e-8, relTol 0.1). Each system uses its own linear solvers
(Galaxy `DRAM_AMG` with Jacobi and multigrid, `brae` its own multigrid with `fvSolution.spuma.mbs`, SPUMA and OpenFOAM GAMG),
so inner iteration counts differ; all run the full 800 outer iterations and none stops early. Accuracy is graded on the drag and lift history ([accuracy.md](accuracy.md)).

## Cost per case

One formula for every system, the usual three-year total cost of ownership:

```
$/h    = capex / (3 x 8760 h)  +  wall kW x PUE 1.3 x $0.15 per kWh
$/case = batch wall time x $/h / 3600 / cases in the batch
```

A batch fills the box with independent cases: one case per p300c board (2 chips) on a QuietBox 2, one per pair of
chips (16 cases) on a Blackhole Galaxy; on an 8-GPU server
one case per GPU or, packed under NVIDIA MPS, up to eight per GPU ("Packed GPUs" below). The batch wall time is that of the slowest member, so the box is charged for every second any part of
it is busy.

| | QuietBox 2 | QuietBox 2, v0.1.0 program | 8x H100 SXM | 8x B200 |
|---|---|---|---|---|
| capex | $9,999 | $9,999 | $247,500 | $384,228 |
| price source | Tenstorrent store, host included, 2026-10-16 | same | Pro Disk Network, Supermicro SYS-821GE-TNHR (new, cheapest documented), 2026-12-17 | Supermicro SYS-A22GA-NBRT-G1 (HGX B200) at Newegg, last listed price, 2026-09-21 |
| wall kW | 1.30 (system rating, not measured) | 1.30 | 3.13 | 3.68 |
| how kW is derived | full rating charged | full rating charged | measured busy board power 226.8 W per GPU / 0.94 PSU + 0.15 kW host per GPU | measured busy board power 291.9 W / 0.94 + 0.15 kW host |
| $/h | 0.634 | 0.634 | 10.028 | 15.339 |
| cases in the batch | 1 (one board, the other idle) | 2 | 8 | 8 |
| batch wall | 334.9 s (process wall, mean of two runs) | 1310.3 s (slower board, process wall) | 771.5 s (makespan of 8 concurrent runs) | 690.5 s (one GPU; 8x assumed) |
| $/case | 0.0590 | 0.1154 | 0.2686 | 0.3678 |
| QuietBox 2 advantage per $ (GPU columns: SPUMA, one case per GPU, not the GPU at its best; against the fastest `brae` cell `AB4`, $0.0685, it is 1.16x) | | 1.96x | 4.55x | 6.24x |

This table predates the matched run in the headline section (288.7 s with the final write, current program).
The QuietBox 2 column is one case on board A (chips 0 and 1), run twice (`qb2a_H1_A`, `qb2a_H2_A` in
`results/tenstorrent/quietbox2-p300x4/`, one record per run in `qb2a_runs.jsonl`) with the earlier `glx7c` program, not the `c305a9f` program of the Galaxy batches below. Process walls 338.4 and 331.4 s, device walls 310.7 s both. AICLK read 1343 to 1350 MHz on
both chips during the runs (`.clk`, sampled through each run). Other jobs kept the 16-thread host at a load of 11 to 54, which is
where the 7 s between the two process walls comes from. Board B was not used: one of its chips was held at 800 MHz,
and a run on a chip below 1300 MHz is not a number. The one case is charged the whole box, so $0.0590 is an upper
bound for this box; a case on each board at once would cost about half per case and has not been measured. A
100-iteration run before the two (`qb2a_P_A`) reproduced the Galaxy's history for that start, and both 800-iteration
histories are byte-equal to the Galaxy's from the same two starts (`glx7c_0-1`, `glx7c_20-21`), so the drag grade of
the Galaxy batch covers them.

### Blackhole Galaxy

| | Blackhole Galaxy |
|---|---|
| capex | $160,000 |
| price source | Tenstorrent list price ("starting at"), tenstorrent.com/hardware/galaxy, 2026-10-16 |
| host | not in the $160,000. If a host of the class we use (EPYC 9354P server, $25,947) is added, capex is $185,947 and the compute-only row becomes $0.0530 per case and the with-write row $0.0722, 0.95x the fastest `brae` cell per $ (see "Against the fastest GPU setup") |
| wall kW | 10.00 (top of the rated 8-10 kW range; the supplies read 8.38 kW, see below) |
| $/h | 8.038 |
| cases in the batch | 16 |
| batch wall | 338.4 s (first launch to last exit, mean of three batches: 338.2, 338.4, 338.7 s) |
| $/case | 0.0472 |
| Galaxy per $ against the fastest `brae` cell, host and final write on both sides | 0.95x (see "Against the fastest GPU setup") |
| Same basis (host and final write on both sides), over `brae` `cef8739` on a measured 8x H100 server ($0.0897, shipped `fvSolution`, 1.25x slower than the tuned one on the same H100) | 1.24x ($0.0897 / $0.0722; 1.90x if the Galaxy host and final write are both excluded, $0.0897 / $0.0472) |
| Galaxy advantage per $ over SPUMA k=8 H100 ($0.0924, scaled from one GPU; host excluded, not the GPU at its best) | 1.96x |

Three batches ran on one Galaxy (`results/tenstorrent/galaxy-blackhole/k2main.status`: flags, chips, commit `c305a9f`,
process wall and final state of every case). In each, sixteen cases started together with no stagger, one on each pair
of chips, on all 32 chips, through the user command `ttfluid run --chips 2 -n 800` with images lowered on the host
beforehand. All 48 cases finished. The batch walls are 338.2, 338.4 and 338.7 s. All cases start from the same `potentialFoam` field as the GPU runs. AICLK was sampled every second during
each batch (`k2main_r<N>.aiclk`): busy chips ran at 1343 to 1350 MHz (99.99 % of 30,446 samples at or above 1343; 2 ramp samples read 800). The wall
supplies read 8.38 kW on average over the three batches (BMC `Power_Total`, idle box 3.01 kW), 49.2 Wh per case. The 10 kW
charged is the rated average, the conservative choice for the Galaxy (at 8.38 kW the Galaxy would cost less per case); the NVIDIA rows are charged measured board power. The H100 side of the ratio is
one run. All 48 final states share one digest, and its single-draw drag is -5.6 counts against the OpenFOAM fp64
reference, inside the 17.8 band of one draw. Nine draws of this build pool to -7.7 +- 4.6 counts against the 12.5 bar
(`k2main_draws_pool.grade`, see [accuracy.md](accuracy.md)).

The Galaxy ran a later program than the earlier `glx7c` QuietBox 2 row above (the current QuietBox 2 headline build `560606a` is newer than both): the multigrid pressure solve and the assembly changes of the
[tutorial](tutorial.md)'s Part 2 line, with `--usolve jacobi1 --ucad 4 --uomega 1.0 --tsolve mr` and the matched AMG stack. On two chips that line takes 39.3 s
for the first 100 iterations against 161 s for the v0.1.0 line; the QuietBox 2 has run it on one board, not on both
at once. The multigrid pressure solve is an algorithm a GPU can use too; SPUMA's GAMG already is
one, with the settings its authors tuned for GPUs.

The B200 row is derived. One case ran on one B200; the 8-GPU batch is assumed to take the same time, which flatters
the B200 (the measured H100 batch of 8 took 4 % longer than its fastest member).

### Packed GPUs

One case uses 6 GiB of an H100's 80 and keeps the GPU 53 % busy, so one case per GPU is not the GPU at its best.
Under NVIDIA MPS several cases share a GPU. One H100 SXM was measured with 2, 4 and 8 cases at once
(`bench/nvidia/pack_plan.sh`, raw data in `results/nvidia/h100-packed/`, one line per cell in `cells.tsv`), same case,
same precision mode, every case passing the drag check. The server is priced as eight such GPUs:

| cases per GPU | 2 (SPUMA) | 4 (SPUMA) | 8 (SPUMA) | 8, Richardson (SPUMA) | 3 (`brae`) |
|---|---|---|---|---|---|
| batch wall, one GPU | 891.3 s | 1,331.6 s | 2,122.3 s | 2,062.2 s | 559.7 s |
| busy board power per GPU | 295.6 W | 356.5 W | 409.5 W | 403.3 W | 611.2 W |
| wall kW, 8 GPUs | 3.72 | 4.23 | 4.69 | 4.63 | 6.40 |
| $/h | 10.142 | 10.243 | 10.331 | 10.321 | 10.666 |
| cases in the batch | 16 | 32 | 64 | 64 | 24 |
| $/case | 0.1569 | 0.1184 | 0.0952 | 0.0924 | 0.0691 (one H100 scaled) |
| QuietBox 2 advantage per $ (against the $0.0590 `glx7c` no-write row above) | 2.66x | 2.01x | 1.61x | 1.57x | 1.17x |

`brae` is an open-source GPU build of OpenFOAM's incompressible solvers ([simd-ai/brae](https://github.com/simd-ai/brae),
AGPL-3.0). `bench/gpu/build_brae.sh` builds it unmodified from upstream `main` (`cef8739`, 2026-12-10; the last tag,
v0.4.1, is from October) and every run uses its defaults: the pressure solve is an FP64 conjugate gradient on the
GPU with an FP32 multigrid preconditioner (`BRAE_AMG_FP32`, on by default). The H100 column below ran the earlier
`ef66d0f` on an H100 with driver 615.71.09; the two builds are equal on one H100 (`results/nvidia/h100-ab-brae/`). The `ef66d0f` run used the tuned `fvSolution.spuma.mbs`, which is 1.25x faster than the shipped dictionary, so it stays the H100 basis. NVIDIA's other route, PETSc4FOAM
with AmgX, built and started on an RTX PRO 6000 but stopped after its first iteration on this case; the cause was not
captured, so it has no time here (`results/nvidia/rtx-pro-6000-dev/amgx/`).

The `brae` k=3 column (`results/nvidia/h100-brae/`) fills
79.1 GiB of an H100's 80 GiB (`k=4` OOMs) in 559.7 s on one H100 at 1980 MHz ($0.0691/case if scaled to 8 GPUs, `Cd +3.2 counts` PASS; the same-box tuned cell `AB4` in `results/nvidia/h100-ab-brae/` reaches 555.3 s and $0.0685/case, the fastest open GPU path measured), against 741.3 s on a full 8-GPU server
($0.0897/case, 1.90x on the Galaxy without host or final write). That server ran the shipped `fvSolution`; a same-box A/B shows `ef66d0f` and `cef8739` are equal and the tuned
dictionary is 1.25x faster, so the tuned dictionary is the GPU at its best (see "Against the fastest GPU setup" for the fastest tuned cell). A tuned server figure scaled by 1.25x from 741.3 s at the tuned busy power ($10.666/h) would be $0.0732/case (1.55x against the host-excluded no-write Galaxy at $0.0472, or 1.01x against the Galaxy with host and final write at $0.0722). `brae` reads the shipped `fvSolution` but preconditions the
pressure PCG with its own multigrid instead of the DIC the file asks for (its log says so, and p takes about 13
iterations per outer step at iteration 400); with the shipped dictionary U, k and omega run DILU-PBiCGStab as asked (the tuned `fvSolution.spuma.mbs` asks for Jacobi-BiCGStab on U, Neumann6-BiCGStab on k and omega and an FP32-AMG PCG on p)
(`results/nvidia/rtx-pro-6000-dev/brae_solvers_excerpt.txt`). Under SPUMA, eight cases with the Richardson smoother
(`bench/nvidia/fvSolution.spuma.mbs.richardson`) cost $0.0924 per case (1.96x on the Galaxy, 1.57x on the QuietBox 2's
one measured board). These rows are derived from one GPU. Whole 8-GPU servers with packed GPUs were measured too
(`results/nvidia/h100-server/`, `results/nvidia/rtx-pro-6000-server/`): 24 cases at once took 741.3 s on the 8x H100
(116.5 cases/h, n=2) and 959.0 s on the 8x RTX PRO 6000 (90.1 cases/h, n=3), all graded PASS. The tuned dictionary does not help the PRO 6000: three cases per GPU took 915.2 s tuned against 919.3 s shipped (loops tied at 835 s), so its scaled 8-GPU price is $0.0750 per case and the H100 stays the bar (`results/nvidia/rtx-pro-6000-tuned/`). One PRO 6000 alone solves a single case in 364.5 s tuned (436.8 s shipped), still slower than one H100's 276.9 s. SPUMA is not at its best on the PRO 6000 server: every MPI rank sat blocked in the NVIDIA driver (GPU utilisation 22 %), so one case across 8 GPUs took 1507.0 s and 8 cases per GPU under MPS was aborted after about 105 of 800 iterations (the cause was not diagnosed, so SPUMA has no PRO 6000 per-dollar row). A SPUMA cell
of twelve cases per GPU (73 GiB of the 80) ran 300 iterations only
and is not priced. Consumer reference point. One RTX 5090 reached 800 iterations in 342.2 s wall (`results/nvidia/rtx5090-brae/`, Cd -0.1 counts, pass). At the $1,999 consumer card price plus an assumed $3,000 workstation host and 0.8 kW at the wall, the same formula gives roughly $0.03 to $0.04 per case, comparable to or below the Galaxy. This is an estimate from assumed prices, not a measurement. The card is kept out of the datacenter table because the GeForce license excludes datacenter use, the run used a GAMG `p` dictionary that is a screen rather than a timed cell, and there is no server price for it.

Two things the packed number does not show: a packed batch returns its first result later
(2,122 s for eight cases against 681 s for one case alone on that GPU), and each packed case holds one host core, 64
for the server.

Loop against loop and whole run against whole run, with the Galaxy host included, are in "Against the fastest GPU setup" above.

Writing results. The GPU walls include the final field write (`writeInterval 800`), the compute-only Galaxy batch above ran with `write=none`. Measured on the Galaxy with real-disk `--write` (`k2main_write.status`): one k=2 case 359.1 s, sixteen at once 460.5 s (+122.1 s, +36.1 %, 28.2 GB of ASCII fields, 125.1 cases/h), $0.0643 per case at 10 kW ($0.0612 at the measured 8.01 kW supply), 1.07x vs `brae` with the Galaxy host excluded (0.95x with it, against the fastest `brae` cell; see "Against the fastest GPU setup"). `brae` also emits ASCII fields only (`results/nvidia/rtx-pro-6000-dev/brae_solvers_excerpt.txt`: "brae's field writer emits ascii only"), so both sides pay ASCII formatting cost (TT-Fluid writes 1.76 GB per case for `U`, `p`, `k`, `omega`, `nut`). The row is in `bench/per_dollar.py`.

### Power and energy per case

Energy per case is wall power times batch wall divided by cases. Galaxy power is the BMC supply reading, the NVIDIA rows are the mean board power over all samples of the batch (idle mesh-read seconds included) divided by 0.94 PSU efficiency plus 0.15 kW host per GPU, and the CPU row is a rating, not a measurement. `bench/per_dollar.py` prices TCO with the higher busy-only board power, which is conservative for the GPU rows.

| system | wall power | energy per case |
|---|---|---|
| Galaxy, 16 at once, compute only | 8.38 kW (BMC) | 49.2 Wh |
| Galaxy, 16 at once, with final write | 8.01 kW (BMC) | 64.1 Wh |
| Galaxy, 32 chips as 1 case (`k32pf`) | 6.11 kW | 122.2 Wh (72 s PSU run) |
| 8x H100, `brae` tuned `AB4` (derived from one H100) | 5.43 kW | 34.9 Wh |
| 8x H100 server, `brae` shipped (measured) | 4.67 kW | 40.1 Wh |
| 8x RTX PRO 6000 server, `brae` (measured) | 3.86 kW | 42.8 Wh |
| 2x EPYC 9654 (rated, not measured) | 0.87 kW | 174.6 Wh (722.5 s process wall; 151.3 Wh over the 626.3 s loop) |

Prices behind the GPU and CPU rows (list or quote, 2026-12-17, also in `bench/per_dollar.py`): 8x RTX PRO 6000 Server Edition, UpStation Octoserver 4U-E10G-GENOAX2 (2x EPYC 9654, 768 GB), $163,910; 2x EPYC 9654 server, Marigold Systems Dell PowerEdge R7625 (1 TB), $25,800. The Galaxy price excludes its host (see the host sensitivity above: with a $25,947 host, matched against the fastest `brae` cell (`AB4`, $0.0685), the solver-time ratio is 1.01x and the whole-run ratio with final write is 0.95x, see "Against the fastest GPU setup").

### Time to solution for one case

One `HPC_motorbike Small` case, 800 iterations, from the `potentialFoam` start, each system at its best single-case setting.

| system | wall | Cd vs OpenFOAM fp64 (counts) | basis | raw data |
|---|---|---|---|---|
| Galaxy, 16 chips (`k16pf`) | 65.0 s (64.6 to 65.5, n=4) | -7.3 +- 5.6, 4-draw pooled, pass | pre-lowered image, `write=none`, 1343-1350 MHz | `results/tenstorrent/galaxy-blackhole/k16pf.status` |
| Galaxy, 32 chips (`k32pf`) | 70.9 s (70.1 to 72.5, n=4) | -1.6 +- 5.6, 4-draw pooled, pass | same; 6.11 kW mean, 122.2 Wh | `k32pf.status`, `k32pf_pool.grade` |
| Galaxy, 2 chips (`k2main`) | 338.4 s | -7.7 +- 4.6, 9-draw pooled, pass | one case of the 16-at-once batch | `k2main.status` |
| 1x H100 SXM, `brae` | 276.9 s tuned / 400.0 s shipped (1830 MHz) | -1.3 (shipped run), pass | cold wall incl. mesh read; loop 151 s tuned | `results/nvidia/h100-brae/cells.tsv`, `results/nvidia/h100-1gpu/` |
| 1x RTX PRO 6000, `brae` | 364.5 s tuned / 436.8 s shipped | -14.6 (tuned), pass | same | `results/nvidia/rtx-pro-6000-tuned/`, `rtx-pro-6000-server/` |
| 2x EPYC 9654, OpenFOAM v2412 fp64 | 626.3 s first iteration to `End`, 722.5 s process wall (n=3) | reference | scotch, 192 ranks pinned, p on GAMG | `results/openfoam/motorbike-small-epyc9654x2/` |
| 8x RTX PRO 6000, SPUMA MPI np=8 | 1507.0 s | -1.0, pass | one case across 8 GPUs | `results/nvidia/rtx-pro-6000-server/` |

A single case split across several H100s (SPUMA np=8) was not measured.

Differences in what each wall contains: the Galaxy walls start from a pre-lowered image and write nothing, the GPU and CPU walls
read the mesh and include the final write. The Galaxy `k=16` and `k=32` programs were lowered once per chip count; their
cold lowering time is not in these walls. `k=32` is slightly slower than `k=16` on this 8.66 M mesh: its solver loop is faster (39.9 s against 46.1 s) but host open and image load cost more. One-time cold lowering walls (`k=1` 420 s, `k=2` 593 s, `k=16` 576 s, `k=32` 787 s, about 43 GB host RAM) are in `k2main_timing_lowering.status`. `k=4`/`k=8` single-case runs have not been logged.

### Convergence and inner-solver work

`HPC_motorbike Small` runs a fixed 800 SIMPLE iterations on every system, which is the HPC Technical Committee protocol. The wake behind the bike is unsteady, so SIMPLE does not converge to a fixed point: initial residuals plateau around `U` 0.026 and `p` 0.0085, and the drag coefficient keeps a standard deviation of about 42 counts, even in OpenFOAM fp64. The score is the mean over iterations 201 to 800, not a residual target ([accuracy.md](accuracy.md)).

Inner-solver work per outer iteration, from the committed iteration logs:

| iteration | system | initial residuals | inner solves |
|---|---|---|---|
| 400 | Galaxy `k2main` (`k2main_0-1.hist.json`) | `U` 0.0265, `p` 0.00874, `omega` 7.26e-5, `k` 0.00174 | `U` 22/22/22 Jacobi sweeps, `p` 29 AMG-PCG, `omega` 5 MR, `k` 4 MR |
| 800 | Galaxy `k2main` | `U` 0.0320, `p` 0.00852, `omega` 7.08e-5, `k` 0.00191 | 22/22/22, 29, 5, 4 |
| 800 | QuietBox 2 `qb2A_flx4` (`qb2A_flx4/r1/g0,1.jsonl`) | `U` 0.0240, `p` 0.00631, `omega` 7.30e-5, `k` 0.00177 | `U` 22/22/22 Jacobi sweeps, `p` 14 AMG-PCG (`--amg-global`), `omega` 5 MR, `k` 4 MR |
| 400 | `brae`, shipped dictionary (`rtx-pro-6000-dev/brae_solvers_excerpt.txt`) | `Ux` 8.59e-4, `Uy` 0.0243, `Uz` 0.0189, `p` 0.00831, `omega` 6.30e-5, `k` 0.00178 | `U` 2/2/2 DILU-PBiCGStab, `p` 13 AMG-PCG, `omega` 1 DILU, `k` 1 DILU |

The two codes stop their inner solves at different counts for the same tolerances, so inner-iteration counts are not comparable between rows. Per-iteration logs for tuned `brae` (`fvSolution.spuma.mbs`: Jacobi-BiCGStab on `U`, Neumann6 on `k` and `omega`, FP32-AMG PCG on `p`), SPUMA and the 2x EPYC runs are not committed in `results/`.

Runs that do converge to a target are graded separately: `pitzDaily` reaches its target in 291 iterations on the chip against 281 for OpenFOAM, `aerofoilNACA0012` in 2635 against 668 (the chip pays for the extra iterations, see [coverage.md](coverage.md)), and `buoyantCavity` 1M is graded converged after 4000 iterations (325.4 s at 1350 MHz, coverage.md).

### CPU baseline on HPC_motorbike Small

The 722.5 s is the process wall of one case strong-scaled over 192 ranks (`mpirun` start to exit, mean of 721.3, 722.3 and 723.8 s). The 800 iterations, including the final write of the fields in binary into `processor0..191/` (`writeInterval 800`, `writeFormat binary`), take 626.3 s (first `Time =` line to `End`); the headline uses this. The other 96 s are MPI start-up, reading the decomposed mesh and fields, and solver set-up. `decomposePar` (192 parts, scotch) ran once beforehand and took 80 s; it is not in the 722.5 s. Packing several smaller cases on the 192 cores was not cheaper on the 1 M-cell cases we measured (`db1m`: 25.1 s per case alone on 192 ranks, mean of 3, 45.2 s per case as eight 24-rank cases at once), so one case on every core is the CPU's best setting here; packing was not measured on `HPC_motorbike Small`. The 32-core 9355P row in the multi-solver tables is a solver-loop time, so the two CPU rows do not share a basis.

The headline CPU row is a two-socket EPYC 9654 server (192 cores, $25,800, charged 0.87 kW: two 360 W TDP ratings plus a 0.15 kW platform allowance; its power was rated, not measured), running OpenFOAM v2412 fp64 on all cores for one case: 626.3 s from its first iteration, `$0.2003` per case, `2.78x` the Galaxy's cost per case with its host and `3.94x` the QuietBox 2's with one board busy (see the headline section). The 32-core 9354P/9355P figures elsewhere in this document are the cheaper one-case-per-32-cores setting used for the 1 M to 8 M cell solver comparisons and the `pitzDaily` tutorial, not the best CPU for one large case. Run log: `results/openfoam/motorbike-small-epyc9654x2/`.

## A small case: the pitzDaily tutorial

HPC_motorbike Small is a size people rent GPUs for. Most OpenFOAM runs are far smaller, and the usual machine for
them is a CPU server. So the second table prices OpenFOAM's own `simpleFoam/pitzDaily` tutorial (k-epsilon, 12,225
cells, unmodified) on a Galaxy against a CPU server, with the same formula. Each side runs the case to the tutorial's
own residualControl stop: OpenFOAM v2412 in 281 iterations, the device program in 273 (commit `47c3949`; the current program stops at 291, see [accuracy.md](accuracy.md)).

| | 1x EPYC server (32 cores) | Blackhole Galaxy |
|---|---|---|
| capex | $10,020 | $160,000 |
| price source | HPE ProLiant DL325 Gen11 with one EPYC 9355P and 64 GB at CDW ($9,684) plus a 1 TB NVMe, 2026-11-30 | as above |
| wall kW | 0.35 (half the SPECpower full-load reading of a two-socket EPYC 9354 server, 687 W) | 10.00 |
| $/h | 0.450 | 8.038 |
| cases in the batch | 64, one serial case per pinned hardware thread | 640, twenty per chip on 6 cores each (`--cores 6 --pack 20`) |
| batch wall | 11.49 s (fastest of five) | 19.88 s (first launch to last exit, mean of three batches: 22.88, 18.31, 18.47 s) |
| $/case | 0.0000224 | 0.0000694 |
| Galaxy per $ | | 0.32x |

The CPU server is three times cheaper per case here. A Galaxy costs 17.9 times as much per hour and finished 5.8 times
as many cases per second. Of the 18 to 23 s a batch takes, the chips compute for 7.19 s; the rest is each process
starting Python, opening its chip, building the kernels and writing twenty cases. Counting device time alone the
Galaxy would be at 0.89x, so a case this small does not pay for a Galaxy even with no host overhead: one group of six
Tensix cores runs the case in 7.2 s and one busy EPYC thread in 8.9 s, and the server has 64 threads for a sixteenth
of the price.

The CPU number was measured on an EPYC 9354P (anx host of the Galaxy, OpenFOAM v2412 fp64 in the opencfd container,
function objects off and one write at the end, which is what the device run writes). The host was not idle: its load
average read 43 to 56 during the 64-case batches (`results/openfoam/pitzdaily-cpu/cpu_quiet.out` has every batch
with its load), so a quiet server would be somewhat faster and the Galaxy's ratio lower still. With 32 cases at once
the same host took 9.24 s (0.289 s per case), with the tutorial's own function objects and write interval 12.17 s
for 64. The server is priced as the cheapest complete 32-core EPYC system we found (EPYC 9355P, Zen 5, which is also faster than the measured Zen 4 EPYC 9354P); the measured 9354P itself in a
256 GB HPE DL345 Gen11 is $25,947, which would put the Galaxy at 0.76x.

All 1,920 device cases of the three batches end in one state. Against OpenFOAM run to convergence (2,000 iterations)
its pressure drop is 0.66 % low and its reattachment length 1.03 % short; OpenFOAM's own state at its stop is 0.76 %
and 1.27 % away, and that 1.27 % is the bar. A run with the model constant C2 at 1.90 instead of 1.92 fails it
(reattachment +2.46 %). AICLK read 1350 MHz on all 32 chips while the cases ran. Raw data:
`results/tenstorrent/galaxy-pitzdaily/` and `results/openfoam/pitzdaily-cpu/`.

## Against a CPU server at 1 M to 8.7 M cells

The same CPU server, priced the same way ($0.450/h), runs six larger cases against a Galaxy. Each side runs the same
number of steps from the same start. The CPU side is OpenFOAM v2412 fp64 in the opencfd container with the case's own
fvSchemes and fvSolution; we timed its solver loop (first time step to `End`, no mesh read or decomposition), at its
best of two or three ways of filling the 32 cores: one case on 32 pinned MPI ranks, eight cases of four ranks, or 32
serial cases. One case on 32 ranks was the cheapest per case every time. The Galaxy side is device time, except on
HPC_motorbike Small, where it is the whole process wall including startup, which counts against the Galaxy.

| case | steps | CPU s per case | Galaxy cases at once | Galaxy device s (process wall on Small) | Galaxy per $ (device time) |
|---|---|---|---|---|---|
| icoFoam, HPC cavity3D 1M | 15 | 1.55 | 32, one chip each | 0.88 | 3.14x |
| icoFoam, HPC cavity3D 8M | 15 | 44.57 | 8, four chips each | 3.31 | 6.03x |
| interFoam, damBreak refined to 1.0 M cells | 600 | 91.54 | 32, one chip each | 38.62 | 4.24x |
| rhoSimpleFoam, aerofoilNACA0012 at 1.0 M cells | 100 | 47.13 | 32, one chip each | 14.52 | 5.81x |
| buoyantSimpleFoam, buoyantCavity at 1.0 M cells | 100 | 10.79 | 32, one chip each | 6.61 | 2.92x |
| simpleFoam, HPC_motorbike Small (8.66 M) | 800 | 1673.86 | 16, two chips each | 338.43 | 4.43x |

Device time leaves out startup and lowering. The 32-at-once Galaxy device times in this table are slower per case than a single chip run alone: a one-chip `damBreak` 1M job takes 11.1 s of solver loop and 15.2 s of process wall with a warm lowering cache (31.5 s on a first run without `--write`; 47.5 s with `--write` in the [coverage](coverage.md) table), and NACA 12.2 s warm (34.1 s first run without `--write`; 46.7 s with `--write`), measured on a p150a at 1350 MHz (see [coverage](coverage.md)). The two sets of numbers are different setups, so do not compare them across. The ratios above use the 32-at-once device time against the CPU column, and no startup or lowering is counted for them. `cavity3D` runs only 15 steps, so a few seconds of startup would outweigh its solver time; read its ratio as a solver-loop figure, not sustained throughput.

The CPU times are the fastest of three runs (four on NACA). On two cases a different pressure solver is faster on the
CPU than the case's own, so the CPU ran that one: NACA with p on DIC-PCG (47 s against 101 s on the tutorial's GAMG,
same residual reached) and Small with p on GAMG (208 s against 287 s on its PCG over 100 iterations). On buoyantCavity
1.0 M, shipped GAMG (10.79 s) beat DIC-PCG (11.30 s) on 32 ranks. All six Galaxy numbers are measured filled boxes
(three batches each). The CPU runs took booked windows on the EPYC 9354P that hosts our Galaxy, with other jobs paused:
each window opened at load1 under 8, and no run started with more than 2.5 cores busy from other jobs. The script
is `bench/cpu/bench.sh`, every run is a `CELL` line in `results/openfoam/<case>-cpu/cells.out`, and
`bench/per_dollar.py` prints the table.

## A fair baseline

The GPU side is [SPUMA](https://arxiv.org/abs/2512.22215), the CUDA port of OpenFOAM v2412, and `brae`, which was the
faster of the two on this case (see Packed GPUs above). The rules we held ourselves to:

- **Fastest measured precision mode.** SPUMA ran both in fp64 (DP) and in OpenFOAM's mixed mode (SPDP: fp32 fields
  and matrices, fp64 sums in the linear solvers). SPDP was faster on both GPUs (H100 batch 771.5 s vs 831.6 s, B200
  690.5 s vs 740.6 s) and is the one in the table.
- **The GPU-tuned solver settings.** The pressure solver uses CINECA's GPU-tuned GAMG settings
  (`bench/nvidia/fvSolution.spuma.mbs`) at the case's tolerances.
- **Less work for the GPU, not more.** Only the force-coefficient function object runs on the GPU side; the case's
  probes and other function objects are switched off there.
- **A correctness fix in the GPU's favour.** SPUMA's device min/max reduction misses negative cells, so OpenFOAM's
  `bound()` stops firing and the SST model turns a negative omega into NaN. We fixed it
  (`bench/nvidia/boundfix/boundFix.C`, loaded with `LD_PRELOAD`) rather than report a failed GPU run.
- **Cheapest documented price.** NVIDIA gets the lowest server listing we could document. Tenstorrent gets its own
  list price and its full power rating.
- **Cases per GPU: packed until the GPU is full.** One case per GPU leaves an H100 half idle, so the comparison also
  prices 2, 4 and 8 cases per GPU under NVIDIA MPS ("Packed GPUs" above). The packed server, not the one-case row, is
  the baseline the QuietBox 2 has to beat.

Build and run scripts: `bench/nvidia/spuma_build.sh`, `spdp_build.sh`, `spuma_pack.sh`, `spuma_min.sh`,
`spuma_run.sh`, `boundfix.sh`.

Reproduce scripts, one per system:

| System | Script | Notes |
|---|---|---|
| 8-GPU NVIDIA server | `bench/gpu/run_server.sh --mode timed` | Packed throughput and single-case time to solution. `--mode dev` and `--mode ab` are the discovery and same-box A/B modes. |
| Dual EPYC CPU | `bench/cpu/run_epyc_baseline.sh` | OpenFOAM v2412 fp64, one rank per physical core, loop wall and process wall. |
| H100 packed (SPUMA) | `bench/nvidia/pack_plan.sh`, `spuma_pack.sh` | Builds listed above. |
| Blackhole Galaxy and QuietBox 2 | `ttfluid run <case> --arch bh --chips 2 -n 800 --no-check` | One process per chip pair, pinned with `TT_VISIBLE_DEVICES`. To reproduce the 288.7 s QuietBox 2 headline, pass `-- --ptiles --narrow 1 --amg-global --amg-shape agg=3,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=8,ac=30,w=1.65,g=2,gf=2 --dshare 13,13,13,13,12` with `writeFormat binary` (exact run log in `results/tenstorrent/quietbox2-p300x4/matched/qb2A_flx4/status.log`). `bench/galaxy/run_galaxy_k2.sh` is the portable driver (`--case`, `--state-in`, `--chips`, `--reps`, `--write-dir`, `--cache`). `bench/g35/` holds our earlier site-specific drivers. |

## Hardware and software

| | Tenstorrent | NVIDIA |
|---|---|---|
| system | QuietBox 2: 2x p300c (4 Blackhole chips), AMD Ryzen 7 9700X host, 256 GB. Galaxy: 32 Blackhole chips, EPYC 9354P host | H100 rows: 8x H100 80GB HBM3 SXM (700 W limit) on 2x Xeon Platinum 8480+ (SPUMA, `ef66d0f` runs) or a 96-vCPU VM of 2x Xeon Platinum 8462Y+ (measured server). RTX PRO 6000 row: 8x Server Edition (600 W) on 2x EPYC 9535, 1133 GB. 1x B200 |
| clocks | AICLK 1343 to 1350 MHz on the two chips used (`qb2A_flx4/r*/aiclk.tsv`, `qb2a_*.clk`); v0.1.0 run: 1350 MHz on all four (`vq3_aiclk.log`); Galaxy 1343 to 1350 MHz sampled during the batches (`k2main_r<N>.aiclk`) | GPU clocks as reported by nvidia-smi (`gpu.csv`, every second) |
| software | ttnn 0.68.0, tt-fluid at this release's device program | SPUMA (OpenFOAM v2412 GPU port), `brae` (see above), NVHPC. Drivers: 615.71.09 (8480+ H100 runs), 595.112.13 (8462Y+ H100 server), 620.73.04 (PRO 6000) |
| precision | fp32 compute and fields (the QuietBox 2 headline build, `--narrow 1`, stores eligible streamed DRAM constants in bfloat16 and widens them to fp32 on load; the Galaxy `k2main` build is fp32 throughout); omega floored at 1e-6 (`omegaMin`), OpenFOAM's single-precision `SMALL`, see [accuracy.md](accuracy.md#a-known-behaviour-of-the-case). Galaxy host stack: firmware 19.12.0, KMD 2.7.0 | `brae`: fp64 fields and PCG with an fp32 AMG preconditioner. SPUMA: SPDP mixed. CPU: OpenFOAM v2412 fp64 (`-O3 -march=native`) on 2x EPYC 9654 |

## What the number is not

- It is not a speed record. One H100 alone finishes a case in 277 s under `brae` (151 s in the solver; about 770 s
  under SPUMA), a pair of Blackhole chips in 289 s on the current program, and one p300c board took about 1300 s on the v0.1.0 one. On the like-for-like GPU basis the
  Galaxy costs about the same per case as the best 8x H100 setup and has 0.80x to 0.85x of its throughput.
- It is not a claim against commercial solvers. We make no speed claim against Ansys Fluent or Simcenter STAR-CCM+: they are
  different solvers, and their licences restrict publishing benchmarks.
- It is one case. HPC_motorbike Small is a realistic snappyHexMesh external-aerodynamics mesh, but other meshes and models will land
  elsewhere.
- The QuietBox 2 headline is the mean of three runs on one board, and the Galaxy with-write headline is one batch (the compute-only Galaxy context batch is the mean of three batches, and the earlier `glx7c` QuietBox 2 row is two runs). The packed GPU rows are one run of one GPU, with eight assumed.
- The 65 M-cell occDrivAer car case: the README quotes its `Cd` grade (details in [accuracy.md](accuracy.md)), but no
  speed number, because its raw timing data is not in this release.

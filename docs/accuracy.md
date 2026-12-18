# Accuracy and precision

Three questions, three kinds of check:

1. Does the solver discretise like OpenFOAM? The numpy solver is checked against OpenFOAM v2412 field by field.
2. Does the device run the program it was given? The device is compared with the CPU emulator of the same program.
3. Is the fp32 answer good enough? Drag and lift of a motorbike and a car are compared with OpenFOAM in fp64 over windows of iterations.

## 1. The solver against OpenFOAM v2412 (pitzDaily)

The references in `tests/data/pitzDaily_v2412.npz` come from OpenFOAM v2412 runs of the pitzDaily tutorial (k-omega SST, as shipped in `cases/`) with
every linear solve converged to 1e-13, so the comparison measures the discretisation and not solver tolerances.

| check | test | tolerance | measured |
|---|---|---|---|
| cell centres and volumes | `test_vs_openfoam.py::test_mesh` | 1e-12 | about 1e-16 |
| laminar SIMPLEC, face backend, 3 iterations | `test_laminar[face]` | 1e-9 | 1.4e-11 |
| laminar SIMPLEC, device-layout backend, 3 iterations | `test_laminar[ell]` | 1e-9 | about 1e-11 |
| wall distance (meshWave) | `test_wall_distance` | 1e-5 | 4.9e-6 |
| k-omega SST iterations 2-3 from OpenFOAM's iteration-1 fields, both backends | `test_sst_from_openfoam_state` | 1e-8 | 5.8e-10 (nut), 5.4e-11 (k) |

With k-omega SST, a step started from OpenFOAM's own state agrees to about 1e-9 to 1e-11 (k, omega, nut); the test
starts from OpenFOAM's fields after iteration 1 (`tests/data/sst_t1`) and checks iterations 2 and 3.
The first step from the uniform initial conditions (`0/k = 0.375`, `0/omega = 440.15`) differs by up to 2.6e-3 in k
and 8.9e-3 in nut in about 150 of the 12,225 cells, while U and p match to 1e-13. The root cause is the shipped
`limitedLinear 1` limiter on a uniform initial field: where `grad(omega)` is zero up to ~1e-11 floating-point
round-off, the TVD limiter flips discontinuously between 0 and 1 depending on summation order. Replacing only
`div(phi,k)` and `div(phi,omega)` with `upwind` makes iteration 1 from `0/` match OpenFOAM v2412 fp64 across all
five fields (`U 5.6e-13`, `p 1.0e-13`, `k 1.9e-12`, `omega 2.4e-13`, `nut 1.9e-11`), including the bounded negative
omega cells (`bound(omega)` agrees to 12 significant digits). With the shipped `limitedLinear 1`, OpenFOAM v2412
itself run on 2 MPI ranks vs serial differs on iteration 1 by `k 5.3e-2`, `omega 1.3e-3`, and `nut 3.2e-2`, which
is 20x to 33x larger than the difference between `ttfluid` and serial OpenFOAM. The SST test therefore starts from
iteration 1 so the discretisation is graded without round-off limiter noise.

## 2. The device against the emulator

`ttfluid.resident.memu` interprets the same instruction streams as the device kernels, with the same fp32 operations
in the same order and the same fixed order for folding per-core partial sums. It is not bitwise: the chip's vector unit
computes division, square roots, exp, log and tanh with its own approximations (`ttfluid/device/kernels/vm_compute.cpp`),
the emulator with numpy. `ttfluid run` runs the emulator first and stores the largest relative difference to the device
in the result row (`vs_emu.worst_rel` over the residual history, `vs_emu.state` per field, max-norm).

Measured for this release on one Blackhole p300 chip (AICLK 1350 MHz, stock `ttnn` 0.68.0 wheel, pitzDaily, k-omega
SST): the first iteration agrees in U, p and k and in every solver iteration count, and the omega residual differs by
4e-5. SIMPLE carries such differences forward without amplifying them: after 300 iterations, still in the transient,
the device's fields differ from the emulator's by 0.6 % in U, 2.8 % in p and 9 % in omega (max-norm, relative to the
field's largest value), and both converge to the same solution (section 2a). The device itself is deterministic: two runs of the same case
gave bitwise identical fields and histories, and so did the stock wheel and a custom ttnn 0.68.0 build. The emulator is
therefore the reference for what the program computes, and the
answer is graded against OpenFOAM on the device's own output (section 3). The emulator itself is regression-tested in
`tests/test_emulator.py` on one and two chips.

The two partitions give different numbers: after 3 pitzDaily iterations the 1-chip and 2-chip residuals differ by about
1 %. That is fp32 summation order, not an error. Each partition is deterministic, run after run.

On a 32-chip Blackhole Galaxy, all 113 `k=2` pair-runs (including all 48 headline runs), all 7 `k=16` runs, all 7 `k=32`
runs, and 440/440 `k=1` runs across 31 of 32 chips were bitwise identical; one single chip slot (`0000:81:00.0`, chip 16)
showed intermittent 1-4 ULP fp32 single-chip drifts on 5/18 `k=1` runs prior to a clean full-box reset (`0/440` on all
other chips, Fisher `p = 5.2e-8`; `0/4` after reset; see `results/tenstorrent/galaxy-blackhole/rt29_diag.status`).
`bench/galaxy/run_galaxy_k2.sh` verifies cross-group final-state digests automatically and flags any outlier slot.

## 2a. Converged pitzDaily against OpenFOAM

The comparison that matters is the converged answer. OpenFOAM v2412 (simpleFoam, kOmegaSST, fp64) stops pitzDaily by
residualControl at iteration 381. `ttfluid run cases/pitzDaily -n 1000 --no-check --write DIR` on the same case stops
at iteration 394 on one p300 chip (AICLK 1350 MHz), and the emulator stops at 394 too. Differences of the cell fields
to OpenFOAM, relative to the field's largest value:

| run | U max / rms | p max / rms | k rms | omega rms | nut rms | pressure drop | reattachment |
|---|---|---|---|---|---|---|---|
| device at its stop (394 its) vs OpenFOAM at its stop (381) | 0.63 % / 0.08 % | 2.4 % / 1.3 % | 0.21 % | 0.05 % | 0.36 % | +2.9 % | +0.12 % |
| OpenFOAM at its stop (381) vs OpenFOAM at 2000 its | 0.45 % / 0.06 % | 2.2 % / 1.3 % | 0.19 % | 0.06 % | 0.29 % | -2.5 % | -0.63 % |
| device vs OpenFOAM, both 2000 its without residualControl | 0.20 % / 0.005 % | 0.07 % / 0.03 % | 0.02 % | 0.09 % | 0.15 % | +0.07 % | +0.01 % |

The stop itself leaves a few percent open: OpenFOAM's own stop state is 2.5 % from its converged pressure drop, and the
device stops on the other side of the converged answer (+0.33 %), so the two stop states differ by more than either
differs from convergence. Run to convergence, the device and OpenFOAM agree to 0.07 % in pressure drop. The largest
single-cell omega and nut differences sit in the few near-wall cells where omega is largest; their rms is the column
above.

## 2b. The other turbulence models

k-epsilon, realizable k-epsilon and Spalart-Allmaras are tested the way k-omega SST is: SIMPLE iterations 2 and 3
started from OpenFOAM v2412's own iteration-1 fields agree with OpenFOAM to better than 1e-9 in every field
(`tests/test_vs_openfoam.py`), and one model constant off by about 1 % fails that test by more than five orders of
magnitude. For Spalart-Allmaras and realizable k-epsilon the reference is OpenFOAM restarted from its iteration 1, because
OpenFOAM recomputes the eddy viscosity at start-up and its continuous run differs from its own restart by 1e-5.

k-epsilon, realizable k-epsilon, Spalart-Allmaras and laminar flow run on the device. Converged pitzDaily on one Blackhole chip (AICLK
1350 MHz) against OpenFOAM v2412 fp64 on the same mesh; the pressure drop is the mean inlet pressure (the outlet is
at zero), the reattachment length is taken on the lower wall:

| case | OpenFOAM | device | pressure drop | reattachment length |
|---|---|---|---|---|
| k-epsilon, the tutorial as shipped | stops at 281 | stops at 291 | -1.8 % | +0.2 % |
| k-epsilon, 2000 iterations each | | | +0.015 % | -0.014 % |
| realizable k-epsilon, the tutorial with the model switched | stops at 257 | stops at 261 | +0.5 % | -0.3 % |
| realizable k-epsilon, 2000 iterations each | | | -0.11 % | -0.12 % |
| Spalart-Allmaras | stops at 522 | stops at 575 | +0.24 % | -0.0005 % |
| laminar, viscosity 1e-3 | stops at 253 | stops at 255 | -0.05 % | -0.2 % |

The tutorial's residualControl (1e-3) stops a run while the answer still moves by about 1 %: OpenFOAM's own state at
iteration 281 is 0.8 % in pressure drop and 1.3 % in reattachment length away from its state at 2000. Run that long,
the device and OpenFOAM agree to 0.015 %. Realizable k-epsilon is the same story with a larger open margin: OpenFOAM's
state at its stop is 3.7 % in pressure drop from its state at 2000 iterations, and at 2000 the two agree to 0.12 %. The device solves a steady case's `smoothSolver`
entries with a Jacobi smoother (weight 0.9), not BiCGStab. Both meet the same tolerance, but the residuals of a SIMPLE
run settle where its inner solves leave them: with BiCGStab the Spalart-Allmaras pressure residual plateaus at 1.2e-2
and never meets the 1e-2 threshold, and k-epsilon stops at 275, before OpenFOAM. Laminar pitzDaily does not reach a steady state at the tutorial's viscosity, so that row uses
a viscosity of 1e-3.

## 3. Drag and lift against OpenFOAM fp64 (HPC_motorbike Small)

HPC_motorbike Small (8.66 M cells, k-omega SST) does not settle to a steady state under SIMPLE: OpenFOAM's own drag
coefficient has a standard deviation of 42 drag counts from iteration to iteration (1 count = 0.0001 in Cd), and two
runs from the same start are unrelated after about 300 iterations. Single iterations cannot be compared. A run is
graded on its mean Cd over a window of iterations against OpenFOAM v2412 in fp64 on a CPU, from the same potentialFoam
start (`results/openfoam/of1k.dat`, `of4k.dat`).

`bench/cdgrade.py` does this for any run of the case, on a device or on a GPU, and exits 0 on a pass:

```bash
python3 bench/cdgrade.py --run results/tenstorrent/quietbox2-p300x4/qb2k2_D1A.hist.json:0 \
    results/tenstorrent/quietbox2-p300x4/qb2k2_D2A.hist.json:800
python3 bench/cdgrade.py --run results/nvidia/dgx-h100/A_SPDP_g1/coefficient.dat
python3 bench/cdgrade.py --run new_case_1x2_state.npz:0 --base old.hist.json:0     # did a change move the answer?
```

A device run is given as the state file `run_mesh --forces` writes (it holds the history) or as a history exported from
it, followed by the iteration the leg started from. The history holds Cd and Cl of the state each iteration starts
from (`Cd_in`), which is OpenFOAM's row for the same iteration number.

It compares the mean Cd of a window with OpenFOAM's long-run mean (iterations 501-3372, Cd 0.42226 +- 3.5 counts) and
passes the run if the difference is inside a band. The band is 12.5 counts, or two standard deviations of the
difference where that is wider, and it is known before the run because the noise of a window mean is known:

| measured on | standard deviation of a 100-iteration mean of Cd, counts |
|---|---|
| OpenFOAM v2412 fp64, iterations 201-3372 | 20.7 |
| 18 SPUMA runs, across runs, iterations 301-800 | 16.5 |
| tt-fluid on QuietBox 2, iterations 201-1899 | 15.2 |

The tool uses 20. Blocks of 100 iterations are close to independent, so a window of n blocks has 20 / sqrt(n). The 18
SPUMA runs check this directly: their means over iterations 201-800 have a standard deviation of 8.9 counts, and the
rule gives 8.2.

The rule stops holding on longer windows of one run. The long tt-fluid histories on record (a 5,000-iteration run on a
Wormhole Galaxy, 3,000 on four p150a cards, 1,900 on QuietBox 2) give seven windows of 1,100 to 1,900 iterations, and
their means spread 10.5 counts where independent blocks would give 5. The Wormhole Galaxy run reads +6.5 counts on
201-1800 and -16.0 on 1801-3400. So the tool counts one run as 600 iterations at most, however long its window, and the 12.5 bar is
reached by pooling runs (below), not by running one of them longer.

| graded | band, counts | a bias this large fails 9 times in 10 |
|---|---|---|
| one run, window 201-800 or longer | 17.8 | 29 |
| four or more runs pooled | 12.5 | 19 |

Three choices behind it:

- The reference is OpenFOAM's long-run mean, not OpenFOAM over the same iterations. Two runs from the same start are
  unrelated after about 300 iterations, so pairing them only adds the reference's own noise. OpenFOAM's mean over
  101-800 happens to lie 11.8 counts below the average of the 18 SPUMA runs, while that average is 0.7 counts from
  OpenFOAM's long-run mean.
- The window starts at 201. Iterations 101-200 still carry a start-up transient whose size depends on the linear
  solvers (the block mean ranges from -12 to -40 counts across the runs in `results/`).
- One run is a screen for gross errors. It cannot tell a 15-count bias from chance. A change that alters the
  trajectory is held to 12.5 counts on four or more runs pooled.

With `--base` the tool also reports the shift against a baseline run over the same window. Two correct runs that differ
only in the order of their floating-point sums sit 11.5 counts apart (one standard deviation) on 201-800: the 28 pairs
of identical SPUMA SPDP runs measure 16.1, the 28 double-precision pairs 8.8. A shift inside twice that is no change;
about 1 pair in 20 of correct runs lies outside.

A change that only reorders the same arithmetic (another partition, another gather or reduction order) has a sharper
check, printed with `--base` when both runs start from the same state or from states one rounding step apart. Such runs
still track each other through iteration 5: nine device runs (three partitions, and six starts with the velocity scaled
by 1 +- k x 1e-7) differ by at most 0.3 counts of Cd there, the 28 pairs of SPUMA SPDP runs by 0.01. The limit is 1
count. Double precision against mixed precision is 52 counts apart by then, and a 0.1 % error in the force is 17 counts
at iteration 1. The check stops at iteration 5 because the runs separate soon after: one linear solve takes one
iteration more in one run than in the other, and by iteration 10 a run from a scaled start is up to 18 counts from the
unscaled one. A run that tracks its base is a reorder of it; anything else is graded on the window. Six iterations
are enough for this check: given a run that short, the tool prints the tracking line alone.

Runs that track each other are draws of one arithmetic, so their windows can be pooled into one grade, which is how
a set of 800-iteration runs reaches the 12.5 bar. Each `--pool` adds a run; the tool refuses one that does not track
the first, and it leaves out the first block of every added run because that block still follows the first run. The
pooled error is the larger of the rule's and the one the run means themselves show, so runs that disagree widen their
own band. Four runs or more make a grade of record. Such runs cost nothing extra where several cases run at once:
start each from a state one rounding step away from the others. The eight SPUMA SPDP runs on H100 and the one on B200
pool to +8.4 +- 5.0 counts over 5,400 iterations: a pass.

```bash
H=results/nvidia/dgx-h100
python3 bench/cdgrade.py --run $H/A_SPDP_g0/coefficient.dat --pool results/nvidia/b200/A_SPDP_g0/coefficient.dat \
    $(for g in 1 2 3 4 5 6 7; do echo --pool $H/A_SPDP_g$g/coefficient.dat; done)
```

What the runs in `results/` grade as:

| runs | window | Cd against OpenFOAM, counts | band | grade |
|---|---|---|---|---|
| SPUMA SPDP, 8 runs on H100 and 1 on B200, pooled | 201-800 | +8.4 +- 5.0 | 12.5 | pass |
| 16 SPUMA runs on H100 and 2 on B200 (SPDP and fp64), one by one | 201-800 | -12.6 to +27.0, mean +5.3 | 17.8 | 17 pass, 1 fails (+27.0) |
| SPUMA SPDP with the inlet 1 % and 0.3 % too fast, wrong on purpose | 201-800 | +82.0 and +43.5 | 17.8 | both fail |
| tt-fluid, Blackhole Galaxy, eight 4-chip runs pooled | 201-799 | -5.7 +- 4.9 | 12.5 | pass |
| the eight one by one | 201-799 | -21.6 to +10.2 | 17.8 | 7 pass, 1 fails (-21.6, by 3.8) |
| tt-fluid with the multigrid pressure solve, Blackhole Galaxy, eight 2-chip runs pooled | 201-799 | -8.0 +- 5.9 | 12.5 | pass |
| the eight one by one | 201-799 | -33.7 to +9.1 | 17.8 | 7 pass, 1 fails (-33.7) |
| tt-fluid with the multigrid pressure solve and `--usolve jacobi3 --tsolve jacobi`, Blackhole Galaxy, eight 2-chip runs pooled | 201-799 | -4.2 +- 4.7 | 12.5 | pass |
| the eight one by one | 201-799 | -10.0 to +3.7 | 17.8 | 8 pass |
| the build before the fp32 omega floor, seven 4-chip runs pooled | 201-799 | -3.3 +- 4.9 | 12.5 | pass |
| the seven one by one | 201-799 | -17.8 to +7.0 | 17.8 | 6 pass, 1 fails (-17.8, by 0.03) |
| that build, Blackhole Galaxy, 2 chips | 201-3499 | -3.1 | 17.8 | pass |
| that build, QuietBox 2 board A, 2 chips | 201-1899 | -17.0 | 17.8 | pass, by 0.8 |
| all nine runs of that build pooled | as above | -5.7 +- 4.6 | 12.5 | pass |

One failure in 18 correct runs is what a two-sigma band gives, and so is one in seven that misses by 0.03 counts or
one in eight that misses by 3.8. The
two wrong-on-purpose runs show the gate can fail a real solve: with the inlet at 20.2 m/s instead of 20 and the forces
still normalised with 20, SPUMA reads +82.0 counts (`results/nvidia/h100-wrong-inlet`).

The eight Galaxy runs are tt-fluid's grade of record. They ran at once on eight 4-chip blocks of one Blackhole Galaxy,
each from the potentialFoam start with the velocity scaled by 1 +- k x 1e-7 (k = 0 to 4), so they are eight draws of one
fp32 program (`results/tenstorrent/galaxy-blackhole/runs.status` has chips, commit, clock and final state of every
run). Their means spread as the rule predicts (3.4 counts on the pooled mean against 3.1), and the pool reads
-5.7 +- 4.9 against the 12.5 bar.

The build before it floored omega at 1e-15 in fp32 ([below](#a-known-behaviour-of-the-case)). Seven of the same eight
starts ran on it, the eighth went NaN, and they read -3.3 +- 4.9: the two pools differ by 2.4 counts, well inside
their noise, so the floor does not move the drag. The two 2-chip runs are that earlier build on other partitions.
Taken alone, iterations 201-800 of the QuietBox 2 run read -22.8, outside the band for one run; pooled with the other
eight of that build the nine read -5.7 +- 4.6.

The matched-multigrid pressure solve (`--amg`, [tutorial](tutorial.md) Part 2) changes the trajectory, so it has
its own pool: eight 2-chip runs at once on one Blackhole Galaxy, from the same eight starts (`glx5k_*.hist.json`). They
read -8.0 +- 5.9 counts against the 12.5 bar. Their means spread 4.7 counts on the pooled mean where the rule gives 3.1,
mostly from one run at -33.7, and the pooled error is the wider of the two. These runs do not pass the iteration-5
check: PCG with a multigrid preconditioner takes a few large steps where the Jacobi one takes many small ones, so a
start 1e-7 away is already 9 counts off by iteration 5. `--draws` pools runs of the same images from such starts
without that check and prints the distance. It is the caller's statement that the runs are one program, so it belongs
with runs whose image digests are equal, as these are. Changes that leave the final state bitwise equal to these runs
(the later assembly and kernel changes were accepted on that test) carry this grade.

The Galaxy row in the cost table is a later build, `c305a9f`, started from the same `potentialFoam` field as the GPU
runs (`k2main_draws_pool.grade`). Nine draws pool to -7.7 +- 4.6 counts (Cl +1.9) against the 12.5 bar, on 5391
iterations, with all eight cross-tray pairs bit-identical. The grade is a pass.

```bash
G=results/tenstorrent/galaxy-blackhole
python3 bench/cdgrade.py --draws --run $G/k2main_0-1.hist.json:0 $(for f in $G/k2main_d[1-8].hist.json; do echo --pool $f:0; done)
```

`--usolve jacobi3 --tsolve jacobi` replaces the Krylov solves of U, k and omega with Jacobi sweeps and changes the
trajectory again. An earlier Galaxy batch (`glx7c`, no longer in the cost table) ran it: sixteen cases, the same eight starts
twice, each start ending in the same final state on both of its chip pairs. One history per start is in the
repository (`glx7c_*.hist.json`), and the eight pool to -4.2 +- 4.7 counts against the 12.5 bar. The two later batches
(`lock3`, `lock5`) ended every case in the same final state as `glx7c` (the `.sha` files), so they
carry this grade. So do the two QuietBox 2 runs of the cost table: `qb2a_H1_A.hist.json` and `qb2a_H2_A.hist.json`
are byte-equal to `glx7c_0-1.hist.json` and `glx7c_20-21.hist.json`, the Galaxy's runs from the same two starts
(`cmp` shows it). Alone the two read +3.7 and -4.3 counts.

```bash
G=results/tenstorrent/galaxy-blackhole; Q=results/tenstorrent/quietbox2-p300x4
python3 bench/cdgrade.py --run $G/glx3_2_0-1-4-5.hist.json:0 $(for f in $G/glx3_2_[1-9]*.hist.json; do echo --pool $f:0; done)
python3 bench/cdgrade.py --draws --run $G/glx5k_0-1.hist.json:0 $(for f in $G/glx5k_[1-9]*.hist.json; do echo --pool $f:0; done)
python3 bench/cdgrade.py --draws --run $G/glx7c_0-1.hist.json:0 $(for f in $G/glx7c_[1-9]*.hist.json; do echo --pool $f:0; done)
# the build before the fp32 omega floor: its seven Galaxy runs, then all nine
python3 bench/cdgrade.py --run $G/d_l0_b0.hist.json:0 $(for f in $G/glx1_*.hist.json; do echo --pool $f:0; done)
python3 bench/cdgrade.py --run $G/d_l0_b0.hist.json:0 $(for f in $G/glx1_*.hist.json; do echo --pool $f:0; done) \
    --pool $(for i in 1 2 3 4 5 6 7; do echo $G/hC_$i.hist.json:$(((i - 1) * 500)); done) \
    --pool $Q/qb2k2_D1A.hist.json:0 $Q/qb2k2_D2A.hist.json:800
```

The v0.1.0 QuietBox 2 runs in the cost table (`vq3_A`, `vq3_B`) ran a later build with three performance changes (gather
order, a gather tile cache and fused SpMV row products). Each change was accepted only if the final state after 800
iterations stayed bitwise equal, so the cost runs follow the board A history above; `vq3.status` records the bitwise
comparison of both boards' final states against two earlier builds.

### GPU codes against OpenFOAM fp64

The GPU rows in the cost tables are graded the same way (`bench/cdgrade.py`, window 201-800). `brae` on one H100 with the
shipped dictionary: Cd -1.3, Cl -2.4 counts, pass (`results/nvidia/h100-1gpu/`). The tuned dictionary on 3 cases per H100:
Cd +3.2, Cl +12.7 counts, pass (`results/nvidia/h100-brae/`). One RTX PRO 6000 with the tuned dictionary: Cd -14.6, Cl -13.4
counts, pass (`results/nvidia/rtx-pro-6000-tuned/`). SPUMA MPI on 8 PRO 6000: Cd -1.0, Cl -9.4 counts, pass. Single runs
are graded against the 17.8 count one-run band.

### A known behaviour of the case

HPC_motorbike Small has gone NaN on the device in two cases: after about 2,200 iterations on a 1x2 block, and in
iteration 337 of one of nine start states on a 2x2 block. Device states around both events and a host replay of the
first show the chain. The explicit non-orthogonal correction of omega's laplacian pulls a pocket of cells below zero.
`bound()` gives a cell whose face neighbours are all negative exactly the floor `omegaMin`. The cross-diffusion source
divides by omega, so one iteration later that cell is near 1e18 when the floor is 1e-15 (8.0e17 and 3.7e18 in the two
events). In the next omega solve PBiCGStab's dot product `r0 . r` leaves the fp32 range and the fields are NaN from
there on; the same solve carried out in double precision stays finite.

The floor was OpenFOAM's double-precision `SMALL` in single-precision arithmetic. OpenFOAM's single-precision `SMALL`
is 1e-6 (ESI `floatScalarSMALL`), and tt-fluid now floors omega there when it computes in fp32 (1e-15 in fp64;
`omegaMin` and `kMin` in the RAS dictionary override the defaults). With that floor the start that went NaN in
iteration 337 runs all 800 iterations, like the seven beside it (the eight runs above). A run whose residuals still
become non-finite ends in that iteration: the device program leaves its outer loop, and `run_mesh` prints `DIVERGED`
with the iteration, saves the state and exits with code 4. On a Blackhole 2x2 block a Small run started with one NaN
cell stopped after its first iteration, 1.5 s of device time. `tests/test_diverge.py` reproduces the chain on
pitzDaily, from the pocket to the NaN.

## 4. Drag and lift against OpenFOAM (occDrivAer, coarse mesh)

occDrivAer is the DrivAer notchback car from the OpenFOAM HPC Technical Committee with ESI's case setup: 47 wall
patches with wall functions, k-omega SST and a moving-ground slip floor. `cases/occDrivAer/setup.sh` builds the
1,606,238-cell coarse mesh and a potentialFoam start that is bitwise identical to the start of the OpenFOAM reference run.

Like the motorbike, this case does not settle under SIMPLE. OpenFOAM's own Cd has a standard deviation of about 70
counts per iteration over iterations 1001-4000, and its 1000-iteration window means drift from 0.27279 to 0.27172.
The device ran iterations 1-3999 from that start on one Blackhole chip at 1350 MHz (`aiclk.log`).

The first reference was a single serial OpenFOAM v2412 run in fp64. Against it the device reads +15.0 counts over
iterations 1001-3999, a 0.5 % difference, and the gap opens after iteration 2000. To find out whether that is the
device or the flow, OpenFOAM was restarted from its own iteration-1000 fields on 8 MPI ranks, once with the case's own
solver settings (only the domain decomposition changes, so only the order of floating-point sums) and once with linear
solvers like the device's (PCG with a GAMG preconditioner for p, diagonal PBiCGStab for U, k and omega, same
tolerances).

Mean Cd per window in counts against the serial OpenFOAM run over the same iterations (serial means: 0.27279,
0.27232, 0.27174, 0.27228):

| run | 1001-2000 | 2001-3000 | 3001-3999 | 1001-3999 |
|---|---|---|---|---|
| OpenFOAM v2412 fp64, serial | 0 | 0 | 0 | 0 |
| OpenFOAM, 8 ranks, case solvers | +3.6 | +19.5 | +22.8 | +15.1 |
| OpenFOAM, 8 ranks, device-like solvers | +11.2 | +13.1 | +18.2 | +14.0 |
| tt-fluid, one Blackhole chip, fp32 | +3.3 | +20.4 | +21.3 | +15.0 |

One-sigma errors are 4 to 11 counts per 1000-iteration window and about 5 counts over 1001-3999.

OpenFOAM against itself moves as much as the device does, with the same onset after iteration 2000: restarting on 8
ranks is enough to put the flow on a different trajectory. Against the 8-rank OpenFOAM run with the case's solvers the
device is within 1 count in every window (-0.3, +0.9, +1.0; +0.5 over 1001-3999), and within 2.0 counts of the run with
device-like solvers over 1001-3999. Two OpenFOAM runs of this case differ by 15 counts, so nothing below that can be
asked of the device; its Cd sits inside that spread. Lift agrees within its noise (+5.5 +- 15.8 counts against serial).

Reproduce:

```bash
T=results/tenstorrent/occdrivaer-coarse; O=results/openfoam/occdrivaer-coarse
for ref in serial p8 p8dev; do
  python3 bench/cdgrade.py --means --run $T/dev.hist.json:0 --ref $O/$ref.dat --from 1001 --to 3999
done
```

`--means` prints the window means of both runs with their batch errors and no grade: the band of section 3 is measured
on the motorbike and does not carry over to another case. Once a case has a band of its own, `--band N` grades Cd against
max(N, 2 sigma) counts and exits 1 on a fail.

The device run was split into checkpointed segments on two chips; a second chip run with different segment lengths
is bitwise identical to it through iteration 3199, so restarts are exact.

### occDrivAer 65.33 M (32 Blackhole chips)

The OHC-1 / HPC TC B10 65,334,765-cell `occDrivAer` mesh (unmodified `simpleFoam` + `kOmegaSST`, started from the
same `potentialFoam` fields) ran 1,000 SIMPLE iterations across all 32 chips of one Blackhole Galaxy (`4x8 --block2d
--blocks --amg-global --red2-joint 1 --l1 1 --lsplit 1 --page 16 --gcache -1`, AICLK 1337 to 1350 MHz, 2 repeats,
0 aborted cores, byte-identical 7.48 GB end states `2f865e1737df` and histories `d19cdf95901e`). Against 16-rank
OpenFOAM v2412 fp64 on the same mesh (`bench/cdgrade.py --means --from 201 --to 999 --band 12.5`):

- `Cd` (iterations 201 to 999): tt-fluid `0.27144 +- 11.4` counts vs OpenFOAM `0.27115 +- 13.6` counts, difference
  `+2.9 +- 17.7` counts (1 sigma, batch means), PASS against the 35.4-count band.
- `Cl` (iterations 201 to 999): tt-fluid `0.08398 +- 40.4` counts vs OpenFOAM `0.08686 +- 45.7` counts, difference
  `-28.8 +- 61.0` counts (within 0.5 sigma).
- Broken arm: shifting `Cd` by +40 counts reads `+42.9 +- 17.7` counts, FAIL (exit 1).

## 5. Transient solvers against OpenFOAM v2412 (icoFoam, pisoFoam, pimpleFoam)

Error is the largest difference over the internal field divided by the largest reference value. Every reference is
OpenFOAM v2412 in double precision.

The numpy solver in fp64, started from OpenFOAM's own state and solved to 1e-14, reproduces single time steps to
rounding: icoFoam on the cavity tutorial 2.1e-14 (Euler and backward), pisoFoam and pimpleFoam with k-omega SST on
pitzDaily 6.3e-13. These are tests (`tests/test_transient.py`, bar 1e-9), and so are their controls: with the old-time
velocity dropped from the time derivative the same step is 0.43 off, and it fails.

pimpleFoam with three outer correctors and the momentum equation relaxed by 0.7 (1 in the final corrector) follows
OpenFOAM from the tutorial's initial fields to 1.3e-11 over five steps; with two correctors or without the relaxation
it is more than 1e-4 off. With `adjustTimeStep yes` (maxCo 0.5) the CPU solver takes OpenFOAM's time steps (1.2e-5,
5.42e-6, 5.59e-6 s, ...) to 2e-12 and its fields to 1.3e-10 over twelve steps, Euler and backward; a fixed step fails
that test. The device runs both. On one Blackhole chip,
100 adjustable steps of that case (k-omega SST, maxCo 0.5, p solved to 1e-6 and the other fields to 1e-7) are U 9.8e-6,
p 8.1e-5, k 6.6e-5, omega 9.7e-6 and nut 1.5e-4 from OpenFOAM's 100th step (bar 5e-4), and the 100th time step is
OpenFOAM's to 9e-7 (bar 1e-4); the third, where OpenFOAM has cut the step to 5.59e-6 s, to 6e-6. Against OpenFOAM's
fixed-step run at 1e-3 s the same state is 0.30 off in U, and fails. 22.8 ms per time step at 1350 MHz. An
adjustable-step run cannot start from a saved state on the device yet.

The backward scheme in the device program, on the emulator in fp32: the cavity after 5 steps is 1.9e-6 from
OpenFOAM's backward run (bar 5e-6), and the same program with Euler is 2.5e-2 from it, which fails. The chip row is
in the table below. With k-omega SST on pitzDaily the numpy solver in fp64 follows OpenFOAM's backward run over the
first 5 steps from the tutorial's initial fields to 2.6e-11.

On one Blackhole chip (fp32):

| case | compared at | error | bar |
|---|---|---|---|
| icoFoam, cavity tutorial, 400 cells | t = 0.5 s, 100 steps | U 3.7e-7, p 1.9e-6 | 5e-6 |
| pimpleFoam and pisoFoam, pitzDaily with k-omega SST, 12,225 cells, from the tutorial's initial fields | t = 1e-3 s, 100 steps of 1e-5 s | U 1.5e-5, p 5.6e-5, k 1.1e-4, omega 8.8e-6, nut 2.7e-4 | 5e-4 |
| icoFoam, HPC lid-driven cavity 3D, 1 M cells | 15 steps | U 9.1e-5, p 7.7e-4 | U 1.2e-3, p 9.1e-3 |
| icoFoam, HPC lid-driven cavity 3D, 8 M cells, one case on four chips | 15 steps | U 1.0e-3, p 7.2e-3 | U 1.3e-3, p 9.3e-3 |
| pimpleFoam, same case with the backward time scheme | t = 1e-3 s, 100 steps | U 2.3e-5, p 2.0e-5, k 1.3e-4, omega 2.0e-5, nut 2.5e-4 | 5e-4 |
| pimpleFoam, same case as an LES (Smagorinsky, delta cubeRootVol, nut zeroGradient on the walls) | t = 1e-3 s, 100 steps | U 2.0e-5, p 4.0e-5, nut 1.1e-5 | 5e-4 |
| pimpleFoam, the k-omega SST case with 3 outer correctors and U relaxed by 0.7 (1 in the final corrector) | t = 1e-3 s, 100 steps | U 9.8e-6, p 2.5e-5, k 1.0e-4, omega 9.0e-6, nut 1.1e-4 | 5e-4 |
| same as an LES with WALE | t = 1e-3 s, 100 steps | U 2.2e-5, p 3.8e-5, nut 2.0e-5 | 5e-4 |
| same as an LES with kEqn | t = 1e-3 s, 100 steps | U 1.2e-5, p 2.3e-5, k 1.1e-5, nut 6.2e-6 | 5e-4 |
| the Smagorinsky case with `fieldAverage` over the 100 steps | t = 1e-3 s | UMean 2.3e-5, pMean 3.9e-6, UPrime2Mean 2.8e-5, pPrime2Mean 2.5e-4 | 5e-4 |
| control: the 8 M cavity's start fields against the same reference | 15 steps | U 1, p 1 | fails, as it must |
| control: the device program without the old-time value, cavity / pitzDaily | as above | U 0.41 / U 1.35 | fails, as it must |
| control: the LES state against the k-omega SST reference | as above | U 0.45, nut 1.0 | fails, as it must |
| control: the WALE and kEqn states against the Smagorinsky reference | as above | nut 1.0 / nut 0.30 | fails, as it must |
| control: the 3-corrector state against the one-corrector reference | as above | U 0.040, nut 0.033 | fails, as it must |
| control: the 100-step means against OpenFOAM's means after 5 steps | as above | UMean 0.70, pMean 0.95 | fails, as it must |
| pisoFoam, OpenFOAM's LES pitzDaily tutorial as shipped (dynamicKEqn, turbulentInlet, backward) | 0.5 s, 50,000 steps; profiles of the mean velocity and the Reynolds stresses over 0.1 to 0.5 s | 95th percentile 1.78 batch errors, median 0.63 | 3 batch errors |
| control: the same device run against OpenFOAM with k-omega SST | as above | 17.8 batch errors | fails, as it must |
| the same tutorial with `LESModel Smagorinsky`, against OpenFOAM with Smagorinsky | as above | 95th percentile 1.40 batch errors, median 0.33 | 3 batch errors |
| the same tutorial with `LESModel WALE`, against OpenFOAM with WALE | as above | 95th percentile 1.73 batch errors, median 0.51 | 3 batch errors |
| control: the Smagorinsky and WALE device runs against OpenFOAM with k-omega SST | as above | 35.3 / 14.4 batch errors | fails, as it must |
| pimpleFoam, HPC conicalDiffuser 3M LES (WALE, cubeRootVol, backward, filteredLinear3V 0.1, nutUSpaldingWallFunction), 2,928,128 cells, 4 Blackhole chips | 100 steps from developed state (t = 0.001 to 0.002 s) | dp 0.49 %, U L2 0.0008 %, p L2 0.57 %, nut L2 0.047 % | dp 1 %, U 1 %, p 2 % |
| pimpleFoam, HPC conicalDiffuser 3M LES, 2,928,128 cells, 1 Blackhole chip (`part=chip`, `agg=2`, `mc=16000`) | 100 steps from developed state (t = 0.001 to 0.002 s) | dp 0.71 %, U L2 0.31 %, p L2 0.98 %, nut L2 0.51 % | dp 1 %, U 1 %, p 2 % |
| the same case through the default `ttfluid run` profile, 1 Blackhole chip (BiCGStab momentum solve, picked automatically for wall-resolved 3D PISO/PIMPLE meshes) | as above, 306.3 s per 100 steps at AICLK 1350 MHz, 2 runs bit-identical | dp 0.98 %, U L2 0.021 %, p L2 1.07 %, nut L2 0.056 % | dp 1 %, U 1 %, p 2 % |
| control: same 3M case with upwind velocity convection (4 chips / 1 chip) | as above | U L2 1.30 % / 1.35 %, nut L2 40.86 % / 40.82 % | fails, as it must |

The pitzDaily bar is five times what OpenFOAM itself moves between solver tolerances of 1e-13 and the case's 1e-6 to
1e-7. In the first steps of that case fp32 is further off (nut 3e-3 after 5 steps): the flow starts impulsively, the
first pressure field is 1.8e5, and its rounding error reaches nut through the strain rate. It decays as the start-up does.

The LES tutorial is not compared cell by cell: a turbulent trajectory in fp32 leaves the fp64 one within a few
hundred steps, and so do two fp64 runs that differ in the last digit. What is compared is the statistics. Both runs
average U from the start; the means over 0.1 to 0.5 s are cut into 8 batches of 0.05 s, and on the tutorial's seven
sample lines the mean velocity (x, y) and the Reynolds stresses (xx, yy, xy) are compared point by point in units of
the batch error of the difference, 1,995 points in all. The bar is 3 at the 95th percentile. Two OpenFOAM v2412 runs
whose start fields differ by 1e-6 m/s read 2.12, and their batch-mean profiles differ by up to 1.8 m/s of the 10 m/s
inlet velocity, so that is the spread the bar has to allow; OpenFOAM with k-omega SST reads 15.9 against the LES and
fails. One Blackhole chip reads 1.78 (25.1 ms per time step at 1350 MHz, ten runs of 5,000 steps, each started from
the state of the one before). The inlet's random fluctuations come from a different generator on the device than
OpenFOAM's, with the same distribution. `bench/profilegrade.py REF RUN` prints the grade.

With only `LESModel` changed in the tutorial, the chip reads 1.40 against OpenFOAM's Smagorinsky run and 1.73 against
its WALE run (24.2 ms per time step each). The grade tells Smagorinsky from the other two models on this mesh:
OpenFOAM's own Smagorinsky run reads 10.4 against its dynamicKEqn run, and the chip's Smagorinsky run reads 10.0
against it. WALE and dynamicKEqn are within each other's batch error here (OpenFOAM against OpenFOAM 2.16, the chip's
WALE run against OpenFOAM's dynamicKEqn 2.23), so for WALE the k-omega SST run is the control.

The HPC cavity is a benchmark that fixes the pressure solver at 67 PCG iterations, which does not converge it (the
residual falls from 0.20 to 0.029), so its fields depend on the preconditioner. tt-fluid instead solves the pressure
to the residual OpenFOAM's 67 iterations reach, and is compared with a converged OpenFOAM run of the same case. The
bar is how far OpenFOAM's own 67-iteration run is from that converged run. `bench/fieldgrade.py RUN REF --bar U=1.24e-3 --bar p=9.1e-3`
prints the grade for a device state or an OpenFOAM time directory. The 8M case (200^3 cells, 116 iterations,
deltaT 5e-4) has the bar U 1.31e-3, p 9.31e-3; one Blackhole chip, solving p to relTol 0.0518 (the GPU baseline's
setting), reads U 1.03e-3, p 7.32e-3 at step 15.

For 3D industrial LES, tt-fluid runs the HPC Technical Committee `pimpleFoam/LES/conicalDiffuser/3M/fixedTol` case
(2,928,128 cells, WALE, `cubeRootVol`, `backward`, `filteredLinear3V 0.1`, `nutUSpaldingWallFunction`, `fixedMean`
outlet pressure, `inletOutlet` outlet velocity, `deltaT = 1e-5 s`). Two dictionary adaptations are applied on both
sides: `codedFixedValue` on `inlet` and `rotSwirlWall` is replaced by OpenFOAM v2412's evaluated `fixedValue` swirl
profile, and `p maxIter` is raised from 25 to 500 so both OpenFOAM and the matched-AMG pressure solver converge to the
case tolerances (`1e-5`, `relTol 0.05`, `pFinal relTol 0`). On a 2,160-cell 3D conicalDiffuser with the same patches,
schemes and wall functions (`tests/test_les3d.py`), five host fp64 steps at 1e-14 solves match OpenFOAM v2412 to
9.8e-14 in U, 1.1e-12 in p and 4.7e-13 in nut (bar 1e-9; laminar, linear, upwind, `filteredLinear3V 1.0` and a frozen
wall function all fail above 4.7e-2). On the 2,928,128-cell mesh across four Blackhole chips (`1x4`, `--amg-global`,
symmetric Chebyshev W-cycle with true-residual CG restart `rst=8`, AICLK 1343 to 1350 MHz, 3 repeats, 328.8 s per 100
steps = 3.29 s per time step, 0 aborted cores, digest `06528f99f91a`), 100 steps from the developed state at
t = 0.001 s match OpenFOAM v2412 fp64 (8-rank hierarchical vs simple floor 0.0): area-weighted inlet-to-outlet pressure
drop -48.642 vs -48.882 (0.49 % error, bar 1 %), U L2 0.0008 % (bar 1 %), p L2 0.57 % (bar 2 %) and nut L2 0.047 %.
The upwind control on the same 4 chips fails at U L2 1.30 % and nut L2 40.86 %. Using chip-level matched-AMG
coarsening (`part=chip,agg=2,mc=16000,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=16,ac=50,w=1.35,rst=8`), the same
2,928,128-cell case runs on one Blackhole chip (AICLK 1350 MHz, 3 repeats on chip 0 plus 2 on chip 1, 280.6 s mean
wall / 280.0 s device time per 100 steps, 0 aborted cores, all 5 runs bit-identical digest `2f38736fc700`), reading
dp -48.537 vs -48.882 (0.71 % error), U L2 0.31 %, p L2 0.98 % and nut L2 0.51 %; the 1-chip upwind control fails at
U L2 1.35 % and nut L2 40.82 %. Starting from the t = 0 impulsive state
(`U = 0, p = 0`) produces a step-1 pressure spike of 1.8e6 where single-precision SpMV rounding reaches 98.6 % of the
initial residual; that impulsive-start window misses the bar (dp 14.37 %, U L2 7.09 %, p L2 11.98 %) and is not
graded as a pass.

## 6. interFoam against OpenFOAM v2412 (damBreak, laminar and k-epsilon; DTCHull, k-omega SST)

The case is the damBreak tutorial (`cases/damBreak`, 2,268 cells): a water
column collapses under gravity, runs along the floor, hits an obstacle and splashes. Every reference is OpenFOAM v2412
in double precision. Error is the largest difference over the internal field divided by the largest reference value.

**Single steps.** The numpy solver in fp64, started from OpenFOAM's state at rest and at t = 0.2 s and solved tightly,
reproduces OpenFOAM's time steps to below 1e-9 in alpha.water, U and p_rgh, with face loops and with the cell-centric
operators the device program is traced from (`tests/test_interfoam.py`). The controls fail the same test: without
interface compression alpha is 3.4e-2 off, without the MULES limiter 4.1e-2, with sigma = 0 the velocity 2.4e-3.
With `momentumPredictor yes` in both codes the steps agree to 1e-10 (U), and skipping the predictor then is 2.5e-4 off.
The chip rows below ran the tutorial's setting, predictor off. With the predictor on the chip is within 1.3e-6 (U) of the
fp64 solver run with the predictor at the chip's solve tolerance, and 3.9e-4 from the one without it.

**The device program.** Two steps from OpenFOAM's t = 0.2 s state (dt 0.0005 s, solves to 1e-7), one Blackhole chip
of a Galaxy, fp32:

| | alpha.water | U | p_rgh | alpha bounds |
|---|---|---|---|---|
| chip against OpenFOAM | 6.2e-6 | 3.2e-4 | 1.0e-4 | -5.1e-8, 1 + 2.4e-7 |
| chip against the fp32 emulator | 1.1e-6 (worst field) | | | iteration counts equal |
| fp32 emulator against the fp64 numpy solver, same solve tolerance | 3.3e-7 | 3.3e-6 | 3.4e-6 | |
| chip, interface compression off | 6.0e-2 | 1.9e-1 | 4.0e-2 | fails |
| chip, MULES limiter skipped | 8.4e-2 | 6.8e-1 | 6.6e-2 | -0.037, 1.020: unbounded, fails |

The 1e-4 in U and p_rgh against OpenFOAM is the 1e-7 solve tolerance of both runs, not precision: against the fp64
solver at the same tolerance the fp32 program is 3e-6. Bars in the test: alpha 3e-6, U and p_rgh 3e-5 against the fp64
solver. The two failing arms are `--broken-arm no-compression` and `--broken-arm no-limiter` of `ttfluid.device.run_mesh`.

**The water front.** From rest with a fixed step of 0.0005 s, the chip against OpenFOAM run with the same fixed step
(the tutorial's adjustable step is a CPU-solver feature; OpenFOAM's own fixed-step and adjustable runs differ after
the splash). Front: the last alpha = 0.5 crossing along the floor, in % of the tank length L = 0.584 m. Depth: the
integral of alpha up the left wall, in % of the initial column height 0.292 m. Volume: the integral of alpha.

| t [s] | steps | front chip [m] | front OpenFOAM [m] | front error [% of L] | depth error [% of H] | volume / initial | volume error vs OpenFOAM [%] | mean abs alpha error | alpha min, max - 1 |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 200 | 0.25525 | 0.25525 | +0.000 | +0.000 | 1.0000049 | +0.00049 | 1.19e-06 | -4.3e-10, 3.8e-06 |
| 0.2 | 400 | 0.30206 | 0.30206 | +0.001 | +0.001 | 1.0000108 | +0.00108 | 3.55e-06 | -6.4e-08, 6.8e-06 |
| 0.3 | 600 | 0.30268 | 0.30268 | +0.001 | +0.001 | 1.0000126 | +0.00182 | 2.22e-05 | -4.3e-09, 9.9e-06 |
| 0.4 | 800 | 0.30426 | 0.30426 | +0.000 | +0.001 | 0.9912124 | -0.00318 | 5.75e-04 | -2.1e-11, 1.2e-05 |
| 0.45 | 900 | 0.30434 | 0.30434 | +0.000 | +0.000 | 0.9882510 | +0.04557 | 8.45e-04 | -5.5e-09, 1.2e-05 |
| 1 | 2000 | (no floor crossing) | (none) | | +7.225 | 0.9857184 | +0.00529 | 2.51e-02 | -2.5e-09, 3.8e-06 |

The bar is 0.5 % of L for the front and 0.1 % for the retained volume up to 0.45 s; the chip is at 0.001 % and
0.046 %. The fp64 numpy solver with interface compression off fails both bars in the same run (front 1.06 % of L off
at 0.2 s, volume 0.93 % at 0.45 s). The front reaches the obstacle (x = 0.292 m) at 0.2 s, so after that the floor front only tests the water
held against it; the depth and the volume carry the comparison from there. The volume falls below 1 after 0.3 s
because water leaves through the open top, in OpenFOAM too. After the splash (about 0.5 s) the flow is chaotic and
fp32 and fp64 runs separate cell by cell: at 1 s the mean alpha difference is 2.5e-2 and the wall depth 7 % off, while
the retained volume still agrees to 0.005 %. The fp64 numpy solver with the same fixed step stays on OpenFOAM to 3.3e-8
in mean alpha at 1 s, so that separation is precision in a chaotic flow, not the algorithm. alpha stays within 1.2e-5
of [0, 1] over all 2,000 steps.

**One million cells on one chip.** damBreak with the blockMesh counts times 21 (1,000,188 cells, deltaT 2e-5 s fixed,
the tutorial's solver tolerances, from rest), pressure by PCG with the matched multigrid, against OpenFOAM v2412 fp64
on the same mesh and step:

| steps | alpha.water | U | p_rgh | device time, one Blackhole chip (n=3, aiclk 1350) |
|---|---|---|---|---|
| 5 | 2.2e-4 | 5.5e-2 | 2.4e-4 | 411.9 ms |
| 15 | 5.8e-5 | 8.5e-3 | 1.3e-4 | 986.1 ms, 65.7 ms a step |
| 600 | 8.7e-3 | 2.5e-1 | 3.6e-3 | 38,579.9 ms, 64.3 ms a step |

U is relative to OpenFOAM's largest velocity, which is 0.064 m/s after 5 steps and 0.083 m/s after 15: the flow is
starting from rest, so the velocity is small against the pressure (2,900 Pa) it is corrected from. No bar was set for
this table before it was measured, and the share of the solve tolerance in the U column (the first two pressure
correctors stop at a relative 0.05 in both codes, with different preconditioners) has not been separated from fp32.
As a control, the chip's field after 5 steps is 0.37 from OpenFOAM's after 15. The 5 and 600 step rows were timed on a
build that took 1003.2 ms for the 15 steps.

After 600 steps (t = 0.012 s, the column's foot has started to move) no cell's alpha is more than 0.01 from
OpenFOAM's, the mean difference is 7.8e-7 and the water volume agrees to 2.8e-6; on the chip alpha stays within 4.2e-6
of [0, 1]. The velocity does not agree everywhere: in the water it is within 0.7 % of the largest water velocity and
the rms difference over all cells is 1.0 % of the rms velocity, but in 40 air cells at the foot of the column, where
the air is pushed out along the floor at 0.47 m/s, it is off by more than 10 % of that (worst cell 23 %). Against
OpenFOAM's state 100 steps earlier the same chip field is 0.78 off in alpha and 0.62 in U. Whether the air jet's
difference is fp32 or the solve tolerance is not separated, as above. With Jacobi-preconditioned PCG instead of the
multigrid the same 15 steps take 5,931 ms (395 ms a step).

**32 cases on a Blackhole Galaxy.** The same 600 steps as 32 one-chip cases at once, one process a chip, three
batches of two runs each (192 runs, aiclk 1350 on all 32 chips during batches 2 and 3, one chip at 1343 in a sample of
batch 1): the slowest run took 38.62 s of wall time (38,584.9 ms on the device), 64.4 ms a step, and the runs differ
by 0.16 %. A chip in a full box is as fast as a chip alone. All 32 alpha fields are bitwise the single-chip run's.
One simulated second of this case (50,000 steps) is 0.89 h of the box for 32 cases, 0.224 $ a case at the box's
8.04 $/h (`bench/per_dollar.py`). There is no GPU number to set against it yet.

**The settings beside the tutorial's.** Each entry below was graded by running OpenFOAM with it and the solver with
it, from OpenFOAM's state at t = 0.2 s with every solve at 1e-14, on both the face and the cell-centric form (bar
1e-9). The arm is the solver reading the entry as the tutorial's value: it has to miss the bar by orders. The schemes
for non-orthogonal meshes were graded on the same case with its points sheared by 16.7 degrees. The last column is the
device program in single precision on the emulator against the double-precision solver, two steps at 1e-7 solves
(alpha, U, p_rgh; bars 3e-6, 3e-5, 3e-5).

| entry | worst field against OpenFOAM | read as the tutorial's | emulator |
|---|---|---|---|
| `MULESCorr no` | 2.2e-13 | alpha 7.0e-3 | 1.0e-7, 1.6e-6, 2.7e-6 |
| `nAlphaSubCycles 2` | 1.9e-10 | alpha 5.4e-3 | 8.7e-7, 3.0e-6, 3.1e-6 (3 sub-cycles) |
| `MULESCorr no`, `nAlphaSubCycles 3` | 2.2e-13 | alpha 5.0e-3 | 2.6e-7, 2.7e-6, 2.1e-6 |
| `nOuterCorrectors 3` | 4.3e-11 | U 7.0e-3 | 3.5e-7, 8.1e-7, 2.5e-6 |
| `alpha.water` capped at one sweep, `alpha.waterFinal` tight (the predictor of the final outer corrector reads the Final entry) | 9.7e-11 | U 1.1e-1 (Final entry ignored) | |
| laplacian and snGrad `orthogonal` | 1.4e-10 | U 1.4e-2 | 5.3e-7, 2.0e-6, 2.5e-6 |
| `uncorrected` | 1.4e-10 | U 1.4e-2 | 5.3e-7, 2.7e-6, 3.9e-6 |
| `limited corrected 0.33` | 1.4e-10 | U 1.6e-2 | 5.2e-7, 1.8e-6, 3.5e-6 |
| `nNonOrthogonalCorrectors 1` | 1.3e-10 | U 6.3e-4 | 5.1e-7, 2.5e-6, 3.8e-6 |
| `limited corrected 0.33`, `nNonOrthogonalCorrectors 2` | 1.3e-10 | U 3.8e-5 (one of two) | 5.4e-7, 4.4e-7, 3.5e-6 |
| `div(rhoPhi,U) Gauss vanLeerV` | 1.1e-10 | U 3.2e-2 | 3.7e-7, 1.8e-6, 2.7e-6 |
| `div(rhoPhi,U) Gauss limitedLinear 0.2` | 1.0e-10 | U 3.8e-2 | 5.0e-7, 1.2e-6, 2.3e-6 |
| `div(phirb,alpha) Gauss vanLeer` | 4.3e-11 | U 1.2e-1 | 3.2e-7, 1.3e-6, 4.1e-6 |
| `div(phirb,alpha) Gauss interfaceCompression` | 4.6e-11 | U 1.3e-1 | 2.9e-7, 2.1e-6, 2.6e-6 |
| `constantAlphaContactAngle` walls (45 degrees, `limit gradient`), `MULESCorr no`, 2 sub-cycles | 2.2e-13 | U 7.6e-3 (walls read as `zeroGradient`) | 1.3e-7, 1.5e-6, 3.7e-6 |
| the same walls, `MULESCorr yes` | 9.7e-11 | U 7.6e-3 | 3.3e-7, 2.4e-6, 3.8e-6 |

On one Blackhole chip (anx-glx chip 29, aiclk 1350, 3 runs of 2 damBreak steps from OpenFOAM's 0.2 s state, fp32, solves 1e-7):

| entries on the chip | chip vs fp32 emulator (bar 1e-5) | chip vs fp64 host (bars 3e-6, 3e-5, 3e-5) | chip vs OpenFOAM v2412 | failing arm | sha |
|---|---|---|---|---|---|
| `MULESCorr no`, 3 sub-cycles | 9.5e-7, 2.2e-6, 5.4e-6 | 9.9e-7, 6.9e-7, 5.6e-6 | 9.9e-7, 6.9e-7, 5.6e-6 | graded as the tutorial's entries: alpha 1.2e-2 | 9b35ad9 |
| the tutorial's entries (`MULESCorr yes`, 1 sub-cycle) | 4.2e-7, 1.7e-6, 5.0e-6 | 6.6e-7, 1.2e-6, 3.0e-6 | | | 9b35ad9 |
| 45 degree contact-angle walls, `MULESCorr no`, 2 sub-cycles | 4.2e-7, 1.1e-6, 3.3e-6 | 4.2e-7, 7.2e-7, 2.7e-6 | 4.2e-7, 7.1e-7, 2.7e-6 | walls read as `zeroGradient`: alpha 1.8e-3 | 59734d3 |

| `nOuterCorrectors 3` (run with `--nwin 4096`) | 4.8e-7, 2.9e-6, 3.4e-6 | 4.8e-7, 2.9e-6, 2.9e-6 | 5.7e-6, 4.3e-4, 6.5e-5 (solves at 1e-7: the fp64 host at 1e-7 reads the same) | graded as one outer corrector: U 1.2e-2 | cecc4cf |

Columns are alpha, U, p_rgh. Three outer correctors fit one chip only with the code read through a window (`--nwin 4096`);
without it the program's circular buffers are 30 KB over the core's L1 region and the run stops before launch, naming the flag.
The other rows of the table above are emulator readings.

The contact-angle wall is also graded on its own tutorial, capillaryRise (20 x 400 cells, 1 mm wide): from rest 7.6e-14 and from a
developed meniscus 3.6e-14 against OpenFOAM, with the wall read as `zeroGradient` p_rgh off by 5.7. On the emulator that case reads
alpha 2.0e-7 and U 4.4e-7 against the fp64 solver but p_rgh 3.2e-5, just over the 3e-5 bar: the fp32 solver on the host alone is
1.9e-5 from fp64 there. A reference height (`--h-ref auto`, which carries a fixedValue p_rgh patch such as
the inlet here) does not help: the fitted level is 0.5 mm, there is no deep column to take out, and the emulator reads p_rgh
3.7e-5. capillaryRise in single precision is therefore a known miss of the p_rgh bar by about 1.2x.

interFoam corrects the flux it starts from: before the first step it solves `laplacian(pcorr) == div(phi)` (solver entry `pcorr`)
and subtracts that flux, so a state written with loose solves, or a case with no `phi` file at all, starts divergence-free. With
that in the solver the tutorial's own capillaryRise state at 0.05 s (flux divergence 2e-7) steps to 2.4e-14 of OpenFOAM; before,
p_rgh was off by 2e-7. damBreak started at 0.2 s with the `phi` file removed agrees to the bar, and with the correction switched
off it does not (tests/test_interfoam.py `test_start_without_a_flux_file`).

Wave patches (`waveVelocity`, `waveAlpha`), three steps from OpenFOAM's state, host fp64 against OpenFOAM, bar 1e-9, both backends:

| case | worst of alpha, U, p_rgh, phi | failing arm, first step |
|---|---|---|
| StokesI inlet during its ramp (active absorption), `shallowWaterAbsorption` outlet, 3 alpha sub-cycles, 100 x 15 cells | 1.4e-10 | both patches frozen at the start values: U 2.8e-2 |
| the same case at 12 s, the wave at the outlet | 4.7e-12 | both frozen U 3.2e-2; the outlet alone U 5.0e-3 |
| StokesII inlet during its ramp, 100 x 11 cells | 7.2e-11 | |
| StokesII at 12 s | 3.0e-12 | read as StokesI: U 0.22 |
| StokesV at 12 s, 150 x 14 cells (during the ramp 1.6e-11) | 1.2e-12 | read as StokesII: U 3.8e-2 |
| Boussinesq solitary wave as the crest enters, 100 x 30 cells | 6.9e-12 | read as Grimshaw: U 0.17 |
| Grimshaw solitary wave, 3D 70 x 4 x 8 cells with an open top whose faces reverse (2 correctors; 3 correctors 4.5e-13, 2 outer correctors 1.5e-12) | under 1e-9 on 3 steps | read as Boussinesq: fails; top reading phi: 3.4e-6 |
| McCowan solitary wave, same mesh | 2.1e-12 | read as Grimshaw: fails |
| cnoidal wave at 12 s, 150 x 14 cells (during the ramp 1.9e-11; elliptic parameter 0.99789999999994516 as in OpenFOAM's log) | 2.9e-12 | read as StokesI: fails |
| stream function wave at 12 s, 200 x 16 cells (during the ramp 7.2e-11) | 1.1e-12 | read as StokesI: fails |
| irregular multi-directional sea, 1482 components, 3D 75 x 4 x 12 cells, at 12 s (at 1 s 4.6e-12) | 1.2e-12 | phases dropped: fails |
| StokesI on the tutorial's own mesh (37,500 cells), from 0.97 s | alpha 5.4e-12, p_rgh 5.5e-12, U 1.2e-9, phi 3.2e-9 (OpenFOAM against itself 9.8e-10): no verdict | both frozen: U 1.7e-2 |

The inlet model is recomputed whenever the time index changes, and alpha sub-cycling changes it: with three sub-cycles the inlet
level and velocity are those of each sub-cycle's own time, then of the new time at the momentum assembly. The water level the
active absorption measures is a sequential sum over the patch faces (the still level sits on a face edge, so the order of the sum
decides which faces count as wet). The references are written with every solve at 1e-18 and PCG: p_rgh carries the 5880 Pa
hydrostatic jump, and at 1e-14 the solver tolerance alone shows as 1e-7 in U. On the tutorial's own mesh the last row is over the
bar by a factor of three in phi; two OpenFOAM runs of that step that differ only in the pressure solver (PCG, GAMG) are themselves
9.8e-10 apart in phi, so the bar sits at OpenFOAM's own spread there. Under the fleet rule for such rows (pass when both are under the bar, fail when ours is over and OpenFOAM's spread is under a tenth of it) the row has no verdict: OpenFOAM is not reproducible from its own state there. StokesV keeps StokesI's wave number in the level and the velocity, as OpenFOAM does: its fifth-order solve supplies the
expansion parameter alone (0.0775691930568 for the tutorial, OpenFOAM's log to 14 digits). The open top of the Grimshaw and McCowan tutorials is a totalPressure patch that names rhoPhi as its flux. Only the alpha
equation writes rhoPhi, so the faces that count as inflow stand through the pressure correctors of an outer corrector while phi
changes under them; the patch reads the flux its entry names and multiplies the dynamic term by the density's patch value. McCowan's
level and constants come from Newton iterations OpenFOAM stops at a residual of 1e-5, repeated here loop for loop. The cnoidal model's elliptic parameter is the best of
OpenFOAM's scan in steps of 1e-4, its elliptic functions the same arithmetic-geometric mean loops. The irregular sea adds its components in the
dictionary's order. All nine laminar/waves tutorials of OpenFOAM v2412 now open on the host.

Wave patches in the device program (`test_wave_program` and one run per model). A wave patch has a part that depends on time
alone (the model's level, its velocity per face and its alpha) and a part that depends on the state (the water level the
absorption measures at the patch). The time part is built on the host as a table with one row per step and per alpha sub-cycle
and travels as state of the program; the absorption is traced, so it reads the level of the device's own fields. Two steps of the
program in single precision (emulator, linear solves at 1e-7) against the fp64 host from OpenFOAM's state, relative to each
field's maximum, bars 3e-6 (alpha), 3e-5 (U), 3e-5 (p_rgh):

| model | alpha | U | p_rgh |
|---|---|---|---|
| StokesI | 2.2e-7 | 1.4e-5 | 1.8e-6 |
| StokesII | 1.7e-7 | 8.3e-6 | 1.7e-7 |
| StokesV | 2.7e-7 | 6.2e-6 | 1.9e-6 |
| Boussinesq | 1.2e-6 | 1.4e-5 | 8.6e-7 |
| Grimshaw | 3.6e-7 | 7.5e-6 | 2.3e-7 |
| McCowan | 3.6e-7 | 5.7e-6 | 2.9e-7 |
| cnoidal | 2.0e-7 | 7.6e-6 | 1.1e-6 |
| streamFunction | 3.3e-7 | 4.7e-6 | 5.3e-7 |
| irregularMultiDirectional | 2.6e-7 | 2.8e-6 | 2.9e-6 |

Failing arms (StokesI): the table held at its first row for both steps, 2.2e-2; no reference height, U 1.96e-4.

The second arm is why these runs set a reference height. A wave flume starts from a deep column of still water, so p_rgh
jumps by rho g h across the surface (5886 Pa in the StokesI tutorial) while the wave moves it by a few pascal, and single
precision loses the wave under the jump. OpenFOAM's hRef removes it: p_rgh = p - rho (gh - ghRef). `InterFoam(h_ref="auto")`
(`--h-ref auto` on the mesh runner) fits the height to the start's p_rgh, weighted by cell volume, or takes a height in
metres; written fields are shifted back, so a written case holds OpenFOAM's p_rgh. It is off unless asked for, and the
damBreak rows above were graded without it.

Limits of the device wave path: a fixed time step only (an adjustable step changes the table's times, and the program refuses
it); one program carries the rows of its own steps, so a run longer than one program's window needs the next table loaded;
the patch level is a plain single-precision sum over the patch.

On one Blackhole chip the coarse StokesI case (1,500 cells, two steps, three runs, aiclk 1350) reads the fp64 solver to
5.1e-7 in alpha, 1.1e-5 in U and 3.1e-6 in p_rgh, inside the bars; the same program built without a reference height
misses them (U 4.9e-4). The Grimshaw case (2,240 cells, 3D) does not fit one chip's circular-buffer memory yet.

### DTCHull: k-omega SST and local time stepping

The case is OpenFOAM's `multiphase/interFoam/RAS/DTCHull` tutorial as shipped: a ship hull (the Duisburg Test Case)
fixed in a stream of water under air, meshed by the tutorial's own Allrun (blockMesh, refineMesh, snappyHexMesh:
845,539 cells), k-omega SST on the mixture with rough-wall functions, and `localEuler`, where every cell advances by
its own time step towards a steady state. The dictionaries are unchanged.

**Single steps.** Each piece was first graded on the damBreak mesh against OpenFOAM v2412 solved tightly, three local
time steps, bar 1e-9, with a control that fails (`tests/test_interfoam.py`): local time stepping (U 2.9e-11; without
smoothing of the time-step field it is 99.99 % off), k-omega SST with rough walls (U 2.6e-11, k 1.2e-13, omega
4.1e-14, nut 6.0e-11; without nut in the momentum equation U is 2.0e-3 off), the hull case's inlet, outlet and
open-top conditions (U 4.1e-11) and the forces function object (pressure force 7.5e-13, viscous 1.0e-14 from
OpenFOAM's `force.dat`). On DTCHull itself the first step from the tutorial's start reads OpenFOAM to 5.8e-13 in U,
7.0e-15 in p_rgh, 2.1e-14 in alpha.water, 3.6e-14 in k, 3.0e-13 in omega, 8.6e-13 in nut and 3.4e-15 in the force on
the hull, and the second step to 1.1e-12 or better in each (fp64 host solver, OpenFOAM's time-step field given).
alpha.water leaves [0, 1] by 5.7e-6 after two steps, as OpenFOAM's does to the digits printed.
Two steps from OpenFOAM's state after 3,900 of its 4,000 iterations, near the steady state, read OpenFOAM to 1.2e-12
or better in every field.

**The time-step field.** OpenFOAM smooths the local time step with a wave that visits faces in an order that depends
on the mesh numbering and on the domain decomposition: OpenFOAM on 4 processors differs from OpenFOAM on one by up to
0.94 % in 405 cells. tt-fluid sweeps all faces at once until no cell changes, which satisfies the same bound between
neighbours (largest ratio 1.060355, bound 1.0605) and is never below the unsmoothed field. Against serial OpenFOAM the
swept field is between -0.85 % and +1.36 % in 11,034 cells and equal elsewhere. Without smoothing the largest ratio is
469.8.

**Cached velocity gradient.** The tutorial's `fvSolution` has `cache { grad(U); }`, with which OpenFOAM's momentum
matrix reuses the velocity gradient the turbulence model computed a step earlier. Both the host solver and the device
program follow that by taking `grad(U)` at the start of each step (before `U` is updated by the momentum or pressure
steps). Without the hold, OpenFOAM's own 101..200 force mean moves by 5.1 %.

**On the chip.** The 845,539-cell case runs on one Blackhole chip in single precision with `--tsolve jacobi` (monotone
Jacobi smoother for `k` and `omega`; non-monotone BiCGStab at the tutorial's `relTol 0.1` blows up in air cells beside
the waterline in both the device program and OpenFOAM v2412 fp64 itself). Over the full 4,000 pseudo-time steps
(80 legs of 50 steps, 745.70 s device time, 0.1864 s per step; 0.2197 s per step over the first 50 steps, n=3;
0.1670 s per step at steady state), `alpha.water` stays in `[-1.7e-6, 1 + 7.5e-6]` (inside OpenFOAM's own
`[-1.1e-3, 1 + 8.1e-4]`) and the wetted hull area matches OpenFOAM to 0.04 % (3.166 vs 3.168 m^2).

Over iterations 3001..4000 the chip (main at 44dae89, 0.1390 s per step, AICLK 1343..1350) reads a mean total x
force on `hull` of -15.425 N (viscous -12.689 N) against OpenFOAM v2412 fp64's -15.317 +- 0.141 N (pressure -2.692 N,
viscous -12.625 N): +0.71 % in total and +0.51 % in viscous drag, inside the 2.0 % bar. The reference (8 ranks) converges every
solve, including the MULES alpha predictor, solved to 1e-14. An earlier reference stopped that predictor after one
`symGaussSeidel` sweep; that run grows spurious air velocity at the
stern waterline (`|U|` up to 26.8 m/s), which raises near-wall `k` and hull shear and lands at -16.894 N, 10.3 % away
from its converged self. Started from that run's iteration-3900 state for 100 steps, the chip still tracks it to
-1.07 % (-16.976 vs -17.159 N), so the chip follows OpenFOAM's equations either way. Both failing arms diverge on the chip:
laminar (`--broken-arm no-sst`) at step 272 and unsmoothed `rDeltaT` (`--broken-arm no-smoothing`) at step 336.

On a filled Blackhole Galaxy (32 one-chip cases at once, 3 batches of 200 steps, 96 runs), the slowest run takes
41.950 s of device time (0.2097 s per step, spread 0.22 % across all 96 runs, all 32 chips bit-identical in
`alpha.water`). At the Galaxy's $8.0383/h TCO rate, a 4,000-step run costs $0.0585 at the 200-step packed rate
($0.0520 at the 4,000-step mean rate). SPUMA does not support interFoam, so no GPU ratio is claimed.

### RAS damBreak: k-epsilon with variable density

The tutorial `multiphase/interFoam/RAS/damBreak` sets `density variable` in turbulenceProperties. OpenFOAM then runs
k-epsilon with the mixture's density in every term, transported by the mass flux, and starts from nut as written.
Three steps from the tutorial's own state at 0.2 s (OpenFOAM v2412, every solve at 1e-14), relative to each field's
largest value: U 1.4e-10, p_rgh 6.1e-12, alpha.water 1.9e-12, k 1.5e-10, epsilon 9.4e-11, nut 4.0e-11, on both
forms (bar 1e-9). Read as `density uniform`, k is 2.7e-2 off after one step. k-epsilon with `density uniform` and
k-omega SST with `density variable` are refused until graded.

The whole tutorial as shipped (adjustable step, maxCo 1, its own tolerances) from rest to 1 s, our fp64 solver against
OpenFOAM: the water front along the floor and the retained volume agree to under 0.005 % of the tank length and of the
volume at every write time from 0.1 to 0.45 s (bars 0.5 % and 0.1 %), in 345 steps to OpenFOAM's 343. OpenFOAM run
again with every solve at 1e-14 lands as close to its own shipped run. alpha stays within [-3.3e-4, 1 + 2.2e-4] at
the write times, the same as OpenFOAM's [-3.4e-4, 1 + 2.2e-4]. Read as `density uniform` the front still agrees, the
depth at the left wall is 0.3 % low by 0.45 s and alpha overshoots to 1 + 8.8e-4.

In the device program, fp32 on the emulator, two steps from the 0.2 s state against the fp64 solver: alpha.water
4.1e-7, U 1.4e-6, p_rgh 3.2e-6, k 4.6e-7, epsilon 3.6e-7, nut 9.3e-7. Built as `density uniform`, U is 1.2e-3 off.

On one Blackhole chip, the same two steps: against the emulator alpha.water 4.8e-7, U 9.8e-7, p_rgh 3.8e-6, k 3.8e-7,
epsilon 5.0e-7, nut 6.3e-7 (bar 1e-5); against the fp64 solver 7.1e-7, 4.6e-7, 2.2e-6, 5.2e-7, 5.1e-7, 7.9e-7. Graded
against the fp64 solver read as `density uniform`, the same chip fields fail (U 1.2e-3, k 3.5e-2). The tutorial from
rest on the chip at a fixed step of 0.0005 s, against OpenFOAM at the same step:
front within 0.0098 % of the tank length and volume within 0.0031 % at 0.1 s and 0.45 s, 900 steps in 9.7 s of
device time.

**Adjustable time step on the device.** Both unmodified tutorials (`laminar/damBreak` and `RAS/damBreak`,
`adjustTimeStep yes`, `maxCo 1`, `maxAlphaCo 1`, `writeControl adjustable`, `writeInterval 0.05`) trace and run on one
Blackhole chip without dictionary edits. In fp64 with 1e-14 linear solves over 50 steps crossing the first write
boundary, every `deltaT` agrees with OpenFOAM v2412 to 3.0e-15 and every field to 5.9e-10 (fixed-step arm: `deltaT`
0.84, U 0.73..0.87). On one Blackhole chip (anx-glx chip 8, 1350 MHz, n=3 each, bit-identical states) run to
t = 0.25 s (99 steps laminar in 655.9 ms, 88 steps RAS in 663.7 ms): laminar wave front agrees with OpenFOAM v2412 to
0.014 % of tank length (bar 0.5 %) and water volume to 0.0001 % (bar 0.1 %); RAS wave front agrees to 0.0070 % and
volume to 0.0002 %. Fixed-step arms (`adjustTimeStep no`, `deltaT 0.001`) fail on the chip (front 7.81 % laminar and
12.31 % RAS, alpha 1.00).

Not graded: other turbulence models with interFoam.

## 7. Compressible flow against OpenFOAM v2412 (rhoSimpleFoam, aerofoilNACA0012)

The tutorial as shipped: 16,000 cells, Mach 0.72 at zero incidence, k-omega SST, energy in e.

**One iteration.** Started from OpenFOAM's iteration-20 fields, with both sides at 1e-14 linear tolerances, the fp64
host solver's next iteration differs from OpenFOAM's by at most 1.1e-11 of each field's scale (U 5.1e-13, p 5.7e-12,
e 1.8e-14, rho 3.1e-14, k 2.2e-12, omega 1.7e-12, nut 1.1e-11, alphat 1.1e-11). The bar is 1e-9
(`tests/test_rho_simple.py`). Two wrong energy equations fail it: a turbulent Prandtl number of 0.85 instead of the
case's 1 (e 3.8e-4) and no pressure work (e 9.9e-2). From the uniform start the same comparison gives 1.6e-7 in nut,
because the first iterations amplify round-off through the limiters, so the gate is taken from iteration 20.

**Forces of a fixed state.** Cd of OpenFOAM's iteration-20 fields from `forces.solver_coeffs` equals OpenFOAM's
forceCoeffs value (1.7103069899660813e-03) to 1e-9 relative; without the wall shear stress it is more than 1 % off.

**Converged forces.** The case's residualControl (1e-4) stops OpenFOAM at iteration 668, where Cd is 4.957e-4 and
still falling by 6.5e-7 per iteration. Without it Cd reaches 3.7034e-4 at 2500 and 3.70349e-4 at 3000, and Cl, zero
by symmetry at first, grows to 4.18e-4 at 3000. Forces are therefore compared at equal iteration counts, with
OpenFOAM's own movement over iterations 2000 to 3000 as the band (Cd 2.2e-7, Cl 2.0e-4).

| run | iterations | Cd | Cl | OpenFOAM, same count | Cd difference |
|---|---|---|---|---|---|
| host fp64, residualControl | 671 (OpenFOAM 668) | 4.9515e-4 | -5e-11 | 4.9572e-4, -1.0e-8 | 0.12 % |
| host fp32 | 1500 | 3.7107e-4 | -1.57e-4 | 3.7191e-4, +1.76e-4 | 0.23 % |
| one Blackhole chip | 1000 | 3.9234e-4 | +1.72e-4 | 3.9137e-4, +1.04e-4 | 0.25 % |
| host fp64 | 3000 | 3.703456e-4 | -4.15e-4 | 3.70349e-4, +4.18e-4 | 0.001 % |
| one Blackhole chip, absolute pressure | 3000 | 3.70376e-4 | -4.08e-4 | 3.70349e-4, +4.18e-4 | 0.007 % |
| one Blackhole chip, residualControl | 2796 | 3.703434e-4 | +3.88e-4 | 3.703394e-4, +4.03e-4 | 0.001 % |

The sign of Cl is not set by the case (a symmetric section at zero incidence): the asymmetry grows from round-off, and
the fp64 host run and the device end on the other sign with the same magnitude.

**fp32 and the pressure equation.** The pressure is about 1e5 Pa, where fp32 values are 0.008 Pa apart. Held as an
absolute pressure, the initial residual of the pressure equation stops near 1.5e-3 on the device while U, e, k and
omega fall below 1e-4, so the case's residualControl is never met and the run ends on its iteration count (the row
"absolute pressure" above; the drag does not show it). The fp32 solver therefore holds the pressure less the
case's level, the mean of `0/p`, and the thermodynamics and the pressure work add the level back. The pressure
residual then falls to 1e-4 and the device meets the case's residualControl at iteration 2796 (last row). OpenFOAM
in fp64 meets it at 668, with a drag that is still falling.

**1.0 M mesh: speed and accuracy.** The same tutorial meshed at eight times its cell counts in both directions
(1,024,000 hexahedra, from its own blockMeshDict) runs 100 iterations as 32 one-chip cases at once on a Blackhole
Galaxy in 14.379 to 14.516 s device wall (3 batches, 96 runs, 1343 to 1350 MHz, bit-identical state
`7ce4a3213422e7f3` across all 32 chips; `results/tenstorrent/galaxy-naca0012-1m/`). With the 16k tutorial's shipped
`p` relaxation (0.7), OpenFOAM v2412 fp64 itself oscillates on this 64x finer mesh through iteration 1,000 (8-rank
`scotch` and `hierarchical` differ by 220 % on Cd and 77 % on p). Solving `p` and `(U|k|omega|e)` to `tolerance 1e-6;
relTol 0;` for 5 iterations from the uniform start collapses OpenFOAM's own decomposition spread to 0.014 % or less
while pressure spans 107.8 kPa and temperature spans 66.7 K. On that 1,024,000-cell mesh, one Blackhole chip (1350 MHz,
n=3, state `33ba9a54865e3a69`) agrees with OpenFOAM v2412 fp64 to `U` 0.00068 %, `p` 0.014 %, `T` 0.0063 %, `k` 0.066 %
and `omega` 0.054 % against a 1.0 % bar (pass); changing `Cp` from 1005 to 1500 on the chip (`a1fd8653d0af5596`) moves
`T` by 2.28 % (fail; `results/tenstorrent/galaxy-naca0012-1m/naca1m_grade_tight2.json`).

**squareBend, one iteration.** The tutorial squareBend adds the transonic pressure equation, SIMPLEC, a mass-flow
inlet, k-epsilon with wall functions, heRhoThermo and Sutherland transport. On a 1,775-cell mesh of its geometry,
started from OpenFOAM's iteration-1 fields with both sides at 1e-14 linear tolerances, the fp64 host solver's next
iteration differs from OpenFOAM's by at most 3.2e-13 of each field's scale (U 5.7e-14, p 6.3e-14, e 8.8e-15,
rho 3.6e-15, k 1.1e-13, epsilon 7.8e-14, nut 2.5e-13, alphat 3.2e-13). The bar is 1e-9 (`tests/test_square_bend.py`).
Four wrong pieces fail it: SIMPLE's corrector for SIMPLEC, the pressure equation without the convection of p, an
inlet velocity from each face's density, and a Sutherland temperature of 110.4 K for 116 K. The same comparison with
`transonic no`, with and without `consistent`, and over the first two iterations from the tutorial's uniform start,
reads 5e-13 or less.

**squareBend, the tutorial's mesh.** On its own 112,000 cells, from the shipped start and at 1e-14 linear tolerances
on both sides, the first 12 iterations agree with OpenFOAM to 1.6e-9 of each field's scale or better (worst: nut at
iteration 2; 4.8e-11 at iteration 12).

**squareBend as shipped needs a tighter relTol on the host.** The tutorial solves every equation with GAMG to
`relTol 0.1`. The host solver uses Krylov methods, and a Krylov solve stopped that early leaves k negative where it
is small (k spans four decades in this case): k is bounded from iteration 5 and the run diverges at iteration 24.
`relTol 0.01` and `relTol 1e-3` fail the same way. Only k and epsilon need the tighter solve: with
`"(k|epsilon)"` at `relTol 1e-6`, `tolerance 1e-12`, `maxIter 20000` and U, e and p as shipped, the fields at
iteration 156 differ from OpenFOAM's shipped run by 0.02 % to 0.09 % rms of their scale (U 2.3e-4, p 8.0e-4,
T 2.4e-4, k 8.8e-4, epsilon 7.2e-4). OpenFOAM's own entry is a sweep solver, and a sweep keeps a positive field
positive where a Krylov step does not: with Jacobi sweeps for the transport equations at the shipped `relTol 0.1`
k stays positive and the run converges too (0.06 % to 0.3 % rms at 156: U 8.2e-4, p 3.0e-3, k 2.5e-3). The
pressure drop from inlet to outlet at 156 is 58,221 Pa with the tighter k and epsilon solve and 58,440 Pa with the
sweeps, against OpenFOAM's 58,120 Pa (+0.18 % and +0.55 %; OpenFOAM's own drop still falls 2.7 % between its
iterations 100 and 156), and the mass flow through the outlet is within 0.012 % of OpenFOAM's 0.50038 kg/s. With
`relTol 1e-6`, `tolerance 1e-12` and `maxIter 20000` on every equation the run converges as OpenFOAM's does: at iteration 100, where both are still converging (residual of e 3e-3), the
fields differ from OpenFOAM's shipped run by 0.1 % to 0.5 % rms of their scale (U 9.8e-4, p 3.1e-3, T 9.0e-4,
k 4.6e-3). At iteration 156, where OpenFOAM meets the case's residualControl, they differ by 0.01 % to 0.05 % rms
(U 1.7e-4, p 5.4e-4, T 8.9e-5, rho 2.9e-4, k 3.6e-4, epsilon 3.2e-4; largest anywhere 2.0e-3, in epsilon), and the
host's residuals (U 6.8e-5, e 2.7e-4, p 4.5e-5) are at OpenFOAM's (Uz 9.8e-5, e 3.3e-4, p 4.6e-5). 

**squareBend on the device.** One Blackhole chip runs the tutorial's 112,000 cells in fp32 for the same 156
iterations (host=anx-glx chip=30 sha=1c6ff28 aiclk=1350, the transonic pressure equation solved by BiCGStab with the
program's multigrid cycle). With k and epsilon at `relTol 1e-6` and U, e and p as shipped (n=156, 14.2 s, digest
fafb8110d267b0e5) the fields at 156 differ from OpenFOAM's shipped run by 0.009 % to 0.04 % rms of their scale
(U 1.2e-4, p 3.6e-4, T 9.0e-5, k 3.0e-4, epsilon 2.2e-4, nut 3.5e-4; largest anywhere 1.4e-3, in nut), and the
pressure drop is 58,087 Pa against OpenFOAM's 58,120 Pa (-0.06 %). With the case's fvSolution untouched and
`--tsolve jacobi` (n=156, 7.6 s, digest 8020ccef4fc12020) they differ by 0.04 % to 0.22 % rms (U 6.0e-4, p 2.2e-3,
T 4.3e-4, k 1.7e-3, epsilon 1.5e-3, nut 1.2e-3; largest 8.6e-3, in epsilon) and the drop is 58,368 Pa (+0.43 %).
The outlet mass flow is within 0.012 % of OpenFOAM's in both. Both chip states are as near to OpenFOAM as the
fp64 host's with the same solves (above). There is no band to pass here: OpenFOAM's own drop still moves 2.7 %
over its last 56 iterations, so these are distances and not a verdict. Over the first three iterations, where
every solve stops at `relTol 0.1`, chip and fp32 emulator take different iteration counts and their fields differ
by up to 2.5 % of scale; the 156-iteration states above are what is compared with OpenFOAM. What fails: the
shipped tolerances with Krylov transport solves diverge at iteration 24 (host, above); that arm was not run on the
chip.

### rhoPimpleFoam (host solver)

The transient solver is graded in the host solver on the tutorial `compressible/rhoPimpleFoam/RAS/cavity` (400 cells,
k-omega SST, energy in h, Euler, two PISO correctors). Both sides start from OpenFOAM's state at 0.5 s and solve every
linear system to 1e-14. The pressure sits at 1e5 Pa and varies by 0.06 Pa over the cavity, so OpenFOAM's own steps
move when only the preconditioner of its pressure solve changes (DIC to diagonal). That movement is the floor, and the
bar is five to ten times it.

| after two steps | host against OpenFOAM | OpenFOAM against itself | bar |
|---|---|---|---|
| U | 1.0e-9 | 9.4e-10 | 1e-8 |
| h | 1.8e-10 | 6.2e-10 | 1e-8 |
| rho | 6.0e-12 | 1.5e-11 | 1e-10 |
| k | 1.6e-9 | 2.0e-9 | 1e-8 |
| omega | 9.4e-10 | 8.1e-10 | 1e-8 |
| p, over its range | 8.6e-6 | 3.3e-5 | 2.5e-4 |

Arms that fail the bar: the enthalpy equation without dpdt (h 3.0e-7), the kinetic energy's time derivative against
a wrong old level (h 4.9e-7), and the pressure equation without psi ddt(p) (p off by more than its range). The
tutorial as shipped (`relTol 0.1` smoothers) is not graded yet: after 100 steps the host's U differs from OpenFOAM's
by 0.25 % rms, which is two different linear solvers at loose tolerances in a start-up transient. The test is
`tests/test_rho_pimple.py`.

With the energy in e (the same case with `sensibleInternalEnergy`, `div(phi,e)` and `div(phiv,p) Gauss linear`) e
after one step reads OpenFOAM to 1e-15, and 2e-8 without the pressure work. After two steps it is 2.1e-9 off, with
OpenFOAM 1.5e-9 from itself: the work term multiplies a divergence good to 1e-9 by 1e5 Pa.

**Adjustable time step (`adjustTimeStep yes`, `maxCo 0.5`).** Graded on `rhoPimpleFoam/RAS/cavity` (400 cells,
k-omega SST, `hePsiThermo`, `compressibleCourantNo.H` density-weighted Courant number) with 1e-14 linear solves
against OpenFOAM v2412 fp64: over 10 steps on the host, every `deltaT` agrees to 2.4e-9 and every field to 3.4e-9.
On one Blackhole chip (anx-glx chip 8, 1350 MHz, n=3 at 10 steps in 94.5 ms, bit-identical states; 50 steps in
388.4 ms): at step 10 `deltaT` agrees to 1.5e-7 and fields to 1.9e-5 (bar 1e-3; U 5.4e-6, p 2.0e-8, T 4.7e-8, k
5.2e-6, omega 2.4e-6, nut 1.9e-5); at step 50 `deltaT` agrees to 2.0e-7 and fields to 6.5e-6 (U 3.8e-7, p 2.4e-8, T
6.0e-8, k 1.2e-6, omega 1.8e-7, nut 6.5e-6). The fixed-step arm (`adjustTimeStep no`, `deltaT 0.01`) fails on the chip
(`deltaT` 0.40, U 0.44, nut 0.29).

The tutorial `compressible/rhoPimpleFoam/RAS/aerofoilNACA0012` (16,000 cells, Mach 0.58, k-omega SST, energy in e,
one non-orthogonal corrector, freestream patches and a waveTransmissive outlet) is the second case. Both sides start
from OpenFOAM's state at 0.01 s (500 steps of the tutorial as shipped) and solve every linear system to 1e-14. Here
the pressure varies by 3.7e4 Pa, so OpenFOAM's own floor is low: with other linear solvers its fields move by at
most 1.2e-11 over three steps.

| after two steps | host against OpenFOAM | bar |
|---|---|---|
| U | 3.2e-13 | 1e-10 |
| p, over its range | 1.4e-12 | 1e-10 |
| e | 2.0e-12 | 1e-10 |
| rho | 7.9e-13 | 1e-10 |
| k | 9.3e-13 | 1e-10 |
| omega | 4.1e-12 | 1e-10 |
| nut | 5.8e-12 | 1e-10 |

Arms that fail the bar after one step: the flux correction of the time derivative kept on the freestream patches
(p 2.6e-4), alphat with the density of the new step instead of the one it was stored with (e 2.3e-8), and the outlet
as a freestreamPressure patch instead of waveTransmissive (p 1.8e-4). The device program of this case follows the host solver on the emulator in single precision (initial residuals
of U, e, p, k and omega over two steps to 1e-3, `tests/test_emulator.py`); the temperature moves by 32 K here, so
the energy is resolved. On one Blackhole chip the tutorial as shipped runs its first 500 steps (0.01 s) in 2.5 s
(host=anx-glx chip=30 sha=42e2bb2 aiclk=1350 n=500 digest 9f248c22209319b7): the chip's fields differ from the fp64
host solver's at the same step by 8e-6 to 1.3e-4 rms of their scale (U 8.1e-6, p 2.0e-5, T 6.1e-5, k 6.4e-5,
omega 1.3e-4; largest anywhere 9.3e-3, in omega), where the host itself is 1e-4 to 1.8e-3 rms from OpenFOAM's
shipped run (both at the tutorial's loose linear tolerances, so that is not a tight comparison). No bar was set
for the chip run before it was read: it is a distance.

As shipped (its own tolerances, 500 steps from the start to 0.01 s) the host solver's state differs from OpenFOAM's
by U 9.9e-5 rms (4.2e-3 at the worst cell), p 2.7e-5 rms of its range, T 5.5e-4 rms of its 32 K range, k 9.1e-4 and
omega 1.8e-3 rms. That is two different linear solvers at loose tolerances in a start-up transient and is not a
grade.

The third case is the tutorial `compressible/rhoPimpleFoam/LES/pitzDaily` (12,225 cells, the one-equation model
kEqn with the density in every term, three outer correctors, fixed-temperature walls, waveTransmissive outlet) in
the part of it the solver has: Euler for backward, `div(phi,e) Gauss limitedLinear 1` for LUST, hConst for eConst
and a fixedValue inlet for turbulentInlet. Two steps from OpenFOAM's state at 0.002 s, linear solves at 1e-14:
U 5.3e-12, p 1.6e-12, e 3.7e-13, k 1.3e-12, nut 1.9e-12, where OpenFOAM against itself reads at most 1.1e-12; bar
1e-10. Arms that fail: the k equation without the density (k 2.9e-2), alphat's zeroGradient walls read as wall
functions (e 2.6e-5), and the first step's old kinetic energy taken anew in every outer corrector (e 4.8e-7). 

The same state with the tutorial's own dictionaries (backward, `div(phi,e) Gauss LUST grad(e)`, eConst with Cv 712,
turbulentInlet; only the linear tolerances differ), three steps so that backward takes its level before the old one
twice: U 3.6e-12, p 1.5e-12, e 2.6e-11, rho 3.3e-13, k 1.5e-12, nut 2.2e-12, bar 1e-10. e is Cv (T - Tref) with
eConst, 160 times smaller than under hConst's level, hence its larger relative reading. Arms that fail: the
outlet's waveTransmissive with Euler's weights (p 6.5e-4), the fields before the old level without their density
(U 7.3e-5), the second step's kinetic energy before the old one taken as the run's first K instead of the first
step's first outer corrector's (e 1.0e-4), the inlet drawn once before the first step as pimpleFoam does
(U 3.5e-3), limitedLinear for LUST (e 3.8e-3) and hConst for eConst (e off by its level). The first step of such a run is Euler, as OpenFOAM's is without old-time files.

A run continued from a state that carries them (the tutorial's own run stopped at 0.002 s, with `U_0`, `rho_0`,
`p_0`, `k_0`, `phi_0` and `uniform/time`) is backward from its first step. Two steps: U 3.6e-12, p 7.9e-13,
e 1.5e-11, rho 2.0e-13, k 1.5e-12, bar 1e-10. What OpenFOAM does there, each found by measurement: the energy has
no file, yet it is backward at once, with both older levels the start value (the thermo model makes them where p
has them); K's older levels are made from U's (createK.H), and its old level is then the start's, not the first
outer corrector's as on a fresh start. Arms that fail: a first step that ignores the files (e 9.8e-3), K's old
level from the first corrector (e 5.0e-4), the energy before the old level as zero (e 0.44). A state with the
files but without `uniform/time`, or with one of them missing, is refused: OpenFOAM takes those differently. On
the device this start is refused too.

With PIMPLE `consistent yes` added to those dictionaries (and a fixed inlet), three steps: U 8.1e-13, p 1.1e-12,
e 2.5e-11; the pressure corrector without SIMPLEC's rAtU is 1.2e-5 off in e, which fails. The emulator check
below passes with it at the same bars.

The fourth case is the tutorial `compressible/rhoPimpleFoam/RAS/angledDuct` (28,000 cells, k-epsilon, a
DarcyForchheimer zone, a mass flow rate inlet with turbulentIntensityKineticEnergyInlet and
turbulentMixingLengthDissipationRateInlet, `SIMPLErho yes`, `turbOnFinalIterOnly no`, p and pFinal relaxed by a
table of the time, 50 outer correctors under a residualControl), from its start, linear solves at 1e-14 on both
sides. With the tutorial's own PIMPLE dictionary (the criteria are never met in two steps, so both codes run 50
outer correctors a step) the state after the second step reads U 1.6e-10, p 5.0e-11, T 1.3e-12, rho 1.4e-12,
k 1.8e-10, epsilon 8.1e-11, nut 1.2e-10. With three outer correctors and no residualControl, two steps: 4.9e-10 or
better in every field. The outer residualControl is read on two variants with 12 outer correctors whose criteria
are met: by `tolerance 0.2` alone OpenFOAM runs 12 correctors in the first step and 2 in the second, by
`relTol 0.3` alone 7 and 12; the host solver runs the same counts and reads 4.8e-9 and 6.0e-8 at worst after the
second step. Ignoring the residualControl there runs 24 correctors and is off by 0.6 in U. The repository's test
is the same case with the duct shortened to 4,400 cells, eight outer correctors and a residualControl met in the
first step after five: 1.5e-10 or better over two steps, bar 1e-8, corrector counts equal. Arms that fail it: the
residualControl ignored (U 0.71), SIMPLErho read as no (rho 0.41), p relaxed with the factor of time zero
(p 0.64), no porous zone (U 0.43), and the two inlets' stored patch value moved when the matrix is built rather
than after the solve (k 1.8e-4). The last one is what OpenFOAM does with every inletOutlet-like condition:
updateCoeffs moves the value the matrix takes, and the stored patch value, which the gradient of the laplacian's
non-orthogonal correction reads, follows at the evaluation after the solve. The device program refuses SIMPLErho,
`turbOnFinalIterOnly no`, a porosity model, field relaxation of p and a residualControl of the outer correctors
(its corrector count would depend on the state); these run in the host solver only.

With the tutorial's own linear solver settings (smoothSolver with `relTol 0.1`, which is one or two symGaussSeidel
sweeps a solve in OpenFOAM) the host solver does not get through the first time step: it solves those entries by
PBiCGStab to the same relTol, which is not a smoother: after the 24th outer corrector the epsilon it returns is
negative in places (-417), the eddy viscosity bounded from it is huge, and the next corrector's U and e blow up. With
U, e, k and epsilon solved to 1e-12 and p as shipped the step completes. So the case is read at tight linear
tolerances only, and a run with the dictionaries as shipped needs those four entries tightened.

As a device program in single precision on the emulator (the same state with backward, eConst and LUST, a fixed
inlet since turbulentInlet draws other numbers on a device), three steps against the float64 host solver: U 1.4e-6
and k 4.3e-7 of their largest value (bar 5e-6), p 1.5e-5, T 4.2e-5 and rho 2.8e-5 of their range (bar 1e-4; the
host itself is 4e-11 from OpenFOAM here). The initial residuals of p and k follow the host's to 1.5e-4 (bar 5e-4);
U's and e's residuals (3e-7, 1e-5) are below what single precision resolves of them and are not in the check, the
fields are. With Euler's weights in the program the fields are off by up to 2.0e-3 (p) and k's residual by 4.6e-3,
which fails. Not on a chip yet.

The device program in single precision follows the host solver on the emulator: over three steps of the same case the
initial residuals of U, p, k and omega agree to 1e-3, and a program with ddt(U) in place of ddt(rho, U) does not
(`tests/test_emulator.py`). The enthalpy is not part of that check. The lid moves at 1 m/s, the temperature varies by
3e-5 K, and h then varies by 0.03 J/kg on a level of 3e5, which is one unit of single precision. On one chip (host=anx-glx
chip=30 sha=0350268 aiclk=1350 n=100, 1 s of the tutorial in 0.42 s, digest aa5b565a23923525) U, k and omega are
within 6.3e-7 rms of the fp64 host solver's, p within 4.5e-4 of its 0.06 Pa range and T within 3.0e-5 of its range,
which is the unresolved temperature above.

## 8. Buoyant flow against OpenFOAM v2412 (buoyantSimpleFoam, buoyantCavity)

**One iteration, host solver in float64.** One iteration of the tutorial buoyantCavity (closed cavity, hot and cold wall, k-omega SST, energy in h), started
from OpenFOAM's own state, every linear solve of both sides at 1e-14. Largest difference per field, relative to the
field's range (p, p_rgh, h, T) or largest magnitude:

| mesh | from iteration | h, T | rho | p_rgh | U | k | omega | nut |
|---|---|---|---|---|---|---|---|---|
| 35 x 150 x 15 (tutorial) | 1000 | 8.4e-13 | 5.1e-14 | 1.0e-8 | 1.4e-8 | 1.4e-8 | 1.1e-7 | 1.2e-8 |
| 12 x 48 x 6 (test) | 100 | 1.4e-13 | 8.2e-15 | 2.6e-8 | 2.6e-8 | 4.6e-8 | 1.3e-7 | 6.6e-8 |

The fields solved after the pressure stop near 1e-7, and so does OpenFOAM against itself: the same iteration on the
tutorial mesh with p_rgh solved by DIC-PCG and by diagonal PCG, both to 1e-14, differs by 1.3e-8 in U and 1.6e-7 in
omega. p_rgh sits at 1e5 Pa and no patch fixes its value. The bar of `tests/test_buoyant_simple.py` is therefore
1e-6, with h, T and rho held to 1e-11. OpenFOAM's reference must solve p_rgh with PCG: its GAMG stops at 1000
iterations with a residual of 2.9e-10.

The gate fails when it should: without the work of gravity in the energy equation h is off by more than 1e-5,
without the buoyancy flux U is off by more than 1e-3. A velocity corrector that takes the flux of the unrelaxed
pressure reads 4.2e-3 in U.

**Heat through the walls, one Blackhole chip.** The tutorial stops at iteration 1000, where OpenFOAM's hot and cold
wall still carry 46.6 W and -25.2 W. At 10000 they balance (35.951 W and -35.956 W), so the comparison is made
there, with OpenFOAM's own movement over its last 1000 iterations as the band.

| run to 10000 iterations | hot wall | cold wall | against OpenFOAM |
|---|---|---|---|
| OpenFOAM v2412 fp64 | 35.951 W | -35.956 W | band 0.14 %, 0.37 % |
| one Blackhole chip | 35.928 W | -35.940 W | -0.065 %, -0.045 % |
| chip, climb held in p_rgh | 35.592 W | -35.803 W | -1.00 %, -0.43 % |
| chip, no buoyancy flux | 15.18 W | -12.89 W | fails |

The temperature field differs from OpenFOAM's by 0.006 K rms (0.08 K at most; OpenFOAM's own iterations 9000 and
10000 differ by 0.007 K rms). Against the experiment's profiles shipped with the tutorial the chip reads T 0.864 K
rms and V 0.0283 m/s rms, OpenFOAM 0.855 K and 0.0282 m/s. The 10000 iterations take 80 s on the chip at 1350 MHz.

**fp32 and a closed volume.** The cavity is closed, so its pressure climbs as the gas warms: 1180 Pa by iteration
2000, while p_rgh spans 1.4 Pa and only its gradient moves the flow. An fp32 p_rgh that carries the climb loses the
digits of that span (third row of the table: the walls no longer balance). The fp32 solver keeps the climb in p and
anchors p_rgh once to zero in the reference cell. Three iterations of the device program's emulator then read the
float64 host solver's residuals to 2.3e-4 (bar 1e-3, `tests/test_emulator.py`); without the buoyancy flux that test
fails.

### buoyantPimpleFoam

The transient solver is graded on the tutorial `heatTransfer/buoyantPimpleFoam/hotRoom`
as shipped (4,000 cells, k-epsilon, energy in h, a closed room with a heated patch of floor and a ceiling with a heat
capacity, lumpedMassWallTemperature), first in the float64 host solver, then on one chip.

**Two time steps.** From OpenFOAM's own state, every linear solve of both sides at 1e-14. Largest difference per field,
relative to the field's range (p_rgh, dpdt, h, rho) or largest magnitude:

| from | U | h | rho | p_rgh | k | epsilon | dpdt |
|---|---|---|---|---|---|---|---|
| the start | 4.0e-9 | 1.1e-10 | 2.2e-12 | 1.5e-9 | 3.2e-9 | 3.0e-9 | 6.0e-10 |
| 200 s | 2.8e-7 | 4.2e-9 | 5.9e-11 | 7.1e-8 | 2.1e-8 | 1.2e-8 | 7.5e-8 |
| OpenFOAM against itself, 200 s | 2.9e-7 | 3.5e-9 | 5.0e-11 | 8.0e-8 | 2.6e-8 | 1.5e-8 | 8.3e-8 |

The last row is OpenFOAM with p_rgh solved by DIC-PCG and by diagonal PCG. At 200 s p_rgh spans 0.04 Pa on a level of
1e5 Pa. After one step h agrees to 5.5e-14 and the ceiling's temperature to 1e-13 K. The bars of
`tests/test_buoyant_pimple.py` sit about ten times above OpenFOAM's own differences.

The gate fails when it should. After two steps from 200 s: an energy equation without dpdt is off by 4.1e-2 in h,
without the work of gravity by 1.5e-3; a momentum equation without the buoyancy flux by 0.22 in U; a pressure equation
without psi ddt(p_rgh) by 0.37 in p_rgh. After one step, against a bar of 1e-11 in h: the kinetic energy's old level
taken new reads 6.9e-8, a ceiling whose temperature does not move 2.9e-8, and the turbulent heat diffusivity taken
with the new density instead of the old 1.9e-7.

**Run to 2000 s.** The room is not steady at the tutorial's end, and its answer there depends on how far each linear
solve is taken: OpenFOAM as shipped and OpenFOAM with every solve at 1e-10 differ by 3.5 % in the heat through the
floor. The comparison is therefore made with every solve at 1e-10 on both sides.

| at 2000 s | floor | ceiling | ceiling's rise | T at mid height | U at mid height |
|---|---|---|---|---|---|
| OpenFOAM v2412, solves at 1e-10 | 26.420 W | -26.363 W | 0.01902 K | | |
| host solver, solves at 1e-10 | 26.420 W | -26.363 W | to 1e-5 % | to 3.8e-8 K | to 1e-3 % |
| host solver, no dpdt | +9.7 % | -18.6 % | -21 % | 0.10 K | 2.4 % |
| OpenFOAM as shipped | +3.5 % | +8.0 % | +5.1 % | 0.039 K | 4.3 % |
| OpenFOAM as shipped, diagonal PCG | +2.1 % | +3.9 % | +3.5 % | 0.019 K | 1.6 % |
| host solver, shipped tolerances | +1.8 % | +3.3 % | +3.0 % | 0.017 K | 1.4 % |

Mid height is the line y 2.5, z 5 through the room; U is relative to its largest magnitude there.

**One Blackhole chip, 1000 steps to 2000 s.** The case as shipped with every solve asked to 1e-10, in single
precision, against OpenFOAM v2412 fp64 at the same tolerances. Three runs on one chip give the same state.

| at 2000 s | floor | ceiling | ceiling's rise | T at mid height | U at mid height |
|---|---|---|---|---|---|
| one Blackhole chip | -0.17 % | -0.23 % | -0.01 % | 0.0025 K | 1.0 % |
| chip, no dpdt | +9.7 % | -18.6 % | -21 % | 0.10 K | 2.5 % |
| chip, k and epsilon floored at 1e-6 | -1.9 % | -65 % | -31 % | 0.042 K | 16 % |
| chip, shipped tolerances | +6.1 % | +6.4 % | +3.8 % | 0.042 K | 9.2 % |

The bar is 1 % for each wall's heat, 1 % for the ceiling's rise, 0.01 K in temperature and 5 % in velocity. The chip
reads the single-precision host solver to the digits shown. The 1000 steps take 10 s at 1350 MHz.

Two settings matter in single precision. The room's epsilon falls to 5e-9, so a floor on k and epsilon of 1e-6 (an
old single-precision default, now 1e-15) turns the turbulence off and the ceiling goes nearly laminar. And with the
shipped tolerances the room's answer at 2000 s is not fixed to better than a few percent in either code: OpenFOAM
as shipped is itself 3.5 % and 8 % off its own tight run.

## 9. Solver tolerances below single precision

Shipped cases often ask a linear solve for more than fp32 holds: `tolerance 1e-8; relTol 0` on PBiCGStab (the bump2D
tutorial), or a fixed iteration count with `tolerance 0` (the HPC cavity). In fp64 that costs iterations. In fp32 the
residual stops at the rounding error of `b - A x`, and a BiCGStab that keeps going divides by dot products that are
noise around zero: pitzDaily with bump2D's entry went NaN at iteration 202.

A Krylov solve now also ends when its normalised residual is under

    eps (sum|d x| + sum|b|) / normFactor / 256

with `d` the matrix diagonal, `x` the starting field and `eps` the machine epsilon of the arithmetic, and it ends on a
BiCGStab denominator that is exactly zero. The first factor is about where the true residual stops; the 1/256 is there
because x still improves for some ten iterations after the residual the solver tracks has passed that point.

Measured on 36 systems taken from fp32 runs of pitzDaily and bump2D (U, k and omega at four stages of each run),
against the float64 solution of the same matrix: x at the exit is within 1.3 times the error of the best iterate the
solve ever had (3.3 times at 1/64). Of 330 solves started from perturbed fields, 329 reach the exit and one ends on
the zero denominator, at its best iterate. A tolerance the arithmetic can reach is met exactly as before. In fp64 the
exit sits near 1e-18 and no case reaches it.

On a Blackhole chip (anx-glx chip 8, 1350 MHz), both cases run with their shipped solver entries:

| case as shipped | rel. L2 against OpenFOAM v2412 | without the exit |
|---|---|---|
| HPC cavity3D 1M, PCG `tolerance 0; maxIter 67`, 15 steps | U 2.4e-6, p 2.1e-5 (bars 1.24e-3, 9.1e-3) | same state: 67 iterations end before the floor |
| simpleFoam bump2D, PBiCGStab `tolerance 1e-8; relTol 0`, 2000 iterations | U 7.2e-4, p 1.1e-3, omega 4.0e-5 (fp64 of this solver: 6.6e-4, 7.6e-4, 6.3e-6) | NaN at iteration 1356 |

The cavity reference has p solved to 1e-10. bump2D is compared at a fixed 2000 iterations with `residualControl`
removed; it is not settled there, and k (1.05e-2) and nut (4.1e-2) read what fp64 reads.

A solve that never gets to the floor is unchanged. occDrivAer Small on two chips, 100 iterations with and without the
exit, ends in the same state bit for bit, and the time on the chips is 36.507 s against 36.499 s (1.0002x, two runs
each, 1343 MHz).

`--floor 0` on `ttfluid run` gives the solvers without the exit; an image lowered before this change is that program.

## 10. Rotating frames, porous zones, cyclic pairs and open patches against OpenFOAM v2412

Each feature is checked twice. The float64 solver is compared with OpenFOAM field by field over single iterations
(every linear solve at 1e-13; all agree to 1e-8 or better, see `tests/test_mrf.py`, `test_porosity.py`,
`test_cyclic.py`, `test_cyclic_duct.py`, `test_inlet_outlet.py`, `test_freestream.py`, `test_pressure_bcs.py`). Then one
chip runs the case to convergence in fp32 and one engineering quantity is compared with OpenFOAM in fp64, whose
solves are run to 1e-11 for this. The bar was set before each device result was read: 1e-4, or three standard
deviations of OpenFOAM's own value over its last 1000 iterations where that is larger.

| feature | case | quantity | device against OpenFOAM | bar | |
|---|---|---|---|---|---|
| MRF, `pRefCell` | rotatingCylinders, k-omega SST, 6.4 k cells | inner-wall torque | 3.0e-7 | 1e-6 | pass |
| cyclic, translational | sheared duct, laminar, 1.6 k cells | inlet pressure | 6.4e-7 | 1e-5 | pass |
| cyclic, rotational | pipe sector, k-omega SST, 191 k cells | inlet pressure | 1.05e-4 | 1e-3 | pass |
| freestream, freestreamVelocity, freestreamPressure | airFoil2D as shipped (Spalart-Allmaras) | lift, drag | 3.1e-5, 3.2e-5 | 2e-4, 5e-4 | pass |
| flowRateInletVelocity | porous car, k-omega SST, 12.9 k cells | inlet pressure | 1.3e-7 | 1e-4 | pass |
| pressureInletOutletVelocity, flow both ways | same mesh, open upper patch | inlet pressure | 1.6e-4 | 1e-3 | pass |
| totalPressure | same | inlet pressure | 1.9e-4 | 1e-3 | pass |
| outletInlet | same | inlet pressure | 8.9e-5 | 1.5e-4 | pass |
| inletOutlet on k and omega, with inflow | same | inlet pressure | 1.7e-4 | 3.3e-4 | pass |
| porous zone, DarcyForchheimer, axes turned 30 degrees | porous car | pressure drop | 2.5e-4 | 1e-4 | miss |
| porous zone, fixedCoeff | porous car | pressure drop | 1.6e-4 | 1e-4 | miss |
| fixedFluxPressure | porous car | pressure drop | 2.6e-4 | 1e-4 | miss |

The three porous rows were measured on one chip at AICLK 1350 MHz. They miss because of single precision, not the
features: the float64 solver passes on the same cases (6.3e-5, 9.8e-6 and 5.6e-5 from OpenFOAM), while the CPU solver
in fp32 lands between -1.5e-5 and +2.7e-4 depending on the order of its rounding. Two subtractions lose the digits:
the k and omega gradients in the SST cross-diffusion term, and the Rhie-Chow flux in the porous cells, where the
resistance term is much larger than the net flux. Each needs roughly twice fp32's precision to reach 1e-4, so the
device holds the pressure drop over a porous zone to about 2.5e-4. When a porous pressure drop must be within 1e-4,
run that case with OpenFOAM or the float64 solver in `ttfluid.solver` (see [architecture](architecture.md)).

Every row has an arm that fails: the device state after 20 or 200 iterations is between 0.4 % and 35 % off the same
reference, and the tests break each feature once (a rotational pair without its rotation, MRF without the Coriolis
term, a porous zone with its axes not turned) and require the comparison to fail.

## 11. The OpenFOAM tutorials, one procedure for all

`bench/tutorials.py` builds every v2412 tutorial of the solvers tt-fluid runs with the tutorial's own Allrun, loads
each, and compares the ones that load with OpenFOAM v2412 in double precision. OpenFOAM first runs the tutorial as
shipped. From its end state OpenFOAM and the float64 solver both take 10 more iterations or time steps with every
linear solve at 1e-14, and each solved field must be within 1e-6 of OpenFOAM's (largest difference over the cells,
relative to the field's largest value). OpenFOAM also runs the same 10 steps on two ranks, and the table shows that
distance beside ours. A tutorial passes when ours is within 1e-6. It fails when ours is not and OpenFOAM's own is
within 1e-7; if OpenFOAM moves more than that between one rank and two, a larger distance of ours gets no verdict.

The linear solves are set that tight because OpenFOAM's tolerance is a residual normalised over the whole field. From
a nearly converged state 1e-10 is only a few digits of the update, and two linear solvers then stop 1e-5 apart where
a field is small: on the bump2D tutorial (k-omega SST, omega spans seven decades) nut read 1.2e-5 from OpenFOAM at
1e-10 and 2.2e-7 at 1e-14.

The comparison starts from OpenFOAM's end state because it cannot start from the initial one. simpleFoam/pitzDaily
ships uniform k and epsilon, and after one iteration with tight linear solves OpenFOAM on one rank and on two ranks
agree on U and p (1.7e-11, 5.2e-12) but not on k, epsilon and nut (1.2e-2, 5.3e-3, 3.8e-2). The float64 solver is
closer to the serial run than that (2.5e-4, 1.9e-4, 9.8e-4). From OpenFOAM's converged state, 10 iterations:

| field | solver from OpenFOAM | OpenFOAM on two ranks from one |
|---|---|---|
| U | 9.4e-13 | 1e-13 |
| p | 2.0e-12 | 6e-13 |
| k | 7.0e-13 | 1e-12 |
| epsilon | 1.1e-12 | 4e-13 |
| nut | 7.0e-12 | 4e-12 |

With `div(phi,k)` read as upwind instead of the tutorial's limitedLinear the same check reads k 1.5e-1 and fails.

## 12. DDES turbulence models (`SpalartAllmarasDDES`, `kOmegaSSTDDES`)

Both delayed detached-eddy simulation models (`SpalartAllmarasDDES` and `kOmegaSSTDDES`, with `cubeRootVol`,
`maxDeltaxyz` and `maxDeltaxyzCubeRoot` deltas) run in the float64 host solver, on the fp32 emulator and on the
device (`tests/test_ddes.py`).

In double precision, two `pimpleFoam` time steps started from OpenFOAM v2412's own developed state with linear
tolerances at 1e-14 agree with OpenFOAM v2412 to 8.4e-12 or better on every field across both `face` and `ell`
backends and all three delta definitions (bar 1e-9). Forcing the shielding function `fd` to zero (pure RANS length
scale) fails that check by six orders of magnitude (nut 2.5e-2 for `SpalartAllmarasDDES`, k 1.7e-2 for
`kOmegaSSTDDES`).

On one Blackhole Galaxy chip (AICLK 1350 MHz, three runs each), 100 `pimpleFoam` time steps at case tolerances
(`p 1e-6`, `U`/`nuTilda`/`k`/`omega` `1e-7`) against OpenFOAM v2412 fp64 (bar 5e-4 max relative error per field):

| case | cells | delta | U | p | turb1 | turb2 | nut | `--broken-arm no-ddes` |
|---|---|---|---|---|---|---|---|---|
| pitzDaily `SpalartAllmarasDDES` | 12,225 | `cubeRootVol` | 1.6e-5 | 4.1e-5 | 9.1e-5 (nuTilda) | - | 1.2e-4 | 2.32 (nut) fail |
| pitzDaily `kOmegaSSTDDES` | 12,225 | `cubeRootVol` | 1.3e-5 | 7.1e-5 | 1.6e-5 (k) | 2.1e-5 (omega) | 6.5e-5 | 1.21 (k) fail |
| 3D extruded pitzDaily `SpalartAllmarasDDES` | 48,900 | `maxDeltaxyz` | 1.7e-5 | 7.7e-5 | 5.6e-5 (nuTilda) | - | 6.6e-5 | 1.92 (nut) fail |
| 3D extruded pitzDaily `SpalartAllmarasDDES` | 1,002,450 | `maxDeltaxyz` | 3.7e-6 | 2.3e-5 | 6.0e-5 (nuTilda) | - | 8.2e-5 | 1.81 (nuTilda) fail |

Each chip run finishes in 2.0 s (`12k` cells) or 10.6 s (`49k` cells) of device time for 100 steps.

The 1M-cell row extrudes pitzDaily to 82 spanwise cells over 32.8 mm with symmetry planes front and back, runs at
dt 1e-5 from OpenFOAM's own state at t = 5e-4 and is graded at t = 1e-3 against a reference solved at 1e-11. It takes
1.178 s per step on one chip at those tight tolerances, one run. For the speed comparison both sides run the same
looser dictionary (`p` GAMG 1e-6 relTol 0.05, `U` and `nuTilda` smoothSolver 1e-5;
`bench/nvidia/fvSolution.spuma.ddes1m`): 0.565 s per step on the chip, three runs bit-identical, against 24.8 s per
100-step case on an H100 SXM packing 24 cases under MPS. Both reach the same last-step residuals (p 0.0138 chip,
0.0135 GPU).


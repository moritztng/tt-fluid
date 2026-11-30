# Performance methodology

The question this page answers is narrow: **what does one HPC_motorbike Small case cost on each system**, when
each system runs the same physics from the same start and is graded against the same OpenFOAM reference? Everything
below is computed by `bench/per_dollar.py` from the files in `results/`.

## The case

HPC_motorbike Small from the OpenFOAM HPC Technical Committee benchmark set
(`incompressible/simpleFoam/HPC_motorbike/Small`: OpenFOAM's motorBike geometry meshed with snappyHexMesh to
8,662,309 cells), steady incompressible
simpleFoam with k-omega SST, 800 SIMPLE iterations from a potentialFoam initialisation, the solver settings the case
ships with (p: tolerance 1e-7, relTol 0.01; U, k, omega: tolerance 1e-8, relTol 0.1). Both sides run all 800
iterations; neither stops early. Accuracy is graded on the drag and lift history ([accuracy.md](accuracy.md)).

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

| | QuietBox 2 | 8x H100 SXM | 8x B200 |
|---|---|---|---|
| capex | $9,999 | $249,200 | $384,228 |
| price source | Tenstorrent store, host included, 2026-10-16 | ASUS ESC N8-E11 (HGX H100) at SHI, 2026-10-15 (MSRP $257,651) | Supermicro SYS-A22GA-NBRT-G1 (HGX B200) at Newegg, last listed price, 2026-09-21 |
| wall kW | 1.30 (system rating, not measured) | 3.13 | 3.68 |
| how kW is derived | full rating charged | measured busy board power 226.8 W per GPU / 0.94 PSU + 0.15 kW host per GPU | measured busy board power 291.9 W / 0.94 + 0.15 kW host |
| $/h | 0.634 | 10.093 | 15.339 |
| cases in the batch | 2 | 8 | 8 |
| batch wall | 1310.3 s (slower board, process wall) | 771.5 s (makespan of 8 concurrent runs) | 690.5 s (one GPU; 8x assumed) |
| $/case | **0.1154** | 0.2704 | 0.3678 |
| QuietBox 2 advantage per $ | | **2.34x** | **3.19x** |

### Blackhole Galaxy

| | Blackhole Galaxy |
|---|---|
| capex | $160,000 |
| price source | Tenstorrent list price ("starting at"), tenstorrent.com/hardware/galaxy, 2026-10-16 |
| wall kW | 10.00 (top of the rated 8-10 kW average, not measured) |
| $/h | 8.038 |
| cases in the batch | 16 |
| batch wall | 333.9 s (first launch to last exit, mean of three batches: 333.3, 333.6, 334.8 s) |
| $/case | **0.0466** |
| Galaxy advantage per $ over the packed H100 server ($0.0930) | **1.99x** |

Three batches ran on one Galaxy, `glx7c`, `lock3` and `lock5`. In each, sixteen cases started together, one on each
pair of chips, on all 32 chips (`results/tenstorrent/galaxy-blackhole/<batch>.status`: flags, chips, commit, process
wall, device wall and final state of every case). All 48 cases finished. The batch walls are 333.3, 333.6 and 334.8 s,
0.4 % apart; the slowest process of a batch took 331.0 to 332.5 s and the device walls lie between 310.9 and 313.8 s
in every batch. AICLK was sampled every 10 s on every chip during each batch and never read below 1343 MHz
(`<batch>_*.aiclk`); host load peaked at 17.9, 17.5 and 30.9 on 64 cores. The power supplies read 8.38 kW on average
(`<batch>_power.log`), so the 10 kW charged is above what the box drew; at 8.38 kW the ratio would be 2.08x. A fourth
batch, `lock4`, shared the host with another tenant's 64-thread job (load 77.7) and took 344.2 s with the same device
walls; it is not in the mean, and with it the ratio is 1.98x. The H100 side of the ratio is one run. The sixteen
cases of a batch are eight starts run twice (the potentialFoam start and seven with the velocity scaled by
1 +- k x 1e-7). Each start ended in the same final state on both of its chip pairs and in all three batches, so the
drag grade of `glx7c` holds for all of them. It is in
[accuracy.md](accuracy.md): -4.2 +- 4.7 counts against the 12.5 bar.

The Galaxy ran a later program than the QuietBox 2 row: the multigrid pressure solve and the assembly changes of the
[tutorial](tutorial.md)'s Part 2 line, with `--usolve jacobi3 --tsolve jacobi`. On two chips that line takes 39.3 s
for the first 100 iterations against 161 s for the v0.1.0 line. The QuietBox 2 has not run it as a whole box yet, so
its row stays the v0.1.0 run. The multigrid pressure solve is an algorithm a GPU can use too; SPUMA's GAMG already is
one, with the settings its authors tuned for GPUs.

The B200 row is derived. One case ran on one B200; the 8-GPU batch is assumed to take the same time, which flatters
the B200 (the measured H100 batch of 8 took 4 % longer than its fastest member).

### Packed GPUs

One case uses 6 GiB of an H100's 80 and keeps the GPU 53 % busy, so one case per GPU is not the GPU at its best.
Under NVIDIA MPS several cases share a GPU. One H100 SXM was measured with 2, 4 and 8 cases at once
(`bench/nvidia/pack_plan.sh`, raw data in `results/nvidia/h100-packed/`, one line per cell in `cells.tsv`), same case,
same precision mode, every case passing the drag check. The server is priced as eight such GPUs:

| cases per GPU | 2 | 4 | 8 | 8, Richardson smoother |
|---|---|---|---|---|
| batch wall, one GPU | 891.3 s | 1,331.6 s | 2,122.3 s | 2,062.2 s |
| busy board power per GPU | 295.6 W | 356.5 W | 409.5 W | 403.3 W |
| wall kW, 8 GPUs | 3.72 | 4.23 | 4.69 | 4.63 |
| $/h | 10.207 | 10.308 | 10.396 | 10.386 |
| cases in the batch | 16 | 32 | 64 | 64 |
| $/case | 0.1579 | 0.1192 | 0.0958 | **0.0930** |
| QuietBox 2 advantage per $ | 1.37x | 1.03x | 0.83x | **0.81x** |

The last column is the GPU at its best so far: the eight cases use the Richardson smoother in the pressure solver
(`bench/nvidia/fvSolution.spuma.mbs.richardson`), the setting the SPUMA paper reports fastest on a GPU. At $0.0930 per
case the packed H100 server is 1.24x cheaper than the QuietBox 2. These rows are derived: a whole 8-GPU server with
eight cases per GPU has not been measured. A cell of twelve cases per GPU (73 GiB of the 80) ran 300 iterations only
and is not priced. Two things the packed number does not show: a packed batch returns its first result later
(2,122 s for eight cases against 681 s for one case alone on that GPU), and each packed case holds one host core, 64
for the server.

## A fair baseline

The GPU side is [SPUMA](https://arxiv.org/abs/2512.22215), the CUDA port of OpenFOAM v2412, the strongest public GPU
OpenFOAM we know of. The rules we held ourselves to:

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
  store price, which a buyer would negotiate down, and its full power rating.
- **Cases per GPU: packed until the GPU is full.** One case per GPU leaves an H100 half idle, so the comparison also
  prices 2, 4 and 8 cases per GPU under NVIDIA MPS ("Packed GPUs" above). The packed server, not the one-case row, is
  the baseline the QuietBox 2 has to beat.

Build and run scripts: `bench/nvidia/spuma_build.sh`, `spdp_build.sh`, `spuma_pack.sh`, `spuma_min.sh`,
`spuma_run.sh`, `boundfix.sh`.

## Hardware and software

| | Tenstorrent | NVIDIA |
|---|---|---|
| system | QuietBox 2: 2x p300c (4 Blackhole chips), AMD Ryzen 7 9700X host, 256 GB | 8x H100 80GB HBM3 SXM (700 W limit), 2x Xeon Platinum 8480+; 1x B200 |
| clocks | AICLK 1350 MHz on all four chips for the whole run (`vq3_aiclk.log`, every 10 s) | GPU clocks as reported by nvidia-smi (`gpu.csv`, every second) |
| software | ttnn 0.68.0, tt-fluid at this release's device program | SPUMA (OpenFOAM v2412 GPU port), NVHPC, driver 615.71.09 |
| precision | fp32 throughout | SPDP mixed |

## What the number is not

- It is not a speed record. One H100 alone finishes a case in about 750 s, a pair of Blackhole chips in about 330 s
  on the current program, and one p300c board took about 1300 s on the v0.1.0 one. Per dollar the QuietBox 2 row is
  ahead of a GPU server that runs one case per GPU and behind a packed one; the Galaxy is ahead of both.
- It is one case. HPC_motorbike Small is a realistic snappyHexMesh external-aerodynamics mesh, but other meshes and models will land
  elsewhere.
- The Galaxy number is the mean of three batches. The packed GPU rows are one run of one GPU, with eight assumed.
- The 65 M-cell occDrivAer car case is on the roadmap. We do not quote numbers for it here because its raw data is
  not in this release.

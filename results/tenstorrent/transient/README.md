# Transient solvers on one Blackhole chip

Result rows of `ttfluid.device.run_mesh` (what `ttfluid run` calls), one Blackhole chip of a Galaxy, stock ttnn wheel,
AICLK 1350 MHz sampled during each run (recorded in each row), three runs per row.

| file | case | steps | device time per step |
|---|---|---|---|
| `B100.jsonl` | icoFoam, cavity tutorial (400 cells) | 100 | 1.55 ms |
| `PIM100.jsonl` | pimpleFoam, pitzDaily with k-omega SST (12,225 cells), deltaT 1e-5 | 100 | 22.1 ms |
| `PISO100.jsonl` | pisoFoam, same case | 100 | 22.1 ms |
| `BWPIM100.jsonl` | pimpleFoam, same case, backward time scheme | 100 | 22.3 ms |
| `LES100.jsonl` | pimpleFoam, same mesh, LES Smagorinsky (sha 34e275d, chip 9, AICLK 1350, 3 runs) | 100 | 21.4 ms |
| `WALE100.jsonl` | pimpleFoam, same mesh, LES WALE (sha 5fa8c9c, chip 9, AICLK 1350, 3 runs) | 100 | 20.9 ms |
| `KEQN100.jsonl` | pimpleFoam, same mesh, LES kEqn (sha 94b12ef, chip 9, AICLK 1350, 3 runs) | 100 | 21.5 ms |
| `LESSTOCK100.jsonl` | pisoFoam, OpenFOAM's LES pitzDaily tutorial as shipped: dynamicKEqn, turbulentInlet, backward (sha c1cbd4a, chip 29, AICLK 1350, 3 runs). Not graded step by step: `LESSTOCK2.jsonl` is two steps against the CPU emulator (inlet and random generator equal, U 1.2e-4), the grade is on time-averaged profiles, `lesprofile/` | 100 | 25.8 ms |
| `lesprofile/T1.jsonl` ... `T10.jsonl` | the same tutorial to 0.5 s as ten runs of 5,000 steps, each started from the state of the one before (sha 5593c76, chip 29, AICLK 1350). `bench/profilegrade.py` on the ten states: 1,995 profile points, 95th percentile 1.78 batch errors from OpenFOAM v2412 (bar 3), 17.8 against OpenFOAM's k-omega SST run | 50,000 | 25.1 ms |
| `lesprofile_smag/T1.jsonl` ... `T10.jsonl` | the tutorial with `LESModel Smagorinsky`, ten runs of 5,000 steps as above (sha a5e7bfe, chip 29, AICLK 1350). 1,991 profile points, 95th percentile 1.40 batch errors from OpenFOAM v2412 with Smagorinsky (bar 3), 35.3 against OpenFOAM's k-omega SST run | 50,000 | 24.2 ms |
| `lesprofile_wale/T1.jsonl` ... `T10.jsonl` | the tutorial with `LESModel WALE`, ten runs of 5,000 steps as above (sha a5e7bfe, chip 10, AICLK 1350). 1,995 profile points, 95th percentile 1.73 batch errors from OpenFOAM v2412 with WALE (bar 3), 14.4 against OpenFOAM's k-omega SST run | 50,000 | 24.2 ms |
| `AVG100.jsonl` | the Smagorinsky case with `fieldAverage` of U and p (sha 8ba63f6, chip 9, AICLK 1350, 3 runs) | 100 | 21.4 ms |
| `OUT3.jsonl` | pimpleFoam, pitzDaily with k-omega SST, 3 outer correctors, U relaxed by 0.7 (sha 1dda4f7, chip 9, AICLK 1350, 3 runs) | 100 | 67.3 ms |
| `ADJ100.jsonl` | pimpleFoam, pitzDaily with k-omega SST, `adjustTimeStep yes`, maxCo 0.5 (sha 9722007, chip 10, AICLK 1350, 3 runs). `ADJ3.jsonl` is three steps against the CPU emulator (U 8.1e-5, third time step 5.5875e-6 s, OpenFOAM's to 6e-6) | 100 | 22.8 ms |
| `H1M.jsonl` | icoFoam, HPC lid-driven cavity 3D, 1 M cells | 15 | 58.7 ms |
| `H8M.jsonl` | icoFoam, HPC lid-driven cavity 3D, 8 M cells, one case on four chips (sha b4dc09a, chips 4-7, AICLK 1350, 3 runs) | 15 | 220.3 ms |
| `CAVBAD.jsonl`, `PIMBAD.jsonl` | controls: `--broken-arm ddt-old` drops the old-time value | | fail their accuracy gate, as they must |

Each final state is graded against OpenFOAM v2412 in double precision; the numbers and the bars are in
[docs/accuracy.md](../../../docs/accuracy.md), section 5, and `bench/fieldgrade.py` prints a grade.

## A filled Galaxy: 32 cases at once

`batch1M/`: the 1 M cell cavity on all 32 chips of a Blackhole Galaxy at once, one case per chip, three batches of two
runs each after a reset (192 runs). `batch1M.grade` has one line per chip and batch (device time of each run in ms for
the 15 steps, clock samples, error against the converged OpenFOAM run, digest of the final U and p) and
`batch1M.status` the batch log.

| | |
|---|---|
| device time for 15 steps | 880.2 ms fastest, 883.0 ms median, 883.8 ms slowest |
| per time step, slowest chip | 0.0589 s |
| final states | 96, one digest, the single-chip run's |
| error against converged OpenFOAM | U 9.1e-5, p 7.7e-4 on every chip (bars 1.2e-3, 9.1e-3) |
| AICLK during the runs | 1350 MHz in 190 runs, 1343 MHz in 2 |
| cost | $6.2e-5 per 15-step run: 0.884 s at $8.04 per hour for the Galaxy (bench/per_dollar.py's formula), 32 cases at once |

The cost counts the time steps only, as the benchmark does (mesh, lowering and I/O excluded). A whole process, which
loads the lowered case and runs it twice, takes 7.8 s. There is no GPU number for this case yet.

`batch8M/`: the 8 M cell cavity as eight cases at once, each on four chips of the Galaxy, three batches of two runs
each after a reset (48 runs, sha b4dc09a). `batch8M.grade` has one line per case and batch, `batch8M.status` the
batch log.

| | |
|---|---|
| device time for 15 steps | 3303.5 ms fastest, 3305.3 ms median, 3306.4 ms slowest |
| per time step, slowest case | 0.2204 s |
| final states | 24, one digest, the single case's (`H8M.jsonl`), so its grade holds for all: U 1.0e-3, p 7.2e-3 against converged OpenFOAM (bars 1.3e-3, 9.3e-3) |
| AICLK during the runs | 1350 MHz in 47 runs, 1343 MHz in 1 |
| cost | $9.2e-4 per 15-step run: 3.306 s at $8.04 per hour for the Galaxy, 8 cases at once |

A whole process of this batch takes 19 to 20 s with eight sharing the host.

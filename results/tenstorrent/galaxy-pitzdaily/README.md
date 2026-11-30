# pitzDaily on a filled Galaxy: 640 cases at once

OpenFOAM's `simpleFoam/pitzDaily` tutorial (k-epsilon, 12,225 cells, unmodified) on all 32 chips of a Blackhole
Galaxy, twenty copies per chip on 6 cores each:

```bash
ttfluid run cases/kEpsilon --arch bh12 --chips 1 -n 2000 --no-check --out bB_cC.jsonl --write bB_cC.case -- --cores 6 --pack 20
```

One such process per chip, 32 started together, three batches after a reset (`batch.status`, commit 47c3949). Every
case runs to the tutorial's residualControl stop, which the device program reaches at iteration 273 (OpenFOAM at
281).

| | |
|---|---|
| batch wall, first launch to last exit | 22.88, 18.31, 18.47 s (mean 19.88 s for 640 cases) |
| device time of a case | 7,188.8 to 7,189.3 ms over all 1,920 cases |
| AICLK during the runs | 1350 MHz in every row |
| final states | 1,920, one state: pressure drop -0.66 %, reattachment -1.03 % from converged OpenFOAM v2412 fp64 (bar 1.27 %, where OpenFOAM's own stop state lies), PASS |

`rows.jsonl` has one row per case (batch, chip, copy, iterations, device time, clock samples), `b1.aiclk` to
`b3.aiclk` the clock of all 32 chips and the host load every second, and `batch.grade` the accuracy grade.
`c2arm.grade` is the control: the same run with the model constant C2 at 1.90 instead of 1.92 fails the grade.

# pitzDaily on a CPU server

`cpu_quiet.out`: OpenFOAM v2412 (fp64, serial `simpleFoam`, opencfd container) on the unmodified
`simpleFoam/pitzDaily` tutorial (k-epsilon, 12,225 cells), N cases at once on an AMD EPYC 9354P (32 cores, 64
threads), each case pinned to its own hardware thread with `taskset`. One `CELL` line per batch: the host load
average before and after, the makespan from the first launch to the last exit, how many cases converged, their
iteration counts (281 for every case) and each case's ExecutionTime.

`v=lean` has the function objects removed and writes the fields once at the end, which is what the device run does.
`v=shipped` is the tutorial's own controlDict. Five batches per cell.

| cases at once | lean, fastest makespan | per case | shipped, fastest makespan |
|---|---|---|---|
| 32 | 9.24 s | 0.289 s | 9.25 s |
| 64 | 11.49 s | 0.180 s | 12.17 s |

The host also carried other jobs (load 38 to 60 before the batches started), so these are not the best a quiet
server can do. `bench/per_dollar.py` prices the fastest 64-case batch.

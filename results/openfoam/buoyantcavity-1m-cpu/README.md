# OpenFOAM v2412 fp64 on a CPU server: buoyantcavity-1m

Timed runs for the CPU column of `bench/per_dollar.py` ("Against a CPU server" in docs/performance.md), taken
2026-11-30 and 2026-12-01 by `bench/cpu/bench.sh` on the EPYC 9354P (32 cores) that hosts our Galaxy, in the
`opencfd/openfoam-default:2412` container, during booked quiet windows with other jobs paused.

- `cells.out`: one `CELL` line per run. `cases=K ranks=R` means K copies of the case at once with R MPI ranks each,
  every rank pinned to its own core. `loop_makespan_s` is the solver loop (first `Time =` to `End`, slowest copy),
  the number the table uses; `process_makespan_s` is the whole solver process. `load1_before` and `busy_before`
  (cores busy from other jobs over the 5 s before the run) say how quiet the host was; within a window load1 also
  carries our own previous run.
- `bench.status`: each window's open, start load and close.
- `log.<copy>_<K>x<R>`, `stamps.<copy>_<K>x<R>`: the solver log and time stamps of the last run of each mode.

Copies: `cavityG` is the refined `buoyantCavity` mesh (`82 x 350 x 35 = 1,004,500` cells, 100 SIMPLE iterations) with
the tutorial's shipped `p_rgh` solver (GAMG); `cavityP` changes only `p_rgh` to DIC-PCG. On 32 ranks, shipped GAMG
is faster (`10.79 s` min of 3 vs `11.30 s` for DIC-PCG, and both beat 8x4 packing at `17.82` and `22.18 s` per case),
so the table uses `cavityG` 1x32.

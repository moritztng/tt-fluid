# OpenFOAM v2412 fp64 on a CPU server: dambreak-1m

Timed runs for the CPU column of `bench/per_dollar.py` ("Against a CPU server" in docs/performance.md), taken
2026-11-30 by `bench/cpu/bench.sh` on the EPYC 9354P (32 cores) that hosts our Galaxy, in the
`opencfd/openfoam-default:2412` container, during booked windows with other jobs on the host paused.

- `cells.out`: one `CELL` line per run. `cases=K ranks=R` means K copies of the case at once with R MPI ranks each,
  every rank pinned to its own core. `loop_makespan_s` is the solver loop (first `Time =` to `End`, slowest copy),
  the number the table uses; `process_makespan_s` is the whole solver process. `load1_before` and `busy_before`
  (cores busy from other jobs over the 5 s before the run) say how quiet the host was; within a window load1 also
  carries our own previous run.
- `bench.status`: each window's open, start load and close.
- `log.<copy>_<K>x<R>`, `stamps.<copy>_<K>x<R>`: the solver log and time stamps of the last run of each mode.
- Plans and case preparation: `bench/cpu/plan*.txt`, `bench/cpu/prep*.sh`.

`cells_paused.out`: the run of eight cases of four ranks crossed into another job's window and its container was paused once, 2158.88 s between steps 535 and 536 (see its stamps). It makes no number in the table; with the pause taken out it is 1480.08 s for 8 cases, twice the cost per case of one case on 32 ranks.

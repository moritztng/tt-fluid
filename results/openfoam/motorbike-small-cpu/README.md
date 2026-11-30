# OpenFOAM v2412 fp64 on a CPU server: motorbike-small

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

Copies: `small100` is the case's own fvSolution and `smallG100` p on GAMG, both 100-iteration probes; `smallG` is the 800-iteration run the table uses. `smallG100_2x16` is two cases at once on 16 ranks each, the packed probe (450.73 s for two against 207.65 s for one on 32 ranks).

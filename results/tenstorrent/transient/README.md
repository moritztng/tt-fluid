# Transient solvers on one Blackhole chip

Result rows of `ttfluid.device.run_mesh` (what `ttfluid run` calls), one Blackhole chip of a Galaxy, stock ttnn wheel,
AICLK 1350 MHz sampled during each run (recorded in each row), three runs per row.

| file | case | steps | device time per step |
|---|---|---|---|
| `B100.jsonl` | icoFoam, cavity tutorial (400 cells) | 100 | 1.55 ms |
| `PIM100.jsonl` | pimpleFoam, pitzDaily with k-omega SST (12,225 cells), deltaT 1e-5 | 100 | 22.1 ms |
| `PISO100.jsonl` | pisoFoam, same case | 100 | 22.1 ms |
| `H1M.jsonl` | icoFoam, HPC lid-driven cavity 3D, 1 M cells | 15 | 58.7 ms |
| `CAVBAD.jsonl`, `PIMBAD.jsonl` | controls: `--broken-arm ddt-old` drops the old-time value | | fail their accuracy gate, as they must |

Each final state is graded against OpenFOAM v2412 in double precision; the numbers and the bars are in
[docs/accuracy.md](../../../docs/accuracy.md), section 5, and `bench/fieldgrade.py` prints a grade.

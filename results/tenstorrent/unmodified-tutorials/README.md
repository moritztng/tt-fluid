# Unmodified OpenFOAM tutorials on one Blackhole chip

Raw records behind the coverage table in [docs/coverage.md](../../../docs/coverage.md). Each directory is one case.

- `stock/<case>/`: the tutorial as shipped. `res.json` is the device record (iterations, device time, final residuals, per-phase timing), `aiclk.txt` the AICLK samples taken during the run.
- `hpc/<case>/`: the larger meshes (`cav1m`, `naca_1Mb`, `damBreak_1M`, `buoy1m_*`, `cav8m`, `occDrivAer_1.6M_1chip_d8b177a`). `res.jsonl` is the device record, `run.log` the command output, `aiclk.txt` the clock samples, `grade.txt` the field grade against OpenFOAM where one exists.
- `fresh-box*/`: first-time user transcripts from an empty machine.
- `can-fail-arms/`: planning and validation records for cases the chip run refuses or cannot yet run.

`stock/damBreak_1s` and `stock/damBreakRAS_1s` have no `aiclk.txt` of their own. They ran on the same card right after `stock/damBreak` and `stock/damBreakRAS` and inherit the clock recorded there.

The case paths inside the records are the paths on the run host.

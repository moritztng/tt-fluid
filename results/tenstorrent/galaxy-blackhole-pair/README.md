# HPC_motorbike Small on two chips of a Blackhole Galaxy: the tutorial's run line

One case on two neighbouring chips (`--mesh 1,2`), stock ttnn 0.68.0 wheel, 2026-11-28. These legs back the device
times in the [tutorial](../../../docs/tutorial.md) and the changelog. They are two chips of a Galaxy, not a
QuietBox 2: the cost table in the README does not use them.

| leg | run line | iterations | device time | run wall | process wall | host peak |
|---|---|---|---|---|---|---|
| `C.100` | the line before (`--l1 1 --gcache 14`) | 100 | 161.15 s | 164.39 s | 234.6 s | 31.1 GB |
| `S.d100` | `--l1 2 --l1-bytes 1461760 --lsplit 1 --gcache 32 --bpatch 4` | 100 | 136.01 s | 138.43 s | 227.2 s | 28.6 GB |
| `S2.d100` | the same line, images read by stored bytes only | 100 | 136.01 s | 138.81 s | 159.3 s | 11.3 GB |
| `S.800` | as `S.d100`, forces on | 800 | 1,031.5 s | 1,031.9 s | 1,141.1 s | 31.0 GB |
| `XC.1` | as `S2.d100`, the day's control for the two legs below | 100 | 136.01 s | 136.11 s | 156.4 s | 11.9 GB |
| `XC.2` | `XC.1` again | 100 | 136.01 s | 136.11 s | 160.1 s | 11.9 GB |
| `X63.1` | as `XC.1` with `--bgts 6 --tgts 3` | 100 | 133.52 s | 137.67 s | 170.9 s | 11.9 GB |
| `B3.1` | the tutorial's line, with the shares given by hand: `--l1 1 --l1-bytes 1461760 --lsplit 2 --cse 2 --tabdense 530 --span 2 --bgts 6 --tgts 3` | 100 | 108.18 s | 112.20 s | 140.7 s | 14.4 GB |
| `B3.2` | `B3.1` again | 100 | 108.21 s | 108.29 s | 130.7 s | 14.4 GB |
| `M3.1` | the same line on the build with the fp32 omega floor (2ab0309) | 100 | 107.99 s | 111.97 s | 139.2 s | 11.9 GB |
| `M3d.1` | the tutorial's line as it is printed, no share option given, on the same build | 100 | 107.96 s | 108.03 s | 129.2 s | 11.9 GB |
| `B352.1` | `B3.1`'s line with `--bgts 5 --tgts 2` | 100 | 112.41 s | 116.25 s | 142.0 s | 14.4 GB |
| `J.1` | Jacobi PCG for p, the fastest line without multigrid on build ba6e21c, chips 10 and 11 | 100 | 74.12 s | 75.76 s | not recorded | not recorded |
| `J.2` | `J.1` again | 100 | 74.11 s | 74.19 s | not recorded | not recorded |
| `MG.1` | the tutorial's line: matched multigrid for p (`--amg --amg-kind matched --amg-stack`, `--l1 3 --lsplit 1 --pseg 4 --span 3`), same build and chips | 100 | 51.57 s | 53.16 s | not recorded | not recorded |
| `MG.2` | `MG.1` again | 100 | 51.57 s | 51.62 s | not recorded | not recorded |
| `MG5c.1` | `MG.1`'s images on build e789cbb (newer kernels), chips 12 and 13 | 100 | 49.39 s | 49.43 s | not recorded | not recorded |
| `MG5c.2` | `MG5c.1` again | 100 | 49.39 s | 49.43 s | not recorded | not recorded |
| `S5.1` | the tutorial's line: `MG.1` with `--page 32 --wplace 3 --dedup 2 --tdefer 1`, same build and chips | 100 | 43.22 s | 43.26 s | not recorded | not recorded |
| `S5.2` | `S5.1` again | 100 | 43.22 s | 43.27 s | not recorded | not recorded |
| `L6c.1` | `S5.1`'s images on build c8a4cad (the kernels of the two options below, both off) | 100 | 43.19 s | 43.22 s | not recorded | not recorded |
| `L6c.2` | `L6c.1` again | 100 | 43.19 s | 43.22 s | not recorded | not recorded |
| `L6.1` | the tutorial's line: `S5.1` with `--deadpass 1 --kfold 1 --gcache 4`, same build and chips | 100 | 40.46 s | 40.50 s | not recorded | not recorded |
| `L6.2` | `L6.1` again | 100 | 40.45 s | 40.50 s | not recorded | not recorded |
| `J3c.1` | `L6.1`'s images on build 3118b32, chips 0 and 1 | 100 | 40.61 s | 40.64 s | not recorded | not recorded |
| `J3c.2` | `J3c.1` again | 100 | 40.60 s | 40.64 s | not recorded | not recorded |
| `J3.1` | `L6.1` with `--usolve jacobi3 --tsolve jacobi --ucad 2` on images lowered with `--l1 2 --lsplit 2` and the default gather cache, same build and chips | 100 | 39.33 s | 41.26 s | not recorded | not recorded |
| `J3.2` | `J3.1` again | 100 | 39.33 s | 39.37 s | not recorded | not recorded |

- Device time is core 0's cycle count over the iterations at 1350 MHz (`run 0 wall ... ticks [...]` in each log). The
  process wall includes the image upload, the state download and the save.
- 161.15 s / 136.01 s = 1.18, 161.15 s / 108.18 s = 1.49 and 136.01 s / 108.18 s = 1.26. The saved states of
  `C.100`, `S.d100`, `S2.d100`, `XC.1`, `X63.1` and `B3.1` are bit for bit the same file contents (compared outside
  this repository; the states are 1 GB each and not stored here). Their residual and force histories are here and
  identical: `*.hist.json`.
- `M3.1` runs the build that floors omega at 1e-6 in fp32 (changelog, Fixed). That moves the rounding of every fp32
  run from its first iterations, so its history differs from the others in the last digits. The options of the line
  are the same as in `B3.1`, and the device time is within 0.2 %.
- `M3d.1` gives neither `--bgts` nor `--tgts`. Its log has the line `--bgts / --tgts auto: 6 / 3`, its state and
  history are `M3.1`'s bit for bit, and its device time is 0.02 % from `M3.1`'s.
- `XC.2` and `B3.2` are second runs of `XC.1` and `B3.1`. Each ends on the same state as its first run, and the
  device times are 0.005 % and 0.02 % apart, so 1.26 holds with two runs on each side.
- `B352.1` is `B3.1` with the shares the tutorial gave before. 112.41 s / 108.18 s = 1.04, and the state is the
  same.
- `*.clk`: one line per second with the time, `in` or `out` of the iterations, the host load and the AICLK of both
  chips in MHz, read from sysfs while the leg ran. In the iterations every sample is 1343 to 1350 MHz.
- `S.800.cd` is the output of `python3 bench/cdgrade.py --run S.800.hist.json:0 --from 201`: Cd is 9.6 counts above
  OpenFOAM fp64 on iterations 201-799, inside the one-run band of 17.8. The grade of record is the pool in
  [docs/accuracy.md](../../../docs/accuracy.md), not this one run.
- `J` and `MG` ran interleaved (`J.1`, `MG.1`, `MG.2`, `J.2`) on 2026-11-28. 74.12 s / 51.57 s = 1.44, and
  161.15 s / 51.57 s = 3.12 against `C.100`. The pressure solve takes 11.21 s of the 51.57 s against 28.14 s
  of the 74.12 s (`phase p_solve` in each log). Multigrid changes the iterates, so `MG` does not end on the
  state of `J`; the two `MG` legs end on the same residuals and forces (`last` in each `jsonl`), and so do the two
  `J` legs. Their `*.clk` files carry the load and the AICLK of both chips (`node10`, `node11`) by name.
- `MG5c` and `S5` ran interleaved (`MG5c.1`, `S5.1`, `S5.2`, `MG5c.2`) on 2026-11-29. 49.39 s / 43.22 s = 1.14, and
  161.15 s / 43.22 s = 3.73 against `C.100`. Assembly takes 23.4 s of the 43.22 s against 29.2 s of the 49.39 s (the
  phases `mom`, `p_asm`, `turb_asm` and `flux`). All four legs end on the same residuals and forces (`last` in each
  `jsonl`): the four options move data, not values. Their `*.clk` files have a sample every 2 s (`n12`, `n13`); the
  800 MHz samples at either end are the chips idle before and after the run, every sample between is 1343 or 1350.
- `L6c` and `L6` ran interleaved (`L6c.1`, `L6.1`, `L6.2`, `L6c.2`) on 2026-11-29, chips 12 and 13. 43.19 s / 40.45 s
  = 1.07, and 161.15 s / 40.45 s = 3.98 against `C.100`. Assembly takes 21.1 s of the 40.45 s against 23.4 s of the
  43.19 s. All four legs end on the residuals and forces of `S5` (`last` in each `jsonl`). The `L6` images keep four
  gather cache slots where `S5` has six: the two tables the options add take that L1 memory.
- `J3c` and `J3` ran interleaved (`J3c.1`, `J3.1`, `J3.2`, `J3c.2`) on 2026-11-29, chips 0 and 1. 40.60 s / 39.33 s
  = 1.03. The U solve takes 5.37 s of the 39.33 s against 7.66 s of the 40.60 s (`phase U_solve`), with 5,750 sweeps
  where BiCGStab needs 3,206 iterations (`its0` to `its2` in each `hist.json`). `J3c` ends on the residuals and
  forces of `L6`; `J3` solves U, k and omega with another method and ends elsewhere (`last` in each `jsonl`), the
  same in both legs. The wall time of `J3.1` includes 2 s of kernel compilation, the first run of a new program. The
  `*.clk` files have two samples a second (`node0`, `node1`), marked `in` while the device runs: every `in` sample
  is 1343 or 1350.
- Home paths in the logs are shortened to `~`. Nothing else is edited.

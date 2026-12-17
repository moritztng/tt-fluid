# One H100 SXM, brae ef66d0f vs cef8739 on one box (RT-28)

Why the 8x H100 server (brae `cef8739`, driver 595) ran 1.3x slower per GPU than the one-GPU run of record in
`../h100-brae/` (brae `ef66d0f`, driver 615.71.09). Answer: neither the build nor the driver. The run of record used
tt-fluid's tuned `fvSolution.spuma.mbs`; the server used the shipped dictionaries.

Box: vast.ai instance 66494840 on machine 140932 (the run of record's machine), 2026-12-17, one H100 SXM 80 GB,
700 W limit, driver 615.71.09, 2x Xeon Platinum 8568Y+. Case `mbs_np1_bin`, 800 iterations, 3 cases under MPS, cold.
Both runtimes on the box at once: `/opt/brae_ef66d0f` (CUDA 13.3 build, the run of record's runtime) and `/opt/brae`
(`cef8739`, CUDA 13.1.2 build, the server's runtime). Cells ran in build order ef66d0f, cef8739, cef8739, ef66d0f. Before
the third cell the case's `system/fvSolution` was switched from the shipped file (`b689846f`) to
`fvSolution.spuma.mbs` (`661b024f`, GAMG pressure, smoothSolver for U/k/omega, same tolerances), so each build ran
once with each dictionary. `dicts.md5` in every case directory records which. SM clock is the median of 1 Hz samples
taken during each cell (`gpu_*.csv`).

| cell | build | fvSolution | wall s | solver loop s | cases/h | SM clock | Cd / Cl vs OpenFOAM v2412 fp64 |
|---|---|---|---:|---|---:|---:|---|
| AB1 | ef66d0f | shipped | 707.38 | 569 / 544 / 571 | 15.27 | 1980 MHz | -1.3 / -2.4 counts, PASS |
| AB2 | cef8739 | shipped | 708.22 | 570 / 544 / 573 | 15.25 | 1980 MHz | -1.3 / -2.4 counts, PASS |
| AB3 | cef8739 | spuma.mbs | 565.01 | 423 / 419 / 423 | 19.11 | 1980 MHz | +3.2 / +12.7 counts, PASS |
| AB4 | ef66d0f | spuma.mbs | 555.26 | 411 / 409 / 412 | 19.45 | 1980 MHz | +3.2 / +12.7 counts, PASS |

- Build: ef66d0f is 0.1 % faster than cef8739 with the shipped dictionaries and 1.7 % faster with the tuned ones.
  The builds are equal to within the noise of one cell each.
- Driver: on driver 615.71.09 with the shipped dictionaries ef66d0f takes 707 s, against 728 s for cef8739 on driver 595 in
  `../h100-1gpu/` at 1830 MHz, a difference the 8 % lower clock covers. The driver is not the gap either.
- Dictionary: the tuned `fvSolution` is 1.25x faster with cef8739 (708.22 / 565.01) and 1.27x with ef66d0f. AB4
  reproduces the run of record (555.3 s against 559.7 s) and writes the same `coefficient.dat` (`9dd549f1`), so
  that run used this dictionary.

All 6 shipped-dictionary cases wrote `af1c37d4`, the same `coefficient.dat` as the 48 server cases; all 6
tuned-dictionary cases wrote `9dd549f1` (`coefficient.md5`). The tuned dictionary is a solver setting any brae user can
choose and it stays inside the accuracy band, so it is the GPU at its best. The 8x server measured with the shipped
dictionaries, 116.5 cases/h, becomes about 146 cases/h with the tuned one (scaled by the same-box cef8739 ratio
1.253, not measured on the server).

`graded.json` is `bench/gpu/grade_session.py` on the session.

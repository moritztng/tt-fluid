# H100 SXM, brae k=3 under MPS (run of record, 2026-12-02)

Built from `simd-ai/brae` `ef66d0f` (2026-11-26, CUDA 13.3), tt-fluid `d863c99`, HPC_motorbike Small binary mesh,
800 iterations, ASCII write at the end, three cases on one GPU under MPS, SM clock 1980 MHz.
Timed G1 cells from 2026-12-17 on run `cef8739` (v0.4.1); on the RTX PRO 6000 dev card the two differ by under
2 % at 100 iterations (116.88 vs 114.91 s, `../rtx-pro-6000-dev/`).

The case dictionaries of this run were not recorded (cells from 2026-12-17 record their md5 in `dicts.md5`).

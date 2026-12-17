# One H100 SXM, HPC_motorbike Small, 800 iterations

One-GPU box rented on vast.ai on 2026-12-17 (instance 66423485, machine 158166): one H100 SXM 80 GB (700 W limit,
driver 595.112.13, the same driver as the 8x server in `../h100-server/`) on a host with 2x EPYC 9354 (128 threads visible to the
container, 30 vCPUs in the offer) and 503 GB RAM. Case `mbs_np1_bin` with the shipped dicts (`dicts.md5` in every
case directory matches `bench/gpu/dicts.ref.md5`). Solver: stock brae (simd-ai/brae cef8739, v0.4.1 defaults), the same
build as the server session. Clock is the median SM clock sampled every second during each cell (`gpu_*.csv`).

| cell | what | wall s | s/case | cases/h | SM clock | Cd / Cl vs OpenFOAM v2412 fp64 |
|---|---|---:|---:|---:|---:|---|
| TTS_brae_1gpu_cold_r1 | time to solution: one case on one GPU, cold start | 400.00 | 400.00 | 9.0 | 1830 MHz | -1.3 / -2.4 counts, PASS |
| TTS_brae_1gpu_cold_r2 | same | 401.45 | 401.45 | 9.0 | 1830 MHz | -1.3 / -2.4 counts, PASS |
| TTS_brae_1gpu_cold_r3 | same | 398.53 | 398.53 | 9.0 | 1830 MHz | -1.3 / -2.4 counts, PASS |
| TTS_brae_1gpu_warm | same, partitioned mesh already cached | 398.42 | 398.42 | 9.0 | 1830 MHz | -1.3 / -2.4 counts, PASS |
| T_brae_mps_k3_cold_r1 | 3 cases on the GPU under MPS, cold | 728.15 | 242.72 | 14.8 | 1830 MHz | -1.3 / -2.4 counts, PASS |

Time to solution on one GPU is 400.0 s (mean of 3 cold runs, spread 0.7 %); warm start saves under 1 %. Of it, 252 s
is the solver loop and the rest is start-up (reading, partitioning and uploading the mesh). The open-source brae
release has no multi-GPU build, so one GPU is its time to solution on any server.

The 3-case cell is the control for the server: its solver loop took 558-579 s per case, the same as on the 8x server
(550-578 s), so the server's per-GPU rate is not bound by its 96-vCPU host. All 7 cases here wrote the same
`coefficient.dat` as the 48 server cases (md5 `af1c37d4b567226dd32b8c707a84dac1`).

Both boxes are slower than the H100 run of record in `../h100-brae/` (brae ef66d0f built for CUDA 13.3, driver
615.71.09): 3 cases took 424 s of solver loop there and one case 151 s, against 558-579 s and 252 s here. Clock explains
3 % of it (1830 vs 1980 MHz; that run's own 1830 MHz repeats took 578 s wall against 559.7 s). The rest is the brae
build or the older driver; the budget did not cover the A/B on one box that would separate them. The per-dollar basis
keeps the faster number, so the comparison stays at the GPU's best.

`graded.json` is `bench/gpu/grade_session.py` on the session.

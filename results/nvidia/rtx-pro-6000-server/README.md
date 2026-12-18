# 8x RTX PRO 6000 Blackwell Server Edition, HPC_motorbike Small, 800 iterations

One full server rented on vast.ai on 2026-12-17 (instance 66389372, machine 160284): 8x RTX PRO 6000 Server Edition
(96 GB, 600 W limit, driver 620.73.04), 2x EPYC 9535 (256 threads), 1133 GB RAM. Case `mbs_np1_bin` with the shipped
dicts (`dicts.md5` in every case directory matches `bench/gpu/dicts.ref.md5`). Solver: stock brae (simd-ai/brae
cef8739, v0.4.1 defaults) for the single-GPU cells; SPUMA v2512 SPDP with the Richardson fvSolution for the 8-GPU MPI cell.
Clock is the median SM clock sampled every second during each cell (`gpu_*.csv`).

| cell | what | wall s | s/case | cases/h | SM clock | Cd / Cl vs OpenFOAM v2412 fp64 |
|---|---|---:|---:|---:|---:|---|
| T_brae_mps_k3_cold_r1 | throughput: 24 cases, 3 per GPU under MPS, cold | 959.52 | 39.98 | 90.04 | 2422 MHz | +9.2 / +4.6 counts, PASS |
| T_brae_mps_k3_cold_r2 | same | 958.77 | 39.95 | 90.12 | 2422 MHz | +9.2 / +4.6 counts, PASS |
| T_brae_mps_k3_cold_r3 | same | 958.59 | 39.94 | 90.13 | 2422 MHz | +9.2 / +4.6 counts, PASS |
| TTS_brae_1gpu_cold r1-r3 | one case alone on one GPU, cold, 3 cases at once on GPUs 0-2 (`tts1.sh`) | 437.27 / 437.44 / 435.57 | | | 2422 MHz | +9.2 counts, PASS |
| TTS_spumaD_mpi_np8_r1 | one case on all 8 GPUs, SPUMA MPI np=8, cold | 1507.01 | | | 2325 MHz | -1.0 / -9.4 counts, PASS |

Band: 17.8 counts for Cd (`bench/cdgrade.py`, window 201-800). All 75 brae runs wrote the same `coefficient.dat`
(`coefficient.md5`), so it is kept once per cell.

Time to solution on this server is one case on one GPU with brae (436.8 s mean). Spreading one case over 8 GPUs with SPUMA
is 3.4x slower: every rank sat blocked in the NVIDIA driver (GPU utilisation 22 %, about 105 W per GPU), the same
driver lock that made SPUMA with 8 cases per GPU under MPS crawl on this box (`gpu_T_spumaD_mps_k8_cold_r1.csv`,
aborted after about 105 of 800 iterations). Its second and third repetitions were not run. brae's open-source
release has no multi-GPU mode.

`graded.json` is `bench/gpu/grade_session.py` on the session; it covers the cells in `cells.tsv` (the 1-GPU TTS cells
were run by `tts1.sh` after the planned session and are graded with `bench/cdgrade.py` directly).

See `../rtx-pro-6000-tuned/` for the same-box tuned (`fvSolution.spuma.mbs`) vs shipped control on 1x RTX PRO 6000 SE:
under `k=3` MPS the solver loops tie (`835 s` vs `835 s`, wall `915.22 s` vs `919.34 s`), so the 8x server's `$0.0782/case`
does not move with the tuned dictionary. Unpacked (`k=1`), tuned cuts 1-GPU TTS to `364.52 s` (`287 s` loop).

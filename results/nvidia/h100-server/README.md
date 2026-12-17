# 8x H100 SXM server, HPC_motorbike Small, 800 iterations

One full server rented on vast.ai on 2026-12-17 (instance 66414205, machine 160176): 8x H100 SXM 80 GB (700 W limit,
driver 595.112.13), a VM with 96 vCPUs of 2x Xeon Platinum 8462Y+ and 1450 GB RAM. Case `mbs_np1_bin` with the shipped
dicts (`dicts.md5` in every case directory matches `bench/gpu/dicts.ref.md5`). Solver: stock brae (simd-ai/brae
cef8739, v0.4.1 defaults). Clock is the median SM clock sampled every second during each cell (`gpu_*.csv`).

| cell | what | wall s | s/case | cases/h | SM clock | Cd / Cl vs OpenFOAM v2412 fp64 |
|---|---|---:|---:|---:|---:|---|
| T_brae_mps_k3_cold_r1 | throughput: 24 cases, 3 per GPU under MPS, cold | 741.12 | 30.88 | 116.6 | 1980 MHz | -1.3 / -2.4 counts, PASS |
| T_brae_mps_k3_cold_r2 | same | 741.52 | 30.90 | 116.5 | 1980 MHz | -1.3 / -2.4 counts, PASS |
| T_brae_mps_k3_cold_r3 | same, cut by the session deadline at 581-654 of 800 iterations | (561.83) | | | 1980 MHz | not a full run |

Band: 17.8 counts for Cd (`bench/cdgrade.py`, window 201-800). The 48 cases of r1 and r2 wrote the same
`coefficient.dat` (`coefficient.md5`). r3 ran at the same per-iteration rate as r1 and r2 (0.69-0.76 s per iteration
per case) until the session deadline stopped it; the deadline was set by the row's budget, not by a fault.

Each GPU held 80,373 MiB of 81,559 MiB at 3 cases, so 3 per GPU fills it. GPU utilisation averaged 78 % and busy board
power 493 W of the 700 W limit. The same 3-case batch on a one-GPU H100 box with the same driver and brae build
(`../h100-1gpu/`, 2x EPYC 9354 host) ran 558-579 s of solver loop against 550-578 s here, so the 96-vCPU host does not
bound this server. Both are slower than the 424 s of the earlier one-GPU run of record (`../h100-brae/`, brae ef66d0f,
driver 615.71.09); see `../h100-1gpu/README.md`. One-GPU time to solution, measured on that box: 400.0 s (n=3, PASS).

`graded.json` is `bench/gpu/grade_session.py` on the session.

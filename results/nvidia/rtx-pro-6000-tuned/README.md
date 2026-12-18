# One RTX PRO 6000 Blackwell Server Edition, brae tuned vs shipped fvSolution (RT-35)

Whether `bench/nvidia/fvSolution.spuma.mbs` speeds up stock `brae` (`cef8739`) on an RTX PRO 6000 Server Edition the way
it sped up an H100 SXM (`1.253x` in `../h100-ab-brae/`). Answer: not when packed. Under `k=3` MPS, the tuned and shipped
dictionaries take the same solver-loop time (`835 s` vs `835 s`) and nearly the same wall time (`915.22 s` vs `919.34 s`,
`1.0045x`), while tuned draws `31 W` more board power (`367 W` vs `336 W` busy). Scaling to an 8x RTX PRO 6000 Server
(`$163,909.60` UpStation) gives `$0.0750/case` (1-GPU scaled x8) or `$0.0782/case` (8x server scaled by the same-box
ratio), neither of which beats the H100 per-dollar bar (`$0.0691/case`). Unpacked (`k=1`), tuned cuts 1-GPU TTS from
`436.8 s` (`334 s` loop on the 8x server at `2422 MHz`) to `364.52 s` (`287 s` loop, `1.165x` faster loop).

Box: vast.ai instance `66526748` on machine `47131`, 2026-12-18, one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB
GDDR7, 600 W limit, driver `615.71.09`), AMD Ryzen Threadripper PRO 9955WX (16 cores / 32 threads), 503 GB RAM (241 GB
container cap). Case `mbs_np1_bin` (`potentialFoam` start, 800 iterations, `writeInterval 800`, cold), stock `brae`
`cef8739` (`8661fb463bee`). `dicts.md5` in every case directory matches `bench/gpu/dicts.ref.md5` (`29d9b1cc` for
`fvSolution.spuma.mbs`, `b689846f` for shipped `fvSolution`, `0c51c542` for `fvSchemes`). SM clock is the median of 1 Hz
samples taken during each cell (`gpu_*.csv`).

| cell | fvSolution | k (mode) | wall s | solver loop s | s/case (1 GPU) | cases/h (1 GPU) | busy power | umem | SM clock | Cd / Cl vs OpenFOAM v2412 fp64 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| T_brae_tuned_mps_k3_cold_r1 | spuma.mbs | 3 (MPS) | 915.22 | 835 / 835 / 835 | 305.07 | 11.80 | 367.1 W | 72.4% | 2422 MHz | -14.6 / -13.4 counts, PASS |
| TTS_brae_tuned_1gpu_cold_r1 | spuma.mbs | 1 (off) | 364.52 | 287 | 364.52 | 9.88 | 343.6 W | 57.5% | 2422 MHz | -14.6 / -13.4 counts, PASS |
| T_brae_shipped_mps_k3_cold_r1 | shipped | 3 (MPS) | 919.34 | 835 / 834 / 835 | 306.45 | 11.75 | 335.6 W | 59.1% | 2422 MHz | +9.2 / +4.6 counts, PASS |

Band: 17.8 counts for Cd (`bench/cdgrade.py`, window 201-800). All 4 tuned cases wrote `e58845f7` (`coefficient.dat`), and
all 3 shipped cases wrote `46e32bdc`, byte-identical to all 75 shipped cases on the 8x RTX PRO 6000 server
(`../rtx-pro-6000-server/coefficient.md5`). Busy power above is the `util > 0%` mean used by `bench/per_dollar.py`
(`p_gpu_busy` in `cells.tsv` uses `util >= 30%`: `369.1 W`, `349.0 W`, `337.1 W`).

Why `fvSolution.spuma.mbs` helps H100 by `1.25x` under `k=3` MPS but ties shipped on RTX PRO 6000:
- With shipped `fvSolution`, `brae` solves U, k, and omega with `DILUPBiCGStab` (2 iterations per U component, 1 per
  turbulence field), which walks a 474-level triangular schedule and leaves memory bandwidth underused (`umem 59.1%`).
- With `fvSolution.spuma.mbs`, `brae` maps `smoothSolver` to `Jacobi-BiCGStab` on U (10-11.5 iterations per component)
  and `Neumann6-BiCGStab` on k and omega (2 iterations each). That removes the 474-level sync wall but streams roughly
  5x more SpMV bytes (`umem 72.4%`, `+31 W` board power).
- On H100 SXM (`3.35 TB/s` HBM3), the extra SpMV traffic is cheap so the loop drops `1.35x` (`570 -> 423 s`). On RTX PRO
  6000 Blackwell (`1.8 TB/s` GDDR7), one case (`k=1`, `umem 57.5%`) still gains `1.165x` in the loop (`334 -> 287 s`),
  but three packed cases saturate GDDR7 bandwidth so tuned (`835 s`) and shipped (`835 s`) finish in a tie.

Per-dollar TCO on an 8x RTX PRO 6000 Server (`$163,909.60`, UpStation, `bench/per_dollar.py` formula):
- Measured 8x server, shipped dict (`958.96 s` / 24 cases = `39.96 s/case`, `90.10 cases/h`, `344.4 W`): `$0.0782/case`.
- 8x server scaled by the same-box tuned/shipped ratio (`954.66 s` = `39.78 s/case`, `90.50 cases/h`, `367.1 W`): `$0.0782/case` (`$0.0784/case` adding the `+31.4 W` delta to the server's `344.4 W`).
- 1-GPU tuned scaled x8 (`915.22 s` / 24 cases = `38.13 s/case`, `94.40 cases/h`, `367.1 W`, same method as `../h100-brae/`): `$0.0750/case` (vs `$0.0748/case` for the same-box shipped control scaled x8).

`graded.json` is `bench/gpu/grade_session.py` on the full session (including inner residual milestones at iterations 100,
200, 400, and 800 from `log.simpleFoam`).

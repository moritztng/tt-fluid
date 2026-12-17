# PETSc4FOAM + AmgX screen, 1x RTX PRO 6000 (2026-12-17)

NVIDIA AmgX v2.5.0 (sm_120), PETSc 9437404 with CUDA 13.1 and AmgX, and petsc4Foam all built and installed on one
RTX PRO 6000 Workstation card (vast session `dev_pro6000m`, `bench/gpu/build_amgx_petsc.sh`). simpleFoam on
`mbs_np1_bin` with p solved by PETSc CG preconditioned by AmgX stopped after its first iteration, both at 16 MPI ranks
(10.66 s) and on one rank (28.97 s) (`petsc_screen.txt`). The solver log that would name the cause was not pulled back
before the box was destroyed, so the cause is not known. With no completed iteration there is no time to compare, and the
row's budget did not cover another session. The GPU baselines therefore use brae and SPUMA, the two stock GPU solvers that
ran the case to 800 iterations.

Build logs are kept in full except `amgx_build` and `petsc_build`, kept as their last 200 lines.

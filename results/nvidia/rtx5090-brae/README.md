# RTX 5090, brae ef66d0f, one case (screen, not a timed G1 cell)

`B_off_k1_bin_c0` ran HPC_motorbike Small with a GAMG + twoStageGaussSeidel `fvSolution` for `p`, not the
shipped PCG/DIC file the timed G1 brae cells use (see `B_off_k1_bin_c0/system/fvSolution`). Treat it as a screen.
It reached 800 iterations at 342.2 s wall. `bench/cdgrade.py` on iterations 201-800 against OpenFOAM v2412 fp64:
Cd -0.1 counts against a band of 17.8, Cl -0.1 counts against 16.2 (PASS).

The GeForce driver license excludes datacenter deployment, so this card is reported for reference only.

What brae runs for `p` regardless of the file: its log says "case asks 'DIC', brae preconditions with GAMG"
(see `../rtx-pro-6000-dev/brae_solvers_excerpt.txt`).

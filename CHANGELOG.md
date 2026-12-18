# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- Faster cold lowering: `--l1 auto` sizing probes skip deadpass, kfold, arena and blob packing until the
  chosen slot count (`Encoded(..., probe=True)`), sorted gather-table sections are memoised across probes,
  `amg.Level` vectorises edge-to-pair mapping and layer grouping (2.7x faster AMG build), and `deadpass` caps
  its fork pool at 8 workers. Lowered images of naca_1Mb are byte-identical and written fields of naca_1Mb and
  db1m are md5-identical to before.
- Faster first (cold) `ttfluid run`: the trace builds each row block's per-slot mesh vectors once instead of once
  per field and term, and `--l1 auto` takes the most vector slots that can fit as soon as they fit (one full
  encode fewer, `ttfluid/lower/l1_slots.py`). Lowered images of naca_1Mb are byte-identical and written fields
  of naca_1Mb and db1m are md5-identical to before.
- On-disk lowering cache for `ttfluid run --no-check` (`ttfluid/lower/run_cache.py`): lowered per-chip images are
  keyed on the case tree, lowering flags, tt-fluid source and environment, so a repeat run skips the one-time lowering.
  The 1.0 M SA-DDES case drops from 128 s to 67 s process wall with byte-identical written fields. Program-cache guard
  (`program_cache_for` in `ttfluid/device/fast_ttnn.py`) syncs and clears the ttnn program cache when a program site
  changes shape signature in one process (tt-metal #45821). Faster `--l1 auto` slot search and a default of
  `--workers` from the host core count.
- Memory-bounded parallel lowering (`--workers N` in `ttfluid/device/run_mesh.py`, plus hashed constant keys,
  vectorized AMG targets and dropping raw polyMesh arrays after trace) and full-Galaxy 32-chip execution of
  `occDrivAer 65.33 M` (65,334,765 cells, OHC-1 / HPC TC B10, unmodified `simpleFoam` + `kOmegaSST`). `--workers 8`
  cuts `HPC_motorbike Small` k2 lowering from 42.5 min to 12.2 min (3.49x) with bit-identical per-chip images
  (`tests/test_parallel_lower.py`, including a `--workers-break` failing arm that drops cross-chip halos) and lowers
  `occDrivAer 65.33 M` for all 32 chips (3,520 cores) in 51.4 GiB peak host RAM (down from 465 GiB). On one whole
  Blackhole Galaxy (`4x8 --block2d --blocks --amg-global --red2-joint 1 --l1 1 --lsplit 1 --page 16 --gcache -1`,
  AICLK 1337 to 1350 MHz, 2 repeats, 0 aborted cores), 1,000 SIMPLE iterations run in 227.30 s device wall
  (227.297 / 227.305 s, 285.1 s process wall, 24.4 GiB host RSS, 79.6 % weak-scaling efficiency against Small k2,
  $0.508 device / $0.637 process at $8.0383/h) with byte-identical 7.48 GB end states (`2f865e1737df`) and histories
  (`d19cdf95901e`). Against 16-rank OpenFOAM v2412 fp64 on the same mesh (`bench/cdgrade.py --means --from 201 --to 999
  --band 12.5`), mean `Cd` is +2.9 +- 17.7 counts PASS (band 35.4 counts; TT 0.27144 +- 11.4 vs OpenFOAM 0.27115 +-
  13.6; `Cl` -28.8 +- 61.0 counts; a +40-count shifted arm fails at +42.9 +- 17.7 counts, rc 1; `docs/accuracy.md`
  section 4).
- `brae` k=3 H100 SXM baseline (`results/nvidia/h100-brae/`, `bench/per_dollar.py`): three `HPC_motorbike Small` cases
  per H100 under MPS in 559.7 s at 1980 MHz ($0.0695/case -> 1.49x mixed / 1.59x at 10 kW vs H100 rated / 1.52x both
  rated on a Blackhole Galaxy), alongside the SPUMA k=8 Richardson baseline ($0.0930/case -> 1.99x).
- Chip-level matched-AMG coarsening (`part=chip` and `mc` in `--amg-shape`, `ttfluid/resident/program.py`) and
  source-grouped cross-core Galerkin halo reuse (`ttfluid/resident/amg.py`) for anisotropic 3D meshes. Allowing AMG
  aggregation across cores inside a chip lets boundary-layer wall-normal edges semi-coarsen instead of splitting at
  core boundaries, while keeping `part=core` default and bit-identical on steady RANS. On HPC
  `pimpleFoam/LES/conicalDiffuser/3M` (2,928,128 cells, 100 steps from t = 0.001 s), the case now runs on one
  Blackhole chip in 280.6 s wall / 280.0 s device time (AICLK 1350 MHz, 5 bit-identical runs across 2 chips, digest
  `2f38736fc700`, dp 0.71 %, U L2 0.31 %, p L2 0.98 %, nut L2 0.51 %, upwind control fails at U L2 1.35 % and nut L2
  40.82 %; `docs/accuracy.md` section 5), a 4.69x per-dollar speedup over the 4-chip baseline.
- 3D LES support for HPC `pimpleFoam/LES/conicalDiffuser/3M`: added `filteredLinear3` / `filteredLinear3V` convection
  (`supported.py`, `simple.py`, `ops.py`, `fvm.py`), wall-function initialization and updates in `LESEddyViscosity`
  (`nutUSpaldingWallFunction`), and optional true-residual restart (`rst`, `rst_every` in `--amg-shape`) in traced
  `amg_pcg` (`ttfluid/resident/krylov.py`). Host fp64 5-step check on a 2,160-cell 3D conicalDiffuser matches OpenFOAM
  v2412 to 1.1e-12 across `U`, `p` and `nut` (`tests/test_les3d.py`; laminar, linear, upwind, `filteredLinear3V 1.0`
  and frozen wall function all fail). On four Blackhole chips (`1x4`, `--amg-global`, `rst=8`, AICLK 1343 to 1350 MHz,
  3 repeats, 328.8 s per 100 steps = 3.29 s per time step, digest `06528f99f91a`), 100 steps from the developed state
  t = 0.001 s match OpenFOAM v2412 fp64 (`dp` 0.49 %, `U` L2 0.0008 %, `p` L2 0.57 %, `nut` L2 0.047 %; upwind control
  fails at `U` L2 1.30 % and `nut` L2 40.86 %; `docs/accuracy.md` section 5).
- Traced `adjustTimeStep yes` (including `maxCo`, `maxAlphaCo` and `writeControl adjustable`) unified in `PimpleFoam`
  and enabled on the device for `interFoam` and `rhoPimpleFoam` (`compressibleCourantNo.H`). Unmodified
  `interFoam/laminar/damBreak` and `interFoam/RAS/damBreak` run on one Blackhole chip to t = 0.25 s (99 and 88 steps,
  wave front within 0.014 % and 0.0070 % of tank length against OpenFOAM v2412, volume within 0.0002 %, n=3
  bit-identical); `rhoPimpleFoam/RAS/cavity` with `adjustTimeStep yes; maxCo 0.5` runs 10 and 50 steps on one chip
  with `deltaT` within 2.0e-7 and fields within 1.9e-5 of OpenFOAM v2412 (fixed-step arms fail on both solvers).
- Hybrid RANS-LES (DDES) turbulence models `SpalartAllmarasDDES` and `kOmegaSSTDDES`, with `cubeRootVol`,
  `maxDeltaxyz` and `maxDeltaxyzCubeRoot` deltas, in the host solver, on the emulator and on Tenstorrent devices
  (`tests/test_ddes.py`, `docs/accuracy.md` section 12). In float64, two tight `pimpleFoam` steps from OpenFOAM
  v2412's developed state agree with OpenFOAM to 8.4e-12 across both backends (bar 1e-9; forcing `fd = 0` fails at
  2.5e-2). On one Blackhole chip (AICLK 1350 MHz, 100 steps), pitzDaily (`SpalartAllmarasDDES` and `kOmegaSSTDDES`)
  and 3D extruded pitzDaily (48,900 cells, `maxDeltaxyz`) agree with OpenFOAM v2412 fp64 to 1.2e-4 or better on every
  field (bar 5e-4; `--broken-arm no-ddes` fails at 1.2 to 2.3).
- interFoam DTCHull (845,539 cells, k-omega SST on the mixture, rough-wall functions, `localEuler`, `cache { grad(U); }`)
  on the device. The device program now holds `grad(U)` when `fvSolution` caches it. On one Blackhole chip with
  `--tsolve jacobi`, the full 4,000-step run completes in 745.70 s (0.1864 s/step) with `alpha.water` in
  `[-1.7e-6, 1 + 7.5e-6]`. Hull resistance over 3001..4000 (main 44dae89) is -15.425 N vs OpenFOAM v2412 fp64
  -15.317 +- 0.141 N with its alpha predictor converged (+0.71 %, bar 2.0 %; both broken arms diverge). Filled Blackhole
  Galaxy (32 one-chip cases at once, 3 batches x 200 steps, 96 runs, bit-identical across all 32 chips): 0.2097 s/step
  slowest, $0.0585 per 4,000-step run at the 200-step rate ($0.0520 at the 4,000-step mean rate).
- buoyantPimpleFoam, the transient buoyant solver, in the float64 host solver and on one chip: rhoPimpleFoam's
  time step with buoyantSimpleFoam's p_rgh corrector, `momentumPredictor` yes or no, and the wall condition
  lumpedMassWallTemperature. Two time steps of the tutorial hotRoom from OpenFOAM v2412's own state at 200 s read
  OpenFOAM to 2.8e-7 in U and 4.2e-9 in h, where OpenFOAM with another pressure preconditioner differs from itself by
  2.9e-7 and 3.5e-9. Run to 2000 s with every solve at 1e-10 it gives OpenFOAM's heat through floor and ceiling
  (26.420 W, -26.363 W) to 1e-5 %. Without dpdt in the energy equation the floor reads 9.7 % high.
  One Blackhole chip, single precision, reads them to -0.17 % and -0.23 % (three runs, one state). The device
  program carries p_rgh's wall gradient and the ceiling's temperature rise from step to step.
- rhoPimpleFoam takes the tutorial RAS/angledDuct in the host solver: `SIMPLErho yes`, `turbOnFinalIterOnly no`,
  field relaxation of p and pFinal (also as a table of the time), a DarcyForchheimer zone under a compressible
  solver, and PIMPLE's residualControl of the outer correctors. Against OpenFOAM v2412 at 1e-14 linear tolerances:
  1.8e-10 or better after two steps of the tutorial's 50 correctors, and the same corrector counts where the
  criteria are met (12 + 2 by tolerance, 7 + 12 by relTol). The device program refuses these five.
- rhoPimpleFoam with PIMPLE `consistent yes` (2.5e-11 against OpenFOAM v2412 over three steps of LES/pitzDaily's
  state; the corrector without it is 1.2e-5 off), host solver and device program.
- rhoPimpleFoam with `ddtSchemes backward`, thermo `eConst` and `Gauss LUST` on the energy (host solver): the
  tutorial LES/pitzDaily runs with its own dictionaries and reads 2.6e-11 against OpenFOAM v2412 over three steps
  (bar 1e-10). Its device program holds the levels before the old ones and follows the host on the emulator
  (fields to 4.2e-5 of their range over three steps).
- rhoPimpleFoam continues a backward run from a state with old-time files (`U_0`, `rho_0`, `p_0`, `k_0`, `phi_0`
  and `uniform/time`) as OpenFOAM does, backward from the first step: LES/pitzDaily restarted at 0.002 s reads
  1.5e-11 over two steps. Host solver; the device program refuses such a start.
- The LES model kEqn under the compressible solvers (density in every term), graded with rhoPimpleFoam on
  LES/pitzDaily's mesh over two steps of three outer correctors (2e-12 against OpenFOAM v2412, bar 1e-10).
  A zeroGradient patch of alphat is read as one (it was taken for a wall function).
- waveTransmissive on the pressure of rhoPimpleFoam (host solver), and the tutorial RAS/aerofoilNACA0012 of
  rhoPimpleFoam as a graded case: two time steps read OpenFOAM v2412 to 6e-12, bar 1e-10.
- rhoPimpleFoam, the transient compressible solver, in the host solver, on the emulator and on one chip (RAS/cavity 100 steps, RAS/aerofoilNACA0012 500
  steps, within 4.5e-4 rms of the fp64 host solver): Euler in time,
  energy in h (with dpdt) or in e (with the pressure work `div(phiv,p)`) and the time derivative of the kinetic
  energy, hePsiThermo, PISO correctors with psi ddt(p) in the pressure equation. Two time steps of the tutorial RAS/cavity from OpenFOAM v2412's own state
  read OpenFOAM to 1.4e-9 in U and 1.1e-9 in k, where OpenFOAM with another pressure preconditioner differs from
  itself by 9.4e-10 and 2.0e-9. An enthalpy equation without dpdt, a pressure equation without psi ddt(p) and a
  wrong old kinetic energy each fail the bar.
- interFoam with k-omega SST on the mixture and with local time stepping (`localEuler`: `maxCo`, `maxAlphaCo`,
  `rDeltaTSmoothingCoeff`, `rDeltaTDampingCoeff`), `alphaApplyPrevCorr`, `hRef`, the flux correction before the first
  step, and the boundary conditions of a hull in a stream (`outletPhaseMeanVelocity`, `variableHeightFlowRate`,
  `totalPressure` with the mixture's density, rough-wall functions). The `forces` function object reads the two-phase
  pressure and stress. OpenFOAM's DTCHull tutorial opens as shipped (845,539 cells); its first time step reads
  OpenFOAM v2412 to 1e-12 in every field in fp64 (docs/accuracy.md section 6). Still refused with interFoam: other
  turbulence models, `nAlphaSpreadIter` and `nAlphaSweepIter` above 0, moving meshes.
- HPC_motorbike Small measured on a QuietBox 2 with the current program: one case on one board in 334.9 s (mean of
  two runs, AICLK 1343 MHz or more), $0.0590 per case with the whole box charged, 1.58x cheaper than the packed
  H100 server. Both drag histories are byte-equal to the Galaxy's from the same starts. The second board was idle
  (one chip held at 800 MHz), so both boards at once are not measured. Raw files `qb2a_*` in
  `results/tenstorrent/quietbox2-p300x4/`; `bench/per_dollar.py` prices the row.
- buoyantSimpleFoam runs on the device. The tutorial buoyantCavity (78,750 cells) run to 10000 iterations on one
  Blackhole chip gives the heat through the hot and cold wall within 0.07 % and 0.05 % of OpenFOAM v2412's, where
  OpenFOAM itself moves 0.14 % and 0.37 % over its last 1000 iterations. A device program without the buoyancy
  flux reads 15.2 W where OpenFOAM has 36.0 W. In fp32 the pressure rise of a closed volume is kept in p, so p_rgh
  keeps its digits for the 1 Pa that drives the flow.
- rhoSimpleFoam in fp32 holds the pressure less the case's level by default. The tutorial aerofoilNACA0012 then
  meets its own residualControl on the device (iteration 2796) with Cd 4e-9 from OpenFOAM's at that iteration.
- rhoSimpleFoam runs the tutorial squareBend in the host solver: the transonic pressure equation (`transonic yes`
  with `div(phid,p) Gauss upwind`), SIMPLEC (`consistent yes`), `flowRateInletVelocity` with a `massFlowRate`,
  k-epsilon with a variable density, `turbulentMixingLengthDissipationRateInlet`, heRhoThermo and Sutherland
  transport. One iteration from OpenFOAM v2412's own state reads OpenFOAM to 3e-13 in fp64 (bar 1e-9), and SIMPLE
  for SIMPLEC, a pressure equation without the convection of p, a per-face inlet velocity or a wrong Sutherland
  temperature each fail it (`tests/test_square_bend.py`). On the tutorial's 112,000-cell mesh the first 12 iterations
  agree to 1.6e-9. As shipped (`relTol 0.1`) the host run diverges; it needs `relTol 1e-6` (docs/accuracy.md
  section 7). On one chip the 112,000 cells run the tutorial's 156 iterations in fp32, 0.009 % to 0.04 % rms
  from OpenFOAM's fields with that edit (14.2 s) and 0.04 % to 0.22 % with the case untouched and `--tsolve jacobi`
  (7.6 s).

### Changed
- README per-$ rows for `damBreak` 1M (`interFoam`) and `aerofoilNACA0012` 1M (`rhoSimpleFoam`) now quote one chip per
  case on the `ttfluid run` user path (AICLK 1343 to 1350 MHz, n=3): `damBreak` 3.88x warm / 1.87x cold per $ vs H100
  `brae` k=12 (15.20 s process wall for 600 steps), NACA 1.59x warm / 0.57x cold process, 3.45x device (12.18 s for
  100 iterations). The earlier 1.53x and 0.96x were 32-chip Galaxy packs.
- HPC `pimpleFoam/LES/conicalDiffuser/3M` on one Blackhole chip now runs through the default `ttfluid run` profile:
  `--usolve auto` picks BiCGStab for the momentum solve on wall-resolved 3D PISO/PIMPLE meshes (Jacobi everywhere
  else, so other cases keep their programs), and `part=chip` AMG gets the chip-wide cycle with `--hoist` and
  `--tabdense` off. 100 steps take 3.064 s/step at AICLK 1343 to 1350 MHz, 11.4 % faster than the commit behind the
  earlier one-chip number on the same card (interleaved A/B), with dp 0.98 %, U L2 0.021 %, p L2 1.07 % against
  OpenFOAM v2412 fp64 (pass). Restated per dollar against H100 SXM SPUMA v2512 DP: 2.54x mixed, 2.65x both rated
  (was 2.25x / 2.35x).
- icoFoam, pisoFoam and pimpleFoam keep the 1M pressure cycle above 2M cells. HPC cavity3D 8M on one Blackhole
  chip needs 10 PCG iterations a solve instead of 34 and 24.7 % less device time (7.79 s to 5.87 s for 15 steps),
  inside the OpenFOAM fp64 bar. The cavity3D per-dollar ratios against H100 SPUMA are restated from one chip.
- A linear solve asked for more than single precision holds ends at the rounding floor of its system instead of
  going NaN: `tolerance 1e-8; relTol 0` on PBiCGStab (as the bump2D tutorial ships it) and fixed iteration counts with
  `tolerance 0` run unedited in fp32. The exit and what it was measured against are in
  [docs/accuracy.md](docs/accuracy.md#9-solver-tolerances-below-single-precision). `--floor 0` turns it off; images
  lowered before this change need that flag.
- `inletOutlet` and `pressureInletOutletVelocity` patches now count as fixing their value in the flux correction of
  the time derivative (ddtCorr), as OpenFOAM's mixed patches do. It changes transient runs wherever U has such a
  patch (8e-5 in U on damBreak's open top after one step).
- A case is refused when `fvSchemes`, `fvSolution`, `fvOptions` or `transportProperties` asks for something the solver
  does not implement, with one error naming every such entry by file, key and value. Before, a gradient scheme given
  as `default`, the laplacian, snGrad and interpolation schemes, `ddtSchemes`, `nNonOrthogonalCorrectors`,
  `momentumPredictor no`, a non-Newtonian `transportModel` and every fvOption other than `velocityDampingConstraint`
  were read past and the case ran as something else. A field relaxation factor (`relaxationFactors.fields`, or a
  factor written flat) is refused too: only `equations` is applied, so such a case ran with its pressure unrelaxed. An fvOption with `active no` is now skipped, and a convection
  scheme is found through `divSchemes default` as in OpenFOAM.
- A GAMG pressure solve with a fixed iteration count (`minIter` equal to `maxIter`) is refused by name. The count is in
  OpenFOAM's multigrid cycles and does not carry over to another preconditioner: the HPC conicalDiffuser case, which
  sets 2, diverged at iteration 11 on the chips and at 13 on the CPU reference solver. With `relTol 0.1` on `p` it runs.
- `controlDict` function objects: the ones that only write output are skipped and named in one line, also when
  their own includes or variables do not resolve without an OpenFOAM installation (windAroundBuildings stopped
  there). The ones that change the solution or end the run are refused by name. Before, all were read past.

### Fixed
- `ttfluid run` on the device now finishes its report: a successful run used to end the process before the
  summary, the run receipt, the ParaView `.foam` handoff and the `--json` envelope were written.
- `ttfluid run --chips 1` on `HPC_motorbike Small` (77 tiles per core) no longer hangs on the device. `--l1 auto` used
  to take an L1 vector slot on wide cases, which left too little L1 for the gather cache ring; it now budgets the full
  gather cache on every width. The one-chip run finishes 100 iterations in 81.0 s of device time at 1350 MHz.
- `ttfluid run --write` on steady incompressible cases reads only the fields it writes instead of building the full
  host solver (wall distance, initial turbulence viscosity) next to the device run. On `HPC_motorbike Small` with a
  warm lowering cache the whole process drops from 370 s to 141 s for 100 iterations, with byte-identical fields.
- A cached lowering now runs any iteration count on Blackhole. With scalar blocks on BRISC (the Blackhole default)
  the iteration cap lives in BRISC's stream, so `ttfluid run -n 800` from images cached at `-n 100` was refused.
  `HPC_motorbike Small` at 800 iterations from the cache gives the same state file, byte for byte, as a fresh lowering.
- Steady SA, k-epsilon and k-omega SST cases now stop by residualControl on the device the way OpenFOAM does. A
  `smoothSolver` entry in a steady case on one chip runs as the damped Jacobi smoother (`--usolve jacobi3`, `--tsolve
  jacobi`, weight 0.9) instead of BiCGStab, which plateaued above OpenFOAM's residuals: SA pitzDaily used to run to its
  2000-iteration limit and now stops at 575 (OpenFOAM 522), and SST/k-epsilon pitzDaily no longer stop earlier than
  OpenFOAM (394 and 291 against 381 and 281). Large DRAM cases and transient solvers keep their solvers
  (`docs/accuracy.md` sections 2a and 2b).
- `ttfluid run` on large 2D cases (the 1.024 M `naca_1Mb` rhoSimpleFoam case on one p300 chip) no longer goes NaN in
  k and omega at the first iteration. The `dram-amg` profile now lets the lowering pick the pressure multigrid cycle
  for the mesh instead of always using the one tuned for the 3D motorbike, and no longer builds in the `--phase`
  timers. On the OpenFOAM tight-solve check (5 iterations, `docs/accuracy.md`) the chip run is within 0.31 % of
  OpenFOAM v2412 fp64 on every field (bar 1 %, AICLK 1350 MHz).
- `vm_ncrisc.cpp` skipped waiting on active halo slots when a core had `nh == 0` for a gather or stream map. When
  multi-plan halo slots alias the same `cb_halo` offset (`Machine.hoff`), an unawaited `B_HALO` could overwrite a
  subsequent slot sharing that offset, causing non-determinism on cross-core AMG levels (`part=chip`). All four
  halo-wait sites now wait whenever `s < NH && nsend[s]` (excluding `gsplit`), and `CFD_DEFER` `unhold()` uses
  `hbuf()`. Five 100-step runs of conicalDiffuser 3M across two Blackhole chips now produce one bit-identical state
  (`2f38736fc700`).
- k-epsilon and realizable k-epsilon in single precision floored k and epsilon at 1e-6. The epsilon of a slow
  buoyant flow lies below that (hotRoom: 5e-9), so its turbulence died: at 2000 s the heat through hotRoom's ceiling
  read 65 % under OpenFOAM's. Both floors are now 1e-15 in either precision, as in OpenFOAM's double-precision build,
  and the same run reads the ceiling to -0.23 % and the floor to -0.17 %. `kMin` and `epsilonMin` in the RAS
  dictionary still override them. pitzDaily with k-epsilon and squareBend give the same bytes as before.
- turbulentIntensityKineticEnergyInlet and turbulentMixingLengthDissipationRateInlet beside a mass flow rate
  inlet moved their stored patch value when the matrix was built; OpenFOAM moves it at the evaluation after the
  solve, and the laplacian's non-orthogonal correction reads the stored one. On angledDuct's sheared inlet cells k
  was 7.1e-5 off after one corrector (now 4.3e-10).
- rhoPimpleFoam drew turbulentInlet's noise once before the first step, as pimpleFoam does; OpenFOAM's
  rhoPimpleFoam draws first in the first step (inlet values 0.16 m/s off on LES/pitzDaily).
- HPC_motorbike Small on one chip pair with the default stack (`--pseg 4 --l1 3 --lsplit 1 --span-homes 1
  --tabdense 530`) refused to lower, about 1.8 kB a core over its L1 budget, since inletOutlet stores its inflow
  fraction between iterations. A step's outputs (a solve's iteration count and residual) are now written where their
  values are final instead of at the end of the step, so the three U solves' counts no longer hold one-tile registers
  through the pressure solve's multigrid setup. The stack lowers again with its flags unchanged (250 tiles, 133 of
  them one-tile, from 253 and 136); `tests/test_stack_census.py` fails when that count grows.
- `run_mesh --state-in` crashed with `KeyError: 'k.outlet.w'` on a state saved before inletOutlet stored its inflow
  fraction. A fraction the file lacks now starts at zero, as OpenFOAM's inletOutlet starts it on a restart.
- `ttfluid.tools.tutorial_census` counted a tutorial with a `setups.orig` directory (bump2D, turbulentFlatPlate) as
  one case read from `common` alone, which has no turbulence model. It now counts one case per setup, each read as
  the tutorial's Allrun assembles it.
- k-omega SST beside a `slip`, `symmetry` or `zeroGradient` patch of `nut`: the patch value of nut is the cell's
  value, as OpenFOAM's `correctBoundaryConditions` leaves it. tt-fluid computed it from the SST formula with the
  patch's own strain rate, as on a calculated patch. On pitzDaily with its upper wall turned into a slip patch the
  third iteration was off by 6e-2 in velocity and now agrees with OpenFOAM v2412 to 4e-11. HPC_motorbike is not affected: its
  velocity slips on the sides and the roof, but its `nut` there is `calculated`, and the lowered Small image is
  byte-identical with and without the change.
- A `symmetry` patch gave a velocity gradient that differed from OpenFOAM's: on a symmetry patch OpenFOAM's `grad(U)`
  carries a symmetry patch field, the tensor (T + R T R)/2 with R = I - 2nn, and tt-fluid used the cell's tensor as on
  a plain patch. Velocity was off by 2.4e-3 from the second iteration on a 500-cell sheared channel; it now agrees to
  4e-13. Cases without a symmetry patch are unchanged. `symmetryPlane`, listed as supported, was not readable as a
  boundary condition and now is, with the one normal of the plane. The bump2D tutorial (k-omega SST, two
  symmetryPlane patches) agrees with OpenFOAM v2412 to 1e-9 over three iterations.

### Added
- `--cores N --pack J` (after `--` in `ttfluid run`): J copies of a small case at once on one chip, each on its own
  block of N cores with its own state, result row and written case. Twenty copies of k-epsilon pitzDaily on 6 cores
  each run on one Galaxy Blackhole chip in the 7.2 s one copy takes alone and end in the same state. See the tutorial.
- Cost of a small case: `bench/per_dollar.py` prints a second table, the k-epsilon pitzDaily tutorial on a filled
  Galaxy (640 cases at once, three batches) against a 32-core EPYC server running OpenFOAM v2412. The CPU server is
  three times cheaper per case (Galaxy 0.32x per dollar); `docs/performance.md` says where the time goes. Raw data in
  `results/tenstorrent/galaxy-pitzdaily/` and `results/openfoam/pitzdaily-cpu/`.
- The device program counts the time steps done as part of its state (`steps`), so a run started from a saved
  state goes on with its running means and with second-order `backward` in place of starting both again.
  `program.build(..., start=state)` starts the traced program from such a state.
- LES model dynamicKEqn (filter `simple`), the model of OpenFOAM's pisoFoam/LES/pitzDaily tutorial, in the host
  reference solver and the traced device program. Its coefficients are differences of filtered products that cancel
  where the flow is smooth, so they are computed as moments about the cell value: two steps read OpenFOAM v2412 to
  U and p 1e-9 and nut 3.4e-6 in fp64, and the traced program run in fp64 reads the host solver to 3.4e-6 (kEqn in
  its place fails both). In fp32 the coefficients are ill-conditioned right after an impulsive start, so the model
  is graded on time-averaged profiles, not per cell (`bench/profilegrade.py`): the tutorial as shipped, 50,000 time
  steps on one chip, has its mean velocity and Reynolds-stress profiles within 1.78 batch errors of OpenFOAM v2412
  at the 95th percentile (bar 3; two OpenFOAM runs that differ by 1e-6 in the start field read 2.12, OpenFOAM with
  k-omega SST 17.8). The same tutorial with Smagorinsky and with WALE reads 1.40 and 1.73 against OpenFOAM's runs
  of those models (k-omega SST as control: 35.3 and 14.4).
- Boundary condition turbulentInlet for U with an LES model. In double precision the
  random numbers are OpenFOAM's own, so the tutorial as shipped (turbulentInlet, inletOutlet, dynamicKEqn, k from
  zero) reads OpenFOAM v2412 after two steps to U 2.0e-13, p 9.9e-13, k 2.8e-11 and nut 1.7e-10, with the inlet
  values equal to 3e-17. Another seed, fluctuationScale or alpha fails (U 1.5e-3 or more). kEqn and dynamicKEqn
  now bound k when the model is set up, as OpenFOAM's constructor does: a k field that starts at zero takes the
  face average of its patch values. In single precision and in the device program the inlet draws from a
  Wichmann-Hill generator built from add, multiply and where on integers below 2^24, which single precision holds
  exactly: after two steps of the tutorial the emulator's generator state equals the fp32 CPU solver's bit for bit
  and the inlet values agree to 1.6e-6 m/s (U 4.8e-4; another seed fails), and the inlet's rms is
  fluctuationScale |ref| with either generator (0.2, 0.1, 0.1 m/s to 0.5 %). Not run on a chip yet.
- buoyantSimpleFoam in the float64 host solver: p_rgh with the
  buoyancy flux, fixedFluxPressure, the closed-volume pressure level from the initial mass, heRhoThermo, the work of
  gravity in the energy equation, nutUWallFunction, limitedLinear on the velocity. One iteration of the tutorial
  buoyantCavity from OpenFOAM v2412's own state reads OpenFOAM to 1.3e-7 (bar 1e-6; two converged OpenFOAM solves
  of that pressure system differ by 1.6e-7), and a missing gravity work or buoyancy flux fails it.
- rhoSimpleFoam, the steady compressible solver, for one perfect gas (hePsiThermo, pureMixture, hConst, constant
  transport; energy in e or h with the kinetic-energy and pressure-work terms; pressure limits; relaxed density;
  fvOption limitTemperature; laminar or k-omega SST with alphat from Prt). One iteration of the tutorial
  aerofoilNACA0012 from OpenFOAM v2412's own state reads OpenFOAM to 1.1e-11 in fp64 (bar 1e-9), a wrong turbulent
  Prandtl number or a missing pressure-work term fails it, and force coefficients of a fixed state match
  forceCoeffs to 1e-9. On one Blackhole chip the case runs 3000 iterations in 25 s and ends with Cd 3.70376e-4
  against OpenFOAM's 3.70349e-4 at the same count; at 1,024,000 cells 100 iterations take 14.1 s. Other thermophysical models and other
  turbulence models with a variable density are refused by name.
- `run_mesh` warns, and writes `aiclk_suspect` to its json, when the cores ticked faster than the clock it sampled:
  the sampler then read another chip's sysfs node and `--sysfs-nodes` is needed.
- A linearUpwind scheme uses the gradient scheme it names, also when that is not the scheme of `grad(field)` (the
  aerofoil case names `limited` for the energy while `grad(e)` is the default).
- `gradSchemes default cellLimited Gauss linear <k>`: every gradient of the case is limited, the pressure gradient
  included. Three laminar iterations on the sheared channel agree with OpenFOAM v2412 to 4e-13, and two k-omega SST
  iterations on pitzDaily with a symmetry patch to 1e-10 (the gradients of p, k and omega limited too); limiting the
  velocity gradient alone fails against both runs. On one Blackhole chip three iterations of that pitzDaily case
  follow the fp32 CPU solver to 1.6 % in the residuals; a converged run on a card has not been compared with OpenFOAM.
- A gradient scheme under a name of its own (`limited cellLimited Gauss linear 1; grad(U) $limited;` with
  `linearUpwind limited`, as windAroundBuildings writes it) is read; before, the name itself was refused. The windAroundBuildings tutorial loads unmodified: two of
  its iterations agree with OpenFOAM v2412 to 2e-10 on the CPU reference solver, and with the limiter read as plain
  `Gauss linear` they fail.
- `fixedMean` under `relaxationFactors { fields { p } }`: the patch value is relaxed with the cells, as OpenFOAM's
  `p.relax()` does. With p relaxed at 0.3 two iterations agree with OpenFOAM v2412 to 2e-10; with the patch left out
  of the relaxation the run is off by 7e-3. A field factor on any name but p is refused by name.
- The limited and uncorrected laplacians, the symmetry patch, `ddtSchemes default Euler`, `kLowReWallFunction` and
  the two turbulence inlets now sit in what the RAS models share, so k-epsilon, realizable k-epsilon and
  Spalart-Allmaras take them as k-omega SST does. k-epsilon beside a symmetry patch with `limited corrected 0.33`
  agrees with OpenFOAM v2412 to 6e-12 over two iterations; solved as plain `corrected` it is off by 7e-3.
  `epsilonWallFunction` with a blending other than `stepwise`, or with `lowReCorrection`, is refused by name.
- The conicalDiffuser dictionaries are read as written: a `$name` merge without a semicolon, stray semicolons, and
  `laplacianSchemes default none` with one entry per field (a field with no entry is refused by name).
- The boundary conditions of the HPC conicalDiffuser case: `fixedMean` for pressure (mean 0),
  `turbulentIntensityKineticEnergyInlet`, `turbulentMixingLengthFrequencyInlet`, `kLowReWallFunction`,
  `nutLowReWallFunction`, and `omegaWallFunction` read with `blending binomial2` or `binomial` with `n 2` (any other
  blending is refused by name; before it was read past). All six together on pitzDaily agree with OpenFOAM v2412 to
  5e-11 over two iterations, and each one replaced by the plain condition fails. CPU reference solver only so far.
- `ddtSchemes default Euler` in a steady case: k and omega carry OpenFOAM's 1 / deltaT term (velocity and pressure
  have no time derivative in simpleFoam). Two steps on pitzDaily with a slip wall agree with OpenFOAM v2412 to 1e-8;
  without the term the same run fails. Not yet run on the device.
- `limitedLinearV` convection of velocity (`div(phi,U) bounded Gauss limitedLinearV <k>`), on the ELL backend. Three
  iterations on the sheared channel agree with OpenFOAM v2412 to 6e-13. Not yet run on the device.
- The coefficient of a limited gradient: `cellLimited Gauss linear <k>` with 0 < k <= 1 on a named field (only 1 was
  taken before). With `grad(U)` limited at 0.5 on the sheared channel, three iterations agree with OpenFOAM v2412 to
  5e-13; solved with coefficient 1 the same run is off by 6e-2.
- Laplacian and snGrad schemes `uncorrected`, `orthogonal`, `limited corrected <psi>` and its old spelling `limited
  <psi>`, per field as `fvSchemes` states them, and `nNonOrthogonalCorrectors` in the pressure step. Against OpenFOAM
  v2412 on a channel sheared by 40 and by 70 degrees, three iterations agree to 2e-12; the same case solved with the
  full correction is off by 6e-2, with no corrector instead of two it fails as well. `limited corrected 0.33` has run
  on a Blackhole chip (pitzDaily with a symmetry patch); the others on the CPU reference solver and, for one
  corrector, the emulator.
- A gzip-compressed mesh (`constant/polyMesh/points.gz` and the rest, as `writeCompression on` writes them and as
  the airFoil2D tutorial ships) is read directly. It had to be unpacked by hand before.
- `Gauss LUST grad(U)` for the convection of U (0.75 linear, 0.25 linearUpwind), the scheme of OpenFOAM's LES
  tutorials: three steps of the pitzDaily LES case read OpenFOAM v2412 to 2.4e-11 in fp64, and the device program
  traces it (emulator, two steps: nut 1.0e-4). linearUpwind against the same reference is 6e-2 off and fails.
- interFoam (two incompressible phases with a free surface, volume of fluid with MULES) in the host solver and as a
  device program: the alpha predictor, vanLeer and interface-compression fluxes under the MULES limiter
  (`MULESCorr yes`, `nAlphaCorr`, `nLimiterIter`, `cAlpha`), mixture density and viscosity, surface tension,
  `p_rgh` with `fixedFluxPressure`, and the adjustable time step (`maxCo`, `maxAlphaCo`) on the host. On the damBreak
  tutorial (`cases/damBreak`) single time steps read OpenFOAM v2412 to 1e-9 in fp64 on both backends, and the
  tutorial's own 494 steps to 1 s follow OpenFOAM step for step with converged solves. The fp32 device program on the
  emulator sits 3.3e-6 from the fp64 solver after two steps; without the compression flux or the limiter it fails.
  On one Blackhole chip two steps from OpenFOAM's t = 0.2 s state are 6.2e-6 (alpha), 3.2e-4 (U) and 1.0e-4 (p_rgh)
  from OpenFOAM and 1.1e-6 from the emulator; the water front over 0.1 to 0.45 s (fixed step) is within 0.001 % of the
  tank length of OpenFOAM's (docs/accuracy.md section 6). damBreak refined to 1,000,188 cells runs at 65.7 ms a time
  step on one chip (15 steps from rest; alpha 5.8e-5, U 8.5e-3 from OpenFOAM), and as 32 one-chip cases at once on a
  Blackhole Galaxy at 64.4 ms a step each. With `momentumPredictor yes` single steps read OpenFOAM to 1e-9 too (fp64,
  both backends), and on a chip two steps are 1.3e-6 in U from the fp64 host solver. The time step is PimpleFoam's, interFoam supplies the alpha transport, the mixture's
  momentum matrix and the p_rgh corrector. The device program takes a fixed time step. Refused: `nAlphaSubCycles`
  above 1, `MULESCorr no`, more than one outer corrector, a turbulence model, `ddtSchemes` other than Euler
  (`localEuler`), a moving mesh (`constant/dynamicMeshDict`). Not implemented: moving meshes,
  interIsoFoam, more than two phases, phase change.
- LES Smagorinsky (delta `cubeRootVol`) in the host reference solver for pisoFoam and pimpleFoam: two steps on
  pitzDaily read OpenFOAM v2412 to 1e-9 in fp64 (five steps to 5.8e-11), with controls that fail. The
  device program traces it as it is (arithmetic on grad U, no solve). On one Blackhole chip, 100 steps of pitzDaily
  against OpenFOAM: U 2.0e-5, p 4.0e-5, nut 1.1e-5 (bar 5e-4), 21.4 ms per time step. pitzDaily is one cell thick,
  so this grades the model's arithmetic, not a resolved LES. WALE the same way on the host (1e-9 against OpenFOAM)
  and on one chip (100 steps: U 2.2e-5, p 3.8e-5, nut 2.0e-5, 20.9 ms per time step). kEqn, the one-equation
  model with its transported k, likewise: host 9.2e-11 over five steps, one chip U 1.2e-5, p 2.3e-5, k 1.1e-5,
  nut 6.2e-6 after 100 steps, 21.5 ms per time step.
- pimpleFoam with `nOuterCorrectors` above 1 and equation relaxation (`U`, `UFinal`): three outer correctors on
  pitzDaily read OpenFOAM v2412 to 1e-9 in fp64, and the device program runs them: on one chip, 100 steps are
  U 9.8e-6 and nut 1.1e-4 from OpenFOAM (bar 5e-4, 67.3 ms per time step), and 4e-2 from the one-corrector run. Field relaxation of p and `turbOnFinalIterOnly no` are refused.
- `adjustTimeStep yes` in the CPU solver for pimpleFoam, Euler and backward (icoFoam and pisoFoam ignore the key, as
  in OpenFOAM): twelve steps on pitzDaily follow OpenFOAM's time to 2e-12 and its fields to 1.3e-10. The device
  program runs it too: the Courant number's maximum over the cells is taken with gathers and elementwise maxima, and
  the time step is a value the program carries. On one chip, 100 steps of pitzDaily with SST are U 9.8e-6 and nut
  1.5e-4 from OpenFOAM's 100th adjustable step (bar 5e-4) and the 100th time step is OpenFOAM's to 9e-7; 22.8 ms per
  time step. A run with an adjustable step cannot start from a saved state on the device yet.
- controlDict's `fieldAverage` of U and p (mean and prime2Mean, base time, no window) in the CPU solver's transient
  runs, as `solver.means`: three steps against the UMean, UPrime2Mean, pMean and pPrime2Mean OpenFOAM v2412 writes,
  1e-9. The device program carries the means as state and returns them with the fields. On one chip, 100 steps of
  the Smagorinsky case: UMean 2.3e-5, pMean 3.9e-6, UPrime2Mean 2.8e-5, pPrime2Mean 2.5e-4 from OpenFOAM's files
  (bar 5e-4), and the flow's final state is bit-equal to the run without averaging. The means are not written to
  the time directory yet.
- In icoFoam, pisoFoam and pimpleFoam the laplacian and snGrad schemes are `corrected` or `orthogonal`, the same one
  in every entry; a mix is refused (simpleFoam takes them per field, above). The refusal list follows the
  application: the transient solvers take Euler or backward and refuse steadyState.
- Transient solvers on the device: icoFoam, pisoFoam and pimpleFoam (PISO correctors, ddtCorr, one outer corrector,
  laminar or k-omega SST, Euler or backward). On one Blackhole chip against OpenFOAM v2412: the
  cavity tutorial at t = 0.5 s to 1.9e-6, pitzDaily with SST after 100 steps to 2.7e-4, and the HPC lid-driven cavity
  3D with 1 M cells in 0.0587 s per time step, and 0.0589 s on the slowest chip with 32 such cases at once on a
  Galaxy ($6.2e-5 per 15-step run). The 8 M cell cavity runs as one case on four chips in 0.220 s per time step, and eight such cases fill a Galaxy at the same speed ($9.2e-4 per 15-step run). Rows in `results/tenstorrent/transient`, grades in docs/accuracy.md
  section 5, `bench/fieldgrade.py` prints one.
- Cyclic patches with matching faces, translational and rotational.
- `constant/MRFProperties` zones with a constant omega, and a pressure pinned by `pRefCell` / `pRefValue`.
- Porous zones: fvOptions `explicitPorositySource` with the DarcyForchheimer or fixedCoeff model on a cellZone.
- Boundary conditions surfaceNormalFixedValue and uniformNormalFixedValue (constant value, no ramp), and
  inletOutlet and pressureInletOutletVelocity with flow entering and leaving through the patch.
- Boundary condition totalPressure in its incompressible form (p0 minus the dynamic head where the flow enters).
- Boundary condition flowRateInletVelocity for a constant volumetric flow rate with the uniform profile.
- Boundary conditions freestream, freestreamVelocity and freestreamPressure (subsonic form): the airFoil2D
  tutorial's patches.
- Boundary conditions outletInlet and fixedFluxPressure (fixedFluxPressure not together with MRF).
- `relaxationFactors { fields { p } }` is applied. It was ignored before, so a SIMPLE case without `consistent yes`
  ran with unrelaxed pressure.
- A case with a cyclicAMI, cyclicACMI, cyclicSlip, mixingPlane or wedge patch, or with an fvOption the solver does not
  model, is refused by name instead of running as something else.
- Turbulence models beside k-omega SST: k-epsilon, realizable k-epsilon, Spalart-Allmaras and laminar flow, in the
  reference solver and on the device. `RASModel` or `simulationType laminar` in `constant/turbulenceProperties`
  selects one, and the stock simpleFoam pitzDaily tutorial (k-epsilon) runs as shipped. Each model matches OpenFOAM
  v2412 to 1e-9 over single iterations; converged pitzDaily on a Blackhole chip against OpenFOAM is in
  `docs/accuracy.md` section 2b.
- A measured whole-Galaxy cost row: 16 HPC_motorbike Small cases at once on the 32 chips of a Blackhole Galaxy in
  333.9 s (mean of three batches, 333.3 to 334.8 s), $0.0466 per case, 1.99x cheaper than an H100 server with eight
  cases per GPU ($0.0930). Raw logs, clocks, power and eight graded histories (Cd -4.2 +- 4.7 counts against the 12.5
  bar) are in `results/tenstorrent/galaxy-blackhole/` (`glx7c*`, `lock3*`, `lock5*`); `bench/per_dollar.py` prices it.
- `run_mesh --amg-global`: the coarse levels of the multigrid are coupled across all chips of a case instead of
  staying inside each chip. Their halos cross the chip gateways, and the pressure solve stops needing more iterations as the chip
  count grows. Off by default; the iterates change. See `docs/architecture.md`.
- `run_mesh --cache DIR`: a lowering reads the case, the traced program and the partition back from DIR when their
  flags, input files and source did not change. Images are byte-equal to an uncached lowering's.
- `run_mesh --cache-keep-gb N`: after a stage is stored, the least recently used cache entries that no process has
  mapped are dropped until the cache holds at most N GB. Off by default.
- `run_mesh --stages FILE`: seconds and peak memory of every lowering stage.
- `run_mesh --preflight`: lowers without writing and checks what a lowering can be refused for at its end: CB bytes
  against `--l1-bytes`, the image against `--min-free-gb`, peak memory. With `--cache` the sizes of a line are kept and
  the same line is refused, or accepted, in its first seconds from then on.
- `--lsplit 1` at lowering: a vector that holds an L1 slot across a solver loop that does not use it is parked in DRAM
  for the loop. `--lsplit 2` also parks the solution of a solve, which its loop touches once a pass.
- `--cse 2` at lowering: gathers whose index arrays have the same content are computed once. `--cse 1` compares the
  arrays by identity, so every caller of an interpolation or a gradient of one field gathered it again.
- `--tabdense N` at lowering: gathers that read one L1 vector use a dense 16-bit index table (6.4 cycles a value on
  Blackhole against 12.1). `--span 1|2|3`: a gather from a DRAM-homed vector reads an L1 copy of it through those tables
  (`3` shares colour 0 with the Krylov loops instead of taking an extra L1 slot).
  Both keep the state bit-identical and are off by default; `--tscheck` decodes every dense table back to its map
  (`tests/test_dense_span.py`). `ttfluid.tools.gbench`, `spancensus` and `regcensus` measure the gather loop forms and
  count what the tables reach.
- Images record the residue counts `--bpatch` needs, so a run from images chooses it by itself, as it already sized
  the gather cache.
- Matched aggregation multigrid for the pressure solve on the device: `--amg --amg-kind matched --amg-stack`, with the
  cycle set by `--amg-shape` and the stacked chunk bound by `--amg-chunk` (the `CFD_AMG_CHUNK` variable before). On
  HPC_motorbike Small on two Blackhole chips the first 100 iterations take 51.6 s of device time against 74.1 s with
  Jacobi-preconditioned CG on the same build, 1.44 times faster, and the pressure solve 11.2 s against 28.1 s. The
  iterates change, so the state is not the Jacobi line's bit for bit. Legs `J` and `MG` in
  `results/tenstorrent/galaxy-blackhole-pair/`.
- `--dedup 2`, `--wplace 3` and `--tdefer 1` cut the DRAM pages the assembly reads: a fused run reads a page once
  into an L1 tile that is free at that point, L1 slots go to the vectors whose bytes are read most often, and short
  vector blocks move behind the full-width ones. With `--page 32` the multigrid line takes 43.2 s for the first 100 iterations
  against 49.4 s, with the same final state. Legs `MG5c` and `S5` in `results/tenstorrent/galaxy-blackhole-pair/`.
- `--deadpass 1` skips the tile passes of a core that cannot change a live value there, and `--kfold 1` does not
  stream a constant page that holds one value in every lane. Both off by default, same final state. On the multigrid
  line they take the first 100 iterations from 43.2 s to 40.5 s (legs `L6c` and `L6`); the images need `--gcache 4`.
- `--usolve jacobi3` and `--tsolve jacobi`: OpenFOAM's `smoothSolver` (Jacobi sweeps) for U, k and omega, the three
  momentum components in one loop that shares the matrix read, the gather stream and the reductions. `--ucad N` tests
  the true residual every N sweeps. Off by default (BiCGStab); the iterates change, so the final state does too. With
  `--ucad 2` the multigrid line takes 39.3 s for the first 100 iterations against 40.6 s on the same build and chips
  (legs `J3c` and `J3`).
- `bench/cdgrade.py --draws`: pools runs of the same images from starts one rounding step apart without the
  iteration-5 check, which runs with the multigrid pressure solve cannot hold. Their grade of record is eight 2-chip
  runs on a Blackhole Galaxy, Cd -8.0 +- 5.9 counts against the 12.5 bar ([accuracy.md](docs/accuracy.md)).
- Packed GPU baseline: `bench/nvidia/pack_plan.sh` runs several SPUMA cases at once on one GPU under MPS. The measured
  H100 cells (1, 2, 4 and 8 cases per GPU) and their raw data are in `results/nvidia/h100-packed/`, and
  `bench/per_dollar.py` prices them.

### Changed
- Image files are written sparse in one pass and digested without a copy; the bytes are unchanged.
- The tutorial's Part 2 runs the multigrid line above with `--dedup 2 --wplace 3 --tdefer 1 --page 32 --deadpass 1
  --kfold 1 --gcache 4`: 40.5 s for the first 100 iterations. Against v0.1.0's `--l1 1 --gcache 14` (161 s) it is
  3.98 times faster on the device.
- HPC_motorbike Small on two Blackhole chips: the first 100 iterations take 108 s of device time with the line the
  tutorial gave before (`--l1 1 --lsplit 2 --cse 2 --tabdense 530 --span 2` and the settings the run chooses itself), 1.49 times
  faster than v0.1.0's `--l1 1 --gcache 14` (161 s), with a bit-identical state. The line in between
  (`--l1 2 --lsplit 1`) took 136 s, and 1030 s for 800 iterations.
- On Blackhole with streamed tables a run shares the copies of a gather tile among the three processors of a core by
  default (`--bgts 6 --tgts 3`). The tutorial's line gave `--bgts 5 --tgts 2` before, which is 2 % slower on the
  device on the case above, and gives neither option now. `--bgts 0 --tgts 0` turns the sharing off.
- Image upload and the state transfer read only the bytes an image stores (via `FIEMAP` when available), stage
  constants and homes in bounded chunks, overlap host staging and state saves with device work, and allocate
  write-only output buffers on the device. Host time around a Small two-chip run fell from 38.8 s quiet (65.5 s
  loaded) to 9.2 s, and peak host memory fell from 32.5 GB to 3.7 GB (3.9 GB on four chips).
- Lowering HPC_motorbike Small needs about 90 GB of host RAM (the docs said 220 GB).
- A run whose residuals become NaN or infinite ends in that iteration: `run_mesh` prints `DIVERGED` with the
  iteration and the fields, saves the state and exits with status 4 (with `--cases`, after the last case). Before,
  every linear solve of the remaining iterations ran to its cap.

### Fixed
- HPC_motorbike Small could go NaN in single precision: in iteration 337 of one of nine start states on four
  Blackhole chips, and after about 2,200 iterations on two. omega was floored at OpenFOAM's double-precision `SMALL`
  (1e-15). In fp32 it is now floored at 1e-6, the value OpenFOAM's own single-precision build uses; `omegaMin` and
  `kMin` in the RAS dictionary override the defaults. The new floor moves the rounding of every fp32 run from its
  first iterations, so earlier final states are not reproduced bit for bit
  ([accuracy](docs/accuracy.md#a-known-behaviour-of-the-case)). Eight runs on the new floor, the start that went NaN
  included, all end and pool to -5.7 +- 4.9 drag counts against OpenFOAM fp64 (bar 12.5); seven runs on the old floor
  read -3.3 +- 4.9.
- PBiCGStab's breakdown test compared against 1e-300, which is zero in fp32, so it could never stop a solve. It now
  uses the smallest magnitude of the precision.
- `ttfluid.tools.tutorial_census` named k-epsilon, realizable k-epsilon and Spalart-Allmaras cases as unsupported
  although the solver runs them. It now takes its list of models from the solver. When a case is refused at load, the
  verdict shows the entry that was refused instead of the case path.
  icoFoam, pisoFoam and pimpleFoam cases and the LES models are checked the same way: the tool lists them (it printed
  no line for a transient case), loads each with the solver its `application` names, and takes its scheme and fvOption
  lists from the solver, so `Gauss linear orthogonal` (the cavity tutorial) is no longer named missing and
  `limited corrected 1` is named instead of failing at load.

## [0.1.0] - 2026-10-19

First public release.

### Added
- `ttfluid` package and CLI: `ttfluid run` (device, after an emulator reference) and `ttfluid check` (CPU emulator only)
  for OpenFOAM simpleFoam cases with k-omega SST.
- numpy SimpleFoam (SIMPLE/SIMPLEC, k-omega SST) with a face-based and a device-layout (ELL) operator backend.
- Resident machine: tracing, RCB partition over chips and cores, scheduling, fusion, encoding, CPU emulator.
- Device runner and persistent kernels for Blackhole (p150, p300) and Wormhole, 1 to 32 chips, ttnn 0.68.0 (verified for this release on a p300, 1 and 2 chips).
- Large-case route: per-chip images, starting states from OpenFOAM time directories.
- OpenFOAM's pitzDaily tutorial, ready to run.
- CPU test suite against OpenFOAM v2412 references; CI with ruff, pytest and gitleaks.
- `bench/per_dollar.py` and the GPU baseline scripts (SPUMA build, run, bound() fix, Cd graders), with the raw data
  behind every published number in `results/`.
- Documentation: getting started, tutorial, architecture, performance methodology, accuracy, FAQ.

### Fixed before release (found by the clean-clone device check)
- `pip install -e '.[tenstorrent]'` now installs torch: the ttnn 0.68.0 wheel does not depend on it, and the device
  runner needs it.
- `ttfluid run --chips 2` on a p300 uses Ethernet links 0 and 1; the Wormhole default asked for link 3 and failed.
- pitzDaily did not converge on the device: the register allocator could place a neighbour gather's result on the
  tile it was still reading from, which the emulator cannot see. A gather's result now never shares a tile with a
  source, and lowering asserts it.
- A case whose `turbulenceProperties` selects a model other than kOmegaSST is refused; it used to run as SST.

[0.1.0]: https://github.com/moritztng/tt-fluid/releases/tag/v0.1.0

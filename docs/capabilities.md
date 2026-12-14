# Supported solvers, schemes, boundary conditions, and limitations

`tt-fluid` reads standard OpenFOAM case directories directly. Any unsupported solver, turbulence model, scheme,
boundary condition, or `fvOption` stops the run before execution with the exact file, key, and value so a case that
loads solves what its dictionaries state.

## Solvers and physics

### Steady incompressible (`simpleFoam`)

- **Turbulence models:** laminar, `kOmegaSST`, `kEpsilon`, `realizableKE`, `SpalartAllmaras`.
- **Controls and zones:** `relaxationFactors` for fields (`p`) and equations, `constant/MRFProperties` (constant
  omega), pinned pressure (`pRefCell`), and `explicitPorositySource` in `fvOptions` (`DarcyForchheimer` or
  `fixedCoeff` on a `cellZone`).
- **Limitations:** On the device, the pressure drop over a porous zone agrees with OpenFOAM to about 2.5e-4, not
  1e-4, because of single precision ([accuracy](accuracy.md#10-rotating-frames-porous-zones-cyclic-pairs-and-open-patches-against-openfoam-v2412)).

### Transient incompressible (`icoFoam`, `pisoFoam`, `pimpleFoam`)

- **Time schemes and stepping:** `Euler` or `backward`; PIMPLE with any number of outer correctors and equation
  relaxation; fixed `deltaT` or `adjustTimeStep yes` with `maxCo` (`pimpleFoam`).
- **Turbulence models:** laminar, `kOmegaSST`, LES (`Smagorinsky`, `WALE`, `kEqn`, `dynamicKEqn` with `simple` filter),
  and DDES (`SpalartAllmarasDDES`, `kOmegaSSTDDES` with `cubeRootVol`, `maxDeltaxyz`, `maxDeltaxyzCubeRoot`).
- **Limitations:** Transient solvers refuse field relaxation of `p`, MRF zones, and porous zones. `-n` counts time
  steps and ignores `endTime` and `writeInterval`. Starting an adjustable-step run from a saved state is not yet
  supported on the device.

### Free-surface two-phase VOF (`interFoam`)

- **Phases and turbulence:** Two incompressible phases on a fixed mesh; laminar, `kOmegaSST` on the mixture
  (`density uniform`, default), or `kEpsilon` with mixture density (`density variable`).
- **Time stepping:** Fixed `Euler`, adjustable (`adjustTimeStep yes` with `maxCo` and `maxAlphaCo`), or local time
  stepping to steady state (`localEuler` with `maxCo`, `maxAlphaCo`, `rDeltaTSmoothingCoeff`, `rDeltaTDampingCoeff`;
  uses `MULESCorr yes`, one alpha sub-cycle, and one outer corrector).
- **Alpha and wave handling:** `MULESCorr` yes/no, any `nAlphaSubCycles` and outer correctors under `Euler`,
  `alphaApplyPrevCorr`, momentum predictor on/off, `constantAlphaContactAngle` walls, and wave patches (`waveVelocity`,
  `waveAlpha` for StokesI, StokesII, StokesV, Boussinesq, Grimshaw, McCowan, cnoidal, streamFunction, and
  irregularMultiDirectional with `shallowWaterAbsorption`). In fp32, a deep column of still water needs `--h-ref auto`.
- **Refused by name:** Moving or refining meshes (`DTCHullMoving`, `DTCHullWave`), `interIsoFoam` (`isoAdvector`),
  `multiphaseInterFoam`, `interPhaseChangeFoam`, compressible phases, other turbulence models or `density` settings,
  and `nAlphaSpreadIter` or `nAlphaSweepIter` above 0 under `localEuler`.

### Compressible (`rhoSimpleFoam`, `rhoPimpleFoam`)

- **Thermodynamics:** Single perfect gas with `hePsiThermo` or `heRhoThermo`, `pureMixture`, `perfectGas`, `hConst` or
  `eConst`, constant or Sutherland transport, energy in `e` or `h`.
- **Turbulence models:** laminar, `kOmegaSST`, `kEpsilon`, and `kEqn` (`rhoPimpleFoam`).
- **`rhoSimpleFoam`:** Supports `transonic` and `consistent`. Graded on `aerofoilNACA0012` (Mach 0.72) and
  `squareBend` ([accuracy.md](accuracy.md#7-compressible-flow-against-openfoam-v2412-rhosimplefoam-aerofoilnaca0012)).
  On `squareBend` as shipped (`relTol 0.1`), pass `--tsolve jacobi` on the device (or tighten `k`/`epsilon` tolerances
  on the host solver). In fp32, pressure is stored relative to the case level so digits go to pressure variation.
- **`rhoPimpleFoam`:** `Euler` or `backward` on a fixed time step, `hePsiThermo`, with or without `consistent`, no
  `transonic`. `Euler` is verified on a chip (`RAS/cavity`, `RAS/aerofoilNACA0012`); `backward` runs in the host solver
  and emulator. Continuing a `backward` run from old-time files (`U_0`, `rho_0`, ...) works in the host solver, not yet
  on the device.
- **Precision note:** In fp32, enthalpy retains about seven digits of its level, so temperature variations below
  `1e-4 K` are not resolved.
- **Refused by name:** `rhoCentralFoam`, `sonicFoam`, combustion and species transport, multi-region conjugate heat
  transfer, and radiation.

### Buoyant heat transfer (`buoyantSimpleFoam`, `buoyantPimpleFoam`)

- **Physics:** `heRhoThermo` perfect gas with gravity through `p_rgh` and `fixedFluxPressure` walls.
- **`buoyantSimpleFoam`:** `momentumPredictor no`, no `hRef`. Graded on `buoyantCavity` (run to 10,000 iterations for
  steady state; set `p_rgh` `maxIter` well above 1000 when using tight tolerances).
- **`buoyantPimpleFoam`:** `Euler`, energy in `h`, fixed time step, `momentumPredictor` yes or no, and
  `lumpedMassWallTemperature`. Graded on `hotRoom` ([accuracy.md](accuracy.md#8-buoyant-flow-against-openfoam-v2412-buoyantsimplefoam-buoyantcavity)).

## Schemes, fvOptions, and linear solvers

- **Gradients:** `Gauss linear`, `cellLimited Gauss linear <k>` (per field or default).
- **Convection:** `upwind`, `linear`, `linearUpwind`, `linearUpwindV`, `LUST` (host solver), `limitedLinear`,
  `limitedLinearV`, `filteredLinear3`, `filteredLinear3V`, `vanLeer`, `vanLeerV`, `interfaceCompression`.
- **Laplacians and `snGrad`:** `Gauss linear` with `corrected`, `uncorrected`, `orthogonal`, or
  `limited corrected <psi>`, and any `nNonOrthogonalCorrectors`. `fusedGauss` is read as `Gauss`.
- **`fvOptions`:** `velocityDampingConstraint`, `meanVelocityForce` (host solver for `simpleFoam`, `pisoFoam`,
  `pimpleFoam`), and `explicitPorositySource` (steady solvers). `icoFoam` reads no `fvOptions`, matching OpenFOAM.
- **Mesh and start state:** Static meshes only (`constant/dynamicMeshDict` other than `staticFvMesh` is refused). Runs
  start from `0/` (`startTime != 0`, `startFrom latestTime` with a later time dir, or `0/uniform/time` under `backward`
  are refused).
- **Linear solvers (`fvSolution`):** Tolerances are read from `fvSolution`. Fixed-iteration GAMG (`minIter == maxIter`)
  is refused because OpenFOAM multigrid cycle counts do not map 1:1 to `tt-fluid`'s preconditioner; set `relTol`
  instead. Tolerances tighter than fp32 stop at the rounding floor
  ([accuracy.md](accuracy.md#9-solver-tolerances-below-single-precision)).

## Boundary conditions

- **Inlet / outlet / flow:** `fixedValue`, `uniformFixedValue`, `surfaceNormalFixedValue`, `uniformNormalFixedValue`
  (without ramp), `zeroGradient`, `fixedGradient`, `totalPressure` (incompressible and `interFoam` mixture density),
  `inletOutlet`, `pressureInletOutletVelocity` (no `tangentialVelocity` entry), `flowRateInletVelocity` (constant
  volumetric rate, uniform profile), `turbulentInlet` (LES; fp32/device uses a deterministic generator matching
  statistics), `freestream`, `freestreamVelocity`, `freestreamPressure` (subsonic), `waveTransmissive` (host
  `rhoPimpleFoam`), `outletInlet`, `fixedFluxPressure` (not with MRF), `fixedMean` (mean 0).
- **Walls, symmetry, and geometry:** `noSlip`, `slip`, `symmetry`, `symmetryPlane`, `empty`, `calculated`,
  `movingWallVelocity` (fixed mesh), `outletPhaseMeanVelocity`, `variableHeightFlowRate` (`interFoam`).
- **Turbulence inlets and wall functions:** `turbulentIntensityKineticEnergyInlet`,
  `turbulentMixingLengthFrequencyInlet`, `kqR`, `kLowRe`, `omega` (binomial blending, n=2), `nutk`, `nutLowRe`,
  `nutUSpalding`, `nutUBlended`, `nutkRough`.
- **Cyclic patches:** Matched translational and rotational `cyclic` pairs run on the device (small 3D cyclic sectors
  such as the 1,950-cell pipe sector do not fit 1 chip yet; 191 k cells runs). `cyclicAMI` and `wedge` are not yet
  supported.

## Function objects

- **Skipped (read-only):** Sampling, probes, images, read-only `coded`, and `abort` (when no abort file exists) are
  skipped and named in one line at startup.
- **Supported:** `forces` and `forceCoeffs` are read by `--forces`.
- **Refused (state-mutating):** `runTimeControl`, `setTimeStep`, `timeActivatedFileUpdate`, `setFlow`, `limitFields`,
  and `coded` objects that write to fields or time.

## Precision, determinism, and hardware notes

- **fp32 execution:** Each chip partition is deterministic. Changing chip count changes fp32 summation order (~1 %
  residual difference after 3 iterations on `pitzDaily`).
- **First-iteration SST note:** On `pitzDaily`, the first `kOmegaSST` iteration differs from OpenFOAM v2412 by ~1e-2 in
  `k` and `omega`; subsequent steps from OpenFOAM's state agree to better than `1e-9`.
- **Host memory for lowering:** Lowering `HPC_motorbike Small` uses ~60 GB host RAM; parallel lowering (`--workers`)
  cuts lowering wall time and peak host RAM on multi-chip meshes.
- **Tested hardware and runtime:** Verified with `ttnn==0.68.0` on Blackhole p300, p150, and Galaxy (and Wormhole
  Galaxy during development).

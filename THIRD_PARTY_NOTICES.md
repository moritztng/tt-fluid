# Third-party notices and credits

TT-Fluid is licensed under GPL-3.0-or-later ([LICENSE](LICENSE)). The files below come from other projects and keep
their original licenses and copyright holders.

## OpenFOAM (GPL-3.0-or-later, copyright OpenFOAM Foundation, OpenCFD Ltd and contributors)

TT-Fluid reimplements OpenFOAM's solvers, turbulence models and discretisation, with OpenFOAM's source code as the
reference for how each of them behaves. It reads and writes OpenFOAM case directories and is tested against OpenFOAM
v2412 results. Everything below is distributed under the GNU General Public License v3.0 or later
(https://www.gnu.org/licenses/gpl-3.0.html), like the rest of TT-Fluid.

### Code translated from OpenFOAM

These functions are translations of specific OpenFOAM v2412 functions into Python or C++, modified in 2026 for
TT-Fluid (vectorised, renamed and adapted to its mesh layout). They keep the copyright of their OpenFOAM sources:

- `ttfluid/solver/turbulence.py` (`_tri_nearest_dist`, `_face_centre`, `_face_nearest_dist` and their array forms) and
  `ttfluid/_prep_native.cpp` (`_tri_nearest_dist_scalar` and the face loop around it), for wall distances: from
  `src/OpenFOAM/meshes/primitiveShapes/triangle/triangleI.H` (Copyright (C) 2011-2017 OpenFOAM Foundation,
  Copyright (C) 2018-2024 OpenCFD Ltd), `src/OpenFOAM/meshes/meshShapes/face/face.C` (Copyright (C) 2011-2016
  OpenFOAM Foundation, Copyright (C) 2021-2023 OpenCFD Ltd) and `src/OpenFOAM/meshes/meshShapes/face/faceIntersection.C`
  (Copyright (C) 2011-2016 OpenFOAM Foundation, Copyright (C) 2022 OpenCFD Ltd).
- `ttfluid/solver/inter.py` (`mules_limit` and `mules_limit_ell`, the MULES limiter): from
  `src/finiteVolume/fvMatrices/solvers/MULES/CMULESTemplates.C` (Copyright (C) 2013-2017 OpenFOAM Foundation,
  Copyright (C) 2019-2020 OpenCFD Ltd) and `MULESTemplates.C` (Copyright (C) 2011-2017 OpenFOAM Foundation,
  Copyright (C) 2020 OpenCFD Ltd).
- `ttfluid/solver/inter.py` (`ContactAngle`): from `src/transportModels/interfaceProperties/interfaceProperties.C`
  (Copyright (C) 2011-2017 OpenFOAM Foundation, Copyright (C) 2022 OpenCFD Ltd) and
  `alphaContactAngle/alphaContactAngleTwoPhaseFvPatchScalarField.C` (Copyright (C) 2011-2015 OpenFOAM Foundation,
  Copyright (C) 2019 OpenCFD Ltd).
- `ttfluid/solver/waves.py` (`_elliptic_ke`, `_jacobi`): from
  `src/waveModels/waveGenerationModels/derived/cnoidal/Elliptic.H` (Copyright (C) 2015 IH-Cantabria, Copyright (C)
  2016 OpenCFD Ltd); (`McCowan._mn`, `McCowan.eta`): from `.../derived/McCowan/McCowanWaveModel.C` (Copyright (C)
  2017 IH-Cantabria, Copyright (C) 2017 OpenCFD Ltd).
- `tests/test_nut_blended.py` (`openfoam`, the test's reference): from
  `src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/nutWallFunctions/nutUBlendedWallFunction/nutUBlendedWallFunctionFvPatchScalarField.C`
  (Copyright (C) 2016-2022 OpenCFD Ltd).

The following are written in TT-Fluid's own form but follow an OpenFOAM function's steps and local names closely, so
the copyright of their sources applies to them too: `FvMatrix.relax`, `FvMatrix.H` (`fvm.py`) and `EllMatrix.relax` (`ops.py`) from
`src/finiteVolume/fvMatrices/fvMatrix/fvMatrix.C`; `limited_weights` (`fvm.py`) from `LimitedScheme/NVDTVD.H`;
`filtered_linear3_weights` (`fvm.py`) and `EllOps._filtered_linear3_wown` (`ops.py`) from
`filteredLinear3/filteredLinear3.H`; `EllOps._lu_flux` (`ops.py`) from `linearUpwind/linearUpwindV.C`; `_face_chunk`
(`mesh.py`) from `src/OpenFOAM/meshes/primitiveMesh/primitiveMeshFaceCentresAndAreas.C`; the wall-distance update test
in `_prep_native.cpp` and `turbulence.py` from `src/meshTools/cellDist/wallPoint/wallPointI.H`; and the SIMPLEC
(`consistent`) lines of `SimpleFoam.correct_pressure` (`simple.py`) from simpleFoam's `pEqn.H`.

### Files from OpenFOAM

These files come from or are derived from OpenFOAM:

- `cases/pitzDaily/`, `cases/damBreak/` and `cases/cavity/` (`icoFoam/cavity`): OpenFOAM v2412 tutorials (see
  [cases/README.md](cases/README.md)).
- `tests/data/` except `tests/data/case_dicts/occ/`: OpenFOAM tutorial cases, case dictionaries and reference results
  written by OpenFOAM v2412. `tests/data/case_dicts/small/` holds the `HPC_motorbike` dictionaries (see below).
- `results/`: the benchmark case dictionaries (`controlDict`, `fvSchemes`, `fvSolution`) recorded beside the run logs.
- `bench/nvidia/boundfix/boundFix.C`: derived from OpenFOAM's `bound.C`.
- `bench/nvidia/fvSolution.spuma.*`: OpenFOAM case dictionaries for the SPUMA GPU runs.

This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software via
www.openfoam.com, and owner of the OPENFOAM and OpenCFD trade marks. It is also not affiliated with or endorsed by the
OpenFOAM Foundation.

## Benchmark cases

Both come from the OpenFOAM HPC Technical Committee repository (https://develop.openfoam.com/committees/hpc). The
scripts download the full meshes and geometry. Only test-fixture dictionaries are stored here, under
`tests/data/case_dicts/small/` (`HPC_motorbike`, GPL-3.0-or-later) and `tests/data/case_dicts/occ/` (`occDrivAer`,
CC BY-SA 4.0, same credits as below).

- `HPC_motorbike`: by Roberto Da Vià (ENEA) and Raffaele Ponzini (CINECA), built on OpenFOAM's `motorBike` tutorial
  (GPL-3.0-or-later).
- `occDrivAer`: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). By Charles Mockett, Hendrik Hetmann
  and Felix Kramer (Upstream CFD GmbH, copyright 2022-2023); static-mesh setup by Mark Wasserman (Huawei Technologies,
  copyright 2024-2025) and Sergey Lesnik (Wikki GmbH, copyright 2024-2025). The geometry derives from Ford's Open
  Cooling DrivAer, based on the DrivAer model of the Technical University of Munich. `cases/occDrivAer/setup.sh`
  coarsens the downloaded mesh; the result stays CC BY-SA 4.0.

## Logs from other programs

`results/` holds unmodified run logs from OpenFOAM, SPUMA (CINECA) and brae, kept as evidence for the benchmarks.
They belong to the output of those programs. The comparison scripts in `bench/` build SPUMA and brae from their
upstream sources; neither is included here.

## Tenstorrent software

The device kernels build against tt-metal and ttnn (Apache-2.0, copyright Tenstorrent Inc.), which are installed as
dependencies and not included here.

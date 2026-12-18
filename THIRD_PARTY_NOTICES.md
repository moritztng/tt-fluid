# Third-party notices and credits

TT-Fluid's own code is MIT licensed ([LICENSE](LICENSE)). The files below come from other projects and keep their
original licenses. The MIT license does not apply to them.

## OpenFOAM (GPL-3.0-or-later, copyright OpenCFD Ltd)

TT-Fluid is an independent implementation of OpenFOAM's algorithms and discretisation. It reads and writes OpenFOAM
case directories and is tested against OpenFOAM v2412 results. These files come from or are derived from OpenFOAM and
are distributed under the GNU General Public License v3.0 or later (https://www.gnu.org/licenses/gpl-3.0.html):

- `cases/pitzDaily/` and `cases/damBreak/`: OpenFOAM v2412 tutorials (see [cases/README.md](cases/README.md)).
- `tests/data/`: OpenFOAM tutorial cases, case dictionaries and reference results written by OpenFOAM v2412.
- `bench/nvidia/boundfix/boundFix.C`: derived from OpenFOAM's `bound.C`.
- `bench/nvidia/fvSolution.spuma.*`: OpenFOAM case dictionaries for the SPUMA GPU runs.

OpenFOAM is a registered trademark of OpenCFD Ltd. TT-Fluid is not affiliated with or endorsed by OpenCFD Ltd or the
OpenFOAM Foundation.

## Benchmark cases

Both come from the OpenFOAM HPC Technical Committee repository (https://develop.openfoam.com/committees/hpc). The
scripts download them; they are not stored here.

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

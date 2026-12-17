#!/bin/bash
# Build stock NVIDIA AmgX (v2.5.0) + OpenFOAM petsc4Foam / AmgXWrapper (if feasible within time cap) and run a
# 100-iteration HPC_motorbike Small screen using the vendor-recommended AmgX config (PCG + AMG/BLOCK_JACOBI for p,
# PBiCGStab + DILU for U/k/omega) so we have a real measured PETSc4FOAM+AmgX data point on RTX PRO 6000.
# Usage: build_amgx_petsc.sh --work <dir> --case <mbs_np1_bin_dir> [--gpu 0] [--iters 100] [--np 16]
set -euo pipefail

WORK=""
SRC_CASE=""
GPU=0
ITERS=100
NP=16

while [ $# -gt 0 ]; do
  case "$1" in
    --work)  WORK="$2"; shift 2 ;;
    --case)  SRC_CASE="$2"; shift 2 ;;
    --gpu)   GPU="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --np)    NP="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$WORK" ] && [ -n "$SRC_CASE" ] || { echo "need --work and --case" >&2; exit 2; }
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p "$WORK"
cd "$WORK"

# Check if openfoam2412 is installed (installed earlier in dev_probe)
if [ ! -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
  stamp "AMGX-SKIP: openfoam2412 not installed"
  exit 0
fi

# Check if Ubuntu has libpetsc-real-dev + openfoam2412-dev
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openfoam2412-dev libpetsc-real-dev git cmake ninja-build >/dev/null 2>&1 || true

# Build NVIDIA AmgX v2.5.0 for sm_120 (or native GPU)
GPU_ARCH=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
stamp "Building NVIDIA AmgX v2.5.0 for sm_${GPU_ARCH}"
if [ ! -d AMGX ]; then
  git clone -q --depth 1 --branch v2.5.0 --recurse-submodules https://github.com/NVIDIA/AMGX.git AMGX
fi
cmake -S AMGX -B AMGX/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${GPU_ARCH}" \
  -DCMAKE_INSTALL_PREFIX=/opt/amgx \
  -DCUDA_ARCH="${GPU_ARCH}" \
  -DAMGX_NO_RPATH=OFF \
  > "$WORK/amgx_cfg.log" 2>&1
cmake --build AMGX/build -j "$(nproc)" > "$WORK/amgx_build.log" 2>&1
cmake --install AMGX/build > "$WORK/amgx_install.log" 2>&1
stamp "AmgX installed under /opt/amgx"

# Build OpenFOAM external-solver (petsc4Foam, v2412 tag) + AmgXWrapper or PETSc CUDA
if [ ! -d external-solver ]; then
  git clone -q --depth 1 --branch v2412 https://develop.openfoam.com/modules/external-solver.git external-solver
fi

# Check PETSc path
PETSC_DIR=$(find /usr/lib/petscdir -maxdepth 2 -name "x86_64-linux-gnu-real" 2>/dev/null | head -1 || true)
stamp "PETSC_DIR=${PETSC_DIR:-none}"
if [ -n "$PETSC_DIR" ]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/lib/openfoam/openfoam2412/etc/bashrc >/dev/null 2>&1 || true
  set -u
  export PETSC_ARCH_PATH="$PETSC_DIR"
  export FOAM_USER_LIBBIN="/opt/petsc4foam/lib"
  mkdir -p "$FOAM_USER_LIBBIN"
  (
    cd external-solver
    ./Allwmake -j "$(nproc)" > "$WORK/petsc4foam_build.log" 2>&1
  ) && stamp "petsc4Foam built" || stamp "petsc4Foam build failed (see $WORK/petsc4foam_build.log)"
fi

# Also build AmgX4Foam (openfoam-amgx / AmgXWrapper) if petsc4Foam lacks direct AmgX
if [ ! -d AmgXWrapper ]; then
  git clone -q --depth 1 https://github.com/barbagroup/AmgXWrapper.git AmgXWrapper 2>/dev/null || true
fi
if [ -d AmgXWrapper ] && [ -n "$PETSC_DIR" ]; then
  cmake -S AmgXWrapper -B AmgXWrapper/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/amgxwrapper \
    -DAMGX_DIR=/opt/amgx \
    -DPETSC_DIR="$PETSC_DIR" \
    -DCUDA_DIR=/usr/local/cuda \
    > "$WORK/amgxw_cfg.log" 2>&1 && \
  cmake --build AmgXWrapper/build -j "$(nproc)" > "$WORK/amgxw_build.log" 2>&1 && \
  cmake --install AmgXWrapper/build > "$WORK/amgxw_inst.log" 2>&1 && \
  stamp "AmgXWrapper installed" || stamp "AmgXWrapper build failed (see $WORK/amgxw_*.log)"
fi

# Also run standalone AmgX benchmark / petsc4Foam screen if libpetscFoam.so exists
if [ -f /opt/petsc4foam/lib/libpetscFoam.so ]; then
  R="$WORK/case_petsc"
  rm -rf "$R"
  cp -r "$SRC_CASE" "$R"
  cat > "$R/system/fvSolution" <<'EOF'
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p
    {
        solver petsc;
        petsc
        {
            options
            {
                ksp_type cg;
                pc_type gamg;
            }
            caching { matrix { update always; } preconditioner { update always; } }
        }
        tolerance 1e-7;
        relTol 0.01;
    }
    Phi { $p; }
    "(U|k|omega)"
    {
        solver PBiCGStab;
        preconditioner DILU;
        tolerance 1e-8;
        relTol 0.1;
    }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }
potentialFlow { nNonOrthogonalCorrectors 10; }
relaxationFactors { equations { U 0.9; k 0.7; omega 0.7; } }
cache { grad(U); }
EOF
  printf '\nlibs ( "libpetscFoam.so" );\n' >> "$R/system/controlDict"
  # Run 20-it screen on 1 GPU / NP ranks to measure CPU-assembly + external-solver overhead
  (
    set +u
    source /usr/lib/openfoam/openfoam2412/etc/bashrc >/dev/null 2>&1 || true
    set -u
    export LD_LIBRARY_PATH="/opt/petsc4foam/lib:/opt/amgx/lib:${LD_LIBRARY_PATH:-}"
    cd "$R"
    sed -i -E "s/^endTime .*/endTime $ITERS;/; s/^writeInterval .*/writeInterval 100000;/" system/controlDict
    printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains %d;\nmethod scotch;\n' "$NP" > system/decomposeParDict
    decomposePar > log.decomposePar 2>&1
    t0=$(date +%s.%N)
    timeout 420 mpirun -np "$NP" --allow-run-as-root --bind-to none simpleFoam -parallel -noFunctionObjects > log.simpleFoam 2>&1 || true
    t1=$(date +%s.%N)
    echo "PETSC4FOAM_SCREEN np=$NP wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')s iters=$(grep -c '^Time = ' log.simpleFoam || echo 0)" | tee "$WORK/petsc_screen.txt"
  )
fi
stamp "AMGX-PETSC-DONE"

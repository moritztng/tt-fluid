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

# Check if Ubuntu has libpetsc-real-dev + openfoam2412-dev + BLAS/LAPACK
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openfoam2412-dev libopenblas-dev liblapack-dev git cmake ninja-build >/dev/null 2>&1 || true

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

# Build minimal CUDA+AmgX PETSc (system libpetsc-real-dev has no CUDA/AmgX) + OpenFOAM petsc4Foam (v2412)
# Newest stable PETSc (the "release" branch): 3.22 predates CUDA 13. The CUDA root comes from nvcc, because some
# images ship only /usr/local/cuda-<ver> without the /usr/local/cuda symlink.
NVCC=$(command -v nvcc || ls -d /usr/local/cuda*/bin/nvcc 2>/dev/null | sort -V | tail -1)
CUDA_DIR=$(dirname "$(dirname "$(readlink -f "$NVCC")")")
if [ ! -d petsc ]; then
  git clone -q --depth 1 --branch release https://gitlab.com/petsc/petsc.git petsc
fi
PETSC_VER=$(git -C petsc describe --tags 2>/dev/null || git -C petsc rev-parse --short HEAD)
if [ ! -f /opt/petsc-amgx/lib/libpetsc.so ]; then
  stamp "Configuring PETSc $PETSC_VER with CUDA ($CUDA_DIR) + AmgX (/opt/amgx)"
  (
    cd petsc
    ./configure \
      --prefix=/opt/petsc-amgx \
      --with-debugging=0 \
      --with-fc=0 \
      --with-fortran-bindings=0 \
      --with-x=0 \
      --with-cuda=1 \
      --with-cuda-dir="$CUDA_DIR" \
      --with-cudac="$NVCC" \
      --with-cuda-arch="${GPU_ARCH}" \
      --with-amgx=1 \
      --with-amgx-dir=/opt/amgx \
      --with-mpi-dir=/usr \
      --with-make-np="$(nproc)" \
      COPTFLAGS="-O3" CXXOPTFLAGS="-O3" CUDAOPTFLAGS="-O3" \
      > "$WORK/petsc_cfg.log" 2>&1
    make -j "$(nproc)" all > "$WORK/petsc_build.log" 2>&1
    make install > "$WORK/petsc_inst.log" 2>&1
  ) && stamp "PETSc+CUDA+AmgX installed under /opt/petsc-amgx" || { stamp "PETSc+AmgX build failed (see $WORK/petsc_*.log)"
    cp petsc/configure.log "$WORK/petsc_configure.log" 2>/dev/null || true
    grep -iE -B2 -A8 'did not work|error' "$WORK/petsc_configure.log" 2>/dev/null | tail -40 || true; }
fi

# A copy shipped beside the work dir (external-solver_v2412.tar.gz) saves the clone; develop.openfoam.com has returned 502.
P4F_TGZ="$(dirname "$WORK")/external-solver_v2412.tar.gz"
if [ ! -d external-solver ] && [ -f "$P4F_TGZ" ]; then
  tar xzf "$P4F_TGZ"
fi
if [ ! -d external-solver ]; then
  git clone -q --depth 1 --branch v2412 https://develop.openfoam.com/modules/external-solver.git external-solver
fi

PETSC_DIR="/opt/petsc-amgx"
if [ -f "$PETSC_DIR/lib/libpetsc.so" ]; then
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
  ) && stamp "petsc4Foam (CUDA+AmgX) built" || stamp "petsc4Foam build failed (see $WORK/petsc4foam_build.log)"
fi

# Run PETSc4FOAM + AmgX GPU screen if libpetscFoam.so exists
if [ -f /opt/petsc4foam/lib/libpetscFoam.so ]; then
  R="$WORK/case_petsc_amgx"
  rm -rf "$R"
  cp -r "$SRC_CASE" "$R"
  cat > "$R/system/amgx_p.json" <<'EOF'
{
    "config_version": 2,
    "solver": {
        "preconditioner": {
            "scope": "amg_solver",
            "solver": "AMG",
            "algorithm": "AGGREGATION",
            "selector": "SIZE_2",
            "smoother": "BLOCK_JACOBI",
            "presweeps": 1,
            "postsweeps": 1,
            "max_iters": 1,
            "cycle": "V"
        },
        "solver": "PCG",
        "tolerance": 1e-7,
        "norm": "L1",
        "max_iters": 500,
        "monitor_residual": 1,
        "print_solve_stats": 0
    }
}
EOF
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
                pc_type amgx;
                pc_amgx_config_file "system/amgx_p.json";
                mat_type aijcusparse;
                vec_type cuda;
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
  (
    set +u
    source /usr/lib/openfoam/openfoam2412/etc/bashrc >/dev/null 2>&1 || true
    set -u
    export CUDA_VISIBLE_DEVICES="$GPU"
    export LD_LIBRARY_PATH="/opt/petsc4foam/lib:/opt/petsc-amgx/lib:/opt/amgx/lib:${LD_LIBRARY_PATH:-}"
    cd "$R"
    sed -i -E "s/^endTime .*/endTime $ITERS;/; s/^writeInterval .*/writeInterval 100000;/" system/controlDict
    printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains %d;\nmethod scotch;\n' "$NP" > system/decomposeParDict
    : > "$WORK/petsc_screen.txt"
    # One run per rank count: the stock multi-rank run first, then one rank as a cross-check (and a fallback
    # when ranks sharing one GPU fail). Each run keeps its solver log so a short run can be diagnosed.
    for np in $(printf '%s\n' "$NP" 1 | awk '!seen[$0]++'); do
      rm -rf processor*
      if [ "$np" -gt 1 ]; then
        printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains %d;\nmethod scotch;\n' "$np" > system/decomposeParDict
        decomposePar -force > "log.decomposePar.np$np" 2>&1
        run=(mpirun -np "$np" --allow-run-as-root --bind-to none simpleFoam -parallel -noFunctionObjects)
      else
        run=(simpleFoam -noFunctionObjects)
      fi
      t0=$(date +%s.%N)
      timeout 420 "${run[@]}" > "log.simpleFoam.np$np" 2>&1 || true
      t1=$(date +%s.%N)
      it=$(grep -c '^Time = ' "log.simpleFoam.np$np" || true)
      echo "PETSC4FOAM_AMGX_SCREEN np=$np wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')s iters=${it:-0}" | tee -a "$WORK/petsc_screen.txt"
      cp "log.simpleFoam.np$np" "$WORK/" 2>/dev/null || true
      [ -f "log.decomposePar.np$np" ] && cp "log.decomposePar.np$np" "$WORK/"
    done
  )
fi
stamp "AMGX-PETSC-DONE"

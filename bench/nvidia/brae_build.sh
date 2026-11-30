#!/bin/bash
# Build brae (github.com/simd-ai/brae, AGPL-3.0: a CUDA re-port of OpenFOAM's solvers, one GPU per case) on a build
# host without a GPU and pack it with the shared libraries it needs, so a rented box only unpacks it. brae is the
# second whole-solver GPU path for simpleFoam; it is measured beside SPUMA because the GPU side runs at its best.
# Usage: brae_build.sh <work-dir>     env NV (NVHPC root holding cuda/<ver>/bin/nvcc, default ~/cfd/baseline/nvhpc/opt),
#        REF (commit, default the one read on 2026-11-29), ARCH (compute capabilities, default "80;90;100"), NP (jobs,
#        about 2 GB each). Writes <work-dir>/brae_rt.tar.zst (unpacks to opt/brae/{bin,lib}); the last line is
#        BRAE-PACK-DONE or BRAE-BUILD-FAILED: <step>.
set -u
W=$1; NV=${NV:-$HOME/cfd/baseline/nvhpc/opt}; REF=${REF:-ef66d0f}; ARCH=${ARCH:-"80;90;100"}; NP=${NP:-12}
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
fail() { stamp "BRAE-BUILD-FAILED: $*"; exit 1; }
mkdir -p $W; cd $W
CUDA=$(ls -d $NV/Linux_x86_64/2*/cuda/1[3-9].* 2>/dev/null | sort -V | tail -1); [ -x "$CUDA/bin/nvcc" ] || fail "no CUDA 13 nvcc under $NV"
CM=cmake
if ! cmake --version 2>/dev/null | awk 'NR==1{split($3,v,"."); exit !(v[1]>3 || v[2]>=24)}'; then
  V=3.30.5; [ -x cmake-$V-linux-x86_64/bin/cmake ] || { stamp "fetch cmake $V"
    curl -fsSL https://github.com/Kitware/CMake/releases/download/v$V/cmake-$V-linux-x86_64.tar.gz | tar xz || fail "cmake download"; }
  CM=$W/cmake-$V-linux-x86_64/bin/cmake
fi
[ -d brae ] || git clone -q https://github.com/simd-ai/brae brae || fail clone
git -C brae checkout -q $REF || fail "checkout $REF"
stamp "configure $(git -C brae rev-parse --short HEAD), CUDA $(basename $CUDA), arch $ARCH"
export PATH=$CUDA/bin:$PATH CUDA_PATH=$CUDA
$CM -S brae -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  > configure.log 2>&1 || fail "configure, see $W/configure.log"
stamp "build -j $NP"
nice -n 10 $CM --build build -j $NP --target brae > build.log 2>&1 || fail "build, see $W/build.log"
[ -x build/brae ] || fail "no build/brae"
stamp pack
rm -rf rt && mkdir -p rt/opt/brae/bin rt/opt/brae/lib && cp build/brae build/brae_*Foam rt/opt/brae/bin/
# everything outside the base system: CUDA math libraries, MPI, SCOTCH
LD_LIBRARY_PATH=$CUDA/lib64:${LD_LIBRARY_PATH:-} ldd rt/opt/brae/bin/brae* | awk '/=> \//{print $3}' | sort -u |
  grep -Ev '/(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|ld-linux[^/]*|libz)\.so' | xargs -r cp -L -t rt/opt/brae/lib/
# nvrtc loads its builtins by name at run time, so ldd does not list them
[ -e rt/opt/brae/lib/libnvrtc.so.13 ] && cp -L $CUDA/lib64/libnvrtc-builtins.so.13.? rt/opt/brae/lib/
# resolved from the pack alone; libcuda.so.1 is the driver's and comes with the box
LD_LIBRARY_PATH=$PWD/rt/opt/brae/lib ldd rt/opt/brae/bin/brae* | grep "not found" | grep -v 'libcuda\.so\.1' && fail "unresolved libraries"
git -C brae rev-parse HEAD > rt/opt/brae/SHA
tar cf - -C rt opt | zstd -T8 -10 -q > brae_rt.tar.zst || fail pack
ls -la brae_rt.tar.zst; stamp BRAE-PACK-DONE

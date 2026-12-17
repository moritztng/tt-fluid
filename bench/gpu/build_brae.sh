#!/bin/bash
# Build stock simd-ai/brae with native CUDA 13 architectures (sm_80, sm_90, sm_100, sm_120) and pack a self-contained
# runtime tarball (unpacks to /opt/brae/{bin,lib,SHA}) so timed 8-GPU servers unpack in seconds with zero build cost.
# Usage: build_brae.sh --work <dir> [--ref <git-ref>] [--arch "80;90;100;120"] [--jobs <N>] [--out <tar.zst>]
set -euo pipefail

WORK=""
REF="cef873972b77324067e305bb3fed89b8e9cde4d7"
ARCH="80;90;100;120"
JOBS="$(nproc)"
[ "$JOBS" -gt 16 ] && JOBS=16
OUT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --work) WORK="$2"; shift 2 ;;
    --ref)  REF="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --out)  OUT="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$WORK" ] || { echo "need --work <dir>" >&2; exit 2; }
OUT="${OUT:-$WORK/brae_latest_rt.tar.zst}"
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

mkdir -p "$WORK"
cd "$WORK"

NVCC="$(command -v nvcc || ls -d /usr/local/cuda/bin/nvcc 2>/dev/null || true)"
[ -x "$NVCC" ] || { stamp "BRAE-BUILD-FAILED: no nvcc"; exit 1; }
CUDA_ROOT="$(cd "$(dirname "$NVCC")/.." && pwd)"
stamp "nvcc: $NVCC ($("$NVCC" --version | tail -n 1))"

if [ ! -d brae ]; then
  git clone -q https://github.com/simd-ai/brae.git brae
fi
git -C brae fetch -q --tags origin
git -C brae checkout -q "$REF"
SHA="$(git -C brae rev-parse HEAD)"
stamp "configure brae $SHA arch=$ARCH jobs=$JOBS"

cmake -S brae -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DBRAE_BUILD_TESTS=OFF \
  > "$WORK/configure.log" 2>&1

stamp "build brae -j $JOBS"
cmake --build build -j "$JOBS" --target brae > "$WORK/build.log" 2>&1
[ -x build/brae ] || { stamp "BRAE-BUILD-FAILED: no build/brae"; exit 1; }

rm -rf rt
mkdir -p rt/opt/brae/bin rt/opt/brae/lib
cp build/brae rt/opt/brae/bin/
for f in build/brae_*Foam; do
  [ -x "$f" ] && cp "$f" rt/opt/brae/bin/
done

LD_LIBRARY_PATH="$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}" \
  ldd rt/opt/brae/bin/brae* | awk '/=> \//{print $3}' | sort -u |
  grep -Ev '/(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|ld-linux[^/]*|libz)\.so' |
  grep -Ev '/lib(cuda|nvidia-[^/]*)\.so' |  # the driver's own library must come from the host: a bundled copy breaks MPS
  xargs -r cp -L -t rt/opt/brae/lib/

for b in "$CUDA_ROOT"/lib64/libnvrtc-builtins.so*; do
  [ -e "$b" ] && cp -L "$b" rt/opt/brae/lib/
done

if LD_LIBRARY_PATH="$PWD/rt/opt/brae/lib" ldd rt/opt/brae/bin/brae* | grep "not found" | grep -v 'libcuda\.so\.1'; then
  stamp "BRAE-BUILD-FAILED: unresolved libraries"
  exit 1
fi

printf '%s\n' "$SHA" > rt/opt/brae/SHA
printf '%s\n' "$ARCH" > rt/opt/brae/ARCH
tar cf - -C rt opt | zstd -T0 -9 -q > "${OUT}.tmp"
mv "${OUT}.tmp" "$OUT"
rm -rf /opt/brae
tar xf "$OUT" -I zstd -C /
ls -lh "$OUT"
touch "${OUT}.done"
stamp "BRAE-PACK-DONE sha=$SHA arch=$ARCH out=$OUT"

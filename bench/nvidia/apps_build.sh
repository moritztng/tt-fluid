#!/bin/bash
# Box-side: add solvers the runtime bundle does not carry (it ships simpleFoam, porousSimpleFoam, SRFSimpleFoam,
# overSimpleFoam and potentialFoam) by compiling only the applications against the bundle's own libraries. The
# libraries are not rebuilt, so this is minutes, not the hour of ws_build.sh. NVHPC comes from NVIDIA's apt repo at
# the bundle's version (26.9, the runtime in /opt/nvrt).
# Usage: apps_build.sh build <source-tree> <work-dir> "<apps>"   apps as paths under applications/solvers, e.g.
#                                                                "incompressible/icoFoam incompressible/pisoFoam incompressible/pimpleFoam"
#        apps_build.sh install <tarball>                         installs binaries an earlier build wrote (no compiler)
# <source-tree> is the SPDP tree the bundle was built from, shipped without platforms/ and build/. Writes
# <work-dir>/spumaS_apps.tar.zst (keep it: the next box installs instead of building). Needs the bundle unpacked
# under /opt/spumaS. The last line is APPS-BUILD-DONE or APPS-BUILD-FAILED: <step>.
set -u
export DEBIAN_FRONTEND=noninteractive
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
fail() { stamp "APPS-BUILD-FAILED: $*"; exit 1; }
B=$(ls -d /opt/spumaS/platforms/linux64NvidiaSPDPInt32Opt 2>/dev/null) || fail "no unpacked bundle under /opt/spumaS"
install() {
  tar xf $1 -I zstd -C $B/bin || fail "install: unpack $1"
  for a in $(tar tf $1 -I zstd); do
    LD_LIBRARY_PATH=/opt/nvrt:$B/lib/sys-openmpi:$B/lib ldd $B/bin/$a | grep "not found" && fail "install: $a has unresolved libraries"
  done
  stamp APPS-BUILD-DONE
}
[ "${1:-}" = install ] && { install $2; exit 0; }
[ "${1:-}" = build ] || fail "usage: build <source-tree> <work-dir> \"<apps>\" | install <tarball>"
SRC=$2; W=$3; APPS=$4; mkdir -p $W
grep -q '^export WM_PRECISION_OPTION=SPDP' $SRC/etc/bashrc || fail "source tree is not SPDP"
if ! ls /opt/nvidia/hpc_sdk/Linux_x86_64/*/compilers/bin/nvc++ >/dev/null 2>&1; then
  stamp "nvhpc apt"   # nvhpc-26-9 is a 5 GB download
  apt-get install -y -qq gnupg curl build-essential flex bison m4 zlib1g-dev libopenmpi-dev >/dev/null 2>&1
  curl -s https://developer.download.nvidia.com/hpc-sdk/ubuntu/DEB-GPG-KEY-NVIDIA-HPC-SDK | gpg --dearmor -o /usr/share/keyrings/nvidia-hpcsdk-archive-keyring.gpg
  echo 'deb [signed-by=/usr/share/keyrings/nvidia-hpcsdk-archive-keyring.gpg] https://developer.download.nvidia.com/hpc-sdk/ubuntu/amd64 /' > /etc/apt/sources.list.d/nvhpc.list
  apt-get update -qq; apt-get install -y -qq ${NVHPC_PKG:-nvhpc-26-9} >/dev/null 2>&1
fi
NV=/opt/nvidia/hpc_sdk; ls $NV/Linux_x86_64/2*/compilers/bin/nvc++ >/dev/null 2>&1 || fail "no nvc++ after apt"
export PATH=$(ls -d $NV/Linux_x86_64/2*/compilers/bin | sort -V | tail -1):$PATH have_cuda=true
# the same compute capabilities the bundle's libraries carry, so the binaries run on every card the bundle does
export NVARCH=${NVARCH:-80,cc90,cc100}
sed -i -E 's/^(export FOAM_SIGFPE=).*/\1false/' $SRC/etc/bashrc
set +u; export WM_COMPILER=Nvidia; source $SRC/etc/bashrc >/dev/null 2>&1; set -u
[ "${WM_PROJECT_DIR:-}" = "$SRC" ] || fail "source $SRC/etc/bashrc"
(cd $SRC/wmake/src && ./Allmake) > $W/wmake.log 2>&1 || fail "wmake tools, see $W/wmake.log"
# link against the bundle's libraries: the tree's own platform directory holds only what is built here
mkdir -p $FOAM_APPBIN $(dirname $FOAM_LIBBIN); [ -e $FOAM_LIBBIN ] || ln -s $B/lib $FOAM_LIBBIN
for a in $APPS; do
  stamp "wmake $a"; wmake -j 8 -s $SRC/applications/solvers/$a > $W/$(basename $a).log 2>&1
  [ -x $FOAM_APPBIN/$(basename $a) ] || fail "$a did not build, see $W/$(basename $a).log"
done
tar cf - -C $FOAM_APPBIN $(for a in $APPS; do basename $a; done) | zstd -3 -q > $W/spumaS_apps.tar.zst || fail "pack"
install $W/spumaS_apps.tar.zst

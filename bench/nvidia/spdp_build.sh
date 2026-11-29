#!/bin/bash
# SPUMA in OpenFOAM's mixed precision (WM_PRECISION_OPTION=SPDP: fields and matrices in fp32, linear-solver sums in
# fp64) as a fat sm_80/90/100 bundle unpacking to /opt/spumaS, plus the bound() fix built against it. Runs on any x86 build host from
# a copy of the DP source tree that built the B200 bundle (commit 1ff2d45c). No GPU needed.
# Usage: spdp_build.sh <work-dir>      (log lines go to stdout; the last is SPDP-PACK-DONE or the failing step)
# env SRC (another source tree, e.g. a clone of SPUMA develop), NAME (the /opt dir and bundle name, default spumaS) and
# SPUMA_APPS (extra solvers, see spuma_min.sh) build a second bundle beside the first.
set -u
W=$1; B=$HOME/cfd/baseline; NV=$B/nvhpc/opt; H=$(cd $(dirname $0) && pwd)
SRC=${SRC:-$B/b200/spumaM}; N=${NAME:-spumaS}; export SPUMA_APPS=${SPUMA_APPS:-}
mkdir -p $W; cd $W
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
if [ ! -d $N ]; then
  stamp "copy source tree"
  rsync -a --exclude platforms --exclude build $SRC/ $N/ || { stamp "copy failed"; exit 1; }
fi
sed -i -E 's/^export WM_PRECISION_OPTION=.*/export WM_PRECISION_OPTION=SPDP/' $N/etc/bashrc
grep -q '^export WM_PRECISION_OPTION=SPDP' $N/etc/bashrc || { stamp "precision not set"; exit 1; }
stamp "build libs + simpleFoam (SPDP, sm 80 90 100)"
NVROOT=$NV LOG=$W NP=${NP:-32} nice -n 10 bash $H/spuma_build.sh $W/$N "80 90 100"
L=$W/$N/platforms/linux64NvidiaSPDPInt32Opt
[ -x $L/bin/simpleFoam ] || { stamp "first pass left no simpleFoam, second pass"; mkdir -p $W/pass2
  NVROOT=$NV LOG=$W/pass2 NP=${NP:-32} nice -n 10 bash $H/spuma_build.sh $W/$N "80 90 100"; }
[ -x $L/bin/simpleFoam ] || { stamp "BUILD FAILED"; exit 1; }
stamp "bound() fix"
NVARCH="80,cc90,cc100" bash $H/boundfix.sh $NV $W/$N $L/lib $W/bfx || { stamp "boundfix failed"; exit 1; }
stamp "pack"
PREC=SPDP NAME=$N bash $H/spuma_pack.sh $W/$N $B/spumaM_rt.tar.zst $W/${N}_rt.tar.zst "80 90 100" \
  $NV/Linux_x86_64/26.9/cuda/13.3/bin/cuobjdump && stamp SPDP-PACK-DONE

#!/bin/bash
# flx-cpu (anx-glx): untimed preparation for host line 3, one thread on cpu 31, nice 19, started after rlx-full3's
# 11:05Z..12:15Z line: nacaP_np4 (naca_np4 with nacaP's fvSolution, p on DIC-PCG) for the 8 x 4 fill mode of cell 9, and
# smallG100_np16 (smallG, 100 its, scotch 16) for a two-case probe of cell 1. Stops itself at $2 (epoch).
#   prep3.sh START_EPOCH STOP_EPOCH      status ~/flx/cpu/prep3.status (last: done)
set -u
B=${FLX_CPU_DIR:-$PWD/flx-cpu}; IMG=opencfd/openfoam-default:2412; START=${1:?}; STOP=${2:?}
st() { echo "$(date -u +%FT%TZ) $*" >> $B/prep3.status; }
st "prep3 armed pid $$ start $(date -u -d @$START +%TZ) stop $(date -u -d @$STOP +%TZ)"
while [ $(date +%s) -lt $START ]; do [ -e $HOME/fleet/HANDBACK ] && { st "HANDBACK, stop"; exit 3; }; sleep 10; done
cat > $B/prep3_inner.sh <<'IN'
source /usr/lib/openfoam/openfoam2412/etc/bashrc
set -u
cd /w/base
if [ ! -e nacaP_np4/.ready ]; then
  rm -rf nacaP_np4; cp -r naca_np4 nacaP_np4; rm -f nacaP_np4/.ready; cp nacaP_np32/system/fvSolution nacaP_np4/system/fvSolution
  touch nacaP_np4/.ready; echo "nacaP_np4 ready"
fi
if [ ! -e smallG100_np16/.ready ]; then
  rm -rf smallG100_np16; cp -r smallG smallG100_np16; rm -f smallG100_np16/.ready
  ( cd smallG100_np16
    for e in endTime:100 writeInterval:100; do foamDictionary -entry ${e%%:*} -set ${e#*:} system/controlDict > /dev/null; done
    printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains 16;\nmethod scotch;\n' > system/decomposeParDict
    decomposePar > log.decomposePar 2>&1 || { echo "decomposePar FAILED"; exit 1; }
    rm -rf constant/polyMesh/sets ) || exit 1
  touch smallG100_np16/.ready; echo "smallG100_np16 ready $(grep -c 'Processor [0-9]' smallG100_np16/log.decomposePar) procs"
fi
IN
docker run --rm --name flx-cpu-prep3 --cpuset-cpus 31 --entrypoint /bin/bash -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $B:/w -w /w $IMG -c 'nice -n 19 bash /w/prep3_inner.sh' > $B/logs/prep3.out 2>&1 &
DP=$!
( while kill -0 $DP 2>/dev/null; do [ $(date +%s) -ge $STOP ] && { docker rm -f flx-cpu-prep3 > /dev/null 2>&1; st "stopped at the wall"; break; }; sleep 5; done ) &
wait $DP
st "done rc=$? $(cat $B/logs/prep3.out | tr '\n' ' ')"

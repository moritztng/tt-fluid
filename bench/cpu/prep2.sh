#!/bin/bash
# flx-cpu (anx-glx): untimed preparation of HPC_motorbike Small for the CPU column of cell 1, one thread, nice 19.
# The directory the Galaxy batches ran (~/flx/galaxy/small_tt: its fvSolution, fvSchemes), 800 its, lean controlDict,
# serial potentialFoam start (one start for every decomposition), scotch for 32 and 4 ranks. A copy with p on GAMG
# (smallG) is made beside it: the sensitivity of the CPU side to its pressure solver, reported, see rows/cpu.md.
# Stops itself at $1 (epoch) so nothing of it runs into a timed line. Status ~/flx/cpu/prep2.status (last: done).
set -u
B=${FLX_CPU_DIR:-$PWD/flx-cpu}; F=${FLX_SRC_DIR:-$PWD}; IMG=opencfd/openfoam-default:2412; STOP=${1:?stop epoch}
st() { echo "$(date -u +%FT%TZ) $*" >> $B/prep2.status; }
st "prep2 armed pid $$ stop $(date -u -d @$STOP +%TZ)"
cat > $B/prep2_inner.sh <<'IN'
source /usr/lib/openfoam/openfoam2412/etc/bashrc
set -u
cd /w/base
if [ ! -e small/.ready ]; then
  rm -rf small small_np* smallG smallG_np*; mkdir small; cp -rL /src/galaxy/small_tt/0 /src/galaxy/small_tt/constant /src/galaxy/small_tt/system small/
  ( cd small
    for e in endTime:800 writeInterval:800 purgeWrite:0 writeFormat:binary; do foamDictionary -entry ${e%%:*} -set ${e#*:} system/controlDict > /dev/null; done
    foamDictionary -entry functions -remove system/controlDict > /dev/null 2>&1
    checkMesh -constant > log.checkMesh 2>&1; grep -E "^ *cells:|Mesh OK" log.checkMesh | tr -s ' ' | tr '\n' ' '
    potentialFoam > log.potentialFoam 2>&1 || { echo "potentialFoam FAILED"; exit 1; } ) || exit 1
  touch small/.ready; echo " small ready"
fi
if [ ! -e smallG/.ready ]; then
  rm -rf smallG smallG_np*; cp -r small smallG; rm smallG/.ready
  ( cd smallG
    foamDictionary -entry solvers.p -set '{solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01;}' system/fvSolution > /dev/null
    foamDictionary -entry solvers.Phi -set '{solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0.01;}' system/fvSolution > /dev/null ) || exit 1
  touch smallG/.ready; echo "smallG ready"
fi
dec() { # name np
  [ -e $1_np$2/.ready ] && return; rm -rf $1_np$2; cp -r $1 $1_np$2
  ( cd $1_np$2
    printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains %s;\nmethod scotch;\n' $2 > system/decomposeParDict
    decomposePar > log.decomposePar 2>&1 || { echo "decomposePar $1 $2 FAILED"; exit 1; }
    rm -rf constant/polyMesh/sets ) || return
  touch $1_np$2/.ready; echo "$1_np$2 ready $(grep -c 'Processor [0-9]' $1_np$2/log.decomposePar) procs"
}
dec small 32; dec smallG 32; dec small 4; dec smallG 4
IN
docker run --rm --name flx-cpu-prep2 --cpuset-cpus 31 --entrypoint /bin/bash -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $B:/w -v $F:/src:ro -w /w $IMG -c 'nice -n 19 bash /w/prep2_inner.sh' > $B/logs/prep2.out 2>&1 &
DP=$!
( while kill -0 $DP 2>/dev/null; do [ $(date +%s) -ge $STOP ] && { docker rm -f flx-cpu-prep2 > /dev/null 2>&1; st "stopped at the wall"; break; }; sleep 5; done ) &
wait $DP
st "done rc=$? ready=$(ls -d $B/base/small*/.ready 2>/dev/null | wc -l) of 6"

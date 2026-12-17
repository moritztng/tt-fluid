#!/bin/bash
# flx-cpu (anx-glx): untimed preparation of the CPU-server cases, one thread, nice 19. Copies the directories the
# Tenstorrent numbers were taken on, makes them lean (no function objects, one binary write at the end, the step
# count of the board) and decomposes them with scotch for 4, 8 and 32 ranks. Status ~/flx/cpu/prep.status (last: done).
set -u
B=${FLX_CPU_DIR:-$PWD/flx-cpu}; F=${FLX_SRC_DIR:-$PWD}; IMG=opencfd/openfoam-default:2412; mkdir -p $B/base $B/logs
st() { echo "$(date -u +%FT%TZ) $*" >> $B/prep.status; }
st "prep armed pid $$"
cat > $B/prep_inner.sh <<'IN'
source /usr/lib/openfoam/openfoam2412/etc/bashrc
set -u
cd /w/base
get() { # name src endTime writeInterval
  [ -e $1/.ready ] && return; rm -rf $1 $1_np*; mkdir $1; cp -r /src/$2/0 /src/$2/constant /src/$2/system $1/
  ( cd $1; rm -rf processor* dynamicCode
    foamDictionary -entry functions -remove system/controlDict > /dev/null 2>&1
    foamDictionary -entry endTime -set $3 system/controlDict > /dev/null
    foamDictionary -entry writeControl -set timeStep system/controlDict > /dev/null
    foamDictionary -entry writeInterval -set $4 system/controlDict > /dev/null
    foamDictionary -entry writeFormat -set binary system/controlDict > /dev/null
    foamDictionary -entry purgeWrite -set 0 system/controlDict > /dev/null
    checkMesh -constant > log.checkMesh 2>&1; grep -E "^ *cells:|Mesh OK" log.checkMesh | tr -s ' ' | tr '\n' ' ' )
  touch $1/.ready; echo " $1 ready"
}
dec() { # name np
  [ -e $1_np$2/.ready ] && return; rm -rf $1_np$2; cp -r $1 $1_np$2
  ( cd $1_np$2
    printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains %s;\nmethod scotch;\n' $2 > system/decomposeParDict
    decomposePar > log.decomposePar 2>&1 || { echo "decomposePar $1 $2 FAILED"; exit 1; }
    rm -rf constant/polyMesh/sets ) || return
  touch $1_np$2/.ready; echo "$1_np$2 ready $(grep -c 'Processor [0-9]' $1_np$2/log.decomposePar) procs"
}
get cav1M transient/hpc/1M 0.015 15
get cav8M transient/hpc/8M 0.0075 15
get db1m  vof/cases/db1m 0.012 600
get naca  rho/naca_1Mb 100 100
for c in cav1M naca db1m cav8M; do for n in 32 4 8; do dec $c $n; done; done
IN
docker run --rm --name flx-cpu-prep --cpuset-cpus 31 --entrypoint /bin/bash -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $B:/w -v $F:/src:ro -w /w $IMG -c 'nice -n 19 bash /w/prep_inner.sh' > $B/logs/prep.out 2>&1
st "done rc=$? ready=$(ls $B/base/*/.ready 2>/dev/null | wc -l) of 16"

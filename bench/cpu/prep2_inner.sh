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

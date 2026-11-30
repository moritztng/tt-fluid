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

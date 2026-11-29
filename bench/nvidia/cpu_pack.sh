#!/bin/bash
# The CPU denominator for a tutorial-size case: stock OpenFOAM, k serial copies of one tutorial at once, each pinned to
# a physical core of its own. A GPU loses to one core at 12 k cells, so the cheapest way an H100 server runs such a
# case is on its own CPUs; cases per server-hour = cores x 3600 / (makespan of a batch that fills the cores).
# Usage: cpu_pack.sh <tutorial path under $FOAM_TUTORIALS> <work-dir> "<k list, e.g. 1 8 32>" [reps=3]
#        env FOAM (bashrc, default /usr/lib/openfoam/openfoam2412/etc/bashrc). The case runs as shipped (its own
#        Allrun mesh step, endTime and residualControl). One line per batch:
#        CPU <case> k=<k> rep=<r> makespan=<s> its=<per copy> exec=<solver ExecutionTime per copy> load=<1-min load before>
set -u
T=$1; W=$2; KS=$3; REPS=${4:-3}
set --; set +u; source ${FOAM:-/usr/lib/openfoam/openfoam2412/etc/bashrc}; set -u
N=$(basename $T); mkdir -p $W; cd $W
if [ ! -d base ]; then
  cp -r $FOAM_TUTORIALS/$T base
  ( cd base && { [ -f system/blockMeshDict ] && blockMesh > log.blockMesh 2>&1; } ) || { echo "CPU-FAILED: mesh"; exit 1; }
fi
APP=$(awk '$1 == "application" {gsub(";", "", $2); print $2}' base/system/controlDict)
# one logical CPU per physical core, in core order
mapfile -t CORES < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | sort -t, -k3,3n -k2,2n -u | cut -d, -f1)
for k in $KS; do
  [ $k -le ${#CORES[@]} ] || { echo "CPU $N k=$k skipped, ${#CORES[@]} physical cores"; continue; }
  for r in $(seq 1 $REPS); do
    for i in $(seq 0 $((k - 1))); do rm -rf c$i; cp -r base c$i; done
    ld=$(cut -d' ' -f1 /proc/loadavg); ta=$(date +%s.%N)
    for i in $(seq 0 $((k - 1))); do ( cd c$i && taskset -c ${CORES[$i]} $APP > log.$APP 2>&1 ) & done; wait
    tb=$(date +%s.%N)
    its=$(for i in $(seq 0 $((k - 1))); do grep -c '^Time = ' c$i/log.$APP; done | sort -u | paste -sd,)
    ex=$(for i in $(seq 0 $((k - 1))); do awk '/^ExecutionTime/{t=$3} END{print t}' c$i/log.$APP; done | sort -n | sed -n '1p;$p' | paste -sd-)
    awk -v n=$N -v k=$k -v r=$r -v a=$ta -v b=$tb -v i="$its" -v e="$ex" -v l=$ld 'BEGIN{printf "CPU %s k=%d rep=%d makespan=%.2f its=%s exec=%s load=%s\n", n, k, r, b - a, i, e, l}'
  done
done

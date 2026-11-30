#!/bin/bash
# The kEpsilon cell on a kOmegaSST case (flx-small's protocol, see ke_switch.sh): KET (100) SST its from the start
# with a write, the switch, then kEpsilon its up to <iters>. Arguments are spuma_run.sh's; env KE is the ke-dir.
# Leaves sst.summary.txt and sst.iters.tsv (SST stage), summary.txt and iters.tsv (kEpsilon stage) and one
# log.simpleFoam holding both. The cell's figure is the warm s/iter of each stage on the same batch.
set -eu
H=$(cd $(dirname $0) && pwd); C=$1; IT=$2; T=${KET:-100}; shift 2
# one log whatever stage the cell ends in, so a failed switch reads as a short case and not as a missing file
trap 'cat $C/sst.log.simpleFoam $C/log.simpleFoam > $C/log.both 2>/dev/null || :; mv $C/log.both $C/log.simpleFoam; rm -f $C/sst.log.simpleFoam' EXIT
bash $H/spuma_run.sh $C $T "$1" "${2:-}" "${3:-0}" $T
for f in summary.txt iters.tsv log.simpleFoam; do mv $C/$f $C/sst.$f; done
bash $H/ke_switch.sh $C $T $KE
bash $H/spuma_run.sh $C $IT "$@"

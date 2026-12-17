#!/bin/bash
# flx-cpu (anx-glx, EPYC 9354P, 32 cores): timed OpenFOAM v2412 fp64 runs inside a booked host line.
#   bench.sh START END PLAN      START/END as booked (2026-11-30T08:30Z); PLAN lines: case K R reps est_s
# One cell = K copies of a case at once, R MPI ranks each, rank r of copy k pinned to physical core k*R+r
# (cpus 0-31 are the 32 cores, 32-63 their SMT siblings; K*R = 64 uses both). Timed = the solver's own time loop,
# stamped at the first "Time =" line and at "End" (no mesh read, no decomposition); the whole-process wall is beside it.
# Quiet rule: the first cell waits up to 8 min for load1 < 8; every cell records load1 before and after and the
# cores busy over the 5 s before it starts (other rows' jobs: ours are not running then). Nothing of another row is
# killed; flx-scale's and flx-hull's reference containers are paused for the line and resumed at its end.
set -u
B=${FLX_CPU_DIR:-$PWD/flx-cpu}; R=/dev/shm/flx-cpu/run; IMG=opencfd/openfoam-default:2412; ST=$B/bench${SMOKE:+_smoke}.status; OUT=$B/logs/cells${SMOKE:+_smoke}.out   # SMOKE=1: no pause, no load wait (script test, not a timing)
ep() { date -u -d "$(echo "$1" | sed 's/T/ /; s/Z$//')" +%s; }
S=$(ep $1); E=$(ep $2); PLAN=$3
st() { echo "$(date -u +%FT%TZ) $*" >> $ST; }
busy() { read -r _ a b c d e f g h _ < /proc/stat; sleep 5; read -r _ a2 b2 c2 d2 e2 f2 g2 h2 _ < /proc/stat
  awk "BEGIN{t=($a2+$b2+$c2+$d2+$e2+$f2+$g2+$h2)-($a+$b+$c+$d+$e+$f+$g+$h); i=($d2+$e2)-($d+$e); printf \"%.1f\", 64*(t-i)/t}"; }
st "bench armed pid $$ line $1..$2 plan $PLAN"
while [ $(date +%s) -lt $S ]; do [ -e $HOME/fleet/HANDBACK ] && { st "HANDBACK, stop"; exit 3; }; sleep 5; done
PAUSED=""
for c in ${SMOKE:+none} ${SMOKE:-flx-scale-medref flx-hull-ref}; do
  [ "$(docker inspect -f '{{.State.Running}} {{.State.Paused}}' $c 2>/dev/null)" = "true false" ] && docker pause $c > /dev/null && PAUSED="$PAUSED $c"
done
trap 'for c in $PAUSED; do docker unpause $c > /dev/null; done; rm -rf $R; st "resumed:$PAUSED"' EXIT
st "line open, paused:$PAUSED load1 $(cut -d' ' -f1 /proc/loadavg)"
t0=$(date +%s); while [ -z "${SMOKE:-}" ] && [ $(awk '{print ($1 < 8)}' /proc/loadavg) = 0 ] && [ $(($(date +%s) - t0)) -lt 480 ]; do sleep 10; done
st "start load1 $(cut -d' ' -f1 /proc/loadavg) busy $(busy) after $(($(date +%s) - t0)) s"
ps -eo pcpu,nlwp,etime,args --sort=-pcpu | head -12 | cut -c1-160 > $B/logs/top_at_start.txt
cat > $B/cell_inner.sh <<'IN'
source /usr/lib/openfoam/openfoam2412/etc/bashrc
cd /r; K=$1; RK=$2
app=$(foamDictionary -entry application -value c0/system/controlDict)
stamp() { while IFS= read -r l; do case "$l" in "Time = "*|End) echo "$EPOCHREALTIME $l";; esac; done; }
t0=$EPOCHREALTIME
for k in $(seq 0 $((K-1))); do ( cd c$k
  if [ $RK = 1 ]; then taskset -c $k $app 2>&1 | tee log | stamp > stamps
  else mpirun -np $RK --bind-to none bash -c "exec taskset -c \$(( $((k*RK)) + OMPI_COMM_WORLD_RANK )) $app -parallel" 2>&1 | tee log | stamp > stamps; fi ) & done
wait; t1=$EPOCHREALTIME
first=9999999999; last=0; loops=""; steps=""; ok=0
for k in $(seq 0 $((K-1))); do
  a=$(grep -m1 "Time = " c$k/stamps | cut -d' ' -f1); b=$(grep " End$" c$k/stamps | cut -d' ' -f1)
  [ -n "$a" ] && [ -n "$b" ] || { loops="$loops FAIL"; continue; }; ok=$((ok+1))
  loops="$loops $(awk "BEGIN{printf \"%.2f\", $b-$a}")"; steps="$steps $(grep -c "Time = " c$k/stamps)"
  first=$(awk "BEGIN{printf \"%.6f\", ($a<$first)?$a:$first}"); last=$(awk "BEGIN{printf \"%.6f\", ($b>$last)?$b:$last}")
done
echo "app=$app ended=$ok/$K loop_makespan_s=$(awk "BEGIN{printf \"%.2f\", $last-$first}") process_makespan_s=$(awk "BEGIN{printf \"%.2f\", $t1-$t0}") steps=[$(echo $steps | tr ' ' '\n' | sort -n | uniq -c | awk '{printf "%s cases x %s steps ", $1, $2}')] loops_s=[$(echo $loops | tr ' ' '\n' | sort -n | tr '\n' ' ')]"
IN
while read -r case K RK reps est; do
  case "$case" in ""|\#*) continue;; esac
  src=$B/base/$case; [ $RK -gt 1 ] && src=$B/base/${case}_np$RK
  [ -e $src/.ready ] || { st "skip $case $K x $RK: $src not ready"; continue; }
  for rep in $(seq 1 $reps); do
    [ -e $HOME/fleet/HANDBACK ] && { st "HANDBACK, stop"; exit 3; }
    [ $(($(date +%s) + est)) -gt $E ] && { st "skip $case $K x $RK rep $rep: $est s does not fit before the line ends"; continue; }
    rm -rf $R; mkdir -p $R; for k in $(seq 0 $((K-1))); do cp -r $src $R/c$k; done
    b=$(busy); l0=$(cut -d' ' -f1 /proc/loadavg)
    res=$(timeout $((E + 120 - $(date +%s))) docker run --rm --name flx-cpu-cell --entrypoint /bin/bash -u $(id -u):$(id -g) -e HOME=/tmp \
      -v $R:/r -v $B/cell_inner.sh:/cell_inner.sh:ro $IMG /cell_inner.sh $K $RK 2>&1 | tail -1); rc=$?
    echo "CELL $(date -u +%FT%TZ) case=$case cases=$K ranks=$RK rep=$rep load1_before=$l0 busy_before=$b load1_after=$(cut -d' ' -f1 /proc/loadavg) rc=$rc $res" >> $OUT
    [ $rep = 1 ] && { mkdir -p $B/logs/${case}_${K}x$RK; cp $R/c0/log $B/logs/${case}_${K}x$RK/log.c0; cp $R/c0/stamps $B/logs/${case}_${K}x$RK/stamps.c0; }
    docker rm -f flx-cpu-cell > /dev/null 2>&1
  done
done < $PLAN
st "done cells=$(grep -c ^CELL $OUT) load1 $(cut -d' ' -f1 /proc/loadavg)"

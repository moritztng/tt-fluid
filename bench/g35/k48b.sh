#!/bin/bash
# G2(b) strong scaling on .35 tray 2 (UMD 8-15), tree tf_c305 (= c305a9f, same tree as k1/k2 and flx3-galaxy RT-03), motorbike Small.
# After RT03-DONE: lower k4/k8 to disk (/dev/shm is wiped on a yield), find a physical 2x2 among 8-15, then smoke + 3x 800 it each.
set -u
D=~/flx3/flx3-perf-motorbike-tts; T=$D/tf_c305; PY=~/flx3/venv/bin/python; IMG=$D/img
CASE=~/flx3/cases/qb2/small_tt; FORCES=~/flx3/cases/qb2/acc/small_fc_controlDict:forceCoeffsAll
OUT=$D/runs/$1; mkdir -p $OUT $IMG; S=$OUT/summary.txt
log(){ echo "$(date -u +%FT%TZ) $*" >> $S; }
lower(){ # k
  [ -f $IMG/k$1_M.ok ] && return 0
  /usr/bin/time -v env PYTHONPATH=$T PYTHONDONTWRITEBYTECODE=1 timeout 3600 $PY -u $D/lower_only.py run $CASE --arch bh \
    --chips $1 -n 800 --no-check --cache $IMG/k$1_M --out $OUT/lower_k$1.jsonl --json -- --forces $FORCES > $OUT/lower_k$1.json 2> $OUT/lower_k$1.log
  local rc=$?; log "lower k$1 rc=$rc $(grep -h 'Maximum resident' $OUT/lower_k$1.log | tr -s ' \t' ' ')"; [ $rc -eq 0 ] && touch $IMG/k$1_M.ok; return $rc
}
run(){ # name chips k iters tmo
  local name=$1 cs=$2 k=$3 it=$4 tmo=$5
  $PY ~/flx3/galaxy/sample.py $OUT/$name.clk $cs > /dev/null 2>&1 & local ck=$! t0=$(date +%s.%N)
  TT_VISIBLE_DEVICES=$cs TT_BIO_LEASE_CARDS=$cs TT_BIO_LEASE_HOLDER=worker:flx3-perf-motorbike-tts PYTHONPATH=$T PYTHONDONTWRITEBYTECODE=1 \
    timeout -s INT -k 30 $tmo $PY -u -m ttfluid run $CASE --arch bh --chips $k -n $it --no-check --cache $IMG/k${k}_M \
    --out $OUT/$name.jsonl --json -- --forces $FORCES > $OUT/$name.json 2> $OUT/$name.log
  local rc=$?; kill $ck
  local st=$(ls $OUT/${name}_case*_state.npz 2>/dev/null | head -1) dg=-
  [ -n "$st" ] && { dg=$(b2sum -l 64 "$st" | cut -c1-16)
    [ $it -ge 400 ] && $PY $T/bench/cdgrade.py --run "$st:0" > $OUT/$name.grade 2>&1
    $PY - "$st" $OUT/$name.hist.json <<"PYE"
import sys, json, numpy as np
z = np.load(sys.argv[1], allow_pickle=True)
keep = {k: z[k].tolist() for k in z.files if z[k].size < 100000 and any(t in k.lower() for t in ("hist", "cd", "cl", "force", "res"))}
json.dump(keep, open(sys.argv[2], "w"))
PYE
    rm -f "$st"; }
  log "$name chips=$cs k=$k n=$it rc=$rc proc=$(python3 -c "import time;print(round(time.time()-$t0,1))")s state_b2=$dg"
  # a topology-mapping refusal happens before fabric init: nothing to reset
  if [ $rc -ne 0 ] && ! grep -qs "could not fit in the discovered physical topology" $OUT/$name.log; then
    timeout 120 tt-smi -r ${cs//,/ } > $OUT/$name.reset 2>&1; log "$name reset chips $cs rc=$?"
    echo "$(date -u +%FT%TZ) reset ${cs} after $name rc=$rc" >> $D/runs/debug_reads.log; fi
  return $rc
}
log "wait for RT03-DONE"
until grep -qs "RT03-DONE" ~/flx3/galaxy/rt03.status || [ $(date +%s) -gt 1797573600 ]; do sleep 30; done
grep -qs "RT03-DONE" ~/flx3/galaxy/rt03.status || { log "gave up waiting (12-18T06:00Z)"; exit 1; }
log "start sha=$(cat $T/SHA) rt03: $(tail -1 ~/flx3/galaxy/rt03.status) free=$(df -BG --output=avail / | tail -1)"
lower 4 & lower 8 & wait
[ -f $IMG/k4_M.ok ] && [ -f $IMG/k8_M.ok ] || { log "lowering failed"; exit 1; }
log "after lowering free=$(df -BG --output=avail / | tail -1)"
H=$(lsof -t /dev/tenstorrent/* 2>/dev/null | sort -u | wc -l); log "procs holding /dev/tenstorrent (any chip): $H"
timeout 120 tt-smi -r 8 9 10 11 12 13 14 15 > $OUT/pre.reset 2>&1; log "pre reset 8-15 rc=$?"; echo "$(date -u +%FT%TZ) pre reset 8-15 (k48b)" >> $D/runs/debug_reads.log
Q=
for cs in 8,9,12,13 10,11,14,15 8,9,10,11 8,9,14,15 10,11,12,13 12,13,14,15 8,10,12,14 9,11,13,15; do
  run k4_s_${cs//,/} $cs 4 2 1200 && { Q=$cs; break; }
  grep -qs "could not fit" $OUT/k4_s_${cs//,/}.log || { sleep 25; }
done
log "k4 quad: ${Q:-none}"
sleep 25
run k8_s 8,9,10,11,12,13,14,15 8 2 1200
for r in 1 2 3; do
  [ -n "$Q" ] && { sleep 25; run k4_r$r $Q 4 800 1500; }
  sleep 25; run k8_r$r 8,9,10,11,12,13,14,15 8 800 1200
done
log "K48 DONE"

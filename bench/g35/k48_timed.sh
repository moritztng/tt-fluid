#!/bin/bash
# G2(b) strong scaling on .35 tray 2 (UMD 8-15), tree tf_c305 (= tput c305a9f, carries 8c12c66), motorbike Small, user CLI.
# Waits for flx3-galaxy K2BOX-DONE (or NO-RC/BOX-BUSY) and for the CPU lowerings k4_M/k8_M; then smoke + timed 800-it runs.
set -u
D=~/flx3/flx3-perf-motorbike-tts; T=$D/tf_c305; PY=~/flx3/venv/bin/python
CASE=~/flx3/cases/qb2/small_tt; FORCES=~/flx3/cases/qb2/acc/small_fc_controlDict:forceCoeffsAll
OUT=$D/runs/$1; mkdir -p $OUT; S=$OUT/summary.txt
log(){ echo "$(date -u +%FT%TZ) $*" >> $S; }
run(){ # name chips k iters tmo
  local name=$1 cs=$2 k=$3 it=$4 tmo=$5
  $PY ~/flx3/galaxy/sample.py $OUT/$name.clk $cs > /dev/null 2>&1 & local ck=$! t0=$(date +%s.%N)
  TT_VISIBLE_DEVICES=$cs TT_BIO_LEASE_CARDS=$cs TT_BIO_LEASE_HOLDER=worker:flx3-perf-motorbike-tts PYTHONPATH=$T PYTHONDONTWRITEBYTECODE=1 \
    timeout -s INT -k 30 $tmo $PY -u -m ttfluid run $CASE --arch bh --chips $k -n $it --no-check --cache /dev/shm/flx3-tts/k${k}_M \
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
  [ $rc -ne 0 ] && { timeout 120 tt-smi -r ${cs//,/ } > $OUT/$name.reset 2>&1; log "$name reset chips $cs rc=$?"; echo "$(date -u +%FT%TZ) reset ${cs} after $name rc=$rc" >> $D/runs/debug_reads.log; }
  return $rc
}
log "wait for K2BOX end and lowerings"
until { grep -qsE "K2BOX-DONE|NO-RC|BOX-BUSY" ~/flx3/galaxy/k2box.status; } && grep -qs "rc=0" $D/runs/lower_k4_M/summary.txt \
      && grep -qs "rc=0" $D/runs/lower_k8_M/summary.txt || [ $(date +%s) -gt 1797559200 ]; do sleep 30; done
grep -qsE "K2BOX-DONE|NO-RC|BOX-BUSY" ~/flx3/galaxy/k2box.status || { log "gave up waiting (02:00Z)"; exit 1; }
log "start sha=$(cat $T/SHA) k2box: $(tail -1 ~/flx3/galaxy/k2box.status)"
H=$(for c in 8 9 10 11 12 13 14 15; do lsof -t /dev/tenstorrent/* 2>/dev/null; done | sort -u | wc -l); log "procs holding /dev/tenstorrent: $H"
timeout 120 tt-smi -r 8 9 10 11 12 13 14 15 > $OUT/pre.reset 2>&1; log "pre reset 8-15 rc=$?"; echo "$(date -u +%FT%TZ) pre reset 8-15 (k48_timed)" >> $D/runs/debug_reads.log
run k4_s 8,9,10,11 4 2 2400 && run k4_r1 8,9,10,11 4 800 1800
sleep 25
run k8_s 8,9,10,11,12,13,14,15 8 2 2400 && run k8_r1 8,9,10,11,12,13,14,15 8 800 1800
sleep 25
run k4_r2 8,9,10,11 4 800 1800
sleep 25
run k8_r2 8,9,10,11,12,13,14,15 8 800 1800
log "K48 DONE"

#!/bin/bash
# G2(b) grade of record: k4 draws from starts one rounding step apart (U x (1 +- U(1e-7, 2e-7))), restarted from the
# cached k4 images with --state-in, plus a 4th k8 run (k8 repeats already diverge on their own). UMD 8-15, tree tf_c305.
set -u
D=~/flx3/flx3-perf-motorbike-tts; T=$D/tf_c305; PY=~/flx3/venv/bin/python; IMG=$D/img
CASE=~/flx3/cases/qb2/small_tt; FORCES=~/flx3/cases/qb2/acc/small_fc_controlDict:forceCoeffsAll
OUT=$D/runs/$1; mkdir -p $OUT; S=$OUT/summary.txt
log(){ echo "$(date -u +%FT%TZ) $*" >> $S; }
run(){ # name chips k iters tmo [state-in]
  local name=$1 cs=$2 k=$3 it=$4 tmo=$5 si=${6:-} extra=()
  [ -n "$si" ] && extra=(--state-in "$si")
  $PY ~/flx3/galaxy/sample.py $OUT/$name.clk $cs > /dev/null 2>&1 & local ck=$! t0=$(date +%s.%N)
  TT_VISIBLE_DEVICES=$cs TT_BIO_LEASE_CARDS=$cs TT_BIO_LEASE_HOLDER=worker:flx3-perf-motorbike-tts PYTHONPATH=$T PYTHONDONTWRITEBYTECODE=1 \
    timeout -s INT -k 30 $tmo $PY -u $D/cli_draw.py run $CASE --arch bh --chips $k -n $it --no-check --cache $IMG/k${k}_M \
    --out $OUT/$name.jsonl --json -- --forces $FORCES "${extra[@]}" > $OUT/$name.json 2> $OUT/$name.log
  local rc=$?; kill $ck
  local st=$(ls $OUT/${name}_case*_state.npz 2>/dev/null | head -1) dg=-
  [ -n "$st" ] && { dg=$(b2sum -l 64 "$st" | cut -c1-16)
    $PY -c "import json,sys,numpy as np; json.dump(json.loads(str(np.load(sys.argv[1])['hist'])), open(sys.argv[2],'w'))" "$st" $OUT/$name.h.json
    [ $it -ge 400 ] && { $PY $T/bench/cdgrade.py --run $OUT/$name.h.json:0 > $OUT/$name.grade 2>&1; rm -f "$st"; }; }
  log "$name chips=$cs k=$k n=$it rc=$rc proc=$(python3 -c "import time;print(round(time.time()-$t0,1))")s state_b2=$dg si=${si:-none}"
  if [ $rc -ne 0 ] && ! grep -qs "could not fit in the discovered physical topology" $OUT/$name.log; then
    timeout 120 tt-smi -r ${cs//,/ } > $OUT/$name.reset 2>&1; log "$name reset chips $cs rc=$?"; fi
  return $rc
}
Q=8,9,12,13; A=8,9,10,11,12,13,14,15
log "start sha=$(cat $T/SHA) free=$(df -BG --output=avail / | tail -1) holders=$(lsof /dev/tenstorrent/* 2>/dev/null | wc -l)"
run k4_n0 $Q 4 0 300 || { log "n=0 failed, stop"; exit 1; }
S0=$(ls $OUT/k4_n0_case*_state.npz | head -1)
$PY $D/perturb.py "$S0" $OUT/start >> $S 2>&1 || { log "perturb failed"; exit 1; }
run k4_d0 $Q 4 800 600 $OUT/start_d0.npz      # control: an exact restart must reproduce dcdd528501df0e7e
for d in 1 2 3; do run k4_d$d $Q 4 800 600 $OUT/start_d$d.npz; done
run k8_r4 $A 8 800 600
R=$OUT; G=$D/runs/k48b_1217T2015
$PY $T/bench/cdgrade.py --run $G/k4_r1.h.json:0 --pool $R/k4_d1.h.json:0 --pool $R/k4_d2.h.json:0 --pool $R/k4_d3.h.json:0 --draws > $R/k4_pool.grade 2>&1
$PY $T/bench/cdgrade.py --run $G/k8_r1.h.json:0 --pool $G/k8_r2.h.json:0 --pool $G/k8_r3.h.json:0 --pool $R/k8_r4.h.json:0 --draws > $R/k8_pool.grade 2>&1
log "k4 $(tail -1 $R/k4_pool.grade)"; log "k8 $(tail -1 $R/k8_pool.grade)"; log "DRAWS DONE"

#!/bin/bash
# CPU-only lowering of motorbike Small for k chips on tree tf_c305 (c305a9f) into /dev/shm/flx3-tts/k${k}_M. No device open.
k=$1; D=~/flx3/flx3-perf-motorbike-tts; OUT=$D/runs/lower_k${k}_M; mkdir -p $OUT
CASE=~/flx3/cases/qb2/small_tt; FORCES=~/flx3/cases/qb2/acc/small_fc_controlDict:forceCoeffsAll
echo "$(date -u +%FT%TZ) start k=$k" >> $OUT/summary.txt
/usr/bin/time -v env PYTHONPATH=$D/tf_c305 PYTHONDONTWRITEBYTECODE=1 TT_VISIBLE_DEVICES=$2 timeout 3600 ~/flx3/venv/bin/python -u $D/lower_only.py run $CASE --arch bh \
  --chips $k -n 800 --no-check --cache /dev/shm/flx3-tts/k${k}_M --out $OUT/x.jsonl --json -- --forces $FORCES > $OUT/run.json 2> $OUT/run.log
echo "$(date -u +%FT%TZ) rc=$? $(grep -h "Maximum resident" $OUT/run.log)" >> $OUT/summary.txt

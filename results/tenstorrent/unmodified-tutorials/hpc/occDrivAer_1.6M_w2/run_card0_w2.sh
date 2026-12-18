#!/usr/bin/env bash
# flx3-cover Pass 12 window, qb1 card 0 (TT_VISIBLE_DEVICES=0 = /dev/tenstorrent/1, PCI 0000:01:00.0, p150a), sha in repo/.sha
# 1) buoyantCavity 1M as shipped: -n 1000 = controlDict endTime/deltaT, residualControl may stop it earlier
# 2) occDrivAer 1.6M halo-abort bisect (8c12 run: brisc reason 7 = halo credit wait, ncrisc 16 = halo data, 22 = table token)
set -uo pipefail
B=/home/ttuser/flx/flx3-cover; PY=/home/ttuser/bcx_e2e_venv/bin/python
export PYTHONPATH=$B/repo TT_VISIBLE_DEVICES=0
C=/dev/shm/flx3-cover-cache; IMG=$C/images-7fd06b8988ee469fa5129866; NODE=1; CLK="/sys/class/tenstorrent/tenstorrent!$NODE/tt_aiclk"
START=1797508333; END=1797511333; R=$B/hpc_runs_w2; mkdir -p $R
now() { date +%s; }
echo "=== W2 SCRIPT $(date -u +%FT%TZ) sha=$(cat $B/repo/.sha) waiting for $START ==="
while [ $(now) -lt $START ]; do sleep 20; done
holder() { for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "/dev/tenstorrent/$NODE\$" && echo ${p#/proc/}; done; }
while :; do
  h=$(holder); a=$(python3 ~/spd/feed/book.py active 0 2>&1)
  [ -z "$h" ] && echo "$a" | grep -q flx3-cover && break
  echo "card 0 busy or not ours: holders=[$h] active=[$a] $(date -u +%T)"
  [ $(now) -gt $((START+900)) ] && { echo "ABORT: card 0 not free 15 min into window"; exit 2; }
  sleep 20
done
OCC=(case 3 --case $B/hpc/occDrivAer_1.6M --arch bh --mesh 1,1 --runs 1 --layout rcb --wplace 3 --tabstream --lsched --sliced --fuse --cse 4 --gbatch 1 --hlate 1 --tsort 1 --l1 auto --lsplit 1 --span 3 --span-homes 1 --pseg 4 --dedup 2 --tdefer 1 --deadpass 1 --kfold 1 --gcache -1 --page 32 --nwin 2560 --order boxu --usolve auto --ucad 4 --uomega 1.0 --tsolve mr --reuse-gu 1 --amg --amg-kind matched --amg-stack --amg-shape auto --workers 8 --forces forceCoeffsAll --noemu)
one() { local name=$1 need=$2 tmo=$3; shift 3; local d=$R/$name
  [ $(( $(now) + need )) -gt $END ] && { echo "SKIP $name (needs ${need}s, window ends $END)"; return; }
  rm -rf $d; mkdir -p $d; echo "--- CASE $name $(date -u +%T) ---"
  ( while :; do cat "$CLK" >> "$d/aiclk.txt" 2>/dev/null; sleep 0.25; done ) & local cp=$!
  local t0=$(date +%s.%N); (cd $d && timeout $tmo "$@" > $d/run.log 2>&1); local rc=$?; local t1=$(date +%s.%N); kill $cp; wait $cp 2>/dev/null
  echo "RESULT $name rc=$rc wall=$(awk "BEGIN{printf \"%.3f\",$t1-$t0}")s aiclk=$(sort -n $d/aiclk.txt | uniq -c | tr -s ' \n' ' ')"
  grep -o '"rows": [0-9]*\|"abort": {"cores": [0-9]*, "brisc": [^]]*\]\]*, "ncrisc": [^]]*\]\]*' $d/run.log | head -3
  grep -E '^ttfluid run|hardware:|residuals:' $d/run.log | head -3; }
one buoy1m_1000 900 900 $PY -m ttfluid run $B/hpc/buoyantCavity_1M -n 1000 --profile dram-amg --chips 1 --no-check --cache $C --out $R/buoy1m_1000/res.jsonl --write $R/buoy1m_1000/out
one occ_stop1 120 120 $PY -m ttfluid.device.run_mesh "${OCC[@]}" --from-images $IMG --stop 1 --out $R/occ_stop1/res.jsonl
one occ_stop2 120 120 $PY -m ttfluid.device.run_mesh "${OCC[@]}" --from-images $IMG --stop 2 --out $R/occ_stop2/res.jsonl
one occ_stop3 120 120 $PY -m ttfluid.device.run_mesh "${OCC[@]}" --from-images $IMG --stop 3 --out $R/occ_stop3/res.jsonl
one occ_limit 150 150 $PY -m ttfluid.device.run_mesh "${OCC[@]}" --from-images $IMG --limit 4000000000 --out $R/occ_limit/res.jsonl
one occ_fresh 600 600 $PY -m ttfluid run $B/hpc/occDrivAer_1.6M -n 3 --profile dram-amg --chips 1 --no-check --no-cache --out $R/occ_fresh/res.jsonl
one occ_hlate0 600 600 $PY -m ttfluid run $B/hpc/occDrivAer_1.6M -n 3 --profile dram-amg --chips 1 --no-check --no-cache --hlate 0 --out $R/occ_hlate0/res.jsonl
one occ_gcache0 600 600 $PY -m ttfluid run $B/hpc/occDrivAer_1.6M -n 3 --profile dram-amg --chips 1 --no-check --no-cache --gcache 0 --out $R/occ_gcache0/res.jsonl
python3 ~/spd/feed/book.py rm flx3-cover
echo "=== W2 END $(date -u +%FT%TZ) ==="

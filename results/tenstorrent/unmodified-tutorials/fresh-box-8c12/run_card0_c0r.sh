#!/usr/bin/env bash
# flx3-cover pass 16: card 0 (node 1) rerun after the 14:54-15:14Z hangs (fresh-box pitzDaily and buoy1m_4000 both stuck at
# "waiting for the device", back to back). Canary first (stock cavity, 20 steps); on a hang one bounded tt-smi reset of
# /dev/tenstorrent/1 under our flock + booking, canary again. Then fresh-box phase B rerun (README command), buoy1m_4000
# (1500 s cap), occ_diag 1 chip (abort PCs; the 14:59Z attempt died on a missing TT_VISIBLE_DEVICES).
set -uo pipefail
B=/home/ttuser/flx/flx3-cover; PY=/home/ttuser/bcx_e2e_venv/bin/python; C=/dev/shm/flx3-cover-cache; NODE=1
CLK="/sys/class/tenstorrent/tenstorrent!$NODE/tt_aiclk"; R=$B/hpc_runs_c0r; mkdir -p $R
F=$B/fresh_box_egl; W=$F/box; T=$F/transcript_phaseB2.log; O=flx3-cover-c0
NOTE="flx3-cover: card 0 canary + fresh-box pitzDaily + buoyantCavity 1M 4000 it + occDrivAer abort PCs"
now() { date +%s; }
END() { awk -v o=$O '$3==o{print $2}' ~/spd/feed/windows.tsv | tail -1; }
holder() { for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "/dev/tenstorrent/$NODE\$" && echo ${p#/proc/}; done; }
echo "=== C0R SCRIPT $(date -u +%FT%TZ) ==="
python3 ~/spd/feed/book.py add $O 0 3000 --note "$NOTE"
exec 7>~/spd_qb1_card0.lock
while :; do
  e=$(END); [ -z "$e" ] && { echo "ABORT: booking gone"; exit 2; }; [ $(now) -gt $e ] && { echo "ABORT: window over"; exit 2; }
  h=$(holder); a=$(python3 ~/spd/feed/book.py active 0 2>&1)
  [ -z "$h" ] && echo "$a" | grep -q $O && flock -n 7 && break
  python3 ~/spd/feed/book.py add $O 0 3000 --note "$NOTE" >/dev/null 2>&1
  echo "card 0 not ours/free: holders=[$h] active=[$a] $(date -u +%T)"; sleep 30
done
echo "CARD 0 ours $(date -u +%T)Z, window end $(date -u -d @$(END) +%T)Z"
one() { local name=$1 tmo=$2; shift 2; local d=$R/$name
  [ -n "$(holder)" ] && { echo "SKIP $name: node held by $(holder)"; return 8; }
  [ $(( $(now) + tmo )) -gt $(END) ] && { echo "SKIP $name (needs ${tmo}s)"; return 9; }
  rm -rf $d; mkdir -p $d; echo "--- CASE $name $(date -u +%T) ---"
  ( while :; do cat "$CLK" >> $d/aiclk.txt 2>/dev/null; sleep 0.25; done ) & local cp=$!
  local t0=$(date +%s.%N); (cd $d && TT_VISIBLE_DEVICES=0 timeout $tmo "$@" > $d/run.log 2>&1); local rc=$?; local t1=$(date +%s.%N); kill $cp; wait $cp 2>/dev/null
  echo "RESULT $name rc=$rc wall=$(awk "BEGIN{printf \"%.3f\",$t1-$t0}")s aiclk=$(sort -n $d/aiclk.txt | uniq -c | tr -s " \n" " ")"
  grep -aE "device=|ttfluid run \[|residual|verdict" $d/run.log | tail -3 | cut -c1-300; return $rc; }
canary() { rm -rf $R/stock_cavity; cp -r $B/stock/cavity $R/stock_cavity
  PYTHONPATH=$B/repo one $1 240 $PY -m ttfluid run $R/stock_cavity -n 20 --chips 1 --no-check --write $R/$1/out; }
if ! canary canary1; then
  echo "canary1 failed: one bounded reset of /dev/tenstorrent/$NODE (card 0, our flock + booking)"
  for i in $(seq 30); do fuser /dev/tenstorrent/$NODE >/dev/null 2>&1 || break; sleep 2; done
  c=/sys/class/tenstorrent/tenstorrent!$NODE; echo "before aiclk=$(cat $c/tt_aiclk) hb=$(cat $c/tt_heartbeat)"
  timeout 180 $HOME/.local/bin/tt-smi -r /dev/tenstorrent/$NODE; echo "reset rc=$? $(date -u +%T)"
  sleep 5; h1=$(cat $c/tt_heartbeat); sleep 5; echo "after aiclk=$(cat $c/tt_aiclk) hb $h1 -> $(cat $c/tt_heartbeat)"
  canary canary2 || { echo "ABORT: card 0 still fails after reset"; flock -u 7; python3 ~/spd/feed/book.py rm $O; exit 3; }
fi
# fresh-box phase B rerun, same box (phase A host steps 185.73 s in transcript.log)
TOT=185.73; rm -rf $W/out/pitzDaily
echo "PHASE B rerun $(date -u +%FT%TZ) on card 0 after the 14:54Z phase B hung at 'waiting for the device' (see logs/run_card0_c0r.log canary). Phase A steps total 185.73 s (transcript.log)." > $T
step() { local name=$1; shift; echo "=== STEP $name ($(date -u +%T)Z) \$ $*" >>$T; local t0=$(date +%s.%N); ( cd $W && eval "$@" ) >>$T 2>&1; local rc=$?; local dt=$(awk "BEGIN{printf \"%.2f\",$(date +%s.%N)-$t0}"); TOT=$(awk "BEGIN{printf \"%.2f\",$TOT+$dt}"); echo "--- $name rc=$rc elapsed ${dt}s (steps total ${TOT}s) ---" >>$T; return $rc; }
( while :; do cat "$CLK" >> $F/aiclk_b2.txt 2>/dev/null; sleep 0.25; done ) & CP=$!
step run ". .venv/bin/activate && TT_VISIBLE_DEVICES=0 timeout 600 ttfluid run pitzDaily -n 300 --chips 1 --write out/pitzDaily"
kill $CP
step paraview_open "timeout 300 ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64/bin/pvbatch $F/render.py out/pitzDaily/pitzDaily.foam $F/pitzDaily_U.png"
echo "FRESH_BOX_TOTAL ${TOT}s (sum of steps, card wait excluded) aiclk=$(sort -n $F/aiclk_b2.txt | uniq -c | tr -s " \n" " ")" >>$T
tail -1 $T
PYTHONPATH=$B/repo one buoy1m_4000 1500 $PY -m ttfluid run $B/hpc/buoyantCavity_1M -n 4000 --profile dram-amg --chips 1 --no-check --cache $C --out $R/buoy1m_4000/res.jsonl --write $R/buoy1m_4000/out
IMG=$C/images-7fd06b8988ee469fa5129866
OCC=(case 3 --case $B/hpc/occDrivAer_1.6M --arch bh --mesh 1,1 --runs 1 --layout rcb --wplace 3 --tabstream --lsched --sliced --fuse --cse 4 --gbatch 1 --hlate 1 --tsort 1 --l1 auto --lsplit 1 --span 3 --span-homes 1 --pseg 4 --dedup 2 --tdefer 1 --deadpass 1 --kfold 1 --gcache -1 --page 32 --nwin 2560 --order boxu --usolve auto --ucad 4 --uomega 1.0 --tsolve mr --reuse-gu 1 --amg --amg-kind matched --amg-stack --amg-shape auto --workers 8 --forces forceCoeffsAll --noemu)
[ -d $IMG ] && PYTHONPATH=$B/repo_diag one occ_diag 300 $PY -m ttfluid.device.run_mesh "${OCC[@]}" --from-images $IMG --out $R/occ_diag/res.jsonl
python3 -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1]) if l.strip()][-1]; print(json.dumps(r.get('abort')))" $R/occ_diag/res.jsonl 2>&1 | cut -c1-4000
flock -u 7; python3 ~/spd/feed/book.py rm $O; echo "=== C0R END $(date -u +%FT%TZ) ==="

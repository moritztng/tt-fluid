#!/usr/bin/env bash
# flx3-cover pass 17: fresh-box path again on fa4d4be (run checks 3 emulated iterations, not 300; RT-31).
# Empty dir, README install, stock OpenFOAM v2412 pitzDaily, README default `ttfluid run` (with the check), ParaView
# 5.13.3 EGL render. Phase A host-only now; phase B on qb1 card 0 (TT_VISIBLE_DEVICES=0 = /dev/tenstorrent/1),
# booking flx3-cover-fb4, canary-free (the run itself is 20 s of chip work; a hang ends at the 600 s timeout).
set -uo pipefail
SHA=fa4d4be; F=/home/ttuser/flx/flx3-cover/fresh_box_fa4; W=$F/box; T=$F/transcript.log; NODE=1; O=flx3-cover-fb4
mkdir -p $F; export PIP_NO_CACHE_DIR=1 TT_VISIBLE_DEVICES=0
TOT=0
step() { local name=$1; shift; echo "=== STEP $name ($(date -u +%T)Z) \$ $*" >>$T; local t0=$(date +%s.%N); ( cd $W && eval "$@" ) >>$T 2>&1; local rc=$?; local dt=$(awk "BEGIN{printf \"%.2f\",$(date +%s.%N)-$t0}"); TOT=$(awk "BEGIN{printf \"%.2f\",$TOT+$dt}"); echo "--- $name rc=$rc elapsed ${dt}s (steps total ${TOT}s) ---" >>$T; return $rc; }
rm -rf $W; mkdir -p $W; : > $T; cp /home/ttuser/flx/flx3-cover/fresh_box_egl/render.py $F/render.py
echo "FRESH BOX $(hostname) $(date -u +%FT%TZ) empty dir, no pip cache, python $(python3 --version)" >>$T
step clone "git clone -q https://github.com/moritztng/tt-fluid.git && git -C tt-fluid checkout -q $SHA && git -C tt-fluid log --oneline -1" || exit 1
step venv "python3 -m venv .venv" || exit 1
step torch ". .venv/bin/activate && pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu" || exit 1
step install ". .venv/bin/activate && cd tt-fluid && pip install -q -e \".[tenstorrent]\" && pip list 2>/dev/null | grep -iE \"^(ttnn|tt-fluid|numpy|scipy|torch) \"" || exit 1
step paraview "curl -sSL https://www.paraview.org/files/v5.13/ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64.tar.gz | tar xz && ls -d ParaView-5.13.3*" || exit 1
step copy_tutorial "cp -r /home/ttuser/flx/flx3-cover/stock/pitzDaily pitzDaily && ls pitzDaily" || exit 1
step doctor ". .venv/bin/activate && ttfluid doctor"
step validate ". .venv/bin/activate && ttfluid validate pitzDaily" || exit 1
echo "PHASE A DONE steps_total=${TOT}s $(date -u +%T)Z" >>$T
B=~/spd/feed/book.py; python3 $B add $O 0 900 --note "flx3-cover: fresh-box pitzDaily README path on $SHA" >>$T 2>&1
exec 7>~/spd_qb1_card0.lock
END() { awk -v o=$O '$3==o{print $2}' ~/spd/feed/windows.tsv | tail -1; }
holder() { for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "/dev/tenstorrent/$NODE\$" && echo ${p#/proc/}; done; }
while :; do e=$(END); [ -z "$e" ] && { echo "PHASE B ABORT: booking gone $(date -u +%T)" >>$T; exit 2; }
  [ -z "$(holder)" ] && python3 $B active 0 2>&1 | grep -q $O && flock -n 7 && break
  s=$(awk -v o=$O '$3==o{print $1}' ~/spd/feed/windows.tsv | tail -1); [ $s -gt $(( $(date +%s) + 60 )) ] && python3 $B add $O 0 900 --note "flx3-cover: fresh-box pitzDaily README path on $SHA" >/dev/null 2>&1
  sleep 30; done
echo "PHASE B card: $(python3 $B active 0) $(date -u +%T)Z" >>$T
( while :; do cat "/sys/class/tenstorrent/tenstorrent!$NODE/tt_aiclk" >> $F/aiclk.txt 2>/dev/null; sleep 0.25; done ) & CP=$!
step run ". .venv/bin/activate && timeout 600 ttfluid run pitzDaily -n 300 --chips 1 --write out/pitzDaily"
kill $CP; flock -u 7; python3 $B rm $O
step paraview_open "timeout 300 ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64/bin/pvbatch $F/render.py out/pitzDaily/pitzDaily.foam $F/pitzDaily_U.png"
echo "FRESH_BOX_TOTAL ${TOT}s (sum of steps, card wait excluded) aiclk=$(sort -n $F/aiclk.txt | uniq -c | tr -s ' \n' ' ')" >>$T

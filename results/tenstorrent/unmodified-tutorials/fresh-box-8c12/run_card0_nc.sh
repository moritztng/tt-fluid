#!/usr/bin/env bash
# flx3-cover pass 16: after run_card0_c0r.sh, time the README `--no-check` fresh-box path (skips the CPU emulator check)
# in the same fresh box, card 0, own booking. Appends to transcript_phaseB2.log as a separate, labelled total.
set -uo pipefail
B=/home/ttuser/flx/flx3-cover; F=$B/fresh_box_egl; W=$F/box; T=$F/transcript_phaseB2.log; NODE=1; O=flx3-cover-nc
CLK="/sys/class/tenstorrent/tenstorrent!$NODE/tt_aiclk"
while pgrep -f run_card0_c0r.sh >/dev/null; do sleep 15; done
python3 ~/spd/feed/book.py add $O 0 900 --note "flx3-cover: fresh-box pitzDaily --no-check timing"
exec 7>~/spd_qb1_card0.lock
END() { awk -v o=$O '$3==o{print $2}' ~/spd/feed/windows.tsv | tail -1; }
holder() { for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "/dev/tenstorrent/$NODE\$" && echo ${p#/proc/}; done; }
while :; do e=$(END); [ -z "$e" ] || [ $(date +%s) -gt $e ] && { echo "ABORT: no window"; exit 2; }
  [ -z "$(holder)" ] && python3 ~/spd/feed/book.py active 0 2>&1 | grep -q $O && flock -n 7 && break; sleep 20; done
TOT=185.73; rm -rf $W/out/pitzDaily_nc
echo "=== NO-CHECK PATH $(date -u +%FT%TZ): README line 53 variant, same box; phase A steps 185.73 s" >>$T
step() { local name=$1; shift; echo "=== STEP $name ($(date -u +%T)Z) \$ $*" >>$T; local t0=$(date +%s.%N); ( cd $W && eval "$@" ) >>$T 2>&1; local rc=$?; local dt=$(awk "BEGIN{printf \"%.2f\",$(date +%s.%N)-$t0}"); TOT=$(awk "BEGIN{printf \"%.2f\",$TOT+$dt}"); echo "--- $name rc=$rc elapsed ${dt}s (steps total ${TOT}s) ---" >>$T; return $rc; }
( while :; do cat "$CLK" >> $F/aiclk_nc.txt 2>/dev/null; sleep 0.25; done ) & CP=$!
step run_nocheck ". .venv/bin/activate && TT_VISIBLE_DEVICES=0 timeout 600 ttfluid run pitzDaily -n 300 --chips 1 --no-check --write out/pitzDaily_nc"
kill $CP
step paraview_open_nc "timeout 300 ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64/bin/pvbatch $F/render.py out/pitzDaily_nc/pitzDaily.foam $F/pitzDaily_U_nc.png"
echo "FRESH_BOX_TOTAL_NOCHECK ${TOT}s (sum of steps, card wait excluded) aiclk=$(sort -n $F/aiclk_nc.txt | uniq -c | tr -s " \n" " ")" >>$T
flock -u 7; python3 ~/spd/feed/book.py rm $O; tail -1 $T

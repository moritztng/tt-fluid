#!/usr/bin/env bash
# Fresh-box path, second take: empty dir, README install, stock OpenFOAM v2412 pitzDaily, ParaView 5.13.3 EGL build
# (the osmesa build segfaults in glewInit against stock Mesa, see logs/pv_alt.log). Phase A host-only, phase B on qb1
# card 0 (TT_VISIBLE_DEVICES=0 = /dev/tenstorrent/1) in booking flx3-cover-fb 12:42-12:57Z.
set -uo pipefail
F=/home/ttuser/flx/flx3-cover/fresh_box_egl; W=$F/box; T=$F/transcript.log; mkdir -p $F
export PIP_NO_CACHE_DIR=1 TT_VISIBLE_DEVICES=0
START=1797511333; END=1797512233; NODE=1
TOT=0
step() { local name=$1; shift; echo "=== STEP $name ($(date -u +%T)Z) \$ $*" >>$T; local t0=$(date +%s.%N); ( cd $W && eval "$@" ) >>$T 2>&1; local rc=$?; local dt=$(awk "BEGIN{printf \"%.2f\",$(date +%s.%N)-$t0}"); TOT=$(awk "BEGIN{printf \"%.2f\",$TOT+$dt}"); echo "--- $name rc=$rc elapsed ${dt}s (steps total ${TOT}s) ---" >>$T; return $rc; }
rm -rf $W; mkdir -p $W; : > $T
cat > $F/render.py <<'PY'
import sys
from paraview.simple import OpenFOAMReader, GetActiveViewOrCreate, Show, ColorBy, ResetCamera, SaveScreenshot, servermanager
r = OpenFOAMReader(FileName=sys.argv[1])
r.MeshRegions = ["internalMesh"]
r.UpdatePipelineInformation()
t = list(r.TimestepValues) if r.TimestepValues else [0.0]
r.UpdatePipeline(t[-1])
blk = servermanager.Fetch(r).GetBlock(0)
print("PARAVIEW times=%s cells=%d U|max|=%.4f" % (t, blk.GetNumberOfCells(), blk.GetCellData().GetArray("U").GetMaxNorm()))
v = GetActiveViewOrCreate("RenderView")
v.ViewTime = t[-1]
s = Show(r, v)
ColorBy(s, ("CELLS", "U", "Magnitude"))
s.RescaleTransferFunctionToDataRange(True)
ResetCamera()
SaveScreenshot(sys.argv[2], v, ImageResolution=[1600, 500])
print("PARAVIEW wrote", sys.argv[2])
PY
echo "FRESH BOX $(hostname) $(date -u +%FT%TZ) empty dir, no pip cache, python $(python3 --version)" >>$T
step clone "git clone -q https://github.com/moritztng/tt-fluid.git && git -C tt-fluid checkout -q 8c12c66 && git -C tt-fluid log --oneline -1" || exit 1
step venv "python3 -m venv .venv" || exit 1
step torch ". .venv/bin/activate && pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu" || exit 1
step install ". .venv/bin/activate && cd tt-fluid && pip install -q -e \".[tenstorrent]\" && pip list 2>/dev/null | grep -iE \"^(ttnn|tt-fluid|numpy|scipy|torch) \"" || exit 1
step paraview "curl -sSL https://www.paraview.org/files/v5.13/ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64.tar.gz | tar xz && ls -d ParaView-5.13.3*" || exit 1
step copy_tutorial "cp -r /home/ttuser/flx/flx3-cover/stock/pitzDaily pitzDaily && ls pitzDaily" || exit 1
step doctor ". .venv/bin/activate && ttfluid doctor"
step validate ". .venv/bin/activate && ttfluid validate pitzDaily" || exit 1
echo "PHASE A DONE steps_total=${TOT}s $(date -u +%T)Z" >>$T
while [ $(date +%s) -lt $START ] || pgrep -f "bash run_card0_w2.sh" >/dev/null; do sleep 15; done
holder() { for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "/dev/tenstorrent/$NODE\$" && echo ${p#/proc/}; done; }
while :; do
  h=$(holder); a=$(python3 ~/spd/feed/book.py active 0 2>&1)
  [ -z "$h" ] && echo "$a" | grep -q flx3-cover-fb && break
  [ $(( $(date +%s) + 420 )) -gt $END ] && { echo "PHASE B SKIPPED: card 0 not ours/free with 7 min left (holders=[$h] active=[$a])" >>$T; exit 2; }
  sleep 15
done
echo "PHASE B card: $(python3 ~/spd/feed/book.py active 0) $(date -u +%T)Z" >>$T
( while :; do cat "/sys/class/tenstorrent/tenstorrent!$NODE/tt_aiclk" >> $F/aiclk.txt 2>/dev/null; sleep 0.25; done ) & CP=$!
step run ". .venv/bin/activate && timeout 600 ttfluid run pitzDaily -n 300 --chips 1 --write out/pitzDaily"
kill $CP
step paraview_open "timeout 300 ParaView-5.13.3-egl-MPI-Linux-Python3.10-x86_64/bin/pvbatch $F/render.py out/pitzDaily/pitzDaily.foam $F/pitzDaily_U.png"
echo "FRESH_BOX_TOTAL ${TOT}s (sum of steps, card wait excluded) aiclk=$(sort -n $F/aiclk.txt | uniq -c | tr -s ' \n' ' ')" >>$T
python3 ~/spd/feed/book.py rm flx3-cover-fb

#!/bin/bash
# FLX-README-2: QuietBox 2 matched-wall measurement of HPC_motorbike Small (800 it, potentialFoam start), tt-fluid origin/main.
# Step 0 state_order; Step 1 cold lowering k=2 on the host (timed, no card); Step 2 book chips 0,1 and run 3 reps of one case
# on board A with the final ASCII write (process wall = image load + 800 it + write); Step 3 if cardblock-qb2-3 is gone,
# book 0-3 and run 3 reps of two cases at once (one per board) with write. Digests compared with Galaxy k2main eb5e333e2dc20b48.
set -u
D=~/flx/readme2; TM=$D/tf; PY=~/flx/sol/venv/bin/python; OWN=fleet-flx-readme-principles; BK=~/spd/feed/book.py
CASE=~/flx/sol/case/small_tt; FORCES=~/flx/sol/case/small_fc_controlDict:forceCoeffsAll
PF_SRC=~/flx/sol/case/st_small_pf_k4_n.npz; PF_DIR=$D/st_small_pf_dir.npz; CACHE=$D/img_k2; W=$D/write
S=$D/chain.status; log(){ echo "$(date -u +%FT%TZ) $*" >> $S; }
export PYTHONDONTWRITEBYTECODE=1
log "START sha=$(cat $TM/SHA) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_gb=$(free -g | awk '/Mem/{print $7}')"
log "case_dict_md5s $(md5sum $CASE/system/fvSchemes $CASE/system/fvSolution $CASE/system/controlDict | awk '{n=split($2,a,"/"); printf "%s=%s ", a[n], $1}') pf_src_md5=$(md5sum $PF_SRC | cut -c1-32)"
if [ ! -f $PF_DIR ]; then
  PYTHONPATH=$TM $PY -m ttfluid.lower.state_order $CASE $PF_SRC $PF_DIR --to dir > $D/state_order.log 2>&1 || { log "ABORT state_order"; exit 3; }
fi
log "STEP0 pf_dir_md5=$(md5sum $PF_DIR | cut -c1-32)"
if [ ! -f $CACHE/.ok ]; then
  rm -rf $CACHE; mkdir -p $CACHE
  log "STEP1 cold lowering start load=$(cut -d' ' -f1 /proc/loadavg)"
  /usr/bin/time -v -o $D/lower_k2.time env PYTHONPATH=$TM $PY -u $TM/bench/g35/lower_only.py run $CASE --arch bh --chips 2 -n 800 \
      --no-check --cache $CACHE --out $D/lower_k2.jsonl --json -- --forces $FORCES > $D/lower_k2.json 2> $D/lower_k2.err \
      || { log "ABORT lowering rc=$?"; exit 4; }
  touch $CACHE/.ok
  log "STEP1 cold lowering done wall=$(grep 'Elapsed (wall' $D/lower_k2.time | awk '{print $NF}') maxrss_kb=$(grep 'Maximum resident' $D/lower_k2.time | awk '{print $NF}') load=$(cut -d' ' -f1 /proc/loadavg)"
fi
book_wait(){ # $1 cards csv, $2 seconds; re-run add every 60 s until the window has started and no one else holds the cards
  local cards=$1 secs=$2 t_end=$(( $(date +%s) + 20*3600 ))
  while [ $(date +%s) -lt $t_end ]; do
    out=$(python3 $BK add $OWN $cards $secs --note "FLX-README-2 QuietBox 2 matched wall" 2>&1); rc=$?
    [ $rc = 3 ] && { log "BOOK refused cards=$cards ($out)"; return 3; }
    st=$(echo "$out" | awk '{print $1}')
    busy=""; for c in ${cards//,/ }; do python3 $BK active $c --except $OWN >/dev/null 2>&1 && busy="$busy $c"; done
    if [[ "$st" =~ ^[0-9]+$ ]] && [ "$st" -le "$(date +%s)" ] && [ -z "$busy" ]; then log "BOOK ok cards=$cards window=$out"; return 0; fi
    sleep 60
  done
  log "BOOK timeout cards=$cards"; return 4
}
digest(){ # state npz digests + written field sizes for one rep dir
  for f in "$1"/*_state.npz; do [ -f "$f" ] || continue
    $PY -c "import sys,hashlib,numpy as np; z=np.load(sys.argv[1]); h=hashlib.sha256()
for k in sorted(z.files):
    a=z[k]; h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(np.ascontiguousarray(a).tobytes())
print('state', sys.argv[1].split('/')[-1], h.hexdigest()[:16])" "$f"; echo "file_md5 $(md5sum "$f")"; rm -f "$f"; done
}
run_reps(){ # $1 tag, $2 groups
  local tag=$1 groups=$2
  bash $TM/bench/galaxy/run_galaxy_k2.sh --case $CASE --state-in $PF_DIR --forces $FORCES --cache $CACHE --out $D/$tag \
    --write-dir $W/$tag --chips 2 --groups "$groups" --reps 3 --python $PY > $D/$tag.driver.log 2>&1
  log "$tag driver rc=$?"
  for r in 1 2 3; do
    digest $D/$tag/r$r >> $D/$tag/r$r/summary.txt
    du -sm $W/$tag/r$r/* 2>/dev/null | sed 's/^/write_mb /' >> $D/$tag/r$r/summary.txt
    find $W/$tag/r$r -type f -path '*/800/*' | sort | xargs md5sum 2>/dev/null | sed 's/^/field /' >> $D/$tag/r$r/fields.md5
    log "$tag r$r $(grep -hE 'group|batch wall|busy aiclk|ms_device|^state|write_mb' $D/$tag/r$r/summary.txt | tr '\n' ';') load=$(cut -d' ' -f1 /proc/loadavg)"
    rm -rf $W/$tag/r$r
  done
}
python3 $BK take $OWN 0,1 3000 --note "FLX-README-2 release headline" >/dev/null; log "BOOK take 0,1 (chat, Moritz releasing within the hour)"
log "STEP2 board A alone, load=$(cut -d' ' -f1-3 /proc/loadavg)"
run_reps qb2A_write "0,1"
if [ -e ~/.coworker/state/cardblock-qb2-3 ] || [ -e ~/.coworker/state/cardblock-qb2-2 ]; then
  log "STEP3 SKIPPED: board B blocked ($(head -2 ~/.coworker/state/cardblock-qb2-3 2>/dev/null | tr '\n' ' '))"
else
  if book_wait 0,1,2,3 3600; then
    log "STEP3 both boards, load=$(cut -d' ' -f1-3 /proc/loadavg)"
    run_reps qb2AB_write "0,1 2,3"
  fi
fi
python3 $BK rm $OWN; log "DONE"

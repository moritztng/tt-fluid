#!/usr/bin/env bash
set -u
RBASE="$1"; CASES="$2"; MAX_LOAD="$3"; BOOK_SECS="$4"; ITERS="$5"; FORCES="$6"; EXTRA_FLAGS="$7"
PY=/home/ttuser/flx/sol/venv/bin/python; BK=/home/ttuser/spd/feed/book.py; OWN=fleet-flx4-referee
TM="$RBASE/tf"; OUT="$RBASE/out"; SC="$RBASE/cache"; WR="$RBASE/write"; S="$RBASE/status.log"
SHA="$(cat "$TM/SHA")"
export PYTHONPATH="$TM" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$RBASE"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$S"; }
el(){ "$PY" -c "import time; print(f'{time.time()-float($1):.1f}')"; }
log "START sweep sha=$SHA cases=[$CASES] iters=$ITERS flags=[$EXTRA_FLAGS]"
SP=""
cleanup(){
  [ -n "$SP" ] && kill "$SP" 2>/dev/null
  python3 "$BK" rm "$OWN" >/dev/null 2>&1 || true
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  for c in 0 1; do f="$HOME/.coworker/state/cardblock-qb2-$c"
    grep -q "holder: flx4-referee" "$f" 2>/dev/null && mv "$f" "$f.cleared-$ts-flx4-referee-sweep-done"; done
  rm -rf "$SC" "$WR"
  log "CLEANUP released book.py + qb2 cardblocks, image cache removed, free=$(df -BG --output=avail / | tail -1)"
}
trap cleanup EXIT

free_gb="$(df -BG --output=avail / | tail -1 | tr -dc 0-9)"
[ "$free_gb" -ge 85 ] || { log "ABORT disk: ${free_gb} GB free, the cold cache needs ~4 x 19 GB"; exit 13; }

# Board A: never override release legs, kestrel, foreign cardblocks or a foreign process on the chips.
exec 7>/home/ttuser/spd_qb2_chip0.lock 6>/home/ttuser/spd_qb2_chip1.lock
while :; do
  busy=""
  for c in 0 1; do
    fuser -s "/dev/tenstorrent/$c" 2>/dev/null && busy="$busy dev$c"
    f="$HOME/.coworker/state/cardblock-qb2-$c"
    [ -f "$f" ] && ! grep -q "holder: flx4-referee" "$f" && busy="$busy foreign_block$c"
  done
  pri="$("$PY" - "$BOOK_SECS" <<'PY'
import sys, time
win, now = int(sys.argv[1]), time.time()
for line in open("/home/ttuser/spd/feed/windows.tsv"):
    p = line.strip().split("\t")
    if len(p) < 4 or not p[0].isdigit(): continue
    st, en, own, cards = int(p[0]), int(p[1]), p[2], set(p[3].split(","))
    if (own.startswith("release:") or "kestrel" in own) and {"0", "1"} & cards and st < now + win and en > now:
        print(f"{own}({int(st-now)}s..{int(en-now)}s)")
PY
)"
  [ -n "$pri" ] && busy="$busy priority:$pri"
  if [ -z "$busy" ] && flock -n 7; then
    flock -n 6 && break
    flock -u 7; busy="$busy flock1"
  elif [ -z "$busy" ]; then busy="$busy flock0"; fi
  log "WAIT busy=[$busy] load=$(cut -d' ' -f1-3 /proc/loadavg)"
  sleep 30
done
log "BOOK $(python3 "$BK" take "$OWN" 0,1 "$BOOK_SECS" --note "FLX4-REFEREE Goal C sweep sha=$SHA" 2>&1 | tr '\n' ' ')"

end=$(( $(date +%s) + 2700 ))
while ! awk -v a="$(cut -d' ' -f1 /proc/loadavg)" -v b="$MAX_LOAD" 'BEGIN{exit !(a<=b)}'; do
  [ "$(date +%s)" -lt "$end" ] || { log "ABORT host never quiet"; exit 11; }
  log "WAIT_QUIET load1=$(cut -d' ' -f1 /proc/loadavg)"; sleep 20
done
TTSMI="$(command -v tt-smi || echo /home/ttuser/.local/bin/tt-smi)"
timeout 120 "$TTSMI" -r 0,1 > "$RBASE/reset.log" 2>&1; log "RESET tt-smi -r 0,1 rc=$? (a 2-chip mesh after single-chip legs needs it)"
sleep 10

rm -rf "$SC" "$WR" "$OUT"; mkdir -p "$SC" "$WR" "$OUT/argv"
"$PY" "$RBASE/qb2_aiclk.py" sample "$OUT/aiclk.tsv" "0,1" & SP=$!
T0=$(date +%s.%N); log "SWEEP_START load=$(cut -d' ' -f1-3 /proc/loadavg)"
( prev=""
  for c in $CASES; do
    # one case ahead: prepare case i+1 once run i has pinned its images (the cache keeps ~one Small image and a pinned
    # entry is never pruned, so images prepared further ahead would be dropped before their run)
    if [ -n "$prev" ] && [ -s "$OUT/argv/$prev.json" ]; then
      while [ ! -s "$OUT/$prev/rc" ] && ! grep -aq "^images " "$OUT/$prev/run.log" 2>/dev/null; do sleep 1; done
    fi
    prev=$c
    s=$(date +%s.%N); mkdir -p "$OUT/$c"
    PREP_ARGV="$OUT/argv/$c.json" /usr/bin/time -v -o "$OUT/$c/prep.time" "$PY" -u "$RBASE/prep_only.py" run "$RBASE/cases/$c" \
      --arch bh --chips 2 -n "$ITERS" --no-check --cache "$SC" --write "$WR/$c" --out "$OUT/$c/run.jsonl" --json \
      -- --forces "$FORCES" $EXTRA_FLAGS > "$OUT/$c/prep.log" 2>&1
    log "PREP $c rc=$? wall=$(el $s)s maxrss_kb=$(grep 'Maximum resident' "$OUT/$c/prep.time" | awk '{print $NF}') load1=$(cut -d' ' -f1 /proc/loadavg)"
  done ) &
PREP=$!
one(){
  local c=$1 s rc
  mapfile -t ARGV < <("$PY" -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))))" "$OUT/argv/$c.json")
  s=$(date +%s.%N)
  TT_VISIBLE_DEVICES=0,1 timeout -s INT -k 30 3000 "$PY" -u -m ttfluid.device.run_mesh "${ARGV[@]}" > "$OUT/$c/run.log" 2>&1; rc=$?
  echo "$rc $(el $s) $(date +%s.%N)" > "$OUT/$c/rc"
}
prev=""; prevpid=""; pids=""
for c in $CASES; do
  while [ ! -s "$OUT/argv/$c.json" ] && kill -0 $PREP 2>/dev/null; do sleep 2; done
  [ -s "$OUT/argv/$c.json" ] || { log "RUN $c SKIPPED: no prepared argv"; continue; }
  # runs are sequential: UMD maps its 1 GB sysmem through the IOMMU before it waits for the chip lock, so a run started
  # while the previous one holds the chips gets IOVA 0x40000000 and throws "Expected NOC address" once it gets the lock
  [ -n "$prevpid" ] && wait "$prevpid"
  one "$c" & prevpid=$!; prev=$c; pids="$pids $prevpid"
done
wait $pids; wait $PREP
TEND=$(date +%s.%N); T=$("$PY" -c "print(f'{$TEND-$T0:.1f}')")
kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; SP=""
log "SWEEP_END wall=${T}s"

dig(){ "$PY" -c "import sys,hashlib,numpy as np; z=np.load(sys.argv[1]); h=hashlib.sha256()
for k in sorted(z.files):
    a=z[k]; h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(np.ascontiguousarray(a).tobytes())
print(h.hexdigest()[:16])" "$1"; }
ok=0
for c in $CASES; do
  read -r rc w tend < "$OUT/$c/rc" 2>/dev/null || { rc=99; w=nan; }
  st="$(ls -t "$OUT/$c"/*_state.npz 2>/dev/null | head -1)"
  d=none; [ -n "$st" ] && d="$(dig "$st")"
  wd="$(find "$WR/$c" -name U -path "*/$ITERS/*" 2>/dev/null | head -1)"
  fmt="$(grep -a -m1 'format ' "$wd" 2>/dev/null | tr -s ' ' || echo none)"
  ms="$("$PY" -c "import json,sys
def f(o):
    if isinstance(o, dict):
        if 'ms_device' in o: v=o['ms_device']; return v[0] if isinstance(v, list) else v
        for x in o.values():
            r=f(x)
            if r is not None: return r
d=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); print(f'{f(d)/1000:.2f}s')" "$OUT/$c/run.jsonl" 2>/dev/null || echo nan)"
  lock="$(grep -ac "Waiting for lock 'CHIP_IN_USE" "$OUT/$c/run.log")"
  log "CASE $c rc=$rc proc_wall=${w}s ms_device=$ms digest=$d write_mb=$(du -sm "$WR/$c" 2>/dev/null | cut -f1) U=[$fmt] lockwait_lines=$lock $(grep -aE 'Cd' "$OUT/$c/run.log" | tail -1 | cut -c1-100) $(grep -aoE '\[t +[0-9.]+ s\] (python up|mesh closed|fields written)' "$OUT/$c/run.log" | tr '\n' ' ')"
  [ "$rc" = 0 ] && [ "$d" != none ] && [ "$fmt" != none ] && ok=$((ok+1))
  if [ "$c" = base ] && [ -n "$st" ]; then
    "$PY" "$TM/bench/cdgrade.py" --run "$st:0" > "$OUT/cdgrade_base.txt" 2>&1
    log "CDGRADE base vs OpenFOAM v2412 fp64 rc=$? $(tail -1 "$OUT/cdgrade_base.txt")"
  fi
  rm -rf "$WR/$c"
done
log "AICLK sweep $("$PY" "$RBASE/qb2_aiclk.py" summarize "$OUT/aiclk.tsv" "0,1" 2>&1)"
n=$(echo $CASES | wc -w)
"$PY" - "$SHA" "$ok" "$n" "$T" >> "$S" <<'PY'
import sys
sha, ok, n, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
cph_a = ok * 3600 / T; cpu = 3600 / 626.3
print(f"SWEEP_SUMMARY sha={sha} ok={ok}/{n} wall={T:.1f}s per_case={T/max(ok,1):.1f}s boardA_cases_per_h={cph_a:.2f} "
      f"qb2_2board_cases_per_h_projected={2*cph_a:.2f} cpu_floor_cases_per_h={cpu:.3f} (626.3 s solve per case, CPU prep counted as 0) "
      f"ratio_2board_vs_cpu={2*cph_a/cpu:.2f}x ratio_boardA_vs_cpu={cph_a/cpu:.2f}x")
PY
log DONE

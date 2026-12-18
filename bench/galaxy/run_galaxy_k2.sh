#!/usr/bin/env bash
# bench/galaxy/run_galaxy_k2.sh: Portable Blackhole Galaxy benchmark driver for HPC_motorbike Small.
# Runs whole-box throughput (default: 16x k=2 pairs across all 32 chips, n=3 batches) or single-case
# strong scaling (k=16 or k=32) using the ttfluid CLI, with 1 Hz AICLK/hwmon sampling, optional BMC
# PSU Power_Total sampling, and cross-group digest verification.
#
# Examples:
#   # Whole-box 16x k=2 throughput (n=3, compute-only, from potentialFoam start):
#   bash bench/galaxy/run_galaxy_k2.sh --case /path/to/small_tt \
#     --state-in /path/to/st_small_pf_dir.npz --forces /path/to/small_fc_controlDict:forceCoeffsAll \
#     --cache /path/to/k2_cache --out ./out_k2main --psu
#
#   # Whole-box 16x k=2 with final ASCII field write to disk:
#   bash bench/galaxy/run_galaxy_k2.sh --case /path/to/small_tt \
#     --state-in /path/to/st_small_pf_dir.npz --forces /path/to/small_fc_controlDict:forceCoeffsAll \
#     --cache /path/to/k2_cache --out ./out_k2write --write-dir /path/to/disk_write --reps 1 --psu
#
#   # Single-case strong scaling on 16 chips:
#   bash bench/galaxy/run_galaxy_k2.sh --case /path/to/small_tt --chips 16 \
#     --state-in /path/to/st_small_pf_dir.npz --forces /path/to/small_fc_controlDict:forceCoeffsAll \
#     --cache /path/to/k16_cache --out ./out_k16 --reps 1 --psu

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

CASE=""
STATE_IN=""
FORCES=""
CACHE_DIR=""
OUT_DIR="./galaxy_bench_out"
WRITE_DIR=""
CHIPS=2
ITERS=800
REPS=3
STAGGER=0
PSU=0
PYTHON_BIN="${PYTHON_BIN:-python3}"
CHIP_GROUPS_STR=""

usage() {
  sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --case) CASE="$2"; shift 2 ;;
    --state-in) STATE_IN="$2"; shift 2 ;;
    --forces) FORCES="$2"; shift 2 ;;
    --cache) CACHE_DIR="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --write-dir) WRITE_DIR="$2"; shift 2 ;;
    --chips) CHIPS="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --stagger) STAGGER="$2"; shift 2 ;;
    --groups) CHIP_GROUPS_STR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --psu) PSU=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown arg: $1" >&2; usage ;;
  esac
done

[ -n "$CASE" ] || { echo "error: --case is required" >&2; usage; }
[ -d "$CASE" ] || { echo "error: case directory not found: $CASE" >&2; exit 2; }

if [ -n "$CHIP_GROUPS_STR" ]; then
  read -r -a CHIP_GROUPS <<< "$CHIP_GROUPS_STR"
else
  case "$CHIPS" in
    1)  CHIP_GROUPS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31) ;;
    2)  CHIP_GROUPS=(0,1 2,3 4,5 6,7 8,9 10,11 12,13 14,15 16,17 18,19 20,21 22,23 24,25 26,27 28,29 30,31) ;;
    16) CHIP_GROUPS=("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15") ;;
    32) CHIP_GROUPS=("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31") ;;
    *)  echo "error: pass --groups explicitly for --chips $CHIPS" >&2; exit 2 ;;
  esac
fi

mkdir -p "$OUT_DIR"
[ -n "$CACHE_DIR" ] || CACHE_DIR="$OUT_DIR/cache_k${CHIPS}"
mkdir -p "$CACHE_DIR"

ALL_CHIPS="$(IFS=,; echo "${CHIP_GROUPS[*]}")"
SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
HOST="$(hostname)"

# Pre-lower once on host if cache directory is empty (timed separately as cold lowering).
if [ -z "$(find "$CACHE_DIR" -maxdepth 2 -type f 2>/dev/null | head -n 1)" ]; then
  echo "[$(date -u +%FT%TZ)] lowering cold cache for k=$CHIPS into $CACHE_DIR"
  lower_extra=()
  [ -n "$FORCES" ] && lower_extra+=(--forces "$FORCES")
  t_l0=$(date +%s.%N)
  TT_VISIBLE_DEVICES="${CHIP_GROUPS[0]}" PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1 \
    "$PYTHON_BIN" -u "$REPO_ROOT/bench/g35/lower_only.py" run "$CASE" \
      --arch bh --chips "$CHIPS" -n "$ITERS" --no-check --cache "$CACHE_DIR" \
      --out "$OUT_DIR/lower_k${CHIPS}.jsonl" --json -- "${lower_extra[@]}" \
      > "$OUT_DIR/lower_k${CHIPS}.json" 2> "$OUT_DIR/lower_k${CHIPS}.err"
  t_l1=$(date +%s.%N)
  "$PYTHON_BIN" -c "print(f'cold_lowering_wall_s={float($t_l1)-float($t_l0):.2f}')" | tee "$OUT_DIR/lower_k${CHIPS}.wall"
fi

sample_hwmon() {
  local out_tsv="$1" chips_csv="$2"
  # exec: the backgrounded subshell becomes the sampler, so `kill $SP` stops it
  exec "$PYTHON_BIN" - "$out_tsv" "$chips_csv" <<'PY'
import glob, os, signal, sys, time
out_tsv, chips_csv = sys.argv[1], sys.argv[2]
chips = [int(x) for x in chips_csv.split(",")]
# Map logical UMD index order to tenstorrent hwmon nodes via PCI BDF sort.
hw = []
for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
    try:
        if open(h + "/name").read().strip() == "blackhole":
            bdf = os.path.basename(os.path.realpath(h + "/device"))
            hw.append((bdf, h))
    except OSError:
        pass
hw.sort()
stop = [False]
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
with open(out_tsv, "w") as f:
    f.write("# ts " + " ".join(f"clk{c}" for c in chips) + " " + " ".join(f"pwr{c}" for c in chips) + " pwr_sum\n")
    while not stop[0]:
        t = time.time()
        clks, pwrs, psum = [], [], 0.0
        for c in chips:
            if c < len(hw):
                h = hw[c][1]
                try:
                    clk = open(h + "/freq1_input").read().strip()
                    clk_mhz = f"{int(clk)/1e6:.0f}"
                except OSError:
                    clk_mhz = "nan"
                try:
                    pw = int(open(h + "/power1_input").read().strip()) / 1e6
                    pw_s = f"{pw:.1f}"
                    psum += pw
                except OSError:
                    pw_s = "nan"
            else:
                clk_mhz, pw_s = "nan", "nan"
            clks.append(clk_mhz)
            pwrs.append(pw_s)
        f.write(f"{t:.3f} " + " ".join(clks) + " " + " ".join(pwrs) + f" {psum:.1f}\n")
        f.flush()
        time.sleep(1.0)
PY
}

# Stop this rep's samplers even when a rep fails under set -e.
SP=""; PSP=""
trap 'kill $SP $PSP 2>/dev/null || true' EXIT

for rep in $(seq 1 "$REPS"); do
  RDIR="$OUT_DIR/r${rep}"
  mkdir -p "$RDIR"
  SUM="$RDIR/summary.txt"
  : > "$SUM"
  log() { echo "$(date -u +%FT%TZ) $*" >> "$SUM"; }

  log "start rep=$rep sha=$SHA k=$CHIPS iters=$ITERS groups=${CHIP_GROUPS[*]} cache=$CACHE_DIR stagger=${STAGGER}s state_in=${STATE_IN:-none} write=${WRITE_DIR:-none} host=$HOST"

  sample_hwmon "$RDIR/clk.tsv" "$ALL_CHIPS" &
  SP=$!
  PSP=""
  if [ "$PSU" = "1" ]; then
    (
      while :; do
        w="$(sudo -n timeout -k 1 5 ipmitool sdr get Power_Total 2>/dev/null | awk '/Sensor Reading/{print $4}' || true)"
        echo "$(date +%s.%N) ${w:-nan}"
      done > "$RDIR/psu.tsv"
    ) &
    PSP=$!
  fi

  t0=$(date +%s.%N)
  pids=()
  for g in "${CHIP_GROUPS[@]}"; do
    (
      s=$(date +%s.%N)
      wargs=()
      if [ -n "$WRITE_DIR" ]; then
        mkdir -p "$WRITE_DIR/r${rep}/g$g"
        wargs=(--write "$WRITE_DIR/r${rep}/g$g")
      fi
      extra=()
      [ -n "$FORCES" ] && extra+=(--forces "$FORCES")
      [ -n "$STATE_IN" ] && extra+=(--state-in "$STATE_IN")
      if [ -n "$STATE_IN" ]; then
        cmd=("$PYTHON_BIN" -u "$REPO_ROOT/bench/g35/cli_draw.py" run "$CASE"
             --arch bh --chips "$CHIPS" -n "$ITERS" --no-check --cache "$CACHE_DIR"
             "${wargs[@]}" --out "$RDIR/g$g.jsonl" --json -- "${extra[@]}")
      else
        cmd=("$PYTHON_BIN" -u -m ttfluid run "$CASE"
             --arch bh --chips "$CHIPS" -n "$ITERS" --no-check --cache "$CACHE_DIR"
             "${wargs[@]}" --out "$RDIR/g$g.jsonl" --json -- "${extra[@]}")
      fi
      rc=0
      TT_VISIBLE_DEVICES="$g" PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1 \
        timeout -s INT -k 30 3000 "${cmd[@]}" > "$RDIR/g$g.json" 2> "$RDIR/g$g.log" || rc=$?
      wall="$("$PYTHON_BIN" -c "import time; print(f'{time.time()-float($s):.1f}')")"
      log "group $g rc=$rc wall=${wall}s"
    ) &
    pids+=($!)
    [ "$STAGGER" != "0" ] && sleep "$STAGGER"
  done
  wait "${pids[@]}"
  kill "$SP" 2>/dev/null || true; wait "$SP" 2>/dev/null || true
  if [ -n "$PSP" ]; then
    kill "$PSP" 2>/dev/null || true; wait "$PSP" 2>/dev/null || true
  fi
  bwall="$("$PYTHON_BIN" -c "import time; print(f'{time.time()-float($t0):.1f}')")"
  log "batch wall=${bwall}s"

  "$PYTHON_BIN" - "$RDIR" "$ALL_CHIPS" "$PSU" "${#CHIP_GROUPS[@]}" >> "$SUM" <<'PY'
import datetime as dt, glob, hashlib, json, os, statistics as st, sys
rdir, chips_csv, psu_on, ng = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = len(chips_csv.split(","))
rows = [l.split() for l in open(rdir + "/clk.tsv") if not l.startswith("#")]
busy = [float(r[1 + i]) for r in rows for i in range(n)
        if r[1 + i] != "nan" and r[1 + n + i] != "nan" and float(r[1 + n + i]) >= 50.0]
ws = sorted(float(r[-1]) for r in rows if r[-1] != "nan")
if busy:
    lo = sum(c < 1300.0 for c in busy)
    print(f"busy aiclk samples {len(busy)} min {min(busy):.0f} max {max(busy):.0f} below1300 {lo} ({100*lo/len(busy):.1f}%)")
if ws:
    act = [w for w in ws if w > 0.6 * ws[-1]] or ws
    print(f"chip power sum W: median_active {st.median(act):.0f} max {ws[-1]:.0f} mean {sum(ws)/len(ws):.0f} over {len(ws)} s")
ms_dev = []
for fn in sorted(glob.glob(rdir + "/g*.json")):
    if fn.endswith(".hist.json"):
        continue
    d = json.load(open(fn))
    if d.get("ok") and d.get("data", {}).get("ms_device"):
        ms_dev.append(d["data"]["ms_device"][0] / 1000.0)
if ms_dev:
    print(f"ms_device s: n={len(ms_dev)} min={min(ms_dev):.2f} med={st.median(ms_dev):.2f} mean={st.mean(ms_dev):.2f} max={max(ms_dev):.2f}")
digests = {}
for fn in sorted(glob.glob(rdir + "/g*.json")):
    if fn.endswith(".hist.json"):
        continue
    d = json.load(open(fn))
    if not d.get("ok"):
        continue
    data = d.get("data", {})
    payload = json.dumps({"residuals": data.get("residuals"), "forces": data.get("forces")}, sort_keys=True)
    digests[os.path.basename(fn)[:-5]] = hashlib.sha256(payload.encode()).hexdigest()[:16]
if digests:
    by_h = {}
    for g, h in digests.items():
        by_h.setdefault(h, []).append(g)
    summary_d = "; ".join(f"{h} x{len(gs)} ({','.join(gs)})" for h, gs in sorted(by_h.items(), key=lambda kv: -len(kv[1])))
    print(f"digests: {len(by_h)} distinct over {len(digests)} groups: {summary_d}")
    if len(by_h) > 1:
        print("WARNING: cross-group digest mismatch detected; inspect outlier chip slot before trusting batch")
if psu_on and os.path.exists(rdir + "/psu.tsv"):
    L = open(rdir + "/summary.txt").read().splitlines()
    ts = lambda l: dt.datetime.strptime(l.split()[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    t0 = ts([l for l in L if " start rep=" in l][0])
    t1 = ts([l for l in L if " batch wall=" in l][-1])
    w = [float(b) for a, b in (r.split() for r in open(rdir + "/psu.tsv")) if b != "nan" and t0 <= float(a) <= t1]
    if w:
        m = st.mean(w)
        print(f"PSU Power_Total over {t1-t0:.0f} s: n={len(w)} median {st.median(w):.0f} W mean {m:.0f} W min {min(w):.0f} max {max(w):.0f}; energy {m*(t1-t0)/3.6e6:.4f} kWh = {m*(t1-t0)/3.6e3/ng:.1f} Wh/case ({ng} cases)")
PY
  log "BATCH DONE"
  cat "$SUM"
done

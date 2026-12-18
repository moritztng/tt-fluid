#!/bin/bash
# One-command GPU server benchmark for tt-fluid G1 fair baselines (HPC_motorbike Small, 8.66M cells, 800 its).
#
# Modes:
#   --mode dev    1-GPU discovery: build latest stock brae (sm_80/90/100/120), compare brae refs/smoothers,
#                 measure cold vs warm k=1, sweep MPS k=2/3/4, test SPUMA v2512 SPDP (sm_120 + MPI np=2 dry run),
#                 pack binary np=8 decomposition (part_np8_bin.tar.zst) for 8-GPU TTS, and screen PETSc4FOAM+AmgX.
#   --mode timed  Full N-GPU server (8x RTX PRO 6000 or 8x H100 SXM):
#                 (a) packed throughput on ALL GPUs (k cases/GPU under MPS, n=REPS cold + warm check, Cd/Cl)
#                 (b) single-case time to solution on ALL GPUs (SPUMA v2512 SPDP Richardson MPI np=N on mbs_np8_bin, n=REPS)
#                     (--tts-mpi-reps, default REPS) plus the 1-GPU brae single case, cold + warm, n=--tts-1gpu-reps
#                     cases run at once on separate GPUs (or one after another when the box has fewer GPUs than reps).
#                 --tts-first 1 runs (b) before (a), so a deadline cuts throughput rather than time to solution.
#   --mode ab     Same-box build A/B: brae at /opt/brae_ef66d0f (A) vs /opt/brae (B, cef8739), k cases/GPU under MPS,
#                 cold, ABBA order repeated --reps/2 times (n=REPS per build), so drift and warm-up hit both builds alike.
#   --mode tuned-ab  Same-box tuned-vs-shipped fvSolution check for stock brae (/opt/brae): runs tuned k-case MPS,
#                 tuned 1-GPU TTS, shipped k-case MPS control, and additional tuned k-case MPS reps while time remains.
#
# Usage:
#   run_server.sh --mode dev|timed|ab|tuned-ab --gpus 0[,1,...] --work /root/s [--iters 800] [--reps 3] [--k 3] [--write 1]
#                 [--tput-solver brae|spuma] [--brae-fvs <fvSolution>] (timed/tuned-ab: fvSolution for brae cells)
#                 [--spuma-ks 1,8] [--brae-ks 3] (dev: 100-it MPS packing screen)
#                 [--deadline 5400] [--skip-amgx 0]
set -euo pipefail

MODE=""
GPUS="0"
WORK="/root/s"
ITERS=800
REPS=3
WARM_REPS=1
TTS_1GPU_REPS=3
TTS_MPI_REPS=""
TTS_1GPU_WARM_REPS=1
PACK_K=3
TPUT_SOLVER=brae
TTS_FIRST=0
SPUMA_KS="1,8"
BRAE_KS=""
WRITE=1
DEADLINE=5400
SKIP_AMGX=0
SKIP_BRAE_SWEEP=0
SKIP_BRAE_BUILD=0
SKIP_DECOMP=0
BRAE_REF="cef873972b77324067e305bb3fed89b8e9cde4d7"
BRAE_FVS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)               MODE="$2"; shift 2 ;;
    --gpus)               GPUS="$2"; shift 2 ;;
    --work)               WORK="$2"; shift 2 ;;
    --iters)              ITERS="$2"; shift 2 ;;
    --reps)               REPS="$2"; shift 2 ;;
    --warm-reps)          WARM_REPS="$2"; shift 2 ;;
    --tts-1gpu-reps)      TTS_1GPU_REPS="$2"; shift 2 ;;
    --tts-mpi-reps)       TTS_MPI_REPS="$2"; shift 2 ;;
    --tts-1gpu-warm-reps) TTS_1GPU_WARM_REPS="$2"; shift 2 ;;
    --k)                  PACK_K="$2"; shift 2 ;;
    --tput-solver)        TPUT_SOLVER="$2"; shift 2 ;;
    --tts-first)          TTS_FIRST="$2"; shift 2 ;;
    --spuma-ks)           SPUMA_KS="$2"; shift 2 ;;
    --brae-ks)            BRAE_KS="$2"; shift 2 ;;
    --write)              WRITE="$2"; shift 2 ;;
    --deadline)           DEADLINE="$2"; shift 2 ;;
    --skip-amgx)          SKIP_AMGX="$2"; shift 2 ;;
    --skip-brae-sweep)    SKIP_BRAE_SWEEP="$2"; shift 2 ;;
    --skip-brae-build)    SKIP_BRAE_BUILD="$2"; shift 2 ;;
    --skip-decomp)        SKIP_DECOMP="$2"; shift 2 ;;
    --brae-ref)           BRAE_REF="$2"; shift 2 ;;
    --brae-fvs)           BRAE_FVS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$MODE" ] || { echo "need --mode dev|timed|ab|tuned-ab" >&2; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
# brae runtimes packed before build_brae.sh excluded it carry the build box's libcuda.so.1; it shadows the host driver and
# every MPS client fails (cudaErrorSystemDriverMismatch) or hangs at start-up. The host library is the only right one.
rm -f /opt/brae*/lib/libcuda.so* /opt/brae*/lib/libnvidia-*.so*
T0=$(date +%s)
IFS=, read -ra GPU_ARR <<< "$GPUS"
NG=${#GPU_ARR[@]}

stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
left()  { echo $(( DEADLINE - ($(date +%s) - T0) - 90 )); }

mkdir -p "$WORK"
cd "$WORK"
: > "$WORK/cells.tsv"

# Record full hardware & input provenance
{
  echo "=== PROVENANCE ==="
  date -u +%FT%TZ
  hostname
  uname -a
  nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm,clocks.max.mem,power.limit,driver_version,compute_cap,compute_mode --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  nvidia-smi topo -m 2>/dev/null || true
  lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|^CPU\(s\)|Flags" | head -12
  nproc
  free -g | head -2
  if [ -d "$WORK/mbs_np1_bin" ]; then
    md5sum "$WORK/mbs_np1_bin/system/fvSolution" "$WORK/mbs_np1_bin/system/fvSchemes" \
      "$WORK/mbs_np1_bin/system/controlDict" "$WORK/mbs_np1_bin/constant/polyMesh/owner" \
      "$WORK/mbs_np1_bin/0/U" "$WORK/mbs_np1_bin/0/p" "$WORK/mbs_np1_bin/0/k" \
      "$WORK/mbs_np1_bin/0/omega" "$WORK/mbs_np1_bin/0/nut" 2>/dev/null || true
  fi
} | tee "$WORK/provenance.txt"

clone_case() {
  local src="$1" dst="$2"
  rm -rf "$dst"
  mkdir -p "$dst"
  cp -r "$src/system" "$dst/"
  for f in "$src"/*; do
    local base="${f##*/}"
    [ "$base" = "system" ] && continue
    cp -al "$f" "$dst/"
  done
}

# Run a batch cell: k cases on each GPU in GPUS (or 1 MPI case across all GPUs if mode=mpi)
run_cell() {
  local tag="$1" solver="$2" mode="$3" k="$4" it="$5" cold="$6" fvs="${7:-}" src_case="${8:-$WORK/mbs_np1_bin}" brae_dir="${9:-/opt/brae}" extra_env="${10:-}" cell_tmo="${11:-}"
  local L
  L=$(left)
  if [ "$L" -lt 180 ]; then
    stamp "$tag SKIPPED (${L}s left)"
    return 0
  fi
  local eff_tmo="$L"
  if [ -n "$cell_tmo" ] && [ "$cell_tmo" -lt "$eff_tmo" ]; then
    eff_tmo="$cell_tmo"
  fi

  local pool=$(( 84 / k ))
  if [ "$mode" = "mpi" ]; then
    pool=$(( 84 * NG / k ))
    [ "$pool" -gt 32 ] && pool=32
  fi
  [ "$pool" -gt 60 ] && pool=60
  [ "$pool" -lt 8 ] && pool=8

  unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  if [ "$mode" = "mps" ]; then
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d >/dev/null 2>&1 || true
    stamp "$tag MPS started"
  fi

  local tot=$(( k * NG ))
  local div="$k"
  local psn="simpleFoam"
  [ "$solver" = "brae" ] && psn="brae"
  [ "$mode" = "mpi" ] && { tot=1; div=1; }

  stamp "$tag: solver=$solver mode=$mode k=$k ng=$NG it=$it cold=$cold brae=$brae_dir env=[$extra_env] (${L}s left)"

  local pids=()
  local j=0
  if [ "$mode" = "mpi" ]; then
    local R="$WORK/${tag}_c0"
    clone_case "$src_case" "$R"
    env $extra_env bash "$HERE/run_case.sh" \
      --solver "$solver" --case "$R" --iters "$it" --gpu "$GPUS" --np "$k" \
      --pool "$pool" --fvsolution "$fvs" --fo 1 --write "$WRITE" --cold "$cold" \
      --brae-dir "$brae_dir" --spuma-dir /opt/spumaD --bfx "$WORK/libspumaBoundFix_spdpD.so" \
      --timeout "$eff_tmo" > "$WORK/run_${tag}_c0.out" 2>&1 &
    pids+=($!)
  else
    local g i
    for g in "${GPU_ARR[@]}"; do
      for i in $(seq 1 "$k"); do
        local R="$WORK/${tag}_c$j"
        clone_case "$src_case" "$R"
        env $extra_env bash "$HERE/run_case.sh" \
          --solver "$solver" --case "$R" --iters "$it" --gpu "$g" --np 1 \
          --pool "$pool" --fvsolution "$fvs" --fo 1 --write "$WRITE" --cold "$cold" \
          --brae-dir "$brae_dir" --spuma-dir /opt/spumaD --bfx "$WORK/libspumaBoundFix_spdpD.so" \
          --timeout "$eff_tmo" > "$WORK/run_${tag}_c$j.out" 2>&1 &
        pids+=($!)
        j=$((j + 1))
      done
    done
  fi

  local ta tb
  ta=$(date +%s.%N)
  echo 0 > "$WORK/rss_${tag}.txt"
  nvidia-smi -i "$GPUS" \
    --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,memory.used \
    --format=csv,noheader -lms 1000 > "$WORK/gpu_${tag}.csv" 2>/dev/null &
  local smi=$!
  (
    m=0
    while sleep 5; do
      r=$(ps -C "$psn" -o rss= 2>/dev/null | awk '{s+=$1} END{print int(s/1024)}')
      [ "${r:-0}" -gt "$m" ] && m="$r" && echo "$m" > "$WORK/rss_${tag}.txt"
    done
  ) &
  local rss=$!
  (
    sleep 20
    {
      nvidia-smi
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
      [ "$mode" = "mps" ] && echo get_server_list | nvidia-cuda-mps-control 2>&1 || true
      free -g | head -2
      uptime
    } > "$WORK/smi_${tag}.txt" 2>&1
  ) &
  local look=$!

  set +e
  wait "${pids[@]}"
  set -e
  tb=$(date +%s.%N)
  kill "$smi" "$rss" "$look" 2>/dev/null || true
  if [ "$mode" = "mps" ]; then
    echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
    sleep 1
  fi

  python3 - "$WORK" "$tag" "$div" "$ta" "$tb" "$it" "$NG" "$tot" "$cold" <<'PY' | tee -a "$WORK/cells.tsv"
import glob, re, statistics as st, sys
W, tag, div, ta, tb, IT, NG, tot, cold = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9])
its, loops, nans = [], [], []
for c in sorted(glob.glob(f"{W}/{tag}_c[0-9]*"), key=lambda s: int(s.rsplit("_c", 1)[1])):
    log = open(f"{c}/log.simpleFoam", errors="replace").read() if glob.glob(f"{c}/log.simpleFoam") else ""
    n_it = len(re.findall(r"^Time = ", log, re.M))
    its.append(n_it)
    m = re.findall(r"ClockTime = (\d+) s", log)
    loops.append(int(m[-1]) if m else 0)
    nans.append(len(re.findall(r"residual = -?nan", log, re.I)))

rows = [l.split(", ") for l in open(f"{W}/gpu_{tag}.csv") if l.count(",") == 7]
def num(s):
    try:
        return float(s.split()[0])
    except Exception:
        return 0.0
if rows:
    p = [num(r[2]) for r in rows]
    sm = [num(r[3]) for r in rows]
    u = [num(r[5]) for r in rows]
    um = [num(r[6]) for r in rows]
    mem = [num(r[7]) for r in rows]
    # Total board power across all NG GPUs at each timestamp (both whole-batch mean and busy-only mean)
    by_ts = {}
    for r in rows:
        by_ts.setdefault(r[0], []).append((num(r[2]), num(r[5])))
    tot_p_all = [sum(x[0] for x in v) for v in by_ts.values()] or [0.0]
    tot_p_busy = [sum(x[0] for x in v) for v in by_ts.values() if any(x[1] >= 30 for x in v)] or [0.0]
    busy = [x for x, y in zip(p, u) if y >= 30] or [0.0]
    srt = sorted(sm)
    sm_med = srt[len(srt)//2]
    p_mean = st.mean(p)
    p_busy = st.mean(busy)
    p_box_mean = st.mean(tot_p_all)
    p_box_busy = st.mean(tot_p_busy)
    u_mean = st.mean(u)
    um_mean = st.mean(um)
    mem_max = max(mem)
else:
    sm_med = p_mean = p_busy = p_box_mean = p_box_busy = u_mean = um_mean = mem_max = 0.0

wall = tb - ta
cases_per_h = (tot * 3600.0 / wall) if wall > 0 else 0.0
print(f"CELL {tag} wall={wall:.2f} per_case={wall/tot:.2f} per_gpu_case={wall/div:.2f} cases_h={cases_per_h:.2f} "
      f"ok={sum(i == IT for i in its)}/{tot} nan={sum(nans)} cold={cold} gpus={NG} "
      f"its={','.join(map(str, its))} loop={','.join(map(str, loops))} "
      f"p_gpu_mean={p_mean:.1f}W p_gpu_busy={p_busy:.1f}W p_box_mean={p_box_mean:.1f}W p_box_busy={p_box_busy:.1f}W "
      f"util={u_mean:.1f}% umem={um_mean:.1f}% "
      f"sm_med={sm_med:.0f}MHz gpu_mem_max={mem_max:.0f}MiB host_rss_max={open(f'{W}/rss_{tag}.txt').read().strip()}MiB")
PY
  cat "$WORK/${tag}_c"[0-9]*/summary.txt 2>/dev/null || true
  # Keep logs, postProcessing, summary, dicts; drop heavy mesh/time dirs to save disk
  for R in "$WORK/${tag}_c"[0-9]*; do
    rm -rf "$R"/[0-9]* "$R"/constant "$R"/processor[0-9]*
  done
}

FVS_SPUMA_RICH="$HERE/../nvidia/fvSolution.spuma.mbs.richardson"
[ -f "$FVS_SPUMA_RICH" ] || FVS_SPUMA_RICH="$WORK/fvSolution.spuma.mbs.richardson"

tput_cells() {
  # (a) Whole-server throughput: ALL NG GPUs packed at k=PACK_K under MPS with TPUT_SOLVER, n=REPS cold.
  #     Warm reps apply to brae only (its -partition cache); SPUMA has no per-case cache, so every rep is cold.
  for r in $(seq 1 "$REPS"); do
    if [ "$TPUT_SOLVER" = spuma ]; then
      run_cell "T_spumaD_mps_k${PACK_K}_cold_r${r}" spuma mps "$PACK_K" "$ITERS" 1 "$FVS_SPUMA_RICH" "$WORK/mbs_np1_bin" /opt/brae ""
    else
      run_cell "T_brae_mps_k${PACK_K}_cold_r${r}" brae mps "$PACK_K" "$ITERS" 1 "$BRAE_FVS" "$WORK/mbs_np1_bin" /opt/brae ""
    fi
  done
  if [ "$TPUT_SOLVER" = brae ]; then
    for r in $(seq 1 "$WARM_REPS"); do
      run_cell "T_brae_mps_k${PACK_K}_warm_r${r}" brae mps "$PACK_K" "$ITERS" 0 "$BRAE_FVS" "$WORK/mbs_np1_bin_warm" /opt/brae ""
    done
  fi
}

tts_cells() {
  # (b) Time to solution: ONE Small case across ALL NG GPUs (SPUMA v2512 SPDP Richardson MPI np=NG on mbs_np8_bin), n=REPS
  #     --tts-mpi-reps 0 skips it: on the 8x RTX PRO 6000 S server (driver 620.73.04) np=8 ran at 1.48 s/it, 22 % GPU util,
  #     4x slower than one case on one GPU, with every rank blocked in the driver's rwlock (same collapse as packed SPUMA).
  if [ -d "$WORK/mbs_np${NG}_bin" ]; then
    for r in $(seq 1 "${TTS_MPI_REPS:-$REPS}"); do
      run_cell "TTS_spumaD_mpi_np${NG}_r${r}" spuma mpi "$NG" "$ITERS" 1 "$FVS_SPUMA_RICH" "$WORK/mbs_np${NG}_bin" /opt/brae ""
    done
  else
    stamp "WARNING: $WORK/mbs_np${NG}_bin missing, skipping 8-GPU MPI TTS"
  fi

  # Single-case 1-GPU brae TTS, cold then warm: n=TTS_1GPU_REPS cases, each alone on its own GPU (no MPS). They run at
  # once when the box has n GPUs (the n reps cost one case's wall), else one after another on the first GPU.
  # The CELL line lists every case's wall and loop.
  if [ "$TTS_1GPU_REPS" -gt 0 ]; then
    if [ "$TTS_1GPU_REPS" -le "$NG" ]; then per=$TTS_1GPU_REPS rounds=1; else per=1 rounds=$TTS_1GPU_REPS; fi
    local_arr=("${GPU_ARR[@]:0:$per}")
    T_GPU_ARR=("${GPU_ARR[@]}") T_GPUS=$GPUS T_NG=$NG
    GPU_ARR=("${local_arr[@]}"); GPUS=$(IFS=,; echo "${GPU_ARR[*]}"); NG=$per
    for r in $(seq 1 "$rounds"); do
      sfx=""; [ "$rounds" -gt 1 ] && sfx="_r$r"
      run_cell "TTS_brae_1gpu_cold$sfx" brae off 1 "$ITERS" 1 "$BRAE_FVS" "$WORK/mbs_np1_bin" /opt/brae ""
    done
    for r in $(seq 1 "$TTS_1GPU_WARM_REPS"); do
      sfx=""; [ "$TTS_1GPU_WARM_REPS" -gt 1 ] && sfx="_r$r"
      run_cell "TTS_brae_1gpu_warm$sfx" brae off 1 "$ITERS" 0 "$BRAE_FVS" "$WORK/mbs_np1_bin_warm" /opt/brae ""
    done
    GPU_ARR=("${T_GPU_ARR[@]}") GPUS=$T_GPUS NG=$T_NG
  fi
}

if [ "$MODE" = "dev" ]; then
  # 1. Preserve staged ef66d0f brae under /opt/brae_ef66d0f for A/B comparison, then build newest stock brae natively
  if [ "$SKIP_BRAE_BUILD" = "0" ]; then
    if [ -d /opt/brae ] && [ ! -d /opt/brae_ef66d0f ]; then
      mv /opt/brae /opt/brae_ef66d0f
    fi
    bash "$HERE/build_brae.sh" --work "$WORK/brae_build" --ref "$BRAE_REF" --arch "80;90;100;120" --out "$WORK/brae_latest_rt.tar.zst"
  fi

  # 2-4. Optional brae ref/smoother/packing sweep (skip if already completed on this GPU SKU)
  if [ "$SKIP_BRAE_SWEEP" = "0" ]; then
    if [ -x /opt/brae_ef66d0f/bin/brae ]; then
      run_cell "DEV_brae_ef66_k1_it100" brae off 1 100 1 "" "$WORK/mbs_np1_bin" /opt/brae_ef66d0f ""
    fi
    run_cell "DEV_brae_latest_k1_it100" brae off 1 100 1 "" "$WORK/mbs_np1_bin" /opt/brae ""
    run_cell "DEV_brae_latest_gs_k1_it100" brae off 1 100 1 "" "$WORK/mbs_np1_bin" /opt/brae "BRAE_AMG_GS=1"
    run_cell "DEV_brae_latest_tsgs_k1_it100" brae off 1 100 1 "" "$WORK/mbs_np1_bin" /opt/brae "BRAE_AMG_TSGS=1"
    run_cell "DEV_brae_latest_sa_k1_it100" brae off 1 100 1 "" "$WORK/mbs_np1_bin" /opt/brae "BRAE_AMG_SA=1"
    run_cell "DEV_brae_latest_gsdev_k1_it100" brae off 1 100 1 "" "$WORK/mbs_np1_bin" /opt/brae "BRAE_GS_DEVICE=1"

    run_cell "DEV_brae_k1_cold" brae off 1 "$ITERS" 1 "" "$WORK/mbs_np1_bin" /opt/brae ""
    rm -rf "$WORK/mbs_np1_bin_warm"
    clone_case "$WORK/mbs_np1_bin" "$WORK/mbs_np1_bin_warm"
    stamp "Building brae -partition cache for warm runs"
    (
      export PATH="/opt/brae/bin:$PATH" LD_LIBRARY_PATH="/opt/brae/lib:${LD_LIBRARY_PATH:-}"
      for _e in /opt/spumaD /opt/spumaS; do [ -d "$_e/etc" ] && { export WM_PROJECT_DIR="$_e" BRAE_FOAM_ETC="$_e/etc"; break; }; done
      CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" brae -case "$WORK/mbs_np1_bin_warm" -partition > "$WORK/brae_partition.log" 2>&1 || true
    )
    ls -la "$WORK/mbs_np1_bin_warm/constant/polyMesh/.brae_"* 2>&1 || true
    run_cell "DEV_brae_k1_warm" brae off 1 "$ITERS" 0 "" "$WORK/mbs_np1_bin_warm" /opt/brae ""

    run_cell "DEV_brae_mps_k2_cold" brae mps 2 "$ITERS" 1 "" "$WORK/mbs_np1_bin" /opt/brae ""
    run_cell "DEV_brae_mps_k3_cold" brae mps 3 "$ITERS" 1 "" "$WORK/mbs_np1_bin" /opt/brae ""
    run_cell "DEV_brae_mps_k3_warm" brae mps 3 "$ITERS" 0 "" "$WORK/mbs_np1_bin_warm" /opt/brae ""
    run_cell "DEV_brae_mps_k4_it100" brae mps 4 100 1 "" "$WORK/mbs_np1_bin" /opt/brae "" 300
  fi

  # 5. Packing screen, 100 its: SPUMA v2512 SPDP Richardson at each k in --spuma-ks, brae at each k in --brae-ks.
  #    The timed run packs whichever solver gives more cases per hour on this GPU model.
  for k in ${SPUMA_KS//,/ }; do
    m=mps; [ "$k" = 1 ] && m=off
    run_cell "DEV_spumaD_rich_k${k}_it100" spuma "$m" "$k" 100 1 "$FVS_SPUMA_RICH" "$WORK/mbs_np1_bin" /opt/brae "" 600
  done
  for k in ${BRAE_KS//,/ }; do
    m=mps; [ "$k" = 1 ] && m=off
    run_cell "DEV_brae_k${k}_it100" brae "$m" "$k" 100 1 "" "$WORK/mbs_np1_bin" /opt/brae "" 600
  done

  # 6. Install openfoam2412 (needed for np=2/np=8 decomp and/or PETSc4FOAM+AmgX)
  if [ "$SKIP_DECOMP" = "0" ] || [ "$SKIP_AMGX" = "0" ]; then
    stamp "Installing openfoam2412 + openmpi-bin"
    if ! [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
      curl -fsSL https://dl.openfoam.com/add-debian-repo.sh | bash >/dev/null 2>&1 || true
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openfoam2412 openmpi-bin >/dev/null 2>&1 || true
    fi
  fi
  if [ "$SKIP_DECOMP" = "0" ] && [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
    (
      set +u
      source /usr/lib/openfoam/openfoam2412/etc/bashrc >/dev/null 2>&1 || true
      set -u
      for np in 2 8; do
        dst="$WORK/mbs_np${np}_bin"
        rm -rf "$dst"
        cp -r "$WORK/mbs_np1_bin" "$dst"
        printf 'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\nnumberOfSubdomains %d;\nmethod scotch;\n' "$np" > "$dst/system/decomposeParDict"
        (cd "$dst" && decomposePar -force > log.decomposePar 2>&1 && rm -rf constant/polyMesh/sets 0)
        stamp "decomposed mbs_np${np}_bin ($(ls -d "$dst"/processor* | wc -l) procs)"
      done
      tar cf - -C "$WORK" mbs_np8_bin | zstd -T0 -6 -q > "$WORK/part_np8_bin.tar.zst.tmp"
      mv "$WORK/part_np8_bin.tar.zst.tmp" "$WORK/part_np8_bin.tar.zst"
      ls -lh "$WORK/part_np8_bin.tar.zst"
      touch "$WORK/part_np8_bin.tar.zst.done"
    )
    run_cell "DEV_spumaD_mpi_np2_it20" spuma mpi 2 20 1 "$FVS_SPUMA_RICH" "$WORK/mbs_np2_bin" /opt/brae ""
  elif [ -d "$WORK/mbs_np8_bin" ]; then
    # Dry-run SPUMA MPI np=8 on 1 GPU (10 its) using staged part_np8_bin to verify MPI + LD_PRELOAD + GPU selection
    run_cell "DEV_spumaD_mpi_np8_it10" spuma mpi 8 10 1 "$FVS_SPUMA_RICH" "$WORK/mbs_np8_bin" /opt/brae "" 300
  fi

  # 7. PETSc4FOAM + AmgX screen (time-capped so it cannot burn budget)
  if [ "$SKIP_AMGX" = "0" ] && [ "$(left)" -gt 600 ]; then
    amgx_tmo=$(( $(left) - 60 ))
    [ "$amgx_tmo" -gt 1800 ] && amgx_tmo=1800
    stamp "Running PETSc4FOAM+AmgX screen (timeout ${amgx_tmo}s)"
    timeout "$amgx_tmo" bash "$HERE/build_amgx_petsc.sh" --work "$WORK/amgx_work" --case "$WORK/mbs_np1_bin" --gpu "${GPU_ARR[0]}" --iters 100 --np 16 > "$WORK/amgx_probe.out" 2>&1 || true
    tail -20 "$WORK/amgx_probe.out" || true
  fi

elif [ "$MODE" = "timed" ]; then
  # Build warm cache copy once (not timed inside any run; cold runs use fresh mbs_np1_bin, warm runs use mbs_np1_bin_warm)
  # Only when a brae warm cell will run; bounded so a brae hang cannot stall a SPUMA-only session.
  if { [ "$TPUT_SOLVER" = brae ] && [ "$WARM_REPS" -gt 0 ]; } || [ $((TTS_1GPU_REPS * TTS_1GPU_WARM_REPS)) -gt 0 ]; then
    rm -rf "$WORK/mbs_np1_bin_warm"
    clone_case "$WORK/mbs_np1_bin" "$WORK/mbs_np1_bin_warm"
    stamp "Pre-building brae -partition cache for warm cells"
    (
      export PATH="/opt/brae/bin:$PATH" LD_LIBRARY_PATH="/opt/brae/lib:${LD_LIBRARY_PATH:-}"
      for _e in /opt/spumaD /opt/spumaS; do [ -d "$_e/etc" ] && { export WM_PROJECT_DIR="$_e" BRAE_FOAM_ETC="$_e/etc"; break; }; done
      CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" timeout 900 brae -case "$WORK/mbs_np1_bin_warm" -partition > "$WORK/brae_partition.log" 2>&1 || true
    )
  fi

  if [ "$TTS_FIRST" = 1 ]; then tts_cells; tput_cells; else tput_cells; tts_cells; fi
elif [ "$MODE" = "ab" ]; then
  [ -x /opt/brae_ef66d0f/bin/brae ] && [ -x /opt/brae/bin/brae ] || { stamp "PLAN-FAILED: need /opt/brae_ef66d0f and /opt/brae"; exit 3; }
  for d in /opt/brae_ef66d0f /opt/brae; do echo "$d $(cat "$d/SHA" 2>/dev/null || echo no-SHA) $(md5sum "$d/bin/brae" | cut -c1-12)"; done | tee -a "$WORK/provenance.txt"
  n=1
  for r in $(seq 1 $(( (REPS + 1) / 2 ))); do
    for b in ef66d0f cef8739 cef8739 ef66d0f; do
      d=/opt/brae; [ "$b" = ef66d0f ] && d=/opt/brae_ef66d0f
      run_cell "AB${n}_${b}_mps_k${PACK_K}_cold" brae mps "$PACK_K" "$ITERS" 1 "" "$WORK/mbs_np1_bin" "$d" ""
      n=$((n + 1))
    done
  done
elif [ "$MODE" = "tuned-ab" ]; then
  [ -x /opt/brae/bin/brae ] || { stamp "PLAN-FAILED: need /opt/brae"; exit 3; }
  FVS_TUNED="${BRAE_FVS:-$HERE/../nvidia/fvSolution.spuma.mbs}"
  [ -f "$FVS_TUNED" ] || { stamp "PLAN-FAILED: missing tuned fvSolution $FVS_TUNED"; exit 3; }
  echo "/opt/brae $(cat /opt/brae/SHA 2>/dev/null || echo no-SHA) $(md5sum /opt/brae/bin/brae | cut -c1-12)" | tee -a "$WORK/provenance.txt"
  md5sum "$FVS_TUNED" | tee -a "$WORK/provenance.txt"
  run_cell "T_brae_tuned_mps_k${PACK_K}_cold_r1" brae mps "$PACK_K" "$ITERS" 1 "$FVS_TUNED" "$WORK/mbs_np1_bin" /opt/brae ""
  run_cell "TTS_brae_tuned_1gpu_cold_r1" brae off 1 "$ITERS" 1 "$FVS_TUNED" "$WORK/mbs_np1_bin" /opt/brae ""
  if [ "$(left)" -ge 900 ]; then
    run_cell "T_brae_shipped_mps_k${PACK_K}_cold_r1" brae mps "$PACK_K" "$ITERS" 1 "" "$WORK/mbs_np1_bin" /opt/brae ""
  else
    stamp "T_brae_shipped_mps_k${PACK_K}_cold_r1 SKIPPED ($(left)s left < 900s)"
  fi
  for r in $(seq 2 "$REPS"); do
    if [ "$(left)" -ge 800 ]; then
      run_cell "T_brae_tuned_mps_k${PACK_K}_cold_r${r}" brae mps "$PACK_K" "$ITERS" 1 "$FVS_TUNED" "$WORK/mbs_np1_bin" /opt/brae ""
    else
      stamp "T_brae_tuned_mps_k${PACK_K}_cold_r${r} SKIPPED ($(left)s left < 800s)"
    fi
  done
else
  echo "bad --mode $MODE" >&2
  exit 2
fi

stamp "PLAN-END"

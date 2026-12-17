#!/usr/bin/env bash
# bench/cpu/run_epyc_baseline.sh — Dual-socket AMD EPYC Genoa/Turin OpenFOAM v2412 fp64 (-march=native) baseline.
# Measures HPC_motorbike Small (800 its, HPC committee fvSolution, n=3) plus cavity 1M, damBreak 1M, NACA 1M (n=3)
# using scotch decomposition, all physical cores pinned (1 rank/core), recording both loop wall and process wall.
set -Eeuo pipefail

STAGE_DIR="/work/stage"
OUT_DIR="/work/out"
WORK_DIR="/dev/shm/epyc_run"
REPS=3
SKIP_BUILD=0
STOP_AFTER=""
CELL_LIST=""

while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGE_DIR="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --work) WORK_DIR="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD="$2"; shift 2 ;;
    --stop-after) STOP_AFTER="$2"; shift 2 ;;  # "prep": build, prepare and decompose, then stop (validation run)
    --cells) CELL_LIST="$2"; shift 2 ;;  # "case:K:R:reps ..." replaces the default timed list (R=P means all cores)
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR" "$OUT_DIR/logs"
LOG="$OUT_DIR/epyc_baseline.log"
CELLS="$OUT_DIR/cells.out"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
trap 'log "FAILED rc=$? line=$LINENO: ${BASH_COMMAND:0:160}"' ERR
log "STARTING run_epyc_baseline.sh (reps=$REPS)"

# 1. Host & CPU provenance
ulimit -n 65536 2>/dev/null || true
export OMPI_MCA_btl_vader_single_copy_mechanism=none
lscpu > "$OUT_DIR/lscpu.txt" 2>&1 || true
numactl --hardware > "$OUT_DIR/numactl.txt" 2>&1 || true
free -h > "$OUT_DIR/free.txt" 2>&1 || true
uname -a > "$OUT_DIR/uname.txt" 2>&1 || true

# Map physical core IDs (one logical CPU per unique (SOCKET, CORE))
mapfile -t PHYS_CPUS < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | awk -F, '!seen[$3","$2]++ {print $1}')
P=${#PHYS_CPUS[@]}
SOCKETS=$(awk -F: '/Socket\(s\):/{gsub(/ /,"",$2); print $2}' "$OUT_DIR/lscpu.txt")
CPU_MODEL=$(awk -F: '/Model name:/{sub(/^ +/,"",$2); print $2; exit}' "$OUT_DIR/lscpu.txt")
RAM_GB=$(awk '/MemTotal/{printf "%.0f", $2/1048576}' /proc/meminfo)
CGROUP_MEM=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo "unknown")
CGROUP_CPU=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo "unknown")
log "HOST: cpu='$CPU_MODEL' sockets=$SOCKETS phys_cores=$P ram=${RAM_GB}GB cgroup_mem=$CGROUP_MEM cgroup_cpu=$CGROUP_CPU"
printf '%s\n' "${PHYS_CPUS[@]}" > "$OUT_DIR/phys_cpus.txt"

if [ ! -w /dev/shm ] || [ "$(df -BG --output=avail /dev/shm | tail -1 | tr -dc '0-9')" -lt 40 ]; then
  WORK_DIR="/work/epyc_run"
  log "WORK_DIR fallback to $WORK_DIR (insufficient /dev/shm)"
fi
mkdir -p "$WORK_DIR"

# 2. Build OpenFOAM v2412 fp64 with -O3 -march=native
OF_ROOT="/opt/OpenFOAM-v2412"
if [ "$SKIP_BUILD" = "0" ] && [ ! -x "$OF_ROOT/platforms/linux64GccDPInt32Opt/bin/simpleFoam" ]; then
  log "Installing build dependencies"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    build-essential flex libfl-dev bison gawk cmake zlib1g-dev libboost-system-dev libboost-thread-dev \
    libopenmpi-dev openmpi-bin libreadline-dev libncurses-dev \
    libscotch-dev libptscotch-dev libfftw3-dev curl ca-certificates zstd tar numactl hwloc python3 procps > "$OUT_DIR/logs/apt.log" 2>&1

  mkdir -p /opt
  if [ ! -d "$OF_ROOT" ]; then
    log "Downloading OpenFOAM-v2412.tgz"
    curl -fsSL "https://dl.openfoam.com/source/v2412/OpenFOAM-v2412.tgz" -o /tmp/OpenFOAM-v2412.tgz
    tar -xzf /tmp/OpenFOAM-v2412.tgz -C /opt
    rm -f /tmp/OpenFOAM-v2412.tgz
  fi

  # Use system scotch (Ubuntu 24.04 libscotch-dev places headers in /usr/include/scotch)
  cat > "$OF_ROOT/etc/prefs.sh" <<'PREFS'
export WM_MPLIB=SYSTEMOPENMPI
# -march=native through the documented wmake hooks (v2412 has no linux64Gcc/cOpt rule file to patch)
export FOAM_EXTRA_CXXFLAGS="-march=native"
export FOAM_EXTRA_CFLAGS="-march=native"
PREFS
  cat > "$OF_ROOT/etc/config.sh/scotch" <<'SCOTCH'
SCOTCH_VERSION=scotch-system
export SCOTCH_ARCH_PATH=/usr
export SCOTCH_INC_DIR=/usr/include/scotch
export SCOTCH_LIB_DIR=/usr/lib/x86_64-linux-gnu
SCOTCH

  log "Building OpenFOAM v2412 (-O3 -march=native, WM_NCOMPPROCS=$P)"
  t_b0=$(date +%s)
  (
    set +u
    source "$OF_ROOT/etc/bashrc" || true
    set -u
    export WM_NCOMPPROCS="$P"
    echo "c++FLAGS: $(wmake -show-cxxflags 2>/dev/null || echo "FOAM_EXTRA_CXXFLAGS=$FOAM_EXTRA_CXXFLAGS")" | tee -a "$LOG"
    cd "$OF_ROOT"
    ./wmake/src/Allmake > "$OUT_DIR/logs/build_wmake.log" 2>&1
    ./src/Allwmake -j "$P" > "$OUT_DIR/logs/build_src.log" 2>&1
    wmake -j "$P" libso src/parallel/decompose/scotchDecomp >> "$OUT_DIR/logs/build_src.log" 2>&1
    [ -f "$FOAM_LIBBIN/libscotchDecomp.so" ] || { echo "FATAL: libscotchDecomp.so missing"; exit 1; }
    wmake -j "$P" applications/utilities/miscellaneous/foamDictionary >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/utilities/mesh/manipulation/checkMesh >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/utilities/mesh/manipulation/renumberMesh >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/utilities/parallelProcessing/decomposePar >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/solvers/basic/potentialFoam >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/solvers/incompressible/simpleFoam >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/solvers/incompressible/icoFoam >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/solvers/multiphase/interFoam >> "$OUT_DIR/logs/build_apps.log" 2>&1
    wmake -j "$P" applications/solvers/compressible/rhoSimpleFoam >> "$OUT_DIR/logs/build_apps.log" 2>&1
  )
  log "OpenFOAM v2412 native build finished in $(( $(date +%s) - t_b0 )) s"
fi

set +u
source "$OF_ROOT/etc/bashrc" || true
set -u
gcc --version | awk 'NR==1{print}' | tee "$OUT_DIR/compiler.txt"
which simpleFoam icoFoam interFoam rhoSimpleFoam decomposePar renumberMesh | tee -a "$LOG"

# 3. Unpack and prepare cases
BASE="$WORK_DIR/base"
mkdir -p "$BASE"

extract_case() {
  local tarfile="$1" dst="$2"
  rm -rf "$dst"
  mkdir -p "$dst"
  local tmp="$WORK_DIR/_extract_$$"
  rm -rf "$tmp" && mkdir -p "$tmp"
  tar --zstd -xf "$tarfile" -C "$tmp"
  # Find directory containing system/controlDict
  local found
  found=$(find "$tmp" -maxdepth 3 -path "*/system/controlDict" -printf '%h\n' | awk 'NR==1{print}')
  found=$(dirname "$found")
  cp -a "$found/." "$dst/"
  rm -rf "$tmp"
}

prep_mbs() {
  [ -f "$BASE/mbs_gamg/.ready" ] && return
  log "Preparing HPC_motorbike Small (HPC committee GAMG fvSolution, 800 its)"
  extract_case "$STAGE_DIR/part_np1_bin.tar.zst" "$BASE/mbs_gamg"
  (
    cd "$BASE/mbs_gamg"
    rm -rf processor* dynamicCode postProcessing
    foamDictionary -entry endTime -set 800 system/controlDict >/dev/null
    foamDictionary -entry writeControl -set timeStep system/controlDict >/dev/null
    foamDictionary -entry writeInterval -set 800 system/controlDict >/dev/null
    foamDictionary -entry purgeWrite -set 0 system/controlDict >/dev/null
    foamDictionary -entry writeFormat -set binary system/controlDict >/dev/null
    # Ensure HPC committee GAMG pressure solver (keep forceCoeffsAll for Cd/Cl verification)
    foamDictionary -entry solvers.p -set '{solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01;}' system/fvSolution >/dev/null
    foamDictionary -entry solvers.Phi -set '{solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0.01;}' system/fvSolution >/dev/null
    cp system/fvSolution "$OUT_DIR/logs/mbs_gamg.fvSolution"
    cp system/controlDict "$OUT_DIR/logs/mbs_gamg.controlDict"
    md5sum system/fvSolution system/fvSchemes system/controlDict constant/polyMesh/owner 0/U 0/p 0/k 0/omega 0/nut \
      > "$OUT_DIR/mbs_md5.txt" 2>/dev/null || true
  )
  touch "$BASE/mbs_gamg/.ready"
}

prep_1m() {
  local name="$1" tarfile="$2" endtime="$3" writeint="$4"
  [ -f "$BASE/$name/.ready" ] && return
  [ -f "$tarfile" ] || { log "WARN: missing $tarfile, skipping $name"; return; }
  log "Preparing $name from $(basename "$tarfile")"
  extract_case "$tarfile" "$BASE/$name"
  (
    cd "$BASE/$name"
    rm -rf processor* dynamicCode postProcessing
    foamDictionary -entry functions -remove system/controlDict >/dev/null 2>&1 || true
    foamDictionary -entry endTime -set "$endtime" system/controlDict >/dev/null
    foamDictionary -entry writeControl -set timeStep system/controlDict >/dev/null
    foamDictionary -entry writeInterval -set "$writeint" system/controlDict >/dev/null
    foamDictionary -entry writeFormat -set binary system/controlDict >/dev/null
    foamDictionary -entry purgeWrite -set 0 system/controlDict >/dev/null
  )
  touch "$BASE/$name/.ready"
}

prep_mbs
prep_1m cav1M "$STAGE_DIR/cav1M.tar.zst" 0.015 15
prep_1m db1m  "$STAGE_DIR/db1m.tar.zst"  0.012 600
prep_1m naca  "$STAGE_DIR/naca1Mb.tar.zst" 100 100

if [ -f "$BASE/naca/.ready" ] && [ ! -f "$BASE/nacaP/.ready" ]; then
  rm -rf "$BASE/nacaP"
  cp -a "$BASE/naca" "$BASE/nacaP"
  rm -f "$BASE/nacaP/.ready"
  (
    cd "$BASE/nacaP"
    foamDictionary -entry solvers.p -set '{solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0.01;}' system/fvSolution >/dev/null
  )
  touch "$BASE/nacaP/.ready"
fi

decomp() {
  local name="$1" np="$2"
  [ -f "$BASE/$name/.ready" ] || return
  local dst="$BASE/${name}_np${np}"
  [ -f "$dst/.ready" ] && return
  log "Decomposing $name -> np=$np (scotch)"
  rm -rf "$dst"
  cp -a "$BASE/$name" "$dst"
  rm -f "$dst/.ready"
  (
    cd "$dst"
    cat > system/decomposeParDict <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}
numberOfSubdomains $np;
method          scotch;
EOF
    decomposePar -force > log.decomposePar 2>&1
    rm -rf constant/polyMesh/sets
  )
  touch "$dst/.ready"
}

# Build core list slice helper: slice K*R physical CPUs from PHYS_CPUS
cpu_slice() {
  local start="$1" count="$2"
  local out="" i
  for ((i=start; i<start+count; i++)); do
    [ -n "$out" ] && out+=","
    out+="${PHYS_CPUS[$i]}"
  done
  echo "$out"
}

sample_freq_mhz() {
  if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq ]; then
    awk '{s+=$1; n++} END{if(n>0) printf "%.0f", s/n/1000; else print "NA"}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null
  else
    awk -F: '/cpu MHz/{s+=$2; n++} END{if(n>0) printf "%.0f", s/n; else print "NA"}' /proc/cpuinfo
  fi
}

run_cell() {
  local name="$1" K="$2" R="$3" reps="$4"
  local src="$BASE/${name}_np${R}"
  [ "$R" = "1" ] && src="$BASE/${name}"
  [ -f "$src/.ready" ] || { log "SKIP $name ${K}x${R}: not ready"; return; }
  local app
  app=$(foamDictionary -entry application -value "$src/system/controlDict")

  for rep in $(seq 1 "$reps"); do
    local rundir="$WORK_DIR/run_${name}_${K}x${R}_r${rep}"
    rm -rf "$rundir"
    mkdir -p "$rundir"
    for k in $(seq 0 $((K-1))); do
      cp -a "$src" "$rundir/c$k"
    done

    local l0 freq0 freq_mid
    l0=$(cut -d' ' -f1 /proc/loadavg)
    freq0=$(sample_freq_mhz)
    local t0=$EPOCHREALTIME

    # Launch K concurrent cases, each pinned to R disjoint physical cores
    local pids=()
    for k in $(seq 0 $((K-1))); do
      local cstart=$((k * R))
      (
        cd "$rundir/c$k"
        if [ "$R" = "1" ]; then
          taskset -c "${PHYS_CPUS[$cstart]}" "$app" 2>&1 \
            | tee log \
            | awk '/^Time = |^End$/{cmd="date +%s.%6N"; cmd | getline ts; close(cmd); print ts, $0; fflush()}' > stamps
        else
          # Build explicit rankfile / wrapper pinning rank r to PHYS_CPUS[cstart+r]
          local cmap
          cmap=$(cpu_slice "$cstart" "$R")
          mpirun --allow-run-as-root --oversubscribe -np "$R" --bind-to none \
            bash -c 'IFS=, read -ra C <<< "$1"; exec taskset -c "${C[$OMPI_COMM_WORLD_RANK]}" "$2" -parallel' _ "$cmap" "$app" 2>&1 \
            | tee log \
            | awk '/^Time = |^End$/{cmd="date +%s.%6N"; cmd | getline ts; close(cmd); print ts, $0; fflush()}' > stamps
        fi
      ) &
      pids+=($!)
    done

    # Sample CPU frequency mid-run
    (sleep 5; sample_freq_mhz > "$rundir/freq_mid.txt" 2>/dev/null || true) &
    local fpid=$!
    local rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    kill "$fpid" 2>/dev/null || true; wait "$fpid" 2>/dev/null || true
    local t1=$EPOCHREALTIME
    freq_mid=$(cat "$rundir/freq_mid.txt" 2>/dev/null || sample_freq_mhz)
    local l1
    l1=$(cut -d' ' -f1 /proc/loadavg)

    local first="9999999999" last="0" ok=0 loops="" steps=""
    for k in $(seq 0 $((K-1))); do
      local a b
      a=$(grep -m1 " Time = " "$rundir/c$k/stamps" | cut -d' ' -f1 || true)
      b=$(grep " End$" "$rundir/c$k/stamps" | tail -n1 | cut -d' ' -f1 || true)
      if [ -n "$a" ] && [ -n "$b" ]; then
        ok=$((ok + 1))
        loops="$loops $(awk "BEGIN{printf \"%.2f\", $b-$a}")"
        steps="$steps $(grep -c " Time = " "$rundir/c$k/stamps")"
        first=$(awk "BEGIN{printf \"%.6f\", ($a<$first)?$a:$first}")
        last=$(awk "BEGIN{printf \"%.6f\", ($b>$last)?$b:$last}")
      else
        loops="$loops FAIL"
      fi
    done

    local loop_ms proc_ms
    loop_ms=$(awk "BEGIN{printf \"%.2f\", $last-$first}")
    proc_ms=$(awk "BEGIN{printf \"%.2f\", $t1-$t0}")
    local line="CELL $(date -u +%FT%TZ) case=$name cases=$K ranks=$R rep=$rep load1_before=$l0 load1_after=$l1 freq_mhz=$freq_mid rc=$rc app=$app ended=$ok/$K loop_makespan_s=$loop_ms process_makespan_s=$proc_ms loops_s=[${loops# }] steps=[${steps# }]"
    echo "$line" | tee -a "$CELLS" "$LOG"

    # Save c0 log and forceCoeffs for rep 1 (and all reps of mbs_gamg)
    local ldst="$OUT_DIR/logs/${name}_${K}x${R}_r${rep}"
    mkdir -p "$ldst"
    cp "$rundir/c0/log" "$ldst/log.c0" 2>/dev/null || true
    cp "$rundir/c0/stamps" "$ldst/stamps.c0" 2>/dev/null || true
    if [ -d "$rundir/c0/postProcessing" ]; then
      cp -a "$rundir/c0/postProcessing" "$ldst/"
    fi
    rm -rf "$rundir"
  done
}

# 4. Decompose for full-node TTS (1 x P) and throughput packing
# Choose clean divisors of P for throughput packing on 1M cases
PACK_K=8
while [ "$PACK_K" -gt 1 ] && [ $((P % PACK_K)) -ne 0 ]; do PACK_K=$((PACK_K / 2)); done
PACK_R=$((P / PACK_K))
HALF_R=$((P / 2))

decomp mbs_gamg "$P"
[ $((P % 2)) -eq 0 ] && decomp mbs_gamg "$HALF_R"
for c in cav1M db1m naca nacaP; do
  decomp "$c" "$P"
  [ "$PACK_K" -gt 1 ] && decomp "$c" "$PACK_R"
done

if [ "$STOP_AFTER" = "prep" ]; then
  ls -d "$BASE"/*/ | tee -a "$LOG"
  log "=== DONE === (stop-after prep)"
  exit 0
fi

# 5. Timed runs (n=REPS each)
log "=== TIMED CPU BASELINES (P=$P physical cores, PACK=${PACK_K}x${PACK_R}, REPS=$REPS) ==="
if [ -n "$CELL_LIST" ]; then
  log "cell list: $CELL_LIST"
  for spec in $CELL_LIST; do
    IFS=: read -r c k r n <<< "$spec"
    [ "$r" = "P" ] && r=$P
    run_cell "$c" "$k" "$r" "$n"
  done
  log "=== DONE ==="
  exit 0
fi
run_cell mbs_gamg 1 "$P" "$REPS"
[ $((P % 2)) -eq 0 ] && run_cell mbs_gamg 2 "$HALF_R" "$REPS"
run_cell cav1M 1 "$P" "$REPS"
[ "$PACK_K" -gt 1 ] && run_cell cav1M "$PACK_K" "$PACK_R" "$REPS"
run_cell db1m 1 "$P" "$REPS"
[ "$PACK_K" -gt 1 ] && run_cell db1m "$PACK_K" "$PACK_R" "$REPS"
run_cell nacaP 1 "$P" "$REPS"
[ "$PACK_K" -gt 1 ] && run_cell nacaP "$PACK_K" "$PACK_R" "$REPS"
run_cell naca 1 "$P" 1

# 6. Check renumberMesh -overwrite effect on HPC_motorbike Small (RT-05 audit)
if [ -f "$BASE/mbs_gamg/.ready" ]; then
  log "Testing renumberMesh -overwrite on mbs_gamg (1x$P)"
  rm -rf "$BASE/mbs_gamg_renum"
  cp -a "$BASE/mbs_gamg" "$BASE/mbs_gamg_renum"
  rm -f "$BASE/mbs_gamg_renum/.ready"
  (
    cd "$BASE/mbs_gamg_renum"
    renumberMesh -overwrite > "$OUT_DIR/logs/renumberMesh.log" 2>&1 || true
  )
  touch "$BASE/mbs_gamg_renum/.ready"
  decomp mbs_gamg_renum "$P"
  run_cell mbs_gamg_renum 1 "$P" 1
fi

log "=== DONE ==="

#!/bin/bash
# Run one HPC_motorbike Small (or other OpenFOAM) case on GPU using stock brae, SPUMA, or PETSc4FOAM+AmgX.
# Records cold/warm process wall, solver loop wall, startup phase timestamps, per-iteration timing, 1 s nvidia-smi
# telemetry, and OpenFOAM forceCoeffsAll history for Cd/Cl grading.
#
# Usage:
#   run_case.sh --solver brae|spuma|amgx --case <dir> --iters <N> [--gpu <id[,id...]>] [--np <N>]
#               [--pool <GiB>] [--fvsolution <file>] [--fo <0|1|name|all>] [--write <0|1>]
#               [--cold <0|1>] [--brae-dir </opt/brae>] [--spuma-dir </opt/spumaD>] [--bfx <lib.so>]
#               [--amgx-cfg <json>] [--timeout <sec>]
set -euo pipefail

SOLVER=""
CASE_DIR=""
ITERS=800
GPUS="0"
NP=1
POOL=60
FVS=""
FO=1
WRITE=1
COLD=1
BRAE_DIR="/opt/brae"
SPUMA_DIR="/opt/spumaD"
BFX=""
AMGX_CFG=""
TMO=0
APP="simpleFoam"

while [ $# -gt 0 ]; do
  case "$1" in
    --solver)     SOLVER="$2"; shift 2 ;;
    --case)       CASE_DIR="$2"; shift 2 ;;
    --iters)      ITERS="$2"; shift 2 ;;
    --gpu)        GPUS="$2"; shift 2 ;;
    --np)         NP="$2"; shift 2 ;;
    --pool)       POOL="$2"; shift 2 ;;
    --fvsolution) FVS="$2"; shift 2 ;;
    --fo)         FO="$2"; shift 2 ;;
    --write)      WRITE="$2"; shift 2 ;;
    --cold)       COLD="$2"; shift 2 ;;
    --brae-dir)   BRAE_DIR="$2"; shift 2 ;;
    --spuma-dir)  SPUMA_DIR="$2"; shift 2 ;;
    --bfx)        BFX="$2"; shift 2 ;;
    --amgx-cfg)   AMGX_CFG="$2"; shift 2 ;;
    --timeout)    TMO="$2"; shift 2 ;;
    --app)        APP="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$SOLVER" ] && [ -n "$CASE_DIR" ] || { echo "need --solver and --case" >&2; exit 2; }
cd "$CASE_DIR"

[ -n "$FVS" ] && cp "$FVS" system/fvSolution
[ -n "$AMGX_CFG" ] && cp "$AMGX_CFG" system/amgxOptions

END=$(awk -v n="$ITERS" '$1 == "deltaT" {gsub(";", "", $2); printf "%.10g", n * $2}' system/controlDict)
WI=100000
[ "$WRITE" = "1" ] && WI="$ITERS"
sed -i -E \
  "s/^endTime .*/endTime ${END:?no deltaT in controlDict};/; s/^writeControl .*/writeControl timeStep;/; s/^writeInterval .*/writeInterval $WI;/; s/^writeFormat .*/writeFormat binary;/" \
  system/controlDict

NOFO="-noFunctionObjects"
FO_KEEP="$FO"
[ "$FO_KEEP" = "1" ] && FO_KEEP="forceCoeffsAll"
[ "$FO_KEEP" != "0" ] && NOFO=""
[ "$SOLVER" = "brae" ] && [ "$FO_KEEP" = "0" ] && FO_KEEP="-"

if [ "$FO_KEEP" != "0" ] && [ "$FO_KEEP" != "all" ]; then
  python3 - "$FO_KEEP" <<'PY'
import re, sys
t = open("system/controlDict").read()
if "\nfunctions" in t:
    i = t.index("\nfunctions")
    parts = []
    for n in sys.argv[1].split(","):
        if n == "-":
            continue
        m = re.search(r"\n\s*%s\s*(\n    \{.*?\n    \}|\{[^{}]*\})[^\n]*" % re.escape(n), t[i:], re.S)
        if m:
            parts.append(m.group(0))
    open("system/controlDict", "w").write(t[:i] + "\nfunctions\n{" + "".join(parts) + "\n}\n")
PY
fi

# Per-cell input record: the exact dicts this run solved with (RT-24).
md5sum system/fvSolution system/fvSchemes system/controlDict > dicts.md5

nvidia-smi -i "$GPUS" \
  --query-gpu=index,timestamp,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used \
  --format=csv,noheader -lms 1000 > gpu.csv 2>/dev/null &
SMI=$!

cleanup() {
  kill "$SMI" "${NANW:-}" "${STW:-}" 2>/dev/null || true
}
trap cleanup EXIT

t0=$(date +%s.%N)

if [ "$SOLVER" = "brae" ]; then
  [ "$NP" = "1" ] || { echo "brae is single-GPU only (NP=$NP)" >&2; exit 2; }
  export PATH="$BRAE_DIR/bin:$PATH"
  export LD_LIBRARY_PATH="$BRAE_DIR/lib:${LD_LIBRARY_PATH:-}"
  for _e in "$SPUMA_DIR" /opt/spumaD /opt/spumaP /opt/spumaS /usr/lib/openfoam/openfoam2412; do
    [ -d "$_e/etc" ] && { export WM_PROJECT_DIR="$_e" BRAE_FOAM_ETC="$_e/etc"; break; }
  done
  if [ "$COLD" = "1" ]; then
    rm -f constant/polyMesh/.brae_*
  fi
  export CUDA_VISIBLE_DEVICES="$GPUS"
  if [ "$TMO" -gt 0 ]; then
    timeout -s TERM "$TMO" brae -case . > log.simpleFoam 2>&1 &
  else
    brae -case . > log.simpleFoam 2>&1 &
  fi
elif [ "$SOLVER" = "spuma" ]; then
  P=$(ls -d "$SPUMA_DIR"/platforms/linux64Nvidia*Int32Opt | head -1)
  set --
  set +u
  export WM_COMPILER=Nvidia
  # shellcheck disable=SC1091
  source "$SPUMA_DIR/etc/bashrc" >/dev/null 2>&1 || true
  set -u
  HV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  CV=$(ls /opt/nvrt/compat/libcuda.so.*.* 2>/dev/null | head -1 | sed 's/.*libcuda.so.//')
  COMPAT="/opt/nvrt/compat:"
  [ -n "$CV" ] && [ "$(printf '%s\n' "$HV" "$CV" | sort -V | head -1)" = "$CV" ] && COMPAT=""
  export PATH="$P/bin:$PATH"
  export LD_LIBRARY_PATH="${COMPAT}/opt/nvrt:$P/lib/sys-openmpi:$P/lib:${LD_LIBRARY_PATH:-}"
  POOLOPT="-pool fixedSizeMemoryPool -poolSize $POOL"
  [ "$POOL" = "dummy" ] && POOLOPT="-pool dummyMemoryPool"
  PRE=""
  [ -n "$BFX" ] && [ -f "$BFX" ] && PRE="$BFX"
  if [ "$NP" -gt 1 ]; then
    # Map each MPI local rank to its assigned GPU in --gpu list (preserves CUDA_VISIBLE_DEVICES per rank).
    cat > _rank_exec.sh <<EOF
#!/bin/bash
IFS=, read -ra _G <<< "$GPUS"
_R=\${OMPI_COMM_WORLD_LOCAL_RANK:-0}
export CUDA_VISIBLE_DEVICES=\${_G[\$((_R % \${#_G[@]}))]}
${PRE:+export LD_PRELOAD="$PRE"}
exec $APP -parallel $NOFO $POOLOPT
EOF
    chmod +x _rank_exec.sh
    CMD=(mpirun -np "$NP" --allow-run-as-root --oversubscribe --bind-to none -x PATH -x LD_LIBRARY_PATH ./_rank_exec.sh)
    if [ "$TMO" -gt 0 ]; then
      timeout -s TERM "$TMO" "${CMD[@]}" > log.simpleFoam 2>&1 &
    else
      "${CMD[@]}" > log.simpleFoam 2>&1 &
    fi
  else
    export CUDA_VISIBLE_DEVICES="$GPUS"
    if [ "$TMO" -gt 0 ]; then
      LD_PRELOAD="$PRE" timeout -s TERM "$TMO" "$APP" $NOFO $POOLOPT > log.simpleFoam 2>&1 &
    else
      LD_PRELOAD="$PRE" "$APP" $NOFO $POOLOPT > log.simpleFoam 2>&1 &
    fi
  fi
elif [ "$SOLVER" = "amgx" ]; then
  set --
  set +u
  # shellcheck disable=SC1091
  source /usr/lib/openfoam/openfoam2412/etc/bashrc >/dev/null 2>&1 || true
  set -u
  export CUDA_VISIBLE_DEVICES="$GPUS"
  export LD_LIBRARY_PATH="/opt/amgx/lib:/opt/petsc4foam/lib:${FOAM_USER_LIBBIN:-}:${LD_LIBRARY_PATH:-}"
  if [ "$NP" -gt 1 ]; then
    CMD=(mpirun -np "$NP" --allow-run-as-root --bind-to core "$APP" -parallel $NOFO)
  else
    CMD=("$APP" $NOFO)
  fi
  if [ "$TMO" -gt 0 ]; then
    timeout -s TERM "$TMO" "${CMD[@]}" > log.simpleFoam 2>&1 &
  else
    "${CMD[@]}" > log.simpleFoam 2>&1 &
  fi
else
  echo "unknown solver: $SOLVER" >&2
  exit 2
fi

SF=$!
trap 'kill -TERM "$SF" 2>/dev/null || true; cleanup' TERM

(
  while sleep 10; do
    if grep -qi "residual = -\?nan" log.simpleFoam 2>/dev/null; then
      echo "NaN detected, stopping" >> log.simpleFoam
      kill -TERM "$SF" 2>/dev/null || true
      break
    fi
  done
) &
NANW=$!

(
  while kill -0 "$SF" 2>/dev/null && ! grep -q "^Time = 2$" log.simpleFoam 2>/dev/null; do
    awk -v a="$(date +%s.%N)" -v b="$t0" -v n="$(wc -l < log.simpleFoam 2>/dev/null || echo 0)" \
      'BEGIN{printf "%.2f\t%d\n", a - b, n}'
    sleep 0.5
  done > start.tsv
) &
STW=$!

set +e
wait "$SF"
rc=$?
while kill -0 "$SF" 2>/dev/null; do
  wait "$SF"
  rc=$?
done
set -e
t1=$(date +%s.%N)
cleanup

awk '/^Time = /{t=$3} /^ExecutionTime/{ct=0; for(i=1;i<NF;i++) if($i=="ClockTime" && $(i+1)=="=") ct=$(i+2); print t"\t"$3"\t"ct}' log.simpleFoam > iters.tsv 2>/dev/null || true

python3 - "$CASE_DIR" "$SOLVER" "$t0" "$t1" "$rc" "$ITERS" "$COLD" <<'PY' | tee summary.txt
import re, statistics as st, sys
C, solver, t0, t1, rc, want, cold = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
rows = []
for line in open("iters.tsv"):
    p = line.split()
    if len(p) >= 2:
        rows.append((float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0))
dt = [b[1] - a[1] for a, b in zip(rows, rows[1:]) if b[1] >= a[1]]
warm = dt[len(dt) // 5:] or [0.0]
log = open("log.simpleFoam", errors="replace").read()
n_nan = len(re.findall(r"residual = -?nan", log, re.I))
loop_s = rows[-1][2] if rows and rows[-1][2] > 0 else (rows[-1][1] if rows else 0.0)
print(f"{C} solver={solver} cold={cold} rc={rc} iters={len(rows)}/{want} nan={n_nan} "
      f"wall={t1-t0:.2f}s loop={loop_s:.1f}s first_it={rows[0][1] if rows else 0:.2f}s "
      f"s/iter_med={st.median(warm):.4f} s/iter_mean={st.mean(warm):.4f}")
PY
exit "$rc"

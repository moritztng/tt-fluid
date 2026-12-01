#!/bin/bash
# A SPUMA solver (APP env, default simpleFoam) on one GPU, or one rank per GPU, on a case initialised on the CPU.
# Usage: spuma_run.sh <case-dir> <iters> <pool-GiB|dummy> [fvSolution-file] [function-objects 0|1|<name>|all] [writeInterval]
# <iters> is solver steps: endTime becomes <iters> x the case's deltaT, so a transient case (icoFoam, pisoFoam,
# pimpleFoam) runs that many time steps and a steady one that many SIMPLE its.
# writeInterval = <iters> writes the final fields once, in binary: the counterpart of the state download a
# Tenstorrent run is charged. The default (100000) writes nothing.
# pool "dummy" = SPUMA's dummyMemoryPool (one cudaMallocManaged per allocation). The run starts from the latest time.
# Expects a SPUMA runtime bundle under /opt (SPUMA env: spumaM = fp64, spumaS = SPDP mixed; plus /opt/nvrt) and its
# bound() fix lib (BFX env, default libspumaBoundFix.so beside this script).
# Function objects are off by default (-noFunctionObjects). With 1 only forceCoeffsAll is kept, with <name> (or a comma list) only
# those, with "all" the case's own set runs unchanged; postProcessing/ then carries the history the grade reads. On the
# motorbike case only forceCoeffsAll is kept (the case's coded wallClockTimeStatistics
# needs a compiler; probes/minMax/wallShearStress are extra work the GPU is spared, which flatters NVIDIA, not us). A NaN in the log stops the solver at once (SIGTERM).
# NP (env, default 1) > 1 runs a decomposed case with one MPI rank per GPU (MPIRUN names the launcher).
# BRAE=1 (env) runs the same case with brae instead (github.com/simd-ai/brae, the bundle brae_build.sh packs, unpacked
# under /opt/brae): one GPU, no pool, no fix lib; brae always solves p with its own AMG-preconditioned CG, so the
# fvSolution file only sets the other equations. With function objects off the case's functions block is emptied.
# WRAP (env) prefixes the solver with a profiler command. Writes log.simpleFoam (whatever the solver), gpu.csv (1 s nvidia-smi samples), start.tsv, iters.tsv and summary.txt in the case.
set -u
C=$1; IT=$2; POOL=$3; FVS=${4:-}; FO=${5:-0}; WI=${6:-100000}; APP=${APP:-simpleFoam}
BF=${BFX:-$(cd $(dirname $0) && pwd)/libspumaBoundFix.so}  # boundfix/: SPUMA's device min() misses negative cells
S=/opt/${SPUMA:-spumaM}
cd $C
[ -n "$FVS" ] && cp $FVS system/fvSolution
END=$(awk -v n=$IT '$1 == "deltaT" {gsub(";", "", $2); printf "%.10g", n * $2}' system/controlDict)
sed -i -E "s/^endTime .*/endTime ${END:?no deltaT in controlDict};/; s/^writeControl .*/writeControl timeStep;/; s/^writeInterval .*/writeInterval $WI;/; s/^writeFormat .*/writeFormat binary;/" system/controlDict
if [ -n "${BRAE:-}" ]; then
  APP=brae; export PATH=/opt/brae/bin:$PATH LD_LIBRARY_PATH=/opt/brae/lib:${LD_LIBRARY_PATH:-}
  for _e in /opt/${SPUMA:-spumaD} /opt/spumaD /opt/spumaP /opt/spumaS /opt/spumaM; do
    [ -d "$_e/etc" ] && { export WM_PROJECT_DIR="$_e" BRAE_FOAM_ETC="$_e/etc"; break; }
  done
  which brae || { echo "no brae under /opt/brae (brae_build.sh packs it)"; exit 127; }; ldd /opt/brae/bin/brae | grep "not found"
else
if [ -n "${SPUMA_THERMO_HOST:-}" ] && [ -f constant/thermophysicalProperties ]; then
  # SPUMA v2512 deviceHeThermo::init hits CUDA illegal memory access on hePsiThermo/heRhoThermo;
  # basicThermo.C:129 accepts `device false;` in thermoType to keep FV/linear solves on GPU with host thermo.
  python3 - <<'PY'
import re
p = "constant/thermophysicalProperties"
t = open(p).read()
if "device" not in t:
    t2 = re.sub(r"(thermoType\s*\{)", r"\1\n    device          false;", t, count=1)
    open(p + ".tmp", "w").write(t2)
    import os; os.replace(p + ".tmp", p)
PY
fi
P=$(ls -d $S/platforms/linux64Nvidia*Int32Opt | head -1)
set --  # OpenFOAM's bashrc reads positional arguments as config overrides
set +u; export WM_COMPILER=Nvidia; source $S/etc/bashrc >/dev/null 2>&1; set -u
# NVHPC 26.9 links CUDA 13.3; an older host driver takes the bundled forward-compat libcuda, a newer one must not
# (compat 610.43 under host 610.57: SIGFPE before "Create time", 2026-10-12).
HV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); CV=$(ls /opt/nvrt/compat/libcuda.so.*.* | sed 's/.*libcuda.so.//')
COMPAT=/opt/nvrt/compat:; [ "$(printf '%s\n' $HV $CV | sort -V | head -1)" = "$CV" ] && COMPAT=
export PATH=$P/bin:$PATH LD_LIBRARY_PATH=$COMPAT/opt/nvrt:$P/lib/sys-openmpi:$P/lib:${LD_LIBRARY_PATH:-}
which $APP || { echo "no $APP in the bundle (apps_build.sh adds a solver)"; exit 127; }; ldd $P/bin/$APP | grep "not found"
fi
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=index,timestamp,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv,noheader \
  -lms 1000 > gpu.csv &
SMI=$!
NOFO=-noFunctionObjects
[ "$FO" = 1 ] && FO=forceCoeffsAll
[ "$FO" != 0 ] && NOFO=
[ -n "${BRAE:-}" ] && [ "$FO" = 0 ] && FO=-   # brae has no -noFunctionObjects: keep none
[ "$FO" != 0 ] && [ "$FO" != all ] && python3 - $FO <<'PY'
import re, sys
t = open("system/controlDict").read()
if "\nfunctions" in t:
    i = t.index("\nfunctions")
    # a block is "name\n    {...\n    }" or inline "name { ... }" without nested braces
    blk = "".join(re.search(r"\n\s*%s\s*(\n    \{.*?\n    \}|\{[^{}]*\})[^\n]*" % re.escape(n), t[i:], re.S).group(0)
                  for n in sys.argv[1].split(",") if n != "-")
    open("system/controlDict", "w").write(t[:i] + "\nfunctions\n{" + blk + "\n}\n")
PY
t0=$(date +%s.%N)
POOLOPT="-pool fixedSizeMemoryPool -poolSize $POOL"; [ "$POOL" = dummy ] && POOLOPT="-pool dummyMemoryPool"
PRE=""; [ -f $BF ] && PRE=$BF && echo "LD_PRELOAD $BF"
NP=${NP:-1}
if [ -n "${BRAE:-}" ]; then
  [ $NP = 1 ] || { echo "brae runs one case on one GPU, NP=$NP refused"; exit 2; }
  brae -case . > log.simpleFoam 2>&1 &
elif [ $NP -gt 1 ]; then
  # the fix lib goes to the ranks only (-x VAR=value), mpirun itself cannot load it
  ${MPIRUN:-mpirun} -np $NP --allow-run-as-root --bind-to none ${PRE:+-x LD_PRELOAD=$PRE} -x PATH -x LD_LIBRARY_PATH \
    $APP -parallel $NOFO $POOLOPT > log.simpleFoam 2>&1 &
elif [ -n "${WRAP:-}" ]; then  # a profiler wrapper; the fix lib goes to simpleFoam only, not the profiler
  $WRAP ${PRE:+-e LD_PRELOAD=$PRE} $APP $NOFO $POOLOPT > log.simpleFoam 2>&1 &
else
  LD_PRELOAD=$PRE $APP $NOFO $POOLOPT > log.simpleFoam 2>&1 &
fi
SF=$!; trap 'kill -TERM $SF' TERM   # an outer timeout still gets the summary
( while sleep 10; do
    grep -qi "residual = -\?nan" log.simpleFoam && { echo "NaN at $(grep -c '^Time =' log.simpleFoam), stopping"; kill -TERM $SF; break; }
  done ) &
NANW=$!
# start.tsv: seconds since launch and lines in the log, twice a second until SIMPLE it 2. With the line numbers of
# "Create mesh", "Reading field p", "patchDistMethod" it splits the start into mesh read, field read and wall distance.
( while kill -0 $SF 2>/dev/null && ! grep -q "^Time = 2$" log.simpleFoam; do
    awk -v a=$(date +%s.%N) -v b=$t0 -v n=$(wc -l < log.simpleFoam) 'BEGIN{printf "%.1f\t%d\n", a - b, n}'; sleep 0.5
  done > start.tsv ) &
STW=$!
# The wall ends when the solver exits, not at the next poll (the poll used to add up to 10 s to every makespan).
wait $SF; rc=$?; while kill -0 $SF 2>/dev/null; do wait $SF; rc=$?; done   # a trapped TERM returns from wait early
echo "$APP rc=$rc"
t1=$(date +%s.%N)
kill $SMI $NANW $STW 2>/dev/null
awk '/^Time = /{t=$3} /^ExecutionTime/{print t"\t"$3}' log.simpleFoam > iters.tsv
python3 - "$C" "$t0" "$t1" <<'EOF' | tee summary.txt
import sys, statistics as st
C, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
rows = [tuple(map(float, l.split())) for l in open("iters.tsv")]
dt = [b[1] - a[1] for a, b in zip(rows, rows[1:])]
warm = dt[len(dt) // 5:] or [0]
print(f"{C} iters={len(rows)} wall={t1-t0:.1f}s first_it={rows[0][1] if rows else 0:.1f}s s/iter median={st.median(warm):.4f} "
      f"mean={st.mean(warm):.4f} min={min(warm):.4f} max={max(warm):.4f}")
EOF

#!/bin/bash
# Turn a kOmegaSST case that has written time <T> into a kEpsilon restart: epsilon = 0.09 k omega in <T>/, and the
# kEpsilon turbulenceProperties and fvSchemes installed. flx-small's protocol (kEpsilon from the potentialFoam start
# diverges in OpenFOAM fp64, from a developed SST field it holds).
# Usage: ke_switch.sh <case-dir> <T> <ke-dir>     ke-dir holds turbulenceProperties, fvSchemes and epsilon.0 (the
# case's 0/epsilon: boundary conditions with a uniform internalField). Serial case, binary fields (spuma_run.sh
# writes them with writeInterval = <T>). Then: spuma_run.sh <case-dir> <T + n> ... runs n kEpsilon its from <T>.
set -eu
C=$1; T=$2; KE=$3
python3 - "$C/$T" "$KE/epsilon.0" <<'PY'
import re, sys, numpy as np
d, tmpl = sys.argv[1:]
def internal(name):
    b = open(f"{d}/{name}", "rb").read()
    w = int(re.search(rb'arch\s+"LSB;label=32;scalar=(\d+)"', b).group(1))
    m = re.search(rb"internalField\s+nonuniform List<scalar>\s*\n(\d+)\n\(", b)
    return np.frombuffer(b, f"<f{w // 8}", int(m.group(1)), m.end()).astype("<f8"), w
(k, w), (om, _) = internal("k"), internal("omega")
e = 0.09 * k * om
assert len(k) == len(om) and np.isfinite(e).all() and e.min() > 0, "k or omega not positive and finite"
t = open(tmpl, "rb").read()
t, n1 = re.subn(rb"(format\s+)ascii;", rb'\1binary;\n    arch        "LSB;label=32;scalar=%d";' % w, t, count=1)
m = re.search(rb"internalField\s+uniform [^;]+;", t)
assert n1 == 1 and m, "epsilon template is not an ascii field with a uniform internalField"
open(f"{d}/epsilon", "wb").write(t[:m.start()] + b"internalField   nonuniform List<scalar> \n%d\n(" % len(e)
                                 + e.astype(f"<f{w // 8}").tobytes() + b")\n;" + t[m.end():])
print(f"epsilon written: {len(e)} cells, min {e.min():.4g} max {e.max():.4g}, scalar={w}")
PY
# pack_plan.sh hardlinks constant/ from the source case: replace the file, never write through the link
cp --remove-destination "$KE/turbulenceProperties" "$C/constant/"; cp --remove-destination "$KE/fvSchemes" "$C/system/"

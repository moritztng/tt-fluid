"""flx-face: pull the traced program out of a machine cache, run the Machine's own IR pre-passes (constant fold,
--cse 4 value numbering, pull_gather) and save the global linear program for tools.facecensus and tools.mirrorslots.

    python -m ttfluid.tools.facetrace MCACHE.pkl.zst OUT.pkl
"""
import pickle, sys, time
import numpy as np
from ttfluid.tools.solve_census import load
from ttfluid.resident.machine import fold_constants, cse, dce, pull_gather
from ttfluid.resident.trace import SCALAR

t0 = time.time()
LOWER, prog, m = load(sys.argv[1])
print("loaded %.0f s; LOWER %s" % (time.time() - t0, LOWER if not isinstance(LOWER, dict) else {k: LOWER[k] for k in list(LOWER)[:40]}), flush=True)
print("machine: T %d, cse_ir %s, code %d, prog.code %d, regs %d" % (m.T, getattr(m, "cse_ir", "?"), len(m.code), len(prog.code), len(prog.space)), flush=True)
del m
space = list(prog.space)
pre = [i for i in prog.code if i[0] in ("const", "imm", "state")]
code = pre + [i for i in prog.code if i[0] not in ("const", "imm", "state")]
code = fold_constants(code, space, prog.dtype)
n0 = len(code)
code = cse(code, content=True, cfg=True)[0]
code = dce(code)
code, npull = pull_gather(code, space)
if npull:
    code = dce(cse(code, content=True, cfg=True)[0])
print("cse %d -> %d, pull_gather %d, %.0f s" % (n0, len(code), npull, time.time() - t0), flush=True)
out = dict(code=code, space=[(s.name, s.n) if s is not SCALAR else ("scalar", 1) for s in space], cells=prog.cells.name,
           slotfold=dict(prog.slotfold) if hasattr(prog, "slotfold") else dict(getattr(prog, "tr", None).slotfold),
           state=[(n, np.asarray(c)) for n, c in prog.state], phase_at=dict(getattr(prog, "phase_at", {})),
           dtype=str(prog.dtype), trips=dict(getattr(prog, "trips", {})))
with open(sys.argv[2], "wb") as f:
    pickle.dump(out, f, protocol=4)
print("wrote", sys.argv[2], "%.0f s" % (time.time() - t0))

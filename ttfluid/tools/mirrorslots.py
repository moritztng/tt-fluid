"""flx-face: for every ELL slot j', which slots j hold the other side of its faces (the source slot of an owner-side
result gather).   python -m ttfluid.tools.mirrorslots TRACE.pkl (from tools.facetrace)"""
import pickle, sys
import numpy as np
d = pickle.load(open(sys.argv[1], "rb"))
code, sp, cells = d["code"], d["space"], d["cells"]
nC = next(n for s, n in sp if s == cells)
maps, seen = [], set()
for ins in code:
    if ins[0] == "gather" and len(ins[2]) == 1:
        s, dst, pos = ins[2][0]
        if sp[s][0] == cells and sp[ins[1]][0] == cells and len(dst) == nC and np.asarray(pos).tobytes() not in seen:
            seen.add(np.asarray(pos).tobytes()); maps.append(np.asarray(pos))
M, ar = len(maps), np.arange(nC)
C = np.zeros((M, M), np.int64)
for j, p in enumerate(maps):
    I = np.flatnonzero(p != ar)
    for m in range(M):
        C[j, m] = int((maps[m][p[I]] == I).sum())
n = C.sum(1)
print("slot  internal entries  source slots holding 1 %+ of them  largest share  entries a 1-source dense table would serve")
for j in range(M):
    if n[j]:
        print("%4d  %9d  %3d  %5.1f %%" % (j, n[j], int((C[j] >= 0.01 * n[j]).sum()), 100 * C[j].max() / n[j]))
print("all: %d internal entries, %.1f %% in the largest source slot of their slot, %.1f source slots a slot (entry-weighted, 1 %%+)" % (
    n.sum(), 100 * C.max(1).sum() / n.sum(), float(((C >= 0.01 * n[:, None]).sum(1) * n).sum() / n.sum())))

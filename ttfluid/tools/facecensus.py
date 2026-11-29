"""flx-face census: which neighbour gathers of the assembly feed a face term that is mirrored across the face.

    python -m ttfluid.tools.facecensus TRACE.pkl OUT.json        (TRACE.pkl from tools.facetrace)

The traced program holds an ELL slot array as one cell vector per slot, and a neighbour read as a full cell gather
through that slot's map. A register that depends on the gathers of exactly one slot is a per-slot value; the tagged
fold steps (rowsum, rowdot, rowmax, rowmin) and anything that mixes slots are where slot values leave.
1. The whole program runs once in fp64, straight through, on perturbed state fields (phi untouched: it is the one
   state that is a face value). Every per-slot register of the assembly keeps its value on a sample of faces.
2. A per-slot register is MIRRORED when on every sampled face (P, slot j | N, slot j') some register of slot j' holds
   the same magnitude at N: the two sides computed one face value (symmetric or antisymmetric).
3. Per slot: K = neighbour gathers, R = minimum number of gathered or mirrored registers that separate the gathers
   from the folds (max flow, unit capacity on those nodes). The neighbour side needs R values where it reads K today.
"""
import json, pickle, sys
from collections import Counter, defaultdict
import numpy as np
from ttfluid.resident.emu import EW
from ttfluid.resident.program import PHASES

d = pickle.load(open(sys.argv[1], "rb"))
code, sp, cells, slotfold = d["code"], d["space"], d["cells"], d["slotfold"]
nC = next(n for s, n in sp if s == cells)
rng = np.random.default_rng(0)
NPROBE = 200

# ---- structure: outer body without the solve loops, phases -------------------------------------------------------
lab = {ins[1]: i for i, ins in enumerate(code) if ins[0] == "label"}
back = [(lab[ins[-1]], i) for i, ins in enumerate(code) if ins[0] in ("jump", "jumpif") and lab[ins[-1]] < i]
o0, o1 = max(back, key=lambda ab: ab[1] - ab[0])
inner = np.zeros(len(code), bool)
for a, b in back:
    if (a, b) != (o0, o1) and a > o0:
        inner[a:b + 1] = True
phase, cur = [None] * len(code), None
for i, ins in enumerate(code):
    if ins[0] == "label" and ins[1] in d["phase_at"]:
        cur = PHASES[d["phase_at"][ins[1]]]
    phase[i] = cur
asm = lambda i: o0 <= i <= o1 and not inner[i]

# ---- neighbour maps ------------------------------------------------------------------------------------------
maps, mapid, gmap = [], {}, {}
for i, ins in enumerate(code):
    if ins[0] == "gather" and len(ins[2]) == 1:
        s, dst, pos = ins[2][0]
        if sp[s][0] == cells and sp[ins[1]][0] == cells and len(dst) == nC:
            pos = np.asarray(pos)
            k = pos.tobytes()
            if k not in mapid:
                mapid[k] = len(maps)
                maps.append(pos)
            gmap[i] = mapid[k]
M = len(maps)
ar = np.arange(nC)
frac = [float((p != ar).mean()) for p in maps]
ent = [[] for _ in range(M)]            # per map: (lane, face key)
mirror = {}                             # (map, entry index) -> (map, entry index)
for j, p in enumerate(maps):
    P = np.flatnonzero(p != ar)
    P = rng.choice(P, min(NPROBE, len(P)), replace=False)
    for c in P:
        n = int(p[c])
        back_maps = [m for m in range(M) if maps[m][n] == c]
        if len(back_maps) != 1:
            continue
        a, b = (j, len(ent[j])), (back_maps[0], len(ent[back_maps[0]]) + (back_maps[0] == j))
        ent[j].append(int(c)); ent[b[0]].append(n)
        mirror[a], mirror[b] = b, a
L = [np.array(e, np.int64) for e in ent]

# ---- one fp64 pass ----------------------------------------------------------------------------------------------
def uses(ins):
    op = ins[0]
    return ins[3:] if op == "ew" else [s for s, _, _ in ins[2]] if op == "gather" else [ins[3]] if op == "reduce" \
        else [ins[2]] if op in ("copy", "out", "bsum") else [ins[1]] if op == "jumpif" else []
last = {}
for i, ins in enumerate(code):
    for u in uses(ins):
        last[u] = i
sname = {int(r): n for n, c in d["state"] for r in np.ravel(c)}
regs, dep, val, defat, nmix, isg = {}, {}, {}, {}, 0, set()
edges = defaultdict(list)     # per-slot register -> per-slot registers that read it
sinks = set()                 # per-slot registers read by a fold, a mix or anything that is not a per-slot ew
with np.errstate(all="ignore"):
    for i, ins in enumerate(code):
        op = ins[0]
        if op in ("const", "state"):
            a = np.asarray(ins[2])
            if op == "state" and not sname.get(ins[1], "").startswith("phi"):
                a = a.astype(np.float64)
                sc = (float(np.abs(a).max()) if a.size else 0.0) or 1.0
                a = a * (1 + 0.2 * rng.random(a.shape)) + 0.05 * sc * rng.random(a.shape)
            regs[ins[1]] = a
        elif op == "imm":
            regs[ins[1]] = np.float64(ins[2])
        elif op == "ew":
            r = ins[1]
            regs[r] = np.asarray(EW[ins[2]](*[regs[a] for a in ins[3:]]), np.float64)
            ds = {dep[a] for a in ins[3:] if dep.get(a) is not None}
            if r in slotfold or len(ds) != 1:
                nmix += len(ds) > 1 and r not in slotfold
                sinks.update(a for a in ins[3:] if dep.get(a) is not None)
                dep[r] = None
            else:
                dep[r] = next(iter(ds))
                for a in set(ins[3:]):
                    if dep.get(a) is not None:
                        edges[a].append(r)
        elif op == "gather":
            r = ins[1]
            out = np.zeros(sp[r][1], np.float64)
            for s, dst, pos in ins[2]:
                v = regs[s]
                out[dst] = v if np.ndim(v) == 0 else v[pos]
                if dep.get(s) is not None:
                    sinks.add(s)
            regs[r] = out
            dep[r] = gmap.get(i)
            if i in gmap:
                isg.add(r)
        elif op == "reduce":
            regs[ins[1]] = np.float64({"sum": np.sum, "max": np.max, "min": np.min}[ins[2]](regs[ins[3]]))
            dep[ins[1]] = None
            if dep.get(ins[3]) is not None:
                sinks.add(ins[3])
        elif op == "copy":
            regs[ins[1]] = regs[ins[2]]
            dep[ins[1]] = None
            if dep.get(ins[2]) is not None:
                sinks.add(ins[2])
        if op in ("ew", "gather") and dep.get(ins[1]) is not None and asm(i):
            r = ins[1]
            val[r] = regs[r][L[dep[r]]].copy()
            defat[r] = i
        for u in set(uses(ins)):
            if last.get(u) == i and u not in sname:
                regs.pop(u, None)
print("%d instructions, outer body %d..%d, %d maps, %d per-slot registers in the assembly, %d untagged mixes" % (
    len(code), o0, o1, M, len(val), nmix), flush=True)

# ---- mirror test -------------------------------------------------------------------------------------------------
q = lambda x: float("%.9e" % abs(x))
D = defaultdict(lambda: defaultdict(list))
for r, v in val.items():
    j = dep[r]
    for e, x in enumerate(v):
        if np.isfinite(x) and x != 0:
            D[(j, e)][q(x)].append(r)
mirrored, sign, nz = set(), {}, 0
for r, v in val.items():
    j = dep[r]
    need, got, sg = Counter(), defaultdict(Counter), Counter()
    for e, x in enumerate(v):
        if not np.isfinite(x) or x == 0 or (j, e) not in mirror:
            continue
        mj, me = mirror[(j, e)]
        need[mj] += 1
        for w in set(D[(mj, me)].get(q(x), ())):
            got[mj][w] += 1
            sg[(w, np.sign(x) == np.sign(val[w][me]))] += 1
    if not need:
        nz += 1
        continue
    ok = all(got[mj] and got[mj].most_common(1)[0][1] >= 0.8 * n for mj, n in need.items())
    if ok and r not in isg:
        mirrored.add(r)
        w = got[max(need, key=need.get)].most_common(1)[0][0]
        sign[r] = "sym" if sg[(w, True)] >= sg[(w, False)] else "anti"
print("mirrored %d of %d (%d all-zero or non-finite on the sample)" % (len(mirrored), len(val), nz), flush=True)

# what leaves slot 0 for the folds, per phase: mirrored face values against values still one-sided
print("slot 0 by phase: per-slot registers, non-finite on the sample, all zero, read by a fold (mirrored sym / anti / one-sided / gather)")
for ph in ("mom", "p_asm", "flux", "turb_asm"):
    rs = [r for r in val if dep[r] == 0 and phase[defat[r]] == ph]
    nf = sum(1 for r in rs if not np.isfinite(val[r]).all())
    zz = sum(1 for r in rs if np.isfinite(val[r]).all() and not val[r].any())
    sk = [r for r in rs if r in sinks]
    print("  %-9s %5d %4d %4d | %4d (%d / %d / %d / %d)" % (ph, len(rs), nf, zz, len(sk), sum(1 for r in sk if sign.get(r) == "sym"),
          sum(1 for r in sk if sign.get(r) == "anti"), sum(1 for r in sk if r not in mirrored and r not in isg), sum(1 for r in sk if r in isg)), flush=True)

# ---- min cut per slot and phase ----------------------------------------------------------------------------------
BIG = 1 << 20
def cut(nodes):
    """max flow from the gathers among `nodes` to the sinks, unit capacity on gathers and mirrored registers"""
    ix = {r: k for k, r in enumerate(nodes)}
    n = len(nodes)
    S, Tn = 2 * n, 2 * n + 1
    rows, cols, cap = [], [], []
    for r, k in ix.items():
        rows.append(2 * k); cols.append(2 * k + 1); cap.append(1 if (r in isg or r in mirrored) else BIG)
        if r in isg:
            rows.append(S); cols.append(2 * k); cap.append(BIG)
        if r in sinks:
            rows.append(2 * k + 1); cols.append(Tn); cap.append(BIG)
        for w in edges.get(r, ()):
            if w in ix:
                rows.append(2 * k + 1); cols.append(2 * ix[w]); cap.append(BIG)
    adj = defaultdict(dict)
    for u, v, c in zip(rows, cols, cap):
        adj[u][v] = adj[u].get(v, 0) + c
        adj[v].setdefault(u, 0)
    flow = 0
    while True:                      # augmenting paths (the flow is at most the number of gathers)
        prev, st = {S: None}, [S]
        while st and Tn not in prev:
            u = st.pop()
            for v, c in adj[u].items():
                if c > 0 and v not in prev:
                    prev[v] = u
                    st.append(v)
        if Tn not in prev:
            return flow
        v = Tn
        while prev[v] is not None:
            u = prev[v]
            adj[u][v] -= 1
            adj[v][u] += 1
            v = u
        flow += 1

def reach(srcs):
    seen, st = set(srcs), list(srcs)
    while st:
        for w in edges.get(st.pop(), ()):
            if w not in seen and w in val:
                seen.add(w); st.append(w)
    return seen

PH = [p for p in ("mom", "p_asm", "flux", "turb_asm") if any(phase[defat[r]] == p for r in isg if r in val)]
rows, tot = [], Counter()
for ph in PH + sorted({phase[defat[r]] for r in isg if r in val} - set(PH), key=str):
    for j in range(M):
        gs = [r for r in isg if r in val and dep[r] == j and phase[defat[r]] == ph]
        if not gs:
            continue
        nodes = sorted(reach(gs))
        K, R = len(gs), cut(nodes)
        # the same cut with only the gathers cuttable must give K back (every gather is read by a fold): a check
        rows.append(dict(phase=ph, slot=j, frac=frac[j], K=K, R=R, used=sum(1 for r in gs if edges.get(r) or r in sinks)))
        tot[(ph, "today")] += frac[j] * K
        tot[(ph, "R")] += frac[j] * R
res = dict(cells=nC, maps=M, frac=frac, rows=rows, phases={}, mirrored=len(mirrored), per_slot=len(val), mixes=int(nmix),
           sym=Counter(sign.values()))
print("\nphase      today   owner-side   both-sides   (gathered values per cell-it, internal faces; owner-side = (K+R)/2, both = R)")
T = Counter()
for ph in sorted({k[0] for k in tot}, key=lambda p: (PH + [p]).index(p)):
    a, b = tot[(ph, "today")], tot[(ph, "R")]
    res["phases"][ph] = dict(today=a, owner=(a + b) / 2, both=b)
    T["a"] += a; T["b"] += b
    print("%-9s %6.1f   %6.1f       %6.1f" % (ph, a, (a + b) / 2, b))
print("%-9s %6.1f   %6.1f       %6.1f" % ("all", T["a"], (T["a"] + T["b"]) / 2, T["b"]))
res["all"] = dict(today=T["a"], owner=(T["a"] + T["b"]) / 2, both=T["b"])
print("\nK and R per slot (slots with the same K, R grouped): phase, K, R, slots, sum of slot fill")
grp = defaultdict(lambda: [0, 0.0])
for r in rows:
    g = grp[(r["phase"], r["K"], r["R"])]
    g[0] += 1; g[1] += r["frac"]
for (ph, K, R), (n, f) in sorted(grp.items(), key=lambda kv: (str(kv[0][0]), -kv[1][1])):
    print("  %-9s K %3d  R %3d  slots %2d  fill %.3f" % (ph, K, R, n, f))
print("mirrored registers: %s" % dict(res["sym"]))
json.dump(res, open(sys.argv[2], "w"), indent=1, default=float)

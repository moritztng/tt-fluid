"""Lever 32 census: the assembly's crossing values by what they are, and which of them a 16-bit DRAM home could hold.

    python -m ttfluid.tools.halfcensus MCACHE [--pcc counts.json] [--cells N] [--json out.json]

MCACHE is run_mesh's --mcache, lowered with ttfluid.resident.trace.SRC on so every register carries the solver line
that made it. A crossing value is a DRAM-homed vector a block of an assembly phase writes and a later unit of the same
straight-line piece reads (ttfluid.tools.wavewin). Its class comes from that solver line (CLASSES). A register can
take a 16-bit home when every read of it is an unpatched reader page at a lane shift % 8 == 0 and every write a block
store in the outer body: the rule of Machine._narrow_homes at narrow 3, since a gather would have to convert each
value it copies. The reason a register fails the rule is printed with its pages.

Pages are 4 KB tiles per core and SIMPLE iteration, a read or a store counted over the tiles of the loop that makes
it (a one-tile block reading a 37-tile vector reads one page): from the trip hints (spancensus.walk), or exact when --pcc gives
the emulator's execution count of every MIR instruction (halfprec writes it) over --pcc-its iterations.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from ttfluid.resident.census import region_of
from ttfluid.resident.machine import _mir_defs, _mir_uses
from ttfluid.resident.program import PHASES
from ttfluid.tools.spancensus import load, walk
from ttfluid.tools.wavewin import ASM, pieces, units

# class -> (file, functions): the innermost solver frame that created the register
CLASSES = {
    "interpolate": [("ops.py", ("interp", "face_average"))],
    "gradient": [("ops.py", ("grad", "_dot", "_vdot")), ("simple.py", ("_dev2T",)), ("turbulence.py", ("_dot", "_symm_magsqr2"))],
    "limiter": [("ops.py", ("_cell_limited_traced",))],
    "flux": [("ops.py", ("_lu_flux", "flux", "div"))],
    "coefficient": [("ops.py", ("laplacian", "nonorth_corr", "_scale_bc", "_merge", "relax", "setValues", "<listcomp>"))],
    "rowsum": [("program.py", ("_fold",))],
    "boundary": [("program.py", ("bslots", "wrap")), ("fields.py", None), ("ops.py", ("<dictcomp>",))],
    "source": [("simple.py", None), ("turbulence.py", None)],
}


def classify(src):
    if not src or src == "?":
        return "unknown"
    loc, fn = src.split(" ", 1)
    f = loc.split(":")[0]
    for c, rules in CLASSES.items():
        for file, fns in rules:
            if f == file and (fns is None or fn in fns):
                return c
    return "unknown"


def home_rule(m):
    """register -> reasons it cannot take a 16-bit home (empty set: it can). Machine._narrow_homes at narrow 3."""
    reg = region_of(m.mir)
    cand = {r for r in m.dram if r not in m.alias}
    state = {m.ren(r) for _, c in m.prog.state for r in np.ravel(c)}
    why = defaultdict(set)
    for r in cand:
        if r in state:
            why[r].add("state")
        if r in m.pre:
            why[r].add("pre")
    for j, ins in enumerate(m.mir):
        if ins[0] in ("blk", "seg"):
            for b in ([ins] if ins[0] == "blk" else ins[1]):
                if b[0] != "blk":
                    continue
                for u in b[1]:
                    if u[0] == "ldr":
                        for x, _ in u[5]:
                            if x in cand:
                                why[x].add("gathered")
                        if u[2] in cand and (u[4] is not None or u[3] % 8):
                            why[u[2]].add("patched" if u[4] is not None else "shift")
                    elif u[0] in ("ld", "lds") and u[2] in cand:
                        why[u[2]].add("ld")
                for _, r in b[2]:
                    if r in cand and reg[j].startswith("solve"):
                        why[r].add("solve")
        else:
            for r in set(_mir_uses(ins)) | set(_mir_defs(ins)):
                if r in cand:
                    why[r].add("gathered" if ins[0] in ("gather", "halo") else ins[0])
    return {r: why.get(r, set()) for r in cand}


def loop_tiles(m, ins):
    """Tile passes of the loop a block runs in (the pages one of its reads or stores moves), None for other units."""
    blks = [ins] if ins[0] == "blk" else [x for x in ins[1] if x[0] == "blk"] if ins[0] == "seg" else []
    return m.tiles(blks) if blks else None


def census(prog, m, pcc=None, its=1):
    mir, T = m.mir, m.T
    wt = defaultdict(float)
    if pcc is None:
        for i, w in walk(mir, getattr(prog, "trips", {})):
            wt[i] += w
    else:
        for i, n in enumerate(pcc):
            wt[i] = n / its
    pa, ph, cur = getattr(prog, "phase_at", {}), [], None
    for ins in mir:
        if ins[0] == "label" and ins[1] in pa:
            cur = PHASES[pa[ins[1]]]
        ph.append(cur)
    src = {}
    for r, s in prog.src.items():
        src.setdefault(m.ren(r), s)
    rule = home_rule(m)
    vals = []     # one row per crossing value
    for idxs in pieces(mir):
        if not any(ph[j] in ASM and wt[j] > 0 for j in idxs):
            continue
        d = {}
        for j, L, rv, wv, op in units(m, mir, idxs):
            for v, b in rv:
                if v in d and d[v][0] != j:
                    d[v][1] += wt[j] * min(loop_tiles(m, mir[j]) or T, m.size(v[0]))
                    d[v][2] = d[v][2] or b
            if op == "blk":
                for v in wv:
                    if v[0] in rule and m.is_vec(v[0]):
                        d[v] = [j, 0.0, False]
        for (r, _), (j, reads, g) in d.items():
            if reads > 0 and ph[j] in ASM:
                t = min(loop_tiles(m, mir[j]), m.size(r))
                vals.append(dict(reg=r, phase=ph[j], cls=classify(src.get(r)), src=src.get(r, "?"), tiles=t,
                                 stores=wt[j] * t, reads=reads, why=sorted(rule[r])))
    return vals


def table(vals, key):
    out = defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0, 0.0])
    for v in vals:
        a = out[key(v)]
        a[0] += 1
        a[1] += v["stores"]
        a[2] += v["reads"]
        if not v["why"]:
            a[3] += 1
            a[4] += v["stores"]
            a[5] += v["reads"]
    return dict(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mcache")
    ap.add_argument("--pcc", help="JSON list: executions of every MIR instruction (halfprec --pcc-out)")
    ap.add_argument("--pcc-its", type=int, default=1, help="SIMPLE iterations the --pcc counts cover")
    ap.add_argument("--cells", type=float, help="cells per core (default: the machine's mean)")
    ap.add_argument("--json")
    a = ap.parse_args()
    _, prog, m = load(a.mcache)
    assert prog.src, "lower with ttfluid.resident.trace.SRC = True"
    vals = census(prog, m, json.load(open(a.pcc)) if a.pcc else None, a.pcc_its)
    cells = a.cells or float(np.mean(m.lay.count[prog.cells.name]))
    kb = lambda p: p * 4.096 / cells
    S, R = sum(v["stores"] for v in vals), sum(v["reads"] for v in vals)
    print(f"T {m.T}, {cells:.0f} cells a core, {len(vals)} crossing values, stored {S:.0f} pages, read back {R:.0f} "
          f"= {kb(S):.2f} + {kb(R):.2f} KB/cell-it ({'exact counts' if a.pcc else 'trip hints'})")
    for name, key in (("class", lambda v: v["cls"]), ("phase", lambda v: v["phase"])):
        print(f"\n| {name} | values | stored | read | can be 16-bit: values | stored | read | KB/cell-it stored + read |")
        print("|---|---|---|---|---|---|---|---|")
        for k, x in sorted(table(vals, key).items(), key=lambda kv: -kv[1][2]):
            print(f"| {k} | {x[0]} | {x[1]:.0f} | {x[2]:.0f} | {x[3]} | {x[4]:.0f} | {x[5]:.0f} | {kb(x[4]):.2f} + {kb(x[5]):.2f} |")
    why = defaultdict(lambda: [0, 0.0, 0.0])
    for v in vals:
        for w in v["why"]:
            why[w][0] += 1
            why[w][1] += v["stores"]
            why[w][2] += v["reads"]
    print("\nkept fp32 by (a value can have several reasons): " +
          ", ".join(f"{k} {n} values {s:.0f} + {r:.0f} pages" for k, (n, s, r) in sorted(why.items(), key=lambda kv: -kv[1][2])))
    unk = defaultdict(float)
    for v in vals:
        if v["cls"] == "unknown":
            unk[v["src"]] += v["reads"]
    if unk:
        print("unknown class by source line: " + ", ".join(f"{k} {n:.0f}" for k, n in sorted(unk.items(), key=lambda kv: -kv[1])))
    if a.json:
        regs = defaultdict(set)
        for v in vals:
            if not v["why"]:
                regs[v["cls"]].add(v["reg"])
        with open(a.json, "w") as f:
            json.dump(dict(T=m.T, cells=cells, exact=bool(a.pcc), values=vals,
                           homes={k: sorted(x) for k, x in regs.items()}), f)


if __name__ == "__main__":
    main()

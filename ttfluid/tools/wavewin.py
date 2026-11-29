"""Lever 23 census: what a wavefront order over (tile, level) would keep out of DRAM in the assembly, and the L1
window it needs.

    python -m ttfluid.tools.wavewin MCACHE --win NAME:W1:W2[:PW] ... [--budget-kb 148] [--cells N] [--json out.json]

MCACHE is run_mesh's --mcache. The assembly phases (mom, p_asm, turb_asm, flux) of the outer body are cut into
straight-line pieces at every branch. Inside a piece a value's LEVEL is the number of barriers on its longest path
from the piece's inputs (a gather, a shifted load, a halo message or a sum over tiles: anything that needs other
tiles of the value). A CROSSING value is a DRAM-homed vector a block of the piece writes and a later unit of the
same piece reads: today it is stored for all its tiles and streamed back.

In a wavefront order level L of tile t runs once level L-1 is done on the tiles t gathers from, so a value that
crosses n levels lives in L1 for a window of tiles instead of going to DRAM. The window is W1 tiles for one level
and W2 for two (ttfluid.tools.wavecensus, per cell order), W2 + (n - 2)(W2 - W1) beyond, plus the PW wide prefix
tiles when a gather reads the value, and never more than the value's own tiles. A value written and read on the
same level is plain loop fusion (lever 1), not the wavefront: `budget` leaves those in DRAM, the `_fused` rows count
them as saved at no window cost (the upper bound: a fused level holds them in its one-tile scratch). Every window
of a piece is live at once, so the piece fits the values with the most pages per window tile into the budget; the
rest stay in DRAM as today.

Pages are 4 KB tiles per core and SIMPLE iteration, weighted by the loop trip counts (spancensus.walk).
"""
import argparse
import json
from collections import Counter, defaultdict

from ttfluid.resident.program import PHASES
from ttfluid.tools.spancensus import load, walk

ASM = ("mom", "p_asm", "turb_asm", "flux")


def pieces(mir):
    """Straight-line pieces: MIR index lists with no branch and no branch target inside."""
    targets = {ins[-1] for ins in mir if ins[0] in ("jump", "jumpif")}
    out, cur = [], []
    for j, ins in enumerate(mir):
        if ins[0] in ("jump", "jumpif") or (ins[0] == "label" and ins[1] in targets):
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(j)
    if cur:
        out.append(cur)
    return out


def units(m, mir, idxs):
    """[(j, level, reads, writes)] of one piece; reads are (value, barrier), a value is (register, version)."""
    ver, lvl, out = {}, {}, []
    val = lambda r: (r, ver.get(r, 0))
    pertile = lambda r: isinstance(r, int) and (m.is_vec(r) or m.space[r].name == "scratch")
    for j in idxs:
        ins = mir[j]
        items = [x for x in ins[1] if x[0] == "blk"] if ins[0] == "seg" else [ins]
        for x in items:
            op, rd, acc = x[0], [], False
            if op == "blk":
                for u in x[1]:
                    if u[0] in ("ld", "rvf"):
                        rd.append((u[2], False))
                    elif u[0] == "lds":
                        rd.append((u[2], True))
                    elif u[0] == "ldr":
                        if u[2] is not None:
                            rd.append((u[2], u[3] != 0))
                        for s, h in u[5]:
                            rd.append((s, True))
                            if h is not None:
                                rd.append((("H", h), False))
                df = [r for _, r in x[2] if r != "__anchor__"]
                acc = m.tiles(items if ins[0] == "seg" else [x]) > 1
            elif op == "gather":
                for s, h in x[3]:
                    rd.append((s, True))
                    if h is not None:
                        rd.append((("H", h), False))
                df = [x[1]]
            elif op == "halo":
                rd, df = [(x[2], True)], [("H", x[1])]
            elif op == "red":
                rd, df = [(x[2], False)], [x[1]]
            elif op == "red2":
                rd, df = [(r, False) for r in x[2::2]], list(x[1::2])
            elif op == "fetch":
                df = [x[1]]
            elif op == "out":
                rd, df = [(x[2], False)], []
            else:
                continue
            rv = [(val(r), b) for r, b in rd if r != "__anchor__"]
            L = max([lvl[v] + b for v, b in rv if v in lvl], default=0)
            wv = []
            for r in df:
                ver[r] = ver.get(r, 0) + 1
                lvl[val(r)] = L + (1 if acc and not pertile(r) else 0)
                wv.append(val(r))
            out.append((j, L, rv, wv, op))
    return out


def window(n, gathered, tiles, w1, w2, pw):
    if n == 0 and not gathered:
        return 1
    n = max(n, 1)
    w = w1 if n == 1 else w2 + (n - 2) * (w2 - w1)
    return min(tiles, w + (pw if gathered else 0))


def census(prog, m, wins, budget_tiles):
    mir, T = m.mir, m.T
    wt = defaultdict(float)
    for i, w in walk(mir, getattr(prog, "trips", {})):
        wt[i] += w
    pa = getattr(prog, "phase_at", {})
    ph, cur = [], None
    for ins in mir:
        if ins[0] == "label" and ins[1] in pa:
            cur = PHASES[pa[ins[1]]]
        ph.append(cur)
    crossing = lambda r: isinstance(r, int) and m.is_vec(r) and r in m.dram and r not in m.alias
    vals, npiece = [], 0     # (piece, phase, def level, levels crossed, gathered, tiles, store pages, read pages)
    for idxs in pieces(mir):
        if not any(ph[j] in ASM and wt[j] > 0 for j in idxs):
            continue
        npiece += 1
        us = units(m, mir, idxs)
        d = {}
        for j, L, rv, wv, op in us:
            for v, b in rv:
                if v in d and d[v][0] != j:
                    e = d[v]
                    e[2] = max(e[2], L - e[1])
                    e[3] = e[3] or b
                    e[4] += wt[j]
            if op == "blk":
                for v in wv:
                    if crossing(v[0]):
                        d[v] = [j, L, 0, False, 0.0]
        for (r, _), (j, L, n, g, reads) in d.items():
            if reads > 0 and ph[j] in ASM:
                t = min(m.size(r), T)
                vals.append((npiece, ph[j], L, n, g, t, wt[j] * t, reads * t))
    out = {"T": T, "pieces": npiece, "values": len(vals)}
    cut = defaultdict(lambda: [0, 0.0, 0.0, 0.0])    # (phase, def level, levels crossed) -> values, stores, reads, tiles
    for _, p, L, n, g, t, st, rd in vals:
        c = cut[(p, L, n)]
        c[0] += 1
        c[1] += st
        c[2] += rd
        c[3] += t
    out["cuts"] = [dict(phase=p, level=L, crossed=n, values=c[0], stored=c[1], read=c[2]) for (p, L, n), c in sorted(cut.items())]
    out["phases"] = {p: dict(values=sum(c[0] for (q, _, _), c in cut.items() if q == p),
                             stored=sum(c[1] for (q, _, _), c in cut.items() if q == p),
                             read=sum(c[2] for (q, _, _), c in cut.items() if q == p)) for p in ASM}
    same = [v for v in vals if v[3] == 0 and not v[4]]
    out["same_level"] = dict(values=len(same), stored=sum(v[6] for v in same), read=sum(v[7] for v in same))
    out["gathered_share"] = sum(v[6] + v[7] for v in vals if v[4]) / max(sum(v[6] + v[7] for v in vals), 1)
    out["orders"] = {}
    for name, (w1, w2, pw) in wins.items():
        res = {}
        for label, cap, free0 in (("budget", budget_tiles, False), ("budget_fused", budget_tiles, True),
                                  ("budget_x2_fused", 2 * budget_tiles, True), ("unlimited", 10 ** 9, True)):
            need_max, saved_st, saved_rd, kept, byph = 0, 0.0, 0.0, 0, Counter()
            bypiece = defaultdict(list)
            for v in vals:
                bypiece[v[0]].append(v)
            for vs in bypiece.values():
                used = 0
                for v in sorted(vs, key=lambda v: -(v[6] + v[7]) / window(v[3], v[4], v[5], w1, w2, pw)):
                    w = window(v[3], v[4], v[5], w1, w2, pw)
                    if v[3] == 0 and not v[4]:
                        if not free0:
                            continue       # a same-level crossing is loop fusion, not the wavefront
                        w = 0              # held by the one-tile scratch the fused level already has
                    if used + w <= cap:
                        used += w
                        saved_st += v[6]
                        saved_rd += v[7]
                        byph[v[1]] += v[6] + v[7]
                        kept += 1
                need_max = max(need_max, used)
            res[label] = dict(values=kept, stored=saved_st, read=saved_rd, window_tiles=need_max, by_phase=dict(byph))
        out["orders"][name] = dict(W1=w1, W2=w2, PW=pw, **res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mcache")
    ap.add_argument("--win", action="append", required=True, help="NAME:W1:W2[:PW], tiles")
    ap.add_argument("--budget-kb", type=float, default=148.0)
    ap.add_argument("--cells", type=int, default=0, help="cells per core, for KB per cell-it")
    ap.add_argument("--json")
    a = ap.parse_args()
    wins = {}
    for s in a.win:
        f = s.split(":")
        wins[f[0]] = (int(f[1]), int(f[2]), int(f[3]) if len(f) > 3 else 0)
    _, prog, m = load(a.mcache)
    r = census(prog, m, wins, int(a.budget_kb // 4))
    cells = a.cells or m.T * 1024
    kb = lambda pages: 4.0 * pages / cells
    r["cells"] = cells
    print("T %d, %d assembly pieces, %d crossing values, %.0f %% of their pages read through a gather" % (r["T"], r["pieces"], r["values"], 100 * r["gathered_share"]))
    x = r["same_level"]
    print("same-level crossings (loop fusion, no window): %d values, stored %.0f read %.0f pages = %.2f KB/cell-it" % (x["values"], x["stored"], x["read"], kb(x["stored"] + x["read"])))
    print("phase      values   stored     read  KB/cell-it")
    for p, c in r["phases"].items():
        print("%-9s %7d %8.0f %8.0f %8.2f" % (p, c["values"], c["stored"], c["read"], kb(c["stored"] + c["read"])))
    print("phase     level crossed values   stored     read")
    for c in r["cuts"]:
        print("%-9s %5d %7d %6d %8.0f %8.0f" % (c["phase"], c["level"], c["crossed"], c["values"], c["stored"], c["read"]))
    for name, o in r["orders"].items():
        for label in ("budget", "budget_fused", "budget_x2_fused", "unlimited"):
            x = o[label]
            print("%-20s W1 %2d W2 %2d PW %d %-15s: %5d values in %4d window tiles (%.0f KB), saves stored %.0f read %.0f pages = %.2f KB/cell-it"
                  % (name, o["W1"], o["W2"], o["PW"], label, x["values"], x["window_tiles"], 4.0 * x["window_tiles"], x["stored"], x["read"], kb(x["stored"] + x["read"])))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

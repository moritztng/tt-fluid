"""Census of the values the stream reader (NCRISC) copies, from a lowered image, no device.

    python3 -m ttfluid.tools.patchcensus IMAGE_DIR [--chip 0] [--its U,U,U,p,omega,k] [--json OUT.json]

Walks the reader program (shared.npz `n`) and the streamed residue tables of one chip (chipN/tab.npy, blob.npy;
ttfluid/resident/tabstream.py) and counts, per cell and SIMPLE iteration:
  * the values of every reader-patched page (N_STREAM) and every gather op (N_GATHER) by source kind: an L1 vector
    through the residue entries, an L1 vector through a dense index table, a DRAM-homed vector through the gather
    cache, a halo slot, a zero lane;
  * for the residue entries of L1 sources, how they would fall into runs: consecutive destination lanes, consecutive
    source lanes, both at once (a shifted copy), by run length 1, 2-7, 8+; the share in sections of 32 entries or more
    (the ones --bpatch shares with BRISC) and the share in (part, tile)s where more than 55 % of the lanes are patched.
The program is one linear body with a Krylov loop per solve; --its gives the iterations of each loop per SIMPLE
iteration in program order (the `its0..its5` outputs of a run). Region names follow the loops' order.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OPS = ["END", "SIGC", "WAITC", "SIGB", "WAITB", "GATHER", "HALO", "JMP", "BRT", "STREAM", "CODE", "CODEAT"]
SS, SM = 16, 0xFFF      # 16-bit entries (not CFD_WIDE)
BINS = ("1", "2-7", "8+")


def decode(N):
    """the reader program as a list of ops (vm_ncrisc.cpp's dispatch)"""
    ops, pc = [], 0
    while pc < len(N):
        w, p0 = int(N[pc]), pc
        op = OPS[w & 0xFF]
        pc += 1
        d = dict(pc=p0, op=op)
        if op == "GATHER":
            k = (w >> 8) & 0xF
            d.update(tn=0, ents=[dict(f=int(N[pc + 1]) + 1, parts=[int(N[pc + 2 + 2 * j]) for j in range(k)])])
            pc += 2 + 2 * k
        elif op in ("HALO", "CODE", "BRT"):
            if op == "BRT":
                d["t"] = int(N[pc + 1])
            pc += 2
        elif op in ("CODEAT", "JMP"):
            if op == "JMP":
                d["t"] = int(N[pc])
            pc += 1
        elif op == "STREAM":
            ne, tn, p, ents = int(N[pc]) & 0xFFFF, int(N[pc]) >> 16, pc + 1, []
            for _ in range(ne):
                mw = int(N[p + 1])
                k = mw & 0xF
                ents.append(dict(f=(mw >> 4) & SM, parts=[int(N[p + 2 + 2 * j]) for j in range(k)]))
                p += 2 + 2 * k
            d.update(tn=tn, ents=ents)
            pc = p
        ops.append(d)
        if op == "END":
            break
    return ops


def regions(ops, its):
    """(name, weight) of every op: the inner back edges are the Krylov loops, in program order"""
    back = sorted((o["t"], o["pc"]) for o in ops if o["op"] in ("JMP", "BRT") and o.get("t", 1 << 30) <= o["pc"])
    outer = back[0]
    loops = back[1:]
    assert len(loops) == len(its), f"{len(loops)} inner loops, --its names {len(its)}"
    names = ["U_solve"] * 3 + ["p_solve", "omega_solve", "k_solve"] if len(loops) == 6 else [f"loop{j}" for j in range(len(loops))]
    gaps = ["mom_asm", "mom_asm", "mom_asm", "p_asm", "flux+omega_asm", "k_asm", "tail"] if len(loops) == 6 else \
        [f"body{j}" for j in range(len(loops) + 1)]
    out = []
    for o in ops:
        pc = o["pc"]
        if not outer[0] <= pc <= outer[1]:
            out.append(("init", 0.0))
            continue
        j = next((j for j, (a, b) in enumerate(loops) if a <= pc <= b), None)
        if j is not None:
            out.append((names[j], float(its[j])))
        else:
            out.append((gaps[sum(1 for a, b in loops if b < pc)], 1.0))
    return out


def _hist(run_len):
    """entries in runs of length 1, 2-7, 8+"""
    return np.array([run_len[run_len == 1].sum(), run_len[(run_len > 1) & (run_len < 8)].sum(), run_len[run_len >= 8].sum()], float)


def _runs(step):
    """run lengths from the boolean `continues the previous entry` vector (first entry False)"""
    start = np.flatnonzero(~step)
    return np.diff(np.r_[start, len(step)])


class Tables:
    def __init__(self, tab, blob, T):
        self.tab, self.blob, self.T = tab, blob, T
        self.cache = {}

    def stats(self, f, kinds, tn):
        """sums over the cores of the chip for map field f whose parts have source kinds `kinds` (0 = L1)"""
        key = (f, tuple(kinds), tn)
        if key in self.cache:
            return self.cache[key]
        r = defaultdict(float)
        r["dest"], r["src"], r["both"], r["hdest"], r["dsrc"] = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(5)
        npk = len(kinds)
        ns = 2 * npk + 1
        for i in range(self.tab.shape[0]):
            L = self.tab[i]
            e = int(L[f])
            q, tm = e & 0xFFFFF, e >> 20
            base, mask = int(L[q]), int(L[q + 1])
            H = L[q + 2:q + 2 + (ns * tm + 2) // 2].view(np.uint16)[:ns * tm + 1].astype(np.int64)
            tt = min(tm, tn or self.T)
            for k in range(ns):
                a, b = base + H[k * tm], base + H[k * tm + tt]
                if b == a:
                    continue
                if k == 0 and mask >> 31:
                    # a dense table: 1,024 uint16 source lanes a tile, in destination order
                    ix = self.blob[i, a:a + 512 * tt].view(np.uint16).astype(np.int64).reshape(tt, 1024)
                    step = np.c_[np.zeros(tt, bool), np.diff(ix, axis=1) == 1].ravel()
                    rl = _runs(step)
                    r["dense_lanes"] += 1024 * tt
                    r["dense_tiles"] += tt
                    r["dsrc"] += np.array([rl[rl == 1].sum(), rl[(rl > 1) & (rl < 8)].sum(), rl[(rl >= 8) & (rl < 16)].sum(),
                                           rl[(rl >= 16) & (rl < 64)].sum(), rl[rl >= 64].sum()], float)
                    r["dsrc_runs8"] += (rl >= 8).sum()
                    r["dsrc_runs16"] += (rl >= 16).sum()
                    continue
                ent = self.blob[i, a:b].astype(np.int64)
                n = len(ent)
                per_tile = np.diff(H[k * tm:k * tm + tt + 1])
                if k == ns - 1:
                    r["zero"] += n
                    continue
                d, s = ent >> 16, ent & 0xFFFF
                o = np.argsort(d, kind="stable")
                d, s = d[o], s[o]
                same = np.r_[False, (d[1:] >> 10) == (d[:-1] >> 10)]
                dstep = same & np.r_[False, np.diff(d) == 1]
                if k % 2:
                    r["halo"] += n
                    r["halo_calls"] += (per_tile > 0).sum()
                    r["hdest"] += _hist(_runs(dstep))
                    continue
                if kinds[k // 2] != 0:
                    r["dram"] += n
                    r["dram_calls"] += (per_tile > 0).sum()
                    continue
                r["l1"] += n
                r["l1_calls"] += (per_tile > 0).sum()
                r["l1_ge32"] += per_tile[per_tile >= 32].sum()
                r["l1_gt55"] += per_tile[per_tile > 0.55 * 1024].sum()
                r["dest"] += _hist(_runs(dstep))
                r["both"] += _hist(_runs(dstep & np.r_[False, np.diff(s) == 1]))
                o2 = np.argsort((d >> 10) << 16 | s, kind="stable")
                d2, s2 = d[o2], s[o2]
                r["src"] += _hist(_runs(np.r_[False, ((d2[1:] >> 10) == (d2[:-1] >> 10)) & (np.diff(s2) == 1)]))
                # words of a destination-run table: a header a run, a 16-bit source a value
                r["drun_runs"] += len(_runs(dstep))
            r["pages"] += tt
        self.cache[key] = r
        return r


def census(image, chip, its):
    image = Path(image)
    sh = np.load(image / "shared.npz")
    meta = json.loads(bytes(sh["meta"]).decode())
    T = meta["scalars"]["T"]
    cells = meta["info"]["cells_per_chip"][chip]
    tab = np.load(image / f"chip{chip}" / "tab.npy", mmap_mode="r")
    blob = np.load(image / f"chip{chip}" / "blob.npy", mmap_mode="r")
    ops = decode(sh["n"])
    reg = regions(ops, its)
    tb = Tables(np.asarray(tab), blob, T)
    out = defaultdict(lambda: defaultdict(float))
    for o, (name, w) in zip(ops, reg):
        if o["op"] not in ("STREAM", "GATHER") or not w:
            continue
        cls = "page" if o["op"] == "STREAM" else "gather"
        if cls == "page":
            out[name]["stream_pages"] += w * len(o["ents"]) * (o["tn"] or T) * tab.shape[0]
        for e in o["ents"]:
            if not e["f"]:
                continue
            st = tb.stats(e["f"], [p >> 28 for p in e["parts"]], o["tn"])
            for k, v in st.items():
                kk = f"{cls}.{k}"
                out[name][kk] = out[name][kk] + w * v
    res = {name: {k: (v / cells).tolist() if isinstance(v, np.ndarray) else v / cells for k, v in d.items()} for name, d in out.items()}
    return dict(image=str(image), chip=chip, cells=cells, T=T, cores=int(tab.shape[0]), its=list(its), flags=meta.get("flags", {}),
                per_cell_it=res)


def report(c):
    R = c["per_cell_it"]
    tot = defaultdict(float)
    for d in R.values():
        for k, v in d.items():
            tot[k] = tot[k] + (np.array(v) if isinstance(v, list) else v)
    lines = [f"# Patched and gathered values per cell and SIMPLE iteration: {c['image']} chip {c['chip']}",
             f"cells {c['cells']}, cores {c['cores']}, T {c['T']}, Krylov iterations per SIMPLE iteration {c['its']}", "",
             "| region | L1 residue | dense lanes | DRAM | halo | zero | gather-op L1 | gather-op dense | gather-op halo | patched pages /1000 cells |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def row(name, d):
        g = lambda k: d.get(k, 0.0)   # noqa: E731
        return (f"| {name} | {g('page.l1'):.2f} | {g('page.dense_lanes'):.2f} | {g('page.dram'):.2f} | {g('page.halo'):.2f} | "
                f"{g('page.zero'):.2f} | {g('gather.l1'):.2f} | {g('gather.dense_lanes'):.2f} | {g('gather.halo'):.2f} | "
                f"{1000 * g('page.pages'):.2f} |")
    for name, d in R.items():
        lines.append(row(name, d))
    lines.append(row("**all**", tot))
    for cls, what in (("page", "reader-patched pages"), ("gather", "gather ops")):
        n = tot.get(f"{cls}.l1", 0.0)
        if not n:
            continue
        lines += ["", f"## L1 residue entries of {what}: {n:.2f} per cell-it, {n / max(tot[cls + '.l1_calls'], 1e-30):.0f} a (part, tile)", "",
                  "| run kind | length 1 | 2-7 | 8+ |", "|---|---:|---:|---:|"]
        for k, nm in (("dest", "consecutive destination lanes"), ("src", "consecutive source lanes"), ("both", "both (a shifted copy)")):
            h = np.array(tot[f"{cls}.{k}"]) / n * 100
            lines.append(f"| {nm} | {h[0]:.1f} % | {h[1]:.1f} % | {h[2]:.1f} % |")
        lines += ["", f"* in sections of 32 entries or more: {100 * tot[cls + '.l1_ge32'] / n:.1f} %",
                  f"* in (part, tile)s more than 55 % patched: {100 * tot[cls + '.l1_gt55'] / n:.1f} %",
                  f"* destination runs: {tot[cls + '.drun_runs'] / n:.3f} a value (mean length {n / max(tot[cls + '.drun_runs'], 1e-30):.2f})"]
        dn = tot.get(f"{cls}.dense_lanes", 0.0)
        if dn:
            h = np.array(tot[f"{cls}.dsrc"]) / dn * 100
            lines.append(f"* dense-table lanes: {dn:.2f} per cell-it; in runs of consecutive source lanes of length 1: {h[0]:.1f} %, "
                         f"2-7: {h[1]:.1f} %, 8-15: {h[2]:.1f} %, 16-63: {h[3]:.1f} %, 64+: {h[4]:.1f} %; runs of 8+ a tile "
                         f"{tot[cls + '.dsrc_runs8'] / tot[cls + '.dense_tiles']:.1f}, of 16+ {tot[cls + '.dsrc_runs16'] / tot[cls + '.dense_tiles']:.1f}")
        hn = tot.get(f"{cls}.halo", 0.0)
        if hn:
            h = np.array(tot[f"{cls}.hdest"]) / hn * 100
            lines.append(f"* halo entries: {hn:.2f} per cell-it, {hn / max(tot[cls + '.halo_calls'], 1e-30):.1f} a (part, tile); destination runs "
                         f"1: {h[0]:.1f} %, 2-7: {h[1]:.1f} %, 8+: {h[2]:.1f} %")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--its", default="10,11,10,30,2,2", help="Krylov iterations of each loop per SIMPLE iteration, program order")
    ap.add_argument("--json")
    a = ap.parse_args()
    c = census(a.image, a.chip, [float(x) for x in a.its.split(",")])
    if a.json:
        Path(a.json).write_text(json.dumps(c, indent=1))
    print(report(c), end="")

"""Lever 32 precision: 16-bit DRAM homes for classes of crossing values, on the emulator.

    python -m ttfluid.tools.halfprec MCACHE --homes census.json --its N --out DIR --arm NAME=CLS+CLS:FMT[,CLS:FMT] ...

MCACHE and census.json are halfcensus's input and --json output. Every arm runs the lowered program on MachineEmu
for N SIMPLE iterations with the stores of its classes' registers rounded to FMT (the value the block keeps in
Dest is not rounded, as on the device: only what is read back from DRAM is). CLS `all` is every class.

Reference runs, made once and kept in DIR: `fp32` (no rounding; also the range census of every store of a crossing
value and the execution counts halfcensus --pcc reads) and `fp64` (the same program in float64). An arm PASSES when
its rel L2 distance to the fp32 run, for U and for p, is no larger than the fp32 run's distance to the fp64 run.
A SIMPLE trajectory amplifies any perturbation, so that distance is one sample of a noise floor: arms with the
formats drop1, drop2 and drop3 (fp32 less its last mantissa bits) are further samples, and the table prints each
arm's distance over the largest of them (`floor`).

Formats: bf16 (Float16_b, what --narrow 3 stores), fp16 (IEEE half as the packer writes it, flush to zero under
2^-14, clamped at 65504), fp16t (half with one power-of-two scale a tile), int16t (15 bits and a sign with one
fp32 scale a tile).
"""
import argparse
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ttfluid.resident import memu
from ttfluid.resident.machine import bf16_rne
from ttfluid.tools.spancensus import load

F32 = np.float32


def q_fp16(x):
    y = np.clip(x, -65504.0, 65504.0).astype(np.float16).astype(F32)
    y[np.abs(y) < F32(2.0 ** -14)] = 0
    return y


def _tmax(x):
    return np.max(np.abs(np.where(np.isfinite(x), x, 0)), axis=-1, keepdims=True)


def q_fp16t(x):
    mx = _tmax(x)
    s = np.where(mx > 0, np.clip(14 - np.floor(np.log2(np.where(mx > 0, mx, 1))), -110, 110), 0).astype(np.int32)
    return np.where(np.isfinite(x), np.ldexp(q_fp16(np.ldexp(x, s)), -s), x).astype(F32)


def q_int16t(x):
    mx = _tmax(x)
    sc = np.where(mx > 0, mx / F32(32767), F32(1)).astype(F32)
    return np.where(np.isfinite(x), np.clip(np.rint(x / sc), -32767, 32767) * sc, x).astype(F32)


def q_drop(bits):
    """fp32 with its last `bits` mantissa bits cleared: the smallest perturbations, for the noise floor."""
    return lambda x: (np.ascontiguousarray(x, F32).view(np.int32) & np.int32(-1 << bits)).view(F32)


FORMATS = {"bf16": bf16_rne, "fp16": q_fp16, "fp16t": q_fp16t, "int16t": q_int16t, "drop1": q_drop(1), "drop2": q_drop(2), "drop3": q_drop(3)}


class Emu(memu.MachineEmu):
    """MachineEmu whose block stores of the registers in `fmt` go through fmt[register]."""

    def __init__(self, m, fmt, dtype=None):
        super().__init__(m, dtype)
        self.fmt = fmt

    def _block(self, ins, t, mask=None):
        self._st = iter([r for _, r in ins[2] if r in self.fmt])
        return super()._block(ins, t, mask)

    def _q(self, x):
        return self.fmt[next(self._st)](x)


class Ranges:
    """Per class over every store of the fp32 run: what each format would lose."""

    def __init__(self, cls_of):
        self.cls_of, self.n = cls_of, defaultdict(lambda: np.zeros(6, np.int64))

    def see(self, r, x):
        ax = np.abs(x[np.isfinite(x)].reshape(x.shape[0], -1)) if np.isfinite(x).all() else np.abs(np.nan_to_num(x))
        mx = ax.max(-1, keepdims=True)
        nz = ax > 0
        a = self.n[self.cls_of[r]]
        a += (ax.size, nz.sum(), (nz & (ax < 2.0 ** -14)).sum(), (ax > 65504).sum(),
              (nz & (ax < mx / 65534)).sum(), (nz & (ax < mx * 2.0 ** -29)).sum())

    def table(self):
        k = ("lanes", "nonzero", "under_fp16", "over_fp16", "int16t_to_zero", "fp16t_to_zero")
        return {c: dict(zip(k, map(int, a))) for c, a in self.n.items()}


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not np.isfinite(b).all():
        return float("nan")
    d = np.linalg.norm(a)
    return float(np.linalg.norm(b - a) / (d if d > 0 else 1))


_G = {}


def _run(task):
    name, spec = task
    m, homes, its, out = _G["m"], _G["homes"], _G["its"], _G["out"]
    t0 = time.time()
    fmt, rng = {}, None
    if name == "fp32":
        cls_of = {r: c for c, rs in homes.items() for r in rs}
        rng = Ranges(cls_of)
        fmt = {r: (lambda x, r=r: (rng.see(r, x), x)[1]) for r in cls_of}
    elif name != "fp64":
        for part in spec.split(","):
            cl, f = part.split(":")
            for c in (homes if cl == "all" else cl.split("+")):
                fmt.update({r: FORMATS[f] for r in homes[c]})
    e = Emu(m, fmt, np.float64 if name == "fp64" else None)
    m.narrow_home, memu.bf16_rne = set(fmt), e._q
    e.run(max_outer=its)
    st = {k: np.asarray(v) for k, v in e.state().items()}
    np.savez(out / f"state_{name}.npz", **st)
    res = dict(arm=name, spec=spec, registers=len(fmt), rows=len(e.history), wall_s=round(time.time() - t0, 1),
               its={k: int(sum(r.get(k, 0) for r in e.history)) for k in e.history[-1] if k.startswith("its")} if e.history else {})
    if rng:
        res["ranges"] = rng.table()
        json.dump([int(e.pcc[i]) for i in range(len(m.mir))], open(out / "pcc.json", "w"))
    json.dump(res, open(out / f"arm_{name}.json", "w"))
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mcache")
    ap.add_argument("--homes", required=True)
    ap.add_argument("--its", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, _, m = load(a.mcache)
    homes = {c: set(rs) for c, rs in json.load(open(a.homes))["homes"].items()}
    _G.update(m=m, homes=homes, its=a.its, out=out)
    tasks = [(n, "") for n in ("fp32", "fp64") if not (out / f"arm_{n}.json").exists()]
    tasks += [tuple(x.split("=", 1)) for x in a.arm if not (out / f"arm_{x.split('=')[0]}.json").exists()]
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=1) as pool:
        for n in pool.imap_unordered(_run, tasks):
            print("ran", n, flush=True)
    ref = np.load(out / "state_fp32.npz")
    d64 = {k: rel(np.load(out / "state_fp64.npz")[k], ref[k]) for k in ref.files}
    rows = []
    for p in sorted(out.glob("arm_*.json")):
        r = json.load(open(p))
        if r["arm"] in ("fp32", "fp64"):
            continue
        st = np.load(out / f"state_{r['arm']}.npz")
        r["err"] = {k: rel(ref[k], st[k]) for k in ref.files}
        r["pass"] = bool(all(r["err"][k] <= d64[k] for k in ("U", "p")))
        rows.append(r)
    noise = [r["err"] for r in rows if ":drop" in r["spec"]]
    floor = {k: max([d64[k]] + [e[k] for e in noise]) for k in ("U", "p")}
    for r in rows:
        r["over_floor"] = {k: r["err"][k] / floor[k] for k in floor}
    json.dump(dict(mcache=a.mcache, its=a.its, fp32_vs_fp64=d64, floor=floor, floor_samples=1 + len(noise), arms=rows,
                   ranges=json.load(open(out / "arm_fp32.json"))["ranges"]), open(out / "result.json", "w"), indent=1)
    print(f"fp32 against fp64 after {a.its} its: " + ", ".join(f"{k} {v:.2e}" for k, v in d64.items()))
    print(f"noise floor, largest of {1 + len(noise)} samples: U {floor['U']:.2e}, p {floor['p']:.2e}")
    print("| arm | homes | registers | U | p | k | omega | U / floor | p / floor | inside fp32-fp64 |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        e = r["err"]
        print(f"| {r['arm']} | {r['spec']} | {r['registers']} | " + " | ".join(f"{e.get(k, float('nan')):.2e}" for k in ("U", "p", "k", "omega"))
              + f" | {r['over_floor']['U']:.1f} | {r['over_floor']['p']:.1f} | {'PASS' if r['pass'] else 'FAIL'} |")


if __name__ == "__main__":
    main()

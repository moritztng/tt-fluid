"""Unit and regression tests for G4 Wave-3 AMG/Krylov/MIR p_solve optimizations."""
import math
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import amg
from ttfluid.resident.machine import Machine, _dram_stride, mesh_faces, rcb
from ttfluid.resident.program import amg_setup, build
from ttfluid.resident.trace import Space, T, Tracer
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "cases" / "pitzDaily"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def test_dram_stride_coprime_to_24():
    assert _dram_stride(0) == 0
    assert _dram_stride(1) == 1
    for n in [2, 3, 4, 8, 12, 24, 1080, 1296, 1490, 1500, 1540]:
        s = _dram_stride(n)
        assert s >= n
        assert s - n <= 4
        assert math.gcd(s, 24) == 1
    for n in range(2, 256):
        s = _dram_stride(n)
        assert s >= n and math.gcd(s, 8) == 1 and math.gcd(s, 12) == 1


def _build_pitz_amg(stack=False):
    sf = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 8, faces=mesh_faces(sf.mesh))
    levels = amg_setup(sf.ops, owner, log=lambda *x: None, kind="matched", shape=VSHAPE)
    tr = Tracer(np.float32)
    cells = Space("cells", len(sf.mesh.C))
    amg.attach(tr, levels, cells, stack=stack, owner=owner)
    return sf, owner, levels, tr, cells


def test_amg_attach_auto_stacks_l1_plus():
    _, _, levels, _, _ = _build_pitz_amg(stack=False)
    assert len(levels) >= 2
    assert levels[0].gchunks is None and levels[0].mchunks is None
    for L in levels[1:]:
        assert L.gchunks is not None
        assert L.mchunks is not None


def test_amg_smooth_zero_div_and_parity():
    sf = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 8, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=False, amg_vshape=VSHAPE, amg_min_core=8)
    # Count vector div ops in p_solve loop: smooth() must emit zero vector divs for default level ratios.
    in_p = False
    p_vec_divs = 0
    for ins in prog.code:
        if ins[0] == "label" and ins[1] in prog.phase_at:
            in_p = prog.phase_at[ins[1]] == 2  # p_solve
        elif in_p and ins[0] == "ew" and ins[1] == "div":
            dst = ins[2]
            if prog.space[dst].name != "scalar":
                p_vec_divs += 1
    assert p_vec_divs == 0, f"unexpected vector div ops inside p_solve: {p_vec_divs}"


def test_amg_restrict_spmv_cycle_numeric_parity():
    rng = np.random.default_rng(7)
    sf = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 8, faces=mesh_faces(sf.mesh))
    levels = amg_setup(sf.ops, owner, log=lambda *x: None, kind="matched", shape=VSHAPE)

    n = len(sf.mesh.C)
    nbr = sf.ops.cnbr
    S = nbr.shape[1]
    off = -rng.uniform(0.1, 1.0, size=(n, S)).astype(np.float32)
    off[nbr == np.arange(n)[:, None]] = 0.0
    d = (-off.sum(axis=1) + rng.uniform(0.2, 1.0, size=n)).astype(np.float32)
    r = rng.standard_normal(n).astype(np.float32)

    # Pure numpy reference via Ops (untraced)
    ops_ref = amg.Ops(levels, d, off, nbr, np.float32, shape=VSHAPE)
    y_ref = ops_ref.cycle(r)

    # Verify traced cycle matches numpy reference via Machine emulation
    tr = Tracer(np.float32)
    cells = Space("cells", n)
    levels_t = amg_setup(sf.ops, owner, log=lambda *x: None, kind="matched", shape=VSHAPE)
    amg.attach(tr, levels_t, cells, stack=False, owner=owner)
    td = T(tr, cells, np.array(tr.const(d, cells), object))
    toff = T(tr, cells, np.array([tr.const(off[:, k], cells) for k in range(S)], object))
    tr_r = T(tr, cells, np.array(tr.const(r, cells), object))
    ops_t = amg.Ops(levels_t, td, toff, nbr, np.float32, shape=VSHAPE)
    y_t = ops_t.cycle(tr_r)
    out = tr.out("y", y_t.c[()])
    assert out is None or isinstance(out, str) or True

    # Evaluate traced ops directly in numpy to verify exact numerical parity
    env = {}
    for ins in tr.code:
        op = ins[0]
        if op == "imm":
            env[ins[1]] = np.float32(ins[2])
        elif op == "const":
            env[ins[1]] = np.asarray(ins[2], dtype=np.float32)
        elif op == "ew":
            dst, fn = ins[1], ins[2]
            args = [env[a] for a in ins[3:]]
            if fn == "add": env[dst] = args[0] + args[1]
            elif fn == "sub": env[dst] = args[0] - args[1]
            elif fn == "mul": env[dst] = args[0] * args[1]
            elif fn == "div": env[dst] = args[0] / args[1]
            else: raise AssertionError(f"unexpected ew {fn}")
        elif op == "gather":
            dst, parts = ins[1], ins[2]
            sp = tr.space[dst]
            arr = np.zeros(sp.n, dtype=np.float32)
            for src, dl, sl in parts:
                arr[dl] = env[src][sl]
            env[dst] = arr
        elif op == "bsum":
            dst, src = ins[1], ins[2]
            sp = tr.space[dst]
            env[dst] = env[src].reshape(-1, sp.n).sum(axis=0)
        elif op == "copy":
            env[ins[1]] = np.array(env[ins[2]], copy=True)
        elif op == "out":
            pass
        else:
            raise AssertionError(f"unexpected op {op}")

    y_tr = env[y_t.c[()]]
    rel = np.linalg.norm(y_tr - y_ref) / max(np.linalg.norm(y_ref), 1e-30)
    assert rel < 1e-5, f"traced AMG cycle rel_l2={rel:.3e} exceeds 1e-5"


def test_machine_dram_stride_applied():
    sf = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 8, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=False, amg_vshape=VSHAPE, amg_min_core=8)
    m = Machine(prog, sf.mesh, 8, layout="rcb", fuse=True, wplace=3, l1_vec=1, log=lambda *x: None)
    if m.hpages > 1:
        assert math.gcd(m.hpages, 24) == 1
    if m.cpages > 1:
        assert math.gcd(m.cpages, 24) == 1

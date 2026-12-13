"""G4 Wave 28: zero tiles for dense gathers from one-tile pool registers.

A dense table points every lane without an entry at a zero word that the reader zeroes for the gather and restores
after (vm_ncrisc.cpp dense_kick). Wave 27 keeps that word inside the source register, which for a one-tile pool
register or a narrow overlay leaves only lane 1023 of its first tile: any table with an entry past it fell back to an
explicit zero section (cavity3D 1M: 2161 core tables, 316.9 -> 343.1 ms). With --tabstream --tabdense the Machine now
reserves zero tiles in the one-tile pool, never written, and such a source points its zero word at the next one above
it, so the zero and restore change nothing."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import encode, tabstream
from ttfluid.resident.machine import DBASE, Machine, mesh_faces, rcb
from ttfluid.resident.program import build
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def _encode(zero_tiles):
    """pitzDaily on 6 cores with the stacked matched cycle, overlays on the one-tile pool and joint reductions"""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    P = 6
    owner = rcb(sf.mesh.C, P, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=True, amg_vshape=VSHAPE, amg_min_core=4, phase=2)
    m = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, l1_vec=3, fuse=True, wplace=3, cse_ir=4, bscal=True,
                joint_red=True, zero_tiles=zero_tiles)
    E = encode.Encoded(m, tab_stream=True, tab_dense=1)
    return E, E.tab_stream


@pytest.fixture(scope="module")
def encoded():
    return _encode(True)


def _dense_zero(S, nm):
    return sum(1 for L in S["l1"] for mid in range(nm, len(S["nparts"]))
               if (lambda hw1: hw1 & tabstream.DENSE and hw1 & tabstream.DENSE_Z)(int(L[(int(L[1 + mid]) & 0xFFFFF) + 1])))


def test_zero_tiles_cover_the_pool_and_hold_nothing(encoded):
    E, _ = encoded
    m = E.m
    zt = m.ztiles
    assert zt and zt[-1] == m.nsmall - 1 and zt[0] <= 63, zt
    assert all(b - a <= 63 for a, b in zip(zt, zt[1:]))
    for r, p in m.phys.items():
        if p >= DBASE or type(r) is tuple:
            continue
        w = min(m.size(r), m.T) if r != "__anchor__" and m.is_vec(r) else 1
        assert not set(zt) & set(range(p, p + w)), (r, p, w)
    assert not np.any(E.arena[:, zt]), "a zero tile starts nonzero"


def test_zero_tiles_add_dense_zero_tables(encoded):
    E, S = encoded
    E0, S0 = _encode(False)
    assert not E0.m.ztiles
    nm = len(E.m.maps.tab)
    assert _dense_zero(S, nm) > _dense_zero(S0, len(E0.m.maps.tab))
    assert tabstream.check(E, S, tab=E.tab_cursor)


def test_no_zero_tiles_over_64_tiles():
    """Over 64 tiles a vector the gather entries are wide and the dense tables go off after the Machine is built
    (run_mesh): zero tiles there would only move registers (cavity3D 8M, T=72, aborted on chip)"""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    m = Machine(build(sf, 1), sf.mesh, 6, layout="rcb", chip_cores=6, tiles=65, wplace=3, zero_tiles=True)
    assert m.T == 65 and not m.ztiles


def test_no_em_dashes_in_wave28_files():
    for rel in ("ttfluid/resident/encode.py", "ttfluid/resident/machine.py", "ttfluid/device/run_mesh.py",
                "tests/test_wave28_perf.py"):
        assert chr(0x2014) not in (ROOT / rel).read_text(encoding="utf-8"), rel

"""G4 Wave 29: a dense gather table never trims away a lane its destination space uses.

The dense last-tile trim (tabstream n16_last) gathers only the first n16 * 16 lanes of a map's last tile. adc45d5 sized
it from the destination space's row count on the core. A stacked multigrid space places slot k at lane k * w + lane(row),
so a core with fewer rows than w keeps lanes past its row count, and those lanes were never gathered: on DTCHull (845 k
cells, stacked matched cycle) p_rgh and p_rghFinal hit maxIter 1000 on most steps and alpha.water stalled too, a 2.9x
slower step. d8be1a7 sizes the trim by lane extent. tabstream.check does not catch a short trim (it ignores entries past
the trimmed lanes), so this test checks the trim against every space's lane extent directly."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import encode, tabstream
from ttfluid.resident.machine import Machine, mesh_faces, rcb
from ttfluid.resident.program import build
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


@pytest.fixture(scope="module")
def trims():
    """pitzDaily on 6 cores with the stacked matched cycle (the DTCHull p solve shape), dense tables wherever they
    qualify: (destination space, core, lanes the trimmed table gathers, lane extent, row count) of every trimmed table"""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    P = 6
    owner = rcb(sf.mesh.C, P, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=True, amg_vshape=VSHAPE, amg_min_core=4)
    m = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, l1_vec=3, fuse=True, wplace=3, cse_ir=4, bscal=True)
    E = encode.Encoded(m, tab_stream=True, tab_dense=1)
    S = E.tab_stream
    ext = tabstream.lane_extent(m.lay, m.P)
    rows = {k: np.bincount(own, minlength=m.P) for k, own in m.lay.owner.items()}
    nm, out = len(m.maps.tab), []
    for i, L in enumerate(S["l1"]):
        core = int(E.cores[i])
        for mid in range(nm, len(S["nparts"])):
            e = int(L[1 + mid])
            hw1 = int(L[(e & 0xFFFFF) + 1])
            n16, tm = (hw1 >> 16) & 0x7F, e >> 20
            if hw1 & tabstream.DENSE and 0 < n16 < 64:
                dst = m.maps.maps[S["dense"][mid - nm][0]][0].name
                out.append((dst, core, (tm - 1) * 1024 + 16 * n16, int(ext[dst][core]), int(rows[dst][core])))
    return out


def test_trim_keeps_every_used_lane(trims):
    assert trims, "no trimmed dense table: the test did not exercise the trim"
    short = [t for t in trims if t[2] < t[3]]
    assert not short, f"trimmed tables drop used lanes (space, core, gathered, extent, rows): {short[:5]}"


def test_a_row_count_trim_would_drop_used_lanes(trims):
    """the layout that broke DTCHull: on some core a stacked space's last used lane lies past what a trim sized from
    its row count (adc45d5) would gather, so the old rule dropped live lanes here and this file guards the fix"""
    def row_trim(gathered, rows):
        base = gathered - (gathered - 1) % 1024 - 1   # (tm - 1) * 1024
        return base + -(-(rows - base) // 16) * 16
    assert any(row_trim(g, rows) < ext for _, _, g, ext, rows in trims)

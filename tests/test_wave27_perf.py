"""G4 Wave 27: a dense gather table's zero word lies inside its own source register.

A DENSE_Z table points every lane without an entry at one source word that the reader zeroes for the gather and
restores after (vm_ncrisc.cpp dense_kick). The word used to be the cells' last lane, T * 1024 - 1, even when the
source was a multigrid register of fewer tiles, so the reader zeroed and restored a word of some other register.
On a 1M cavity that corrupted a live register: coarse-level agglomeration gave p 0.89 for 0.087 at step 2, and
`--phase-levels --jointred 1` went NaN, while the emulator (which does not run the streamed tables) was right.
The zero word is now the source register's own last lane, and `tabstream.check` (`--tscheck`) refuses any other."""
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


def test_zero_word_is_the_source_registers_last_free_lane():
    assert tabstream.zero_word(mx_src=1500, zw=2, src_ext=1286) == 2047      # a two-tile multigrid register
    assert tabstream.zero_word(mx_src=9000, zw=9, src_ext=9091) == 9 * 1024 - 1   # the cells
    assert tabstream.zero_word(mx_src=100, zw=1, src_ext=40) == 1023
    assert tabstream.zero_word(mx_src=2047, zw=2, src_ext=1286) is None      # a local entry reads the last lane
    assert tabstream.zero_word(mx_src=1500, zw=2, src_ext=2048) is None      # the register has no free lane


@pytest.fixture(scope="module")
def encoded():
    """pitzDaily on 6 cores with the stacked matched cycle, the level markers and joint reductions (the 1M NaN
    combination), dense tables on every map that qualifies"""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    P = 6
    owner = rcb(sf.mesh.C, P, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=True, amg_vshape=VSHAPE, amg_min_core=4, phase=2)
    m = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, l1_vec=3, fuse=True, wplace=3, cse_ir=4, bscal=True,
                joint_red=True)
    E = encode.Encoded(m, tab_stream=True, tab_dense=1)
    return E, E.tab_stream


def _zero_tables(E, S):
    """(core, twin, zero word, source register tiles) of every DENSE_Z table"""
    nm, out = len(E.m.maps.tab), []
    for i, L in enumerate(S["l1"]):
        for mid in range(nm, len(S["nparts"])):
            hw1 = int(L[(int(L[1 + mid]) & 0xFFFFF) + 1])
            if hw1 & tabstream.DENSE and hw1 & tabstream.DENSE_Z:
                out.append((i, mid, (hw1 >> tabstream.DENSE_ZT & 63) << 10 | 1023, S["dense"][mid - nm][4]))
    return out


def test_zero_words_stay_inside_narrow_source_registers(encoded):
    E, S = encoded
    zt = _zero_tables(E, S)
    assert all(z < zw * 1024 for _, _, z, zw in zt)
    narrow = [t for t in zt if t[3] < E.m.T]
    assert narrow, "no DENSE_Z table reads a register narrower than the cells: the test did not exercise the fix"
    assert tabstream.check(E, S, tab=E.tab_cursor)


def test_check_refuses_a_zero_word_outside_its_register(encoded):
    E, S = encoded
    i, mid, z, zw = next(t for t in _zero_tables(E, S) if t[2] > 1023)
    nm = len(E.m.maps.tab)
    dense = list(S["dense"])
    dense[mid - nm] = tuple(dense[mid - nm][:4]) + (z >> 10,)    # claim the register is one tile short of its zero word
    with pytest.raises(AssertionError, match="outside the"):
        tabstream.check(E, dict(S, dense=dense), tab=E.tab_cursor)


def test_no_em_dashes_in_wave27_files():
    for rel in ("ttfluid/resident/tabstream.py", "ttfluid/resident/encode.py", "ttfluid/device/kernels/vm_ncrisc.cpp",
                "tests/test_wave27_perf.py"):
        assert chr(0x2014) not in (ROOT / rel).read_text(encoding="utf-8"), rel

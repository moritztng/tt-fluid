"""Bit-exact regression tests for Gate G4 Wave 16c CPU lowering optimizations."""
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from ttfluid.lower.image import Image
from ttfluid.resident import deadpass, encode, machine, tabstream
from ttfluid.resident.program import build
from ttfluid.solver import ell as ell_mod
from ttfluid.solver import foamio
from ttfluid.solver import mesh as mesh_mod
from ttfluid.solver.pimple import open_case

ROOT = Path(__file__).resolve().parents[1]
PITZ = ROOT / "cases" / "pitzDaily"


def _pitz_machine():
    s = open_case(PITZ, backend="ell", dtype=np.float32, log=lambda *a: None)
    prog = build(s, 2, phase=True)
    m = machine.Machine(
        prog, s.mesh, P=16, layout="rcb", fuse=True, lsched=True,
        deadpass=True, kfold=True, log=lambda *a: None,
    )
    return m


def test_stream_tables_matches_tabstream_and_pin_cache():
    m = _pitz_machine()
    e_fast = encode.Encoded(
        m, page=True, pdev=16, tab_stream=True, tab_sort=True,
        tab_dense=530, tab_pin=0, workers=4,
    )
    e_fast_pin = encode.Encoded(
        m, page=True, pdev=16, tab_stream=True, tab_sort=True,
        tab_dense=530, tab_pin=160000, workers=4,
    )
    # Reference path via tabstream.stream (forced when RUNSTATS is non-None)
    m_ref = _pitz_machine()
    old_rs = tabstream.RUNSTATS
    try:
        tabstream.RUNSTATS = []
        e_ref = encode.Encoded(
            m_ref, page=True, pdev=16, tab_stream=True, tab_sort=True,
            tab_dense=530, tab_pin=0, workers=4,
        )
        e_ref_pin = encode.Encoded(
            m_ref, page=True, pdev=16, tab_stream=True, tab_sort=True,
            tab_dense=530, tab_pin=160000, workers=4,
        )
    finally:
        tabstream.RUNSTATS = old_rs

    for a, b in ((e_fast, e_ref), (e_fast_pin, e_ref_pin)):
        np.testing.assert_array_equal(a.tab, b.tab)
        np.testing.assert_array_equal(a.tab_blob, b.tab_blob)
        np.testing.assert_array_equal(a.tab_halo, b.tab_halo)
        assert a.tab_stream["loc"] == b.tab_stream["loc"]
        assert a.tab_stream["staging_bytes"] == b.tab_stream["staging_bytes"]
    # _enc_tabstream_cache should be released after auto-tabpin retry
    assert not hasattr(m, "_enc_tabstream_cache")


def test_chip_arena_consume_once_and_neg_zero_preserved():
    m = _pitz_machine()
    e = encode.Encoded(
        m, page=True, pdev=16, tab_stream=True, tab_sort=True,
        tab_dense=530, tab_pin=160000, arena=False, workers=4,
    )
    # First call consumes _enc_arena_once; second call rebuilds from scratch
    a1, h1, c1 = e.chip_arena(rows=slice(0, 16), evict=None)
    a2, h2, c2 = e.chip_arena(rows=slice(0, 16), evict=None)
    np.testing.assert_array_equal(a1.view(np.uint32), a2.view(np.uint32))
    np.testing.assert_array_equal(h1.view(np.uint32), h2.view(np.uint32))
    np.testing.assert_array_equal(c1.view(np.uint32), c2.view(np.uint32))


def test_deadpass_uniform_pages_filtered_cols():
    rng = np.random.default_rng(7)
    arr = np.zeros((6, 10, deadpass.LANES), np.float32)
    arr[:, 1, :] = 1.5
    arr[2, 1, 511] = 2.0  # break uniformity on row 2
    arr[:, 3, :] = np.float32(-0.0)
    arr[0, 3, 1023] = np.float32(0.0)  # +0.0 vs -0.0 must not match
    arr[:, 7, :] = rng.standard_normal((6, deadpass.LANES)).astype(np.float32)
    full = deadpass._uniform_pages(arr)
    cols = [1, 3, 7, 9]
    sub = deadpass._uniform_pages(arr, cols)
    np.testing.assert_array_equal(sub, full[:, cols])
    assert sub[0, 1] == -1
    assert sub[1, 1] == deadpass.ZERO_NEG
    assert sub[2, 0] == -1
    assert sub[0, 0] == np.float32(1.5).view(np.uint32)


def test_ell_parallel_lexsort_matches_serial_uniform_and_padded():
    m = mesh_mod.Mesh(PITZ)
    with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}):
        e1 = ell_mod.Ell(m, dtype=np.float32, order="face")
    # Force parallel path even on pitzDaily (nTot ~73k > 65536)
    with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}):
        e4 = ell_mod.Ell(m, dtype=np.float32, order="face")
    np.testing.assert_array_equal(e4.nbr, e1.nbr)
    np.testing.assert_array_equal(e4.face, e1.face)
    np.testing.assert_array_equal(e4.side, e1.side)
    np.testing.assert_array_equal(e4.mask, e1.mask)
    np.testing.assert_array_equal(e4.Sf, e1.Sf)
    np.testing.assert_array_equal(e4.magSf, e1.magSf)
    np.testing.assert_array_equal(e4.dc, e1.dc)
    np.testing.assert_array_equal(e4.wown, e1.wown)


def test_foamio_zero_copy_binary_and_mesh_parallel_read(tmp_path):
    # Verify _split_header_pos matches _split_header on binary payload
    raw = (
        b"FoamFile { format binary; class labelList; }\n"
        b"4\n(" + np.array([10, 20, 30, 40], dtype="<i4").tobytes() + b")\n"
    )
    p = tmp_path / "owner"
    p.write_bytes(raw)
    got = foamio.read_labels(p)
    np.testing.assert_array_equal(got, np.array([10, 20, 30, 40], dtype=np.int64))

    # Parallel vs serial Mesh load parity
    with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}):
        m1 = mesh_mod.Mesh(PITZ)
    with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}):
        m4 = mesh_mod.Mesh(PITZ)
    np.testing.assert_array_equal(m4.points, m1.points)
    np.testing.assert_array_equal(m4.owner, m1.owner)
    np.testing.assert_array_equal(m4.neighbour, m1.neighbour)
    np.testing.assert_array_equal(m4.C, m1.C)
    np.testing.assert_array_equal(m4.V, m1.V)
    np.testing.assert_array_equal(m4.Sf, m1.Sf)
    np.testing.assert_array_equal(m4.Cf, m1.Cf)


def test_image_chip_of_and_write_k1_parity(tmp_path):
    rng = np.random.default_rng(11)
    P = 8
    L0 = 64
    tab_rows = [rng.integers(0, 100000, size=48, dtype=np.uint32).tolist() for _ in range(P)]
    arena = rng.standard_normal((P, 2, 1024)).astype(np.float32)
    home = np.zeros((P, 2, 1024), np.float32)
    consts = np.zeros((P, 2, 1024), np.float32)
    tab_halo = np.arange(P, dtype=np.uint32)

    class _FakeE:
        tab_stream = False
        tab_blob = None

    _FakeE.arena = arena
    _FakeE.home = home
    _FakeE.consts = consts
    _FakeE.tab_halo = tab_halo
    shared = dict(
        scalars=dict(K=1, P=P, TBP=0),
        flags={},
        info={},
        sizes={},
        out_names=[],
        gtab={},
        state=[],
        spaces={"cells": 16},
        c=np.array([1, 2], np.uint32),
        b=np.array([3, 4], np.uint32),
        n=np.array([5, 6], np.uint32),
        const_state={},
    )

    def _members(name):
        return np.arange(16, dtype=np.int64), np.zeros(16, np.int32), np.arange(16, dtype=np.int32)

    ch = Image.chip_of(_FakeE, tab_rows, slice(0, P), L0, shared, _members)
    ref_tab = np.zeros((P, L0), np.uint32)
    for i, row in enumerate(tab_rows):
        ref_tab[i, :len(row)] = row
    np.testing.assert_array_equal(ch["tab"], ref_tab)
    img = Image(shared, {0: ch})
    d = tmp_path / "img_k1"
    img.write(d)
    loaded = Image.load(d)
    assert Image.digest_chip(shared, ch) == Image.digest_chip(loaded.shared, loaded.chip(0))

"""Unit and regression tests for G4 Wave-24 process-wall (host overhead) levers."""
from pathlib import Path

import numpy as np

from ttfluid.resident import deadpass, encode
from test_lowering_wave6 import _pitz_machine

ROOT = Path(__file__).resolve().parent.parent


def test_deadpass_fork_pool_matches_serial(monkeypatch):
    """Distinct cores analyzed in forked workers give the serial loop's masks, core for core."""
    m, _, _ = _pitz_machine(workers=1)
    E = encode.Encoded(m, page=True, pdev=16, tab_stream=True, tab_sort=True, tab_dense=530, arena=True, workers=1)
    monkeypatch.setattr(deadpass, "_PAR_MIN", 10 ** 9)
    ref = deadpass.analyze_deadpass(m, E.cores, E.consts, E.arena, E.home, tab_stream=True)
    monkeypatch.setattr(deadpass, "_PAR_MIN", 1)
    par = deadpass.analyze_deadpass(m, E.cores, E.consts, E.arena, E.home, tab_stream=True)
    assert par[0] == ref[0]
    assert par[1] == ref[1]
    np.testing.assert_array_equal(par[2], ref[2])
    assert par[3] == ref[3]


def test_amg_pair_key_unique_matches_row_unique():
    """One int64 key I * nc + J gives np.unique(axis=0)'s pairs, order and inverse."""
    rng = np.random.default_rng(24)
    for dt in (np.int32, np.int64):
        nc = 3000
        I = rng.integers(0, nc, 50000).astype(dt)
        J = rng.integers(0, nc, 50000).astype(dt)
        p_ref, inv_ref = np.unique(np.c_[I, J], axis=0, return_inverse=True)
        key, inv = np.unique(I.astype(np.int64) * nc + J, return_inverse=True)
        pairs = np.c_[key // nc, key % nc].astype(I.dtype, copy=False)
        assert pairs.dtype == p_ref.dtype
        np.testing.assert_array_equal(pairs, p_ref)
        np.testing.assert_array_equal(inv.ravel(), inv_ref.ravel())
    src = (ROOT / "ttfluid" / "resident" / "amg.py").read_text(encoding="utf-8")
    assert "axis=0, return_inverse" not in src
    assert "I[off_pair].astype(np.int64) * nc + J[off_pair]" in src


def test_no_em_dashes_in_wave24_files():
    for rel in [
        "ttfluid/resident/deadpass.py",
        "ttfluid/resident/amg.py",
        "ttfluid/device/run_mesh.py",
        "tests/test_wave24_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

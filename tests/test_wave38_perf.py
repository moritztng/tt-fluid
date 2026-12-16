"""Wave 38: the Ell rows memo (cold lowering wall). The per-slot mesh vectors of a row block are built once and kept
read-only; a caller that needs to change them takes a copy."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver.simple import SimpleFoam

CASE = Path(__file__).resolve().parents[1] / "cases" / "pitzDaily"
SLOTS = ("slot_corr", "slot_dself", "slot_dother", "slot_dCC")


@pytest.fixture(scope="module")
def ell():
    return SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None).ops.e


@pytest.mark.parametrize("name", SLOTS)
def test_rows_memo_hits_and_is_read_only(ell, name):
    r = slice(0, ell.nCells)
    a = getattr(ell, name)(r)
    assert getattr(ell, name)(slice(0, ell.nCells)) is a   # the same rows: built once
    assert not a.flags.writeable
    with pytest.raises(ValueError):
        a[...] = 0


@pytest.mark.parametrize("name", SLOTS)
def test_rows_memo_matches_a_fresh_build(ell, name):
    full = getattr(ell, name)(slice(0, ell.nCells))
    half = slice(0, ell.nCells // 2)
    part = getattr(ell, name)(half)   # other rows: rebuilt, and they agree with the full block
    np.testing.assert_array_equal(part, full[half])
    fresh = getattr(type(ell), name).__wrapped__(ell, half)
    np.testing.assert_array_equal(part, fresh)


def test_slot_dlim_copies(ell):
    r = slice(0, ell.nCells)
    d = ell.slot_dself(r)
    before = d.copy()
    lim = ell.slot_dlim(r)
    assert lim.flags.writeable and lim is not d
    np.testing.assert_array_equal(ell.slot_dself(r), before)

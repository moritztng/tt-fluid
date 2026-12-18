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


# ---- --l1 auto slot walk (ttfluid/lower/l1_slots.py) ----------------------------------------------------------------
from ttfluid.lower.l1_slots import most_slots  # noqa: E402


def _walk(cb_of, k, T, tgt, full):
    calls = []
    limit = lambda j: tgt if j >= 6 else full

    def at(j):
        calls.append(j)
        cb = cb_of(j)
        return cb <= limit(j) or j == 0, ("E", j), cb
    k, E = most_slots(at, k, T, limit)
    return k, E, calls


def test_most_slots_naca_and_db1m_sizes():
    # CB bytes the 1 M-cell lowerings measured at each slot count (naca_1Mb T=10, db1m T=9), budget 1,358,000 B
    naca = {22: 1406016, 21: 1365120, 20: 1324288}
    db = {24: 1411456, 23: 1374528, 22: 1337728}
    assert _walk(naca.__getitem__, 22, 10, 1358000, 1458000) == (20, ("E", 20), [22, 20])
    assert _walk(db.__getitem__, 24, 9, 1358000, 1458000) == (22, ("E", 22), [24, 22])


def test_most_slots_is_the_most_that_fit():
    # every slot frees T tiles give or take 64 B: the walk ends on the largest count that fits, from any start
    T, tile = 7, 4096
    for base in range(800000, 1000000, 9973):
        cb_of = lambda j: base + j * T * tile + (64 if j % 2 else -64)
        for k in range(8, 30):
            got, _, calls = _walk(cb_of, k, T, 1100000, 1100000)
            want = max([j for j in range(k + 1) if cb_of(j) <= 1100000] or [0])
            assert got == want, (base, k, got, want)
            assert calls[-1] == got


def test_most_slots_walks_back_up_below_six():
    # under 6 slots the budget is the whole L1: a guess that lands below 6 climbs to the last count that fits
    cb_of = lambda j: 1000000 + j * 40960
    k, _, calls = _walk(cb_of, 12, 10, 1100000, 1180000)
    assert k == 4 and calls[-1] == 4


# ---- `ttfluid run` keeps control after a finished device run ----------------------------------------------------------
def test_cli_runs_run_mesh_with_in_cli_set(tmp_path, monkeypatch):
    # run_mesh leaves through os._exit only when standalone; under the cli IN_CLI is set for the run and reset after,
    # so the cli still writes its summary, receipt and --json envelope
    import shutil

    import ttfluid.cli as cli
    import ttfluid.device

    seen = []

    def fake_run_module(name, run_name=None):
        seen.append((name, ttfluid.device.IN_CLI))
        raise SystemExit(0)

    monkeypatch.setattr(cli.runpy, "run_module", fake_run_module)
    case = tmp_path / "pitzDaily"
    shutil.copytree(CASE, case)
    try:
        cli.main(["check", str(case), "-n", "1"])
    except SystemExit:
        pass
    assert seen == [("ttfluid.device.run_mesh", True)]
    assert ttfluid.device.IN_CLI is False
    src = (Path(cli.__file__).parent / "device" / "run_mesh.py").read_text()
    assert "if not ttfluid.device.IN_CLI:" in src


def test_most_slots_puts_back_a_step_up_that_does_not_fit():
    # with keep(), the climb below 6 that overshoots restores the kept lowering instead of lowering it again
    cb_of = lambda j: 1000000 + j * 40960
    limit = lambda j: 1100000 if j >= 6 else 1180000
    calls, state = [], {"placed": None}

    def at(j):
        calls.append(j)
        state["placed"] = j
        cb = cb_of(j)
        return cb <= limit(j) or j == 0, ("E", j), cb

    def keep():
        held = state["placed"]
        return lambda: state.update(placed=held)

    k, E = most_slots(at, 12, 10, limit, keep=keep)
    assert (k, E, state["placed"]) == (4, ("E", 4), 4)
    assert calls.count(4) == 1 and calls[-1] == 5   # 4 lowered once, 5 tried and put back

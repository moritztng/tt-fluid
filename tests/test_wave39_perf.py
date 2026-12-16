"""Wave 39: the --l1 auto probes re-stream the same gather tables, so the sorted local sections and dense halves are
memoised across Encoded builds on one Machine. A probe that hits the memo streams the same tables a fresh build does,
and the memo entries are read-only."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def machine():
    import ttfluid.resident.trace as tr
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    tr.FIELD_MAJOR = True
    s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32, log=lambda *x: None, ell_order="face")
    prog = build(s, 1, phase=True)
    m = Machine(prog, s.mesh, 3, layout="rcb", tiles=20, chip_cores=3, chip_line=True,
                l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
                lsched=True, sliced=True, cse_ir=2, hlate=True, pseg=4, span=2, lsplit=1, log=lambda *x: None)
    return m, prog


def _enc(m, prog):
    from ttfluid.resident.encode import Encoded
    return Encoded(m, page=True, tab_stream=True, tab_sort=True, tab_dense=530, phase=prog.phase_at)


def _forget(m):
    for name in ("_enc_tabstream_memo", "_enc_tabstream_cache"):
        if hasattr(m, name):
            delattr(m, name)


def _tables(E):
    return E.tab.copy(), E.tab_blob.copy(), E.c[:] if isinstance(E.c, list) else np.asarray(E.c).copy()


@pytest.mark.parametrize("k", [1, 0])
def test_probe_with_the_memo_streams_what_a_fresh_build_does(machine, k):
    m, prog = machine
    _forget(m)
    _enc(m, prog)                      # fills the memo, as the first --l1 auto encode does
    m.place(k, lambda *x: None)
    assert getattr(m, "_enc_tabstream_memo", None) is not None
    hit = _tables(_enc(m, prog))
    _forget(m)
    fresh = _tables(_enc(m, prog))
    assert np.array_equal(hit[0], fresh[0]) and np.array_equal(hit[1], fresh[1])
    assert list(hit[2]) == list(fresh[2])


def test_memo_entries_are_read_only(machine):
    m, prog = machine
    _forget(m)
    _enc(m, prog)
    entries = [v for d in m._enc_tabstream_memo[2] for v in d.values()]
    assert entries and not any(v.flags.writeable for v in entries)

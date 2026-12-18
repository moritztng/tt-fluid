"""Preparing a case from what an earlier one left (ttfluid/lower/mesh_cache.py and the value split of the run cache).

The program a case traces to must not change through the cache, and the property the value split rests on must hold:
a 0/ value (an internal field, a patch value) reaches the program only as the start state, never as a constant, an
immediate or the program's shape."""
import shutil
from pathlib import Path

import numpy as np

from ttfluid.lower import mesh_cache
from ttfluid.lower.cache import Cache
from ttfluid.resident.program import build
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]


def trace(case):
    s = SimpleFoam(case, backend="ell", dtype=np.float32, log=lambda *x: None)
    return build(s, 50, amg_kind="matched")


def diff(a, b):
    """{instruction kind: count} of the instructions a and b differ in; 'shape' when an opcode or register differs."""
    assert len(a.code) == len(b.code), "the programs differ in length"
    out = {}
    for x, y in zip(a.code, b.code):
        if repr(x[:2]) != repr(y[:2]):
            kind = "shape"
        elif x[0] == "gather":
            kind = None if all(repr(p) == repr(q) and np.array_equal(c, d) and np.array_equal(e, f)
                               for (p, c, e), (q, d, f) in zip(x[2], y[2])) and len(x[2]) == len(y[2]) else "gather"
        else:
            same = len(x) == len(y) and all(np.array_equal(p, q, equal_nan=True) if isinstance(p, np.ndarray) or isinstance(q, np.ndarray)
                                            else p == q for p, q in zip(x, y))
            kind = None if same else x[0]
        if kind:
            out[kind] = out.get(kind, 0) + 1
    return out


def edit(case, name, old, new):
    p = case / name
    text = p.read_text()
    assert old in text, (name, old)
    p.write_text(text.replace(old, new))


def test_cached_mesh_traces_the_same_program(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    shutil.copytree(a, b)
    edit(b, "0/U", "uniform (10 0 0)", "uniform (13 0 0)")
    cache = Cache(tmp_path / "cache", log=lambda *x, **k: None)
    with mesh_cache.cached(cache):
        miss = trace(a)
        hit = trace(b)   # mesh and wall distance read back for a case with other values
    assert sorted(p.name.split("-")[0] for p in (tmp_path / "cache").iterdir()) == ["mesh", "walldist"]
    assert diff(miss, trace(a)) == {}
    assert diff(hit, trace(b)) == {}


def test_field_values_reach_only_the_start_state(tmp_path):
    a = tmp_path / "a"
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    base = trace(a)
    for name, old, new in (("0/U", "uniform (10 0 0)", "uniform (13 0 0)"),          # inlet value
                           ("0/U", "internalField   uniform (0 0 0)", "internalField   uniform (3 0.5 0)"),
                           ("0/k", "internalField   uniform 0.375", "internalField   uniform 0.5")):
        b = tmp_path / ("b" + str(abs(hash(new))))
        shutil.copytree(a, b)
        edit(b, name, old, new)
        assert set(diff(base, trace(b))) == {"state"}, (name, new)


def test_a_dictionary_value_changes_the_program(tmp_path):
    # the control: nu is a constant of the program, so the split must key on it (the gate above can fail)
    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    shutil.copytree(a, b)
    edit(b, "constant/transportProperties", "1e-05", "2e-05")
    assert set(diff(trace(a), trace(b))) - {"state"}

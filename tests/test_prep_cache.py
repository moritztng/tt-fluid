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


FLAGS = ("--arch bh --mesh 1,2 --cores 4 --layout rcb --strips --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 8192 --tabstream --tsort 1 "
         "--lsched --phase --sliced --fuse --cse 1 --hlate 1 --l1 1 --tabpin 0 --min-free-gb 1").split()


def lower(case, d):
    import os
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", "50", *FLAGS, "--case", str(case), "--images", str(d)],
                       cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0"), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return d


def test_images_of_one_case_run_another_from_its_start_state(tmp_path):
    from ttfluid.lower import start
    a, b, c = (tmp_path / x for x in "abc")
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    shutil.copytree(a, b)
    shutil.copytree(a, c)
    edit(b, "0/U", "uniform (10 0 0)", "uniform (13 0 0)")                       # inlet speed: same zero registers
    edit(c, "0/U", "internalField   uniform (0 0 0)", "internalField   uniform (3 0.5 0)")   # U starts non-zero
    assert start.split_digest(a)[0] == start.split_digest(b)[0] == start.split_digest(c)[0]
    assert start.split_digest(a)[1] != start.split_digest(b)[1]
    img, mesh = lower(a, tmp_path / "img_a"), tmp_path / "mesh"
    assert start.record(img, a, mesh)["state_ok"]
    st = start.start_state(img, b, mesh, tmp_path / "b.npz")
    assert st is not None
    assert start.differences(img, st, lower(b, tmp_path / "img_b")) == []     # the device is given the same run
    assert start.start_state(img, c, mesh, tmp_path / "c.npz") is None        # a zero register would fold otherwise
    # and the gate can fail: a started from its own values is not b's run
    own = start.start_state(img, a, mesh, tmp_path / "a.npz")
    d = start.differences(img, own, tmp_path / "img_b")
    assert d and {x.split("/")[1] for x in d} <= {"arena", "home"}

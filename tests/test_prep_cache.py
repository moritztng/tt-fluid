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
    assert sorted(p.name.split("-")[0] for p in (tmp_path / "cache").iterdir()) == ["ell", "mesh", "walldist"]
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
    edit(b, "system/controlDict", "endTime         2000;", "endTime         500;")   # and a shorter, sparser run
    edit(b, "system/controlDict", "writeInterval   100;", "writeInterval   250;")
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


def test_the_key_misses_on_what_shapes_the_program_and_hits_on_values(tmp_path):
    """Every change that reaches the program is a new key: mesh, schemes, solver settings, a dictionary value, a
    boundary type, the start time. Values in 0/ and a steady run's length are not."""
    from ttfluid.lower import start
    base = tmp_path / "base"
    shutil.copytree(ROOT / "cases" / "pitzDaily", base)
    free0, values0 = start.split_digest(base)
    misses = [("constant/polyMesh/points", "(-0.0206 0 -0.0005)", "(-0.0207 0 -0.0005)"),
              ("system/fvSchemes", "bounded Gauss linearUpwind grad(U)", "bounded Gauss upwind"),
              ("system/fvSolution", "tolerance       1e-06;", "tolerance       1e-07;"),
              ("constant/transportProperties", "1e-05", "2e-05"),
              ("0/U", "type            noSlip;", "type            slip;"),
              ("system/controlDict", "deltaT          1;", "deltaT          2;")]
    hits = [("0/U", "uniform (10 0 0)", "uniform (20 0 0)"),
            ("0/k", "internalField   uniform 0.375;", "internalField   uniform 0.5;"),
            ("system/controlDict", "endTime         2000;", "endTime         300;"),
            ("system/controlDict", "writeInterval   100;", "writeInterval   7;")]
    for i, (f, old, new) in enumerate(misses + hits):
        c = tmp_path / str(i)
        shutil.copytree(base, c)
        edit(c, f, old, new)
        free, values = start.split_digest(c)
        assert (free == free0) == (i >= len(misses)), (f, old, new)
    cav = tmp_path / "cavity"   # a transient solver reads endTime into its time loop: a miss
    shutil.copytree(ROOT / "cases" / "cavity", cav)
    f0 = start.split_digest(cav)[0]
    edit(cav, "system/controlDict", "endTime         0.5;", "endTime         0.6;")
    assert start.split_digest(cav)[0] != f0


def test_the_run_cache_serves_a_value_sweep_from_one_lowering(tmp_path):
    """ttfluid run's cache (lower/run_cache.py): the lowering of one case serves an inlet change from its images with
    the new start state, a dictionary change misses, and a start that zeroes other registers gets its own entry."""
    from ttfluid.lower import run_cache
    a, b, nu, z = (tmp_path / x for x in ("a", "b", "nu", "z"))
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    for c in (b, nu, z):
        shutil.copytree(a, c)
    edit(b, "0/U", "uniform (10 0 0)", "uniform (17 0 0)")
    edit(b, "system/controlDict", "endTime         2000;", "endTime         900;")
    edit(nu, "constant/transportProperties", "1e-05", "2e-05")
    edit(z, "0/U", "internalField   uniform (0 0 0)", "internalField   uniform (3 0.5 0)")
    rc, runner = run_cache.RunCache(tmp_path / "cache"), ["case", "50", *FLAGS]
    e = rc.entry(a, runner)
    assert not e.hit
    lower(a, e.tmp)
    assert e.store() and e.record(a, rc.meshes)["state_ok"]
    assert rc.entry(a, runner).hit and rc.entry(a, runner).state is None   # its own values: the images as they are
    eb = rc.entry(b, runner)
    assert eb.hit and eb.path == e.path and eb.state is not None
    assert eb.run_flags() == ["--from-images", str(e.path), "--state-in", str(eb.state)]
    assert start_differences(e.path, eb.state, lower(b, tmp_path / "img_b")) == []
    assert not rc.entry(nu, runner).hit
    ez = rc.entry(z, runner)
    assert not ez.hit and ez.path != e.path


def start_differences(*a):
    from ttfluid.lower import start
    return start.differences(*a)


def test_cached_multigrid_traces_the_same_program(tmp_path):
    """The pressure multigrid's setup comes back from the mesh cache for a case with other values, same program."""
    from ttfluid.resident import program
    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    shutil.copytree(a, b)
    edit(b, "0/U", "uniform (10 0 0)", "uniform (13 0 0)")

    def amg_trace(case):
        s = SimpleFoam(case, backend="ell", dtype=np.float32, log=lambda *x: None)
        owner = (np.arange(s.mesh.nCells) * 4 // s.mesh.nCells).astype(np.int64)
        return program.build(s, 50, amg_owner=owner, amg_kind="matched")

    cache = Cache(tmp_path / "cache", log=lambda *x, **k: None)
    with mesh_cache.cached(cache):
        miss, hit = amg_trace(a), amg_trace(b)
    assert any(p.name.startswith("amg-") for p in (tmp_path / "cache").iterdir())
    assert diff(miss, amg_trace(a)) == {}
    assert diff(hit, amg_trace(b)) == {}


def test_wall_distance_on_threads_is_bit_identical(monkeypatch):
    """WallDistance's nearest-face distances run in blocks on threads: every value is the one block-free code gives."""
    from ttfluid.solver import turbulence
    from ttfluid.solver.simple import case_mesh
    m = case_mesh(ROOT / "cases" / "pitzDaily")
    monkeypatch.setattr(turbulence.WallDistance, "THREADS", 1)
    monkeypatch.setattr(turbulence.WallDistance, "CHUNK", 1 << 22)
    one = vars(turbulence.WallDistance(m))
    monkeypatch.setattr(turbulence.WallDistance, "THREADS", 8)
    monkeypatch.setattr(turbulence.WallDistance, "CHUNK", 1 << 9)
    many = vars(turbulence.WallDistance(m))
    assert one.keys() == many.keys()
    for k, v in one.items():
        if isinstance(v, np.ndarray):
            assert v.dtype == many[k].dtype and np.array_equal(v.view(np.uint8), many[k].view(np.uint8)), k
        elif isinstance(v, dict):
            assert all(np.array_equal(np.asarray(v[q]).view(np.uint8), np.asarray(many[k][q]).view(np.uint8)) for q in v), k


def test_cell_limited_gradient_on_threads_is_bit_identical(monkeypatch):
    """The host cellLimited gradient (kOmegaSST's grad(U) in correctNut, most of a start state) runs its row blocks
    on the ops pool: every value is the one the serial loop gives."""
    from ttfluid.solver import ops
    s = SimpleFoam(ROOT / "cases" / "pitzDaily", backend="ell", dtype=np.float64, log=lambda *x: None)
    o = ops.EllOps(s.mesh, np.float64, chunk=512)
    assert len(o._rows()) > 8
    g = np.random.default_rng(0).standard_normal((s.mesh.nCells, 3, 3))
    monkeypatch.setattr(ops, "_ops_pool", lambda: None)
    one = o._cell_limited(s.U, g, 1.0)
    monkeypatch.undo()
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert ops._ops_pool() is not None
    many = o._cell_limited(s.U, g, 1.0)
    assert np.array_equal(one.view(np.uint8), many.view(np.uint8))
    assert not np.array_equal(one, g)   # the limiter acted


def test_a_start_state_keeps_stdout_clean(tmp_path, capsys):
    """`ttfluid run --json` answers on stdout: building a start state from the cache must not print there."""
    from ttfluid.lower import start
    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    shutil.copytree(a, b)
    edit(b, "0/U", "uniform (10 0 0)", "uniform (12 0 0)")
    img = lower(a, tmp_path / "img")
    start.record(img, a, tmp_path / "mesh")
    capsys.readouterr()
    assert start.start_state(img, b, tmp_path / "mesh", tmp_path / "b.npz") is not None
    assert capsys.readouterr().out == ""


def test_binary_write_round_trips_the_bits(tmp_path):
    """writeFormat binary in the case's controlDict writes the fields as OpenFOAM does (format binary, arch LSB
    label=32 scalar=64, raw doubles): reading them back gives every value's bits; ascii stays the default."""
    from ttfluid.solver import foamio
    a = tmp_path / "a"
    shutil.copytree(ROOT / "cases" / "pitzDaily", a)
    edit(a, "system/controlDict", "writeFormat     ascii;", "writeFormat     binary;")
    s = SimpleFoam(a, backend="ell", dtype=np.float64, log=lambda *x: None)
    rng = np.random.default_rng(1)
    s.U.internal = rng.standard_normal(s.U.internal.shape)
    s.p.internal = rng.standard_normal(s.p.internal.shape)
    s.time = 7
    s.write(tmp_path / "out")
    for f in s.fields():
        raw = (tmp_path / "out" / "7" / f.name).read_bytes()
        assert b"format      binary;" in raw[:300] and b'arch        "LSB;label=32;scalar=64";' in raw[:300]
        back = foamio.read_field(tmp_path / "out" / "7" / f.name)
        assert np.array_equal(np.asarray(back["internal"], np.float64).view(np.uint64),
                              np.broadcast_to(np.asarray(f.internal, np.float64), np.shape(back["internal"])).view(np.uint64)), f.name
    edit(a, "system/controlDict", "writeFormat     binary;", "writeFormat     ascii;")
    s2 = SimpleFoam(a, backend="ell", dtype=np.float64, log=lambda *x: None)
    s2.time = 7
    s2.write(tmp_path / "asc")
    assert b"format      ascii;" in (tmp_path / "asc" / "7" / "U").read_bytes()[:200]


def test_run_cache_stages_flag_ignored(tmp_path):
    from ttfluid.lower import run_cache
    c = ROOT / "cases" / "pitzDaily"
    k0 = run_cache.key(c, ["case", "--arch", "bh", "--cores", "4"])
    k1 = run_cache.key(c, ["case", "--arch", "bh", "--cores", "4", "--stages", str(tmp_path / "s.jsonl")])
    assert k0 == k1

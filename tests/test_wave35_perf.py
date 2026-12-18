"""Wave 35: the program cache holds one signature per program kind (ttnn 0.68.0 hash collisions, tt-metal #45821)."""
from pathlib import Path

from ttfluid.device.fast_ttnn import forget_programs, program_cache_for

ROOT = Path(__file__).resolve().parents[1]


class FakeTtnn:
    def __init__(self):
        self.log = []

    def synchronize_device(self, md):
        self.log.append("sync")


class FakeMesh:
    def __init__(self, ttnn):
        self.ttnn = ttnn

    def clear_program_cache(self):
        self.ttnn.log.append("clear")


def test_repeat_signature_stays_warm():
    t = FakeTtnn()
    md = FakeMesh(t)
    assert not program_cache_for(t, md, "vm", (("CFD_OS", "0"),))
    assert not program_cache_for(t, md, "place.cpp", ((0, 8), (), 4096, "g"))
    for _ in range(3):   # the solver and its uploads, case after case
        assert not program_cache_for(t, md, "vm", (("CFD_OS", "0"),))
        assert not program_cache_for(t, md, "place.cpp", ((0, 8), (), 4096, "g"))
    assert t.log == []
    forget_programs(md)


def test_changed_signature_syncs_then_clears():
    t = FakeTtnn()
    md = FakeMesh(t)
    program_cache_for(t, md, "slice", (110, 600, 3, 40))
    program_cache_for(t, md, "vm", ("a",))
    assert program_cache_for(t, md, "slice", (110, 600, 3, 41))   # a nearby range: the hashes may meet
    assert t.log == ["sync", "clear"]
    # the clear emptied the cache: the solver's signature is new again, so it does not clear a second time
    assert not program_cache_for(t, md, "vm", ("b",))
    assert t.log == ["sync", "clear"]
    forget_programs(md)


def test_devices_are_tracked_apart():
    t = FakeTtnn()
    a, b = FakeMesh(t), FakeMesh(t)
    program_cache_for(t, a, "vm", (1,))
    assert not program_cache_for(t, b, "vm", (2,))
    forget_programs(a)
    assert not program_cache_for(t, a, "vm", (3,))   # a closed device's cache went with it
    forget_programs(a)
    forget_programs(b)


def test_every_program_site_is_guarded():
    """Every place tt-fluid launches a program states its signature first; the overlap path slices the state span once."""
    run_mesh = (ROOT / "ttfluid/device/run_mesh.py").read_text()
    image_dev = (ROOT / "ttfluid/lower/image_dev.py").read_text()
    assert run_mesh.count("ttnn.generic_op(") == run_mesh.count("vm_program()\n") == 2
    assert image_dev.count("ttnn.generic_op(") == 1 and "program_cache_for(ttnn, md, source" in image_dev
    assert run_mesh.count("ttnn.slice(") == 1 and 'program_cache_for(ttnn, md, "slice"' in run_mesh
    assert "forget_programs(md)\n    ttnn.close_mesh_device(md)" in run_mesh


# ---- the lowering cache of `ttfluid run` (ttfluid/lower/run_cache.py) ----
import os
import shutil
import subprocess
import sys

from ttfluid.lower import run_cache, start

RUNNER = ["case", "100", "--case", "CASE", "--arch", "bh", "--mesh", "1,1", "--out", "a.jsonl", "--runs", "1", "--layout", "rcb",
          "--tabstream", "--noemu", "--write", "/tmp/out"]


def _case(tmp_path):
    c = tmp_path / "pitz"
    shutil.copytree(ROOT / "cases" / "pitzDaily", c)
    return c


def test_key_is_the_lowering_not_the_run(tmp_path):
    c = _case(tmp_path)
    k = run_cache.key(c, RUNNER)
    other_run = [x.replace("100", "300").replace("a.jsonl", "b.jsonl").replace("/tmp/out", "/tmp/o2") for x in RUNNER]
    assert run_cache.key(c, other_run) == k   # iterations, result file and write directory are the run's own
    assert run_cache.key(c, RUNNER + ["--cases", "3", "--overlap", "1", "--legs", "2"]) == k   # sweep and chain flags too
    assert run_cache.key(c, RUNNER + ["--state-in", "pf.npz"]) == k   # a start state: the lowering never reads it
    assert run_cache.key(c, RUNNER + ["--pseg", "3"]) != k   # a lowering flag
    fvs = c / "system" / "fvSolution"
    fvs.write_text(fvs.read_text().replace("1e-06", "1e-07", 1))
    assert run_cache.key(c, RUNNER) != k     # a dictionary
    k2 = run_cache.key(c, RUNNER)
    os.environ["CFD_WAVE35_TEST"] = "1"
    try:
        assert run_cache.key(c, RUNNER) != k2   # a CFD_ environment variable
    finally:
        del os.environ["CFD_WAVE35_TEST"]


def test_store_hit_and_prune(tmp_path):
    c = _case(tmp_path)
    rc = run_cache.RunCache(tmp_path / "cache", keep_gb=1e-6)
    e = rc.entry(c, RUNNER)
    assert not e.hit and not e.store()   # nothing lowered: nothing kept
    e.tmp.mkdir()
    (e.tmp / "digests.json").write_text("{}")
    (e.tmp / "x").write_bytes(b"0" * 4000)
    path = e.path
    assert e.store() and e.record(c, tmp_path / "mesh") == dict(values=start.split_digest(c)[1], state_ok=False)  # no real images
    assert rc.entry(c, RUNNER).hit
    e2 = rc.entry(c, RUNNER + ["--pseg", "3"])
    e2.tmp.mkdir()
    (e2.tmp / "digests.json").write_text("{}")
    assert e2.store()
    assert e.path.exists() and e2.path.exists()   # over keep_gb, but `e` still pins its entry
    pinned = subprocess.Popen([sys.executable, "-c", "import sys; from ttfluid.lower import run_cache; "
                               "p = run_cache.pin(sys.argv[1]); print(p is not None, flush=True); sys.stdin.read()", str(e.path)],
                              cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert pinned.stdout.readline().strip() == "True"
    del e
    run_cache.prune(rc.root, rc.keep_gb, keep=e2.path)
    assert path.exists()   # a run in another process still reads it
    pinned.communicate("")
    run_cache.prune(rc.root, rc.keep_gb, keep=e2.path)
    assert not path.exists() and e2.path.exists()   # unpinned, the older entry goes, never the one just stored


def _images(d, seed):
    # pitzDaily on two Blackhole chips of four cores each (tests/test_lower_cache.py): streamed tables, DRAM homes, halos
    flags = ("--arch bh --mesh 1,2 --cores 4 --layout rcb --strips --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 8192 --tabstream --tsort 1 "
             "--lsched --phase --sliced --fuse --cse 1 --hlate 1 --l1 1 --tabpin 0 --min-free-gb 1").split()
    r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", "20", *flags, "--case", str(ROOT / "cases" / "pitzDaily"),
                        "--images", str(d)], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return (d / "digests.json").read_text()


def test_images_do_not_depend_on_the_hash_seed(tmp_path):
    """Why the key leaves PYTHONHASHSEED out: two seeds lower to the same images."""
    assert _images(tmp_path / "s1", 1) == _images(tmp_path / "s2", 2)

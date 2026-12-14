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

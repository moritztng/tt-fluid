"""Bit-exact regression tests for G4 Wave-16a CPU lowering, deadpass, encode, chipplan, and image optimizations."""
from pathlib import Path
import numpy as np

from ttfluid.lower.image import LANES, Image, _ChipFiles
from ttfluid.resident import chipplan, program
from ttfluid.resident.deadpass import _analyze_core, _build_map_tile_counts, _compile_mir, _uniform_pages, analyze_deadpass
from ttfluid.resident.encode import Encoded, _pad
from ttfluid.resident.machine import Machine
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]


def _pitz_machine(P=4, deadpass=False, kfold=False):
    s = SimpleFoam(ROOT / "cases" / "pitzDaily", backend="ell", dtype=np.float32, log=lambda *a: None)
    prog = program.build(s, 2, phase=True)
    m = Machine(
        prog, s.mesh, P=P, layout="rcb", fuse=True, lsched=True,
        deadpass=deadpass, kfold=kfold, log=lambda *a: None,
    )
    return s, prog, m


def test_deadpass_filtered_core_dedup_matches_unmemoized():
    """Filtered-signature core memoization in analyze_deadpass matches per-core _analyze_core exactly."""
    _, _, m = _pitz_machine(P=4, deadpass=True, kfold=True)
    enc = Encoded(m, tab_stream=True, workers=1)
    cores = list(range(m.P))
    arena = enc.arena
    home = enc.home
    consts = enc.consts

    _, masks, _, _ = analyze_deadpass(m, cores, consts, arena, home, tab_stream=True)

    comp = _compile_mir(m, set(), set(), True)
    map_counts = _build_map_tile_counts(m, cores)
    const_uni = _uniform_pages(consts[:, :m.cpages]) if m.cpages else np.zeros((len(cores), 0), np.int64)
    arena_uni = _uniform_pages(arena)
    home_uni = _uniform_pages(home[:, :m.hpages]) if m.hpages else np.zeros((len(cores), 0), np.int64)
    written_all = comp["written_all"]
    ntiles = comp["ntiles"]
    ro_l1 = [i for i in range(ntiles) if i not in written_all]
    ro_hm = [i for i in range(m.hpages) if (ntiles + i) not in written_all]

    ref = []
    for ci in range(len(cores)):
        ro = {}
        au = arena_uni[ci]
        for i in ro_l1:
            v = int(au[i])
            if v >= 0:
                ro[i] = (v, False)
        if ro_hm:
            hu = home_uni[ci]
            for i in ro_hm:
                v = int(hu[i])
                if v >= 0:
                    ro[ntiles + i] = (v, False)
        mc_r = {mid: (nl[ci], nh[ci], nz[ci]) for mid, (nl, nh, nz) in map_counts.items()}
        ref.append(_analyze_core(comp, const_uni[ci], ro, mc_r, set(), set()))
    assert masks == ref


def test_encoded_retry_cache_and_workers_bit_exact():
    """Cached Encoded retry (auto-tabpin/page path) and workers=1 vs workers=4 produce bit-exact results."""
    _, _, m = _pitz_machine(P=4, deadpass=True, kfold=True)
    kw = dict(tab_stream=True, page=True)

    e_serial = Encoded(m, workers=1, **kw)
    assert hasattr(m, "_enc_tables_cache")
    assert hasattr(m, "_enc_analysis_cache")

    # Retry with different tab_pin hits caches on m
    e_cached = Encoded(m, workers=4, tab_pin=4096, **kw)

    # Clear caches and re-encode cleanly to verify cached retry is 100% bit-exact
    delattr(m, "_enc_tables_cache")
    delattr(m, "_enc_analysis_cache")
    e_fresh = Encoded(m, workers=4, tab_pin=4096, **kw)

    for attr in ("c", "b", "n", "consts", "arena", "home", "tab_idx", "tab_words", "dp_bits"):
        if hasattr(e_cached, attr):
            va, vb = getattr(e_cached, attr), getattr(e_fresh, attr)
            if isinstance(va, np.ndarray):
                assert np.array_equal(va, vb), attr
            elif isinstance(va, list):
                assert len(va) == len(vb), attr
                for x, y in zip(va, vb):
                    if isinstance(x, np.ndarray):
                        assert np.array_equal(x, y), attr
                    else:
                        assert x == y, attr
            else:
                assert va == vb, attr

    # Workers=1 vs workers=4 chip_arena bit-exactness (parallel scatter vs serial)
    a1, h1, k1 = e_serial.chip_arena()
    a4, h4, k4 = e_fresh.chip_arena()
    assert np.array_equal(a1, a4)
    assert np.array_equal(h1, h4)
    assert np.array_equal(k1, k4)

    # Evict callback path bit-exactness
    evict_calls = []
    ea1, eh1, ek1 = e_serial.chip_arena(evict=lambda: evict_calls.append(1))
    ea4, eh4, ek4 = e_fresh.chip_arena(evict=lambda: evict_calls.append(2))
    assert np.array_equal(ea1, a1)
    assert np.array_equal(ea4, a4)
    assert np.array_equal(eh1, eh4)
    assert np.array_equal(ek1, ek4)


def test_encode_pad_lists_and_arrays_bit_exact():
    """_pad handles Python lists, numpy arrays, empty rows, and ragged rows bit-exactly."""
    rows_list = [[1, 2, 3], [], [4, 5], [6, 7, 8, 9]]
    rows_arr = [np.array(r, dtype=np.uint32) for r in rows_list]
    p_list = _pad(rows_list)
    p_arr = _pad(rows_arr)
    assert p_list.dtype == np.uint32
    assert p_list.shape == (4, 4)
    assert np.array_equal(p_list, p_arr)
    assert _pad([[], []]).shape == (2, 1)


def test_chipplan_rewrite_k1_noop():
    """chipplan.rewrite with K=1 returns immediately without modifying tables."""
    tab = np.arange(24, dtype=np.uint32).reshape(4, 6)
    tab_copy = tab.copy()
    pl = {"K": 1}
    out = chipplan.rewrite(tab, None, [0, 1, 2, 3], pl)
    assert out is None
    assert np.array_equal(tab, tab_copy)


def test_image_write_chip_k1_parallel_roundtrip(tmp_path):
    """K=1 parallel Image.write_chip writes all chip arrays bit-exactly and reads back identically."""
    rng = np.random.default_rng(42)
    a0 = np.zeros((128, LANES), np.float32)
    a0[[0, 1, 17, 127]] = rng.standard_normal((4, LANES)).astype(np.float32)
    a1 = rng.integers(0, 1000, size=(32, 16), dtype=np.uint32)
    a2 = rng.standard_normal((16, LANES)).astype(np.float32)
    ch = {"home": a0, "code": a1, "consts": a2}
    img = Image({"scalars": {"K": 1}}, {0: ch})
    img.write_chip(tmp_path, 0)

    cf = _ChipFiles(tmp_path / "chip0")
    out0 = np.zeros(a0.shape, np.uint32)
    cf.read_into("home", out0)
    assert np.array_equal(out0, a0.view(np.uint32))
    out1 = np.zeros(a1.shape, np.uint32)
    cf.read_into("code", out1)
    assert np.array_equal(out1, a1)
    out2 = np.zeros(a2.shape, np.uint32)
    cf.read_into("consts", out2)
    assert np.array_equal(out2, a2.view(np.uint32))

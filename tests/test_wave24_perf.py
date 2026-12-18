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


def test_field_format_matches_per_value_format():
    """The one-shot %-format of a nonuniform list gives the per-value f"{x:.10g}" text, byte for byte."""
    from ttfluid.solver.foamio import _fmt_value
    rng = np.random.default_rng(24)
    sc = np.r_[rng.standard_normal(5000) * 10.0 ** rng.integers(-30, 30, 5000),
               0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, 1.7976931348623157e308, 0.1]
    ve = rng.standard_normal((3000, 3)) * 1e-7
    ve[0] = [-0.0, np.nan, 1e300]
    for v, w in ((sc, 1), (ve, 3), (np.zeros(0), 1), (np.zeros((0, 3)), 3), (sc[:1], 1), (ve[:1], 3)):
        tname = {1: "scalar", 3: "vector"}[w]
        rows = [f"{x:.10g}" for x in v] if w == 1 else ["(" + " ".join(f"{x:.10g}" for x in r) + ")" for r in v]
        assert _fmt_value(v, w) == "\n".join([f"nonuniform List<{tname}> ", str(len(v)), "("] + rows + [")"])
    assert _fmt_value(np.float64(2.5), 1) == "uniform 2.5"


def test_writer_opens_behind_the_run():
    """--write builds its host solver on a thread after the image upload and before the run is enqueued, so it
    overlaps the device run without contending with host-to-device staging, and the report waits on it."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    submit = src.index("_WRITER = _WRITER_EX.submit(_open_writer)")
    assert src.index('stamp("host tables built")') < src.index("ttnn = fast_ttnn.load()") < submit
    assert submit < src.index("def enqueue(io):") < src.index("s2 = _WRITER.result()")
    assert "_WRITER_EX.shutdown(wait=True)" in src and "_WRITER.append" not in src


def test_config_buffer_overflow_rebuilds_for_size_unless_os_given():
    """With no --os, a program over the kernel config buffer is rebuilt at --os 1, then 2, instead of aborting;
    an explicit --os is kept, and every run enqueue goes through that path."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert src.index("OS_AUTO = a.os is None") < src.index("if a.os is None:")
    body = src[src.index("def enqueue(io):"):src.index("def next_homes():")]
    assert "OS_AUTO and a.os < 3" in body and '("CFD_OS", str(a.os))' in body
    assert src.count("enqueue(io)\n") == 2
    assert src.count("ttnn.generic_op(io, mesh_program())") == 2   # enqueue itself and --l1-check


def test_no_em_dashes_in_wave24_files():
    for rel in [
        "ttfluid/resident/deadpass.py",
        "ttfluid/resident/amg.py",
        "ttfluid/solver/foamio.py",
        "ttfluid/device/run_mesh.py",
        "tests/test_wave24_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

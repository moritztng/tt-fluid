"""Unit and regression tests for G4 Wave-18 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

import numpy as np

from ttfluid.resident.trace import SCALAR, Space, Tracer

ROOT = Path(__file__).resolve().parent.parent


def test_vm_compute_c_msb_and_replay_sfpswap():
    """Wave-18 vm_compute.cpp implements fused C_MSB and REPLAY SFPSWAP min/max."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text(encoding="utf-8")
    assert "C_MSB" in src
    assert "SFPSWAP_MOD1_VEC_MIN_MAX" in src
    enc = (ROOT / "ttfluid" / "resident" / "encode.py").read_text(encoding="utf-8")
    assert "C_MSB" in enc


def test_trace_scalar_gather_elision():
    """Gathering a SCALAR immediate over a full arange or zero immediate elides the gather IR op."""
    tr = Tracer(np.float32)
    sp = Space("cells", 16)
    z = tr.imm(0.0)
    c = tr.imm(3.5)
    dst_full = tr.arange(16)
    pos = np.arange(16, dtype=np.int64)
    assert tr.gather(sp, [(c, dst_full, pos)]) == c
    assert tr.gather(sp, [(z, np.array([0, 2, 4], dtype=np.int64), np.array([0, 1, 2], dtype=np.int64))]) == z
    assert all(ins[0] != "gather" for ins in tr.code)


def test_ops_2d_active_axis_and_orth_fast_paths():
    """Wave-18 EllOps exposes _orth, _sf_axes, and _geom_axes fast paths."""
    src = (ROOT / "ttfluid" / "solver" / "ops.py").read_text(encoding="utf-8")
    for sym in ("def _orth", "def _sf_axes", "def _geom_axes"):
        assert sym in src, f"{sym} missing from ops.py"


def test_inter_piso_cache_and_mules_cleanup():
    """Wave-18 inter.py caches invariant 2D HbyA terms and avoids redundant gathers."""
    src = (ROOT / "ttfluid" / "solver" / "inter.py").read_text(encoding="utf-8")
    assert "_piso_cache" in src


def test_run_mesh_wave18_auto_unpage_and_bh_defaults():
    """Wave-18 run_mesh.py auto-unpages small C-code on BH non-WIDE and tunes BH matched-AMG defaults."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert "--page disabled (%d B C-code fits in L1)" in src
    assert "a.pseg = 4 if _bh_ts else 0" in src
    assert "a.span_homes = 1 if _bh_ts else 0" in src
    assert "a.nwin = 2560 if _bh_ts else 0" in src
    assert "def _parse_amg_shape" in src
    img_dev = (ROOT / "ttfluid" / "lower" / "image_dev.py").read_text(encoding="utf-8")
    assert "flags.get(\"page\", 0) == 0 and LOWER[\"page\"] > 0" in img_dev


def test_no_em_dashes_in_wave18_files():
    """Ensure zero U+2014 em dashes in Wave-18 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_compute.cpp",
        "ttfluid/resident/encode.py",
        "ttfluid/resident/trace.py",
        "ttfluid/solver/inter.py",
        "ttfluid/solver/ops.py",
        "ttfluid/device/run_mesh.py",
        "ttfluid/lower/image_dev.py",
        "tests/test_wave18_perf.py",
        "tests/test_stack_census.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

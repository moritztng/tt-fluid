"""Unit and regression tests for G4 Wave-22 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_double_tile_load_opcodes_wired_across_encode_devsim_and_kernel():
    """Wave-22 fuses consecutive double tile loads (C_LD2/C_ALD2/C_LDR2/C_ALDR2) across compiler, sim, and kernel."""
    enc = (ROOT / "ttfluid" / "resident" / "encode.py").read_text(encoding="utf-8")
    sim = (ROOT / "ttfluid" / "resident" / "devsim.py").read_text(encoding="utf-8")
    kern = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text(encoding="utf-8")
    for op in ("C_LD2", "C_ALD2", "C_LDR2", "C_ALDR2"):
        assert op in enc, f"{op} missing from encode.py"
        assert op in kern, f"{op} missing from vm_compute.cpp"
    assert "C_LD2" in sim and "C_LDR2" in sim


def test_run_mesh_wave22_bh_defaults_and_matched_amg_lag():
    """Wave-22 run_mesh.py defaults BH RING=8, hoist/hpack on BH SRAM, and transient AMG lag cleanly."""
    rm = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--hoist", type=int, default=None' in rm
    assert 'ap.add_argument("--hpack", type=int, default=None' in rm
    assert "a.hoist = 1 if _bh_ts else 0" in rm
    assert 'a.hpack = 1 if (_bh_auto and not a.wide and a.sliced and a.layout == "rcb" and a.order != "box") else 0' in rm
    assert "part=chip,mc=200,agg=4,fine=sym,k=2,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.4" in rm
    assert "if _amg_lag == 0 and _case_app(a.case) in TRANSIENT + VOF:" in rm
    assert "_amg_lag, _amg_lag_warm = 20, 1" in rm
    assert 'if _case_app(a.case) in ("icoFoam", "pisoFoam", "pimpleFoam"):' in rm
    assert "_amg_lag, _amg_lag_warm = 15, 0" in rm
    assert '8 if a.arch in ("bh", "bh12") and a.tabstream and mm.ndram and not ttfluid.resident.encode.WIDE else 4' in rm
    assert '8 if a.arch in ("bh", "bh12") and a.tabstream and m.ndram and not ttfluid.resident.encode.WIDE else 4' in rm


def test_no_em_dashes_in_wave22_files():
    """Ensure zero U+2014 em dashes in Wave-22 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_compute.cpp",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/run_mesh.py",
        "ttfluid/resident/devsim.py",
        "ttfluid/resident/encode.py",
        "ttfluid/resident/krylov.py",
        "ttfluid/solver/inter.py",
        "tests/test_wave20_perf.py",
        "tests/test_stack_census.py",
        "tests/test_wave22_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

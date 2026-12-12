"""Unit and regression tests for G4 Wave-23 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_2d_active_dim_fast_path_wired():
    """Wave-23 skips inactive 2D velocity component gathers and ops in EllOps/SimpleFoam/RhoSimpleFoam."""
    ops = (ROOT / "ttfluid" / "solver" / "ops.py").read_text(encoding="utf-8")
    simp = (ROOT / "ttfluid" / "solver" / "simple.py").read_text(encoding="utf-8")
    rho = (ROOT / "ttfluid" / "solver" / "rho_simple.py").read_text(encoding="utf-8")
    assert "_active_comps" in ops
    assert "_active_comps" in simp
    assert "grad_held" in rho
    assert "_active_comps" in rho


def test_interfoam_inv_rauf_cache_fpu_mules_and_rowsum():
    """Wave-23 caches inv_rAUf across PISO correctors, uses FPU cip - ci in MULES, and uses rowsum."""
    inter = (ROOT / "ttfluid" / "solver" / "inter.py").read_text(encoding="utf-8")
    assert "inv_rAUf" in inter
    assert "cim = cip - ci" in inter
    assert "ops.rowsum(phiHbyA)" in inter


def test_brisc_bsink_eager_bsvc():
    """Wave-23 polls BSVC() eagerly per B_SINK write batch to cut 5-RISC gather/scatter wakeup latency."""
    brisc = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text(encoding="utf-8")
    idx = brisc.index("case B_SINK:")
    bsink = brisc[idx : idx + 2800]
    assert "invalidate_l1_cache();\n                    BSVC();\n                    while" in bsink


def test_no_em_dashes_in_wave23_files():
    """Ensure zero U+2014 em dashes in Wave-23 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_brisc.cpp",
        "ttfluid/solver/inter.py",
        "ttfluid/solver/ops.py",
        "ttfluid/solver/rho_simple.py",
        "ttfluid/solver/simple.py",
        "tests/test_wave23_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

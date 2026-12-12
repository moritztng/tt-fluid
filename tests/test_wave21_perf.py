"""Unit and regression tests for G4 Wave-21 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_run_mesh_wave21_matched_amg_auto_shapes_and_lag():
    """Wave-21 run_mesh.py selects AMLI/agg3 matched AMG auto shapes and lag defaults cleanly."""
    rm = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--amg-lag", type=int, default=0)' in rm
    assert "if _is_steady_2d and not a.tabstream:" in rm
    assert "_amg_lag, _amg_lag_warm = 2, 10" in rm
    assert "a=6,coarse=sym,ck=1,ca=6,kc=4,ac=45,w=1.25,ktype=amli,kf=2,r1=1.19,r2=2.55" in rm
    assert "_amg_lag, _amg_lag_warm = 4, 5" in rm
    assert "a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.5,ktype=amli,kf=2,r1=1.05,r2=1.8" in rm
    assert "elif a.tabstream and len(s.mesh.C) <= 2_000_000:" in rm
    assert "agg=3,fine=sym,k=1,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.9,g=2,gf=2" in rm
    assert "ttfluid.resident.sa.CHUNK = 3" in rm
    assert "_amg_lag, _amg_lag_warm = 4, 2" in rm


def test_no_em_dashes_in_wave21_files():
    """Ensure zero U+2014 em dashes in Wave-21 touched files."""
    for rel in [
        "ttfluid/device/run_mesh.py",
        "tests/test_wave21_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

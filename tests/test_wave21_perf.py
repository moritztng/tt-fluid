"""Unit and regression tests for G4 Wave-21 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_run_mesh_wave21_matched_amg_auto_shapes_and_lag():
    """Wave-21 run_mesh.py selects AMLI/agg3 matched AMG auto shapes and lag defaults cleanly."""
    rm = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--amg-lag", type=int, default=0)' in rm
    from ttfluid.device.amg_auto import auto_amg_shape
    assert auto_amg_shape("simpleFoam", True, False, 12_225)[2:4] == (2, 10)
    spec, _, lag, warm, chunk = auto_amg_shape("rhoSimpleFoam", True, True, 1_024_000)
    assert spec.endswith("a=6,coarse=sym,ck=1,ca=6,kc=4,ac=45,w=1.25,ktype=amli,kf=2,r1=1.19,r2=2.55")
    assert (lag, warm, chunk) == (4, 5, None)
    assert auto_amg_shape("pimpleFoam", True, True, 1_000_000)[0].endswith("ac=30,w=1.5,ktype=amli,kf=2,r1=1.05,r2=1.8")
    spec, _, lag, warm, chunk = auto_amg_shape("simpleFoam", False, True, 1_000_000)
    assert spec == "agg=3,fine=sym,k=1,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.9,g=2,gf=2"
    assert (lag, warm, chunk) == (4, 2, 3)
    assert auto_amg_shape("simpleFoam", False, True, 1_000_000, amg_chunk=0)[4] is None


def test_no_em_dashes_in_wave21_files():
    """Ensure zero U+2014 em dashes in Wave-21 touched files."""
    for rel in [
        "ttfluid/device/run_mesh.py",
        "tests/test_wave21_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

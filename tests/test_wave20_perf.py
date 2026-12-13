"""Unit and regression tests for G4 Wave-20 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

from ttfluid import cli

ROOT = Path(__file__).resolve().parent.parent


def test_cli_sram_profile_matched_amg_wcycle_and_cg1():
    """Wave-20 cli.py SRAM profile uses matched AMG (depth 2, auto shape, stack) with --cg1 1."""
    assert "--amg-kind" in cli.SRAM
    assert cli.SRAM[cli.SRAM.index("--amg-kind") + 1] == "matched"
    assert "--amg-depth" in cli.SRAM
    assert cli.SRAM[cli.SRAM.index("--amg-depth") + 1] == "2"
    assert "--amg-shape" in cli.SRAM
    assert cli.SRAM[cli.SRAM.index("--amg-shape") + 1] == "auto"
    assert "--amg-stack" in cli.SRAM
    assert "--cg1" in cli.SRAM
    assert cli.SRAM[cli.SRAM.index("--cg1") + 1] == "1"


def test_run_mesh_wave20_matched_amg_auto_shapes():
    """Wave-20 run_mesh.py selects stacked W-cycle auto shapes for small SRAM 2D, 2D VOF, and 1M-class 3D."""
    from ttfluid.device.amg_auto import auto_amg_shape
    spec, stack, *_ = auto_amg_shape("simpleFoam", True, False, 12_225)
    assert (spec, stack) == ("part=chip,mc=200,agg=4,fine=sym,k=2,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.4", True)
    spec, stack, *_ = auto_amg_shape("simpleFoam", False, False, 1_000_000)
    assert stack and spec.endswith("w=1.65,g=2,gf=2")
    assert auto_amg_shape("simpleFoam", False, False, 3_000_000)[1] is False
    rm = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert "if _want_stack and not _amg_stack:" in rm


def test_no_em_dashes_in_wave20_files():
    """Ensure zero U+2014 em dashes in Wave-20 touched files."""
    for rel in [
        "ttfluid/cli.py",
        "ttfluid/device/run_mesh.py",
        "tests/test_wave20_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

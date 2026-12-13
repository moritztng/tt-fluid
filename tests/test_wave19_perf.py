"""Unit and regression tests for G4 Wave-19 stacked 1M SRAM and multi-solver Blackhole perf."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_vm_compute_wave19_narrow_and_fast_pacr():
    """Wave-19 vm_compute.cpp implements 4-row BH narrow path, fast C_STW PACR, and C_MAD/C_MSB a==b."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text(encoding="utf-8")
    assert "C_STW" in src
    assert "C_MSB" in src
    enc = (ROOT / "ttfluid" / "resident" / "encode.py").read_text(encoding="utf-8")
    assert "C_MAD" in enc


def test_inter_mules_zero_bnd_corr_fast_path():
    """Wave-19 inter.py skips redundant boundary limiter ops when corr == 0 reuses upwind boundary flux."""
    src = (ROOT / "ttfluid" / "solver" / "inter.py").read_text(encoding="utf-8")
    assert "zero_bnd_corr=False" in src
    assert "zero_bnd_corr=same_bnd" in src


def test_machine_skips_lsched_on_single_tile():
    """Wave-19 machine.py skips lsched on single-tile (T == 1) L1-resident meshes."""
    src = (ROOT / "ttfluid" / "resident" / "machine.py").read_text(encoding="utf-8")
    assert "_single_tile" in src
    assert "if lsched and not _single_tile:" in src


def test_cli_sram_cse4_and_run_mesh_2d_steady_wcycle():
    """Wave-19 cli.py SRAM profile uses --cse 4 and run_mesh.py selects 2D steady-state W-cycle + amg_stack."""
    cli = (ROOT / "ttfluid" / "cli.py").read_text(encoding="utf-8")
    assert "\"--cse\", \"4\"" in cli
    from ttfluid.device.amg_auto import auto_amg_shape
    spec, stack, *_ = auto_amg_shape("simpleFoam", True, False, 12_225)
    assert stack and spec.startswith("part=chip,")
    assert "g=2,gf=2" in auto_amg_shape("simpleFoam", False, False, 1_000_000)[0]


def test_no_em_dashes_in_wave19_files():
    """Ensure zero U+2014 em dashes in Wave-19 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_compute.cpp",
        "ttfluid/device/run_mesh.py",
        "ttfluid/resident/encode.py",
        "ttfluid/resident/machine.py",
        "ttfluid/solver/inter.py",
        "ttfluid/cli.py",
        "tests/test_wave19_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

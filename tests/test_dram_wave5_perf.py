"""Regression tests for Gate G4 Wave 14 DRAM-backed large-mesh (CFD_WIDE) perf."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "ttfluid" / "device" / "kernels"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_vm_brisc_b_sink_gcache_dirty_log_guarded_by_bmbox():
    """B_SINK records mutated t_home offsets in the cb_sync dirty log under CFD_BMBOX."""
    src = (KERNELS / "vm_brisc.cpp").read_text(encoding="utf-8")
    assert "constexpr uint32_t GDMB = SYNCB / 4 - 144;" in src
    assert "constexpr uint32_t G_VER = GDMB + 3;" in src
    assert "constexpr uint32_t glog_idx[4] = {GDMB + 7, GDMB + 11, GDMB + 14, GDMB + 15};" in src
    assert "const uint32_t v = dsc[j] & 0x3ffffffu;" in src
    assert "S[GLOG + (gver & (GLOG_N - 1u))] = v;" in src
    assert "S[glog_idx[gver & 3u]] = v;" in src
    assert "S[G_VER] = gver;" in src
    # Guarded by CFD_BMBOX so non-BMBOX SRAM builds compile cleanly
    i = src.index("S[glog_idx[gver & 3u]]")
    assert "#if defined(CFD_BMBOX)" in src[max(0, i - 300):i]


def test_vm_ncrisc_persistent_gcache_gsync_and_sram_fallback():
    """NCRISC uses gsync() instead of unconditional ginv() on N_GATHER/N_STREAM, with ginv() fallback."""
    src = (KERNELS / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    assert "auto gsync = [&]() {" in src
    assert "const uint32_t gv = S[G_VER];" in src
    assert "if (gv == gver_seen) return;" in src
    assert "auto gsync = [&]() { if constexpr (NGC != 0) ginv(); };" in src
    # Both N_GATHER and N_STREAM invoke gsync() rather than unconditional ginv()
    assert "case N_GATHER: {\n                gsync();" in src
    assert "case N_STREAM: {\n                gsync();" in src


def test_run_mesh_image_upload_prefetches_tab():
    """run_mesh overlaps tab host shard preparation with blob/home upload."""
    src = _read("ttfluid/device/run_mesh.py")
    assert "bg_up = ThreadPoolExecutor(2)" in src
    assert "ahead[\"tab\"] = bg_up.submit(" in src
    assert "ahead.pop(\"tab\").result" in src


def test_dram_amg_defaults_include_boxu_and_tsolve_mr():
    """DRAM_AMG enables boxu cell ordering and 1-SpMV GMRES(1)+Jacobi (mr) while keeping SRAM untouched."""
    from ttfluid import cli

    assert "--order" in cli.DRAM_AMG
    assert cli.DRAM_AMG[cli.DRAM_AMG.index("--order") + 1] == "boxu"
    assert "--tsolve" in cli.DRAM_AMG
    assert cli.DRAM_AMG[cli.DRAM_AMG.index("--tsolve") + 1] == "mr"
    assert "--order" not in cli.SRAM
    assert "--tsolve" not in cli.SRAM


def test_no_em_dashes_in_wave14_touched_files():
    touched = [
        "ttfluid/cli.py",
        "ttfluid/device/run_mesh.py",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "tests/test_dram_wave5_perf.py",
    ]
    for rel in touched:
        assert "\u2014" not in _read(rel), f"em dash found in {rel}"

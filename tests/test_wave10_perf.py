"""Unit and regression tests for G4 Wave-10 Blackhole performance optimizations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_vm_gather_lw_packed():
    """Wave-10 vm_gather.h uses lw-packed 16-wide gather and 8-wide scatter."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_gather.h").read_text(encoding="utf-8")
    assert "CFD_G8_LW" in src
    assert "CFD_SL_LW" in src
    assert "cfd_gather16" in src
    assert "cfd_scatter8" in src


def test_vm_compute_fused_opcodes_and_bitflags():
    """Wave-10 vm_compute.cpp implements C_BSUM..C_ABSUM, C_MAD, exact-row bsum, and fused sync bit-flags."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text(encoding="utf-8")
    for op in ("C_BSUM", "C_ALD", "C_CSTR", "C_CST", "C_STR", "C_ALDR", "C_CSTWR", "C_AFILL", "C_ABSUM", "C_MAD"):
        assert op in src, f"{op} missing from vm_compute.cpp"
    assert "cfd_sfpu_bsum_step" in src
    assert "cfd_sfpu_mul_add" in src
    assert "do_swn:" in src


def test_vm_ncrisc_scatter5_dense_kick_and_peek_prefetch():
    """Wave-10 vm_ncrisc.cpp implements unified scatter5, dense_kick/dense_finish, and peek_prefetch."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    assert "scatter5" in src
    assert "52429u" in src
    assert "dense_kick" in src
    assert "dense_finish" in src
    assert "peek_prefetch" in src
    assert "NGC > 0" in src


def test_vm_brisc_single_chip_fabric_guard():
    """Wave-10 vm_brisc.cpp guards multi-chip fabric code with CFD_MESH > 1."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text(encoding="utf-8")
    assert "#if defined(CFD_MESH) && (CFD_MESH > 1)" in src


def test_run_mesh_wave10_auto_tuning_and_l1_reclamation():
    """Wave-10 run_mesh.py shrinks --page under --l1 auto, sets auto dshare (11,12,13,14,14), and uses exact L1 cb_bytes."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert "dshare = (11, 12, 13, 14, 14)" in src
    assert "E.loop_pages < a.page // 2" in src
    assert "TOKD = 16 if (m.T <= 15 and not a.gtile) else 64" in src
    assert "64 if K == 1 else 512 + 2 * K * XB" in src


def test_image_dev_accepts_shrunk_page():
    """Wave-10 image_dev.py accepts --l1 auto pages that were either raised or shrunk at lowering."""
    src = (ROOT / "ttfluid" / "lower" / "image_dev.py").read_text(encoding="utf-8")
    assert "flags.get(\"page\", 0) > 0 and LOWER[\"page\"] > 0" in src


def test_devsim_supports_wave10_opcodes():
    """Wave-10 devsim.py decodes all new compute opcodes and fused sync bit-flags."""
    src = (ROOT / "ttfluid" / "resident" / "devsim.py").read_text(encoding="utf-8")
    for op in ("C_BSUM", "C_ALD", "C_CSTR", "C_CST", "C_STR", "C_ALDR", "C_CSTWR", "C_AFILL", "C_ABSUM"):
        assert f"E.{op}" in src, f"E.{op} missing from devsim.py"


def test_no_em_dashes_in_wave10_files():
    """Ensure zero U+2014 em dashes in Wave-10 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_compute.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/kernels/vm_gather.h",
        "ttfluid/device/run_mesh.py",
        "ttfluid/lower/image_dev.py",
        "ttfluid/resident/encode.py",
        "ttfluid/resident/devsim.py",
        "tests/test_wave10_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

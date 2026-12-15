"""Regression tests for Gate G4 Wave 11 DRAM-backed large-mesh (CFD_WIDE) perf."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "ttfluid" / "device" / "kernels"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_run_mesh_wide_l1_auto_skips_full_gcache():
    src = _read("ttfluid/device/run_mesh.py")
    assert "_full_gc = not ttfluid.resident.encode.WIDE" in src
    assert "cb_bytes(E, full_gcache=_full_gc)" in src


def test_run_mesh_wide_ring_preserves_gcache():
    src = _read("ttfluid/device/run_mesh.py")
    assert "_min_gc = (m.T + 1 if ttfluid.resident.encode.WIDE else min(4, m.T + 1)) if a.gcache > 0 else 0" in src


def test_run_mesh_tokd_16_without_gtile():
    src = _read("ttfluid/device/run_mesh.py")
    assert "_tokd = 16 if not a.gtile else 64" in src
    assert "TOKD = 16 if not a.gtile else 64" in src


def test_run_mesh_wide_s5_enables_dmp_and_pmp():
    src = _read("ttfluid/device/run_mesh.py")
    assert "wide_s5 = bool(ttfluid.resident.encode.WIDE and a.arch in (\"bh\", \"bh12\") and a.tabstream" in src
    assert "or wide_s5) and src == \"vm_compute.cpp\"" in src


def test_vm_ncrisc_wide_patch_s5_and_gidx256():
    src = (KERNELS / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    assert "uint8_t gidx[NGC > 8 && NGC <= 255 ? 256 : 1] = {};" in src
    assert "auto patch_s5 = [&]" in src
    assert "auto prefetch_nxt = [&]" in src
    assert "constexpr bool use_s5_stream = true;" in src


def test_vm_brisc_and_compute_wide_dmb_tile_mode():
    bsrc = (KERNELS / "vm_brisc.cpp").read_text(encoding="utf-8")
    csrc = (KERNELS / "vm_compute.cpp").read_text(encoding="utf-8")
    assert "cfd_scatter8_tile_wide(" in bsrc
    assert "cfd_scatter8_tile_wide(" in csrc
    assert "nj & 0x40000000u" in bsrc
    assert "nj & 0x40000000u" in csrc
    assert "spec >> 31" in csrc


def test_no_em_dashes_in_wave11_touched_files():
    touched = [
        "ttfluid/device/run_mesh.py",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "ttfluid/device/kernels/vm_compute.cpp",
        "tests/test_dram_wave2_perf.py",
    ]
    for rel in touched:
        assert "\u2014" not in _read(rel), f"em dash found in {rel}"

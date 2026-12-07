"""Regression tests for Gate G4 Wave 12 DRAM-backed large-mesh (CFD_WIDE) perf."""

from pathlib import Path
import numpy as np

from ttfluid.resident import encode as _enc
from ttfluid.resident import tabstream

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "ttfluid" / "device" / "kernels"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_tabstream_wide_u16_flag_and_walk_roundtrip():
    """WIDE_U16 packs section offsets as uint16 on WIDE maps with H[-1] < 65536 and round-trips identically."""
    assert tabstream.WIDE_U16 == (1 << 28)
    src = _read("ttfluid/resident/tabstream.py")
    assert "wide_u16 = wide and H[-1] < (1 << 16)" in src
    assert "if _enc.WIDE and not (int(L[q + 1]) & WIDE_U16):" in src

    # Synthetic WIDE map with H[-1] < 65536: verify _walk_stream unpacks WIDE_U16 offsets
    old_wide = _enc.WIDE
    try:
        _enc.WIDE = True
        T = 4
        H = [0, 2, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 6]  # 3 sections (loc, halo, zero) * 4 tiles + 1 = 13
        L = [1, (T << 20) | 2, 10, tabstream.WIDE_U16] + tabstream._half(H)
        B = np.arange(100, dtype=np.uint32)
        tiles = tabstream._walk_stream(np.asarray(L, np.uint32), B, 0, 1, T)
        assert tiles[0] == [("l", 10), ("l", 11)]
        assert tiles[1] == [("l", 12)]
        assert tiles[2] == []
        assert tiles[3] == [("l", 13), ("l", 14), ("z", 15)]
    finally:
        _enc.WIDE = old_wide


def test_vm_ncrisc_wide_u16_gidx_and_gc_dm():
    src = (KERNELS / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    assert "const bool u16_h = (T[qi + 1] & (1u << 28)) != 0;" in src
    assert "const uint16_t* H16 = reinterpret_cast<const uint16_t*>(H32);" in src
    # Wave-12 fix: value() lookup hash must match write hash (t ^ (d * 131u)) & 255u
    assert "(t ^ d ^ (d >> 7)) & 127u" not in src
    assert "const uint32_t h = (t ^ (d * 131u)) & 255u;" in src
    # Direct-mapped gcache fast path when NGC >= CFD_NT
    assert "constexpr bool GC_DM = (NGC >= CFD_NT);" in src
    assert "if constexpr (GC_DM)" in src


def test_run_mesh_passes_cfd_nt_when_gcache_covers_t():
    src = _read("ttfluid/device/run_mesh.py")
    assert "(\"CFD_NT\", str(m.T))" in src
    assert "m.T > 0 and a.gcache >= m.T and src == \"vm_ncrisc.cpp\"" in src


def test_vm_compute_skips_ldr_sync_on_unpatched_const_loads():
    src = (KERNELS / "vm_compute.cpp").read_text(encoding="utf-8")
    assert "if (op != C_LDK) { U_LDR_SYNC(); }" in src
    # C_LDRH is always an unpatched bf16 constant load
    i = src.index("case C_LDRH:")
    j = src.index("break;", i)
    assert "U_LDR_SYNC()" not in src[i:j]


def test_no_em_dashes_in_wave12_touched_files():
    touched = [
        "ttfluid/resident/tabstream.py",
        "ttfluid/device/run_mesh.py",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/kernels/vm_compute.cpp",
        "tests/test_dram_wave3_perf.py",
    ]
    for rel in touched:
        assert "\u2014" not in _read(rel), f"em dash found in {rel}"

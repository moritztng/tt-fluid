"""Regression tests for Gate G4 Wave 13 DRAM-backed large-mesh (CFD_WIDE) perf."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "ttfluid" / "device" / "kernels"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_vm_ncrisc_gc_dm_contiguous_patch_s5_and_batched_prefetch():
    """GC_DM patch_s5 tracks gc_full_d, batches missing tile reads under one barrier, and runs one whole-page scatter5."""
    src = (KERNELS / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    assert "uint32_t gc_full_d = 0xffffffffu, gc_d = 0xffffffffu, gc_cnt = 0;" in src
    assert "if (gc_full_d != d)" in src
    assert "if (++gc_cnt == CFD_NT) gc_full_d = d;" in src
    assert "return scatter5(reinterpret_cast<const uint32_t*>(gc_base), xs, n, out, false);" in src
    # ginv() must reset gc_full_d / gc_d / gc_cnt so stale cache entries cannot leak across N_STREAM ops
    i = src.index("auto ginv =")
    j = src.index("};", i)
    ginv_body = src[i:j]
    assert "gc_full_d = 0xffffffffu" in ginv_body
    assert "gc_d = 0xffffffffu" in ginv_body
    assert "gc_cnt = 0" in ginv_body


def test_vm_ncrisc_window_gc_dm_l1_hit_and_sprefetch_safety():
    """window() reads resident GC_DM tiles from local L1 cb_gc, and do_sprefetch disables it to avoid races with patch_s5."""
    src = (KERNELS / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    assert "auto window = [&](uint32_t d, uint32_t t, int32_t sh, uint32_t dst, bool allow_gc = true)" in src
    assert "const uint32_t dk = d & ~(1u << 26);" in src
    assert "(allow_gc && gcd[pi] == dk)" in src
    assert "get_noc_addr(gc_base + static_cast<uint32_t>(pi) * 4096 + w)" in src
    # do_sprefetch passes allow_gc=false so it never reads cb_gc concurrently with patch_s5 cold-miss fills
    assert "window(N[p_nxt], t, static_cast<int32_t>(N[p_nxt + 1]) >> SS, pg + PS, false);" in src


def test_vm_brisc_b_halo_dram_run_and_line_coalescing():
    """DRAM-source B_HALO coalesces contiguous runs and same-64B-line single words into aligned bscr reads."""
    src = (KERNELS / "vm_brisc.cpp").read_text(encoding="utf-8")
    assert "const uint32_t line0 = w0 >> 4;" in src
    assert "const uint32_t need = (om + nb + DA - 1) & ~(DA - 1);" in src
    assert "if (b_off + need > 16 * DA) break;" in src
    assert "bscr + b_off + om, nb);" in src


def test_run_mesh_asymmetric_ring_and_cb_rs_trim_on_wide():
    """On WIDE with GC_DM, run_mesh trims unused CB_RS scratch and trades CB_OUT=2 for deeper CB_IN."""
    src = _read("ttfluid/device/run_mesh.py")
    assert "RING_IN = RING" in src
    assert "RING_OUT = RING" in src
    assert "cbs[_ci] = cbd(CB_RS, 1, 4096)" in src
    assert "RING_IN, RING_OUT = _ri, _ro" in src
    assert "acc += [CB_OUT, CB_BS, m.T, m.hpages, RING_OUT," in src
    assert "CB_IN, CB_RS, m.T, m.hpages, RING_IN] + nacc," in src


def test_no_em_dashes_in_wave13_touched_files():
    touched = [
        "ttfluid/device/run_mesh.py",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "tests/test_dram_wave4_perf.py",
    ]
    for rel in touched:
        assert "\u2014" not in _read(rel), f"em dash found in {rel}"

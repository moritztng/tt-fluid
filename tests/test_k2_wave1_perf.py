"""Unit checks for k=2 large-DRAM (T > 16, !CFD_WIDE) Wave 1 optimizations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_vm_ncrisc_patch_s5_and_dense_overlap_for_non_wide_dram():
    """patch_s5 is compiled and called on !CFD_WIDE too (GC_DM batched miss + 5-RISC scatter5),
    and NGC > 0 overlaps load_tile / do_sprefetch behind dense_tile_kick."""
    src = (ROOT / "ttfluid/device/kernels/vm_ncrisc.cpp").read_text()
    # patch_s5 must be available outside #ifdef CFD_WIDE (only its !GC_DM loop stays under CFD_WIDE).
    ps5_idx = src.index("auto patch_s5 = [&]")
    ctx_before = src[ps5_idx - 120:ps5_idx]
    assert "#ifdef CFD_WIDE" not in ctx_before
    # patch_s5 clears stale gld single-tile cache tag when GC_DM issues misses.
    ps5_end = src.index("bool run = true;", ps5_idx)
    ps5_body = src[ps5_idx:ps5_end]
    assert "gld = 0xffffffffu;" in ps5_body
    # Both N_GATHER and N_STREAM call patch_s5 unconditionally (no #ifdef CFD_WIDE gate at callsites).
    assert src.count("if (!patch_s5(") >= 2
    # NGC > 0 splits dense_tile into dense_tile_kick + dense_tile_finish to hide load_tile / do_sprefetch.
    assert "auto dense_tile_kick = [&]" in src
    assert "auto dense_tile_finish = [&]" in src
    assert "if (!dn) do_sprefetch();" in src
    assert "if (!dn || NGC > 0) do_sprefetch();" not in src


def test_run_mesh_asym_ring_bwin_and_gcache_t_for_large_non_wide_dram():
    """Large non-WIDE DRAM (m.T > 16) reclaims L1 via BWIN=2048, RING_OUT=4, CB_RS=4096, and gcache=T
    in both cb_bytes() and runtime CB setup, without disturbing T <= 16 or WIDE paths."""
    src = (ROOT / "ttfluid/device/run_mesh.py").read_text()
    assert "_asym_cb = (a.ring == 0 and a.arch in (\"bh\", \"bh12\") and a.tabstream and mm.ndram and mm.T > 16 and not ttfluid.resident.encode.WIDE)" in src
    assert "_asym_nw = (a.ring == 0 and a.arch in (\"bh\", \"bh12\") and a.tabstream and m.ndram and m.T > 16 and not ttfluid.resident.encode.WIDE)" in src
    assert "BWIN = 2048 if (m.ndram and (ttfluid.resident.encode.WIDE or m.T > 16) and code[\"b\"].shape[1] > 2048) else 0" in src
    assert "RING_OUT = 4" in src
    assert "if _asym_nw and a.gcache == 0:" in src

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


def test_l1_auto_below_six_uses_full_l1_budget_and_climbs_after_shrink():
    """When initial --l1 auto guess is < 6, use full a.l1_bytes (not _l1_tgt) and climb if place() shrinks CBs."""
    src = (ROOT / "ttfluid/device/run_mesh.py").read_text()
    assert "k = min(5, max(0, int((a.l1_bytes - _cb_non_arena) // 4096 - m.nsmall) // m.T))" in src
    assert "while m.ndram > 0 and k + 1 < min(6, _failed_min[0]) and cb_bytes(E, full_gcache=True) + m.T * 4096 <= a.l1_bytes + 65536:" in src


def test_l1_auto_below_six_behaviorally_recovers_slot_without_reprobing():
    import os, subprocess, sys
    r = subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "synth", "1",
         "--arch", "bh", "--mesh", "1,1", "--cores", "2", "--layout", "rcb", "--tiles", "12",
         "--wplace", "2", "--gw", "1", "--nsh", "1", "--page", "16", "--nwin", "1024",
         "--tabstream", "--lsched", "--phase", "--sliced", "--fuse", "--cse", "1", "--hlate", "1",
         "--min-free-gb", "0", "--l1", "auto", "--l1-bytes", "300000", "--plan"],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True, timeout=180,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-2000:]
    lines = [ln for ln in out.splitlines() if ln.startswith("l1 auto: ")]
    assert lines and lines[-1].startswith("l1 auto: 1 vector slots in L1"), lines
    assert sum(1 for ln in lines if ln.startswith("l1 auto: 2 vector slots")) <= 1, lines

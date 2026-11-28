"""Unit tests for CB_TS DA=64 staging bounds and --order {rcm,box,boxu} composition with S4P2."""
import pathlib
import subprocess
import sys

from ttfluid.resident.tabstream import TSB_BYTES, _aligned_tile_bytes

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_cb_ts_da64_alignment_bounds():
    """Worst-case DA=64 staging for dense + halo/zero and 17-section sparse fits TSB_BYTES (6656 B); empty sections cost 0."""
    assert TSB_BYTES == 4096 + 2560
    # Dense tile: 512 loc + 1024 halo/zero = 6144 B raw, worst-case unaligned start (15 words = 60 B) per section
    worst_dense = _aligned_tile_bytes([15, 15, 15], [512, 512, 512], da=64)
    assert 6144 < worst_dense <= TSB_BYTES, f"dense DA=64 aligned {worst_dense} B must exceed old 6144 B and fit {TSB_BYTES} B"
    # Skipping empty sections (n == 0) must add 0 bytes even at unaligned word starts
    with_empty = _aligned_tile_bytes([15, 15, 15, 15], [512, 0, 512, 0], da=64)
    without_empty = _aligned_tile_bytes([15, 15], [512, 512], da=64)
    assert with_empty == without_empty
    # Worst-case 17-section sparse tile (1024 total words split across 17 sections)
    worst_sparse = _aligned_tile_bytes([15] * 17, [60] * 16 + [64], da=64)
    assert worst_sparse <= TSB_BYTES


def test_order_cache_key_includes_ell_order():
    """run_mesh.py --cache trace key must separate dir (box/boxu) from face (index/rcm) traces."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert 'ell_order="dir" if a.layout == "lattice" or a.order in ("box", "boxu") else "face"' in src


def test_order_boxu_composes_with_s4p2_and_broken_arm_fails():
    """--order boxu --tabdense 128 composes cleanly with S4P2 (--cse 4 --gbatch 1 --pseg 3 --span 3); broken arm fails."""
    base = [
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2",
        "--case", str(ROOT / "cases" / "pitzDaily"),
        "--mesh", "1,1", "--cores", "4", "--arch", "bh", "--layout", "rcb",
        "--sliced", "--fuse", "--lsched", "--wplace", "2",
        "--cse", "4", "--l1", "2", "--lsplit", "1", "--pseg", "3", "--span", "3", "--gbatch", "1",
        "--tabstream", "--tabdense", "128", "--order", "boxu",
        "--tscheck", "--emuonly", "--emu-check",
    ]
    r = subprocess.run(base, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "tabstream check: streamed walk == cursor walk" in r.stdout
    assert "B)" in r.stdout

    # Broken arm: --tabdense-break must fail tabstream check loudly
    rb = subprocess.run(base + ["--tabdense-break", "8"], cwd=ROOT, capture_output=True, text=True)
    assert rb.returncode != 0
    assert "dense index differs" in (rb.stdout + rb.stderr)

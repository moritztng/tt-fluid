"""Unit tests for CB_TS DA=64 staging bounds and --order {rcm,box,boxu} composition with S4P2."""
import pathlib
import subprocess
import sys

from ttfluid.solver.ell import slot_order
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
    assert src.count("ell_order=ELL_ORDER") >= 3 and "ELL_ORDER = slot_order(a.layout, a.order)" in src
    assert [slot_order("rcb", o) for o in ("index", "rcm", "box", "boxu")] == ["face", "face", "dir", "dir"]
    assert slot_order("lattice", "index") == "dir"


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


def test_state_order_moves_phi_between_slot_orders():
    """lower/state_order.py: a face-order state's phi becomes the dir-order solver's phi bit for bit, and back."""
    import numpy as np
    from ttfluid.lower.state_order import reorder
    from ttfluid.solver.simple import SimpleFoam
    case = ROOT / "cases" / "pitzDaily"
    sf, sd = (SimpleFoam(case, backend="ell", dtype=np.float32, log=lambda *x: None, ell_order=o) for o in ("face", "dir"))
    rng = np.random.default_rng(0)
    for s in (sf, sd):   # a flux per face, seen from each side as the solver stores it
        e = s.ops.e
        v = rng.standard_normal(2 * (e.face.max() + 1 + e.nGhost)).astype(np.float32)
        s.phi = np.where(e.mask, v[np.where(e.face >= 0, e.face, e.face.max() - e.face)] * e.side, 0).astype(np.float32)
        rng = np.random.default_rng(0)
    assert not np.array_equal(sf.phi, sd.phi)
    st = {"p": np.zeros(3, np.float32), "phi": sf.phi}
    d = reorder(st, sf.mesh, "dir")
    assert str(d["ell_order"]) == "dir" and np.array_equal(d["phi"], sd.phi) and d["p"] is st["p"]
    f = reorder(d, sf.mesh, "face")
    assert str(f["ell_order"]) == "face" and np.array_equal(f["phi"], sf.phi)


def test_order_boxu_keeps_coarse_amg_level_widest_first():
    """--order boxu with --amg: a coarse level over several tiles stays sorted by width, so --sliced still lowers.

    pitzDaily on one core with agg=2 has a 3,445-row first coarse level (4 tiles). Ordering it by leader lane alone
    refused with 'amg1 slot 4 is not a lane prefix'.
    """
    r = subprocess.run([
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "1",
        "--case", str(ROOT / "cases" / "pitzDaily"),
        "--mesh", "1,1", "--cores", "1", "--arch", "bh", "--layout", "rcb",
        "--sliced", "--fuse", "--lsched", "--wplace", "2",
        "--cse", "4", "--l1", "2", "--lsplit", "1", "--pseg", "3", "--span", "3", "--gbatch", "1",
        "--tabstream", "--tabdense", "128", "--order", "boxu",
        "--amg", "--amg-kind", "matched", "--amg-stack",
        "--amg-shape", "agg=2,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35",
        "--tscheck", "--emuonly", "--emu-check",
    ], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert "amg1 slot tiles [4, 4, 4, 4, 3, 2, 1, 1, 1] of 4" in r.stdout
    assert "tabstream check: streamed walk == cursor walk" in r.stdout

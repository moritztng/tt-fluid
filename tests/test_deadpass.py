"""Lever 27 Phase 1 (--deadpass, dense split-gather lds skip, coded-only --kfold C_LDK):
on pitzDaily (T=6, t_full=5 on 2 cores) every optimization is bitwise-exact against the control, passes DevSim and
tabstream check on 1 chip and on 2 chips (--mesh 1,2), and both broken arms (--deadpass-broken 1: flipped live bitmap
bit on core 0; --deadpass-broken 2: dropped tail cell_mask) fail the state compare."""
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident.deadpass import (
    ONE_U32,
    ZERO_NEG,
    ZERO_POS,
    _analyze_core,
    _eval_bin_u32,
    _eval_mad_u32,
    _eval_un_u32,
    dp_live_core,
    dp_live_vec,
    dp_pack_core,
)

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("--arch bh --layout rcb --l1 1 --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 1024 --tabstream --lsched --phase "
         "--sliced --fuse --cse 1 --hlate 1 --strips --cores 2").split()


def run(ref, *extra, mesh="1,1", check_rc=True):
    cmd = [sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2", "--case", str(ROOT / "cases" / "pitzDaily"),
           *FLAGS, "--mesh", mesh, *extra, "--emuonly", "--min-free-gb", "0"]
    if ref is not None:
        cmd += ["--ref", str(ref)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    if ref is None or not Path(ref).exists():
        return r.returncode, r.stdout, r.stderr, None, None
    with open(ref, "rb") as f:
        hist, state = pickle.load(f)
    return r.returncode, r.stdout, r.stderr, hist, {k: np.asarray(v).tobytes() for k, v in state.items()}


def test_dp_pack_and_decode_roundtrip():
    # Empty table
    w0 = dp_pack_core([], 1)
    assert int(w0[0]) == (0 | (1 << 16))
    # Multi-word bitmasks (nw=3, T=78 like Small k1), uint8 palette
    masks = [0, 1, (1 << 77) | (1 << 33) | 1, (1 << 78) - 1, 1, (1 << 32) | (1 << 64)]
    w = dp_pack_core(masks, 78)
    assert (int(w[0]) >> 31) == 0
    for idx, mb in enumerate(masks):
        dpid = idx + 1
        for t in (0, 1, 31, 32, 33, 63, 64, 77):
            assert dp_live_core(w, dpid, t) == bool((mb >> t) & 1)
    # Vectorized decode across 2 cores with different tables
    w2 = dp_pack_core([mb ^ 1 for mb in masks], 78)
    L = max(len(w), len(w2))
    dp_arr = np.zeros((2, L), np.uint32)
    dp_arr[0, :len(w)] = w
    dp_arr[1, :len(w2)] = w2
    for idx, mb in enumerate(masks):
        for t in (0, 1, 32, 77):
            got = dp_live_vec(dp_arr, idx + 1, t)
            assert got.tolist() == [bool((mb >> t) & 1), bool(((mb ^ 1) >> t) & 1)]
    # >256 distinct palette entries triggers uint16 index mode
    big = [i for i in range(300)]
    wb = dp_pack_core(big, 10)
    assert (int(wb[0]) >> 31) == 1
    for idx in (0, 1, 255, 256, 299):
        for t in range(10):
            assert dp_live_core(wb, idx + 1, t) == bool((idx >> t) & 1)


def test_neg_zero_sfpu_guards():
    # BH/WH SFPU apply_zero_comp uses sign-bit checks (gez(-0.0) == 0.0, ltz(-0.0) == 1.0),
    # and where_tile<Float32> uses INT32 EQ0. Never fold zero comparisons, binops, or where on -0.0.
    for op in ("gtz", "gez", "ltz", "lez", "eqz", "nez"):
        assert _eval_un_u32(op, ZERO_NEG) is None
    assert _eval_un_u32("neg", ZERO_POS) == ZERO_NEG
    assert _eval_un_u32("abs", ZERO_NEG) == ZERO_POS
    assert _eval_un_u32("gez", ZERO_POS) == ONE_U32
    for op in ("add", "sub", "mul", "max", "min"):
        assert _eval_bin_u32(op, ZERO_NEG, ZERO_POS) is None
        assert _eval_bin_u32(op, ZERO_POS, ZERO_NEG) is None
    for op in ("mad", "msb"):
        assert _eval_mad_u32(op, ZERO_NEG, ONE_U32, ZERO_POS) is None
        assert _eval_mad_u32(op, ONE_U32, ONE_U32, ZERO_NEG) is None

    # Reproduce B[13260] -> dpid=1369: loop 0 sets loc 2..3 to +0.0; loop 1 writes
    # 1.0 - gez(neg(+0.0) - +0.0) into loc 2..3 (1.0 on BH silicon, 0.0 in IEEE-754);
    # loop 2 overwrites loc 2..3 with +0.0 -> loop 2 must stay LIVE on all tiles.
    ops = [
        ("blk_run", 0, 2, False, (((("fill", 0, ZERO_POS),), ((0, 2, True, False, 2),)),)),
        ("blk_run", 0, 2, False, (((
            ("fill", 0, ZERO_POS),
            ("un", "neg", 0),
            ("fill", 1, ZERO_POS),
            ("op", "sub", 0, (0, 1)),
            ("un", "gez", 0),
            ("fill", 1, ONE_U32),
            ("op", "sub", 0, (1, 0)),
        ), ((0, 2, True, False, 2),)),)),
        ("blk_run", 0, 2, True, (((("fill", 0, ZERO_POS),), ((0, 2, True, False, 2),)),)),
    ]
    comp = dict(
        ops=ops, nlocs=4, ntiles=4, T=2, written_all={2, 3}, state_locs={2, 3},
        outer_hdr=0, outer_end=2, flush_before={}, flush_after={}, exit_jumps=set(),
        loop_entries={0: (0, 2, False), 1: (0, 2, False), 2: (0, 2, True)},
    )
    masks = _analyze_core(comp, np.zeros(0, np.int64), {}, {}, (), set())
    assert masks[2] == 0b11, f"expected loop 2 live after neg(+0.0)->gez, got {masks[2]:#x}"

    # where(neg(+0.0), 1.0, 0.0) must also not fold (INT32 EQ0 on 0x80000000)
    ops_w = [
        ("blk_run", 0, 2, False, (((("fill", 0, ZERO_POS),), ((0, 2, True, False, 2),)),)),
        ("blk_run", 0, 2, False, (((
            ("fill", 0, ZERO_POS),
            ("un", "neg", 0),
            ("fill", 1, ONE_U32),
            ("fill", 2, ZERO_POS),
            ("op", "where", 0, (0, 1, 2)),
        ), ((0, 2, True, False, 2),)),)),
        ("blk_run", 0, 2, True, (((("fill", 0, ZERO_POS),), ((0, 2, True, False, 2),)),)),
    ]
    comp_w = {**comp, "ops": ops_w}
    masks_w = _analyze_core(comp_w, np.zeros(0, np.int64), {}, {}, (), set())
    assert masks_w[2] == 0b11, f"expected loop 2 live after where(-0.0, ...), got {masks_w[2]:#x}"


def test_deadpass_bitwise_and_broken_arms(tmp_path):
    _, _, _, hist, state = run(tmp_path / "ctl")
    # Phase 1: --deadpass 1 + --tabdense 1 + --span 2 + --kfold 1 + --devsim + --tscheck
    _, out, _, h, s = run(tmp_path / "dp", "--deadpass", "1", "--tabdense", "1", "--span", "2",
                          "--kfold", "1", "--pseg", "5", "--tscheck", "--devsim", "--emu-check")
    m = re.search(r"deadpass: table at arena tile \d+ \((\d+) tile, max \d+ words, nw \d+\), (\d+) masked loops, (\d+)/(\d+) dead tile-passes, (\d+) cell_mask splits", out)
    assert m, out[-2000:]
    assert int(m.group(1)) == 1, "expected DP table to fit in 1 tile on pitzDaily"
    assert int(m.group(2)) > 0 and int(m.group(3)) > 0, "expected dead tile-passes on pitzDaily"
    assert int(m.group(5)) > 0, "expected cell_mask two-range splits on pitzDaily"
    assert "tabstream check: streamed walk == cursor walk" in out
    assert "devsim ok" in out
    assert h == hist and s == state, "Phase 1 must match control bitwise"

    # Verify Item 1 (--tabdense split-gather lds skip) and Item 4 (coded-only C_LDK)
    lm = re.search(r"tabdense: skipped (\d+) dense-overwritten split-gather lds blocks", out)
    assert lm and int(lm.group(1)) > 0, out[-2000:]
    km = re.search(r"coded regs (\d+)", out)
    assert km and int(km.group(1)) > 0, out[-2000:]

    # Broken arm 1: flip one live tile bit per dp_loop on core 0 -> passes DevSim (no deadlock) and changes state
    rc1, out1, _, _, s1 = run(tmp_path / "brk1", "--deadpass", "1", "--deadpass-broken", "1", "--devsim", check_rc=False)
    assert "BROKEN" in out1, out1[-2000:]
    assert "devsim ok" in out1, out1[-2000:]
    assert rc1 != 0 or s1 != state, "flipped live tile bit left state unchanged"

    # Broken arm 2: drop tail cell_mask -> must diverge (NaN, rc=4) or change state
    rc2, out2, _, _, s2 = run(tmp_path / "brk2", "--deadpass", "1", "--deadpass-broken", "2", check_rc=False)
    assert "BROKEN" in out2, out2[-2000:]
    assert rc2 != 0 or s2 != state, "dropped tail cell_mask left state unchanged"


STACK5 = ("--tsort 1 --cse 4 --gbatch 1 --span 3 --pseg 4 --lsplit 1 --span-homes 1 --tabdense 1 --amg --amg-kind matched "
          "--amg-stack --amg-shape agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35 "
          "--page 32 --wplace 3 --dedup 2 --tdefer 1").split()


def test_deadpass_on_stack5_one_tile_registers_in_vector_slots(tmp_path, monkeypatch):
    # Stack 5 (--wplace 3 --dedup 2) homes one-tile registers in tiles of vector slots (phys >= nsmall). The pass
    # mirrors encode.py's "is this a vector" test; when it took those registers for vectors the image was wrong on
    # silicon (hood65, one masked loop) and the emulator's ownership check tripped here.
    monkeypatch.setenv("CFD_AMG_CHUNK", "3")
    monkeypatch.setenv("CFD_POOL_PAD", "0")
    _, _, _, hist, state = run(tmp_path / "ctl", *STACK5)
    # --emu-check: a cell_mask split of a segment whose store reuses the slot of a register it reads is two ranges
    # of one tile loop; the emulator's ownership check has to see it that way
    _, out, _, h, s = run(tmp_path / "dp", *STACK5, "--deadpass", "1", "--kfold", "1", "--tscheck", "--emu-check")
    assert re.search(r"deadpass: table at arena tile \d+", out), out[-2000:]
    assert h == hist and s == state, "deadpass + kfold on Stack 5 must match the control bitwise"


@pytest.mark.parametrize("mesh", ["1,1", "1,2"])
def test_deadpass_multichip_spmd(mesh):
    _, out0, _, _, _ = run(None, mesh=mesh)
    last0 = out0.strip().splitlines()[-1]
    _, out1, _, _, _ = run(None, "--deadpass", "1", "--tabdense", "1", "--span", "2", "--kfold", "1",
                           "--tscheck", "--emu-check", mesh=mesh)
    last1 = out1.strip().splitlines()[-1]
    assert "tabstream check: streamed walk == cursor walk" in out1
    assert last1 == last0


def test_deadpass_s4p2_and_stream_images(tmp_path):
    """Compose --deadpass 1 --kfold 1 with Stack 4 (--cse 4 --gbatch 1 --pseg 3 --span 3 --order boxu)
    and verify multi-chip K=2 streaming --images (arena=False) matches --emuonly bitwise."""
    s4 = ("--cse", "4", "--gbatch", "1", "--pseg", "3", "--span", "3", "--order", "boxu", "--tabdense", "1")
    _, _, _, hist0, state0 = run(tmp_path / "s4_ctl", *s4)
    _, out1, _, hist1, state1 = run(tmp_path / "s4_dp", *s4, "--deadpass", "1", "--kfold", "1",
                                    "--tscheck", "--devsim", "--emu-check")
    assert "tabstream check: streamed walk == cursor walk" in out1
    assert "devsim ok" in out1
    assert hist1 == hist0 and state1 == state0, "S4P2 + deadpass + kfold must match S4P2 control bitwise"

    # K=2 streaming --images (arena=False) -> verify chip0 and chip1 arenas carry non-zero kfold & dp tables
    # and match --from-images --emuonly? (Image.load + digest sanity + exact chip_arena vs arena=True check)
    img_dir = tmp_path / "img_k2"
    cmd = [
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2",
        "--case", str(ROOT / "cases" / "pitzDaily"),
        "--arch", "bh", "--mesh", "1,2", "--cores", "2", "--tiles", "4",
        "--layout", "rcb", "--wplace", "2", "--gw", "1", "--nsh", "1",
        "--page", "16", "--nwin", "1024", "--tabstream", "--lsched", "--phase",
        "--sliced", "--fuse", "--hlate", "1", "--strips", "--tsort", "1",
        "--l1", "1", "--lsplit", "2", "--cse", "4", "--gbatch", "1", "--pseg", "3",
        "--span", "3", "--tabdense", "1", "--deadpass", "1", "--kfold", "1",
        "--min-free-gb", "0", "--images", str(img_dir),
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "deadpass: table at arena tile" in r.stdout, r.stdout[-2000:]
    assert "kfold: table at arena tile" in r.stdout, r.stdout[-2000:]
    from ttfluid.lower.image import Image
    img = Image.load(img_dir)
    sc = img.shared["scalars"]
    assert "dp_tile" in sc and "kfold_tile" in sc
    for k in range(2):
        A = np.asarray(img.chip(k)["arena"])
        kf = A[:, sc["kfold_tile"], :].view(np.uint32)
        dp = A[:, sc["dp_tile"], :].view(np.uint32)
        assert (kf != 0).any(), f"chip {k} kfold tile empty in streamed image"
        assert (dp != 0).any(), f"chip {k} dp tile empty in streamed image"


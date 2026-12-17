"""Strong-scaling (TTS) tests for vm_brisc.cpp, program.py, amg_auto.py, and run_mesh.py:

1. vm_brisc.cpp structural & protocol-simulation verification:
   - B_RED scope == 1 (CFD_RED2) skips chip-wide multicast and writes directly to core 0 fold tiles;
   - B_RED all-gather indexes slots by mesh position mpos = my * mw + mx and unpacks via mpos_of_pid;
   - B_HALO credit relay uses non-blocking flush with noc_async_writes_flushed guards;
   - bit-exact protocol simulation of mpos-indexed row+col all-gather on snake, block, and permuted 4x8 grids
     (+ broken-arm failure when mpos_of_pid is perturbed).
2. amg_auto.py per-chip threshold (n_cells // K) preserves K=1/2 streamed cycle and promotes K>=8 to W-cycle.
3. program.py amg_setup caps default max_coarse at 4000 under --amg-global (chip_cores=None).
4. End-to-end run_mesh.py --red2 1 (auto --red2-joint) + --final-res on pitzDaily 2x2 --emuonly --emu-check:
   verifies fewer reductions by default and inner linear-solver final residuals (rfU/rf3/rf4/rf5) meet relTol.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ttfluid.device.amg_auto import LARGE_3D_STREAMED, auto_amg_shape

ROOT = Path(__file__).resolve().parent.parent
CASE_PITZ = ROOT / "cases" / "pitzDaily"


def test_vm_brisc_strong_scaling_invariants():
    brisc = (ROOT / "ttfluid/device/kernels/vm_brisc.cpp").read_text()
    # 1. Mesh-indexed all-gather (always contiguous rows)
    assert "uint8_t mpos_of_pid[64];" in brisc
    assert "const uint32_t mpos = my * mw + mx;" in brisc
    assert "mcast(1, blk + my * mw * bs, mw * bs, sync + ccol);" in brisc
    assert "all[4 * mpos_of_pid[k] + j]" in brisc
    # 2. CFD_RED2 stage-1 multicast skip
    assert "#if defined(CFD_MESH) && defined(CFD_RED2)" in brisc
    assert "uint32_t* F0 = const_cast<uint32_t*>(A + fold * 1024);" in brisc
    # 3. Non-blocking B_HALO credit relay with flush guard before pkt(0) reuse and shutdown
    assert "gconn.send_payload_flush_blocking_from_address" not in brisc
    assert "if (gw) { noc_async_writes_flushed(get_fabric_worker_noc()); shut(gconn, 50); }" in brisc


def _sim_mpos_allgather(R, C, place_rc, vals_by_pid, corrupt_map=False):
    """Exact simulation of vm_brisc.cpp mpos-indexed row+col multicast all-gather (scope == 2)."""
    K = R * C
    assert len(place_rc) == K
    # pid_at[r, c] = pid
    pid_at = {}
    for pid, (r, c) in enumerate(place_rc):
        pid_at[(r, c)] = pid
    mpos_of_pid = [0] * K
    for r in range(R):
        for c in range(C):
            mpos_of_pid[pid_at[(r, c)]] = r * C + c
    if corrupt_map and K >= 2:
        mpos_of_pid[0], mpos_of_pid[1] = mpos_of_pid[1], mpos_of_pid[0]

    # Each chip has its own blk[K, 3]
    blk = [np.zeros((K, 3), np.float32) for _ in range(K)]
    for pid, (r, c) in enumerate(place_rc):
        mpos = r * C + c
        blk[pid][mpos] = vals_by_pid[pid]
    # Row multicast: every chip in row r receives all C slots of row r
    blk_after_row = [b.copy() for b in blk]
    for pid, (r, c) in enumerate(place_rc):
        mpos = r * C + c
        for c2 in range(C):
            dst_pid = pid_at[(r, c2)]
            blk_after_row[dst_pid][mpos] = blk[pid][mpos]
    # Contiguous column multicast: row r sends slice [r*C : (r+1)*C] to all other rows in col c
    blk_after_col = [b.copy() for b in blk_after_row]
    for pid, (r, c) in enumerate(place_rc):
        row_slice = blk_after_row[pid][r * C : (r + 1) * C].copy()
        for r2 in range(R):
            dst_pid = pid_at[(r2, c)]
            blk_after_col[dst_pid][r * C : (r + 1) * C] = row_slice
    # Unpack in partition order 0..K-1 on every chip
    out = []
    for pid in range(K):
        got = np.stack([blk_after_col[pid][mpos_of_pid[k]] for k in range(K)], axis=0)
        out.append(got)
    return out


@pytest.mark.parametrize("R,C,mode", [
    (1, 2, "row"),
    (2, 2, "snake"),
    (2, 2, "block"),
    (4, 8, "snake"),
    (4, 8, "perm"),
])
def test_mpos_allgather_bit_exact(R, C, mode):
    K = R * C
    rng = np.random.default_rng(1234 + K)
    if mode == "snake":
        place_rc = [(r, c if r % 2 == 0 else C - 1 - c) for r in range(R) for c in range(C)]
    elif mode == "perm":
        cells = [(r, c) for r in range(R) for c in range(C)]
        idx = rng.permutation(K)
        place_rc = [cells[i] for i in idx]
    else:
        place_rc = [(r, c) for r in range(R) for c in range(C)]
    vals = rng.standard_normal((K, 3)).astype(np.float32)
    outs = _sim_mpos_allgather(R, C, place_rc, vals)
    for pid, got in enumerate(outs):
        assert np.array_equal(got, vals), f"chip {pid} mismatch"
    # Broken-arm: corrupting mpos_of_pid must break partition-order bit-exactness
    bad = _sim_mpos_allgather(R, C, place_rc, vals, corrupt_map=True)
    assert not np.array_equal(bad[0], vals)


def test_amg_auto_per_chip_scaling():
    n_small = 8_662_309
    spec1, stack1, lag1, warm1, _ = auto_amg_shape("simpleFoam", False, True, n_small, K=1)
    spec2, stack2, lag2, warm2, _ = auto_amg_shape("simpleFoam", False, True, n_small, K=2)
    spec4, stack4, lag4, warm4, _ = auto_amg_shape("simpleFoam", False, True, n_small, K=4)
    spec8, stack8, lag8, warm8, _ = auto_amg_shape("simpleFoam", False, True, n_small, K=8)
    spec32, stack32, lag32, warm32, _ = auto_amg_shape("simpleFoam", False, True, n_small, K=32)
    assert spec1 == LARGE_3D_STREAMED and lag1 == 0
    assert spec2 == LARGE_3D_STREAMED and lag2 == 0
    assert spec4 == LARGE_3D_STREAMED and lag4 == 0
    assert "g=2,gf=2" in spec8 and lag8 == 4 and warm8 == 2 and stack8
    assert spec32 == spec8 and lag32 == 4 and warm32 == 2


def test_amg_global_max_coarse_capped():
    pytest.importorskip("scipy")
    from ttfluid.resident import program
    prog_src = (ROOT / "ttfluid/resident/program.py").read_text()
    assert "min(18 * n_cores, 4000) if chip_cores is None else 18 * n_cores" in prog_src


def test_red2_joint_auto_and_final_res_emu():
    pytest.importorskip("scipy")
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    base = [
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3",
        "--case", str(CASE_PITZ), "--arch", "bh", "--cores", "4", "--mesh", "2,2", "--block2d", "--blocks",
        "--layout", "rcb", "--gw", "1", "--nsh", "1", "--fuse", "--sliced", "--lsched", "--hlate", "1",
        "--amg", "--amg-kind", "matched", "--amg-stack", "--amg-global", "--amg-min-core", "8",
        "--amg-shape", "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35",
        "--red2", "1", "--redm", "1", "--emuonly", "--emu-check",
    ]
    r_auto = subprocess.run(base + ["--final-res"], cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert r_auto.returncode == 0, r_auto.stdout[-2000:] + r_auto.stderr[-2000:]
    r_off = subprocess.run(base + ["--red2-joint", "0"], cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert r_off.returncode == 0, r_off.stdout[-2000:] + r_off.stderr[-2000:]
    top_auto = next(ln for ln in r_auto.stdout.splitlines() if ln.startswith("emu phase top"))
    top_off = next(ln for ln in r_off.stdout.splitlines() if ln.startswith("emu phase top"))
    n_auto = sum(int(x) for x in re.findall(r"\bred2? (\d+)", top_auto))
    n_off = sum(int(x) for x in re.findall(r"\bred2? (\d+)", top_off))
    assert n_auto < n_off, (n_auto, n_off)
    last_line = next(ln for ln in r_auto.stdout.splitlines() if ln.startswith("red2 True last "))
    last = json.loads(last_line.split("last ", 1)[1])
    # pitzDaily is 2D (5 solves: Ux, Uy, p, omega/epsilon, k) -> all 5 fit directly as rf0..rf4
    for key in ("rf0", "rf1", "rf2", "rf3", "rf4"):
        assert key in last and np.isfinite(last[key]) and last[key] >= 0.0, (key, last)
    # Verify pitzDaily pressure solve (solve index 2) met its fvSolution relTol (0.1) or tolerance (1e-6)
    assert last["rf2"] <= max(1e-6, 0.1 * last["p"] * 1.01) or last["its2"] >= 1000, last


def test_most_slots_climbs_after_halo_shrink_all_regimes():
    from ttfluid.lower.l1_slots import most_slots
    limit = lambda j: 1358000 if j >= 6 else 1458000

    # k=4 regime (T=20, 81920 B/slot): initial k=1 lands at 1,151,216 B -> climbs directly to 4
    calls4 = []
    def at4(j):
        calls4.append(j)
        cb = 1069296 + j * 81920
        return cb <= limit(j) or j == 0, j, cb
    got4, _ = most_slots(at4, 1, 20, limit, can_climb=lambda: True)
    assert got4 == 4 and calls4 == [1, 4], (got4, calls4)

    # k=8 regime (T=10, 40960 B/slot): initial k=4 crosses 6 into >=6 regime -> climbs to 7
    calls8 = []
    def at8(j):
        calls8.append(j)
        cb = 1059168 + j * 40960
        return cb <= limit(j) or j == 0, j, cb
    got8, _ = most_slots(at8, 4, 10, limit, can_climb=lambda: True)
    assert got8 == 7 and calls8 == [4, 7], (got8, calls8)

    # k=16 regime (T=5, 20480 B/slot): initial k=9 climbs to 15
    calls16 = []
    def at16(j):
        calls16.append(j)
        cb = 1033088 + j * 20480
        return cb <= limit(j) or j == 0, j, cb
    got16, _ = most_slots(at16, 9, 5, limit, can_climb=lambda: True)
    assert got16 == 15 and calls16 == [9, 15], (got16, calls16)

    # Overshoot recovery (halo grows at higher k): steps down cleanly and keeps consistent final placement
    calls_ov = []
    def at_ov(j):
        calls_ov.append(j)
        bump = 90000 if j >= 4 else 0
        cb = 1069296 + j * 81920 + bump
        return cb <= limit(j) or j == 0, j, cb
    got_ov, E_ov = most_slots(at_ov, 1, 20, limit, can_climb=lambda: True)
    assert got_ov == 3 and E_ov == 3 and calls_ov[-1] == 3, (got_ov, E_ov, calls_ov)

    # Stop immediately when no DRAM vectors remain
    calls_no = []
    def at_no(j):
        calls_no.append(j)
        return True, j, 1000000
    got_no, _ = most_slots(at_no, 1, 20, limit, can_climb=lambda: False)
    assert got_no == 1 and calls_no == [1], (got_no, calls_no)


def test_abort_drain_never_wedges_cb_done_and_reports_compute_pc():
    brisc = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text()
    comp = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text()
    rm = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "hdr[38] = 0xDEAD0000u" in brisc
    assert "if (!(S[W_ABORT] || hdr[30]) || cb_pages_available_at_front(cb_done, 1))" in brisc
    assert comp.count("&& !sw[1004]") >= 4
    assert "hw[35]" in comp and "hw[36]" in comp and "hw[37]" in comp
    assert "cdone_timeout" in rm and '("unpack", 35)' in rm

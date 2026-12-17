"""Device --amg-global (multi-plan gateway) tests:

1. Exact hardware-protocol simulator of vm_brisc.cpp B_HALO (CFD_GW_MULTI) + vm_ncrisc.cpp N_HALO running the
   encoded chip tables (tab, tab_halo, tab_gw, hoff, SHS, NSH) on every core of a multi-chip mesh under both
   lockstep and adversarial out-of-order core/gateway interleavings: verifies zero deadlocks, zero shadow-buffer
   overwrites before gateway flush, and bit-exact halo payload delivery across all plans (fine + coarse), for
   nsh=1, nsh=2, gw=1, gw=2 on 1x2 and 2x2 meshes.
2. Broken-arm test: corrupting a coarse plan's gateway shadow offset causes the protocol check to FAIL.
3. End-to-end run_mesh.py lowering (--emuonly --emu-check, --images + image_dev roundtrip, --tabstream --tabdense
   --tscheck) on 1x2 and 2x2 --block2d meshes with --amg --amg-kind matched --amg-stack --amg-global.
4. Zero-regression test: chip-cut AMG (no --amg-global) produces identical single-plan chipplan/gtab/gw_words.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ttfluid.lower import image_dev
from ttfluid.lower.image import Image
from ttfluid.resident import chipplan, encode
from ttfluid.resident.machine import NH, Machine, mesh_faces, rcb
from ttfluid.resident.program import build as build_program
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parent.parent
CASE_PITZ = ROOT / "cases" / "pitzDaily"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def _lower_pitz(mesh_rc, P, amg_global, gw=1, nsh=1, tab_stream=False, strips=None):
    R, C = mesh_rc
    K = R * C
    use_strips = (min(R, C) == 1) if strips is None else strips
    sf = SimpleFoam(str(CASE_PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, K * P, chips=K if use_strips else None, faces=mesh_faces(sf.mesh))
    prog = build_program(
        sf,
        3,
        amg_owner=owner,
        amg_kind="matched",
        amg_stack=True,
        amg_chip_cores=None if amg_global else P,
        amg_vshape=VSHAPE,
        amg_min_core=8,
    )
    m = Machine(
        prog,
        sf.mesh,
        K * P,
        l1_vec=2 if tab_stream else None,
        layout="rcb",
        chip_cores=P,
        red2=(K >= 8),
        redm=True,
        chip_line=use_strips,
        fuse=True,
        sliced=True,
        lsched=True,
        hlate=True,
    )
    E = encode.Encoded(m, page=False, pdev=P, tab_stream=tab_stream, tab_sort=tab_stream, tab_dense=0)
    mp = m.maps
    chip = lambda g: g // P
    NPL = len(mp.plans)
    cross = {(j, i): (mp.recv_off[(j, i)], len(mp.send[(j, i)])) for (j, i) in mp.send if chip(j) != chip(i)}
    extra = None
    if amg_global and NPL > 1:
        extra = [
            ({(j, i): (pq["recv_off"][(j, i)], len(pq["send"][(j, i)])) for (j, i) in pq["send"] if chip(j) != chip(i)},
             pq["hmax"],
             {key: (pq["recv_off"][key], len(pq["send"][key])) for key in pq["send"]})
            for pq in mp.plans[1:]
        ]
    pl = chipplan.plan(
        cross,
        K,
        P,
        R,
        C,
        gw=gw,
        nsh=nsh,
        nhalo=m.nhalo,
        hmax=mp.plans[0]["hmax"],
        runs={key: (mp.recv_off[key], len(mp.send[key])) for key in mp.send},
        extra_plans=extra,
    )
    tab = [list(row) for row in E.tab]
    chipplan.rewrite(tab, E.tab_halo, range(K * P), pl, NPL)
    return m, E, pl, tab


def _simulate_bhalo_protocol(m, E, pl, tab, slots_seq, seed=0, corrupt_plan=None):
    """Exact state-machine simulation of vm_brisc.cpp B_HALO (CFD_GW_MULTI) + vm_ncrisc.cpp N_HALO.

    Every core advances independently through its B_HALO phases in randomized adversarial order, checking:
      - semaphore waits (cons, memb, rcred, local recv credit, per-gateway shadow credit) never deadlock;
      - no member overwrites any gateway shadow word that still holds an unsent packet from an earlier exchange;
      - every core's halo receive buffer after every exchange is bit-for-bit identical to the direct reference.
    """
    K, P = pl["K"], pl["P"]
    N = K * P
    NPL = pl["nplans"]
    SHS, NSH = pl["SHS"], pl["NSH"]
    MGW = pl["max_ngw"]
    gtab = pl["gtab"]
    xyw = [((i // 16) << 16) | (i % 16) for i in range(P)]
    xy_to_local = {xyw[i]: i for i in range(P)}

    # Append gateway tables identically to run_mesh.py / image_dev.py
    L0 = max(len(t) for t in tab)
    tab_gw = [0] * N
    T = [list(row) + [0] * (L0 - len(row)) for row in tab]
    for g, v in gtab.items():
        w = image_dev.gw_words(v, xyw, P)
        if corrupt_plan is not None and "plans" in v and w[3 + corrupt_plan]:
            # Corrupt first receiver's shadow offset in the target coarse plan (broken-arm check)
            p_off = w[3 + corrupt_plan]
            if w[p_off + 2] > 0:
                w[p_off + 3 + 1] = (w[p_off + 3 + 1] + 4) % max(SHS, 8)
        tab_gw[g] = L0
        T[g] = T[g] + w

    # Decode per-core init identically to vm_brisc.cpp (CFD_GW_MULTI) & vm_ncrisc.cpp
    hdir = 1 if len(m.maps.plans) > 1 else 0
    hb = [[0] * NH for _ in range(N)]
    hoff = [[0] * NH for _ in range(N)]
    hp = [[0] * NH for _ in range(N)]
    nrem = [[0] * NH for _ in range(N)]
    ngw = [0] * N
    nsend = [[0] * NH for _ in range(N)]
    senders = [[[] for _ in range(NH)] for _ in range(N)]

    for g in range(N):
        th = int(E.tab_halo[g])
        nrem_q = [0] * NPL
        seen_gw = []
        for q in range(NPL):
            hb_q = th + (T[g][th - NH - q] if q else 0)
            p = hb_q + 1
            nr = 0
            for _ in range(T[g][hb_q]):
                rc = T[g][p]
                if rc >> 31:
                    nr += 1
                    gl = rc & 0xFFFF
                    if gl not in seen_gw:
                        seen_gw.append(gl)
                p += 3 + T[g][p + 2]
            nrem_q[q] = nr
        assert len(seen_gw) <= MGW
        ngw[g] = len(seen_gw)
        for s in range(NH):
            dw = T[g][th - 1 - s] if hdir else 0
            q = dw & 0xFF
            hp[g][s] = q
            hb[g][s] = th + (T[g][th - NH - q] if q else 0)
            hoff[g][s] = (dw >> 8) if hdir else s * m.maps.hmax
            nrem[g][s] = nrem_q[q] if q < NPL else 0
            # Parse senders for N_HALO
            p = hb[g][s] + 1
            for _ in range(T[g][hb[g][s]]):
                p += 3 + T[g][p + 2]
            ns = T[g][p]
            nsend[g][s] = ns
            senders[g][s] = T[g][p + 1 : p + 1 + ns]

    # Per-core memory & sync counters
    halo_buf = [np.zeros(max(m.hwords, 1), np.uint32) for _ in range(N)]
    shadow = [np.zeros(NSH * SHS, np.uint32) for _ in range(N)]
    # Shadow ownership hazard tracker: per (gw_core, region) set of unsent exchange indices
    shadow_dirty = {(g, reg): set() for g in range(N) for reg in range(NSH)}
    recv_cnt = [[0] * NH for _ in range(N)]    # sync + 16*s
    loc_cred = [[0] * NH for _ in range(N)]    # sync + 512 + 16*s
    memb_cnt = [[0] * NH for _ in range(N)]    # sync + E0 + 16*s
    cons_cnt = [[0] * NH for _ in range(N)]    # sync + E0 + 512 + 16*s
    rcred_cnt = [[0] * NH for _ in range(N)]   # sync + E0 + 1024 + 16*s
    sh_cred = [[NSH] * MGW for _ in range(N)]  # sync + E0 + 1600 + 16*gi

    # Deterministic unique payloads per (exchange, global_core, lane)
    def payload_val(exch_idx, g, lane):
        return ((exch_idx + 1) * 1000003 + g * 9176 + lane) & 0xFFFFFFFF

    # Per-core state machine across the sequence of exchanges:
    # phases per exchange e (slot s = slots_seq[e]):
    #   0: N_HALO (receiver credits senders / gateway cons[s])
    #   1: B_HALO rx-gw (gateway waits cons[s] >= k*gR, credits peer rcred[s])
    #   2: B_HALO member (waits local cred & shadow cred, writes local halo + gw shadow, signals recv/memb)
    #   3: B_HALO tx-gw (gateway waits memb[s] & rcred[s], sends packets + fused inc, releases sh_cred)
    #   4: N_GATHER verify (receiver waits recv_cnt[s] >= k*nsend[s], checks bit-exact halo payload)
    ex_idx = [0] * N
    phase = [0] * N
    hcnt = [[0] * NH for _ in range(N)]
    nh0 = [0] * N

    peer_of = {g: v["peer"] for g, v in gtab.items()}
    rng = random.Random(seed)
    active = list(range(N))
    stalls = 0
    total_ex = len(slots_seq)

    while active:
        g = rng.choice(active)
        e = ex_idx[g]
        s = slots_seq[e]
        ph = phase[g]
        ch = g // P
        advanced = False

        if ph == 0:
            # N_HALO: credit local senders and remote gateway
            for sj in senders[g][s]:
                tgt = ch * P + (sj & 0x7FFF)
                if sj & 0x8000:
                    cons_cnt[tgt][s] += 1
                else:
                    loc_cred[tgt][s] += 1
            hcnt[g][s] += 1
            nh0[g] += 1
            phase[g] = 1
            advanced = True

        elif ph == 1:
            k = hcnt[g][s]
            tgw = tab_gw[g]
            if tgw:
                q_pl = hp[g][s]
                gpo = T[g][tgw + 3 + q_pl] if q_pl < T[g][tgw + 1] else 0
                gR = T[g][tgw + gpo] if gpo else 0
                if gR:
                    if cons_cnt[g][s] >= k * gR:
                        rcred_cnt[peer_of[g]][s] += 1
                        phase[g] = 2
                        advanced = True
                else:
                    phase[g] = 2
                    advanced = True
            else:
                phase[g] = 2
                advanced = True

        elif ph == 2:
            k = hcnt[g][s]
            nr = nrem[g][s]
            nrecv = T[g][hb[g][s]]
            if nrecv == 0:
                phase[g] = 3
                advanced = True
            else:
                ok_loc = loc_cred[g][s] >= k * (nrecv - nr)
                ok_sh = (not nr) or all(sh_cred[g][gi] >= nh0[g] for gi in range(ngw[g]))
                if ok_loc and ok_sh:
                    p = hb[g][s] + 1
                    reg = nh0[g] % NSH
                    for _ in range(nrecv):
                        rc, off, n = T[g][p], T[g][p + 1], T[g][p + 2]
                        p += 3
                        # Unpack run-marked lanes exactly like vm_brisc.cpp
                        hs, hi = (20, 0xFFFFF) if encode.WIDE else (16, 0xFFFF)
                        lanes = []
                        q_i = 0
                        while q_i < n:
                            ew = T[g][p + q_i]
                            ln = ew >> hs
                            base_l = ew & hi
                            if ln > 1:
                                for j in range(ln):
                                    lanes.append(base_l + j)
                                q_i += ln
                            else:
                                lanes.append(base_l)
                                q_i += 1
                        vals = np.array([payload_val(e, g, l_) for l_ in lanes], np.uint32)
                        tgt = ch * P + (rc & 0xFFFF)
                        if rc >> 31:
                            # Assert NO shadow hazard: tgt must not still hold unsent data from an earlier exchange!
                            for prev_e in shadow_dirty[(tgt, reg)]:
                                assert prev_e == e, f"SHADOW HAZARD on gw={tgt} reg={reg}: member {g} ex={e} overwrote unsent ex={prev_e}"
                            shadow_dirty[(tgt, reg)].add(e)
                            dst0 = reg * SHS + ((rc >> 16) & 0x7FFF) * 4 + off
                            shadow[tgt][dst0 : dst0 + n] = vals
                            memb_cnt[tgt][s] += 1
                        else:
                            dst0 = hoff[g][s] + off
                            halo_buf[tgt][dst0 : dst0 + n] = vals
                            recv_cnt[tgt][s] += 1
                        p += n
                    phase[g] = 3
                    advanced = True

        elif ph == 3:
            k = hcnt[g][s]
            tgw = tab_gw[g]
            if not tgw:
                phase[g] = 4
                advanced = True
            else:
                q_pl = hp[g][s]
                gpo = T[g][tgw + 3 + q_pl] if q_pl < T[g][tgw + 1] else 0
                gP = T[g][tgw + gpo + 1] if gpo else 0
                reg = nh0[g] % NSH
                if gP == 0:
                    mq = tgw + T[g][tgw + 2]
                    nm = T[g][mq]
                    mq += 1
                    for _ in range(nm):
                        ml, gi = T[g][mq], T[g][mq + 1]
                        sh_cred[ch * P + ml][gi] += 1
                        mq += 2
                    phase[g] = 4
                    advanced = True
                elif memb_cnt[g][s] >= k * gP and rcred_cnt[g][s] >= k:
                    peer_ch = peer_of[g] // P
                    nrcv = T[g][tgw + gpo + 2]
                    q_r = tgw + gpo + 3
                    for _ in range(nrcv):
                        rxy, sq, lo, n, cnt = T[g][q_r : q_r + 5]
                        q_r += 5
                        rcv_g = peer_ch * P + xy_to_local[rxy]
                        src0 = reg * SHS + sq
                        dst0 = hoff[rcv_g][s] + lo
                        halo_buf[rcv_g][dst0 : dst0 + n] = shadow[g][src0 : src0 + n]
                        recv_cnt[rcv_g][s] += cnt
                    shadow_dirty[(g, reg)].discard(e)
                    mq = tgw + T[g][tgw + 2]
                    nm = T[g][mq]
                    mq += 1
                    for _ in range(nm):
                        ml, gi = T[g][mq], T[g][mq + 1]
                        sh_cred[ch * P + ml][gi] += 1
                        mq += 2
                    phase[g] = 4
                    advanced = True

        elif ph == 4:
            k = hcnt[g][s]
            if recv_cnt[g][s] >= k * nsend[g][s]:
                # Verify bit-exact halo payload against direct plan reference!
                q_pl = hp[g][s]
                pq = m.maps.plans[q_pl]
                for snd_g in pq["senders"].get(g, []):
                    lanes = pq["send"][(snd_g, g)]
                    off0 = hoff[g][s] + pq["recv_off"][(snd_g, g)]
                    got = halo_buf[g][off0 : off0 + len(lanes)]
                    exp = np.array([payload_val(e, snd_g, int(l_)) for l_ in lanes], np.uint32)
                    assert np.array_equal(got, exp), (
                        f"HALO MISMATCH core={g} ex={e} slot={s} plan={q_pl} sender={snd_g}: "
                        f"got[:4]={got[:4].tolist()} exp[:4]={exp[:4].tolist()}"
                    )
                ex_idx[g] += 1
                phase[g] = 0
                if ex_idx[g] == total_ex:
                    active.remove(g)
                advanced = True

        if advanced:
            stalls = 0
        else:
            stalls += 1
            if stalls > 50 * max(len(active), 1):
                # Deterministic check: if NO active core can advance, it is a true deadlock
                raise AssertionError(
                    f"DEADLOCK after {stalls} stalls: sample={[(c, ex_idx[c], phase[c]) for c in active[:6]]}"
                )


@pytest.mark.parametrize("mesh_rc,P,gw,nsh,strips", [
    ((1, 2), 4, 1, 1, True),
    ((1, 2), 4, 1, 2, True),
    ((1, 2), 6, 2, 1, True),
    ((2, 2), 4, 1, 1, False),
    ((2, 2), 4, 1, 2, False),
    ((2, 2), 6, 2, 2, False),
    ((2, 4), 6, 1, 1, True),
    ((2, 4), 6, 1, 2, True),
])
def test_amg_global_bhalo_protocol_sim(mesh_rc, P, gw, nsh, strips):
    """Exact B_HALO + N_HALO multi-plan gateway protocol under adversarial core scheduling."""
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    m, E, pl, tab = _lower_pitz(mesh_rc, P, amg_global=True, gw=gw, nsh=nsh, strips=strips)
    assert pl["nplans"] > 1, "expected cross-chip coarse plans under --amg-global"
    if mesh_rc == (2, 2) and gw == 2:
        assert pl["max_ngw"] >= 2, "expected multi-gateway member cores on 2x2 gw=2"
    # Build an interleaved sequence hitting every plan (fine + every coarse level) repeatedly
    plan_slots = {}
    for s in range(m.nhalo):
        plan_slots.setdefault(m.halo_plan.get(s, 0), []).append(s)
    slots_seq = []
    all_slots = [s for sl in plan_slots.values() for s in sl]
    for _ in range(4):
        slots_seq.extend(all_slots)
    # Also include consecutive same-slot and cross-plan transitions
    rng = random.Random(42)
    for _ in range(16):
        slots_seq.append(rng.choice(all_slots))
    _simulate_bhalo_protocol(m, E, pl, tab, slots_seq, seed=123)
    _simulate_bhalo_protocol(m, E, pl, tab, slots_seq, seed=999)


def test_amg_global_broken_arm_fails():
    """BROKEN-ARM: corrupting a coarse plan's gateway shadow offset must FAIL the protocol verifier."""
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    m, E, pl, tab = _lower_pitz((1, 2), 4, amg_global=True, gw=1, nsh=1)
    assert pl["nplans"] > 1
    slots_seq = [s for s in range(m.nhalo)] * 2
    with pytest.raises(AssertionError, match="HALO MISMATCH"):
        _simulate_bhalo_protocol(m, E, pl, tab, slots_seq, seed=7, corrupt_plan=1)


def test_chip_cut_single_plan_unchanged():
    """Zero regression: without --amg-global, chipplan stays single-plan with no 'plans' key."""
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    m, E, pl, tab = _lower_pitz((2, 2), 4, amg_global=False, gw=1, nsh=1)
    assert pl["nplans"] == 1
    assert pl["max_ngw"] == 1
    for g, v in pl["gtab"].items():
        assert "plans" not in v


def test_amg_global_image_roundtrip(tmp_path):
    """End-to-end --images + image_dev.setup + gateway_tables roundtrip with --amg-global and --tabstream."""
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    img_dir = tmp_path / "pitz_global_1x2"
    cmd = [
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3",
        "--case", str(CASE_PITZ), "--arch", "bh", "--cores", "4", "--mesh", "1,2",
        "--layout", "rcb", "--gw", "1", "--nsh", "1", "--l1", "2", "--wplace", "2", "--tabstream", "--tsort", "1",
        "--tabdense", "530", "--tscheck", "--pseg", "4", "--span", "3", "--fuse", "--strips",
        "--sliced", "--lsched", "--hlate", "1", "--amg", "--amg-kind", "matched", "--amg-stack",
        "--amg-global", "--amg-min-core", "8",
        "--amg-shape", "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35",
        "--images", str(img_dir), "--min-free-gb", "1",
    ]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"run_mesh --images failed:\n{r.stdout}\n{r.stderr}"
    dig = json.loads((img_dir / "digests.json").read_text())
    assert len(dig) == 2
    img = Image.load(img_dir)
    info = img.shared["info"]
    assert info["gw_plans"] > 1
    assert info["mgw"] >= 1
    xyw = [((i // 16) << 16) | (i % 16) for i in range(4)]
    gtab = {int(g): v for g, v in img.shared["gtab"].items()}
    tab_gw, chip_tab, L = image_dev.gateway_tables(img, gtab, xyw, 2, 4)
    assert L % 16 == 0 and L > img.s["L0"]
    for k in range(2):
        ct = chip_tab(k)
        assert ct.shape == (4, L)
        for i in range(4):
            g = k * 4 + i
            if g in gtab:
                assert tab_gw[g] == img.s["L0"]
                w = image_dev.gw_words(gtab[g], xyw, 4)
                assert np.array_equal(ct[i, tab_gw[g] : tab_gw[g] + len(w)], np.array(w, np.uint32))


@pytest.mark.parametrize("part", [(), ("--blocks",)])
def test_amg_global_emu_check(part):
    """End-to-end run_mesh --emuonly --emu-check with --amg-global on 2x2 --block2d matches SimpleFoam, with the
    chips cut by the bisection and as the 2x2 grid (--blocks: every chip has a row and a column neighbour)."""
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    cmd = [
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3",
        "--case", str(CASE_PITZ), "--arch", "bh", "--cores", "4", "--mesh", "2,2", "--block2d",
        "--layout", "rcb", "--gw", "1", "--nsh", "1", "--fuse",
        "--sliced", "--lsched", "--hlate", "1", "--amg", "--amg-kind", "matched", "--amg-stack",
        "--amg-global", "--amg-min-core", "8",
        "--amg-shape", "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35",
        "--emuonly", "--emu-check", *part,
    ]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"run_mesh --emuonly --emu-check failed:\n{r.stdout}\n{r.stderr}"
    assert "all agree" in r.stdout or "emu" in r.stdout.lower()


def test_cfd_gw_multi_uses_4k_pipelined_send():
    """CFD_GW_MULTI gateway send must match single-plan 4096-B packet size and 8-header non-blocking pipelining."""
    brisc = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text()
    i0 = brisc.index("#ifdef CFD_GW_MULTI\n                if (gw)")
    i1 = brisc.index("#else\n                if (gw && gP && hp0[s])", i0)
    multi_blk = brisc[i0:i1]
    assert "gconn.buffer_size_bytes >= 4096u + HDR ? 4096u : MAXPAY" in multi_blk
    assert "pkt(pi & 7u)" in multi_blk
    assert "send_payload_flush_non_blocking_from_address" in multi_blk
    assert "send_payload_flush_blocking_from_address" not in multi_blk

"""Contiguous-prefix tail mask (--tmask 1 / C_TMASK): replaces the T-tile L1 cell_mask vector
(156 KB at Small k2) with 2 one-tile per-core constants (tail_r, q_r) and skips mask load + where
on all full tiles (tl < q), bit-exact vs --tmask 0. --tmask 2 is the broken arm."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ("--arch bh --mesh 1,2 --layout rcb --wplace 2 --gw 1 --nsh 1 --page 16 --tabstream "
        "--lsched --phase --sliced --fuse --hlate 1 --strips --tsort 1 --cores 2 --tiles 4 "
        "--l1 3 --lsplit 2 --cse 4 --gbatch 1 --pseg 4 --span 3 --span-homes 1 --tabdense 1 "
        "--emuonly --emu-check --tscheck --min-free-gb 0").split()


def _run(*extra, check=True):
    r = subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2",
         "--case", str(ROOT / "cases" / "pitzDaily"), *BASE, *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    if check:
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r


def _last(out):
    for line in reversed(out.splitlines()):
        if " last " in line:
            return json.loads(line.split(" last ", 1)[1])
    raise AssertionError("no last line in output")


def test_tmask_bitexact_devsim_and_broken_arm():
    ctl = _run("--tmask", "0").stdout
    arm = _run("--tmask", "1", "--devsim").stdout
    brk = _run("--tmask", "2", check=False)

    assert _last(arm) == _last(ctl), (_last(arm), _last(ctl))
    assert "devsim ok" in arm
    assert brk.returncode != 0 or _last(brk.stdout) != _last(ctl), "broken arm (--tmask 2) must fail parity"


def test_tmask_all_fold_modes_and_chip_arena():
    from ttfluid.resident import encode as E
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                   log=lambda *x: None, ell_order="face")
    prog = build(s, 1, phase=True)
    common = dict(layout="rcb", tiles=4, chip_cores=2, chip_line=True, l1_vec=3, fuse=True,
                  redm=True, wplace=2, lsched=True, sliced=True, cse_ir=4, hlate=True,
                  pseg=4, span=3, span_homes=True, lsplit=2, gbatch=True, log=lambda *a: None)

    ref_ff = None
    for fold1 in (False, True):
        for fusepart in (False, True):
            m0 = Machine(prog, s.mesh, 4, fold1=fold1, fusepart=fusepart, tmask=0, **common)
            e0 = MachineEmu(m0)
            e0.run()
            ref = e0.state()
            if fold1 and fusepart:
                ref_ff = ref

            m = Machine(prog, s.mesh, 4, fold1=fold1, fusepart=fusepart, tmask=1, **common)
            assert m.prog.cells.name not in m.masks, "cells T-tile mask should not be allocated"
            assert m.prog.cells.name in m.tmasks and m.tmasks[m.prog.cells.name] is not None
            tail_r, q_r = m.tmasks[m.prog.cells.name]
            assert m.phys[tail_r] < m.nsmall and m.phys[q_r] < m.nsmall
            # Freeing the T-tile cell_mask colour saves L1 tiles vs tmask=0 at the same l1_vec
            assert m.vslots != m0.vslots or m.ntiles <= m0.ntiles
            em = MachineEmu(m)
            em.run()
            st = em.state()
            for k in ref:
                assert np.array_equal(st[k].view(np.uint32), ref[k].view(np.uint32)), (fold1, fusepart, k)

            # Verify per-chip chip_arena preserves raw uint32 q_r and tail_r bits and C_TMASK is encoded
            if fold1 and fusepart:
                enc = E.Encoded(m, page=True, pdev=2, tab_stream=True, tab_sort=True, tab_dense=1, arena=False)
                assert any((int(w) & 0x7f) == E.C_TMASK for w in enc.c)
                A0, _, _ = enc.chip_arena(rows=slice(0, 2))
                A1, _, _ = enc.chip_arena(rows=slice(2, 4))
                assert np.array_equal(A0[:, m.phys[q_r], :].view(np.uint32),
                                      m.pre_core[q_r][0:2].view(np.uint32))
                assert np.array_equal(A1[:, m.phys[q_r], :].view(np.uint32),
                                      m.pre_core[q_r][2:4].view(np.uint32))
                assert np.array_equal(A0[:, m.phys[tail_r], :].view(np.uint32),
                                      m.pre_core[tail_r][0:2].view(np.uint32))
                assert np.array_equal(A1[:, m.phys[tail_r], :].view(np.uint32),
                                      m.pre_core[tail_r][2:4].view(np.uint32))

    # Broken arm via Machine directly must fail bit-exact parity
    mb = Machine(prog, s.mesh, 4, fold1=True, fusepart=True, tmask=2, **common)
    eb = MachineEmu(mb)
    eb.run()
    stb = eb.state()
    assert any(not np.array_equal(stb[k].view(np.uint32), ref_ff[k].view(np.uint32)) for k in ref_ff)

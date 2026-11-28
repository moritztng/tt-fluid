"""`--pvec` moves boundary patch spaces (including one-tile patches) into `Layout.wide` with their own tile count,
freeing `nsmall` without letting narrow patches claim a T-tile L1 colour. Every run must keep the state bit-identical,
pass `--emu-check`, `--tscheck`, `--devsim`, and match SPMD lowering; corrupting a DRAM-homed patch tile or dense table
must fail the check."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident.devsim import DevSim
from ttfluid.resident.encode import Encoded
from ttfluid.resident.machine import DBASE, Machine
from ttfluid.resident.memu import MachineEmu
from ttfluid.resident.program import build
import ttfluid.resident.trace as tr
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("--arch bh --layout rcb --l1 2 --lsplit 1 --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 1024 --tabstream "
         "--lsched --phase --sliced --fuse --cse 2 --hlate 1 --strips --cores 2 --tiles 20 --ptiles").split()
DENSE = "--tabdense 1 --span 3 --tscheck".split()


def run(*extra):
    return subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2", "--case", str(ROOT / "cases" / "pitzDaily"),
         *FLAGS, *extra, "--emuonly", "--min-free-gb", "0"],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )


def last_row(r):
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rows = [l for l in r.stdout.splitlines() if l.startswith("red2 ") and " last {" in l]
    assert rows, r.stdout[-2000:]
    return rows[-1]


@pytest.mark.parametrize("mesh", ["1,1", "1,2"])
def test_pvec_drops_nsmall_and_keeps_result(mesh):
    ref = last_row(run("--mesh", mesh, *DENSE))
    r = run("--mesh", mesh, *DENSE, "--pvec", "--emu-check", "--devsim")
    assert last_row(r) == ref
    assert "tabstream check: streamed walk == cursor walk" in r.stdout
    assert "devsim ok" in r.stdout
    m = re.search(r"(\d+) one-tile", r.stdout)
    assert m and int(m.group(1)) <= 30, f"expected compact one-tile pool under --pvec, got: {m and m.group(0)}"


def test_pvec_invariants_and_s4p2_composition(monkeypatch):
    monkeypatch.setattr(tr, "FIELD_MAJOR", True)
    sf = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                    log=lambda *a: None, ell_order="face")
    prog = build(sf, 1, phase=True)
    kw = dict(layout="rcb", tiles=20, l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
              lsched=True, sliced=True, cse_ir=2, hlate=True, span=3, lsplit=1, ptiles=True, log=lambda *a: None)

    m0 = Machine(prog, sf.mesh, 4, **kw)
    e0 = MachineEmu(m0)
    e0.run()
    assert m0.nsmall >= 55

    for label, extra, max_nsmall in [
        ("pvec", dict(pvec=True), 26),
        ("pvec+cap10", dict(pvec=True, scratch_cap=10), 24),
    ]:
        m1 = Machine(prog, sf.mesh, 4, **kw, **extra)
        assert m1.nsmall <= max_nsmall, f"{label}: nsmall={m1.nsmall} > {max_nsmall}"
        folds = {m1.phys[r] for r in m1.fold if r in m1.phys}
        assert m1.phys["__anchor__"] not in folds, f"{label}: __anchor__ aliases fold"
        bad_l1 = [
            r for r, p in m1.phys.items()
            if isinstance(r, int) and m1.space[r].name.startswith("patch:") and m1.size(r) < m1.T
            and m1.nsmall <= p < DBASE and r not in m1.ovl
        ]
        assert not bad_l1, f"{label}: narrow patch registers took a T-tile L1 colour: {bad_l1}"
        assert not any(m1._narrow_patch(h) for h in m1.span_held), f"{label}: narrow patch entered span_held"
        e1 = MachineEmu(m1)
        e1.run()
        for k, a in e0.state().items():
            b = e1.state()[k]
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), f"{label}: bitwise mismatch in {k}"
        DevSim(Encoded(m1), e1.branches).run()


def test_pvec_composes_with_s4p2(monkeypatch):
    monkeypatch.setattr(tr, "FIELD_MAJOR", True)
    sf = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                    log=lambda *a: None, ell_order="face")
    prog = build(sf, 1, phase=True)
    base = dict(layout="rcb", tiles=20, l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
                lsched=True, sliced=True, cse_ir=4, gbatch=True, pseg=3, hlate=True, span=3,
                lsplit=1, ptiles=True, log=lambda *a: None)
    m0 = Machine(prog, sf.mesh, 4, **base)
    e0 = MachineEmu(m0)
    e0.run()

    m1 = Machine(prog, sf.mesh, 4, **base, pvec=True)
    assert m1.nsmall <= m0.nsmall - 35
    assert not any(m1._narrow_patch(h) for h in m1.span_held)
    e1 = MachineEmu(m1)
    e1.run()
    for k, a in e0.state().items():
        assert np.array_equal(a.view(np.uint32), e1.state()[k].view(np.uint32)), f"s4p2+pvec: mismatch in {k}"
    DevSim(Encoded(m1), e1.branches).run()


@pytest.mark.parametrize("gbatch", [False, True])
def test_pvec_composes_with_pseg4_span_homes(monkeypatch, gbatch):
    monkeypatch.setattr(tr, "FIELD_MAJOR", True)
    sf = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                    log=lambda *a: None, ell_order="face")
    prog = build(sf, 1, phase=True)
    base = dict(layout="rcb", tiles=20, l1_vec=3, fuse=True, redm=True, sched=3, wplace=2,
                lsched=True, sliced=True, cse_ir=4, gbatch=gbatch, pseg=4, hlate=True, span=3,
                span_homes=True, lsplit=1, ptiles=True, log=lambda *a: None)
    m0 = Machine(prog, sf.mesh, 4, **base)
    e0 = MachineEmu(m0)
    e0.run()

    m1 = Machine(prog, sf.mesh, 4, **base, pvec=True)
    assert m1.nsmall <= m0.nsmall - 35
    bad_l1 = [
        r for r, p in m1.phys.items()
        if isinstance(r, int) and m1.space[r].name.startswith("patch:") and m1.size(r) < m1.T
        and m1.nsmall <= p < DBASE and r not in m1.ovl
    ]
    assert not bad_l1, f"gbatch={gbatch}: narrow patch took T-tile L1 colour: {bad_l1}"
    assert not any(m1._narrow_patch(h) for h in m1.span_held), f"gbatch={gbatch}: narrow patch entered span_held"
    e1 = MachineEmu(m1)
    e1.run()
    for k, a in e0.state().items():
        assert np.array_equal(a.view(np.uint32), e1.state()[k].view(np.uint32)), f"pseg4+sh(gbatch={gbatch}): mismatch in {k}"
    DevSim(Encoded(m1), e1.branches).run()


def test_pvec_composes_with_s4p2_boxu(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.setattr(tr, "FIELD_MAJOR", True)
    sf = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                    log=lambda *a: None, ell_order="face")
    prog = build(sf, 1, phase=True)
    base = dict(layout="rcb", tiles=20, l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
                lsched=True, sliced=True, cse_ir=4, gbatch=True, pseg=3, hlate=True, span=3,
                lsplit=1, ptiles=True, order="boxu", log=lambda *a: None)
    mb0 = Machine(prog, sf.mesh, 4, **base)
    eb0 = MachineEmu(mb0)
    eb0.run()
    mb1 = Machine(prog, sf.mesh, 4, **base, pvec=True)
    eb1 = MachineEmu(mb1)
    eb1.run()
    assert mb1.nsmall <= mb0.nsmall - 35
    for k, a in eb0.state().items():
        assert np.array_equal(a.view(np.uint32), eb1.state()[k].view(np.uint32)), f"boxu+pvec: mismatch in {k}"
    DevSim(Encoded(mb1), eb1.branches).run()


def test_pvec_spmd_matches_global(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import os
    import pickle
    from ttfluid.lower import spmd

    monkeypatch.setattr(tr, "FIELD_MAJOR", False)

    sub = tmp_path / "sub"
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    p1 = subprocess.run(
        [sys.executable, "-m", "ttfluid.lower.prep", str(ROOT / "cases" / "pitzDaily"), str(sub),
         "--chips", "2", "--cores", "2", "--chip-line"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert p1.returncode == 0, p1.stdout + p1.stderr
    mkw = dict(layout="rcb", tiles=20, l1_vec=2, fuse=True, redm=True, sched=3, wplace=2, lsched=True,
               cse_ir=1, span=3, lsplit=1, ptiles=True, pvec=True, chip_cores=2, chip_line=True)
    p2 = subprocess.run(
        [sys.executable, "-m", "ttfluid.lower.spmd", str(sub), str(ROOT / "cases" / "pitzDaily"),
         "-n", "1", "--machine", json.dumps(mkw)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    assert p2.returncode == 0, p2.stdout[-2000:] + p2.stderr[-2000:]
    sf = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                    log=lambda *a: None, ell_order="face")
    prog = build(sf, 1)
    m = Machine(prog, sf.mesh, 4, log=lambda *a: None, **mkw)
    for k in (0, 1):
        got = pickle.load(open(sub / f"prog{k}.pkl", "rb"))["machine"]
        ref = spmd.machine_summary(m, k * 2, (k + 1) * 2)
        for key in ("T", "ntiles", "hmax", "nhalo", "tabs", "sends", "recv_off"):
            assert spmd.same(ref[key], got[key]), f"chip {k}: spmd mismatch on {key}"
        assert pickle.loads(ref["mir"]) == pickle.loads(got["mir"]), f"chip {k}: spmd MIR mismatch"


def test_pvec_broken_arm_fails_state_compare(monkeypatch):
    monkeypatch.setattr(tr, "FIELD_MAJOR", True)
    sf = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                    log=lambda *a: None, ell_order="face")
    prog = build(sf, 1, phase=True)
    kw = dict(layout="rcb", tiles=20, l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
              lsched=True, sliced=True, cse_ir=2, hlate=True, span=3, lsplit=1, ptiles=True,
              pvec=True, log=lambda *a: None)
    m = Machine(prog, sf.mesh, 4, **kw)
    e_ok = MachineEmu(m)
    e_ok.run()

    # Corrupt a DRAM-homed patch:inlet preloaded register and confirm the state compare catches it
    e_bad = MachineEmu(m)
    hit = [r for r in m.pre if isinstance(r, int) and m.space[r].name == "patch:inlet"
           and e_bad.phys.get(r, 0) >= DBASE]
    assert hit, "expected at least one DRAM-homed patch:inlet register under --pvec"
    for r in hit:
        e_bad.A[e_bad.phys[r]][...] += np.float32(5.0)
    e_bad.run()
    changed = [k for k in e_ok.state()
               if not np.array_equal(e_ok.state()[k].view(np.uint32), e_bad.state()[k].view(np.uint32))]
    assert changed, "broken arm: corrupting DRAM-homed patch:inlet did not change the final state"

    r_brk = run("--mesh", "1,1", *DENSE, "--pvec", "--tabdense-break", "8")
    assert r_brk.returncode != 0
    assert "dense index differs" in r_brk.stderr

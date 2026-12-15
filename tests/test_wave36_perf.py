"""Wave 36: the HPC_motorbike Small one-chip user path (`ttfluid run --chips 1`, T = 77, WIDE) hung on the device.

--l1 auto budgeted 6 gather-cache slots on WIDE and took an L1 vector slot, while the run keeps at least T slots
(GC_DM) and shrank the DRAM ring to 2 to fit them. The --l1 auto search now budgets the T + 1 slots the run resolves to."""

from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")


def test_l1_auto_slot_search_budgets_the_full_cache():
    assert "_full_gc" not in SRC
    assert SRC.count("cb_bytes(E, full_gcache=True)") >= 5   # the three slot-search calls and the two tabpin ones
    assert "cb_bytes(E, full_gcache=True) > _l1_tgt" in SRC


def test_run_side_still_keeps_gc_dm_on_wide():
    # the lowering budget above mirrors this: on WIDE the run resolves the cache to at least T slots
    assert "a.gcache = max(m.T, min(m.T + 1, (L1_CB - sum(c.total_size for c in cbs)) // 4096))" in SRC


def test_fields_only_writer_writes_what_the_full_solver_writes(tmp_path):
    """--write fills a fields_only SimpleFoam (no wall distance, first nut or flux: 220 of 260 s on Small) and must
    write the same bytes as the full solver it replaced."""
    import numpy as np

    from ttfluid.resident.program import apply_state
    from ttfluid.solver.pimple import open_case

    case = Path(__file__).resolve().parents[1] / "cases" / "pitzDaily"
    kw = dict(backend="ell", dtype=np.float64, log=lambda *x: None, ell_order="dir")
    full, lean = open_case(case, **kw), open_case(case, fields_only=True, **kw)
    assert lean.turb is not None and not hasattr(lean.turb, "wd") and lean.phi is None
    rng = np.random.default_rng(36)
    state = {"phi": np.asarray(full.phi) * 1.5}
    for f in full.fields():
        state[f.name] = f.internal * 1.25 + rng.random(f.internal.shape)
        for k, b in f.bc.items():
            state[f"{f.name}.{k}"] = np.asarray(b.value, np.float64) + 0.5
    outs = []
    for s, d in ((full, tmp_path / "full"), (lean, tmp_path / "lean")):
        assert [f.name for f in s.fields()] == [f.name for f in full.fields()]
        apply_state(s, state, 7)
        s.write(d)
        outs.append({p.relative_to(d): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()})
    assert outs[0] and outs[0] == outs[1]


def test_streams_at_patches_the_brisc_stream_under_bscal():
    """Images lowered with --bscal (the Blackhole default) carry the outer test as uops inside a B_SCAL block of
    BRISC's stream, not in the compute stream: a cached Small motorbike image lowered at n=100 refused -n 800 with
    "no site in the compute stream". The compute stream's own 100.0 immediates (turbulence clips) stay untouched."""
    import numpy as np
    from ttfluid.lower.image_dev import streams_at
    from ttfluid.resident.encode import B_END, B_SCAL, C_BIN, C_FILL, C_UN
    imm = int(np.float32(100).view(np.uint32))
    cap = lambda r: [C_FILL | r << 8, imm, C_BIN["sub"] | 2 << 8 | r << 16, C_UN["ltz"] | 2 << 8]
    c = np.array([7, C_FILL | 1 << 8, imm, C_BIN["min"], 7], np.uint32)
    b = np.array([B_SCAL, 4] + cap(3) + [B_SCAL, 4] + cap(1) + [B_END], np.uint32)
    c2, b2 = streams_at(c, b, {"n": 100, "bscal": 1}, 800)
    assert c2 is c
    assert np.nonzero(b2 != b)[0].tolist() == [9]
    assert b2[9] == np.float32(800).view(np.uint32)
    assert streams_at(c, b, {"n": 100, "bscal": 1}, 100) == (c, b)
    cc = np.array(cap(2) + [7], np.uint32)
    c3, b3 = streams_at(cc, b, {"n": 100, "bscal": 0}, 5)
    assert b3 is b and c3[1] == np.float32(5).view(np.uint32)

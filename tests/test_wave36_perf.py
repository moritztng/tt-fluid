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

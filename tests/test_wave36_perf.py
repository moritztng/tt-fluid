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

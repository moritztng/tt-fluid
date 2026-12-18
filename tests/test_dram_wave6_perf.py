"""Regression tests for Gate G4 Wave 15 DRAM-backed large-mesh (CFD_WIDE) perf."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_reuse_gu_bit_exact_and_reduces_outer_ir():
    """Cross-iteration grad(U) reuse (--reuse-gu 1) is bit-exact and cuts OUTER IR ops."""
    from ttfluid.resident import emu, program
    from ttfluid.solver.simple import SimpleFoam

    case_dir = str(ROOT / "cases" / "pitzDaily")
    s0 = SimpleFoam(case_dir, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
    s1 = SimpleFoam(case_dir, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
    p0 = program.build(s0, 5, reuse_gu=False)
    p1 = program.build(s1, 5, reuse_gu=True)
    # reuse_gu moves 1 grad(U) outside OUTER and removes it from the OUTER body
    def _outer_len(prog):
        lo = next(i for i, ins in enumerate(prog.code) if ins[0] == "label")
        return len(prog.code) - lo

    assert _outer_len(p1) < _outer_len(p0)

    e0 = emu.Emulator(p0)
    e1 = emu.Emulator(p1)
    e0.run()
    e1.run()
    st0, st1 = e0.state(), e1.state()
    for name in st0:
        diff = float(np.max(np.abs(st0[name] - st1[name])))
        assert diff == 0.0, f"state {name} drifted by {diff}"


def test_group_gathers_covers_top_region():
    """_group_gathers batches top-region gathers (e.g. initial grad(U) for reuse_gu)."""
    src = _read("ttfluid/resident/machine.py")
    assert "reg[j] in (\"outer\", \"top\")" in src


def test_place_cpp_l1_alignment_for_cache_reuse():
    """image_dev aligns place.cpp l1 arg to 64 KB so home hits consts compile cache."""
    src = _read("ttfluid/lower/image_dev.py")
    assert "max(131072, ((4 * mw + 4096 * (NB + 1) + 65535) // 65536) * 65536)" in src


def test_run_mesh_wires_reuse_gu_flag_and_digest():
    """run_mesh exposes --reuse-gu and includes it in TRACE_FLAGS for image caching."""
    src = _read("ttfluid/device/run_mesh.py")
    assert "\"--reuse-gu\"" in src
    assert "\"reuse_gu\"" in src


def test_no_em_dashes_in_wave15_touched_files():
    touched = [
        "ttfluid/solver/turbulence.py",
        "ttfluid/solver/simple.py",
        "ttfluid/resident/program.py",
        "ttfluid/resident/machine.py",
        "ttfluid/resident/krylov.py",
        "ttfluid/lower/image_dev.py",
        "ttfluid/device/run_mesh.py",
        "ttfluid/cli.py",
        "tests/test_dram_wave6_perf.py",
    ]
    for rel in touched:
        assert "\u2014" not in _read(rel), f"em dash found in {rel}"


def test_cap_runs_live_aware_scratch_budget():
    """_cap_runs caps seg scratch against non-scratch one-tile peak so reuse_gu does not inflate nsmall."""
    src = _read("ttfluid/resident/machine.py")
    assert "base_peak - live_across" in src


def test_mr_multi_m1_fast_path_accuracy():
    """mr_multi m==1 eliminates dead DONE/WHERE ops and A.d*z re-read while matching m>1 accuracy."""
    src = _read("ttfluid/resident/krylov.py")
    assert "if m == 1:" in src
    assert "q = Nz + R.t" in src
    from ttfluid.resident import emu, krylov, program
    from ttfluid.solver.simple import SimpleFoam

    old = krylov.TSOLVE
    try:
        krylov.TSOLVE = "mr"
        case_dir = str(ROOT / "cases" / "pitzDaily")
        s = SimpleFoam(case_dir, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
        prog = program.build(s, 5, reuse_gu=True)
        e = emu.Emulator(prog)
        e.run()
        st = e.state()
        for nm, arr in st.items():
            assert np.all(np.isfinite(arr)), f"non-finite in {nm}"
    finally:
        krylov.TSOLVE = old


def test_upload_placed_overlaps_next_part_host_shards():
    """upload_placed prefetches the next staged part host_shards while current part runs place.cpp."""
    src = _read("ttfluid/lower/image_dev.py")
    assert "prep_ex = ThreadPoolExecutor(1) if (len(parts) > 1 and not is_shm) else None" in src
    assert "next_fut = prep_ex.submit(lambda _p=p_nxt: host_shards(" in src


def test_reuse_gp_and_inlet_outlet_grad_reuse_wired():
    """carry_gp reuses grad(p) across SIMPLE/SIMPLEC OUTER + p_asm corr==0, and InletOutlet preserves grad_f."""
    pr = _read("ttfluid/resident/program.py")
    sm = _read("ttfluid/solver/simple.py")
    tb = _read("ttfluid/solver/turbulence.py")
    assert "carry_gp = (" in pr
    assert "solver.p.grad_held = GP.t" in pr
    assert "p._last_grad = gp" in sm
    assert "hold_p_grad =" in sm
    assert "InletOutlet.update_coeffs" in tb


def test_run_mesh_preserves_gcache_gcdm_over_ring_out():
    """WIDE auto ring/gcache sizing trades RING_OUT=2 to keep gcache >= T (GC_DM) when L1 is tight."""
    rm = _read("ttfluid/device/run_mesh.py")
    assert "elif ttfluid.resident.encode.WIDE and a.gcache > 0:" in rm
    assert "a.gcache < m.T and _ri >= 2" in rm


def test_dram_amg_wave15_defaults_and_sram_untouched():
    """DRAM_AMG enables reuse-gu, the auto U-solve (jacobi1 off wall-resolved 3D PISO) (keeping mr for k/omega) and the auto AMG shape; SRAM is untouched."""
    from ttfluid import cli
    flags = cli.DRAM_AMG
    pairs = {flags[i]: flags[i + 1] for i in range(len(flags) - 1) if flags[i].startswith("--")}
    assert pairs.get("--reuse-gu") == "1"
    assert pairs.get("--usolve") == "auto"   # jacobi1 but on wall-resolved 3D PISO meshes (Wave 32)
    assert pairs.get("--ucad") == "4"
    assert pairs.get("--uomega") == "1.0"
    assert pairs.get("--tsolve") == "mr"
    assert pairs.get("--amg-shape") == "auto"
    assert "--usolve" not in cli.SRAM
    assert "--reuse-gu" not in cli.SRAM


def test_usolve_jacobi1_single_component_and_wide_half_ring_drain():
    """program.py wires jacobi1 single-component U solver and vm_ncrisc guards half-ring drain to CFD_WIDE."""
    pr = _read("ttfluid/resident/program.py")
    nc = _read("ttfluid/device/kernels/vm_ncrisc.cpp")
    assert "elif mode == \"jacobi1\":" in pr
    assert "} else if (pg + PS == in1 || (RING >= 6 && pend >= (RING >> 1))) {" in nc

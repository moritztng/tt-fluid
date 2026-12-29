"""Regression tests for bugs found running unmodified OpenFOAM v2412 tutorials on Blackhole (Gate G3).

Covers:
1. --show-plan refuses unsupported cases (can-fail arm, rc=3) instead of bypassing validation.
2. Image.shared_of() records max_lane across all spaces (including face spaces) so --from-images SRAM
   runs never silently truncate face tiles in _auto_nfaces() / _auto_nrows().
3. --from-images does not flip _auto_jointred against cached SRAM images.
4. T=1 tabstream cases (50k..112k cells/chip, e.g. buoyantCavity 78,750 cells) force tiles=2 when tabstream
   is enabled without explicit --tiles.
5. 3D streamed interFoam (e.g. DTCHull 845k) selects VOF_3D_STREAMED (no lag, w=1.35) and monotone
   --tsolve jacobi --uomega 0.9 on dram-amg so k/omega and p_rgh stay bounded without dictionary edits.
6. PCI-ordered Aiclk sysfs mapping matches UMD logical device indices when /dev/tenstorrent/N probe
   order differs from PCI bus order.
"""
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ttfluid import cli
from ttfluid.device.amg_auto import LARGE_3D_STREAMED, VOF_3D_STREAMED, auto_amg_shape
from ttfluid.lower.image import Image

REPO = Path(__file__).resolve().parent.parent


def test_auto_amg_shape_vof_3d_streamed():
    """3D streamed interFoam <= 2M cells (DTCHull) uses VOF_3D_STREAMED without AMG lag."""
    spec, stack, lag, warm, chunk = auto_amg_shape("interFoam", False, True, 845_539)
    assert spec == VOF_3D_STREAMED
    assert (stack, lag, warm, chunk) == (True, 0, 0, 3)
    # 2D VOF (damBreak 1M) keeps its 2D AMLI cycle with lag
    spec2d, _, lag2d, warm2d, _ = auto_amg_shape("interFoam", True, True, 1_000_000)
    assert "ktype=amli" in spec2d and (lag2d, warm2d) == (20, 1)
    # > 2M 3D keeps LARGE_3D_STREAMED
    assert auto_amg_shape("interFoam", False, True, 8_660_000)[0] == LARGE_3D_STREAMED


def test_cli_dram_amg_interfoam_uses_monotone_jacobi(monkeypatch, tmp_path):
    """Unmodified dram-amg interFoam (DTCHull) gets --tsolve jacobi --uomega 0.9; user extra overrides."""
    monkeypatch.setattr(cli, "fast_polymesh_stats", lambda case: {"cells": 845_539})
    monkeypatch.setattr("ttfluid.solver.supported.application", lambda case: "interFoam")
    a = Namespace(cmd="run", chips=1, iterations=200, out="r.jsonl", arch="bh", profile="auto", write="", no_check=True)
    plan = cli.resolve_run_plan(a, [], tmp_path)
    flags = plan["runner_flags"]
    assert plan["profile"] == "dram-amg"
    assert flags[flags.index("--tsolve") + 1] == "jacobi"
    assert flags[flags.index("--uomega") + 1] == "0.9"
    assert flags.count("--tsolve") == 1
    assert flags.count("--uomega") == 1
    # Explicit user override wins
    plan_ov = cli.resolve_run_plan(a, ["--tsolve", "mr"], tmp_path)
    ov = plan_ov["runner_flags"]
    assert ov[ov.index("--tsolve") + 1] == "mr"
    assert ov.count("--tsolve") == 1


def test_image_shared_of_records_max_lane_across_all_spaces():
    """Image.shared_of() stores max_lane across cell AND face spaces so --from-images never truncates face tiles."""
    m = SimpleNamespace(
        T=1, ndram=0, hpages=1, cpages=0, ntiles=1, nhalo=1, red2=False, redm=True,
        lay=SimpleNamespace(lane={"cells": np.array([0, 111]), "faces": np.array([0, 340])}),
        maps=SimpleNamespace(hmax=16, plans=[{}]),
        prog=SimpleNamespace(outs=[], state=[]),
        prog_pre=SimpleNamespace(outs=[]),
    )
    E = SimpleNamespace(tab_stream=None, loop_pages=1, n_maxop=lambda: 8, sizes=lambda: {},
                        out_names=[], c=[], b=[], n=[])
    s = Image.shared_of(m, E, gtab={}, info={}, K=1, P=110, flags={}, L0=0)
    assert s["scalars"]["max_lane"] == 340


def test_run_mesh_source_guards_from_images_and_t1_tabstream():
    """Verify run_mesh.py preserves the --from-images jointred, max_lane, T=1 tabstream, and PCI Aiclk fixes."""
    src = (REPO / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "_auto_jointred = a.jointred is None and not a.from_images" in src
    assert 'IMG.s.get("max_lane")' in src
    assert "_tiles = (2 if (a.tabstream and not a.tiles) else a.tiles)" in src
    assert "by_pci.sort(key=lambda x: x[0])" in src


def test_pyproject_packages_all_device_kernels_and_headers():
    """Every file under ttfluid/device/kernels/ (including .h headers like vm_gather.h) is covered by package-data."""
    import fnmatch

    try:
        import tomllib
    except ModuleNotFoundError:   # Python 3.10: pytest itself depends on tomli there
        import tomli as tomllib

    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
    patterns = cfg["tool"]["setuptools"]["package-data"]["ttfluid.device"]
    kdir = REPO / "ttfluid" / "device" / "kernels"
    files = [f"kernels/{p.name}" for p in kdir.iterdir() if p.is_file()]
    assert files, "expected device kernel sources"
    missing = [f for f in files if not any(fnmatch.fnmatch(f, pat) for pat in patterns)]
    assert not missing, f"device kernel files omitted from pyproject.toml package-data: {missing}"


def test_cli_check_passes_write_flag(monkeypatch, tmp_path):
    """`ttfluid check CASE --write DIR` passes --write through to run_mesh alongside --emuonly."""
    monkeypatch.setattr(cli, "fast_polymesh_stats", lambda case: {"cells": 12_225})
    monkeypatch.setattr("ttfluid.solver.supported.application", lambda case: "simpleFoam")
    out_dir = tmp_path / "out_check"
    a = Namespace(cmd="check", chips=1, iterations=5, out="", arch="bh", profile="auto", write=str(out_dir))
    plan = cli.resolve_run_plan(a, [], tmp_path)
    flags = plan["runner_flags"]
    assert "--emuonly" in flags
    assert "--write" in flags and flags[flags.index("--write") + 1] == str(out_dir)


def test_smooth_jacobi_multi_early_exit_preserves_input():
    """smooth_jacobi_multi with all_done0 == 1 (r0n <= tol) must keep xs[k] intact instead of reading uninitialized SSA."""
    from ttfluid.resident import krylov
    from ttfluid.resident.emu import Emulator
    from ttfluid.resident.trace import Space, T, Tracer

    tr = Tracer(np.float32)
    n = 16
    cells = Space("cells", n)
    x0 = np.linspace(1.0, 4.0, n, dtype=np.float32)
    d = np.full(n, 2.0, dtype=np.float32)
    nbr = np.zeros((n, 1), dtype=np.int32)
    off = np.zeros((n, 1), dtype=np.float32)
    b0 = d * x0  # exact solution -> r0n == 0 -> all_done0 == 1 early exit

    def _const(arr):
        r = tr.reg(cells)
        tr.code.append(("const", r, arr))
        return T(tr, cells, np.array(r, object))

    xt = _const(x0)
    bt = _const(b0)
    dt = _const(d)
    offt = T(tr, cells, np.array([_const(off[:, 0]).c[()]], object))
    A = SimpleNamespace(d=dt, off=offt, nbr=nbr, rowsum=lambda o: _const(np.zeros(n, np.float32)))
    cfg = SimpleNamespace(tolerance=1e-6, relTol=0.1, minIter=0, maxIter=20)

    perf = krylov.smooth_jacobi_multi([A], [xt], [bt], cfg, omega=0.9, cad=4)
    prog = SimpleNamespace(
        code=tr.code, space=tr.space, dtype=tr.dtype, outs=[],
        state=[("x_out", xt.c), ("it", perf[0].iterations.c)],
    )
    emu = Emulator(prog)
    emu.run()
    st = emu.state()
    assert float(st["it"]) == 0.0
    np.testing.assert_allclose(st["x_out"], x0, rtol=0, atol=0)


def test_auto_amg_shape_buoyant_3d_streamed():
    """3D streamed buoyantSimpleFoam / buoyantPimpleFoam <= 2M cells uses VOF_3D_STREAMED without lag."""
    for app in ("buoyantSimpleFoam", "buoyantPimpleFoam"):
        spec, stack, lag, warm, chunk = auto_amg_shape(app, False, True, 1_004_500)
        assert spec == VOF_3D_STREAMED
        assert (stack, lag, warm, chunk) == (True, 0, 0, 3)
        # > 2M 3D keeps LARGE_3D_STREAMED
        assert auto_amg_shape(app, False, True, 3_000_000)[0] == LARGE_3D_STREAMED


def test_encode_tables_cache_invalidates_on_halo_dir_change():
    """_enc_tables_cache must miss when m.place() shrinks m.nhalo / m.halo_plan / m.hoff across L1 probes."""
    from ttfluid.resident.encode import Encoded

    plans = [
        {"receivers": {0: [1], 1: [0]}, "senders": {0: [1], 1: [0]},
         "send": {(0, 1): [0, 1], (1, 0): [0, 1]}, "recv_off": {(0, 1): 0, (1, 0): 0}},
        {"receivers": {0: [1], 1: [0]}, "senders": {0: [1], 1: [0]},
         "send": {(0, 1): [0], (1, 0): [0]}, "recv_off": {(0, 1): 0, (1, 0): 0}},
    ]
    maps = SimpleNamespace(tab=[], plans=plans, hmax=2, hmax_q=[2, 1])
    m = SimpleNamespace(
        maps=maps, mir=[], hrun=False, P=2,
        nhalo=3, halo_plan={0: 0, 1: 0, 2: 1}, hoff=[0, 2, 0], hwords=4, _place_gen=0,
    )

    def _run_tables():
        e = object.__new__(Encoded)
        e.m = m
        e.cores = np.array([0, 1], dtype=np.int64)
        e.workers = 1
        e._tab_stream_flag = True
        e._tables()
        return e

    e1 = _run_tables()
    h1 = int(e1.tab_halo[0])
    assert int(e1.tab[0][h1 - 1 - 0]) == (0 | (0 << 8))
    assert int(e1.tab[0][h1 - 1 - 1]) == (0 | (2 << 8))
    assert int(e1.tab[0][h1 - 1 - 2]) == (1 | (0 << 8))

    # Simulate m.place() shrinking plan-0 halo slots from 2 to 1 (hwords 4 -> 2, slot 1 moves to plan 1).
    m.nhalo = 2
    m.halo_plan = {0: 0, 1: 1}
    m.hoff = [0, 0]
    m.hwords = 2
    m._place_gen = 1

    e2 = _run_tables()
    h2 = int(e2.tab_halo[0])
    assert e2.tab is not e1.tab
    assert int(e2.tab[0][h2 - 1 - 0]) == (0 | (0 << 8))
    assert int(e2.tab[0][h2 - 1 - 1]) == (1 | (0 << 8))




def test_run_checks_only_the_first_iterations_against_the_emulator(monkeypatch, tmp_path):
    """A default `ttfluid run` emulates CHECK_ROWS iterations (not the whole run, 297 s on pitzDaily -n 300);
    --no-check skips the emulator; the lowering cache key ignores --emu-rows; the summary shows the check."""
    from ttfluid.lower.run_cache import lowering_flags
    monkeypatch.setattr(cli, "fast_polymesh_stats", lambda case: {"cells": 12_225})
    monkeypatch.setattr("ttfluid.solver.supported.application", lambda case: "simpleFoam")
    a = Namespace(cmd="run", chips=1, iterations=300, out="", arch="bh", profile="auto", write="")
    flags = cli.resolve_run_plan(a, [], tmp_path)["runner_flags"]
    assert flags[flags.index("--emu-rows") + 1] == str(cli.CHECK_ROWS) and "--noemu" not in flags
    a.no_check = True
    nc = cli.resolve_run_plan(a, [], tmp_path)["runner_flags"]
    assert "--noemu" in nc and "--emu-rows" not in nc
    assert lowering_flags(flags) == lowering_flags(nc)
    ve = {"rows": [3, 300], "worst_rel": 0.026, "its_equal": True, "state": None}
    parsed = cli._parse_runner_stdout(json.dumps({"rows": 300, "last": {}, "vs_emu": ve}))
    assert parsed["vs_emu"] == ve
    text = cli._format_human_run_summary("run", tmp_path, 300, parsed, 1.0, cli.EXIT_OK, None, None)
    assert "check: first 3 iterations vs the CPU emulator" in text
    src = (REPO / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "me.run(max_outer=a.emu_rows or None)" in src and "if len(eh) == len(rows) else None" in src


def test_vm_compute_services_gather_mailboxes_under_dest_backpressure():
    """UNPACK and MATH must service TMB/DMB when PACK stalls on cb_out behind B_HALO -> N_GATHER -> N_HALO."""
    src = (REPO / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text()
    assert "void cfd_uwait_ctx(" in src and "semaphore::UNPACK_SYNC" in src
    assert "void cfd_uwait_tok(" in src and "semaphore_read(semaphore::UNPACK_MATH_DONE) == 0" in src
    assert "void cfd_mwait_dest(" in src and "semaphore::MATH_PACK" in src
    assert "UWAIT_CTX();" in src
    assert "UWAIT_TOK(op, pc);" in src
    body = src.split("void kernel_main()", 1)[1].split("switch (op)", 1)[1]
    assert "tile_regs_acquire()" not in body, "use CFD_ACQ() in kernel_main so MATH services DMB when dest is full"


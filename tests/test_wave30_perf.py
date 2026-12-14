"""Wave 30: `--amg-shape auto` gives a wall-resolved 3D PISO/PIMPLE mesh the chip-wide pressure cycle.

The core-local PISO cycle stalls the final pressure corrector of HPC conicalDiffuser 3M LES at maxIter and misses the
OpenFOAM pressure drop by 14 %; uniform meshes (cavity3D) keep the PISO cycle bit for bit."""
import numpy as np

from ttfluid.device.amg_auto import ANISO, CHIP_WIDE_3D, PISO, auto_amg_shape, face_anisotropy


def _grid(nx, ny, nz, dz):
    """Internal faces of an nx*ny*nz hex grid with spacing (1, 1, dz): owner, neighbour, |Sf|, 1/|d|."""
    idx = np.arange(nx * ny * nz).reshape(nz, ny, nx)
    own, nei, mag, dc = [], [], [], []
    for ax, (area, h) in enumerate(((dz, 1.0), (dz, 1.0), (1.0, dz))):
        a, b = (idx[:, :, :-1], idx[:, :, 1:]) if ax == 0 else (idx[:, :-1, :], idx[:, 1:, :]) if ax == 1 else (idx[:-1], idx[1:])
        own.append(a.ravel()); nei.append(b.ravel())
        mag.append(np.full(a.size, area)); dc.append(np.full(a.size, 1.0 / h))
    return np.concatenate(own), np.concatenate(nei), np.concatenate(mag), np.concatenate(dc)


def test_face_anisotropy_uniform_is_one_and_stretched_grows():
    assert face_anisotropy(*_grid(4, 4, 4, 1.0)) == 1.0
    assert face_anisotropy(*_grid(4, 4, 4, 0.01)) > ANISO   # boundary-layer cells: |Sf|/|d| 0.01 vs 100


def test_anisotropic_piso_takes_chip_wide_cycle():
    for app in PISO:
        spec, stack, lag, warm, chunk = auto_amg_shape(app, False, True, 2_928_128, aniso=528.0)
        assert (spec, stack, lag, warm, chunk) == (CHIP_WIDE_3D, True, 0, 0, None)
        assert "part=chip" in spec


def test_uniform_piso_and_other_solvers_unchanged():
    assert auto_amg_shape("pimpleFoam", False, True, 8_000_000) == auto_amg_shape("pimpleFoam", False, True, 8_000_000, aniso=1.0)
    assert auto_amg_shape("pimpleFoam", False, True, 8_000_000)[0].startswith("agg=3,")
    for app in ("simpleFoam", "rhoSimpleFoam", "interFoam", "rhoPimpleFoam"):
        assert auto_amg_shape(app, False, True, 2_928_128, aniso=528.0) == auto_amg_shape(app, False, True, 2_928_128)
    assert auto_amg_shape("pimpleFoam", True, True, 1_000_000, aniso=528.0) == auto_amg_shape("pimpleFoam", True, True, 1_000_000)


def test_chip_wide_amg_turns_the_hoist_default_off():
    """BH --hoist 1 (the tabstream default) with a part=chip AMG shape never finishes on the device (cd3m_les: 14 halo
    slots instead of 13, cores busy at full clock past 10 min for a 25 s run). The default goes off for those shapes,
    an explicit --hoist is kept, and a --load takes the value the --save resolved."""
    from pathlib import Path
    rm = (Path(__file__).resolve().parent.parent / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert "_auto_hoist = a.hoist is None" in rm
    assert 'if _auto_hoist and a.hoist and (_vshape or {}).get("part") == "chip":' in rm
    assert 'a.hoist = LOWER["hoist"] = 0' in rm
    assert 'if _auto_hoist and saved["hoist"] != a.hoist:' in rm
    assert rm.index('a.hoist = LOWER["hoist"] = 0') < rm.index("prog = build(s, a.n, phase=2 if a.phase_levels")
    assert "part=chip" in CHIP_WIDE_3D


def test_chip_wide_amg_turns_the_tabdense_default_off():
    """BH --tabdense 250 (the tabstream default) under a part=chip AMG shape leaves p at its start state on the device
    (cd3m_les: p moves 0.12 from 0/ in 10 steps vs 7.7 with --tabdense 0). The default goes off for those shapes before
    the build, an explicit --tabdense is kept, and a --load adopts the lowering's choice."""
    from pathlib import Path
    rm = (Path(__file__).resolve().parent.parent / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert "_auto_tabdense = a.tabdense is None and not a.from_images" in rm
    off = 'if _auto_tabdense and a.tabdense and (_vshape or {}).get("part") == "chip":'
    assert off in rm and rm.index(off) < rm.index("prog = build(s, a.n, phase=2 if a.phase_levels")
    assert rm.index("_auto_tabdense = a.tabdense is None") < rm.index('LOWER["tabdense"] = a.tabdense') < rm.index(off)
    assert 'if _auto_tabdense and "tabdense" in LOWER and not saved.get("tabdense"):' in rm

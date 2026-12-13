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

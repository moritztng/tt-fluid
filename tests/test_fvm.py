"""ttfluid.solver.fvm's implicit operators on pitzDaily, each against fluxes computed here from the mesh geometry in
float64, plus the corrected laplacian's own conservation. The SIMPLEC tests see fvm only blurred through a whole
iteration; these name the operator, the face or the patch that went wrong."""
import numpy as np
import pytest

from ttfluid.solver import fvm
from ttfluid.solver.simple import SimpleFoam


@pytest.fixture
def state(pitz):
    s = SimpleFoam(pitz, turbulence=False, log=lambda *a, **k: None)
    s.iterate()   # a non-uniform p and phi
    return s


def residual(M):
    """A psi - b with the boundary coefficients: the net outward flux of each cell for a conservative operator."""
    diag, src = M.residual_parts(0)
    return M.amul(M.psi.internal, diag) - src


def net(mesh, fi, fb):
    """Net outward flux per cell from internal-face fluxes fi (owner to neighbour) and patch fluxes fb."""
    o, n = mesh.owner[:mesh.nInternalFaces], mesh.neighbour
    r = np.zeros(mesh.nCells)
    np.add.at(r, o, fi)
    np.subtract.at(r, n, fi)
    for P, f in fb:
        np.add.at(r, P.faceCells, f)
    return r


def relerr(x, ref):
    return np.abs(x - ref).max() / np.abs(ref).max()


def ones(p):
    return np.ones(p.mesh.nInternalFaces), {k: np.ones(b.patch.size) for k, b in p.bc.items()}


def test_laplacian_linear_field(state):
    """Orthogonal laplacian of a linear field: face flux |Sf| (a.d) / |d|, outlet (fixedValue) |Sf| a.(Cf-C) / n.(Cf-C)."""
    p, m, a = state.p, state.p.mesh, np.array([0.3, -0.7, 0.0])
    p.internal[:] = m.C @ a
    out = p.bc["outlet"].patch
    p.bc["outlet"].value[:] = out.Cf @ a
    d = m.C[m.neighbour] - m.C[m.owner[:m.nInternalFaces]]
    fi = m.magSf[:m.nInternalFaces] * (d @ a) / np.linalg.norm(d, axis=1)
    db = out.Cf - m.C[out.faceCells]
    fb = out.magSf * (db @ a) / (db * out.Sf / out.magSf[:, None]).sum(1)
    assert relerr(residual(fvm.laplacian(*ones(p), p, limit="orthogonal")), net(m, fi, [(out, fb)])) < 1e-12


@pytest.mark.parametrize("scheme", ["upwind", "linear", ("limitedLinear", 1.0)])
def test_div_uniform_field(state, scheme):
    """Convection of psi = 1 by any face flux phi (not divergence-free): every scheme gives each cell its net
    outward phi."""
    p, m, rng = state.p, state.p.mesh, np.random.default_rng(1)
    p.internal[:] = 1.0
    p.bc["outlet"].value[:] = 1.0
    phi_i = rng.standard_normal(m.nInternalFaces)
    phi_b = {k: rng.standard_normal(b.patch.size) for k, b in p.bc.items()}
    ref = net(m, phi_i, [(b.patch, phi_b[k]) for k, b in p.bc.items()])
    assert relerr(residual(fvm.div(phi_i, phi_b, p, scheme, bounded=False)), ref) < 1e-12


@pytest.mark.parametrize("limit", [None, 0.5])
def test_corrected_laplacian_conservative(state, limit):
    """The non-orthogonal correction is in the source and in FvMatrix.flux alike, so the pressure flux stays
    conservative: A psi - b equals the net outward flux the matrix reports."""
    p, rng = state.p, np.random.default_rng(0)
    gamma_f = 1 + rng.random(p.mesh.nInternalFaces)
    gamma_b = {k: 1 + rng.random(b.patch.size) for k, b in p.bc.items()}
    M = fvm.laplacian(gamma_f, gamma_b, p, limit=limit)
    f, fb = M.flux()
    assert relerr(residual(M), net(p.mesh, f, [(b.patch, fb[k]) for k, b in p.bc.items()])) < 1e-12

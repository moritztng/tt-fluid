"""Lattice layouts (resident.lattice): every core's cells land on distinct lanes, and a lattice step is one fixed lane
offset on every core. Read on cavity, a real blockMesh case, so a regression in the face walk or the lane formula fails
here before it scrambles a device gather."""
import numpy as np
import pytest

from tests.conftest import ROOT
from ttfluid.solver.mesh import Mesh
from ttfluid.resident.lattice import box_order, grid_lanes, lattice_coords, lattice_lanes, pieces, row_lanes, strip_owner


@pytest.fixture(scope="module")
def cav():
    m = Mesh(ROOT / "cases" / "cavity")
    return m, lattice_coords(m)


def _distinct(own, lane):
    key = own.astype(np.int64) * (1 << 40) + lane
    assert len(np.unique(key)) == len(key), "two cells of one core share a lane"


def test_coords_are_the_block_grid(cav):
    m, X = cav
    assert X is not None and len(np.unique(X, axis=0)) == m.nCells
    nI = m.nInternalFaces
    assert (np.abs(X[m.neighbour] - X[m.owner[:nI]]).sum(1) == 1).all(), "a face joins cells one lattice step apart"


@pytest.mark.parametrize("P", [4, 8, 16])
def test_lattice_and_grid_lanes(cav, P):
    m, X = cav
    nI = m.nInternalFaces
    o, n = m.owner[:nI], m.neighbour
    own, lane, (w, H, D) = lattice_lanes(X, P)
    _distinct(own, lane)
    assert lane.max() < 4 * w * H * D
    same = (own[o] == own[n]) & (X[n, 1] - X[o, 1] == 1)        # a +y step on one core is 4w lanes everywhere
    assert same.any() and (lane[n][same] - lane[o][same] == 4 * w).all()
    gown, glane, box, _ = grid_lanes(X, P, o, n)
    _distinct(gown, glane)
    assert np.bincount(gown, minlength=P).min() > 0


def test_row_lanes(cav):
    m, X = cav
    own = strip_owner(X, 8, 2)
    assert np.ptp(np.bincount(own, minlength=8)) <= 1
    _distinct(own, row_lanes(X, own, 8))


def test_pieces_recover_the_lattice(cav):
    m, X = cav
    nI = m.nInternalFaces
    o, n = m.owner[:nI], m.neighbour
    N = len(m.owner)                                         # every face, boundary too: a regular cell has six
    S = m.allSf
    d = np.argmax(np.abs(S), 1)
    s = (S[np.arange(N), d] > 0).astype(np.int64)            # owner's outward normal sign along that axis
    row = np.concatenate([m.owner, n])
    oth = np.concatenate([np.r_[n, np.zeros(N - nI, n.dtype)], o])
    loc = np.r_[np.arange(N) < nI, np.ones(nI, bool)]
    dc = np.concatenate([2 * d + s, 2 * d[:nI] + 1 - s[:nI]])
    fc = np.bincount(row, minlength=m.nCells)
    reg, comp, xyz, size, dims, good = pieces(m.nCells, row, oth, loc, dc, fc)
    inner = reg.sum()
    assert inner > 0 and good[loc & reg[row] & reg[oth]].all() and size.max() == m.nCells
    pos = box_order(comp, xyz, size, np.arange(m.nCells))
    assert np.array_equal(np.sort(pos), np.arange(m.nCells))

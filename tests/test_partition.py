"""The chip-level cut of a mesh: the strips of a line of chips share faces with their neighbours only."""
import numpy as np

from ttfluid.resident import chipplan
from ttfluid.resident.machine import rcb


def _line(n, extra=()):
    """n cells in a row, each sharing a face with the next, plus extra (cell, cell) faces."""
    xyz = np.stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)], 1)
    fo = np.array(list(range(n - 1)) + [a for a, _ in extra])
    fn = np.array(list(range(1, n)) + [b for _, b in extra])
    return xyz, (fo, fn)


def test_strips_touch_only_their_neighbours():
    # cell 5 (strip 0) shares a face with cell 25 (strip 2): a coarse cell beside a strip thinner than itself
    xyz, faces = _line(80, extra=[(5, 25)])
    chip = rcb(xyz, 8, chips=8, faces=faces)   # one core per chip: the part is the chip
    assert np.abs(chip[faces[0]] - chip[faces[1]]).max() == 1
    assert chip[5] == 1 and np.bincount(chip, minlength=8).min() >= 9
    for R, C in ((1, 8), (2, 4)):   # a line of chips, and a Galaxy tray's 2x4 ladder
        chipplan.place_blocks(chipplan.chip_adjacency(chip, faces[0], faces[1], 8), 8, R, C)


def test_strips_are_the_equal_cut_when_no_face_reaches_across():
    xyz, faces = _line(80)
    assert np.array_equal(rcb(xyz, 8, chips=8, faces=faces), np.arange(80) // 10)


def _wedge(nx=48, h0=12):
    """A lattice whose columns grow taller along x (column i has h0 + i // 2 cells): the middle of a strip of
    columns sits higher in the next strip, so equal cuts of neighbouring strips do not meet."""
    ids = {(i, j): k for k, (i, j) in enumerate((i, j) for i in range(nx) for j in range(h0 + i // 2))}
    xyz = np.array([(i, j, 0.0) for i, j in ids], float)
    f = [(k, ids[q]) for (i, j), k in ids.items() for q in ((i + 1, j), (i, j + 1)) if q in ids]
    return xyz, (np.array([a for a, _ in f]), np.array([b for _, b in f]))


def test_grid_blocks_touch_only_the_blocks_beside_them():
    from ttfluid.resident.machine import _strips
    R, C = 4, 8
    xyz, faces = _wedge()
    chip = rcb(xyz, R * C, chips=(R, C), faces=faces)   # one core per chip
    hops = lambda chip: np.abs(chip[faces[0]] // C - chip[faces[1]] // C) + np.abs(chip[faces[0]] % C - chip[faces[1]] % C)
    assert hops(chip).max() == 1
    n = np.bincount(chip, minlength=R * C)
    assert n.min() > 0.8 * n.mean() and n.max() < 1.2 * n.mean(), n
    assert list(chipplan.place_blocks(chipplan.chip_adjacency(chip, faces[0], faces[1], R * C), R * C, R, C)) == list(range(R * C))
    # the same cuts without the moves: blocks meet diagonally, and the placement refuses them
    col = _strips(xyz[:, 0], C)
    raw = _strips(xyz[:, 1], R, part=col) * C + col
    assert hops(raw).max() == 2
    try:
        chipplan.place_blocks(chipplan.chip_adjacency(raw, faces[0], faces[1], R * C), R * C, R, C)
    except AssertionError:
        return
    raise AssertionError("diagonal blocks were placed")

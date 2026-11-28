"""A state .npz moved to another ELL slot order, for run_mesh --state-in on images lowered in that order.

    state_order.py CASE IN.npz OUT.npz --to {face,dir}

A state holds phi per cell and ELL slot, and the slot of a face depends on the order the images were lowered in:
--order box and boxu (and --layout lattice) sort a cell's faces by direction ("dir"), every other lowering by face
index ("face"). A state names its order in `ell_order` (none: "face"), and run_mesh refuses one that is not the
images'. Every other array is per cell or per patch face and is copied as it is.
"""
import argparse

import numpy as np

from ttfluid.solver.ell import Ell
from ttfluid.solver.simple import case_mesh


def slot_perm(mesh, src, dst):
    """(nCells, S) int8: slot s of a row in order dst is slot perm[row, s] in order src (padding onto padding)."""
    fs, fd = (Ell(mesh, np.float32, o).face for o in (src, dst))
    a, b = (np.argsort(f, axis=1, kind="stable").astype(np.int8) for f in (fs, fd))
    assert np.array_equal(np.take_along_axis(fs, a, 1), np.take_along_axis(fd, b, 1)), "the two orders hold other faces"
    perm = np.empty_like(a)
    np.put_along_axis(perm, b, a, 1)
    return perm


def reorder(state, mesh, dst):
    """state (name -> array) with phi in slot order dst and the tag set."""
    src = str(state.get("ell_order", "face"))
    out = {k: v for k, v in state.items() if k != "ell_order"}
    if src != dst:
        out["phi"] = np.take_along_axis(np.asarray(state["phi"]), slot_perm(mesh, src, dst), 1)
    out["ell_order"] = np.array(dst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--to", required=True, choices=("face", "dir"))
    a = ap.parse_args()
    with np.load(a.inp) as z:
        state = {k: z[k] for k in z.files if k != "hist"}
    np.savez(a.out, **reorder(state, case_mesh(a.case), a.to))


if __name__ == "__main__":
    main()

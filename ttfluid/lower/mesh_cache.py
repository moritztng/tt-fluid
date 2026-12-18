"""The mesh-only part of building a solver, kept between lowerings: the parsed polyMesh with its geometry, and the wall
distance. Both depend on constant/polyMesh alone (the wall distance also on which patches are walls), so a case that
changes only values (a 0/ field, a dictionary) reads them back instead of parsing and sweeping the mesh again. The
host operators' ELL layout (solver/ell.py Ell: slots, per-slot geometry) is mesh-only too and kept the same way. On
HPC_motorbike Small that is most of the 84 s a SimpleFoam takes to open the case, ~80 % of it the wall distance.

    with mesh_cache.cached(Cache(root)):
        s = SimpleFoam(case, ...)          # simple.Mesh and turbulence.WallDistance come from the cache

A hit is the stored objects, arrays mapped copy-on-write (lower/cache.py), so the solver gets the same values a fresh
parse gives (tests/test_prep_cache.py).
"""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ttfluid.lower import cache as lcache
from ttfluid.resident import program
from ttfluid.solver import ops, simple, turbulence

FULL_ROWS = ("slot_dself",)   # solver/ell.py vectors kept for every row (linearUpwind and cellLimited read them)
SOURCE = ["ttfluid.solver.mesh", "ttfluid.solver.foamio", "ttfluid.solver.turbulence", "ttfluid.solver.ell"]


def polymesh_digest(case):
    return lcache.tree_digest((Path(case) / "constant" / "polyMesh").resolve())


@contextmanager
def cached(cache):
    """simple.Mesh, turbulence.WallDistance and the host operators' ELL layout (ops.Ell) served from `cache` while inside."""
    Mesh, WallDistance, Ell, amg_setup = simple.Mesh, turbulence.WallDistance, ops.Ell, program.amg_setup
    amg_src = lcache.source_digest(["ttfluid.resident.amg", "ttfluid.resident.program"])
    src = lcache.source_digest(SOURCE)

    def mesh(case, boundary_only=False):
        if boundary_only:
            return Mesh(case, boundary_only=True)
        key = dict(polyMesh=polymesh_digest(case), source=src)
        m = cache.get("mesh", key, lambda: Mesh(case))
        m.case = str(case)
        m._prep_key = key["polyMesh"]
        return m

    def wall_distance(m, tol=0.01):
        key = getattr(m, "_prep_key", None)
        if key is None or m.points is None:   # a mesh this cache did not read, or one whose points were dropped
            return WallDistance(m, tol)
        patches = [(p.name, p.type, int(p.start), int(p.size)) for p in m.patches]

        def build():   # its attributes, without the mesh it was swept on (the class is patched while inside)
            return {k: v for k, v in vars(WallDistance(m, tol)).items() if k != "mesh"}
        wd = object.__new__(WallDistance)
        vars(wd).update(cache.get("walldist", dict(polyMesh=key, patches=patches, tol=tol, source=src), build), mesh=m)
        return wd

    def ell(m, dtype=np.float64, order="face"):
        key = getattr(m, "_prep_key", None)
        if key is None or m.points is None:
            return Ell(m, dtype, order)
        patches = [(p.name, p.type, int(p.start), int(p.size)) for p in m.patches]

        def build():   # as wall_distance: the layout's attributes without the mesh, and the per-slot vectors the host
            e = Ell(m, dtype, order)   # operators ask for block by block, for every row at once (row-local: same bits)
            full = {name: getattr(Ell, name).__wrapped__(e, slice(0, e.nCells)) for name in FULL_ROWS}
            return dict({k: v for k, v in vars(e).items() if k not in ("mesh", "_rows_memo")}, _rows_full=full)
        e = object.__new__(Ell)
        k = dict(polyMesh=key, patches=patches, cyclic=len(getattr(m, "cyclic", [])), dtype=np.dtype(dtype).str,
                 order=order, source=src)
        vars(e).update(cache.get("ell", k, build), mesh=m)
        return e

    def amg(o, owner, log=print, kind="pairwise", shape=None, chip_cores=None, depth=None):
        """The pressure multigrid's levels, keyed on everything program.amg_setup reads: the face graph (cnbr, which
        slots are internal), its |Sf| deltaCoeffs weights (the mesh's alone), the cores' partition and the shape."""
        e = o.e
        k = dict(inputs=[lcache.array_digest(np.ascontiguousarray(x)) for x in (o.cnbr, e.internal, e.magSf, e.dc, owner)],
                 kind=kind, shape=shape, chip_cores=chip_cores, depth=depth, source=amg_src)
        levels = cache.get("amg", k, lambda: amg_setup(o, owner, log, kind, shape, chip_cores, depth))
        log(f"amg: levels {[e.nCells] + [L.nc for L in levels]} (mesh cache)")
        return levels

    simple.Mesh, turbulence.WallDistance, ops.Ell, program.amg_setup = mesh, wall_distance, ell, amg
    try:
        yield
    finally:
        simple.Mesh, turbulence.WallDistance, ops.Ell, program.amg_setup = Mesh, WallDistance, Ell, amg_setup

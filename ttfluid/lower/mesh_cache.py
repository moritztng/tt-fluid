"""The mesh-only part of building a solver, kept between lowerings: the parsed polyMesh with its geometry, and the wall
distance. Both depend on constant/polyMesh alone (the wall distance also on which patches are walls), so a case that
changes only values (a 0/ field, a dictionary) reads them back instead of parsing and sweeping the mesh again. On
HPC_motorbike Small that is most of the 84 s a SimpleFoam takes to open the case, ~80 % of it the wall distance.

    with mesh_cache.cached(Cache(root)):
        s = SimpleFoam(case, ...)          # simple.Mesh and turbulence.WallDistance come from the cache

A hit is the stored objects, arrays mapped copy-on-write (lower/cache.py), so the solver gets the same values a fresh
parse gives (tests/test_prep_cache.py).
"""
from contextlib import contextmanager
from pathlib import Path

from ttfluid.lower import cache as lcache
from ttfluid.solver import simple, turbulence

SOURCE = ["ttfluid.solver.mesh", "ttfluid.solver.foamio", "ttfluid.solver.turbulence"]


def polymesh_digest(case):
    return lcache.tree_digest((Path(case) / "constant" / "polyMesh").resolve())


@contextmanager
def cached(cache):
    """simple.Mesh and turbulence.WallDistance served from `cache` while inside."""
    Mesh, WallDistance = simple.Mesh, turbulence.WallDistance
    src = lcache.source_digest(SOURCE)

    def mesh(case):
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

    simple.Mesh, turbulence.WallDistance = mesh, wall_distance
    try:
        yield
    finally:
        simple.Mesh, turbulence.WallDistance = Mesh, WallDistance

"""fvOptions explicitPorositySource: DarcyForchheimer and fixedCoeff porous zones (OpenFOAM porosityModels).

In a zone's cells the momentum equation gains the resistance Cd . U, with the tensor

  DarcyForchheimer   Cd = nu D + |U| F     D = d, F = f / 2
  fixedCoeff         Cd = alpha + |U| beta

both given by their three principal values in the zone's coordinateSystem. OpenFOAM takes tr(Cd) into the matrix
diagonal and the rest to the source (DarcyForchheimerTemplates.C apply), before the equation is relaxed:

  diag += V tr(Cd)        source -= V (Cd - I tr(Cd)) . U

Cd is linear in |U|, so a case is four host constants: `diag0 + diag1 |U|` and the 3x3 `off0 + off1 |U|` per cell,
all zero outside the zones. The device program gains elementwise terms only."""
from pathlib import Path

import numpy as np

from . import foamio
from .mrf import cell_zones

FILES = ("system/fvOptions", "constant/fvOptions")


def _vec(v):
    """The last parenthesised triple of an entry: `d d [0 -2 0 0 0 0 0] (5e7 -1000 -1000)` and `(5e7 -1000 -1000)`."""
    t = [str(x) for x in v]
    i = len(t) - 1 - t[::-1].index("(")
    return np.array([float(x) for x in t[i + 1:t.index(")", i)]])


def _resistance(v):
    """porosityModel::adjustNegativeResistance: a negative entry is that multiple of the largest one."""
    v = _vec(v)
    if v.max() < 0:
        raise ValueError(f"porosity coefficients {v}: all negative")
    return np.where(v < 0, -v * v.max(), v)


def _rotation(cs):
    """Local-to-global rotation of a cartesian coordinateSystem given by e1 with e2 or e3
    (coordinateRotations::axes: the first axis of the pair e1 e2 or e3 e1 is kept, the second is made
    orthogonal to it)."""
    known = {"origin", "e1", "e2", "e3", "type", "rotation"}
    rot = cs.get("rotation", cs)
    axes = [k for k in ("e1", "e2", "e3") if k in rot]
    if set(cs) - known or (rot is not cs and set(rot) - {"type", "e1", "e2", "e3"}) or len(axes) != 2:
        raise NotImplementedError(f"porosity coordinateSystem {sorted(cs)}: only origin and two of e1, e2, e3")
    if tuple(axes) == ("e2", "e3"):      # the pair no graded case has
        raise NotImplementedError("porosity coordinateSystem given by e2 and e3: only e1 with e2 or e3")
    first, second = {("e1", "e2"): ("e1", "e2"), ("e1", "e3"): ("e3", "e1")}[tuple(axes)]
    a, b = _vec(rot[first]), _vec(rot[second])
    a = a / np.sqrt(a @ a)
    b = b - (b @ a) * a
    b = b / np.sqrt(b @ b)
    cols = {"e1": (a, b, np.cross(a, b)), "e3": (b, np.cross(a, b), a)}[first]
    return np.stack(cols, axis=1)


def sources(case_path):
    """[(name, type, coeffs)] of every active fvOption of a case."""
    out = []
    for f in FILES:
        p = Path(case_path) / f
        if not p.exists():
            continue
        for name, d in foamio.read_dict(p).items():
            if isinstance(d, dict) and "type" in d and d.get("active", ["yes"])[0] not in ("no", "false", "off"):
                out.append((name, d["type"][0], d.get(d["type"][0] + "Coeffs", d)))
    return out


class Porosity:
    """All explicitPorositySource zones of a case; `active` is False when there are none."""

    def __init__(self, case_path, mesh, nu):
        n = mesh.nCells
        self.diag0, self.diag1 = np.zeros(n), np.zeros(n)
        self.off0, self.off1 = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
        self.active = False
        zones = None
        for name, kind, c in sources(case_path):
            if kind != "explicitPorositySource":
                continue
            model = c["type"][0]
            if model not in ("DarcyForchheimer", "fixedCoeff"):
                raise NotImplementedError(f"{name}: porosity model {model}")
            if c.get("selectionMode", ["cellZone"])[0] != "cellZone":
                raise NotImplementedError(f"{name}: selectionMode {c['selectionMode'][0]}")
            zones = cell_zones(Path(case_path) / "constant/polyMesh") if zones is None else zones
            zone = c["cellZone"][0]
            if zone not in zones:
                raise ValueError(f"{name}: cellZone {zone} is not in constant/polyMesh/cellZones")
            m = c.get(model + "Coeffs", c)
            R = _rotation(m["coordinateSystem"])
            if model == "DarcyForchheimer":
                # nu None: a compressible solver, which weighs d by its mu field and f by rho |U| at assembly
                c0, c1 = (1.0 if nu is None else nu) * _resistance(m["d"]), 0.5 * _resistance(m["f"])
            else:
                if nu is None:
                    raise NotImplementedError(f"{name}: porosity model fixedCoeff in a compressible solver")
                c0, c1 = _resistance(m["alpha"]), _resistance(m["beta"])
            cells = zones[zone]
            V = mesh.V[cells, None, None]
            for cd, diag, off in ((c0, self.diag0, self.off0), (c1, self.diag1, self.off1)):
                T = R @ np.diag(cd) @ R.T
                diag[cells] += mesh.V[cells] * np.trace(T)
                off[cells] += V * (T - np.eye(3) * np.trace(T))
            self.active = True

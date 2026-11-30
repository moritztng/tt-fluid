"""constant/MRFProperties: multiple reference frame zones (OpenFOAM MRFZone).

In a zone's cells the momentum equation gains the Coriolis term Omega x U and the flux is the one relative to the
rotating frame. Per zone the faces fall into three sets (MRFZone::setMRFFaces):

  internal   faces with a cell of the zone on either side      phi -= (Omega x (Cf - origin)) . Sf
  included   wall faces of zone cells, moving with the frame   phi = 0 and U = Omega x (Cf - origin)
  excluded   nonRotatingPatches and coupled patches             phi -= (Omega x (Cf - origin)) . Sf

Everything here is a host constant of the mesh: the solver multiplies phi by `keep`, subtracts `flux`, and adds
`cells * (Omega x U)` to the momentum balance, so the device program only sees three more constants."""
import re
from pathlib import Path

import numpy as np

from . import foamio


def cell_zones(polymesh):
    """{name: cell labels} of constant/polyMesh/cellZones (ascii)."""
    try:
        raw = foamio.raw_bytes(Path(polymesh) / "cellZones")
    except FileNotFoundError:
        return {}
    if b"format      binary" in raw.split(b"}", 1)[0]:
        raise NotImplementedError("binary cellZones")
    out = {}
    for m in re.finditer(rb"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*", raw):
        out[m.group(1).decode()] = foamio._list_after(raw, m.end(), False, np.int32, 1)[0].astype(np.int64)
    return out


def _vec(v):
    return np.array([float(x) for x in v if x not in ("(", ")")])


def _scalar(v):
    t = [x for x in (v if isinstance(v, list) else [v]) if x not in ("constant",)]
    if len(t) != 1:
        raise NotImplementedError(f"MRF omega {v}: only a constant")
    return float(t[0])


class MRF:
    """All active zones of a case. `omega[c]` is the cell's rotation vector (zero outside every zone), `flux_i`/`flux_b`
    the frame's flux through each face, `keep_i`/`keep_b` zero on the faces whose flux is set to zero, `wall` the
    velocity of the included wall faces per patch."""

    def __init__(self, case_path, mesh):
        m = mesh
        d = foamio.read_dict(Path(case_path) / "constant/MRFProperties")
        zones = cell_zones(Path(case_path) / "constant/polyMesh")
        nI = m.nInternalFaces
        self.omega = np.zeros((m.nCells, 3))
        self.flux_i, self.keep_i = np.zeros(nI), np.ones(nI)
        self.flux_b = {p.name: np.zeros(p.size) for p in m.patches}
        self.keep_b = {p.name: np.ones(p.size) for p in m.patches}
        self.wall = {}
        self.active = False
        for name, z in d.items():
            if not isinstance(z, dict) or "cellZone" not in z or z.get("active", ["yes"])[0] in ("no", "false", "off"):
                continue
            zone = z["cellZone"][0]
            if zone not in zones:
                raise ValueError(f"MRF zone {name}: cellZone {zone} is not in constant/polyMesh/cellZones")
            axis = _vec(z["axis"])
            Om = axis / np.sqrt(axis @ axis) * _scalar(z["omega"])
            origin = _vec(z["origin"])
            still = [x for x in z.get("nonRotatingPatches", []) if x not in ("(", ")")]
            unknown = [x for x in still if x not in m.patch and not any(x in (q.name for q in p.parts or [])
                                                                        for p in m.patches)]
            if unknown:
                raise ValueError(f"MRF zone {name}: nonRotatingPatches {unknown} are not patches")
            inz = np.zeros(m.nCells, bool)
            inz[zones[zone]] = True
            if (np.abs(self.omega[inz]).sum(axis=1) > 0).any():
                raise NotImplementedError("overlapping MRF zones")
            self.omega[inz] = Om
            f = inz[m.owner[:nI]] | inz[m.neighbour]
            self.flux_i[f] = _dot(np.cross(Om, m.Cf[f] - origin), m.Sf[f])
            for p in m.patches:
                if p.type == "empty" or not p.size:
                    continue
                f = inz[p.faceCells]
                if not f.any():
                    continue
                vel = np.cross(Om, p.Cf - origin)
                parts = p.parts or [p]      # a merged run of patches: each face by the patch it came from
                fixed = np.concatenate([np.full(q.size, q.name in still) for q in parts])
                ex, inc = f & fixed, f & ~fixed
                self.flux_b[p.name][ex] = _dot(vel, p.Sf)[ex]
                self.keep_b[p.name][inc] = 0.0
                if inc.any():
                    w = self.wall.setdefault(p.name, (np.zeros(p.size, bool), np.zeros((p.size, 3))))
                    w[0][inc], w[1][inc] = True, vel[inc]
            self.active = True
        if mesh.cyclic and self.active:
            raise NotImplementedError("MRF with cyclic patches")

    def correct_boundary_velocity(self, U):
        """MRFZone::correctBoundaryVelocity: the included wall faces move with the frame."""
        for name, (f, vel) in self.wall.items():
            b = U.bc[name]
            if not b.fixes_value:
                raise NotImplementedError(f"MRF: patch {name} ({type(b).__name__}) is not a fixed-value wall")
            b.value[f] = vel[f]


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]

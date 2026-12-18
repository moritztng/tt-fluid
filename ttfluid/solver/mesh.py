"""Finite-volume mesh: OpenFOAM polyMesh topology plus the geometry OpenFOAM derives from it.

Geometry follows OpenFOAM's primitiveMesh (face centres/areas by triangle fan around the point average, cell
centres/volumes by face pyramids around the face-centre average) and surfaceInterpolation (weights, deltaCoeffs,
non-orthogonal correction), so a solver built on it discretises exactly what simpleFoam discretises.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import functools
import os
from pathlib import Path

import numpy as np

from . import foamio


@functools.lru_cache(maxsize=4)
def _mesh_pool(nw):
    return ThreadPoolExecutor(max_workers=nw)

VSMALL = 1e-300
ROOTVSMALL = 1e-150
NO_BC = ("empty", "cyclic")     # patch types that carry no boundary condition: no faces in the system, or coupled


@dataclass
class Patch:
    name: str
    type: str
    start: int
    size: int
    faceCells: np.ndarray = None
    Sf: np.ndarray = None
    magSf: np.ndarray = None
    nf: np.ndarray = None
    Cf: np.ndarray = None
    delta: np.ndarray = None       # nf (nf . (Cf - C_owner)), OpenFOAM fvPatch::delta
    deltaCoeffs: np.ndarray = None  # 1 / |delta|
    dict: dict = field(default_factory=dict)
    parts: list = None              # the patches a merged run was made of


def _dot(a, b):
    """a & b summed x, y, z in order (OpenFOAM's inner product; einsum may reorder)."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _mag(a):
    return np.sqrt(_dot(a, a))


@dataclass
class Cyclic:
    """A cyclic pair as one face per matched pair of patch faces: owner side = patch a, neighbour side = patch b.
    Scalars are the pair's (computed on a, as cyclicFvPatch does); vectors exist once per side, in that side's frame
    (O: owner, N: neighbour), oriented as an interior face's are: Sf and corr point from owner to neighbour.
    R: what the owner side sees of a vector on the neighbour side is R v (forwardT of patch a); the neighbour sees
    R^T v. None for a pair without rotation."""
    a: str
    b: str
    o: np.ndarray
    n: np.ndarray
    R: np.ndarray
    magSf: np.ndarray = None
    weights: np.ndarray = None
    nonOrthDeltaCoeffs: np.ndarray = None
    SfO: np.ndarray = None
    SfN: np.ndarray = None
    corrO: np.ndarray = None
    corrN: np.ndarray = None
    dO: np.ndarray = None       # face centre - cell centre, each side in its own frame
    dN: np.ndarray = None
    dNinO: np.ndarray = None    # ... and the other side's, rotated into this frame
    dOinN: np.ndarray = None
    deltaO: np.ndarray = None   # owner centre -> neighbour centre
    deltaN: np.ndarray = None


def _radial(ctrs, axis, centre):
    """cyclicPolyPatch::findFaceMaxRadius: the radial vector of the face centre farthest from the rotation axis."""
    n = ctrs - centre
    r = n - _dot(n, axis)[:, None] * axis
    return r[np.argmax(_dot(r, r))]


def cyclic_rotation(d, CfA, CfB):
    """forwardT of a rotational cyclic patch (cyclicPolyPatch::calcTransforms, ROTATIONAL): from the rotation axis
    and the radial directions of the two halves, not from the face normals."""
    axis = _vec(d["rotationAxis"])
    axis = axis / _mag(axis)
    centre = _vec(d.get("rotationCentre", (0.0, 0.0, 0.0)))
    n0, n1 = _radial(CfA, axis, centre), _radial(CfB, axis, centre)
    n0, n1 = n0 / _mag(n0), n1 / _mag(n1)
    E0 = np.stack([axis, np.cross(n0, axis), n0])
    E1 = np.stack([axis, np.cross(n1, axis), n1])
    return (E1.T @ E0).T


def make_cyclic(a, b, C):
    """The pair of cyclic patches a (owner side) and b; C: cell centres."""
    tr = a.dict.get("transform", "unknown")
    tr = tr[0] if isinstance(tr, list) else tr
    R = cyclic_rotation(a.dict, a.Cf, b.Cf) if tr == "rotational" else None
    rot = (lambda v: v) if R is None else (lambda v: v @ R.T)
    rotT = (lambda v: v) if R is None else (lambda v: v @ R)
    c = Cyclic(a.name, b.name, a.faceCells, b.faceCells, R)
    c.SfO, c.SfN, c.magSf = a.Sf, -b.Sf, a.magSf
    c.dO, c.dN = a.Cf - C[c.o], b.Cf - C[c.n]
    c.dNinO, c.dOinN = rot(c.dN), rotT(c.dO)
    c.deltaO = c.dO - c.dNinO
    c.deltaN = c.dOinN - c.dN
    dn = _dot(b.nf, c.dN)
    c.weights = dn / (_dot(a.nf, c.dO) + dn)
    c.nonOrthDeltaCoeffs = 1.0 / np.maximum(_dot(a.nf, c.deltaO), 0.05 * _mag(c.deltaO))
    c.corrO = a.nf - c.deltaO * c.nonOrthDeltaCoeffs[:, None]
    c.corrN = -b.nf - c.deltaN * c.nonOrthDeltaCoeffs[:, None]
    return c


def _face_chunk(points, flat, offs, idx, k, Cf, Sf, lo, hi):
    sl = slice(lo, hi) if idx is None else idx[lo:hi]
    m = hi - lo
    if idx is None:
        p_idx = flat[lo * k:hi * k].reshape(m, k)
    else:
        p_idx = flat[offs[sl][:, None] + np.arange(k)]
    pts = points[p_idx]  # (m, k, 3) - cache-blocked chunk
    if k == 3:
        p0, p1, p2 = pts[:, 0], pts[:, 1], pts[:, 2]
        Cf[sl] = (1.0 / 3.0) * (p0 + p1 + p2)
        e1 = p1 - p0
        e2 = p2 - p0
        Sf_s = np.empty((m, 3))
        Sf_s[:, 0] = 0.5 * (e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1])
        Sf_s[:, 1] = 0.5 * (e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2])
        Sf_s[:, 2] = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        Sf[sl] = Sf_s
        return
    fc = pts[:, 0].copy()
    for i in range(1, k):
        fc += pts[:, i]
    fc /= k
    sumN = np.zeros((m, 3))
    sumA = np.zeros(m)
    sumAc = np.zeros((m, 3))
    e1 = np.empty((m, 3))
    e2 = np.empty((m, 3))
    n_vec = np.empty((m, 3))
    c_vec = np.empty((m, 3))
    for i in range(k):
        this = pts[:, i]
        nxt = pts[:, 0 if i + 1 == k else i + 1]
        np.add(this, nxt, out=c_vec)
        c_vec += fc
        np.subtract(nxt, this, out=e1)
        np.subtract(fc, this, out=e2)
        n_vec[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
        n_vec[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
        n_vec[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        a = np.sqrt(n_vec[:, 0] * n_vec[:, 0] + n_vec[:, 1] * n_vec[:, 1] + n_vec[:, 2] * n_vec[:, 2])
        sumN += n_vec
        sumA += a
        c_vec *= a[:, None]
        sumAc += c_vec
    ok = sumA >= ROOTVSMALL
    Cf[sl] = np.where(ok[:, None], (1.0 / 3.0) * sumAc / np.where(ok, sumA, 1)[:, None], fc)
    Sf[sl] = np.where(ok[:, None], 0.5 * sumN, 0.0)


def face_geometry(points, offs, flat):
    """Face centres and area vectors, operation-for-operation as primitiveMeshTools::makeFaceCentresAndAreas
    (so the results are bitwise OpenFOAM's: summation order and constant placement matter for round-off)."""
    nf = len(offs) - 1
    if not nf:
        return np.empty((0, 3)), np.empty((0, 3))
    from .. import _native
    res = _native.face_geometry(points, offs, flat)
    if res is not None:
        return res
    sizes = np.diff(offs)
    Cf = np.empty((nf, 3))
    Sf = np.empty((nf, 3))
    kmin, kmax = int(sizes.min()), int(sizes.max())
    ks = [kmin] if kmin == kmax else np.unique(sizes)
    chunk = 32768
    tasks = []
    for k in ks:
        k = int(k)
        if kmin == kmax:
            idx, m = None, nf
        else:
            idx = np.nonzero(sizes == k)[0]
            m = len(idx)
        for lo in range(0, m, chunk):
            tasks.append((idx, k, lo, min(lo + chunk, m)))
    nw = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", 4))))
    if len(tasks) > 1 and nw > 1:
        list(_mesh_pool(nw).map(lambda t: _face_chunk(points, flat, offs, t[0], t[1], Cf, Sf, t[2], t[3]), tasks))
    else:
        for t in tasks:
            _face_chunk(points, flat, offs, t[0], t[1], Cf, Sf, t[2], t[3])
    return Cf, Sf


def _cell_pyr_chunk(owner, neighbour, Cf, Sf, cEst, wv, wc0, wc1, wc2, nO, nInt, lo, hi):
    cEo = cEst[owner[lo:hi]]
    cf = Cf[lo:hi]
    sf = Sf[lo:hi]
    pyr = sf[:, 0] * (cf[:, 0] - cEo[:, 0]) + sf[:, 1] * (cf[:, 1] - cEo[:, 1]) + sf[:, 2] * (cf[:, 2] - cEo[:, 2])
    wv[lo:hi] = pyr
    wc0[lo:hi] = pyr * ((3.0 / 4.0) * cf[:, 0] + (1.0 / 4.0) * cEo[:, 0])
    wc1[lo:hi] = pyr * ((3.0 / 4.0) * cf[:, 1] + (1.0 / 4.0) * cEo[:, 1])
    wc2[lo:hi] = pyr * ((3.0 / 4.0) * cf[:, 2] + (1.0 / 4.0) * cEo[:, 2])
    if lo < nInt:
        hi2 = min(hi, nInt)
        cEn = cEst[neighbour[lo:hi2]]
        cfn = Cf[lo:hi2]
        sfn = Sf[lo:hi2]
        pyrn = sfn[:, 0] * (cEn[:, 0] - cfn[:, 0]) + sfn[:, 1] * (cEn[:, 1] - cfn[:, 1]) + sfn[:, 2] * (cEn[:, 2] - cfn[:, 2])
        wv[nO + lo:nO + hi2] = pyrn
        wc0[nO + lo:nO + hi2] = pyrn * ((3.0 / 4.0) * cfn[:, 0] + (1.0 / 4.0) * cEn[:, 0])
        wc1[nO + lo:nO + hi2] = pyrn * ((3.0 / 4.0) * cfn[:, 1] + (1.0 / 4.0) * cEn[:, 1])
        wc2[nO + lo:nO + hi2] = pyrn * ((3.0 / 4.0) * cfn[:, 2] + (1.0 / 4.0) * cEn[:, 2])


def cell_geometry(nCells, owner, neighbour, Cf, Sf):
    """Cell centres and volumes, as primitiveMeshTools::makeCellCentresAndVols (owner pass, then neighbour pass;
    single concatenated np.bincount applies updates sequentially in index order, bitwise identical to np.add.at)."""
    from .. import _native
    res = _native.cell_geometry(nCells, owner, neighbour, Cf, Sf)
    if res is not None:
        return res
    nInt = len(neighbour)
    nO = len(owner)
    nAll = nO + nInt
    all_c = np.concatenate((owner, neighbour))
    nw = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", 4))))
    cEst = np.empty((nCells, 3))
    if nAll >= 65536 and nw > 1:
        ws = [np.empty(nAll, np.float64) for _ in range(3)]

        def _cest_task(j):
            if j < 0:
                return np.bincount(all_c, minlength=nCells)
            wj = ws[j]
            wj[:nO] = Cf[:, j]
            wj[nO:] = Cf[:nInt, j]
            cEst[:, j] = np.bincount(all_c, weights=wj, minlength=nCells)
            return None

        wv = np.empty(nAll, np.float64)
        wc0, wc1, wc2 = ws
        chunk = 32768
        ranges = [(lo, min(lo + chunk, nO)) for lo in range(0, nO, chunk)]
        ex = _mesh_pool(nw)
        res = list(ex.map(_cest_task, (-1, 0, 1, 2)))
        nFacesPerCell = res[0]
        cEst /= nFacesPerCell[:, None]
        list(ex.map(lambda r: _cell_pyr_chunk(owner, neighbour, Cf, Sf, cEst, wv, wc0, wc1, wc2, nO, nInt, r[0], r[1]), ranges))
        C = np.empty((nCells, 3))

        def _vc_task(j):
            if j < 0:
                return np.bincount(all_c, weights=wv, minlength=nCells)
            C[:, j] = np.bincount(all_c, weights=ws[j], minlength=nCells)
            return None

        V = list(ex.map(_vc_task, (-1, 0, 1, 2)))[0]
    else:
        nFacesPerCell = np.bincount(all_c, minlength=nCells)
        w = np.empty(nAll, np.float64)
        for j in range(3):
            w[:nO] = Cf[:, j]
            w[nO:] = Cf[:nInt, j]
            cEst[:, j] = np.bincount(all_c, weights=w, minlength=nCells)
        cEst /= nFacesPerCell[:, None]

        cEstO = cEst[owner]
        cEstN = cEst[neighbour]
        pyrO = _dot(Sf, Cf - cEstO)
        pyrN = _dot(Sf[:nInt], cEstN - Cf[:nInt])
        pcO = (3.0 / 4.0) * Cf + (1.0 / 4.0) * cEstO
        pcN = (3.0 / 4.0) * Cf[:nInt] + (1.0 / 4.0) * cEstN
        w[:nO] = pyrO
        w[nO:] = pyrN
        V = np.bincount(all_c, weights=w, minlength=nCells)
        C = np.empty((nCells, 3))
        for j in range(3):
            np.multiply(pyrO, pcO[:, j], out=w[:nO])
            np.multiply(pyrN, pcN[:, j], out=w[nO:])
            C[:, j] = np.bincount(all_c, weights=w, minlength=nCells)
    ok = np.abs(V) > VSMALL
    C = np.where(ok[:, None], C / np.where(ok, V, 1)[:, None], cEst)
    return C, V * (1.0 / 3.0)


def _word(v):
    return v[0] if isinstance(v, list) else v


def _vec(v):
    """A vector entry of a boundary dict, read as tokens ('(', '1', '0', '0', ')') or as numbers."""
    return np.array([float(str(x).strip("()")) for x in np.ravel(v) if str(x).strip("()")])


class Mesh:
    def __init__(self, case, boundary_only=False):
        pm = Path(case) / "constant" / "polyMesh"
        if boundary_only:
            self.case = str(case)
            boundary_entries = foamio.read_boundary(pm / "boundary")
            self.nCells = self._read_n_cells(pm)
            self.patches = []
            for name, d in boundary_entries:
                p = Patch(name, d["type"], d["startFace"], d["nFaces"], dict=d)
                if p.type in ("empty", "cyclic"):
                    p.size = 0
                self.patches.append(p)
            self.patch = {p.name: p for p in self.patches}
            self.cyclic = []
            self.merged = {}
            self.solutionD = np.ones(3, bool)
            return
        nw = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", 4))))
        if nw > 1:
            ex = _mesh_pool(nw)
            f_pts = ex.submit(foamio.read_points, pm / "points")
            f_fac = ex.submit(foamio.read_faces, pm / "faces")
            f_own = ex.submit(foamio.read_labels, pm / "owner")
            f_nei = ex.submit(foamio.read_labels, pm / "neighbour")
            f_bnd = ex.submit(foamio.read_boundary, pm / "boundary")
            self.points = f_pts.result()
            offs, flat = f_fac.result()
            self.owner = f_own.result()
            self.neighbour = f_nei.result()
            boundary_entries = f_bnd.result()
        else:
            self.points = foamio.read_points(pm / "points")
            offs, flat = foamio.read_faces(pm / "faces")
            self.owner = foamio.read_labels(pm / "owner")
            self.neighbour = foamio.read_labels(pm / "neighbour")
            boundary_entries = foamio.read_boundary(pm / "boundary")
        self.nInternalFaces = nInt = len(self.neighbour)
        self.nCells = int(max(self.owner.max(), self.neighbour.max() if nInt else -1)) + 1
        self.nFaces = len(self.owner)

        Cf, Sf = face_geometry(self.points, offs, flat)
        # full polyMesh face data (all faces, empty patches included) for mesh-wave style algorithms
        self.case = str(case)
        self.face_offsets, self.face_points = offs, flat
        self.allCf, self.allSf = Cf, Sf
        self.C, self.V = cell_geometry(self.nCells, self.owner, self.neighbour, Cf, Sf)

        # internal faces
        o, n = self.owner[:nInt], self.neighbour
        self.Sf, self.Cf = Sf[:nInt], Cf[:nInt]
        # surfaceInterpolation / basicFvGeometryScheme, same operation order
        from .. import _native
        im = _native.mesh_internal_metrics(self.Sf, self.Cf, self.C, o, n)
        if im is not None:
            (self.magSf, self.weights, self.delta, self.deltaCoeffs,
             self.nonOrthDeltaCoeffs, self.nonOrthCorrectionVectors) = im
        else:
            nw = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", 4))))
            if nInt >= 65536 and nw > 1:
                self.magSf = np.empty(nInt, np.float64)
                self.weights = np.empty(nInt, np.float64)
                self.delta = np.empty((nInt, 3), np.float64)
                self.deltaCoeffs = np.empty(nInt, np.float64)
                self.nonOrthDeltaCoeffs = np.empty(nInt, np.float64)
                self.nonOrthCorrectionVectors = np.empty((nInt, 3), np.float64)

                def _int_chunk(r):
                    lo, hi = r
                    sf = self.Sf[lo:hi]
                    cf = self.Cf[lo:hi]
                    msf = _mag(sf)
                    self.magSf[lo:hi] = msf
                    nHat = sf / msf[:, None]
                    Co = self.C[o[lo:hi]]
                    Cn = self.C[n[lo:hi]]
                    dOwn = np.abs(_dot(sf, cf - Co))
                    dNei = np.abs(_dot(sf, Cn - cf))
                    self.weights[lo:hi] = dNei / (dOwn + dNei)
                    delta = Cn - Co
                    self.delta[lo:hi] = delta
                    magDelta = _mag(delta)
                    self.deltaCoeffs[lo:hi] = 1.0 / magDelta
                    nd = _dot(nHat, delta)
                    nodc = 1.0 / np.maximum(nd, 0.05 * magDelta)
                    self.nonOrthDeltaCoeffs[lo:hi] = nodc
                    self.nonOrthCorrectionVectors[lo:hi] = nHat - delta * nodc[:, None]

                chunk = 32768
                ranges = [(lo, min(lo + chunk, nInt)) for lo in range(0, nInt, chunk)]
                list(_mesh_pool(nw).map(_int_chunk, ranges))
            else:
                self.magSf = _mag(self.Sf)
                nHat = self.Sf / self.magSf[:, None]
                Co = self.C[o]
                Cn = self.C[n]
                dOwn = np.abs(_dot(self.Sf, self.Cf - Co))
                dNei = np.abs(_dot(self.Sf, Cn - self.Cf))
                self.weights = dNei / (dOwn + dNei)
                delta = Cn - Co
                self.delta = delta
                magDelta = _mag(delta)
                self.deltaCoeffs = 1.0 / magDelta
                nd = _dot(nHat, delta)
                self.nonOrthDeltaCoeffs = 1.0 / np.maximum(nd, 0.05 * magDelta)
                self.nonOrthCorrectionVectors = nHat - delta * self.nonOrthDeltaCoeffs[:, None]

        # boundary patches (empty patches carry no faces in the finite-volume system)
        self.patches = []
        for name, d in boundary_entries:
            p = Patch(name, d["type"], d["startFace"], d["nFaces"], dict=d)
            s = slice(p.start, p.start + p.size)
            if p.type == "empty":
                p.size = 0
                s = slice(p.start, p.start)
            p.faceCells = self.owner[s]
            p.Sf, p.Cf = Sf[s], Cf[s]
            p.magSf = _mag(p.Sf)
            p.nf = p.Sf / np.maximum(p.magSf, VSMALL)[:, None]
            d = p.Cf - self.C[p.faceCells]
            p.delta = p.nf * _dot(p.nf, d)[:, None]
            p.deltaCoeffs = 1.0 / np.maximum(_mag(p.delta), VSMALL)
            self.patches.append(p)
        self.patch = {p.name: p for p in self.patches}
        # cyclic pairs become faces between cells (ell.Ell); their patches then carry no faces, like empty ones
        self.cyclic = []
        for p in self.patches:
            if p.type == "cyclic" and not any(p.name in (c.a, c.b) for c in self.cyclic):
                q = self.patch[_word(p.dict["neighbourPatch"])]
                assert q.size == p.size and _word(q.dict["neighbourPatch"]) == p.name, (p.name, q.name)
                self.cyclic.append(make_cyclic(p, q, self.C))
        for p in self.patches:
            if p.type == "cyclic":
                e = np.zeros((0, 3))
                p.size, p.faceCells, p.Sf, p.Cf, p.nf, p.delta = 0, p.faceCells[:0], e, e, e, e
                p.magSf, p.deltaCoeffs = p.magSf[:0], p.deltaCoeffs[:0]
        self.merged = {}

        # solution directions: a direction is solved unless every face normal in it belongs to an empty patch
        emptyDirs = np.zeros(3)
        for name, d in boundary_entries:
            if d["type"] == "empty":
                s = slice(d["startFace"], d["startFace"] + d["nFaces"])
                emptyDirs += np.abs(Sf[s]).sum(0)
        self.solutionD = ~(emptyDirs > 0.5 * np.abs(emptyDirs).max()) if emptyDirs.any() else np.ones(3, bool)

    @staticmethod
    def _read_n_cells(pm):
        """Read nCells from owner's OpenFOAM FoamFile note header in O(1), falling back to full owner parse."""
        import re
        raw = foamio.raw_bytes(pm / "owner") if (pm / "owner.gz").exists() and not (pm / "owner").exists() else None
        if raw is None:
            with open(pm / "owner", "rb") as f:
                raw = f.read(4096)
        m = re.search(rb"nCells:(\d+)", raw[:4096])
        if m:
            return int(m.group(1))
        owners = foamio.read_labels(pm / "owner")
        n_cells = int(owners.max()) + 1 if len(owners) else 0
        if foamio.exists(pm / "neighbour"):
            nb = foamio.read_labels(pm / "neighbour")
            if len(nb):
                n_cells = max(n_cells, int(nb.max()) + 1)
        return n_cells

    def merge_patches(self, runs):
        """Replace each run of consecutive patches (names, new name) by one patch over their faces. The face order
        is unchanged, so every face sum is the same; a device program then carries one boundary vector for the run
        instead of one per patch (motorBike: 67 surface patches with the same conditions)."""
        for names, new in runs:
            ps = [self.patch[n] for n in names]
            assert all(a.start + a.size == b.start for a, b in zip(ps, ps[1:])), names
            cat = lambda k: np.concatenate([getattr(q, k) for q in ps])
            q = Patch(new, ps[0].type, ps[0].start, sum(x.size for x in ps), dict=ps[0].dict, parts=ps)
            for k in ("faceCells", "Sf", "magSf", "nf", "Cf", "delta", "deltaCoeffs"):
                if getattr(ps[0], k) is not None:
                    setattr(q, k, cat(k))
            i = self.patches.index(ps[0])
            self.patches[i:i + len(ps)] = [q]
            self.merged[new] = [(x.name, x.size) for x in ps]
        self.patch = {p.name: p for p in self.patches}

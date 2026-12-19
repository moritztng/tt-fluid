"""Incompressible RAS k-omega SST as OpenFOAM v2406 runs it in simpleFoam (kOmegaSSTBase.C, default coefficients),
with the wall functions of the pitzDaily case and OpenFOAM's wall distances.

Sources followed (OpenFOAM v2406):
  TurbulenceModels/turbulenceModels/Base/kOmegaSST/kOmegaSSTBase.{C,H}
  .../derivedFvPatchFields/wallFunctions/omegaWallFunctions/omegaWallFunction   (binomial blending, n = 2)
  .../derivedFvPatchFields/wallFunctions/nutWallFunctions/nutkWallFunction       (stepwise blending)
  .../derivedFvPatchFields/wallFunctions/kqRWallFunctions/kqRWallFunction        (zeroGradient)
  finiteVolume/cfdTools/general/bound/bound.C, fvc::average
  finiteVolume/fvMesh/wallDist (meshWave patchDistMethod, nearWallDist), meshTools/cellDist (patchWave,
  cellDistFuncs, wallPoint), meshTools/algorithms/MeshWave/FaceCellWave.C, face::nearestPointClassify,
  triangle::nearestPointClassify.

Field conventions: VolField internal arrays plus per-patch BC objects (fields.py); a "boundary field" of a derived
quantity is a dict {patch name: values} over the non-empty patches, evaluated pointwise from the operands' patch
values exactly as GeometricField algebra does.
"""
import math
import os
from pathlib import Path

import numpy as np

from .ops import FaceOps, add_source
from .fields import FixedGradient, FixedValue, VolField, update_coeffs

SMALL = 1e-15
SMALL_F32 = 1e-6    # floatScalarSMALL: what SMALL is in an OpenFOAM single-precision build
GREAT = 1e15
ROOTVSMALL = 1e-150


def _dot(a, b):
    """a & b for vectors, x + y + z in order (as OpenFOAM's inner product)."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _vdot(a, T):
    """a & T for a vector and a tensor (sum over the first tensor index, in order)."""
    return a[:, 0, None] * T[:, 0] + a[:, 1, None] * T[:, 1] + a[:, 2, None] * T[:, 2]


def _entry_scalar(entry, key, default):
    v = entry.get(key)
    return default if v is None else float(v[0] if isinstance(v, list) else v)


def _ras_dict(case_dir):
    """The RAS sub-dictionary of constant/turbulenceProperties (or momentumTransport); {} when there is none."""
    from . import foamio
    for name in ("turbulenceProperties", "momentumTransport"):
        f = Path(case_dir) / "constant" / name
        if f.exists():
            d = foamio.read_dict(f)
            ras = d.get("RAS", d)
            return ras if isinstance(ras, dict) else {}
    return {}


def _floor(ras, key, default):
    """A RASModel floor (kMin, omegaMin): the dictionary's value when it has one, plain or dimensioned."""
    v = ras.get(key)
    return default if v is None else float(v[-1] if isinstance(v, list) else v)


def _sin(x):
    """sin on [0, pi / 2] (the roughness function's argument, KsPlus from 2.25 to 90) as its series to x^15, within
    6e-12: adds and multiplies only, so the device program runs the same arithmetic as the host."""
    x2, s = x * x, -1.0 / 1307674368000.0
    for c in (6227020800.0, -39916800.0, 362880.0, -5040.0, 120.0, -6.0):
        s = s * x2 + 1.0 / c
    return x * (s * x2 + 1.0)


# ---- boundary conditions owned by the turbulence model ------------------------------------------------------------

class OmegaWallFunction(FixedValue):
    """omegaWallFunction, epsilonWallFunction: fixedValue whose value (and the wall-cell value, and G) the model sets
    in updateCoeffs (RAS.wall_update). On read the patch value is the cell value (extrapolateInternal())."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.check_blending(patch, entry)
        self.value = np.zeros(patch.size, float) if patch.faceCells is None else field.internal[patch.faceCells].copy()

    def check_blending(self, patch, entry):
        blend, n = entry.get("blending"), entry.get("n")
        if not (blend in (None, "binomial2") or (blend == "binomial" and n is not None and float(n) == 2.0)):
            raise NotImplementedError(f"omegaWallFunction on patch {patch.name}: blending {blend!r} n {n!r}; "
                                      "implemented: binomial2 (the default) or binomial with n 2")


class EpsilonWallFunction(OmegaWallFunction):
    """epsilonWallFunction: the same machinery; its blending is stepwise (the default). With lowReCorrection a face
    under yPlusLam gives its cell the viscous value 2 k nu / y^2 and no G (RAS.wall_update)."""

    def check_blending(self, patch, entry):
        blend, low = entry.get("blending"), str(entry.get("lowReCorrection", "false"))
        self.low = low in ("true", "on", "yes", "1")
        bad = [(k, v) for k, v, ok in (("blending", blend, blend in (None, "stepwise")),
                                       ("lowReCorrection", low, self.low or low in ("false", "off", "no", "0"))) if not ok]
        if bad:
            from .supported import Refused
            raise Refused(patch.name, [("0/epsilon", f"{patch.name} {k}", v, "stepwise blending, lowReCorrection a switch")
                                       for k, v in bad])


class NutkWallFunction(FixedValue):
    """nutkWallFunction: fixedValue; values computed by KOmegaSST.nutk_wall()."""


class NutkRoughWallFunction(NutkWallFunction):
    """nutkRoughWallFunction: sand-grain roughness Ks with the constant Cs; values computed by RAS.nutk_rough_wall()
    from the previous ones."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.Ks, self.Cs = (np.broadcast_to(np.asarray(entry[key], float), (patch.size,)) for key in ("Ks", "Cs"))


class NutUWallFunction(FixedValue):
    """nutUWallFunction: fixedValue; values computed by KOmegaSST.nutU_wall()."""


class NutUSpaldingWallFunction(FixedValue):
    """nutUSpaldingWallFunction: fixedValue; values computed by KOmegaSST.nutU_spalding() from the previous values."""


class NutUBlendedWallFunction(FixedValue):
    """nutUBlendedWallFunction: fixedValue; values computed by KOmegaSST.nutU_blended() from the previous values."""


class NutLowReWallFunction(FixedValue):
    """nutLowReWallFunction: nut is zero on the wall (calcNut)."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.value[:] = 0.0


class KLowReWallFunction(FixedValue):
    """kLowReWallFunction: fixedValue; values computed by KOmegaSST.k_lowre_wall() when the k equation is built."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.Ceps2, self.Ck, self.Bk, self.C = (float(entry.get(n, d)) for n, d in
                                                (("Ceps2", 1.9), ("Ck", -0.416), ("Bk", 8.366), ("C", 11.0)))


class _LaggedInlet(FixedValue):
    """An inlet whose value follows another patch field (`source`). As OpenFOAM's inletOutlet family has it:
    updateCoeffs, when the field's matrix is built, moves only the value the matrix's boundary coefficients take
    (`ref`); the stored patch value, which every explicit operator reads (grad, and through it the laplacian's
    non-orthogonal correction and the limited schemes), follows at evaluate(), after the solve."""
    source = None
    ref = None

    def valueBoundaryCoeffs(self, w):
        return (self.value if self.ref is None else self.ref).copy()

    def gradientBoundaryCoeffs(self):
        return self._dc() * (self.value if self.ref is None else self.ref)

    def evaluate(self):
        if self.ref is not None:
            self.value = self.ref


class TurbulentIntensityKineticEnergyInlet(_LaggedInlet):
    """turbulentIntensityKineticEnergyInlet on a patch where every face flows in: k = 1.5 (intensity |U|)^2 of the
    patch velocity. Set by the model at construction where that velocity is constant; where it moves (`source`: a
    mass flow rate inlet) the file's value stands until k is evaluated after its first solve."""

    def update_coeffs(self):
        if self.source is not None:
            Up = self.source.value
            self.ref = (1.5 * float(self.entry["intensity"]) ** 2) * (Up[:, 0] ** 2 + Up[:, 1] ** 2 + Up[:, 2] ** 2)


class TurbulentMixingLengthFrequencyInlet(FixedValue):
    """turbulentMixingLengthFrequencyInlet on a patch where every face flows in: omega = sqrt(k) / (Cmu^0.25 L) of
    the patch k, set by KOmegaSST at construction."""


class TurbulentMixingLengthDissipationRateInlet(_LaggedInlet):
    """turbulentMixingLengthDissipationRateInlet on a patch where every face flows in: epsilon = Cmu^0.75 k^1.5 / L
    of the patch k's stored value; at construction beside a constant k, at every update of epsilon's patches beside
    a moving one (`source`: k's patch condition and Cmu^0.75)."""

    def update_coeffs(self):
        if self.source is not None:
            kb, Cmu75 = self.source
            self.ref = (Cmu75 / float(self.entry["mixingLength"])) * kb.value ** 1.5


REGISTRY = {"omegaWallFunction": OmegaWallFunction, "epsilonWallFunction": EpsilonWallFunction,
            "nutkWallFunction": NutkWallFunction, "nutkRoughWallFunction": NutkRoughWallFunction, "nutUWallFunction": NutUWallFunction,
            "nutUSpaldingWallFunction": NutUSpaldingWallFunction, "nutUBlendedWallFunction": NutUBlendedWallFunction,
            "nutLowReWallFunction": NutLowReWallFunction,
            "kLowReWallFunction": KLowReWallFunction,
            "turbulentIntensityKineticEnergyInlet": TurbulentIntensityKineticEnergyInlet,
            "turbulentMixingLengthFrequencyInlet": TurbulentMixingLengthFrequencyInlet,
            "turbulentMixingLengthDissipationRateInlet": TurbulentMixingLengthDissipationRateInlet}


# ---- geometry helpers (exact transcriptions) ------------------------------------------------------------------------
# Translated from OpenFOAM v2412 triangleI.H, face.C and faceIntersection.C (GPL-3.0-or-later, Copyright (C) OpenFOAM
# Foundation and OpenCFD Ltd), modified in 2026 for TT-Fluid; see THIRD_PARTY_NOTICES.md.

def _tdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mag(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _tri_nearest_dist(a, b, c, p):
    """triangle::nearestPointClassify distance (Ericson, Real-time collision detection)."""
    ab = _sub(b, a); ac = _sub(c, a); ap = _sub(p, a)
    d1 = _tdot(ab, ap); d2 = _tdot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _mag(_sub(a, p))
    bp = _sub(p, b)
    d3 = _tdot(ab, bp); d4 = _tdot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _mag(_sub(b, p))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        if (d1 - d3) < ROOTVSMALL:
            return _mag(_sub(a, p))
        v = d1 / (d1 - d3)
        q = (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2])
        return _mag(_sub(q, p))
    cp = _sub(p, c)
    d5 = _tdot(ab, cp); d6 = _tdot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _mag(_sub(c, p))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        if (d2 - d6) < ROOTVSMALL:
            return _mag(_sub(a, p))
        w = d2 / (d2 - d6)
        q = (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2])
        return _mag(_sub(q, p))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        if ((d4 - d3) + (d5 - d6)) < ROOTVSMALL:
            return _mag(_sub(b, p))
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = (b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2]))
        return _mag(_sub(q, p))
    if (va + vb + vc) < ROOTVSMALL:
        q = tuple((1.0 / 3.0) * (a[i] + b[i] + c[i]) for i in range(3))
        return _mag(_sub(q, p))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    q = (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w)
    return _mag(_sub(q, p))


def _face_centre(pts):
    """face::centre (area-weighted triangle-fan centre around the point average)."""
    n = len(pts)
    if n == 3:
        return tuple((1.0 / 3.0) * (pts[0][i] + pts[1][i] + pts[2][i]) for i in range(3))
    cp = [0.0, 0.0, 0.0]
    for q in pts:
        cp[0] += q[0]; cp[1] += q[1]; cp[2] += q[2]
    cp = (cp[0] / n, cp[1] / n, cp[2] / n)
    sumA = 0.0
    sumAc = [0.0, 0.0, 0.0]
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        ttc = (p0[0] + p1[0] + cp[0], p0[1] + p1[1] + cp[1], p0[2] + p1[2] + cp[2])
        u = _sub(p0, cp); v = _sub(p1, cp)
        x = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        ta = _mag(x)
        sumA += ta
        sumAc[0] += ta * ttc[0]; sumAc[1] += ta * ttc[1]; sumAc[2] += ta * ttc[2]
    if sumA > 1e-300:
        return (sumAc[0] / (3.0 * sumA), sumAc[1] / (3.0 * sumA), sumAc[2] / (3.0 * sumA))
    return cp


def _face_nearest_dist(pts, p):
    """face::nearestPointClassify distance."""
    if len(pts) == 3:
        return _tri_nearest_dist(pts[0], pts[1], pts[2], p)
    ctr = _face_centre(pts)
    best = GREAT
    n = len(pts)
    for i in range(n):
        d = _tri_nearest_dist(pts[i], pts[(i + 1) % n], ctr, p)
        if abs(d) < abs(best):
            best = d
    return best


def _vmag(a):
    return np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vtri_nearest_dist(a, b, c, p):
    """_tri_nearest_dist over arrays: a, b, c, p are 3-tuples of 1-d arrays. Each lane takes the first branch the
    scalar code would take and evaluates that branch's expression with the same operations in the same order, so
    every lane is bit-identical to the scalar transcription."""
    N = len(a[0])
    out = np.empty(N)
    with np.errstate(all="ignore"):
        ab = _sub(b, a); ac = _sub(c, a); ap = _sub(p, a)
        d1 = _tdot(ab, ap); d2 = _tdot(ac, ap)
        bp = _sub(p, b)
        d3 = _tdot(ab, bp); d4 = _tdot(ac, bp)
        cp = _sub(p, c)
        d5 = _tdot(ab, cp); d6 = _tdot(ac, cp)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        e43 = d4 - d3; e56 = d5 - d6
        s = va + vb + vc
        conds = [(d1 <= 0.0) & (d2 <= 0.0), (d3 >= 0.0) & (d4 <= d3), (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0),
                 (d6 >= 0.0) & (d5 <= d6), (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0),
                 (va <= 0.0) & (e43 >= 0.0) & (e56 >= 0.0), s < ROOTVSMALL]
        br = np.full(N, 7, np.int8)
        for k in range(6, -1, -1):
            br[conds[k]] = k
        g = lambda X, i: tuple(x[i] for x in X)
        mg = lambda q, P: _vmag(_sub(q, P))
        for k in range(8):
            i = np.nonzero(br == k)[0]
            if not len(i):
                continue
            A, P = g(a, i), g(p, i)
            if k == 0:
                out[i] = mg(A, P)
            elif k == 1:
                out[i] = mg(g(b, i), P)
            elif k == 2:
                D1, D3 = d1[i], d3[i]
                v = D1 / (D1 - D3); AB = g(ab, i)
                r = mg((A[0] + v * AB[0], A[1] + v * AB[1], A[2] + v * AB[2]), P)
                out[i] = np.where((D1 - D3) < ROOTVSMALL, mg(A, P), r)
            elif k == 3:
                out[i] = mg(g(c, i), P)
            elif k == 4:
                D2, D6 = d2[i], d6[i]
                w = D2 / (D2 - D6); AC = g(ac, i)
                r = mg((A[0] + w * AC[0], A[1] + w * AC[1], A[2] + w * AC[2]), P)
                out[i] = np.where((D2 - D6) < ROOTVSMALL, mg(A, P), r)
            elif k == 5:
                E43, E56 = e43[i], e56[i]
                B, Cc = g(b, i), g(c, i)
                w = E43 / (E43 + E56)
                r = mg((B[0] + w * (Cc[0] - B[0]), B[1] + w * (Cc[1] - B[1]), B[2] + w * (Cc[2] - B[2])), P)
                out[i] = np.where((E43 + E56) < ROOTVSMALL, mg(B, P), r)
            elif k == 6:
                B, Cc = g(b, i), g(c, i)
                out[i] = mg(tuple((1.0 / 3.0) * (A[j] + B[j] + Cc[j]) for j in range(3)), P)
            else:
                denom = 1.0 / s[i]
                v = vb[i] * denom
                w = vc[i] * denom
                AB, AC = g(ab, i), g(ac, i)
                out[i] = mg((A[0] + AB[0] * v + AC[0] * w, A[1] + AB[1] * v + AC[1] * w,
                             A[2] + AB[2] * v + AC[2] * w), P)
    return out


def _vface_centre(P):
    """_face_centre for M faces of n points each, P (M, n, 3); same accumulation order."""
    M, n, _ = P.shape
    if n == 3:
        return (1.0 / 3.0) * (P[:, 0] + P[:, 1] + P[:, 2])
    cp = np.zeros((M, 3))
    for k in range(n):
        cp = cp + P[:, k]
    cp = cp / n
    sumA = np.zeros(M)
    sumAc = np.zeros((M, 3))
    for i in range(n):
        p0, p1 = P[:, i], P[:, (i + 1) % n]
        ttc = p0 + p1 + cp
        u = p0 - cp; v = p1 - cp
        x = (u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
             u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        ta = _vmag(x)
        sumA = sumA + ta
        sumAc = sumAc + ta[:, None] * ttc
    ok = sumA > 1e-300
    with np.errstate(all="ignore"):
        c = sumAc / (3.0 * sumA)[:, None]
    return np.where(ok[:, None], c, cp)


def _csr_expand(off, rows):
    """Concatenated index ranges off[r]:off[r+1] for r in rows, plus the row position each entry came from."""
    lens = off[rows + 1] - off[rows]
    pos = np.repeat(np.arange(len(rows)), lens)
    start = np.cumsum(lens) - lens
    return np.repeat(off[rows], lens) + (np.arange(int(lens.sum())) - start[pos]), pos


class WallDistance:
    """OpenFOAM wall distances for the wall-type patches.

    y      : cell values of wallDist::y() with the meshWave method and correctWalls = true (kOmegaSST's y_)
    y_b    : its patch values: SMALL on the wall patches (fixedValue: sqrt(0) + SMALL from patchWave), the cell
             value elsewhere (zeroGradient, re-evaluated by y.correctBoundaryConditions())
    near   : {wall patch: nearWallDist values}, turbulenceModel::y() used by the wall functions

    Vectorised with numpy; every value is bit-identical to the scalar (loop) transcription it replaced: the mesh
    wave replays FaceCellWave's visiting order exactly (see _mesh_wave), the nearest-point distances run the same
    floating-point operations lane by lane, and the min-reductions are order-independent (NaN skipped, as `<`).
    """

    CHUNK = 1 << 18
    THREADS = min(8, os.cpu_count() or 1)

    def __init__(self, mesh, tol=0.01):
        self.mesh = mesh
        wall = [p for p in mesh.patches if p.type == "wall"]
        pts = mesh.points
        offs = np.asarray(mesh.face_offsets, dtype=np.int64)
        flat = np.asarray(mesh.face_points, dtype=np.int64)
        nC = mesh.nCells

        # OpenFOAM 2412 (cellDistFuncs::useCombinedWallPatch = true): all wall patches form one patch, so a wall
        # face's point neighbours (getPointNeighbours: itself, then every wall face sharing a point) cross patch
        # boundaries. Where two wall patches meet (motorBike's parts) this changes the wall cells' distances.
        wf = np.concatenate([np.arange(p.start, p.start + p.size, dtype=np.int64) for p in wall]) if wall \
            else np.zeros(0, np.int64)
        wc = np.concatenate([np.asarray(p.faceCells, dtype=np.int64) for p in wall]) if wall \
            else np.zeros(0, np.int64)
        nW = len(wf)
        self._wf = wf
        ent, wpos = _csr_expand(offs, wf)          # wall face point entries, in wall-face order
        wpt = flat[ent]
        self._wn = (offs[wf + 1] - offs[wf])
        self._woff = np.concatenate([[0], np.cumsum(self._wn)])
        self._wpt = wpt
        # point -> wall faces (local wall index), CSR
        o = np.argsort(wpt, kind="stable")
        self._pf_pt = wpt[o]
        self._pf_w = wpos[o]
        upts, pstart = np.unique(self._pf_pt, return_index=True)
        self._pf_off = np.concatenate([pstart, [len(o)]]).astype(np.int64)
        pidx = np.full(len(pts), -1, np.int64)
        pidx[upts] = np.arange(len(upts))          # wall point -> its pf row
        # face centres of the wall faces, by point count
        self._wctr = np.zeros((nW, 3))
        for n in np.unique(self._wn):
            sel = np.nonzero(self._wn == n)[0]
            P = pts[wpt[self._woff[sel][:, None] + np.arange(n)]]
            self._wctr[sel] = _vface_centre(P)

        # point neighbours of each wall face: (w, g) pairs, g over the wall faces of any point of w
        if nW:
            ix, pos = _csr_expand(self._pf_off, pidx[wpt])
            pr = np.unique(wpos[pos] * nW + self._pf_w[ix])
            nb_w, nb_g = pr // nW, pr % nW
        else:
            nb_w = nb_g = np.zeros(0, np.int64)

        # ---- patchWave: FaceCellWave<wallPoint> from the wall face centres --------------------------------------
        y = self._mesh_wave(wf, tol)
        # correctBoundaryCells: cells with a face on a wall get the true distance to the nearest point-neighbour
        # wall face of that face (later faces of the same cell overwrite earlier ones, as in OpenFOAM) ...
        near_w = self._smallest(wc[nb_w], nb_g, nb_w, nW)
        if nW:
            _, ri = np.unique(wc[::-1], return_index=True)
            last = nW - 1 - ri
            y[wc[last]] = near_w[last]
        done = np.zeros(nC, bool)
        done[wc] = True
        # ... then every other cell sharing a point with the wall, once, from the first wall point it is met at
        # (points in order of first use along the wall faces), against that point's wall faces only
        if nW:
            from .. import _native
            cr = _native.wall_point_cell_rank(len(pts), nC, wpt, offs, flat, mesh.owner, mesh.neighbour, mesh.nInternalFaces)
            if cr is None:
                iswp = np.zeros(len(pts), bool)
                iswp[wpt] = True
                useq, first = np.unique(wpt, return_index=True)
                prank = np.full(len(pts), np.iinfo(np.int64).max, np.int64)
                prank[useq] = first                    # rank = first position along the wall faces
                e = np.nonzero(iswp[flat])[0]
                fe = np.searchsorted(offs, e, side="right") - 1
                rk = prank[flat[e]]
                nI = mesh.nInternalFaces
                cr = np.full(nC, np.iinfo(np.int64).max, np.int64)
                np.minimum.at(cr, np.asarray(mesh.owner, np.int64)[fe], rk)
                inn = fe < nI
                np.minimum.at(cr, np.asarray(mesh.neighbour, np.int64)[fe[inn]], rk[inn])
            cells = np.nonzero((cr != np.iinfo(np.int64).max) & ~done)[0]
            v = wpt[cr[cells]]
            ix, pos = _csr_expand(self._pf_off, pidx[v])
            y[cells] = self._smallest(cells[pos], self._pf_w[ix], pos, len(cells))
        self.y = y
        self.y_b = {}
        for p in mesh.patches:
            if p.type == "empty":
                continue
            self.y_b[p.name] = np.full(p.size, SMALL) if p.type == "wall" else y[p.faceCells].copy()

        # ---- nearWallDist (turbulenceModel::y()), same combined wall patch ----------------------------------------
        self.near = {}
        for p in mesh.patches:
            if p.type == "empty":
                continue
            if p.type == "wall":
                s = sum(q.size for q in wall[:wall.index(p)])
                self.near[p.name] = near_w[s:s + p.size].copy()
            else:
                self.near[p.name] = np.zeros(p.size)

    def _face_dist(self, c, g):
        """_face_nearest_dist(wall face g, cell centre of c) for pair arrays. Blocks of pairs are independent and every
        pair's distance is the same expressions lane by lane, so the blocks run on threads (numpy drops the GIL)."""
        from .. import _native
        res = _native.wall_face_dist(self.mesh.points, self.mesh.C, self._woff, self._wpt, self._wn, self._wctr, c, g)
        if res is not None:
            return res
        from concurrent.futures import ThreadPoolExecutor
        C = self.mesh.C
        pts = self.mesh.points
        out = np.empty(len(c))
        n_of = self._wn[g]
        col = lambda X: (X[:, 0], X[:, 1], X[:, 2])

        def block(n, s):
            gg = g[s]
            P = pts[self._wpt[self._woff[gg][:, None] + np.arange(n)]]
            pc = C[c[s]]
            pt = (pc[:, 0], pc[:, 1], pc[:, 2])
            if n == 3:
                out[s] = _vtri_nearest_dist(col(P[:, 0]), col(P[:, 1]), col(P[:, 2]), pt)
                return
            ctr = col(self._wctr[gg])
            best = np.full(len(s), GREAT)
            for i in range(n):
                d = _vtri_nearest_dist(col(P[:, i]), col(P[:, (i + 1) % n]), ctr, pt)
                best = np.where(np.abs(d) < np.abs(best), d, best)
            out[s] = best

        jobs = []
        for n in np.unique(n_of):
            sel = np.nonzero(n_of == n)[0]
            jobs += [(n, sel[s0:s0 + self.CHUNK]) for s0 in range(0, len(sel), self.CHUNK)]
        if len(jobs) > 1:
            with ThreadPoolExecutor(min(len(jobs), self.THREADS)) as pool:
                list(pool.map(lambda j: block(*j), jobs))
        else:
            for j in jobs:
                block(*j)
        return out

    def _smallest(self, c, g, grp, ngrp):
        """smallest(): min over each group of the pair distances, starting from GREAT; `h < d` skips NaN (fmin)."""
        if len(c) == 0:
            return np.full(ngrp, GREAT)
        d = self._face_dist(c, g)
        from .. import _native
        res = _native.group_fmin(d, grp, ngrp)
        if res is not None:
            return res
        res = np.full(ngrp, GREAT)
        o = np.argsort(grp, kind="stable")
        gs = grp[o]
        st = np.nonzero(np.r_[True, gs[1:] != gs[:-1]])[0]
        res[gs[st]] = np.fmin(GREAT, np.fmin.reduceat(d[o], st))
        return res

    def _mesh_wave(self, wf, tol):
        """FaceCellWave<wallPoint> (patchWave), vectorised but replaying the scalar visiting order exactly.

        Per half-sweep the sources (changed faces, then changed cells) are fixed; each target sees its candidate
        origins in loop order (changed-list position, then owner/neighbour or the cell's face order). Targets are
        independent, so candidate k of every target is applied in round k. The next changed list is ordered by
        each target's first successful update in the loop, as the scalar code appends it."""
        m = self.mesh
        from .. import _native
        res = _native.wall_mesh_wave(m.nCells, m.owner, m.neighbour, m.allCf, m.C, wf, tol)
        if res is not None:
            return res
        nC, nF, nI = m.nCells, m.nFaces, m.nInternalFaces
        own = np.asarray(m.owner, np.int64)
        nei = np.asarray(m.neighbour, np.int64)
        Cf = m.allCf
        Cc = m.C
        # primitiveMesh::calcCells: owned faces in face order, then neighbour faces in face order
        cc = np.concatenate([own, nei])
        cfi = np.concatenate([np.arange(nF, dtype=np.int64), np.arange(nI, dtype=np.int64)])
        o = np.argsort(cc, kind="stable")
        cf_idx = cfi[o]
        cf_off = np.zeros(nC + 1, np.int64)
        np.cumsum(np.bincount(cc, minlength=nC), out=cf_off[1:])
        del cc, cfi, o

        # wallPoint equality compares origin coordinates: give wall faces with identical centres one id
        cid = np.full(nF, -1, np.int64)
        if len(wf):
            _, fi, inv = np.unique(Cf[wf], axis=0, return_index=True, return_inverse=True)
            cid[wf] = wf[fi[inv.ravel()]]
        fo = np.full(nF, -1, np.int64); fd = np.full(nF, -GREAT)   # face origin (canonical wall face) / distSqr
        co = np.full(nC, -1, np.int64); cd = np.full(nC, -GREAT)
        markF = np.full(nF, -1, np.int64); markC = np.full(nC, -1, np.int64)
        Ox, Oy, Oz = (np.ascontiguousarray(Cf[:, i]) for i in range(3))

        def sweep(tgt, org, X, to, td, mark):
            """Apply candidate origins org to targets tgt (in event order); returns targets changed, in order of
            their first change."""
            ev = np.arange(len(tgt))
            od = np.argsort(tgt, kind="stable")
            ts = tgt[od]
            st = np.r_[True, ts[1:] != ts[:-1]]
            if st.all():
                rounds = [od]
            else:
                gstart = np.maximum.accumulate(np.where(st, np.arange(len(ts)), 0))
                rank = np.arange(len(ts)) - gstart
                orr = np.argsort(rank, kind="stable")
                lanes_all = od[orr]
                cnt = np.cumsum(np.bincount(rank))
                rounds = np.split(lanes_all, cnt[:-1])
            chg = []
            for L in rounds:
                t = tgt[L]; w = org[L]
                nz = to[t] != w
                t, w, L = t[nz], w[nz], L[nz]
                dx = X[0][t] - Ox[w]; dy = X[1][t] - Oy[w]; dz = X[2][t] - Oz[w]
                dist2 = dx * dx + dy * dy + dz * dz
                cdv = td[t]
                with np.errstate(all="ignore"):
                    diff = cdv - dist2
                    keep = (diff < 0) | (diff < SMALL) | ((cdv > SMALL) & (diff / cdv < tol))
                take = ~(cdv > -SMALL) | ~keep
                t = t[take]
                to[t] = w[take]
                td[t] = dist2[take]
                new = mark[t] < 0          # targets are distinct within a round; the earliest round is the first
                t = t[new]
                mark[t] = ev[L[take][new]]
                chg.append(t)
            chg = np.concatenate(chg)
            out = chg[np.argsort(mark[chg])]
            mark[chg] = -1
            return out

        Xc = tuple(np.ascontiguousarray(Cc[:, i]) for i in range(3))
        Xf = (Ox, Oy, Oz)
        fo[wf] = cid[wf]; fd[wf] = 0.0
        changedFaces = wf.copy()
        maxIter = nC + 1
        it = 0
        while it < maxIter:
            # faceToCell
            F = changedFaces
            nb = np.where(F < nI, nei[np.minimum(F, max(nI - 1, 0))] if nI else -1, -1)
            tgt = np.stack([own[F], nb], axis=1).ravel()
            src = np.repeat(F, 2)
            ok = tgt >= 0
            tgt, src = tgt[ok], src[ok]
            changedCells = sweep(tgt, fo[src], Xc, co, cd, markC)
            if not len(changedCells):
                break
            # cellToFace
            ix, pos = _csr_expand(cf_off, changedCells)
            changedFaces = sweep(cf_idx[ix], co[changedCells][pos], Xf, fo, fd, markF)
            it += 1
            if not len(changedFaces):
                break
        valid = cd > -SMALL
        return np.where(valid, np.sqrt(np.where(valid, cd, 0.0)), cd)


# ---- small field algebra helpers ---------------------------------------------------------------------------------

def _symm_magsqr2(g):
    """2*magSqr(symm(T)) for T (..., 3, 3)."""
    s = 0.5 * (g + np.swapaxes(g, -1, -2))
    return 2 * (s * s).sum(axis=(-1, -2))


def _gbynu0(g):
    """T && devTwoSymm(T)."""
    tr = (2.0 / 3.0) * (g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2])
    d = g + np.swapaxes(g, -1, -2)
    for i in range(3):
        d[..., i, i] = 2 * g[..., i, i] - tr
    return (g * d).sum(axis=(-1, -2))


# ---- the models -------------------------------------------------------------------------------------------------

class RAS:
    """What the eddy-viscosity RAS models share: the fields, the RASModel floors, wall distances, the nut wall
    functions, the wall-cell treatment of omega / epsilon and bound(). A model names its transported fields in solve
    order (`solves`), builds its equations in correct() and its viscosity in correctNut()."""
    solves = ()
    # wall-function coefficients (wallFunctionCoefficients defaults)
    Cmu, kappa, E = 0.09, 0.41, 9.8

    rDeltaT = 0.0     # 1 / deltaT under `ddtSchemes default Euler`; 0 is steadyState

    def _ddt(self, eq, field):
        """fvm::ddt(field) with Euler in a steady solver: V / deltaT on the diagonal and times the field's value
        at the start of the iteration on the right-hand side. Nothing under steadyState."""
        if self.rDeltaT:
            eq += self.ops.Sp(self.rDeltaT, field)
            add_source(eq, self.ops.V * (self.rDeltaT * field.internal))

    def __init__(self, mesh, U, nu, case_dir, time="0", relax=None, wall_distance=None, ops=None, div=None,
                 fluid=None):
        # `fluid`: a compressible solver, whose rho, rho_b, mu and mu_b weight the equations (nu = mu / rho); None
        # for constant density, where nu is the one number, or a function of a patch name (None: the cells) under
        # interFoam, whose two phases differ in viscosity while the model's equations stay per unit mass
        self.mesh, self.U, self.fluid = mesh, U, fluid
        self.nu = nu if nu is None or callable(nu) else float(nu)
        if fluid is not None and not self.compressible:
            raise NotImplementedError(f"{type(self).__name__} with a variable density")
        # (bounded, scheme) of div(phi,<field>); pitzDaily's bounded Gauss limitedLinear 1 by default
        self.div = div or {n: (True, ("limitedLinear", 1.0)) for n in self.solves}
        self.ops = ops or FaceOps(mesh)
        d = Path(case_dir) / str(time)
        for n in self.names():
            f = VolField.read(mesh, d / n, registry=REGISTRY)
            f.name = n
            setattr(self, n, f)
        self.relax = relax or {n: 0.9 for n in self.solves}
        self.ras = _ras_dict(case_dir)
        self.wd = wall_distance or WallDistance(mesh)
        self.y, self.y_b = self.wd.y, self.wd.y_b

        self.yPlusLam = 11.0
        for _ in range(10):
            self.yPlusLam = math.log(max(self.E * self.yPlusLam, 1.0)) / self.kappa
        self.Cmu25 = self.Cmu ** 0.25

        # the two inlet conditions: constant once the patch velocity is (inletOutlet with valueFraction 1 on inflow)
        for n, b in (self.k.bc.items() if hasattr(self, "k") else ()):
            if isinstance(b, TurbulentIntensityKineticEnergyInlet):
                Up, Sf = np.asarray(U.bc[n].value, float), mesh.patch[n].Sf
                if not U.bc[n].fixes_value or ((Up * Sf).sum(axis=1) >= 0).any():
                    raise NotImplementedError(f"turbulentIntensityKineticEnergyInlet on patch {n}: implemented for "
                                              "a fixed velocity that flows in on every face")
                if getattr(U.bc[n], "mass", False):      # the velocity follows the density: updated with the k matrix
                    b.source = U.bc[n]
                else:
                    b.value = 1.5 * float(b.entry["intensity"]) ** 2 * (Up * Up).sum(axis=1)
        for n, b in (self.omega.bc.items() if hasattr(self, "omega") else ()):
            if isinstance(b, TurbulentMixingLengthFrequencyInlet):
                if not isinstance(self.k.bc[n], FixedValue) or isinstance(self.k.bc[n], KLowReWallFunction):
                    raise NotImplementedError(f"turbulentMixingLengthFrequencyInlet on patch {n}: implemented beside "
                                              "a fixed k on the same patch")
                b.value = np.sqrt(self.k.bc[n].value) / (self.Cmu25 * float(b.entry["mixingLength"]))
        for n, b in (self.epsilon.bc.items() if hasattr(self, "epsilon") else ()):
            if isinstance(b, TurbulentMixingLengthDissipationRateInlet):
                kb = self.k.bc[n]
                if not isinstance(kb, FixedValue) or isinstance(kb, KLowReWallFunction):
                    raise NotImplementedError(f"turbulentMixingLengthDissipationRateInlet on patch {n}: implemented "
                                              "beside a fixed k on the same patch")
                if getattr(kb, "source", None) is not None:
                    b.source = (kb, self.Cmu ** 0.75)
                else:
                    b.value = self.Cmu ** 0.75 * kb.value ** 1.5 / float(b.entry["mixingLength"])

    @classmethod
    def read_fields(cls, mesh, case_dir, time="0"):
        """The model with its fields as read and nothing else (SimpleFoam fields_only): no wall distance, no nut."""
        t = cls.__new__(cls)
        t.mesh = mesh
        for n in cls.names():
            f = VolField.read(mesh, Path(case_dir) / str(time) / n, registry=REGISTRY)
            f.name = n
            setattr(t, n, f)
        return t

    @classmethod
    def names(cls):
        """The model's fields in state order: the transported ones, last solved first, then nut."""
        return tuple(reversed(cls.solves)) + ("nut",)

    def fields(self):
        return [getattr(self, n) for n in self.names()]

    def validate(self, dtype):
        """Called once the solver has cast the fields to its scalar type (turbulence->validate())."""
        self.y = self.y.astype(dtype)
        self.y_b = {k: v.astype(dtype) for k, v in self.y_b.items()}

    ddt = None   # set by a transient solver: field -> its fvm::ddt matrix
    compressible = False   # True on a model whose equations carry the density (rhow)
    fluid = None           # the compressible solver; a model built without RAS.__init__ has none

    def nuc(self):
        """The laminar viscosity in the cells."""
        if callable(self.nu):
            return self.nu(None)
        if self.fluid is None:
            return self.nu
        th = getattr(self.fluid, "thermo", None)
        mu = th.mu0 if (th is not None and not th.sutherland) else self.fluid.mu
        return mu / self.fluid.rho

    def nub(self, n):
        """The laminar viscosity on patch n."""
        if callable(self.nu):
            return self.nu(n)
        if self.fluid is None:
            return self.nu
        th = getattr(self.fluid, "thermo", None)
        mu = th.mu0 if (th is not None and not th.sutherland) else self.fluid.mu_b[n]
        return mu / self.fluid.rho_b[n]

    def volume_flux(self, phi):
        """The volumetric flux of the flux the model is transported by: a compressible solver's is the mass flux,
        a mixture (interFoam) gives its own."""
        if self.fluid is None:
            return phi
        v = getattr(self.fluid, "volume_flux", None)
        return v if v is not None else self.ops.per(phi, self.ops.interp(self.fluid.rho, self.fluid.rho_b))

    def rhow(self, x):
        """A cell quantity times the density (itself for constant density, whose equations are per unit mass)."""
        return x if self.fluid is None else self.fluid.rho * x

    def transport(self, phi, f, D, D_b, weighted=False, grad_f=None):
        """ddt(f) + div(phi, f) - laplacian(D, f), the left side of every model equation (D: cell and patch values of
        the diffusivity; ddt only under a transient solver; weighted=True when D is already rho*diffusivity)."""
        from .simple import _div_with_grad
        ops = self.ops
        from .fields import InletOutlet
        has_uc = False
        for n, b in f.bc.items():           # kLowReWallFunction::updateCoeffs, when OpenFOAM builds the k matrix
            if isinstance(b, KLowReWallFunction):
                b.value = self.k_lowre_wall(n, b)
                has_uc = True
            elif getattr(b, "update_coeffs", None) is not None:
                # InletOutlet and _LaggedInlet update only w/ref in update_coeffs(), leaving b.value unchanged
                # until evaluate(), so the pre-computed grad_f remains bit-exact through laplacian().
                if not (getattr(self, "_reuse_grad", False)
                        and (type(b).update_coeffs is InletOutlet.update_coeffs or isinstance(b, _LaggedInlet))):
                    has_uc = True
        held_here = getattr(f, "grad_held", None) is None
        pre_held = held_here and grad_f is not None and not has_uc
        if pre_held:
            f.grad_held = grad_f
        gf_pair = None
        try:
            bounded, scheme = self.div[f.name]
            eq, gf_pair = _div_with_grad(ops, phi, f, scheme, bounded)
            if held_here and not pre_held and gf_pair is not None:
                f.grad_held = gf_pair
            if self.ddt is not None:
                eq += self.ddt(f)
            if self.fluid is not None and not weighted:
                D, D_b = self.fluid.rho * D, {n: self.fluid.rho_b[n] * v for n, v in D_b.items()}
            Df = ops.interp(D, D_b)
            if hasattr(ops, "sub_laplacian"):
                ops.sub_laplacian(eq, Df, f)             # eq -= laplacian, never whole
            else:
                eq -= ops.laplacian(Df, f)
            self._ddt(eq, f)
        finally:
            if held_here and (pre_held or gf_pair is not None):
                f.grad_held = None
        return eq

    def _small(self):
        """SMALL of the scalar type (RASModel.C floors default to it): 1e-15 double, 1e-6 float."""
        return SMALL if np.dtype(self.ops.dtype) == np.float64 else SMALL_F32

    def _wall_patches(self, f):
        """f's wall-function patches and their corner weights: 1 / (number of such faces on the face cell)."""
        names = [n for n, b in f.bc.items() if isinstance(b, OmegaWallFunction)]
        cnt = np.zeros(self.mesh.nCells)
        for n in names:
            np.add.at(cnt, self.mesh.patch[n].faceCells, 1.0)
        return names, {n: 1.0 / cnt[self.mesh.patch[n].faceCells] for n in names}

    def _bvals(self, f):
        return {n: b.value for n, b in f.bc.items()}

    def nutk_wall(self, name):
        """nutkWallFunction::calcNut (stepwise)."""
        p = self.mesh.patch[name]
        y = self.wd.near[name]
        k = self.k.internal[p.faceCells]
        nu = self.nub(name)
        yPlus = self.Cmu25 * y * np.sqrt(k) / nu
        nutLog = nu * yPlus * self.kappa / np.log(np.maximum(self.E * yPlus, 1 + 1e-4))
        nutw = np.where(yPlus > self.yPlusLam, nutLog, nu)
        return nutw - nu

    def nutk_rough_wall(self, name, nutw):
        """nutkRoughWallFunction::calcNut: the log law with E divided by the roughness function above KsPlus 2.25,
        kept between a half and twice the larger of the previous value and nu."""
        b, nu = self.nut.bc[name], self.nub(name)
        uStar = self.Cmu25 * np.sqrt(self.k.internal[self.mesh.patch[name].faceCells])
        yPlus, KsPlus = uStar * self.wd.near[name] / nu, uStar * b.Ks / nu
        Kr = np.maximum(KsPlus, 2.25)
        fn = np.where(Kr < 90.0, np.power((Kr - 2.25) / 87.75 + b.Cs * Kr, _sin(0.4258 * (np.log(Kr) - 0.811))),
                      1.0 + b.Cs * Kr)
        Edash = np.where(KsPlus > 2.25, self.E / fn, self.E)
        lim = np.maximum(nutw, nu)
        return np.maximum(np.minimum(nu * (yPlus * self.kappa / np.log(np.maximum(Edash * yPlus, 1 + 1e-4)) - 1.0),
                                     2.0 * lim), 0.5 * lim)

    def nutU_wall(self, name):
        """nutUWallFunction::calcNut (stepwise) with calcYPlus: yPlus from the wall-parallel speed by at most ten
        steps of yp = (kappa Re + yp) / (1 + log(E yp)), a face stopping once its step is under 1 % of yPlusLam."""
        p = self.mesh.patch[name]
        y, nu = self.wd.near[name], self.nub(name)
        d = self.U.internal[p.faceCells] - self.U.bc[name].value
        kappaRe = self.kappa * np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2) * y / nu
        yp = self.yPlusLam + 0.0 * kappaRe
        live = yp > 0
        for _ in range(10):
            new = (kappaRe + yp) / (1.0 + np.log(self.E * yp))
            step = np.abs((new - yp) / self.yPlusLam)
            yp = np.where(live, new, yp)
            live = live & (step > 0.01)
        yPlus = np.maximum(0.0, yp)
        nutLog = nu * yPlus * self.kappa / np.log(np.maximum(self.E * yPlus, 1 + 1e-4))
        return np.where(yPlus > self.yPlusLam, nutLog, nu) - nu

    def nutU_spalding(self, name, nutw):
        """nutUSpaldingWallFunction::calcNut: Newton on Spalding's law for uTau from the current nutw (maxIter steps,
        a face stopping once |du/u| <= tolerance: a frozen lane, so it traces). With a tolerance other than the
        default 0.01, a face whose one-step error is already under it keeps its nutw."""
        b = self.nut.bc[name]
        maxIter = int(_entry_scalar(b.entry, "maxIter", 10))
        tolerance = _entry_scalar(b.entry, "tolerance", 0.01)
        Uw = self.U.bc[name]
        g = Uw.snGrad()
        magGradU = np.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2 + g[:, 2] ** 2)
        d = self.U.internal[self.mesh.patch[name].faceCells] - Uw.value
        magUp = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        tiny = ROOTVSMALL if magGradU.dtype == np.float64 else 1e-18
        uTau, _ = self._spalding_uTau(name, nutw, magGradU, magUp, maxIter, tolerance, tiny)
        out = np.maximum(0.0, uTau * uTau / (magGradU + tiny) - self.nu)
        if tolerance != 0.01:
            _, err = self._spalding_uTau(name, nutw, magGradU, magUp, 1, tolerance, tiny)
            out = np.where(err < tolerance, nutw, out)
        return out

    def nutU_blended(self, name, nutw):
        """nutUBlendedWallFunction::calcNut: uTau from the current nutw by at most ten averaged steps toward
        (uTauVis^n + uTauLog^n)^(1/n), a face stopping once its relative step is under 0.001 (a frozen lane)."""
        n = _entry_scalar(self.nut.bc[name].entry, "n", 4.0)
        y, nuw = self.wd.near[name], self.nub(name)
        Uw = self.U.bc[name]
        g = Uw.snGrad()
        magGradU = np.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2 + g[:, 2] ** 2)
        d = self.U.internal[self.mesh.patch[name].faceCells] - Uw.value
        nf = self.mesh.patch[name].nf
        d = d - nf * (d[:, 0] * nf[:, 0] + d[:, 1] * nf[:, 1] + d[:, 2] * nf[:, 2])[:, None]
        magUp = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        tiny = ROOTVSMALL if magGradU.dtype == np.float64 else 1e-18
        ut = np.sqrt((nutw + nuw) * magGradU)
        live = ut > tiny
        for _ in range(10):
            u = np.where(live, ut, 1.0)
            yPlus = y * u / nuw
            uTauVis = magUp / yPlus
            uTauLog = self.kappa * magUp / np.log(np.maximum(self.E * yPlus, 1 + 1e-4))
            new = (uTauVis ** n + uTauLog ** n) ** (1.0 / n)
            err = np.abs(u - new) / (u + tiny)
            ut = np.where(live, 0.5 * (u + new), ut)
            live = live & (err > 0.001)
        return np.maximum(0.0, ut * ut / (magGradU + tiny) - nuw)

    def _spalding_uTau(self, name, nutw, magGradU, magUp, maxIter, tolerance, tiny):
        """calcUTau: (uTau, err of the last step taken; 0 on faces that never started)."""
        y, nuw, kappa, E = self.wd.near[name], self.nu, self.kappa, self.E
        ut = np.sqrt((nutw + nuw) * magGradU)
        live = started = ut > tiny
        err = np.zeros_like(ut)
        for _ in range(maxIter):
            u = np.where(live, ut, 1.0)
            kUu = np.minimum(kappa * magUp / u, 50.0)
            fkUu = np.exp(kUu) - 1.0 - kUu * (1.0 + 0.5 * kUu)
            f = -u * y / nuw + magUp / u + (fkUu - kUu ** 3 / 6.0) / E
            df = y / nuw + magUp / (u * u) + kUu * fkUu / (E * u)
            new = u + f / df
            err = np.where(live, np.abs((u - new) / u), err)
            ut = np.where(live, new, ut)
            live = live & (ut > tiny) & (err > tolerance)
        return np.where(started, np.maximum(ut, 0.0), 0.0), err

    def wall_update(self, f, names, weights, G, value):
        """omegaWallFunction / epsilonWallFunction::updateCoeffs on f's wall-function patches `names`: sets the
        wall-cell G (from the log law) and f, and the patch values. value(w, y, k, sqrt k) is one face's share of
        its cell's value (w: the corner weight)."""
        update_coeffs(f)     # f.boundaryFieldRef().updateCoeffs() reaches every patch of f, not only the walls
        m = self.mesh
        k = self.k.internal
        G0 = np.zeros_like(k, dtype=float)
        f0 = np.zeros_like(k, dtype=float)
        for n in names:
            p = m.patch[n]
            fc = p.faceCells
            w = weights[n]
            y = self.wd.near[n]
            nutw = self.nut.bc[n].value
            nuw = self.nuw = self.nub(n)      # read by value()
            sk = np.sqrt(k[fc])
            share = value(w, y, k[fc], sk)
            magGradUw = np.linalg.norm(self.U.bc[n].snGrad(), axis=1)
            Gw = w * (nutw + nuw) * magGradUw * self.Cmu25 * sk / (self.kappa * y)
            if getattr(f.bc[n], "low", False):       # epsilonWallFunction lowReCorrection
                yPlus = self.Cmu25 * y * sk / nuw
                share = np.where(yPlus < self.yPlusLam, w * 2.0 * k[fc] * nuw / (y * y), share)
                Gw = np.where(yPlus < self.yPlusLam, 0.0, Gw)
            np.add.at(f0, fc, share)
            np.add.at(G0, fc, Gw)
        for n in names:
            fc = m.patch[n].faceCells
            f.bc[n].value = f0[fc].copy()
        for n in names:
            fc = m.patch[n].faceCells
            G[fc] = G0[fc]
            f.internal[fc] = f0[fc]

    def nut_patches(self, calc):
        """nut's patch values after the model assigned nut: the wall functions evaluate, fixedValue patches ignore
        the assignment, every other patch takes the model's expression calc(patch name)."""
        for n, b in self.nut.bc.items():
            if isinstance(b, NutkRoughWallFunction):
                b.value = self.nutk_rough_wall(n, b.value)
            elif isinstance(b, NutkWallFunction):
                b.value = self.nutk_wall(n)
            elif isinstance(b, NutUWallFunction):
                b.value = self.nutU_wall(n)
            elif isinstance(b, NutUSpaldingWallFunction):
                b.value = self.nutU_spalding(n, b.value)
            elif isinstance(b, NutUBlendedWallFunction):
                b.value = self.nutU_blended(n, b.value)
            elif isinstance(b, FixedValue):
                pass  # fixedValue patches ignore assignment
            elif isinstance(b, FixedGradient):
                b.evaluate()   # zeroGradient, and slip / symmetry on a scalar: the cell's nut (correctBoundaryConditions)
            else:
                b.value = calc(n)

    def k_lowre_wall(self, name, b):
        """kLowReWallFunction::updateCoeffs: k on the wall from the wall cell's k (log law above yPlusLam, the
        low-Reynolds fit below), never under SMALL."""
        kc = self.k.internal[self.mesh.patch[name].faceCells]
        uTau = self.Cmu25 * np.sqrt(kc)
        yPlus = uTau * self.wd.near[name] / self.nu
        log = b.Ck / self.kappa * np.log(np.maximum(yPlus, SMALL)) + b.Bk
        low = 2400.0 / b.Ceps2 ** 2 * (1.0 / (yPlus + b.C) ** 2 + 2.0 * yPlus / b.C ** 3 - 1.0 / b.C ** 2)
        return np.maximum(np.where(yPlus > self.yPlusLam, log, low) * (uTau * uTau), SMALL)

    def bound(self, f, lb):
        """bound(): cells below lb get max(average of max(f, lb) over the faces, lb) where f <= 0."""
        vals = [f.internal] + [b.value for b in f.bc.values()]
        if min(v.min() for v in vals if v.size) >= lb:
            return
        self._bound_apply(f, lb)

    def _bound_apply(self, f, lb):
        """bound() without its early return; a no-op when nothing is below lb (what a traced program runs)."""
        x = f.internal
        if hasattr(x, "space"):
            # when every real cell has x > 0, (-x >= 0) is 0 everywhere so the face-average gather is dead: jump over it
            from ..resident.krylov import Var
            tr = x.tr
            done = tr.new_label()
            out = Var(np.maximum(x, lb))
            bad = np.where(x > 0.0, 0.0, 1.0).sum()
            tr.jumpif((bad <= 0.0).c[()], done)
            av = self.ops.face_average(self.ops.interp(out.t, {n: np.maximum(b.value, lb) for n, b in f.bc.items()}))
            out.set(np.maximum(np.maximum(x, av * (-x >= 0)), lb))
            tr.label(done)
            f.internal[:] = out.t
        else:
            xm = np.maximum(x, lb)
            av = self.ops.face_average(self.ops.interp(xm, {n: np.maximum(b.value, lb) for n, b in f.bc.items()}))
            f.internal[:] = np.maximum(np.maximum(x, av * (-x >= 0)), lb)
        for b in f.bc.values():
            if not isinstance(b, FixedValue):
                b.value = np.maximum(b.value, lb)

    def nuEff(self):
        """nut + nu as a face value: linear interpolation of the cell field, patch values on patches."""
        return self.ops.interp(self.nut.internal + self.nu, {n: b.value + self.nu for n, b in self.nut.bc.items()})


class KOmegaSST(RAS):
    solves = ("omega", "k")
    compressible = True
    alphaK1, alphaK2 = 0.85, 1.0
    alphaOmega1, alphaOmega2 = 0.5, 0.856
    gamma1, gamma2 = 5.0 / 9.0, 0.44
    beta1, beta2 = 0.075, 0.0828
    betaStar = 0.09
    a1, b1, c1 = 0.31, 1.0, 10.0
    kMin = omegaMin = SMALL   # RASModel defaults in double precision; __init__ sets the instance's
    wf_beta1 = 0.075   # omegaWallFunction beta1
    wf_n = 2.0         # omegaWallFunction binomial exponent

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # RASModel.C: kMin and omegaMin are SMALL unless the RAS dictionary sets them, and SMALL follows the scalar
        # type (1e-15 double, 1e-6 float). omega's floor has to follow it: the step divides by omega twice ((F1 - 1)
        # CD / omega with CD = 2 alphaOmega2 (grad k . grad omega) / omega), so a cell that bound() leaves at the
        # floor comes back near 1 / floor one iteration later. From 1e-15 that is 1e18, the residual of the next
        # omega solve squares to 1e52 and the first Krylov dot product leaves fp32 (3.4e38): inf, then NaN in every
        # field. k is in no denominator of the step, and a healthy run carries k below 1e-6, so kMin keeps the
        # double-precision value in both precisions.
        self.kMin = _floor(self.ras, "kMin", SMALL)
        self.omegaMin = _floor(self.ras, "omegaMin", self._small())
        self.owf, self.cornerWeights = self._wall_patches(self.omega)

        # constructor: bound(k), bound(omega); simpleFoam then calls turbulence->validate() = correctNut()
        self.bound(self.k, self.kMin)
        self.bound(self.omega, self.omegaMin)
        self.correctNut()

    # ---- pieces -------------------------------------------------------------------------------------------------
    def _f1_eval(self, k, om, y, cd, nu):
        sk = np.sqrt(k)
        omy = om * y
        y2 = y * y
        t2 = 500.0 * nu / (y2 * om)
        cdp = np.maximum(cd, 1.0e-10)
        arg1 = np.minimum(np.minimum(np.maximum((1.0 / self.betaStar) * sk / omy, t2),
                                     (4 * self.alphaOmega2) * k / (cdp * y2)), 10.0)
        return np.tanh(arg1 ** 4), sk, omy, t2

    def _f2_eval(self, k, om, y, nu):
        arg2 = np.minimum(np.maximum((2.0 / self.betaStar) * np.sqrt(k) / (om * y),
                                     500.0 * nu / (y * y * om)), 100.0)
        return np.tanh(arg2 * arg2)

    def F1(self, CD, CD_b, nu=None, nub=None):
        nu = self.nuc() if nu is None else nu
        kb, ob = self._bvals(self.k), self._bvals(self.omega)
        f1, _, _, _ = self._f1_eval(self.k.internal, self.omega.internal, self.y, CD, nu)
        f1_b = {n: self._f1_eval(kb[n], ob[n], self.y_b[n], CD_b[n],
                                 self.nub(n) if nub is None else nub[n])[0] for n in kb}
        return f1, f1_b

    def F2(self, nu=None, nub=None):
        nu = self.nuc() if nu is None else nu
        kb, ob = self._bvals(self.k), self._bvals(self.omega)
        return (self._f2_eval(self.k.internal, self.omega.internal, self.y, nu),
                {n: self._f2_eval(kb[n], ob[n], self.y_b[n],
                                  self.nub(n) if nub is None else nub[n]) for n in kb})

    def correctNut(self, S2=None, S2_b=None, sqrtS2=None, nu=None, nub=None):
        if S2 is None and sqrtS2 is None:
            g, gb = self.ops.grad(self.U)
            S2, S2_b = _symm_magsqr2(g), {n: _symm_magsqr2(v) for n, v in gb.items()}
        if sqrtS2 is None:
            sqrtS2 = np.sqrt(S2)
        nu = self.nuc() if nu is None else nu
        F2 = self._f2_eval(self.k.internal, self.omega.internal, self.y, nu)
        kb, ob = self._bvals(self.k), self._bvals(self.omega)
        self.nut.internal[:] = self.a1 * self.k.internal / np.maximum(self.a1 * self.omega.internal,
                                                                     self.b1 * F2 * sqrtS2)
        def _patch_nut(n):
            f2n = self._f2_eval(kb[n], ob[n], self.y_b[n], self.nub(n) if nub is None else nub[n])
            return self.a1 * kb[n] / np.maximum(self.a1 * ob[n], self.b1 * f2n * np.sqrt(S2_b[n]))
        self.nut_patches(_patch_nut)

    def _gbynu(self, GbyNu0, F23, sqrtS2, om):
        return np.minimum(GbyNu0, (self.c1 / self.a1) * self.betaStar * om
                          * np.maximum(self.a1 * om, self.b1 * F23 * sqrtS2))

    def _epsilon_by_k(self, F1, gU, om):
        return self.betaStar * om

    # ---- kOmegaSSTBase::correct ------------------------------------------------------------------------------------
    def correct(self, phi, solver):
        m = self.mesh
        k, omega, nut = self.k, self.omega, self.nut
        nu, rhow = self.nuc(), self.rhow
        nub = {n: self.nub(n) for n in k.bc}

        ops = self.ops
        # the volumetric flux's divergence
        divU = ops.surface_integrate(self.volume_flux(phi))
        gU, gUb = ops.grad(self.U)
        self.U._last_grad = (gU, gUb)
        S2, S2_b = _symm_magsqr2(gU), {n: _symm_magsqr2(v) for n, v in gUb.items()}
        GbyNu0 = _gbynu0(gU)
        G = nut.internal * GbyNu0

        def omega_wall(w, y, k, sk):   # binomial blending, n = 2
            omegaVis = w * 6.0 * self.nuw / (self.wf_beta1 * (y * y))
            omegaLog = w * sk / (self.Cmu25 * self.kappa * y)
            return np.power(np.power(omegaVis, self.wf_n) + np.power(omegaLog, self.wf_n), 1.0 / self.wf_n)
        self.wall_update(omega, self.owf, self.cornerWeights, G, omega_wall)

        gk, gkb = ops.grad(k)
        go, gob = ops.grad(omega)
        kb, ob = self._bvals(k), self._bvals(omega)
        om = omega.internal
        CD = (2 * self.alphaOmega2) * _dot(gk, go) / om
        CD_b = {n: (2 * self.alphaOmega2) * _dot(gkb[n], gob[n]) / ob[n] for n in gkb}
        F1, sk, omy, t2 = self._f1_eval(k.internal, om, self.y, CD, nu)
        F1_b = {n: self._f1_eval(kb[n], ob[n], self.y_b[n], CD_b[n], nub[n])[0] for n in kb}
        arg2 = np.minimum(np.maximum((2.0 / self.betaStar) * sk / omy, t2), 100.0)
        F23 = np.tanh(arg2 * arg2)

        # ---- omega equation
        gamma = F1 * (self.gamma1 - self.gamma2) + self.gamma2
        beta = F1 * (self.beta1 - self.beta2) + self.beta2
        sqrtS2 = np.sqrt(S2)
        GbyNu = self._gbynu(GbyNu0, F23, sqrtS2, om)
        aO = F1 * (self.alphaOmega1 - self.alphaOmega2) + self.alphaOmega2
        aO_b = {n: v * (self.alphaOmega1 - self.alphaOmega2) + self.alphaOmega2 for n, v in F1_b.items()}
        if self.fluid is not None:
            th = getattr(self.fluid, "thermo", None)
            rho_nut = self.fluid.rho * nut.internal
            rho_nut_b = {n: self.fluid.rho_b[n] * nut.bc[n].value for n in aO_b}
            if th is not None and not th.sutherland:
                mu_c = th.mu0
                D = aO * rho_nut + mu_c
                D_b = {n: aO_b[n] * rho_nut_b[n] + mu_c for n in aO_b}
            else:
                D = aO * rho_nut + self.fluid.mu
                D_b = {n: aO_b[n] * rho_nut_b[n] + self.fluid.mu_b[n] for n in aO_b}
            eq = self.transport(phi, omega, D, D_b, weighted=True, grad_f=(go, gob))
        else:
            D = aO * nut.internal + nu
            D_b = {n: aO_b[n] * nut.bc[n].value + nub[n] for n in aO_b}
            eq = self.transport(phi, omega, D, D_b, grad_f=(go, gob))
        add_source(eq, ops.V * rhow(gamma * GbyNu))
        eq += ops.SuSp(rhow((2.0 / 3.0) * gamma * divU), omega)
        eq += ops.Sp(rhow(beta * om), omega)
        eq += ops.SuSp(rhow((F1 - 1.0) * CD / om), omega)
        eq.relax(self.relax["omega"])
        for n in self.owf:   # boundaryManipulate: omegaWallFunction::manipulateMatrix
            fc = m.patch[n].faceCells
            eq.setValues(fc)
        self.res_omega = solver(eq, "omega")
        omega.correct_bc()
        self.bound(omega, self.omegaMin)

        # ---- k equation
        aK = F1 * (self.alphaK1 - self.alphaK2) + self.alphaK2
        aK_b = {n: v * (self.alphaK1 - self.alphaK2) + self.alphaK2 for n, v in F1_b.items()}
        if self.fluid is not None:
            if th is not None and not th.sutherland:
                D = aK * rho_nut + mu_c
                D_b = {n: aK_b[n] * rho_nut_b[n] + mu_c for n in aK_b}
            else:
                D = aK * rho_nut + self.fluid.mu
                D_b = {n: aK_b[n] * rho_nut_b[n] + self.fluid.mu_b[n] for n in aK_b}
            eq = self.transport(phi, k, D, D_b, weighted=True, grad_f=(gk, gkb))
        else:
            D = aK * nut.internal + nu
            D_b = {n: aK_b[n] * nut.bc[n].value + nub[n] for n in aK_b}
            eq = self.transport(phi, k, D, D_b, grad_f=(gk, gkb))
        om = omega.internal
        eq_src = np.minimum(G, (self.c1 * self.betaStar) * k.internal * om)
        add_source(eq, ops.V * rhow(eq_src))
        eq += ops.SuSp(rhow((2.0 / 3.0) * divU), k)
        eq += ops.Sp(rhow(self._epsilon_by_k(F1, gU, om)), k)
        eq.relax(self.relax["k"])
        self.res_k = solver(eq, "k")
        k.correct_bc()
        self.bound(k, self.kMin)

        self.correctNut(S2, S2_b, sqrtS2=sqrtS2, nu=nu, nub=nub)
        return {"omega": self.res_omega, "k": self.res_k}


class KEpsilon(RAS):
    """Standard k-epsilon (RAS/kEpsilon/kEpsilon.C, default coefficients) with epsilonWallFunction (stepwise
    blending, no lowReCorrection: the log-law value in every wall cell)."""
    solves = ("epsilon", "k")
    compressible = True
    C1, C2, C3 = 1.44, 1.92, 0.0
    sigmak, sigmaEps = 1.0, 1.3

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # RASModel.C: kMin and epsilonMin are SMALL unless the RAS dictionary sets them. Both keep the double-precision
        # value in fp32: the epsilon of a slow buoyant flow lies below the single-precision SMALL (hotRoom 5e-9), and a
        # floor of 1e-6 there takes k to its floor too and the walls go laminar. A cell left at the floor does in fp32
        # what it does in fp64 (it recovers on squareBend and diverges on pitzDaily in both), unlike omega's.
        self.kMin = _floor(self.ras, "kMin", SMALL)
        self.epsilonMin = _floor(self.ras, "epsilonMin", SMALL)
        self.ewf, self.cornerWeights = self._wall_patches(self.epsilon)
        self.Cmu75 = self.Cmu ** 0.75
        self.bound(self.k, self.kMin)
        self.bound(self.epsilon, self.epsilonMin)
        self.correctNut()

    def correctNut(self):
        kb, eb = self._bvals(self.k), self._bvals(self.epsilon)
        self.nut.internal[:] = self.Cmu * (self.k.internal * self.k.internal) / self.epsilon.internal
        self.nut_patches(lambda n: self.Cmu * (kb[n] * kb[n]) / eb[n])

    def _eq(self, phi, f, sigma):
        """The transport of f with diffusivity nut / sigma + nu."""
        nut = self.nut
        return self.transport(phi, f, nut.internal / sigma + self.nuc(),
                              {n: b.value / sigma + self.nub(n) for n, b in nut.bc.items()})

    def correct(self, phi, solver):
        ops, k, epsilon = self.ops, self.k, self.epsilon
        rhow = self.rhow
        # the volumetric flux's divergence
        divU = ops.surface_integrate(self.volume_flux(phi))
        gU, _ = ops.grad(self.U)
        GbyNu = _gbynu0(gU)
        G = self.nut.internal * GbyNu
        self.wall_update(epsilon, self.ewf, self.cornerWeights, G,
                         lambda w, y, k, sk: w * self.Cmu75 * (k * sk) / (self.kappa * y))

        eq = self._eq(phi, epsilon, self.sigmaEps)
        add_source(eq, ops.V * rhow((self.C1 * self.Cmu) * GbyNu * k.internal))
        eq += ops.SuSp(rhow(((2.0 / 3.0) * self.C1 - self.C3) * divU), epsilon)
        eq += ops.Sp(rhow(self.C2 * epsilon.internal / k.internal), epsilon)
        eq.relax(self.relax["epsilon"])
        for n in self.ewf:   # boundaryManipulate: epsilonWallFunction::manipulateMatrix
            eq.setValues(self.mesh.patch[n].faceCells)
        res = {"epsilon": solver(eq, "epsilon")}
        epsilon.correct_bc()
        self.bound(epsilon, self.epsilonMin)

        eq = self._eq(phi, k, self.sigmak)
        add_source(eq, ops.V * rhow(G))
        eq += ops.SuSp(rhow((2.0 / 3.0) * divU), k)
        eq += ops.Sp(rhow(epsilon.internal / k.internal), k)
        eq.relax(self.relax["k"])
        res["k"] = solver(eq, "k")
        k.correct_bc()
        self.bound(k, self.kMin)

        self.correctNut()
        return res


def _rke_invariants(g):
    """Of a velocity gradient, with S = devSymm(g): S2 = 2 |S|^2, (S & S) && S, |skew(g)|^2."""
    S = [[0.5 * (g[..., i, j] + g[..., j, i]) for j in range(3)] for i in range(3)]
    tr3 = (g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2]) / 3.0
    for i in range(3):
        S[i][i] = S[i][i] - tr3
    S2 = 2.0 * sum(S[i][j] * S[i][j] for i in range(3) for j in range(3))
    SS = [[sum(S[i][m] * S[m][j] for m in range(3)) for j in range(3)] for i in range(3)]
    S3 = sum(SS[i][j] * S[i][j] for i in range(3) for j in range(3))
    W2 = sum((0.5 * (g[..., i, j] - g[..., j, i])) ** 2 for i in range(3) for j in range(3))
    return S2, S3, W2


def _cos_third_acos(x, steps=5):
    """cos(acos(x) / 3) for x in [-1, 1] from + - * / sqrt alone, so it traces to the device without a trigonometric
    kernel. c = cos(acos(a) / 3) is the largest root of 4 c^3 - 3 c = a; for a = |x| it lies in [cos(pi/6), 1], where
    Newton on d = 1 - c from d = 0 descends monotonically and five steps reach fp64 rounding. For x < 0 the root
    wanted is the larger root of the quadratic left after dividing out -c, (c + sqrt(3 d (2 - d))) / 2."""
    a = np.abs(x)
    r = 1.0 - a
    d = 0.0 * a
    for _ in range(steps):
        d = d - (r - d * (9.0 - d * (12.0 - 4.0 * d))) / (-9.0 + d * (24.0 - 12.0 * d))
    c = 1.0 - d
    return np.where(x >= 0.0, c, 0.5 * (c + np.sqrt(3.0 * d * (2.0 - d))))


class RealizableKE(KEpsilon):
    """Realizable k-epsilon (RAS/realizableKE/realizableKE.C, default coefficients): Cmu is a function of the strain
    and rotation rates, the epsilon source is C1 |S| epsilon with C1 from eta = |S| k / epsilon."""
    compressible = False      # its own correct() is the incompressible form

    A0, C2 = 4.0, 1.9
    sigmak, sigmaEps = 1.0, 1.2

    def _nut(self, g, k, epsilon):
        S2, S3, W2 = _rke_invariants(g)
        # Python floats, not np.float64 scalars: numpy 2 promotes a float32 array times np.float64 to float64
        W = 8.0 ** 0.5 * S3 / (np.sqrt(S2) * S2 + self._small())
        As = 6.0 ** 0.5 * _cos_third_acos(np.minimum(np.maximum(6.0 ** 0.5 * W, -1.0), 1.0))   # sqrt 6 cos(phis)
        Us = np.sqrt(S2 / 2.0 + W2)
        return 1.0 / (self.A0 + As * Us * k / epsilon) * (k * k) / epsilon

    def correctNut(self, g=None, gb=None):
        if g is None:
            g, gb = self.ops.grad(self.U)
        kb, eb = self._bvals(self.k), self._bvals(self.epsilon)
        self.nut.internal[:] = self._nut(g, self.k.internal, self.epsilon.internal)
        self.nut_patches(lambda n: self._nut(gb[n], kb[n], eb[n]))

    def correct(self, phi, solver):
        ops, k, epsilon = self.ops, self.k, self.epsilon
        divU = ops.surface_integrate(phi)
        gU, gUb = ops.grad(self.U)
        magS = np.sqrt(_rke_invariants(gU)[0])
        eta = magS * k.internal / epsilon.internal
        C1 = np.maximum(eta / (5.0 + eta), 0.43)
        G = self.nut.internal * _gbynu0(gU)
        self.wall_update(epsilon, self.ewf, self.cornerWeights, G,
                         lambda w, y, k, sk: w * self.Cmu75 * (k * sk) / (self.kappa * y))

        eq = self._eq(phi, epsilon, self.sigmaEps)
        add_source(eq, ops.V * (C1 * magS * epsilon.internal))
        eq += ops.Sp(self.C2 * epsilon.internal / (k.internal + np.sqrt(self.nu * epsilon.internal)), epsilon)
        eq.relax(self.relax["epsilon"])
        for n in self.ewf:   # boundaryManipulate: epsilonWallFunction::manipulateMatrix
            eq.setValues(self.mesh.patch[n].faceCells)
        res = {"epsilon": solver(eq, "epsilon")}
        epsilon.correct_bc()
        self.bound(epsilon, self.epsilonMin)

        eq = self._eq(phi, k, self.sigmak)
        add_source(eq, ops.V * G)
        eq += ops.SuSp((2.0 / 3.0) * divU, k)
        eq += ops.Sp(epsilon.internal / k.internal, k)
        eq.relax(self.relax["k"])
        res["k"] = solver(eq, "k")
        k.correct_bc()
        self.bound(k, self.kMin)

        self.correctNut(gU, gUb)
        return res


class SpalartAllmaras(RAS):
    """Spalart-Allmaras one-equation model (Base/SpalartAllmaras/SpalartAllmarasBase.C, default coefficients, no ft2
    term): nuTilda transported, d = the wall distance."""
    solves = ("nuTilda",)
    sigmaNut, Cb1, Cb2 = 0.66666, 0.1355, 0.622
    Cw2, Cw3, Cv1, Cs = 0.3, 2.0, 7.1, 0.3

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.Cw1 = self.Cb1 / self.kappa ** 2 + (1.0 + self.Cb2) / self.sigmaNut
        self.correctNut()

    def fv1(self, nuTilda):
        chi = nuTilda / self.nu
        chi3 = chi * chi * chi
        return chi, chi3 / (chi3 + self.Cv1 ** 3)

    def correctNut(self):
        nt = self.nuTilda
        self.nut.internal[:] = nt.internal * self.fv1(nt.internal)[1]
        self.nut_patches(lambda n: nt.bc[n].value * self.fv1(nt.bc[n].value)[1])

    def _dTilda(self, chi, fv1, gU):
        return self.y

    def correct(self, phi, solver):
        ops, nt, nu = self.ops, self.nuTilda, self.nu
        x = nt.internal
        chi, fv1 = self.fv1(x)
        gU, _ = ops.grad(self.U)
        w = gU - np.swapaxes(gU, -1, -2)                       # 2 skew(grad U)
        Omega = np.sqrt(0.5 * (w * w).sum(axis=(-1, -2)))      # sqrt(2) |skew(grad U)|
        d = self._dTilda(chi, fv1, gU)
        kd2 = (self.kappa * d) ** 2
        fv2 = 1.0 - chi / (1.0 + chi * fv1)
        Stilda = np.maximum(Omega + fv2 * x / kd2, self.Cs * Omega)
        r = np.minimum(x / (np.maximum(Stilda, self._small()) * kd2), 10.0)
        r2 = r * r
        g = r + self.Cw2 * (r2 * r2 * r2 - r)
        g2 = g * g
        fw = g * np.power((1.0 + self.Cw3 ** 6) / (g2 * g2 * g2 + self.Cw3 ** 6), 1.0 / 6.0)
        gn, _ = ops.grad(nt)

        eq = self.transport(phi, nt, (x + nu) / self.sigmaNut, {n: (b.value + nu) / self.sigmaNut for n, b in nt.bc.items()})
        add_source(eq, ops.V * ((self.Cb2 / self.sigmaNut) * _dot(gn, gn) + self.Cb1 * Stilda * x))
        eq += ops.Sp(self.Cw1 * fw * x / (d * d), nt)
        eq.relax(self.relax["nuTilda"])
        res = {"nuTilda": solver(eq, "nuTilda")}
        nt.correct_bc()
        self.bound(nt, 0.0)
        self.correctNut()
        return res


# ---- LES & DES ----------------------------------------------------------------------------------------------------

def _les_dict(case_dir):
    from . import foamio
    for name in ("turbulenceProperties", "momentumTransport"):
        f = Path(case_dir) / "constant" / name
        if f.exists():
            return foamio.read_dict(f).get("LES", {})
    return {}


def cube_root_vol_delta(mesh, les):
    """LES delta `cubeRootVol`: deltaCoeff cbrt(V); on a 2-D case (one empty direction) OpenFOAM takes
    deltaCoeff sqrt(V / thickness) with the thickness of the bounding box in that direction."""
    coeff = _entry_scalar(les.get("cubeRootVolCoeffs", {}), "deltaCoeff", 1.0)
    empty = np.flatnonzero(~np.asarray(mesh.solutionD, bool))
    if empty.size == 0:
        return coeff * np.cbrt(mesh.V)
    if empty.size > 1:
        raise NotImplementedError("LES delta cubeRootVol on a case with two empty directions")
    span = np.ptp(mesh.points[:, empty[0]])
    return coeff * np.sqrt(mesh.V / span)


def max_delta_xyz(mesh, les):
    """LES delta `maxDeltaxyz`: deltaCoeff * max over a cell's faces of |n_f . (Cf - C)|, default deltaCoeff 2."""
    coeff = _entry_scalar(les.get("maxDeltaxyzCoeffs", {}), "deltaCoeff", 2.0)
    Sf = mesh.allSf
    n = Sf / np.sqrt((Sf * Sf).sum(axis=1, keepdims=True))
    dmax = np.zeros(mesh.nCells)
    own = mesh.owner
    np.maximum.at(dmax, own, np.abs(((mesh.allCf - mesh.C[own]) * n).sum(axis=1)))
    nI = mesh.nInternalFaces
    if nI:
        nei = mesh.neighbour
        np.maximum.at(dmax, nei, np.abs(((mesh.allCf[:nI] - mesh.C[nei]) * n[:nI]).sum(axis=1)))
    return coeff * dmax


def les_delta(mesh, les):
    """LES length scale delta: cubeRootVol, maxDeltaxyz, or maxDeltaxyzCubeRoot."""
    kind = _words(les.get("delta", "cubeRootVol"))
    if kind == "cubeRootVol":
        return cube_root_vol_delta(mesh, les)
    if kind == "maxDeltaxyz":
        return max_delta_xyz(mesh, les)
    if kind == "maxDeltaxyzCubeRoot":
        sub = les.get("maxDeltaxyzCubeRootCoeffs", {})
        return np.maximum(max_delta_xyz(mesh, sub), cube_root_vol_delta(mesh, sub))
    raise NotImplementedError(f"LES delta {kind} (implemented: cubeRootVol, maxDeltaxyz, maxDeltaxyzCubeRoot)")


def _ddes_fd(nu_eff, gU, y, kappa, Cd1, Cd2, small):
    """DDES shielding function fd = 1 - tanh((Cd1 * rd)^Cd2) with rd = min(nuEff / (max(|grad U|, SMALL) (kappa y)^2), 10).
    Capping the tanh argument at 20 is bit-identical to uncapped tanh in fp64 (tanh(20) == 1.0) and keeps SFPU tanh safe."""
    mag_gU = np.sqrt((gU * gU).sum(axis=(-1, -2)))
    rd = np.minimum(nu_eff / (np.maximum(mag_gU, small) * (kappa * y) ** 2), 10.0)
    x = Cd1 * rd
    p = x * x * x if Cd2 == 3.0 else np.power(x, Cd2)
    return 1.0 - np.tanh(np.minimum(p, 20.0))


def _switch(entry, key, default):
    v = entry.get(key)
    if v is None:
        return default
    return _words(v).lower() in ("true", "yes", "on", "1")


class SpalartAllmarasDDES(SpalartAllmaras):
    """Spalart-Allmaras DDES (DES/SpalartAllmarasDDES/SpalartAllmarasDDES.C, standard shielding, lowReCorrection on,
    useSigma off, ft2 off): overrides the SA length scale y with dTilda = max(y - fd * max(y - psi * CDES * delta, 0), SMALL)."""

    ddes_fd_scale = 1.0   # accuracy control: 0 forces fd = 0 (pure RANS SA)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        les = _les_dict(a[3])
        c = les.get("SpalartAllmarasDDESCoeffs", {})
        shielding = _words(c.get("shielding", "standard"))
        if shielding != "standard":
            raise NotImplementedError(f"SpalartAllmarasDDES shielding {shielding} (implemented: standard)")
        if _switch(c, "useSigma", False):
            raise NotImplementedError("SpalartAllmarasDDES useSigma true (implemented: false)")
        if not _switch(c, "lowReCorrection", True):
            raise NotImplementedError("SpalartAllmarasDDES lowReCorrection false (implemented: true)")
        if _switch(c, "ft2", False):
            raise NotImplementedError("SpalartAllmarasDDES ft2 true (implemented: false)")
        self.CDES = _entry_scalar(c, "CDES", 0.65)
        self.Cd1 = _entry_scalar(c, "Cd1", 8.0)
        self.Cd2 = _entry_scalar(c, "Cd2", 3.0)
        self.fwStar = _entry_scalar(c, "fwStar", 0.424)
        self.delta = les_delta(self.mesh, les)

    def validate(self, dtype):
        super().validate(dtype)
        self.delta = self.delta.astype(dtype)

    def _dTilda(self, chi, fv1, gU):
        fv2 = 1.0 - chi / (1.0 + chi * fv1)
        psi_c = self.Cb1 / (self.Cw1 * self.kappa ** 2 * self.fwStar)
        psi = np.sqrt(np.minimum(100.0, (1.0 - psi_c * fv2) / np.maximum(self._small(), fv1)))
        lLES = psi * (self.CDES * self.delta)
        lRAS = self.y
        fd = self.ddes_fd_scale * _ddes_fd(self.nut.internal + self.nu, gU, lRAS, self.kappa, self.Cd1, self.Cd2, self._small())
        return np.maximum(lRAS - fd * np.maximum(lRAS - lLES, 0.0), self._small())


class KOmegaSSTDDES(KOmegaSST):
    """k-omega SST DDES (DES/kOmegaSSTDDES/kOmegaSSTDDES.C, useSigma off): unlimited GbyNu in the omega equation,
    and k destruction epsilonByk = sqrt(k) / dTilda with dTilda = max(lRAS - fd * max(lRAS - CDES * delta, 0), SMALL)."""

    compressible = False
    ddes_fd_scale = 1.0   # accuracy control: 0 forces fd = 0 (RANS length scale)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        les = _les_dict(a[3])
        c = les.get("kOmegaSSTDDESCoeffs", {})
        if _switch(c, "useSigma", False):
            raise NotImplementedError("kOmegaSSTDDES useSigma true (implemented: false)")
        self.CDESkom = _entry_scalar(c, "CDESkom", 0.82)
        self.CDESkeps = _entry_scalar(c, "CDESkeps", 0.60)
        self.Cd1 = _entry_scalar(c, "Cd1", 20.0)
        self.Cd2 = _entry_scalar(c, "Cd2", 3.0)
        self.delta = les_delta(self.mesh, les)

    def validate(self, dtype):
        super().validate(dtype)
        self.delta = self.delta.astype(dtype)

    def _gbynu(self, GbyNu0, F23, S2, om):
        return GbyNu0

    def _epsilon_by_k(self, F1, gU, om):
        CDES = F1 * self.CDESkom + (1.0 - F1) * self.CDESkeps
        sk = np.sqrt(self.k.internal)
        lRAS = sk / (self.betaStar * om)
        lLES = CDES * self.delta
        fd = self.ddes_fd_scale * _ddes_fd(self.nut.internal + self.nuc(), gU, self.y, self.kappa, self.Cd1, self.Cd2, self._small())
        dTilda = np.maximum(lRAS - fd * np.maximum(lRAS - lLES, 0.0), self._small())
        return sk / dTilda


class LESEddyViscosity(RAS):
    """An algebraic LES model: no transport equation, nut = Ck delta sqrt(k) with k a function of grad U."""

    name = None
    coeffs = {}

    def __init__(self, mesh, U, nu, case_dir, time="0", ops=None, div=None, relax=None, fluid=None, wall_distance=None):
        self.mesh, self.U, self.nu, self.fluid = mesh, U, None if nu is None else float(nu), fluid
        if fluid is not None and not self.compressible:
            raise NotImplementedError(f"{type(self).__name__} with a variable density")
        self.ops = ops or FaceOps(mesh)
        self.div, self.relax = div, relax
        les = _les_dict(case_dir)
        c = les.get(self.name + "Coeffs", {})
        for key, default in self.coeffs.items():
            setattr(self, key, _entry_scalar(c, key, default))
        self.delta = les_delta(mesh, les)
        for n in self.names():
            f = VolField.read(mesh, Path(case_dir) / str(time) / n, registry=REGISTRY)
            f.name = n
            setattr(self, n, f)
        wf = (NutkWallFunction, NutkRoughWallFunction, NutUWallFunction, NutUSpaldingWallFunction, NutUBlendedWallFunction)
        if any(isinstance(b, wf) for b in self.nut.bc.values()):
            self.wd = wall_distance or WallDistance(mesh)
            self.y, self.y_b = self.wd.y, self.wd.y_b
            self.yPlusLam = 11.0
            for _ in range(10):
                self.yPlusLam = math.log(max(self.E * self.yPlusLam, 1.0)) / self.kappa
            self.Cmu25 = self.Cmu ** 0.25

    def validate(self, dtype):
        if hasattr(self, "y"):
            self.y = self.y.astype(dtype)
            self.y_b = {k: v.astype(dtype) for k, v in self.y_b.items()}
        self.correctNut()

    def correctNut(self):
        g, gb = self.ops.grad(self.U)
        delta = self.delta.astype(g.dtype)
        self.nut.internal = self.Ck * delta * np.sqrt(self.k_sgs(g, delta))
        # OpenFOAM's `nut_ = Ck * delta * sqrt(k(gradU))`: delta's boundaryField is SMALL (extrapolatedCalculated only
        # inside internal), so calculated patches take Ck * SMALL * sqrt(k(gb)); wall functions evaluate in nut_patches
        self.nut_patches(lambda n: self.Ck * SMALL * np.sqrt(self.k_sgs(gb[n], SMALL)))

    def correct(self, phi, solver):
        self.correctNut()
        return {}


def _words(v):
    return " ".join(str(x) for x in (v if isinstance(v, list) else [v]))


class Smagorinsky(LESEddyViscosity):
    """OpenFOAM's Smagorinsky: k solves Ce k^1.5 / delta + (2/3) tr(D) k = 2 Ck delta sqrt(k) (dev(D) && D) with
    D = symm(grad U)."""

    name, coeffs = "Smagorinsky", {"Ck": 0.094, "Ce": 1.048}

    def k_sgs(self, g, delta=None):
        D = 0.5 * (g + np.swapaxes(g, -1, -2))
        tr = D[..., 0, 0] + D[..., 1, 1] + D[..., 2, 2]
        delta = self.delta.astype(g.dtype) if delta is None else delta
        a, b = self.Ce / delta, (2.0 / 3.0) * tr
        c = 2 * self.Ck * delta * ((D * D).sum(axis=(-1, -2)) - tr * tr / 3.0)
        return ((-b + np.sqrt(b * b + 4 * a * c)) / (2 * a)) ** 2


class WALE(LESEddyViscosity):
    """OpenFOAM's WALE: with Sd = dev(symm(grad U & grad U)) and D = symm(grad U),
    k = (Cw^2 delta / Ck)^2 |Sd|^6 / ((|D|^5 + |Sd|^2.5)^2 + SMALL)."""

    name, coeffs = "WALE", {"Ck": 0.094, "Cw": 0.325}

    def k_sgs(self, g, delta=None):
        D = 0.5 * (g + np.swapaxes(g, -1, -2))
        gg = [[g[..., i, 0] * g[..., 0, j] + g[..., i, 1] * g[..., 1, j] + g[..., i, 2] * g[..., 2, j]
               for j in range(3)] for i in range(3)]
        tr = (gg[0][0] + gg[1][1] + gg[2][2]) / 3.0
        sd2 = 0.0
        for i in range(3):
            for j in range(3):
                e = 0.5 * (gg[i][j] + gg[j][i]) - (tr if i == j else 0.0)
                sd2 = sd2 + e * e
        d2 = (D * D).sum(axis=(-1, -2))
        # n^2 / (d^2 + SMALL) with n = |Sd|^3, d = |D|^5 + |Sd|^2.5 as (n / d)^2 / (1 + SMALL / d^2): the sixth power
        # of a velocity gradient overflows fp32. d is floored where the gradient vanishes (k is 0 there either way)
        den = np.maximum(d2 * d2 * np.sqrt(d2) + sd2 * np.sqrt(np.sqrt(sd2)), 1e-12)
        r, u = sd2 * np.sqrt(sd2) / den, 1e-15 ** 0.5 / den
        delta = self.delta.astype(g.dtype) if delta is None else delta
        return ((self.Cw * self.Cw / self.Ck) * delta * r) ** 2 / (1.0 + u * u)


class KEqn(LESEddyViscosity):
    """OpenFOAM's one-equation model: ddt(k) + div(phi, k) - laplacian(nut + nu, k) = G - (2/3) div(U) k
    - Ce sqrt(k) / delta k with G = nut (grad U && devTwoSymm(grad U)), and nut = Ck delta sqrt(k). Under a
    compressible solver every term carries the density and div(U) is the volumetric flux's."""

    name, coeffs = "kEqn", {"Ck": 0.094, "Ce": 1.048}
    compressible = True
    solves = ("k",)
    kMin = SMALL

    def validate(self, dtype):
        self.bound(self.k, self.kMin)     # kEqn's constructor: a start field of zero takes its patches' share
        self.correctNut()

    def coefficients(self, gU, gUb):
        return self.Ck, self.Ce

    def correctNut(self, Ck=None):
        k = self.k.internal
        c = self.Ck if Ck is None else Ck
        self.nut.internal = c * self.delta.astype(k.dtype) * np.sqrt(k)
        self.nut_patches(lambda n: (c[self.mesh.patch[n].faceCells] if np.ndim(c) else c) * SMALL * np.sqrt(self.k.bc[n].value))

    def correct(self, phi, solver):
        ops, k, nut, rhow = self.ops, self.k, self.nut, self.rhow
        divU = ops.surface_integrate(phi if self.fluid is None else ops.per(phi, ops.interp(self.fluid.rho, self.fluid.rho_b)))
        gU, gUb = ops.grad(self.U)
        Ck, Ce = self.coefficients(gU, gUb)
        G = nut.internal * _gbynu0(gU)
        eq = self.transport(phi, k, nut.internal + self.nuc(), {n: b.value + self.nub(n) for n, b in nut.bc.items()})
        add_source(eq, ops.V * rhow(G))
        eq += ops.SuSp(rhow((2.0 / 3.0) * divU), k)
        eq += ops.Sp(rhow(Ce * np.sqrt(k.internal) / self.delta.astype(k.internal.dtype)), k)
        eq.relax(self.relax["k"])
        res = {"k": solver(eq, "k")}
        k.correct_bc()
        self.bound(k, self.kMin)
        self.correctNut(Ck)
        return res


def _dev(t):
    tr = (t[..., 0, 0] + t[..., 1, 1] + t[..., 2, 2]) / 3.0
    return t - tr[..., None, None] * np.eye(3, dtype=t.dtype)


class DynamicKEqn(KEqn):
    """OpenFOAM's dynamicKEqn with `filter simple`: kEqn with Ck and Ce computed in every cell from the resolved
    field through a test filter S (the area-weighted mean of a field's face values over a cell's faces):
    Ck = S(LL && MM / 2) / S(|MM|^2), LL = S(dev(S(U U) - S(U) S(U))), MM = S(-2 delta sqrt(KK) S(D)),
    Ce = S(nuEff (S(|D|^2) - |S(D)|^2)) / S(KK^1.5 / (2 delta)), KK = (S(|U|^2) - |S(U)|^2) / 2, negative values
    cut to zero. D is dev(symm(grad U)) in a step and symm(grad U) when nut alone is computed, as in OpenFOAM.
    Patch values follow OpenFOAM's temporaries: U, grad U and nut have their own, an expression that ends in a
    filtered field has its cell's value, and delta is SMALL on every patch, which only Ce's denominator sees (it
    makes Ce vanish in the cells on a patch). The differences S(a b) - S(a) S(b) cancel where the flow is smooth, so
    two fp64 implementations agree to about 1e-6 on k, not to rounding."""

    compressible = False      # graded for constant density only

    name, coeffs = "dynamicKEqn", {}

    def __init__(self, mesh, U, nu, case_dir, **kw):
        super().__init__(mesh, U, nu, case_dir, **kw)
        f = _words(_les_dict(case_dir).get("dynamicKEqnCoeffs", {}).get("filter", ""))
        if f != "simple":
            raise NotImplementedError(f"dynamicKEqnCoeffs filter {f or '(none)'} (implemented: simple)")

    def coefficients(self, gU, gUb, dev=True):
        ops = self.ops
        S = lambda x, xb=None: ops.face_average(ops.interp(x, xb))
        both = lambda fn, x, xb: (fn(x), {k: fn(v) for k, v in xb.items()})
        sqr = lambda v: v[..., :, None] * v[..., None, :]
        mag2 = lambda t: (t * t).sum(axis=tuple(range(1, t.ndim)))
        symm = lambda g: 0.5 * (g + np.swapaxes(g, -1, -2))
        D, Db = both((lambda g: _dev(symm(g))) if dev else symm, gU, gUb)
        au, du = ops.face_delta(self.U.internal, {k: b.value for k, b in self.U.bc.items()})
        aD, dD = ops.face_delta(D, Db)
        mu, mD = ops.rowsum(au * du), ops.rowsum(aD * dD)
        uu = ops.rowsum(au[..., None] * sqr(du)) - sqr(mu)       # S(U U) - S(U) S(U)
        FD = D + mD
        KK = np.maximum(0.5 * (uu[..., 0, 0] + uu[..., 1, 1] + uu[..., 2, 2]), SMALL)
        rk, delta = np.sqrt(KK), self.delta.astype(KK.dtype)
        LL = S(_dev(uu))
        MM = S(-2.0 * (delta * rk)[:, None, None] * FD)
        vsmall = 1e-300 if KK.dtype == np.float64 else 1e-37
        Ck = S(0.5 * (LL * MM).sum(axis=(-1, -2))) / (S(mag2(MM)) + vsmall)
        e = ops.rowsum(aD[..., 0, 0] * (dD * dD).sum(axis=(-1, -2))) - mag2(mD)       # S(|D|^2) - |S(D)|^2
        eb, k15b = ops.cells_on(e), ops.cells_on(KK * rk)
        Ce = (S((self.nut.internal + self.nu) * e, {k: (b.value + self.nu) * eb[k] for k, b in self.nut.bc.items()})
              / S(KK * rk / (2.0 * delta), {k: v / (2.0 * SMALL) for k, v in k15b.items()}))
        return np.maximum(Ck, 0.0), np.maximum(Ce, 0.0)

    def correctNut(self, Ck=None):
        if Ck is None:
            Ck = self.coefficients(*self.ops.grad(self.U), dev=False)[0]
        super().correctNut(Ck)


LES = {"Smagorinsky": Smagorinsky, "WALE": WALE, "kEqn": KEqn, "dynamicKEqn": DynamicKEqn,
       "SpalartAllmarasDDES": SpalartAllmarasDDES, "kOmegaSSTDDES": KOmegaSSTDDES}
MODELS = {"kOmegaSST": KOmegaSST, "kEpsilon": KEpsilon, "realizableKE": RealizableKE, "SpalartAllmaras": SpalartAllmaras}
MODELS.update(LES)

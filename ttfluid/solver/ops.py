"""Finite-volume operator backends. The SIMPLE and k-omega SST algorithms are written once against this interface.

FaceOps   face-by-face loops with scatter, exactly as OpenFOAM's fvc/fvm (the oracle, checked against OpenFOAM).
EllOps    the device form: every face loop is gather -> per-slot arithmetic -> row sum on the cell-centric ELL
          layout (ell.Ell), Krylov solves on ELL SpMV. Runs in fp64 or fp32.

Both take and return cell arrays and per-patch dicts. A face quantity (flux, interpolated coefficient) is an opaque
"surface" value: a Surf (internal faces + patch dict) for FaceOps, a per-slot array for EllOps. Surfaces support
+, -, * among themselves and with scalars, which is all the algorithms do with them.
"""
import functools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import fields, fvc, fvm, linsolve
from .ell import Ell
from .fields import update_coeffs
from .mesh import NO_BC

_OPS_POOL = None
_OPS_POOL_N = 0


def _ops_workers():
    try:
        return max(1, min(int(os.environ.get("OMP_NUM_THREADS", "4")), 4))
    except ValueError:
        return 4


def _ops_pool():
    global _OPS_POOL, _OPS_POOL_N
    nw = _ops_workers()
    if nw <= 1:
        return None
    if _OPS_POOL is None or _OPS_POOL_N < nw:
        _OPS_POOL = ThreadPoolExecutor(max_workers=nw)
        _OPS_POOL_N = nw
    return _OPS_POOL


def _row_chunks(n, nw):
    step = (n + nw - 1) // nw
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


# =================================================================================================================
# face backend
# =================================================================================================================

class Surf:
    """Face field: internal-face values and a patch dict."""
    __array_priority__ = 100

    def __init__(self, i, b):
        self.i, self.b = i, b

    def _op(self, o, f):
        if isinstance(o, Surf):
            return Surf(f(self.i, o.i), {k: f(v, o.b[k]) for k, v in self.b.items()})
        return Surf(f(self.i, o), {k: f(v, o) for k, v in self.b.items()})

    def __add__(self, o): return self._op(o, lambda a, b: a + b)
    def __sub__(self, o): return self._op(o, lambda a, b: a - b)
    def __mul__(self, o): return self._op(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._op(o, lambda a, b: b * a)
    def __radd__(self, o): return self._op(o, lambda a, b: b + a)
    def __neg__(self): return Surf(-self.i, {k: -v for k, v in self.b.items()})
    def __truediv__(self, o): return self._op(o, lambda a, b: a / b)
    def __abs__(self): return Surf(np.abs(self.i), {k: np.abs(v) for k, v in self.b.items()})


class FaceOps:
    name = "face"

    def __init__(self, mesh, dtype=np.float64):
        if dtype != np.float64:
            raise ValueError("the face backend is the fp64 oracle")
        if getattr(mesh, "cyclic", None):
            raise NotImplementedError("cyclic patches run on the ell backend only (checked against OpenFOAM directly)")
        self.mesh, self.dtype = mesh, dtype
        self.V = mesh.V
        self.magSf = Surf(mesh.magSf, {p.name: p.magSf for p in mesh.patches if p.type not in NO_BC})
        self.lap_limit = {}       # field name -> coefficient of its `limited corrected` laplacian (None: corrected)
        self.sn_limit = {}        # the same for its snGrad (snGradSchemes)

    def patch_flux(self, phi, name):
        return phi.b[name]

    def cells_on(self, x):
        """Patch dict of the face-cell values of x (extrapolated patch values)."""
        return {p.name: x[p.faceCells] for p in self.mesh.patches if p.type not in NO_BC}

    def grad(self, field, limited=None, need_b=True):
        return fvc.grad(field)

    def interp(self, x, xb=None):
        return Surf(fvc.interpolate(self.mesh, x), self.cells_on(x) if xb is None else xb)

    def flux(self, v, vb):
        return Surf(*fvc.flux(v, vb, self.mesh))

    def face_scalar(self, i, b):
        """A face field that has no direction (ghf): the same value from both sides of a face."""
        return Surf(np.asarray(i, float), {k: np.asarray(v, float) for k, v in b.items()})

    def sum_mag(self, s):
        """Per cell, the sum over its faces of |s| (the Courant number's sum of |phi|)."""
        m = self.mesh
        out = np.zeros(m.nCells)
        np.add.at(out, m.owner[:m.nInternalFaces], np.abs(s.i)); np.add.at(out, m.neighbour, np.abs(s.i))
        for k, v in s.b.items():
            np.add.at(out, m.patch[k].faceCells, np.abs(v))
        return out

    def reconstruct(self, s, per=None):
        """fvc::reconstruct of the face flux s (divided by the face field `per` first): inv(sum over a cell's faces of
        Sf Sf / |Sf|) . sum of (Sf / |Sf|) s, both sums taking every face of the cell with the same sign. An empty
        direction is left out, as OpenFOAM's inv does."""
        m = self.mesh
        if per is not None:
            s = s / per
        A, b = np.zeros((m.nCells, 3, 3)), np.zeros((m.nCells, 3))

        def add(cells, Sf, mag, v):
            np.add.at(A, cells, Sf[:, :, None] * Sf[:, None, :] / mag[:, None, None])
            np.add.at(b, cells, Sf / mag[:, None] * v[:, None])
        add(m.owner[:m.nInternalFaces], m.Sf, m.magSf, s.i); add(m.neighbour, m.Sf, m.magSf, s.i)
        for k, v in s.b.items():
            add(m.patch[k].faceCells, m.patch[k].Sf, m.patch[k].magSf, v)
        off = np.diag((~m.solutionD).astype(float))
        return np.einsum("nij,nj->ni", np.linalg.inv(A + off) - off, b)

    def interior(self, s):
        """s on the internal faces, zero on the patches."""
        return Surf(s.i, {k: 0.0 * v for k, v in s.b.items()})

    def unit_flux(self, v, vb, eps):
        """Sf . (v_f / (|v_f| + eps)), v_f the cell vectors v interpolated to the faces (interFoam's nHatf)."""
        f = self.interp(v, vb)
        u = lambda a, Sf: fvm._dot(a / (np.sqrt(fvm._dot(a, a)) + eps)[:, None], Sf)
        return Surf(u(f.i, self.mesh.Sf), {k: u(x, self.mesh.patch[k].Sf) for k, x in f.b.items()})

    def scheme_flux(self, phi, field, limiter):
        """phi times the field on the faces by a limited scheme (fvc::flux(phi, field, scheme)); patch value on patches.
        limiter None: upwind."""
        w = fvm.upwind_weights(phi.i) if limiter is None else fvm.limited_weights(field, phi.i, limiter)
        return Surf(phi.i * fvc.interpolate(self.mesh, field.internal, w),
                    {k: v * field.bc[k].value for k, v in phi.b.items()})

    def surface(self, i, b):
        """A face field read from disk (internal faces in face order, {patch: values})."""
        return Surf(np.asarray(i, float), {k: np.asarray(v, float) for k, v in b.items()})

    def flux_tensor(self, T, Tb, comps=None):
        """Sf & interpolate(T) for a tensor field (Gauss linear div of a tensor, before the surface integral)."""
        m = self.mesh
        return Surf(fvm._vdot(m.Sf, fvc.interpolate(m, T)), {k: fvm._vdot(m.patch[k].Sf, v) for k, v in Tb.items()})

    def snGrad(self, field, g):
        """corrected snGrad: orthogonal part + non-orthogonal correction from the cell gradient g."""
        m = self.mesh
        x = field.internal
        o, n = m.owner[:m.nInternalFaces], m.neighbour
        limit = self.sn_limit.get(field.name)
        if limit == "orthogonal":
            i = m.deltaCoeffs * (x[n] - x[o])
        else:
            i = m.nonOrthDeltaCoeffs * (x[n] - x[o]) + fvm.nonorth_correction(field, g, limit)
        return Surf(i, {k: b.snGrad() for k, b in field.bc.items()})

    def per(self, s, f):
        """s / f of two face fields."""
        return Surf(s.i / f.i, {k: v / f.b[k] for k, v in s.b.items()})

    def surface_integrate(self, s):
        return fvc.surface_integrate(self.mesh, s.i, s.b)

    def face_average(self, s):
        """Area-weighted average over each cell's faces of a face scalar (bound())."""
        m = self.mesh
        o, n = m.owner[:m.nInternalFaces], m.neighbour
        num = np.zeros(m.nCells)
        den = np.zeros(m.nCells)
        sf = s.i * m.magSf
        np.add.at(num, o, sf); np.add.at(num, n, sf)
        np.add.at(den, o, m.magSf); np.add.at(den, n, m.magSf)
        for k, v in s.b.items():
            p = m.patch[k]
            np.add.at(num, p.faceCells, p.magSf * v)
            np.add.at(den, p.faceCells, p.magSf)
        return num / den

    def div(self, phi, field, scheme, bounded=True):
        update_coeffs(field)
        return FaceMatrix(fvm.div(phi.i, phi.b, field, scheme, bounded=bounded))

    def laplacian(self, gamma, field):
        update_coeffs(field)
        return FaceMatrix(fvm.laplacian(gamma.i, gamma.b, field, limit=self.lap_limit.get(getattr(field, "name", None))))

    def ddt(self, field, rDeltaT, old, c=1.0):
        return FaceMatrix(fvm.ddt(field, rDeltaT, old, c))

    def ddt_coupling(self, phiCorr, phi, U):
        """ddtScheme::fvcDdtPhiCoeff: 1 - min(|phiCorr| / (|phi| + SMALL), 1), 0 on the patches where U fixes its value."""
        c = lambda a, b: 1.0 - np.minimum(np.abs(a) / (np.abs(b) + fvm.SMALL), 1.0)
        return Surf(c(phiCorr.i, phi.i), {k: 0.0 * v if U.bc[k].fixes_value else c(v, phi.b[k])
                                          for k, v in phiCorr.b.items()})

    def Sp(self, coeff, field):
        return FaceMatrix(fvm.Sp(coeff, field))

    def SuSp(self, coeff, field):
        return FaceMatrix(fvm.SuSp(coeff, field))


class FaceMatrix:
    """fvm.FvMatrix behind the backend-neutral matrix interface."""

    def __init__(self, M):
        self.M = M

    @property
    def source(self):
        return self.M.source

    @source.setter
    def source(self, v):
        self.M.source = v

    def __iadd__(self, o):
        self.M += o.M
        return self

    def __isub__(self, o):
        self.M -= o.M
        return self

    def relax(self, alpha):
        self.M.relax(alpha)

    def A(self):
        return self.M.A()

    def H(self):
        return self.M.H()

    def H1(self):
        return self.M.H1()

    def flux(self):
        return Surf(*self.M.flux())

    def setValues(self, cells, values=None):
        self.M.setValues(cells, values)

    def solve(self, controls, symmetric=False, elliptic=False):
        r, _ = linsolve.solve(self.M, controls, "pcg" if symmetric else "pbicgstab")
        return r


# =================================================================================================================
# ELL (device) backend
# =================================================================================================================

def _widen(maxD, minD, k):
    """cellLimitedGrad with k < 1: the allowed band grows by (1/k - 1) (max - min) on both sides; k = 1 leaves it."""
    if k == 1:
        return maxD, minD
    d = (maxD - minD) * (1.0 / k - 1.0)
    return maxD + d, minD - d


def add_source(M, x):
    """M.source += x. A matrix with no explicit part yet (a laplacian without a non-orthogonal correction) still has
    the host zeros it was created with, and a traced x cannot be added into those in place."""
    if hasattr(x, "space") and not hasattr(M.source, "space"):
        M.source = M.source + x
    else:
        M.source += x


def _b(a, x):
    """Broadcast a per-slot / per-cell array against a field-shaped x."""
    return a.reshape(a.shape + (1,) * (x.ndim - a.ndim))


class EllOps:
    name = "ell"

    def __init__(self, mesh, dtype=np.float64, order="face", chunk=1 << 16):
        self.mesh, self.dtype = mesh, dtype
        self.chunk = chunk        # rows per block of the host (numpy) face loops: bounds their slot temporaries
        self.e = e = Ell(mesh, dtype, order)
        self.V = e.V
        self.magSf = e.magSf
        self.gc = np.concatenate([p.faceCells for p in mesh.patches]) if e.nGhost else np.zeros(0, np.int64)
        self.gk = np.where(e.boundary, -1 - e.face, 0)
        # interior-only gather index; ghost slots (masked out) read the cell itself, so a partition sees no halo
        # traffic for them (clamping them to the last cell made every core gather from that cell's core)
        self.cnbr = np.where(e.nbr < e.nCells, e.nbr, np.arange(e.nCells, dtype=e.nbr.dtype)[:, None])
        self.device = None        # a device.DeviceSpmv: the pressure solve's SpMV runs on it, and with
        self.device_all = False   # device_all every linear solve's SpMV (U, k, omega BiCGStab too)
        self.grad_limit = {}      # field -> k of its `cellLimited Gauss linear <k>` gradient (fvSchemes gradSchemes)
        self.lu_limit = {}        # field -> k of its linearUpwind gradient (0: not limited), where that is not
                                  # grad(field)'s own scheme (supported.lu_limited)
        self.lap_limit = {}       # field name -> coefficient of its `limited corrected` laplacian (None: corrected)
        self.sn_limit = {}        # the same for its snGrad (snGradSchemes)

    @property
    def _side_pos(self):
        sp = self.__dict__.get("_side_pos_arr")
        if sp is None:
            sp = self.e.side > 0
            sp.flags.writeable = False
            self.__dict__["_side_pos_arr"] = sp
        return sp

    def _const_prop(self, key, build):
        v = self.__dict__.get(key)
        if v is None:
            v = build().astype(self.dtype, copy=False)
            v.flags.writeable = False
            self.__dict__[key] = v
        return v

    @property
    def _wself(self):
        def _build():
            from .. import _native
            r = _native.ops_wself_wnbr(self._side_pos, self.e.wown, self.dtype, mode=0)
            return r if r is not None else np.where(self._side_pos, self.e.wown, 1.0 - self.e.wown)
        return self._const_prop("_wself_arr", _build)

    @property
    def _wnbr(self):
        def _build():
            from .. import _native
            r = _native.ops_wself_wnbr(self._side_pos, self.e.wown, self.dtype, mode=1)
            return r if r is not None else np.where(self._side_pos, 1.0 - self.e.wown, self.e.wown)
        return self._const_prop("_wnbr_arr", _build)

    @property
    def _neg_wself(self):
        def _build():
            from .. import _native
            r = _native.ops_wself_wnbr(self._side_pos, self.e.wown, self.dtype, mode=2)
            return r if r is not None else -self._wself
        return self._const_prop("_neg_wself_arr", _build)

    @property
    def _invV(self):
        return self._const_prop("_invV_arr", lambda: 1.0 / np.asarray(self.e.V, dtype=np.float64))

    @property
    def _sf_nb(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_sf_nb(e.internal, e.boundary, self._side_pos, e.wown, e.Sf, self.dtype)
            if r is not None:
                return r
            return np.where(
                e.internal[..., None],
                np.asarray(e.Sf, dtype=np.float64) * np.where(self._side_pos, 1.0 - np.asarray(e.wown, dtype=np.float64), np.asarray(e.wown, dtype=np.float64))[..., None],
                np.where(e.boundary[..., None], np.asarray(e.Sf, dtype=np.float64), 0.0),
            )
        return self._const_prop("_sf_nb_arr", _build)

    def _ensure_sf_sum(self):
        v = self.__dict__.get("_sf_sum_arr")
        if v is None:
            e = self.e
            from .. import _native
            res = _native.ops_sf_sum(e.mask, e.Sf, self.dtype)
            if res is not None:
                v, max_abs = res
            else:
                s = np.sum(np.where(e.mask[..., None], np.asarray(e.Sf, dtype=np.float64), 0.0), axis=1)
                max_abs = float(np.max(np.abs(s))) if s.size else 0.0
                v = s.astype(self.dtype, copy=False)
            v.flags.writeable = False
            self.__dict__["_sf_sum_arr"] = v
            self.__dict__["_sf_sum_max_abs"] = max_abs
        return v

    @property
    def _sf_sum(self):
        return self._ensure_sf_sum()

    @property
    def _closed(self):
        v = self.__dict__.get("_closed_flag")
        if v is None:
            self._ensure_sf_sum()
            max_abs = self.__dict__["_sf_sum_max_abs"]
            v = bool(max_abs <= 1e-5 * max(float(np.mean(self.e.magSf)), 1e-30))
            self.__dict__["_closed_flag"] = v
        return v

    @property
    def _dc_magSf_int(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_mask_scale(e.internal, e.dc, e.magSf, self.dtype)
            return r if r is not None else np.where(e.internal, np.asarray(e.dc, dtype=np.float64) * np.asarray(e.magSf, dtype=np.float64), 0.0)
        return self._const_prop("_dc_magSf_int_arr", _build)

    @property
    def _magSf_bnd(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_mask_scale(e.boundary, e.magSf, None, self.dtype)
            return r if r is not None else np.where(e.boundary, np.asarray(e.magSf, dtype=np.float64), 0.0)
        return self._const_prop("_magSf_bnd_arr", _build)

    @property
    def _corr_self(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_corr_weighted(e.internal, self._side_pos, e.wown, None, e.corr, self.dtype, use_nb=False, scale_m=False)
            if r is not None:
                return r
            return np.where(
                e.internal[..., None],
                np.where(self._side_pos, np.asarray(e.wown, dtype=np.float64), 1.0 - np.asarray(e.wown, dtype=np.float64))[..., None] * np.asarray(e.corr, dtype=np.float64),
                0.0,
            )
        return self._const_prop("_corr_self_arr", _build)

    @property
    def _corr_nb(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_corr_weighted(e.internal, self._side_pos, e.wown, None, e.corr, self.dtype, use_nb=True, scale_m=False)
            if r is not None:
                return r
            return np.where(
                e.internal[..., None],
                np.where(self._side_pos, 1.0 - np.asarray(e.wown, dtype=np.float64), np.asarray(e.wown, dtype=np.float64))[..., None] * np.asarray(e.corr, dtype=np.float64),
                0.0,
            )
        return self._const_prop("_corr_nb_arr", _build)

    @property
    def _corr_self_m(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_corr_weighted(e.internal, self._side_pos, e.wown, e.magSf, e.corr, self.dtype, use_nb=False, scale_m=True)
            if r is not None:
                return r
            return np.where(
                e.internal[..., None],
                (np.asarray(e.magSf, dtype=np.float64) * np.where(self._side_pos, np.asarray(e.wown, dtype=np.float64), 1.0 - np.asarray(e.wown, dtype=np.float64)))[..., None] * np.asarray(e.corr, dtype=np.float64),
                0.0,
            )
        return self._const_prop("_corr_self_m_arr", _build)

    @property
    def _corr_nb_m(self):
        e = self.e
        def _build():
            from .. import _native
            r = _native.ops_corr_weighted(e.internal, self._side_pos, e.wown, e.magSf, e.corr, self.dtype, use_nb=True, scale_m=True)
            if r is not None:
                return r
            return np.where(
                e.internal[..., None],
                (np.asarray(e.magSf, dtype=np.float64) * np.where(self._side_pos, 1.0 - np.asarray(e.wown, dtype=np.float64), np.asarray(e.wown, dtype=np.float64)))[..., None] * np.asarray(e.corr, dtype=np.float64),
                0.0,
            )
        return self._const_prop("_corr_nb_m_arr", _build)

    @property
    def _orth(self):
        v = self.__dict__.get("_orth_flag")
        if v is None:
            m = self.mesh
            c = m.nonOrthCorrectionVectors
            v = (c.size == 0 or float(np.max(np.abs(c))) < 1e-7)
            if v and getattr(m, "cyclic", None):
                for cyc in m.cyclic:
                    if (float(np.max(np.abs(cyc.corrO))) >= 1e-7
                            or float(np.max(np.abs(cyc.corrN))) >= 1e-7):
                        v = False
                        break
            self.__dict__["_orth_flag"] = v
        return v

    @property
    def _sf_axes(self):
        ax = self.__dict__.get("_sf_axes_val")
        if ax is None:
            solD = self.mesh.solutionD
            if all(solD) or self.e.rot:
                ax = (0, 1, 2)
            else:
                Sf = self.e.Sf
                sf_max = float(np.max(np.abs(Sf))) if Sf.size else 0.0
                active = []
                for i in range(3):
                    if solD[i] or (sf_max > 0.0 and float(np.max(np.abs(Sf[..., i]))) > 1e-12 * sf_max):
                        active.append(i)
                ax = tuple(active) if active else (0, 1, 2)
            self.__dict__["_sf_axes_val"] = ax
        return ax

    @property
    def _geom_axes(self):
        ax = self.__dict__.get("_geom_axes_val")
        if ax is None:
            sf_ax = self._sf_axes
            if len(sf_ax) == 3:
                ax = (0, 1, 2)
            else:
                m = self.mesh
                c_ptp = np.ptp(m.C, axis=0) if m.C.size else np.zeros(3)
                scale = max(float(np.max(c_ptp)), 1e-30)
                corr = m.nonOrthCorrectionVectors
                corr_max = max(float(np.max(np.abs(corr))) if corr.size else 0.0, 1.0)
                active = list(sf_ax)
                for i in range(3):
                    if i in active:
                        continue
                    c_lo = float(np.min(m.C[:, i]))
                    c_hi = float(np.max(m.C[:, i]))
                    ok = (c_hi - c_lo) <= 1e-12 * scale
                    if ok and m.Cf.size:
                        cf_lo = float(np.min(m.Cf[:, i]))
                        cf_hi = float(np.max(m.Cf[:, i]))
                        ok = (max(c_hi, cf_hi) - min(c_lo, cf_lo)) <= 1e-12 * scale
                    if ok and corr.size:
                        ok = float(np.max(np.abs(corr[:, i]))) <= 1e-12 * corr_max
                    if ok:
                        for p in m.patches:
                            if p.type not in NO_BC and p.Cf.size:
                                p_lo = float(np.min(p.Cf[:, i]))
                                p_hi = float(np.max(p.Cf[:, i]))
                                if (max(c_hi, p_hi) - min(c_lo, p_lo)) > 1e-12 * scale:
                                    ok = False
                                    break
                    if not ok:
                        active.append(i)
                ax = tuple(sorted(active))
            self.__dict__["_geom_axes_val"] = ax
        return ax

    @staticmethod
    def krylov(symmetric, elliptic=False):
        """The Krylov method of a solve; elliptic marks a pressure equation (a device program preconditions those
        with its multigrid, symmetric or not)."""
        return linsolve.pcg if symmetric else linsolve.pbicgstab

    # ---- ghost plumbing -------------------------------------------------------------------------------------------
    def ghosts(self, d, x):
        """Ghost-ordered array from a patch dict (patches missing from d, e.g. empty ones, have no ghosts)."""
        e = self.e
        g = np.zeros((e.nGhost,) + x.shape[1:], self.dtype)
        for k, s in e.ghost.items():
            if k in d:
                g[s.start - e.nCells:s.stop - e.nCells] = d[k]
        return g

    def patch_slots(self, name):
        """(cells, slots, face positions) of patch `name`'s boundary slots."""
        e = self.e
        s = e.ghost[name]
        lo = s.start - e.nCells
        cells, slots = np.nonzero(e.boundary & (self.gk >= lo) & (self.gk < s.stop - e.nCells))
        return cells, slots, self.gk[cells, slots] - lo

    def patch_times(self, name, a, s):
        """A constant over the faces of patch `name` times a scalar of the solution. The traced operators give the
        constant the patch's space, which a traced scalar alone does not carry."""
        return a * s

    def patch_flux(self, phi, name):
        """The flux through every face of patch `name`, out of the domain positive."""
        cells, slots, pos = self.patch_slots(name)
        out = np.empty(len(pos), phi.dtype)
        out[pos] = phi[cells, slots]
        return out

    def bslots(self, d, like):
        """Per-slot array (zero off the boundary slots) from a patch dict."""
        return self._bslots_rows(self.ghosts(d, like), slice(None))

    def _bslots_rows(self, gh, r):
        """bslots of rows r from a ghost array, in place (the off-boundary slots set to 0, as np.where gives)."""
        g = gh[self.gk[r]]
        g[~self.e.boundary[r]] = 0
        return g

    def rowmax(self, s, init):
        out = init
        for j in range(s.shape[1]):
            out = np.maximum(out, s[:, j])
        return out

    def rowmin(self, s, init):
        out = init
        for j in range(s.shape[1]):
            out = np.minimum(out, s[:, j])
        return out

    def rowsum(self, s):
        """Sum over slots in slot order (fixed, deterministic: what a core does)."""
        out = s[:, 0].copy()
        for j in range(1, s.shape[1]):
            out += s[:, j]
        return out

    def rowdot(self, a, b):
        """rowsum(a * b), slot by slot: a core then folds each slot's product as it forms it (same order, same sum)."""
        return self.rowsum(a * b)

    def cells_on(self, x):
        return {p.name: x[p.faceCells] for p in self.mesh.patches if p.type not in NO_BC}

    # ---- face values ------------------------------------------------------------------------------------------------
    def nb(self, x, r=None):
        """The value across each slot's face, x[cnbr] (of rows r on the host path). Across a rotational cyclic pair a
        vector arrives rotated into the row cell's frame (R v) and a tensor as R T R^T; scalars pass."""
        if r is None and type(x) is np.ndarray and not self.e.rot and self.e.nCells >= 65536:
            pool = _ops_pool()
            if pool is not None:
                cnbr = self.cnbr
                out = np.empty(cnbr.shape + x.shape[1:], x.dtype)
                chunks = _row_chunks(cnbr.shape[0], _ops_workers())
                def _take(sl):
                    np.take(x, cnbr[sl], axis=0, out=out[sl])
                for fut in [pool.submit(_take, sl) for sl in chunks]:
                    fut.result()
                return out
        xo = x[self.cnbr] if r is None else x[self.cnbr[r]]
        if x.ndim > 1:
            for on, R in self.e.rot:
                on = on if r is None else on[r]
                xo = np.where(_b(on, xo), _rotate(R.astype(self.dtype), xo), xo)
        return xo

    def interp(self, x, xb=None, internal_only=False, sym=True):
        """Linear interpolate per slot; sym=True keeps OpenFOAM's owner-ordered w_own (x_own - x_nei) + x_nei for
        bit-exact owner/neighbour flux conservation; sym=False uses cell-local w_self (x_self - x_nbr) + x_nbr."""
        e = self.e
        if not hasattr(x, "space"):     # a traced array passes through
            return self._interp_host(np.asarray(x, self.dtype), xb, slice(0, self.e.nCells))
        xo = self.nb(x)
        xs = np.broadcast_to(x[:, None], xo.shape)
        if sym:
            own = _b(self._side_pos, xo)
            xP, xN = np.where(own, xs, xo), np.where(own, xo, xs)
            f = _b(e.wown, xo) * (xP - xN) + xN
        else:
            f = _b(self._wself, xo) * (xs - xo) + xo
        if internal_only:
            return f
        xbd = self.cells_on(x) if xb is None else xb
        bv = self.bslots(xbd, x)
        f = np.where(_b(e.boundary, f), bv, f)
        return np.where(_b(e.mask, f), f, 0)

    def face_delta(self, x, xb=None):
        """(a, d) per slot for the moments of the area-weighted face filter S about the cell's own value c:
        d is the value across the face minus c (patch value minus c on a boundary slot) and a the face's share of the
        cell's face area times the other cell's linear weight (1 on a boundary). Then S(x) - c = m = rowsum(a d) and
        S(x y) - S(x) S(y) = rowsum(a dx dy) - mx my exactly, without the cancellation of the products of whole
        values, which costs fp32 every digit where the field is smooth."""
        e = self.e
        if not hasattr(self, "_fdw"):
            w = np.where(e.boundary, 1.0, np.where(self._side_pos, 1.0 - e.wown, e.wown)) * np.where(e.mask, e.magSf, 0)
            self._fdw = (w / self.rowsum(np.where(e.mask, e.magSf, 0))[:, None]).astype(self.dtype)
            self._fdw.flags.writeable = False
        xo = self.nb(x)
        xs = np.broadcast_to(x[:, None], xo.shape) if not hasattr(x, "space") else x[:, None]
        bv = self.bslots(self.cells_on(x) if xb is None else xb, x)
        d = np.where(_b(e.boundary, xo), bv, xo) - xs
        return _b(self._fdw, d), np.where(_b(e.mask, d), d, 0)

    def _rows(self):
        n, c = self.e.nCells, max(int(self.chunk), 1)
        return [slice(a, min(a + c, n)) for a in range(0, n, c)]

    def _interp_host(self, x, xb, r, g=None):
        """interp of rows r on numpy arrays, in place: the same operations in the same order, two slot arrays live,
        not six. g: the ghost array, when the caller already built it."""
        e = self.e
        if g is None:
            g = self.ghosts(self.cells_on(x) if xb is None else xb, x)
        if type(r) is slice and (r.step is None or r.step == 1):
            start, stop, _ = r.indices(e.nCells)
            n_rows = stop - start
            pool = _ops_pool() if n_rows >= 65536 else None
            if pool is not None:
                nw = _ops_workers()
                out = np.empty((n_rows, e.S) + x.shape[1:], x.dtype)
                step = (n_rows + nw - 1) // nw
                def _chunk(a, b):
                    sl = slice(start + a, start + b)
                    xs = np.broadcast_to(x[sl, None], self.cnbr[sl].shape + x.shape[1:])
                    own = _b(e.side[sl] > 0, xs)
                    f = self.nb(x, sl)
                    xN = f.copy()
                    np.copyto(f, xs, where=own)
                    np.copyto(xN, xs, where=~own)
                    f -= xN
                    f *= _b(e.wown[sl], f)
                    f += xN
                    del xN
                    bd = e.boundary[sl]
                    f[bd] = g[self.gk[sl][bd]]
                    f[~e.mask[sl]] = 0
                    out[a:b] = f
                futs = [pool.submit(_chunk, a, min(a + step, n_rows)) for a in range(0, n_rows, step)]
                for fut in futs:
                    fut.result()
                return out
        xs = np.broadcast_to(x[r, None], self.cnbr[r].shape + x.shape[1:])
        own = _b(e.side[r] > 0, xs)
        f = self.nb(x, r)                          # x_P - x_N, then w_own (x_P - x_N) + x_N
        xN = f.copy()
        np.copyto(f, xs, where=own)
        np.copyto(xN, xs, where=~own)
        f -= xN
        f *= _b(e.wown[r], f)
        f += xN
        del xN
        bd = e.boundary[r]
        f[bd] = g[self.gk[r][bd]]
        f[~e.mask[r]] = 0
        return f

    def _host_ghosts(self, x, xb):
        return self.ghosts(self.cells_on(x) if xb is None else xb, x)

    def _flux_host(self, v, vb):
        """Fused host interp + dot(Sf, .) in parallel chunks, avoiding the (N, S, 3) intermediate."""
        e = self.e
        g = self.ghosts(self.cells_on(v) if vb is None else vb, v)
        if e.cyclic is None and v.ndim == 2 and v.shape[1] == 3 and v.dtype == self.dtype:
            from .. import _native
            nat = _native.ell_flux_host(self, v, g)
            if nat is not None:
                return nat
        n_rows = e.nCells
        dt = np.result_type(e.Sf, v)
        out = np.empty((n_rows, e.S), dt)
        pool = _ops_pool()
        nw = _ops_workers() if pool is not None else 1
        step = (n_rows + nw - 1) // nw
        # Bit-exact fast path when v is all +0.0 (e.g. initial U=0 in _create_phi):
        # internal faces interpolate to +0.0; dot(Sf, +0.0) is -0.0 iff all 3 Sf components have signbit set.
        v_zero = (
            v.ndim == 2 and v.shape[1] == 3 and v.flags.c_contiguous
            and ((v.dtype == np.float32 and not np.any(v.view(np.uint32)))
                 or (v.dtype == np.float64 and not np.any(v.view(np.uint64))))
        )
        if v_zero:
            neg0 = dt.type(-0.0)
            pos0 = dt.type(0.0)
            def _chunk_z(a, b):
                sl = slice(a, b)
                Sf = e.Sf[sl]
                neg = np.signbit(Sf[..., 0]) & np.signbit(Sf[..., 1]) & np.signbit(Sf[..., 2])
                o = np.where(neg, neg0, pos0)
                bd = e.boundary[sl]
                if bd.any():
                    gb = g[self.gk[sl][bd]]
                    sb = Sf[bd]
                    o[bd] = sb[:, 0] * gb[:, 0] + sb[:, 1] * gb[:, 1] + sb[:, 2] * gb[:, 2]
                o[~e.mask[sl]] = pos0
                out[sl] = o
            if pool is not None:
                futs = [pool.submit(_chunk_z, a, min(a + step, n_rows)) for a in range(0, n_rows, step)]
                for fut in futs:
                    fut.result()
            else:
                _chunk_z(0, n_rows)
            return out
        sp_arr = self._side_pos
        def _chunk(a, b):
            sl = slice(a, b)
            xs = np.broadcast_to(v[sl, None], self.cnbr[sl].shape + v.shape[1:])
            own = _b(sp_arr[sl], xs)
            f = self.nb(v, sl)
            xN = f.copy()
            np.copyto(f, xs, where=own)
            np.copyto(xN, xs, where=~own)
            f -= xN
            f *= _b(e.wown[sl], f)
            f += xN
            del xN
            bd = e.boundary[sl]
            f[bd] = g[self.gk[sl][bd]]
            f[~e.mask[sl]] = 0
            Sf = e.Sf[sl]
            out[sl] = Sf[..., 0] * f[..., 0] + Sf[..., 1] * f[..., 1] + Sf[..., 2] * f[..., 2]
        if pool is not None:
            futs = [pool.submit(_chunk, a, min(a + step, n_rows)) for a in range(0, n_rows, step)]
            for fut in futs:
                fut.result()
        else:
            _chunk(0, n_rows)
        return out

    def flux(self, v, vb):
        if type(v) is np.ndarray and self.e.nCells >= 65536:
            return self._flux_host(v, vb)
        if hasattr(v, "space") and len(self._sf_axes) < 3:
            acc = None
            for i in self._sf_axes:
                vbi = None if vb is None else {k: arr[..., i] for k, arr in vb.items()}
                term = self.e.Sf[..., i] * self.interp(v[:, i], vbi, sym=True)
                acc = term if acc is None else acc + term
            return acc
        return _dot(self.e.Sf, self.interp(v, vb, sym=True))

    def face_scalar(self, i, b):
        return np.where(self.e.internal, self.e.side, 1) * self.surface(i, b)

    def sum_mag(self, s):
        return self.rowsum(np.where(self.e.mask, np.abs(s), 0))

    def reconstruct(self, s, per=None):
        """Per cell: a constant 3x3 inverse (geometry only) times the row sum of (Sf / |Sf|) s. Outward Sf times the
        outward flux has the face's own sign from both sides."""
        e = self.e
        if self._rec is None:
            n = np.where(e.mask[..., None], e.Sf / np.where(e.mask, e.magSf, 1)[..., None], 0)
            off = np.diag((~self.mesh.solutionD).astype(float))
            self._rec = (n, np.linalg.inv((n[..., :, None] * e.Sf[..., None, :]).sum(1) + off) - off)
        n, inv = self._rec
        if per is not None:
            s = s / np.where(e.mask, per, 1)
        if hasattr(s, "space") and len(self._sf_axes) < 3:
            sm = np.where(e.mask, s, 0)
            ax = self._sf_axes
            bs = {i: self.rowsum(n[..., i] * sm) for i in ax}
            cols = []
            for i in range(3):
                if i not in ax:
                    cols.append(0.0)
                else:
                    acc = None
                    for j in ax:
                        term = inv[:, i, j] * bs[j]
                        acc = term if acc is None else acc + term
                    cols.append(acc)
            return np.stack(cols, 1)
        b = self.rowsum(n * np.where(e.mask, s, 0)[..., None])
        return np.stack([inv[:, i, 0] * b[:, 0] + inv[:, i, 1] * b[:, 1] + inv[:, i, 2] * b[:, 2] for i in range(3)], 1)

    _rec = None

    def interior(self, s):
        return np.where(self.e.internal, s, 0)

    def unit_flux(self, v, vb, eps):
        f = self.interp(v, vb)
        return _dot(f / (np.sqrt(_dot(f, f)) + eps)[..., None], self.e.Sf)

    def scheme_flux(self, phi, field, limiter):
        e, x = self.e, field.internal
        w = (e.side * phi >= 0) if limiter is None else self._limited_wown(field, e.side * phi, limiter)
        xo, own = self.nb(x), self._side_pos
        xP, xN = np.where(own, x[:, None], xo), np.where(own, xo, x[:, None])
        bv = self.bslots({k: b.value for k, b in field.bc.items()}, x)
        return np.where(e.internal, phi * (w * (xP - xN) + xN), np.where(e.boundary, phi * bv, 0))

    def surface(self, i, b):
        """A face field read from disk as per-slot values, signed outward from each row cell."""
        e, m = self.e, self.mesh
        out = np.zeros(e.mask.shape, self.dtype)
        out[e.inner] = np.asarray(i, float)[e.face[e.inner]] * e.side[e.inner]
        if e.cyclic is not None:    # a pair face reads each side's own patch value, outward already
            pv = np.stack([np.concatenate([np.broadcast_to(np.asarray(b[k], float), c.o.shape) for c in self.mesh.cyclic
                                           for k in [getattr(c, s)]]) for s in ("a", "b")], 1)
            out[e.cyclic] = pv[e.face[e.cyclic] - e.nInt, (e.side[e.cyclic] < 0).astype(int)]
        g = np.zeros(e.nGhost)
        for name, sl in e.ghost.items():
            if name in b and sl.stop > sl.start:
                g[sl.start - e.nCells:sl.stop - e.nCells] = b[name]
        out[e.boundary] = g[-1 - e.face[e.boundary]]
        return out

    def flux_tensor(self, T, Tb, comps=None):
        if hasattr(T, "space"):
            if len(self._sf_axes) < 3:
                if comps is not None and len(comps) < 3:
                    z_s = np.zeros(self.e.S, self.dtype)
                    out_c = []
                    for j in range(3):
                        if j not in comps:
                            out_c.append(z_s)
                            continue
                        acc = None
                        for i in self._sf_axes:
                            tbi = None if Tb is None else {k: arr[..., i, j] for k, arr in Tb.items()}
                            term = self.e.Sf[..., i] * self.interp(T[:, i, j], tbi)
                            acc = term if acc is None else acc + term
                        out_c.append(acc)
                    return np.stack(out_c, -1)
                acc = None
                for i in self._sf_axes:
                    tbi = None if Tb is None else {k: arr[..., i, :] for k, arr in Tb.items()}
                    term = self.e.Sf[..., i][..., None] * self.interp(T[:, i, :], tbi)
                    acc = term if acc is None else acc + term
                return acc
            return _vdot(self.e.Sf, self.interp(T, Tb))
        T = np.asarray(T, self.dtype)
        g = self._host_ghosts(T, Tb)
        out = np.empty((self.e.nCells, self.e.S) + T.shape[2:], self.dtype)
        for r in self._rows():
            out[r] = _vdot(self.e.Sf[r], self._interp_host(T, Tb, r, g))
        return out

    def div_tensor(self, T, Tb, comps=None):
        """V * surface_integrate(flux_tensor(T, Tb)) == rowsum(Sf & interp(T, Tb)) using the cancellation-free delta
        form: sum_f Sf_f (T_self + w_nb (T_e - T_self)) = (sum_f Sf_f) T_self + sum_f (w_nb Sf_f) (T_e - T_self)."""
        e = self.e
        ax = self._sf_axes
        closed = self._closed
        if comps is not None and len(comps) < 3:
            z = np.zeros(e.nCells, self.dtype)
            out_c = []
            for j in range(3):
                if j not in comps:
                    out_c.append(z)
                    continue
                acc_s = None
                acc_nb = None
                for i in ax:
                    tij = T[:, i, j]
                    xo = self.nb(tij)
                    tbi = None if Tb is None else {k: arr[..., i, j] for k, arr in Tb.items()}
                    bv = self.bslots(self.cells_on(tij) if tbi is None else tbi, tij)
                    te = np.where(e.boundary, bv, xo)
                    tn = self._sf_nb[..., i] * (te - tij[:, None])
                    acc_nb = tn if acc_nb is None else acc_nb + tn
                    if not closed:
                        ts = self._sf_sum[:, i] * tij
                        acc_s = ts if acc_s is None else acc_s + ts
                rs = self.rowsum(acc_nb)
                out_c.append(rs if closed else acc_s + rs)
            return np.stack(out_c, -1)
        xo = self.nb(T)
        bv = self.bslots(self.cells_on(T) if Tb is None else Tb, T)
        te = np.where(_b(e.boundary, xo), bv, xo)
        dt = te - T[:, None]
        acc_s = None
        acc_nb = None
        for i in ax:
            tn = self._sf_nb[..., i, None] * dt[:, :, i, :]
            acc_nb = tn if acc_nb is None else acc_nb + tn
            if not closed:
                ts = self._sf_sum[:, i, None] * T[:, i, :]
                acc_s = ts if acc_s is None else acc_s + ts
        rs = self.rowsum(acc_nb)
        return rs if closed else acc_s + rs

    def grad(self, field, limited=None, need_b=True):
        """Gauss linear gradient and its patch values (normal part replaced by the patch snGrad, as gaussGrad).
        limited: the k of cellLimited, 0 for none; by default as gradSchemes says for the field."""
        e = self.e
        x = field.internal
        if limited is None and getattr(field, "grad_held", None) is not None:
            g, gb = field.grad_held
            if gb is None and need_b:
                gb = self.grad_b(field, g)
                field.grad_held = (g, gb)
            return g, gb
        xb = {k: b.value for k, b in field.bc.items()}
        if hasattr(x, "space"):
            comps = getattr(field, "_active_comps", None) if x.ndim == 2 else None
            closed = self._closed
            if len(self._sf_axes) < 3 and comps is not None and len(comps) < 3:
                ax = self._sf_axes
                dx_c = {}
                for j in comps:
                    xj = x[:, j]
                    xo = self.nb(xj)
                    bv = self.bslots({k: v[:, j] for k, v in xb.items()}, xj)
                    dx_c[j] = np.where(e.boundary, bv, xo) - xj[:, None]
                z = np.zeros(x.shape[1], self.dtype)
                rows = []
                for i in range(3):
                    if i in ax:
                        rows.append(np.stack([
                            ((self.rowsum(self._sf_nb[..., i] * dx_c[j]) if closed else
                              self._sf_sum[:, i] * x[:, j] + self.rowsum(self._sf_nb[..., i] * dx_c[j])) * self._invV) if j in comps else 0.0
                            for j in range(x.shape[1])
                        ], -1))
                    else:
                        rows.append(z)
                g = np.stack(rows, 1)
            else:
                xo = self.nb(x)
                bv = self.bslots(xb, x)
                dx = np.where(_b(e.boundary, xo), bv, xo) - x[:, None]
                if len(self._sf_axes) < 3:
                    ax = self._sf_axes
                    if x.ndim == 1:
                        g = np.stack([((self.rowsum(self._sf_nb[..., i] * dx) if closed else
                                        self._sf_sum[:, i] * x + self.rowsum(self._sf_nb[..., i] * dx)) * self._invV) if i in ax else 0.0 for i in range(3)], 1)
                    else:
                        z = np.zeros(x.shape[1], self.dtype)
                        g = np.stack([
                            ((self.rowsum(self._sf_nb[..., i, None] * dx) if closed else
                              self._sf_sum[:, i, None] * x + self.rowsum(self._sf_nb[..., i, None] * dx)) * self._invV[:, None]) if i in ax else z
                            for i in range(3)
                        ], 1)
                elif x.ndim == 1:
                    rs = self.rowsum(self._sf_nb * dx[..., None])
                    g = (rs if closed else self._sf_sum * x[:, None] + rs) * self._invV[:, None]
                else:
                    rs = self.rowsum(self._sf_nb[..., :, None] * dx[..., None, :])
                    g = (rs if closed else self._sf_sum[:, :, None] * x[:, None, :] + rs) * self._invV[:, None, None]
        else:
            x = np.asarray(x, self.dtype)
            gh = self._host_ghosts(x, xb)
            g = None
            if e.cyclic is None and (x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 3)):
                from .. import _native
                g = _native.ell_grad_host(self, x, gh)
            if g is None:
                g = np.empty((e.nCells, 3) + x.shape[1:], self.dtype)
                for r in self._rows():
                    xf = self._interp_host(x, xb, r, gh)
                    if x.ndim == 1:
                        g[r] = self.rowsum(e.Sf[r] * xf[..., None]) / e.V[r, None]
                    else:
                        g[r] = self.rowsum(e.Sf[r][..., :, None] * xf[..., None, :]) / e.V[r, None, None]
                del xf
        k = self.grad_limit.get(getattr(field, "name", None)) if limited is None else limited
        if k:
            g = self._cell_limited(field, g, float(k))
        return g, (self.grad_b(field, g) if need_b else None)

    def grad_b(self, field, g):
        """Patch boundary values of gradient g (normal part replaced by patch snGrad)."""
        x = field.internal
        gb = {}
        for k, b in field.bc.items():
            p = b.patch
            gi = g[p.faceCells]
            nf = p.nf.astype(self.dtype)
            sn = b.snGrad()
            if x.ndim == 1:
                gb[k] = gi + nf * (sn - _dot(nf, gi))[:, None]
            else:
                gi = fields.symmetry_grad(p, gi)
                gb[k] = gi + nf[:, :, None] * (sn - _vdot(nf, gi))[:, None, :]
            gb[k] = gb[k].astype(self.dtype)
        return gb

    def _cell_limited(self, field, g, k):
        """cellLimited<minmod> Gauss linear k (cellLimitedGrad::calcGrad): per cell and component, the extrapolation to
        every face centre may not leave [min, max] of the cell, its face neighbours and its patch values."""
        x = field.internal
        bvd = {k: b.value for k, b in field.bc.items()}
        if hasattr(x, "space") or hasattr(g, "space"):
            return self._cell_limited_traced(x, g, bvd, k, comps=getattr(field, "_active_comps", None))
        gh = self.ghosts(bvd, x)
        if self.e.cyclic is None and (x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 3)):
            from .. import _native
            nat = _native.ell_cell_limited(self, np.asarray(x, self.dtype), np.asarray(g, self.dtype), gh, k)
            if nat is not None:
                return nat
        out = np.empty(g.shape, g.dtype)
        rows = self._rows()
        pool = _ops_pool() if len(rows) > 1 else None

        def block(r):   # rows are independent: a block on a thread computes exactly what it computes in the loop
            out[r] = self._cell_limited_rows(x, g, self._bslots_rows(gh, r), r, k)
        if pool is None:
            for r in rows:
                block(r)
        else:
            for f in [pool.submit(block, r) for r in rows]:
                f.result()
        return out

    def _cell_limited_traced(self, x, g, bvd, k, comps=None):
        e = self.e
        if x.ndim == 2 and comps is not None and len(comps) < 3:
            ax = self._geom_axes
            small = 1e-15
            lims = {}
            for j in comps:
                xj = x[:, j]
                xo = self.nb(xj)
                xs = np.broadcast_to(xj[:, None], xo.shape)
                bv = self.bslots({bn: bv_arr[:, j] for bn, bv_arr in bvd.items()}, xj)
                nb = np.where(e.internal, xo, np.where(e.boundary, bv, xs))
                maxD = self.rowmax(nb, xj) - xj
                minD = self.rowmin(nb, xj) - xj
                maxD, minD = _widen(maxD, minD, k)
                acc = None
                for i in ax:
                    term = e.dlim[..., i] * g[:, None, i, j]
                    acc = term if acc is None else acc + term
                pos, neg = acc > small, acc < -small
                r = np.where(pos, maxD[:, None] / np.where(pos, acc, 1.0),
                             np.where(neg, minD[:, None] / np.where(neg, acc, 1.0), 1.0))
                r = np.where(e.mask, np.minimum(r, 1.0), 1.0)
                lims[j] = self.rowmin(r, np.ones_like(xj))
            z = np.zeros(x.shape[1], self.dtype)
            rows = []
            for i in range(3):
                if i in ax:
                    rows.append(np.stack([g[:, i, j] * lims[j] if j in comps else 0.0 for j in range(x.shape[1])], -1))
                else:
                    rows.append(z)
            return np.stack(rows, 1)
        xo = self.nb(x)
        xs = np.broadcast_to(x[:, None], xo.shape)
        bv = self.bslots(bvd, x)
        nb = np.where(_b(e.internal, xo), xo, np.where(_b(e.boundary, bv), bv, xs))
        maxD = self.rowmax(nb, x) - x
        minD = self.rowmin(nb, x) - x
        maxD, minD = _widen(maxD, minD, k)
        if len(self._geom_axes) < 3:
            acc = None
            for i in self._geom_axes:
                if x.ndim == 1:
                    term = e.dlim[..., i] * g[:, None, i]
                else:
                    term = e.dlim[..., i][..., None] * g[:, None, i, :]
                acc = term if acc is None else acc + term
            ext = acc
        elif x.ndim == 1:
            ext = _dot(e.dlim, g[:, None, :])
        else:
            ext = _vdot(e.dlim, g[:, None])
        small = 1e-15
        pos, neg = ext > small, ext < -small
        r = np.where(pos, maxD[:, None] / np.where(pos, ext, 1.0),
                     np.where(neg, minD[:, None] / np.where(neg, ext, 1.0), 1.0))
        r = np.where(_b(e.mask, r), np.minimum(r, 1.0), 1.0)
        lim = self.rowmin(r, np.ones_like(x))
        return g * lim[:, None] if x.ndim == 1 else g * lim[:, None, :]

    def _cell_limited_rows(self, x, g, bv, r, k):
        """_cell_limited on host rows r: the same operations in the same order, one block of slot temporaries."""
        e = self.e
        cn = self.cnbr[r]
        dlim = e.slot_dlim(r)
        xr, gr = x[r], g[r]
        xo = self.nb(x, r)
        xs = np.broadcast_to(xr[:, None], xo.shape)
        nb = np.where(_b(e.internal[r], xo), xo, np.where(_b(e.boundary[r], bv), bv, xs))
        del xo
        maxD = self.rowmax(nb, xr) - xr
        minD = self.rowmin(nb, xr) - xr
        maxD, minD = _widen(maxD, minD, k)
        del nb
        if x.ndim == 1:
            ext = _dot(dlim, gr[:, None, :])
        else:
            ext = _vdot(dlim, gr[:, None])
        del dlim
        small = 1e-15
        pos, neg = ext > small, ext < -small
        q = np.where(pos, maxD[:, None] / np.where(pos, ext, 1.0),
                     np.where(neg, minD[:, None] / np.where(neg, ext, 1.0), 1.0))
        del pos, neg, ext
        q = np.where(_b(e.mask[r], q), np.minimum(q, 1.0), 1.0)
        lim = self.rowmin(q, np.ones_like(xr))
        return gr * lim[:, None] if x.ndim == 1 else gr * lim[:, None, :]

    def _sn_scheme(self, table, field):
        """(delta coefficients per slot, limit) of a field's laplacian or snGrad scheme: `orthogonal` takes 1 / |d|
        and no correction, the others nonOrthDeltaCoeffs and the correction times the limit (None: all of it)."""
        v = table.get(getattr(field, "name", None))
        if v == "orthogonal":
            return (self.e.dco, 0.0)
        if self._orth:
            return (self.e.dc, 0.0)
        return (self.e.dc, v)

    def nonorth_corr(self, g, field=None, limit=None):
        """The non-orthogonal correction of snGrad(field) per slot from the cell gradient g; with `limit` the one of
        `limited corrected <limit>` (fvm.limit_correction; needs the field for the uncorrected part)."""
        e = self.e
        x = None if limit is None else field.internal
        if hasattr(g, "space"):
            if self._orth:
                return np.zeros((e.nCells, e.S) + g.shape[2:], self.dtype)
            if limit is None:
                if len(self._geom_axes) < 3:
                    acc = None
                    for i in self._geom_axes:
                        gi = g[:, i]
                        gi_nb = self.nb(gi)
                        cs = self._corr_self[..., i] if g.ndim == 2 else self._corr_self[..., i, None]
                        cn = self._corr_nb[..., i] if g.ndim == 2 else self._corr_nb[..., i, None]
                        term = cs * gi[:, None] + cn * gi_nb
                        acc = term if acc is None else acc + term
                    return acc
                g_nb = self.nb(g)
                return (_dot(self._corr_self, g[:, None]) + _dot(self._corr_nb, g_nb)) if g.ndim == 2 else (
                    _vdot(self._corr_self, g[:, None]) + _vdot(self._corr_nb, g_nb))
            if len(self._geom_axes) < 3:
                acc = None
                for i in self._geom_axes:
                    gfi = self.interp(g[:, i], internal_only=True)
                    term = (e.corr[..., i] * gfi) if g.ndim == 2 else (e.corr[..., i][..., None] * gfi)
                    acc = term if acc is None else acc + term
                c = acc
            else:
                gf = self.interp(g, internal_only=True)
                c = _dot(e.corr, gf) if g.ndim == 2 else _vdot(e.corr, gf)
            c = fvm.limit_correction(_b(e.dc, c) * (self.nb(x) - x[:, None]), c, limit, vector=g.ndim == 3)
            return np.where(_b(e.internal, c), c, 0)
        g = np.asarray(g, self.dtype)
        gh = self._host_ghosts(g, None)
        out = np.empty((e.nCells, e.S) + g.shape[2:], self.dtype)
        for r in self._rows():
            gf = self._interp_host(g, None, r, gh)
            cr = e.slot_corr(r)
            c = _dot(cr, gf) if g.ndim == 2 else _vdot(cr, gf)
            if limit is not None:
                c = fvm.limit_correction(_b(e.dc[r], c) * (x[self.cnbr[r]] - x[r][:, None]), c, limit,
                                         vector=g.ndim == 3)
            out[r] = np.where(_b(e.internal[r], c), c, 0)
        return out

    def snGrad(self, field, g):
        e = self.e
        x = field.internal
        bvd = {k: b.snGrad() for k, b in field.bc.items()}
        if hasattr(x, "space") or hasattr(g, "space"):
            xo = self.nb(x)
            dc, limit = self._sn_scheme(self.sn_limit, field)
            i = dc * (xo - x[:, None])
            if limit != 0:
                i = i + self.nonorth_corr(g, field, limit)
            bv = self.bslots(bvd, x)
            return np.where(e.boundary, bv, np.where(e.internal, i, 0))
        dc, limit = self._sn_scheme(self.sn_limit, field)
        g = np.asarray(g, self.dtype)
        gg = self._host_ghosts(g, None)
        gb = self.ghosts(bvd, x)
        out = np.empty((e.nCells, e.S), self.dtype)
        for r in self._rows():
            i = dc[r] * (self.nb(x, r) - x[r, None])
            if limit != 0:
                gf = self._interp_host(g, None, r, gg)
                cr = e.slot_corr(r)
                c = _dot(cr, gf) if g.ndim == 2 else _vdot(cr, gf)
                del gf, cr
                if limit is not None:
                    c = fvm.limit_correction(i, c, limit, vector=False)
                i = i + np.where(_b(e.internal[r], c), c, 0)
                del c
            out[r] = np.where(e.boundary[r], self._bslots_rows(gb, r), np.where(e.internal[r], i, 0))
        return out

    def per(self, s, f):
        """s / f per slot; a row's unused slots, where both are 0, stay 0."""
        return s / np.where(_b(self.e.mask, f), f, 1)

    def surface_integrate(self, s):
        if hasattr(s, "space"):
            return self.rowsum(s) * _b(self._invV, s[:, 0])
        return self.rowsum(s) / _b(self.e.V, s[:, 0])

    def face_average(self, s):
        e = self.e
        num = self.rowsum(s * _b(e.magSf, s))
        return num / _b(self.rowsum(e.magSf), num)

    # ---- matrices ------------------------------------------------------------------------------------------------------
    def _scale_one(self, s, a, neg=False):
        """s * a (or -(s * a) if neg), parallel on large numpy arrays and preserving 0-stride axes."""
        if type(s) is np.ndarray and type(a) is np.ndarray:
            dt = np.result_type(s, a)
            if _is_zero_broadcast(a):
                return np.broadcast_to(np.zeros(1, dt), a.shape)
            # 0-stride trailing axis (e.g. scalar BC broadcast over vector components): scale (N, S, 1) and rebroadcast
            if a.ndim == 3 and a.strides[2] == 0 and s.shape[:2] == a.shape[:2]:
                a1 = a[..., :1]
                out1 = np.empty(a1.shape, dt)
                pool = _ops_pool() if a.shape[0] >= 65536 else None
                if pool is not None:
                    chunks = _row_chunks(a.shape[0], _ops_workers())
                    def _run1(sl):
                        np.multiply(_b(s[sl], a1[sl]), a1[sl], out=out1[sl])
                        if neg:
                            np.negative(out1[sl], out=out1[sl])
                    for fut in [pool.submit(_run1, sl) for sl in chunks]:
                        fut.result()
                else:
                    np.multiply(_b(s, a1), a1, out=out1)
                    if neg:
                        np.negative(out1, out=out1)
                out1.flags.writeable = False
                return np.broadcast_to(out1, a.shape)
            ip = a.dtype == dt and a.flags.writeable and a.base is None
            if a.shape[0] >= 65536 and s.shape[:2] == a.shape[:2]:
                pool = _ops_pool()
                if pool is not None:
                    out = a if ip else np.empty(a.shape, dt)
                    chunks = _row_chunks(a.shape[0], _ops_workers())
                    def _run(sl):
                        np.multiply(_b(s[sl], a[sl]), a[sl], out=out[sl])
                        if neg:
                            np.negative(out[sl], out=out[sl])
                    for fut in [pool.submit(_run, sl) for sl in chunks]:
                        fut.result()
                    return out
            if ip:
                a *= _b(s, a)
                if neg:
                    np.negative(a, out=a)
                return a
            out = _b(s, a) * a
            if neg:
                np.negative(out, out=out)
            return out
        # Traced s with 0-stride zero ndarray a: pass tiny trailing-shape zero so T._lift avoids full-size transpose
        if type(a) is np.ndarray and _is_zero_broadcast(a) and hasattr(s, "space"):
            z = np.zeros(a.shape[1:], a.dtype)
            sb = _b(s, a)
            return (-sb) * z if neg else sb * z
        sb = _b(s, a)
        return (-sb) * a if neg else sb * a

    def _scale_bc(self, s, ic, bc):
        """(s ic, -s bc) per slot; in place on numpy operands (s ic == ic s and -(s bc) == (-s) bc, bit for bit)."""
        if type(s) is np.ndarray and type(ic) is np.ndarray and type(bc) is np.ndarray:
            dt_ic = np.result_type(s, ic)
            dt_bc = np.result_type(s, bc)
            ic_z = _is_zero_broadcast(ic)
            bc_z = _is_zero_broadcast(bc)
            if ic_z and bc_z:
                return np.broadcast_to(np.zeros(1, dt_ic), ic.shape), np.broadcast_to(np.zeros(1, dt_bc), bc.shape)
            ip_ic = ic.dtype == dt_ic and ic.flags.writeable and ic.base is None
            ip_bc = bc.dtype == dt_bc and bc.flags.writeable and bc.base is None
            if ip_ic and ip_bc and ic.shape[0] >= 65536 and s.shape[:2] == ic.shape[:2]:
                pool = _ops_pool()
                if pool is not None:
                    chunks = _row_chunks(ic.shape[0], _ops_workers())
                    def _run_ip(sl):
                        ic[sl] *= _b(s[sl], ic[sl])
                        bc[sl] *= _b(s[sl], bc[sl])
                        np.negative(bc[sl], out=bc[sl])
                    for fut in [pool.submit(_run_ip, sl) for sl in chunks]:
                        fut.result()
                    return ic, bc
        return self._scale_one(s, ic, neg=False), self._scale_one(s, bc, neg=True)

    def _bc_coeffs(self, field, kind):
        ic, bc = {}, {}
        for k, b in field.bc.items():
            if kind == "value":
                ic[k], bc[k] = b.valueInternalCoeffs(1.0), b.valueBoundaryCoeffs(1.0)
            else:
                ic[k], bc[k] = b.gradientInternalCoeffs(), b.gradientBoundaryCoeffs()
        return self.bslots(ic, field.internal), self.bslots(bc, field.internal)

    def _lap_gms_off_diag(self, gamma, dc):
        """Compute (gms, off, diag) = (gamma * magSf, where(internal, dc * gms, 0), -rowsum(off)) in parallel chunks."""
        e = self.e
        magSf, internal = e.magSf, e.internal
        pool = _ops_pool() if (
            e.nCells >= 65536 and type(magSf) is np.ndarray and type(dc) is np.ndarray
            and (type(gamma) is np.ndarray or np.isscalar(gamma))
        ) else None
        if pool is None:
            gms = gamma * magSf
            off = np.where(internal, dc * gms, 0)
            return gms, off, -self.rowsum(off)
        dt_g = np.result_type(gamma, magSf)
        dt_o = np.result_type(dc, dt_g)
        gms = np.empty(magSf.shape, dt_g)
        off = np.empty(magSf.shape, dt_o)
        diag = np.empty(e.nCells, dt_o)
        is_arr = type(gamma) is np.ndarray and gamma.ndim >= 1
        S = magSf.shape[1]
        chunks = _row_chunks(e.nCells, _ops_workers())
        def _chunk(sl):
            g_sl = gamma[sl] if is_arr else gamma
            gm = np.multiply(g_sl, magSf[sl], out=gms[sl])
            o_sl = np.where(internal[sl], dc[sl] * gm, 0)
            off[sl] = o_sl
            acc = o_sl[:, 0].copy()
            for j in range(1, S):
                acc += o_sl[:, j]
            np.negative(acc, out=diag[sl])
        for fut in [pool.submit(_chunk, sl) for sl in chunks]:
            fut.result()
        return gms, off, diag

    def laplacian(self, gamma, field):
        update_coeffs(field)
        e = self.e
        M = EllMatrix(self, field)
        dc, limit = self._sn_scheme(self.lap_limit, field)
        if (hasattr(gamma, "space") or hasattr(field.internal, "space")) and limit is None and not self._orth and dc is e.dc:
            M.off = gamma * self._dc_magSf_int
            M.diag = -self.rowsum(M.off)
            ic, bc = self._bc_coeffs(field, "gradient")
            gms_b = gamma * self._magSf_bnd
            M.bdiag, M.bsrc = self._scale_bc(gms_b, ic, bc)
            g, _ = self.grad(field, need_b=False) if getattr(field, 'grad_held', None) is not None else self.grad(field)
            if len(self._geom_axes) < 3:
                acc = None
                for i in self._geom_axes:
                    gi = g[:, i]
                    gi_nb = self.nb(gi)
                    cs = self._corr_self_m[..., i] if g.ndim == 2 else self._corr_self_m[..., i, None]
                    cn = self._corr_nb_m[..., i] if g.ndim == 2 else self._corr_nb_m[..., i, None]
                    term = cs * gi[:, None] + cn * gi_nb
                    acc = term if acc is None else acc + term
                c_m = acc
            else:
                g_nb = self.nb(g)
                c_m = (_dot(self._corr_self_m, g[:, None]) + _dot(self._corr_nb_m, g_nb)) if g.ndim == 2 else (
                    _vdot(self._corr_self_m, g[:, None]) + _vdot(self._corr_nb_m, g_nb))
            fc = _b(gamma, c_m) * c_m
            M.fluxCorr = fc
            M.source = M.source - self.rowsum(fc)
            return M
        gms, M.off, M.diag = self._lap_gms_off_diag(gamma, dc)
        ic, bc = self._bc_coeffs(field, "gradient")
        M.bdiag, M.bsrc = self._scale_bc(gms, ic, bc)
        if limit == 0:
            return M
        g, _ = self.grad(field, need_b=False) if getattr(field, 'grad_held', None) is not None else self.grad(field)
        corr = self.nonorth_corr(g, field, limit)
        if type(corr) is np.ndarray and type(gms) is np.ndarray and corr.dtype == np.result_type(gms, corr):
            corr *= _b(gms, corr)                    # gms corr == corr gms, in place on the host
            fc = corr
        else:
            fc = _b(gms, corr) * corr
        del corr
        M.fluxCorr = fc
        M.source = M.source - self.rowsum(fc)
        return M

    def sub_laplacian(self, M, gamma, field):
        """M -= laplacian(gamma, field), each coefficient array subtracted as soon as it is built, so the laplacian's
        matrix never exists whole (host numpy only; otherwise the plain merge). Same values, same operations."""
        e = self.e
        x = field.internal
        if (type(x) is not np.ndarray or type(gamma) is not np.ndarray
                or not all(_inplace(getattr(M, k), getattr(M, k)) for k in ("diag", "off", "bdiag", "bsrc", "source"))):
            M -= self.laplacian(gamma, field)
            return M
        dc, limit = self._sn_scheme(self.lap_limit, field)
        gms, off, diag = self._lap_gms_off_diag(gamma, dc)
        M._sub("diag", diag)
        del diag
        M._sub("off", off)
        del off
        ic, bc = self._bc_coeffs(field, "gradient")
        bdiag, bsrc = self._scale_bc(gms, ic, bc)
        del ic, bc
        M._sub("bdiag", bdiag)
        del bdiag
        M._sub("bsrc", bsrc)
        del bsrc
        if limit == 0:
            return M
        g, _ = self.grad(field, need_b=False) if getattr(field, 'grad_held', None) is not None else self.grad(field)
        corr = self.nonorth_corr(g, field, limit)
        del g
        if corr.dtype == np.result_type(gms, corr):
            corr *= _b(gms, corr)
            fc = corr
        else:
            fc = _b(gms, corr) * corr
        del corr
        M._sub("source", np.zeros(M.source.shape, self.dtype) - self.rowsum(fc))
        if M.fluxCorr is None:
            M.fluxCorr = -1 * fc
        else:
            M.fluxCorr = M.fluxCorr + -1 * fc
        return M

    def div(self, phi, field, scheme, bounded=True):
        """Gauss convection with OpenFOAM's weights; upwind decisions taken on the owner-oriented flux."""
        e = self.e
        update_coeffs(field)
        x = field.internal
        M = EllMatrix(self, field)
        if hasattr(phi, "space") and scheme in ("upwind", "linearUpwind", "linearUpwindV"):
            neg_phi = np.minimum(phi, 0.0)
            M.off = np.where(e.internal, neg_phi, 0.0)
            pf = np.where(e.boundary, phi, 0.0)
            if bounded:
                M.diag = -self.rowsum(np.where(e.internal, neg_phi, pf))
            else:
                M.diag = self.rowsum(np.where(e.internal, np.maximum(phi, 0.0), 0.0))
            ic, bc = self._bc_coeffs(field, "value")
            M.bdiag, M.bsrc = self._scale_bc(pf, ic, bc)
            if scheme in fvm.LINEAR_UPWIND:
                g, _ = self.grad(field, self.lu_limit.get(getattr(field, "name", None)))
                own = self._side_pos
                phiO = np.where(own, phi, -phi)
                up_self = np.where(own, phiO > 0, phiO <= 0)
                ff = self._lu_flux(x, g, phi, phiO, own, up_self, scheme, None, e.dother, e.dself,
                                   comps=getattr(field, "_active_comps", None))
                M.source = M.source - self.rowsum(ff)
            return M
        own = self._side_pos
        phiO = np.where(own, phi, -phi)              # owner-oriented flux of each slot's face
        corr = None
        if scheme in ("upwind", *fvm.LINEAR_UPWIND):
            wO = (phiO >= 0).astype(self.dtype)
            if scheme == "LUST":   # LUST::weights: 0.75 linear + 0.25 upwind, with 0.25 of linearUpwind's correction
                wO = 0.75 * e.wown + 0.25 * wO
        elif scheme == "linear":
            wO = e.wown
        elif isinstance(scheme, tuple) and scheme[0] in ("limitedLinear", "limitedLinearV"):
            assert scheme[0] == "limitedLinear" or x.ndim == 2, (scheme, x.shape)
            wO = self._limited_linear_wown(field, phiO, scheme[1], v=scheme[0] == "limitedLinearV")
        elif isinstance(scheme, tuple) and scheme[0] in ("filteredLinear3", "filteredLinear3V"):
            assert scheme[0] == "filteredLinear3" or x.ndim == 2, (scheme, x.shape)
            wO = self._filtered_linear3_wown(field, phiO, scheme[1], v=scheme[0] == "filteredLinear3V")
        elif scheme == "vanLeerV":
            assert x.ndim == 2, x.shape
            wO = self._limited_wown(field, phiO, fvm.van_leer)
        else:
            raise ValueError(scheme)
        wS = np.where(own, wO, 1 - wO)               # weight of this row's own value
        del wO
        M.off = np.where(e.internal, phi * (1 - wS), 0)
        M.diag = self.rowsum(np.where(e.internal, wS * phi, 0))
        del wS
        if scheme not in fvm.LINEAR_UPWIND:
            del phiO, own
        ic, bc = self._bc_coeffs(field, "value")
        pf = np.where(e.boundary, phi, 0)
        M.bdiag, M.bsrc = self._scale_bc(pf, ic, bc)
        del pf
        if scheme in fvm.LINEAR_UPWIND:
            g, _ = self.grad(field, self.lu_limit.get(getattr(field, "name", None)))
            up_self = np.where(own, phiO > 0, phiO <= 0)
            if hasattr(x, "space") or hasattr(g, "space") or hasattr(phi, "space"):
                ff = self._lu_flux(x, g, phi, phiO, own, up_self, scheme, None, e.dother, e.dself,
                                   comps=getattr(field, "_active_comps", None))
                M.source = M.source - self.rowsum(ff)
            else:
                rs = np.empty(M.source.shape, self.dtype)
                for r in self._rows():
                    ff = self._lu_flux(x, g, phi[r], phiO[r], own[r], up_self[r], scheme, r, e.slot_dother(r),
                                       e.slot_dself(r))
                    rs[r] = self.rowsum(ff)
                del ff
                M.source = M.source - rs
        if bounded:
            M.diag = M.diag - self.rowsum(phi)
        return M

    def _lu_flux(self, x, g, phi, phiO, own, up_self, scheme, r, dother, dself, comps=None):
        """phi x linearUpwind(V) correction on the slots of rows r (all rows on the traced path)."""
        e = self.e
        if hasattr(g, "space") and r is None and len(self._geom_axes) < 3 and x.ndim > 1 and comps is not None and len(comps) < 3:
            corr_c = {}
            for j in comps:
                acc = None
                for i in self._geom_axes:
                    gij = g[:, i, j]
                    goij = self.nb(gij, None)
                    gup = np.where(up_self, np.broadcast_to(gij[:, None], goij.shape), goij)
                    di = np.where(up_self, dself[..., i], dother[..., i])
                    term = di * gup
                    acc = term if acc is None else acc + term
                corr_c[j] = acc
            if scheme == "linearUpwindV":
                sfCorrs = None
                maxCorrs = None
                wl = e.wown
                pos_phi = phiO > 0
                for j in comps:
                    xj = x[:, j]
                    xo = self.nb(xj, None)
                    xs = np.broadcast_to(xj[:, None], xo.shape)
                    xP, xN = np.where(own, xs, xo), np.where(own, xo, xs)
                    mc = np.where(pos_phi, (1.0 - wl) * (xN - xP), wl * (xP - xN))
                    cj = corr_c[j]
                    sfCorrs = cj * cj if sfCorrs is None else sfCorrs + cj * cj
                    maxCorrs = cj * mc if maxCorrs is None else maxCorrs + cj * mc
                vsmall = 1e-300 if np.dtype(self.dtype) == np.float64 else 1e-37
                f = np.where(sfCorrs > 0, np.where(maxCorrs < 0, 0.0,
                             np.where(sfCorrs > maxCorrs, maxCorrs / (sfCorrs + vsmall), 1.0)), 1.0)
                for j in comps:
                    corr_c[j] = corr_c[j] * f
            z_s = np.zeros(e.S, self.dtype)
            out_c = []
            for j in range(x.shape[1]):
                if j not in comps:
                    out_c.append(z_s)
                    continue
                ff = phi * corr_c[j]
                if scheme == "LUST":
                    ff = ff * 0.25
                out_c.append(np.where(e.internal, ff, 0))
            return np.stack(out_c, -1)
        if hasattr(g, "space") and r is None and len(self._geom_axes) < 3:
            xo = self.nb(x, r) if scheme == "linearUpwindV" and x.ndim > 1 else None
            r = slice(None)
            acc = None
            for i in self._geom_axes:
                gi = g[:, i]
                goi = self.nb(gi, None)
                gupi = np.where(_b(up_self, goi), np.broadcast_to(gi[:, None], goi.shape), goi)
                di = np.where(up_self, dself[..., i], dother[..., i])
                term = (di[..., None] * gupi) if x.ndim > 1 else (di * gupi)
                acc = term if acc is None else acc + term
            corr = acc
        else:
            go = self.nb(g, r)
            xo = self.nb(x, r) if scheme == "linearUpwindV" and x.ndim > 1 else None
            r = slice(None) if r is None else r
            if hasattr(go, "space"):
                gup = np.where(_b(up_self, go), np.broadcast_to(g[:, None], go.shape), go)
                d = np.where(up_self[..., None], dself, dother)
            else:
                gup = go
                np.copyto(gup, np.broadcast_to(g[r, None], gup.shape), where=_b(up_self, gup))
                d = np.where(up_self[..., None], dself, dother)   # dself / dother are the mesh's (Ell rows memo): read-only
            del go
            corr = _vdot(d, gup) if x.ndim > 1 else _dot(d, gup)
            del gup, d
        if scheme == "linearUpwindV" and x.ndim > 1:
            # linearUpwindV::correction: the correction may not pass the linear-interpolate's own difference
            xs = np.broadcast_to(x[r, None], xo.shape)
            if hasattr(xo, "space") and r == slice(None):
                wm = np.where(up_self, self._wnbr, self._neg_wself)
                maxCorr = _b(wm, xo) * (xo - xs)
            else:
                xP, xN = np.where(_b(own, xo), xs, xo), np.where(_b(own, xo), xo, xs)
                wl = _b(e.wown[r], xo)
                maxCorr = np.where(_b(phiO > 0, xo), (1.0 - wl) * (xN - xP), wl * (xP - xN))
            sfCorrs = _dot(corr, corr)
            maxCorrs = _dot(corr, maxCorr)
            vsmall = 1e-300 if np.dtype(self.dtype) == np.float64 else 1e-37
            f = np.where(sfCorrs > 0, np.where(maxCorrs < 0, 0.0,
                         np.where(sfCorrs > maxCorrs, maxCorrs / (sfCorrs + vsmall), 1.0)), 1.0)
            corr = corr * f[..., None]
        ff = _b(phi, corr) * corr
        if scheme == "LUST":   # a traced multiply: only the scheme that needs it pays for it
            ff = ff * 0.25
        return np.where(_b(e.internal[r], ff), ff, 0)

    def _filtered_linear3_wown(self, field, phiO, k, v=False):
        """filteredLinear3(k) / filteredLinear3V(k) owner weight per slot (OpenFOAM filteredLinear3[V].H)."""
        e = self.e
        x = field.internal
        xo = self.nb(x)
        own = self._side_pos
        g, _ = self.grad(field)
        d = np.where(own[..., None], e.dCC, -e.dCC)  # C_nei - C_own
        go = self.nb(g)
        if x.ndim == 2:
            assert v, "filteredLinear3 on a vector field requires filteredLinear3V"
            gP = np.where(own[..., None, None], g[:, None], go)
            gN = np.where(own[..., None, None], go, g[:, None])
            dfV = np.where(own[..., None], xo - x[:, None], x[:, None] - xo)
            df = (dfV * dfV).sum(axis=-1)
            dgP = (d[..., :, None] * gP).sum(axis=-2)
            dgN = (d[..., :, None] * gN).sum(axis=-2)
            dP = 2.0 * (dfV * dgP).sum(axis=-1)
            dN = 2.0 * (dfV * dgN).sum(axis=-1)
        else:
            gP = np.where(own[..., None], g[:, None], go)
            gN = np.where(own[..., None], go, g[:, None])
            df = np.where(own, xo - x[:, None], x[:, None] - xo)
            dP = 2.0 * _dot(d, gP)
            dN = 2.0 * _dot(d, gN)
        den = np.maximum((dN + dP) * (dN + dP), 1e-15)
        lim = np.minimum(np.maximum(1.0 - k * (dN - df) * (dP - df) / den, 0.0), 1.0)
        return (lim * e.wown + (1.0 - lim) * (phiO >= 0)).astype(self.dtype)

    def _limited_linear_wown(self, field, phiO, k, v=False):
        """limitedLinear(k) owner weight per slot; limitedLinearV for a vector field when v, else a vector is
        limited on its squared magnitude (limitFuncs::magSqr), one weight for all components."""
        return self._limited_wown(field, phiO, lambda r: np.maximum(np.minimum((2.0 / max(k, 1e-15)) * r, 1.0), 0.0),
                                  mag_sqr=not v)

    def _limited_wown(self, field, phiO, limiter, mag_sqr=False):
        """Owner weight per slot of a limited scheme: limiter(r) of the way from upwind to linear (NVDTVD r;
        OpenFOAM's sign(0) = +1). A vector field takes the V schemes' r (NVDVTVDV): both differences projected on the
        face's own jump phiN - phiP, one weight for the three components; with mag_sqr the scalar r of its squared
        magnitude instead."""
        e = self.e
        x = field.internal
        if x.ndim == 2 and mag_sqr:
            from .fields import VolField
            sq = lambda v: v[..., 0] ** 2 + v[..., 1] ** 2 + v[..., 2] ** 2
            vec = field
            field = VolField("magSqr", self.mesh, np.zeros(self.e.nCells, self.dtype), {".*": {"type": "fixedValue", "value": 0.0}})
            field.internal = sq(x)      # assigned, not passed: the constructor would turn a traced array into numbers
            for n, b in field.bc.items():
                b.value = sq(vec.bc[n].value)
            x = field.internal
        xo = self.nb(x)
        own = self._side_pos
        if getattr(limiter, "of_values", False):    # a limiter of the two cell values (interfaceCompression)
            lim = limiter(np.where(own, x[:, None], xo), np.where(own, xo, x[:, None]))
            return (lim * e.wown + (1 - lim) * (phiO >= 0)).astype(self.dtype)
        g, _ = self.grad(field)
        d = np.where(own[..., None], e.dCC, -e.dCC)  # C_nei - C_own
        if x.ndim == 2:
            jump = np.where(own[..., None], xo - x[:, None], x[:, None] - xo)          # phiN - phiP
            gup = np.where(((phiO > 0) == own)[..., None, None], g[:, None], self.nb(g))        # the upwind cell's
            dg = (d[..., :, None] * gup).sum(axis=-2)                                        # d & grad(U)
            gradf = (jump * jump).sum(axis=-1)
            gradcf = (jump * dg).sum(axis=-1)
            return self._limited_weight(gradf, gradcf, phiO, limiter)
        xP, xN = np.where(own, x[:, None], xo), np.where(own, xo, x[:, None])
        gradf = xN - xP
        if hasattr(g, "space") and len(self._geom_axes) < 3:
            up_self = (phiO > 0) == own
            acc = None
            for i in self._geom_axes:
                gi = g[:, i]
                goi = self.nb(gi)
                gupi = np.where(up_self, gi[:, None], goi)
                di = np.where(own, e.dCC[..., i], -e.dCC[..., i])
                term = di * gupi
                acc = term if acc is None else acc + term
            gradcf = acc
        else:
            gs, go = np.broadcast_to(g[:, None], (e.nCells, e.S, 3)), self.nb(g)
            gP, gN = np.where(own[..., None], gs, go), np.where(own[..., None], go, gs)
            gradcf = np.where(phiO > 0, _dot(d, gP), _dot(d, gN))
        return self._limited_weight(gradf, gradcf, phiO, limiter)

    def _limited_weight(self, gradf, gradcf, phiO, limiter):
        e = self.e
        sgn = lambda a: np.where(a >= 0, 1.0, -1.0)
        big = np.abs(gradcf) >= 1000 * np.abs(gradf)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(big, 2 * 1000 * sgn(gradcf) * sgn(gradf) - 1, 2 * (gradcf / gradf) - 1)
        lim = limiter(r)
        return (lim * e.wown + (1 - lim) * (phiO >= 0)).astype(self.dtype)

    def ddt(self, field, rDeltaT, old, c=1.0):
        M = EllMatrix(self, field)
        M.diag = M.diag + (c * rDeltaT) * self.V
        M.source = M.source + _b(self.V, old) * ((_b(rDeltaT, old) if np.ndim(rDeltaT) else rDeltaT) * old)
        return M

    def ddt_coupling(self, phiCorr, phi, U):
        """ddtScheme::fvcDdtPhiCoeff per slot: 1 - min(|phiCorr| / (|phi| + SMALL), 1), 0 on the patches where U
        fixes its value. |.| is the same from both sides of a face, so both copies of a face agree."""
        if self._ddt_free is None:
            free = {k: np.full(b.patch.size, 0.0 if b.fixes_value else 1.0) for k, b in U.bc.items()}
            self._ddt_free = np.where(self.e.boundary, EllOps.bslots(self, free, self.V), 1).astype(self.dtype)
        return (1.0 - np.minimum(np.abs(phiCorr) / (np.abs(phi) + fvm.SMALL), 1.0)) * self._ddt_free

    _ddt_free = None

    def Sp(self, coeff, field):
        M = EllMatrix(self, field)
        M.diag = M.diag + self.V * coeff
        return M

    def SuSp(self, coeff, field):
        M = EllMatrix(self, field)
        M.diag = M.diag + self.V * np.maximum(coeff, 0)
        M.source = M.source - self.V * np.minimum(coeff, 0) * field.internal
        return M


def _is_zero_broadcast(a):
    return type(a) is np.ndarray and a.strides == (0,) * a.ndim and a.size > 0 and a.flat[0] == 0


def _inplace(a, b):
    """a may take a op= b in place: both plain host arrays of one shape and dtype, a owning its memory."""
    return (type(a) is np.ndarray and type(b) is np.ndarray and a.shape == b.shape and a.dtype == b.dtype
            and a.flags.writeable and a.base is None)


class EllMatrix:
    """A x = source on the ELL layout: diag + off (interior slots); boundary slots split as OpenFOAM's
    internalCoeffs (bdiag, per component) and boundaryCoeffs (bsrc)."""

    def __init__(self, ops, field):
        e = ops.e
        self.ops, self.e, self.psi = ops, e, field
        dt, w = ops.dtype, field.width
        cw = () if w == 1 else (w,)
        z0 = np.zeros(1, dt)
        self.diag = np.zeros(e.nCells, dt)
        self.off = np.broadcast_to(z0, (e.nCells, e.S))
        self.bdiag = np.broadcast_to(z0, (e.nCells, e.S) + cw)
        self.bsrc = np.broadcast_to(z0, (e.nCells, e.S) + cw)
        self.source = np.zeros((e.nCells,) + cw, dt)
        self.fluxCorr = None
        self._diag_sum = None

    def _sub(self, k, b):
        a = getattr(self, k)
        if _inplace(a, b):
            np.subtract(a, b, out=a)
        elif _is_zero_broadcast(a) and type(b) is np.ndarray:
            setattr(self, k, -b.astype(np.result_type(a, b), copy=False))
        else:
            setattr(self, k, a + -1 * b)

    def _merge(self, o, sgn):
        op = np.add if sgn > 0 else np.subtract
        pool = None
        for k in ("diag", "off", "bdiag", "bsrc", "source"):
            a, b = getattr(self, k), getattr(o, k)
            b_z = _is_zero_broadcast(b)
            a_z = _is_zero_broadcast(a)
            if type(a) is np.ndarray and type(b) is np.ndarray:
                dt = np.result_type(a, b)
                out_shape = np.broadcast_shapes(a.shape, b.shape)
                if b_z and a.dtype == dt and a.shape == out_shape:
                    continue
                if a_z and b_z:
                    setattr(self, k, np.broadcast_to(np.zeros(1, dt), out_shape))
                    continue
                if a_z and b.dtype == dt and b.shape == out_shape:
                    setattr(self, k, b.copy() if sgn > 0 else -b)
                    continue
            if _inplace(a, b) and not np.shares_memory(a, b):
                if a.size >= 500000 and a.shape[0] >= 65536 and (b.ndim == 0 or b.shape[0] == a.shape[0]):
                    if pool is None:
                        pool = _ops_pool()
                    if pool is not None:
                        chunks = _row_chunks(a.shape[0], _ops_workers())
                        if b.ndim == 0:
                            for fut in [pool.submit(op, a[sl], b, a[sl]) for sl in chunks]:
                                fut.result()
                        else:
                            for fut in [pool.submit(op, a[sl], b[sl], a[sl]) for sl in chunks]:
                                fut.result()
                        continue
                op(a, b, out=a)   # a + 1*b == a + b, a + -1*b == a - b
            elif type(a) is np.ndarray and type(b) is np.ndarray and a.ndim >= 1 and b.ndim >= 1 and a.shape[0] == b.shape[0] >= 65536:
                out_shape = np.broadcast_shapes(a.shape, b.shape)
                out = np.empty(out_shape, np.result_type(a, b))
                if pool is None:
                    pool = _ops_pool()
                if pool is not None and out.size >= 500000:
                    chunks = _row_chunks(a.shape[0], _ops_workers())
                    for fut in [pool.submit(op, a[sl], b[sl], out[sl]) for sl in chunks]:
                        fut.result()
                else:
                    op(a, b, out=out)
                setattr(self, k, out)
            else:
                if type(b) is np.ndarray and hasattr(a, "space"):
                    if b_z and sgn > 0:
                        setattr(self, k, a + np.zeros(b.shape[1:], b.dtype))
                        continue
                    if b.ndim == 3 and b.strides[2] == 0:
                        b1 = b[..., :1]
                        if sgn < 0:
                            out1 = np.empty(b1.shape, b1.dtype)
                            if b1.shape[0] >= 65536:
                                if pool is None:
                                    pool = _ops_pool()
                                if pool is not None:
                                    chunks = _row_chunks(b1.shape[0], _ops_workers())
                                    for fut in [pool.submit(np.negative, b1[sl], out1[sl]) for sl in chunks]:
                                        fut.result()
                                else:
                                    np.negative(b1, out=out1)
                            else:
                                np.negative(b1, out=out1)
                            b1 = out1
                        setattr(self, k, a + b1)
                        continue
                    if sgn < 0 and b.size >= 500000 and b.shape[0] >= 65536:
                        if pool is None:
                            pool = _ops_pool()
                        if pool is not None:
                            out = np.empty(b.shape, b.dtype)
                            chunks = _row_chunks(b.shape[0], _ops_workers())
                            for fut in [pool.submit(np.negative, b[sl], out[sl]) for sl in chunks]:
                                fut.result()
                            setattr(self, k, a + out)
                            continue
                setattr(self, k, (a + b) if (sgn > 0 and type(b) is np.ndarray) else (a + sgn * b))
        if o.fluxCorr is not None:
            self.fluxCorr = sgn * o.fluxCorr if self.fluxCorr is None else self.fluxCorr + sgn * o.fluxCorr
        self._diag_sum = None
        return self

    def __iadd__(self, o):
        return self._merge(o, 1)

    def __isub__(self, o):
        return self._merge(o, -1)

    def _rs(self, a):
        return self.ops.rowsum(a)

    def offx(self, x):
        if type(x) is not np.ndarray or type(self.off) is not np.ndarray:
            xo = self.ops.nb(x)
            return self._rs(_b(self.off, xo) * xo)
        out = np.empty(x.shape, np.result_type(self.off, x))
        for r in self.ops._rows():
            xo = self.ops.nb(x, r)
            out[r] = self._rs(_b(self.off[r], xo) * xo)
        return out

    def bdiag_c(self, c):
        return self._rs(self.bdiag if self.psi.width == 1 else self.bdiag[..., c])

    def bdiag_av(self):
        return self._rs(self.bdiag if self.psi.width == 1 else self.bdiag.mean(-1))

    def relax(self, alpha):
        if alpha <= 0:
            return
        x = self.psi.internal
        D0 = self.diag.copy()
        bd = self.bdiag
        bmax = np.abs(bd) if bd.ndim == 2 else np.abs(bd).max(-1)
        bmin = bd if bd.ndim == 2 else bd.min(-1)
        D = self.diag + self._rs(bmax)
        D = np.maximum(np.abs(D), self._rs(np.abs(self.off))) / alpha
        D = D - self._rs(bmin)
        self.diag = D
        self.source = self.source + _b(D - D0, x) * x
        self._diag_sum = None

    def A(self):
        return (self.diag + self.bdiag_av()) / self.e.V

    def explicit(self):
        """A psi - source over the cells of a scalar: the operator applied to its own field, which turns an fvm term
        into the fvc one (times the volume)."""
        x = self.psi.internal
        return (self.diag + self._rs(self.bdiag)) * x + self.offx(x) - self._rs(self.bsrc) - self.source

    def H(self):
        x = self.psi.internal
        av = self.bdiag_av()
        cached_offx = getattr(self, "_solved_offx", None)
        self._solved_offx = None
        comps = getattr(self.psi, "_active_comps", None)
        if x.ndim > 1 and hasattr(x, "space") and comps is not None and len(comps) < 3:
            out_c = []
            for c in range(x.shape[1]):
                if c not in comps:
                    out_c.append(0.0)
                    continue
                xc = x[:, c]
                hc = (av - self.bdiag_c(c)) * xc - (cached_offx[c] if (cached_offx is not None and c in cached_offx) else self.offx(xc)) + self.source[:, c] + self._rs(self.bsrc[..., c])
                out_c.append(hc / self.e.V)
            return np.stack(out_c, 1)
        if x.ndim == 1:
            h = (av - self.bdiag_c(0)) * x
        else:
            h = np.stack([(av - self.bdiag_c(c)) * x[:, c] for c in range(x.shape[1])], 1)
        h = h - (np.stack([cached_offx[c] for c in range(x.shape[1])], 1) if (cached_offx is not None and x.ndim > 1 and len(cached_offx) == x.shape[1]) else self.offx(x)) + self.source + self._rs(self.bsrc)
        h = h / _b(self.e.V, h)
        if x.ndim > 1:
            h[:, ~self.ops.mesh.solutionD] = 0
        return h

    def H1(self):
        return -self._rs(self.off) / self.e.V

    def flux(self):
        """Outward face flux per slot (fvMatrix::flux): off (x_other - x_self) on interior slots (a symmetric matrix
        gives the owner's upper x_N - lower x_P from either side), internalCoeffs x - boundaryCoeffs on patches."""
        e = self.e
        x = self.psi.internal
        f = np.where(e.internal, self.off * (self.ops.nb(x) - x[:, None]), 0)
        f = f + np.where(e.boundary, self.bdiag * x[:, None] - self.bsrc, 0)
        if self.fluxCorr is not None:
            f = f + self.fluxCorr
        return f

    def setValues(self, cells, values=None):
        e = self.e
        x = self.psi.internal
        if values is None:
            values = x[cells]
        else:
            x[cells] = values
        fixed = np.zeros(e.nCells, bool)
        fixed[cells] = True
        nb_fixed = e.internal & fixed[self.ops.cnbr]
        self.source = self.source - self._rs(np.where(nb_fixed, self.off * x[self.ops.cnbr], 0))
        self.off = np.where(nb_fixed | fixed[:, None], 0, self.off)
        if type(self.bdiag) is np.ndarray and not self.bdiag.flags.writeable:
            self.bdiag = self.bdiag.copy()
        if type(self.bsrc) is np.ndarray and not self.bsrc.flags.writeable:
            self.bsrc = self.bsrc.copy()
        self.bdiag[cells] = 0
        self.bsrc[cells] = 0
        self.source[cells] = self.diag[cells] * values
        self._diag_sum = None

    def solve(self, controls, symmetric=False, elliptic=False):
        self._solved_offx = None
        psi = self.psi
        x = psi.internal
        bsrc = self.source + self._rs(self.bsrc)
        offc = lambda c: self.off
        if psi.width > 1 and self.e.rot:
            # across a rotational cyclic pair a component couples to all three on the other side. As OpenFOAM's
            # segregated solve (cyclicFvPatchField::updateInterfaceMatrix, transformCoupleField): diag(R) of the
            # coupling stays in the matrix, the rest goes to the source with the incoming values
            rc = [sum(np.where(on, R[c, c], 0.0) for on, R in self.e.rot) + ~sum(on for on, R in self.e.rot).astype(bool)
                  for c in range(3)]
            xo, xr = x[self.ops.cnbr], self.ops.nb(x)
            bsrc = bsrc - np.stack([self._rs(self.off * (xr[..., c] - rc[c].astype(self.ops.dtype) * xo[..., c]))
                                    for c in range(3)], 1)
            offc = lambda c: self.off * rc[c].astype(self.ops.dtype)
        comps = [None] if psi.width == 1 else [c for c in range(psi.width) if self.ops.mesh.solutionD[c]]
        km = None if symmetric else getattr(self.ops, "krylov_multi", None)
        if km is not None and len(comps) > 1 and self.ops.device is None:
            As, xcs, bs = [], [], []
            for c in comps:
                diag = self.diag + self.bdiag_c(c)
                As.append(_EllOp(diag, offc(c), self.ops.cnbr, self.ops.rowsum, self.ops.rowdot))
                xcs.append(x[:, c].copy())
                bs.append(bsrc[:, c])
            want_nx = getattr(km, "_supports_out_nx", False) and not self.e.rot
            out_nx = [] if want_nx else None
            perfs = km(As, xcs, bs, controls, out_nx=out_nx) if want_nx else km(As, xcs, bs, controls)
            for c, xc in zip(comps, xcs):
                x[:, c] = xc
            if want_nx and len(out_nx) == len(comps):
                self._solved_offx = dict(zip(comps, out_nx))
        else:
            perfs = []
            for c in comps:
                diag = self._diag_sum if (c is None and self._diag_sum is not None) else self.diag + self.bdiag_c(0 if c is None else c)
                b = bsrc if c is None else bsrc[:, c]
                A = _EllOp(diag, offc(c), self.ops.cnbr, self.ops.rowsum, self.ops.rowdot)
                if self.ops.device is not None and (symmetric or self.ops.device_all):   # SpMV on the chip
                    A = _DeviceOp(A, self.ops.device)
                xc = (x if c is None else x[:, c]).copy()
                krylov = self.ops.krylov(symmetric, True) if elliptic and not symmetric else self.ops.krylov(symmetric)
                perf = krylov(A, xc, b, controls)
                if c is None:
                    x[:] = xc
                else:
                    x[:, c] = xc
                perfs.append(perf)
        psi.correct_bc()
        return functools.reduce(np.maximum, [p.initial for p in perfs])


class _DeviceOp:
    """The ELL SpMV run by a device.DeviceSpmv; sumA (normFactor only, once per solve) stays on the host."""

    def __init__(self, A, dev):
        self.A, self.dev, self.d = A, dev, A.d
        dev.set_matrix(A.d, A.off)

    def __call__(self, x):
        return self.dev(x).astype(x.dtype)

    def sumA(self):
        return self.A.sumA()


class _EllOp:
    """y = diag x + rowsum(off * x[nbr]): the ELL SpMV."""

    def __init__(self, d, off, nbr, rowsum, rowdot=None):
        self.d, self.off, self.nbr, self.rowsum = d, off, nbr, rowsum
        self.rowdot = rowdot or (lambda a, b: rowsum(a * b))

    def __call__(self, x):
        # off-diagonal sum first: d*x then forms in the run that consumes it instead of being stored (same sum)
        return self.rowdot(self.off, x[self.nbr]) + self.d * x

    def sumA(self):
        return self.d + self.rowsum(self.off)


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _rotate(R, x):
    """R v on the last axis of a vector field (..., 3), R T R^T on the last two of a tensor field (..., 3, 3)."""
    rv = lambda v: np.stack([R[i, 0] * v[..., 0] + R[i, 1] * v[..., 1] + R[i, 2] * v[..., 2] for i in range(3)], -1)
    if x.ndim == 3:
        return rv(x)
    return rv(np.stack([R[i, 0] * x[..., 0, :] + R[i, 1] * x[..., 1, :] + R[i, 2] * x[..., 2, :] for i in range(3)], -2))


def _vdot(a, T):
    """a & T: sum over T's first vector index."""
    return a[..., 0, None] * T[..., 0, :] + a[..., 1, None] * T[..., 1, :] + a[..., 2, None] * T[..., 2, :]

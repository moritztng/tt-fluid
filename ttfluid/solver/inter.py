"""Two incompressible phases with a free surface: OpenFOAM's interFoam (volume of fluid, MULES).

A time step moves the phase fraction alpha with the old flux (an implicit upwind predictor, then the higher-order and
interface-compression flux added under the MULES limiter, which keeps alpha between 0 and 1), builds the mixture
density and viscosity from it, and runs PISO on p_rgh = p - rho g.h with the buoyancy and surface-tension fluxes on
the faces. The time step itself is PimpleFoam's: this file supplies what goes into it (the alpha transport before
the momentum equation, the mixture's momentum matrix, the p_rgh corrector).
"""

import numpy as np

from . import fvc, fvm, linsolve, supported, waves
from .fields import FixedGradient, FixedValue, VolField
from .mesh import NO_BC, Mesh
from .ops import EllMatrix, EllOps, FaceOps, Surf, update_coeffs
from .pimple import PimpleFoam, apply_orthogonal_fastpath, field_averages
from .simple import Case, _dev2T, _lookup, _scalar, add_source, turbulence_model

SMALL, ROOTVSMALL = 1e-15, 1e-150


def _calculated(mesh, name, internal, patches):
    """A cell field with given patch values (OpenFOAM's calculated patches)."""
    f = VolField(name, mesh, np.zeros(mesh.nCells), {p.name: {"type": "calculated"} for p in mesh.patches
                                                     if p.type not in NO_BC})
    f.internal = internal            # assigned, not converted: on the device program these are traced arrays
    for k, b in f.bc.items():
        b.value = patches[k]
    return f


class LevelledFixedValue(FixedValue):
    """A fixedValue p_rgh patch under a reference height: OpenFOAM fixes p_rgh there, the solver holds p_rgh plus
    rho ghRef, so the held value moves with the patch density (as totalPressure's p0 does)."""

    def update_coeffs(self):
        self.value = self.p0 + self.field.patch_level(self.patch.name)

    evaluate = update_coeffs


# Translated from OpenFOAM v2412 interfaceProperties.C and alphaContactAngleTwoPhaseFvPatchScalarField.C
# (GPL-3.0-or-later, Copyright (C) OpenFOAM Foundation and OpenCFD Ltd), modified in 2026 for TT-Fluid; see THIRD_PARTY_NOTICES.md.
class ContactAngle(FixedGradient):
    """constantAlphaContactAngle: a wall the interface meets at theta0 degrees. InterFoam.mixture turns the interface
    normal on the wall to that angle and sets the gradient from it; `limit` keeps the wall value in [0, 1]."""

    def __init__(self, field, patch, entry):
        self.theta, self.limit = np.deg2rad(_scalar(entry["theta0"])), str(entry["limit"])
        self.clip = False                       # the file's gradient gives the first value as it stands,
        super().__init__(field, patch, entry)
        self.clip = True                        # then OpenFOAM's constructor evaluates the patch, limited
        self.evaluate()

    def evaluate(self):
        unit, dc = (lambda x: np.minimum(np.maximum(x, 0.0), 1.0)), self._dc()
        if self.clip and self.limit == "gradient":      # from the wall value of the last evaluation, as OpenFOAM does
            self.gradient = dc * (unit(self.value + self.gradient / dc) - self.value)
        elif self.clip and self.limit == "zeroGradient":
            self.gradient = self.gradient * 0.0
        super().evaluate()
        if self.clip and self.limit == "alpha":
            self.value = unit(self.value)

    def turn(self, g, deltaN):
        """interfaceProperties::correctContactAngle on the wall's gradient of alpha `g`: returns the vector whose unit
        (v / (|v| + deltaN)) is the normal at the contact angle, and sets the gradient that goes with it."""
        nf, mag = self.patch.nf, np.sqrt(fvm._dot(g, g))
        n = g / (mag + deltaN)[:, None]
        a12, b1 = fvm._dot(n, nf), np.cos(self.theta)
        det = 1.0 - a12 * a12
        b2 = a12 * b1 + np.sqrt(det) * np.sin(self.theta)        # cos(acos(a12) - theta)
        v = nf * ((b1 - a12 * b2) / det)[:, None] + n * ((b2 - a12 * b1) / det)[:, None]
        self.gradient = fvm._dot(v, nf) / (np.sqrt(fvm._dot(v, v)) + deltaN) * mag
        self.evaluate()
        return v


van_leer = fvm.van_leer
# div(phirb,alpha): the limiter of the compression flux's two interpolations (None: linear)
ALPHAR = {"linear": None, "vanLeer": fvm.van_leer, "interfaceCompression": fvm.interface_compression}


# mules_limit and mules_limit_ell are translated from OpenFOAM v2412 CMULESTemplates.C and MULESTemplates.C
# (GPL-3.0-or-later, Copyright (C) OpenFOAM Foundation and OpenCFD Ltd), modified in 2026 for TT-Fluid; see THIRD_PARTY_NOTICES.md.
def mules_limit(mesh, rDeltaT, psi, phi_b, corr, n_iter, psi_max=1.0, psi_min=0.0, old=None, out=0.0):
    """MULES::limiterCorr with rho 1 and no sources: lambda per face (internal, {patch}) such that adding
    lambda * corr to the bounded flux keeps psi between the extrema of each cell's neighbours, clipped to
    [psi_min, psi_max]. corr: Surf of the flux correction, phi_b: {patch: the full flux}, both outward positive.
    With `old` and `out` it is MULES::limiter, the explicit form: the bounded flux has not been applied yet, so a
    cell's room is counted from its old value less what the bounded flux carries out of it (`out`, per cell)."""
    nInt = mesh.nInternalFaces
    o, n = mesh.owner[:nInt], mesh.neighbour
    x, c = psi.internal, corr.i
    mx, mn = np.full(mesh.nCells, psi_min), np.full(mesh.nCells, psi_max)
    np.maximum.at(mx, o, x[n]); np.maximum.at(mx, n, x[o])
    np.minimum.at(mn, o, x[n]); np.minimum.at(mn, n, x[o])
    pos = c > 0
    sum_p, msum_m = np.zeros(mesh.nCells), np.zeros(mesh.nCells)       # sum of the outflows, minus sum of the inflows
    np.add.at(sum_p, o, np.where(pos, c, 0.0)); np.add.at(msum_m, n, np.where(pos, c, 0.0))
    np.add.at(msum_m, o, np.where(pos, 0.0, -c)); np.add.at(sum_p, n, np.where(pos, 0.0, -c))
    for k, b in psi.bc.items():
        fc, cb = b.patch.faceCells, corr.b[k]
        if b.fixes_value:
            np.maximum.at(mx, fc, b.value); np.minimum.at(mn, fc, b.value)
        np.add.at(sum_p, fc, np.where(cb > 0, cb, 0.0)); np.add.at(msum_m, fc, np.where(cb > 0, 0.0, -cb))
    mx, mn = np.minimum(mx, psi_max), np.maximum(mn, psi_min)
    x0 = x if old is None else old
    room_up = mesh.V * (rDeltaT * mx - x0 * rDeltaT) + out        # what a cell may still gain, and lose
    room_down = mesh.V * (x0 * rDeltaT - rDeltaT * mn) - out
    lam, lam_b = np.ones(nInt), {k: np.ones(b.patch.size) for k, b in psi.bc.items()}
    for _ in range(n_iter):
        lc = lam * c
        slp, mslm = np.zeros(mesh.nCells), np.zeros(mesh.nCells)
        np.add.at(slp, o, np.where(lc > 0, lc, 0.0)); np.add.at(mslm, n, np.where(lc > 0, lc, 0.0))
        np.add.at(mslm, o, np.where(lc > 0, 0.0, -lc)); np.add.at(slp, n, np.where(lc > 0, 0.0, -lc))
        for k, b in psi.bc.items():
            lcb = lam_b[k] * corr.b[k]
            np.add.at(slp, b.patch.faceCells, np.where(lcb > 0, lcb, 0.0))
            np.add.at(mslm, b.patch.faceCells, np.where(lcb > 0, 0.0, -lcb))
        lam_m = np.clip((slp + room_up) / (msum_m + ROOTVSMALL), 0.0, 1.0)      # limits a cell's inflows
        lam_p = np.clip((mslm + room_down) / (sum_p + ROOTVSMALL), 0.0, 1.0)    # limits a cell's outflows
        lam = np.minimum(lam, np.where(pos, np.minimum(lam_p[o], lam_m[n]), np.minimum(lam_m[o], lam_p[n])))
        for k, b in psi.bc.items():      # a patch face is limited only where the flux leaves
            fc, cb = b.patch.faceCells, corr.b[k]
            out = (phi_b[k] + cb) > SMALL * SMALL
            lam_b[k] = np.where(out, np.minimum(lam_b[k], np.where(cb > 0, lam_p[fc], lam_m[fc])), lam_b[k])
    return Surf(lam, lam_b)


def mules_limit_ell(ops, rDeltaT, x, xb, fixes, phi_s, corr, n_iter, psi_max=1.0, psi_min=0.0, old=None, out=0.0,
                    xo_int=None, apply_w=None, base_aphi=None, zero_bnd_corr=False):
    """mules_limit on the cell-centric backend: the form the device runs. Every per-slot array is (nCells, S) and
    outward positive from the row's cell. x: cell values, xb: {patch: values}, fixes: {patch: whether it fixes the
    value}, phi_s: the full flux (read on patch slots only), corr: the flux correction. One gather of psi, then two
    gathers per limiter iteration (the other cell's lambda+ and lambda-); the rest is per-slot arithmetic and row
    folds. Both sides of a face take the same minimum, so lambda is one value per face.
    Inner iterations 0..n_iter-2 fold directly into cell vectors (slp, mslm) inside a device loop without
    materializing lam, pos, bnd_lim, mine, theirs, or lc in DRAM. When apply_w and base_aphi are provided, the final
    iteration fuses dphi, div(dphi), and aphi += apply_w * dphi per slot without materializing lam or dphi."""
    e = ops.e
    tiny = ROOTVSMALL if ops.dtype == np.float64 else 1e-18       # OpenFOAM's ROOTVSMALL at each precision
    xo_nb = ops.nb(x) if xo_int is None else xo_int
    if any(fixes.values()):
        fixed = e.boundary & (ops.bslots({k: np.full(e.ghost[k].stop - e.ghost[k].start, float(v))
                                          for k, v in fixes.items()}, ops.V) > 0)
        xo = np.where(e.internal, xo_nb, ops.bslots(xb, x))
        seen = e.internal | fixed
    else:
        xo = xo_nb
        seen = e.internal
    mx = np.minimum(ops.rowmax(np.where(seen, xo, psi_min), x * 0 + psi_min), psi_max)
    mn = np.maximum(ops.rowmin(np.where(seen, xo, psi_max), x * 0 + psi_max), psi_min)
    # Pre-split cell sums so inner iterations only read c_int and cell vectors (zero c_bnd/corr/mask spills across loop).
    fused_apply = (apply_w is not None and base_aphi is not None)
    zbc = bool(zero_bnd_corr and fused_apply)
    c_int_cols = []
    c_bnd = None if fused_apply else np.where(e.boundary, corr, 0.0)
    int_p = int_m = blim_p = blim_m = bfix_p = bfix_m = None
    for j in range(e.S):
        cj_raw = (phi_s[:, j] - base_aphi[:, j]) if (corr is None and fused_apply) else corr[:, j]
        ci = np.where(e.internal[:, j], cj_raw, 0.0)
        c_int_cols.append(ci)
        cip = np.maximum(ci, 0.0)
        cim = cip - ci
        int_p = cip if int_p is None else int_p + cip
        int_m = cim if int_m is None else int_m + cim
        if not zbc:
            cb = np.where(e.boundary[:, j], cj_raw, 0.0) if fused_apply else c_bnd[:, j]
            cbp = np.maximum(cb, 0.0)
            cbm = cbp - cb
            bl = np.where(e.boundary[:, j], (phi_s[:, j] + cb) > SMALL * SMALL, False)
            blp, blm = np.where(bl, cbp, 0.0), np.where(bl, cbm, 0.0)
            bfp, bfm = np.where(bl, 0.0, cbp), np.where(bl, 0.0, cbm)
            blim_p = blp if blim_p is None else blim_p + blp
            blim_m = blm if blim_m is None else blim_m + blm
            bfix_p = bfp if bfix_p is None else bfix_p + bfp
            bfix_m = bfm if bfix_m is None else bfix_m + bfm
    c_int = np.stack(c_int_cols, 1)
    slp0 = int_p if zbc else (int_p + blim_p)
    mslm0 = int_m if zbc else (int_m + blim_m)
    sum_p = slp0 if zbc else (slp0 + bfix_p)
    msum_m = mslm0 if zbc else (mslm0 + bfix_m)
    x0 = x if old is None else old
    room_up_eff = ops.V * (rDeltaT * mx - x0 * rDeltaT) + out + (0.0 if zbc else bfix_p)    # fixed boundary inflow/outflow folded in
    room_down_eff = ops.V * (x0 * rDeltaT - rDeltaT * mn) - out + (0.0 if zbc else bfix_m)
    unit = lambda v: np.minimum(np.maximum(v, 0.0), 1.0)
    inv_msum_m = 1.0 / (msum_m + tiny)
    inv_sum_p = 1.0 / (sum_p + tiny)

    if n_iter >= 2 and hasattr(x, "tr"):
        from ttfluid.resident.krylov import Var, _scalar
        tr = x.tr
        SLP, MSLM, IT = Var(slp0), Var(mslm0), Var(_scalar(tr, 0.0))
        LOOP = tr.new_label()
        tr.trips[LOOP] = n_iter - 1
        tr.label(LOOP)
        lam_m = unit((SLP.t + room_up_eff) * inv_msum_m)
        lam_p = unit((MSLM.t + room_down_eff) * inv_sum_p)
        nb_m, nb_p = ops.nb(lam_m), ops.nb(lam_p)
        slp_n = None if zbc else (lam_p * blim_p)
        mslm_n = None if zbc else (lam_m * blim_m)
        for j in range(e.S):
            cj = c_int[:, j]
            cjp = np.maximum(cj, 0.0)
            tp = np.minimum(lam_p, nb_m[:, j]) * cjp
            tm = np.minimum(lam_m, nb_p[:, j]) * (cjp - cj)
            slp_n = tp if slp_n is None else slp_n + tp
            mslm_n = tm if mslm_n is None else mslm_n + tm
        SLP.set(slp_n)
        MSLM.set(mslm_n)
        IT.set(IT.t + 1.0)
        tr.jumpif((IT.t < _scalar(tr, float(n_iter - 1) - 0.5)).c[()], LOOP)
        slp_f, mslm_f = SLP.t, MSLM.t
    else:
        slp_f, mslm_f = slp0, mslm0
        for _ in range(max(0, n_iter - 1)):
            lam_m = unit((slp_f + room_up_eff) * inv_msum_m)
            lam_p = unit((mslm_f + room_down_eff) * inv_sum_p)
            nb_m, nb_p = ops.nb(lam_m), ops.nb(lam_p)
            slp_n = None if zbc else (lam_p * blim_p)
            mslm_n = None if zbc else (lam_m * blim_m)
            for j in range(e.S):
                cj = c_int[:, j]
                cjp = np.maximum(cj, 0.0)
                tp = np.minimum(lam_p, nb_m[:, j]) * cjp
                tm = np.minimum(lam_m, nb_p[:, j]) * (cjp - cj)
                slp_n = tp if slp_n is None else slp_n + tp
                mslm_n = tm if mslm_n is None else mslm_n + tm
            slp_f, mslm_f = slp_n, mslm_n

    lam_m = unit((slp_f + room_up_eff) * inv_msum_m)          # limits a cell's inflows
    lam_p = unit((mslm_f + room_down_eff) * inv_sum_p)        # limits a cell's outflows
    nb_m, nb_p = ops.nb(lam_m), ops.nb(lam_p)
    if apply_w is not None and base_aphi is not None:
        aphi_cols = []
        div_sum = None
        for j in range(e.S):
            ci = c_int[:, j]
            cip = np.maximum(ci, 0.0)
            di = (np.minimum(lam_p, nb_m[:, j]) * cip
                  - np.minimum(lam_m, nb_p[:, j]) * (cip - ci))
            if zbc:
                dj = di
            else:
                cb = np.where(e.boundary[:, j], (phi_s[:, j] - base_aphi[:, j]) if corr is None else corr[:, j], 0.0)
                bl = np.where(e.boundary[:, j], (phi_s[:, j] + cb) > SMALL * SMALL, False)
                cbp = np.maximum(cb, 0.0)
                db = np.where(bl, lam_p * cbp - lam_m * (cbp - cb), cb)
                dj = di + db
            div_sum = dj if div_sum is None else div_sum + dj
            aphi_cols.append(base_aphi[:, j] + dj if apply_w == 1.0 else base_aphi[:, j] + apply_w * dj)
        return np.stack(aphi_cols, 1), div_sum * (1.0 / e.V).astype(ops.dtype)
    c = np.where(e.mask, corr, 0.0)
    pos = np.where(e.side > 0, c > 0, c >= 0)     # a zero correction counts as the owner's inflow, from both sides
    bnd_lim = np.where(e.boundary, (phi_s + c) > SMALL * SMALL, False)         # a patch face is limited only where the flux leaves
    mine = np.where(pos, lam_p[:, None], lam_m[:, None])                      # my outflow, or my inflow
    theirs = np.where(pos, nb_m, nb_p)                                        # is the other cell's inflow, outflow
    return np.where(e.internal, np.minimum(mine, theirs), np.where(bnd_lim, mine, 1.0))


def smooth(ops, r, coeff, sweeps=None, tol=0.01):
    """fvc::smooth: r raised until no cell is below a neighbour's value / (1 + coeff), as OpenFOAM's wave does it: a
    cell takes its largest neighbour / (1 + coeff) only when that is more than `tol` above its own value
    (FaceCellWave's propagation tolerance, 1 %). One sweep is a gather, a divide, a row maximum and a select, and
    the sweeps stop when one raises no cell (in the device program a loop with that exit). Returns (field, sweeps
    that changed a cell). tol = 0 is the fixed point itself, up to a few percent above OpenFOAM's field."""
    ratio, n = 1.0 + coeff, 0
    if sweeps is None and hasattr(r, "tr"):      # traced (device program): a loop that ends when no cell is raised
        from ttfluid.resident.krylov import Var
        tr = r.tr
        END, LOOP = tr.new_label(), tr.new_label()
        R = Var(r)
        tr.trips[LOOP] = 150
        tr.label(LOOP)
        r = R.t
        cand = ops.rowmax(np.where(ops.e.internal, ops.nb(r) / ratio, 0.0), 0.0 * r)
        up = cand > (1.0 + tol) * r
        R.set(np.where(up, cand, r))
        tr.jumpif(((up * 1.0).sum() < 0.5).c[()], END)
        tr.jump(LOOP)
        tr.label(END)
        return R.t, None
    while sweeps is None or n < sweeps:
        if ops.name == "face":
            m = ops.mesh
            o, nb = m.owner[:m.nInternalFaces], m.neighbour
            cand = np.zeros_like(r)
            np.maximum.at(cand, o, r[nb] / ratio); np.maximum.at(cand, nb, r[o] / ratio)
        else:
            cand = ops.rowmax(np.where(ops.e.internal, ops.nb(r) / ratio, 0.0), 0.0 * r)
        new = np.where(cand > (1.0 + tol) * r, cand, r)
        if sweeps is None and (new == r).all():
            break
        r, n = new, n + 1
    return r, n


def smooth_wave(mesh, r, coeff, tol=0.01):
    """fvc::smooth as serial OpenFOAM runs it, face by face (FaceCellWave over smoothData): faces hold values too, a
    face or a cell takes a new value only when it is more than `tol` above what it holds, and the faces and cells
    of a level are visited in list order. A host-side reference of `smooth` (whose sweeps take the row maximum and
    so end up to a few tolerances away): a Python loop, not for the solver's loop."""
    nI, own, nei = mesh.nInternalFaces, mesh.owner.tolist(), mesh.neighbour.tolist()
    ratio, up = 1.0 + coeff, 1.0 + tol
    cells = [[] for _ in range(mesh.nCells)]     # primitiveMesh::calcCells: the faces a cell owns, then its others
    for f, c in enumerate(own):
        cells[c].append(f)
    for f, c in enumerate(nei):
        cells[c].append(f)
    cv, fv = np.asarray(r, float).tolist(), [None] * len(own)
    o, n = np.asarray(r, float)[mesh.owner[:nI]], np.asarray(r, float)[mesh.neighbour]
    faces = np.nonzero((o > ratio * n) | (n > ratio * o))[0].tolist()
    for f in faces:
        fv[f] = max(cv[own[f]], cv[nei[f]])
    marked = set(faces)
    while faces:
        changed, seen = [], set()
        for f in faces:
            v = fv[f]
            for c in ((own[f], nei[f]) if f < nI else (own[f],)):
                if cv[c] != v and (cv[c] < 1e-300 or v > up * ratio * cv[c]):
                    cv[c] = v / ratio
                    if c not in seen:
                        seen.add(c); changed.append(c)
        faces, marked = [], set()
        for c in changed:
            v = cv[c]
            for f in cells[c]:
                if fv[f] is None or (fv[f] != v and (fv[f] < 1e-300 or v > up * fv[f])):
                    fv[f] = v
                    if f not in marked:
                        marked.add(f); faces.append(f)
    return np.asarray(cv, dtype=np.asarray(r).dtype)


class _Mixture:
    """The mixture as the `fluid` of a turbulence model with `density variable`: its density and viscosity in the
    cells and on the patches, and the volumetric flux (the model's divU)."""

    def __init__(self, s):
        self.s = s

    rho = property(lambda self: self.s.rho.internal)
    rho_b = property(lambda self: {k: b.value for k, b in self.s.rho.bc.items()})
    mu = property(lambda self: self.s.mu.internal)
    mu_b = property(lambda self: {k: b.value for k, b in self.s.mu.bc.items()})
    volume_flux = property(lambda self: self.s.phi)


class InterFoam(PimpleFoam):
    """interFoam, laminar, static mesh, on the face backend or the cell-centric one (backend="ell")."""

    application, algorithm, ddt, nOuter, turb = "interFoam", "PIMPLE", "Euler", 1, None
    limit, compress, smoothing = True, True, True          # the failing arms switch these off
    alpha2b = {}                          # a contact-angle wall's value before the mixture's correction (alpha_step)
    n_smooth = None                       # a fixed number of smoothing sweeps (a control); None: until nothing changes

    def __init__(self, case, start="0", log=print, backend="face", dtype=np.float64, ell_order="face", chunk=1 << 16,
                 merge_patches=True, host_solver=None, h_ref=None):
        self.case = c = Case(case)
        supported.check(c.path)
        self.mesh = m = Mesh(case)
        self.ops = ops = EllOps(m, dtype, ell_order, chunk=chunk) if backend == "ell" else FaceOps(m, dtype)
        if host_solver is not None:      # as SimpleFoam: pyamg CG for the symmetric solves, CSR BiCGStab otherwise
            assert host_solver == "amg" and backend == "ell", (host_solver, backend)
            ops.krylov = linsolve.host_krylov
        self.log = log
        t0 = c.path / start
        self.U = VolField.read(m, t0 / "U", registry={"waveVelocity": waves.WaveVelocity})
        self.p = self.p_rgh = VolField.read(m, t0 / "p_rgh", registry={"fixedFluxPressure": FixedGradient})
        ph = [x for x in c.transport["phases"] if x not in ("(", ")")]
        self.alpha = VolField.read(m, t0 / f"alpha.{ph[0]}", registry={"constantAlphaContactAngle": ContactAngle,
                                                                           "waveAlpha": waves.WaveAlpha})
        self.U.name, self.p_rgh.name, self.alpha.name = "U", "p_rgh", f"alpha.{ph[0]}"
        self.rho1, self.rho2 = (_scalar(c.transport[p]["rho"]) for p in ph)
        self.nu1, self.nu2 = (_scalar(c.transport[p]["nu"]) for p in ph)
        self.sigma = _scalar(c.transport["sigma"])
        from .foamio import exists, read_dict, read_field
        g = read_dict(c.path / "constant/g")["value"]
        self.g = np.array([float(x) for x in g if x not in ("(", ")")])
        # gh = g.x - ghRef: constant/hRef moves the level at which p_rgh is p (readhRef.H, gh.H)
        hRef = _scalar(read_dict(c.path / "constant/hRef")["value"]) if (c.path / "constant/hRef").exists() else 0.0
        gmag = np.linalg.norm(self.g)
        ghRef = float(self.g @ np.abs(self.g)) / gmag * hRef if gmag > SMALL else 0.0
        self.ghRef = ghRef
        self.gh = m.C @ self.g - ghRef
        self.ghf = ops.face_scalar((m.Cf @ self.g)[:m.nInternalFaces] - ghRef,
                                   {p.name: p.Cf @ self.g - ghRef for p in m.patches if p.type not in NO_BC})
        self.ghRef0 = ghRef         # the case's; set_reference moves ghRef further for the device
        waves.attach(self, t0)
        if exists(t0 / "phi"):
            d = read_field(t0 / "phi")
            pv = {k: np.broadcast_to(np.asarray(e["value"], float), (m.patch[k].size,)).copy()
                  for k, e in d["boundary"].items() if "value" in e}
            self.phi = ops.surface(d["internal"], pv)
        else:
            self.phi = ops.flux(self.U.internal, fvc.boundary_values(self.U))
        for f in (self.U, self.p_rgh, self.alpha):
            f.flux = lambda name: self.ops.patch_flux(self.phi, name)
        self.p_rgh.velocity = self.U
        # totalPressure: the flux its entry names (rhoPhi stands from one alpha equation to the next; before the first
        # it is rho_f phi of the flux as read) and the density's patch value
        self.p_rgh.named_flux = {"rhoPhi": lambda name: self.ops.patch_flux(getattr(self, "rhoPhi", self.phi), name)}
        self.p_rgh.density = lambda name: self.rho.bc[name].value
        self.U.phase = self.alpha                                     # outletPhaseMeanVelocity
        for name in ("U", "p_rgh", self.alpha.name, "rho"):       # the non-orthogonal correction of each laplacian and snGrad
            ops.lap_limit[name], ops.sn_limit[name] = supported.correction(c.schemes, name)
        apply_orthogonal_fastpath(m, ops, ("U", "p_rgh", self.alpha.name, "rho"))
        self._alpha_grad = None
        self._alpha_grad_pair = None
        self._alpha_grad_cols = None
        self._alpha_grad_cols = None
        self._ff_cache = None
        self._piso_cache = None
        self._dims_active = tuple(i for i, d in enumerate(m.solutionD) if d)
        self._u_inactive_zero = (
            ops.name == "ell"
            and not ops.e.rot
            and len(self._dims_active) < 3
            and bool(np.all(self.U.internal[:, ~m.solutionD] == 0.0))
            and all(
                (type(b).__name__ in ("NoSlip", "ZeroGradient", "Empty", "Symmetry", "SymmetryPlane", "Wedge", "Cyclic", "Slip")
                 or (hasattr(b, "value") and bool(np.all(np.asarray(b.value)[:, ~m.solutionD] == 0.0))
                     and (not hasattr(b, "inletValue") or bool(np.all(np.asarray(b.inletValue)[..., ~m.solutionD] == 0.0)))))
                for b in self.U.bc.values()
            )
        )
        a = _lookup(c.solution["solvers"], self.alpha.name)
        self.nAlphaCorr, self.nLimiterIter = int(_scalar(a["nAlphaCorr"])), int(_scalar(a.get("nLimiterIter"), 3))
        self.cAlpha, self.nAlphaSubCycles = _scalar(a["cAlpha"]), int(_scalar(a["nAlphaSubCycles"]))
        self.MULESCorr = a.get("MULESCorr", ["no"])[0] in ("yes", "true", "on")
        self.alphar = ALPHAR[c.div_scheme("div(phirb,alpha)")[1]]
        # alphaApplyPrevCorr (MULESCorr only, as alphaEqn.H): a step starts by adding the last step's whole flux
        # correction back under the limiter
        self.prev_corr = self.MULESCorr and str(a.get("alphaApplyPrevCorr", ["no"])[0]) in ("yes", "true", "on")
        self.corr0 = None
        alg = c.solution["PIMPLE"]
        self.nCorr, self.nNonOrth, self.nOuter = (int(_scalar(alg.get(k), d)) for k, d in (
            ("nCorrectors", 1), ("nNonOrthogonalCorrectors", 0), ("nOuterCorrectors", 1)))
        self.momentumPredictor = alg.get("momentumPredictor", ["yes"])[0] in ("yes", "true", "on")
        self.deltaT = _scalar(c.control["deltaT"])
        ctl = c.control
        self.adjust = str(ctl.get("adjustTimeStep", ["no"])[0]) in ("yes", "true", "on")
        self.maxCo, self.maxAlphaCo = _scalar(ctl.get("maxCo"), 1.0), _scalar(ctl.get("maxAlphaCo"), 1.0)
        self.maxDeltaT = _scalar(ctl.get("maxDeltaT"), 1e15)
        # writeControl adjustable (alias adjustableRunTime): the step is stretched or cut so that a whole number of steps
        # ends on a write time
        self.write_interval = (_scalar(ctl["writeInterval"])
                               if ctl.get("writeControl", [""])[0] in ("adjustable", "adjustableRunTime") else None)
        self.t_start, self.write_index = _scalar(ctl.get("startTime"), 0.0), 0
        # localEuler: every cell advances by its own time step, 1 / rDeltaT (VoF/setRDeltaT.H; defaults as there)
        self.lts = c.schemes["ddtSchemes"]["default"][0] == "localEuler"
        if self.lts:
            self.maxCo, self.maxAlphaCo = _scalar(alg.get("maxCo"), 0.9), _scalar(alg.get("maxAlphaCo"), 0.2)
            self.maxDeltaT = _scalar(alg.get("maxDeltaT"), 1e15)
            self.smoothing_coeff = _scalar(alg.get("rDeltaTSmoothingCoeff"), 0.1)
            self.damping_coeff = _scalar(alg.get("rDeltaTDampingCoeff"), 1.0)
            self.alphaSpread = _scalar(alg.get("alphaSpreadMin"), 0.01), _scalar(alg.get("alphaSpreadMax"), 0.99)
            self.adjust = False
            self.rDeltaT = (np.asarray(read_field(t0 / "rDeltaT")["internal"], float) * np.ones(m.nCells)
                            if (t0 / "rDeltaT").exists() else np.ones(m.nCells)).astype(dtype)
        self.deltaN = 1e-8 / np.cbrt(m.V.mean())
        self.time, self.t = 0, _scalar(c.control.get("startTime"), 0.0)
        self.averages, self.means, self.averaged_time = field_averages(c.control, known=("U",)), {}, 0.0
        # incompressibleInterPhaseTransportModel without twoPhaseTransport. `density uniform` (the default): an
        # incompressible model on the volume flux with the mixture's nu as a field, only the momentum stress carries
        # rho. `density variable`: the model's equations carry the mixture's density and rhoPhi transports them
        # (phaseIncompressibleTurbulenceModel); OpenFOAM does not validate() that one, so nut starts as read
        self.damping, self.mean_force = [], None      # no fvOption with interFoam (supported.check)
        model = turbulence_model(c.path)
        self.rho_turb = False
        if model != "laminar":
            from .turbulence import MODELS
            M = MODELS[model]
            tp = c.path / "constant/turbulenceProperties"
            self.rho_turb = tp.exists() and read_dict(tp).get("density", ["uniform"])[0] == "variable"
            flux = "rhoPhi" if self.rho_turb else "phi"
            for name in M.solves:
                v = supported.lookup(c.schemes.get("gradSchemes", {}), f"grad({name})") or ["Gauss"]
                if v[0] == "cellLimited":
                    ops.grad_limit[name] = float(v[-1])
                limited = supported.lu_limited(c.schemes, name) if backend == "ell" else None
                if limited is not None:
                    ops.lu_limit[name] = limited
            self.turb = M(m, self.U, self._nu, c.path, time=start, ops=ops,
                          relax={n: c.relax(n) for n in M.solves},
                          div={n: c.div_scheme(f"div({flux},{n})") for n in M.solves},
                          fluid=_Mixture(self) if self.rho_turb else None)
            if self.rho_turb:
                nut = read_field(t0 / "nut")
                self.turb.nut.internal[:] = np.broadcast_to(np.asarray(nut["internal"], float), (m.nCells,))
                for k, b in self.turb.nut.bc.items():
                    if "value" in nut["boundary"].get(k, {}):
                        b.value = np.broadcast_to(np.asarray(nut["boundary"][k]["value"], float), b.value.shape).copy()
            apply_orthogonal_fastpath(m, ops, self.turb.solves)
            self.turb.validate(dtype)
            for f in self.turb.fields():
                f.flux = lambda name: self.ops.patch_flux(self.phi, name)
        self.mixture()
        self.rho, self.mu = self._props()
        self.rhoPhi = ops.interp(self.rho.internal, {k: b.value for k, b in self.rho.bc.items()}) * self.phi
        if self.correct_phi:
            self._correct_phi()
        if h_ref is not None:
            self.set_reference(h_ref)

    correct_phi = True          # the failing arm of a start switches it off

    def _correct_phi(self):
        """initCorrectPhi.H, after createFields (so rhoPhi keeps the flux as read): CorrectPhi makes the starting flux
        solenoidal, laplacian(pcorr) = div(phi) with pcorr fixed at zero where p_rgh fixes its value, then
        phi -= the flux of pcorr. A flux read from a time directory moves by rounding; one built from U (no phi
        file, a tutorial's start) is not solenoidal before this and alpha would not stay bounded on it. pcorr takes
        p_rgh's non-orthogonal correction and nNonOrthogonalCorrectors."""
        ops, m, p = self.ops, self.mesh, self.p_rgh
        if not any(b.fixes_value for b in p.bc.values()):
            raise NotImplementedError("interFoam without a patch that fixes p_rgh (CorrectPhi's adjustPhi and reference)")
        entries = {k: {"type": "fixedValue", "value": 0.0} if b.fixes_value else {"type": "zeroGradient"}
                   for k, b in p.bc.items()}
        pcorr = VolField("pcorr", m, np.zeros(m.nCells, self.phi.dtype if hasattr(self.phi, "dtype") else float), entries)
        ops.lap_limit["pcorr"], ops.sn_limit["pcorr"] = ops.lap_limit["p_rgh"], ops.sn_limit["p_rgh"]
        one = ops.interp(np.ones(m.nCells))
        for n in range(self.nNonOrth, -1, -1):
            eq = ops.laplacian(one, pcorr)
            eq.source = eq.source + m.V * ops.surface_integrate(self.phi)
            eq.solve(self.case.solver_controls("pcorrFinal" if n == 0 else "pcorr"), symmetric=True)
        self.phi = self.phi - eq.flux()

    def fields(self):
        return [self.U, self.p_rgh, self.alpha] + (self.turb.fields() if self.turb is not None else [])

    def forces(self, patches, CofR=(0.0, 0.0, 0.0)):
        """The forces function object on `patches`: p = p_rgh + rho gh on the patch, and the stress rho (nu + nut)
        dev2(grad U) with the mixture's density and viscosity there. Returns forces.forces' sums (Fp, Fv, Mp, Mv)."""
        from types import SimpleNamespace as NS
        from .forces import forces
        m = self.mesh
        rho = {k: self.rho.bc[k].value for k in patches}
        p = NS(bc={k: NS(value=self.p_rgh.bc[k].value + rho[k] * (m.patch[k].Cf @ self.g - self.ghRef)) for k in patches})
        nut = {k: self.turb.nut.bc[k].value if self.turb is not None else np.zeros(m.patch[k].size) for k in patches}
        return forces(m, p, self.U, nut, {k: self._nu(k) for k in patches}, patches, CofR, rho=rho)

    def force_hook(self, func="forces"):
        """`step_hook` for the controlDict's forces function `func`: the x, y, z pressure and viscous force on its
        patches after each step (history keys Fpx .. Fvz), OpenFOAM's force.dat row of that step. Per face they are
        linear in the patch values of p_rgh, rho and grad(U): Sf_e (p_rgh + rho gh) and -rho nuEff M_e : grad U with
        the constant M_e = Sf e^T + e Sf^T - 2/3 Sf_e I, so the device program carries them as sums over a patch."""
        m, dt = self.mesh, self.ops.dtype
        fd = self.case.control["functions"][func]
        names = [n for n in fd["patches"] if n not in ("(", ")")]
        w = {}
        for n in names:
            q = m.patch[n]
            gh = (q.Cf @ self.g - self.ghRef).astype(dt)
            for i, e in enumerate(np.eye(3)):
                a = q.Sf @ e
                M = q.Sf[:, :, None] * e[None, None, :]
                M = M + np.swapaxes(M, 1, 2) - (2.0 / 3.0) * a[:, None, None] * np.eye(3)
                w[n, i] = (a.astype(dt), (a * gh).astype(dt), M.astype(dt))

        def hook():
            _, gUb = self.ops.grad(self.U)
            out = {}
            for i, c in enumerate("xyz"):
                fp = fv = None
                for n in names:
                    a, agh, M = w[n, i]
                    rho, g = self.rho.bc[n].value, gUb[n]
                    nuEff = self._nu(n) + (self.turb.nut.bc[n].value if self.turb is not None else 0.0)
                    v = None
                    for r in range(3):
                        for s in range(3):
                            t = M[:, r, s] * g[:, r, s]
                            v = t if v is None else v + t
                    p, s = (self.p_rgh.bc[n].value * a + rho * agh).sum(), (-(rho * nuEff) * v).sum()
                    fp, fv = (p, s) if fp is None else (fp + p, fv + s)
                out["Fp" + c], out["Fv" + c] = fp, fv
            return out
        return hook

    window = 1      # the time steps a device program runs (resident.program.build tells: program_window)

    def program_window(self, n):
        self.window = int(n)

    def _wave_models(self):
        seen = {id(b.model): b.model for f in (self.U, self.alpha) for b in f.bc.values() if getattr(b, "model", None) is not None}
        return list(seen.values())

    def state_levels(self, state):
        """What a device state's p_rgh lacks against OpenFOAM's when the program runs with a reference height."""
        d = self.ghRef - self.ghRef0
        if not d:
            return {}
        rho = lambda a: self.rho2 + (self.rho1 - self.rho2) * np.asarray(a, np.float64)
        out = {"p_rgh": -d * rho(state[self.alpha.name])}
        out.update({f"p_rgh.{k}": -d * rho(state[f"{self.alpha.name}.{k}"]) for k in self.p_rgh.bc})
        return out

    def set_reference(self, h_ref):
        """p_rgh = p - rho (g.h - ghRef), OpenFOAM's hRef: the same pressure in another variable. Without it p_rgh
        is rho_water |g| H through the water and about nothing in the air, and single precision carries the small
        part that moves the air on top of that level (a 0.6 m column: 5886 Pa, 1.8e-4 of the velocity after one
        step of 0.01 s). "auto": the level fitted to the start state; a number: hRef. Set before the first step; a device state is turned back by state_levels."""
        assert self.ghRef == self.ghRef0 and self.time == 0
        rho_b = {k: self.p_rgh.density(k) for k in self.p_rgh.bc}
        rho_c = self.rho2 + (self.rho1 - self.rho2) * np.asarray(self.alpha.internal, np.float64)
        if h_ref == "auto":
            # the level that leaves the least of the start's p_rgh (volume-weighted least squares: the free surface
            # of a hydrostatic state); a start with p_rgh still zero has none, then the highest wet cell
            V, p = self.mesh.V, np.asarray(self.p_rgh.internal, np.float64)
            ref = -float((V * rho_c * p).sum() / (V * rho_c * rho_c).sum())
            if ref == 0.0:
                ref = float(self.gh[rho_c > 0.5 * (self.rho1 + self.rho2)].min())
        else:
            ref = -float(np.linalg.norm(self.g)) * float(h_ref) - self.ghRef0
        self.ghRef, self.gh, self.ghf = self.ghRef0 + ref, self.gh - ref, self.ghf - ref
        self.p_rgh.internal = self.p_rgh.internal + rho_c * ref
        for k, b in self.p_rgh.bc.items():
            if isinstance(b, FixedGradient):       # the wall's gradient holds the density step across its face
                b.gradient = b.gradient + (rho_b[k] - rho_c[b.patch.faceCells]) * ref * b._dc()
                b.evaluate()
            elif type(b) is FixedValue:
                b.__class__, b.p0 = LevelledFixedValue, b.value.copy()
            elif b.fixes_value and not hasattr(b, "p0"):
                raise NotImplementedError(f"reference height: p_rgh patch {k} of type {type(b).__name__}")
        self.p_rgh.patch_level = lambda name: self.p_rgh.density(name) * ref      # totalPressure's p0 moves along
        for b in self.p_rgh.bc.values():
            if isinstance(b, LevelledFixedValue):
                b.evaluate()

    def state_holders(self):
        """What a step reads from the last one beside the fields and the flux: a wave patch's table rows, a
        contact-angle wall's gradient, without MULESCorr the interface flux (the first explicit alpha flux uses it
        before anything rebuilds it), under localEuler the mass flux and the time-scale field of the last step
        (setRDeltaT reads both), with alphaApplyPrevCorr the last step's flux correction (zero before the first
        step: MULES::correct of a zero correction moves nothing)."""
        out = []
        if self.lts:
            out += [("rhoPhi", lambda: self.rhoPhi, lambda v: setattr(self, "rhoPhi", v), None),
                    ("rDeltaT", lambda: self.rDeltaT, lambda v: setattr(self, "rDeltaT", v), None)]
        if self.prev_corr:
            if self.corr0 is None:
                self.corr0 = 0.0 * self.phi
            out.append(("alphaPhiCorr0", lambda: self.corr0, lambda v: setattr(self, "corr0", v), None))
        for m in self._wave_models():
            # a trace alone would freeze the patch values at the step it was taken at: what a generation model
            # takes from the time is a table the program carries, a row per update of each of its steps
            if self.adjust:
                raise NotImplementedError("wave patches with adjustTimeStep: the table's times are fixed steps")
            for j, row in enumerate(m.table(self.t, self.deltaT, self.nAlphaSubCycles, self.window) or ()):
                for k, v in row.items():
                    out += [(f"wave.{m.patch.name}.{j}.{k}.{w}", (lambda v=v, i=i: v[i]), (lambda x, v=v, i=i: v.__setitem__(i, x)),
                             m.patch.name) for i, w in enumerate(("level", "U", "alpha"))]
        out += [(f"{self.alpha.name}.{k}.gradient", (lambda b=b: b.gradient), (lambda v, b=b: setattr(b, "gradient", v)), k)
               for k, b in self.alpha.bc.items() if isinstance(b, ContactAngle)]
        return out if self.MULESCorr else out + [("nHatf", lambda: self.nHatf, lambda v: setattr(self, "nHatf", v), None)]

    # ---- the mixture -----------------------------------------------------------------------------------------
    def _alpha_b(self):
        return {k: b.value for k, b in self.alpha.bc.items()}

    def mixture(self, need_K=True, xf_alpha=None):
        """The interface of the current alpha: nHatf = Sf . interpolate(grad alpha) / (|.| + deltaN), curvature
        K = -div(nHatf). On a contact-angle wall the normal is turned to the angle first."""
        self.alpha.grad_held = None
        self._alpha_grad_cols = None
        self._alpha_grad_nb = None
        self._alpha_nb = None
        self._alpha_bv = None
        self._ff_cache = None
        ops = self.ops
        has_ca = any(isinstance(b, ContactAngle) for b in self.alpha.bc.values())
        if ops.name == "ell" and hasattr(self.alpha.internal, "space") and not has_ca and not ops.e.rot:
            e, a = ops.e, self.alpha
            dims = self._dims_active if len(self._dims_active) < 3 else (0, 1, 2)
            if xf_alpha is None and not need_K:
                x = a.internal
                xo = ops.nb(x)
                bv = ops.bslots(self._alpha_b(), x)
                own = ops._side_pos
                xP, xN = np.where(own, x[:, None], xo), np.where(own, xo, x[:, None])
                xf = np.where(e.mask, np.where(e.boundary, bv, e.wown * (xP - xN) + xN), 0.0)
                self._alpha_nb = xo
                self._alpha_bv = bv
            else:
                xf = ops.interp(a.internal, self._alpha_b()) if xf_alpha is None else xf_alpha
            inv_V = (1.0 / e.V).astype(ops.dtype)
            g_cols = [ops.rowsum(e.Sf[..., d] * xf) * inv_V for d in dims]
            self._alpha_grad_cols = {d: g_cols[i] for i, d in enumerate(dims)}
            if len(dims) == 3:
                self._alpha_grad = np.stack(g_cols, 1)
            else:
                self._alpha_grad = None
            self._alpha_grad_pair = None
            if not need_K:
                # nHatf is only read on interior slots (compression flux) when need_K=False: skip gb and bslots.
                # Cache nb(gc) so alpha_step's vanLeer flux reuses the same neighbor gathers instead of gathering again.
                own = ops._side_pos
                nb_cols = {}
                f_cols = []
                for d, gc in zip(dims, g_cols):
                    nb_gc = ops.nb(gc)
                    nb_cols[d] = nb_gc
                    xs = gc[:, None]
                    xP, xN = np.where(own, xs, nb_gc), np.where(own, nb_gc, xs)
                    f_cols.append(e.wown * (xP - xN) + xN)
                self._alpha_grad_nb = nb_cols
                dot_ff = sum(fc * fc for fc in f_cols)
                dot_fS = sum(fc * e.Sf[..., d] for fc, d in zip(f_cols, dims))
                self.nHatf = dot_fS / (np.sqrt(dot_ff) + self.deltaN)
                return
            gb_cols = [{} for _ in dims]
            for k, b in a.bc.items():
                p = b.patch
                nf = p.nf.astype(ops.dtype)
                sn = b.snGrad()
                gi_cols = [gc[p.faceCells] for gc in g_cols]
                ndg = sum(nf[:, d] * gi_cols[i] for i, d in enumerate(dims))
                diff = sn - ndg
                for i, d in enumerate(dims):
                    gb_cols[i][k] = (gi_cols[i] + nf[:, d] * diff).astype(ops.dtype)
            f_cols = [ops.interp(gc, gbc) for gc, gbc in zip(g_cols, gb_cols)]
            dot_ff = sum(fc * fc for fc in f_cols)
            dot_fS = sum(fc * e.Sf[..., d] for fc, d in zip(f_cols, dims))
            self.nHatf = dot_fS / (np.sqrt(dot_ff) + self.deltaN)
            self.K = -ops.rowsum(self.nHatf) * inv_V
            return
        g, gb = ops.grad(self.alpha)
        turned = False
        for k, b in self.alpha.bc.items():
            if isinstance(b, ContactAngle):
                gb[k] = b.turn(gb[k], self.deltaN)
                turned = True
        self._alpha_grad = g
        self._alpha_grad_pair = None if turned else (g, gb)
        self.nHatf = ops.unit_flux(g, gb, self.deltaN)
        if need_K:
            self.K = -ops.surface_integrate(self.nHatf)

    def _nu_of(self, x):
        """mixture.nu() of a phase fraction: mu / rho of the fraction clipped to [0, 1]."""
        x = np.minimum(np.maximum(x, 0.0), 1.0)
        return (x * self.rho1 * self.nu1 + (1.0 - x) * self.rho2 * self.nu2) / (x * self.rho1 + (1.0 - x) * self.rho2)

    def _nu(self, patch=None):
        """The laminar viscosity the turbulence model reads: in the cells, or on a patch."""
        return self._nu_of(self.alpha.internal if patch is None else self.alpha.bc[patch].value)

    def _props(self):
        """(rho, mu) as calculated fields of the current alpha."""
        a, ab = self.alpha.internal, self._alpha_b()
        rho = lambda x, x2=None: x * self.rho1 + (1.0 - (x if x2 is None else x2)) * self.rho2
        # alphaEqn.H takes the second phase's fraction before it corrects the mixture: on a contact-angle wall the
        # density has the first phase's value from after that correction and the second's from before it
        rb = {k: rho(v, self.alpha2b.get(k)) for k, v in ab.items()}
        return (_calculated(self.mesh, "rho", rho(a), rb),
                _calculated(self.mesh, "mu", self._nu_of(a) * rho(a), {k: self._nu_of(v) * rb[k] for k, v in ab.items()}))

    # ---- alpha -------------------------------------------------------------------------------------------------
    def _limit(self, rDeltaT, un, corr, xo_int=None, **explicit):
        """The MULES lambda of a flux correction, in the backend's own form (face loop, or cell-centric slots)."""
        ops, a = self.ops, self.alpha
        if ops.name == "face":
            return mules_limit(self.mesh, rDeltaT, a, un.b, corr, self.nLimiterIter, **explicit)
        return mules_limit_ell(ops, rDeltaT, a.internal, {k: b.value for k, b in a.bc.items()},
                               {k: b.fixes_value for k, b in a.bc.items()}, un, corr, self.nLimiterIter,
                               xo_int=xo_int, **explicit)

    def alpha_step(self, rDeltaT, a0, need_K=True, phic=None):
        """alphaEqn.H over one step of 1 / rDeltaT from the old level a0: returns its alpha flux. With MULESCorr an
        implicit upwind predictor and limited corrections of it, without it MULES::explicitSolve. Runs on either
        backend."""
        ops, a, phi = self.ops, self.alpha, self.phi
        if phic is None:
            with np.errstate(invalid="ignore", divide="ignore"):      # the padding slots of a row have no area
                phic = ops.interior(self.cAlpha * abs(phi / ops.magSf))

        scalar_dt = np.ndim(rDeltaT) == 0
        inv_rDt = (1.0 / rDeltaT) if scalar_dt else None

        def correct(base, dphi, xo_int=None):
            """MULES::correct: alpha moved by the limited part of a flux correction, which is returned."""
            dphi = dphi * (self._limit(rDeltaT, base, dphi, xo_int=xo_int) if self.limit else 1.0)
            a.grad_held = None
            self._alpha_grad_pair = None
            self._alpha_grad_cols = None
            self._alpha_grad_nb = None
            self._alpha_nb = None
            self._alpha_bv = None
            if scalar_dt:
                a.internal = a.internal - ops.surface_integrate(dphi) * inv_rDt
            else:
                a.internal = (a.internal * rDeltaT - ops.surface_integrate(dphi)) / rDeltaT
            a.correct_bc()
            return dphi

        has_ca_step = any(isinstance(b, ContactAngle) for b in a.bc.values())
        xo_upwind = bv_upwind = None
        if self.MULESCorr:      # implicit upwind predictor: ddt(alpha) + div(phi, alpha) = 0
            M = ops.ddt(a, rDeltaT, a0)
            M += ops.div(phi, a, "upwind", bounded=False)
            # fvMatrix::solve reads <name>Final in the final outer corrector (alphaControls, read above, never does)
            final = getattr(self, "final", True) and _lookup(self.case.solution["solvers"], a.name + "Final")
            M.solve(self.case.solver_controls(a.name + "Final" if final else a.name))
            if (ops.name == "ell" and hasattr(a.internal, "space")
                    and not (self.prev_corr and self.corr0 is not None)):
                e, x = ops.e, a.internal
                xo, own = ops.nb(x), e.side > 0
                xP, xN = np.where(own, x[:, None], xo), np.where(own, xo, x[:, None])
                dx = xP - xN
                bv = ops.bslots(self._alpha_b(), x)
                if not has_ca_step:
                    xo_upwind, bv_upwind = xo, bv
                w = (e.side * phi >= 0)
                aphi = upwind = np.where(e.internal, phi * (w * dx + xN), np.where(e.boundary, phi * bv, 0.0))
                xf_a = np.where(e.mask, np.where(e.boundary, bv, e.wown * dx + xN), 0.0)
                self.mixture(need_K=False, xf_alpha=xf_a)
            else:
                aphi = upwind = ops.scheme_flux(phi, a, None)       # the matrix's flux: phi times the upwind value of the new alpha
                if self.prev_corr and self.corr0 is not None:
                    aphi = aphi + correct(aphi, self.corr0)
                self.mixture(need_K=False)
        for corr in range(self.nAlphaCorr):
            xo_shared = None
            same_bnd = False
            if (ops.name == "ell" and hasattr(a.internal, "space") and self._alpha_grad_cols is not None
                    and self.compress and self.alphar is None):
                # Fused vanLeer + linear interface-compression flux: one nb(alpha) gather, active-dim grad gathers,
                # single up_self select, and shared xP/xN for both vanLeer and linear compression.
                e, x = ops.e, a.internal
                xo_shared = (xo_upwind if (corr == 0 and xo_upwind is not None)
                             else (self._alpha_nb if getattr(self, "_alpha_nb", None) is not None else ops.nb(x)))
                own = e.side > 0
                xP, xN = np.where(own, x[:, None], xo_shared), np.where(own, xo_shared, x[:, None])
                phiO = e.side * phi
                up_self = np.where(own, phiO > 0, phiO <= 0)
                gradcf = None
                for d, gc in self._alpha_grad_cols.items():
                    d_d = np.where(own, e.dCC[..., d], -e.dCC[..., d])
                    nb_gc = self._alpha_grad_nb[d] if getattr(self, '_alpha_grad_nb', None) is not None and d in self._alpha_grad_nb else ops.nb(gc)
                    gup = np.where(up_self, gc[:, None], nb_gc)
                    term = d_d * gup
                    gradcf = term if gradcf is None else gradcf + term
                dx = xP - xN
                w = ops._limited_weight(-dx, gradcf, phiO, van_leer)
                lin = e.wown * dx + xN
                same_bnd = (corr == 0 and bv_upwind is not None)
                bv = (bv_upwind if same_bnd
                      else (self._alpha_bv if getattr(self, "_alpha_bv", None) is not None
                            else ops.bslots(self._alpha_b(), x)))
                un = np.where(e.internal,
                              phi * (w * dx + xN) + phic * self.nHatf * (lin * -1.0 + 1.0) * lin,
                              np.where(e.boundary, phi * bv, 0.0))
            else:
                if self._alpha_grad_pair is not None:
                    a.grad_held = self._alpha_grad_pair
                un = ops.scheme_flux(phi, a, van_leer)
                if self.compress and self.alphar is None:      # phir alpha (1 - alpha) on the faces, phir = phic nHatf
                    lin = ops.interp(a.internal, internal_only=True) if ops.name == "ell" else ops.interp(a.internal)
                    un = un + ops.interior(phic * self.nHatf * (lin * -1.0 + 1.0) * lin)
                elif self.compress and ops.name == "ell" and getattr(self.alphar, "of_values", False):
                    # Fused compression flux for value-only limiters (interfaceCompression): shares nb(alpha) and limiter(xP, xN)
                    # across both flux() passes and skips unused boundary-slot gathers (back is zero on boundaries).
                    e, x = ops.e, a.internal
                    xo, own = ops.nb(x), e.side > 0
                    xP, xN = np.where(own, x[:, None], xo), np.where(own, xo, x[:, None])
                    lim = self.alphar(xP, xN)
                    back = ops.interior(phic * self.nHatf) * -1.0
                    dx = xP - xN
                    w1 = (lim * e.wown + (1.0 - lim) * (e.side * back >= 0)).astype(ops.dtype)
                    f1 = np.where(e.internal, back * (w1 * dx + xN), 0)
                    flux2 = (back - f1) * -1.0
                    w2 = (lim * e.wown + (1.0 - lim) * (e.side * flux2 >= 0)).astype(ops.dtype)
                    un = un + np.where(e.internal, flux2 * (w2 * dx + xN), 0)
                elif self.compress:     # flux(-flux(-phir, 1 - alpha), alpha), both by div(phirb,alpha)'s scheme. A limiter
                    # sees the same r and the same cell values for 1 - alpha as for alpha, so alpha's weights serve both
                    back = ops.interior(phic * self.nHatf) * -1.0
                    un = un + ops.scheme_flux((back - ops.scheme_flux(back, a, self.alphar)) * -1.0, a, self.alphar)
                a.grad_held = None
            if self.MULESCorr:
                has_ca = any(isinstance(b, ContactAngle) for b in a.bc.values())
                if ops.name == "ell" and self.limit and scalar_dt and (corr == 0 or not has_ca):
                    w = 1.0 if corr == 0 else 0.5
                    aphi, div_dphi = mules_limit_ell(
                        ops, rDeltaT, a.internal, {k: b.value for k, b in a.bc.items()},
                        {k: b.fixes_value for k, b in a.bc.items()}, un, None, self.nLimiterIter,
                        xo_int=xo_shared, apply_w=w, base_aphi=aphi, zero_bnd_corr=same_bnd,
                    )
                    a.grad_held = None
                    self._alpha_grad_pair = None
                    self._alpha_grad_cols = None
                    self._alpha_grad_nb = None
                    self._alpha_nb = None
                    self._alpha_bv = None
                    a.internal = a.internal - div_dphi * (w * inv_rDt)
                    a.correct_bc()
                else:
                    a10, a10b = a.internal.copy(), self._alpha_b()
                    dphi = correct(un, un - aphi, xo_int=xo_shared)
                    if corr == 0:
                        aphi = aphi + dphi
                    else:       # every corrector after the first is under-relaxed by a half: an assignment, patch values
                        # too, not an evaluation; a patch whose operator= does nothing (fixedValue, mixed) keeps its value
                        a.internal = 0.5 * a.internal + 0.5 * a10
                        for k, b in a.bc.items():
                            if b.assignable:
                                b.value = 0.5 * b.value + 0.5 * a10b[k]
                        aphi = aphi + 0.5 * dphi
            else:       # the upwind flux of the current alpha is the bounded one; the rest is limited. Patches: all of it
                aphi = un
                a.correct_bc()      # MULES::explicitSolve opens with it: a contact-angle wall is limited once more
                if self.limit:
                    dphi = ops.interior(un - ops.scheme_flux(phi, a, None))
                    bounded = un - dphi
                    lam = self._limit(rDeltaT, un, dphi, old=a0, out=ops.V * ops.surface_integrate(bounded))
                    aphi = bounded + dphi * lam
                a.internal = (a0 * rDeltaT - ops.surface_integrate(aphi)) / rDeltaT
                a.correct_bc()
            self.alpha2b = {k: b.value for k, b in a.bc.items() if isinstance(b, ContactAngle)}
            self.mixture(need_K=need_K and corr == self.nAlphaCorr - 1)
        if self.prev_corr:
            self.corr0 = aphi - upwind
        return aphi

    # ---- the time step -----------------------------------------------------------------------------------------
    def _courant_rates(self):
        """(0.5 max(|phi| / V), 0.5 max(nearInterface |phi| / V)): CourantNo.H and alphaCourantNo.H."""
        s = self.ops.sum_mag(self.phi) / self.mesh.V
        a = self.alpha.internal
        near = (a >= 0.01) & (a <= 0.99)
        return 0.5 * s.max(), 0.5 * (near * s).max()

    def courant(self):
        """(Co, interface Co) of the current flux: 0.5 max(sum over a cell's faces of |phi| / V) deltaT, the second
        over the cells with 0.01 <= alpha <= 0.99 (CourantNo.H, alphaCourantNo.H)."""
        r, ar = self._courant_rates()
        return r * self.deltaT, ar * self.deltaT

    damp_w = None

    def time_scale(self):
        """setRDeltaT.H under localEuler: each cell's 1 / deltaT from its own Courant number (maxCo on the mass flux,
        maxAlphaCo on the volume flux where the face average of alpha is between the two spread bounds), smoothed so
        that neighbours differ by at most 1 + rDeltaTSmoothingCoeff, and from the third step on let fall by at most
        rDeltaTDampingCoeff a step."""
        if not self.lts:
            return super().time_scale()
        ops, V = self.ops, self.mesh.V
        rho = self.alpha.internal * self.rho1 + (1.0 - self.alpha.internal) * self.rho2      # self.rho's, from the state
        r = np.maximum(1.0 / self.maxDeltaT, ops.sum_mag(self.rhoPhi) / ((2.0 * self.maxCo) * V * rho))
        if self.maxAlphaCo < self.maxCo:
            bar = ops.face_average(ops.interp(self.alpha.internal, self._alpha_b()))
            lo, hi = self.alphaSpread
            r = np.maximum(r, ((bar >= lo) & (bar <= hi)) * ops.sum_mag(self.phi) / ((2.0 * self.maxAlphaCo) * V))
        if self.smoothing and self.smoothing_coeff < 1:
            r, self.smooth_sweeps = smooth(ops, r, self.smoothing_coeff, self.n_smooth)
        if self.damping_coeff < 1:      # damp_w: 0 in a run's first two steps, then 1 (the device program's counter)
            w = float(self.time > 1) if self.damp_w is None else self.damp_w
            r = np.maximum(r, (w * (1.0 - self.damping_coeff)) * self.rDeltaT)
        self.rDeltaT = r
        return r

    def run(self, end=None, on_write=None):
        """Steps to endTime; on_write(solver) at every write time of an adjustable run."""
        end = _scalar(self.case.control["endTime"]) if end is None else end
        while self.t < end - 0.5 * self.deltaT:          # Time::run
            prev = self.write_index
            self.step()
            if self.write_interval is not None and self.write_index > prev and on_write is not None:
                on_write(self)

    # ---- what goes into PimpleFoam's step -----------------------------------------------------------------------
    def step(self):
        self.alpha2b = {}
        self._ff_cache = None
        self._piso_cache = None
        self.alpha0 = self.alpha.internal.copy()                                       # the old time level
        self.rho0_internal = self.alpha0 * (self.rho1 - self.rho2) + self.rho2
        res = super().step()
        for m in self._wave_models():      # a device program's table: the next step's rows move up
            m.advance()
        return res

    iterate = step

    def before_momentum(self, rDeltaT):
        """alpha with the current flux, then the mass flux and the mixture properties of the new alpha."""
        self._alpha_grad = None
        self._alpha_grad_pair = None
        self._ff_cache = None
        self._piso_cache = None
        n = self.nAlphaSubCycles         # alphaEqnSubCycle.H: n steps of deltaT / n with the one flux, rhoPhi their mean
        has_ca = any(isinstance(b, ContactAngle) for b in self.alpha.bc.values())
        with np.errstate(invalid="ignore", divide="ignore"):
            phic = self.ops.interior(self.cAlpha * abs(self.phi / self.ops.magSf))
        # a wave model is recomputed when the time index moves, and a sub-cycle moves it: (time, key of the index)
        self.wave_clock = (self.t + self.deltaT / n, (self.time, 0 if n > 1 else -1))
        aphi = self.alpha_step(rDeltaT * n, self.alpha0, need_K=(n == 1 and not has_ca), phic=phic)
        for k in range(1, n):
            self.wave_clock = (self.t + self.deltaT * (k + 1) / n, (self.time, k))
            aphi = aphi + self.alpha_step(rDeltaT * n, self.alpha.internal.copy(),
                                          need_K=(k == n - 1 and not has_ca), phic=phic)
        self.wave_clock = (self.t + self.deltaT, (self.time, -1))
        for b in self.U.bc.values():        # the momentum assembly updates the velocity patches (updateCoeffs)
            if isinstance(b, waves.WaveVelocity):
                b.evaluate()
        self.rhoPhi = aphi * ((self.rho1 - self.rho2) / n) + self.phi * self.rho2
        self.rho, self.mu = self._props()
        if has_ca:
            # interFoam.C corrects the mixture once more after the alpha equation. That moves nothing but a
            # contact-angle wall (its gradient and value); the density and the viscosity are of the wall value before
            self.mixture(need_K=True)

    def _old_flux(self, U0, U0b, level=0):
        if self._u_inactive_zero and hasattr(U0, "space"):
            ops, e = self.ops, self.ops.e
            acc = None
            for d in self._dims_active:
                term = e.Sf[..., d] * ops.interp(U0[:, d], {k: v[:, d] for k, v in U0b.items()})
                acc = term if acc is None else acc + term
            return acc
        return super()._old_flux(U0, U0b, level)

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(rho, U); the turbulence fields carry the density with `density variable` only. Euler only, so c
        is 1."""
        if f is not self.U and not self.rho_turb:
            return super()._ddt(f, rDeltaT, old, c)
        rho0 = self.rho0_internal
        return self.ops.ddt(f, rDeltaT, (rho0 if np.ndim(old) == 1 else rho0[:, None]) * old, self.rho.internal)

    def model_flux(self):
        """The flux the turbulence model is transported by."""
        return self.rhoPhi if self.rho_turb else self.phi

    def hold_grad(self):
        """fvSolution's `cache { grad(U); }`: OpenFOAM makes grad(U) anew only when U is assigned, and a matrix's
        constructor updates U's patches without telling the cache. So the momentum matrix reads the gradient the
        turbulence model made last (validate() at a start, correct() after a step), with the patch values of that
        moment: the start value of a patch the tutorial wrote as zero, an outlet scaled by the alpha before this
        step's. Nothing assigns U or its patches between that moment and the start of the next step, so the gradient
        taken there is the cached one, on the host and in a device program alike."""
        if "grad(U)" in self.case.solution.get("cache", {}):
            self.U.grad_held = self.ops.grad(self.U)

    def momentum(self, res, stress=True):
        """div(rhoPhi, U) - laplacian(mu, U) - div(mu dev2(T(grad U))), mu = rho (nu + nut)."""
        ops, U, mu = self.ops, self.U, self.mu
        mub = {k: b.value for k, b in mu.bc.items()}
        mu = mu.internal
        if self.turb is not None:
            nut, rho = self.turb.nut, self.rho
            mu = mu + rho.internal * nut.internal
            mub = {k: v + rho.bc[k].value * nut.bc[k].value for k, v in mub.items()}
        _, scheme = self.case.div_scheme("div(rhoPhi,U)")
        fast_2d = (
            self._u_inactive_zero
            and hasattr(U.internal, "space")
            and getattr(U, "grad_held", None) is None
            and not ops.grad_limit.get("U")
            and not any(b.patch.type in ("symmetry", "symmetryPlane") for b in U.bc.values())
        )
        if fast_2d and scheme == "linearUpwind" and not ops.lu_limit.get("U"):
            # 2D active-dim momentum assembly: 4 active components of grad(U) and dev2T instead of 9,
            # direct linearUpwind assembly without 5 zero-component gathers, and direct orthogonal laplacian.
            e = ops.e
            dims = self._dims_active
            update_coeffs(U)
            inv_V = (1.0 / e.V).astype(ops.dtype)
            xU = U.internal
            gU_2d = {}
            for j in dims:
                uf_j = ops.interp(xU[:, j], {k: b.value[:, j] for k, b in U.bc.items()})
                for k_ax in dims:
                    gU_2d[(k_ax, j)] = ops.rowsum(e.Sf[..., k_ax] * uf_j) * inv_V
            gUb_2d = {(k_ax, j): {} for k_ax in dims for j in dims}
            for k, b in U.bc.items():
                patch = b.patch
                nf = patch.nf.astype(ops.dtype)
                sn = b.snGrad()
                for j in dims:
                    gi_j = {d: gU_2d[(d, j)][patch.faceCells] for d in dims}
                    ndg = sum(nf[:, d] * gi_j[d] for d in dims)
                    diff = sn[:, j] - ndg
                    for d in dims:
                        gUb_2d[(d, j)][k] = (gi_j[d] + nf[:, d] * diff).astype(ops.dtype)
            UEqn = EllMatrix(ops, U)
            own = e.side > 0
            phiO = np.where(own, self.rhoPhi, -self.rhoPhi)
            wO = (phiO >= 0).astype(ops.dtype)
            wS = np.where(own, wO, 1 - wO)
            UEqn.off = np.where(e.internal, self.rhoPhi * (1 - wS), 0)
            UEqn.diag = ops.rowsum(np.where(e.internal, wS * self.rhoPhi, 0))
            ic, bc = ops._bc_coeffs(U, "value")
            pf = np.where(e.boundary, self.rhoPhi, 0)
            UEqn.bdiag, UEqn.bsrc = ops._scale_bc(pf, ic, bc)
            up_self = np.where(own, phiO > 0, phiO <= 0)
            d_up = {d: np.where(up_self, e.dself[..., d], e.dother[..., d]) for d in dims}
            lu_src = {}
            for j in dims:
                corr_j = None
                for d in dims:
                    gdj = gU_2d[(d, j)]
                    term = d_up[d] * np.where(up_self, gdj[:, None], ops.nb(gdj))
                    corr_j = term if corr_j is None else corr_j + term
                lu_src[j] = -ops.rowsum(np.where(e.internal, self.rhoPhi * corr_j, 0))
            muf = ops.interp(mu, mub)
            if ops.lap_limit.get("U") == "orthogonal":
                gms = muf * e.magSf
                lap_off = np.where(e.internal, e.dco * gms, 0)
                UEqn.off = UEqn.off - lap_off
                UEqn.diag = UEqn.diag + ops.rowsum(lap_off)
                ic_g, bc_g = ops._bc_coeffs(U, "gradient")
                bdiag_g, bsrc_g = ops._scale_bc(gms, ic_g, bc_g)
                UEqn.bdiag = UEqn.bdiag - bdiag_g
                UEqn.bsrc = UEqn.bsrc - bsrc_g
            else:
                UEqn -= ops.laplacian(muf, U)
            tr = sum(gU_2d[(d, d)] for d in dims)
            tr_b = {k: sum(gUb_2d[(d, d)][k] for d in dims) for k in U.bc}
            two_thirds = ops.dtype(2.0 / 3.0)
            tot_src = {}
            for j in dims:
                acc = None
                for i in dims:
                    t_ij = mu * (gU_2d[(j, i)] - two_thirds * tr if i == j else gU_2d[(j, i)])
                    tb_ij = {k: mub[k] * (gUb_2d[(j, i)][k] - two_thirds * tr_b[k] if i == j else gUb_2d[(j, i)][k])
                             for k in U.bc}
                    term = e.Sf[..., i] * ops.interp(t_ij, tb_ij)
                    acc = term if acc is None else acc + term
                tot_src[j] = lu_src[j] + ops.rowsum(acc)
            z = self.mesh.V * ops.dtype(0.0)
            add_source(UEqn, np.stack([tot_src[c] if c in tot_src else z for c in range(3)], 1))
            return UEqn
        if getattr(U, "grad_held", None) is None:
            update_coeffs(U)
            gU, gUb = ops.grad(U)
            U.grad_held = (gU, gUb)
            try:
                UEqn = ops.div(self.rhoPhi, U, scheme, bounded=False)
            finally:
                U.grad_held = None
        else:
            UEqn = ops.div(self.rhoPhi, U, scheme, bounded=False)
            gU, gUb = ops.grad(U)
        muf = ops.interp(mu, mub)
        if hasattr(ops, "sub_laplacian"):
            ops.sub_laplacian(UEqn, muf, U)
        else:
            UEqn -= ops.laplacian(muf, U)
        if self._u_inactive_zero and hasattr(U.internal, "space"):
            e = ops.e
            dims = self._dims_active
            tr = sum(gU[:, d, d] for d in dims)
            tr_b = {k: sum(gUb[k][:, d, d] for d in dims) for k in gUb}
            two_thirds = ops.dtype(2.0 / 3.0)
            Sf_T = {}
            for j in dims:
                acc = None
                for i in dims:
                    t_ij = mu * (gU[:, j, i] - two_thirds * tr if i == j else gU[:, j, i])
                    tb_ij = {k: mub[k] * (gUb[k][:, j, i] - two_thirds * tr_b[k] if i == j else gUb[k][:, j, i])
                             for k in gUb}
                    term = e.Sf[..., i] * ops.interp(t_ij, tb_ij)
                    acc = term if acc is None else acc + term
                Sf_T[j] = ops.rowsum(acc)
            z = self.mesh.V * ops.dtype(0.0)
            add_source(UEqn, np.stack([Sf_T[c] if c in Sf_T else z for c in range(3)], 1))
            return UEqn
        T = mu[:, None, None] * _dev2T(gU)
        Tb = {k: mub[k][:, None, None] * _dev2T(v) for k, v in gUb.items()}
        add_source(UEqn, self.mesh.V[:, None] * ops.surface_integrate(ops.flux_tensor(T, Tb)))
        return UEqn

    def _face_force(self):
        """Surface tension interpolate(sigma K) snGrad(alpha) and buoyancy -ghf snGrad(rho), per unit face area."""
        if self._ff_cache is not None:
            return self._ff_cache
        ops = self.ops
        ortho_a = ops.sn_limit.get(self.alpha.name) == "orthogonal"
        if ortho_a and hasattr(self.alpha.internal, "space"):
            ga = None
        elif self._alpha_grad is not None:
            ga = self._alpha_grad
        else:
            ga, _ = ops.grad(self.alpha)
        sn_a = ops.snGrad(self.alpha, ga)
        linear_rho_bc = (not self.alpha2b
                         and ops.sn_limit.get("rho") == ops.sn_limit.get(self.alpha.name)
                         and all(type(b).__name__ in ("ZeroGradient", "FixedValue", "InletOutlet",
                                                      "Empty", "Symmetry", "SymmetryPlane", "Wedge", "Cyclic")
                                 for b in self.alpha.bc.values()))
        if linear_rho_bc:
            # rho = rho2 + (rho1 - rho2) * alpha everywhere, so snGrad(rho) == (rho1 - rho2) * snGrad(alpha)
            ff = (ops.interp(self.sigma * self.K) - self.ghf * (self.rho1 - self.rho2)) * sn_a
        else:
            if ops.sn_limit.get("rho") == "orthogonal" and hasattr(self.rho.internal, "space"):
                gr = None
            else:
                gr, _ = ops.grad(self.rho)
            ff = ops.interp(self.sigma * self.K) * sn_a - self.ghf * ops.snGrad(self.rho, gr)
        self._ff_cache = ff
        return ff

    def solve_momentum(self, UEqn, res, name="U"):
        """solve(UEqn == reconstruct((face forces - snGrad(p_rgh)) |Sf|)); UEqn itself is left without them."""
        ops = self.ops
        if ops.sn_limit.get(self.p_rgh.name) == "orthogonal" and hasattr(self.p_rgh.internal, "space"):
            gp = None
        else:
            gp, _ = ops.grad(self.p_rgh)
        f = self.mesh.V[:, None] * ops.reconstruct((self._face_force() - ops.snGrad(self.p_rgh, gp)) * ops.magSf)
        UEqn.source += f
        self._phase("U_solve")
        res["U"] = UEqn.solve(self.case.solver_controls(name))
        self._phase("p_asm")
        UEqn.source -= f

    def correct_pressure(self, UEqn, res, ddt_corr, name):
        """One p_rgh corrector (VoF pEqn.H): the buoyancy and surface-tension fluxes ride with HbyA's, and U comes
        back from the face fluxes by fvc::reconstruct."""
        ops, m, U, p, rho = self.ops, self.mesh, self.U, self.p_rgh, self.rho
        cache = self._piso_cache
        if cache is None or cache[0] != id(UEqn):
            rb = {k: b.value for k, b in rho.bc.items()}
            rAU = 1.0 / UEqn.A()
            rAUf = ops.interp(rAU)
            ddt_term = ops.interp(rho.internal * rAU, {k: rb[k] * rAU[m.patch[k].faceCells]
                                                       for k in rb}) * ddt_corr
            phig = self._face_force() * rAUf * ops.magSf
            phi_invar = ddt_term + phig
            p_skel = None
            if ops.name == "ell" and self.nNonOrth == 0 and ops.lap_limit.get(p.name) == "orthogonal":
                e = ops.e
                gms = rAUf * e.magSf
                off = np.where(e.internal, e.dco * gms, 0)
                diag = -ops.rowsum(off)
                static_ic = all(type(b).__name__ in ("ZeroGradient", "FixedValue", "TotalPressure", "FixedGradient",
                                                     "FixedFluxPressure", "Empty", "Symmetry",
                                                     "SymmetryPlane", "Wedge", "Cyclic")
                                for b in p.bc.values())
                diag_sum = None
                if static_ic:
                    update_coeffs(p)
                    ic0, bc0 = ops._bc_coeffs(p, "gradient")
                    bdiag0, _ = ops._scale_bc(gms, ic0, bc0)
                    diag_sum = diag + ops.rowsum(bdiag0)
                p_skel = (gms, diag, off, diag_sum)
            inv_rAUf_magSf = {k: 1.0 / (m.patch[k].magSf * ops.patch_flux(rAUf, k))
                              for k, b in p.bc.items() if type(b) is FixedGradient}
            h_2d = None
            if self._u_inactive_zero and hasattr(U.internal, "space"):
                e = ops.e
                av = UEqn.bdiag_av()
                rAU_invV = rAU * (1.0 / e.V).astype(ops.dtype)
                h_self = {}
                h_const = {}
                for d in self._dims_active:
                    bsrc_d = ops.rowsum(UEqn.bsrc[..., d]) if UEqn.bsrc.ndim == 3 else ops.rowsum(UEqn.bsrc)
                    h_self[d] = (av - UEqn.bdiag_c(d)) * rAU_invV
                    h_const[d] = (UEqn.source[:, d] + bsrc_d) * rAU_invV
                h_2d = (rAU_invV, h_self, h_const)
            inv_rAUf = np.where(ops.e.mask, 1.0 / np.where(ops.e.mask, rAUf, 1.0), 0.0) if (ops.name == "ell" and self._u_inactive_zero and hasattr(U.internal, "space")) else None
            cache = (id(UEqn), rAU, rAUf, phig, phi_invar, p_skel, inv_rAUf_magSf, h_2d, inv_rAUf)
            self._piso_cache = cache
        _, rAU, rAUf, phig, phi_invar, p_skel, inv_rAUf_magSf, h_2d, inv_rAUf = cache

        use_2d = self._u_inactive_zero and hasattr(U.internal, "space")
        if use_2d:
            dims = self._dims_active
            e = ops.e
            xU = U.internal
            rAU_invV, h_self, h_const = h_2d
            h_cols = {}
            for d in dims:
                xd = xU[:, d]
                offx_d = ops.rowsum(np.where(e.internal, UEqn.off * ops.nb(xd), 0.0))
                h_cols[d] = h_self[d] * xd - rAU_invV * offx_d + h_const[d]
            z_cell = rAU * ops.dtype(0.0)
            HbyA = np.stack([h_cols[c] if c in h_cols else z_cell for c in range(3)], 1)
            phiHbyA = None
            for d in dims:
                hb_d = {k: h_cols[d][b.patch.faceCells] if b.assignable else b.value[:, d] for k, b in U.bc.items()}
                term = e.Sf[..., d] * ops.interp(h_cols[d], hb_d)
                phiHbyA = term if phiHbyA is None else phiHbyA + term
            phiHbyA = phiHbyA + phi_invar
        else:
            HbyA = rAU[:, None] * UEqn.H()
            HbyAb = {k: HbyA[b.patch.faceCells] if b.assignable else b.value.copy() for k, b in U.bc.items()}
            phiHbyA = ops.flux(HbyA, HbyAb) + phi_invar
        for k, b in p.bc.items():        # constrainPressure: fixedFluxPressure takes the gradient that closes the flux
            if type(b) is FixedGradient:     # not zeroGradient, a subclass: that patch keeps its gradient
                q = m.patch[k]
                if type(U.bc[k]).__name__ == "NoSlip":
                    b.gradient = ops.patch_flux(phiHbyA, k) * inv_rAUf_magSf[k]
                else:
                    b.gradient = (ops.patch_flux(phiHbyA, k) - fvm._dot(q.Sf, U.bc[k].value)) * inv_rAUf_magSf[k]
        if p_skel is not None:
            gms, diag, off, diag_sum = p_skel
            update_coeffs(p)
            pEqn = EllMatrix(ops, p)
            pEqn.off, pEqn.diag = off, diag
            pEqn._diag_sum = diag_sum
            ic, bc = ops._bc_coeffs(p, "gradient")
            pEqn.bdiag, pEqn.bsrc = ops._scale_bc(gms, ic, bc)
            pEqn.source = ops.rowsum(phiHbyA)
            self._phase("p_solve")
            res.setdefault("p_rgh", pEqn.solve(self.case.solver_controls(name), symmetric=True))
        else:
            for n in range(self.nNonOrth, -1, -1):       # correctNonOrthogonal(): again with the correction of the p just solved
                pEqn = ops.laplacian(rAUf, p)
                pEqn.source = pEqn.source + m.V * ops.surface_integrate(phiHbyA)   # not in place: without a correction the source is a constant of the trace
                self._phase("p_solve")
                res.setdefault("p_rgh", pEqn.solve(self.case.solver_controls(name if n == 0 else p.name), symmetric=True))
        self._phase("flux")
        flux = pEqn.flux()
        self.phi = phiHbyA - flux
        if use_2d:
            e = ops.e
            if ops._rec is None:
                n_rec = np.where(e.mask[..., None], e.Sf / np.where(e.mask, e.magSf, 1)[..., None], 0)
                off_rec = np.diag((~m.solutionD).astype(float))
                ops._rec = (n_rec, np.linalg.inv((n_rec[..., :, None] * e.Sf[..., None, :]).sum(1) + off_rec) - off_rec)
            n_rec, inv_rec = ops._rec
            s_rec = (phig - flux) * inv_rAUf
            b_rec = {d: ops.rowsum(n_rec[..., d] * s_rec) for d in dims}
            u_new = {}
            for i in dims:
                rec_i = None
                for j in dims:
                    t = inv_rec[:, i, j] * b_rec[j]
                    rec_i = t if rec_i is None else rec_i + t
                u_new[i] = h_cols[i] + rAU * rec_i
            U.internal[:] = np.stack([u_new[c] if c in u_new else z_cell for c in range(3)], 1)
        else:
            U.internal[:] = HbyA + rAU[:, None] * ops.reconstruct(phig - flux, rAUf)
            U.internal[:, ~m.solutionD] = 0.0
        U.correct_bc()

    def write(self, case, time=None):
        for f in self.fields():
            f.write(case, self.time if time is None else time, f.name)

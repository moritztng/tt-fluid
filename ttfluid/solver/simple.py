"""Steady incompressible SIMPLE/SIMPLEC (OpenFOAM simpleFoam), reading and writing an OpenFOAM case."""
import re
import time
from pathlib import Path

import numpy as np

from . import fvc, fvm, linsolve, supported
from .fields import FixedFluxPressure, PressureInletOutletVelocity, VolField
from .foamio import read_dict
from .mesh import Mesh
from .ops import EllOps, FaceOps, add_source


# ---- case dictionaries -----------------------------------------------------------------------------------------

def _dict(path):
    return read_dict(path)


def _lookup(d, name):
    """Exact key first, then OpenFOAM regex keys ("(U|k)"), last match wins as in OpenFOAM."""
    if name in d:
        return d[name]
    hit = None
    for k, v in d.items():
        if re.fullmatch(k.strip('"'), name):
            hit = v
    return hit


def _scalar(v, default=None):
    if v is None:
        return default
    if isinstance(v, list) and v[0] == "(":     # a coupled solve's value per component: (1e-05 1e-05 1e-05)
        if len(set(map(float, v[1:-1]))) != 1:
            raise NotImplementedError(f"a different value per component: {' '.join(v)}")
        return float(v[1])
    return float(v[0] if isinstance(v, list) else v)


def _scheme(tokens, all_divs):
    """'bounded Gauss linearUpwind grad(U)' -> (bounded, scheme)."""
    t = [x for x in tokens]
    if t and t[0].startswith("$"):
        t = all_divs[t[0][1:]]
    bounded = t[0] == "bounded"
    t = t[1:] if bounded else t
    assert t[0] == "Gauss", t
    name = t[1]
    if name in ("limitedLinear", "limitedLinearV", "filteredLinear3", "filteredLinear3V"):
        return bounded, (name, float(t[2]))
    return bounded, name


class Case:
    def __init__(self, case):
        self.path = Path(case)
        self.solution = _dict(self.path / "system/fvSolution")
        self.schemes = supported.schemes(self.path)
        self.control = supported.control(self.path)
        tp = self.path / "constant/transportProperties"       # a compressible case has thermophysicalProperties
        self.transport = _dict(tp) if tp.exists() else {}

    def solver_controls(self, name):
        d = _lookup(self.solution["solvers"], name)
        return linsolve.Controls(tolerance=_scalar(d.get("tolerance"), 1e-6), relTol=_scalar(d.get("relTol"), 0.0),
                                 maxIter=int(_scalar(d.get("maxIter"), 1000)),
                                 minIter=int(_scalar(d.get("minIter"), 0)))

    def relax(self, name, kind="equations"):
        """The equation (or, kind="fields", the field) relaxation factor of `name`; 0 = none. A relaxationFactors
        dictionary without the two sub-dictionaries is the old flat form, read for both."""
        rf = self.solution.get("relaxationFactors", {})
        d = rf.get(kind, {}) if "fields" in rf or "equations" in rf else rf
        v = _lookup(d, name)
        if isinstance(v, list) and v[0] == "table":      # a Function1 of the time: linear between its points, held outside
            if self.now is None:
                raise NotImplementedError(f"relaxationFactors {name}: a table of the time in a steady solver")
            xy = np.array([float(x) for x in v[1:] if x not in "()"]).reshape(-1, 2)
            return float(np.interp(self.now, xy[:, 0], xy[:, 1]))
        return _scalar(v, 0.0)

    now = None      # the time a transient solver's step ends at (a table of relaxation factors reads it)

    def div_scheme(self, key):
        divs = self.schemes["divSchemes"]
        return _scheme(supported.lookup(divs, key), divs)

    def velocity_damping(self):
        """(UMax, C) of each velocityDampingConstraint in fvOptions/fvConstraints (selectionMode all only)."""
        out = []
        for _, _, typ, d in supported.fv_options(self.path):      # supported.check has refused what is not read
            if typ != "velocityDampingConstraint":
                continue
            c = d.get(f"{typ}Coeffs", d)
            out.append((_scalar(c["UMax"]), _scalar(c.get("C"), 1.0)))
        return out

    def mean_velocity_force(self, mesh):
        """(flow direction, |Ubar|, relaxation, 0/1 over the cells of the zone) of the meanVelocityForce in fvOptions,
        or None. One at most, on U."""
        found = [(name, d.get(f"{typ}Coeffs", d)) for _, name, typ, d in supported.fv_options(self.path)
                 if typ == "meanVelocityForce"]
        if not found:
            return None
        name, c = found[0]
        if len(found) > 1 or [str(x) for x in c.get("fields", ["U"]) if x not in "()"] != ["U"]:
            raise NotImplementedError(f"meanVelocityForce {name}: one source, on U")
        Ubar = np.array([float(x) for x in c["Ubar"] if x not in "()"])
        mask = np.ones(mesh.nCells)
        if c.get("selectionMode", ["all"])[0] == "cellZone":
            from .mrf import cell_zones
            zones, zone = cell_zones(self.path / "constant/polyMesh"), c["cellZone"][0]
            if zone not in zones:
                raise ValueError(f"{name}: cellZone {zone} is not in constant/polyMesh/cellZones")
            mask = np.zeros(mesh.nCells)
            mask[zones[zone]] = 1.0
        mag = float(np.linalg.norm(Ubar))
        return Ubar / mag, mag, _scalar(c.get("relaxation"), 1.0), mask

    def residual_control(self):
        rc = self.solution.get("SIMPLE", {}).get("residualControl", {})
        return {k.strip('"'): _scalar(v) for k, v in rc.items()}


# ---- the solver ------------------------------------------------------------------------------------------------

def turbulence_model(case):
    """The RAS model a case asks for (constant/turbulenceProperties or momentumTransport), or 'laminar'."""
    from . import foamio
    for name in ("turbulenceProperties", "momentumTransport"):
        f = Path(case) / "constant" / name
        if f.exists():
            d = foamio.read_dict(f)
            sim = d.get("simulationType", ["RAS"])[0]
            if sim == "LES":
                return (d.get("LES", {}).get("LESModel") or d.get("LES", {}).get("model") or ["?"])[0]
            if sim != "RAS":
                return sim
            ras = d.get("RAS", d)
            return (ras.get("RASModel") or ras.get("model") or ["?"])[0]
    return "laminar"


def case_fields(case):
    """The cell fields a case's model reads from 0/: U, p and the turbulence model's own."""
    from .turbulence import MODELS
    M = MODELS.get(turbulence_model(case))
    return ("U", "p") + (M.names() if M else ())


def case_mesh(case, merge_patches=True, boundary_only=False):
    """The case's mesh as SimpleFoam holds it: runs of patches with the same boundary entries merged."""
    m = Mesh(case, boundary_only=boundary_only)
    if merge_patches:
        from . import foamio
        from .fields import group_runs
        m.merge_patches(group_runs(m, [foamio.read_field(Path(case) / "0" / f)["boundary"]
                                       for f in case_fields(case) + ("p_rgh", "T", "alphat") if foamio.exists(Path(case) / "0" / f)]))
    return m


class SimpleFoam:
    """simpleFoam on a chosen operator backend: backend='face' (OpenFOAM's face loops, fp64 oracle) or 'ell' (the
    device form, fp64 or fp32)."""

    pressure = "p"            # the field the pressure equation solves
    algorithm = "SIMPLE"      # the fvSolution dictionary of the pressure-velocity coupling
    needs_reference = True    # a pressure no patch fixes is pinned in a cell; psi ddt(p) needs none

    def __init__(self, case, turbulence=True, backend="face", dtype=np.float64, log=print, ell_order="face",
                 merge_patches=True, chunk=1 << 16, host_solver=None, fields_only=False):
        # fields_only: the fields and their patches as read, nothing derived from them (no wall distance, first nut
        # or flux); what writing a device state needs (resident.program.apply_state), not a solver that can step
        self.fields_only = fields_only
        self.case = Case(case)
        model = turbulence_model(self.case.path) if turbulence else "laminar"
        transported = ("U",) + self._scalars() + supported.TRANSPORTED.get(model, ())
        supported.check(self.case.path, transported=transported, turbulence=turbulence, backend=backend)
        skipped = supported.function_objects(self.case.control, self.case.path)[1]
        if skipped:      # they only write output; the ones that change the solve were refused above
            log("system/controlDict function objects not run: " + ", ".join(f"{n} ({t})" for n, t in skipped))
        self.mesh = m = case_mesh(self.case.path, merge_patches, boundary_only=fields_only)
        for q in m.patches:     # coupled patches whose faces do not match one to one need interpolation weights
            if q.type in ("cyclicAMI", "cyclicACMI", "cyclicSlip", "mixingPlane", "wedge"):
                raise supported.Refused(self.case.path, [("constant/polyMesh/boundary", f"{q.name} type", q.type,
                                                          "patch | wall | empty | symmetry | symmetryPlane | cyclic")])
        self.log = log
        self.matrix_hook = None
        if fields_only:
            self.ops = None
        else:
            self.ops = EllOps(m, dtype, ell_order, chunk=chunk) if backend == "ell" else FaceOps(m, dtype)
            if host_solver is not None:      # opt-in fast host linear solves (pyamg CG for p, CSR BiCGStab otherwise)
                assert host_solver == "amg" and backend == "ell", (host_solver, backend)
                self.ops.krylov = linsolve.host_krylov
            for name in ("U", "p") + supported.TRANSPORTED.get(model, ()):
                self.ops.lap_limit[name], self.ops.sn_limit[name] = supported.correction(self.case.schemes, name)
                v = supported.lookup(self.case.schemes.get("gradSchemes", {}), f"grad({name})") or ["Gauss"]
                if v[0] == "cellLimited":       # named or as the default: every gradient of the field is limited
                    self.ops.grad_limit[name] = float(v[-1])
        self.U = VolField.read(m, self.case.path / "0/U")
        self.p = VolField.read(m, self.case.path / f"0/{self.pressure}")
        self.U.name, self.p.name = "U", self.pressure
        if not fields_only:
            for name in transported if backend == "ell" else ():
                limited = supported.lu_limited(self.case.schemes, name)
                if limited is not None:
                    self.ops.lu_limit[name] = limited
        self._properties(dtype)
        self.turb = None
        if turbulence:
            from .turbulence import MODELS
            if model not in MODELS and model != "laminar":
                raise supported.Refused(self.case.path, [("constant/turbulenceProperties", "model", model,
                                                          "laminar, " + ", ".join(MODELS))])
        if turbulence and model != "laminar":
            M = MODELS[model]
            self.turb = M.read_fields(m, self.case.path) if fields_only else \
                M(m, self.U, self.nu, self.case.path, ops=self.ops, relax=self._turb_relax(M.solves),
                  div={n: self.case.div_scheme(f"div(phi,{n})") for n in M.solves}, **self._turb_kw())
        # Euler in a steady case; the transient solvers set the models' own ddt hook
        if (self.turb is not None and self.algorithm == "SIMPLE"
                and supported._words(self.case.schemes.get("ddtSchemes", {}).get("default", "")) == "Euler"):
            dt = self.case.control["deltaT"]
            self.turb.rDeltaT = 1.0 / float(dt[0] if isinstance(dt, list) else dt)   # U and p have no ddt in simpleFoam
        for f in self.fields():
            f.internal = f.internal.astype(dtype)
            if not fields_only:
                f.correct_bc()
        if fields_only:   # what a state carries beside the fields (state_holders) is not written either
            self.phi = self.mean_force = None
            return
        if self.turb is not None:
            self.turb.validate(dtype)
        # createPhi reads 0/phi when it exists (potentialFoam -writephi in motorBike's Allrun), else Sf & U_f
        phi0 = self.case.path / "0/phi"
        from . import foamio
        if foamio.exists(phi0):
            d = foamio.read_field(phi0)
            pv = {k: e["value"] for k, e in d["boundary"].items() if "value" in e}
            for new, parts in m.merged.items():
                pv[new] = np.concatenate([np.broadcast_to(np.asarray(pv.pop(n), float), (k,)) for n, k in parts])
            # a uniform patch value becomes one per face; a list is kept as read (a cyclic patch's, whose faces the
            # mesh holds as coupled ones, too)
            pv = {k: np.full(m.patch[k].size, float(v)) if np.ndim(v) == 0 else v for k, v in pv.items() if k in m.patch}
            self.phi = self.ops.surface(d["internal"], pv)
        else:
            self.phi = self._create_phi()
        alg = self.case.solution[self.algorithm]
        self.consistent = alg.get("consistent", ["no"])[0] in ("yes", "true", "on")
        self.nNonOrth = int(_scalar(alg.get("nNonOrthogonalCorrectors"), 0))
        self.p.velocity = self.U   # totalPressure reads the velocity's patch value
        for f in self.fields():   # inletOutlet and pressureInletOutletVelocity switch on the sign of the current flux
            f.flux = lambda name: self.ops.patch_flux(self.phi, name)
            for b in f.bc.values():
                if isinstance(b, PressureInletOutletVelocity):
                    b.evaluate()
        # MRFProperties: host constants of the mesh (mrf.py); the wall velocity is set after createPhi, as OpenFOAM does
        self.mrf = None
        if (self.case.path / "constant/MRFProperties").exists():
            from .mrf import MRF
            r = MRF(self.case.path, m)
            if r.active:
                self.mrf = r
                if any(isinstance(b, FixedFluxPressure) for b in self.p.bc.values()):
                    raise NotImplementedError("fixedFluxPressure with MRFProperties (the relative patch flux)")
                r.correct_boundary_velocity(self.U)
                k, self.mrf_flux = self.ops.surface(r.keep_i, r.keep_b), self.ops.surface(r.flux_i, r.flux_b)
                self.mrf_keep = k * k        # surface() signs a face value by side; a mask has none
                Ox, Oy, Oz = (r.omega * m.V[:, None]).T
                Z = np.zeros_like(Ox)       # V (Omega x U) = sum_j cor[j] U_j, the columns of V times the skew matrix
                self.mrf_cor = [np.stack(c, 1).astype(dtype) for c in ((Z, Oz, -Oy), (-Oz, Z, Ox), (Oy, -Ox, Z))]
        # fvOptions: porous zones are host constants (porosity.py); a source the solver does not model is refused
        # before the mesh is read (supported.FVOPTIONS)
        from .porosity import Porosity
        r = Porosity(self.case.path, m, self.nu)
        self.porous = None
        if r.active:
            cols = lambda T: [T[:, :, j].astype(dtype) for j in range(3)]
            self.porous = (r.diag0.astype(dtype), cols(r.off0),
                           (r.diag1.astype(dtype), cols(r.off1)) if r.diag1.any() else None)
        # a pressure without a fixed value anywhere is pinned in pRefCell (fvMatrix::setReference)
        self.pref = None
        if self.needs_reference and not any(b.fixes_value for b in self.p.bc.values()):
            if "pRefCell" not in alg:
                raise NotImplementedError(f"pressure reference: {self.algorithm} needs pRefCell (pRefPoint is not read)")
            cell, value = int(_scalar(alg["pRefCell"])), _scalar(alg.get("pRefValue"), 0.0)
            hot = np.zeros(m.nCells, dtype)
            hot[cell] = 1.0
            self.pref = (1.0 + hot, hot * value)
        # velocityDampingConstraint: diag += C V^(2/3) max(|U| - UMax, 0), after relax (UEqn.H fvOptions.constrain)
        self.damping = [(UMax, (C * np.cbrt(m.V) ** 2).astype(dtype)) for UMax, C in self.case.velocity_damping()]
        # meanVelocityForce: a uniform force along Ubar in the zone that holds the mean velocity there at |Ubar|. Its
        # size is carried from one iteration to the next (gradP0 + dGradP, both 0 at the start of a run; each one
        # value held over the cells, so that a device program carries them as it carries a field)
        self.mean_force, self.gradP0, self.dGradP = None, np.zeros(m.nCells, dtype), np.zeros(m.nCells, dtype)
        f = self.case.mean_velocity_force(m)
        if f is not None:
            flow, magUbar, relaxation, mask = f
            w = mask * m.V
            self.mean_force = (flow.astype(dtype), magUbar, relaxation, mask.astype(dtype), (w / w.sum()).astype(dtype))
        self._dims_active = tuple(i for i, d in enumerate(m.solutionD) if d)
        inactive = ~m.solutionD
        def _bc_inactive_zero(b):
            if type(b).__name__ in ("NoSlip", "ZeroGradient", "Empty", "Symmetry", "SymmetryPlane", "Wedge", "Cyclic", "Slip"):
                return True
            for attr in ("value", "inletValue", "freestreamValue", "refValue"):
                v = getattr(b, attr, None)
                if v is not None:
                    arr = np.asarray(v)
                    if arr.ndim >= 1 and arr.shape[-1] == 3 and not bool(np.all(arr[..., inactive] == 0.0)):
                        return False
            return hasattr(b, "value")
        self._u_inactive_zero = (
            self.ops.name == "ell"
            and not self.ops.e.rot
            and self.mrf is None
            and self.porous is None
            and self.mean_force is None
            and len(self._dims_active) < 3
            and bool(np.all(self.U.internal[:, inactive] == 0.0))
            and all(_bc_inactive_zero(b) for b in self.U.bc.values())
        )
        if self._u_inactive_zero:
            self.U._active_comps = self._dims_active
        self.time = 0

    def fields(self):
        return [self.U, self.p] + (self.turb.fields() if self.turb is not None else [])

    def _nuEff(self):
        """(face value, cell values, patch values) of the effective viscosity."""
        if self.turb is not None:
            nut = self.turb.nut
            cells, patches = nut.internal + self.nu, {k: b.value + self.nu for k, b in nut.bc.items()}
        else:
            cells = np.full(self.mesh.nCells, self.nu, self.ops.dtype)
            patches = {k: np.full(b.patch.size, self.nu) for k, b in self.U.bc.items()}
        return self.ops.interp(cells, patches), cells, patches

    def momentum(self, res, stress=True):
        """div(phi,U) - laplacian(nuEff,U) == fvOptions(U), and with `stress` the explicit rest of
        turbulence->divDevSigma(U)."""
        ops, U = self.ops, self.U
        bounded, scheme = self.case.div_scheme("div(phi,U)")
        nuf, nuc, nub = self._nuEff()
        held_here = getattr(U, "grad_held", None) is None
        UEqn, gU_pair = _div_with_grad(ops, self.phi, U, scheme, bounded)  # first: building it updates the patches of U
        if (stress or self.force_hook is not None) and gU_pair is None:
            gU_pair = ops.grad(U)
        if gU_pair is not None:
            gU, gUb = gU_pair
            if held_here:
                U.grad_held = gU_pair
        try:
            if self.force_hook is not None:
                res.update(self.force_hook(self.p, gUb, nub))
            if hasattr(ops, "sub_laplacian"):
                ops.sub_laplacian(UEqn, nuf, U)                             # UEqn -= laplacian, never whole
            else:
                UEqn -= ops.laplacian(nuf, U)
        finally:
            if held_here and gU_pair is not None:
                U.grad_held = None
        if stress:
            u_comps = getattr(U, "_active_comps", None)
            T = nuc[:, None, None] * _dev2T(gU, u_comps)
            Tb = {k: nub[k][:, None, None] * _dev2T(v, u_comps) for k, v in gUb.items()}
            if hasattr(ops, "div_tensor") and hasattr(T, "space"):
                add_source(UEqn, ops.div_tensor(T, Tb, comps=u_comps))
            else:
                add_source(UEqn, ops.V[:, None] * ops.surface_integrate(ops.flux_tensor(T, Tb, comps=u_comps)))   # - fvc::div(nuEff dev2(T(grad U)))
        if self.porous is not None:                                        # == fvOptions(U): Cd . U in the zones
            diag, off, speed = self.porous
            Ui = U.internal
            if self.nu is None:      # DarcyForchheimer in a compressible solver: Cd = mu D + rho |U| F
                mu, rho = self.thermo.mu, self.rho
                diag, off = diag * mu, [a * mu[:, None] for a in off]
                speed = speed and (speed[0] * rho, [b * rho[:, None] for b in speed[1]])
            if speed is not None:
                magU = np.sqrt(Ui[:, 0] ** 2 + Ui[:, 1] ** 2 + Ui[:, 2] ** 2)
                diag = diag + speed[0] * magU
                off = [a + b * magU[:, None] for a, b in zip(off, speed[1])]
            M = getattr(UEqn, "M", UEqn)
            M.diag = M.diag + diag
            UEqn.source -= off[0] * Ui[:, 0:1] + off[1] * Ui[:, 1:2] + off[2] * Ui[:, 2:3]
        if self.mean_force is not None:                                    # == fvOptions(U): meanVelocityForce::addSup
            flow, _, _, mask, _ = self.mean_force
            add_source(UEqn, ((ops.V * mask) * (self.gradP0 + self.dGradP))[:, None] * flow)
        return UEqn

    def _constrain(self, UEqn):
        """fvOptions.constrain(UEqn), on the relaxed matrix. velocityDampingConstraint: the diagonal grows where |U|
        is over UMax. meanVelocityForce: 1 / A is kept for `_correct_mean_force` and the last increment joins the
        gradient."""
        for UMax, cV in self.damping:
            M = getattr(UEqn, "M", UEqn)
            U = self.U
            magU = np.sqrt(U.internal[:, 0] ** 2 + U.internal[:, 1] ** 2 + U.internal[:, 2] ** 2)
            M.diag = M.diag + cV * np.maximum(magU - UMax, 0.0)
        if self.mean_force is not None:
            self.mean_rA = 1.0 / UEqn.A()
            self.gradP0, self.dGradP = self.gradP0 + self.dGradP, 0.0 * self.gradP0

    def _correct_mean_force(self):
        """meanVelocityForce::correct, after the momentum solve and after the pressure corrector: the increment of the
        gradient that takes the zone's mean velocity along Ubar to |Ubar|, and U moved by what it does through 1 / A."""
        if self.mean_force is None:
            return
        flow, magUbar, relaxation, mask, w = self.mean_force
        U, rA = self.U, self.mean_rA
        Ui = U.internal
        mean = (w * (Ui[:, 0] * flow[0] + Ui[:, 1] * flow[1] + Ui[:, 2] * flow[2])).sum()
        dGradP = relaxation * (magUbar - mean) / (w * rA).sum()
        self.dGradP = 0.0 * self.gradP0 + dGradP
        U.internal[:] = Ui + ((mask * rA) * dGradP)[:, None] * flow
        U.correct_bc()

    def state_holders(self):
        """(name, get, put, patch) of what an iteration carries beside the fields and the flux."""
        if self.mean_force is None:
            return []
        return [(f"meanVelocityForce.{n}", (lambda n=n: getattr(self, n)), (lambda v, n=n: setattr(self, n, v)), None)
                for n in ("gradP0", "dGradP")]

    def solve_momentum(self, UEqn, res, name="U"):
        """solve(UEqn == -grad(p)); UEqn itself is left without the pressure gradient."""
        V = self.ops.V[:, None]
        gp_held = getattr(self.p, "grad_held", None)
        if gp_held is None:
            gp, _ = self.ops.grad(self.p)
        else:
            gp = gp_held
            self.p.grad_held = None
        self._last_gp = gp
        UEqn.source -= V * gp
        self._phase("U_solve")
        res["U"] = UEqn.solve(self.case.solver_controls(name))
        self._phase("p_asm")
        add_source(UEqn, V * gp)

    def correct_pressure(self, UEqn, res, ddt_corr=None, name="p"):
        """One pressure corrector (pEqn.H): p from the continuity of HbyA's flux, then the conservative flux and U.
        SIMPLEC when consistent. ddt_corr: the transient solvers' fvc::ddtCorr(U, phi), added as interpolate(rAU) times
        it. p is solved 1 + nNonOrthogonalCorrectors times, the last time with `name`'s controls."""
        ops, m, U, p = self.ops, self.mesh, self.U, self.p
        V = ops.V[:, None]
        rAU = 1.0 / UEqn.A()
        u_comps = getattr(U, "_active_comps", None)
        H_vec = UEqn.H()
        if u_comps is not None and hasattr(H_vec, "space"):
            HbyA = np.stack([rAU * H_vec[:, c] if c in u_comps else 0.0 for c in range(3)], 1)
        else:
            HbyA = rAU[:, None] * H_vec
        # constrainHbyA: U's value on the non-assignable patches (fixedValue, noSlip, slip), else extrapolated
        HbyAb = {k: HbyA[b.patch.faceCells] if b.assignable else b.value.copy() for k, b in U.bc.items()}
        phiHbyA = self._flux(HbyA, HbyAb)
        if ddt_corr is not None:
            phiHbyA = phiHbyA + self._rAUf(rAU) * ddt_corr
        if self.mrf is not None:                                           # MRF.makeRelative(phiHbyA)
            phiHbyA = phiHbyA * self.mrf_keep - self.mrf_flux
        phid = self._phid(phiHbyA)          # transonic: (the flux of p's convection, what phiHbyA gives up to it)
        gp_prev = getattr(self, "_last_gp", None)
        self._last_gp = None
        rAtU = rAU
        if self.consistent:
            rAtU = 1.0 / (1.0 / rAU - UEqn.H1())
            if gp_prev is None:
                gp_prev, _ = ops.grad(p)
            phiHbyA = phiHbyA + self._rAUf(rAtU - rAU) * ops.snGrad(p, gp_prev) * ops.magSf
            HbyA = HbyA - (rAU - rAtU)[:, None] * gp_prev
        if phid is not None:
            phid, moved = phid
            phiHbyA = phiHbyA - moved
        for n, b in p.bc.items():                                          # constrainPressure
            if isinstance(b, FixedFluxPressure):
                b.set_flux_gradient(ops.patch_flux(phiHbyA, n), U, rAtU)
        alpha, p0, pb0 = self._before_relax_p()
        rAtUf, divHbyA = self._rAUf(rAtU), None
        # correctNonOrthogonal(): the p equation again with the correction from the p just solved, the flux from the
        # last one (solved with `name`'s controls); the residual reported and controlled on is the first solve's
        from .fields import InletOutlet
        p_val_stable = all(
            getattr(b, "update_coeffs", None) is None or type(b).update_coeffs is InletOutlet.update_coeffs
            for b in p.bc.values()
        )
        for corr in range(self.nNonOrth + 1):
            if corr:
                self._phase("p_asm")
            hold_p_grad = (corr == 0 and getattr(self, "_reuse_grad", False)
                           and gp_prev is not None and p_val_stable
                           and getattr(p, "grad_held", None) is None)
            if hold_p_grad:
                p.grad_held = (gp_prev, None)
            try:
                pEqn = lap = ops.laplacian(rAtUf, p)
            finally:
                if hold_p_grad:
                    p.grad_held = None
            gp_prev = None
            if divHbyA is None:   # built after the first laplacian, where it is consumed: no live range over the assembly
                divHbyA = V[:, 0] * ops.surface_integrate(phiHbyA)          # == fvc::div(phiHbyA)
            if phid is None:
                add_source(pEqn, divHbyA)
            else:
                pEqn = self._transonic_p(phid, lap, divHbyA)
            self._p_ddt(pEqn)
            if self.pref is not None:             # setReference: source += diag * value, diag += diag in the cell
                M = getattr(pEqn, "M", pEqn)
                add_source(pEqn, M.diag * self.pref[1])
                M.diag = M.diag * self.pref[0]
            if self.matrix_hook is not None:  # e.g. drivaer/grade_pmatrix.py: the p system as handed to the solver
                self.matrix_hook("p", pEqn)
            self._phase("p_solve")
            r = pEqn.solve(self.case.solver_controls(name if corr == self.nNonOrth else "p"), symmetric=phid is None, elliptic=True)
            res.setdefault("p", r)
        self._phase("flux")
        self.phi = phiHbyA - lap.flux()
        if phid is not None:
            self.phi = self.phi + self._phid_flux(phid)
        self._relax_p(p0, pb0, alpha)
        gp, _ = ops.grad(p)
        p._last_grad = gp
        if u_comps is not None and hasattr(HbyA, "space"):
            U.internal = np.stack([HbyA[:, c] - rAtU * gp[:, c] if c in u_comps else 0.0 for c in range(3)], 1)
        else:
            U.internal[:] = HbyA - rAtU[:, None] * gp
            U.internal[:, ~m.solutionD] = 0.0
        U.correct_bc()

    def _p_ddt(self, pEqn):
        """The pressure equation's time derivative: none here, the compressible transient solver's psi ddt(p)."""

    def _turb_relax(self, names):
        return {n: self.case.relax(n) for n in names}

    def _relaxed_p(self):
        """The name p.relax() looks its factor up by."""
        return self.pressure

    def _before_relax_p(self):
        """(factor, cell values, patch values) of the solved pressure before its equation, for p.relax()."""
        p = self.p
        alpha = self.case.relax(self._relaxed_p(), "fields")
        p0 = p.internal.copy() if 0 < alpha < 1 else None
        return alpha, p0, {n: b.value.copy() for n, b in p.bc.items() if hasattr(b, "relax")} if p0 is not None else {}

    def _relax_p(self, p0, pb0, alpha):
        """p.relax(): the flux is the unrelaxed solution's, the momentum corrector's p is not."""
        if p0 is None:
            return
        p = self.p
        p.internal = p0 + alpha * (p.internal - p0)
        cur = {n: p.bc[n].value for n in pb0}
        p.correct_bc()
        for n, v in pb0.items():     # GeometricField::relax assigns the patch values too, without an evaluate
            p.bc[n].value = cur[n]
            p.bc[n].relax(v, alpha)
            p.bc[n].updated = False

    def _turb_kw(self):
        return {}

    def _scalars(self):
        """The transported scalars beside the turbulence model's (a compressible solver's energy)."""
        return ()

    def _properties(self, dtype):
        """The fluid's properties: the kinematic viscosity of constant/transportProperties."""
        nu = self.case.transport["nu"]
        self.nu = float(nu[-1]) if isinstance(nu, list) else float(nu)

    def _create_phi(self):
        return self.ops.flux(self.U.internal, fvc.boundary_values(self.U))

    def _flux(self, v, vb):
        """The flux of a velocity field (cell and patch values) through the faces."""
        return self.ops.flux(v, vb)

    def _phid(self, phiHbyA):
        """None: the pressure equation of an incompressible solver has no convection of p."""
        return None

    def _rAUf(self, rAU):
        """The face diffusivity of the pressure equation."""
        return self.ops.interp(rAU)

    def iterate(self):
        res = {}
        self._phase("mom")
        # --- momentum predictor (UEqn.H): div(phi,U) + turbulence->divDevSigma(U), relaxed, == -grad(p)
        UEqn = self.momentum(res)
        if getattr(self.U, "grad_held", None) is not None:
            self.U.grad_held = None
        UEqn.relax(self.case.relax("U"))
        if self.mrf is not None:                                           # + MRF.DDt(U) = Omega x U in the zones
            c, Ui = self.mrf_cor, self.U.internal
            UEqn.source -= c[0] * Ui[:, 0:1] + c[1] * Ui[:, 1:2] + c[2] * Ui[:, 2:3]
        self._constrain(UEqn)
        self.solve_momentum(UEqn, res)
        if self.mean_force is not None:
            UEqn._solved_offx = None
            self._correct_mean_force()
        # --- pressure correction (pEqn.H), SIMPLEC when consistent
        self.correct_pressure(UEqn, res)
        self._correct_mean_force()

        # --- turbulence
        if self.turb is not None:
            self._phase("turb_asm")
            res.update(self.turb.correct(self.phi, self._solve_turb))
        self.time += 1
        return res

    def _solve_turb(self, M, name):
        self._phase(f"turb_solve{self.turb.solves.index(name) + 1}")
        r = M.solve(self.case.solver_controls(name))
        self._phase("turb_asm")
        return r

    force_hook = None   # forces.coeff_hook: Cd/Cl of the incoming state in res (run_mesh --forces)
    phase_hook = None   # resident/ttfluid/resident/program.py build(phase=True): a marker at each SIMPLE phase boundary

    def _phase(self, name):
        if self.phase_hook is not None:
            self.phase_hook(name)

    def converged(self, res):
        rc = self.case.residual_control()
        for name, r in res.items():
            crit = _lookup(rc, name)
            if crit is not None and r > crit:
                return False
        return bool(rc)

    def run(self, max_iter=None, write=True, out=None):
        end = int(_scalar(self.case.control["endTime"])) if max_iter is None else max_iter
        t0 = time.perf_counter()
        history = []
        for _ in range(end):
            res = self.iterate()
            history.append(res)
            self.log(f"Time = {self.time} " + " ".join(f"{k}={v:.3e}" for k, v in res.items()))
            if self.converged(res):
                self.log(f"SIMPLE solution converged in {self.time} iterations")
                break
        wall = time.perf_counter() - t0
        if write:
            self.write(out or self.case.path)
        return history, wall

    def write(self, case):
        """The fields at self.time in the case's controlDict writeFormat (binary or ascii, OpenFOAM's default);
        binary fields are written on threads (raw bytes, no formatting)."""
        fmt = self.case.control.get("writeFormat", "ascii")
        binary = str(fmt[0] if isinstance(fmt, (list, tuple)) else fmt) == "binary"
        if not binary:
            for f in self.fields():
                f.write(case, self.time, f.name)
            return
        from concurrent.futures import ThreadPoolExecutor
        fields = self.fields()
        with ThreadPoolExecutor(len(fields)) as ex:
            for r in [ex.submit(f.write, case, self.time, f.name, True) for f in fields]:
                r.result()



def _div_with_grad(ops, phi, field, scheme, bounded):
    """Build ops.div(phi, field, scheme, bounded=bounded) and capture (grad, grad_b) when linearUpwind computes
    field's own grad scheme, so the caller can reuse it via field.grad_held without a second grad() pass."""
    captured = None
    lu_lim = getattr(ops, "lu_limit", {}).get(getattr(field, "name", None))
    if (getattr(field, "grad_held", None) is None and scheme in fvm.LINEAR_UPWIND and lu_lim is None
            and hasattr(ops, "e")):
        orig_grad = ops.grad
        def _cap(fld, limited=None, need_b=True):
            nonlocal captured
            res = orig_grad(fld, limited) if need_b else orig_grad(fld, limited, need_b=False)
            if fld is field and limited is None:
                captured = res
            return res
        ops.grad = _cap
        try:
            M = ops.div(phi, field, scheme, bounded=bounded)
        finally:
            ops.grad = orig_grad
        return M, captured
    return ops.div(phi, field, scheme, bounded=bounded), None


def _dev2T(g, dims=None):
    """dev2(T(g)) = T(g) - (2/3) tr(g) I."""
    if dims is not None and len(dims) < 3 and hasattr(g, "space"):
        t = (2.0 / 3.0) * sum(g[..., i, i] for i in dims)
        rows = []
        for i in range(3):
            if i in dims:
                rows.append(np.stack([
                    (g[..., i, i] - t) if j == i else (g[..., j, i] if j in dims else 0.0)
                    for j in range(3)
                ], axis=-1))
            else:
                rows.append(np.zeros(3, g.dtype))
        return np.stack(rows, axis=-2)
    t = (2.0 / 3.0) * (g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2])
    r0 = np.stack([g[..., 0, 0] - t, g[..., 1, 0], g[..., 2, 0]], axis=-1)
    r1 = np.stack([g[..., 0, 1], g[..., 1, 1] - t, g[..., 2, 1]], axis=-1)
    r2 = np.stack([g[..., 0, 2], g[..., 1, 2], g[..., 2, 2] - t], axis=-1)
    return np.stack([r0, r1, r2], axis=-2)

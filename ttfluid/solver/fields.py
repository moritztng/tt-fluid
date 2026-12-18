"""Volume fields with OpenFOAM boundary conditions.

A field is its cell values plus one boundary condition per non-empty patch. Each condition exposes the four
coefficient sets fvm needs (value/gradient x internal/boundary coefficients, as in fvPatchField) and evaluates its
patch values from the cell values.
"""
import re

import numpy as np

from .mesh import NO_BC


class BC:
    """Base: a patch field. `value` holds the current patch values, shape (nFaces,) or (nFaces, 3)."""
    fixes_value = False   # fixedValue-like (pressure needs no reference)
    assignable = True     # fvPatchField::assignable(): False -> constrainHbyA sets HbyA's patch value to U's
    coupled = False

    def __init__(self, field, patch, entry):
        self.field, self.patch, self.entry = field, patch, entry
        w = field.width
        shape = (patch.size,) if w == 1 else (patch.size, w)
        v = entry.get("value")
        self.value = np.broadcast_to(np.asarray(v, float), shape).copy() if v is not None else np.zeros(shape)

    def internal(self):
        return self.field.internal[self.patch.faceCells]

    def evaluate(self):
        pass

    def snGrad(self):
        return (self.value - self.internal()) * self._dc()

    def _dc(self):
        dc = self.patch.deltaCoeffs
        return dc if self.field.width == 1 else dc[:, None]

    def _ones(self, x):
        return np.full((self.patch.size,) if self.field.width == 1 else (self.patch.size, self.field.width), x, float)


class FixedValue(BC):
    fixes_value = True
    assignable = False

    def valueInternalCoeffs(self, w):
        return self._ones(0.0)

    def valueBoundaryCoeffs(self, w):
        return self.value.copy()

    def gradientInternalCoeffs(self):
        return -self._ones(1.0) * self._dc()

    def gradientBoundaryCoeffs(self):
        return self._dc() * self.value


class NoSlip(FixedValue):
    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.value[:] = 0.0


class UniformFixedValue(FixedValue):
    """uniformFixedValue with a constant Function1 (`uniformValue constant X` or `uniformValue X`): fixedValue X."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        u = entry["uniformValue"]
        t = [x for x in (u if isinstance(u, list) else [u]) if x not in ("(", ")")]
        if isinstance(t[0], str) and not _isnum(t[0]):
            if t[0] != "constant":
                raise NotImplementedError(f"uniformFixedValue {t[0]} on {patch.name}")
            t = t[1:]
        self.value[:] = np.asarray([float(str(x).strip("()")) for x in t], float).reshape(self.value.shape[1:])


def _isnum(x):
    try:
        float(str(x).strip("()"))
        return True
    except ValueError:
        return False


class LumpedMassWallTemperature(FixedValue):
    """lumpedMassWallTemperature: a wall of one heat capacity `mass Cp`. Once per time step its temperature moves by
    the heat the fluid conducts into it over deltaT (`advance`); within the step it is a fixed value. The wall keeps
    its rise over the start temperature and adds the steps to that: single precision resolves 3e-5 K at 300 K, more
    than a step moves a heavy wall."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        word = lambda k: entry[k][0] if isinstance(entry.get(k), list) else entry.get(k, "(no entry)")
        if word("kappaMethod") != "fluidThermo":
            raise NotImplementedError(f"lumpedMassWallTemperature on {patch.name}: kappaMethod {word('kappaMethod')} "
                                      "(implemented: fluidThermo)")
        num = lambda k: float(word(k))
        self.capacity = num("mass") * num("Cp")
        self.start, self.rise = self.value.copy(), np.zeros_like(self.value)

    def advance(self, kappa, deltaT):
        """updateCoeffs: Tp -= sum(kappa snGrad(T) |Sf|) deltaT / (mass Cp), kappa the patch's effective conductivity."""
        self.rise = self.rise - (kappa * self.snGrad() * self.patch.magSf).sum() * deltaT / self.capacity
        self.value = self.start + self.rise


class FixedGradient(BC):
    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        g = entry.get("gradient", 0.0)
        self.gradient = np.broadcast_to(np.asarray(g, float), self.value.shape).copy()
        if patch.faceCells is not None:
            self.evaluate()

    def evaluate(self):
        self.value = self.internal() + self.gradient / self._dc()

    def snGrad(self):
        return self.gradient.copy()

    def valueInternalCoeffs(self, w):
        return self._ones(1.0)

    def valueBoundaryCoeffs(self, w):
        return self.gradient / self._dc()

    def gradientInternalCoeffs(self):
        return self._ones(0.0)

    def gradientBoundaryCoeffs(self):
        return self.gradient.copy()


class FixedFluxPressure(FixedGradient):
    """fixedFluxPressure: a fixed gradient that the pressure equation sets so the patch flux equals the velocity
    condition's (constrainPressure -> set_flux_gradient). Until the first one the file's value and gradient stand;
    without both in the file the cell value and a zero gradient do."""

    def __init__(self, field, patch, entry):
        BC.__init__(self, field, patch, entry)
        g = entry.get("gradient")
        if g is None or entry.get("value") is None:
            g = 0.0
            if patch.faceCells is not None:
                self.value = self.internal().copy()
        self.gradient = np.broadcast_to(np.asarray(g, float), self.value.shape).copy()
        self.constrained = False

    def evaluate(self):
        if self.constrained:        # the file's value is not re-evaluated before the first pressure equation
            super().evaluate()

    def set_flux_gradient(self, phiHbyA, U, rAU, rho=1.0):
        """(phiHbyA - rho Sf . U) / (|Sf| rho rAU) on the patch: zero wherever the velocity condition fixes HbyA's
        value. rho: the patch density when phiHbyA is a mass flux."""
        self.constrained = True
        phiU = rho * (self.patch.Sf * U.bc[self.patch.name].value).sum(axis=1)
        self.gradient = (phiHbyA - phiU) / (self.patch.magSf * (rho * rAU[self.patch.faceCells]))

    def relax(self, prev, alpha):
        """GeometricField::relax assigns the patch value too: the file's value fades over the iterations."""
        self.value = prev + alpha * (self.value - prev)


class NormalFixedValue(FixedValue):
    """surfaceNormalFixedValue (`refValue`) and uniformNormalFixedValue (`uniformValue`, a constant): the value times
    the outward face normal. A `ramp` or a time-varying uniformValue changes the value every iteration and is refused."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        if "ramp" in entry:
            raise NotImplementedError(f"{entry['type']} with a ramp on {patch.name}")
        u = entry["refValue"] if "refValue" in entry else entry["uniformValue"]
        t = [x for x in (u if isinstance(u, (list, tuple)) else np.ravel(u))]
        if isinstance(t[0], str) and not _isnum(t[0]):
            if t[0] != "constant":
                raise NotImplementedError(f"{entry['type']} {t[0]} on {patch.name}")
            t = t[1:]
        if patch.nf is not None:
            self.value = np.asarray(t, float).reshape(-1, 1) * patch.nf


class ZeroGradient(FixedGradient):
    pass


class Calculated(BC):
    """Values set by whoever owns the field (nut); never used to build a matrix."""
    def valueInternalCoeffs(self, w):
        raise TypeError(f"calculated patch {self.patch.name} of {self.field.name} cannot build a matrix")

    valueBoundaryCoeffs = gradientInternalCoeffs = gradientBoundaryCoeffs = valueInternalCoeffs


def symmetry_normal(patch):
    """The normal a slip or symmetry condition reflects in: the face normals, and on a symmetryPlane patch the one
    normal of the plane (symmetryPlanePolyPatch::n, the normalised sum of the face area vectors). A merged run of
    symmetryPlane patches keeps each member's own plane."""
    if patch.nf is None:
        return None
    if patch.type != "symmetryPlane":
        return patch.nf
    parts = patch.parts or [patch]
    n = [q.Sf.sum(axis=0) for q in parts]
    return np.concatenate([np.broadcast_to(v / np.linalg.norm(v), (q.size, 3)) for v, q in zip(n, parts)])


def symmetry_grad(patch, T):
    """The gradient tensor of a vector at a symmetry or symmetryPlane patch, before gaussGrad corrects its normal
    part. OpenFOAM gives every field a constraint patch field on a constraint patch, also the calculated field
    grad(U): the patch value is (T + R T R) / 2 with R = I - 2 n n, T the cell's gradient. Other patches: T."""
    if patch.type not in ("symmetry", "symmetryPlane"):
        return T
    n = symmetry_normal(patch).astype(patch.nf.dtype)
    nT = n[:, 0, None] * T[:, 0, :] + n[:, 1, None] * T[:, 1, :] + n[:, 2, None] * T[:, 2, :]
    Tn = T[:, :, 0] * n[:, 0, None] + T[:, :, 1] * n[:, 1, None] + T[:, :, 2] * n[:, 2, None]
    nTn = nT[:, 0] * n[:, 0] + nT[:, 1] * n[:, 1] + nT[:, 2] * n[:, 2]
    return (T - n[:, :, None] * nT[:, None, :] - Tn[:, :, None] * n[:, None, :]
            + (2.0 * nTn)[:, None, None] * (n[:, :, None] * n[:, None, :]))


class SlipVector(BC):
    """slip on a vector (basicSymmetry through transformFvPatchField): the patch keeps the tangential part of the
    cell value, snGrad = (transform(I - 2 n n, U_i) - U_i) deltaCoeffs / 2 = -n (n . U_i) deltaCoeffs, and the matrix
    takes the normal part implicitly through snGradTransformDiag = |n| per component. Not assignable
    (slipFvPatchField::assignable() is false), so constrainHbyA gives HbyA the slip value: no flux through it."""

    assignable = False

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.n = symmetry_normal(patch)
        self.diag = None if self.n is None else np.abs(self.n)
        if self.n is not None and patch.faceCells is not None:
            self.evaluate()

    def _normal(self):
        iF = self.internal()
        return self.n * (iF * self.n).sum(axis=1)[:, None]

    def evaluate(self):
        self.value = self.internal() - self._normal()

    def snGrad(self):
        return -self._normal() * self._dc()

    def valueInternalCoeffs(self, w):
        return 1.0 - self.diag

    def valueBoundaryCoeffs(self, w):
        return self.value - (1.0 - self.diag) * self.internal()

    def gradientInternalCoeffs(self):
        return -self._dc() * self.diag

    def gradientBoundaryCoeffs(self):
        return self.snGrad() + self._dc() * self.diag * self.internal()


def slip(field, patch, entry):
    """slip: zeroGradient for a scalar (basicSymmetryFvPatchScalarField), the transform condition for a vector."""
    return ZeroGradient(field, patch, entry) if field.width == 1 else SlipVector(field, patch, entry)


def _inflow(bc):
    """1 on the faces of bc's patch where the flux enters, 0 elsewhere (OpenFOAM's 1 - pos0(phi) = neg(phi)); the
    solver gives the field its flux (VolField.flux). Before there is one every face counts as outflow."""
    flux = getattr(bc.field, "flux", None)
    if flux is None:
        return None
    phip = flux(bc.patch.name)
    return np.where(phip < 0, 1.0, 0.0)


class InletOutlet(BC):
    """inletOutlet (mixedFvPatchField, refGradient 0): zeroGradient where the flux leaves, fixedValue inletValue where
    it enters. As in OpenFOAM the inflow fraction `w` (valueFraction = 1 - pos0(phi)) is stored state: it starts at
    zero and is refreshed from the current flux by update_coeffs() (when the field's matrix is built, see
    update_coeffs below, or where the solver asks, as kOmegaSST does for omega) and by an evaluate() that no update
    preceded. Anything between (grad(k) in the next iteration) sees the fraction of the last refresh."""
    fixes_value = True    # mixedFvPatchField::fixesValue(): ddtCorr's coupling is zero here, MULES counts the patch value

    fixes_value = True    # mixedFvPatchField::fixesValue()
    ref_key = "inletValue"

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        v = entry.get(self.ref_key)
        if v is None:
            raise ValueError(f"{entry.get('type')} patch {patch.name} of {field.name} has no {self.ref_key}")
        self.ref = np.broadcast_to(np.asarray(v, float), self.value.shape).copy()
        if entry.get("value") is None:
            self.value = self.ref.copy()
        self.w = np.zeros(patch.size)
        self.updated = False

    def _fraction(self):
        return _inflow(self)

    def update_coeffs(self):
        if not self.updated:
            w = self._fraction()
            if w is not None:
                self.w = w
            self.updated = True

    def _w(self):
        return self.w if self.field.width == 1 else self.w[:, None]

    def evaluate(self):
        if getattr(self.field, "flux", None) is None:
            return                      # construction: the value read from the file stands, as in OpenFOAM
        self.update_coeffs()
        w = self._w()
        self.value = w * self.ref + (1.0 - w) * self.internal()
        self.updated = False

    def snGrad(self):
        return self._w() * (self.ref - self.internal()) * self._dc()

    def valueInternalCoeffs(self, _):
        return 1.0 - self._w() + self._ones(0.0)

    def valueBoundaryCoeffs(self, _):
        return self._w() * self.ref

    def gradientInternalCoeffs(self):
        return -self._w() * self._dc() + self._ones(0.0)

    def gradientBoundaryCoeffs(self):
        return self._w() * self._dc() * self.ref

    def relax(self, prev, alpha):
        """GeometricField::relax assigns the patch value too (it matters once the fraction moved in between)."""
        self.value = prev + alpha * (self.value - prev)


class OutletPhaseMeanVelocity(InletOutlet):
    """outletPhaseMeanVelocity (mixed, refGradient 0): the patch velocity is the cell velocity scaled, or pushed along
    the normal, so that its mean over the phase `alpha` is Umean. One sum over the patch decides both the reference
    value and the fraction. The solver gives the field its phase (VolField.phase)."""
    assignable = False    # mixedFvPatchField's, which inletOutlet overrides and this condition does not

    def __init__(self, field, patch, entry):
        BC.__init__(self, field, patch, entry)
        self.Umean = float(entry["Umean"])
        self.ref, self.w, self.updated = np.zeros_like(self.value), np.zeros(patch.size), False

    def _fraction(self):
        # sums over the patch and selects, no branch: the device program traces this as it stands
        a = np.minimum(np.maximum(self.field.phase.bc[self.patch.name].value, 0.0), 1.0)
        Sf, mag, Uc = self.patch.Sf, self.patch.magSf, self.internal()
        mean = (a * (Sf[:, 0] * Uc[:, 0] + Sf[:, 1] * Uc[:, 1] + Sf[:, 2] * Uc[:, 2])).sum() / (a * mag).sum()
        over = mean >= self.Umean
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(over, 1.0 - self.Umean / mean, 1.0 - mean / self.Umean)
        push = 0.0 * a + np.where(over, 0.0, self.Umean + mean)
        self.ref = push[:, None] * (Sf / mag[:, None])
        return 0.0 * a + w


class VariableHeightFlowRate(InletOutlet):
    """variableHeightFlowRate (mixed, refGradient 0): zeroGradient where the flux leaves; where it enters, the cell
    value held as a fixed value, 0 below lowerBound and 1 above upperBound."""
    assignable = False    # mixedFvPatchField's operator= does nothing: the 0.5 relaxation of MULES leaves the patch

    def __init__(self, field, patch, entry):
        BC.__init__(self, field, patch, entry)
        self.lower, self.upper = float(entry["lowerBound"]), float(entry["upperBound"])
        self.ref, self.w, self.updated = np.zeros_like(self.value), np.zeros(patch.size), False

    def _fraction(self):
        flux = getattr(self.field, "flux", None)
        if flux is None:
            return None
        a = self.internal()
        w = np.where(flux(self.patch.name) < -1e-15, 1.0, 0.0)
        self.ref = w * np.where(a < self.lower, 0.0, np.where(a > self.upper, 1.0, a))
        return w


class Freestream(InletOutlet):
    """freestream: inletOutlet whose inflow value is freestreamValue. A freestreamBC entry is refused."""
    ref_key = "freestreamValue"

    def __init__(self, field, patch, entry):
        if "freestreamBC" in entry:
            raise NotImplementedError(f"freestream patch {patch.name} of {field.name}: freestreamBC")
        super().__init__(field, patch, entry)


def _toward(U, n):
    """U . n / |U| per face."""
    return (U * n).sum(axis=1) / np.sqrt((U * U).sum(axis=1))


class FreestreamVelocity(InletOutlet):
    """freestreamVelocity (mixed, refValue freestreamValue, refGradient 0): the fixed share is (1 - U.n / |U|) / 2 of
    the patch's own current value, so it moves continuously from fixed where the flow enters head-on to zeroGradient
    where it leaves along the normal. Stored and refreshed like inletOutlet's; it starts at 1."""
    ref_key = "freestreamValue"
    assignable = False    # mixedFvPatchField's; inletOutlet and freestream override it to true

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.w = np.ones(patch.size)

    def _fraction(self):
        return 0.5 - 0.5 * _toward(self.value, self.patch.nf)


class FreestreamPressure(InletOutlet):
    """freestreamPressure, subsonic form: the fixed share is (1 + U.n / |U|) / 2 of the velocity's patch value, the
    complement of freestreamVelocity's. supersonic is refused."""
    ref_key = "freestreamValue"

    def __init__(self, field, patch, entry):
        if str(entry.get("supersonic", "false")).lower() in ("true", "yes", "on", "1"):
            raise NotImplementedError(f"freestreamPressure patch {patch.name}: supersonic")
        super().__init__(field, patch, entry)

    def _fraction(self):
        U = getattr(self.field, "velocity", None)
        return None if U is None else 0.5 + 0.5 * _toward(U.bc[self.patch.name].value, self.patch.nf)


class WaveTransmissive(InletOutlet):
    """waveTransmissive (advectiveFvPatchField with waveTransmissiveFvPatchField's speed), Euler: a mixed condition
    with refGradient 0 that lets a pressure wave leave. With w = phi / (rho |Sf|) + sqrt(gamma / psi) on the patch,
    alpha = w deltaT deltaCoeffs and k = w deltaT / lInf: refValue = (old patch value + k fieldInf) / (1 + k) and the
    fixed share is (1 + k) / (1 + alpha + k); without lInf refValue is the old patch value and the share
    1 / (1 + alpha). The solver gives the field `wave(name) -> (rho, psi, deltaT)` on the patch and sets `old` at the
    start of a time step; phi is the field's flux, a mass flux."""
    ref_key = "value"
    assignable = False

    def __init__(self, field, patch, entry):
        for key, default in (("phi", "phi"), ("rho", "rho"), ("psi", "thermo:psi")):
            if entry.get(key, default) != default:
                raise NotImplementedError(f"waveTransmissive patch {patch.name} of {field.name}: {key} {entry[key]}")
        super().__init__(field, patch, entry)
        self.gamma, self.lInf = float(entry["gamma"]), float(entry.get("lInf", -1.0))
        self.inf = float(entry["fieldInf"]) if self.lInf > 0 else 0.0
        self.old = self.old00 = self.value.copy()
        self.backward = False      # the solver's: p's time scheme is backward (old00: the level before the old one)
        self.w = np.zeros(patch.size)

    def update_coeffs(self):
        if self.updated or getattr(self.field, "flux", None) is None:
            return
        wave = getattr(self.field, "wave", None)
        if wave is None:
            raise NotImplementedError(f"waveTransmissive patch {self.patch.name} of {self.field.name}: this solver "
                                      "has no time derivative for it")
        rho, psi, deltaT = wave(self.patch.name)
        w = self.field.flux(self.patch.name) / (rho * self.patch.magSf) + np.sqrt(self.gamma / psi)
        alpha = w * deltaT * self._dc()
        # advectiveFvPatchField: backward has its fixed-step weights from the first step on
        c, old = (1.5, 2.0 * self.old - 0.5 * self.old00) if self.backward else (1.0, self.old)
        k = w * deltaT / self.lInf if self.lInf > 0 else 0.0
        self.ref, self.w = (old + k * self.inf) / (c + k), (c + k) / (c + alpha + k)
        self.updated = True


class OutletInlet(InletOutlet):
    """outletInlet: fixedValue outletValue where the flux leaves, zeroGradient where it enters. A plain mixed
    condition otherwise: not assignable, and without a value in the file it starts from the cell value."""
    ref_key = "outletValue"
    assignable = False

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        if entry.get("value") is None and patch.faceCells is not None:
            self.value = self.internal().copy()

    def _fraction(self):
        w = _inflow(self)
        return None if w is None else 1.0 - w


class FlowRateInletVelocity(FixedValue):
    """flowRateInletVelocity with a constant rate and the uniform profile. volumetricFlowRate: U = -n Q / sum(|Sf|);
    the value of the file stands until OpenFOAM's first updateCoeffs (createPhi reads the file's value), so it is set
    when the momentum matrix is first built. massFlowRate: U = -n mdot / sum(rho |Sf|) with the density's patch
    value at every update (`rho`, set by a compressible solver; rhoInlet is OpenFOAM's fallback for a solver without
    a density field and is not used). A time-varying rate and extrapolateProfile are refused."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        self.mass = "massFlowRate" in entry
        rate = entry.get("massFlowRate" if self.mass else "volumetricFlowRate")
        q = [] if rate is None or isinstance(rate, dict) else [str(x) for x in rate] if isinstance(rate, (list, tuple)) else str(rate).split()
        if q[:1] == ["constant"]:
            q = q[1:]
        extrapolate = entry.get("extrapolateProfile", "false")
        extrapolate = str(extrapolate[0] if isinstance(extrapolate, (list, tuple)) else extrapolate)
        if len(q) != 1 or not _isnum(q[0]) or extrapolate in ("true", "yes", "on") or entry.get("rho", "rho") != "rho":
            key, v = ("extrapolateProfile", extrapolate) if extrapolate in ("true", "yes", "on") else \
                ("rho", entry.get("rho")) if entry.get("rho", "rho") != "rho" else \
                ("massFlowRate" if self.mass else "volumetricFlowRate",
                 "type " + " ".join(map(str, rate.get("type", ["(none)"]))) if isinstance(rate, dict) else " ".join(q))
            from .supported import Refused
            raise Refused(patch.name, [("0/U", f"{patch.name} {key}", str(v), "a constant volumetricFlowRate or "
                                        "massFlowRate (of the field rho) with the uniform profile")])
        self.target = None if patch.nf is None else -patch.nf * (float(q[0]) / patch.magSf.sum())
        self.rho = None           # massFlowRate: a function giving the density on this patch
        self.times = None         # and the operators' patch_times for this patch, both set by the solver
        self.updated = False

    def update_coeffs(self):
        if self.mass:
            if self.rho is None:
                raise NotImplementedError(f"flowRateInletVelocity patch {self.patch.name}: massFlowRate needs a "
                                          "compressible solver")
            m = self.patch.magSf
            self.value = self.times(self.target, m.sum() / (self.rho() * m).sum())
        elif not self.updated:
            self.value = self.target.copy()
            self.updated = True

    def evaluate(self):       # correctBoundaryConditions updates a patch not yet updated, here with the density of
        if self.mass and self.rho is not None:      # that moment (pcEqn.H has just taken the thermo's)
            self.update_coeffs()


WH_M, WH_A = (30269.0, 30307.0, 30323.0), (171.0, 172.0, 170.0)


def small_random_seed(shape, seed=0):
    """Start state of small_random: three integers in [1, m) per number, as floats."""
    rng = np.random.default_rng(seed)
    return [rng.integers(1, int(m), size=shape).astype(np.float64) for m in WH_M]


def small_random(state, big):
    """Uniform numbers in [0, 1) from integers that single precision holds exactly (Wichmann and Hill 1982: three
    generators x' = a x mod m, u = frac(x1 / m1 + x2 / m2 + x3 / m3), period 6.95e12). a x stays below 2^24, the
    quotient is rounded by adding and subtracting `big` (2^23 in single, 2^52 in double precision) and the
    remainder is put back into [0, m), so the state is the same integer on the CPU, the emulator and a chip and
    only add, multiply and where are used. Returns (u, new state)."""
    new, u = [], 0.0
    for x, m, a in zip(state, WH_M, WH_A):
        y = x * a
        q = (y * (1.0 / m) + big) - big
        r = y - q * m
        r = np.where(r < 0.0, r + m, r)
        r = np.where(r >= m, r - m, r)
        new.append(r)
        u = u + r * (1.0 / m)
    u = np.where(u >= 1.0, u - 1.0, u)
    u = np.where(u >= 1.0, u - 1.0, u)
    return u, new


class TurbulentInlet(FixedValue):
    """turbulentInlet: once per time index the patch value moves a fraction alpha towards the reference plus uniform
    noise, U = (1 - alpha) U + alpha (ref + rmsCorr (r - 0.5) fluctuationScale |ref|), rmsCorr =
    sqrt(12 (2 alpha - alpha^2)) / alpha. The noise is OpenFOAM's Random (seed 0): a 48-bit linear congruential
    generator from which every number in [0, 1) takes two 31-bit draws, three numbers a face in x, y, z order, so
    the patch values are OpenFOAM's own on one process. The first update is at time index 0 (`start`), before the
    first step. Vector fields only."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        if field.width != 3:
            raise NotImplementedError(f"turbulentInlet patch {patch.name} of {field.name}: vector fields only")
        ref = entry.get("referenceField")
        if ref is None:
            raise ValueError(f"turbulentInlet patch {patch.name} of {field.name} has no referenceField")
        self.ref = np.broadcast_to(np.asarray(ref, float), self.value.shape).copy()
        num = lambda v: [float(x) for x in (v if isinstance(v, (list, tuple, np.ndarray)) else str(v).split())
                         if _isnum(x) and str(x).strip("()")]
        self.scale = np.asarray(num(entry["fluctuationScale"])).reshape(3)
        self.alpha = num(entry.get("alpha", 0.1))[0]
        self.state = (int(num(entry.get("seed", 0))[0]) << 16) + 0x330E
        self.index = -1
        if entry.get("value") is None:
            self.value = self.ref.copy()

    def use_small_random(self, seed=0):
        """Draw from small_random instead of OpenFOAM's generator: the numbers a device can make. Other numbers
        than OpenFOAM's, the same distribution."""
        self.small = small_random_seed(self.value.shape, seed)

    def _random(self):
        if getattr(self, "small", None) is not None:
            x0 = self.small[0]     # the rounding constant goes with the state's own precision, CPU or traced
            single = np.dtype(x0.tr.dtype if hasattr(x0, "tr") else x0.dtype) == np.float32
            r, self.small = small_random(self.small, np.float32(2.0 ** 23) if single else 2.0 ** 52)
            return r
        x, out = self.state, np.empty(self.value.size)
        for i in range(out.size):
            x = (0x5DEECE66D * x + 0xB) & 0xFFFFFFFFFFFF
            lo = x >> 17
            x = (0x5DEECE66D * x + 0xB) & 0xFFFFFFFFFFFF
            out[i] = (lo + (x >> 17) * 2.0 ** 31) / 2.0 ** 62
        self.state = x
        return out.reshape(self.value.shape)

    def start(self):
        self.update_coeffs()

    def update_coeffs(self):
        index = getattr(self.field, "time_index", 0)
        if index == self.index:
            return
        self.index = index
        a = self.alpha
        rms = np.sqrt(12 * (2 * a - a * a)) / a
        mag = np.sqrt((self.ref ** 2).sum(1))[:, None]
        self.value = (1 - a) * self.value + a * (self.ref + rms * (self._random() - 0.5) * self.scale * mag)


class TotalPressure(FixedValue):
    """totalPressure, incompressible (psi none): p = p0 where the flux leaves and p0 - rho |U|^2 / 2 where it enters,
    U the velocity's patch value. The flux is the one the entry names (`phi`, default phi): interFoam's wave
    tutorials name rhoPhi, which the alpha equation writes once per outer corrector, so the inflow faces of such a
    patch stand through the pressure correctors while phi's move with each. rho is the density's patch value where
    the pressure is a dynamic one (the solver gives `density`), 1 for a kinematic pressure. A fixed value that
    OpenFOAM recomputes in updateCoeffs, so when the pressure matrix is built (update_coeffs below) or at an evaluate
    no update preceded; p.relax() relaxes the patch value with the cells (relax here)."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        if entry.get("psi", "none") != "none":
            raise NotImplementedError(f"totalPressure patch {patch.name}: psi {entry['psi']} (compressible form)")
        self.phi = entry.get("phi", "phi")
        if self.phi not in ("phi", "rhoPhi"):
            raise NotImplementedError(f"totalPressure patch {patch.name}: phi {self.phi} (phi or rhoPhi)")
        self.p0 = np.broadcast_to(np.asarray(entry["p0"], float), self.value.shape).copy()
        self.updated = False

    def update_coeffs(self):
        U = getattr(self.field, "velocity", None)
        if self.updated or U is None or getattr(self.field, "flux", None) is None:
            return
        named = getattr(self.field, "named_flux", {}).get(self.phi)
        w = _inflow(self) if named is None else np.where(named(self.patch.name) < 0, 1.0, 0.0)
        rho = getattr(self.field, "density", None)
        if rho is not None:
            w = w * rho(self.patch.name)
        Ub = U.bc[self.patch.name].value
        level = getattr(self.field, "patch_level", None)       # a solver holding the pressure less a level (interFoam's hRef)
        self.value = self.p0 + (0.0 if level is None else level(self.patch.name)) - 0.5 * w * (Ub[:, 0] ** 2 + Ub[:, 1] ** 2 + Ub[:, 2] ** 2)
        self.updated = True

    def evaluate(self):
        self.update_coeffs()
        self.updated = False

    def relax(self, prev, alpha):
        self.value = prev + alpha * (self.value - prev)


def update_coeffs(field):
    """fvMatrix's constructor: psi.boundaryFieldRef().updateCoeffs(). Called where an equation's first term is built."""
    for b in field.bc.values():
        u = getattr(b, "update_coeffs", None)
        if u is not None:
            u()


class PressureInletOutletVelocity(BC):
    """pressureInletOutletVelocity (directionMixedFvPatchField through transformFvPatchField, refValue 0, refGradient 0,
    valueFraction = neg(phi) (I - n n)): zeroGradient where the flux leaves; where it enters the tangential part is
    fixed to zero and the normal part is zeroGradient. The matrix takes the fixed part implicitly through
    snGradTransformDiag = sqrt(1 - n_i^2) per component. Its updateCoeffs ends in evaluate(), so the patch value is
    current from the first term of the momentum matrix on; before that (createPhi, turbulence->validate()) the value
    of the file stands, which a tutorial's 0/U gives as zero under a moving stream. A tangentialVelocity entry is
    refused."""
    fixes_value = True    # directionMixedFvPatchField::fixesValue(), though assignable: ddtCorr's coupling is zero here

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        if "tangentialVelocity" in entry:
            raise NotImplementedError(f"pressureInletOutletVelocity patch {patch.name}: tangentialVelocity")
        self.n = patch.nf
        self.sq = None if patch.nf is None else np.sqrt(np.abs(1.0 - patch.nf ** 2))

    def _w(self):
        w = _inflow(self)
        return None if w is None else w[:, None]

    def _tangential(self):
        iF = self.internal()
        return iF - self.n * (iF * self.n).sum(axis=1)[:, None]

    def evaluate(self):
        w = self._w()
        self.value = self.internal() if w is None else self.internal() - w * self._tangential()

    def update_coeffs(self):
        self.evaluate()

    def snGrad(self):
        w = self._w()
        return self._ones(0.0) if w is None else -w * self._tangential() * self._dc()

    def valueInternalCoeffs(self, _):
        w = self._w()
        return self._ones(1.0) if w is None else 1.0 - w * self.sq

    def valueBoundaryCoeffs(self, _):
        w = self._w()
        if w is None:
            return self.value - self.internal()
        return self.value - (1.0 - w * self.sq) * self.internal()

    def gradientInternalCoeffs(self):
        w = self._w()
        return self._ones(0.0) if w is None else -self._dc() * (w * self.sq)

    def gradientBoundaryCoeffs(self):
        w = self._w()
        return self._ones(0.0) if w is None else self.snGrad() + self._dc() * (w * self.sq) * self.internal()


class FixedMean(FixedValue):
    """fixedMean with meanValue 0: the cell values shifted so that their area average over the patch is the mean
    (fixedMeanFvPatchField::updateCoeffs, its additive branch). OpenFOAM recomputes it when the field's equation is
    built (update_coeffs, called by the first term of the pressure equation) and nowhere else."""

    def __init__(self, field, patch, entry):
        super().__init__(field, patch, entry)
        mean = np.unique(np.asarray(entry.get("meanValue", np.nan), float))
        if field.width != 1 or mean.size != 1 or abs(mean[0]) > 1e-15:
            raise NotImplementedError(f"fixedMean on patch {patch.name}: meanValue {entry.get('meanValue')!r}; "
                                      "only a scalar field with meanValue 0 is implemented")
        self.mean = float(mean[0])

    def update_coeffs(self):
        x, a = self.internal(), self.patch.magSf
        self.value = x + (self.mean - (a * x).sum() / a.sum())

    def relax(self, prev, alpha):
        self.value = prev + alpha * (self.value - prev)

REGISTRY = {
    "fixedMean": FixedMean,
    "slip": slip,
    "symmetry": slip,          # symmetryFvPatchField and slipFvPatchField are both basicSymmetryFvPatchField
    "symmetryPlane": slip,     # the same with the one normal of the plane (symmetry_normal)
    "inletOutlet": InletOutlet,
    "outletPhaseMeanVelocity": OutletPhaseMeanVelocity,
    "variableHeightFlowRate": VariableHeightFlowRate,
    "outletInlet": OutletInlet,
    "fixedFluxPressure": FixedFluxPressure,
    "freestream": Freestream,
    "freestreamVelocity": FreestreamVelocity,
    "freestreamPressure": FreestreamPressure,
    "waveTransmissive": WaveTransmissive,
    "pressureInletOutletVelocity": PressureInletOutletVelocity,
    "totalPressure": TotalPressure,
    "flowRateInletVelocity": FlowRateInletVelocity,
    "turbulentInlet": TurbulentInlet,
    "surfaceNormalFixedValue": NormalFixedValue,
    "uniformNormalFixedValue": NormalFixedValue,
    "fixedValue": FixedValue,
    "uniformFixedValue": UniformFixedValue,
    "lumpedMassWallTemperature": LumpedMassWallTemperature,
    "noSlip": NoSlip,
    "movingWallVelocity": FixedValue,   # on a mesh that does not move: the value of the file
    "zeroGradient": ZeroGradient,
    "fixedGradient": FixedGradient,
    "calculated": Calculated,
    "extrapolatedCalculated": Calculated,
    # wall-function conditions whose matrix role is a plain one; their physics lives in the turbulence model
    "kqRWallFunction": ZeroGradient,
}


# patch types whose polyPatch adds its own type to inGroups (polyPatch.C constraintType -> addGroup; wallPolyPatch.C
# adds "wall")
_SELF_GROUP = {"wall", "empty", "symmetry", "symmetryPlane", "wedge", "cyclic", "cyclicAMI", "cyclicACMI",
               "cyclicSlip", "processor", "processorCyclic", "nonuniformTransformCyclic", "overset"}
_REGEX_CHARS = re.compile(r"[.*+?()|\[\]{}^$\\]")


def _groups(p):
    g = p.dict.get("inGroups")
    if isinstance(g, str):
        g = [g]
    names = [t for t in (g or []) if t not in "()" and not t.isdigit()]
    names = [n.split("(", 1)[-1].rstrip(")") for n in names if n.split("(", 1)[-1].rstrip(")")]
    if p.type in _SELF_GROUP and p.type not in names:
        names.append(p.type)
    return names


def _entry_key(entries, p):
    """Which boundaryField entry a patch takes, GeometricBoundaryField::readField (src/OpenFOAM/fields/
    GeometricFields/GeometricField/GeometricBoundaryField.C): 1. a literal key equal to the patch name; 2. a literal
    key naming one of the patch's groups, the last such key in the dictionary winning; 3. dict.findDict(name):
    an exact key, then the regex keys ("side.*") last-declared first (dictionarySearch.C csearch). Quoted keys are
    regex (keyType), so they never match in steps 1-2."""
    patterns = getattr(entries, "patterns", None)
    if patterns is None:      # a plain dict: treat keys with regex characters as the quoted ones
        patterns = [k for k in entries if _REGEX_CHARS.search(k)]
    literal = [k for k in entries if k not in patterns]
    if p.name in literal:
        return p.name
    groups = _groups(p)
    for k in reversed(literal):
        if k in groups:
            return k
    if p.name in entries:
        return p.name
    for k in reversed(patterns):
        if re.fullmatch(k, p.name):
            return k
    raise KeyError(f"no boundaryField entry for patch {p.name} (groups {groups})")


def _entry(entries, p, width=1):
    if p.parts:      # a merged run: the members' common entry, their values concatenated face by face
        es = [_entry(entries, q, width) for q in p.parts]
        e = dict(es[0])
        for key in ("value", "gradient"):
            if e.get(key) is not None and not isinstance(e[key], str):
                e[key] = np.concatenate([np.broadcast_to(np.asarray(x[key], float),
                                                         (q.size,) if width == 1 else (q.size, width))
                                         for x, q in zip(es, p.parts)])
        return e
    return entries[_entry_key(entries, p)]


def _canon(e):
    return tuple(sorted((k, repr(v)) for k, v in e.items() if k not in ("value", "gradient") or isinstance(v, str)))


def group_runs(mesh, entries):
    """Runs of consecutive non-empty patches of one type whose entries agree in every field except their values:
    [(names, new name)], for Mesh.merge_patches. `entries`: one boundaryField dict per field."""
    runs, cur = [], None
    for p in mesh.patches:
        sig = None if p.type in ("empty", "cyclic", "processor") else \
            (p.type,) + tuple(_canon(_entry(e, p)) for e in entries)
        if sig is not None and cur is not None and cur[0] == sig:
            cur[1].append(p.name)
        else:
            cur = (sig, [p.name])
            runs.append(cur)
    return [(names, f"{names[0]}+{len(names) - 1}") for sig, names in runs if sig is not None and len(names) > 1]


class VolField:
    grad_held = None   # (gradient, patch gradients) that stands in for grad(field) while set: fvSolution's `cache`

    def __init__(self, name, mesh, internal, entries, dims=None, cls=None, registry=None):
        self.name, self.mesh = name, mesh
        self.internal = np.asarray(internal, float)
        self.width = 1 if self.internal.ndim == 1 else self.internal.shape[1]
        self.dims, self.cls = dims, cls or ("volScalarField" if self.width == 1 else "volVectorField")
        reg = dict(REGISTRY, **(registry or {}))
        self.bc = {}
        for p in mesh.patches:
            if p.type in NO_BC:
                continue
            e = _entry(entries, p, self.width)
            if e["type"] not in reg:        # a condition tt-fluid does not have: refused by file, patch and type
                from .supported import Refused
                raise Refused(name, [(f"0/{name}", f"{p.name} type", e["type"], "the patch field types of fields.REGISTRY")])
            self.bc[p.name] = reg[e["type"]](self, p, e)
        self.entries = entries

    @classmethod
    def read(cls, mesh, path, registry=None):
        from . import foamio
        d = foamio.read_field(path)
        n = mesh.nCells
        internal = d["internal"]
        if np.ndim(internal) == 0 or (d["width"] > 1 and np.ndim(internal) == 1):
            internal = np.broadcast_to(np.asarray(internal, float), (n,) if d["width"] == 1 else (n, d["width"])).copy()
        entries = foamio.FoamDict()
        entries.patterns = list(getattr(d["boundary"], "patterns", []))
        for k, e in d["boundary"].items():
            e = dict(e)
            for key, v in e.items():   # $internalField macro
                if isinstance(v, str) and v == "$internalField":
                    e[key] = d["internal"]
            entries[k] = e
        return cls(path.name if hasattr(path, "name") else str(path), mesh, internal, entries,
                   dims=d["dimensions"], cls=d["cls"], registry=registry)

    def correct_bc(self):
        for b in self.bc.values():
            b.evaluate()

    def boundary_items(self):
        return self.bc.items()

    def write(self, case, time, name=None, binary=False):
        from . import foamio
        boundary = {}
        for p in self.mesh.patches:
            if p.type in NO_BC:
                boundary[p.name] = {"type": p.type}
                continue
            b = self.bc[p.name]
            e = {"type": _entry(self.entries, p, self.width)["type"]}
            for k, v in _entry(self.entries, p, self.width).items():
                uniform = isinstance(v, np.ndarray) and (v.ndim == 0 or (self.width > 1 and v.shape == (self.width,)))
                if k not in ("type", "value") and not isinstance(v, dict) and (uniform or not isinstance(v, np.ndarray)):
                    e[k] = v    # inletValue uniform (0 0 0) and the like; per-face arrays are rewritten below
            if hasattr(b, "gradient") and not isinstance(b, ZeroGradient):
                e["gradient"] = b.gradient
            if not isinstance(b, ZeroGradient) or isinstance(b, InletOutlet):     # OpenFOAM requires inletOutlet's value
                e["value"] = b.value
            off = 0
            for n, k in self.mesh.merged.get(p.name, [(p.name, p.size)]):     # a merged run is written per patch
                boundary[n] = {a: (v[off:off + k] if isinstance(v, np.ndarray) and len(v) == p.size else v)
                               for a, v in e.items()}
                off += k
        n = name or self.name
        foamio.write_field(f"{case}/{time}/{n}", n, self.cls, self.dims or [0] * 7, self.internal, boundary,
                           location=str(time), binary=binary)

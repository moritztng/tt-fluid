"""interFoam against OpenFOAM v2412 on the damBreak tutorial, every linear solve to 1e-14, on the face backend and on
the cell-centric one (fp64): single time steps from rest and from OpenFOAM's own state at t = 0.2 s, and the arms that
must fail."""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import inter
from ttfluid.solver.inter import InterFoam
from ttfluid.solver.ops import EllOps
from ttfluid.solver.pimple import open_case

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
BAR = 1e-9


def maxrel(x, ref):
    return np.abs(x - ref).max() / np.abs(ref).max()


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "damBreak_v2412.npz")


def _case(tmp_path, deltaT, state=None):
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    shutil.copy(DATA / "fvSolution.damBreak.tight", case / "system" / "fvSolution")
    ctl = case / "system" / "controlDict"
    s = re.sub(r"adjustTimeStep\s+yes", "adjustTimeStep no", ctl.read_text())
    ctl.write_text(re.sub(r"deltaT\s+\S+;", f"deltaT {deltaT};", s, count=1))
    for f in (state.iterdir() if state else ()):
        shutil.copy(f, case / "0" / f.name)
    return case


def _phi(s):
    """The flux on the internal faces in face order, whichever backend holds it."""
    if s.ops.name == "face":
        return s.phi.i
    e = s.ops.e
    own = e.internal & (e.side > 0)
    out = np.empty(s.mesh.nInternalFaces)
    out[e.face[own]] = s.phi[own]
    return out


def _errors(s, ref, times):
    for t in times:
        s.step()
        yield {"alpha": maxrel(s.alpha.internal, ref[f"{t}/alpha.water"]), "U": maxrel(s.U.internal, ref[f"{t}/U"]),
               "p_rgh": maxrel(s.p_rgh.internal, ref[f"{t}/p_rgh"]), "phi": maxrel(_phi(s), ref[f"{t}/phi"])}


BACKENDS = pytest.mark.parametrize("ops", ["face", "ell"])


@BACKENDS
def test_steps_from_rest(tmp_path, ref, ops):
    s = InterFoam(_case(tmp_path, 0.001), log=lambda *a: None, backend=ops)
    for e in _errors(s, ref, ("0.001", "0.002", "0.003")):
        assert max(e.values()) < BAR, e


@BACKENDS
def test_steps_from_openfoam_state(tmp_path, ref, ops):
    """From t = 0.2 s the front is moving along the floor: the limiter, the compression flux, surface tension and the
    open top are all active."""
    s = InterFoam(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), log=lambda *a: None, backend=ops)
    for e in _errors(s, ref, ("0.2005", "0.201", "0.2015")):
        assert max(e.values()) < BAR, e
        assert -1e-6 <= s.alpha.internal.min() and s.alpha.internal.max() <= 1 + 1e-6


@BACKENDS
@pytest.mark.parametrize("arm", ["compress", "limit", "sigma", "top"])
def test_arms_fail(tmp_path, ref, arm, monkeypatch, ops):
    """Without the compression flux, without the limiter, without surface tension, and with the open top's velocity
    condition not counted as value-fixing, the same step is off by orders more than the bar."""
    if arm == "top":
        from ttfluid.solver.fields import PressureInletOutletVelocity
        monkeypatch.setattr(PressureInletOutletVelocity, "fixes_value", False)
    s = InterFoam(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), log=lambda *a: None, backend=ops)
    if arm == "sigma":
        s.sigma = 0.0
    elif arm != "top":
        setattr(s, arm, False)
    e = next(_errors(s, ref, ("0.2005",)))
    assert max(e.values()) > 1e3 * BAR, e
    if arm == "limit":      # the unlimited flux leaves [0, 1] in one step
        assert s.alpha.internal.min() < -1e-6 or s.alpha.internal.max() > 1 + 1e-6


def _predictor_on(case):
    f = case / "system" / "fvSolution"
    f.write_text(re.sub(r"\n    U\n", '\n    "(U|UFinal)"\n', f.read_text().replace("momentumPredictor   no", "momentumPredictor   yes")))
    return case


@BACKENDS
def test_momentum_predictor(tmp_path, ref, ops):
    """momentumPredictor yes against OpenFOAM run the same way; with the predictor skipped it must fail."""
    case = _predictor_on(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"))
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    assert s.momentumPredictor
    for e in _errors(s, ref, ("mp/0.2005", "mp/0.201", "mp/0.2015")):
        assert max(e.values()) < BAR, e
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    s.momentumPredictor = False
    assert next(_errors(s, ref, ("mp/0.2005",)))["U"] > 1e-5


def test_adjustable_run_to_openfoam_state(tmp_path):
    """The tutorial's own time stepping (maxCo 1, maxAlphaCo 1, steps fitted to the write time) from rest to
    t = 0.2 s lands on OpenFOAM's state: the front has reached the obstacle."""
    from ttfluid.solver.foamio import read_field
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    shutil.copy(DATA / "fvSolution.damBreak.tight", case / "system" / "fvSolution")
    ctl = case / "system" / "controlDict"
    ctl.write_text(re.sub(r"writeInterval\s+\S+;", "writeInterval 0.2;", ctl.read_text()))
    s = InterFoam(case, log=lambda *a: None)
    s.run(end=0.2)
    assert s.time == 78 and abs(s.t - 0.2) < 1e-12
    for f in (s.alpha, s.U, s.p_rgh):
        want = np.asarray(read_field(DATA / "damBreak_t0.2" / f.name)["internal"], float)
        assert maxrel(f.internal, want) < 1e-7, f.name


def test_cell_centric_limiter_is_the_face_limiter(tmp_path, monkeypatch):
    """mules_limit_ell (gather + per-slot arithmetic + row sum, the device form) gives the lambda of the face loop
    on every face, from both of its sides, in steps where the limiter cuts fluxes."""
    s = InterFoam(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), log=lambda *a: None)
    m, eo, face = s.mesh, EllOps(s.mesh), inter.mules_limit
    e = eo.e
    seen = {"cut": 0, "worst": 0.0, "calls": 0}

    def slots(surf, bkeys):
        g = np.concatenate([np.broadcast_to(surf.b[k], (m.patch[k].size,)) for k in bkeys])
        f = np.where(e.face >= 0, e.face, 0)
        return np.where(e.internal, e.side * surf.i[f], np.where(e.boundary, g[np.where(e.face < 0, -1 - e.face, 0)], 0.0))

    def both(mesh, rDeltaT, psi, phi_b, corr, n_iter):
        lam = face(mesh, rDeltaT, psi, phi_b, corr, n_iter)
        keys = [p.name for p in m.patches if p.name in psi.bc]
        got = inter.mules_limit_ell(eo, rDeltaT, psi.internal, {k: psi.bc[k].value for k in keys},
                                    {k: psi.bc[k].fixes_value for k in keys}, slots(inter.Surf(0.0 * corr.i, phi_b), keys),
                                    slots(corr, keys), n_iter)
        want = np.where(e.internal, lam.i[np.where(e.face >= 0, e.face, 0)], slots(inter.Surf(0.0 * lam.i, lam.b), keys))
        seen["worst"] = max(seen["worst"], np.abs(np.where(e.mask, got - want, 0.0)).max())
        seen["cut"] += int((lam.i < 0.999).sum())
        seen["calls"] += 1
        return lam

    monkeypatch.setattr(inter, "mules_limit", both)
    for _ in range(3):
        s.step()
    assert seen["calls"] == 6 and seen["cut"] > 20, seen
    assert seen["worst"] < 1e-12, seen


def test_alpha_equation_on_the_cell_centric_backend(tmp_path):
    """One alpha equation (predictor, two MULES correctors, curvature) on the ell backend against the face backend,
    from OpenFOAM's state at t = 0.2 s; with the compression flux off on one side the two must part."""
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    f, e, broken = (InterFoam(case, log=lambda *a: None, backend=o) for o in ("face", "ell", "ell"))
    broken.compress = False
    fa, ea, _ = (s.alpha_step(1.0 / s.deltaT) for s in (f, e, broken))
    assert maxrel(e.alpha.internal, f.alpha.internal) < 1e-12 and maxrel(e.K, f.K) < 1e-6
    m = f.mesh
    assert all(np.abs(e.ops.patch_flux(ea, p.name) - fa.b[p.name]).max() < 1e-14 for p in m.patches if p.name in fa.b)
    assert maxrel(broken.alpha.internal, f.alpha.internal) > 1e-4


@pytest.mark.parametrize("arm", [None, "compress", "limit", "predictor"])
def test_device_program_on_the_emulator(tmp_path, ref, arm):
    """The traced program in fp32 on the emulator of the chip (16 cores), two time steps from OpenFOAM's state at
    t = 0.2 s against OpenFOAM in fp64, solves to 1e-7. Without the compression flux or the limiter it must fail.
    "predictor" is the same check with momentumPredictor yes, against OpenFOAM run that way."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    if arm == "predictor":
        _predictor_on(case)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    key, on = ("mp/0.201/", True) if arm == "predictor" else ("0.201/", arm is None)
    if not on:
        setattr(s, arm, False)
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    err = {n: maxrel(np.asarray(st[n], float).reshape(ref[key + n].shape), ref[key + n])
           for n in ("alpha.water", "U", "p_rgh")}
    print(arm, err)
    a = np.asarray(st["alpha.water"], float)
    if on:
        assert err["alpha.water"] < 5e-5 and err["U"] < 2e-3 and err["p_rgh"] < 1e-3, err
        assert -1e-6 <= a.min() and a.max() <= 1 + 1e-6
        # those errors are the 1e-7 solves: the fp64 solver at the same tolerance sits much closer to the fp32 program
        d = InterFoam(case, log=lambda *a: None, backend="ell")
        d.step(), d.step()
        fp32 = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal)
                for x in (d.alpha, d.U, d.p_rgh)}
        print(fp32)
        assert fp32["alpha.water"] < 3e-6 and fp32["U"] < 3e-5 and fp32["p_rgh"] < 3e-5, fp32
    else:
        assert err["alpha.water"] > 1e-2, err


SCHEMES, SOLUTION = "system/fvSchemes", "system/fvSolution"
REFUSED = {     # one edit to the shipped case -> the entry InterFoam must refuse it by, and the census verdict
    "alpha scheme": (SCHEMES, r"Gauss vanLeer", "Gauss MUSCL", "divSchemes div(phi,alpha)", "Gauss MUSCL"),
    "compression scheme": (SCHEMES, r"div\(phirb,alpha\) Gauss linear", "div(phirb,alpha) Gauss upwind",
                           "divSchemes div(phirb,alpha)", "Gauss upwind"),
    "momentum scheme": (SCHEMES, r"linearUpwind grad\(U\)", "limitedLinearV 1", "divSchemes div(rhoPhi,U)", "Gauss limitedLinearV 1"),
    "laplacian": (SCHEMES, r"Gauss linear corrected", "Gauss linear uncorrected", "laplacianSchemes default", "Gauss linear uncorrected"),
    "snGrad": (SCHEMES, r"default(\s+)corrected", r"default\1uncorrected", "snGradSchemes default", "uncorrected"),
    "grad": (SCHEMES, r"default(\s+)Gauss linear;", r"default\1cellLimited Gauss linear 1;", "gradSchemes default", "cellLimited Gauss linear 1"),
    "interpolation": (SCHEMES, r"default(\s+)linear;", r"default\1cubic;", "interpolationSchemes default", "cubic"),
    "ddt": (SCHEMES, r"default(\s+)Euler", r"default\1CrankNicolson 0.9", "ddtSchemes default", "CrankNicolson 0.9"),
    "sub-cycles": (SOLUTION, r"nAlphaSubCycles\s+1", "nAlphaSubCycles 2", "solvers alpha nAlphaSubCycles", "2"),
    "explicit MULES": (SOLUTION, r"MULESCorr\s+yes", "MULESCorr no", "solvers alpha MULESCorr", "no"),
    "outer correctors": (SOLUTION, r"nOuterCorrectors\s+1", "nOuterCorrectors 2", "PIMPLE nOuterCorrectors", "2"),
    "non-orthogonal correctors": (SOLUTION, r"nNonOrthogonalCorrectors\s+0", "nNonOrthogonalCorrectors 1",
                                  "PIMPLE nNonOrthogonalCorrectors", "1"),
    "phase model": ("constant/transportProperties", r"transportModel(\s+)Newtonian", r"transportModel\1CrossPowerLaw",
                    "water transportModel", "CrossPowerLaw"),
}


@pytest.mark.parametrize("what", REFUSED)
def test_what_is_not_implemented_is_refused_by_name(tmp_path, what):
    """interFoam reads nothing past: a scheme or switch it does not implement refuses the case naming file, key and
    value, and the case checker gives the same entry as its verdict."""
    from ttfluid.solver.supported import Refused
    from ttfluid.tools import tutorial_census as tc
    file, pattern, repl, key, value = REFUSED[what]
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    text, n = re.subn(pattern, repl, (case / file).read_text(), count=1)
    assert n == 1
    (case / file).write_text(text)
    with pytest.raises(Refused) as e:
        open_case(case)
    assert [x[:3] for x in e.value.entries] == [(file, key, value)]
    assert tc.census(case)["unsupported"] == [f"scheme: {key} {value}"]


def test_the_case_checker_passes_the_shipped_case():
    from ttfluid.tools import tutorial_census as tc
    r = tc.census(ROOT / "cases" / "damBreak")
    assert r["solver"] == "interFoam" and r["unsupported"] == [] and r["verdict"] == "PASS"


LTS = """    maxCo 1;
    maxAlphaCo 0.5;
    rDeltaTSmoothingCoeff 0.05;
    rDeltaTDampingCoeff 0.5;
    nAlphaSpreadIter 0;
    nAlphaSweepIter 0;
    maxDeltaT 1;
"""


def _lts_case(tmp_path, pimple=LTS):
    """damBreak from OpenFOAM's t = 0.2 s state under `ddtSchemes default localEuler`."""
    case = _case(tmp_path, 1, DATA / "damBreak_t0.2")
    f = case / "system" / "fvSchemes"
    f.write_text(re.sub(r"(ddtSchemes\s*\{\s*default\s+)Euler", r"\1localEuler", f.read_text()))
    f = case / "system" / "fvSolution"
    f.write_text(re.sub(r"(PIMPLE\s*\{)", r"\1\n" + pimple, f.read_text()))
    return case


@BACKENDS
def test_local_time_stepping(tmp_path, ops):
    """Three localEuler steps against OpenFOAM v2412 (the same case, 1e-14 solves). With OpenFOAM's own time-step
    field the fields agree to the bar, and the field `time_scale` builds is OpenFOAM's (the outlet case below has a
    state on which the smoothing's 1 % threshold shows). Without the smoothing it is not that field."""
    ref = np.load(DATA / "damBreak_lts_v2412.npz")
    quiet = lambda *a: None
    s = InterFoam(_lts_case(tmp_path), log=quiet, backend=ops)
    off = s.time_scale() / ref["1.2/rDeltaT"] - 1.0
    assert np.abs(off).max() < 1e-12 and s.smooth_sweeps > 10
    s.smoothing = False
    assert np.abs(s.time_scale() / ref["1.2/rDeltaT"] - 1.0).max() > 0.5
    own = s.time_scale
    for t in ("1.2", "2.2", "3.2"):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        s.step()
        for f in s.fields():
            assert maxrel(f.internal, ref[f"{t}/{f.name}"]) < BAR, (t, f.name)
    s.time_scale = own          # from the third step on the field may fall by at most half a step
    assert (s.time_scale() >= 0.5 * ref["3.2/rDeltaT"]).all()


@pytest.mark.parametrize("ops", ["face", "ell"])
@pytest.mark.parametrize("arm", [None, "flux as built"])
def test_a_start_without_a_flux_file_corrects_the_flux(tmp_path, monkeypatch, ops, arm):
    """A start directory without phi, as a tutorial's 0: the flux is built from U and is not solenoidal, and
    interFoam's initCorrectPhi projects it (pcorr) before the first step. Three localEuler steps against OpenFOAM
    v2412 started the same way; on the flux as built the bar is missed and alpha leaves [0, 1] by 1e-3."""
    ref = np.load(DATA / "damBreak_lts_nophi_v2412.npz")
    case = _lts_case(tmp_path)
    (case / "0" / "phi").unlink()
    if arm:
        monkeypatch.setattr(InterFoam, "correct_phi", False)
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    worst = 0.0
    for t in ("1.2", "2.2", "3.2"):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        s.step()
        worst = max(worst, *(maxrel(f.internal, ref[f"{t}/{f.name}"]) for f in s.fields()))
    over = s.alpha.internal.max() - 1.0
    assert (worst < BAR and over < 1e-6) if arm is None else (worst > 100 * BAR and over > 1e-4), (worst, over)


def _hull_switches(tmp_path):
    """The localEuler case with DTCHull's other switches: alphaApplyPrevCorr, ten limiter iterations, hRef 0.1 m."""
    case = _lts_case(tmp_path)
    f = case / "system" / "fvSolution"
    text, n = re.subn(r"MULESCorr\s+yes;", "MULESCorr yes;\n alphaApplyPrevCorr yes;", f.read_text())
    text, m = re.subn(r"nLimiterIter\s+\d+;", "nLimiterIter 10;", text)
    assert n == 1 and m == 1
    f.write_text(text)
    (case / "constant" / "hRef").write_text((case / "constant" / "g").read_text().replace("(0 -9.81 0)", "0.1")
                                            .replace("[0 1 -2 0 0 0 0]", "[0 1 0 0 0 0 0]"))
    return case


@pytest.mark.parametrize("arm", [None, "previous correction", "hRef", "limiter iterations"])
def test_previous_correction_and_reference_height(tmp_path, arm):
    """Three steps with the last step's flux correction applied first and p_rgh measured from hRef, against OpenFOAM
    v2412; each piece left out misses the bar."""
    ref = np.load(DATA / "damBreak_lts_prev_v2412.npz")
    case = _hull_switches(tmp_path)
    if arm == "hRef":
        (case / "constant" / "hRef").unlink()
    s = InterFoam(case, log=lambda *a: None, backend="ell")
    if arm == "previous correction":
        s.prev_corr = False
    if arm == "limiter iterations":
        s.nLimiterIter = 3
    worst = 0.0
    for t in ("1.2", "2.2", "3.2"):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        s.step()
        worst = max(worst, *(maxrel(f.internal, ref[f"{t}/{f.name}"]) for f in s.fields()))
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


def _sst_case(tmp_path):
    """_hull_switches with k-omega SST on the mixture: rough-wall functions on the three walls (Ks 1e-3, 1e-4 and
    1e-2 m), linearUpwind on a cellLimited gradient for k and omega as DTCHull names them."""
    case = _hull_switches(tmp_path)
    for f in (DATA / "damBreak_sst").iterdir():
        shutil.copy(f, case / "0" / f.name)
    edits = {"constant/turbulenceProperties": [(r"simulationType\s+laminar;", "simulationType RAS;\nRAS { RASModel kOmegaSST; }")],
             "system/fvSchemes": [(r"(gradSchemes\s*\{[^}]*)\}", r"\1    limitedGrad cellLimited Gauss linear 1;\n}"),
                                  (r"(divSchemes\s*\{)", r"\1\n    div(phi,k) Gauss linearUpwind limitedGrad;"
                                                           r"\n    div(phi,omega) Gauss linearUpwind limitedGrad;"),
                                  (r"\Z", "\nwallDist\n{\n    method meshWave;\n}\n")],
             "system/fvSolution": [(r"\n    U\n", '\n    "(U|k|omega).*"\n')]}
    for file, subs in edits.items():
        text = (case / file).read_text()
        for pattern, repl in subs:
            text, n = re.subn(pattern, repl, text, count=1)
            assert n == 1, (file, pattern)
        (case / file).write_text(text)
    return case


@pytest.mark.parametrize("arm", [None, "laminar stress", "smooth walls"])
def test_k_omega_sst_on_the_mixture(tmp_path, arm):
    """interFoam with k-omega SST, three localEuler steps against OpenFOAM v2412: the model runs on the volume flux
    with the mixture's viscosity as a field and only the momentum stress carries the density. Without the eddy
    viscosity in the momentum equation, or with the wall roughness dropped, the bar is missed."""
    ref = np.load(DATA / "damBreak_lts_sst_v2412.npz")
    s = InterFoam(_sst_case(tmp_path), log=lambda *a: None, backend="ell")
    assert [f.name for f in s.fields()] == ["U", "p_rgh", "alpha.water", "k", "omega", "nut"]
    if arm == "smooth walls":
        for b in s.turb.nut.bc.values():
            b.Ks = 0.0 * getattr(b, "Ks", 0.0)
    worst = 0.0
    for t in ("1.2", "2.2", "3.2"):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        if arm == "laminar stress":
            s.turb.nut.internal[:] = 0.0
        s.step()
        worst = max(worst, *(maxrel(f.internal, ref[f"{t}/{f.name}"]) for f in s.fields()))
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


def _outlet_case(tmp_path):
    """_sst_case as a through flow with DTCHull's conditions: rightWall an inlet of air, leftWall the outlet
    (outletPhaseMeanVelocity, variableHeightFlowRate, zeroGradient p_rgh), lowerWall movingWallVelocity; air of
    density 3 so that totalPressure's density shows."""
    case = _sst_case(tmp_path)
    blk = lambda name, body: (name + r"\s*\{[^}]*\}", name + " { " + body + " }")
    edits = {
        "constant/polyMesh/boundary": [(side + r"(\s*\{\s*type\s+)wall;\s*inGroups\s+1\(wall\);", side + r"\1patch;")
                                       for side in ("leftWall", "rightWall")],
        "0/U": [blk("rightWall", "type fixedValue; value uniform (-0.3 0 0);"),
                blk("leftWall", "type outletPhaseMeanVelocity; alpha alpha.water; Umean 0.3; value uniform (-0.3 0 0);"),
                blk("lowerWall", "type movingWallVelocity; value uniform (0 0 0);")],
        "0/alpha.water": [blk("rightWall", "type fixedValue; value uniform 0;"),
                          blk("leftWall", "type variableHeightFlowRate; lowerBound 0; upperBound 1; value uniform 0;")],
        "0/p_rgh": [blk("leftWall", "type zeroGradient;")],
        "0/k": [blk("rightWall", "type fixedValue; value uniform 1e-3;"),
                blk("leftWall", "type inletOutlet; inletValue uniform 1e-3; value uniform 1e-3;")],
        "0/omega": [blk("rightWall", "type fixedValue; value uniform 5;"),
                    blk("leftWall", "type inletOutlet; inletValue uniform 5; value uniform 5;")],
        "0/nut": [blk(side, "type calculated; value uniform 0;") for side in ("leftWall", "rightWall")],
        "constant/transportProperties": [(r"(air\s*\{[^}]*rho\s+)1;", r"\g<1>3;")]}
    for file, subs in edits.items():
        text = (case / file).read_text()
        for pattern, repl in subs:
            text, n = re.subn(pattern, repl, text, count=1)
            assert n == 1, (file, pattern)
        (case / file).write_text(text)
    return case


@pytest.mark.parametrize("arm", [None, "total pressure without the density", "assignable outlet velocity",
                                 "relaxed outlet alpha"])
def test_phase_mean_outlet_and_variable_height_inflow(tmp_path, arm):
    """DTCHull's outlet on a through flow, three localEuler steps against OpenFOAM v2412. The bar is missed when
    totalPressure drops the mixture's density, when HbyA is extrapolated to the outlet as on an inletOutlet patch
    (mixedFvPatchField is not assignable), or when the alpha patch follows MULES's 0.5 relaxation of the cells."""
    ref = np.load(DATA / "damBreak_lts_outlet_v2412.npz")
    s = InterFoam(_outlet_case(tmp_path), log=lambda *a: None, backend="ell")
    if arm == "total pressure without the density":
        s.p_rgh.density = None
    elif arm == "assignable outlet velocity":
        s.U.bc["leftWall"].assignable = True
    elif arm == "relaxed outlet alpha":
        s.alpha.bc["leftWall"].assignable = True
    worst = 0.0
    for t in ("1.2", "2.2", "3.2"):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        s.step()
        worst = max(worst, *(maxrel(f.internal, ref[f"{t}/{f.name}"]) for f in s.fields()))
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


def _stream_case(tmp_path, cache=False):
    """The through flow as a tutorial starts it: a uniform stream, no phi file, 0/U giving the
    pressureInletOutletVelocity top the value zero."""
    case = _outlet_case(tmp_path)
    (case / "0" / "phi").unlink()
    text, n = re.subn(r"internalField\s+nonuniform List<vector>\s*\d+\s*\(.*?\n\)\s*;", "internalField uniform (-0.3 0 0);",
                      (case / "0" / "U").read_text(), count=1, flags=re.S)
    text, m = re.subn(r"(atmosphere\s*\{\s*type\s+pressureInletOutletVelocity;\s*)value\s+nonuniform List<vector>\s*\d+"
                      r"\s*\(.*?\n\)\s*;", r"\1value uniform (0 0 0);", text, count=1, flags=re.S)
    assert n == 1 and m == 1
    (case / "0" / "U").write_text(text)
    if cache:
        with open(case / "system" / "fvSolution", "a") as f:
            f.write("\ncache\n{\n    grad(U);\n}\n")
    return case


def _stream_start(tmp_path, ref, arm=lambda s: None, cache=False):
    """The worst field difference of two localEuler steps from the tutorial start of `_stream_case` against OpenFOAM
    v2412's `ref`."""
    ref = np.load(DATA / ref)
    s = InterFoam(_stream_case(tmp_path, cache), log=lambda *a: None, backend="ell")
    arm(s)
    worst = 0.0
    for t in ("1.2", "2.2"):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        s.step()
        worst = max(worst, *(maxrel(f.internal, ref[f"{t}/{f.name}"]) for f in s.fields()))
    return worst


@pytest.mark.parametrize("arm", [None, "start value kept"])
def test_stream_under_the_atmosphere_from_a_tutorial_start(tmp_path, arm):
    """OpenFOAM v2412 uses the start value of the top patch in createPhi and turbulence->validate() and replaces it
    when the momentum matrix is built. With the start value kept through the first momentum matrix the bar is
    missed."""
    kept = (lambda s: setattr(s.U.bc["atmosphere"], "update_coeffs", lambda: None)) if arm else (lambda s: None)
    worst = _stream_start(tmp_path, "damBreak_lts_stream_v2412.npz", kept)
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


@pytest.mark.parametrize("arm", [None, "gradient made anew"])
def test_cached_gradient_of_a_tutorial_start(tmp_path, arm):
    """The same start with `cache { grad(U); }` in fvSolution (DTCHull has it): OpenFOAM's first momentum matrix
    reads the gradient validate() made, start value on the top patch and all, because a matrix updates the patches
    without telling the cache. With the gradient made anew at that matrix the bar is missed."""
    anew = (lambda s: setattr(s, "hold_grad", lambda: None)) if arm else (lambda s: None)
    worst = _stream_start(tmp_path, "damBreak_lts_stream_cache_v2412.npz", anew, cache=True)
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


@pytest.mark.parametrize("arm", [None, "gradient made anew"])
def test_device_program_holds_the_cached_gradient(tmp_path, arm):
    """The cached start of `test_cached_gradient_of_a_tutorial_start` as a device program: two steps in fp32 on the
    emulator against the fp64 host at 1e-7 solves. A host that makes the gradient anew is another program."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    case = _stream_case(tmp_path, cache=True)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = InterFoam(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    d = InterFoam(case, log=lambda *a: None, backend="ell")
    if arm:
        d.hold_grad = lambda: None
    d.step(), d.step()
    err = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal) for x in d.fields()}
    assert (max(err.values()) < 5e-4) if arm is None else (max(err.values()) > 5e-3), err


@pytest.mark.parametrize("arm", [None, "two smoothing sweeps"])
def test_device_program_of_the_hull_stand_in_on_the_emulator(tmp_path, arm):
    """Everything DTCHull asks of the program at once (localEuler with its smoothing as a loop, k-omega SST on
    the mixture, rough walls, the phase-mean outlet): two steps in fp32 on the emulator of the chip against the fp64
    host solver at the same 1e-7 solves. With two sweeps instead of enough the time-scale field is another one."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    case = _outlet_case(tmp_path)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = InterFoam(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    if arm:
        s.n_smooth = 2
    s.case.control["functions"] = {"forces": {"patches": ["(", "lowerWall", ")"]}}
    s.step_hook = s.force_hook()
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    hist = me.run()
    st = me.state()
    d = InterFoam(case, log=lambda *a: None, backend="ell")
    d.step(), d.step()
    if arm is None:      # the wall force of the last step rides in the history
        F = d.forces(["lowerWall"])
        last = hist[-1]
        assert abs(last["Fpx"] / F["Fp"][0] - 1) < 5e-4 and abs(last["Fvx"] / F["Fv"][0] - 1) < 5e-3, (last, F)
    assert d.smooth_sweeps > 2      # the program's own loop ran them all; the arm stops at two
    err = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal) for x in d.fields()}
    print(arm, err)
    assert (max(err.values()) < 5e-4) if arm is None else (max(err.values()) > 5e-3), err


@pytest.mark.parametrize("tol", [0.01, 0.0])
def test_time_scale_smoothing_stops_where_openfoams_wave_does(tmp_path, monkeypatch, tol):
    """The time-scale field of the through flow's first step against OpenFOAM's. fvc::smooth raises a cell only when
    a neighbour's value is more than 1 % above what the cell has (FaceCellWave's propagation tolerance); sweeps
    with that threshold give OpenFOAM's field, the fixed point without it lies above."""
    from functools import partial
    from ttfluid.solver import inter
    monkeypatch.setattr(inter, "smooth", partial(inter.smooth, tol=tol))
    ref = np.load(DATA / "damBreak_lts_outlet_v2412.npz")
    s = InterFoam(_outlet_case(tmp_path), log=lambda *a: None, backend="ell")
    off = np.abs(s.time_scale() / ref["1.2/rDeltaT"] - 1.0).max()
    assert (off < 1e-12) if tol else (off > 1e-4), off


@pytest.mark.parametrize("arm", [None, "p_rgh for p", "laminar stress"])
def test_forces_on_a_wall_of_the_two_phase_flow(tmp_path, arm):
    """OpenFOAM's forces function object on lowerWall of the through flow (total, pressure, viscous per step in the
    reference's `force`): p = p_rgh + rho gh and the stress of the mixture with the eddy viscosity. Either left out
    misses the bar."""
    ref = np.load(DATA / "damBreak_lts_outlet_v2412.npz")
    s = InterFoam(_outlet_case(tmp_path), log=lambda *a: None, backend="ell")
    worst = 0.0
    s.case.control["functions"] = {"forces": {"patches": ["(", "lowerWall", ")"]}}
    s.step_hook = s.force_hook()
    for i, t in enumerate(("1.2", "2.2", "3.2")):
        s.time_scale = lambda t=t: (setattr(s, "rDeltaT", ref[f"{t}/rDeltaT"]), s.rDeltaT)[1]
        s.step()
        if arm == "p_rgh for p":
            s.g = 0.0 * s.g
        elif arm == "laminar stress":
            s.turb.nut.bc["lowerWall"].value[:] = 0.0
        F = s.forces(["lowerWall"], (0.1, 0.0, 0.2))
        if arm is None:      # the per-step sums the device program carries are the same forces
            h = s.step_hook()
            assert maxrel(np.array([h["Fpx"], h["Fpy"], h["Fpz"]]), F["Fp"]) < 1e-12
            assert maxrel(np.array([h["Fvx"], h["Fvy"], h["Fvz"]]), F["Fv"]) < 1e-12
        want = ref["force"][i]
        worst = max(worst, maxrel(F["Fp"], want[3:6]), maxrel(F["Fv"], want[6:9]), maxrel(F["Fp"] + F["Fv"], want[:3]))
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


def test_two_phase_transport_and_other_models_are_refused(tmp_path):
    from ttfluid.solver.supported import Refused
    case = _sst_case(tmp_path)
    f = case / "constant" / "turbulenceProperties"
    text = f.read_text()
    for sub, model in ((("simulationType RAS", "simulationType twoPhaseTransport"), "twoPhaseTransport"),
                       (("kOmegaSST", "kEpsilon"), "kEpsilon")):
        f.write_text(text.replace(*sub))
        with pytest.raises(Refused, match=f"turbulence model {model}"):
            open_case(case)


def test_local_time_stepping_with_alpha_spreading_and_a_moving_mesh_are_refused(tmp_path):
    from ttfluid.solver.supported import Refused
    with pytest.raises(Refused, match="nAlphaSpreadIter 1") as e:      # OpenFOAM's defaults: 1 spread, 5 sweeps
        open_case(_lts_case(tmp_path, pimple=""))
    assert [x[1] for x in e.value.entries] == ["PIMPLE nAlphaSpreadIter", "PIMPLE nAlphaSweepIter"]
    case = _case(tmp_path / "moving", 0.001)
    open_case(case, log=lambda *a: None)
    (case / "constant" / "dynamicMeshDict").write_text("FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\n")
    with pytest.raises(NotImplementedError, match="moving mesh"):
        open_case(case)


@pytest.mark.parametrize("tol", [0.01, 0.0])
def test_literal_wave_is_openfoams_time_scale(tmp_path, tol):
    """fvc::smooth replayed face by face (`smooth_wave`, the host reference of the sweeps): OpenFOAM's field of the
    through flow's first step. On DTCHull's own mesh it is serial OpenFOAM's in every cell (4e-16) where the sweeps
    end up to 1.4 % away. Without the propagation tolerance it is another field."""
    from ttfluid.solver import inter
    ref = np.load(DATA / "damBreak_lts_outlet_v2412.npz")
    s = InterFoam(_outlet_case(tmp_path), log=lambda *a: None, backend="ell")
    s.smoothing = False
    raw = s.time_scale()
    off = np.abs(inter.smooth_wave(s.mesh, raw, s.smoothing_coeff, tol) / ref["1.2/rDeltaT"] - 1.0).max()
    assert (off < 1e-12) if tol else (off > 1e-4), off

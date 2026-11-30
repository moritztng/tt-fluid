"""interFoam against OpenFOAM v2412 on the damBreak tutorial, every linear solve to 1e-14, on the face backend and on
the cell-centric one (fp64): single time steps from rest and from OpenFOAM's own state at t = 0.2 s, and the arms that
must fail."""
import re
import tarfile
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import inter
from ttfluid.solver.fields import ZeroGradient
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


@BACKENDS
def test_alpha_final_entry(tmp_path, ref, ops):
    """The predictor of the final outer corrector solves by alpha.waterFinal (fvMatrix::solve reads <name>Final there).
    With alpha.water capped at one sweep and the Final entry tight, OpenFOAM v2412 writes the same fields as the tight
    run (checked bit for bit), so the reference is that run's; with the Final entry removed the same step must fail."""
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    f = case / "system" / "fvSolution"
    text = f.read_text()
    block = re.search(r'"alpha\.water\.\*"\s*\{[^}]*\}', text).group(0)
    split = (block.replace('"alpha.water.*"', "alpha.water").replace("maxIter 20000", "maxIter 1") + "\n    "
             + block.replace('"alpha.water.*"', "alpha.waterFinal"))
    f.write_text(text.replace(block, split))
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    for e in _errors(s, ref, ("0.2005", "0.201", "0.2015")):
        assert max(e.values()) < BAR, e
    f.write_text(text.replace(block, block.replace('"alpha.water.*"', "alpha.water").replace("maxIter 20000", "maxIter 1")))
    e = next(_errors(InterFoam(case, log=lambda *a: None, backend=ops), ref, ("0.2005",)))
    assert max(e.values()) > 1e3 * BAR, e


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


# fvSolution's entries: (reference, MULESCorr, nAlphaSubCycles, nOuterCorrectors), each run by OpenFOAM from the
# t = 0.2 s state
ALPHA = {"explicit MULES": ("ex", "no", 1, 1), "two sub-cycles": ("sub2", "yes", 2, 1),
         "explicit MULES in three sub-cycles": ("exsub3", "no", 3, 1), "three outer correctors": ("out3", "yes", 1, 3),
         "explicit MULES in three sub-cycles, three outer correctors": ("out3ex", "no", 3, 3)}


@pytest.fixture(scope="module")
def alpha_ref():
    return np.load(DATA / "damBreak_alpha_v2412.npz")


def _alpha_entries(case, corr, sub, outer=1):
    f = case / "system" / "fvSolution"
    text, n = re.subn(r"MULESCorr\s+yes", f"MULESCorr {corr}", f.read_text())
    text, m = re.subn(r"nAlphaSubCycles\s+1", f"nAlphaSubCycles {sub}", text)
    text, k = re.subn(r"nOuterCorrectors\s+1", f"nOuterCorrectors {outer}", text)
    assert n == m == k == 1
    f.write_text(text)
    return case


@BACKENDS
@pytest.mark.parametrize("what", ALPHA)
def test_alpha_entries(tmp_path, alpha_ref, what, ops):
    """MULESCorr no (MULES::explicitSolve), nAlphaSubCycles and nOuterCorrectors above 1 against OpenFOAM run with
    the same entries; read as MULESCorr yes, as one sub-cycle or as one outer corrector the same step is off by orders
    more than the bar."""
    name, corr, sub, outer = ALPHA[what]
    s = InterFoam(_alpha_entries(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), corr, sub, outer),
                  log=lambda *a: None, backend=ops)
    assert (s.MULESCorr, s.nAlphaSubCycles, s.nOuter) == (corr == "yes", sub, outer)
    times = [k.split("/")[1] for k in alpha_ref if k.startswith(name + "/") and k.endswith("/U")]
    for e in _errors(s, alpha_ref, [f"{name}/{t}" for t in times]):
        assert max(e.values()) < BAR, e
    for arm in ({"MULESCorr": True}, {"nAlphaSubCycles": 1}, {"nOuter": 1}):
        s = InterFoam(s.case.path, log=lambda *a: None, backend=ops)
        if all(getattr(s, k) == v for k, v in arm.items()):
            continue
        for k, v in arm.items():
            setattr(s, k, v)
        e = next(_errors(s, alpha_ref, (f"{name}/0.2005",)))
        assert max(e.values()) > 1e3 * BAR, (arm, e)


# damBreak with its points sheared (x + 0.3 y: every face 16.7 degrees non-orthogonal), run by OpenFOAM from its own
# t = 0.2 s state on that mesh: (reference, the correction of every laplacian and snGrad, nNonOrthogonalCorrectors)
DIV = {"vanLeerV": ("vlv", "div(rhoPhi,U)", "Gauss vanLeerV"), "limitedLinear 0.2": ("ll", "div(rhoPhi,U)", "Gauss limitedLinear 0.2"),
       "phirb vanLeer": ("pvl", "div(phirb,alpha)", "Gauss vanLeer"),
       "phirb interfaceCompression": ("pic", "div(phirb,alpha)", "Gauss interfaceCompression")}


def _div_entry(case, key, scheme):
    f = case / "system" / "fvSchemes"
    text, n = re.subn(re.escape(key) + r"\s+[^;]+;", f"{key} {scheme};", f.read_text())
    assert n == 1
    f.write_text(text)
    return case


@BACKENDS
@pytest.mark.parametrize("what", DIV)
def test_convection_entries(tmp_path, what, ops):
    """vanLeerV and limitedLinear on div(rhoPhi,U), vanLeer and interfaceCompression on div(phirb,alpha) against
    OpenFOAM run with the same entry; read as the tutorial's scheme (linearUpwind, linear) the step is off."""
    ref = np.load(DATA / "damBreak_div_v2412.npz")
    name, key, scheme = DIV[what]
    case = _div_entry(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), key, scheme)
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    for e in _errors(s, ref, (f"{name}/0.2005", f"{name}/0.201")):
        assert max(e.values()) < BAR, e
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    if key == "div(phirb,alpha)":
        assert s.alphar is not None
        s.alphar = None
    else:
        s.case.div_scheme = lambda key: (False, "linearUpwind")
    e = next(_errors(s, ref, (f"{name}/0.2005",)))
    assert max(e.values()) > 1e3 * BAR, e


@pytest.mark.parametrize("what,arm", [("vanLeerV", False), ("phirb interfaceCompression", False),
                                      ("phirb interfaceCompression", True)])
def test_convection_entries_on_the_emulator(tmp_path, what, arm):
    """The same entries in the traced program, fp32 on the emulator, two steps against the fp64 solver at the same
    1e-7 solves; built with the compression flux read as linear it must fail."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    _, key, scheme = DIV[what]
    case = _div_entry(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), key, scheme)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    if arm:
        s.alphar = None
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st, d = me.state(), InterFoam(case, log=lambda *a: None, backend="ell")
    d.step(), d.step()
    err = [maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal) for x in (d.alpha, d.U, d.p_rgh)]
    assert all(e < bar for e, bar in zip(err, (3e-6, 3e-5, 3e-5))) != arm, err


SKEW = {"corrected": ("nc", "corrected", 0), "orthogonal": ("no", "orthogonal", 0), "uncorrected": ("nu", "uncorrected", 0),
        "limited": ("nl", "limited corrected 0.33", 0), "one non-orthogonal corrector": ("nc1", "corrected", 1),
        "limited, two non-orthogonal correctors": ("nl2", "limited corrected 0.33", 2)}


def _skew_case(tmp_path, sn, n):
    case = _case(tmp_path, 0.0005, DATA / "damBreakSkew_t0.2")
    f = case / "constant" / "polyMesh" / "points"
    head, body = f.read_text().split("\n(\n", 1)
    shear = lambda m: "({!r} {!r} {!r})".format(float(m[1]) + 0.3 * float(m[2]), float(m[2]), float(m[3]))
    f.write_text(head + "\n(\n" + re.sub(r"\((\S+) (\S+) (\S+)\)", shear, body))
    f = case / "system" / "fvSchemes"
    text, k = re.subn(r"default(\s+)(Gauss linear )?corrected;", rf"default\1\g<2>{sn};", f.read_text())
    assert k == 2
    f.write_text(text)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("nNonOrthogonalCorrectors 0", f"nNonOrthogonalCorrectors {n}"))
    return case


@BACKENDS
@pytest.mark.parametrize("what", SKEW)
def test_non_orthogonal_entries(tmp_path, what, ops):
    """orthogonal, uncorrected and limited laplacians and snGrads and nNonOrthogonalCorrectors on a non-orthogonal
    mesh against OpenFOAM run with the same entries; read as corrected, or without the correctors, the step is off."""
    ref = np.load(DATA / "damBreakSkew_v2412.npz")
    name, sn, n = SKEW[what]
    s = InterFoam(_skew_case(tmp_path, sn, n), log=lambda *a: None, backend=ops)
    assert s.nNonOrth == n
    times = [k.split("/")[1] for k in ref if k.startswith(name + "/") and k.endswith("/U")]
    for e in _errors(s, ref, [f"{name}/{t}" for t in times]):
        assert max(e.values()) < BAR, e
    if what != "corrected":
        s = InterFoam(s.case.path, log=lambda *a: None, backend=ops)
        if n:
            s.nNonOrth = 0
        else:
            s.ops.lap_limit.clear(), s.ops.sn_limit.clear()
        e = next(_errors(s, ref, (f"{name}/0.2005",)))
        assert max(e.values()) > 1e3 * BAR, e


@pytest.mark.parametrize("what,arm", [("orthogonal", False), ("orthogonal", True),
                                      ("limited, two non-orthogonal correctors", False)])
def test_non_orthogonal_entries_on_the_emulator(tmp_path, what, arm):
    """The same entries in the traced program, fp32 on the emulator, two steps on the sheared mesh against the fp64
    solver at the same 1e-7 solves. Built with the laplacians read as corrected it must fail."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    _, sn, n = SKEW[what]
    case = _skew_case(tmp_path, sn, n)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    if arm:
        s.ops.lap_limit.clear(), s.ops.sn_limit.clear()
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st, d = me.state(), InterFoam(case, log=lambda *a: None, backend="ell")
    d.step(), d.step()
    err = [maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal) for x in (d.alpha, d.U, d.p_rgh)]
    ok = all(e < bar for e, bar in zip(err, (3e-6, 3e-5, 3e-5)))
    assert ok != arm, err


@pytest.mark.parametrize("control", ["adjustable", "adjustableRunTime"])
def test_adjustable_run_to_openfoam_state(tmp_path, control):
    """The tutorial's own time stepping (maxCo 1, maxAlphaCo 1, steps fitted to the write time) from rest to
    t = 0.2 s lands on OpenFOAM's state: the front has reached the obstacle. OpenFOAM reads both spellings of the
    write control as the same."""
    from ttfluid.solver.foamio import read_field
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    shutil.copy(DATA / "fvSolution.damBreak.tight", case / "system" / "fvSolution")
    ctl = case / "system" / "controlDict"
    text = re.sub(r"writeInterval\s+\S+;", "writeInterval 0.2;", ctl.read_text())
    ctl.write_text(re.sub(r"writeControl\s+\S+;", f"writeControl {control};", text))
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
    fa, ea, _ = (s.alpha_step(1.0 / s.deltaT, s.alpha.internal.copy()) for s in (f, e, broken))
    assert maxrel(e.alpha.internal, f.alpha.internal) < 1e-12 and maxrel(e.K, f.K) < 1e-6
    m = f.mesh
    assert all(np.abs(e.ops.patch_flux(ea, p.name) - fa.b[p.name]).max() < 1e-14 for p in m.patches if p.name in fa.b)
    assert maxrel(broken.alpha.internal, f.alpha.internal) > 1e-4


@pytest.mark.parametrize("arm", [None, "compress", "limit", "predictor", "explicit", "explicit read as corrected"])
def test_device_program_on_the_emulator(tmp_path, ref, alpha_ref, arm):
    """The traced program in fp32 on the emulator of the chip (16 cores), two time steps from OpenFOAM's state at
    t = 0.2 s against OpenFOAM in fp64, solves to 1e-7. Without the compression flux or the limiter it must fail.
    "predictor" is the same check with momentumPredictor yes, against OpenFOAM run that way; "explicit" the one with
    MULESCorr no and three alpha sub-cycles, which must fail when the program is built with MULESCorr yes."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    if arm == "predictor":
        _predictor_on(case)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    explicit = arm is not None and arm.startswith("explicit")
    if explicit:
        _alpha_entries(case, "no", 3)
        ref = {k[7:]: v for k, v in alpha_ref.items() if k.startswith("exsub3/")}
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    key, on = ("mp/0.201/", True) if arm == "predictor" else ("0.201/", arm in (None, "explicit"))
    if explicit and not on:
        s.MULESCorr = True
    elif not on:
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
        assert -(3e-6 if explicit else 1e-6) <= a.min() and a.max() <= 1 + 1e-6     # OpenFOAM's explicit minimum: -1.8e-6
        # those errors are the 1e-7 solves: the fp64 solver at the same tolerance sits much closer to the fp32 program
        d = InterFoam(case, log=lambda *a: None, backend="ell")
        d.step(), d.step()
        fp32 = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal)
                for x in (d.alpha, d.U, d.p_rgh)}
        print(fp32)
        assert fp32["alpha.water"] < 3e-6 and fp32["U"] < 3e-5 and fp32["p_rgh"] < 3e-5, fp32
    else:
        assert err["alpha.water"] > (1e-3 if explicit else 1e-2), err


SCHEMES, SOLUTION = "system/fvSchemes", "system/fvSolution"
CONTACT = {"explicit MULES in two sub-cycles": ("ca", "no", 2), "semi-implicit MULES": ("cai", "yes", 1)}


def _contact_case(tmp_path, corr, sub):
    """damBreak at t = 0.2 s with its three walls turned into 45 degree contact-angle walls."""
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    f = case / "0" / "alpha.water"
    text, n = re.subn(r"type\s+zeroGradient;", "type constantAlphaContactAngle; theta0 45; limit gradient; value uniform 0;",
                      f.read_text())
    assert n == 3
    f.write_text(text)
    if (corr, sub) != ("yes", 1):
        _alpha_entries(case, corr, sub)
    return case


class _NoAngle(ZeroGradient):
    """The failing arm: the contact-angle wall read as the zeroGradient wall it replaces."""

    def turn(self, g, deltaN):
        return g


@BACKENDS
@pytest.mark.parametrize("what", CONTACT)
def test_contact_angle_walls(tmp_path, what, ops, monkeypatch):
    """constantAlphaContactAngle (capillaryRise's wall) on damBreak's walls, three steps against OpenFOAM run that way,
    on both alpha paths: the wall turns the interface normal, sets the wall gradient and so the wall value, and with it
    the curvature, the wall density and the fluxes. Read as zeroGradient the first step is off by orders more than the
    bar."""
    name, corr, sub = CONTACT[what]
    ref = np.load(DATA / "damBreak_contact_v2412.npz")
    case = _contact_case(tmp_path, corr, sub)
    s = InterFoam(case, log=lambda *a: None, backend=ops)
    for e in _errors(s, ref, [f"{name}/{t}" for t in ("0.2005", "0.201", "0.2015")]):
        assert max(e.values()) < BAR, e
    monkeypatch.setattr(inter, "ContactAngle", _NoAngle)
    e = next(_errors(InterFoam(case, log=lambda *a: None, backend=ops), ref, (f"{name}/0.2005",)))
    assert max(e.values()) > 1e3 * BAR, e


@pytest.mark.parametrize("what", CONTACT)
@pytest.mark.parametrize("arm", [False, True])
def test_contact_angle_walls_on_the_emulator(tmp_path, what, arm, monkeypatch):
    """The same walls in the traced fp32 program on the emulator (16 cores), two steps, solves to 1e-7, against OpenFOAM
    in fp64 and against the fp64 solver at the same tolerance; the wall gradient (and the interface normal flux on the
    explicit path) is device state. Built with the walls as zeroGradient it must fail."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    name, corr, sub = CONTACT[what]
    ref = np.load(DATA / "damBreak_contact_v2412.npz")
    case = _contact_case(tmp_path, corr, sub)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    d = InterFoam(case, log=lambda *a: None, backend="ell")
    d.step(), d.step()
    if arm:
        monkeypatch.setattr(inter, "ContactAngle", _NoAngle)
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    err = {n: maxrel(np.asarray(st[n], float).reshape(ref[f"{name}/0.201/{n}"].shape), ref[f"{name}/0.201/{n}"])
           for n in ("alpha.water", "U", "p_rgh")}
    fp32 = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal)
            for x in (d.alpha, d.U, d.p_rgh)}
    print(what, arm, err, fp32)
    if arm:
        assert err["alpha.water"] > 1e-4 and fp32["alpha.water"] > 1e-4, (err, fp32)
    else:
        assert err["alpha.water"] < 5e-5 and err["U"] < 2e-3 and err["p_rgh"] < 1e-3, err
        assert fp32["alpha.water"] < 3e-6 and fp32["U"] < 3e-5 and fp32["p_rgh"] < 3e-5, fp32


# laminar/waves/stokesI on a 100 x 15 mesh, run by OpenFOAM at a fixed step of 0.01 s with every solve at 1e-18 (p_rgh
# carries the 5880 Pa hydrostatic jump, so at 1e-14 the solver tolerance shows in U): (start state, the next three steps)
WAVES = {"the inlet ramping": ("0.97", ("0.98", "0.99", "1")), "the wave at the outlet": ("11.97", ("11.98", "11.99", "12"))}


def _wave_case(tmp_path, start, name="stokesI"):
    case = tmp_path / name
    shutil.copytree(DATA / f"{name}_coarse", case)
    ctl = case / "system" / "controlDict"
    text, n = re.subn(r"(?m)^startTime .*$", f"startTime {start};", ctl.read_text())
    assert n == 1
    ctl.write_text(text)
    return case


@BACKENDS
@pytest.mark.parametrize("what", WAVES)
def test_wave_patches(tmp_path, what, ops):
    """waveVelocity and waveAlpha with the StokesI model on the inlet (ramp, active absorption, three alpha sub-cycles:
    the model is recomputed in each) and shallowWaterAbsorption on the outlet, three steps from OpenFOAM's state against
    OpenFOAM. With the patches frozen at the values of the start state the first step is off by orders more than the
    bar, and so it is with the outlet alone frozen once the wave has reached it."""
    start, times = WAVES[what]
    ref = np.load(DATA / "stokesI_coarse_v2412.npz")
    case = _wave_case(tmp_path, start)
    s = InterFoam(case, start=start, log=lambda *a: None, backend=ops)
    assert s.t == float(start) and (s.MULESCorr, s.nAlphaSubCycles) == (False, 3)
    for e in _errors(s, ref, times):
        assert max(e.values()) < BAR, e
    arms = [("inlet", "outlet")] + ([("outlet",)] if start == "11.97" else [])
    for frozen in arms:
        s = InterFoam(case, start=start, log=lambda *a: None, backend=ops)
        for f in (s.U, s.alpha):
            for k in frozen:
                f.bc[k].model = None
        e = next(_errors(s, ref, times[:1]))
        assert max(e.values()) > 1e3 * BAR, (frozen, e)


# (tutorial, start, the next three steps, its inlet model, the model the failing arm reads it as)
WAVE_MODELS = [("stokesII", "11.97", ("11.98", "11.99", "12"), "StokesII", "StokesI"),
               ("stokesV", "11.97", ("11.98", "11.99", "12"), "StokesV", "StokesII"),
               ("solitary", "0.97", ("0.98", "0.99", "1"), "Boussinesq", "Grimshaw"),
               ("solitaryGrimshaw", "0.97", ("0.98", "0.99", "1"), "Grimshaw", "Boussinesq"),
               ("solitaryMcCowan", "0.97", ("0.98", "0.99", "1"), "McCowan", "Grimshaw"),
               ("cnoidal", "11.97", ("11.98", "11.99", "12"), "cnoidal", "StokesI"),
               ("streamFunction", "11.97", ("11.98", "11.99", "12"), "streamFunction", "StokesI"),
               ("irregularMultiDirection", "11.97", ("11.98", "11.99", "12"), "irregularMultiDirectional", "its phases dropped")]


@BACKENDS
@pytest.mark.parametrize("name, start, times, model, other", WAVE_MODELS, ids=[w[0] for w in WAVE_MODELS])
def test_wave_models(tmp_path, monkeypatch, name, start, times, model, other, ops):
    """The other generation models on coarse meshes of their tutorials, three steps from OpenFOAM's state: StokesII
    (StokesI plus a second harmonic) and StokesV (five harmonics) at full height, the Boussinesq solitary wave as its
    crest enters, the Grimshaw and McCowan ones in three dimensions (70 x 4 x 8, slip sides) just after their crests,
    the cnoidal and stream function waves at full height, the irregular sea of 1482 components (75 x 4 x 12) two
    thirds up its ramp. Read as a neighbouring model, the first step is off by orders more than the bar."""
    from ttfluid.solver import waves
    ref = np.load(DATA / f"{name}_coarse_v2412.npz")
    case = _wave_case(tmp_path, start, name)
    s = InterFoam(case, start=start, log=lambda *a: None, backend=ops)
    right, wrong = waves.MODELS[model], waves.MODELS.get(other)
    assert any(type(getattr(b, "model", None)) is right for b in s.U.bc.values())
    for e in _errors(s, ref, times):
        assert max(e.values()) < BAR, e
    if wrong is None:         # no neighbour reads the irregular wave's lists: the same components, all in phase
        phase = right._phase
        monkeypatch.setattr(right, "_phase", lambda self, t: phase(self, t) - self.phase)
    else:
        monkeypatch.setitem(waves.MODELS, model, wrong)
    e = next(_errors(InterFoam(case, start=start, log=lambda *a: None, backend=ops), ref, times[:1]))
    assert max(e.values()) > 1e3 * BAR, e


@BACKENDS
def test_open_top_reversing_inside_a_step(tmp_path, monkeypatch, ops):
    """In the second step of the Grimshaw case four faces of the open top (pressureInletOutletVelocity, totalPressure)
    turn from outflow to inflow inside the first pressure corrector. The patch names rhoPhi as its flux, which the
    alpha equation writes and the pressure correctors leave alone, so OpenFOAM's second corrector still holds those
    faces at p0. Reading phi instead, the second step is off by 3e-6."""
    from ttfluid.solver.fields import TotalPressure
    ref, times = np.load(DATA / "solitaryGrimshaw_coarse_v2412.npz"), ("0.98", "0.99")
    case = _wave_case(tmp_path, "0.97", "solitaryGrimshaw")
    s = InterFoam(case, start="0.97", log=lambda *a: None, backend=ops)
    assert isinstance(s.p_rgh.bc["top"], TotalPressure) and s.p_rgh.bc["top"].phi == "rhoPhi" and s.nCorr == 2
    for e in _errors(s, ref, times):
        assert max(e.values()) < BAR, e
    s = InterFoam(case, start="0.97", log=lambda *a: None, backend=ops)
    s.p_rgh.bc["top"].phi = "phi"
    first, second = _errors(s, ref, times)
    assert max(first.values()) < BAR and max(second.values()) > 1e3 * BAR, (first, second)


@pytest.mark.parametrize("arm", [False, True], ids=["as built", "inlet not levelled"])
def test_reference_height_fixed_value(tmp_path, monkeypatch, arm):
    """A fixedValue p_rgh patch under a reference height (capillaryRise's inlet): OpenFOAM fixes p_rgh there, the
    solver holds p_rgh + rho ghRef, so the held value follows the patch density. damBreak from its 0.2 s state with
    the open top as fixedValue 0, two fp64 steps with h_ref auto against the same run without: the same pressure in
    another variable, under the bar; with the patch value left unshifted the run moves off by orders more."""
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    f = case / "0" / "p_rgh"
    text, n = re.subn(r"(atmosphere\s*\{)[^}]*\}", r"\1 type fixedValue; value uniform 0; }", f.read_text())
    assert n == 1
    f.write_text(text)
    if arm:
        monkeypatch.setattr(inter.LevelledFixedValue, "update_coeffs", lambda self: None)
        monkeypatch.setattr(inter.LevelledFixedValue, "evaluate", lambda self: None)
    a = InterFoam(case, log=lambda *a: None, backend="ell")
    b = InterFoam(case, log=lambda *a: None, backend="ell", h_ref="auto")
    assert isinstance(b.p_rgh.bc["atmosphere"], inter.LevelledFixedValue) and b.ghRef != b.ghRef0
    for _ in range(2):
        a.step(), b.step()
    p = b.p_rgh.internal + b.state_levels({b.alpha.name: b.alpha.internal,
                                           **{f"{b.alpha.name}.{k}": c.value for k, c in b.alpha.bc.items()}})["p_rgh"]
    err = max(maxrel(b.U.internal, a.U.internal), maxrel(p, a.p_rgh.internal))
    assert (err > 1e3 * BAR) if arm else (err < BAR), err


WAVE_ARMS = [None, "no reference height", "table not moving"]


@pytest.mark.parametrize("arm", WAVE_ARMS, ids=[a or "as built" for a in WAVE_ARMS])
def test_wave_program(tmp_path, monkeypatch, arm):
    """Wave patches in the device program, two steps of the coarse StokesI case at full height on the emulator in
    single precision against the fp64 host. What a generation model takes from the time is a table in the program's
    state, a row per update and step (the row of the step that runs, the next moving up); the measured water level,
    the absorption velocity and the outlet's read of the solution are traced. The program holds p_rgh against a
    reference height: without one single precision carries the 5886 Pa of the column and the velocity is off by
    1e-4 after a step. Arms: no reference height; the table standing still, so step two takes step one's inlet."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    from ttfluid.solver import waves
    case = _wave_case(tmp_path, "11.97")
    s = open_case(case, start="11.97", log=lambda *a: None, backend="ell", dtype=np.float32,
                  h_ref=None if arm == "no reference height" else "auto")
    s.t = 11.97
    if arm == "table not moving":
        monkeypatch.setattr(waves.WaveModel, "advance", lambda self: None)
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    level = s.state_levels(st)
    monkeypatch.undo()
    d = InterFoam(case, start="11.97", log=lambda *a: None, backend="ell")
    d.t = 11.97
    d.step(), d.step()
    err = [maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape) + level.get(x.name, 0.0), x.internal)
           for x in (d.alpha, d.U, d.p_rgh)]
    print(arm, err)
    assert all(e < bar for e, bar in zip(err, (3e-6, 3e-5, 3e-5))) != bool(arm), err
    if arm == "no reference height":
        assert not level and err[1] > 1e-4, err
    elif arm is None:
        assert abs(s.ghRef + 9.81 * 0.6) < 0.02       # the fitted level is the still water's


@BACKENDS
def test_start_without_a_flux_file(tmp_path, ops, monkeypatch):
    """interFoam makes the flux it starts from divergence-free before the first step (CorrectPhi, a pcorr solve). From
    OpenFOAM's state at t = 0.2 s without its phi file the flux is the interpolated velocity's, which is not: two steps
    against OpenFOAM started the same way, and without the correction the first is off by orders more than the bar."""
    ref = np.load(DATA / "damBreak_nophi_v2412.npz")
    case = _case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    (case / "0" / "phi").unlink()
    for e in _errors(InterFoam(case, log=lambda *a: None, backend=ops), ref, ("0.2005", "0.201")):
        assert max(e.values()) < BAR, e
    monkeypatch.setattr(InterFoam, "correct_phi", False)
    e = next(_errors(InterFoam(case, log=lambda *a: None, backend=ops), ref, ("0.2005",)))
    assert max(e.values()) > 1e3 * BAR, e


REFUSED = {     # one edit to the shipped case -> the entry InterFoam must refuse it by, and the census verdict
    "alpha scheme": (SCHEMES, r"Gauss vanLeer", "Gauss MUSCL", "divSchemes div(phi,alpha)", "Gauss MUSCL"),
    "compression scheme": (SCHEMES, r"div\(phirb,alpha\) Gauss linear", "div(phirb,alpha) Gauss upwind",
                           "divSchemes div(phirb,alpha)", "Gauss upwind"),
    "momentum scheme": (SCHEMES, r"linearUpwind grad\(U\)", "limitedLinearV 1", "divSchemes div(rhoPhi,U)", "Gauss limitedLinearV 1"),
    "laplacian": (SCHEMES, r"Gauss linear corrected", "Gauss linear faceCorrected", "laplacianSchemes default", "Gauss linear faceCorrected"),
    "snGrad": (SCHEMES, r"default(\s+)corrected", r"default\1faceCorrected", "snGradSchemes default", "faceCorrected"),
    "grad": (SCHEMES, r"default(\s+)Gauss linear;", r"default\1cellLimited Gauss linear 1;", "gradSchemes default", "cellLimited Gauss linear 1"),
    "interpolation": (SCHEMES, r"default(\s+)linear;", r"default\1cubic;", "interpolationSchemes default", "cubic"),
    "ddt": (SCHEMES, r"default(\s+)Euler", r"default\1CrankNicolson 0.9", "ddtSchemes default", "CrankNicolson 0.9"),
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
                       (("kOmegaSST", "realizableKE"), "realizableKE")):
        f.write_text(text.replace(*sub))
        with pytest.raises(Refused, match=f"turbulence model {model}"):
            open_case(case)
    f.write_text(text.replace("kOmegaSST", "kEpsilon"))      # graded with `density variable` only
    with pytest.raises(Refused, match="density uniform"):
        open_case(case)


def test_local_time_stepping_with_alpha_spreading_and_a_moving_mesh_are_refused(tmp_path):
    from ttfluid.solver.supported import Refused
    with pytest.raises(Refused, match="nAlphaSpreadIter 1") as e:      # OpenFOAM's defaults: 1 spread, 5 sweeps
        open_case(_lts_case(tmp_path, pimple=""))
    assert [x[1] for x in e.value.entries] == ["PIMPLE nAlphaSpreadIter", "PIMPLE nAlphaSweepIter"]
    case = _case(tmp_path / "moving", 0.001)
    open_case(case, log=lambda *a: None)
    (case / "constant" / "dynamicMeshDict").write_text("FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\n")
    with pytest.raises(NotImplementedError, match="dynamicMeshDict: dynamicFvMesh"):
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


def _ras_case(tmp_path):
    """multiphase/interFoam/RAS/damBreak (k-epsilon with `density variable`) from OpenFOAM's t = 0.2 s state of the
    tutorial as shipped, its own fvSchemes and turbulenceProperties, its fvSolution with every solve at 1e-14."""
    with tarfile.open(DATA / "damBreakRAS_t0.2.tgz") as t:
        t.extractall(tmp_path)
    case, src = _case(tmp_path, 0.0005), tmp_path / "damBreakRAS_t0.2"
    for f in src.rglob("*"):
        if f.is_file():
            shutil.copy(f, case / f.relative_to(src))
    return case


@pytest.mark.parametrize("ops", ["face", "ell"])
@pytest.mark.parametrize("arm", [None, "density uniform"])
def test_k_epsilon_with_variable_density(tmp_path, ops, arm):
    """Three steps of the RAS damBreak tutorial against OpenFOAM v2412: with `density variable` the k and epsilon
    equations carry the mixture's density and are transported by rhoPhi. Read as `density uniform` (the volume flux,
    no density) the bar is missed by orders."""
    ref = np.load(DATA / "damBreakRAS_v2412.npz")
    s = InterFoam(_ras_case(tmp_path), log=lambda *a: None, backend=ops)
    assert s.rho_turb and [f.name for f in s.fields()] == ["U", "p_rgh", "alpha.water", "k", "epsilon", "nut"]
    if arm:
        s.rho_turb, s.turb.fluid = False, None
    worst = 0.0
    for t in ("0.2005", "0.201", "0.2015"):
        s.step()
        worst = max(worst, *(maxrel(f.internal, ref[f"{t}/{f.name}"]) for f in s.fields()))
    assert (worst < BAR) if arm is None else (worst > 100 * BAR), worst


@pytest.mark.parametrize("arm", [False, True])
def test_k_epsilon_device_program_on_the_emulator(tmp_path, arm):
    """RAS damBreak (k-epsilon, `density variable`) in the traced program, fp32 on the emulator, two steps from
    OpenFOAM's 0.2 s state against the fp64 solver at the same 1e-7 solves. k, epsilon and nut are held to U's bar.
    Built with the density read as uniform it must fail."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    case = _ras_case(tmp_path)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    if arm:
        s.rho_turb, s.turb.fluid = False, None
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st, d = me.state(), InterFoam(case, log=lambda *a: None, backend="ell")
    d.step(), d.step()
    bars = {"alpha.water": 3e-6, "U": 3e-5, "p_rgh": 3e-5, "k": 3e-5, "epsilon": 3e-5, "nut": 3e-5}
    err = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal) for x in d.fields()}
    assert all(err[k] < b for k, b in bars.items()) != arm, err


@pytest.mark.parametrize("arm", [False, True])
def test_adjustable_time_step_device_program_on_the_emulator(tmp_path, arm):
    """interFoam with adjustTimeStep yes (maxCo, maxAlphaCo and writeControl adjustable) in the traced device program,
    fp32 on the emulator, four steps from OpenFOAM's 0.2 s RAS damBreak state against the fp64 host solver at the same
    1e-7 solves. With adjustTimeStep disabled (fixed step), deltaT and fields fail the bar."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    case = _ras_case(tmp_path)
    f = case / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    cd = case / "system" / "controlDict"
    cd.write_text(
        cd.read_text()
        + "\nadjustTimeStep  yes;\nmaxCo           0.5;\nmaxAlphaCo      0.5;\nmaxDeltaT       1;\n"
    )
    # writeControl adjustable with a short writeInterval that the 4th step crosses
    cd.write_text(
        cd.read_text().replace("writeControl    timeStep;", "writeControl    adjustable;")
        .replace("writeInterval   1;", "writeInterval   0.002;")
    )
    s = open_case(case, log=lambda *a: None, backend="ell", dtype=np.float32)
    if arm:
        s.adjust = False
    me = MachineEmu(Machine(build(s, 4), s.mesh, 16, log=lambda *a: None))
    hist = me.run()
    st, d = me.state(), InterFoam(case, log=lambda *a: None, backend="ell")
    dts_host = []
    for _ in range(4):
        d.step()
        dts_host.append(float(d.deltaT))
    dts_emu = [float(r.get("deltaT", s.deltaT)) for r in hist]
    dt_err = max(abs(e - h) / h for e, h in zip(dts_emu, dts_host))
    bars = {"alpha.water": 2e-5, "U": 5e-5, "p_rgh": 5e-5, "k": 5e-5, "epsilon": 5e-5, "nut": 5e-5}
    err = {x.name: maxrel(np.asarray(st[x.name], float).reshape(x.internal.shape), x.internal) for x in d.fields()}
    if arm:
        assert dt_err > 1e-1 and err["U"] > 1e-2, (dt_err, err)
    else:
        assert dt_err < 1e-4 and all(err[k] < b for k, b in bars.items()), (dt_err, err)

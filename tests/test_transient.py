"""The transient solvers against OpenFOAM v2412, every linear solve to 1e-14: icoFoam (PISO; Euler and backward) on the
cavity tutorial, pisoFoam and pimpleFoam with k-omega SST on pitzDaily; and the stock cavity run to its end time."""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver.pimple import PimpleFoam

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
QUIET = dict(log=lambda *a, **k: None)


def maxrel(x, ref):
    return np.abs(x - ref).max() / np.abs(ref).max()


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "cavity_v2412.npz")


@pytest.fixture
def cavity(tmp_path):
    case = tmp_path / "cavity"
    shutil.copytree(ROOT / "cases" / "cavity", case)
    shutil.copy(DATA / "fvSolution.cavity.tight", case / "system" / "fvSolution")
    return case


@pytest.fixture
def cavity_t01(cavity):
    """The cavity restarted from OpenFOAM's own fields and flux at t = 0.1."""
    for f in (DATA / "cavity_t0.1").iterdir():
        shutil.copy(f, cavity / "0" / f.name)
    return cavity


def _steps(s, ref, times):
    for t in times:
        s.step()
        yield max(maxrel(s.U.internal, ref[f"{t}/U"]), maxrel(s.p.internal, ref[f"{t}/p"]))


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_icofoam_from_rest(cavity, ref, backend):
    assert max(_steps(PimpleFoam(cavity, backend=backend, **QUIET), ref, ("0.005", "0.01", "0.015"))) < 1e-9


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_icofoam_from_openfoam_state(cavity_t01, ref, backend):
    assert max(_steps(PimpleFoam(cavity_t01, backend=backend, **QUIET), ref, ("0.105", "0.11"))) < 1e-9


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_icofoam_backward(cavity, backend):
    """backward: the first step is Euler, then two old levels of U and of the flux."""
    f = cavity / "system" / "fvSchemes"
    f.write_text(f.read_text().replace("Euler", "backward"))
    ref = np.load(DATA / "cavity_backward_v2412.npz")
    s = PimpleFoam(cavity, backend=backend, **QUIET)
    assert max(_steps(s, ref, ("0.005", "0.01", "0.015", "0.02", "0.025"))) < 1e-9


def _under(ref, prefix):
    return {k[len(prefix):]: v for k, v in ref.items() if k.startswith(prefix)}


@pytest.fixture
def cavity_saved(cavity):
    """The cavity under backward with OpenFOAM's time directory 0.1 as its 0/: U, p, phi, the old-time files U_0 and
    phi_0, and uniform/time (index 20). cavity_saved_v2412.npz: OpenFOAM's next two steps from that 0/ (`saved`) and
    from the same 0/ without uniform/ (`plain`)."""
    f = cavity / "system" / "fvSchemes"
    f.write_text(f.read_text().replace("Euler", "backward"))
    shutil.copytree(DATA / "cavity_saved", cavity / "0", dirs_exist_ok=True)
    return cavity


def test_backward_from_a_saved_state_is_refused(cavity_saved, monkeypatch):
    """With uniform/time OpenFOAM's first step is a backward one and ours an Euler one: refused by file and key.
    The arm, the refusal taken out, is 1e-4 from OpenFOAM."""
    from ttfluid.solver import supported
    ref = np.load(DATA / "cavity_saved_v2412.npz")
    with pytest.raises(supported.Refused) as e:
        PimpleFoam(cavity_saved, backend="ell", **QUIET)
    assert [x[:3] for x in e.value.entries] == [("0/uniform/time", "index", "20")]
    monkeypatch.setattr(supported, "saved_state", lambda case: [])
    s = PimpleFoam(cavity_saved, backend="ell", **QUIET)
    assert max(_steps(s, _under(ref, "saved/"), ("0.005", "0.01"))) > 5e-5


def test_old_time_files_alone_do_not_change_the_start(cavity_saved):
    """Without uniform/time OpenFOAM is at time index 0, ignores U_0 and phi_0 and starts backward with an Euler step."""
    shutil.rmtree(cavity_saved / "0" / "uniform")
    ref = np.load(DATA / "cavity_saved_v2412.npz")
    s = PimpleFoam(cavity_saved, backend="ell", **QUIET)
    assert max(_steps(s, _under(ref, "plain/"), ("0.005", "0.01"))) < 1e-9


@pytest.mark.parametrize("dtype,bar", [(np.float64, 2e-6), (np.float32, 5e-6)])
def test_icofoam_cavity_end_time(dtype, bar):
    """The stock tutorial (PCG and smoothSolver tolerances as shipped) at t = 0.5 against OpenFOAM's own stock run.
    The two sides stop their linear solves at different iterates, so the bar is the solver tolerance, not round-off."""
    ref = np.load(DATA / "cavity_t0.5_v2412.npz")
    s = PimpleFoam(ROOT / "cases" / "cavity", backend="ell", dtype=dtype, **QUIET)
    for _ in range(100):
        s.step()
    assert abs(s.t - 0.5) < 1e-12
    assert maxrel(np.asarray(s.U.internal, float), ref["U"]) < bar
    assert maxrel(np.asarray(s.p.internal, float), ref["p"]) < bar


def test_run_steps_to_the_end_time_of_the_case(cavity):
    """endTime is a time, not a count: 0.015 at deltaT 0.005 is three steps, and max_iter still caps them."""
    _edit(cavity, "system/controlDict", "endTime         0.5;", "endTime         0.015;")
    s = PimpleFoam(cavity, backend="ell", **QUIET)
    history, _ = s.run(write=False)
    assert len(history) == 3 and abs(s.t - 0.015) < 1e-12
    assert len(PimpleFoam(cavity, backend="ell", **QUIET).run(max_iter=2, write=False)[0]) == 2


@pytest.mark.parametrize("drop", ["ddt", "ddt_corr"])
def test_a_dropped_old_time_term_fails(cavity_t01, ref, drop):
    """The gate can fail: without the old-time velocity in the momentum equation, or without the old-time flux in
    the pressure equation (ddtCorr), a step leaves OpenFOAM's by far more than the bar."""
    s = PimpleFoam(cavity_t01, backend="ell", **QUIET)
    if drop == "ddt":
        ddt = s.ops.ddt
        s.ops.ddt = lambda field, rDeltaT, old, c=1.0: ddt(field, rDeltaT, 0.0 * old, c)
    else:
        s.ops.ddt_coupling = lambda phiCorr, phi, U: 0.0 * phi
    assert max(_steps(s, ref, ("0.105",))) > 1e-4


def _direct(symmetric):
    """A sparse direct solve in place of the Krylov loop: the 12,225-cell systems to round-off in a second."""
    import scipy.sparse.linalg as spl
    from ttfluid.solver import linsolve

    def solve(A, x, b, c):
        M = linsolve.to_csr(A).tocsc()
        r0 = np.abs(b - M @ x).sum()
        x[:] = spl.spsolve(M, np.asarray(b, np.float64))
        return linsolve.Perf(r0, 0.0, 1)
    return solve


@pytest.fixture
def pitz_transient(tmp_path):
    """pitzDaily at OpenFOAM's own state after one pimpleFoam step of 1e-5 s (U, p, phi, k, omega, nut), with the
    pimpleFoam tutorial's schemes: Euler, linearUpwind for U, upwind for k and omega."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(ROOT / "cases" / "pitzDaily", case)
    for d in ("0", "system"):
        for f in (DATA / "pitz_transient" / d).iterdir():
            shutil.copy(f, case / d / f.name)
    return case


def _pitz_error(case, application, drop_turbulence_old=False):
    if application == "pisoFoam":
        f = case / "system" / "fvSolution"
        f.write_text(f.read_text().replace("PIMPLE", "PISO"))
    s = PimpleFoam(case, application=application, backend="ell", **QUIET)
    s.ops.krylov = _direct
    if drop_turbulence_old:
        ddt = s.ops.ddt
        s.ops.ddt = lambda field, rDeltaT, old, c=1.0: ddt(field, rDeltaT, old if field.width == 3 else 0.0 * old, c)
    ref = np.load(DATA / "pitz_transient" / "step3_v2412.npz")
    for _ in range(2):
        s.step()
    t = s.turb
    return max(maxrel(x.internal, ref[n]) for n, x in (("U", s.U), ("p", s.p), ("k", t.k), ("omega", t.omega), ("nut", t.nut)))


@pytest.mark.parametrize("application", ["pisoFoam", "pimpleFoam"])
def test_sst_transient_from_openfoam_state(pitz_transient, application):
    """Steps 2 and 3. OpenFOAM's pisoFoam and pimpleFoam (one outer corrector) write the same fields here."""
    assert _pitz_error(pitz_transient, application) < 1e-9


def test_a_dropped_old_time_k_and_omega_fails(pitz_transient):
    assert _pitz_error(pitz_transient, "pimpleFoam", drop_turbulence_old=True) > 1e-4


@pytest.fixture
def pitz_rest(tmp_path):
    """pitzDaily with k-omega SST from the tutorial's initial fields, pimpleFoam, Euler, deltaT 1e-5."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(ROOT / "cases" / "pitzDaily", case)
    for f in (DATA / "pitz_transient" / "system").iterdir():
        shutil.copy(f, case / "system" / f.name)
    return case


def _edit(case, file, old, new):
    f = case / file
    assert old in f.read_text(), (file, old)
    f.write_text(f.read_text().replace(old, new))


def _pimple_error(case, ref, steps):
    s = PimpleFoam(case, backend="ell", **QUIET)
    s.ops.krylov = _direct
    ref = np.load(DATA / "pitz_pimple" / ref)
    for _ in range(steps):
        s.step()
    t = s.turb
    err = max(maxrel(x.internal, ref[n]) for n, x in (("U", s.U), ("p", s.p), ("k", t.k), ("omega", t.omega), ("nut", t.nut)))
    return err, abs(s.t - float(ref["t"])) / float(ref["t"])


@pytest.mark.parametrize("scheme,ref", [("Euler", "adjE_step3_v2412.npz"), ("backward", "adjB_step3_v2412.npz")])
def test_adjustable_time_step_against_openfoam(pitz_rest, scheme, ref):
    """pimpleFoam with adjustTimeStep, maxCo 0.5: OpenFOAM first cuts the step by the initial Courant number, then lets
    it follow the flux (1.2e-5, 5.42e-6, 5.59e-6 s). Three steps: the time and every field."""
    _edit(pitz_rest, "system/controlDict", "adjustTimeStep no;", "adjustTimeStep yes;")
    _edit(pitz_rest, "system/controlDict", "maxCo           5;", "maxCo 0.5;")
    _edit(pitz_rest, "system/fvSchemes", "Euler", scheme)
    err, terr = _pimple_error(pitz_rest, ref, 3)
    assert err < 1e-9 and terr < 1e-10, (err, terr)


def test_a_fixed_time_step_against_the_adjusted_run_fails(pitz_rest):
    err, terr = _pimple_error(pitz_rest, "adjE_step3_v2412.npz", 3)
    assert err > 1e-2 and terr > 1e-2, (err, terr)


def test_three_outer_correctors_against_openfoam(pitz_rest):
    """PIMPLE with nOuterCorrectors 3 and the momentum equation relaxed by 0.7 except in the final one; turbulence
    is corrected in the final outer corrector only. Two steps."""
    _edit(pitz_rest, "system/fvSolution", "nCorrectors         2;", "nCorrectors 2; nOuterCorrectors 3;")
    _edit(pitz_rest, "system/fvSolution", "PIMPLE\n", "relaxationFactors { equations { U 0.7; UFinal 1; } }\nPIMPLE\n")
    assert _pimple_error(pitz_rest, "outer3r_step2_v2412.npz", 2)[0] < 1e-9


@pytest.mark.parametrize("outer,relax", [(2, True), (3, False)])
def test_other_outer_correctors_or_relaxation_fail(pitz_rest, outer, relax):
    """Controls: two outer correctors instead of three; three without the relaxation of U."""
    _edit(pitz_rest, "system/fvSolution", "nCorrectors         2;", f"nCorrectors 2; nOuterCorrectors {outer};")
    if relax:
        _edit(pitz_rest, "system/fvSolution", "PIMPLE\n", "relaxationFactors { equations { U 0.7; UFinal 1; } }\nPIMPLE\n")
    assert _pimple_error(pitz_rest, "outer3r_step2_v2412.npz", 2)[0] > 1e-4


@pytest.mark.parametrize("outer", [3, 1])
def test_outer_correctors_on_the_device_program(pitz_rest, outer):
    """The traced program (fp32, emulator) with three outer correctors, two steps against OpenFOAM, on U: this early
    in the impulsive start fp32 is percents off in p and nut (docs/accuracy.md). One outer corrector is the control."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    _edit(pitz_rest, "system/fvSolution", "nCorrectors         2;", f"nCorrectors 2; nOuterCorrectors {outer};")
    _edit(pitz_rest, "system/fvSolution", "PIMPLE\n", "relaxationFactors { equations { U 0.7; UFinal 1; } }\nPIMPLE\n")
    f = pitz_rest / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = PimpleFoam(str(pitz_rest), backend="ell", dtype=np.float32, **QUIET)
    prog = build(s, 2)
    # the kernel's history row holds 15 values: the row carries the final corrector's solves, not all three's
    assert len(prog.outs) == len(set(prog.outs)) <= 15 and sum(o.startswith("its") for o in prog.outs) == 6
    me = MachineEmu(Machine(prog, s.mesh, 16, log=lambda *a: None))
    me.run()
    ref, st = np.load(DATA / "pitz_pimple" / "outer3r_step2_v2412.npz"), me.state()
    err = {f: maxrel(np.asarray(st[f], float).reshape(ref[f].shape), ref[f]) for f in ("U", "p", "nut")}
    print(outer, err)
    assert (err["U"] < 5e-4) == (outer == 3) and (outer == 3 or err["U"] > 5e-3)


@pytest.fixture
def pitz_les(pitz_transient):
    """pitzDaily from the tutorial's initial fields as an LES: Smagorinsky, delta cubeRootVol, nut zeroGradient on
    the walls, the schemes and tolerances of the fixture above."""
    case = pitz_transient
    for f in ("U", "p"):
        shutil.copy(ROOT / "cases" / "pitzDaily" / "0" / f, case / "0" / f)
    for f in ("k", "omega", "phi"):
        (case / "0" / f).unlink()
    for f in ("0/nut", "constant/turbulenceProperties"):
        shutil.copy(DATA / "pitz_les" / f, case / f)
    return case


LES_REF = {"Smagorinsky": "step2_v2412.npz", "WALE": "step2_wale_v2412.npz", "kEqn": "step2_keqn_v2412.npz",
           "dynamicKEqn": "step2_dkeqn_v2412.npz"}
DYNAMIC = "dynamicKEqnCoeffs { filter simple; }"


def _set_les(case, model, coeffs=""):
    f = case / "constant" / "turbulenceProperties"
    f.write_text(f.read_text().replace("LESModel        Smagorinsky;", f"LESModel {model}; {coeffs}"))
    if model.endswith("Eqn"):       # the transported k, from the tutorial's 0/k
        shutil.copy(ROOT / "cases" / "pitzDaily" / "0" / "k", case / "0" / "k")


def _les_error(case, model="Smagorinsky", coeffs="", ref=None):
    _set_les(case, model, coeffs)
    s = PimpleFoam(case, backend="ell", **QUIET)
    s.ops.krylov = _direct
    ref = np.load(DATA / "pitz_les" / (ref or LES_REF[model]))
    for _ in range(2):
        s.step()
    return {n: maxrel(x.internal, ref[n]) for n, x in (("U", s.U), ("p", s.p), ("nut", s.turb.nut))}


def test_les_smagorinsky_against_openfoam(pitz_les):
    """Two pimpleFoam steps of OpenFOAM v2412 with LESModel Smagorinsky. The case has one empty direction, where
    OpenFOAM's cubeRootVol delta is sqrt(V / thickness)."""
    assert max(_les_error(pitz_les).values()) < 1e-9


def test_les_with_the_delta_of_a_3d_case_fails(pitz_les, monkeypatch):
    from ttfluid.solver import turbulence
    monkeypatch.setattr(turbulence, "cube_root_vol_delta", lambda mesh, les: np.cbrt(mesh.V))
    assert _les_error(pitz_les)["nut"] > 1e-2


def test_les_with_another_model_coefficient_fails(pitz_les):
    assert _les_error(pitz_les, coeffs="SmagorinskyCoeffs { Ck 0.1; }")["nut"] > 1e-2


@pytest.mark.parametrize("old,new,error,says", [
    ("LESModel        Smagorinsky;", "LESModel dynamicLagrangian;", NotImplementedError, "dynamicLagrangian"),
    ("delta           cubeRootVol;", "delta vanDriest;", NotImplementedError, "vanDriest")])
def test_les_model_or_delta_not_implemented_is_refused(pitz_les, old, new, error, says):
    f = pitz_les / "constant" / "turbulenceProperties"
    f.write_text(f.read_text().replace(old, new))
    with pytest.raises(error, match=says):
        PimpleFoam(pitz_les, backend="ell", **QUIET)


def _set_div_u(case, scheme):
    f = case / "system" / "fvSchemes"
    text, n = re.subn(r"div\(phi,U\)[^;]*;", f"div(phi,U) Gauss {scheme} grad(U);", f.read_text())
    assert n == 1
    f.write_text(text)


@pytest.mark.parametrize("scheme", ["LUST", "linearUpwind"])
def test_lust_convection_against_openfoam(pitz_les, scheme):
    """div(phi,U) Gauss LUST grad(U), the scheme of OpenFOAM's LES tutorials: 0.75 linear and 0.25 linearUpwind.
    Two steps of the Smagorinsky case run with it in OpenFOAM v2412; linearUpwind is the control."""
    _set_div_u(pitz_les, scheme)
    err = _les_error(pitz_les, ref="step2_lust_v2412.npz")
    assert (max(err.values()) < 1e-9) == (scheme == "LUST") and (scheme == "LUST" or err["U"] > 1e-2)


def test_les_wale_against_openfoam(pitz_les):
    assert max(_les_error(pitz_les, "WALE").values()) < 1e-9


def test_les_keqn_against_openfoam(pitz_les):
    """The one-equation model: k is transported (ddt, convection, diffusion by nut + nu, production, dissipation)."""
    assert max(_les_error(pitz_les, "kEqn").values()) < 1e-9


def test_les_dynamic_keqn_against_openfoam(pitz_les):
    """dynamicKEqn with the simple filter, the model of OpenFOAM's pitzDaily LES tutorial. Its coefficients are
    differences S(a b) - S(a) S(b) that cancel where the flow is smooth: a 1e-15 relative change of U moves Ck by
    3e-6 of its maximum, so k and nut agree with OpenFOAM to that and U and p to rounding."""
    err = _les_error(pitz_les, "dynamicKEqn", DYNAMIC)
    print(err)
    assert max(err["U"], err["p"]) < 1e-8 and err["nut"] < 1e-5


@pytest.fixture
def pitz_les_stock(tmp_path):
    """OpenFOAM's pisoFoam/LES/pitzDaily tutorial as shipped (turbulentInlet, inletOutlet at the outlet, dynamicKEqn,
    k from zero), with solver tolerances 1e-14."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(ROOT / "cases" / "pitzDaily", case, ignore=shutil.ignore_patterns("0"))
    shutil.copytree(DATA / "pitz_les_stock", case, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.npz"))
    return case


def _les_stock_error(case):
    s = PimpleFoam(case, backend="ell", **QUIET)
    s.ops.krylov = _direct
    ref = np.load(DATA / "pitz_les_stock" / "step2_v2412.npz")
    for _ in range(2):
        s.step()
    err = {n: maxrel(x.internal, ref[n]) for n, x in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("nut", s.turb.nut))}
    err["inlet"] = float(np.abs(s.U.bc["inlet"].value - ref["inlet"]).max())
    print(err)
    return err


def test_les_stock_tutorial_against_openfoam(pitz_les_stock):
    """Two steps of the tutorial as shipped. The inlet's random numbers are OpenFOAM's own (three updates by the
    end of step 2: one at time index 0, after createPhi and before the first nut), and k starts from bound()'s
    face average of the inlet value. nut carries the dynamic coefficients' conditioning, as in the test above."""
    err = _les_stock_error(pitz_les_stock)
    assert err["inlet"] < 1e-14 and max(err["U"], err["p"]) < 1e-9 and err["k"] < 1e-6 and err["nut"] < 1e-4


@pytest.mark.parametrize("old, new", [("referenceField", "seed 1; referenceField"),
                                      ("fluctuationScale (0.02 0.01 0.01)", "fluctuationScale (0.01 0.01 0.01)"),
                                      ("referenceField", "alpha 0.2; referenceField")])
def test_les_stock_tutorial_with_another_inlet_fails(pitz_les_stock, old, new):
    f = pitz_les_stock / "0" / "U"
    assert old in f.read_text()
    f.write_text(f.read_text().replace(old, new, 1))
    err = _les_stock_error(pitz_les_stock)
    assert err["inlet"] > 1e-3 and err["U"] > 1e-5


@pytest.mark.parametrize("seed, ok", [(0, True), (1, False)])
def test_turbulent_inlet_on_the_device_program(pitz_les_stock, seed, ok):
    """The tutorial as shipped, two steps on the emulator of the device program against the fp32 CPU solver. Both draw
    the inlet from fields.small_random, whose integers single precision holds exactly: the generator's state is equal
    bit for bit, the inlet values to rounding, U to what fp32 does to the impulsive start. A CPU run with another
    seed fails."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = pitz_les_stock / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    args = dict(backend="ell", dtype=np.float32, **QUIET)
    host = PimpleFoam(str(pitz_les_stock), **args)
    b = host.U.bc["inlet"]
    if seed:       # redo the start with other numbers
        b.use_small_random(seed)
        b.value, b.index = b.ref.copy(), -1
        b.start()
        host.turb.validate(np.float32)
    for _ in range(2):
        host.step()
    s = PimpleFoam(str(pitz_les_stock), **args)
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    same = all(np.array_equal(np.asarray(st[f"U.inlet.rng{j}"], float), np.asarray(b.small[j], float)) for j in range(3))
    inlet = float(np.abs(np.asarray(st["U.inlet"], float) - b.value).max())
    u = maxrel(np.asarray(st["U"], float), host.U.internal)
    print(seed, same, inlet, u)
    assert (same and inlet < 1e-5 and u < 2e-3) == ok and (ok or inlet > 1e-2)


def test_the_tutorial_from_a_saved_state(pitz_les_stock):
    """The tutorial as shipped (turbulentInlet, backward, fieldAverage, kEqn) on the emulator of the device program:
    one step, save, one step against two steps. The generator's integers, the old level, the means and the count of
    steps all come along. A second run that starts its random numbers again is the control."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = pitz_les_stock / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))

    def run(n, start=None):
        s = PimpleFoam(str(pitz_les_stock), backend="ell", dtype=np.float32, **QUIET)
        me = MachineEmu(Machine(build(s, n, start=start), s.mesh, 16, log=lambda *a: None))
        me.run()
        return me.state()

    whole, half = run(2), run(1)
    again = run(1, half)
    names = [n for n in whole if n != "phi" and np.asarray(whole[n]).dtype.kind == "f"]
    assert any(n.startswith("U.inlet.rng") for n in names) and "steps" in names and "UMean" in names
    err = {n: maxrel(np.asarray(again[n], float), np.asarray(whole[n], float)) for n in names}
    worst = max(err, key=err.get)
    lost = run(1, {n: v for n, v in half.items() if ".rng" not in n})
    bad = float(np.abs(np.asarray(lost["U.inlet"], float) - np.asarray(whole["U.inlet"], float)).max())
    print(worst, err[worst], bad)
    assert err[worst] < 1e-5 and bad > 1e-2


def test_turbulent_inlet_with_a_ras_model_is_refused(pitz_transient):
    f = pitz_transient / "0" / "U"
    text = f.read_text()
    i = text.index("inlet")
    j = text.index("}", i)
    f.write_text(text[:i] + "inlet\n    {\n        type turbulentInlet;\n        referenceField uniform (10 0 0);\n"
                 "        fluctuationScale (0.02 0.01 0.01);\n        value uniform (10 0 0);\n    " + text[j:])
    with pytest.raises(NotImplementedError, match="turbulentInlet with a RAS model"):
        PimpleFoam(pitz_transient, backend="ell", **QUIET)


def test_les_keqn_is_not_dynamic_keqn(pitz_les):
    assert _les_error(pitz_les, "kEqn", ref=LES_REF["dynamicKEqn"])["nut"] > 1e-2


def test_les_dynamic_keqn_refuses_another_filter(pitz_les):
    _set_les(pitz_les, "dynamicKEqn", "dynamicKEqnCoeffs { filter laplace; }")
    with pytest.raises(NotImplementedError, match="filter laplace"):
        PimpleFoam(pitz_les, backend="ell", **QUIET)


def test_les_keqn_with_another_dissipation_coefficient_fails(pitz_les):
    assert _les_error(pitz_les, "kEqn", "kEqnCoeffs { Ce 2; }")["nut"] > 1e-4


AVERAGE = """
functions { fieldAverage1 { type fieldAverage; libs (fieldFunctionObjects); writeControl writeTime;
    fields ( U { mean on; prime2Mean on; base time; %s } p { mean on; prime2Mean on; base time; } ); } }
"""


def test_field_average_against_openfoam(pitz_les):
    """controlDict's fieldAverage of U and p over three steps of the Smagorinsky case: UMean, UPrime2Mean, pMean,
    pPrime2Mean against the fields OpenFOAM v2412 writes. The instantaneous U is the control."""
    f = pitz_les / "system" / "controlDict"
    f.write_text(f.read_text() + AVERAGE % "")
    s = PimpleFoam(pitz_les, backend="ell", **QUIET)
    s.ops.krylov = _direct
    for _ in range(3):
        s.step()
    ref = np.load(DATA / "pitz_les" / "step3_means_v2412.npz")
    assert sorted(s.means) == ["UMean", "UPrime2Mean", "pMean", "pPrime2Mean"]
    assert max(maxrel(x, ref[n].reshape(x.shape)) for n, x in s.means.items()) < 1e-9
    assert maxrel(s.U.internal, ref["UMean"]) > 1e-2


def test_field_average_on_the_device_program(pitz_les):
    """The means as state of the traced program (fp32, emulator): UMean after three steps against OpenFOAM's file.
    The instantaneous U of the same state is the control."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = pitz_les / "system" / "controlDict"
    f.write_text(f.read_text() + AVERAGE % "")
    f = pitz_les / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = PimpleFoam(str(pitz_les), backend="ell", dtype=np.float32, **QUIET)
    me = MachineEmu(Machine(build(s, 3), s.mesh, 16, log=lambda *a: None))
    me.run()
    st, ref = me.state(), np.load(DATA / "pitz_les" / "step3_means_v2412.npz")
    err = {n: maxrel(np.asarray(st[n], float).reshape(ref[n].shape), ref[n]) for n in ("UMean", "UPrime2Mean", "pMean")}
    print(err)
    assert err["UMean"] < 5e-4 and maxrel(np.asarray(st["U"], float).reshape(ref["UMean"].shape), ref["UMean"]) > 1e-2


def test_a_run_from_a_saved_state_goes_on_averaging(pitz_les):
    """Two steps in one run against one step, its state saved, and one more from that state (fp32, emulator): the
    means agree, because the count of steps done is part of the state. Without the count the second run starts its
    mean again, and that is the control."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = pitz_les / "system" / "controlDict"
    f.write_text(f.read_text() + AVERAGE % "")
    f = pitz_les / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))

    def run(n, state=None):
        s = PimpleFoam(str(pitz_les), backend="ell", dtype=np.float32, **QUIET)
        me = MachineEmu(Machine(build(s, n, start=state), s.mesh, 16, log=lambda *a: None))
        me.run()
        return me.state()

    whole, half = run(2), run(1)
    assert float(np.max(half["steps"])) == 1.0 and float(np.max(whole["steps"])) == 2.0
    again = run(1, half)
    err = {n: maxrel(np.asarray(again[n], float), np.asarray(whole[n], float)) for n in ("U", "p", "UMean", "UPrime2Mean", "steps")}
    print(err)
    assert max(err.values()) < 1e-4
    lost = run(1, {n: v for n, v in half.items() if n != "steps"})
    bad = maxrel(np.asarray(lost["UMean"], float), np.asarray(whole["UMean"], float))
    print(bad)
    assert bad > 1e-3


def test_field_average_with_a_window_is_refused(pitz_les):
    f = pitz_les / "system" / "controlDict"
    f.write_text(f.read_text() + AVERAGE % "window 1e-5;")
    with pytest.raises(NotImplementedError, match="fields U"):
        PimpleFoam(pitz_les, backend="ell", **QUIET)


def test_les_wale_with_another_coefficient_fails(pitz_les):
    assert _les_error(pitz_les, "WALE", "WALECoeffs { Cw 0.3; }")["nut"] > 1e-2


def _fixed_iter_history(cavity, n=3):
    """icoFoam on the emulator of the device program (fp32) with p at tolerance 0 and a fixed maxIter, the HPC
    benchmark's setting, on a mesh small enough to converge long before the count is up."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = cavity / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "0", 1) + "\n")
    text = f.read_text()
    assert "maxIter" not in text.split("pFinal")[0]
    f.write_text(text.replace("tolerance", "maxIter 1000; tolerance", 1))
    s = PimpleFoam(str(cavity), backend="ell", dtype=np.float32, **QUIET)
    c = s.case.solver_controls("pFinal")
    assert c.tolerance == 0 and c.relTol == 0 and c.maxIter == 1000
    me = MachineEmu(Machine(build(s, n), s.mesh, 16, log=lambda *a: None))
    me.run()
    return me.history


def test_fixed_iteration_pressure_solve_stays_finite_in_fp32(cavity):
    """Past convergence the recursive residual keeps shrinking until rho = r.(M r) underflows and alpha is 0 / 0. The
    solve ends at the rounding floor of its system (linsolve.floor), or at |rho| < VSMALL without one."""
    h = _fixed_iter_history(cavity)
    assert len(h) == 3 and all(np.isfinite(v) for r in h for v in r.values()), h[-1]


def test_fixed_iteration_pressure_solve_without_the_rho_exit_fails(cavity, monkeypatch):
    from ttfluid.resident import krylov

    exit_test = krylov._converged
    monkeypatch.setattr(krylov, "_converged", lambda r, r0, c, rho=None, floor=None: exit_test(r, r0, c))
    h = _fixed_iter_history(cavity)
    assert not all(np.isfinite(v) for r in h for v in r.values())


def _emulated(cavity, n, scheme, start=None):
    """n steps of the cavity on the emulator of the device program (fp32), linear solves to 1e-7."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = cavity / "system" / "fvSchemes"
    f.write_text(f.read_text().replace("Euler", scheme))
    f = cavity / "system" / "fvSolution"
    f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = PimpleFoam(str(cavity), backend="ell", dtype=np.float32, **QUIET)
    me = MachineEmu(Machine(build(s, n, start=start), s.mesh, 16, log=lambda *a: None))
    me.run()
    return me.state()


@pytest.mark.parametrize("scheme,ok", [("backward", True), ("Euler", False)])
def test_backward_on_the_device_program(cavity, scheme, ok):
    """backward in the traced program: the level before the old one is extra state (U, its patch values, the flux),
    and the first step is Euler through a weight on the step counter. Against OpenFOAM's backward run after 5
    steps; the same program with Euler is the control and misses the bar by far."""
    ref = np.load(DATA / "cavity_backward_v2412.npz")
    st = _emulated(cavity, 5, scheme)
    assert ("U_00" in st and "phi_00" in st) == ok
    err = max(maxrel(np.asarray(st[f], float).reshape(ref[f"0.025/{f}"].shape), ref[f"0.025/{f}"]) for f in ("U", "p"))
    print(scheme, err)
    assert (err < 5e-6) == ok and (ok or err > 1e-3)


def test_a_run_from_a_saved_state_stays_second_order(cavity):
    """backward across a saved state (fp32, emulator): two steps, save, two steps against four steps. The level
    before the old one and the count of steps done come along, so the first step of the second run is second order.
    Without the count that step is Euler, and that is the control."""
    whole, half = _emulated(cavity, 4, "backward"), _emulated(cavity, 2, "backward")
    again = _emulated(cavity, 2, "backward", half)
    err = max(maxrel(np.asarray(again[f], float), np.asarray(whole[f], float)) for f in ("U", "p", "U_00", "phi"))
    lost = _emulated(cavity, 2, "backward", {n: v for n, v in half.items() if n != "steps"})
    bad = maxrel(np.asarray(lost["U"], float), np.asarray(whole["U"], float))
    print(err, bad)
    assert err < 1e-5 and bad > 1e-4


@pytest.mark.parametrize("model,ck,ok", [("Smagorinsky", None, True), ("Smagorinsky", "Ck 0.1", False),
                                         ("WALE", None, True), ("WALE", "Cw 0.3", False),
                                         ("kEqn", None, True), ("kEqn", "Ck 0.1", False)])
def test_les_on_the_device_program(pitz_les, model, ck, ok):
    """The traced program (fp32, emulator) after 2 steps against OpenFOAM's nut: the model is arithmetic on grad U,
    no solve. The same program with another model coefficient is the control (Ck cancels in WALE's nut, so Cw)."""
    _set_les(pitz_les, model, f"{model}Coeffs {{ {ck}; }}" if ck else "")
    err = _les_emulated_error(pitz_les, LES_REF[model])["nut"]
    print(model, ck, err)
    assert (err < 5e-4) == ok and (ok or err > 1e-2)


@pytest.mark.parametrize("model,ok", [("dynamicKEqn", True), ("kEqn", False)])
def test_les_dynamic_keqn_traced_in_fp64(pitz_les, model, ok):
    """The traced dynamicKEqn program is the model: traced and emulated in float64 it follows OpenFOAM's nut after 2
    steps in every cell as the CPU solver does. kEqn's constant coefficients are the control. In fp32 the worst
    cell is not a grade two steps after the impulsive start: most of the domain is uniform below fp32's resolution
    of U and the coefficient is a ratio of variances there (the fp32 CPU solver is 0.2 of max nut off in 5 % of
    the cells, with a median of 7.5e-8)."""
    _set_les(pitz_les, model, DYNAMIC if ok else "")
    err = _les_emulated_error(pitz_les, LES_REF["dynamicKEqn"], dtype=np.float64)["nut"]
    print(model, "fp64 trace", err)
    assert (err < 1e-5) == ok and (ok or err > 1e-2)


def _les_emulated_error(case, ref, dtype=np.float32):
    """Two steps of the LES case on the emulator of the device program (fp32, solves to 1e-7) against OpenFOAM.
    With dtype float64 the trace itself is checked: the case's 1e-14 tolerances stay."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build

    f = case / "system" / "fvSolution"
    if dtype == np.float32:
        f.write_text(f.read_text().replace("1e-14", "1e-7"))
    s = PimpleFoam(str(case), backend="ell", dtype=dtype, **QUIET)
    me = MachineEmu(Machine(build(s, 2), s.mesh, 16, log=lambda *a: None))
    me.run()
    ref, st = np.load(DATA / "pitz_les" / ref), me.state()
    return {f: maxrel(np.asarray(st[f], float).reshape(ref[f].shape), ref[f]) for f in ("U", "nut")}


@pytest.mark.parametrize("scheme", ["LUST", "linearUpwind"])
def test_lust_on_the_device_program(pitz_les, scheme):
    """Graded on nut like the models above (U is 4.6e-4 here, the fp32 CPU solver 3.6e-4: the impulsive start)."""
    _set_div_u(pitz_les, scheme)
    err = _les_emulated_error(pitz_les, "step2_lust_v2412.npz")
    print(scheme, err)
    assert (err["nut"] < 5e-4) == (scheme == "LUST") and (scheme == "LUST" or err["U"] > 1e-2)

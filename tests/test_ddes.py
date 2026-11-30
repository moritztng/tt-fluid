"""SpalartAllmarasDDES and kOmegaSSTDDES against OpenFOAM v2412 fp64 (both face and ell backends) and on the fp32
emulator, with failing arms (fd forced to 0) and dictionary refusals."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import machine, memu, program
from ttfluid.solver.pimple import PimpleFoam
from ttfluid.solver.turbulence import KOmegaSSTDDES, SpalartAllmarasDDES

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
QUIET = dict(log=lambda *a, **k: None)


def maxrel(x, ref):
    return float(np.abs(x - ref).max() / np.abs(ref).max())


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "ddes_v2412.npz")


def _make_case(tmp_path, model, delta, extra="", u_div="Gauss limitedLinearV 1", tol_p="1e-14", tol_u="1e-14"):
    is_sa = "SpalartAllmaras" in model
    case = tmp_path / f"{model}_{delta}"
    shutil.copytree(ROOT / "cases/pitzDaily", case)
    shutil.rmtree(case / "0")
    shutil.copytree(DATA / ("ddes_sa_t0" if is_sa else "ddes_sst_t0"), case / "0")
    t_divs = ("div(phi,nuTilda) Gauss limitedLinear 1;" if is_sa
              else "div(phi,k) Gauss limitedLinear 1;\n    div(phi,omega) Gauss limitedLinear 1;")
    (case / "system/fvSchemes").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\n"
        "ddtSchemes { default Euler; }\n"
        "gradSchemes { default Gauss linear; }\n"
        f"divSchemes {{ default none; div(phi,U) {u_div}; {t_divs} div((nuEff*dev2(T(grad(U))))) Gauss linear; }}\n"
        "laplacianSchemes { default Gauss linear corrected; }\n"
        "interpolationSchemes { default linear; }\n"
        "snGradSchemes { default corrected; }\n"
        "wallDist { method meshWave; }\n"
    )
    (case / "system/fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
        f"solvers {{ p {{ solver PCG; preconditioner DIC; tolerance {tol_p}; relTol 0; maxIter 2000; }}\n"
        "  pFinal { $p; }\n"
        f'  "(U|nuTilda|k|omega).*" {{ solver PBiCGStab; preconditioner DILU; tolerance {tol_u}; relTol 0; maxIter 2000; }} }}\n'
        "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }\n"
        'relaxationFactors { equations { ".*" 1; } }\n'
    )
    (case / "system/controlDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "application pimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 2e-5; deltaT 1e-5;\n"
        "writeControl timeStep; writeInterval 1; purgeWrite 0; writeFormat ascii; writePrecision 16;\n"
        "writeCompression off; timeFormat general; timePrecision 12; runTimeModifiable true;\n"
    )
    (case / "constant/turbulenceProperties").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\n"
        f"simulationType LES;\nLES {{ LESModel {model}; turbulence on; printCoeffs on; delta {delta}; {extra} }}\n"
    )
    return case


def _grade_steps(case, ref, prefix, fields, backend="ell"):
    s = PimpleFoam(case, backend=backend, dtype=np.float64, **QUIET)
    worst = {}
    for step in (1, 2):
        s.step()
        for f in fields:
            got = getattr(s, f).internal if f in ("U", "p") else getattr(s.turb, f).internal
            worst[f] = max(worst.get(f, 0.0), maxrel(got, ref[f"{prefix}/{step}/{f}"]))
    return worst


@pytest.mark.parametrize("delta,extra,prefix", [
    ("cubeRootVol", "cubeRootVolCoeffs { deltaCoeff 1; }", "sa_crv"),
    ("maxDeltaxyz", "maxDeltaxyzCoeffs { deltaCoeff 2; }", "sa_max"),
    ("maxDeltaxyzCubeRoot",
     "maxDeltaxyzCubeRootCoeffs { maxDeltaxyzCoeffs { deltaCoeff 2; } cubeRootVolCoeffs { deltaCoeff 1; } }",
     "sa_maxcrv"),
])
def test_sa_ddes_vs_openfoam(tmp_path, ref, monkeypatch, delta, extra, prefix):
    case = _make_case(tmp_path, "SpalartAllmarasDDES", delta, extra)
    fields = ("U", "p", "nuTilda", "nut")
    worst = _grade_steps(case, ref, prefix, fields, backend="ell")
    assert max(worst.values()) < 1e-9, worst
    # Failing arm: fd forced to 0 (pure RANS SA) must fail by orders of magnitude
    monkeypatch.setattr(SpalartAllmarasDDES, "ddes_fd_scale", 0.0)
    bad = _grade_steps(case, ref, prefix, fields, backend="ell")
    assert max(bad["nuTilda"], bad["nut"]) > 1e-3, bad


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_sa_ddes_face_and_ell_vs_openfoam(tmp_path, ref, backend):
    case = _make_case(tmp_path, "SpalartAllmarasDDES", "cubeRootVol", "cubeRootVolCoeffs { deltaCoeff 1; }",
                      u_div="Gauss linearUpwind grad(U)")
    worst = _grade_steps(case, ref, "sa_face", ("U", "p", "nuTilda", "nut"), backend=backend)
    assert max(worst.values()) < 1e-9, worst


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_sst_ddes_vs_openfoam(tmp_path, ref, monkeypatch, backend):
    u_div = "Gauss linearUpwind grad(U)" if backend == "face" else "Gauss limitedLinearV 1"
    prefix = "sst_face" if backend == "face" else "sst_crv"
    case = _make_case(tmp_path, "kOmegaSSTDDES", "cubeRootVol", "cubeRootVolCoeffs { deltaCoeff 1; }", u_div=u_div)
    fields = ("U", "p", "k", "omega", "nut")
    worst = _grade_steps(case, ref, prefix, fields, backend=backend)
    assert max(worst.values()) < 1e-9, worst
    if backend == "ell":
        monkeypatch.setattr(KOmegaSSTDDES, "ddes_fd_scale", 0.0)
        bad = _grade_steps(case, ref, prefix, fields, backend="ell")
        assert max(bad["k"], bad["nut"]) > 1e-3, bad


@pytest.mark.parametrize("model,delta,extra,fields,cls", [
    ("SpalartAllmarasDDES", "cubeRootVol", "cubeRootVolCoeffs { deltaCoeff 1; }", ("U", "p", "nuTilda", "nut"),
     SpalartAllmarasDDES),
    ("SpalartAllmarasDDES", "maxDeltaxyz", "maxDeltaxyzCoeffs { deltaCoeff 2; }", ("U", "p", "nuTilda", "nut"),
     SpalartAllmarasDDES),
    ("kOmegaSSTDDES", "cubeRootVol", "cubeRootVolCoeffs { deltaCoeff 1; }", ("U", "p", "k", "omega", "nut"),
     KOmegaSSTDDES),
])
def test_ddes_emulator_fp32(tmp_path, monkeypatch, model, delta, extra, fields, cls):
    case = _make_case(tmp_path, model, delta, extra, tol_p="1e-6", tol_u="1e-7")
    s64 = PimpleFoam(case, backend="ell", dtype=np.float64, **QUIET)
    for _ in range(2):
        s64.step()
    ref64 = {f: (getattr(s64, f).internal if f in ("U", "p") else getattr(s64.turb, f).internal) for f in fields}

    def run_emu():
        s32 = PimpleFoam(case, backend="ell", dtype=np.float32, **QUIET)
        me = memu.MachineEmu(machine.Machine(program.build(s32, 2), s32.mesh, 16, log=lambda *a: None))
        me.run()
        st = me.state()
        return {f: maxrel(st[f], ref64[f]) for f in fields}

    errs = run_emu()
    assert max(errs.values()) < 5e-4, errs
    monkeypatch.setattr(cls, "ddes_fd_scale", 0.0)
    bad = run_emu()
    assert max(bad.values()) > 1e-3, bad


@pytest.mark.parametrize("model,delta,extra,match", [
    ("SpalartAllmarasDDES", "vanDriest", "", "LES delta vanDriest"),
    ("SpalartAllmarasDDES", "cubeRootVol", "SpalartAllmarasDDESCoeffs { shielding ZDES2020; }", "ZDES2020"),
    ("SpalartAllmarasDDES", "cubeRootVol", "SpalartAllmarasDDESCoeffs { useSigma true; }", "useSigma"),
    ("SpalartAllmarasDDES", "cubeRootVol", "SpalartAllmarasDDESCoeffs { lowReCorrection false; }", "lowReCorrection"),
    ("SpalartAllmarasDDES", "cubeRootVol", "SpalartAllmarasDDESCoeffs { ft2 true; }", "ft2"),
    ("kOmegaSSTDDES", "cubeRootVol", "kOmegaSSTDDESCoeffs { useSigma true; }", "useSigma"),
])
def test_ddes_unsupported_options_refused(tmp_path, model, delta, extra, match):
    case = _make_case(tmp_path, model, delta, extra)
    with pytest.raises(NotImplementedError, match=match):
        PimpleFoam(case, backend="ell", dtype=np.float64, **QUIET)

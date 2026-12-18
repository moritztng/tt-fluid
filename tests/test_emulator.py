"""The whole device pipeline on the CPU: trace, lower, encode and run pitzDaily on the emulator of the device program
(the exact reference a device run is checked against), for one Blackhole chip, two and a 2x2 block of four."""
import pickle
import shutil
import sys
from pathlib import Path

import pytest

from conftest import set_model
from ttfluid import cli

# initial residuals of iteration 3 with the stock tutorial dictionaries (U and turbulence by the Jacobi smoother,
# since the tutorial asks for smoothSolver). Each chip count partitions the mesh
# differently, so their fp32 reductions run in a different order and the residuals differ by ~1 %. Re-baselined when
# grad/div_tensor stopped dropping the (sum Sf) T_self term: the same program run in float64 then reads omega 0.0908,
# k 0.1679, p 0.1935 at iteration 3 against the float64 host solver's 0.0893, 0.1668, 0.1937 (with the term dropped:
# 0.0742, 0.1908, 0.1906).
LAST = {1: {"U": 0.24130675196647644, "p": 0.1439218521118164, "omega": 0.05188392847776413, "k": 0.17086628079414368},
        2: {"U": 0.24087555706501007, "p": 0.14196982979774475, "omega": 0.05285682901740074, "k": 0.17191405594348907},
        4: {"U": 0.23969565331935883, "p": 0.14179633557796478, "omega": 0.05237331986427307, "k": 0.17074136435985565}}


@pytest.mark.parametrize("chips", [1, 2, 4])
def test_emulator_pitzdaily(tmp_path, monkeypatch, chips):
    case = Path(__file__).resolve().parents[1] / "cases" / "pitzDaily"
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "3", "--chips", str(chips), "--out", str(tmp_path / "r.jsonl"),
                  "--", "--ref", str(tmp_path / "ref.pkl")])
    history, state = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    assert len(history) == 3
    for k, v in LAST[chips].items():
        assert history[-1][k] == pytest.approx(v, rel=1e-5)
    assert all(state[n].dtype.kind == "f" for n in state if hasattr(state[n], "dtype"))


def test_emulator_cavity_time_steps(tmp_path, monkeypatch):
    """icoFoam on the emulator against the fp32 host solver, three time steps of the cavity tutorial. Both sides solve
    to 1e-7 with relTol 0: at the tutorial's relTol 0.05 the two stop on different iterates and differ at 4e-3 in U,
    which is solver tolerance and not arithmetic, and which this bar would fail."""
    import re
    import shutil

    import numpy as np

    from ttfluid.solver.pimple import PimpleFoam

    case = tmp_path / "cavity"
    shutil.copytree(Path(__file__).resolve().parents[1] / "cases" / "cavity", case)
    f = case / "system" / "fvSolution"
    text = re.sub(r"tolerance\s+[^;]+;", "tolerance 1e-7;", f.read_text())
    f.write_text(re.sub(r"relTol\s+[^;]+;", "relTol 0;", text))
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "3", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, state = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    assert len(history) == 3
    host = PimpleFoam(str(case), backend="ell", dtype=np.float32, log=lambda *a, **k: None)
    for _ in range(3):
        host.step()
    for name, field, bar in (("U", host.U, 2e-6), ("p", host.p, 5e-6)):
        ref = np.asarray(field.internal, float)
        assert np.abs(np.asarray(state[name], float) - ref).max() / np.abs(ref).max() < bar, name


@pytest.mark.parametrize("chips", ["1", "2"])
def test_emulator_max_reduction(tmp_path, monkeypatch, chips):
    """A maximum and a minimum over all cells in the device program, which lowers them to gathers, elementwise max and
    one sum. Two cavity steps report max(u), max(u - 2) (every value negative, so a lane left at zero would win) and
    min(u); each must equal the same reduction of the returned state bit for bit. The controls: the three differ
    from one another, from the mean and from every single-cell value a broken selection could return at the ends of
    the vector."""
    import numpy as np

    from ttfluid.solver import pimple

    orig = pimple.PimpleFoam.iterate

    def iterate(self):
        res = orig(self)
        u = self.U.internal[:, 0]
        if hasattr(u, "tr"):
            res.update(umax=u.max(), nmax=(u - 2.0).max(), umin=u.min())
        return res

    monkeypatch.setattr(pimple.PimpleFoam, "iterate", iterate)
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    case = str(Path(__file__).resolve().parents[1] / "cases" / "cavity")
    with pytest.raises(SystemExit):
        cli.main(["check", case, "-n", "2", "--chips", chips, "--out", str(tmp_path / "r.jsonl"), "--",
                  "--ref", str(tmp_path / "ref.pkl")])
    history, state = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    u = np.asarray(state["U"], np.float32)[:, 0]
    want = {"umax": u.max(), "nmax": (u - np.float32(2)).max(), "umin": u.min()}
    got = {k: np.float32(history[-1][k]) for k in want}
    assert got == want, (got, want)
    assert want["nmax"] < 0 < want["umax"] and want["umin"] < 0
    assert not {float(v) for v in want.values()} & {float(u[0]), float(u[-1]), float(u.mean()), 0.0}


def test_emulator_adjustable_time_step(tmp_path, monkeypatch):
    """pimpleFoam with adjustTimeStep on the emulator: the device program carries the time step and takes the Courant
    number as a maximum over all cells. Three steps of pitzDaily k-omega SST at maxCo 0.5 against the fp64 host
    solver, whose steps are OpenFOAM's (tests/test_transient.py); the fp32 host solver is no reference here, its
    second step is 1.7e-4 from the fp64 one in this impulsive start. The control is the time step the case file
    names, which a program without the adjustment would report."""
    import shutil

    import numpy as np

    from ttfluid.solver.pimple import PimpleFoam

    root = Path(__file__).resolve().parents[1]
    case = tmp_path / "pitzDaily"
    shutil.copytree(root / "cases" / "pitzDaily", case)
    for f in (root / "tests" / "data" / "pitz_transient" / "system").iterdir():
        shutil.copy(f, case / "system" / f.name)
    f = case / "system" / "controlDict"
    text = f.read_text()
    assert "adjustTimeStep no;" in text and "maxCo           5;" in text
    f.write_text(text.replace("adjustTimeStep no;", "adjustTimeStep yes;").replace("maxCo           5;", "maxCo 0.5;"))
    host = PimpleFoam(str(case), backend="ell", dtype=np.float64, log=lambda *a, **k: None)
    fixed, steps = host.deltaT, []
    for _ in range(3):
        host.step()
        steps.append(host.deltaT)
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "3", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, state = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    got = [h["deltaT"] for h in history]
    err = max(abs(g - s) / s for g, s in zip(got, steps))
    assert len(got) == 3 and err < 1e-4, (got, steps)
    assert max(abs(fixed - s) / s for s in steps) > 0.1, (fixed, steps)     # the control
    from ttfluid.resident import program

    with pytest.raises(NotImplementedError, match="saved state"):     # a restart would begin at the file's deltaT again
        program.build(host, start={})
    for name, field, bar in (("U", host.U, 1e-3), ("p", host.p, 1e-2)):
        ref = np.asarray(field.internal, float)
        assert np.abs(np.asarray(state[name], float) - ref).max() / np.abs(ref).max() < bar, name


# initial residuals of the last iteration on one chip: 2 iterations from OpenFOAM's iteration-1 fields for the RAS
# models, 3 from the tutorial's 0/ for laminar
LAST_MODEL = {"kEpsilon": (2, {"U": 0.194822296500206, "p": 0.15341904759407043, "epsilon": 0.10401719808578491,
                               "k": 0.17226079106330872}),
              "realizableKE": (2, {"U": 0.24785156548023224, "p": 0.1762046366930008, "epsilon": 0.06685812026262283,
                                   "k": 0.15814842283725739}),
              "SpalartAllmaras": (2, {"U": 0.2740030288696289, "p": 0.1295517086982727,
                                      "nuTilda": 0.16518466174602509}),
              "laminar": (3, {"U": 0.3003188371658325, "p": 0.24218115210533142})}


@pytest.mark.parametrize("model", list(LAST_MODEL))
def test_emulator_models(tmp_path, monkeypatch, model):
    """The other turbulence models through the same pipeline: each traces, lowers and runs on the emulator."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(Path(__file__).resolve().parents[1] / "cases" / "pitzDaily", case)
    set_model(case, model)
    n, last = LAST_MODEL[model]
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", str(n), "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, _ = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    assert len(history) == n
    assert {k for k in history[-1] if not k.startswith("its") and k != "outer"} == set(last)
    for k, v in last.items():
        assert history[-1][k] == pytest.approx(v, rel=1e-5)


@pytest.mark.parametrize("cycle", [True, False])
def test_emulator_transonic_pressure_takes_the_multigrid_cycle(tmp_path, monkeypatch, cycle):
    """squareBend's transonic pressure equation is not symmetric, so it is solved by BiCGStab; preconditioned by the
    program's multigrid cycle it needs a dozen iterations on the first step, with Jacobi (the arm) 73."""
    from ttfluid.resident import krylov
    if not cycle:
        plain = krylov.pbicgstab
        monkeypatch.setattr(krylov, "pbicgstab", lambda A, x, b, c, M=None: plain(A, x, b, c))
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(Path(__file__).parent / "data" / "squareBend"), "-n", "1", "--out", str(tmp_path / "r.jsonl"),
                  "--", "--ref", str(tmp_path / "ref.pkl")])
    history, _ = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    its = history[-1]["its4"]      # solves in order: U x 3, e, p, epsilon, k
    assert its <= 20 if cycle else its > 50


@pytest.mark.parametrize("arm", [None, "buoyancy"])
def test_emulator_buoyant_cavity_follows_the_host_solver(tmp_path, monkeypatch, arm):
    """buoyantSimpleFoam's device program (single precision, pressure held less its level) against the float64 host
    solver: three iterations of the coarse buoyantCavity, initial residuals equal to 1e-3. Without the buoyancy flux
    (the arm) p_rgh's residual is far off."""
    import numpy as np
    from ttfluid.solver import rho_simple
    from ttfluid.solver.pimple import open_case
    case = Path(__file__).parent / "data" / "buoyantCavity"
    host = open_case(case, backend="ell", log=lambda *a, **k: None)
    want = [{k: float(np.max(v)) for k, v in host.iterate().items()} for _ in range(3)]
    if arm:
        init = rho_simple.BuoyantSimpleFoam.__init__

        def no_buoyancy(self, *a, **kw):
            init(self, *a, **kw)
            self.ghf = self.ghf * 0
        monkeypatch.setattr(rho_simple.BuoyantSimpleFoam, "__init__", no_buoyancy)
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "3", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, _ = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    off = max(abs(history[i][k] / want[i][k] - 1) for i in range(3) for k in ("h", "p_rgh", "omega", "k"))
    assert off > 0.1 if arm else off < 1e-3, off


@pytest.mark.parametrize("arm", [None, "ddt"])
def test_emulator_rho_pimple_cavity_follows_the_host_solver(tmp_path, monkeypatch, arm):
    """rhoPimpleFoam's device program (single precision, pressure held less its level) against the float64 host
    solver: three time steps of the tutorial RAS/cavity, initial residuals of U, p, k and omega equal to 1e-3. h is
    left out: it varies by 0.03 J/kg on 3e5 in this case, one unit of single precision. With the time derivatives
    of the incompressible solver, ddt(U) for ddt(rho, U) (the arm), the residuals are far off."""
    import numpy as np
    from ttfluid.solver import pimple, rho_pimple
    from ttfluid.solver.pimple import open_case
    case = Path(__file__).parent / "data" / "rhoPimpleCavity"
    host = open_case(case, backend="ell", log=lambda *a, **k: None)
    want = [{k: float(np.max(v)) for k, v in host.step().items()} for _ in range(3)]
    if arm:
        monkeypatch.setattr(rho_pimple.RhoPimpleFoam, "_ddt", pimple.PimpleFoam._ddt)
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "3", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, _ = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    off = max(abs(history[i][k] / want[i][k] - 1) for i in range(3) for k in ("U", "p", "omega", "k"))
    assert off > 0.1 if arm else off < 1e-3, off


@pytest.mark.parametrize("arm", [None, "ddt"])
def test_emulator_rho_pimple_aerofoil_follows_the_host_solver(tmp_path, monkeypatch, arm):
    """The same on the tutorial RAS/aerofoilNACA0012 of rhoPimpleFoam (energy in e, a waveTransmissive outlet whose
    old patch value is program state): two time steps, initial residuals of U, e, p, k and omega equal to 1e-3. The
    temperature moves by 32 K here, so the energy's residual is resolved in single precision and is in the check."""
    import shutil
    import numpy as np
    from ttfluid.solver import pimple, rho_pimple
    from ttfluid.solver.pimple import open_case
    data = Path(__file__).parent / "data"
    case = tmp_path / "naca"
    shutil.copytree(data / "rhoPimpleNaca", case)
    (case / "constant/polyMesh").symlink_to(data / "aerofoilNACA0012/constant/polyMesh")
    host = open_case(case, backend="ell", log=lambda *a, **k: None)
    want = [{k: float(np.max(v)) for k, v in host.step().items()} for _ in range(2)]
    if arm:
        monkeypatch.setattr(rho_pimple.RhoPimpleFoam, "_ddt", pimple.PimpleFoam._ddt)
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "2", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, _ = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    off = max(abs(history[i][k] / want[i][k] - 1) for i in range(2) for k in ("U", "e", "p", "omega", "k"))
    assert off > 0.1 if arm else off < 1e-3, off


@pytest.mark.parametrize("arm", [None, "buoyancy"])
def test_emulator_buoyant_pimple_hot_room_follows_the_host_solver(tmp_path, monkeypatch, arm):
    """buoyantPimpleFoam's device program (single precision, the closed room's pressure rise kept in p) against the
    float64 host solver: two time steps of the tutorial hotRoom from OpenFOAM's state at 200 s, where the room moves.
    The fields are compared, not the residuals: U to 5e-3 of its largest magnitude, h and rho to 1e-3 of their range,
    the ceiling's temperature (the lumped mass, one unit of single precision at 300 K is 3e-5 K) to 1e-4 K. Without
    the buoyancy flux (the arm) U is far off. The gate stops at two steps: single precision carries rho to seven
    digits and the buoyancy term multiplies its face difference by g h, so later steps differ by that noise."""
    import tarfile
    import numpy as np
    from ttfluid.solver import rho_simple
    from ttfluid.solver.pimple import open_case
    data = Path(__file__).parent / "data"
    case = tmp_path / "hotRoom"
    shutil.copytree(data / "hotRoom", case)
    shutil.rmtree(case / "0")
    with tarfile.open(data / "hotRoom_t200.tgz") as t:
        t.extractall(case / "0", filter="data")
    host = open_case(case, backend="ell", log=lambda *a, **k: None)
    for _ in range(2):
        host.step()
    th = host.thermo
    want = {"U": host.U.internal, "h": th.he.internal, "rho": host.rho, "T.ceiling": th.T.bc["ceiling"].value}
    if arm:
        init = rho_simple.BuoyantSimpleFoam.__init__

        def no_buoyancy(self, *a, **kw):
            init(self, *a, **kw)
            self.ghf = self.ghf * 0
        monkeypatch.setattr(rho_simple.BuoyantSimpleFoam, "__init__", no_buoyancy)
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "2", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    _, state = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    off = {k: float(np.abs(np.asarray(state[k], float).reshape(np.shape(v)) - v).max()) for k, v in want.items()}
    off["U"] /= float(np.abs(want["U"]).max())
    for k in ("h", "rho"):
        off[k] /= float(np.ptp(want[k]))
    if arm:
        assert off["U"] > 5e-2, off
    else:
        assert off["U"] < 5e-3 and off["h"] < 1e-3 and off["rho"] < 1e-3 and off["T.ceiling"] < 1e-4, off


@pytest.mark.parametrize("arm", [None, "euler", "consistent"])
def test_emulator_rho_pimple_les_backward_follows_the_host_solver(tmp_path, monkeypatch, arm):
    """rhoPimpleFoam LES/pitzDaily (kEqn, three outer correctors, eConst, LUST on e) with ddtSchemes backward as a
    device program: the density, pressure, kinetic energy and the outlet's patch pressure before the old level are
    program state. Three steps. The fields against the float64 host: U 1.4e-6 and k 4.3e-7 of their largest value
    (bar 5e-6), p 1.5e-5, T 4.2e-5 and rho 2.8e-5 of their range (bar 1e-4). The initial residuals of p and k equal
    the host's to 5e-4 (measured 2e-4); those of U and e, 3e-7 and 1e-5, are below what single precision resolves
    of them and are left out. With Euler's
    weights in the device program (the arm) k's residual is 4.6e-3 off and the fields up to 2.0e-3 (p). The inlet is a fixed
    value: turbulentInlet draws other numbers on the device."""
    import shutil
    import numpy as np
    from ttfluid.solver import rho_pimple
    from ttfluid.solver.pimple import open_case
    case = tmp_path / "les"
    shutil.copytree(Path(__file__).parent / "data" / "rhoPimpleLes", case)
    for f, pairs in (("system/fvSchemes", (("default Euler;", "default backward;"),
                                           ("div(phi,e) Gauss limitedLinear 1;", "div(phi,e) Gauss LUST grad(e);"))),
                     ("constant/thermophysicalProperties", (("hConst", "eConst"), ("Cp 999.7;", "Cv 712;")))):
        t = (case / f).read_text()
        for old, new in pairs:
            assert old in t
            t = t.replace(old, new)
        (case / f).write_text(t)
    if arm == "consistent":      # PIMPLE consistent yes: the same bars
        f = case / "system/fvSolution"
        f.write_text(f.read_text().replace("nOuterCorrectors 3;", "nOuterCorrectors 3; consistent yes;"))
    host = open_case(case, backend="ell", log=lambda *a, **k: None)
    want = [{k: float(np.max(v)) for k, v in host.step().items()} for _ in range(3)]
    if arm == "euler":
        monkeypatch.setattr(rho_pimple.RhoPimpleFoam, "_ddt_coeffs", lambda self: (1.0, 1.0, 0.0))
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        cli.main(["check", str(case), "-n", "3", "--out", str(tmp_path / "r.jsonl"), "--", "--ref", str(tmp_path / "ref.pkl")])
    history, state = pickle.load(open(tmp_path / "ref.pkl", "rb"))
    off = max(abs(history[i][k] / want[i][k] - 1) for i in range(3) for k in ("p", "k"))
    level = type(host).device_level(case)      # the device holds p less the case's level
    fields = {"U": host.U.internal, "k": host.turb.k.internal, "p": host.p.internal - level,
              "T": host.thermo.T.internal, "rho": host.rho}
    err = {n: float(np.abs(np.asarray(state[n], float).reshape(h.shape) - h).max() / (np.abs(h).max() if n in "Uk" else np.ptp(h)))
           for n, h in fields.items()}
    if arm == "euler":
        assert off > 2e-3 and max(err.values()) > 3e-4, (off, err)
    else:
        assert off < 5e-4 and max(err.values()) < 1e-4 and max(err["U"], err["k"]) < 5e-6, (off, err)

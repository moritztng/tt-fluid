"""pressureInletOutletVelocity with flow entering and leaving through one patch, against OpenFOAM v2412: the porous
simpleCar case of test_porosity.py (shipped coefficients, laminar, every solve to 1e-13) with its upper wall turned into
an open patch (pressureInletOutletVelocity, p fixed 0). OpenFOAM's flux enters through 131, 128 and 128 of that patch's
225 faces after iterations 1, 2 and 3 (tests/data/simpleCarOpen_v2412.npz).

totalPressure: the same case with p totalPressure (p0 0) on the open patch (simpleCarOpenTP_v2412.npz).

inletOutlet with inflow: the same open patch with k-omega SST, k and omega inletOutlet on it (inletValue 0.2 and 5),
turned DarcyForchheimer zone. OpenFOAM restarted from its own iteration-1 fields and flux (tests/data/simpleCarOpenSST),
two iterations (simpleCarOpenSST_v2412.npz): a restart, because the patch's valueFraction is not in the files and both
codes then start it at zero.

flowRateInletVelocity: the porous case as shipped with its inlet given as a volumetric flow rate
(simpleCarFlow_v2412.npz)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import fields
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"
P = fields.PressureInletOutletVelocity


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "simpleCarOpen_v2412.npz")


def make(tmp_path):
    c = tmp_path / "simpleCarOpen"
    shutil.copytree(DATA / "simpleCarPorous", c)
    shutil.copy(c / "system/fvOptions.shipped", c / "system/fvOptions")
    for f in ("0/U", "0/p", "constant/polyMesh/boundary"):
        shutil.copy(c / (f + ".open"), c / f)
    return c


def run(case, ref):
    s = SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)
    err, inflow = 0.0, []
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"open/{it}/{name}"]
            err = max(err, np.abs(x - r).max() / np.abs(r).max())
        # the outlet (all outflow) and the open patch carry the same conditions and are merged into one run
        name = next((new for new, parts in s.mesh.merged.items() if "upperWall" in [n for n, _ in parts]), "upperWall")
        inflow.append(int((s.ops.patch_flux(s.phi, name) < 0).sum()))
    return err, inflow


def test_open_patch(tmp_path, ref):
    err, inflow = run(make(tmp_path), ref)
    assert inflow == [int((ref[f"open/{it}/phi_top"] < 0).sum()) for it in (1, 2, 3)] == [131, 128, 128]
    assert err < 1e-9


def test_arm_zero_gradient_everywhere(tmp_path, ref, monkeypatch):
    """The condition without its inflow side (what this patch type was before) misses OpenFOAM."""
    monkeypatch.setattr(P, "_w", lambda self: None)
    assert run(make(tmp_path), ref)[0] > 1e-4


def test_arm_inflow_fixed_to_zero(tmp_path, ref, monkeypatch):
    """Inflow faces with the whole velocity fixed to zero, not only its tangential part."""
    monkeypatch.setattr(P, "_tangential", lambda self: self.internal())
    assert run(make(tmp_path), ref)[0] > 1e-4


def test_tangential_velocity_refused(tmp_path):
    c = make(tmp_path)
    u = (c / "0/U").read_text().replace("type pressureInletOutletVelocity;",
                                        "type pressureInletOutletVelocity; tangentialVelocity uniform (1 0 0);")
    (c / "0/U").write_text(u)
    with pytest.raises(NotImplementedError, match="tangentialVelocity"):
        SimpleFoam(c, turbulence=False, backend="ell", log=lambda *a, **k: None)


def run_total_pressure(tmp_path):
    """The open patch with p totalPressure (p0 0) instead of a fixed 0: iterations 1-3, simpleCarOpenTP_v2412.npz."""
    c = make(tmp_path)
    shutil.copy(c / "0/p.opentp", c / "0/p")
    ref = np.load(DATA / "simpleCarOpenTP_v2412.npz")
    s = SimpleFoam(c, turbulence=False, backend="ell", log=lambda *a, **k: None)
    err = 0.0
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"{it}/{name}"]
            err = max(err, np.abs(x - r).max() / np.abs(r).max())
    return err


def test_total_pressure(tmp_path):
    assert run_total_pressure(tmp_path) < 1e-9


def test_arm_total_pressure_as_static(tmp_path, monkeypatch):
    """The dynamic head never subtracted on inflow faces: a fixed static pressure p0."""
    monkeypatch.setattr(fields.TotalPressure, "update_coeffs", lambda self: None)
    assert run_total_pressure(tmp_path) > 1e-4


def test_arm_total_pressure_patch_not_relaxed(tmp_path, monkeypatch):
    """p.relax() relaxes the patch value with the cells; leaving it out misses OpenFOAM."""
    monkeypatch.setattr(fields.TotalPressure, "relax", lambda self, prev, alpha: None)
    assert run_total_pressure(tmp_path) > 1e-4


def make_sst(tmp_path):
    c = tmp_path / "simpleCarOpenSST"
    shutil.copytree(DATA / "simpleCarOpenSST", c)
    shutil.copytree(DATA / "simpleCarPorous/constant/polyMesh", c / "constant/polyMesh")
    shutil.copy(c / "constant/polyMesh/boundary.open", c / "constant/polyMesh/boundary")
    return c


def run_sst(case):
    ref = np.load(DATA / "simpleCarOpenSST_v2412.npz")
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    err = {}
    for it in (1, 2):
        s.iterate()
        for name, f in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("omega", s.turb.omega), ("nut", s.turb.nut)):
            r = ref[f"{it}/{name}"]
            err[name] = max(err.get(name, 0.0), np.abs(f.internal - r).max() / np.abs(r).max())
    return err


def test_inlet_outlet_with_inflow(tmp_path):
    assert max(run_sst(make_sst(tmp_path)).values()) < 1e-8


def test_arm_inlet_outlet_as_zero_gradient(tmp_path, monkeypatch):
    """The inflow fraction never refreshed: zeroGradient on every face, what inletOutlet was before."""
    monkeypatch.setattr(fields.InletOutlet, "update_coeffs", lambda self: None)
    assert run_sst(make_sst(tmp_path))["k"] > 1e-4


def test_arm_inflow_fraction_always_current(tmp_path, monkeypatch):
    """The fraction taken from the current flux at every use: grad(k) must see the stored one."""
    monkeypatch.setattr(fields.InletOutlet, "_w", lambda self: fields._inflow(self))
    assert run_sst(make_sst(tmp_path))["k"] > 1e-5


@pytest.mark.parametrize("rate, key, value", [
    ("volumetricFlowRate { type coded; name q; }", "inlet volumetricFlowRate", "type coded"),
    ("volumetricFlowRate table ((0 1) (1 2));", "inlet volumetricFlowRate", "table"),
    ("volumetricFlowRate 0.9; extrapolateProfile yes;", "inlet extrapolateProfile", "yes")])
def test_flow_rate_that_is_not_a_constant_is_refused_by_entry(tmp_path, rate, key, value):
    """squareBendLiq ships massFlowRate as a coded Function1: named by file, key and value, not a bare error."""
    from ttfluid.solver.supported import Refused
    c = tmp_path / "simpleCarFlow"
    shutil.copytree(DATA / "simpleCarPorous", c)
    shutil.copy(c / "system/fvOptions.shipped", c / "system/fvOptions")
    u = (c / "0/U").read_text()
    (c / "0/U").write_text(u.replace("type            fixedValue;", "type flowRateInletVelocity;\n        " + rate, 1))
    with pytest.raises(Refused) as e:
        SimpleFoam(c, turbulence=False, backend="ell", log=lambda *a, **k: None)
    assert e.value.entries[0][0] == "0/U" and e.value.entries[0][1] == key and e.value.entries[0][2].startswith(value)


def run_flow_rate(tmp_path):
    """The shipped porous car with the inlet as flowRateInletVelocity, 0.9 m3/s = 3 m/s, over a file value of 10 m/s:
    iterations 1-3, simpleCarFlow_v2412.npz."""
    c = tmp_path / "simpleCarFlow"
    shutil.copytree(DATA / "simpleCarPorous", c)
    shutil.copy(c / "system/fvOptions.shipped", c / "system/fvOptions")
    u = (c / "0/U").read_text()
    new = u.replace("type            fixedValue;", "type            flowRateInletVelocity;\n        volumetricFlowRate 0.9;", 1)
    assert new != u
    (c / "0/U").write_text(new)
    ref = np.load(DATA / "simpleCarFlow_v2412.npz")
    s = SimpleFoam(c, turbulence=False, backend="ell", log=lambda *a, **k: None)
    assert type(s.U.bc["inlet"]) is fields.FlowRateInletVelocity
    err = 0.0
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"{it}/{name}"]
            err = max(err, np.abs(x - r).max() / np.abs(r).max())
    return err


def test_flow_rate_inlet(tmp_path):
    assert run_flow_rate(tmp_path) < 1e-9


def test_arm_flow_rate_keeps_file_value(tmp_path, monkeypatch):
    monkeypatch.setattr(fields.FlowRateInletVelocity, "update_coeffs", lambda self: None)
    assert run_flow_rate(tmp_path) > 1e-2


def test_arm_flow_rate_set_before_first_flux(tmp_path, monkeypatch):
    """OpenFOAM makes the first flux from the file's value; the rate applies from the first matrix on."""
    init = fields.FlowRateInletVelocity.__init__

    def early(self, *a):
        init(self, *a)
        self.value = self.target.copy()
    monkeypatch.setattr(fields.FlowRateInletVelocity, "__init__", early)
    assert run_flow_rate(tmp_path) > 1e-4


def test_arm_flow_rate_set_after_first_gradient(tmp_path, monkeypatch):
    """The momentum matrix is built before grad(U) is taken, so the first gradient already sees the rate."""
    from ttfluid.solver import ops
    grad, seen = ops.EllOps.grad, []

    def late(self, f, *a, **kw):
        b = f.bc.get("inlet")
        if isinstance(b, fields.FlowRateInletVelocity) and not seen:
            seen.append(1)
            now, b.value = b.value, np.broadcast_to([10.0, 0.0, 0.0], b.value.shape).astype(b.value.dtype)
            try:
                return grad(self, f, *a, **kw)
            finally:
                b.value = now
        return grad(self, f, *a, **kw)
    monkeypatch.setattr(ops.EllOps, "grad", late)
    assert run_flow_rate(tmp_path) > 1e-7

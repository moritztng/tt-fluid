"""fvOptions meanVelocityForce: the pressure gradient that holds the mean velocity of a cell zone, in simpleFoam and
in pisoFoam and pimpleFoam; and what else fvOptions does to a transient momentum equation."""
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
HEAD = "FoamFile { version 2.0; format %s; class %s; object %s; }\n"
FORCE = "momentumSource { type meanVelocityForce; %s fields (U); Ubar (10 0 0); }\n"


def _solver(tmp_path, selection="selectionMode all;"):
    from ttfluid.solver.simple import SimpleFoam
    case = tmp_path / "pitzDaily"
    shutil.copytree(REPO / "cases" / "pitzDaily", case)
    (case / "system/fvOptions").write_text(HEAD % ("ascii", "dictionary", "fvOptions") + FORCE % selection)
    return case, lambda: SimpleFoam(case, backend="ell", dtype=np.float64, log=lambda *a, **k: None)


def _mean(s):
    return float((s.mean_force[-1] * np.asarray(s.U.internal)[:, 0]).sum())


def test_the_mean_velocity_of_the_zone_is_the_one_asked_for(tmp_path, monkeypatch):
    """After every iteration the volume average of U along Ubar is |Ubar|, and the gradient that did it is carried to
    the next one. Without the correction of U (the control) the average is somewhere else."""
    from ttfluid.solver.simple import SimpleFoam
    _, make = _solver(tmp_path)
    s = make()
    for _ in range(2):
        s.iterate()
        assert _mean(s) == pytest.approx(10.0, rel=1e-12)
    assert float(np.max(s.gradP0)) != 0.0
    assert [h[0] for h in s.state_holders()] == ["meanVelocityForce.gradP0", "meanVelocityForce.dGradP"]
    monkeypatch.setattr(SimpleFoam, "_correct_mean_force", lambda self: None)
    c = make()
    c.iterate()
    assert abs(_mean(c) - 10.0) > 1e-3


@pytest.mark.parametrize("binary", [False, True])
def test_the_force_acts_on_its_cell_zone_only(tmp_path, binary):
    """selectionMode cellZone, the zone read from an ascii or a binary cellZones file: the average is taken over the
    zone's cells and no other cell is in it."""
    case, make = _solver(tmp_path, "selectionMode cellZone; cellZone front;")
    labels = np.arange(0, 600, 3, dtype=np.int32)
    body = b"(" + labels.tobytes() + b")" if binary else ("(" + " ".join(map(str, labels)) + ")").encode()
    (case / "constant/polyMesh/cellZones").write_bytes(
        (HEAD % ("binary" if binary else "ascii", "regIOobject", "cellZones")).encode()
        + b"1\n(\nfront\n{\n    type cellZone;\ncellLabels      List<label> \n" + str(len(labels)).encode() + b"\n" + body
        + b"\n;\n}\n)\n")
    s = make()
    w = s.mean_force[-1]
    assert np.flatnonzero(w).tolist() == labels.tolist() and float(w.sum()) == pytest.approx(1.0)
    s.iterate()
    assert _mean(s) == pytest.approx(10.0, rel=1e-12)


def test_a_zone_the_mesh_does_not_have_is_named(tmp_path):
    _, make = _solver(tmp_path, "selectionMode cellZone; cellZone nowhere;")
    with pytest.raises(ValueError, match="nowhere"):
        make()


DAMP = "limitU { type velocityDampingConstraint; selectionMode all; UMax 1; }\n"


def _transient(tmp_path, application, options):
    from ttfluid.solver.pimple import PimpleFoam
    case = tmp_path / application
    shutil.copytree(REPO / "cases" / "pitzDaily", case)
    for f in (REPO / "tests/data/pitz_transient/system").iterdir():
        shutil.copy(f, case / "system" / f.name)
    f = case / "system/controlDict"
    f.write_text(f.read_text().replace("pimpleFoam", application))
    if application != "pimpleFoam":
        f = case / "system/fvSolution"
        f.write_text(f.read_text().replace("PIMPLE", "PISO"))
    if options:
        (case / "system/fvOptions").write_text(HEAD % ("ascii", "dictionary", "fvOptions") + options)
    return PimpleFoam(case, backend="ell", dtype=np.float64, log=lambda *a, **k: None)


@pytest.mark.parametrize("application", ["pisoFoam", "pimpleFoam"])
def test_a_transient_step_holds_the_mean_velocity(tmp_path, application):
    s = _transient(tmp_path, application, FORCE % "selectionMode all;")
    for _ in range(2):
        s.step()
        assert _mean(s) == pytest.approx(10.0, rel=1e-12)
    assert float(np.max(np.abs(s.gradP0))) != 0.0


def test_a_transient_step_applies_the_velocity_damping(tmp_path):
    """The inlet is 10 m/s and UMax 1: from the second step on (the first starts at rest) the constrained step is
    another step. It was the same one, the constraint read and never applied."""
    a, b = _transient(tmp_path / "a", "pimpleFoam", DAMP), _transient(tmp_path / "b", "pimpleFoam", "")
    for s in (a, a, b, b):
        s.step()
    assert float(np.max(np.abs(a.U.internal - b.U.internal))) > 1e-3


def test_icofoam_reads_no_fvoptions(tmp_path):
    """OpenFOAM's icoFoam never opens the file, so a case that has one would run differently here."""
    from ttfluid.solver.supported import Refused
    with pytest.raises(Refused, match="no fvOption with icoFoam"):
        _transient(tmp_path, "icoFoam", DAMP)


def test_compressed_field_files_are_read(tmp_path):
    """periodicPlaneChannel ships 0/U.gz: every field of 0/, a flux file too, is found plain or compressed."""
    import gzip
    case, make = _solver(tmp_path)
    plain = make()
    for f in (case / "0").iterdir():
        (case / "0" / (f.name + ".gz")).write_bytes(gzip.compress(f.read_bytes()))
        f.unlink()
    packed = make()
    assert [p.name for p in packed.mesh.patches] == [p.name for p in plain.mesh.patches]
    assert np.array_equal(packed.U.internal, plain.U.internal) and np.array_equal(packed.turb.k.internal, plain.turb.k.internal)

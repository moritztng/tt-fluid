"""fvOptions meanVelocityForce in simpleFoam: the pressure gradient that holds the mean velocity of a cell zone."""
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

"""--amg-depth caps the matched multigrid: before, only --amg-kind sa read it and matched lowered every level."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident.machine import mesh_faces, rcb
from ttfluid.resident.program import amg_setup
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")
CASE = Path(__file__).resolve().parent.parent / "cases" / "pitzDaily"


def test_matched_depth_caps_the_levels():
    sf = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 2, faces=mesh_faces(sf.mesh))
    quiet = dict(log=lambda *x: None, kind="matched", shape=dict(agg=4))
    full = [L.nc for L in amg_setup(sf.ops, owner, **quiet)]
    assert len(full) >= 2
    for depth in range(len(full) + 1):
        assert [L.nc for L in amg_setup(sf.ops, owner, depth=depth, **quiet)] == full[:depth]

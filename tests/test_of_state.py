import shutil

import numpy as np

from ttfluid.lower.of_state import merged_fields
from ttfluid.solver import foamio, simple


def test_a_potentialfoam_time_dir_starts_turbulence_from_0(pitz, tmp_path):
    """potentialFoam writes U, p and phi only: the fields it does not write start from CASE/0, as they do in OpenFOAM."""
    pf = tmp_path / "pf"
    pf.mkdir()
    for f in ("U", "p"):
        shutil.copy(pitz / "0" / f, pf / f)
    out = merged_fields(pitz, pf)
    assert set(out) == {f for f in simple.case_fields(pitz) if (pitz / "0" / f).exists()}
    assert {"k", "omega", "nut"} <= set(out)
    k0 = foamio.read_field(pitz / "0" / "k")
    assert np.array_equal(np.asarray(out["k"]["internal"]), np.asarray(k0["internal"]))

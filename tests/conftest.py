import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def ref():
    """OpenFOAM v2412 simpleFoam on the pitzDaily tutorial, every linear solve to 1e-13, iterations 1-3 (internal fields)."""
    return np.load(DATA / "pitzDaily_v2412.npz")


@pytest.fixture(scope="session")
def models_ref():
    """The same tutorial and tolerances with the other RAS models (pitzDaily ships kEpsilon), iterations 1-3."""
    return np.load(DATA / "pitzDaily_models_v2412.npz")


@pytest.fixture
def pitz(tmp_path):
    """A copy of cases/pitzDaily with the reference run's fvSolution (solves to 1e-13) and a 3-iteration controlDict."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(ROOT / "cases" / "pitzDaily", case)
    shutil.copy(DATA / "fvSolution.tight", case / "system" / "fvSolution")
    shutil.copy(DATA / "controlDict.3its", case / "system" / "controlDict")
    return case


def set_model(case, model):
    """Switch a copy of cases/pitzDaily (k-omega SST) to another turbulence model. A RAS model starts from OpenFOAM's
    own iteration-1 fields of that model (tests/data/<model>_t1, which carry its patch types)."""
    if model == "laminar":
        edits = [("constant/turbulenceProperties", "simulationType      RAS", "simulationType      laminar")]
    else:
        edits = [("constant/turbulenceProperties", "kOmegaSST", model),
                 ("system/fvSchemes", "div(phi,omega)", "div(phi,nuTilda) $turbulence;\n    div(phi,omega)"),
                 ("system/fvSolution", "|omega|", "|omega|nuTilda|")]
        for f in (DATA / f"{model}_t1").iterdir():
            shutil.copy(f, case / "0" / f.name)
    for name, old, new in edits:
        text = (case / name).read_text()
        assert old in text, (name, old)
        (case / name).write_text(text.replace(old, new))

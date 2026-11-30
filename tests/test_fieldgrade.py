"""bench/fieldgrade.py passes a field inside its bar and fails one outside it, from a state file or a time directory."""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import fieldgrade  # noqa: E402

REF = Path(__file__).parent / "data" / "cavity_t0.1"


def test_grades_a_state_and_a_time_directory(tmp_path, capsys):
    U, p = fieldgrade.load(REF, "U"), fieldgrade.load(REF, "p")
    np.savez(tmp_path / "x_state.npz", U=U * (1 + 1e-6), p=p)
    assert fieldgrade.main([str(tmp_path / "x_state.npz"), str(REF), "--bar", "U=1e-5", "--bar", "p=1e-5"]) == 0
    assert fieldgrade.main([str(tmp_path / "x_state.npz"), str(REF), "--bar", "U=1e-7", "--bar", "p=1e-5"]) == 1
    assert "GRADE FAIL" in capsys.readouterr().out
    shutil.copytree(REF, tmp_path / "0.1")
    assert fieldgrade.main([str(tmp_path / "0.1"), str(REF), "--bar", "U=1e-12", "--bar", "p=1e-12"]) == 0


def test_a_nan_field_fails(tmp_path):
    U, p = fieldgrade.load(REF, "U"), fieldgrade.load(REF, "p")
    p[3] = np.nan
    np.savez(tmp_path / "x_state.npz", U=U, p=p)
    assert fieldgrade.main([str(tmp_path / "x_state.npz"), str(REF), "--bar", "U=1", "--bar", "p=1"]) == 1

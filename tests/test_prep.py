"""prep.py (per-chip sub-cases for the SPMD lowering) on a k-free model: pitzDaily with SpalartAllmaras reads nuTilda
and builds the wall distance, and every sub-case is a bitwise restriction of the global fields."""
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ttfluid.solver import foamio

ROOT = Path(__file__).resolve().parent.parent


def test_prep_spalart_allmaras(tmp_path):
    case = tmp_path / "pitzSA"
    shutil.copytree(ROOT / "cases" / "pitzDaily", case)
    for f in ("k", "omega", "epsilon"):
        (case / "0" / f).unlink()
    tp = case / "constant" / "turbulenceProperties"
    tp.write_text(tp.read_text().replace("kOmegaSST", "SpalartAllmaras"))
    out = tmp_path / "subs"
    subprocess.run([sys.executable, str(ROOT / "ttfluid" / "lower" / "prep.py"), str(case), str(out),
                    "--chips", "2", "--cores", "4"], check=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": ""})
    nu = foamio.read_field(case / "0" / "nuTilda")["internal"]
    seen = []
    for k in range(2):
        sub = pickle.load(open(out / f"sub{k}.pkl", "rb"))
        assert set(sub["fields"]) == {"U", "p", "nuTilda", "nut"}, sorted(sub["fields"])
        assert sub["wd"] is not None
        x = sub["fields"]["nuTilda"]["internal"]
        assert np.array_equal(x, nu[sub["g"]] if np.ndim(nu) else nu)
        seen.append(sub["g"][sub["owner"] // 4 == k])
    assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(sub["nCells"]))

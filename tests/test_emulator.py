"""The whole device pipeline on the CPU: trace, lower, encode and run pitzDaily on the emulator of the device program
(the exact reference a device run is checked against), for one Blackhole chip, two and a 2x2 block of four."""
import pickle
import shutil
import sys
from pathlib import Path

import pytest

from conftest import set_model
from ttfluid import cli

# initial residuals of iteration 3 with the stock tutorial dictionaries. Each chip count partitions the mesh
# differently, so their fp32 reductions run in a different order and the residuals differ by ~1 %.
LAST = {1: {"U": 0.2670932710170746, "p": 0.1979142725467682, "omega": 0.09137128293514252, "k": 0.1712660789489746},
        2: {"U": 0.2654341161251068, "p": 0.19957421720027924, "omega": 0.09150776267051697, "k": 0.17183400690555573},
        4: {"U": 0.26470062136650085, "p": 0.19779403507709503, "omega": 0.09139959514141083, "k": 0.1714317947626114}}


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


# initial residuals of the last iteration on one chip: 2 iterations from OpenFOAM's iteration-1 fields for the RAS
# models, 3 from the tutorial's 0/ for laminar
LAST_MODEL = {"kEpsilon": (2, {"U": 0.21006041765213013, "p": 0.23029622435569763, "epsilon": 0.11481098085641861,
                               "k": 0.17001596093177795}),
              "realizableKE": (2, {"U": 0.2770431339740753, "p": 0.24403852224349976, "epsilon": 0.06318945437669754,
                                   "k": 0.17813436686992645}),
              "SpalartAllmaras": (2, {"U": 0.27417731285095215, "p": 0.12889143824577332,
                                      "nuTilda": 0.1671525090932846}),
              "laminar": (3, {"U": 0.30053475499153137, "p": 0.26782500743865967})}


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

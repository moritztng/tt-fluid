"""--amg-lag k rebuilds the coarse operators of the multigrid on one p solve in k and keeps them in registers in
between. On pitzDaily with matched aggregation: a warm-up longer than the run rebuilds on every solve and must give
the history of the run without the flag bit for bit (the stored operators are the computed ones); lag 3 after a
warm-up of 2 must agree through the three solves that rebuild, differ after them, and still converge in about as
many p iterations. Without a warm-up the second solve runs on the first iteration's operators and takes 336 p
iterations against 123: the start transient is what --amg-lag-warm is for."""
import pickle
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")

from ttfluid import cli  # noqa: E402

CASE = Path(__file__).resolve().parents[1] / "cases" / "pitzDaily"
AMG = ["--amg", "--amg-kind", "matched", "--amg-stack", "--emu-check",
       "--amg-shape", "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35"]
N = 7


def _history(tmp, monkeypatch, name, *flags):
    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    ref = tmp / (name + ".pkl")
    with pytest.raises(SystemExit):
        cli.main(["check", str(CASE), "-n", str(N), "--chips", "2", "--out", str(tmp / (name + ".jsonl")),
                  "--", "--ref", str(ref), *AMG, *flags])
    return pickle.load(open(ref, "rb"))[0]


def test_amg_lag_matched(tmp_path, monkeypatch):
    base = _history(tmp_path, monkeypatch, "base")
    warm = _history(tmp_path, monkeypatch, "warm", "--amg-lag", "3", "--amg-lag-warm", str(N))
    lag = _history(tmp_path, monkeypatch, "lag", "--amg-lag", "3", "--amg-lag-warm", "2")
    assert len(base) == N
    assert warm == base
    assert lag[:3] == base[:3]       # solves 1 to 3 rebuild, 4 and 5 reuse, 6 rebuilds
    assert lag[3:] != base[3:], "--amg-lag 3 left the run unchanged: the lag is not wired"
    p_its = lambda h: sum(r["its2"] for r in h)
    assert p_its(lag) <= 1.25 * p_its(base), (p_its(lag), p_its(base))
    assert lag[-1]["p"] == pytest.approx(base[-1]["p"], rel=0.05)

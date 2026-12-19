"""ttfluid.lower.stages: the per-stage wall clock and memory record `run_mesh --stages` writes."""
import json
import types

import numpy as np

from ttfluid.lower.stages import Stages

MB = 1 << 20


def _rows(p):
    return {r["stage"]: r for r in map(json.loads, p.read_text().splitlines())}


def test_off_costs_nothing(tmp_path):
    st = Stages(None)
    with st("a"):
        pass
    ns = types.SimpleNamespace(f=lambda: 1)
    f = ns.f
    st.methods(ns, ["f"])
    assert ns.f is f and not list(tmp_path.iterdir())


def test_nested_peak_reaches_parent(tmp_path):
    p = tmp_path / "s.jsonl"
    st = Stages(str(p), log=lambda *a, **k: None)
    with st("outer"):
        with st("big"):
            a = np.ones(600 * MB // 8)   # a 600 MB temporary freed inside the child
            del a
        with st("small"):
            pass
    r = _rows(p)
    assert set(r) == {"outer", "outer.big", "outer.small"}
    assert r["outer.big"]["peak_gb"] - r["outer.small"]["peak_gb"] > 0.4   # the reset gave each child its own peak
    assert r["outer"]["peak_gb"] >= r["outer.big"]["peak_gb"]              # a parent's peak covers its children
    assert st.peak_gb() >= r["outer.big"]["peak_gb"] - 0.01   # rows round to 0.01 GB


def test_methods_are_nested_stages(tmp_path):
    p = tmp_path / "s.jsonl"
    st = Stages(str(p), log=lambda *a, **k: None)

    class Machine:
        def _lower(self, x):
            return x + 1
    st.methods(Machine, ["_lower"])
    with st("lower"):
        assert Machine()._lower(1) == 2
    assert set(_rows(p)) == {"lower", "lower.Machine._lower"}

"""`ttfluid run` on the 1.024 M NACA 0012 case (rhoSimpleFoam, 2D, over 50k cells) must lower with the AMG flags the
coverage runs validated against OpenFOAM. The dram-amg profile once named the HPC_motorbike cycle and `--amg-chunk 3`;
on this case either one takes the pressure solve to its 1000-iteration cap and k/omega to NaN at the first iteration.
With those fixed, the profile's --phase markers (with --order boxu and --reuse-gu 1) aborted the run on a halo wait."""
from argparse import Namespace

from ttfluid import cli
from ttfluid.device.amg_auto import LARGE_3D_STREAMED, auto_amg_shape

# The AMG part of the flags the coverage and perf-wave runs use on naca_1Mb (and pass OpenFOAM fp64 parity with).
VALIDATED_AMG = {"--amg-kind": "matched", "--amg-shape": "auto"}


def _plan(monkeypatch, tmp_path, cells, chips=1):
    monkeypatch.setattr(cli, "fast_polymesh_stats", lambda case: {"cells": cells})
    a = Namespace(cmd="run", chips=chips, iterations=100, out="r.jsonl", arch="bh", profile="auto", write="", no_check=True)
    return cli.resolve_run_plan(a, [], tmp_path)


def _pairs(flags):
    return {f: flags[i + 1] for i, f in enumerate(flags[:-1]) if f.startswith("--") and not flags[i + 1].startswith("--")}


def test_naca_1m_cli_profile_matches_validated_amg_flags(monkeypatch, tmp_path):
    plan = _plan(monkeypatch, tmp_path, 1_024_000)
    assert plan["profile"] == "dram-amg"
    flags = plan["runner_flags"]
    assert "--amg" in flags and "--amg-stack" in flags and "--tabstream" in flags
    pairs = _pairs(flags)
    assert {k: pairs.get(k) for k in VALIDATED_AMG} == VALIDATED_AMG
    assert "--amg-chunk" not in flags
    assert "--phase" not in flags   # an instrument: with boxu + reuse-gu its markers deadlock this case's halos


def test_auto_cycle_for_naca_is_the_2d_steady_one():
    spec, stack, lag, warm, chunk = auto_amg_shape("rhoSimpleFoam", True, True, 1_024_000)
    assert spec.startswith("agg=4,fine=sym") and "ktype=amli" in spec
    assert (stack, lag, warm, chunk) == (True, 4, 5, None)
    assert spec != LARGE_3D_STREAMED


def test_auto_cycle_for_motorbike_keeps_the_tuned_profile_cycle():
    """8.66 M HPC_motorbike Small lowers exactly as it did when the profile named its cycle and chunk."""
    assert LARGE_3D_STREAMED == "fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=20,w=1.5"
    assert auto_amg_shape("simpleFoam", False, True, 8_660_000) == (LARGE_3D_STREAMED, True, 0, 0, 3)
    assert auto_amg_shape("simpleFoam", False, True, 8_660_000, amg_chunk=2)[4] is None

"""Bit-identity tests for the on-demand OpenMP C++ preparation accelerator (ttfluid/_native.py)."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASE = ROOT / "cases" / "pitzDaily"


def _lower_digests(tmp_path, tag, no_native):
    out = tmp_path / f"img_{tag}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONHASHSEED"] = "0"
    if no_native:
        env["CFD_NO_NATIVE"] = "1"
    else:
        env.pop("CFD_NO_NATIVE", None)
    subprocess.run(
        [
            sys.executable, "-m", "ttfluid.device.run_mesh",
            "case", "--case", str(CASE),
            "--images", str(out), "--min-free-gb", "0",
            "--layout", "rcb", "--cores", "4", "--arch", "bh", "--order", "rcm",
            "--amg", "--amg-kind", "matched", "--l1", "auto", "--wplace", "1",
            "--kfold", "1", "--deadpass", "1", "--sliced",
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out


def test_native_compiled_and_bit_identical(tmp_path):
    from ttfluid import _native
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    p_py = _lower_digests(tmp_path, "py", no_native=True)
    p_nat = _lower_digests(tmp_path, "nat", no_native=False)
    fa = sorted(str(f.relative_to(p_py)) for f in p_py.rglob("*") if f.is_file())
    fb = sorted(str(f.relative_to(p_nat)) for f in p_nat.rglob("*") if f.is_file())
    assert fa == fb
    for rel in fa:
        assert (p_py / rel).read_bytes() == (p_nat / rel).read_bytes(), f"byte mismatch in {rel}"

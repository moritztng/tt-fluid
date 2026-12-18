"""Bit-identity tests for the on-demand OpenMP C++ preparation accelerator (ttfluid/_native.py)."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASE = ROOT / "cases" / "pitzDaily"


def _lower_digests(tmp_path, tag, no_native, extra_flags=None):
    out = tmp_path / f"img_{tag}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONHASHSEED"] = "0"
    if no_native:
        env["CFD_NO_NATIVE"] = "1"
    else:
        env.pop("CFD_NO_NATIVE", None)
    flags = extra_flags if extra_flags is not None else [
        "--layout", "rcb", "--cores", "4", "--arch", "bh", "--order", "rcm",
        "--amg", "--amg-kind", "matched", "--l1", "auto", "--wplace", "1",
        "--kfold", "1", "--deadpass", "1", "--sliced",
    ]
    subprocess.run(
        [
            sys.executable, "-m", "ttfluid.device.run_mesh",
            "case", "--case", str(CASE),
            "--images", str(out), "--min-free-gb", "0",
            *flags,
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out


def _assert_same_dir(p_py, p_nat):
    fa = sorted(str(f.relative_to(p_py)) for f in p_py.rglob("*") if f.is_file())
    fb = sorted(str(f.relative_to(p_nat)) for f in p_nat.rglob("*") if f.is_file())
    assert fa == fb
    for rel in fa:
        assert (p_py / rel).read_bytes() == (p_nat / rel).read_bytes(), f"byte mismatch in {rel}"


def test_native_compiled_and_bit_identical(tmp_path):
    from ttfluid import _native
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    p_py = _lower_digests(tmp_path, "py", no_native=True)
    p_nat = _lower_digests(tmp_path, "nat", no_native=False)
    _assert_same_dir(p_py, p_nat)


def test_native_dram_amg_tabstream_bit_identical(tmp_path):
    from ttfluid import _native
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    flags = [
        "--layout", "rcb", "--mesh", "1,2", "--cores", "4", "--arch", "bh",
        "--order", "boxu", "--wplace", "3", "--tabstream", "--lsched", "--sliced", "--fuse",
        "--cse", "4", "--gbatch", "1", "--hlate", "1", "--tsort", "1",
        "--l1", "40", "--lsplit", "1", "--span", "3", "--span-homes", "1",
        "--pseg", "4", "--dedup", "2", "--tdefer", "1", "--deadpass", "1", "--kfold", "1",
        "--gcache", "-1", "--page", "32", "--nwin", "2560", "--tabdense", "200",
        "--amg", "--amg-kind", "matched", "--amg-stack", "--amg-shape", "auto",
        "--ptiles", "--narrow", "1", "--amg-global",
    ]
    p_py = _lower_digests(tmp_path, "dram_py", no_native=True, extra_flags=flags)
    p_nat = _lower_digests(tmp_path, "dram_nat", no_native=False, extra_flags=flags)
    _assert_same_dir(p_py, p_nat)


def test_native_bf16_bits_finite_bit_exact():
    import numpy as np
    from ttfluid import _native
    from ttfluid.resident.machine import bf16_rne
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    rng = np.random.default_rng(7)
    x = rng.standard_normal(100_000).astype(np.float32)
    edge = np.array([
        0.0, -0.0, 1.0, -1.0, 1e-38, -1e-38, 1e-40, -1e-40,
        np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
        np.float32(3.3e38), np.float32(-3.3e38),
    ], dtype=np.float32)
    arr = np.concatenate([x, edge])
    ref = (bf16_rne(arr).view(np.uint32) >> 16).astype(np.uint16)
    got, nonfin = _native.bf16_bits_finite(arr)
    assert not nonfin
    assert np.array_equal(got, ref)
    bad = np.array([1.0, np.inf, -2.0], dtype=np.float32)
    got_b, nonfin_b = _native.bf16_bits_finite(bad)
    assert nonfin_b
    assert np.array_equal(got_b, (bf16_rne(bad).view(np.uint32) >> 16).astype(np.uint16))
    bad_nan = np.array([1.0, np.nan, -2.0], dtype=np.float32)
    _, nonfin_n = _native.bf16_bits_finite(bad_nan)
    assert nonfin_n

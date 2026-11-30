"""Tests for memory-bounded parallel lowering (--workers N) bit-identical parity against serial lowering."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "pitzDaily"


def _run_lower(img_dir, mesh, extra, workers=1, workers_break=False):
    cmd = [
        sys.executable, "-u", "-m", "ttfluid.device.run_mesh", "case", "10",
        "--arch", "bh", "--mesh", mesh, "--layout", "rcb",
        "--gw", "1", "--nsh", "1", "--page", "32", "--wplace", "3",
        "--dedup", "2", "--tdefer", "1", "--tabstream", "--lsched",
        "--phase", "--sliced", "--fuse", "--hlate", "1", "--tsort", "1",
        "--l1-bytes", "1461760", "--icache", "1", "--links", "0", "--rlink", "1",
        "--case", str(CASE), "--nwin", "2560", "--cse", "4", "--gbatch", "1",
        "--span", "3", "--bpatch", "-1", "--amg", "--amg-kind", "matched",
        "--amg-stack", "--amg-global", "--tiles", "3",
        "--amg-shape", "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35",
        "--gcache", "-1", "--pseg", "4", "--l1", "2", "--lsplit", "2",
        "--span-homes", "1", "--tabdense", "530", "--usolve", "jacobi3",
        "--tsolve", "jacobi", "--ucad", "2", "--uomega", "1.0",
        "--deadpass", "1", "--kfold", "1", "--red2-joint", "1",
        "--min-free-gb", "1", "--workers", str(workers), "--images", str(img_dir),
    ] + list(extra)
    if workers_break:
        cmd.append("--workers-break")
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"run_mesh failed (rc={r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    return json.loads((Path(img_dir) / "digests.json").read_text())


def _assert_images_equal(d1, d2):
    d1, d2 = Path(d1), Path(d2)
    f1 = sorted(p.relative_to(d1) for p in d1.rglob("*") if p.is_file())
    f2 = sorted(p.relative_to(d2) for p in d2.rglob("*") if p.is_file())
    assert f1 == f2, f"file set differs: {set(f1) ^ set(f2)}"
    for rel in f1:
        if rel.suffix == ".npz":
            z1, z2 = np.load(d1 / rel), np.load(d2 / rel)
            assert sorted(z1.files) == sorted(z2.files)
            for k in z1.files:
                assert np.array_equal(z1[k], z2[k]), f"shared.npz[{k}] differs"
        else:
            assert (d1 / rel).read_bytes() == (d2 / rel).read_bytes(), f"{rel} differs"


@pytest.mark.parametrize("mesh,extra", [
    ("1,2", ["--strips"]),
    ("2,2", ["--blocks", "--block2d"]),
])
def test_parallel_lower_bit_exact_and_broken_arm_fails(tmp_path, mesh, extra):
    d_ser = tmp_path / "ser"
    d_par = tmp_path / "par"
    d_brk = tmp_path / "brk"
    dig_ser = _run_lower(d_ser, mesh, extra, workers=1)
    dig_par = _run_lower(d_par, mesh, extra, workers=4)
    assert dig_par == dig_ser, f"digest mismatch: par={dig_par} vs ser={dig_ser}"
    _assert_images_equal(d_ser, d_par)

    # Broken arm: dropping cross-chip halo entries on chip > 0 MUST fail parity
    dig_brk = _run_lower(d_brk, mesh, extra, workers=4, workers_break=True)
    assert dig_brk["0"] == dig_ser["0"]
    assert any(dig_brk[k] != dig_ser[k] for k in dig_ser if k != "0"), "broken arm failed to change chip > 0 digest"

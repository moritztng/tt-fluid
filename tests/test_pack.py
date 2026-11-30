"""`--pack J` runs J copies of a case on one chip, copy j on the j-th tile of the grid cut by the `--cores` rectangle.
What can be checked without a card: the count is held to the whole tiles of the grid, and it needs `--cores`."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "synth", "1", "--mesh", "1,1", "--runs", "1",
                        "--layout", "rcb", "--plan", *map(str, args)],
                       cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True, timeout=180)
    return r.returncode, r.stdout + r.stderr


def test_pack_is_held_to_whole_tiles_of_the_grid():
    # Galaxy Blackhole 12 x 10: 12 cores are a 12 x 1 row, ten rows. Blackhole 11 x 10: 12 cores are 6 x 2, one per row pair.
    for arch, cores, most in (("bh12", 12, 10), ("bh", 12, 5), ("bh12", 1, 120), ("bh12", 60, 2)):
        rc, out = _run("--arch", arch, "--cores", cores, "--pack", most)
        assert rc == 0, out[-2000:]
        rc, out = _run("--arch", arch, "--cores", cores, "--pack", most + 1)
        assert rc != 0 and "at most %d copies" % most in out, out[-2000:]


def test_pack_needs_cores():
    rc, out = _run("--arch", "bh12", "--pack", 2)
    assert rc != 0 and "--pack: with --cores" in out, out[-2000:]

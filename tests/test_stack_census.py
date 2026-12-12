"""The device program of the two HPC_motorbike Small stacks of record does not change unnoticed.

Both stacks fill their L1 budget at Small on two chips to within a few kilobytes, and their images are the ones the
published timings ran. A solver change that traces one more operation for every case, or reorders the pressure step,
moves those images and can push the default stack over `--l1-bytes`; the full lowering that would show it takes
20 minutes and 57 GB, so nobody runs it for a solver change. This lowers pitzDaily with each stack's flags instead,
as shipped and with Small's boundary conditions, and pins four counts: cell operations, lowered instructions,
one-tile registers held from the first instruction on (constants and carried state), and one-tile registers alive
beside the pressure solve's multigrid setup. The last is the one that decides: the one-tile peak of these programs is
in that setup, so each register alive across it is 4096 B of every core's L1 there, and one such register (k's stored
inflow fraction on an inletOutlet outlet, which grad(k) reads an iteration later) put Small's default stack 1,888 B
over. Each count is pinned with the floor exit of the Krylov solves (its operations are meant) and without it.

When this fails: a case that does not use the new capability should not pay for it, so first make the counts come
back. If the change is meant, lower Small with both stacks (`--preflight` reports CB bytes against the budget),
compare a device history with the published one, and only then move the pins.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ("--arch bh --mesh 1,2 --cores 2 --layout rcb --gw 1 --nsh 1 --nwin 2560 --tabstream --lsched --phase --sliced --fuse "
        "--cse 4 --gbatch 1 --hlate 1 --strips --tsort 1 --span 3 --amg --amg-kind matched --amg-stack "
        "--amg-shape agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35 --page 32 --wplace 3 --dedup 2 --tdefer 1 "
        "--pseg 4 --span-homes 1 --tabdense 530").split()
STACKS = {"default": "--l1 3 --lsplit 1".split(),
          "jacobi3": "--l1 2 --lsplit 2 --usolve jacobi3 --tsolve jacobi --ucad 2 --uomega 1.0 --deadpass 1 --kfold 1".split()}
# (cell operations, lowered instructions, one-tile registers held from entry, one-tile registers alive beside the
# multigrid setup) with the floor exit, and without it
PINS = {("pitzDaily", "default"): ((2203, 2231, 25, 18), (2188, 2196, 25, 18)),
        ("pitzDaily", "jacobi3"): ((2135, 1878, 25, 18), (2132, 1862, 25, 18)),
        ("smallBC", "default"): ((2770, 2455, 33, 22), (2755, 2404, 33, 22)),
        ("smallBC", "jacobi3"): ((2702, 2129, 33, 22), (2699, 2113, 33, 22))}


def _patch(path, patch, body):
    s = path.read_text()
    m = re.search(r"(\n\s*%s\s*\{)[^}]*\}" % patch, s)
    path.write_text(s[:m.start()] + m.group(1) + "\n" + body + "\n    }" + s[m.end():])


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """pitzDaily as shipped, and with the boundary conditions and schemes HPC_motorbike has and pitzDaily lacks: an
    inletOutlet outlet for U, k and omega, a slip wall, cellLimited grad(U) and linearUpwindV. The stored inflow
    fraction of inletOutlet cost Small a tile a core that the shipped pitzDaily could not show."""
    d = tmp_path_factory.mktemp("census") / "smallBC"
    shutil.copytree(ROOT / "cases" / "pitzDaily", d)
    for f, v in (("U", "uniform (0 0 0)"), ("k", "uniform 0.375"), ("omega", "uniform 440.15")):
        _patch(d / "0" / f, "outlet", f"        type inletOutlet;\n        inletValue {v};\n        value {v};")
    for f in ("U", "k", "omega", "p"):
        _patch(d / "0" / f, "upperWall", "        type slip;")
    _patch(d / "0" / "nut", "upperWall", "        type calculated;\n        value uniform 0;")
    f = d / "system" / "fvSchemes"
    s = f.read_text().replace("bounded Gauss linearUpwind grad(U)", "bounded Gauss linearUpwindV grad(U)")
    f.write_text(re.sub(r"(gradSchemes\s*\{[^}]*)\}", lambda m: m.group(1) + "    grad(U) cellLimited Gauss linear 1;\n}", s, count=1))
    return {"pitzDaily": ROOT / "cases" / "pitzDaily", "smallBC": d}


def census(case, stack, *extra):
    r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3", "--case", str(case), *BASE,
                        *STACKS[stack], *extra, "--preflight", "--min-free-gb", "0"], cwd=ROOT, capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONHASHSEED="0", CFD_AMG_CHUNK="3", CFD_POOL_PAD="0"))
    assert r.returncode == 0 and "preflight ok" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    return tuple(int(re.search(p, r.stdout, re.M).group(1)) for p in (r"cells ew (\d+)", r"^MIR (\d+)", r"held from entry (\d+) one-tile",
                                                                         r"(\d+) beside the multigrid setup"))


@pytest.mark.parametrize("case,stack", PINS)
def test_stack_of_record_program_is_the_pinned_one(cases, case, stack):
    with_floor, without = PINS[case, stack]
    assert census(cases[case], stack) == with_floor
    assert census(cases[case], stack, "--floor", "0") == without

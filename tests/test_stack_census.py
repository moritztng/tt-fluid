"""The device program of the two HPC_motorbike Small stacks of record does not change unnoticed.

Both stacks fill their L1 budget at Small on two chips to within a few kilobytes, and their images are the ones the
published timings ran. A solver change that traces one more operation for every case, or reorders the pressure step,
moves those images and can push the default stack over `--l1-bytes`; the full lowering that would show it takes
20 minutes and 57 GB, so nobody runs it for a solver change. This lowers pitzDaily with each stack's flags instead and
pins the count of cell operations and of lowered instructions, with the floor exit of the Krylov solves (its
operations are meant) and without it (the counts of 3118b32, the tree the timings ran on).

When this fails: a case that does not use the new capability should not pay for it, so first make the counts come
back. If the change is meant, lower Small with both stacks (`--preflight` reports CB bytes against the budget),
compare a device history with the published one, and only then move the pins.
"""
import os
import re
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
# (cell operations, lowered instructions) with the floor exit, and without it
PINS = {"default": ((3136, 2551), (3121, 2528)), "jacobi3": ((3068, 2262), (3065, 2250))}


def census(stack, *extra):
    r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3", "--case", str(ROOT / "cases" / "pitzDaily"), *BASE,
                        *STACKS[stack], *extra, "--preflight", "--min-free-gb", "0"], cwd=ROOT, capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONHASHSEED="0", CFD_AMG_CHUNK="3", CFD_POOL_PAD="0"))
    assert r.returncode == 0 and "preflight ok" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    return int(re.search(r"cells ew (\d+)", r.stdout).group(1)), int(re.search(r"^MIR (\d+)", r.stdout, re.M).group(1))


@pytest.mark.parametrize("stack", STACKS)
def test_stack_of_record_program_is_the_pinned_one(stack):
    with_floor, without = PINS[stack]
    assert census(stack) == with_floor
    assert census(stack, "--floor", "0") == without

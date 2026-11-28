"""`--amg-chunk N` is the lowering's `CFD_AMG_CHUNK=N`: on pitzDaily both write the same images, and those differ from
the images of the default chunk, so the test can fail."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("--arch bh --mesh 1,1 --layout rcb --l1 1 --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 1024 --tabstream --lsched "
         "--phase --sliced --fuse --cse 1 --hlate 1 --strips --cores 2 --amg --amg-kind matched --amg-stack").split()


def digests(tmp, name, *extra, chunk_env="0"):
    img = tmp / name
    r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2", "--case", str(ROOT / "cases" / "pitzDaily"),
                        *FLAGS, *extra, "--images", str(img), "--min-free-gb", "0"], cwd=ROOT, capture_output=True, text=True,
                       timeout=900, env={**os.environ, "PYTHONHASHSEED": "0", "CFD_AMG_CHUNK": chunk_env})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads((img / "digests.json").read_text())


def test_flag_is_the_environment_variable(tmp_path):
    by_env = digests(tmp_path, "env", chunk_env="1")
    by_flag = digests(tmp_path, "flag", "--amg-chunk", "1")
    default = digests(tmp_path, "default")
    assert by_flag == by_env
    assert by_flag != default, "chunk 1 lowers pitzDaily like the default: the test cannot fail"

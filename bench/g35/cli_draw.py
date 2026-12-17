"""ttfluid CLI with --state-in treated as a run-only flag: the start state does not change the lowered images, so the
cached k-chip images are reused instead of lowering the case again."""
import runpy
import sys
from ttfluid.lower import run_cache
run_cache.RUN_ONLY["--state-in"] = 1
sys.argv[0] = "ttfluid"
runpy.run_module("ttfluid", run_name="__main__", alter_sys=True)

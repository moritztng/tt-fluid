"""Run only the CLI lowering pass of `ttfluid run ... --cache DIR` (CPU, run_mesh --images) and store the cache
entry; the device pass (run_mesh --from-images) is skipped. Usage: python lower_only.py <ttfluid run args...>"""
import runpy, sys
_rm = runpy.run_module
def run_module(name, *a, **kw):
    if name == "ttfluid.device.run_mesh" and "--from-images" in sys.argv:
        print("lower_only: lowering stored, device pass skipped", flush=True)
        raise SystemExit(0)
    return _rm(name, *a, **kw)
runpy.run_module = run_module
from ttfluid.cli import main
sys.exit(main(sys.argv[1:]))

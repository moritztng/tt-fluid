"""The matched-AMG cycle `--amg-shape auto` picks for a case: one table, so the CLI profiles and run_mesh agree.

The pressure cycle that converges fastest depends on the mesh (2D or 3D), the solver (steady or transient) and the size,
and a cycle tuned on one regime can stall or diverge in another: the 3D large-mesh cycle below takes the 2D compressible
NACA 0012 pressure solve to its 1000-iteration cap and then to NaN. So no profile names a cycle; each passes `auto`.
"""
from ttfluid.solver.supported import TRANSIENT, VOF

# 3D, DRAM-streamed, over 2 M cells (HPC_motorbike Small 8.66 M): the cycle the dram-amg profile was tuned with.
LARGE_3D_STREAMED = "fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=20,w=1.5"
# incompressible PISO/PIMPLE: one pressure system per corrector, whose 3D streamed cycle does not depend on the size
# (HPC cavity3D 8M on one chip: 10 PCG iterations a solve, not the steady cycle's 34, and 25 % less device time)
PISO = ("icoFoam", "pisoFoam", "pimpleFoam")


def auto_amg_shape(app, is_2d, tabstream, n_cells, amg_lag=0, amg_lag_warm=0, amg_chunk=None):
    """Return (spec, want_stack, amg_lag, amg_lag_warm, chunk) for `--amg-kind matched --amg-shape auto`.

    chunk is the stacked coarse chunk to set when the caller gave no `--amg-chunk` (None: leave it)."""
    transient = app in TRANSIENT + VOF
    chunk = None
    if is_2d and not transient and not tabstream:
        spec, stack = "part=chip,mc=200,agg=4,fine=sym,k=2,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.4", True
        if amg_lag == 0:
            amg_lag, amg_lag_warm = 2, 10
    elif is_2d and not transient:
        spec, stack = "agg=4,fine=sym,k=1,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=45,w=1.25,ktype=amli,kf=2,r1=1.19,r2=2.55", True
        if amg_lag == 0:
            amg_lag, amg_lag_warm = 4, 5
    elif is_2d:
        spec, stack = "agg=4,fine=sym,k=1,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.5,ktype=amli,kf=2,r1=1.05,r2=1.8", True
        if amg_lag == 0:
            amg_lag, amg_lag_warm = 20, 1
    elif tabstream and (n_cells <= 2_000_000 or app in PISO):
        spec, stack = "agg=3,fine=sym,k=1,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.9,g=2,gf=2", True
        chunk = 3 if amg_chunk is None else None
        if amg_lag == 0:
            amg_lag, amg_lag_warm = (15, 0) if app in PISO else (4, 2)
    elif tabstream:
        spec, stack = LARGE_3D_STREAMED, True
        chunk = 3 if amg_chunk is None else None
    elif n_cells <= 2_000_000:
        spec, stack = "agg=4,fine=sym,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.65,g=2,gf=2", True
    else:
        spec, stack = "agg=4,fine=add,l1=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.55", False
    return spec, stack, amg_lag, amg_lag_warm, chunk

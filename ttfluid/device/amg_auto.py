"""The matched-AMG cycle `--amg-shape auto` picks for a case: one table, so the CLI profiles and run_mesh agree.

The pressure cycle that converges fastest depends on the mesh (2D or 3D), the solver (steady or transient) and the size,
and a cycle tuned on one regime can stall or diverge in another: the 3D large-mesh cycle below takes the 2D compressible
NACA 0012 pressure solve to its 1000-iteration cap and then to NaN. So no profile names a cycle; each passes `auto`.
"""
import numpy as np

from ttfluid.solver.supported import BUOYANT, TRANSIENT, VOF

# 3D, DRAM-streamed, over 2 M cells (HPC_motorbike Small 8.66 M): the cycle the dram-amg profile was tuned with.
LARGE_3D_STREAMED = "fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=20,w=1.5"
# 3D, DRAM-streamed VOF / buoyant p_rgh (interFoam DTCHull 845 k, buoyantSimpleFoam 1 M): strong density coupling across
# the interface or thermal boundary layer stalls the over-relaxed w=1.9 / lagged cycle; additive fine smoother at w=1.35
# without lag stays stable.
VOF_3D_STREAMED = "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35"
# incompressible PISO/PIMPLE: one pressure system per corrector, whose 3D streamed cycle does not depend on the size
# (HPC cavity3D 8M on one chip: 10 PCG iterations a solve, not the steady cycle's 34, and 25 % less device time)
PISO = ("icoFoam", "pisoFoam", "pimpleFoam")
# A wall-resolved 3D mesh (HPC conicalDiffuser 3M LES: per-cell face coefficient ratio median 528, uniform cavity3D 1.0)
# needs aggregates that cross core boundaries to coarsen its boundary layer: with the core-local PISO cycle its final
# pressure corrector stalls at maxIter in 93 of 100 steps and the run misses the OpenFOAM pressure drop by 14 %.
ANISO = 10.0
CHIP_WIDE_3D = "agg=2,part=chip,mc=16000,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=16,ac=50,w=1.35,rst=8,rst_every=0"


def auto_usolve(app, is_2d, aniso=1.0):
    """The momentum solve `--usolve auto` picks: Jacobi sweeps (jacobi1) for every case but a wall-resolved 3D PISO/PIMPLE
    mesh, whose boundary-layer cells leave Jacobi's smooth error in U at the same residual: on HPC conicalDiffuser 3M LES
    jacobi1 meets its tolerance in 2 sweeps yet misses the OpenFOAM U field by 3.4 % and the pressure drop by 18 %
    after 100 steps, where BiCGStab is within 0.02 % and 1 %. The same mesh test as the chip-wide pressure cycle."""
    return "bicgstab" if (app in PISO and not is_2d and aniso > ANISO) else "jacobi1"


def face_anisotropy(owner, neighbour, magSf, deltaCoeffs):
    """Median over cells of max/min internal-face coefficient |Sf|/|d|: 1 on a uniform hex mesh."""
    nf = len(neighbour)
    a = np.asarray(magSf[:nf], np.float64) * np.asarray(deltaCoeffs[:nf], np.float64)
    n = int(max(owner[:nf].max(), neighbour.max())) + 1
    hi, lo = np.zeros(n), np.full(n, np.inf)
    for c in (owner[:nf], neighbour):
        np.maximum.at(hi, c, a)
        np.minimum.at(lo, c, a)
    return float(np.median(hi / lo))


def auto_amg_shape(app, is_2d, tabstream, n_cells, amg_lag=0, amg_lag_warm=0, amg_chunk=None, aniso=1.0):
    """Return (spec, want_stack, amg_lag, amg_lag_warm, chunk) for `--amg-kind matched --amg-shape auto`.

    chunk is the stacked coarse chunk to set when the caller gave no `--amg-chunk` (None: leave it).
    aniso is `face_anisotropy` of the mesh (only read for 3D PISO/PIMPLE cases)."""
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
    elif app in PISO and aniso > ANISO:
        spec, stack = CHIP_WIDE_3D, True
    elif app in VOF + BUOYANT and tabstream and n_cells <= 2_000_000:
        spec, stack = VOF_3D_STREAMED, True
        chunk = 3 if amg_chunk is None else None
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

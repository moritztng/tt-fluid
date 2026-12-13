"""G4 Wave 26: the incompressible PISO/PIMPLE pressure cycle does not change with the mesh size."""
from pathlib import Path

from ttfluid.device.amg_auto import LARGE_3D_STREAMED, auto_amg_shape

ROOT = Path(__file__).resolve().parent.parent
CAVITY_CYCLE = "agg=3,fine=sym,k=1,a=6,coarse=sym,ck=1,ca=6,kc=4,ac=30,w=1.9,g=2,gf=2"


def test_piso_large_3d_streamed_takes_the_1m_cycle():
    for app in ("icoFoam", "pisoFoam", "pimpleFoam"):
        small = auto_amg_shape(app, False, True, 1_000_000)
        large = auto_amg_shape(app, False, True, 8_000_000)
        assert large == small
        assert large[0] == CAVITY_CYCLE and large[2:] == (15, 0, 3)


def test_steady_and_other_transient_large_3d_keep_the_streamed_cycle():
    for app in ("simpleFoam", "rhoPimpleFoam", "buoyantPimpleFoam", "interFoam"):
        spec, stack, lag, warm, chunk = auto_amg_shape(app, False, True, 8_660_000)
        assert (spec, stack, lag, warm, chunk) == (LARGE_3D_STREAMED, True, 0, 0, 3)


def test_no_em_dashes_in_wave26_files():
    for rel in ("ttfluid/device/amg_auto.py", "tests/test_wave26_perf.py"):
        assert chr(0x2014) not in (ROOT / rel).read_text(encoding="utf-8"), rel

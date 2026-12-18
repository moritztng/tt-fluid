"""Unit and regression tests for G4 Wave-8 Blackhole performance optimizations."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from ttfluid.resident.machine import SCALAR, fold_constants

ROOT = Path(__file__).resolve().parent.parent


def test_vm_compute_nfaces1_and_fast_sfpu_cmp():
    """Wave-8 vm_compute.cpp keeps 1-face compute mode, surgical C_FOLD 0x1000, and fast SFPU compares."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text()
    assert "#if defined(CFD_NFACES) && (CFD_NFACES == 1)" in src
    # one outlined compare routine serves all six compare ops under CFD_FAST_SFPU
    assert "void cfd_sfpu_cmp_op(uint32_t op, uint32_t a)" in src
    fast = src[src.index("#ifdef CFD_FAST_SFPU\n        case C_GTZ:"):]
    assert "cfd_sfpu_cmp_op(op, a);" in fast[:fast.index("#else")]
    assert "(w & 0x1000u) != 0u" in src


def test_vm_brisc_selective_dump_tiles():
    """Wave-8 vm_brisc.cpp and run_mesh.py support selective CFD_DUMP_TILES arena download."""
    brisc = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text()
    run_mesh = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "#ifdef CFD_DUMP_TILES" in brisc
    assert "constexpr uint32_t dump_bytes = CFD_DUMP_TILES * 4096;" in brisc
    assert "CFD_DUMP_TILES" in run_mesh
    assert "image_dev.state_l1_tiles(IMG)" in run_mesh


def test_encode_fold_is_nf1_scratch_wide():
    """Wave-8 encode.py sets 0x1000 only for narrow non-scratch fold registers."""
    src = (ROOT / "ttfluid" / "resident" / "encode.py").read_text()
    assert "def _fold_is_nf1(ins):" in src
    assert "_fnf1 = 0x1000 if _fold_is_nf1(ins) else 0" in src
    assert "return all(_reg_max_lane(r) < 256 for r in rds)" in src


def test_run_mesh_ring4_cb_bytes_and_auto_nfaces():
    """Wave-8 run_mesh.py accounts for auto ring=4 in cb_bytes and auto-selects nfaces."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "def _auto_nfaces():" in src
    assert "CFD_NFACES" in src
    assert "RING = a.ring if a.ring else (8 if a.arch in (\"bh\", \"bh12\") and a.tabstream and m.ndram and not ttfluid.resident.encode.WIDE else 4)" in src


def test_fold_constants_algebraic_and_zero_state():
    """fold_constants eliminates dead zero/identity ops and preserves one-tile patch copies."""
    cells = SimpleNamespace(name="cells", n=8)
    patch = SimpleNamespace(name="patch:wall", n=2)
    z_vec = np.zeros(8, dtype=np.float32)
    nz_vec = np.ones(8, dtype=np.float32)
    space = [cells, cells, SCALAR, SCALAR, cells, cells, cells, cells, patch, patch]
    code = [
        ("state", 0, z_vec),
        ("state", 1, nz_vec),
        ("state", 8, np.zeros(2, dtype=np.float32)),
        ("imm", 2, 0.0),
        ("imm", 3, 1.0),
        ("const", 9, np.zeros(2, dtype=np.float32)),
        ("ew", 4, "mul", 1, 2),
        ("ew", 5, "add", 1, 0),
        ("ew", 6, "mul", 1, 3),
        ("ew", 7, "where", 2, 1, 0),
        ("copy", 0, 4),
        ("copy", 8, 9),
        ("out", "u0", 0),
        ("out", "u5", 5),
        ("out", "u6", 6),
        ("out", "u7", 7),
    ]
    out = fold_constants(code, space, np.float32)
    assert not any(ins[0] == "ew" for ins in out)
    assert not any(ins[0] == "copy" and ins[1] == 0 for ins in out)
    assert any(ins[0] == "copy" and ins[1] == 8 for ins in out)


def test_fold_constants_preserves_self_sub_for_nan_guard():
    """fold_constants must not fold sub(x, x) -> 0.0 because program.py uses (v - v) != 0.0 for NaN exit."""
    space = [SCALAR, SCALAR]
    code = [
        ("state", 0, np.array([1.0], dtype=np.float32)),
        ("ew", 1, "sub", 0, 0),
        ("out", "chk", 1),
    ]
    out = fold_constants(code, space, np.float32)
    assert any(ins[0] == "ew" and ins[2] == "sub" and ins[3] == 0 and ins[4] == 0 for ins in out)


def test_mules_limit_ell_fused_apply_and_zero_spill():
    """Wave-8 mules_limit_ell supports zero-spill inner device loop and fused MULESCorr flux/div apply."""
    src = (ROOT / "ttfluid" / "solver" / "inter.py").read_text()
    assert "apply_w=None, base_aphi=None" in src
    assert "if n_iter >= 2 and hasattr(x, \"tr\"):" in src
    assert "if apply_w is not None and base_aphi is not None:" in src


def test_no_em_dashes_in_wave8_files():
    """Ensure zero U+2014 em dashes in Wave-8 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_compute.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "ttfluid/device/run_mesh.py",
        "ttfluid/device/fast_ttnn.py",
        "ttfluid/lower/image_dev.py",
        "ttfluid/resident/encode.py",
        "ttfluid/resident/machine.py",
        "ttfluid/solver/inter.py",
        "tests/test_stack_census.py",
        "tests/test_wave8_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"


def test_fast_ttnn_loads_without_torch():
    """fast_ttnn loads _ttnn directly without importing torch when ttnn is installed."""
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("ttnn") is None:
        return
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys; from ttfluid.device import fast_ttnn; ns = fast_ttnn.load(); "
            "assert getattr(ns, '_fast', False); assert 'torch' not in sys.modules; "
            "assert all(hasattr(ns, k) for k in fast_ttnn._REQUIRED); print('OK')",
        ],
        cwd=str(ROOT),
        text=True,
    )
    assert "OK" in out

"""Unit and regression tests for G4 Wave-7 Blackhole performance optimizations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_vm_compute_persistent_copy_and_hw_tok():
    """Wave-7 vm_compute.cpp keeps persistent FP32 unpack-to-dest, zeroacc-free C_REL, and HW C_TOK."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text()
    # Lever 1: persistent FP32 unpack-to-dest + T6 MATH_DONE semaphore handshake
    assert "cfd_u_copy_enter()" in src
    assert "cfd_u_copy_exit()" in src
    assert "cfd_u_copy_tile(" in src
    assert "CFD_COPY_TILE(" in src
    assert "semaphore::MATH_DONE" in src
    # Lever 1: zeroacc-free C_REL on PACK
    assert "t6_semaphore_get<p_stall::NONE>(semaphore::MATH_PACK)" in src
    # Lever 2: hardware T6 SEMAPHORE_6 (UNPACK_MATH_DONE) C_TOK with RISC spin on UNPACK
    assert "semaphore::UNPACK_MATH_DONE" in src
    assert "semaphore_read(semaphore::UNPACK_MATH_DONE) == 0" in src
    # Lever 3: scatter mode bit 31 in cfd_dsvc_run for 5-RISC halo scatter
    assert "if (spec >> 31)" in src
    assert "cfd_scatter8(" in src


def test_vm_brisc_k1_bred_fastpath():
    """Wave-7 vm_brisc.cpp skips the K==1 no-op chip all-gather loop in B_RED."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text()
    assert "if (K == 1 && scope == 2)" in src
    assert "else if (K > 1 && scope != 1)" in src


def test_vm_ncrisc_5risc_halo_scatter():
    """Wave-7 vm_ncrisc.cpp parallelizes dense N_GATHER and N_STREAM halo scatters across up to 5 RISCs."""
    src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_ncrisc.cpp").read_text()
    assert "const uint32_t q5 = (n * 52429u) >> 18;" in src
    assert "S[D_POFF] = 0x80000000u | oP | (q5 << 16);" in src
    assert "S[D_MOFF] = 0x80000000u | oM | (q5 << 16);" in src
    assert "scatter5(" in src


def test_run_mesh_auto_ring_sizing():
    """Wave-7 run_mesh.py auto-grows RING up to 8 from spare L1 headroom on Blackhole."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "ap.add_argument(\"--ring\", type=int, default=0" in src
    assert "RING = a.ring if a.ring else (8 if a.arch in (\"bh\", \"bh12\") and a.tabstream and m.ndram and not ttfluid.resident.encode.WIDE else 4)" in src
    assert "_r0 = a.ring if a.ring else (8 if a.arch in (\"bh\", \"bh12\") and a.tabstream and mm.ndram and not ttfluid.resident.encode.WIDE else 4)" in src
    assert "ring=a.ring or 4" in src
    assert "_max_r = min(8," in src
    assert "if a.ring == 0:\n        a.ring = RING" in src


def test_no_em_dashes_in_wave7_files():
    """Ensure zero U+2014 em dashes in Wave-7 touched files."""
    for rel in [
        "ttfluid/device/kernels/vm_compute.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/run_mesh.py",
        "tests/test_wave7_perf.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

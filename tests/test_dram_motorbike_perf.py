"""Regression tests for Gate G4 Wave 9 DRAM-backed large-mesh (HPC_motorbike Small) perf."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "ttfluid" / "device" / "kernels"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_wide_scatter_helpers_in_vm_gather():
    src = (KERNELS / "vm_gather.h").read_text(encoding="utf-8")
    assert "cfd_scatter8_wide(" in src
    assert "cfd_scatter8_tile_wide(" in src
    assert "0x3fffff" in src
    assert "srli" in src and ", 22" in src
    assert "sh2add" in src
    assert "andi" in src and "1023" in src


def test_vm_compute_wide_tsvc_uses_22bit_scatter():
    src = (KERNELS / "vm_compute.cpp").read_text(encoding="utf-8")
    m = re.search(r"cfd_tsvc_run\([^)]*\)\s*\{(.*?)^\}", src, re.S | re.M)
    assert m, "cfd_tsvc_run not found in vm_compute.cpp"
    body = m.group(1)
    assert "cfd_scatter8_wide(" in body
    # Ensure the CFD_WIDE branch no longer masks entries with 16-bit 0xffff / >> 16.
    wide_branch = body.split("#else", 1)[1]
    assert "0xffff" not in wide_branch
    assert ">> 16" not in wide_branch


def test_vm_ncrisc_wide_tgts_dt_and_gcache_opts():
    src = (KERNELS / "vm_ncrisc.cpp").read_text(encoding="utf-8")
    # CFD_TGTS in the CFD_TABSTREAM (CFD_WIDE-capable) path must hand off the tile-offset pointer dt, not dst.
    # The non-tabstream N_GATHER path below is guarded by !defined(CFD_WIDE) and writes to dst directly.
    tabstream_block = src.split("#if defined(CFD_TGTS) && !defined(CFD_WIDE)", 1)[0]
    assert "S[T_JOB + 4 * nt + 3] = reinterpret_cast<uint32_t>(dt);" in tabstream_block
    assert "S[T_JOB + 4 * nt + 3] = reinterpret_cast<uint32_t>(dst);" not in tabstream_block
    # CFD_SPREFETCH must declare dn for CFD_WIDE builds.
    assert "bool dn = false;" in src
    # O(1) gcache hash hint and next-tile prefetch in patch() for CFD_WIDE.
    assert "uint8_t gidx[" in src
    assert "cfd_scatter8_tile_wide(" in src
    assert "pf_slot" in src
    assert "cfd_scatter8_wide(" in src


def test_vm_brisc_wide_uses_scatter8_wide():
    src = (KERNELS / "vm_brisc.cpp").read_text(encoding="utf-8")
    assert "cfd_scatter8_wide(" in src


def test_run_mesh_wide_auto_config():
    src = _read("ttfluid/device/run_mesh.py")
    # gshare() enables (6, 3) on bh + tabstream for WIDE too.
    assert 'return (6, 3) if a.arch.startswith("bh") and a.tabstream else (0, 0)' in src
    # WIDE disables tabdense cleanly and allows tgts (only blocks gtile).
    assert "if ttfluid.resident.encode.WIDE and a.tabdense:" in src
    assert "assert not (ttfluid.resident.encode.WIDE and a.gtile)" in src
    # WIDE auto-selects bpatch=6 and tpat=3 on BH while preserving non-WIDE defaults.
    assert "a.bpatch = 6" in src
    assert "a.tpat = min(3, a.bpatch - 1)" in src


def test_cli_dram_amg_large_mesh_safe():
    from ttfluid import cli
    flags = cli.DRAM_AMG
    pairs = {flags[i]: flags[i + 1] for i in range(len(flags) - 1) if flags[i].startswith("--")}
    assert pairs.get("--l1") == "auto"
    assert pairs.get("--gcache") == "-1"
    assert pairs.get("--page") == "32"
    assert pairs.get("--nwin") == "2560"
    assert "--tabdense" not in flags


def test_no_em_dashes_in_wave9_touched_files():
    touched = [
        "ttfluid/cli.py",
        "ttfluid/device/run_mesh.py",
        "ttfluid/device/kernels/vm_gather.h",
        "ttfluid/device/kernels/vm_ncrisc.cpp",
        "ttfluid/device/kernels/vm_brisc.cpp",
        "ttfluid/device/kernels/vm_compute.cpp",
        "tests/test_dram_motorbike_perf.py",
    ]
    for rel in touched:
        assert "\u2014" not in _read(rel), f"em dash found in {rel}"

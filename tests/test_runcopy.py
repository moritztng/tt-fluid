"""`--order boxu --tabrun RMIN` encodes qualifying dense tiles as run-copy command streams with balanced 2T/3T splits
and halo/zero don't-care bridging: on pitzDaily (1x1 and 1x2) `--tscheck` verifies 1T, 2T and 3T decoders match
bit-identically on every core, map and tile; `--tabrun-break` fails `--tscheck` loudly; and `--order boxu` matches
the CPU `SimpleFoam(ell_order='dir')` reference."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("--arch bh --layout rcb --l1 1 --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 1024 --tabstream --lsched --phase "
         "--sliced --fuse --cse 1 --hlate 1 --strips --cores 2").split()
RUN = "--order boxu --tabdense 1 --span 2 --tabrun 4 --tscheck".split()


def run(*extra):
    return subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2", "--case", str(ROOT / "cases" / "pitzDaily"),
         *FLAGS, *extra, "--emuonly", "--min-free-gb", "0"],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )


def last_row(r):
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("mesh", ["1,1", "1,2"])
@pytest.mark.parametrize("weights", ["1,1,1", "3,3,2"])
def test_runcopy_tables_match_dense_and_cursor_walk(mesh, weights):
    ref = last_row(run("--mesh", mesh, "--order", "boxu", "--tabdense", "1", "--span", "2"))
    r = run("--mesh", mesh, *RUN, "--run-weights", weights, "--emu-check")
    assert last_row(r) == ref
    m = re.search(r"tabrun 4 \(weights [^)]+\): (\d+) of (\d+) dense tiles run-copy", r.stdout)
    assert m and int(m.group(1)) > 0, f"no run-copy tile was built:\n{r.stdout[-1000:]}"
    assert "tabstream check: streamed walk == cursor walk" in r.stdout


def test_a_broken_runcopy_table_fails_the_check():
    r = run("--mesh", "1,1", *RUN, "--tabrun-break", "4")
    assert r.returncode != 0
    assert "dense index differs" in r.stderr


def test_tsb_staging_fits_worst_case_dense_and_sparse():
    from ttfluid.resident.tabstream import TSB_BYTES, _aligned_tile_bytes
    # Dense tile with 512 local words + 1024 halo words at worst-case DA=64 misalignment (15 mod 16 words)
    # used to overflow 4096 + 64*32 = 6144 B by 192 B into CB_H on Blackhole.
    assert _aligned_tile_bytes([15, 15, 0], [512, 1024, 0], da=64) <= TSB_BYTES
    assert _aligned_tile_bytes([15, 15, 15], [512, 512, 512], da=64) <= TSB_BYTES
    # Worst-case 17-section sparse tile (1024 total words split across 17 misaligned sections)
    assert _aligned_tile_bytes([15] * 17, [60] * 16 + [64], da=64) <= TSB_BYTES


def test_runcopy_composes_with_span3():
    ref = last_row(run("--mesh", "1,1", "--order", "boxu", "--tabdense", "1", "--span", "3"))
    r = run("--mesh", "1,1", "--order", "boxu", "--tabdense", "1", "--span", "3", "--tabrun", "4", "--tscheck", "--emu-check")
    assert last_row(r) == ref
    assert "tabstream check: streamed walk == cursor walk" in r.stdout


def test_runcopy_cpp_gather_and_mailbox_flags(tmp_path):
    """Verify mailbox flag bits (dense=bit 31, runcopy=bit 30, disjoint) and host-compiled vm_gather.h cfd_gather_run
    across 1T/2T/3T/4T splits on real encode_runcopy streams."""
    import shutil
    import numpy as np
    from ttfluid.resident.tabstream import encode_runcopy

    kdir = ROOT / "ttfluid" / "device" / "kernels"
    nc = (kdir / "vm_ncrisc.cpp").read_text()
    assert "is_rc ? (1u << 30) : (1u << 31)" in nc, "run-copy flag must be bit 30 only (disjoint from dense bit 31)"
    for fn in ("vm_brisc.cpp", "vm_compute.cpp"):
        src = (kdir / fn).read_text()
        assert "if (n >> 31)" in src and "if (n & (1u << 30))" in src

    gxx = shutil.which("g++")
    assert gxx, "g++ required to verify vm_gather.h cfd_gather_run"
    harness = tmp_path / "test_gather.cpp"
    harness.write_text(
        '#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <vector>\n'
        '#include "vm_gather.h"\n'
        'static void dispatch(const uint32_t* src, const uint32_t* xs, uint32_t n, uint32_t* out) {\n'
        '    if (n >> 31) { cfd_gather16(src, reinterpret_cast<const uint16_t*>(xs), n & 0x7fffffffu, out); return; }\n'
        '    if (n & (1u << 30)) { cfd_gather_run(src, xs, n & 0x3fffffffu, out); return; }\n'
        '    std::abort();\n'
        '}\n'
        'int main() {\n'
        '    uint32_t nw = 0; if (std::fread(&nw, 4, 1, stdin) != 1) return 1;\n'
        '    std::vector<uint32_t> sp0(nw), src(4096), out(1024);\n'
        '    if (std::fread(sp0.data(), 4, nw, stdin) != nw) return 2;\n'
        '    for (uint32_t i = 0; i < 4096; ++i) src[i] = 0x10000000u ^ (i * 2654435761u);\n'
        '    // Test 1T, 2T, 3T, 4T splits using the exact vm_ncrisc.cpp header decode + mailbox flags\n'
        '    uint32_t w0 = sp0[0], w1 = sp0[1], w2 = sp0[2], w3 = sp0[3], w4 = sp0[4];\n'
        '    uint32_t c1 = w0 & 0xffffu, c2 = w1 & 0xffffu, q1 = w2 & 0xffffu, q2 = w3 & 0xffffu, q3 = w4 & 0xffffu;\n'
        '    auto emit = [&]() { std::fwrite(out.data(), 4, 1024, stdout); };\n'
        '    cfd_gather_run(src.data(), sp0.data() + 5, 1024, out.data()); emit();\n'
        '    cfd_gather_run(src.data(), sp0.data() + 5, q2, out.data());\n'
        '    dispatch(src.data(), sp0.data() + (w3 >> 16), (1024 - q2) | (1u << 30), out.data() + q2); emit();\n'
        '    cfd_gather_run(src.data(), sp0.data() + 5, c1, out.data());\n'
        '    dispatch(src.data(), sp0.data() + (w0 >> 16), (c2 - c1) | (1u << 30), out.data() + c1);\n'
        '    dispatch(src.data(), sp0.data() + (w1 >> 16), (1024 - c2) | (1u << 30), out.data() + c2); emit();\n'
        '    cfd_gather_run(src.data(), sp0.data() + 5, q1, out.data());\n'
        '    dispatch(src.data(), sp0.data() + (w2 >> 16), (q2 - q1) | (1u << 30), out.data() + q1);\n'
        '    dispatch(src.data(), sp0.data() + (w3 >> 16), (q3 - q2) | (1u << 30), out.data() + q2);\n'
        '    cfd_gather_run(src.data(), sp0.data() + (w4 >> 16), 1024 - q3, out.data() + q3); emit();\n'
        '    return 0;\n'
        '}\n'
    )
    exe = tmp_path / "test_gather"
    subprocess.run([gxx, "-O2", "-DCFD_DENSE", "-DCFD_RUNCOPY", f"-I{kdir}", str(harness), "-o", str(exe)], check=True)

    rng = np.random.default_rng(7)
    src = (0x10000000 ^ (np.arange(4096, dtype=np.uint64) * 2654435761)) & 0xFFFFFFFF
    for case in range(4):
        idx = np.arange(1024, dtype=np.int64) + 17 * case
        dc = np.zeros(1024, dtype=bool)
        if case == 1:
            idx[100:103] = [3000, 3005, 3010]
            dc[200:205] = True
            idx[200:205] = 0
        elif case == 2:
            # Mix of runs of lengths 24..63 and odd/even literal gaps (qualifies for run-copy under L1-port gate)
            pos = 0
            while pos < 1024:
                rlen = int(rng.integers(24, 64))
                base = int(rng.integers(0, 3500))
                end = min(1024, pos + rlen)
                idx[pos:end] = base + np.arange(end - pos)
                pos = end
                llen = int(rng.integers(0, 4))
                end = min(1024, pos + llen)
                idx[pos:end] = rng.integers(0, 4096, size=end - pos)
                pos = end
            dc[rng.random(1024) < 0.05] = True
        elif case == 3:
            idx = np.arange(1024, dtype=np.int64)
            dc[:7] = True
            dc[-5:] = True
            idx[dc] = 4095
        enc = encode_runcopy(idx, dc, 4095, rmin=4)
        assert enc is not None
        words = np.asarray(enc[0], dtype=np.uint32)
        payload = np.array([len(words)], dtype=np.uint32).tobytes() + words.tobytes()
        res = subprocess.run([str(exe)], input=payload, capture_output=True, check=True)
        outs = np.frombuffer(res.stdout, dtype=np.uint32).reshape(4, 1024)
        want = src[idx].astype(np.uint32)
        for ti, o in enumerate(outs):
            assert (o[~dc] == want[~dc]).all(), f"case {case} split {ti+1}T mismatch"


def test_runcopy_rejects_short_literal_straggler():
    """A tile with many short literal segments (like hood15 core 3) must fall back to plain dense."""
    import numpy as np
    from ttfluid.resident.tabstream import encode_runcopy
    idx = np.arange(1024, dtype=np.int64)
    dc = np.zeros(1024, dtype=bool)
    # 10 literal segments of length 6 per 256-lane quarter (~23% literals, avg L=6)
    for p in range(0, 1024, 25):
        idx[p:min(p + 6, 1024)] = (np.arange(min(6, 1024 - p)) * 37 + 100) % 4096
    assert encode_runcopy(idx, dc, 4095, rmin=4) is None

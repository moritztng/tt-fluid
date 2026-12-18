"""ttfluid: run OpenFOAM finite-volume solvers on Tenstorrent chips or on the CPU emulator.

    ttfluid validate CASE [--json]
    ttfluid doctor [--json]
    ttfluid inspect CASE [--json]
    ttfluid status [DIR] [--json]
    ttfluid schema [CMD] [--json]
    ttfluid run CASE [-n ITERS] [--profile auto|sram|dram-amg] [--arch auto|bh|bh12|wh] [--chips K] [--show-plan] [--write DIR] [--resume] [--json] [-- RUNNER FLAGS]
    ttfluid check CASE [-n ITERS] [--profile auto|sram|dram-amg] [--arch auto|bh|bh12|wh] [--chips K] [--show-plan] [--write DIR] [--resume] [--json] [-- RUNNER FLAGS]

`run` executes on Tenstorrent hardware and, unless --no-check is passed, verifies against the CPU emulator reference.
`check` runs the CPU emulator only and needs no Tenstorrent card. Every subcommand supports --json for a uniform
machine-readable envelope on stdout with deterministic exit codes (0, 2, 3, 4, 5, 6).
"""
import argparse
import contextlib
import datetime
import io
import json
import os
import re
import runpy
import shutil
import sys
import time
from pathlib import Path

from ttfluid import __version__
from ttfluid.ax import (
    AXArgumentParser,
    EXIT_HARDWARE,
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_RUNTIME,
    EXIT_SOLVER,
    EXIT_USAGE,
    emit_json,
    ensure_foam_stub,
    envelope,
    introspect_parser,
    isolate_json_stdout,
    json_requested,
    read_receipt,
    receipt_matches,
    write_receipt,
)
from ttfluid.ux import (
    LiveConvergenceTable,
    check_status,
    detect_arch,
    detect_force_function_object,
    diagnose_divergence,
    estimate_memory,
    fast_polymesh_stats,
    format_human_divergence_triage,
    format_human_doctor,
    format_human_inspect,
    format_human_plan,
    format_human_status,
    format_human_validate,
    format_run_header,
    inspect_case,
    recommend_profile,
    run_doctor,
    validate_case,
)

# Lowering flags for a case that fits in the chips' SRAM (the pitzDaily class). Matched-aggregation W-cycle AMG
# with single-reduction PCG (--cg1 1), fused, sliced operators, RCB partition.
SRAM = [
    "--layout", "rcb", "--amg", "--amg-kind", "matched", "--amg-depth", "2", "--amg-stack", "--amg-vec",
    "--amg-smoothed", "0", "--amg-shape", "auto", "--cg1", "1",
    "--lsched", "--phase", "--sliced", "--fuse", "--cse", "4", "--hlate", "1",
]
# Lowering flags for large cases (> 50k cells/chip): DRAM table streaming + matched aggregation AMG (Stack-5 defaults).
# The AMG cycle stays auto (ttfluid/device/amg_auto.py): a cycle tuned on one mesh class diverges on another.
# No --phase: its markers split fused blocks, and on naca_1Mb they pushed the program over the kernel config buffer
# and, with --order boxu and --reuse-gu 1, into a halo deadlock. Pass `-- --phase` to time the phases.
DRAM_AMG = [
    "--layout", "rcb", "--wplace", "3", "--tabstream", "--lsched", "--sliced", "--fuse",
    "--cse", "4", "--gbatch", "1", "--hlate", "1", "--tsort", "1",
    "--l1", "auto", "--lsplit", "1", "--span", "3", "--span-homes", "1",
    "--pseg", "4", "--dedup", "2", "--tdefer", "1", "--deadpass", "1", "--kfold", "1", "--gcache", "-1",
    "--page", "32", "--nwin", "2560",
    "--order", "boxu", "--usolve", "auto", "--ucad", "4", "--uomega", "1.0", "--tsolve", "mr",
    "--reuse-gu", "1",
    "--amg", "--amg-kind", "matched", "--amg-stack", "--amg-shape", "auto",
]
# Threads for the parallel parts of the lowering (Maps.finish, encode, kfold/deadpass, per-chip images): the images are
# byte-identical to one thread's (tests/test_parallel_lower.py), 61 -> 54 s on the 1M-cell SA-DDES case.
LOWER_WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))
CHECK_ROWS = 3   # `run` checks the device against the CPU emulator over this many iterations (seconds, not minutes)


def smoother_flags(case, solver):
    """An fvSolution smoothSolver for U or for every turbulence field, solved by the device's Jacobi smoother (weight
    0.9) instead of BiCGStab, in a steady SIMPLE case. Both meet the same tolerance, but a SIMPLE run's residuals settle
    where its inner solves leave them. With BiCGStab the SpalartAllmaras pitzDaily p residual plateaus at 1.2e-2 and
    never meets the 1e-2 of residualControl (OpenFOAM stops at 522), and kOmegaSST pitzDaily and kEpsilon stop at 360
    and 275, before OpenFOAM's 381 and 281. With the smoother they stop at 575, 394 and 291. The weight: undamped
    Jacobi stalls at maxIter on the airFoil2D momentum solve (6.4x the device time), 0.9 runs it at BiCGStab's pace."""
    from ttfluid.solver import foamio
    from ttfluid.solver.simple import _lookup, case_fields
    from ttfluid.solver.supported import TRANSIENT, VOF
    if solver in TRANSIENT + VOF:
        return []
    try:
        solvers = foamio.read_dict(Path(case) / "system" / "fvSolution").get("solvers", {})
        names = [n for n in case_fields(case)[2:] if _lookup(solvers, n) is not None]   # nut has no solve
    except Exception:
        return []

    def smooth(name):
        d = _lookup(solvers, name)
        return isinstance(d, dict) and d.get("solver", [""])[0] == "smoothSolver"

    out = ["--usolve", "jacobi3"] if smooth("U") else []
    if names and all(smooth(n) for n in names):
        out += ["--tsolve", "jacobi"]
    return out + ["--uomega", "0.9"] if out else []


P300_SUBSYSTEMS = {"0x0044", "0x0045", "0x0046"}
# Blackhole Galaxy: a tray of 8 chips is a 4x2 ladder (0-1-2-3 over 4-5-6-7), and two adjacent trays (0..15, or 16..31)
# form a 4x4 mesh with >= 2 Ethernet channels on every edge. Other blocks: set TT_VISIBLE_DEVICES (docs/architecture.md).
GALAXY_BLOCK = {
    1: "0",
    2: "0,1",
    4: "0,1,4,5",
    8: "0,1,2,3,4,5,6,7",
    16: ",".join(str(i) for i in range(16)),
}

_RESIDUAL_KEYS = ("U", "p", "p_rgh", "k", "omega", "epsilon", "nuTilda", "e", "h", "T", "alpha")
_FORCE_KEYS = ("Cd", "Cl", "Cd_in", "Cl_in")
_EMU_ROW_RE = re.compile(r"^emu row (\d+)\s+(.*)$")
_DIVERGED_RE = re.compile(r"DIVERGED:\s+outer iteration\s+(\d+)\s+of this run:\s+([^;(]+?)\s+not finite")


def mesh_shape(chips):
    return {1: "1,1", 2: "1,2", 4: "2,2", 8: "2,4", 16: "4,4", 32: "4,8"}[chips]


def _p300_nodes():
    out = []
    for e in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
        try:
            if (e / "device" / "subsystem_device").read_text().strip().lower() in P300_SUBSYSTEMS:
                out.append(int(e.name.rsplit("!", 1)[1]))
        except (OSError, ValueError):
            pass
    return out


def _galaxy():
    try:
        return Path("/sys/class/tenstorrent/tenstorrent!0/tt_card_type").read_text().strip() == "galaxy-blackhole"
    except OSError:
        return False


def _mesh_descriptor(chips):
    """A p300 board is a custom topology for ttnn: one chip opens as a p150, both chips as the p300 mesh. So is a
    block of a Blackhole Galaxy, whose neighbours share two Ethernet channels: its descriptor is written here."""
    if os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        return
    if chips in GALAXY_BLOCK and _galaxy():
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".textproto", delete=False) as f:
            f.write(
                'mesh_descriptors { name: "M0" arch: BLACKHOLE device_topology { dims: [ %s ] } '
                'host_topology { dims: [ 1, 1 ] } channels { count: 2 policy: RELAXED } }\n'
                'top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }\n'
                % mesh_shape(chips).replace(",", ", ")
            )
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = f.name
        os.environ.setdefault("TT_VISIBLE_DEVICES", GALAXY_BLOCK[chips])
        return
    if not _p300_nodes() or chips > 2:
        return
    import importlib.util
    spec = importlib.util.find_spec("ttnn")
    if spec is None or not spec.submodule_search_locations:
        return
    name = "p150_mesh_graph_descriptor.textproto" if chips == 1 else "p300_mesh_graph_descriptor.textproto"
    d = Path(next(iter(spec.submodule_search_locations))) / "tt_metal" / "fabric" / "mesh_graph_descriptors" / name
    if d.is_file():
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = str(d)


def _parse_emu_row_line(line):
    """Parse an `emu row <idx> k1 v1 k2 v2 ...` line into (iteration_1based, row_dict) or None."""
    m = _EMU_ROW_RE.match(line.strip())
    if not m:
        return None
    iter_num = int(m.group(1)) + 1
    toks = m.group(2).split()
    row = {}
    i = 0
    while i + 1 < len(toks):
        k, raw_v = toks[i], toks[i + 1]
        try:
            row[k] = float(raw_v)
        except ValueError:
            row[k] = raw_v
        i += 2
    return iter_num, row


def _merge_runner_flags(base_flags, extra_flags):
    """Merge profile defaults with explicit user `-- <flags>`, giving user flags strict precedence."""
    if not extra_flags:
        return list(base_flags)
    user_keys = set()
    for tok in extra_flags:
        if tok.startswith("--"):
            user_keys.add(tok.split("=", 1)[0])
    out = []
    i = 0
    n = len(base_flags)
    while i < n:
        tok = base_flags[i]
        if tok.startswith("--"):
            key = tok.split("=", 1)[0]
            has_val = "=" not in tok and (i + 1 < n) and not str(base_flags[i + 1]).startswith("--")
            if key in user_keys:
                i += 2 if has_val else 1
                continue
        out.append(tok)
        i += 1
    out.extend(extra_flags)
    return out


class _TeeStream:
    """Write to an in-memory buffer and optionally mirror to a real stream, formatting live emu rows."""

    def __init__(self, mirror=None, live_table=None, t0=None):
        self.buf = io.StringIO()
        self.mirror = mirror
        self.live_table = live_table
        self.t0 = t0 if t0 is not None else time.monotonic()
        self._pending = ""

    def _emit_line(self, line):
        if self.mirror is None:
            return
        if self.live_table is not None:
            parsed = _parse_emu_row_line(line)
            if parsed is not None:
                it_num, row = parsed
                wall_s = time.monotonic() - self.t0
                for fline in self.live_table.format_row(it_num, row, wall_s):
                    self.mirror.write(fline + "\n")
                return
        self.mirror.write(line)

    def write(self, s):
        self.buf.write(s)
        if self.mirror is not None:
            if self.live_table is None:
                self.mirror.write(s)
            else:
                self._pending += s
                while "\n" in self._pending:
                    line, self._pending = self._pending.split("\n", 1)
                    self._emit_line(line + "\n")
        return len(s)

    def flush(self):
        self.buf.flush()
        if self.mirror is not None:
            if self.live_table is not None and self._pending:
                self._emit_line(self._pending)
                self._pending = ""
            self.mirror.flush()

    def isatty(self):
        return False


def _parse_runner_stdout(text):
    """Extract structured metrics (residuals, forces, history, wall time, device stats, divergence) from run_mesh stdout."""
    info = {
        "last_row": {},
        "residuals": {},
        "forces": {},
        "history_rows": [],
        "diverged": False,
        "diverged_iter": None,
        "non_finite_fields": [],
        "device_result": None,
        "rows_completed": None,
        "aiclk": None,
        "aiclk_suspect": None,
        "ms_device": None,
        "written": None,
        "vs_emu": None,
    }
    lines = text.splitlines()
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if "DIVERGED" in s:
            info["diverged"] = True
            m_div = _DIVERGED_RE.search(s)
            if m_div:
                info["diverged_iter"] = int(m_div.group(1))
                info["non_finite_fields"] = [f.strip() for f in m_div.group(2).split(",") if f.strip()]
        m_last = re.search(r"\blast\s+(\{.*\})$", s)
        if m_last:
            try:
                info["last_row"] = json.loads(m_last.group(1))
            except json.JSONDecodeError:
                pass
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and ("last" in obj or "diverged" in obj or "walls" in obj):
                    info["device_result"] = obj
                    if isinstance(obj.get("last"), dict):
                        info["last_row"] = obj["last"]
                    if obj.get("diverged"):
                        info["diverged"] = True
                        if isinstance(obj["diverged"], dict):
                            if obj["diverged"].get("row") is not None:
                                info["diverged_iter"] = obj["diverged"]["row"]
                            if obj["diverged"].get("fields"):
                                info["non_finite_fields"] = list(obj["diverged"]["fields"])
                    if obj.get("rows") is not None:
                        info["rows_completed"] = obj["rows"]
                    if obj.get("aiclk") is not None:
                        info["aiclk"] = obj["aiclk"]
                    if obj.get("aiclk_suspect"):
                        info["aiclk_suspect"] = obj["aiclk_suspect"]
                    if obj.get("ms_device") is not None:
                        info["ms_device"] = obj["ms_device"]
                    if obj.get("written") is not None:
                        info["written"] = obj["written"]
                    if obj.get("vs_emu") is not None:
                        info["vs_emu"] = obj["vs_emu"]
            except json.JSONDecodeError:
                pass
        emu_row = _parse_emu_row_line(s)
        if emu_row is not None:
            it_num, row_dict = emu_row
            info["rows_completed"] = it_num
            info["history_rows"].append((it_num, row_dict))

    last = info["last_row"] or {}
    for k in _RESIDUAL_KEYS:
        if k in last:
            info["residuals"][k] = last[k]
    for k in _FORCE_KEYS:
        if k in last:
            info["forces"][k] = last[k]
    return info


def _build_parser(json_mode=False):
    ap = AXArgumentParser(
        prog="ttfluid",
        description=__doc__.split("\n\n")[0],
        json_mode=json_mode,
        command_name="cli",
    )
    ap.add_argument("-V", "--version", action="version", version=f"tt-fluid {__version__}")
    ap.add_argument("--json", action="store_true", default=False, help="emit one structured JSON envelope on stdout")
    ap.add_argument("--help-json", action="store_true", default=False, help="emit machine-readable CLI schema JSON and exit")
    sub = ap.add_subparsers(dest="cmd", required=False, parser_class=AXArgumentParser)

    def _add_sub(name, help_, desc=None):
        p = sub.add_parser(
            name,
            help=help_,
            description=desc or help_,
            json_mode=json_mode,
            command_name=name,
        )
        p.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="emit one structured JSON envelope on stdout")
        p.add_argument("--help-json", action="store_true", default=argparse.SUPPRESS, help="emit machine-readable schema JSON for this command")
        return p

    # validate
    p_val = _add_sub("validate", "fast zero-compute preflight check of an OpenFOAM case")
    p_val.add_argument("case", help="OpenFOAM case directory to validate")

    # doctor
    _add_sub("doctor", "check Python packages, Tenstorrent hardware/AICLK, and optional OpenFOAM tools")

    # inspect
    p_ins = _add_sub("inspect", "summarize an OpenFOAM case or completed output directory")
    p_ins.add_argument("case", help="OpenFOAM case or output directory to inspect")

    # status
    p_st = _add_sub("status", "report run state, residuals, forces, and resume command from receipts or JSONL")
    p_st.add_argument("dir", nargs="?", default=".", help="directory containing .ttfluid_receipt.json or ttfluid_runs.jsonl (default: .)")

    # schema
    p_sch = _add_sub("schema", "emit machine-readable CLI schema, capabilities, and exit codes")
    p_sch.add_argument("target", nargs="?", default=None, help="optional subcommand name to inspect")

    # run and check
    for name, help_ in (
        ("run", "run a case on Tenstorrent chips"),
        ("check", "run a case on the CPU emulator only"),
    ):
        p = _add_sub(name, help_)
        p.add_argument("case", help="OpenFOAM case directory (constant/polyMesh, 0/, system/)")
        p.add_argument(
            "-n", "--iterations", type=int, default=100,
            help="SIMPLE iterations or time steps, at most (residualControl in fvSolution can stop earlier)",
        )
        p.add_argument(
            "--profile", default="auto", choices=["auto", "sram", "dram-amg"],
            help="execution profile: auto (sram <= 50k cells/chip, else dram-amg), sram, or dram-amg",
        )
        p.add_argument(
            "--arch", default="auto", choices=["auto", "bh", "bh12", "wh"],
            help="auto: detect from sysfs (fallback bh); bh: Blackhole 11x10; bh12: Blackhole 12x10 (Galaxy); wh: Wormhole",
        )
        p.add_argument("--chips", type=int, default=1, choices=[1, 2, 4, 8, 16, 32], help="number of Tenstorrent chips")
        p.add_argument("--show-plan", action="store_true", help="print the resolved execution plan and exit 0 without running compute")
        p.add_argument("--out", default="ttfluid_runs.jsonl", help="append one JSON result row per run here")
        p.add_argument("--write", default="", metavar="DIR", help="write output fields/copy of the case and <case>.foam stub at DIR")
        p.add_argument("--resume", action="store_true", help="skip compute if a matching completed .ttfluid_receipt.json already exists")
        if name == "run":
            p.add_argument("--no-check", action="store_true", help="skip the CPU emulator reference")
            p.add_argument("--cache", default=os.environ.get("TTFLUID_CACHE", "~/.cache/tt-fluid"), metavar="DIR",
                           help="with --no-check: keep the lowered program here, so a run of the same case, dictionaries "
                                "and flags starts on the device without lowering again (env TTFLUID_CACHE)")
            p.add_argument("--no-cache", action="store_true", help="lower in memory and keep nothing")
        else:
            p.add_argument("--preflight", action="store_true", help="run fast zero-compute case validation instead of the CPU emulator")

    return ap


CACHE_FLOOR_GB = 20   # a lowering is not kept when its images would leave the cache's disk under this
CACHE_KEEP_GB = 20    # the cache drops its least recently used programs beyond this


def _cache_entry(a, case, runner):
    """The lowering cache's entry for this run, or None: the cache is off, the run checks against the emulator (which
    reads the lowering itself), or the flags already name where the program comes from."""
    if a.cmd != "run" or not getattr(a, "no_check", False) or getattr(a, "no_cache", False) or not getattr(a, "cache", ""):
        return None
    if any(f in runner for f in ("--from-images", "--images", "--load", "--save", "--mcache", "--preflight", "--plan", "--ref", "--emuonly")):
        return None
    from ttfluid.lower.run_cache import RunCache
    try:
        rc = RunCache(a.cache, CACHE_KEEP_GB)
        e = rc.entry(case, runner)
    except OSError:
        return None
    return e if e.hit or shutil.disk_usage(rc.root).free > CACHE_FLOOR_GB * 1e9 else None


def _receipt_dir_for(a, case):
    """Choose where to store .ttfluid_receipt.json without dirtying the source case directory."""
    if getattr(a, "write", ""):
        return Path(a.write).resolve()
    out_p = Path(a.out)
    if out_p.parent != Path("."):
        return out_p.resolve().parent
    return Path.cwd()


def resolve_run_plan(a, extra, case, sysfs_root="/sys/class/tenstorrent"):
    """Resolve profile, arch, force monitors, runner flags, and memory estimate without launching compute."""
    from ttfluid.solver import supported
    from ttfluid.solver.simple import turbulence_model

    mesh_stats = fast_polymesh_stats(case)
    n_cells = mesh_stats.get("cells")
    try:
        solver = supported.application(case)
    except Exception:
        solver = "simpleFoam"
    try:
        turb = turbulence_model(case)
    except Exception:
        turb = "laminar"
    end_time = None
    try:
        ctrl = supported.control(case)
        if "endTime" in ctrl:
            v = ctrl["endTime"]
            end_time = " ".join(str(x) for x in v) if isinstance(v, list) else str(v)
    except Exception:
        pass

    arch_req = getattr(a, "arch", "auto") or "auto"
    if arch_req == "auto":
        arch, arch_source = detect_arch(sysfs_root=sysfs_root)
    else:
        arch, arch_source = arch_req, f"explicit --arch {arch_req}"

    rec = recommend_profile(n_cells, solver, chips=a.chips)
    profile_req = getattr(a, "profile", "auto") or "auto"
    if profile_req == "auto":
        profile = rec["mode"]
        profile_rationale = rec["rationale"]
    else:
        profile = profile_req
        profile_rationale = f"explicit --profile {profile_req}"

    force_obj = detect_force_function_object(case)
    write_dir = Path(a.write).resolve() if getattr(a, "write", "") else None

    profile_flags = SRAM if profile == "sram" else DRAM_AMG
    base_flags = [
        "case", str(a.iterations), "--case", str(case), "--arch", arch,
        "--mesh", mesh_shape(a.chips), "--out", a.out, "--runs", "1", *profile_flags,
        "--workers", str(LOWER_WORKERS),
    ]
    if profile == "dram-amg" and a.chips >= 4:
        base_flags.append("--amg-global")
    if profile == "sram":
        base_flags += smoother_flags(case, solver)
    elif solver == "interFoam":
        # Non-monotone Krylov transport solves (mr/bicgstab) blow up k/omega in air cells beside the waterline
        # on turbulent VOF cases such as DTCHull (docs/accuracy.md section 6); monotone Jacobi stays bounded.
        base_flags = _merge_runner_flags(base_flags, ["--tsolve", "jacobi", "--uomega", "0.9"])
    if a.chips >= 2 and arch.startswith("bh"):
        # Blackhole neighbours (a p300 board, a Galaxy) share Ethernet links 0 and 1: halos on 0, the reductions on 1
        base_flags += ["--gw", "1", "--links", "0", "--rlink", "1"]
        if a.chips >= 4:  # the chips are a physical R x C block, cut into strips
            base_flags += ["--block2d", "--strips"]
    if force_obj and force_obj.get("attach_flag"):
        base_flags += ["--forces", force_obj["name"]]
    if write_dir is not None:
        base_flags += ["--write", str(write_dir)]
    if a.cmd == "check":
        base_flags.append("--emuonly")
    else:
        base_flags += ["--noemu"] if getattr(a, "no_check", False) else ["--emu-rows", str(CHECK_ROWS)]

    runner_flags = _merge_runner_flags(base_flags, extra)
    mem_est = estimate_memory(n_cells, chips=a.chips, arch=arch, profile=profile)

    if a.cmd == "check":
        mode_label = "check (CPU emulator)"
    elif getattr(a, "no_check", False):
        mode_label = "run (device, --no-check)"
    else:
        mode_label = f"run (device + CPU emulator check of the first {CHECK_ROWS} iterations)"

    try:
        case_display = str(case.relative_to(Path.cwd()))
    except ValueError:
        case_display = str(case)

    return {
        "version": __version__,
        "command": a.cmd,
        "case": str(case),
        "case_display": case_display,
        "solver": solver,
        "turbulence_model": turb,
        "cells": n_cells,
        "end_time": end_time,
        "iterations": a.iterations,
        "profile": profile,
        "profile_requested": profile_req,
        "profile_rationale": profile_rationale,
        "arch": arch,
        "arch_requested": arch_req,
        "arch_source": arch_source,
        "chips": a.chips,
        "mesh_shape": mesh_shape(a.chips),
        "forces_object": force_obj,
        "write_dir": str(write_dir) if write_dir is not None else None,
        "resume": bool(getattr(a, "resume", False)),
        "mode_label": mode_label,
        "memory_estimate": mem_est,
        "runner_flags": runner_flags,
    }


def _format_human_run_summary(cmd, case, iterations, parsed, wall_s, ax_code, foam_file, resume_cmd, triage=None):
    lines = []
    status = "diverged" if ax_code == EXIT_SOLVER else ("ok" if ax_code == EXIT_OK else "failed")
    lines.append(f"ttfluid {cmd} [{status}] {case.name} (n={iterations}, wall={wall_s:.2f}s)")
    if parsed["residuals"]:
        rstr = "  ".join(
            f"{k}={v:.3e}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in parsed["residuals"].items()
        )
        lines.append(f"  residuals: {rstr}")
    if parsed["forces"]:
        fstr = "  ".join(
            f"{k}={v:.5g}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in parsed["forces"].items()
        )
        lines.append(f"  forces: {fstr}")
    ms_list = parsed.get("ms_device") or []
    aiclk_list = parsed.get("aiclk") or []
    if ms_list or aiclk_list:
        hw_parts = []
        if ms_list and isinstance(ms_list[-1], (int, float)):
            hw_parts.append(f"device={ms_list[-1] / 1000.0:.3f}s")
        if aiclk_list and isinstance(aiclk_list[-1], dict):
            cmin = aiclk_list[-1].get("min")
            cmax = aiclk_list[-1].get("max")
            if cmin is not None and cmax is not None:
                hw_parts.append(f"AICLK={cmin}-{cmax} MHz" if cmin != cmax else f"AICLK={cmin} MHz")
        if hw_parts:
            lines.append("  hardware: " + "  ".join(hw_parts))
    ve = parsed.get("vs_emu")
    if isinstance(ve, dict) and ve.get("rows"):
        lines.append(f"  check: first {min(ve['rows'])} iterations vs the CPU emulator, worst relative difference "
                     f"{ve.get('worst_rel', 0.0):.2e}, iteration counts {'equal' if ve.get('its_equal') else 'differ'}")
    if ax_code == EXIT_SOLVER:
        if triage is not None:
            lines.append(format_human_divergence_triage(triage))
        else:
            lines.append("  diagnosis: solver diverged or hit NaN. Check mesh quality, relaxationFactors, or deltaT.")
    if foam_file:
        lines.append(f"  paraview: paraview {foam_file}")
    if resume_cmd and ax_code == EXIT_OK:
        lines.append(f"  resume: {resume_cmd}")
    return "\n".join(lines)


def _handle_schema(ap, target, is_json):
    schema = introspect_parser(ap, cmd=target)
    if schema is None:
        msg = f"Unknown subcommand: {target}"
        payload = envelope(
            "schema",
            ok=False,
            exit_code=EXIT_USAGE,
            data={"target": target},
            verdict={"status": "error", "summary": msg},
            next_actions=["Run 'ttfluid schema --json' without a target to list all commands."],
            error={"code": "UNKNOWN_COMMAND", "message": msg},
        )
        if is_json:
            emit_json(payload)
        else:
            sys.stderr.write(f"error: {msg}\n")
        raise SystemExit(EXIT_USAGE)

    payload = envelope(
        "schema",
        ok=True,
        exit_code=EXIT_OK,
        data=schema,
        verdict={"status": "ok", "summary": f"Schema for ttfluid {__version__} ({len(schema['commands'])} command(s))."},
        next_actions=["ttfluid doctor --json", "ttfluid validate <CASE> --json"],
    )
    if is_json:
        emit_json(payload)
    else:
        print(json.dumps(schema, indent=2))
    return EXIT_OK


def _emit_ux_result(cmd, res, is_json, human_formatter):
    payload = envelope(
        cmd,
        ok=res["ok"],
        exit_code=res["exit_code"],
        data=res["data"],
        verdict=res["verdict"],
        next_actions=res.get("next_actions"),
        warnings=res.get("warnings"),
        error=res.get("error"),
    )
    if is_json:
        emit_json(payload)
    else:
        out = sys.stdout if res["ok"] else sys.stderr
        out.write(human_formatter(res) + "\n")
    if res["exit_code"] != EXIT_OK:
        raise SystemExit(res["exit_code"])
    return EXIT_OK


def _handle_run_or_check(a, extra, ap, is_json):
    if a.cmd == "check" and getattr(a, "preflight", False):
        res = validate_case(a.case)
        return _emit_ux_result("validate", res, is_json, format_human_validate)

    case = Path(a.case).resolve()
    if not (case / "constant" / "polyMesh").is_dir():
        msg = f"{case} has no constant/polyMesh"
        if is_json:
            payload = envelope(
                a.cmd,
                ok=False,
                exit_code=EXIT_USAGE,
                data={"case": str(case)},
                verdict={"status": "invalid", "summary": msg},
                next_actions=[f"ttfluid validate {case} --json"],
                error={"code": "MISSING_POLYMESH", "message": msg},
            )
            emit_json(payload)
            raise SystemExit(EXIT_USAGE)
        ap.error(msg)

    plan = resolve_run_plan(a, extra, case)
    resolved_arch = plan["arch"]
    resolved_profile = plan["profile"]

    if getattr(a, "show_plan", False):
        from ttfluid.solver.supported import Refused, check as check_supported

        try:
            check_supported(case)
        except Refused as exc:
            msg = str(exc)
            if is_json:
                payload = envelope(
                    a.cmd,
                    ok=False,
                    exit_code=EXIT_PREFLIGHT,
                    data={"case": str(case), "plan": plan},
                    verdict={"status": "error", "summary": msg},
                    next_actions=[f"ttfluid validate {case} --json"],
                    error={"code": "UNSUPPORTED_CASE", "message": msg},
                )
                emit_json(payload)
            else:
                print(msg, file=sys.stderr)
            raise SystemExit(EXIT_PREFLIGHT)

        run_cmd = (
            f"ttfluid {a.cmd} {case} -n {a.iterations} --profile {resolved_profile} "
            f"--arch {resolved_arch} --chips {a.chips}"
        )
        if getattr(a, "write", ""):
            run_cmd += f" --write {Path(a.write).resolve()}"
        payload = envelope(
            a.cmd,
            ok=True,
            exit_code=EXIT_OK,
            data=plan,
            verdict={
                "status": "plan",
                "summary": (
                    f"Planned {a.cmd} on {case.name}: profile={resolved_profile}, "
                    f"arch={resolved_arch}, chips={a.chips}, solver={plan['solver']}."
                ),
            },
            next_actions=[run_cmd, f"ttfluid validate {case} --json"],
        )
        if is_json:
            emit_json(payload)
        else:
            print(format_human_plan(plan))
        return EXIT_OK

    receipt_dir = _receipt_dir_for(a, case)
    write_dir = Path(a.write).resolve() if getattr(a, "write", "") else None
    resume_cmd = (
        f"ttfluid {a.cmd} {case} -n {a.iterations} --profile {resolved_profile} "
        f"--arch {resolved_arch} --chips {a.chips}"
    )
    if write_dir is not None:
        resume_cmd += f" --write {write_dir}"
    resume_cmd += " --resume"

    # Idempotent --resume check
    if getattr(a, "resume", False):
        existing = read_receipt(receipt_dir) or read_receipt(case)
        if receipt_matches(
            existing,
            command=a.cmd,
            case=case,
            iterations=a.iterations,
            arch=resolved_arch,
            chips=a.chips,
            profile=resolved_profile,
        ):
            data = dict(existing)
            data["resumed"] = True
            data["skipped_compute"] = True
            foam_file = existing.get("foam_file")
            next_actions = []
            if foam_file:
                next_actions.append(f"paraview {foam_file}")
            next_actions.append(f"ttfluid inspect {write_dir or case} --json")
            payload = envelope(
                a.cmd,
                ok=True,
                exit_code=EXIT_OK,
                data=data,
                verdict={"status": "resumed", "summary": f"Skipped compute: matching completed receipt found for {case.name}."},
                next_actions=next_actions,
            )
            if is_json:
                emit_json(payload)
            else:
                print(payload["verdict"]["summary"])
                if foam_file:
                    print(f"  paraview: paraview {foam_file}")
            return EXIT_OK

    if a.cmd != "check":
        if resolved_arch.startswith("bh"):
            _mesh_descriptor(a.chips)
        os.environ.setdefault("TT_VISIBLE_DEVICES", ",".join(str(i) for i in range(a.chips)))

    runner = list(plan["runner_flags"])
    entry = _cache_entry(a, case, runner)
    if entry is None:
        passes = [runner]
    elif entry.hit:
        passes = [runner + entry.run_flags()]
    else:   # lower once into the cache, then run from it; the parsed mesh is kept for the next case on it
        meshes = Path(a.cache).expanduser() / "mesh"
        passes = [runner + ["--images", str(entry.tmp), "--min-free-gb", str(CACHE_FLOOR_GB), "--mesh-cache", str(meshes),
                            "--cache-keep-gb", str(CACHE_KEEP_GB)], None]

    if not is_json:
        print(format_run_header(plan), flush=True)

    t0 = time.monotonic()
    live_table = (
        None
        if is_json
        else LiveConvergenceTable(
            solver=plan["solver"],
            max_iterations=a.iterations,
            has_forces=bool(plan.get("forces_object")),
        )
    )
    stdout_tee = _TeeStream(mirror=None if is_json else sys.stdout, live_table=live_table, t0=t0)
    stderr_tee = _TeeStream(mirror=sys.stderr)
    raised_exit = False
    raw_rc = 0
    exc_caught = None

    # Snapshot module globals that run_mesh.py mutates at import/top-level so in-process
    # callers (and multi-test suites) never inherit stale Krylov/trace/solver flags.
    import ttfluid.resident.krylov as _krylov
    import ttfluid.resident.machine as _machine
    import ttfluid.resident.trace as _trace
    import ttfluid.solver.linsolve as _linsolve
    _saved_globals = (
        (_krylov, ("JOINT", "CG1", "BJOINT", "USOLVE", "TSOLVE", "UCAD", "UOMEGA", "UBREAK")),
        (_trace, ("FIELD_MAJOR",)),
        (_linsolve, ("FLOOR",)),
        (_machine, ("rcb",)),
    )
    _saved_vals = [(mod, k, getattr(mod, k)) for mod, keys in _saved_globals for k in keys]

    with contextlib.redirect_stdout(stdout_tee), contextlib.redirect_stderr(stderr_tee):
        for argv in passes:
            if argv is None:   # the lowering pass is done: run from the images it kept, or lower in memory without them
                lowered = not (exc_caught or raw_rc) and entry.store()
                entry.discard()
                if lowered and entry.start() is None:
                    entry.record(case, Path(a.cache).expanduser() / "mesh")
                print("lowering cache: %s" % ("stored %s" % entry.path if lowered else "not stored, lowering in memory"), flush=True)
                argv = runner + ["--from-images", str(entry.path)] if lowered else runner
                raised_exit, raw_rc, exc_caught = False, 0, None
                import gc
                gc.collect()
            elif entry is not None and entry.hit:
                print("lowering cache: hit %s%s" % (entry.path, ", started from this case's values" if entry.state else ""), flush=True)
            sys.argv = ["ttfluid.device.run_mesh", *argv]
            import ttfluid.device
            ttfluid.device.IN_CLI = True   # a finished run returns here (run_mesh skips its os._exit)
            try:
                runpy.run_module("ttfluid.device.run_mesh", run_name="__main__")
            except SystemExit as exc:
                raised_exit = True
                raw_rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            except Exception as exc:
                exc_caught = exc
            finally:
                ttfluid.device.IN_CLI = False
                for mod, k, v in _saved_vals:
                    setattr(mod, k, v)
    stdout_tee.flush()
    stderr_tee.flush()
    if entry is not None and entry.state:
        Path(entry.state).unlink(missing_ok=True)

    wall_s = time.monotonic() - t0
    parsed = _parse_runner_stdout(stdout_tee.buf.getvalue())

    if exc_caught is not None:
        from ttfluid.solver.supported import Refused
        if isinstance(exc_caught, (Refused, NotImplementedError)):
            ax_code = EXIT_PREFLIGHT
            err_code = "UNSUPPORTED_CASE"
            hint = f"ttfluid validate {case} --json"
        elif isinstance(exc_caught, FileNotFoundError):
            ax_code = EXIT_USAGE
            err_code = "FILE_NOT_FOUND"
            hint = f"ttfluid validate {case} --json"
        else:
            ax_code = EXIT_RUNTIME
            err_code = type(exc_caught).__name__
            hint = "ttfluid doctor --json"
        msg = str(exc_caught)
        if is_json:
            payload = envelope(
                a.cmd,
                ok=False,
                exit_code=ax_code,
                data={"case": str(case), "wall_s": round(wall_s, 4)},
                verdict={"status": "error", "summary": msg},
                next_actions=[hint],
                error={"code": err_code, "message": msg},
            )
            emit_json(payload)
        else:
            sys.stderr.write(f"error ({err_code}): {msg}\n")
        raise SystemExit(ax_code)

    # Map runner exit code to deterministic AX exit code
    if parsed["diverged"] or raw_rc == 4:
        ax_code = EXIT_SOLVER
    elif raw_rc == 3:
        ax_code = EXIT_HARDWARE
    elif raw_rc == 0:
        ax_code = EXIT_OK
    else:
        ax_code = EXIT_RUNTIME

    # If --write was requested and succeeded, ensure output copy (for check) and <case>.foam stub exist
    foam_file = None
    if write_dir is not None and ax_code == EXIT_OK:
        if a.cmd == "check" and not (write_dir / "system").exists():
            write_dir.mkdir(parents=True, exist_ok=True)
            for sub_d in ("0", "constant", "system"):
                src = case / sub_d
                dst = write_dir / sub_d
                if src.is_dir() and not dst.exists():
                    shutil.copytree(src, dst)
        foam_file = str(ensure_foam_stub(write_dir, case.name))

    warnings = []
    if parsed["aiclk_suspect"]:
        warnings.append(str(parsed["aiclk_suspect"]))

    triage = None
    if ax_code == EXIT_OK:
        status = "completed"
        verdict = {
            "status": status,
            "summary": f"{a.cmd} completed on {case.name} ({a.iterations} iters, {wall_s:.2f}s).",
        }
        next_actions = []
        if foam_file:
            next_actions.append(f"paraview {foam_file}")
        next_actions.append(f"ttfluid status {receipt_dir} --json")
        err_obj = None
    elif ax_code == EXIT_SOLVER:
        status = "diverged"
        triage = diagnose_divergence(parsed, solver=plan["solver"], case=case)
        it_note = f" at iter {triage['failing_iteration']}" if triage.get("failing_iteration") is not None else ""
        fld_note = f" ({', '.join(triage['non_finite_fields'])})" if triage.get("non_finite_fields") else ""
        verdict = {
            "status": status,
            "summary": f"Solver diverged or produced NaN on {case.name}{it_note}{fld_note}.",
            "triage": triage,
        }
        next_actions = list(triage.get("hints") or [])
        err_obj = {"code": "SOLVER_DIVERGED", "message": verdict["summary"], "details": triage}
    elif ax_code == EXIT_HARDWARE:
        status = "hardware_fault"
        verdict = {
            "status": status,
            "summary": f"Tenstorrent device abort or hardware fault during {a.cmd} on {case.name}.",
        }
        next_actions = ["ttfluid doctor --json", "Check tt-smi status and AICLK >= 1300 MHz before retrying."]
        err_obj = {"code": "HARDWARE_FAULT", "message": verdict["summary"]}
    else:
        status = "error"
        verdict = {
            "status": status,
            "summary": f"Runner exited with code {raw_rc} on {case.name}.",
        }
        next_actions = ["ttfluid doctor --json", f"ttfluid validate {case} --json"]
        err_obj = {"code": "RUNTIME_ERROR", "message": verdict["summary"]}

    receipt = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": a.cmd,
        "case": str(case),
        "solver": plan["solver"],
        "profile": resolved_profile,
        "iterations": a.iterations,
        "arch": resolved_arch,
        "chips": a.chips,
        "ok": ax_code == EXIT_OK,
        "status": status,
        "exit_code": ax_code,
        "wall_s": round(wall_s, 4),
        "rows_completed": parsed["rows_completed"],
        "residuals": parsed["residuals"],
        "forces": parsed["forces"],
        "diverged": bool(parsed["diverged"] or ax_code == EXIT_SOLVER),
        "triage": triage,
        "aiclk": parsed["aiclk"],
        "ms_device": parsed["ms_device"],
        "vs_emu": parsed["vs_emu"],
        "write_dir": str(write_dir) if write_dir is not None else None,
        "foam_file": foam_file,
        "resume_command": resume_cmd,
        "resumed": False,
        "skipped_compute": False,
    }
    should_write_receipt = bool(
        raised_exit
        or write_dir is not None
        or parsed["rows_completed"] is not None
        or parsed["device_result"] is not None
    )
    if should_write_receipt:
        try:
            write_receipt(receipt_dir, receipt)
        except OSError:
            warnings.append(f"Could not write receipt to {receipt_dir}.")

    if is_json:
        payload = envelope(
            a.cmd,
            ok=(ax_code == EXIT_OK),
            exit_code=ax_code,
            data=receipt,
            verdict=verdict,
            next_actions=next_actions,
            warnings=warnings,
            error=err_obj,
        )
        emit_json(payload)
    elif should_write_receipt or ax_code != EXIT_OK:
        summary_text = _format_human_run_summary(
            a.cmd, case, a.iterations, parsed, wall_s, ax_code, foam_file, resume_cmd, triage=triage
        )
        out = sys.stdout if ax_code == EXIT_OK else sys.stderr
        out.write(summary_text + "\n")

    if raised_exit or ax_code != EXIT_OK:
        raise SystemExit(ax_code)
    return EXIT_OK


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]

    is_json = json_requested(argv)
    if is_json:
        isolate_json_stdout()
    ap = _build_parser(json_mode=is_json)

    # Support `ttfluid --help-json` or `ttfluid <cmd> --help-json` before required-arg enforcement
    if "--help-json" in argv:
        target = None
        for tok in argv:
            if not tok.startswith("-"):
                target = tok
                break
        return _handle_schema(ap, target, is_json=True)

    try:
        a = ap.parse_args(argv)
        if not a.cmd:
            ap.error("a subcommand is required (validate, doctor, inspect, status, schema, run, check)")

        cmd_json = bool(is_json or getattr(a, "json", False))

        if a.cmd == "schema":
            return _handle_schema(ap, a.target, is_json=cmd_json)
        if a.cmd == "validate":
            return _emit_ux_result("validate", validate_case(a.case), cmd_json, format_human_validate)
        if a.cmd == "doctor":
            return _emit_ux_result("doctor", run_doctor(), cmd_json, format_human_doctor)
        if a.cmd == "inspect":
            return _emit_ux_result("inspect", inspect_case(a.case), cmd_json, format_human_inspect)
        if a.cmd == "status":
            return _emit_ux_result("status", check_status(a.dir), cmd_json, format_human_status)
        if a.cmd in ("run", "check"):
            return _handle_run_or_check(a, extra, ap, cmd_json)
    except SystemExit:
        raise
    except Exception as exc:
        if is_json:
            payload = envelope(
                "cli",
                ok=False,
                exit_code=EXIT_RUNTIME,
                data={},
                verdict={"status": "error", "summary": str(exc)},
                next_actions=["Run 'ttfluid doctor --json' to check environment health."],
                error={"code": type(exc).__name__, "message": str(exc)},
            )
            emit_json(payload)
            raise SystemExit(EXIT_RUNTIME)
        raise


if __name__ == "__main__":
    main()

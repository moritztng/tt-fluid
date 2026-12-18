"""CPU tests for G2+G3 UX/AX polish in ttfluid CLI.

Covers:
- Auto-profile selection (--profile auto|sram|dram-amg) and user flag precedence
- Read-only sysfs auto-arch detection (bh12/bh/wh + fallback)
- Auto-detection of forceCoeffs / forces function objects
- --show-plan (human and --json) on run and check without launching compute
- Structured unread/ignored OpenFOAM dictionary key warnings in validate
- Compact 3-line run header and aligned live convergence table formatter
- Instant divergence triage (human stderr block and --json exit code 5)
- Schema reflection of --profile and --show-plan
- Zero em dashes across all UX/AX code, docs, and tests
"""
import io
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ttfluid import cli
from ttfluid.ax import EXIT_SOLVER
from ttfluid.ux import (
    LiveConvergenceTable,
    detect_arch,
    diagnose_divergence,
    format_human_divergence_triage,
    format_run_header,
    validate_case,
)

REPO = Path(__file__).resolve().parents[1]


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "ttfluid", *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )


def _make_large_case_stub(tmp_path, n_cells=120_000):
    """Clone cases/pitzDaily and rewrite owner header note to simulate a large mesh without huge files."""
    dst = tmp_path / "large_case"
    shutil.copytree(REPO / "cases" / "pitzDaily", dst)
    owner = dst / "constant" / "polyMesh" / "owner"
    text = owner.read_text(encoding="utf-8", errors="replace")
    text = text.replace("nCells:12225", f"nCells:{n_cells}")
    owner.write_text(text, encoding="utf-8")
    return dst


def test_profile_auto_sram_and_dram_amg_and_user_precedence(tmp_path):
    # Small case (12,225 cells <= 50k/chip) -> auto selects sram
    p_small = _run_cli("run", str(REPO / "cases" / "pitzDaily"), "--show-plan", "--json")
    assert p_small.returncode == 0
    env_s = json.loads(p_small.stdout)
    assert env_s["ok"] is True
    assert env_s["verdict"]["status"] == "plan"
    assert env_s["data"]["profile"] == "sram"
    assert "--amg-depth" in env_s["data"]["runner_flags"]
    assert "--tabstream" not in env_s["data"]["runner_flags"]

    # Explicit --profile dram-amg overrides auto on small case
    p_override = _run_cli(
        "run", str(REPO / "cases" / "pitzDaily"), "--profile", "dram-amg", "--show-plan", "--json"
    )
    assert p_override.returncode == 0
    env_o = json.loads(p_override.stdout)
    assert env_o["data"]["profile"] == "dram-amg"
    assert "--tabstream" in env_o["data"]["runner_flags"]
    assert "--amg-kind" in env_o["data"]["runner_flags"]

    # Large case (120,000 cells > 50k/chip) -> auto selects dram-amg on 1 chip
    large = _make_large_case_stub(tmp_path, n_cells=120_000)
    p_large = _run_cli("run", str(large), "--chips", "1", "--show-plan", "--json")
    assert p_large.returncode == 0
    env_l = json.loads(p_large.stdout)
    assert env_l["data"]["profile"] == "dram-amg"
    assert "--tabstream" in env_l["data"]["runner_flags"]

    # Explicit --profile sram overrides auto on large case
    p_large_sram = _run_cli("run", str(large), "--profile", "sram", "--show-plan", "--json")
    assert p_large_sram.returncode == 0
    env_ls = json.loads(p_large_sram.stdout)
    assert env_ls["data"]["profile"] == "sram"
    assert "--tabstream" not in env_ls["data"]["runner_flags"]

    # 4 chips on 120,000 cells = 30,000 cells/chip <= 50k -> auto selects sram
    p_large_4 = _run_cli("run", str(large), "--chips", "4", "--show-plan", "--json")
    assert p_large_4.returncode == 0
    assert json.loads(p_large_4.stdout)["data"]["profile"] == "sram"

    # Explicit user `-- <runner flags>` take strict precedence over profile defaults
    p_user = _run_cli(
        "run", str(REPO / "cases" / "pitzDaily"), "--profile", "sram", "--show-plan", "--json",
        "--", "--cse", "4", "--amg-depth", "2",
    )
    assert p_user.returncode == 0
    flags = json.loads(p_user.stdout)["data"]["runner_flags"]
    assert flags.count("--cse") == 1
    assert flags[flags.index("--cse") + 1] == "4"
    assert flags.count("--amg-depth") == 1
    assert flags[flags.index("--amg-depth") + 1] == "2"


def test_detect_arch_sysfs_read_only(tmp_path):
    # Missing sysfs -> fallback bh
    arch, reason = detect_arch(sysfs_root=tmp_path / "missing")
    assert arch == "bh"
    assert "defaulting to bh" in reason

    # Galaxy Blackhole -> bh12
    sf_glx = tmp_path / "sys_glx"
    (sf_glx / "tenstorrent!0").mkdir(parents=True)
    (sf_glx / "tenstorrent!0" / "tt_card_type").write_text("galaxy-blackhole\n", encoding="utf-8")
    arch, _ = detect_arch(sysfs_root=sf_glx)
    assert arch == "bh12"

    # Blackhole p150a -> bh
    sf_bh = tmp_path / "sys_bh"
    (sf_bh / "tenstorrent!0").mkdir(parents=True)
    (sf_bh / "tenstorrent!0" / "tt_card_type").write_text("p150a\n", encoding="utf-8")
    arch, _ = detect_arch(sysfs_root=sf_bh)
    assert arch == "bh"

    # Wormhole n150 -> wh
    sf_wh = tmp_path / "sys_wh"
    (sf_wh / "tenstorrent!0").mkdir(parents=True)
    (sf_wh / "tenstorrent!0" / "tt_card_type").write_text("n150\n", encoding="utf-8")
    arch, _ = detect_arch(sysfs_root=sf_wh)
    assert arch == "wh"


def test_auto_detect_force_coeffs_and_show_plan_human_and_json(tmp_path):
    case = tmp_path / "pitz_forces"
    shutil.copytree(REPO / "cases" / "pitzDaily", case)
    ctrl = case / "system" / "controlDict"
    ctrl.write_text(
        ctrl.read_text(encoding="utf-8").replace(
            "#includeFunc streamlines",
            """forceCoeffsAll
    {
        type forceCoeffs;
        patches (lowerWall);
        rho rhoInf;
        rhoInf 1.225;
        liftDir (0 1 0);
        dragDir (1 0 0);
        CofR (0 0 0);
        pitchAxis (0 0 1);
        magUInf 10;
        lRef 1;
        Aref 1;
    }""",
        ),
        encoding="utf-8",
    )

    # JSON --show-plan on check
    p_json = _run_cli("check", str(case), "-n", "25", "--arch", "bh12", "--show-plan", "--json")
    assert p_json.returncode == 0
    env = json.loads(p_json.stdout)
    assert env["verdict"]["status"] == "plan"
    assert env["data"]["arch"] == "bh12"
    assert env["data"]["forces_object"]["name"] == "forceCoeffsAll"
    assert env["data"]["forces_object"]["type"] == "forceCoeffs"
    flags = env["data"]["runner_flags"]
    assert "--forces" in flags and flags[flags.index("--forces") + 1] == "forceCoeffsAll"
    assert env["data"]["memory_estimate"]["host_ram_est_mb"] > 0

    # Human --show-plan on run
    p_hum = _run_cli("run", str(case), "-n", "25", "--show-plan")
    assert p_hum.returncode == 0
    assert "Plan: profile=sram" in p_hum.stdout
    assert "forces=forceCoeffsAll" in p_hum.stdout
    assert "memory est:" in p_hum.stdout
    assert "runner flags:" in p_hum.stdout


def test_validate_unread_openfoam_dict_key_warnings(tmp_path):
    case = tmp_path / "unread_pitz"
    shutil.copytree(REPO / "cases" / "pitzDaily", case)

    # Inject unread controlDict key, unread laplacianSchemes entry, ignored solver option, and unread SIMPLE key
    ctrl = case / "system" / "controlDict"
    ctrl.write_text(ctrl.read_text(encoding="utf-8") + "\ncustomUnusedFlag yes;\n", encoding="utf-8")

    sch = case / "system" / "fvSchemes"
    sch.write_text(
        sch.read_text(encoding="utf-8").replace(
            "default         Gauss linear corrected;",
            "default         Gauss linear corrected;\n    laplacian(DT,passiveScalar) Gauss linear corrected;",
        ),
        encoding="utf-8",
    )

    sol = case / "system" / "fvSolution"
    sol.write_text(
        sol.read_text(encoding="utf-8")
        .replace("smoother        GaussSeidel;", "smoother        GaussSeidel;\n        cacheAgglomeration true;")
        .replace("consistent      yes;", "consistent      yes;\n    extraUnusedSwitch yes;"),
        encoding="utf-8",
    )

    res = validate_case(case)
    # Benign unread keys and write-only function objects must NOT fail validation
    assert res["ok"] is True
    assert res["exit_code"] == 0
    assert res["verdict"]["status"] == "pass"

    warnings = res["warnings"]
    assert len(warnings) >= 5
    codes = {w["code"] for w in warnings}
    assert "W_SKIPPED_FUNCTION_OBJECT" in codes
    assert "W_UNREAD_CONTROL_KEY" in codes
    assert "W_UNREAD_DIV_SCHEME" in codes
    assert "W_UNREAD_LAPLACIAN_SCHEME" in codes
    assert "W_IGNORED_SOLVER_OPTION" in codes
    assert "W_UNREAD_SOLUTION_KEY" in codes
    for w in warnings:
        for req_key in ("code", "file", "key", "value", "why", "fix"):
            assert req_key in w and w[req_key], f"Missing {req_key} in warning {w}"

    # Verify CLI --json surfaces the same structured warnings
    proc = _run_cli("validate", str(case), "--json")
    assert proc.returncode == 0
    env = json.loads(proc.stdout)
    assert env["verdict"]["status"] == "pass"
    assert len(env["warnings"]) == len(warnings)
    assert len(env["data"]["unread_keys"]) == len(warnings)


def test_compact_header_and_live_convergence_table(tmp_path):
    plan = {
        "version": "0.1.0",
        "command": "run",
        "case": "/tmp/cases/pitzDaily",
        "case_display": "cases/pitzDaily",
        "solver": "simpleFoam",
        "turbulence_model": "kOmegaSST",
        "cells": 12225,
        "end_time": "2000",
        "iterations": 1000,
        "profile": "sram",
        "arch": "bh",
        "chips": 1,
        "write_dir": "/tmp/out/pitz",
        "resume": True,
        "forces_object": {"name": "forceCoeffsAll", "type": "forceCoeffs"},
        "mode_label": "run (device, --no-check)",
        "memory_estimate": {"total_cores": 110, "cells_per_core": 112},
    }
    hdr_lines = format_run_header(plan).splitlines()
    assert len(hdr_lines) == 3
    assert "simpleFoam (kOmegaSST)" in hdr_lines[0] and "12,225 cells" in hdr_lines[0]
    assert "profile=sram" in hdr_lines[1] and "arch=bh" in hdr_lines[1] and "max_iters=1000" in hdr_lines[1]
    assert "/tmp/out/pitz" in hdr_lines[2] and "resume=on" in hdr_lines[2] and "forces=forceCoeffsAll" in hdr_lines[2]

    # Steady RANS table with Cd/Cl
    tbl_rans = LiveConvergenceTable(solver="simpleFoam", max_iterations=100, has_forces=True)
    out1 = tbl_rans.format_row(10, {"U": 8.4e-3, "p": 4.2e-2, "k": 2.9e-3, "omega": 1.8e-3, "Cd_in": 0.4219, "Cl_in": -0.0084}, 1.25)
    assert len(out1) == 2
    assert "iter" in out1[0] and "omega" in out1[0] and "Cd" in out1[0] and "Cl" in out1[0] and "ETA" in out1[0]
    assert "8.40e-03" in out1[1] and "0.4219" in out1[1] and "1.25s" in out1[1]

    # Transient VOF table with alpha + Co_max + alphaCo
    tbl_vof = LiveConvergenceTable(solver="interFoam", max_iterations=50)
    out_vof = tbl_vof.format_row(5, {"U": 1.1e-3, "p_rgh": 5.0e-3, "alpha": 1.0e-4, "Co_max": 0.32, "alphaCo": 0.14}, 2.0)
    assert "step" in out_vof[0] and "alpha" in out_vof[0] and "Co_max" in out_vof[0] and "alphaCo" in out_vof[0]

    # Human CLI check emits 3-line header and aligned table; --json emits pure JSON
    out_jsonl = str(tmp_path / "cavity.jsonl")
    p_hum = _run_cli("check", str(REPO / "cases" / "cavity"), "-n", "3", "--out", out_jsonl)
    assert p_hum.returncode == 0
    assert "icoFoam (laminar)" in p_hum.stdout
    assert "Plan: profile=sram" in p_hum.stdout
    assert "step" in p_hum.stdout and "ETA" in p_hum.stdout

    p_json = _run_cli("check", str(REPO / "cases" / "cavity"), "-n", "3", "--out", out_jsonl, "--json")
    assert p_json.returncode == 0
    env = json.loads(p_json.stdout)
    assert env["ok"] is True
    assert "Plan:" not in p_json.stdout


def test_divergence_triage_unit_and_cli_exit_5(monkeypatch, capsys, tmp_path):
    # Unit test for steady RANS, VOF, and compressible triage
    parsed = {
        "diverged": True,
        "diverged_iter": 42,
        "non_finite_fields": ["p", "U"],
        "last_row": {"U": float("nan"), "p": float("inf")},
        "history_rows": [
            (40, {"U": 1.0e-2, "p": 1.1e-2}),
            (41, {"U": 1.2e-2, "p": 1.2e-2}),
            (42, {"U": 2.4e-1, "p": 8.4e4}),
        ],
    }
    tr_simple = diagnose_divergence(parsed, solver="simpleFoam", case="/tmp/c")
    assert tr_simple["failing_iteration"] == 42
    assert tr_simple["non_finite_fields"] == ["U", "p"]
    assert tr_simple["last_finite_jump"]["field"] == "p"
    assert tr_simple["last_finite_jump"]["prev_iter"] == 41
    assert tr_simple["last_finite_jump"]["curr_iter"] == 42
    assert any("relaxationFactors" in h for h in tr_simple["hints"])

    tr_vof = diagnose_divergence(parsed, solver="interFoam")
    assert any("deltaT" in h and "maxCo" in h for h in tr_vof["hints"])

    tr_comp = diagnose_divergence(parsed, solver="rhoSimpleFoam")
    assert any("pMin/pMax" in h or "tsolve jacobi" in h for h in tr_comp["hints"])

    hum_block = format_human_divergence_triage(tr_simple)
    assert "Divergence Triage:" in hum_block
    assert "failing iteration: 42" in hum_block
    assert "last finite jump:" in hum_block

    # End-to-end CLI test with mocked diverging runner (both --json and human)
    def _fake_diverging_runner(mod_name, run_name=None):
        print("emu row 0 U 0.1 p 0.2", flush=True)
        print("emu row 1 U 0.15 p 25.0", flush=True)
        print("DIVERGED: outer iteration 3 of this run: p, U not finite (U=nan p=inf); the program stopped there", flush=True)
        raise SystemExit(4)

    monkeypatch.setattr(runpy, "run_module", _fake_diverging_runner)

    out_jsonl = str(tmp_path / "runs.jsonl")
    with pytest.raises(SystemExit) as exc_j:
        cli.main(["check", str(REPO / "cases" / "pitzDaily"), "-n", "5", "--out", out_jsonl, "--json"])
    assert exc_j.value.code == EXIT_SOLVER
    cap_j = capsys.readouterr()
    env = json.loads(cap_j.out)
    assert env["ok"] is False
    assert env["exit_code"] == 5
    assert env["verdict"]["status"] == "diverged"
    assert env["verdict"]["triage"]["failing_iteration"] == 3
    assert set(env["verdict"]["triage"]["non_finite_fields"]) == {"p", "U"}
    assert env["verdict"]["triage"]["last_finite_jump"]["field"] == "p"
    assert len(env["next_actions"]) >= 2

    with pytest.raises(SystemExit) as exc_h:
        cli.main(["check", str(REPO / "cases" / "pitzDaily"), "-n", "5", "--out", out_jsonl])
    assert exc_h.value.code == EXIT_SOLVER
    cap_h = capsys.readouterr()
    assert "Divergence Triage:" in cap_h.err
    assert "failing iteration: 3" in cap_h.err
    assert "p, U" in cap_h.err or "U, p" in cap_h.err


def test_schema_reflects_profile_and_show_plan():
    proc = _run_cli("schema", "--json")
    assert proc.returncode == 0
    env = json.loads(proc.stdout)
    caps = env["data"]["capabilities"]
    assert caps["profiles"] == ["auto", "sram", "dram-amg"]
    for cmd_name in ("run", "check"):
        arg_names = {a["name"] for a in env["data"]["commands"][cmd_name]["arguments"]}
        assert "profile" in arg_names
        assert "show_plan" in arg_names
        arch_arg = next(a for a in env["data"]["commands"][cmd_name]["arguments"] if a["name"] == "arch")
        assert "auto" in arch_arg["choices"]


def test_show_plan_refuses_unsupported_case(tmp_path):
    """Can-fail arm: an unsupported OpenFOAM case must fail loudly with exit code 3 even on --show-plan."""
    bad = tmp_path / "moving_mesh_case"
    shutil.copytree(REPO / "cases" / "pitzDaily", bad)
    (bad / "constant" / "dynamicMeshDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\n"
        "dynamicFvMesh dynamicMotionSolverFvMesh;\n",
        encoding="utf-8",
    )
    p_json = _run_cli("run", str(bad), "--show-plan", "--json")
    assert p_json.returncode == 3
    env = json.loads(p_json.stdout)
    assert env["ok"] is False
    assert env["exit_code"] == 3
    assert env["error"]["code"] == "UNSUPPORTED_CASE"
    assert "dynamicMeshDict" in env["error"]["message"]

    p_hum = _run_cli("run", str(bad), "--show-plan")
    assert p_hum.returncode == 3
    assert "dynamicMeshDict" in p_hum.stderr


def test_zero_em_dashes_in_ux_polish_files():
    targets = [
        REPO / "ttfluid" / "ax.py",
        REPO / "ttfluid" / "ux.py",
        REPO / "ttfluid" / "cli.py",
        REPO / "AGENTS.md",
        REPO / "skills" / "tt-fluid" / "SKILL.md",
        REPO / "tests" / "test_ux_polish.py",
        REPO / "tests" / "test_agent_experience.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {path}"

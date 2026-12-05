"""End-to-end autonomous agent dogfood tests for the ttfluid CLI + AX contract.

Simulates an autonomous agent operating `ttfluid` solely via CLI subprocesses with
`--json` and verifies:
- Schema discovery (`schema --json`, `--help-json`)
- Environment/hardware diagnostics (`doctor --json`)
- Zero-compute case validation (`validate --json`) on valid, missing-mesh, and unsupported cases
- CPU emulator execution (`check -n 5 --write DIR --json`) with zero stray stdout noise
- Idempotent `--resume` via `.ttfluid_receipt.json` and automatic ParaView `.foam` stub creation
- Case inspection (`inspect --json`) and run status (`status --json`)
- Structured JSON error envelopes and deterministic exit codes on invalid flags and bad inputs
- Zero em dashes across all AX/UX CLI code, docs, and tests
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REQUIRED_ENVELOPE_KEYS = {
    "ok",
    "schema_version",
    "command",
    "exit_code",
    "data",
    "verdict",
    "next_actions",
    "warnings",
    "error",
}


def _run_cli(*args):
    proc = subprocess.run(
        [sys.executable, "-m", "ttfluid", *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    return proc


def _parse_envelope(proc):
    """Assert stdout is one clean JSON object matching the AX envelope contract."""
    raw = proc.stdout.strip()
    assert raw, f"Expected JSON on stdout, got empty stdout. stderr={proc.stderr!r}"
    payload = json.loads(raw)
    assert isinstance(payload, dict)
    assert REQUIRED_ENVELOPE_KEYS.issubset(payload.keys()), f"Missing keys: {REQUIRED_ENVELOPE_KEYS - set(payload.keys())}"
    assert isinstance(payload["verdict"], dict)
    assert "status" in payload["verdict"] and "summary" in payload["verdict"]
    assert isinstance(payload["next_actions"], list)
    assert isinstance(payload["warnings"], list)
    assert payload["exit_code"] == proc.returncode
    assert payload["ok"] is (proc.returncode == 0)
    return payload


def test_agent_schema_discovery_and_help_json():
    p1 = _run_cli("schema", "--json")
    assert p1.returncode == 0
    env = _parse_envelope(p1)
    assert env["command"] == "schema"
    cmds = env["data"]["commands"]
    for expected in ("validate", "doctor", "inspect", "status", "schema", "run", "check"):
        assert expected in cmds
    caps = env["data"]["capabilities"]
    assert "simpleFoam" in caps["solvers"]["all"]
    assert "kOmegaSST" in caps["turbulence_models"]
    assert "fixedValue" in caps["boundary_conditions"]
    assert env["data"]["exit_codes"]["0"]
    assert env["data"]["exit_codes"]["2"]
    assert env["data"]["exit_codes"]["5"]

    p2 = _run_cli("--help-json")
    assert p2.returncode == 0
    env2 = _parse_envelope(p2)
    assert set(env2["data"]["commands"].keys()) == set(cmds.keys())

    p3 = _run_cli("schema", "validate", "--json")
    assert p3.returncode == 0
    env3 = _parse_envelope(p3)
    assert list(env3["data"]["commands"].keys()) == ["validate"]


def test_agent_doctor_verdict_and_next_actions():
    proc = _run_cli("doctor", "--json")
    assert proc.returncode == 0
    env = _parse_envelope(proc)
    assert env["command"] == "doctor"
    assert env["verdict"]["status"] in ("ready", "cpu_only", "warn")
    assert env["data"]["packages"]["numpy"]["installed"] is True
    assert env["data"]["packages"]["scipy"]["installed"] is True
    assert env["data"]["openfoam"]["optional_at_runtime"] is True
    assert len(env["next_actions"]) >= 1


@pytest.mark.parametrize("case_name,expected_app", [
    ("pitzDaily", "simpleFoam"),
    ("cavity", "icoFoam"),
    ("damBreak", "interFoam"),
])
def test_agent_validate_included_cases_pass(case_name, expected_app):
    proc = _run_cli("validate", str(REPO / "cases" / case_name), "--json")
    assert proc.returncode == 0
    env = _parse_envelope(proc)
    assert env["command"] == "validate"
    assert env["verdict"]["status"] == "pass"
    assert env["data"]["application"] == expected_app
    assert env["data"]["mesh"]["cells"] > 0
    assert env["data"]["mesh"]["patch_count"] > 0
    assert env["data"]["recommended_profile"]["chips"] >= 1
    assert env["data"]["issues"] == []


def test_agent_validate_missing_mesh_and_unsupported_feature(tmp_path):
    # 1. Missing polyMesh -> exit code 2 + structured JSON error envelope
    broken = tmp_path / "broken_case"
    (broken / "system").mkdir(parents=True)
    proc = _run_cli("validate", str(broken), "--json")
    assert proc.returncode == 2
    env = _parse_envelope(proc)
    assert env["ok"] is False
    assert env["verdict"]["status"] == "invalid"
    assert env["error"]["code"] == "INCOMPLETE_CASE"
    assert len(env["data"]["issues"]) >= 1

    # 2. Unsupported solver feature -> exit code 3 + actionable file/key/hint
    unsup = tmp_path / "unsup_pitz"
    shutil.copytree(REPO / "cases" / "pitzDaily", unsup)
    sch = unsup / "system" / "fvSchemes"
    sch.write_text(sch.read_text().replace("default         steadyState;", "default         backward;"))
    proc2 = _run_cli("validate", str(unsup), "--json")
    assert proc2.returncode == 3
    env2 = _parse_envelope(proc2)
    assert env2["ok"] is False
    assert env2["verdict"]["status"] == "unsupported"
    assert env2["error"]["code"] == "UNSUPPORTED_CASE"
    issue = env2["data"]["issues"][0]
    assert issue["file"] == "system/fvSchemes"
    assert "ddtSchemes" in issue["key"]
    assert issue["hint"]


def test_agent_check_inspect_status_resume_and_foam_e2e(tmp_path):
    case = REPO / "cases" / "cavity"
    out_dir = tmp_path / "cavity_out"

    # 1. Run CPU emulator check with --write and --json
    proc = _run_cli("check", str(case), "-n", "5", "--write", str(out_dir), "--json")
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    env = _parse_envelope(proc)
    assert env["command"] == "check"
    assert env["verdict"]["status"] == "completed"
    assert "U" in env["data"]["residuals"] and "p" in env["data"]["residuals"]
    assert env["data"]["diverged"] is False
    assert env["data"]["resumed"] is False
    assert env["data"]["skipped_compute"] is False

    # Verify ParaView .foam stub and receipt were created
    foam_path = Path(env["data"]["foam_file"])
    assert foam_path.is_file() and foam_path.name == "cavity.foam"
    assert (out_dir / ".ttfluid_receipt.json").is_file()

    # 2. Idempotent --resume skips compute
    proc_res = _run_cli("check", str(case), "-n", "5", "--write", str(out_dir), "--resume", "--json")
    assert proc_res.returncode == 0
    env_res = _parse_envelope(proc_res)
    assert env_res["verdict"]["status"] == "resumed"
    assert env_res["data"]["resumed"] is True
    assert env_res["data"]["skipped_compute"] is True

    # 3. Inspect output directory
    proc_ins = _run_cli("inspect", str(out_dir), "--json")
    assert proc_ins.returncode == 0
    env_ins = _parse_envelope(proc_ins)
    assert env_ins["command"] == "inspect"
    assert env_ins["data"]["mesh"]["cells"] == 400
    assert env_ins["data"]["paraview"]["ready"] is True
    assert str(foam_path) in env_ins["data"]["paraview"]["foam_files"]

    # 4. Check status from output directory
    proc_st = _run_cli("status", str(out_dir), "--json")
    assert proc_st.returncode == 0
    env_st = _parse_envelope(proc_st)
    assert env_st["command"] == "status"
    assert env_st["verdict"]["status"] == "completed"
    assert "U" in env_st["data"]["residuals"]
    assert "--resume" in env_st["data"]["resume_command"]
    assert env_st["data"]["foam_file"] == str(foam_path)


def test_agent_check_preflight_shortcut():
    proc = _run_cli("check", str(REPO / "cases" / "pitzDaily"), "--preflight", "--json")
    assert proc.returncode == 0
    env = _parse_envelope(proc)
    assert env["command"] == "validate"
    assert env["verdict"]["status"] == "pass"


@pytest.mark.parametrize("bad_args", [
    ("validate", "--bogus-flag", "--json"),
    ("--json", "--unknown-global"),
    ("check", str(REPO / "cases" / "cavity"), "--arch", "bh99", "--json"),
    ("schema", "nonexistent_cmd", "--json"),
])
def test_agent_bad_flags_emit_valid_json_error_exit_2(bad_args):
    proc = _run_cli(*bad_args)
    assert proc.returncode == 2
    env = _parse_envelope(proc)
    assert env["ok"] is False
    assert env["error"] is not None
    assert env["error"]["message"]


def test_zero_em_dashes_in_ax_ux_files():
    targets = [
        REPO / "ttfluid" / "ax.py",
        REPO / "ttfluid" / "ux.py",
        REPO / "ttfluid" / "cli.py",
        REPO / "AGENTS.md",
        REPO / "skills" / "tt-fluid" / "SKILL.md",
        REPO / "tests" / "test_agent_experience.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {path}"

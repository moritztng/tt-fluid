"""Regression tests from live Blackhole E2E release rehearsal (flx2-e2e-rehearsal)."""

import io
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from ttfluid import ax, ux

ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "ttfluid", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )


def _strict_loads(text):
    def _reject_const(tok):
        raise ValueError(f"Non-RFC-8259 JSON constant: {tok}")

    return json.loads(text, parse_constant=_reject_const)


def test_validate_ignores_unused_set_constraint_types(tmp_path):
    """Unused #includeEtc setConstraintTypes entries must not trigger false BC errors."""
    case = tmp_path / "pitz_constraints"
    shutil.copytree(PITZ, case)
    u_file = case / "0" / "U"
    u_text = u_file.read_text(encoding="utf-8")
    idx = u_text.rfind("}")
    assert idx != -1
    u_text = u_text[:idx] + '\n    #includeEtc "caseDicts/setConstraintTypes"\n' + u_text[idx:]
    u_file.write_text(u_text, encoding="utf-8")

    res = ux.validate_case(case)
    assert res["ok"] is True
    assert res["exit_code"] == ax.EXIT_OK
    assert res["data"]["issues"] == []


def test_validate_still_rejects_active_unsupported_constraint_patch(tmp_path):
    """If polyMesh actually contains a wedge patch, validate must still flag it."""
    case = tmp_path / "pitz_wedge"
    shutil.copytree(PITZ, case)
    b_file = case / "constant" / "polyMesh" / "boundary"
    b_text = b_file.read_text(encoding="utf-8").replace("type            empty;", "type            wedge;", 1)
    b_file.write_text(b_text, encoding="utf-8")
    u_file = case / "0" / "U"
    u_text = u_file.read_text(encoding="utf-8")
    idx = u_text.rfind("}")
    u_text = u_text[:idx] + '\n    #includeEtc "caseDicts/setConstraintTypes"\n' + u_text[idx:]
    u_file.write_text(u_text, encoding="utf-8")

    res = ux.validate_case(case)
    assert res["ok"] is False
    assert res["exit_code"] == ax.EXIT_PREFLIGHT
    assert any(issue["value"] == "wedge" for issue in res["data"]["issues"])


def test_doctor_dev_nodes_excludes_directories(tmp_path, monkeypatch):
    """dev_nodes in doctor must exclude subdirectories such as /dev/tenstorrent/by-id."""
    fake_dev = tmp_path / "dev_tt"
    fake_dev.mkdir()
    (fake_dev / "0").write_text("", encoding="utf-8")
    (fake_dev / "1").write_text("", encoding="utf-8")
    (fake_dev / "by-id").mkdir()

    real_path = ux.Path

    def _fake_path(arg, *rest):
        if str(arg) == "/dev/tenstorrent" and not rest:
            return fake_dev
        return real_path(arg, *rest)

    monkeypatch.setattr(ux, "Path", _fake_path)
    res = ux.run_doctor()
    nodes = res["data"]["tenstorrent"]["dev_nodes"]
    assert all(not n.endswith("by-id") for n in nodes)
    assert len(nodes) == 2


def test_schema_solvers_all_has_no_duplicates():
    """schema --json capabilities.solvers.all must not list duplicate solver names."""
    r = _run_cli("schema", "--json")
    assert r.returncode == 0
    payload = _strict_loads(r.stdout)
    solvers_all = payload["data"]["capabilities"]["solvers"]["all"]
    assert len(solvers_all) == len(set(solvers_all))


def test_emit_json_and_receipt_strict_rfc8259_on_nan_inf(tmp_path):
    """emit_json and write_receipt must sanitize NaN/Inf to valid RFC 8259 JSON."""
    payload = ax.envelope(
        "run",
        ok=False,
        exit_code=ax.EXIT_SOLVER,
        data={
            "residuals": {"U": 0.5, "k": math.nan, "omega": math.inf, "p": -math.inf},
        },
    )
    buf = io.StringIO()
    ax.emit_json(payload, stream=buf)
    parsed = _strict_loads(buf.getvalue())
    assert parsed["data"]["residuals"] == {"U": 0.5, "k": "NaN", "omega": "Inf", "p": "-Inf"}

    receipt_path = ax.write_receipt(tmp_path, payload["data"])
    rec = _strict_loads(receipt_path.read_text(encoding="utf-8"))
    assert rec["residuals"] == {"U": 0.5, "k": "NaN", "omega": "Inf", "p": "-Inf"}


def test_autonomous_agent_e2e_loop_cpu_strict_json(tmp_path):
    """Follow SKILL.md literally using only --json outputs and exit codes on CPU."""
    case = tmp_path / "pitzDaily"
    out_dir = tmp_path / "out_pitz"
    shutil.copytree(PITZ, case)

    # 1. doctor
    r_doc = _run_cli("doctor", "--json")
    assert r_doc.returncode == 0
    _strict_loads(r_doc.stdout)

    # 2. validate
    r_val = _run_cli("validate", str(case), "--json")
    assert r_val.returncode == 0
    val_env = _strict_loads(r_val.stdout)
    assert val_env["ok"] is True
    assert val_env["verdict"]["status"] == "pass"

    # 3. inspect
    r_ins = _run_cli("inspect", str(case), "--json")
    assert r_ins.returncode == 0
    ins_env = _strict_loads(r_ins.stdout)
    assert ins_env["data"]["application"] == "simpleFoam"
    assert ins_env["data"]["mesh"]["cells"] == 12225

    # 4. show-plan
    r_plan = _run_cli("check", str(case), "-n", "2", "--profile", "auto", "--show-plan", "--json")
    assert r_plan.returncode == 0
    plan_env = _strict_loads(r_plan.stdout)
    assert plan_env["verdict"]["status"] == "plan"
    assert plan_env["data"]["profile"] == "sram"

    # 5. check --write --json
    r_chk = _run_cli("check", str(case), "-n", "2", "--profile", "auto", "--write", str(out_dir), "--json")
    assert r_chk.returncode == 0
    chk_env = _strict_loads(r_chk.stdout)
    assert chk_env["ok"] is True
    foam_file = Path(chk_env["data"]["foam_file"])
    assert foam_file.is_file()

    # 6. idempotent --resume
    r_res = _run_cli("check", str(case), "-n", "2", "--profile", "auto", "--write", str(out_dir), "--resume", "--json")
    assert r_res.returncode == 0
    res_env = _strict_loads(r_res.stdout)
    assert res_env["data"]["resumed"] is True
    assert res_env["data"]["skipped_compute"] is True

    # 7. status --json
    r_st = _run_cli("status", str(out_dir), "--json")
    assert r_st.returncode == 0
    st_env = _strict_loads(r_st.stdout)
    assert st_env["ok"] is True
    assert st_env["data"]["status"] == "completed"
    assert st_env["data"]["foam_file"] == str(foam_file)


def test_json_mode_isolates_os_fd1_from_cpp_leaks():
    """C/C++ writes to OS fd 1 (including atexit) must route to stderr in --json mode."""
    code = r"""
import atexit, os, ttfluid.cli as cli
_orig = cli.run_doctor
def _wrapped(*a, **kw):
    os.write(1, b"UMD startup fd1 leak\n")
    atexit.register(lambda: os.write(1, b"UMD atexit fd1 leak\n"))
    return _orig(*a, **kw)
cli.run_doctor = _wrapped
cli.main(["doctor", "--json"])
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = _strict_loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["command"] == "doctor"
    assert "UMD startup fd1 leak" in proc.stderr
    assert "UMD atexit fd1 leak" in proc.stderr


def test_dram_amg_profile_includes_wplace_for_span3():
    """DRAM_AMG uses --span 3, which requires --wplace to avoid AssertionError on large cases."""
    from ttfluid import cli

    assert "--span" in cli.DRAM_AMG
    assert "--wplace" in cli.DRAM_AMG
    wplace_idx = cli.DRAM_AMG.index("--wplace")
    assert int(cli.DRAM_AMG[wplace_idx + 1]) >= 1


def test_human_run_summary_printed_on_normal_exit_ok(tmp_path):
    """Normal successful human run/check must print completion summary and ParaView handoff."""
    case = tmp_path / "pitzDaily"
    out_dir = tmp_path / "out_human"
    shutil.copytree(PITZ, case)

    r = _run_cli("check", str(case), "-n", "1", "--profile", "auto", "--write", str(out_dir))
    assert r.returncode == 0
    assert "ttfluid check [ok] pitzDaily" in r.stdout
    assert "paraview:" in r.stdout
    assert (out_dir / "pitzDaily.foam").is_file()

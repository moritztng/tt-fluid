"""Unified Agent Experience (AX) contract for the ttfluid CLI.

Provides:
- Deterministic exit codes (0, 2, 3, 4, 5, 6)
- Uniform --json response envelope on stdout (all human logs routed to stderr)
- AXArgumentParser subclass so usage/flag errors emit valid JSON when --json is active
- Live argparse + capability schema introspection for `ttfluid schema` and `--help-json`
- Idempotent run receipts (.ttfluid_receipt.json) and ParaView .foam stub helpers
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from ttfluid import __version__

SCHEMA_VERSION = "1.0"
RECEIPT_NAME = ".ttfluid_receipt.json"

# Deterministic exit codes
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PREFLIGHT = 3
EXIT_HARDWARE = 4
EXIT_SOLVER = 5
EXIT_RUNTIME = 6

EXIT_CODES = {
    EXIT_OK: "Success, converged, or validation passed",
    EXIT_USAGE: "Usage, argument, or case-structure error",
    EXIT_PREFLIGHT: "Preflight failure, unsupported solver feature or BC, or missing dependency",
    EXIT_HARDWARE: "Hardware, Tenstorrent device, or AICLK throttling fault",
    EXIT_SOLVER: "Solver diverged, NaN detected, or accuracy parity gate failed",
    EXIT_RUNTIME: "Runtime or execution error",
}

ENVELOPE_SCHEMA = {
    "ok": "boolean: true when exit_code == 0",
    "schema_version": "string: AX envelope schema version",
    "command": "string: subcommand name (validate, doctor, inspect, run, check, status, schema, cli)",
    "exit_code": "integer: deterministic exit code (0, 2, 3, 4, 5, 6)",
    "data": "object: command-specific structured payload",
    "verdict": "object: {status: string, summary: string, triage?: object} machine-readable outcome",
    "next_actions": "array[string]: concrete follow-up commands or fixes",
    "warnings": "array[string|object]: non-fatal warnings (structured {code, file, key, value, why, fix} or string)",
    "error": "object|null: {code: string, message: string, details?: any} on failure",
}


def envelope(
    command,
    *,
    ok=True,
    exit_code=EXIT_OK,
    data=None,
    verdict=None,
    next_actions=None,
    warnings=None,
    error=None,
):
    """Build the uniform JSON response envelope."""
    return {
        "ok": bool(ok),
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "exit_code": int(exit_code),
        "data": {} if data is None else data,
        "verdict": verdict or {"status": "ok" if ok else "error", "summary": ""},
        "next_actions": list(next_actions or []),
        "warnings": list(warnings or []),
        "error": error,
    }


def _sanitize_json(obj):
    """Recursively replace non-finite floats so emitted JSON is strict RFC 8259."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


_JSON_STREAM = None


def isolate_json_stdout():
    """Route OS fd 1 to fd 2 so C/C++ UMD/tt-metal stdout cannot corrupt --json output.

    Preserves non-fd-1 Python streams (e.g. pytest capsys or StringIO).
    Does not restore fd 1 before exit so C++ atexit destructors also write to stderr.
    """
    global _JSON_STREAM
    if _JSON_STREAM is not None:
        return _JSON_STREAM
    if sys.stdout is not sys.__stdout__:
        return None
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    if fd != 1:
        return None
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fd = os.dup(1)
    os.dup2(2, 1)
    _JSON_STREAM = os.fdopen(saved_fd, "w", encoding="utf-8", buffering=1)
    return _JSON_STREAM


def emit_json(payload, stream=None):
    """Write one clean strict RFC 8259 JSON envelope to stdout."""
    if stream is not None:
        out = stream
    elif _JSON_STREAM is not None and sys.stdout is sys.__stdout__:
        out = _JSON_STREAM
    else:
        out = sys.stdout
    out.write(json.dumps(_sanitize_json(payload), indent=2, default=str, allow_nan=False) + "\n")
    out.flush()


def json_requested(argv):
    """Return True if --json or --help-json appears before any `--` passthrough marker."""
    head = argv[: argv.index("--")] if "--" in argv else argv
    return "--json" in head or "--help-json" in head


class AXArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits a structured JSON error envelope when --json is active."""

    def __init__(self, *args, json_mode=False, command_name="cli", **kwargs):
        self._json_mode = json_mode
        self._command_name = command_name
        super().__init__(*args, **kwargs)

    def _is_json(self):
        return bool(self._json_mode)

    def error(self, message):
        if self._is_json():
            payload = envelope(
                self._command_name,
                ok=False,
                exit_code=EXIT_USAGE,
                data={"prog": self.prog},
                verdict={"status": "error", "summary": message},
                next_actions=[
                    "Run 'ttfluid schema --json' to inspect valid subcommands and flags.",
                    f"Run '{self.prog} --help' for usage details.",
                ],
                error={"code": "USAGE_ERROR", "message": message},
            )
            emit_json(payload)
            raise SystemExit(EXIT_USAGE)
        super().error(message)

    def exit(self, status=0, message=None):
        if self._is_json() and status != 0:
            msg = (message or "argument parsing failed").strip()
            payload = envelope(
                self._command_name,
                ok=False,
                exit_code=EXIT_USAGE if status == 2 else status,
                data={"prog": self.prog},
                verdict={"status": "error", "summary": msg},
                next_actions=["Run 'ttfluid schema --json' to inspect valid subcommands and flags."],
                error={"code": "USAGE_ERROR", "message": msg},
            )
            emit_json(payload)
            raise SystemExit(EXIT_USAGE if status == 2 else status)
        super().exit(status, message)


def _action_schema(action):
    """Convert one argparse Action into a machine-readable schema dict."""
    kind = "positional" if not action.option_strings else "option"
    typ = "string"
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        typ = "boolean"
    elif action.type is int:
        typ = "integer"
    elif action.type is float:
        typ = "number"
    elif action.type is not None:
        typ = getattr(action.type, "__name__", str(action.type))
    default = None if action.default is argparse.SUPPRESS else action.default
    info = {
        "name": action.dest,
        "kind": kind,
        "flags": list(action.option_strings),
        "type": typ,
        "required": bool(action.required) if kind == "option" else (action.nargs not in ("?", "*")),
        "default": default,
        "help": action.help if action.help != argparse.SUPPRESS else "",
    }
    if action.choices is not None:
        info["choices"] = list(action.choices)
    if action.metavar is not None:
        info["metavar"] = action.metavar
    return info


def capability_matrix():
    """Return the live solver, turbulence, BC, and hardware capability matrix."""
    from ttfluid.solver import fields, mesh, supported, turbulence

    bcs = sorted(
        set(fields.REGISTRY.keys())
        | set(turbulence.REGISTRY.keys())
        | set(mesh.NO_BC)
        | {
            "compressible::alphatWallFunction",
            "waveVelocity",
            "constantAlphaContactAngle",
            "waveAlpha",
        }
    )
    return {
        "solvers": {
            "all": list(dict.fromkeys(supported.APPLICATIONS)),
            "steady_incompressible": ["simpleFoam"],
            "transient_incompressible": ["icoFoam", "pisoFoam", "pimpleFoam"],
            "compressible": list(supported.COMPRESSIBLE),
            "buoyant": list(supported.BUOYANT),
            "vof": list(supported.VOF),
        },
        "turbulence_models": ["laminar"] + sorted(supported.TRANSPORTED.keys()),
        "vof_turbulence_models": sorted(supported.VOF_MODELS.keys()),
        "boundary_conditions": bcs,
        "fv_options": sorted(
            set(supported.FVOPTIONS)
            | set(supported.FVOPTIONS_COMPRESSIBLE)
            | set(supported.FVOPTIONS_INCOMPRESSIBLE)
        ),
        "architectures": ["bh", "bh12", "wh"],
        "profiles": ["auto", "sram", "dram-amg"],
        "chip_counts": [1, 2, 4, 8, 16, 32],
    }


def introspect_parser(parser, cmd=None):
    """Build machine-readable CLI schema from a live ArgumentParser tree."""
    subparsers_map = {}
    top_options = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subp in action.choices.items():
                args = [
                    _action_schema(a)
                    for a in subp._actions
                    if not isinstance(a, argparse._HelpAction)
                ]
                subparsers_map[name] = {
                    "name": name,
                    "description": (subp.description or "").strip(),
                    "usage": subp.format_usage().strip(),
                    "arguments": args,
                }
        elif not isinstance(action, (argparse._HelpAction, argparse._VersionAction)):
            top_options.append(_action_schema(action))

    if cmd is not None:
        if cmd not in subparsers_map:
            return None
        commands = {cmd: subparsers_map[cmd]}
    else:
        commands = subparsers_map

    return {
        "tool": "ttfluid",
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "global_options": top_options,
        "commands": commands,
        "capabilities": capability_matrix(),
        "exit_codes": {str(k): v for k, v in EXIT_CODES.items()},
        "envelope_schema": ENVELOPE_SCHEMA,
    }


def ensure_foam_stub(directory, case_name=None):
    """Create <directory>/<case_name>.foam if missing so ParaView opens it directly."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    name = case_name or d.name or "case"
    stub = d / f"{name}.foam"
    if not stub.exists():
        stub.touch()
    return stub


def write_receipt(directory, receipt):
    """Atomically write .ttfluid_receipt.json inside directory."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    target = d / RECEIPT_NAME
    fd, tmp_path = tempfile.mkstemp(prefix=".ttfluid_receipt_", suffix=".tmp", dir=str(d))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_sanitize_json(receipt), f, indent=2, default=str, allow_nan=False)
            f.write("\n")
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return target


def read_receipt(directory):
    """Read .ttfluid_receipt.json from directory if present, else None."""
    p = Path(directory) / RECEIPT_NAME
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_runs_jsonl(path):
    """Read a ttfluid_runs.jsonl file and return a list of parsed dicts."""
    p = Path(path)
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def receipt_matches(receipt, *, command, case, iterations, arch, chips, profile=None):
    """Return True if a completed receipt matches the requested run parameters."""
    if not isinstance(receipt, dict):
        return False
    if not receipt.get("ok"):
        return False
    if receipt.get("status") not in ("converged", "completed", "ok"):
        return False
    if profile is not None and receipt.get("profile") is not None and receipt.get("profile") != profile:
        return False
    return (
        receipt.get("command") == command
        and str(Path(receipt.get("case", "")).resolve()) == str(Path(case).resolve())
        and int(receipt.get("iterations", -1)) == int(iterations)
        and receipt.get("arch") == arch
        and int(receipt.get("chips", -1)) == int(chips)
    )

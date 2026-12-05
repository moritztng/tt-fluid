---
name: tt-fluid
description: Run, validate, inspect, and troubleshoot OpenFOAM CFD cases on Tenstorrent hardware or CPU emulator via the ttfluid CLI with structured --json envelopes and deterministic exit codes.
---

# tt-fluid Skill

Use the `ttfluid` CLI to validate OpenFOAM cases, check Tenstorrent hardware health, run steady/transient/compressible/buoyant/VOF simulations on Tenstorrent chips or the CPU emulator, inspect results, and prepare ParaView handoffs.

## Commands

| Command | Purpose |
|---|---|
| `ttfluid schema [CMD] --json` | Machine-readable CLI schema, supported solvers, turbulence models, BCs, and exit codes |
| `ttfluid --help-json` | Alias for `ttfluid schema --json` |
| `ttfluid doctor --json` | Check Python packages, Tenstorrent sysfs visibility and AICLK MHz, and optional OpenFOAM tools |
| `ttfluid validate CASE --json` | Zero-compute OpenFOAM case validator with file/key fix hints, structured unread-key warnings (`code`, `file`, `key`, `value`, `why`, `fix`), and `--chips`/`--arch` profile recommendation |
| `ttfluid inspect CASE --json` | Mesh stats, solver, time directories, written fields, force/Cd/Cl history, and ParaView `.foam` status |
| `ttfluid check CASE [-n N] [--profile auto\|sram\|dram-amg] [--arch auto\|bh\|bh12\|wh] [--show-plan] [--write DIR] [--resume] --json` | Run on CPU emulator (no hardware required); `--preflight` runs zero-compute validation; `--show-plan` prints resolved plan and exits 0 |
| `ttfluid run CASE [-n N] [--profile auto\|sram\|dram-amg] [--arch auto\|bh\|bh12\|wh] [--chips K] [--show-plan] [--write DIR] [--resume] --json` | Run on Tenstorrent hardware with auto-profile (`sram <= 50k` cells/chip, else `dram-amg`), read-only sysfs auto-arch, auto `forceCoeffs` detection, and instant divergence triage on exit code `5` (explicit `-- <runner flags>` override profile defaults) |
| `ttfluid status [DIR] --json` | Read `.ttfluid_receipt.json` and `ttfluid_runs.jsonl` for residuals, forces, verdict, and resume command |

## Unified JSON Envelope

Every `--json` call writes one JSON object to stdout and sends human logs to stderr:

- `ok` (`bool`): `true` when `exit_code == 0`
- `schema_version` (`str`): `"1.0"`
- `command` (`str`): subcommand name
- `exit_code` (`int`): deterministic exit code
- `data` (`dict`): command-specific structured payload
- `verdict` (`dict`): `{"status": "...", "summary": "..."}`
- `next_actions` (`list[str]`): concrete next commands or fix steps
- `warnings` (`list[str]`): non-fatal warnings
- `error` (`dict | null`): `{"code": "...", "message": "...", "details": ...}` on failure

Usage errors, bad flags, missing cases, unsupported features, divergence, and uncaught exceptions all emit this same JSON envelope when `--json` is present.

## Deterministic Exit Codes

- `0`: success, converged, or validation passed
- `2`: usage, argument, or case-structure error
- `3`: preflight failure, unsupported solver/BC/scheme, or missing dependency
- `4`: hardware, Tenstorrent device, or AICLK throttling fault
- `5`: solver diverged, NaN detected, or accuracy parity gate failed
- `6`: runtime or execution error

## Workflow

1. Run `ttfluid doctor --json` to verify `numpy`/`scipy` and check whether Tenstorrent cards and `ttnn`/`torch` are available. Never assume hardware is ready without checking `data.tenstorrent`.
2. Run `ttfluid validate <CASE> --json` before running any solve. If `exit_code == 3`, apply the exact hints in `data.issues` and re-validate. Review structured `warnings` (`data.unread_keys`) so unread or ignored OpenFOAM dictionary entries never surprise you.
3. Preview the execution plan with `ttfluid run <CASE> -n 100 --profile auto --show-plan --json` (`verdict.status == "plan"`, exit `0`) to confirm `profile` (`sram` vs `dram-amg`), auto-detected `arch`, `forces_object`, `memory_estimate`, and resolved `runner_flags`.
4. Run a short CPU emulator check with `ttfluid check <CASE> -n 5 --write <OUT_DIR> --json` to verify residuals (`data.residuals`) and ParaView `.foam` stub generation (`data.foam_file`).
5. For Tenstorrent hardware runs, verify `AICLK >= 1300 MHz` on Blackhole cards (`data.tenstorrent.cards[].aiclk_mhz`), rely on `--profile auto` (or explicit `--profile sram|dram-amg`), and pass `--resume` for idempotent re-runs using `.ttfluid_receipt.json`. If a run diverges (`exit_code == 5`), inspect `verdict.triage` (`failing_iteration`, `non_finite_fields`, `last_finite_jump`, `hints`) and apply `next_actions`.
6. Use `ttfluid status <OUT_DIR> --json` and `ttfluid inspect <OUT_DIR> --json` to read residuals, forces (`Cd`/`Cl`), and the ParaView handoff command (`paraview <OUT_DIR>/<case_name>.foam`).

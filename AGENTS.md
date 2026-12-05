# AGENTS.md: Operating `ttfluid` as an AI Agent

`ttfluid` is a CLI-native OpenFOAM solver for Tenstorrent hardware and its CPU emulator. Every subcommand supports `--json` and returns one structured JSON envelope on stdout while routing human logs to stderr.

## Discovery First

Discover the live command tree, flags, supported solvers, turbulence models, boundary conditions, and exit codes without guessing:

```bash
ttfluid schema --json
ttfluid schema validate --json
ttfluid --help-json
```

## Standard Agent Loop

1. Check environment and hardware visibility (read-only sysfs, never opens a Tenstorrent card):
   ```bash
   ttfluid doctor --json
   ```
   Check `verdict.status` (`ready`, `cpu_only`, `warn`, `fail`) and `data.tenstorrent.cards[].aiclk_mhz`. Timed Blackhole runs require `AICLK >= 1300 MHz`.

2. Validate an OpenFOAM case before running compute (zero-compute preflight):
   ```bash
   ttfluid validate <CASE> --json
   ```
   Inspect `verdict.status` (`pass`, `unsupported`, `invalid`), `data.issues` (exact file, key, value, and fix hint), and `data.recommended_profile` (`arch`, `chips`, `mode`, `extra_flags`).

3. Run on the CPU emulator (`check`, needs no Tenstorrent card) or on Tenstorrent chips (`run`):
   ```bash
   ttfluid check <CASE> -n 10 --write <OUT_DIR> --json
   ttfluid run <CASE> -n 100 --arch bh --chips 1 --write <OUT_DIR> --resume --json
   ```
   Pass `--resume` for idempotent re-runs: if `<OUT_DIR>/.ttfluid_receipt.json` records a matching completed run, compute is skipped (`data.resumed = true`, `data.skipped_compute = true`).
   When `--write <OUT_DIR>` succeeds, `ttfluid` automatically creates `<OUT_DIR>/<case_name>.foam` for ParaView (`paraview <OUT_DIR>/<case_name>.foam`).

4. Inspect outputs or check status at any time:
   ```bash
   ttfluid inspect <CASE_OR_OUT_DIR> --json
   ttfluid status <OUT_DIR> --json
   ```

## JSON Envelope Contract

Every `--json` invocation prints exactly one JSON object to stdout (including on usage errors, missing cases, unsupported BCs, solver divergence, or uncaught exceptions):

```json
{
  "ok": true,
  "schema_version": "1.0",
  "command": "validate",
  "exit_code": 0,
  "data": {},
  "verdict": { "status": "pass", "summary": "..." },
  "next_actions": ["..."],
  "warnings": [],
  "error": null
}
```

Always check `ok`, `exit_code`, `verdict.status`, and follow `next_actions`.

## Deterministic Exit Codes

| Code | Meaning |
|---|---|
| `0` | Success, converged, or validation passed |
| `2` | Usage, argument, or case-structure error |
| `3` | Preflight failure, unsupported solver feature or BC, or missing dependency |
| `4` | Hardware, Tenstorrent device, or AICLK throttling fault |
| `5` | Solver diverged, NaN detected, or accuracy parity gate failed |
| `6` | Runtime or execution error |

## Rules for Agents

- Always pass `--json` when invoking `ttfluid` programmatically.
- Run `ttfluid validate <CASE> --json` before `check` or `run` so unsupported schemes or BCs fail fast with exact file/key hints.
- Use `ttfluid check` on CPU-only machines; only invoke `ttfluid run` when `ttfluid doctor --json` reports `device_deps_ready: true` and visible cards with `AICLK >= 1300 MHz`.
- Pass runner-specific flags after `--` (for example `ttfluid run <CASE> -- --tabstream`).
- Never parse human-formatted output when `--json` is available.

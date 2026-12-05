"""Human UX and preflight diagnostics for the ttfluid CLI.

Implements zero-compute case validation (`validate`), environment and hardware
health checks (`doctor`), case/output inspection (`inspect`), and run receipt
status reporting (`status`).
"""
import importlib.metadata
import importlib.util
import platform
import re
import shutil
import sys
from pathlib import Path

from ttfluid.ax import (
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    RECEIPT_NAME,
    read_receipt,
    read_runs_jsonl,
)
from ttfluid.solver import fields, foamio, mesh, supported, turbulence
from ttfluid.solver.simple import turbulence_model

_TIME_DIR_RE = re.compile(r"^(?:\d+(?:\.\d+)?|\d+(?:\.\d+)?[eE][+-]?\d+)$")
_NOTE_RE = re.compile(r"(\w+)\s*:\s*(\d+)")
_LIST_COUNT_RE = re.compile(rb"(?:\s|//[^\n]*\n|/\*.*?\*/)*(\d+)\s*[({]", re.S)

_SUPPORTED_BCS = (
    set(fields.REGISTRY.keys())
    | set(turbulence.REGISTRY.keys())
    | set(mesh.NO_BC)
    | {
        "compressible::alphatWallFunction",
        "waveVelocity",
        "constantAlphaContactAngle",
        "waveAlpha",
        "processor",
        "processorCyclic",
    }
)


def _words(v):
    return " ".join(str(x) for x in (v if isinstance(v, list) else [v]))


def _header_and_count(path):
    """Read FoamFile header and list length from a polyMesh file without decoding the full array."""
    raw = foamio.raw_bytes(path)
    head, body = foamio._split_header(raw)
    m = _LIST_COUNT_RE.match(body)
    count = int(m.group(1)) if m else None
    return head, count


def fast_polymesh_stats(case):
    """Extract mesh counts and patch metadata from constant/polyMesh with minimal I/O."""
    pm = Path(case) / "constant" / "polyMesh"
    stats = {
        "exists": pm.is_dir(),
        "cells": None,
        "faces": None,
        "internal_faces": None,
        "points": None,
        "patches": [],
        "patch_count": 0,
    }
    if not pm.is_dir():
        return stats

    if foamio.exists(pm / "boundary"):
        try:
            patches = foamio.read_boundary(pm / "boundary")
            stats["patches"] = [
                {
                    "name": name,
                    "type": d.get("type", "patch"),
                    "size": int(d.get("nFaces", 0)),
                    "start": int(d.get("startFace", 0)),
                }
                for name, d in patches
            ]
            stats["patch_count"] = len(stats["patches"])
        except Exception:
            pass

    if foamio.exists(pm / "owner"):
        try:
            head, owner_count = _header_and_count(pm / "owner")
            note = head.get("note", "")
            parsed = {k: int(v) for k, v in _NOTE_RE.findall(note)}
            if "nCells" in parsed:
                stats["cells"] = parsed["nCells"]
            if "nFaces" in parsed:
                stats["faces"] = parsed["nFaces"]
            elif owner_count is not None:
                stats["faces"] = owner_count
            if "nInternalFaces" in parsed:
                stats["internal_faces"] = parsed["nInternalFaces"]
            if "nPoints" in parsed:
                stats["points"] = parsed["nPoints"]
            if stats["cells"] is None:
                owners = foamio.read_labels(pm / "owner")
                stats["cells"] = int(owners.max()) + 1 if len(owners) else 0
                if stats["faces"] is None:
                    stats["faces"] = int(len(owners))
        except Exception:
            pass

    if stats["internal_faces"] is None and foamio.exists(pm / "neighbour"):
        try:
            _, nb_count = _header_and_count(pm / "neighbour")
            stats["internal_faces"] = nb_count
        except Exception:
            pass

    if stats["points"] is None and foamio.exists(pm / "points"):
        try:
            _, pt_count = _header_and_count(pm / "points")
            stats["points"] = pt_count
        except Exception:
            pass

    return stats


def _read_field_bcs_fast(path):
    """Read a field file's class and boundaryField patch types without decoding large internalField arrays."""
    raw = foamio.raw_bytes(path)
    head, body = foamio._split_header(raw)
    idx = body.find(b"boundaryField")
    bcs = {}
    if idx != -1:
        text = body[idx:].decode("utf-8", errors="replace")
        try:
            parsed = foamio.parse_dict_text(text, path=path, tolerant=("boundaryField",))
            bf = parsed.get("boundaryField", {})
            if isinstance(bf, dict):
                for pname, entry in bf.items():
                    if isinstance(entry, dict) and "type" in entry:
                        bcs[pname] = _words(entry["type"])
        except Exception:
            pass
    return {
        "class": head.get("class", ""),
        "object": head.get("object", Path(path).name),
        "bcs": bcs,
    }


def recommend_profile(n_cells, application="simpleFoam"):
    """Recommend chip count, architecture, and SRAM vs DRAM-AMG execution profile."""
    if n_cells is None:
        return {
            "chips": 1,
            "arch": "bh",
            "mode": "sram",
            "extra_flags": [],
            "rationale": "Default 1-chip Blackhole SRAM profile (cell count unavailable).",
        }
    if n_cells <= 100_000:
        return {
            "chips": 1,
            "arch": "bh",
            "mode": "sram",
            "extra_flags": [],
            "rationale": f"{n_cells:,} cells fit comfortably in 1 Blackhole chip SRAM.",
        }
    if n_cells <= 1_500_000:
        return {
            "chips": 1,
            "arch": "bh",
            "mode": "dram-amg",
            "extra_flags": ["--tabstream"],
            "rationale": f"{n_cells:,} cells exceed on-chip SRAM; use 1 Blackhole chip with DRAM table streaming (--tabstream).",
        }
    if n_cells <= 10_000_000:
        chips = 2 if n_cells <= 9_000_000 else 4
        return {
            "chips": chips,
            "arch": "bh",
            "mode": "dram-amg",
            "extra_flags": ["--tabstream"],
            "rationale": f"{n_cells:,} cells suit {chips} Blackhole chips with DRAM-AMG (--tabstream).",
        }
    if n_cells <= 25_000_000:
        chips = 8
    elif n_cells <= 50_000_000:
        chips = 16
    else:
        chips = 32
    return {
        "chips": chips,
        "arch": "bh12",
        "mode": "dram-amg",
        "extra_flags": ["--tabstream"],
        "rationale": f"{n_cells:,} cells suit a {chips}-chip Blackhole Galaxy block (bh12) with DRAM-AMG (--tabstream).",
    }


def _active_fields(case, app, turb):
    """Fields that the solver actually reads from 0/ for BC validation."""
    if app == "icoFoam":
        return ["U", "p"]
    if app in supported.VOF:
        flds = ["U", "p_rgh"]
        tp_path = Path(case) / "constant/transportProperties"
        if tp_path.exists():
            tp = foamio.read_dict(tp_path)
            phases = [x for x in tp.get("phases", []) if x not in ("(", ")")]
            if phases:
                flds.append(f"alpha.{phases[0]}")
        flds += list(supported.TRANSPORTED.get(turb, ()))
        return flds
    flds = ["U", "p"]
    if app in supported.BUOYANT:
        flds.append("p_rgh")
    if app in supported.COMPRESSIBLE:
        flds.extend(["T", "alphat"])
    flds += list(supported.TRANSPORTED.get(turb, ()))
    if turb != "laminar":
        flds.append("nut")
    return flds


def validate_case(case_path):
    """Fast zero-compute preflight validation of an OpenFOAM case directory."""
    case = Path(case_path).resolve()
    issues = []
    warnings = []

    if not case.is_dir():
        return {
            "exit_code": EXIT_USAGE,
            "ok": False,
            "data": {"case": str(case), "issues": [{"severity": "error", "file": str(case), "key": "case", "value": "missing", "hint": "Pass an existing OpenFOAM case directory."}]},
            "verdict": {"status": "invalid", "summary": f"Case directory does not exist: {case}"},
            "warnings": [],
            "next_actions": ["Verify the path to your OpenFOAM case directory."],
            "error": {"code": "CASE_NOT_FOUND", "message": f"Case directory does not exist: {case}"},
        }

    # Check required directory/file structure
    missing_struct = []
    pm = case / "constant" / "polyMesh"
    if not pm.is_dir():
        missing_struct.append(("constant/polyMesh", "directory", "Run blockMesh or snappyHexMesh to generate constant/polyMesh."))
    else:
        for req in ("owner", "neighbour", "faces", "points", "boundary"):
            if not foamio.exists(pm / req):
                missing_struct.append((f"constant/polyMesh/{req}", "file", f"Generate or restore constant/polyMesh/{req}."))
    for req in ("system/controlDict", "system/fvSchemes", "system/fvSolution"):
        if not (case / req).is_file():
            missing_struct.append((req, "file", f"Add required OpenFOAM dictionary {req}."))
    if not (case / "0").is_dir():
        missing_struct.append(("0/", "directory", "Add initial field directory 0/ (for example U and p)."))

    if missing_struct:
        for rel, kind, hint in missing_struct:
            issues.append({
                "severity": "error",
                "file": rel,
                "key": kind,
                "value": "missing",
                "implemented": "required OpenFOAM case file",
                "hint": hint,
            })
        return {
            "exit_code": EXIT_USAGE,
            "ok": False,
            "data": {"case": str(case), "issues": issues},
            "verdict": {"status": "invalid", "summary": f"Incomplete OpenFOAM case: {len(missing_struct)} required path(s) missing."},
            "warnings": [],
            "next_actions": [f"Fix missing {missing_struct[0][0]}: {missing_struct[0][2]}"],
            "error": {"code": "INCOMPLETE_CASE", "message": f"Missing required OpenFOAM files: {', '.join(m[0] for m in missing_struct)}"},
        }

    # Parse dictionaries and mesh metadata
    try:
        ctrl = supported.control(case)
        app = supported.application(case)
        turb = turbulence_model(case)
        sch = supported.schemes(case)
        sol = foamio.read_dict(case / "system/fvSolution")
    except Exception as e:
        issues.append({
            "severity": "error",
            "file": "system/",
            "key": "dictionary_parse",
            "value": str(e),
            "implemented": "valid OpenFOAM dictionary syntax",
            "hint": "Fix OpenFOAM dictionary syntax error before running.",
        })
        return {
            "exit_code": EXIT_USAGE,
            "ok": False,
            "data": {"case": str(case), "issues": issues},
            "verdict": {"status": "invalid", "summary": f"Failed to parse case dictionaries: {e}"},
            "warnings": [],
            "next_actions": ["Inspect system/controlDict, system/fvSchemes, and system/fvSolution for syntax errors."],
            "error": {"code": "PARSE_ERROR", "message": str(e)},
        }

    mesh_stats = fast_polymesh_stats(case)
    time_control = {
        k: _words(ctrl[k])
        for k in ("startFrom", "startTime", "endTime", "deltaT", "writeControl", "writeInterval")
        if k in ctrl
    }
    schemes_summary = {
        sec: {k: _words(v) for k, v in sch.get(sec, {}).items()}
        for sec in ("ddtSchemes", "gradSchemes", "divSchemes", "laplacianSchemes", "snGradSchemes", "interpolationSchemes")
        if sec in sch
    }

    # Determine transported fields for refusal check
    transported = ("U",)
    if app != "icoFoam" and app not in supported.VOF:
        transported = ("U",) + supported.TRANSPORTED.get(turb, ())
        if app in supported.COMPRESSIBLE:
            tp_file = case / "constant/thermophysicalProperties"
            if tp_file.is_file():
                try:
                    tpd = foamio.read_dict(tp_file)
                    supported.check_thermo(case, tpd)
                    energy = _words(tpd.get("thermoType", {}).get("energy", "sensibleEnthalpy"))
                    he = "e" if energy == "sensibleInternalEnergy" else "h"
                    transported = transported + (he,)
                except supported.Refused as r:
                    for f, k, v, ok in r.entries:
                        issues.append({
                            "severity": "error",
                            "file": f,
                            "key": k,
                            "value": str(v),
                            "implemented": str(ok),
                            "hint": f"Set '{k}' in {f} to one of: {ok}.",
                        })
            else:
                issues.append({
                    "severity": "error",
                    "file": "constant/thermophysicalProperties",
                    "key": "file",
                    "value": "missing",
                    "implemented": "thermophysicalProperties for compressible solver",
                    "hint": f"Add constant/thermophysicalProperties required by {app}.",
                })

    # Run supported.refusals
    try:
        refs = supported.refusals(
            case,
            transported=transported,
            turbulence=(turb != "laminar" and app != "icoFoam"),
            backend="ell",
        )
    except Exception as e:
        refs = [("system/", "validation", str(e), "valid supported configuration")]

    for f, k, v, ok in refs:
        issues.append({
            "severity": "error",
            "file": f,
            "key": k,
            "value": str(v),
            "implemented": str(ok),
            "hint": f"Change '{k}' in {f} (currently '{v}') to: {ok}.",
        })

    # Function object warnings (skipped objects that only write output)
    try:
        fo_run, fo_skipped, _ = supported.function_objects(ctrl, case)
        for name, typ in fo_skipped:
            warnings.append(f"system/controlDict: function object '{name}' ({typ}) writes output only and will be skipped.")
    except Exception:
        fo_run, fo_skipped = {}, []

    # Inspect 0/ fields and validate BCs for active fields
    zero_dir = case / "0"
    zero_fields = {}
    active_set = set(_active_fields(case, app, turb))
    if zero_dir.is_dir():
        for p in sorted(zero_dir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                fname = p.name[:-3] if p.name.endswith(".gz") else p.name
                info = _read_field_bcs_fast(p)
                zero_fields[fname] = info
                if fname in active_set:
                    for patch_name, bc_type in info["bcs"].items():
                        if bc_type not in _SUPPORTED_BCS:
                            issues.append({
                                "severity": "error",
                                "file": f"0/{fname}",
                                "key": f"boundaryField.{patch_name}.type",
                                "value": bc_type,
                                "implemented": "supported patch field type (see 'ttfluid schema --json')",
                                "hint": f"Replace unsupported BC '{bc_type}' on patch '{patch_name}' in 0/{fname}.",
                            })

    profile = recommend_profile(mesh_stats["cells"], app)

    data = {
        "case": str(case),
        "application": app,
        "turbulence_model": turb,
        "mesh": mesh_stats,
        "time_control": time_control,
        "schemes": schemes_summary,
        "fv_solution_keys": sorted(sol.keys()),
        "fields_0": sorted(zero_fields.keys()),
        "bcs": {k: v["bcs"] for k, v in zero_fields.items()},
        "function_objects": {
            "active": sorted(fo_run.keys()),
            "skipped": [{"name": n, "type": t} for n, t in fo_skipped],
        },
        "recommended_profile": profile,
        "issues": issues,
    }

    if issues:
        next_actions = [issues[0]["hint"]]
        if len(issues) > 1:
            next_actions.append(f"Resolve all {len(issues)} unsupported setting(s) and re-run 'ttfluid validate {case} --json'.")
        return {
            "exit_code": EXIT_PREFLIGHT,
            "ok": False,
            "data": data,
            "verdict": {
                "status": "unsupported",
                "summary": f"Case '{case.name}' ({app}, {turb}) has {len(issues)} unsupported setting(s).",
            },
            "warnings": warnings,
            "next_actions": next_actions,
            "error": {
                "code": "UNSUPPORTED_CASE",
                "message": f"{len(issues)} unsupported setting(s) found in {case.name}",
                "details": issues,
            },
        }

    cells_str = f"{mesh_stats['cells']:,} cells" if mesh_stats["cells"] is not None else "unknown cells"
    cmd_hint = f"ttfluid check {case} -n 10 --json"
    run_hint = f"ttfluid run {case} --arch {profile['arch']} --chips {profile['chips']}"
    if profile["extra_flags"]:
        run_hint += " -- " + " ".join(profile["extra_flags"])
    return {
        "exit_code": EXIT_OK,
        "ok": True,
        "data": data,
        "verdict": {
            "status": "pass",
            "summary": f"Case '{case.name}' is valid ({app}, {turb}, {cells_str}).",
        },
        "warnings": warnings,
        "next_actions": [cmd_hint, run_hint],
        "error": None,
    }


def _pkg_info(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        return {"installed": False, "version": None}
    try:
        ver = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        ver = "installed"
    return {"installed": True, "version": ver}


def _read_sysfs_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def run_doctor():
    """Check Python environment, Tenstorrent sysfs visibility, AICLK, and optional OpenFOAM/ParaView tools."""
    packages = {
        pkg: _pkg_info(pkg)
        for pkg in ("numpy", "scipy", "ttnn", "torch", "cloudpickle", "zstandard")
    }
    required_missing = [p for p in ("numpy", "scipy") if not packages[p]["installed"]]
    device_deps_ready = packages["ttnn"]["installed"] and packages["torch"]["installed"]

    dev_nodes = sorted(str(p) for p in Path("/dev/tenstorrent").glob("*")) if Path("/dev/tenstorrent").is_dir() else []
    cards = []
    warnings = []
    sysfs_root = Path("/sys/class/tenstorrent")
    if sysfs_root.is_dir():
        for entry in sorted(sysfs_root.glob("tenstorrent!*")):
            idx_str = entry.name.rsplit("!", 1)[-1]
            card_type = _read_sysfs_text(entry / "tt_card_type") or "unknown"
            aiclk_raw = _read_sysfs_text(entry / "tt_aiclk")
            aiclk_mhz = None
            if aiclk_raw is not None:
                try:
                    aiclk_mhz = int(aiclk_raw.split()[0])
                except ValueError:
                    pass
            subsys = _read_sysfs_text(entry / "device" / "subsystem_device")
            throttled = aiclk_mhz is not None and aiclk_mhz < 1300
            if throttled:
                warnings.append(
                    f"Card {idx_str} ({card_type}) reports tt_aiclk={aiclk_mhz} MHz (< 1300 MHz). "
                    "Idle cards may clock down, but timed Blackhole runs must stay at or above 1300 MHz."
                )
            cards.append({
                "node": idx_str,
                "card_type": card_type,
                "aiclk_mhz": aiclk_mhz,
                "subsystem_device": subsys,
                "aiclk_below_1300": throttled,
            })

    openfoam_tools = {
        tool: shutil.which(tool)
        for tool in ("simpleFoam", "blockMesh", "decomposePar", "paraview", "paraFoam")
    }
    openfoam_found = bool(openfoam_tools["simpleFoam"] or openfoam_tools["blockMesh"])

    data = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "packages": packages,
        "tenstorrent": {
            "dev_nodes": dev_nodes,
            "cards": cards,
            "card_count": len(cards),
            "device_deps_ready": device_deps_ready,
        },
        "openfoam": {
            "optional_at_runtime": True,
            "available": openfoam_found,
            "tools": openfoam_tools,
            "note": "OpenFOAM is optional at runtime; ttfluid reads standard OpenFOAM cases directly.",
        },
    }

    if required_missing:
        return {
            "exit_code": EXIT_PREFLIGHT,
            "ok": False,
            "data": data,
            "verdict": {
                "status": "fail",
                "summary": f"Missing required Python packages: {', '.join(required_missing)}.",
            },
            "warnings": warnings,
            "next_actions": [f"pip install {' '.join(required_missing)}"],
            "error": {
                "code": "MISSING_DEPENDENCY",
                "message": f"Missing required packages: {', '.join(required_missing)}",
            },
        }

    next_actions = []
    if cards and device_deps_ready:
        status = "warn" if warnings else "ready"
        summary = f"Environment ready: {len(cards)} Tenstorrent card(s) visible and ttnn/torch installed."
        next_actions.append("ttfluid validate <CASE> --json")
        next_actions.append("ttfluid run <CASE> --json")
    elif cards and not device_deps_ready:
        status = "cpu_only"
        summary = f"{len(cards)} Tenstorrent card(s) visible, but ttnn/torch not installed; CPU emulator is ready."
        warnings.append("Install ttnn and torch (`pip install 'tt-fluid[tenstorrent]'`) to run on Tenstorrent hardware.")
        next_actions.append("pip install 'tt-fluid[tenstorrent]'")
        next_actions.append("ttfluid check <CASE> -n 10 --json")
    else:
        status = "cpu_only"
        summary = "No Tenstorrent cards visible; CPU emulator and case validation are ready."
        next_actions.append("ttfluid validate <CASE> --json")
        next_actions.append("ttfluid check <CASE> -n 10 --json")

    return {
        "exit_code": EXIT_OK,
        "ok": True,
        "data": data,
        "verdict": {"status": status, "summary": summary},
        "warnings": warnings,
        "next_actions": next_actions,
        "error": None,
    }


def _find_time_dirs(case):
    """Return sorted list of numeric time directory names in an OpenFOAM case."""
    dirs = []
    for p in Path(case).iterdir():
        if p.is_dir() and _TIME_DIR_RE.fullmatch(p.name):
            dirs.append(p.name)
    dirs.sort(key=lambda s: float(s))
    return dirs


def _parse_postprocessing_forces(case):
    """Extract latest Cd/Cl values from postProcessing/*/forceCoeffs.dat or coefficient.dat if present."""
    pp = Path(case) / "postProcessing"
    if not pp.is_dir():
        return None
    results = {}
    for dat in sorted(pp.rglob("*.dat")):
        name = dat.name.lower()
        if "coeff" not in name and "force" not in name:
            continue
        header_cols = []
        last_vals = None
        try:
            for line in dat.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    cols = s.lstrip("#").split()
                    if len(cols) >= 2 and any(c in ("Cd", "Cl", "CmPitch", "Time") for c in cols):
                        header_cols = cols
                else:
                    last_vals = s.split()
        except OSError:
            continue
        if last_vals:
            entry = {"file": str(dat.relative_to(case))}
            if header_cols and len(header_cols) == len(last_vals):
                for col, val in zip(header_cols, last_vals):
                    try:
                        entry[col] = float(val)
                    except ValueError:
                        entry[col] = val
            else:
                entry["raw_last_row"] = last_vals
            results[dat.parent.parent.name if dat.parent.parent != pp else dat.stem] = entry
    return results or None


def inspect_case(case_path):
    """Summarize an OpenFOAM case or completed output directory."""
    case = Path(case_path).resolve()
    if not case.is_dir():
        return {
            "exit_code": EXIT_USAGE,
            "ok": False,
            "data": {"case": str(case)},
            "verdict": {"status": "error", "summary": f"Directory does not exist: {case}"},
            "warnings": [],
            "next_actions": ["Pass a valid OpenFOAM case or output directory to 'ttfluid inspect'."],
            "error": {"code": "CASE_NOT_FOUND", "message": f"Directory does not exist: {case}"},
        }

    mesh_stats = fast_polymesh_stats(case)
    has_ctrl = (case / "system/controlDict").is_file()
    if not mesh_stats["exists"] and not has_ctrl:
        return {
            "exit_code": EXIT_USAGE,
            "ok": False,
            "data": {"case": str(case)},
            "verdict": {"status": "error", "summary": f"Not an OpenFOAM case directory: {case}"},
            "warnings": [],
            "next_actions": ["Pass a directory containing constant/polyMesh and system/controlDict."],
            "error": {"code": "NOT_A_CASE", "message": f"No constant/polyMesh or system/controlDict in {case}"},
        }

    app = supported.application(case) if has_ctrl else "unknown"
    turb = turbulence_model(case)
    time_dirs = _find_time_dirs(case)
    latest_time = time_dirs[-1] if time_dirs else None
    latest_fields = []
    if latest_time is not None:
        tdir = case / latest_time
        latest_fields = sorted(
            p.name[:-3] if p.name.endswith(".gz") else p.name
            for p in tdir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        )

    foam_files = sorted(str(p) for p in case.glob("*.foam"))
    receipt = read_receipt(case)
    forces = _parse_postprocessing_forces(case)
    if forces is None and receipt and receipt.get("forces"):
        forces = {"receipt": receipt["forces"]}

    paraview_ready = bool(foam_files)
    recommended_foam = foam_files[0] if foam_files else str(case / f"{case.name}.foam")

    data = {
        "case": str(case),
        "application": app,
        "turbulence_model": turb,
        "mesh": mesh_stats,
        "time_directories": time_dirs,
        "latest_time": latest_time,
        "latest_fields": latest_fields,
        "forces": forces,
        "receipt": receipt,
        "paraview": {
            "ready": paraview_ready,
            "foam_files": foam_files,
            "command": f"paraview {recommended_foam}",
        },
    }

    next_actions = []
    if paraview_ready:
        next_actions.append(f"paraview {foam_files[0]}")
    else:
        next_actions.append(f"touch {recommended_foam} && paraview {recommended_foam}")
    next_actions.append(f"ttfluid validate {case} --json")

    cells_str = f"{mesh_stats['cells']:,} cells" if mesh_stats["cells"] is not None else "unknown cells"
    summary = f"{case.name}: {app} ({turb}), {cells_str}, latest time {latest_time or 'none'} ({len(latest_fields)} fields)."
    return {
        "exit_code": EXIT_OK,
        "ok": True,
        "data": data,
        "verdict": {"status": "ok", "summary": summary},
        "warnings": [],
        "next_actions": next_actions,
        "error": None,
    }


def check_status(target_path):
    """Read .ttfluid_receipt.json and/or ttfluid_runs.jsonl to report run status and resume command."""
    target = Path(target_path).resolve()
    receipt = None
    jsonl_rows = []
    jsonl_path = None
    receipt_path = None

    if target.is_file():
        if target.name.endswith(".jsonl"):
            jsonl_path = target
            jsonl_rows = read_runs_jsonl(target)
        elif target.name.endswith(".json"):
            receipt_path = target
            try:
                import json
                receipt = json.loads(target.read_text(encoding="utf-8"))
            except Exception:
                receipt = None
    elif target.is_dir():
        receipt = read_receipt(target)
        if receipt is not None:
            receipt_path = target / RECEIPT_NAME
        cand = target / "ttfluid_runs.jsonl"
        if cand.is_file():
            jsonl_path = cand
            jsonl_rows = read_runs_jsonl(cand)
    else:
        return {
            "exit_code": EXIT_USAGE,
            "ok": False,
            "data": {"target": str(target)},
            "verdict": {"status": "error", "summary": f"Path does not exist: {target}"},
            "warnings": [],
            "next_actions": ["Pass a case directory, output directory, or ttfluid_runs.jsonl file."],
            "error": {"code": "PATH_NOT_FOUND", "message": f"Path does not exist: {target}"},
        }

    if receipt is None and not jsonl_rows:
        return {
            "exit_code": EXIT_OK,
            "ok": True,
            "data": {
                "target": str(target),
                "receipt_path": None,
                "jsonl_path": None,
                "total_runs": 0,
                "latest": None,
            },
            "verdict": {"status": "no_runs", "summary": f"No ttfluid run receipts or logs found in {target}."},
            "warnings": [],
            "next_actions": ["Run 'ttfluid check <CASE> --json' or 'ttfluid run <CASE> --json' to start a run."],
            "error": None,
        }

    latest_jsonl = jsonl_rows[-1] if jsonl_rows else None
    if receipt is not None:
        status = receipt.get("status", "completed" if receipt.get("ok") else "failed")
        residuals = receipt.get("residuals", {})
        forces = receipt.get("forces", {})
        resume_cmd = receipt.get("resume_command")
        foam_file = receipt.get("foam_file")
        latest = receipt
    else:
        diverged = bool(latest_jsonl.get("diverged"))
        status = "diverged" if diverged else "completed"
        last = latest_jsonl.get("last") or {}
        residuals = {k: v for k, v in last.items() if k in ("U", "p", "p_rgh", "k", "omega", "epsilon", "nuTilda", "e", "h", "T", "alpha")}
        forces = {k: v for k, v in last.items() if k in ("Cd", "Cl", "Cd_in", "Cl_in")}
        case_str = latest_jsonl.get("case", "<CASE>")
        n_str = latest_jsonl.get("n", 100)
        resume_cmd = f"ttfluid run {case_str} -n {n_str} --resume"
        foam_file = None
        latest = latest_jsonl

    next_actions = []
    if foam_file:
        next_actions.append(f"paraview {foam_file}")
    if resume_cmd:
        next_actions.append(resume_cmd)

    data = {
        "target": str(target),
        "receipt_path": str(receipt_path) if receipt_path else None,
        "jsonl_path": str(jsonl_path) if jsonl_path else None,
        "total_runs": len(jsonl_rows) if jsonl_rows else (1 if receipt else 0),
        "status": status,
        "residuals": residuals,
        "forces": forces,
        "foam_file": foam_file,
        "resume_command": resume_cmd,
        "latest": latest,
    }

    res_str = ", ".join(f"{k}={v:.3e}" for k, v in residuals.items() if isinstance(v, (int, float)))
    summary = f"Latest run status: {status}" + (f" ({res_str})" if res_str else "") + "."
    return {
        "exit_code": EXIT_OK,
        "ok": True,
        "data": data,
        "verdict": {"status": status, "summary": summary},
        "warnings": [],
        "next_actions": next_actions,
        "error": None,
    }


def format_human_validate(result):
    d = result["data"]
    lines = [result["verdict"]["summary"]]
    if "mesh" in d:
        m = d["mesh"]
        cells = f"{m['cells']:,}" if m.get("cells") is not None else "?"
        faces = f"{m['faces']:,}" if m.get("faces") is not None else "?"
        lines.append(f"  solver: {d.get('application')} | turbulence: {d.get('turbulence_model')} | cells: {cells} | faces: {faces} | patches: {m.get('patch_count', 0)}")
        prof = d.get("recommended_profile", {})
        if prof:
            lines.append(f"  recommended: --arch {prof.get('arch')} --chips {prof.get('chips')} ({prof.get('mode')}) - {prof.get('rationale')}")
    for w in result.get("warnings", []):
        lines.append(f"  warning: {w}")
    for iss in d.get("issues", []):
        lines.append(f"  ERROR [{iss['file']}] {iss['key']} = {iss['value']}")
        lines.append(f"    hint: {iss['hint']}")
    return "\n".join(lines)


def format_human_doctor(result):
    d = result["data"]
    lines = [result["verdict"]["summary"]]
    pkgs = ", ".join(
        f"{k}={'ok(' + str(v['version']) + ')' if v['installed'] else 'missing'}"
        for k, v in d["packages"].items()
    )
    lines.append(f"  python: {d['python']['version']} | packages: {pkgs}")
    cards = d["tenstorrent"]["cards"]
    if cards:
        cstr = ", ".join(f"card{c['node']}={c['card_type']}@{c['aiclk_mhz']}MHz" for c in cards)
        lines.append(f"  tenstorrent: {cstr}")
    else:
        lines.append("  tenstorrent: no cards visible (CPU emulator available)")
    of_state = "found" if d["openfoam"]["available"] else "not found (optional at runtime)"
    lines.append(f"  openfoam: {of_state}")
    for w in result.get("warnings", []):
        lines.append(f"  warning: {w}")
    return "\n".join(lines)


def format_human_inspect(result):
    d = result["data"]
    lines = [result["verdict"]["summary"]]
    if "mesh" in d:
        m = d["mesh"]
        cells = f"{m['cells']:,}" if m.get("cells") is not None else "?"
        lines.append(f"  mesh: {cells} cells, {m.get('patch_count', 0)} patches")
        lines.append(f"  times: {', '.join(d.get('time_directories', [])) or 'none'}")
        lines.append(f"  fields ({d.get('latest_time')}): {', '.join(d.get('latest_fields', [])) or 'none'}")
        pv = d.get("paraview", {})
        lines.append(f"  paraview: {'ready' if pv.get('ready') else 'create stub'} -> {pv.get('command')}")
    return "\n".join(lines)


def format_human_status(result):
    d = result["data"]
    lines = [result["verdict"]["summary"]]
    if d.get("total_runs"):
        lines.append(f"  runs recorded: {d['total_runs']}")
    if d.get("forces"):
        fstr = ", ".join(f"{k}={v:.5g}" for k, v in d["forces"].items() if isinstance(v, (int, float)))
        if fstr:
            lines.append(f"  forces: {fstr}")
    if d.get("foam_file"):
        lines.append(f"  paraview: paraview {d['foam_file']}")
    if d.get("resume_command"):
        lines.append(f"  resume: {d['resume_command']}")
    return "\n".join(lines)

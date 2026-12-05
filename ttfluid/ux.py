"""Human UX and preflight diagnostics for the ttfluid CLI.

Implements zero-compute case validation (`validate`), environment and hardware
health checks (`doctor`), case/output inspection (`inspect`), and run receipt
status reporting (`status`).
"""
import importlib.metadata
import importlib.util
import math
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


ARCH_CORES = {"bh": 110, "bh12": 120, "wh": 72}
SRAM_CELLS_PER_CHIP = 50_000

_CONTROL_KNOWN_KEYS = {
    "FoamFile", "application", "startFrom", "startTime", "stopAt", "endTime",
    "deltaT", "writeControl", "writeInterval", "purgeWrite", "writeFormat",
    "writePrecision", "writeCompression", "timeFormat", "timePrecision",
    "runTimeModifiable", "adjustTimeStep", "maxCo", "maxAlphaCo", "maxDeltaT",
    "functions",
}
_FVSCHEMES_KNOWN_SECTIONS = {
    "FoamFile", "ddtSchemes", "gradSchemes", "divSchemes", "laplacianSchemes",
    "interpolationSchemes", "snGradSchemes", "wallDist", "fluxRequired", "geometry",
}
_FVSOLUTION_KNOWN_SECTIONS = {
    "FoamFile", "solvers", "SIMPLE", "PISO", "PIMPLE", "relaxationFactors",
    "potentialFlow", "cache",
}
_SOLVER_CONSUMED_KEYS = {
    "solver", "preconditioner", "smoother", "tolerance", "relTol", "minIter",
    "maxIter", "nAlphaCorr", "nAlphaSubCycles", "cAlpha", "MULESCorr",
    "nLimiterIter", "semiImplicit", "icAlpha", "scAlpha", "alphaApplyPrevCorr",
    "nAlphaSpreadIter", "nAlphaSweepIter",
}
_ALG_CONSUMED_KEYS = {
    "nCorrectors", "nOuterCorrectors", "nNonOrthogonalCorrectors", "consistent",
    "momentumPredictor", "frozenFlow", "transonic", "pRefCell", "pRefValue",
    "pRefPoint", "pMin", "pMax", "rhoMin", "rhoMax", "residualControl",
    "turbOnFinalIterOnly", "correctPhi", "checkMeshCourantNo",
    "nAlphaSpreadIter", "nAlphaSweepIter", "rDeltaTSmoothingCoeff",
    "rDeltaTDampingCoeff", "maxCo", "maxAlphaCo", "alphaSpreadDiff",
    "alphaSweepDiff", "maxDeltaT", "outerCorrectorResidualControl",
}


def detect_arch(sysfs_root="/sys/class/tenstorrent"):
    """Detect Tenstorrent architecture (bh12, bh, wh) from read-only sysfs without opening any device."""
    root = Path(sysfs_root)
    if not root.is_dir():
        return "bh", "no Tenstorrent card visible in sysfs; defaulting to bh"
    seen = []
    for entry in sorted(root.glob("tenstorrent!*")):
        ct = _read_sysfs_text(entry / "tt_card_type")
        if ct:
            seen.append(ct.strip())
    if not seen:
        return "bh", "no Tenstorrent card type found in sysfs; defaulting to bh"
    low = [s.lower() for s in seen]
    for raw, s in zip(seen, low):
        if "galaxy" in s and "blackhole" in s or "bh12" in s:
            return "bh12", f"detected {raw} from sysfs"
    for raw, s in zip(seen, low):
        if "blackhole" in s or "p150" in s or "p300" in s or s == "bh":
            return "bh", f"detected {raw} from sysfs"
    for raw, s in zip(seen, low):
        if "wormhole" in s or "n150" in s or "n300" in s or s == "wh":
            return "wh", f"detected {raw} from sysfs"
    return "bh", f"unrecognized card type ({seen[0]}); defaulting to bh"


def detect_force_function_object(case):
    """Detect active forceCoeffs or forces function objects in system/controlDict."""
    case = Path(case)
    if not (case / "system/controlDict").is_file():
        return None
    try:
        ctrl = supported.control(case)
        app = supported.application(case)
        fo_run, _, _ = supported.function_objects(ctrl, case)
    except Exception:
        return None
    if not fo_run:
        return None

    # For VOF (interFoam), prefer `forces`; for other solvers, prefer `forceCoeffs` with required keys.
    preferred = ("forces", "forceCoeffs") if app in supported.VOF else ("forceCoeffs", "forces")
    for want_type in preferred:
        for name, entry in fo_run.items():
            typ = _words(entry.get("type", ""))
            if typ != want_type:
                continue
            if app in supported.VOF:
                attach = typ == "forces"
            else:
                attach = (
                    typ == "forceCoeffs"
                    and all(k in entry for k in ("dragDir", "liftDir", "patches", "magUInf", "Aref"))
                )
            return {"name": name, "type": typ, "attach_flag": attach}
    return None


def _read_mem_available_mb():
    """Return available host RAM in MiB from /proc/meminfo, or None if unavailable."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        return None
    return None


def estimate_memory(n_cells, chips=1, arch="bh", profile="sram"):
    """Estimate host lowering RAM and per-chip device memory footprint for a case."""
    cores_per_chip = ARCH_CORES.get(arch, 110)
    total_cores = max(1, int(chips) * cores_per_chip)
    cells_per_chip = int(math.ceil(n_cells / max(1, int(chips)))) if n_cells is not None else None
    cells_per_core = int(math.ceil(n_cells / total_cores)) if n_cells is not None else None
    host_avail_mb = _read_mem_available_mb()
    if n_cells is None:
        host_est_mb = None
        device_dram_mb = None
        sram_fit = profile == "sram"
    else:
        # Empirical lowering footprint: ~64 MB base + ~2.2 KB/cell peak host RAM
        host_est_mb = round(64.0 + (n_cells * 2.2) / 1024.0, 1)
        # Approximate DRAM tables + field vectors per chip: ~4.0 KB/cell/chip
        device_dram_mb = round(max(1.0, (cells_per_chip * 4.0) / 1024.0), 1)
        sram_fit = cells_per_chip <= SRAM_CELLS_PER_CHIP
    return {
        "cells": n_cells,
        "chips": int(chips),
        "cores_per_chip": cores_per_chip,
        "total_cores": total_cores,
        "cells_per_chip": cells_per_chip,
        "cells_per_core": cells_per_core,
        "host_ram_est_mb": host_est_mb,
        "host_ram_available_mb": host_avail_mb,
        "device_sram_fit": sram_fit,
        "device_dram_est_mb_per_chip": device_dram_mb,
    }


def recommend_profile(n_cells, application="simpleFoam", chips=None):
    """Recommend chip count, architecture, and SRAM vs DRAM-AMG execution profile."""
    if n_cells is None:
        return {
            "chips": int(chips) if chips else 1,
            "arch": "bh",
            "mode": "sram",
            "extra_flags": [],
            "rationale": "Default 1-chip Blackhole SRAM profile (cell count unavailable).",
        }
    eff_chips = int(chips) if chips else 1
    cells_per_chip = n_cells / max(1, eff_chips)
    if chips is not None:
        if cells_per_chip <= SRAM_CELLS_PER_CHIP:
            return {
                "chips": eff_chips,
                "arch": "bh12" if eff_chips >= 8 else "bh",
                "mode": "sram",
                "extra_flags": [],
                "rationale": f"{n_cells:,} cells ({int(cells_per_chip):,} cells/chip <= 50,000) fit in on-chip SRAM.",
            }
        return {
            "chips": eff_chips,
            "arch": "bh12" if eff_chips >= 8 else "bh",
            "mode": "dram-amg",
            "extra_flags": ["--tabstream"],
            "rationale": f"{n_cells:,} cells ({int(cells_per_chip):,} cells/chip > 50,000) use DRAM streaming + matched AMG.",
        }
    if n_cells <= SRAM_CELLS_PER_CHIP:
        return {
            "chips": 1,
            "arch": "bh",
            "mode": "sram",
            "extra_flags": [],
            "rationale": f"{n_cells:,} cells fit comfortably in 1 Blackhole chip SRAM (<= 50,000 cells/chip).",
        }
    if n_cells <= 1_500_000:
        return {
            "chips": 1,
            "arch": "bh",
            "mode": "dram-amg",
            "extra_flags": ["--tabstream"],
            "rationale": f"{n_cells:,} cells exceed on-chip SRAM; use 1 Blackhole chip with DRAM-AMG (--tabstream).",
        }
    if n_cells <= 10_000_000:
        rec_chips = 2 if n_cells <= 9_000_000 else 4
        return {
            "chips": rec_chips,
            "arch": "bh",
            "mode": "dram-amg",
            "extra_flags": ["--tabstream"],
            "rationale": f"{n_cells:,} cells suit {rec_chips} Blackhole chips with DRAM-AMG (--tabstream).",
        }
    if n_cells <= 25_000_000:
        rec_chips = 8
    elif n_cells <= 50_000_000:
        rec_chips = 16
    else:
        rec_chips = 32
    return {
        "chips": rec_chips,
        "arch": "bh12",
        "mode": "dram-amg",
        "extra_flags": ["--tabstream"],
        "rationale": f"{n_cells:,} cells suit a {rec_chips}-chip Blackhole Galaxy block (bh12) with DRAM-AMG (--tabstream).",
    }


def audit_unread_dict_keys(ctrl, sch, sol, app, turb, transported, fo_skipped):
    """Audit system/controlDict, fvSchemes, and fvSolution for unread or ignored OpenFOAM entries."""
    out = []

    def _val_str(v):
        if isinstance(v, dict):
            return "{...}"
        s = _words(v)
        return s if len(s) <= 80 else s[:77] + "..."

    # 1. system/controlDict: skipped function objects + unknown top-level keys
    for name, typ in fo_skipped:
        out.append({
            "code": "W_SKIPPED_FUNCTION_OBJECT",
            "file": "system/controlDict",
            "key": f"functions.{name}",
            "value": str(typ),
            "why": f"Function object '{name}' ({typ}) writes output only and is skipped during the solve.",
            "fix": "Run OpenFOAM postProcess on the written output directory if you need this output.",
        })
    for k, v in (ctrl or {}).items():
        if str(k).startswith("#") or k in _CONTROL_KNOWN_KEYS:
            continue
        out.append({
            "code": "W_UNREAD_CONTROL_KEY",
            "file": "system/controlDict",
            "key": str(k),
            "value": _val_str(v),
            "why": f"tt-fluid does not consume controlDict entry '{k}'.",
            "fix": f"Remove '{k}' from system/controlDict or verify your workflow does not depend on it.",
        })

    # 2. system/fvSchemes: unknown sections + unread divSchemes / laplacianSchemes entries
    for sec, val in (sch or {}).items():
        if str(sec).startswith("#") or sec in _FVSCHEMES_KNOWN_SECTIONS:
            continue
        out.append({
            "code": "W_UNREAD_SCHEME_SECTION",
            "file": "system/fvSchemes",
            "key": str(sec),
            "value": _val_str(val),
            "why": f"fvSchemes section '{sec}' is not read by tt-fluid.",
            "fix": f"Remove '{sec}' or check 'ttfluid schema --json' for supported schemes.",
        })

    if app in supported.VOF:
        active_divs = set(supported.VOF_DIV.keys())
        for f in supported.TRANSPORTED.get(turb, ()):
            active_divs.add(f"div(phi,{f})")
            active_divs.add(f"div(rhoPhi,{f})")
    else:
        active_divs = {f"div(phi,{f})" for f in transported}
        if app in supported.COMPRESSIBLE:
            active_divs.update({
                "div(((rho*nuEff)*dev2(T(grad(U)))))",
                "div(phid,p)",
                "div(phi,K)",
                "div(phi,Ekp)",
            })
        elif app != "icoFoam":
            active_divs.add("div((nuEff*dev2(T(grad(U)))))")

    for k, v in (sch.get("divSchemes") or {}).items():
        ks = str(k)
        if ks == "default" or ks.startswith("#") or not ks.startswith("div("):
            continue
        if ks not in active_divs:
            out.append({
                "code": "W_UNREAD_DIV_SCHEME",
                "file": "system/fvSchemes",
                "key": f"divSchemes.{ks}",
                "value": _val_str(v),
                "why": f"Divergence term '{ks}' is not transported by {app} ({turb}) and will not be read.",
                "fix": f"Remove '{ks}' from divSchemes if unused, or check that the field name matches your active model.",
            })

    active_lap_fields = set(transported) | {"p", "p_rgh", "pcorr", "T", "h", "e"}
    for k, v in (sch.get("laplacianSchemes") or {}).items():
        ks = str(k)
        if ks == "default" or ks.startswith("#") or not ks.startswith("laplacian("):
            continue
        m = re.fullmatch(r"laplacian\((?:.*,)?([^,)]+)\)", ks)
        if m and m.group(1).strip() not in active_lap_fields:
            out.append({
                "code": "W_UNREAD_LAPLACIAN_SCHEME",
                "file": "system/fvSchemes",
                "key": f"laplacianSchemes.{ks}",
                "value": _val_str(v),
                "why": f"Laplacian term '{ks}' targets inactive field '{m.group(1).strip()}' and will not be read.",
                "fix": f"Remove '{ks}' from laplacianSchemes or verify the target field name.",
            })

    # 3. system/fvSolution: unknown sections + ignored solver options + unread algorithm keys
    for sec, val in (sol or {}).items():
        if str(sec).startswith("#") or sec in _FVSOLUTION_KNOWN_SECTIONS:
            continue
        out.append({
            "code": "W_UNREAD_SOLUTION_SECTION",
            "file": "system/fvSolution",
            "key": str(sec),
            "value": _val_str(val),
            "why": f"fvSolution section '{sec}' is not read by tt-fluid.",
            "fix": f"Remove '{sec}' or confirm your case does not rely on it.",
        })

    for fkey, entry in (sol.get("solvers") or {}).items():
        if not isinstance(entry, dict):
            continue
        for opt_k, opt_v in entry.items():
            if str(opt_k).startswith("#") or opt_k in _SOLVER_CONSUMED_KEYS:
                continue
            out.append({
                "code": "W_IGNORED_SOLVER_OPTION",
                "file": "system/fvSolution",
                "key": f"solvers.{fkey}.{opt_k}",
                "value": _val_str(opt_v),
                "why": f"tt-fluid uses its own device Krylov/AMG linear solver and ignores OpenFOAM option '{opt_k}'.",
                "fix": "Use --profile or pass --amg-* / --usolve / --tsolve flags after -- to tune the linear solver.",
            })

    for alg_sec in ("SIMPLE", "PISO", "PIMPLE"):
        alg = sol.get(alg_sec)
        if not isinstance(alg, dict):
            continue
        for opt_k, opt_v in alg.items():
            if str(opt_k).startswith("#") or opt_k in _ALG_CONSUMED_KEYS:
                continue
            out.append({
                "code": "W_UNREAD_SOLUTION_KEY",
                "file": "system/fvSolution",
                "key": f"{alg_sec}.{opt_k}",
                "value": _val_str(opt_v),
                "why": f"tt-fluid does not consume '{alg_sec}.{opt_k}' in system/fvSolution.",
                "fix": f"Remove '{opt_k}' from {alg_sec} or confirm it is not required for your setup.",
            })

    return out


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

    # Function objects + unread/ignored OpenFOAM dictionary key audit
    try:
        fo_run, fo_skipped, _ = supported.function_objects(ctrl, case)
    except Exception:
        fo_run, fo_skipped = {}, []

    unread_warnings = audit_unread_dict_keys(ctrl, sch, sol, app, turb, transported, fo_skipped)
    warnings.extend(unread_warnings)
    force_obj = detect_force_function_object(case)

    # Inspect 0/ fields and validate BCs for active fields.
    # OpenFOAM cases commonly include `#includeEtc "caseDicts/setConstraintTypes"`,
    # which injects constraint-patch defaults (cyclicAMI, wedge, overset, ...) into
    # boundaryField even when the mesh has no patches of those types. Only check
    # constraint-type entries that match an actual patch name or type in polyMesh.
    _CONSTRAINT_PATCH_TYPES = frozenset({
        "cyclic", "cyclicAMI", "cyclicACMI", "cyclicSlip", "empty",
        "nonuniformTransformCyclic", "processor", "processorCyclic",
        "symmetryPlane", "symmetry", "wedge", "overset",
    })
    mesh_patches = mesh_stats.get("patches") or []
    mesh_patch_names = {mp["name"] for mp in mesh_patches}
    mesh_patch_types = {mp["type"] for mp in mesh_patches}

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
                        if (
                            mesh_patches
                            and patch_name in _CONSTRAINT_PATCH_TYPES
                            and patch_name not in mesh_patch_names
                            and patch_name not in mesh_patch_types
                        ):
                            continue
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
            "forces_monitor": force_obj,
        },
        "unread_keys": unread_warnings,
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

    dev_nodes = sorted(str(p) for p in Path("/dev/tenstorrent").glob("*") if not p.is_dir()) if Path("/dev/tenstorrent").is_dir() else []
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
        if isinstance(w, dict):
            lines.append(f"  WARN [{w.get('code', 'WARN')}] {w.get('file', '')} -> {w.get('key', '')} = {w.get('value', '')}")
            if w.get("why"):
                lines.append(f"    why: {w['why']}")
            if w.get("fix"):
                lines.append(f"    fix: {w['fix']}")
        else:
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


def format_run_header(plan):
    """Build the compact 3-line human run header printed before compute starts."""
    cells = plan.get("cells")
    cells_str = f"{cells:,} cells" if isinstance(cells, int) else "unknown cells"
    mem = plan.get("memory_estimate") or {}
    total_cores = mem.get("total_cores")
    cpc = mem.get("cells_per_core")
    core_note = ""
    if total_cores is not None and cpc is not None:
        core_note = f" ({total_cores} cores, {cpc:,} cells/core)"
    elif total_cores is not None:
        core_note = f" ({total_cores} cores)"

    end_time = plan.get("end_time")
    iter_part = f"max_iters={plan.get('iterations')}"
    if end_time is not None:
        iter_part += f", endTime={end_time}"

    line1 = (
        f"tt-fluid {plan.get('version', '')} | {plan.get('solver', 'unknown')} "
        f"({plan.get('turbulence_model', 'unknown')}) | {plan.get('case_display', plan.get('case', ''))} ({cells_str})"
    )
    line2 = (
        f"Plan: profile={plan.get('profile')} | arch={plan.get('arch')} | "
        f"chips={plan.get('chips')}{core_note} | {iter_part}"
    )

    out_target = plan.get("write_dir") or "none (metrics only)"
    mode_label = plan.get("mode_label") or plan.get("command", "run")
    extras = []
    if plan.get("resume"):
        extras.append("resume=on")
    if plan.get("forces_object"):
        fo = plan["forces_object"]
        fname = fo.get("name") if isinstance(fo, dict) else str(fo)
        extras.append(f"forces={fname}")
    extra_suffix = (" | " + " | ".join(extras)) if extras else ""
    line3 = f"Output: {out_target} | mode={mode_label}{extra_suffix}"
    return "\n".join((line1, line2, line3))


def format_human_plan(plan):
    """Format a resolved execution plan for `ttfluid run/check --show-plan`."""
    lines = [format_run_header(plan)]
    lines.append(f"  profile rationale: {plan.get('profile_rationale', '')}")
    lines.append(f"  arch source: {plan.get('arch_source', '')}")
    mem = plan.get("memory_estimate") or {}
    if mem.get("host_ram_est_mb") is not None:
        avail = mem.get("host_ram_available_mb")
        avail_str = f" / {avail:,.0f} MiB available" if avail is not None else ""
        sram_str = "yes" if mem.get("device_sram_fit") else "no (DRAM streaming)"
        lines.append(
            f"  memory est: host ~{mem['host_ram_est_mb']:,.1f} MiB{avail_str} | "
            f"device ~{mem['device_dram_est_mb_per_chip']:,.1f} MiB/chip | sram_fit={sram_str}"
        )
    flags = plan.get("runner_flags") or []
    lines.append("  runner flags: " + " ".join(str(x) for x in flags))
    return "\n".join(lines)


def _format_eta(seconds):
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "-"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, rem = divmod(s, 60)
    if m < 60:
        return f"{m}m{rem:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


class LiveConvergenceTable:
    """Crisp aligned live convergence table formatter for human run/check output."""

    RESIDUAL_ORDER = ("U", "p", "p_rgh", "k", "omega", "epsilon", "nuTilda", "alpha", "T", "e", "h")
    FORCE_PAIRS = (("Cd", ("Cd", "Cd_in")), ("Cl", ("Cl", "Cl_in")))
    COURANT_KEYS = ("Co_max", "Co", "alphaCo")

    def __init__(self, solver="simpleFoam", max_iterations=100, has_forces=False):
        self.solver = solver
        self.max_iterations = max(1, int(max_iterations or 1))
        self.has_forces = bool(has_forces)
        self.is_transient = solver in supported.TRANSIENT or solver in supported.VOF
        self.columns = None
        self.header_printed = False

    def _infer_columns(self, row):
        cols = ["step" if self.is_transient else "iter"]
        for k in self.RESIDUAL_ORDER:
            if k in row:
                cols.append(k)
        if len(cols) == 1:
            cols.extend(["U", "p"])
        for label, candidates in self.FORCE_PAIRS:
            if any(c in row for c in candidates):
                cols.append(label)
        if self.is_transient:
            for ck in self.COURANT_KEYS:
                if ck in row:
                    cols.append("Co_max" if ck == "Co" else ck)
        cols.extend(["wall", "ETA"])
        return cols

    def format_header(self, row):
        if self.columns is None:
            self.columns = self._infer_columns(row)
        parts = []
        for col in self.columns:
            if col in ("iter", "step"):
                parts.append(f"{col:>6}")
            elif col in ("Cd", "Cl"):
                parts.append(f"{col:>9}")
            elif col in ("wall", "ETA"):
                parts.append(f"{col:>8}")
            else:
                parts.append(f"{col:>10}")
        self.header_printed = True
        return " ".join(parts)

    def _row_val(self, row, col):
        if col == "Cd":
            return row.get("Cd", row.get("Cd_in"))
        if col == "Cl":
            return row.get("Cl", row.get("Cl_in"))
        if col == "Co_max":
            return row.get("Co_max", row.get("Co"))
        return row.get(col)

    def format_row(self, iteration, row, wall_s):
        """Return list of formatted lines (header on first call + aligned row)."""
        lines = []
        if not self.header_printed:
            lines.append(self.format_header(row))
        eta = None
        if iteration and iteration > 0 and self.max_iterations > iteration and wall_s > 0:
            eta = wall_s * (self.max_iterations - iteration) / float(iteration)
        elif iteration and iteration >= self.max_iterations:
            eta = 0.0

        parts = []
        for col in self.columns:
            if col in ("iter", "step"):
                parts.append(f"{int(iteration):>6d}")
            elif col == "wall":
                parts.append(f"{wall_s:>7.2f}s")
            elif col == "ETA":
                parts.append(f"{_format_eta(eta):>8}")
            elif col in ("Cd", "Cl"):
                v = self._row_val(row, col)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    parts.append(f"{v:>9.4f}")
                else:
                    parts.append(f"{str(v) if v is not None else '-':>9}")
            else:
                v = self._row_val(row, col)
                if isinstance(v, (int, float)):
                    if math.isfinite(v):
                        parts.append(f"{v:>10.2e}")
                    else:
                        parts.append(f"{str(v):>10}")
                else:
                    parts.append(f"{str(v) if v is not None else '-':>10}")
        lines.append(" ".join(parts))
        return lines


def _is_finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def diagnose_divergence(parsed, solver="simpleFoam", case=None):
    """Build a structured divergence triage diagnosis from parsed runner output."""
    non_finite = list(parsed.get("non_finite_fields") or [])
    last_row = parsed.get("last_row") or {}
    if not non_finite:
        for k, v in last_row.items():
            if isinstance(v, (int, float)) and not math.isfinite(float(v)):
                non_finite.append(k)
            elif isinstance(v, str) and v.lower() in ("nan", "inf", "-inf", "+inf"):
                non_finite.append(k)
    non_finite = sorted(set(non_finite))

    failing_iter = parsed.get("diverged_iter")
    if failing_iter is None:
        dev = parsed.get("device_result") or {}
        if isinstance(dev.get("diverged"), dict):
            failing_iter = dev["diverged"].get("row") or dev["diverged"].get("outer")
            if not non_finite and dev["diverged"].get("fields"):
                non_finite = sorted(set(dev["diverged"]["fields"]))
    if failing_iter is None:
        failing_iter = parsed.get("rows_completed")

    # Find largest finite residual jump across consecutive history rows
    history = parsed.get("history_rows") or []
    best_jump = None
    watched = ("p", "p_rgh", "U", "k", "omega", "epsilon", "nuTilda", "T", "e", "h", "alpha")
    for idx in range(1, len(history)):
        prev_it, prev_r = history[idx - 1]
        curr_it, curr_r = history[idx]
        for field in watched:
            pv = prev_r.get(field)
            cv = curr_r.get(field)
            if not (_is_finite_num(pv) and _is_finite_num(cv)):
                continue
            pv_f, cv_f = abs(float(pv)), abs(float(cv))
            if pv_f <= 0.0 or cv_f <= pv_f:
                continue
            ratio = cv_f / pv_f
            if ratio >= 2.0 and (best_jump is None or ratio > best_jump["ratio"]):
                best_jump = {
                    "field": field,
                    "prev_iter": int(prev_it),
                    "curr_iter": int(curr_it),
                    "prev_value": pv_f,
                    "curr_value": cv_f,
                    "ratio": round(ratio, 2),
                    "summary": (
                        f"{field} residual jumped {pv_f:.2e} -> {cv_f:.2e} "
                        f"({ratio:.1f}x) between iter {prev_it} and {curr_it}"
                    ),
                }

    # Solver-specific concrete remediation hints
    hints = []
    if solver in supported.VOF:
        hints.append("Reduce deltaT in system/controlDict or enable adjustTimeStep yes with maxCo <= 0.5 and maxAlphaCo <= 0.5.")
        hints.append("Increase nAlphaSubCycles / nCorrectors or nNonOrthogonalCorrectors in system/fvSolution.")
        hints.append("Inspect mesh skewness and non-orthogonality near the free-surface interface.")
    elif solver in supported.COMPRESSIBLE:
        hints.append("Lower relaxationFactors in system/fvSolution (for example p 0.2, U 0.5, h/e 0.5) and set pMin/pMax bounds or limitTemperature in system/fvOptions.")
        if solver in supported.TRANSIENT:
            hints.append("Reduce deltaT in system/controlDict (target maxCo <= 0.5) or try -- --tsolve jacobi.")
        else:
            hints.append("Try -- --tsolve jacobi and verify boundary conditions in 0/T, 0/p, and constant/thermophysicalProperties.")
        hints.append("Inspect mesh non-orthogonality and increase nNonOrthogonalCorrectors if max non-orthogonality > 70 deg.")
    elif solver in supported.TRANSIENT:
        hints.append("Reduce deltaT in system/controlDict or lower maxCo <= 0.5 to satisfy CFL stability.")
        hints.append("Increase nCorrectors or nNonOrthogonalCorrectors in system/fvSolution.")
        hints.append("Inspect mesh skewness and non-orthogonality and check inlet/outlet boundary conditions in 0/.")
    else:
        hints.append("Lower relaxationFactors in system/fvSolution (for example p 0.2, U 0.5, k/omega 0.5).")
        hints.append("Inspect mesh skewness and non-orthogonality; increase nNonOrthogonalCorrectors or use limited corrected 0.5 in laplacianSchemes/snGradSchemes.")
        hints.append("Verify pRefCell / pRefValue on all-Neumann pressure boundaries and check initial fields in 0/.")

    if case is not None:
        hints.append(f"Run 'ttfluid validate {case} --json' to verify dictionaries and schemes.")

    return {
        "solver": solver,
        "failing_iteration": failing_iter,
        "non_finite_fields": non_finite,
        "last_finite_jump": best_jump,
        "hints": hints,
    }


def format_human_divergence_triage(triage):
    """Format the instant divergence triage block for human stderr output."""
    lines = ["Divergence Triage:"]
    it_str = str(triage["failing_iteration"]) if triage.get("failing_iteration") is not None else "unknown"
    flds = ", ".join(triage.get("non_finite_fields") or []) or "unknown"
    lines.append(f"  failing iteration: {it_str} | non-finite field(s): {flds}")
    jump = triage.get("last_finite_jump")
    if jump:
        lines.append(f"  last finite jump: {jump['summary']}")
    lines.append(f"  recommended fixes ({triage.get('solver', 'solver')}):")
    for idx, hint in enumerate(triage.get("hints") or [], 1):
        lines.append(f"    {idx}. {hint}")
    return "\n".join(lines)


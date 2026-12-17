#!/usr/bin/env python3
"""Grade a GPU benchmark session directory produced by bench/gpu/run_server.sh.

Parses cells.tsv, per-case log.simpleFoam, and postProcessing/forceCoeffsAll/0/coefficient.dat,
runs bench/cdgrade.py against OpenFOAM v2412 fp64 (of1k.dat + of4k.dat), and extracts outer
initial / inner final residuals at iterations 100, 200, 400, and 800 (RT-09).

Usage:
    python3 bench/gpu/grade_session.py <session_dir> [--json out.json]
"""
import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cdgrade


def extract_residuals(log_path, milestones=(100, 200, 400, 800)):
    """Extract initial and final residuals for Ux, Uy, Uz, p, k, omega at milestone iterations."""
    out = {}
    cur_t = None
    pat = re.compile(
        r"Solving for (\w+), Initial residual = ([^,]+), Final residual = ([^,]+), No Iterations (\d+)"
    )
    want = set(milestones)
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith("Time = "):
                try:
                    cur_t = int(float(line.split()[2]))
                except Exception:
                    cur_t = None
            elif cur_t in want:
                m = pat.search(line)
                if m:
                    field, init_r, fin_r, n_it = m.group(1), m.group(2), m.group(3), int(m.group(4))
                    out.setdefault(str(cur_t), {})[field] = {
                        "init": float(init_r),
                        "final": float(fin_r),
                        "iters": n_it,
                    }
    return out


def parse_cells(tsv_path):
    rows = []
    if not tsv_path.exists():
        return rows
    for line in tsv_path.read_text().splitlines():
        if not line.startswith("CELL "):
            continue
        parts = line.split()
        d = {"tag": parts[1]}
        for tok in parts[2:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                d[k] = v
        rows.append(d)
    return rows


REF_MD5 = Path(__file__).with_name("dicts.ref.md5")


def dicts_check(cell_dir, allowed):
    """'ok' if the cell's fvSolution and fvSchemes match dicts.ref.md5, 'OFF:<file>' if not, '-' if unrecorded."""
    rec = cell_dir / "dicts.md5"
    if rec.exists():
        got = {Path(f).name: h for h, f in (l.split() for l in rec.read_text().splitlines() if l.strip())}
    else:
        got = {}
        for f in ("fvSolution", "fvSchemes"):
            if (cell_dir / "system" / f).exists():
                got[f] = hashlib.md5((cell_dir / "system" / f).read_bytes()).hexdigest()
    bad = [f for f in ("fvSolution", "fvSchemes") if f in got and got[f] not in allowed.get(f, ())]
    if bad:
        return "OFF:" + ",".join(bad)
    return "ok" if all(f in got for f in ("fvSolution", "fvSchemes")) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    sdir = Path(args.session_dir)
    ref = cdgrade.series(cdgrade.REF)
    allowed = {}
    for line in REF_MD5.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            h, f = line.split()[:2]
            allowed.setdefault(f, set()).add(h)
    cells = parse_cells(sdir / "cells.tsv")
    results = []

    print(f"Session: {sdir}")
    print("| tag | wall s | s/case | cases/h | ok | p_box_mean W | p_box_busy W | sm MHz | mem MiB | Cd diff | Cl diff | dicts | grade |")
    print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|")

    for c in cells:
        tag = c["tag"]
        c_dirs = sorted(
            glob.glob(str(sdir / f"{tag}_c[0-9]*")),
            key=lambda p: int(p.rsplit("_c", 1)[1]),
        )
        cd_grades = []
        residuals = {}
        dchecks = {dicts_check(Path(cd), allowed) for cd in c_dirs}
        dicts = "ok" if dchecks == {"ok"} else ("-" if dchecks <= {"-"} else ",".join(sorted(dchecks - {"ok", "-"})) or "partial")
        for cd in c_dirs:
            cd_p = Path(cd)
            coeff = cd_p / "postProcessing/forceCoeffsAll/0/coefficient.dat"
            if not coeff.exists():
                coeff = cd_p / "coefficient.dat"  # committed results/ keep only the file
            if coeff.exists():
                try:
                    s = cdgrade.series([str(coeff)])
                    if max(s) >= 300:
                        g = cdgrade.grade(s, ref)
                        cd_grades.append((cd_p.name, g))
                except Exception as e:
                    cd_grades.append((cd_p.name, {"grade": f"ERR:{e}"}))
            logf = cd_p / "log.simpleFoam"
            if not residuals and logf.exists():
                residuals = extract_residuals(logf)

        if cd_grades and all("Cd" in g for _, g in cd_grades):
            cd_diffs = [g["Cd"]["diff"] for _, g in cd_grades]
            cl_diffs = [g["Cl"]["diff"] for _, g in cd_grades]
            grade_str = "PASS" if all(g["grade"] == "PASS" for _, g in cd_grades) else "FAIL"
            cd_s = f"{sum(cd_diffs)/len(cd_diffs):+.1f}"
            cl_s = f"{sum(cl_diffs)/len(cl_diffs):+.1f}"
        elif cd_grades:
            grade_str = cd_grades[0][1].get("grade", "N/A")
            cd_s = cl_s = "-"
        else:
            grade_str = "screen"
            cd_s = cl_s = "-"

        if grade_str == "PASS" and dicts.startswith("OFF"):
            grade_str = "PASS (off-reference dicts: a screen)"
        print(
            f"| {tag} | {c.get('wall','-')} | {c.get('per_case','-')} | {c.get('cases_h','-')} | "
            f"{c.get('ok','-')} | {c.get('p_box_mean','-')} | {c.get('p_box_busy','-')} | "
            f"{c.get('sm_med','-')} | {c.get('gpu_mem_max','-')} | {cd_s} | {cl_s} | {dicts} | {grade_str} |"
        )
        results.append({
            "cell": c,
            "grade": grade_str,
            "dicts": dicts,
            "cd_cases": [
                {"case": n, "Cd_diff": g["Cd"]["diff"], "Cl_diff": g["Cl"]["diff"], "grade": g["grade"]}
                for n, g in cd_grades if "Cd" in g
            ],
            "residuals_c0": residuals,
        })

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

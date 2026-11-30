"""bench/tutorials.py: the pieces that need neither docker nor a built tutorial tree."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import tutorials  # noqa: E402


def _tree(tmp_path):
    """Two tutorials of solvers on the list, one of another solver, one with setups; an Allrun above the first."""
    for rel, app in (("a/x", "simpleFoam"), ("a/y", "icoFoam"), ("b", "potentialFoam"), ("c/setups.orig/common", "pisoFoam")):
        (tmp_path / rel / "system").mkdir(parents=True)
        (tmp_path / rel / "system/controlDict").write_text(f"application {app};\n")
    for s in ("s1", "s2"):
        (tmp_path / "c/setups.orig" / s / "system").mkdir(parents=True)
    (tmp_path / "a/Allrun").write_text("")
    return tmp_path


def test_tutorials_are_the_listed_solvers_and_a_setup_counts_once_each(tmp_path):
    T = _tree(tmp_path)
    assert tutorials.tutorials(T) == {"a/x": "simpleFoam", "a/y": "icoFoam", "c/setups.orig/s1": "pisoFoam",
                                      "c/setups.orig/s2": "pisoFoam"}
    assert tutorials.allrun_root(T, "a/x") == T / "a" and tutorials.allrun_root(T, "c/setups.orig/s1") == T / "c/setups.orig/s1"
    assert tutorials.built_dir(T, "c/setups.orig/s1") == T / "c/setups.orig/s1"
    (T / "c/results/s1/system").mkdir(parents=True)
    (T / "c/results/s1/system/controlDict").write_text("application pisoFoam;\n")
    assert tutorials.built_dir(T, "c/setups.orig/s1") == T / "c/results/s1"


def test_tight_copy_changes_the_solves_the_count_and_the_start_only(tmp_path):
    state = tmp_path / "281"
    shutil.copytree(ROOT / "cases/pitzDaily/0", state)
    (state / "marker").write_text("")
    d = tmp_path / "tight"
    tutorials.tighten(ROOT / "cases/pitzDaily", state, d, ranks=2)
    solution, control = (d / "system/fvSolution").read_text(), tutorials.supported.control(d)
    assert "relTol 0;" in solution and f"tolerance {tutorials.TIGHT};" in solution and "residualControlOff" in solution
    assert "relTol          0.1" not in solution and (d / "0/marker").exists()
    assert [control[k][0] for k in ("startTime", "endTime", "writeInterval")] == ["0", str(tutorials.STEPS), str(tutorials.STEPS)]
    assert "numberOfSubdomains 2;" in (d / "system/decomposeParDict.tut").read_text()
    for f in ("system/fvSchemes", "constant/transportProperties"):      # nothing else differs
        assert (d / f).read_text() == (ROOT / "cases/pitzDaily" / f).read_text()
    assert "relTol          0.1" in (ROOT / "cases/pitzDaily/system/fvSolution").read_text()


def test_tight_copy_keeps_a_tolerance_per_component_and_stops_an_adjustable_run_at_its_tenth_step(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(ROOT / "cases/damBreak", src)
    assert "adjustTimeStep  yes" in (src / "system/controlDict").read_text()
    with open(src / "system/fvSolution", "a") as f:
        f.write("coupled { U { solver PBiCCCG; tolerance (1e-05 1e-05 1e-05); relTol (0 0.1 0); } }\n")
    state = next(d for d in src.iterdir() if d.is_dir() and d.name.startswith("0"))
    tutorials.tighten(src, state, tmp_path / "tight")
    solution, control = (tmp_path / "tight/system/fvSolution").read_text(), tutorials.supported.control(tmp_path / "tight")
    T = tutorials.TIGHT
    assert f"tolerance ({T} {T} {T});" in solution and "relTol (0 0 0);" in solution and "1e-05" not in solution
    assert [control[k][0] for k in ("stopAt", "writeControl", "writeInterval")] == ["nextWrite", "timeStep", str(tutorials.STEPS)]
    assert float(control["endTime"][0]) > 1e3 * tutorials.STEPS * tutorials._times(src)[2]       # never the stop


def test_a_case_that_starts_later_is_copied_with_its_start_as_zero(tmp_path):
    """cavityClipped: startTime 0.5, endTime 0.6, the start fields in 0.5/ beside the 0/ the tutorial ships."""
    src = tmp_path / "src"
    shutil.copytree(ROOT / "cases/cavity", src)
    shutil.copytree(src / "0", src / "0.5")
    (src / "0.5/marker").write_text("")
    f = src / "system/controlDict"
    f.write_text(f.read_text().replace("startTime       0;", "startTime       0.5;").replace("endTime         0.5;", "endTime         0.6;"))
    assert tutorials.supported.start_time(src)
    tutorials.shipped(src, tmp_path / "s")
    assert (tmp_path / "s/0/marker").exists() and not (tmp_path / "s/0.5").exists()
    assert tutorials._times(tmp_path / "s")[:2] == [0.0, pytest.approx(0.1)] and not tutorials.supported.start_time(tmp_path / "s")
    tutorials.tighten(src, src / "0", tmp_path / "t")
    assert not (tmp_path / "t/0/marker").exists() and [d.name for d in tutorials._time_dirs(tmp_path / "t")] == ["0"]
    assert not (src / "0/marker").exists() and (src / "0.5/marker").exists()         # the built case is left as it is
    f.write_text(f.read_text().replace("startFrom       startTime;", "startFrom       latestTime;").replace("startTime       0.5;", "startTime       0;"))
    tutorials.shipped(src, tmp_path / "l")                   # latestTime: the same directory is the start
    assert (tmp_path / "l/0/marker").exists() and tutorials._times(tmp_path / "l")[:2] == [0.0, pytest.approx(0.1)]
    (src / "0.5/polyMesh").mkdir()                           # a mesh of its own in the start directory: left, and refused
    tutorials.shipped(src, tmp_path / "m")
    assert (tmp_path / "m/0.5").exists() and tutorials.supported.start_time(tmp_path / "m")


def test_distance_of_a_zero_field_is_absolute_and_a_pinned_pressure_is_compared_up_to_its_level(tmp_path):
    rng = np.random.default_rng(0)
    p = rng.normal(size=50)
    np.savez(tmp_path / "a.npz", p=p + 0.07, q=np.full(50, 3e-13), U=np.zeros((50, 3)))
    np.savez(tmp_path / "b.npz", p=p, q=np.zeros(50), U=np.zeros((50, 3)))
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    d = tutorials.distance(a, b, ["p", "q", "U"])
    assert d["p"] == pytest.approx(0.07 / np.abs(p).max()) and d["q"] == pytest.approx(3e-13) and d["U"] == 0.0
    assert tutorials.distance(a, b, ["p"], level=("p",))["p"] < 1e-14
    np.savez(tmp_path / "c.npz", p=p + 0.07 + 1e-3 * rng.normal(size=50))        # not a level: it stays a distance
    assert tutorials.distance(tmp_path / "c.npz", b, ["p"], level=("p",))["p"] > 1e-4
    assert tutorials.pinned(ROOT / "cases/cavity") == ("p", "p_rgh") and tutorials.pinned(ROOT / "cases/pitzDaily") == ()


def test_shipped_copy_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(tutorials, "CAP", 100)
    tutorials.shipped(ROOT / "cases/pitzDaily", tmp_path / "s")
    assert tutorials._times(tmp_path / "s")[1] == 100.0


def test_distance_is_by_vector_magnitude_and_takes_a_uniform_field(tmp_path):
    a, b = np.zeros((4, 3)), np.zeros((4, 3))
    b[:, 0] = 2.0
    a[:] = b
    a[1] = (2.0, 3e-3, 4e-3)
    np.savez(tmp_path / "a.npz", U=a, p=np.full(4, 1.0))
    np.savez(tmp_path / "b.npz", U=b, p=np.array([1.0 + 1e-9]))
    e = tutorials.distance(tmp_path / "a.npz", tmp_path / "b.npz", ["U", "p"])
    assert e["U"] == pytest.approx(5e-3 / 2.0) and e["p"] == pytest.approx(1e-9, rel=1e-6)


def test_table_counts_per_solver():
    res = {"t/a": {"status": "LOADS", "solver": "simpleFoam", "cells": 10, "detail": "SimpleFoam", "grade": "PASS",
                   "vs_openfoam": {"U": 1e-9}, "self": {"U": 1e-10}},
           "t/b": {"status": "REFUSED", "solver": "simpleFoam", "detail": "f | k | v", "entries": [["f", "k", "v"]] * 2},
           "t/c": {"status": "CRASHES", "solver": "icoFoam", "detail": "ValueError: x"}}
    t = tutorials.table(res)
    assert "| simpleFoam | 2 | 1 | 1 | 0 | 1 | 0 | 0 |" in t and "| all | 3 | 1 | 1 | 0 | 1 | 0 | 1 |" in t
    assert "| t/b | simpleFoam | REFUSED |  | f / k / v (+1 more) |" in t and "PASS U 1.0e-09 (1e-10)" in t


def test_readme_block_is_replaced_between_its_markers(tmp_path):
    doc = tmp_path / "README.md"
    doc.write_text("before\n" + tutorials.MARKS[0] + "stale\n" + tutorials.MARKS[1] + "after\n")
    tutorials.readme({"t/a": {"status": "LOADS", "solver": "icoFoam", "grade": "PASS", "chip_grade": "PASS"},
                      "t/b": {"status": "LOADS", "solver": "icoFoam", "grade": "PASS", "chip_grade": "PASS", "quantities": ["forces"]}}, doc)
    text = doc.read_text()
    assert text.startswith("before\n") and text.endswith("after\n") and "stale" not in text
    assert "| icoFoam | 2 | 2 | 2 | 1 | 0 | 0 | 0 |" in text      # t/b names a force and has no run to its end


def test_refusals_are_ranked_by_tutorials_stopped_and_shares_count_per_class():
    res = {"a": {"status": "REFUSED", "solver": "simpleFoam", "model": "RAS kEpsilon", "patches": ["cyclicAMI"],
                 "entries": [["constant/polyMesh/boundary", "left", "cyclicAMI"], ["constant/polyMesh/boundary", "right", "cyclicAMI"],
                             ["system/fvSchemes", "div(phi,U)", "Gauss QUICK"]]},
           "b": {"status": "REFUSED", "solver": "pimpleFoam", "model": "laminar", "patches": ["cyclicAMI"],
                 "entries": [["constant/polyMesh/boundary", "ami", "cyclicAMI"]]},
           "c": {"status": "LOADS", "solver": "simpleFoam", "model": "RAS SpalartAllmaras", "patches": ["wall"], "fvOptions": [],
                 "grade": "PASS", "chip_grade": "PASS"},
           "d": {"status": "LOADS", "solver": "simpleFoam", "model": "RAS kEpsilon", "patches": ["wall"], "fvOptions": ["MRF"],
                 "grade": "PASS", "chip_grade": "FAIL"}}
    rows = tutorials.refusals(res).splitlines()[2:]
    assert rows == ["| 2 | 1 | constant/boundary |  | cyclicAMI | a |", "| 1 | 0 | system/fvSchemes | div(phi,U) | Gauss QUICK | a |"]
    share = {line.split(" | ")[0].strip("| "): line.split(" | ")[2] for line in tutorials.shares(res).splitlines()[2:]}
    assert share == {"3": "0 of 1", "4": "0 of 2", "5": "1 of 3", "6": "0 of 0", "7": "0 of 3", "8": "0 of 0", "9": "0 of 0",
                     "10": "0 of 0", "11": "1 of 1"}


def test_verdict_charges_a_fail_only_when_openfoam_reproduces_itself():
    ok, loose, off = {"U": 3e-7}, {"U": 5e-7}, {"U": 2e-6}
    assert all(tutorials.verdict(ok, f) == "PASS" for f in ({"U": 1e-9}, loose, off, {}))
    assert tutorials.verdict(off, {"U": 1e-9}) == "FAIL" and tutorials.verdict({"U": float("nan")}, {"U": 1e-9}) == "FAIL"
    assert tutorials.verdict(off, loose).startswith("OPENFOAM-DIFFERS") and tutorials.verdict(off, {}).startswith("OPENFOAM-DIFFERS")
    assert tutorials.verdict({}, {"U": 1e-9}) == "FAIL"


def test_records_merge_the_chip_legs_over_the_grades(tmp_path):
    (tmp_path / "g.json").write_text(json.dumps({"t/a": {"status": "LOADS", "solver": "icoFoam", "cells": 4, "detail": "PimpleFoam",
                                                         "vs_openfoam": {"U": 1e-9}, "self": {"U": 1e-9}, "grade": "stale"}}))
    (tmp_path / "c.json").write_text(json.dumps({"t/a": {"status": "LOADS", "chip_grade": "PASS", "chip": {"U": 2e-5}, "chip_run": {
        "chips": 1, "aiclk": [1350, 1350], "steps": 10, "digest": "0123456789ab"}}}))
    res = tutorials.records([tmp_path / "g.json", tmp_path / "c.json"])
    assert res["t/a"]["grade"] == "PASS" and res["t/a"]["chip_grade"] == "PASS" and res["t/a"]["solver"] == "icoFoam"
    assert "PASS U 1.0e-09 (1e-09); chip PASS U 2.0e-05 (chips 1, aiclk 1350-1350, 0123456789ab) |" in tutorials.table(res)


def test_openfoam_quantities_are_the_last_rows(tmp_path):
    c, f = tmp_path / "postProcessing/forceCoeffs/0", tmp_path / "postProcessing/forces1/0"
    c.mkdir(parents=True), f.mkdir(parents=True)
    (c / "coefficient.dat").write_text("# Aref : 1\n# Time Cd Cd(f) Cd(r) Cl\n100 0.5 0.25 0.25 0.1\n200 0.4 0.2 0.2 0.2\n")
    (f / "force.dat").write_text("# Time total_x total_y total_z pressure_x\n1 (3 4 0) (1 1 1)\n")
    (tmp_path / "postProcessing/residuals/0").mkdir(parents=True)
    (tmp_path / "postProcessing/residuals/0/solverInfo.dat").write_text("# Time U_solver\n1 PBiCG\n")
    q = tutorials.openfoam_quantities(tmp_path)
    assert q == {"forceCoeffs Cd": 0.4, "forceCoeffs Cl": 0.2, "forces1 F": [3.0, 4.0, 0.0]}
    e = tutorials.apart({"forceCoeffs Cd": 0.404, "forceCoeffs Cl": 0.2, "forces1 F": [3.0, 4.5, 0.0]}, q)
    assert e["forceCoeffs Cd"] == pytest.approx(0.01) and e["forceCoeffs Cl"] == 0 and e["forces1 F"] == pytest.approx(0.1)


def test_fields_restored_into_processors_only_come_from_0_orig(tmp_path):
    """simpleFoam/motorBike: `restore0Dir -processor`, then the mesh is reconstructed and 0/ never is."""
    def mesh(d, n):
        (d / "constant/polyMesh").mkdir(parents=True)
        (d / "constant/polyMesh/owner").write_text(f'FoamFile {{ note "nPoints:9  nCells:{n}  nFaces:12"; }}\n')
    for name, n in (("whole", 10), ("background", 4)):
        c = tmp_path / name
        mesh(c, n), mesh(c / "processor0", 6), mesh(c / "processor1", 4)
        (c / "0.orig").mkdir()
        (c / "0.orig/U").write_text("U")
        tutorials.restore0(c)
    assert (tmp_path / "whole/0/U").read_text() == "U" and not (tmp_path / "background/0").exists()


def test_a_setup_run_at_several_values_is_opened_at_the_first(tmp_path):
    for v in ("0.05", "1"):
        (tmp_path / "plate/results/kOmegaSST" / v / "system").mkdir(parents=True)
        (tmp_path / "plate/results/kOmegaSST" / v / "system/controlDict").write_text("")
    (tmp_path / "plate/setups.orig/kOmegaSST").mkdir(parents=True)
    assert tutorials.built_dir(tmp_path, "plate/setups.orig/kOmegaSST") == tmp_path / "plate/results/kOmegaSST/0.05"


def test_a_field_openfoam_does_not_write_is_named_not_compared(tmp_path):
    """The energy of a compressible solver is not in OpenFOAM's time directory: it is listed, T and the rest are
    compared, and a directory with neither U nor p is an error."""
    t = tutorials
    for n in ("U", "p", "T.gz"):
        (tmp_path / n).write_text("")
    assert t.written(tmp_path, ["U", "p", "e", "T"]) == (["U", "p", "T"], ["e"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        t.written(tmp_path / "empty", ["U", "p"])


def test_a_tight_solve_ends_on_its_tolerance_not_on_an_iteration_count(tmp_path, monkeypatch):
    """`converge` lifts the reference solver's cap on linear iterations and nothing else; without it the case's own
    maxIter (OpenFOAM's default 1000) stands."""
    seen = []
    monkeypatch.setattr(tutorials, "_run", lambda s, steps: seen.append(s.case.solver_controls("p")))
    for converge in (False, True):
        tutorials.solve(ROOT / "cases" / "pitzDaily", tmp_path / "o.npz", converge=converge)
    assert [c.maxIter for c in seen] == [1000, tutorials.MAXITER]
    assert seen[0].tolerance == seen[1].tolerance and seen[0].relTol == seen[1].relTol


def test_a_control_dict_that_cannot_be_read_is_a_refusal_not_a_crash(tmp_path, capsys):
    """lumpedPointMotion's controlDict names an undefined variable: the record says REFUSED with the file and the variable."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(Path(__file__).resolve().parents[1] / "cases" / "pitzDaily", case)
    f = case / "system/controlDict"
    f.write_text(f.read_text().replace("writeCompression", "libs ($missing);\nwriteCompression"))
    tutorials.one(case)
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "REFUSED" and r["entries"][0][:2] == ["system/controlDict", "variable"]


def test_a_chip_leg_hands_the_sysfs_nodes_to_the_device_runner(tmp_path, monkeypatch):
    """`ttfluid run` knows no --sysfs-nodes: it belongs to the device runner and goes behind `--`. Every chip leg of
    the first chain ended in argparse's usage error because the harness passed it in front."""
    import subprocess
    import types
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **k: seen.append(argv) or types.SimpleNamespace(
        returncode=2, stdout="", stderr="usage"))
    row, why = tutorials._device(tmp_path / "case", tmp_path / "out", 10, 2, "bh12", 5, "8,9")
    argv = seen[0]
    assert row == {} and why.startswith("RUN-FAILS rc 2")
    assert argv[argv.index("--") + 1:] == ["--sysfs-nodes", "8,9"] and "--sysfs-nodes" not in argv[:argv.index("--")]


def _vol(kind, value):
    cls = "volVectorField" if kind == "vector" else "volScalarField"
    return (f"FoamFile {{ version 2.0; format ascii; class {cls}; object f; }}\ndimensions [0 0 0 0 0 0 0];\n"
            f"internalField uniform {value};\nboundaryField {{ }}\n")


def test_a_chip_leg_runs_the_tight_copy_and_its_arm_reads_a_changed_copy(tmp_path, monkeypatch):
    """Bar b (DECISIONS tut T21) runs the copy bar a' graded and compares with OpenFOAM's run of it; a tutorial
    without that copy gets no leg, and the arm changes one text in a copy of its own, never in the tight copy."""
    d = tmp_path / "tight/t/a"
    for t, u in (("0", 1.0), ("10", 2.0)):
        (d / t).mkdir(parents=True)
        (d / t / "U").write_text(_vol("vector", f"({u} 0 0)"))
        (d / t / "p").write_text(_vol("scalar", "0"))
    (d / "system").mkdir()
    (d / "system/fvSchemes").write_text("div(phi,k) bounded Gauss limitedLinear 1;\n")
    np.savez(d / "ours.npz", U=np.array([[2.0, 0, 0]]), p=np.array([0.0]))
    out = tmp_path / "dev"
    (out / "0").mkdir(parents=True)
    (out / "0/U").write_text(_vol("vector", "(2.001 0 0)"))
    (out / "0/p").write_text(_vol("scalar", "0"))
    seen = []
    monkeypatch.setattr(tutorials, "_device", lambda case, o, *a: seen.append(case) or (
        {"written": str(out / "0"), "aiclk": [{"min": 1350, "max": 1350}]}, None))
    r = {"vs_openfoam": {"U": 1e-9}, "self": {"U": 1e-9}}
    tutorials.chip(tmp_path, "t/a", r)
    assert seen == [d] and r["chip_grade"] == "PASS" and r["chip"]["U"] == pytest.approx(5e-4)
    assert r["chip_moved"]["U"] == pytest.approx(0.5) and r["chip_run"]["start"] == "tight"
    (out / "0/U").write_text(_vol("vector", "(1 0 0)"))       # a chip that did nothing
    tutorials.chip(tmp_path, "t/a", r)
    assert r["chip_grade"] == "FAIL"
    tutorials.chip(tmp_path, "t/a", r, edit=("system/fvSchemes", "limitedLinear 1", "upwind"))
    arm = tmp_path / "chipt/t/a/arm"
    assert seen[-1] == arm and "upwind" in (arm / "system/fvSchemes").read_text() and not (arm / "10").exists()
    assert "limitedLinear" in (d / "system/fvSchemes").read_text() and r["chip_arm_grade"] == "FAIL"
    assert tutorials.chip(tmp_path, "t/b", {})["chip_grade"].startswith("NO-TIGHT-COPY")


def test_a_one_step_leg_is_graded_against_the_float64_solver_at_one_step(tmp_path, monkeypatch):
    """T25: a leg that saturates in STEPS steps runs one step on the chip and is graded against the float64
    solver at one step (OpenFOAM wrote STEPS only), under its own keys; the STEPS leg's record is left alone."""
    d = tmp_path / "tight/t/a"
    for t, u in (("0", 1.0), ("10", 2.0)):
        (d / t).mkdir(parents=True)
        (d / t / "U").write_text(_vol("vector", f"({u} 0 0)"))
        (d / t / "p").write_text(_vol("scalar", "1"))
    np.savez(d / "ours.npz", U=np.array([[2.0, 0, 0]]), p=np.array([1.0]))
    out = tmp_path / "dev"
    (out / "0").mkdir(parents=True)
    (out / "0/U").write_text(_vol("vector", "(1.2 0 0)"))
    (out / "0/p").write_text(_vol("scalar", "1"))
    steps = []
    monkeypatch.setattr(tutorials, "_device", lambda case, o, n, *a: steps.append(n) or (
        {"written": str(out / "0"), "aiclk": [{"min": 1350, "max": 1350}]}, None))
    monkeypatch.setattr(tutorials, "solve", lambda case, npz, steps, converge: np.savez(
        npz, U=np.array([1.2 if converge else 9.0, 0, 0]), p=np.array(1.0)))     # the shapes a uniform field reads as
    r = {"vs_openfoam": {"U": 1e-9}, "self": {"U": 1e-9}, "chip_grade": "FAIL"}
    tutorials.chip(tmp_path, "t/a", r, steps=1)
    assert steps == [1] and r["chip1_grade"] == "PASS" and r["chip1"]["U"] == 0.0 and r["chip_grade"] == "FAIL"
    assert r["chip1_run"]["steps"] == 1 and r["chip1_moved"]["U"] == pytest.approx(0.2 / 1.2)
    assert tutorials.passes({"grade": "PASS", **r})
    (out / "0/U").write_text(_vol("vector", "(1 0 0)"))       # a chip that did nothing fails the one-step bar too
    tutorials.chip(tmp_path, "t/a", r, steps=1)
    assert r["chip1_grade"] == "FAIL" and not tutorials.passes({"grade": "PASS", **r})

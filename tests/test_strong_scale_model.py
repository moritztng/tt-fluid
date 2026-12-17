"""bench/strong_scale_model.py recovers known costs from synthetic mesh runs and projects them to larger k."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import strong_scale_model as ssm   # noqa: E402

TRUE = dict(comp=(2.0, 4e-5), red=(1.5, 0.75), halo=(0.4, 0.01))   # seconds per run


def plan(R, C, cells=8_660_000, rows=(200, 300)):   # (horizontal, vertical) halo rows
    K = R * C
    cross = {}
    for k in range(K):
        r, c = divmod(k, C)
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            if 0 <= r + dr < R and 0 <= c + dc < C:
                cross[f"{(r + dr) * C + c + dc}->{k}"] = rows[dr != 0]
    return dict(K=K, mesh=[R, C], cells_per_chip=[cells // K] * K, cross_pairs=cross)


def run(R, C):
    p = plan(R, C)
    g = ssm.geometry(p)
    comp = TRUE["comp"][0] + TRUE["comp"][1] * g["cmax"]
    red = TRUE["red"][0] + TRUE["red"][1] * g["diam"]
    halo = TRUE["halo"][0] * g["nnb"] + TRUE["halo"][1] * g["vmax"]
    other = 3.0
    ph = dict(mom=dict(brisc=dict(max=comp + red + halo), red=dict(med=red), halo=dict(med=halo)))
    return dict(K=p["K"], plan=p, phase=ph, ms_device=[(comp + red + halo + other) * 1e3])


def test_geometry_counts_hops_neighbours_and_halo_rows():
    g = ssm.geometry(plan(4, 8))
    assert (g["K"], g["diam"], g["nnb"], g["vmax"], g["cmax"]) == (32, 10, 4, 1000, 8_660_000 // 32)


def test_fit_recovers_costs_and_projects_to_k32():
    meas = [(ssm.geometry(r["plan"]), ssm.costs(r)) for r in (run(1, 2), run(2, 2), run(2, 4))]
    model = ssm.fit(meas)
    want = run(4, 8)
    got = ssm.predict(model, ssm.geometry(want["plan"]))
    assert abs(got["device"] - want["ms_device"][0] / 1e3) < 1e-6


def test_single_run_scales_by_geometry_ratio():
    g2, c2 = ssm.geometry(run(1, 2)["plan"]), ssm.costs(run(1, 2))
    model = ssm.fit([(g2, c2)])
    g4 = ssm.geometry(plan(2, 2))
    got = ssm.predict(model, g4)
    assert abs(got["comp"] - c2["comp"] * g4["cmax"] / g2["cmax"]) < 1e-9
    assert abs(got["red"] - c2["red"] * g4["diam"] / g2["diam"]) < 1e-9


def test_cli_reads_jsonl_and_preflight_log(tmp_path):
    for name, (R, C) in (("k2", (1, 2)), ("k4", (2, 2))):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(run(R, C)) + "\n")
    (tmp_path / "pre.log").write_text("noise\nplan " + json.dumps(plan(4, 4)) + "\npreflight ok\n")
    out = tmp_path / "t.json"
    subprocess.run([sys.executable, str(ROOT / "bench/strong_scale_model.py"), "--meas", str(tmp_path / "k2.jsonl"),
                    str(tmp_path / "k4.jsonl"), "--plan", str(tmp_path / "pre.log"), "--json", str(out)], check=True)
    rows = json.loads(out.read_text())["rows"]
    assert {r["K"] for r in rows} == {2, 4, 16}

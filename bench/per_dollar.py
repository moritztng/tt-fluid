"""Cost per case of HPC_motorbike Small (8.66 M cells, k-omega SST, 800 SIMPLE iterations) on each system, from the raw
run data in results/ and the list prices below. Prints a markdown table; `--json` writes the same numbers.

    python3 bench/per_dollar.py [--results results] [--json out.json]

Method (the same formula for every system):

    $/h    = capex / (3 years x 8760 h) + wall kW x PUE 1.3 x $0.15/kWh
    $/case = s/case x $/h / 3600 / cases the box runs at once

s/case is the wall time of a batch that fills the box (8 cases, one per GPU, on 8 GPUs; one case per p300c board on a
QuietBox 2; 16 cases, one per pair of chips, on a Blackhole Galaxy), taken from the slowest member. The current program
has run on one board of the QuietBox 2 only, and that one case is charged the whole box. The packed GPU rows run k cases at once on each GPU under NVIDIA MPS: one
H100 was measured with k cases (results/nvidia/h100-packed, bench/nvidia/pack_plan.sh) and the box is taken as 8 such
GPUs, so their batch is 8 x k cases in the measured batch wall. GPU wall power is the measured mean board power while the GPUs were busy,
divided by a 0.94 power supply efficiency, plus 0.15 kW of host per GPU. The QuietBox 2 is charged its full 1.3 kW
rating and the Galaxy the top of its rated 8-10 kW average, not measurements. NVIDIA gets the cheapest documented price for each system; see docs/performance.md.
"""
import argparse
import glob
import json
import re
from pathlib import Path

PUE, USD_KWH, HOURS = 1.3, 0.15, 3 * 8760
PSU, GPU_HOST_KW = 0.94, 0.15
H100_CAPEX, H100_PRICE = 247_500, "Pro Disk Network, Supermicro SYS-821GE-TNHR (new, cheapest documented), 2026-12-17"
GALAXY_CAPEX, GALAXY_HOST_CAPEX = 160_000, 25_947  # host: HPE DL345 Gen11, the EPYC 9354P class the Galaxy ran with


def tco_h(capex, kw):
    return capex / HOURS + kw * PUE * USD_KWH


def makespan(plan, tag):
    m = re.findall(rf"\] {tag} makespan ([\d.]+) s", Path(plan).read_text())
    return float(m[-1])


def cell(tsv, tag):
    """Batch wall of one pack_plan.sh cell: first launch to last exit of its cases."""
    return float(re.search(rf"^CELL {tag} ([\d.]+) ", Path(tsv).read_text(), re.M).group(1))


def mean(xs):
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs)


def cell_wall(tsv, tag):
    """Batch wall of one bench/gpu/run_server.sh cell: first launch to last exit of its cases."""
    return float(re.search(rf"^CELL {tag} wall=([\d.]+) ", Path(tsv).read_text(), re.M).group(1))


def busy_board_kw(pattern):
    """Mean nvidia-smi board power over the samples with nonzero utilisation, all files matched."""
    w = []
    for f in glob.glob(pattern):
        for line in open(f):
            p = [x.strip() for x in line.split(",")]
            if int(next(x for x in p if x.endswith("%")).rstrip(" %")) > 0:
                w.append(float(next(x for x in p if x.endswith(" W"))[:-2]))
    return sum(w) / len(w) / 1e3


def process_wall(log):
    return float(re.search(r"process wall ([\d.]+) s", Path(log).read_text()).group(1))


def batch_wall(d, tags):
    """Mean batch wall of the Galaxy batches `tags`: first launch to last exit, as their driver logged each."""
    w = [float(re.search(rf"batch {t} done: \d+ cases, batch wall ([\d.]+) s", (d / f"{t}.status").read_text()).group(1))
         for t in tags]
    return sum(w) / len(w)


def galaxy_batches(d):
    """Mean batch wall of the three k2main batches of the Galaxy motorbike run (`k2main.status`)."""
    w = [float(x) for x in re.findall(r"batch wall=([\d.]+)s", (d / "k2main.status").read_text())]
    assert len(w) == 3, w
    return sum(w) / len(w)


def systems(r):
    r = Path(r)
    h100_kw = busy_board_kw(str(r / "nvidia/dgx-h100/A_SPDP_g*/gpu.csv"))
    b200_kw = busy_board_kw(str(r / "nvidia/b200/A_SPDP_g0/gpu.csv"))
    qb = r / "tenstorrent/quietbox2-p300x4"
    pk = r / "nvidia/h100-packed"
    br = r / "nvidia/h100-brae"
    sv = r / "nvidia/rtx-pro-6000-server"
    st = r / "nvidia/rtx-pro-6000-tuned"
    hs = r / "nvidia/h100-server"

    def packed(k, tag, what="", root=pk, solver=""):
        kw = busy_board_kw(str(root / f"gpu_{tag}.csv"))
        prefix = f"{solver}, " if solver else ""
        return dict(name=f"8x H100 SXM (HGX), {prefix}{k} cases per GPU{what}", capex=H100_CAPEX,
                    kw=8 * (kw / PSU + GPU_HOST_KW), cases=8 * k, s_batch=cell(root / "cells.tsv", tag), board_kw=kw,
                    how=f"derived: {k} cases at once on one H100 under MPS measured, 8 GPUs assumed to do the same",
                    price=H100_PRICE)

    return [
        dict(name="Tenstorrent QuietBox 2 (2x p300c, glx7c build, no write)", capex=9_999, kw=1.30, cases=1,
             s_batch=sum(process_wall(qb / f"qb2a_{h}_A.log") for h in ("H1", "H2")) / 2,
             how="measured: one case on one board, the other board idle, whole box charged, mean of 2 runs",
             price="Tenstorrent store, host included"),
        dict(name="Tenstorrent Blackhole Galaxy (32 Blackhole chips)", capex=160_000, kw=10.0, cases=16,
             s_batch=galaxy_batches(r / "tenstorrent/galaxy-blackhole"),
             how="measured: 16 cases at once, one per pair of chips, first launch to last exit, mean of 3 batches",
             price="Tenstorrent list price (starting at)"),
        dict(name="Tenstorrent Blackhole Galaxy (32 Blackhole chips), with final write", capex=160_000, kw=10.0, cases=16,
             s_batch=float(re.findall(r"batch wall=([\d.]+)s", (r / "tenstorrent/galaxy-blackhole/k2main_write.status").read_text())[-1]),
             how="measured: 16 cases at once with real-disk --write of the final ASCII fields (28.2 GB), first launch to last exit "
                 "(8.01 kW measured at the supply would give $0.0612)",
             price="Tenstorrent list price (starting at)"),
        dict(name="Tenstorrent QuietBox 2, v0.1.0 program", capex=9_999, kw=1.30, cases=2,
             s_batch=max(process_wall(qb / "vq3_A.log"), process_wall(qb / "vq3_B.log")),
             how="measured: one case per board, both boards at once, slower board's process wall",
             price="Tenstorrent store, host included"),
        dict(name="8x H100 SXM (HGX)", capex=H100_CAPEX, kw=8 * (h100_kw / PSU + GPU_HOST_KW), cases=8,
             s_batch=makespan(r / "nvidia/dgx-h100/plan.out", "A SPDP"), board_kw=h100_kw,
             how="measured: 8 cases, one per GPU, SPUMA SPDP, makespan", price=H100_PRICE),
        packed(2, "P_mps_k2"), packed(4, "P_mps_k4"), packed(8, "P_mps_k8"),
        packed(8, "P_mps_k8_richardson", ", Richardson smoother"),
        packed(3, "B_mps_k3_bin", root=br, solver="brae"),
        dict(name="8x RTX PRO 6000 Server Edition, brae, 3 cases per GPU", capex=163_909.60,
             kw=8 * (busy_board_kw(str(sv / "gpu_T_brae_mps_k3_cold_r*.csv")) / PSU + GPU_HOST_KW), cases=24,
             s_batch=mean(cell_wall(sv / "cells.tsv", f"T_brae_mps_k3_cold_r{i}") for i in (1, 2, 3)),
             board_kw=busy_board_kw(str(sv / "gpu_T_brae_mps_k3_cold_r*.csv")),
             how="measured: one full server, 24 cases at once (3 per GPU under MPS), first launch to last exit, mean of 3 batches",
             price="UpStation, Octoserver 4U-E10G-GENOAX2 (2x EPYC 9654, 768 GB, 8x RTX PRO 6000 SE), 2026-12-17"),
        dict(name="8x RTX PRO 6000 Server Edition, brae, 3 cases per GPU, tuned fvSolution", capex=163_909.60,
             kw=8 * (busy_board_kw(str(st / "gpu_T_brae_tuned_mps_k3_cold_r1.csv")) / PSU + GPU_HOST_KW), cases=24,
             s_batch=cell_wall(st / "cells.tsv", "T_brae_tuned_mps_k3_cold_r1"),
             board_kw=busy_board_kw(str(st / "gpu_T_brae_tuned_mps_k3_cold_r1.csv")),
             how="derived: 3 cases at once on one RTX PRO 6000 SE under MPS with fvSolution.spuma.mbs, 8 GPUs assumed to do the same (same-box shipped control took 919.3 s, 1.0045x; loops tied at 835 s)",
             price="UpStation, Octoserver 4U-E10G-GENOAX2 (2x EPYC 9654, 768 GB, 8x RTX PRO 6000 SE), 2026-12-17"),
        dict(name="8x H100 SXM (HGX), brae, 3 cases per GPU, measured server", capex=H100_CAPEX,
             kw=8 * (busy_board_kw(str(hs / "gpu_T_brae_mps_k3_cold_r[12].csv")) / PSU + GPU_HOST_KW), cases=24,
             s_batch=mean(cell_wall(hs / "cells.tsv", f"T_brae_mps_k3_cold_r{i}") for i in (1, 2)),
             board_kw=busy_board_kw(str(hs / "gpu_T_brae_mps_k3_cold_r[12].csv")),
             how="measured: one full server, 24 cases at once (3 per GPU under MPS), first launch to last exit, mean of "
                 "the 2 complete batches (the third was cut by the session deadline at 581-654 of 800 iterations)",
             price=H100_PRICE),
        dict(name="2x EPYC 9654 server (192 cores), OpenFOAM v2412 fp64", capex=25_799.99, kw=0.87, cases=1,
             s_batch=mean(re.findall(r"^CELL \S+ case=mbs_gamg cases=1 ranks=192 .* rc=0 .*loop_makespan_s=([\d.]+)",
                                     (r / "openfoam/motorbike-small-epyc9654x2/cells.out").read_text(), re.M)),
             how="measured: one case on all 192 cores, scotch, pinned, p on GAMG, first iteration to End, mean of 3 runs; "
                 "power not measured (2x 360 W TDP plus 0.15 kW platform)",
             price="Marigold Systems, Dell PowerEdge R7625 (2x EPYC 9654, 1 TB), 2026-12-17"),
        dict(name="8x B200 (HGX)", capex=384_228, kw=8 * (b200_kw / PSU + GPU_HOST_KW), cases=8,
             s_batch=makespan(r / "nvidia/b200/plan.out", "A SPDP"), board_kw=b200_kw,
             how="derived: one case on one B200 measured, 8 GPUs assumed to run 8 such cases in the same time",
             price="cheapest documented HGX B200 listing"),
    ]


def headline(r):
    """The README headline: Galaxy (host included) against the fastest GPU setup measured, brae ef66d0f with the tuned
    fvSolution.spuma.mbs, 3 cases per H100 under MPS (cell AB4), one H100 scaled to 8. Two bases, each the same on both sides:
    solver time (the 800 iterations only: Galaxy device time, brae's own ClockTime) and process wall (each side
    reads or loads its case and writes the final fields; the Galaxy loads a cached pre-lowered image)."""
    r = Path(r)
    gx, ab = r / "tenstorrent/galaxy-blackhole", r / "nvidia/h100-ab-brae"
    g_loop = float(re.search(r"^k2main_all48: .* max=([\d.]+)s", (gx / "k2main_timing_lowering.status").read_text(), re.M).group(1))
    g_wall = float(re.findall(r"batch wall=([\d.]+)s", (gx / "k2main_write.status").read_text())[-1])
    tag = "AB4_ef66d0f_mps_k3_cold"  # fastest brae cell measured, tuned dictionary, md5 recorded in every case dir
    line = re.search(rf"^CELL {tag} .*", (ab / "cells.tsv").read_text(), re.M).group(0)
    b_loop = max(float(x) for x in re.search(r"loop=([\d,]+)", line).group(1).split(","))
    b_wall = cell_wall(ab / "cells.tsv", tag)
    b_kw = 8 * (busy_board_kw(str(ab / f"gpu_{tag}.csv")) / PSU + GPU_HOST_KW)
    glx = dict(name="Tenstorrent Blackhole Galaxy (32 chips) with its host", capex=GALAXY_CAPEX + GALAXY_HOST_CAPEX, kw=10.0, cases=16)
    gpu = dict(name="8x H100 SXM, brae, tuned fvSolution, 3 cases per GPU (one H100 scaled to 8)", capex=H100_CAPEX, kw=b_kw, cases=24)
    out = []
    for basis, gs, bs in (("solver time", g_loop, b_loop), ("process wall with final write", g_wall, b_wall)):
        for sysd, sec in ((glx, gs), (gpu, bs)):
            usd_h = tco_h(sysd["capex"], sysd["kw"])
            out.append(dict(sysd, basis=basis, s_batch=sec, usd_h=usd_h, cases_h=sysd["cases"] * 3600 / sec,
                            usd_case=sec / 3600 * usd_h / sysd["cases"]))
        g, b = out[-2], out[-1]
        g["galaxy_per_usd"], g["galaxy_throughput"] = b["usd_case"] / g["usd_case"], g["cases_h"] / b["cases_h"]
    return out


QB2_CAPEX, QB2_KW = 9_999, 1.30            # Tenstorrent store, host included, 2026-10-16; full system rating charged
EPYC_CAPEX, EPYC_KW = 25_799.99, 0.87      # Dell PowerEdge R7625 2x EPYC 9654; 2x 360 W TDP + 0.15 kW platform (rated)


def cpu_headline(r):
    """The README headline: a QuietBox 2 against a 2x EPYC 9654 server running OpenFOAM v2412 fp64 on all 192 cores.
    800 iterations from the same potentialFoam field to the final fields on disk (CPU binary per rank, Tenstorrent
    binary). Tenstorrent: process wall from the lowered image, so loading it counts. CPU: first iteration to `End`, so
    its mesh read and set-up are free; our MPI launch costs it about 92 s whatever the mesh (a 1 M-cell cavity takes
    88 to 96 s of process wall for a 0.4 s loop), which a well-configured cluster would not pay.
    QuietBox 2: one case on board A, the whole box charged to it; if both boards ran at once, that row is added.
    Until it is measured, a projected row assumes board B runs a second case in the same wall as board A: on the Galaxy,
    16 such pairs at once each spend 318 to 321 s on the device against 317.8 s for one pair alone on the QuietBox 2
    (k2main_timing_lowering.status). Host work for two cases at once (image load, binary write) is not measured."""
    r = Path(r)
    q = r / "tenstorrent/quietbox2-p300x4/matched"
    cpu_log = (r / "openfoam/motorbike-small-epyc9654x2/cells.out").read_text()
    c_wall = mean(re.findall(r"^CELL \S+ case=mbs_gamg cases=1 ranks=192 .* rc=0 .*loop_makespan_s=([\d.]+)", cpu_log, re.M))
    lower = float(re.search(r"cold_lowering_wall_s=([\d.]+)", (q / "lower_k2.wall").read_text()).group(1))
    out = [dict(name="2x EPYC 9654 server (192 cores), OpenFOAM v2412 fp64", capex=EPYC_CAPEX, kw=EPYC_KW, cases=1,
                s_batch=c_wall, prep_s=80.0, prep="decomposePar np=192, scotch (epyc_baseline.log)")]
    for tag, cases in (("qb2A_flx4", 1), ("qb2AB_write", 2)):
        st = q / tag / "status.log"
        if st.is_file():
            walls = [float(w) for w in re.findall(r"REP r\d+ rc=0 wall=([\d.]+)s", st.read_text())]
        else:
            reps = sorted(glob.glob(str(q / tag / "r*/summary.txt")))
            if not reps:
                continue
            walls = [max(float(w) for w in re.findall(r"group \S+ rc=0 wall=([\d.]+)s", open(f).read())) for f in reps]
        if not walls:
            continue
        out.append(dict(name=f"QuietBox 2 (2x p300c), {cases} case{'s' * (cases > 1)} at once", capex=QB2_CAPEX, kw=QB2_KW,
                        cases=cases, s_batch=mean(walls), runs=walls, prep_s=lower, prep="k=2 lowering on the host, cached"))
    gx = r / "tenstorrent/galaxy-blackhole"
    out.append(dict(name="Tenstorrent Blackhole Galaxy (32 chips) with its host, 16 cases at once",
                    capex=GALAXY_CAPEX + GALAXY_HOST_CAPEX, kw=10.0, cases=16, prep="k=2 lowering on its host",
                    s_batch=float(re.findall(r"batch wall=([\d.]+)s", (gx / "k2main_write.status").read_text())[-1]),
                    prep_s=float(re.search(r"^lower_k2: +cli_wall_s=([\d.]+)s", (gx / "k2main_timing_lowering.status").read_text(), re.M).group(1))))
    if not any(s["name"].startswith("QuietBox 2 (2x p300c), 2") for s in out):   # both boards not measured yet: project board B from board A
        a = out[1]
        out.insert(2, dict(a, name="QuietBox 2 (2x p300c), 2 cases at once, PROJECTED from one board", cases=2, projected=True))
    for s in out:
        s["usd_h"] = tco_h(s["capex"], s["kw"])
        s["cases_h"] = 3600 * s["cases"] / s["s_batch"]
        s["cases_h_vs_cpu"] = s["cases_h"] / (3600 / c_wall)
        s["usd_case"] = s["s_batch"] / 3600 * s["usd_h"] / s["cases"]
        s["speed_vs_cpu"] = c_wall / s["s_batch"]
        s["cost_vs_cpu"] = out[0]["usd_case"] / s["usd_case"]
    for s in out:   # a first run on a new mesh also pays the one-time preparation (lowering / decomposePar)
        if s.get("projected"):
            continue    # two lowerings at once on the host are not measured
        s["first_s"] = s["prep_s"] + s["s_batch"]
        s["usd_first"] = s["first_s"] / 3600 * s["usd_h"] / s["cases"]
        s["speed_first_vs_cpu"] = out[0]["first_s"] / s["first_s"]
        s["cost_first_vs_cpu"] = out[0]["usd_first"] / s["usd_first"]
    return out


def pitzdaily(r):
    """The simpleFoam/pitzDaily tutorial (k-epsilon, 12,225 cells, run to its own residualControl stop): a CPU server
    with one serial OpenFOAM case per hardware thread against a Galaxy with 20 cases on every chip."""
    r = Path(r)
    cpu = [(int(n), float(w)) for n, w in re.findall(r"^CELL v=lean N=(\d+) rep=\d+ .*makespan_s=([\d.]+)",
                                                     (r / "openfoam/pitzdaily-cpu/cpu_quiet.out").read_text(), re.M)]
    n, w = min(cpu, key=lambda c: c[1] / c[0])      # the CPU at its best: the fastest batch of the better packing
    st = (r / "tenstorrent/galaxy-pitzdaily/batch.status").read_text()
    b = [(int(c), float(x)) for c, x in re.findall(r"batch \d+: 32 of 32 rc 0, (\d+) cases, wall ([\d.]+) s", st)]
    return [
        dict(name="1x EPYC 9355P server (32 cores), OpenFOAM v2412 fp64", capex=10_019.85, kw=0.35, cases=n, s_batch=w,
             how=f"measured on an EPYC 9354P: {n} serial cases at once, one per pinned hardware thread, fastest of 5",
             price="CDW, HPE DL325 Gen11 P94953-005 plus a 1 TB NVMe"),
        dict(name="Tenstorrent Blackhole Galaxy (32 Blackhole chips)", capex=160_000, kw=10.0, cases=b[0][0],
             s_batch=sum(x for _, x in b) / len(b),
             how=f"measured: {b[0][0] // 32} cases on every chip, first launch to last exit, mean of {len(b)} batches",
             price="Tenstorrent list price (starting at)"),
    ]


GALAXY = dict(name="Tenstorrent Blackhole Galaxy (32 Blackhole chips)", capex=160_000, kw=10.0)
EPYC = dict(name="1x EPYC 9355P server (32 cores), OpenFOAM v2412 fp64", capex=10_019.85, kw=0.35)


def cpu_best(out, names):
    """The CPU server at its best on one case: bench/cpu/bench.sh times K copies at once with R ranks each, several
    (K, R) and up to three runs of each. `names` are the copies of the case that count (the directory as published,
    and one with another pressure solver where that is cheaper on a CPU). Returns (name, K, R, s) of the packing with
    the lowest time per case, fastest run."""
    c = [(n, int(k), int(r), float(w)) for n, k, r, w in re.findall(
        r"^CELL \S+ case=(\S+) cases=(\d+) ranks=(\d+) .* rc=0 .*loop_makespan_s=([\d.]+)", Path(out).read_text(), re.M)
         if n in names]
    return min(c, key=lambda x: x[3] / x[1])


def cpu_server(r):
    """Cases of 1 M to 8.7 M cells on a quiet CPU server against a Galaxy: (case, CPU row, Galaxy row) each. Both
    sides are the time of the solver loop for the same number of steps, without mesh read or lowering."""
    r = Path(r)
    tt, of = r / "tenstorrent", r / "openfoam"

    def grade(f):       # slowest run of a filled-box batch, s
        return float(re.search(r"^ms_device min \S+ median \S+ max ([\d.]+)", (tt / f).read_text(), re.M).group(1)) / 1e3

    def runs(pattern, key):
        return [x for f in glob.glob(str(tt / pattern)) for x in json.loads(Path(f).read_text().splitlines()[-1])[key]]

    cells = [
        ("icoFoam, HPC cavity3D 1M, 15 time steps", "cavity3d-1m-cpu", {"cav1M": ""}, 32, grade("transient/batch1M/batch1M.grade"),
         "measured: 32 cases at once, one per chip, slowest of 192 runs"),
        ("icoFoam, HPC cavity3D 8M, 15 time steps", "cavity3d-8m-cpu", {"cav8M": ""}, 8, grade("transient/batch8M/batch8M.grade"),
         "measured: 8 cases at once, four chips each, slowest of 48 runs"),
        ("interFoam, damBreak at 1.0 M cells, 600 time steps", "dambreak-1m-cpu", {"db1m": ""}, 32,
         max(runs("galaxy-dambreak/b*_c*.jsonl", "walls")), "measured: 32 cases at once, one per chip, slowest of 192 runs"),
        ("rhoSimpleFoam, aerofoilNACA0012 at 1.0 M cells, 100 iterations", "naca0012-1m-cpu",
         {"naca": "", "nacaP": "; p on DIC-PCG, which takes half the time of the tutorial's GAMG on this mesh"}, 32,
         max(runs("galaxy-naca0012-1m/b*_c*.jsonl", "ms_device")) / 1e3,
         "measured: 32 cases at once, one per chip, slowest of 96 runs (3 batches)"),
        ("buoyantSimpleFoam, buoyantCavity at 1.0 M cells, 100 iterations", "buoyantcavity-1m-cpu",
         {"cavityG": "", "cavityP": "; p_rgh on DIC-PCG"}, 32,
         max(runs("galaxy-buoyantcavity-1m/b*_c*.jsonl", "ms_device")) / 1e3,
         "measured: 32 cases at once, one per chip, slowest of 96 runs (3 batches)"),
        ("simpleFoam, HPC_motorbike Small, 800 iterations from potentialFoam", "motorbike-small-cpu",
         {"smallG": "; p on GAMG, which takes 0.72x the time of the case's PCG on 100 iterations"}, 16,
         galaxy_batches(tt / "galaxy-blackhole"),
         "measured: 16 cases at once, one per pair of chips, first launch to last exit, "
         "loading one pre-lowered image (lowering excluded), mean of 3 batches"),
    ]
    out = []
    for case, d, names, n, s, how in cells:
        name, k, ranks, w = cpu_best(of / d / "cells.out", names)
        out.append((case,
                    dict(EPYC, cases=k, s_batch=w, how=f"measured on a quiet EPYC 9354P: {k} case{'s' * (k > 1)}{' at once' * (k > 1)} "
                         f"on {ranks} rank{'s' * (ranks > 1)}{' each' * (k > 1)}, every rank on its own core, fastest run{names[name]}"),
                    dict(GALAXY, cases=n, s_batch=s, how=how)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = systems(a.results)
    for s in rows:
        s["usd_h"] = tco_h(s["capex"], s["kw"])
        s["s_case"] = s["s_batch"] / s["cases"]
        s["usd_case"] = s["s_batch"] / 3600 * s["usd_h"] / s["cases"]
    qb, glx = rows[0]["usd_case"], rows[1]["usd_case"]
    print("| system | capex $ | wall kW | $/h | cases at once | batch wall s | s/case | $/case | QuietBox 2 per $ advantage "
          "| Galaxy per $ advantage | how |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in rows:
        s["tt_advantage"], s["galaxy_advantage"] = s["usd_case"] / qb, s["usd_case"] / glx
        print(f"| {s['name']} | {s['capex']:,.0f} | {s['kw']:.2f} | {s['usd_h']:.3f} | {s['cases']} | {s['s_batch']:.1f} | "
              f"{s['s_case']:.1f} | {s['usd_case']:.4f} | {s['tt_advantage']:.2f}x | {s['galaxy_advantage']:.2f}x | {s['how']} |")
    small = pitzdaily(a.results)
    for s in small:
        s["usd_h"] = tco_h(s["capex"], s["kw"])
        s["s_case"] = s["s_batch"] / s["cases"]
        s["usd_case"] = s["s_batch"] / 3600 * s["usd_h"] / s["cases"]
    print("\nsimpleFoam/pitzDaily (k-epsilon, 12,225 cells)\n")
    print("| system | capex $ | wall kW | $/h | cases at once | batch wall s | s/case | $/case | Galaxy per $ advantage | how |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in small:
        s["galaxy_advantage"] = s["usd_case"] / small[1]["usd_case"]
        print(f"| {s['name']} | {s['capex']:,.0f} | {s['kw']:.2f} | {s['usd_h']:.3f} | {s['cases']} | {s['s_batch']:.2f} | "
              f"{s['s_case']:.4f} | {s['usd_case']:.7f} | {s['galaxy_advantage']:.2f}x | {s['how']} |")
    big = cpu_server(a.results)
    print("\nAgainst a CPU server (1 M to 8.7 M cells)\n")
    print("| case | system | $/h | cases at once | solver time s | s/case | $/case | Galaxy per $ advantage | how |")
    print("|---|---|---|---|---|---|---|---|---|")
    for case, *pair in big:
        for s in pair:
            s["case"], s["usd_h"], s["s_case"] = case, tco_h(s["capex"], s["kw"]), s["s_batch"] / s["cases"]
            s["usd_case"] = s["s_case"] / 3600 * s["usd_h"]
        for s in pair:
            s["galaxy_advantage"] = s["usd_case"] / pair[1]["usd_case"]
            print(f"| {case} | {s['name']} | {s['usd_h']:.3f} | {s['cases']} | {s['s_batch']:.2f} | {s['s_case']:.4f} | "
                  f"{s['usd_case']:.6f} | {s['galaxy_advantage']:.2f}x | {s['how']} |")
    head = headline(a.results)
    print("\nHeadline: Galaxy with its host against the best GPU setup measured\n")
    print("| basis | system | capex $ | wall kW | $/h | cases at once | batch s | cases/h | $/case | Galaxy per $ | Galaxy throughput |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in head:
        per, tput = (f"{s['galaxy_per_usd']:.2f}x", f"{s['galaxy_throughput']:.2f}x") if "galaxy_per_usd" in s else ("", "")
        print(f"| {s['basis']} | {s['name']} | {s['capex']:,.0f} | {s['kw']:.2f} | {s['usd_h']:.3f} | {s['cases']} | "
              f"{s['s_batch']:.1f} | {s['cases_h']:.1f} | {s['usd_case']:.4f} | {per} | {tput} |")
    cpu = cpu_headline(a.results)
    print("\nHeadline: QuietBox 2 against a 192-core CPU server, prepared case to final fields on disk\n")
    print("| system | capex $ | wall kW | $/h | cases at once | wall s | cases/h | $/case | cases/h vs CPU | cost advantage | one-time prep s | first run s | first-run speed | first-run cost advantage |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in cpu:
        first = (f"{s['first_s']:.1f} | {s['speed_first_vs_cpu']:.2f}x | {s['cost_first_vs_cpu']:.2f}x" if "first_s" in s
                 else "not projected | | ")
        print(f"| {s['name']} | {s['capex']:,.0f} | {s['kw']:.2f} | {s['usd_h']:.3f} | {s['cases']} | {s['s_batch']:.1f} | "
              f"{s['cases_h']:.2f} | {s['usd_case']:.4f} | {s['cases_h_vs_cpu']:.2f}x | {s['cost_vs_cpu']:.2f}x | "
              f"{s['prep_s']:.0f} ({s['prep']}) | {first} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows + small + [s for _, *pair in big for s in pair] + head + cpu, indent=1) + "\n")


if __name__ == "__main__":
    main()

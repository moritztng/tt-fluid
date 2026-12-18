"""Draw docs/figures/headline.svg from the raw data: cost per case (bench/per_dollar.py) and the drag coefficient of
every run against OpenFOAM fp64 over iterations 201-800 (bench/cdgrade.py, docs/accuracy.md section 3).

    python3 docs/figures/make_figures.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import cdgrade  # noqa: E402
import per_dollar  # noqa: E402

R = ROOT / "results"
HI = 800
TT = [[f"galaxy-blackhole/{f.name}:0"] for f in sorted((R / "tenstorrent/galaxy-blackhole").glob("k2main_*.hist.json"))]


def data():
    rows = per_dollar.systems(R)
    for s in rows:
        s["usd_h"] = per_dollar.tco_h(s["capex"], s["kw"])
        s["usd_case"] = s["s_batch"] / 3600 * s["usd_h"] / s["cases"]
    ref = cdgrade.series(cdgrade.REF)

    def cd(*legs):
        run = cdgrade.series([str(R / leg) for leg in legs])
        return cdgrade.grade(run, ref, hi=min(HI, max(run)))["Cd"]

    h100 = [cd(f"nvidia/dgx-h100/A_SPDP_g{g}/coefficient.dat") for g in range(8)]
    return rows, dict(band=h100[0]["band"], tt=[cd(*(f"tenstorrent/{leg}" for leg in run))["diff"] for run in TT],
                      h100=[c["diff"] for c in h100], b200=cd("nvidia/b200/A_SPDP_g0/coefficient.dat")["diff"],
                      brae_h100=[cd("nvidia/h100-brae/B_mps_k3_bin_c0/coefficient.dat")["diff"]],
                      brae_pro=[cd(f"nvidia/rtx-pro-6000-tuned/T_brae_tuned_mps_k3_cold_r1_c{c}/coefficient.dat")["diff"]
                                for c in (0,)])


STYLE = """<style>
  .s { --bg:#fcfcfb; --t1:#0b0b0b; --t2:#52514e; --t3:#8a8984; --grid:#e4e3df; --band:#ecebe7; --c1:#2a78d6; --c2:#eb6834; }
  @media (prefers-color-scheme: dark) {
    .s { --bg:#1a1a19; --t1:#f0efec; --t2:#c3c2b7; --t3:#8f8e88; --grid:#33332f; --band:#2a2a27; --c1:#3987e5; --c2:#d95926; }
  }
  .s text { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; fill: var(--t1); }
  .h { font-size: 15px; font-weight: 600; } .sub { font-size: 12px; fill: var(--t2) !important; }
  .l { font-size: 12px; } .v { font-size: 12px; font-weight: 600; } .ax { font-size: 11px; fill: var(--t3) !important; }
</style>"""


def bar_path(x0, y, w, h, r=4):
    """Horizontal bar from the baseline x0, square at the baseline, 4px rounded at the data end."""
    r = min(r, w, h / 2)
    return (f"M{x0:.1f},{y:.1f} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y:.1f} {x0 + w:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x0 + w:.1f},{y + h:.1f} {x0 + w - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def svg(rows, cd):
    # left: $/case, one bar per system named here (per_dollar.py prices more rows than the figure shows)
    names = {"Tenstorrent Blackhole Galaxy (32 Blackhole chips)": "Blackhole Galaxy (write=none)",
             "Tenstorrent Blackhole Galaxy (32 Blackhole chips), with final write": "Blackhole Galaxy (with final write)",
             "Tenstorrent QuietBox 2 (2x p300c, 4 Blackhole chips)": "QuietBox 2 (1 of 2 boards used)",
             "8x H100 SXM (HGX), brae, 3 cases per GPU": "8x H100 brae, tuned (derived)",
             "8x H100 SXM (HGX), brae, 3 cases per GPU, measured server": "8x H100 brae, shipped (measured)",
             "8x RTX PRO 6000 Server Edition, brae, 3 cases per GPU": "8x RTX PRO 6000 brae (measured)",
             "8x H100 SXM (HGX), 8 cases per GPU, Richardson smoother": "8x H100 SPUMA (derived)",
             "2x EPYC 9654 server (192 cores), OpenFOAM v2412 fp64": "2x EPYC 9654, OpenFOAM (CPU)",
             "8x H100 SXM (HGX)": "8x H100 SPUMA, 1 case per GPU",
             "8x B200 (HGX)": "8x B200 (derived)"}
    by = {s["name"]: s for s in rows}
    bars = [(by[k], n) for k, n in names.items()]
    W, H = 1040, 162 + 56 * len(bars)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         'aria-label="Cost per case and drag coefficient versus OpenFOAM">', STYLE, '<g class="s">',
         f'<rect width="{W}" height="{H}" rx="8" fill="var(--bg)"/>']
    x0, x1, top = 230, 450, 92
    vmax = 0.40
    o.append('<text class="h" x="24" y="34">Cost per case, HPC_motorbike Small (8.66 M cells)</text>')
    o.append('<text class="sub" x="24" y="54">US$ per 800-iteration case, 3-year TCO; lower is better</text>')
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        x = x0 + (x1 - x0) * t / vmax
        o.append(f'<line x1="{x:.1f}" y1="{top - 14}" x2="{x:.1f}" y2="{top + len(bars) * 56 - 26}" stroke="var(--grid)"/>')
        o.append(f'<text class="ax" x="{x:.1f}" y="{top + len(bars) * 56 - 10}" text-anchor="middle">{t:.1f}</text>')
    for i, (s, n) in enumerate(bars):
        y = top + i * 56
        w = (x1 - x0) * s["usd_case"] / vmax
        o.append(f'<text class="l" x="{x0 - 10}" y="{y + 15}" text-anchor="end">{n}</text>')
        o.append(f'<path d="{bar_path(x0, y, w, 22)}" fill="var(--{"c1" if s["name"].startswith("Tenstorrent") else "c2"})"/>')
        lab = f'${s["usd_case"]:.3f}' + ("" if i == 0 else f'  ({s["usd_case"] / bars[0][0]["usd_case"]:.2f}x the cost)')
        o.append(f'<text class="v" x="{x0 + w + 8:.1f}" y="{y + 15}">{lab}</text>')
    for k, line in enumerate(("bench/per_dollar.py on results/: batch wall x $/h / cases per batch.",
                              "Blue: Tenstorrent, fp32. Orange: NVIDIA GPUs and the EPYC CPU server.",
                              "GPU walls include the final write; the top bar is compute only (write=none).",
                              "Each ratio is the cost relative to that top bar.")):
        o.append(f'<text class="ax" x="24" y="{H - 66 + 16 * k}">{line}</text>')
    # right: Cd vs OpenFOAM
    X0, X1, lo, hi = 700, 900, -40, 40
    sx = lambda v: X0 + (X1 - X0) * (v - lo) / (hi - lo)
    o.append(f'<text class="h" x="{X0 - 160}" y="34">Drag coefficient vs OpenFOAM fp64</text>')
    o.append(f'<text class="sub" x="{X0 - 160}" y="54">mean over iterations {cdgrade.START}-{HI}, drag counts (0.0001)</text>')
    yb, ye = 80, 240
    o.append(f'<rect x="{sx(-cd["band"]):.1f}" y="{yb}" width="{sx(cd["band"]) - sx(-cd["band"]):.1f}" '
             f'height="{ye - yb}" fill="var(--band)"/>')
    for t in range(lo, hi + 1, 20):
        o.append(f'<line x1="{sx(t):.1f}" y1="{yb}" x2="{sx(t):.1f}" y2="{ye}" stroke="var(--grid)"/>')
        o.append(f'<text class="ax" x="{sx(t):.1f}" y="{ye + 16}" text-anchor="middle">{t:+d}</text>'.replace("+0", "0"))
    o.append(f'<line x1="{sx(0):.1f}" y1="{yb}" x2="{sx(0):.1f}" y2="{ye}" stroke="var(--t3)" stroke-width="1.5"/>')
    o.append(f'<text class="ax" x="{sx(0) + 4:.1f}" y="{yb + 12}">OpenFOAM</text>')
    for j, (lab, vals, c) in enumerate(((f"tt-fluid Galaxy, {len(cd['tt'])} runs", cd["tt"], "c1"),
                                        ("8x H100 SPUMA, 8 runs", cd["h100"], "c2"),
                                        ("H100 brae (tuned)", cd["brae_h100"], "c2"),
                                        ("RTX PRO 6000 brae (tuned)", cd["brae_pro"], "c2"), ("B200", [cd["b200"]], "c2"))):
        y = yb + 30 + j * 30
        o.append(f'<text class="l" x="{X0 - 10}" y="{y + 4}" text-anchor="end">{lab}</text>')
        for v in vals:
            o.append(f'<circle cx="{sx(v):.1f}" cy="{y}" r="5" fill="var(--{c})" stroke="var(--bg)" stroke-width="2"/>')
        txt = f"{vals[0]:+.1f}" if len(vals) == 1 else f"{min(vals):+.1f} to {max(vals):+.1f}"
        o.append(f'<text class="v" x="{X1 + 12}" y="{y + 4}">{txt}</text>')
    o.append(f'<text class="ax" x="{X0 - 160}" y="{H - 40}">bench/cdgrade.py on results/; 0 is OpenFOAM\'s '
             'long-run mean, same start.</text>')
    o.append(f'<text class="ax" x="{X0 - 160}" y="{H - 24}">Shaded: +-{cd["band"]:.1f} counts, the band for '
             f"one run ({cdgrade.BAND} for four or more pooled).</text>")
    o.append("</g></svg>")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    rows, cd = data()
    out = ROOT / "docs/figures/headline.svg"
    out.write_text(svg(rows, cd))
    print(out, {k: (round(v, 1) if isinstance(v, float) else [round(x, 1) for x in v]) for k, v in cd.items()})

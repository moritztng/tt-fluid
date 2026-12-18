"""Table of G2(b) single-case runs: name, k, wall_s, device s, AICLK in-run and 1 Hz busy min, Cd grade line.
Usage: python3 collect.py RUNDIR [RUNDIR ...]   (reads <name>.json, <name>.clk, <name>.grade)"""
import json, sys, glob, os
for d in sys.argv[1:]:
    for j in sorted(glob.glob(os.path.join(d, "*.json"))):
        if j.endswith(".hist.json"):
            continue
        try:
            x = json.load(open(j))["data"]
        except Exception as e:
            print(j, "unreadable", e); continue
        n = j[:-5]; clk = []
        if os.path.exists(n + ".clk"):
            for l in open(n + ".clk"):
                p = l.split()
                try:
                    v = [float(t) for t in p[1:]]
                except ValueError:
                    continue
                clk += [t for t in v if t > 900]
        g = open(n + ".grade").read().strip().splitlines()[-1] if os.path.exists(n + ".grade") else "-"
        print("%-12s k=%s it=%s wall=%.1f dev=%.1f aiclk=%s clk1Hz_min=%s cd=%s | %s" % (os.path.basename(n), x.get("chips"), x.get("rows_completed"),
              x.get("wall_s") or 0, (x.get("ms_device") or [0])[-1] / 1e3, x.get("aiclk"), min(clk) if clk else "-", (x.get("forces") or {}).get("Cd_in"), g))

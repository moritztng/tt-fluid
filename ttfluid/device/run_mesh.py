"""Run a lowered machine program on a mesh of chips: the resident VM, one program per chip, the halos and the
reductions crossing chips over the fabric from inside the program (vm_brisc.cpp / vm_ncrisc.cpp, CFD_MESH).

The program is lowered once for K * P cores (P = 72 on Wormhole, 110 on Blackhole; chip blocks first, see ttfluid.resident.machine
Maps.group), so the CPU machine emulator with K * P cores is the exact reference of the K-chip run, reduction order
included. Two Blackhole chips of a p300 board have two links between them: --arch bh --gw 1 --links 0 --rlink 1.

    TT_VISIBLE_DEVICES=0,1 run_mesh.py case 400 --mesh 1,2 --case ~/cfd/resident/runs/pitzDaily
Options as run_vm.py, plus --mesh R,C (the chips' mesh; K = R * C partition blocks are placed on it so that
neighbouring blocks are neighbouring chips).
"""
import argparse, collections, hashlib, json, os, pickle, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

T_START = time.time()


def stamp(what):   # host step timestamps, seconds from process start: where a launch spends its wall clock
    rss = ""
    if os.environ.get("CFD_UPLOAD_PROFILE"):   # and its host RAM: resident now and the peak so far
        kb = dict(l.split()[:2] for l in open("/proc/self/status") if l.startswith(("VmRSS:", "VmHWM:")))
        rss = "  (rss %.1f GB, peak %.1f GB)" % (int(kb["VmRSS:"]) / 2 ** 20, int(kb["VmHWM:"]) / 2 ** 20)
    print("[t %7.1f s] %s%s" % (time.time() - T_START, what, rss), flush=True)


HERE = Path(__file__).resolve().parent
DEV = HERE / "kernels"
# per arch: worker grid, CB bytes the auto placement may use, CBs per core and the DRAM read alignment
# (NOC_DRAM_READ_ALIGNMENT_BYTES). Blackhole on ttnn 0.68: 11x10 Tensix on p150a/p300c (`bh`), 12x10 on a
# 120-core Blackhole Galaxy chip (`bh12`), 1.5 MB L1, 64 CBs. The L1 CB region is read from the opened device (L1_CB).
ARCH = dict(wh=((8, 9), 1_300_000, 32, 32), bh=((11, 10), 1_458_000, 64, 64), bh12=((12, 10), 1_458_000, 64, 64))
ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["synth", "case"])
ap.add_argument("n", type=int, nargs="?", default=5)
ap.add_argument("--mesh", default="1,2")
ap.add_argument("--case", default="cases/pitzDaily")
ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--legs", type=int, default=0, help="with --from-images: chain this many launches of the n-iteration program "
                "in one process, each continuing from the last (DRAM homes stay on the device, the arena's state registers "
                "come back from the last run's dump): a whole case per process, the same answer as a --state-in chain")
ap.add_argument("--cases", type=int, default=0, help="with --from-images: this many whole cases back to back in one process "
                "(sweep mode), each from the images' start (or --state-in), each with its own state npz and result row; the mesh "
                "opens once and the next case's DRAM homes are built on the host while the device runs this one; a case that "
                "diverges does not stop the cases after it, and the process then exits with status 4")
ap.add_argument("--overlap", type=int, default=0, help="--cases: 0 (default) = placed homes updated in place and state assembly + "
                "save overlapped on the host while the next case runs; 1 = case k's outputs copied on the device on CQ 0 "
                "and transferred over CQ 1 while k+1 runs")
ap.add_argument("--out", default="results_mesh.jsonl")
ap.add_argument("--noemu", action="store_true")
ap.add_argument("--emu-rows", type=int, default=0, help="emulate only the first N outer iterations as the reference "
                "(0: the whole run); the device rows are compared over those, the final state only after a whole run")
ap.add_argument("--write", default="", help="as run_vm.py: write the final fields (OpenFOAM format) into this case dir copy")
ap.add_argument("--layout", default="lattice", choices=["lattice", "rcb"])
ap.add_argument("--tiles", type=int, default=None)
ap.add_argument("--solve-census", help="CPU: after lowering, write tools/solve_census.py's per-core pages of every Krylov loop pass "
                "and outer phase to this JSON (cores from --sc-cores) and exit")
ap.add_argument("--sc-cores", default="0", help="--solve-census: comma list of global cores")
ap.add_argument("--cores", type=int, default=None, help="lower for this many cores per chip instead of the --arch grid's, so a small "
                "case reaches a big case's cells per core (and its T). On a device: one chip only, and the count must fill a "
                "sub-rectangle of the grid (15 on Blackhole runs on its 5 x 3 corner)")
ap.add_argument("--pack", type=int, default=1, help="with --cores on a device: this many copies of the case at once on one chip, "
                "copy j on the j-th tile of the grid that the --cores rectangle cuts (12 cores on a Galaxy Blackhole: up to 10 "
                "rows of 12). Each copy has its own state, history and result row (.cJ); the kernels and constants are shared")
ap.add_argument("--l1", default=None)
ap.add_argument("--ring", type=int, default=0, help="as run_vm.py: pages in the DRAM reader and writer rings (0 = auto: 4, grown up to 8 from spare L1 headroom on bh/bh12)")
ap.add_argument("--l1-bytes", type=int, default=None, help="CB bytes per core the auto placement may use (default: per --arch)")
ap.add_argument("--arch", default="wh", choices=list(ARCH), help="wh: Wormhole n150/Galaxy chips; bh: Blackhole 11x10 (p150a/p300c); bh12: Blackhole 12x10 (Galaxy 120-core)")
ap.add_argument("--hist", type=int, default=4096)
ap.add_argument("--limit", type=int, default=1_500_000_000)
ap.add_argument("--bnoc", type=int, default=1, help="NoC of the B agent on BRISC (N gets the other)")
ap.add_argument("--nsh", type=int, default=2, help="gateway shadow regions, shared by the exchanges round-robin")
ap.add_argument("--gw", type=int, default=1, help="halo gateways per chip pair: the receivers split among them by words, each gateway on its own link")
ap.add_argument("--links", default="0,1,2", help="ethernet links of the halo gateways, gateway k of a pair on the k-th (the reduce uses --rlink)")
ap.add_argument("--rlink", type=int, default=3, help="ethernet link of the cross-chip reductions (WH 3; a p300 board has links 0 and 1 only)")
ap.add_argument("--red2", type=int, default=-1, help="two-stage reductions: -1 auto (K >= 8 or K * P > 1024), 0 off, 1 on")
ap.add_argument("--emuonly", action="store_true", help="CPU only: lower and emulate, print the last row")
ap.add_argument("--devsim", action="store_true", help="with --emuonly: run the encoded streams through the protocol simulator "
                "(ttfluid/resident/devsim.py, token depth 64) to catch a deadlock or a token count mismatch before the device does")
ap.add_argument("--h-ref", default="", help="interFoam: hold p_rgh against a reference height (OpenFOAM's hRef), `auto` (fitted to the "
                "start state) or a height in metres; single precision needs it under a deep water column. Written fields are OpenFOAM's p_rgh")
ap.add_argument("--broken-arm", choices=["ddt-old", "no-compression", "no-limiter", "no-sst", "no-smoothing", "no-ddes"],
                help="accuracy control, never a result: the program is traced with the old-time value dropped from every time "
                "derivative (ddt-old), or interFoam without its interface-compression flux or without the MULES limiter, and "
                "its fields must then FAIL the comparison with OpenFOAM; no-sst: a turbulent interFoam case traced laminar; "
                "no-smoothing: a localEuler case without the smoothing of its local time step; "
                "no-ddes: DDES with fd forced to 0 (pure RANS length scale)")
ap.add_argument("--emu-check", action="store_true", help="memu checks every read against the register its tile holds (and wplace 2 overlaps)")
ap.add_argument("--ref", help="emulator reference file: --emuonly writes it, a device run reads it instead of emulating, so the "
                "emulator (minutes at 576+ cores) runs outside the chip locks and their bound")
ap.add_argument("--fuse", action="store_true", help="segment tile-loop fusion (Machine(fuse=True))")
ap.add_argument("--red2-joint", type=int, default=0, help="1: joint sums (--redm) on both stages of a two-stage reduction too (fewer barriers from 8 chips)")
ap.add_argument("--redm", type=int, default=1, help="1: pair adjacent independent global sums into one reduction (same values, fewer all-gathers); 0: one per sum")
ap.add_argument("--owner", help="npz with key parts: the global core of every cell (drivaer part2d), in place of rcb")
ap.add_argument("--strips", action="store_true", help="chip blocks as strips along the longest axis on any R x C mesh (snake placement)")
ap.add_argument("--blocks", action="store_true", help="chip blocks as the R x C grid itself: C strips along the longest axis, each cut into R (row-major placement). A chip's interface is 1 / R of the mesh's cross-section; with --strips it is all of it, whatever the chip count")
ap.add_argument("--sysfs-nodes", default=None, help="comma list: the /sys/class/tenstorrent node of each visible chip, "
                "for the AICLK sampler (default: the TT_VISIBLE_DEVICES indices)")
ap.add_argument("--block2d", action="store_true", help="R x C is the chips' own physical shape (a Wormhole Galaxy tray of 8 is 2,4); without it a 2D mesh is refused, because a view the chips do not have (4,2 on a 2x4 tray) routes over hops that are not links and wedged all eight chips of a tray in testing")
ap.add_argument("--page", type=int, default=0, help="as run_vm.py: compute code paged from DRAM through this many 1-KB pages")
ap.add_argument("--nwin", type=int, default=None, help="as run_vm.py: N code window in L1 (words, multiple of 256)")
ap.add_argument("--l1-check", action="store_true", help="open the mesh, size every CB, build the program and enqueue it with no work (limit 0, no upload): exit 4 if it is over the kernel config buffer")
ap.add_argument("--gcache", type=int, default=-1, help="as run_vm.py: N gather tile cache slots of 4 KB; -1 (default): T + 1, a whole vector, "
               "so a DRAM-homed gather source is fetched once per part whatever T is; fewer if the L1 is short")
ap.add_argument("--icache", type=int, default=1, help="as run_vm.py: compute skips a repeated op _init (CFD_ICACHE)")
ap.add_argument("--sched", type=int, default=3, help="as run_vm.py: 1 greedy reorder of each fused run's blocks so values die early, 2 greedy or depth-first, 3 (default) the same at min-store cut points (Machine(sched=K))")
ap.add_argument("--dedup", type=int, default=None, help="as run_vm.py: a fused run streams each DRAM page once (1: allocate scratch tiles; 2: borrow dead L1 tiles at +0 L1)")
ap.add_argument("--span", type=int, default=None, help="1 with --l1 N: a split gather whose window and whole residue read one "
                "DRAM-homed vector reads an L1 copy of it (one reserved L1 slot of T tiles, filled by a copy block when the vector "
                "changes), which --tabdense then serves like any L1 vector (Machine(span=1)); 2: a served gather with an L1 destination is "
                "one reader page too, not a block and a gather op; 3: the span shares colour 0 with the Krylov loops (no extra L1 slot; "
                "copies inserted only outside innermost loops and coloured first); values unchanged")
ap.add_argument("--tabpin", type=int, default=None, help="words per core of smallest streamed gather tables to pin directly in L1 (cb_tab); 0 off (bit-exact)")
ap.add_argument("--tabdense", type=int, default=None, help="N > 0 with --tabstream: a reader-patched map with at least N local residue entries (default: 530 on --arch bh/bh12 with --tabstream, 0 otherwise; 0 disables) "
                "per tile on a core is streamed as a dense destination-ordered uint16 index table (512 words a tile) and the reader "
                "gathers the page in one pass with no window read (CFD_DENSE; encode.py tab_dense). The same page values. "
                "530 is the measured break-even on BH (6.45 cycles a dense lane against 12.1 a residue entry)")
ap.add_argument("--tabdense-break", type=int, default=0, help="the broken arm of the --tabdense gate: N pairs of lanes of every dense table of "
                "core 0 read each other's source, so the state must differ from the control's")
ap.add_argument("--tsort", type=int, default=None, help="as run_vm.py: tabstream residue entries sorted by source tile (CFD_TSORT). "
                "Default on with --tabstream; with --from-images as the images were lowered")
ap.add_argument("--bpatch", type=int, default=None, help="as run_vm.py: -1 / unset auto (4 when --tabstream and >= --bpatch-min local residue entries per patched map tile), K in 1..7 BRISC scatters (8 - K) / 8 of a patched page's L1 residue (CFD_BPATCH; mailbox in the last 256 B of cb_sync)")
ap.add_argument("--bpatch-min", type=float, default=64.0)
ap.add_argument("--bgts", type=int, default=None, help="K in 1..7: BRISC scatters the upper (8 - K) / 8 of every L1-source and halo section of a "
                "--tabstream GATHER tile, NCRISC the rest (CFD_BGTS, the --bpatch mailbox); 0 off. Data movement only: bit-exact. "
                "Both shares unset: 6 with --tgts 3 on --arch bh/bh12 with streamed 16-bit tables (reader 3/8, UNPACK 3/8, BRISC 2/8), else 0")
ap.add_argument("--tgts", type=int, default=None, help="J in 1..7: compute's UNPACK copies the top J / 8 of every L1-source and halo section of a "
                "--tabstream GATHER tile (of what --bgts leaves NCRISC) from inside its waits (CFD_TGTS, a second mailbox); 0 off. Bit-exact. "
                "Unset: see --bgts")
ap.add_argument("--tpat", type=int, default=None, help="J in 1..7: compute's UNPACK also takes J / 8 of the local L1-source lanes of every page "
                "NCRISC patches or gathers in a STREAM op (dense or sparse), out of what --bpatch leaves NCRISC (CFD_TPAT, the --tgts "
                "mailbox: UNPACK waits for that very page and copies from inside the wait); 0 off. A run flag. Data movement only: bit-exact")
ap.add_argument("--dshare", default="auto", help="N,B,U,M,P (five non-negative ints summing to 64, 16-lane chunks): per-RISC shares of dense "
                "GATHER tiles across NCRISC, BRISC, UNPACK, MATH, PACK (CFD_DSHARE). auto: 16,16,16,0,16 on BH with --tabstream --tabdense "
                "when --bgts/--tgts/--tpat are unset; off: legacy --bgts/--tgts. Bit-exact")
ap.add_argument("--pshare", default="", help="N,B,U,M,P (five non-negative ints summing to 64, 16-lane chunks): per-RISC shares of dense "
                "STREAM tiles (CFD_PSHARE). Empty: same as --dshare when --dshare is set, else --bpatch/--tpat. Bit-exact")
ap.add_argument("--nfaces", type=int, default=0, help="compute tile faces (0 auto, 1 when max live lane < 256 and P <= 256, 4 full). Bit-exact")
ap.add_argument("--sprefetch", type=int, default=1, help="1 (with --tabstream): double-buffer N_STREAM table reads into CB_TS's second staging slot, "
                "push landed unpatched slots early, and pre-issue the next unpatched window read behind dense_tile/patch (CFD_SPREFETCH). 0 off. Bit-exact")
ap.add_argument("--usolve", default="bicgstab", choices=["auto", "bicgstab", "bicgstab3", "bicgstab3s", "jacobi1", "jacobi3", "rbgs1", "mr3"],
                help="multi-component asymmetric U solve: auto (jacobi1, or bicgstab on a wall-resolved 3D PISO/PIMPLE mesh: ttfluid/device/amg_auto.py), bicgstab (default), bicgstab3 (3-RHS bitwise), bicgstab3s (split X), jacobi3 (3-RHS smoothSolver), rbgs1 (Red-Black Gauss-Seidel), mr3 (3-RHS MR)")
ap.add_argument("--reuse-gu", type=int, default=0, help="1: reuse KOmegaSST grad(U) in next iteration momentum() (bit-exact, DRAM mode)")
ap.add_argument("--tsolve", default="bicgstab", choices=["bicgstab", "jacobi", "rbgs", "mr"],
                help="single-component asymmetric k/omega solve: bicgstab (default), jacobi (smoothSolver), mr (GMRES(1))")
ap.add_argument("--ucad", type=int, default=1, help="exit-test cadence for --usolve jacobi1/jacobi3 / --tsolve jacobi (sweeps per true-residual check)")
ap.add_argument("--uomega", type=str, default="1.0", help="Jacobi relaxation weight or comma-separated cyclic weights (e.g. 1.6,0.65,1.0) for --usolve jacobi1/jacobi3 / --tsolve jacobi (1.0 = undamped)")
ap.add_argument("--floor", type=int, default=1, choices=[0, 1],
                help="1: a Krylov solve ends at the rounding floor of its system and on a zero denominator (docs/accuracy.md); "
                     "0: the solvers without it, for an image lowered before the flag")
ap.add_argument("--usolve-break", type=int, default=0, help="1: broken-arm gate toggle (corrupts Uy slot-0 gather in off_matvec_multi; must FAIL)")
ap.add_argument("--amg", action="store_true", help="p PCG preconditioned by smoothed aggregation (ttfluid.resident.sa), aggregates on the K x 72 global cores; "
                "the coarse levels are chip-local (sa.setup chip_cores): only the fine level exchanges between chips")
ap.add_argument("--amg-kind", default="sa", choices=["sa", "matched"])
ap.add_argument("--amg-shape", default=None,
                help="--amg-kind matched: the cycle amg.Ops runs (agg=2|3|4 matching passes; part=core|chip|global "
                     "matching partition; mc=N max_coarse override; fine/coarse/l1 add|post|sym, "
                     "Chebyshev steps k/ck on [2/a, 2] and [2/ca, 2], kc steps on [2/ac, 2] on the last level; w/wf weights "
                     "coarse/fine prolongation, g=2,gf=2 W-cycle, ktype=amli,kf=1,r1=1.15,r2=2.4 SPD polynomial W-cycle, "
                     "outer=fcg1 Notay FCG(1) for nonsymmetric cycles, rst=N true-residual restart on convergence "
                     "(and every rst_every=M iterations when set))")
ap.add_argument("--amg-stack", action="store_true", help="as run_vm.py: stacked coarse SpMV")
ap.add_argument("--amg-chunk", type=float, default=None,
                help="--amg-stack: a stacked coarse chunk spans at most this many tiles, so its gather target and products fit the "
                     "one-tile pool (0: the fine cells' tile count; default: the environment's CFD_AMG_CHUNK, else 0)")
ap.add_argument("--amg-vec", action="store_true", help="as run_vm.py: coarse values are vector registers (--l1 auto may home them in DRAM)")
ap.add_argument("--order", default="index", choices=("index", "rcm", "box", "boxu"), help="with --sliced: the cells of a core inside each slot class. index: by cell id. "
                "rcm: reverse Cuthill-McKee on the core's cell graph, so face neighbours are a few tiles apart and a small --gcache holds them. "
                "box: the hexes of a refinement level in the order of their lattice (quartered), with ELL slots by face direction. "
                "boxu: unquartered per-piece lattice order with ELL slots by face direction. "
                "Sums run in another order, so the state is not bitwise the index order's")
ap.add_argument("--sliced", action="store_true", help="sorted rcb lanes; report what sliced ELL slots would save (machine.slot_extents)")
ap.add_argument("--lsched", action="store_true", help="reorder straight-line IR runs for fewer live vectors (machine._lsched)")
ap.add_argument("--ptiles", action="store_true", help="wide patch spaces take their own tile count (default: the cells' T)")
ap.add_argument("--amg-smoothed", type=int, default=99)
ap.add_argument("--amg-lag", type=int, default=0)
ap.add_argument("--amg-lag-warm", type=int, default=0)
ap.add_argument("--amg-depth", type=int, default=None, help="at most this many coarse levels")
ap.add_argument("--amg-min-core", type=int, default=0, help="no coarse level with fewer than this many aggregates per core (r13 2x4: 10 picks depth 3, the fastest)")
ap.add_argument("--vpre", type=int, default=3, help="sa V-cycle: Chebyshev degree of the pre smoothing on every level above the coarsest")
ap.add_argument("--vpost", type=int, default=3, help="sa V-cycle: Chebyshev degree of the post smoothing (0: none, an unsymmetric preconditioner)")
ap.add_argument("--vcoarse", type=int, default=8, help="sa V-cycle: Chebyshev degree on the coarsest level (sa.COARSE_DEG)")
ap.add_argument("--vgamma", default="", help="sa cycle: comma list of levels taking two coarse corrections (a W at each), e.g. 1")
ap.add_argument("--amg-global", action="store_true", help="multigrid across all K chips (coarse halo plans ride the chip gateways)")
ap.add_argument("--hoist", type=int, default=None, help="Machine(hoist=True): a gather, halo or reduction independent of a fused run moves around it, so a cross-chip wait can sit behind interior work")
ap.add_argument("--wide", action="store_true", help="22-bit gather entries even at T <= 64 (forced on above: a test of the T > 64 format)")
ap.add_argument("--tscheck", action="store_true", help="with --tabstream: replay the streamed table walk on the CPU (tabstream.check)")
ap.add_argument("--tabstream", action="store_true", help="as run_vm.py: residue tables streamed from DRAM (ttfluid/resident/tabstream.py), per chip")
ap.add_argument("--stop", type=int, default=0, help="bisect a hang: every core aborts on purpose (reason 90/91/92) after 1 the start barrier, 2 the first chip all-gather, 3 the first halo exchange")
for k, h in [("jointred", "krylov.JOINT + Machine(joint_red=True)"), ("cg1", "krylov.CG1"), ("fold1", "Machine(fold1=True)"),
             ("fusepart", "Machine(fusepart=True)"), ("gsplit", "Machine(gsplit=True)"), ("wplace", "Machine(wplace=True)"),
             ("bcast", "Machine(bcast_run=True)"), ("bgather", "Machine(bgather=True)"), ("bscal", "Machine(bscal=True)"),
             ("bjoint", "krylov.BJOINT (pair with --jointred 1)"), ("cse", "Machine(cse_ir=1..4): value numbering over traced IR (1 basic, 2 content-id index arrays, 3 CFG/dominator-aware, 4 + pull_gather through ew DAGs), bit-exact"), ("narrow", "bf16 in-place DRAM constants (Machine(narrow=True), C_LDRH)")]:
    ap.add_argument("--" + k, type=int, default=None if k in ("cse", "bscal", "jointred", "bjoint") else 0, help="as run_vm.py: " + h)
ap.add_argument("--gtile", type=int, default=0, help="1 (with --tabstream): a gather whose next sync hands it to a tile loop that reads it "
                "plainly posts one token per finished tile and compute waits once per pass, so the loop starts on tile 0 "
                "while NCRISC fills the rest (encode.py gtile). Encoded into the streams: needs a lowering. Same values")
ap.add_argument("--hlate", type=int, default=0, help="1: fewer finest halos live at once (smaller halo buffer, more L1 for --l1): x[idx] gathers "
                "component-major (trace.FIELD_MAJOR) and each halo is sent right before its first gather (Machine(hlate=True))")
ap.add_argument("--hre", type=int, default=0, help="G > 0: a halo whose last gather is more than G MIR back is sent again "
                "instead of held in its slot (fewer finest halos live at once, more halo sends; Machine(hre=G))")
ap.add_argument("--forces", default=None, metavar="FUNC", help="Cd/Cl of each outer iteration's incoming state in the history (result keys Cd_in, Cl_in), from the controlDict function FUNC (ttfluid.solver.forces.coeff_hook)")
ap.add_argument("--phase", action="store_true", help="per-SIMPLE-phase device cycles (program.PHASES markers, CFD_PHASE): result key phase")
ap.add_argument("--phase-levels", action="store_true", help="--phase with the multigrid cycle's coarse levels as phases p_l1, p_l2, p_l3 "
                "(--amg-kind matched with --amg-shape; the markers split blocks, so compare the sum with a --phase run)")
ap.add_argument("--cap", type=int, default=32, help="as run_vm.py: scratch cap, live one-tile values per fused run")
ap.add_argument("--lsplit", type=int, default=None, help="1: a vector that holds an L1 colour across a Krylov loop it is not used in is parked in DRAM "
                "for the loop, so the loop's own vectors take the colour (Machine(lsplit)); 2: also a colour holder the loop touches less often than "
                "a vector it left in DRAM (the solve's own solution register). Data movement only: same values. Needs a lowering")
ap.add_argument("--gsmin", type=float, default=0.0, help="F > 0: a gather map is split into a shifted block plus a patch of the rest only if its commonest shift (or its zero fill) covers at least the share F of the values the map writes; below it the gather writes every lane (Machine(gsmin=F)). "
                "0: the split from 24 covered values a core. Needs a lowering. Same values: bit-exact")
ap.add_argument("--hpack", type=int, default=None, help="1 (with --sliced): a core's cells that other cores read sort behind its interior cells inside each face-count class, grouped by receiver set, "
                "so a halo send list is a few long runs (Machine(hpack=True)). Changes the lane order, so reductions sum in another order: not bitwise against 0")
ap.add_argument("--gbatch", type=int, default=None, help="1: group outer-body single-source gathers by source before halo allocation "
                "(cuts halo slots and L1 span fills), serve pending DRAM halos and pseg patched loads from the L1 span (Machine(gbatch=True)), bit-exact")
ap.add_argument("--tdefer", type=int, default=None, help="1: defer narrow (nt < cur_nt) outer-body vector blocks and split gathers to post in _segments "
                "so narrow ELL tail slices / patches do not chop full-width fused runs (Machine(tdefer=True)), bit-exact")
ap.add_argument("--span-homes", type=int, default=None, help="1: allow equal-size vectors with disjoint intra-segment spans to share a physical L1/DRAM slot "
                "(Machine(span_homes=True); frees an L1 colour inside Krylov loops, bit-exact)")
ap.add_argument("--kfold", type=int, default=None, help="1: a DRAM constant page that holds one bit pattern (zeros, ones, ...) is not streamed: a per-core "
                "table in one more arena tile tells the reader to skip it and compute to fill the slot (Machine(kfold)). Same values. Needs a lowering")
ap.add_argument("--kfold-broken", type=int, default=0, help="test arms of --kfold on core 0, the result has to differ: 1 a page that is not uniform "
                "is coded as uniform, 2 every non-zero palette value is one ulp off")
ap.add_argument("--deadpass", type=int, default=None, help="1: bitwise-exact two-range cell_mask split + whole-pass live-tile bitmap skipping dead tile-passes "
                "across compute, N_STREAM, and B_SINK (table in arena tile CFD_DPT). Same values. Needs a lowering")
ap.add_argument("--deadpass-broken", type=int, default=0, help="test arms of --deadpass, the result has to differ: 1 flips one live tile bit to dead on core 0; "
                "2 drops the masked tail tile(s) of split cell_mask loops")
ap.add_argument("--pseg", type=int, default=None, help="as run_vm.py: a split gather joins its fused run as one reader-patched page (Machine(pseg)); 3..5 need --tabstream (mesh has no trid); 5 applies inside Krylov loops only, leaving outer-body gathers open for --span 3. Default 0 keeps the built images unchanged")
ap.add_argument("--os", type=int, default=None, help="1: BRISC built for size (#pragma GCC optimize Os), 2: compute TRISCs too (hot gather helpers stay -O3), 3: NCRISC too. Unset: a program over the buffer is rebuilt at 1, 2, then 3, on its own")
ap.add_argument("--stock-sfpu", action="store_true", help="disable Blackhole fast SFPU ops (CFD_STOCK_SFPU), for A/B comparison")
ap.add_argument("--sfpu-break", action="store_true", help=argparse.SUPPRESS)   # broken-arm test: zero fast SFPU tile fold (CFD_BREAK_SFPU)
ap.add_argument("--prof", action="store_true", help="census build: per-op cycles of every interpreter (CFD_PROF), means over all K x 72 cores")
ap.add_argument("--plan", action="store_true", help="CPU only: lower, place the chips, print the plan")
ap.add_argument("--gruns", help="CPU only: lower and encode (--tabstream), write the gather run census (lower/gruns.py) of the "
                "cores of --gruns-chips to this json and exit")
ap.add_argument("--gruns-chips", default="0,8,16,31")
ap.add_argument("--save", help="CPU only: lower and encode, pickle the result to this file and exit, so a large case lowers "
                "off-chip and the device run (--load) holds its chips only for the run")
ap.add_argument("--gdump", help="CPU: dump every gather op and the local gather entries of --gdump-cores (tools/gcensus.py), exit before encoding")
ap.add_argument("--gdump-cores", default=None, help="comma list of global cores (default: every 11th core of chip 0)")
ap.add_argument("--cx", help="CPU: write the census extract of --cx-cores (tools/const_census.py, fold_census.py) straight from the lowered Machine "
                "and exit before encoding: no Machine pickle on disk (a Small k2 --mcache is 56 GB)")
ap.add_argument("--cx-cores", default="0", help="--cx: comma list of global cores")
ap.add_argument("--mcache", help="CPU: pickle the lowered Machine here, or read it if the file exists (encode-only rerun); *.zst: zstd-compressed")
ap.add_argument("--load", help="read a --save file instead of lowering; the lowering flags must be the ones it was saved with")
ap.add_argument("--from-images", help="device run from the per-chip images in this directory (lower/image_dev.py), uploaded chip by "
                "chip; the lowering flags must be the ones they were written with")
ap.add_argument("--state-in", help="with --from-images: start from this state (an earlier run's _state.npz, or lower/of_state.py "
                "from an OpenFOAM time directory) instead of the images' initial fields: a restart")
ap.add_argument("--images", help="CPU only: lower, write per-chip device images to this directory (lower/image.py) and exit; "
                "their sha256 per chip goes to digests.json there")
ap.add_argument("--min-free-gb", type=int, default=200, help="refuse an --images/--save/--mcache write that would leave its disk "
                "under this many GB free (checked before lowering, and again with the image's exact size before writing it)")
ap.add_argument("--cache", help="CPU lowering: directory of the staged cache (ttfluid/lower/cache.py). A stage whose flags, input files and "
                "source did not change is read from it instead of rebuilt; the images are byte-equal to an uncached lowering's")
ap.add_argument("--mesh-cache", help="CPU lowering: directory where the parsed polyMesh and its wall distance are kept "
                "(ttfluid/lower/mesh_cache.py): a case on a mesh lowered before skips reading and sweeping it. --cache keeps them too")
ap.add_argument("--cache-keep-gb", type=float, default=0, help="with --cache: after a stage is stored, drop the least recently used "
                "entries no process has mapped until the cache holds at most this many GB (0: never drop)")
ap.add_argument("--cache-omit", default="", help=argparse.SUPPRESS)   # tests only: key inputs left out, to show the digest gate fails
ap.add_argument("--preflight", action="store_true", help="CPU lowering: lower, check every refusal a lowering can end on (CB bytes against "
                "--l1-bytes, the image against --min-free-gb, peak resident memory) and exit before anything is written: 0 when the line "
                "would lower. With --cache the sizes are kept and the same line is then refused in its first seconds")
ap.add_argument("--stages", help="CPU lowering: seconds and peak resident GB of every lowering stage as JSON lines in this file "
                "(ttfluid/lower/stages.py)")
ap.add_argument("--workers", type=int, default=1, help="CPU lowering: worker threads for Maps.finish, encode, kfold/deadpass, and "
                "per-chip image build/write (memory-bounded to workers chips in flight; bit-identical to 1)")
ap.add_argument("--workers-break", action="store_true", help=argparse.SUPPRESS)   # tests only: drop cross-chip halo on chip > 0 in parallel lowering
a = ap.parse_args()
if a.tsort is None and not a.from_images:
    a.tsort = int(a.tabstream)
_auto_tabdense = a.tabdense is None and not a.from_images
if _auto_tabdense:
    a.tabdense = 250 if (a.arch in ("bh", "bh12") and a.tabstream and not a.wide) else 0
_bh_auto = (not a.from_images) and a.arch in ("bh", "bh12")
_bh_ts = _bh_auto and a.tabstream and not a.wide
_auto_bjoint = (not a.from_images) and (a.bjoint is None)
if a.cse is None:
    a.cse = 4 if _bh_auto else 0
if a.bscal is None and not a.from_images:   # a run from images takes the images' own (image_dev.setup)
    a.bscal = 1 if _bh_auto else 0
_auto_jointred = a.jointred is None and not a.from_images
if _auto_jointred:
    a.jointred = 0 if (_bh_ts and a.amg_stack) else (1 if _bh_auto else 0)
if a.bjoint is None and not a.from_images:
    a.bjoint = 1 if _bh_auto else 0
if a.dedup is None:
    a.dedup = 2 if _bh_ts else 0
if a.gbatch is None:
    a.gbatch = 1 if _bh_ts else 0
if a.pseg is None:
    a.pseg = 4 if _bh_ts else 0
if a.span_homes is None:
    a.span_homes = 1 if _bh_ts else 0
if a.nwin is None:
    a.nwin = 2560 if _bh_ts else 0
if a.amg_shape is None:
    a.amg_shape = "auto" if (_bh_ts and a.amg_kind == "matched") else "fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=8,ac=30"
if a.lsplit is None:
    a.lsplit = 1 if _bh_ts else 0
if a.span is None:
    a.span = 3 if _bh_ts else 0
if a.tdefer is None:
    a.tdefer = 1 if _bh_ts else 0
if a.kfold is None:
    a.kfold = 1 if _bh_ts else 0
if a.deadpass is None:
    a.deadpass = 1 if _bh_ts else 0
_auto_hoist = a.hoist is None   # a chip-wide (part=chip) AMG shape turns the default off again at the trace
if _auto_hoist and not a.from_images:   # a run from images takes the images' own (image_dev.setup)
    a.hoist = 1 if _bh_ts else 0
if a.hpack is None:
    a.hpack = 1 if (_bh_auto and not a.wide and a.sliced and a.layout == "rcb" and a.order != "box") else 0
OS_AUTO = a.os is None   # no --os given: a program over the kernel config buffer is rebuilt for size (enqueue)
if a.os is None:
    a.os = 1 if (a.bscal and a.arch in ("bh", "bh12")) else 0
_auto_tabpin = (a.tabpin is None) and _bh_ts
if a.tabpin is None:
    a.tabpin = 0
from ttfluid.lower.image import check_free  # noqa: E402
from ttfluid.lower.l1_slots import most_slots  # noqa: E402
from contextlib import nullcontext as _nullcontext  # noqa: E402
for out in (a.images, a.save, a.mcache and not Path(a.mcache).exists() and a.mcache):
    if out:   # fail before a lowering that can take an hour, not after it
        check_free(out, 0, a.min_free_gb)
R, C = map(int, a.mesh.split(","))
assert not (a.strips and a.blocks), "--strips or --blocks"
CHIP_LINE = (R, C) if a.blocks and min(R, C) > 1 else a.strips or min(R, C) == 1   # Machine(chip_line=): a line, a grid, or no chip-first cut
CHIPS = None if not CHIP_LINE else CHIP_LINE if a.blocks and min(R, C) > 1 else R * C   # the same, as rcb's chips
assert min(R, C) == 1 or a.block2d or a.plan or a.emuonly, "2D mesh %dx%d needs --block2d (chips must be a physical block)" % (R, C)
GRID, l1_default, NCB, DA = ARCH[a.arch]
a.l1_bytes = a.l1_bytes or l1_default
K, P = R * C, GRID[0] * GRID[1]
if a.cores:
    # the widest sub-rectangle of the arch grid that holds exactly --cores: the device launches its kernels on that corner
    w = max((w for w in range(1, GRID[0] + 1) if a.cores % w == 0 and a.cores // w <= GRID[1]), default=0)
    assert (w and K == 1) or a.plan or a.emuonly or a.solve_census or a.images or a.preflight or a.cx, \
        "--cores %d on a device: one chip, and a sub-rectangle of its %dx%d grid" % (a.cores, GRID[0], GRID[1])
    NX = GRID[0] // w if w else 1   # --pack: copies of the rectangle in a row of the grid, PACK_MAX whole copies in all
    PACK_MAX = NX * (GRID[1] // (a.cores // w)) if w else 1
    GRID = (w, a.cores // w) if w else GRID
assert a.pack == 1 or (a.cores and a.pack <= PACK_MAX and a.runs == 1 and not (a.cases or a.legs or a.from_images or a.l1_check)), \
    "--pack: with --cores, one run from a lowering, at most %s copies of this rectangle on the grid" % (PACK_MAX if a.cores else "-")
P = a.cores or P
PP = -(-P // 4) * 4   # one chip's partials padded to 16 B (vm_brisc.cpp PP): P = 110 on BH, 72 on WH (unchanged)
import ttfluid.resident.encode  # noqa: E402
ttfluid.resident.encode.DA = DA

from ttfluid.lower.stages import Stages  # noqa: E402
ST = Stages(a.stages)
H_REF = {"h_ref": a.h_ref if a.h_ref == "auto" else float(a.h_ref)} if a.h_ref else {}
from ttfluid.solver.ell import slot_order  # noqa: E402
from ttfluid.device.clock import clock_suspect  # noqa: E402
from ttfluid.resident.tabstream import bpatch_auto  # noqa: E402


def gshare():
    """(--bgts, --tgts) as given (one alone leaves the other off), or the default when both are unset: the measured
    share of a GATHER tile on Blackhole with streamed 16-bit tables, 6 / 3; 0 / 0 everywhere else. Needs encode.WIDE set."""
    if a.bgts is None and a.tgts is None:
        return (6, 3) if a.arch.startswith("bh") and a.tabstream else (0, 0)
    return a.bgts or 0, a.tgts or 0


VSHAPE = None                     # sa.Ops cycle shape; None = today's 3/3/8 V (the default build is unchanged)
if not a.from_images:
    with ST("imports"):
        import ttfluid.solver.simple, ttfluid.resident.machine, ttfluid.resident.memu, ttfluid.resident.program  # noqa: E401,E402
    from ttfluid.solver.pimple import open_case as SimpleFoam  # noqa: E402
    from ttfluid.resident.machine import Machine  # noqa: E402
    if a.owner:
        _parts = np.load(a.owner)["parts"].astype(np.int64)
        ttfluid.resident.machine.rcb = lambda xyz, P, chips=None: _parts
    from ttfluid.resident.memu import MachineEmu  # noqa: E402
    from ttfluid.resident.encode import Encoded  # noqa: E402
    from ttfluid.resident.program import build  # noqa: E402
    import ttfluid.resident.krylov  # noqa: E402
    ttfluid.resident.krylov.JOINT = bool(a.jointred)
    if (a.vpre, a.vpost, a.vcoarse, a.vgamma) != (3, 3, 8, ""):
        VSHAPE = dict(pre=a.vpre, post=a.vpost, coarse_deg=a.vcoarse, gamma={int(v): 2 for v in a.vgamma.split(",") if v})
    def _parse_amg_shape(spec):
        return {k: v if k in ("fine", "coarse", "l1", "ktype", "outer", "part") else
                float(v) if k in ("a", "ca", "ac", "a1", "w", "wf", "r1", "r2") else int(v)
                for k, v in (kv.split("=") for kv in spec.split(","))}
    if a.amg_kind == "matched" and a.amg_shape != "auto":
        VSHAPE = _parse_amg_shape(a.amg_shape)
    import ttfluid.resident.trace  # noqa: E402
    if a.amg_chunk is not None:
        import ttfluid.resident.sa  # noqa: E402
        ttfluid.resident.sa.CHUNK = a.amg_chunk
    ttfluid.resident.trace.FIELD_MAJOR = bool(a.hlate)
    ttfluid.resident.krylov.CG1 = bool(a.cg1)
    ttfluid.resident.krylov.BJOINT = bool(a.bjoint)
    ttfluid.resident.krylov.USOLVE = a.usolve
    if not a.floor:
        ttfluid.solver.linsolve.FLOOR = 0.0
    ttfluid.resident.krylov.TSOLVE = a.tsolve
    ttfluid.resident.krylov.UCAD = a.ucad
    ttfluid.resident.krylov.UOMEGA = a.uomega
    ttfluid.resident.krylov.UBREAK = bool(a.usolve_break)
stamp("python imports done")

t0 = time.time()
# the flags that shape the lowering and the encoding: a --load must carry the ones its --save had
LOWER = {k: getattr(a, k) for k in ("what", "n", "case", "mesh", "layout", "tiles", "l1", "red2", "strips", "fuse", "redm", "red2_joint", "sched",
                                    "hoist", "jointred", "fold1", "fusepart", "gsplit", "wplace", "bcast", "cg1", "page", "tabstream",
                                    "bgather", "bscal", "bjoint", "cap")}
if a.phase_levels:
    a.phase = True
    LOWER["phase_levels"] = True
if a.phase:
    LOWER["phase"] = True
if a.blocks:
    LOWER["blocks"] = True
if a.tsort:   # images and --save files from before the flag have unsorted tables, so 0 stays out of LOWER
    LOWER["tsort"] = 1
if a.tabdense:
    LOWER["tabdense"] = a.tabdense
if a.floor:   # likewise: an image from before the flag is the program of --floor 0
    LOWER["floor"] = 1
# flags added since: in LOWER only when not at their default, so an image or --save without them still matches
LOWER.update({k: getattr(a, k) for k in ("cse", "dedup", "narrow", "amg", "amg_kind", "amg_shape", "amg_stack", "amg_vec", "ptiles", "lsched", "sliced", "amg_smoothed", "amg_lag",
                                         "amg_lag_warm", "amg_depth", "amg_min_core", "amg_global", "amg_chunk", "hlate", "hre", "gtile", "vpre", "vpost", "vcoarse", "vgamma", "forces", "pseg", "lsplit", "span", "hpack", "gsmin", "gbatch", "order", "span_homes", "tdefer", "kfold", "kfold_broken", "deadpass", "deadpass_broken", "usolve", "tsolve", "ucad", "uomega", "usolve_break", "reuse_gu") if getattr(a, k) != (0 if ap.get_default(k) is None else ap.get_default(k))})
assert a.pseg < 3 or a.tabstream, "--pseg 3, 4 patch many pages per stream: the reader does that with --tabstream only"
ELL_ORDER = slot_order(a.layout, a.order)   # of every per-slot array: the trace, the images, a state's phi
IMG = None

def diverged(rows):
    """The first history row with a value that is not finite, or None. The device program ends after that row
    (resident/program.py), so it is the last one; DIVERGED on stdout names the iteration and the fields."""
    for q, r in enumerate(rows):
        bad = sorted(k for k, v in r.items() if not np.isfinite(v))
        if bad:
            print("DIVERGED: outer iteration %d of this run: %s not finite (%s); the program stopped there" % (
                q + 1, ", ".join(bad), " ".join("%s=%s" % (k, r[k]) for k in r if not k.startswith("its"))), flush=True)
            return dict(row=q + 1, outer=r.get("outer"), fields=bad)
    return None


diverged_cases = []   # --cases: the cases whose run diverged; they decide the exit status once every case has its line


def mcache_open(mode):   # a --mcache path ending in .zst is read and written as a zstd stream (Small k4: 121 GB raw)
    if not a.mcache.endswith(".zst"):
        return open(a.mcache, mode)
    import io
    import zstandard
    f = open(a.mcache, mode)
    if mode == "rb":
        return io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True, closefd=True), 1 << 24)
    return zstandard.ZstdCompressor(level=3, threads=6).stream_writer(f, closefd=True)

if a.from_images:   # the device run from per-chip images (lower/image_dev.py): no lowering, chip-by-chip upload
    from ttfluid.lower import image_dev, run_cache  # noqa: E402
    _IMAGES_PIN = run_cache.pin(a.from_images)   # a lowering cache's prune leaves these images alone while this run reads them
    assert a.noemu or a.ref, "--from-images: no lowering to emulate (--noemu, or --ref a saved reference)"
    IMG, m, E, gtab, info, cells, place, SHS, NSH = image_dev.setup(a.from_images, LOWER, K, P, R, C)
    if a.state_in and "deltaT" in E.out_names:
        # the time step and the averaged time are scalars of the program, not state: a restart would begin again at
        # the case file's deltaT and repeat setInitialDeltaT
        sys.exit("--state-in: a run with adjustTimeStep cannot start from a saved state on the device yet")
    ttfluid.resident.encode.WIDE = a.wide or m.T > 64   # the images were lowered so (below)
    if LOWER["page"] != a.page:   # --l1 auto raised --page at the lowering (setup took the images' value)
        a.page = LOWER["page"]
        print("images lowered with --page %d: code ring raised" % a.page, flush=True)
    if IMG.shared["flags"].get("phase") and not a.phase:   # images lowered with --phase carry the markers: run with CFD_PHASE
        a.phase = True
        print("images lowered with --phase: CFD_PHASE on", flush=True)
    if a.tsort is None:   # CFD_TSORT reads four entries per cached tile: only right on tables lowered sorted
        a.tsort = int(IMG.shared["flags"].get("tsort", 0))
    if a.tabdense is None:
        a.tabdense = int(IMG.shared["flags"].get("tabdense", 0))
    for k, v in LOWER.items():   # a flag this run left unset or auto: the value the images were lowered with
        if getattr(a, k, v) in (None, "auto") and v not in (None, "auto"):
            setattr(a, k, v)
    if a.bscal and OS_AUTO and a.arch in ("bh", "bh12"):
        a.os = max(a.os, 1)
    mp = m.maps
    NPL = len(getattr(mp, "plans", [None]))
    chip = lambda g: g // P
    LINKS = [int(x) for x in a.links.split(",")]
    assert a.rlink not in LINKS and all(v["lane"] < len(LINKS) for v in gtab.values()), \
        ("--links: one per gateway lane the images were lowered with (--gw), the reduce on its own --rlink", LINKS, a.rlink)
    pid_at = {cells[place[k]]: k for k in range(K)}
    print("images %s: %s" % (a.from_images, json.dumps(info)), flush=True)
    stamp("images set up")
    assert not a.tabstream or m.ndram, "--tabstream streams pages: it needs DRAM-homed vectors (--l1)"
    assert not a.page or E.loop_pages < a.page, f"a tile loop spans {E.loop_pages} code pages: --page must exceed it"
    NMAX = E.n_maxop()
    if a.nwin and a.nwin < NMAX + 255:
        a.nwin = -(-(NMAX + 255) // 256) * 256
        print("--nwin raised to %d words (longest N op %d)" % (a.nwin, NMAX), flush=True)
else:
    CACHE = None
    if a.load:
        with open(a.load, "rb") as f:
            saved, prog, m, E = pickle.load(f)
        saved = {**{k: ap.get_default(k) for k in LOWER}, **saved}   # a key added since the --save had its default
        if "floor" in LOWER:
            saved.setdefault("floor", 0)   # except this one: a --save from before --floor is the program of --floor 0
        if a.l1 == "auto" and saved.get("l1") == "auto" and saved["page"] != a.page:
            # --l1 auto sized the code ring at the lowering (raised, shrunk or disabled --page): the file carries it
            a.page = LOWER["page"] = saved["page"]
            print("--load: lowered with --page %d (--l1 auto)" % a.page, flush=True)
        if a.usolve == "auto":   # the lowering resolved --usolve auto for the case's mesh
            a.usolve = LOWER["usolve"] = saved["usolve"]
        if _auto_hoist and saved["hoist"] != a.hoist:   # the lowering resolved the --hoist default (a part=chip AMG shape)
            a.hoist = LOWER["hoist"] = saved["hoist"]
        if _auto_tabdense and "tabdense" in LOWER and not saved.get("tabdense"):   # the lowering turned dense tables off (part=chip)
            a.tabdense = 0
            LOWER.pop("tabdense"), saved.pop("tabdense", None)
        assert saved == LOWER, ("--load: lowering flags differ from the --save", {k: (saved[k], LOWER[k]) for k in LOWER if saved[k] != LOWER[k]})
        print("loaded %s in %.1f s" % (a.load, time.time() - t0), flush=True)
    elif a.mcache and os.path.exists(a.mcache):
        with mcache_open("rb") as f:
            saved, prog, m = pickle.load(f)
        saved, low = ({k: v for k, v in d.items() if k not in ("tsort", "tabdense")} for d in (saved, LOWER))   # tsort/tabdense are in the encoding, not the Machine
        assert saved == low, ("--mcache: lowering flags differ", {k: (saved.get(k), low[k]) for k in low if saved.get(k) != low[k]})
        print("machine from %s in %.1f s" % (a.mcache, time.time() - t0), flush=True)
    else:
        def placed(mesh, core=[], _stage=True):   # the cores' partition, once; on a mesh of chips it must place (chip blocks one hop apart)
            if not core:
                if _stage:
                    with ST("partition"):
                        core.append(ttfluid.resident.machine.rcb(mesh.C, K * P, chips=CHIPS, faces=ttfluid.resident.machine.mesh_faces(mesh)))
                else:
                    core.append(ttfluid.resident.machine.rcb(mesh.C, K * P, chips=CHIPS, faces=ttfluid.resident.machine.mesh_faces(mesh)))
                if K > 1:
                    from ttfluid.resident import chipplan
                    nI = mesh.nInternalFaces
                    chipplan.place_blocks(chipplan.chip_adjacency(core[0] // P, mesh.owner[:nI], mesh.neighbour, K), K, R, C)
                    print("placement ok: %d chip blocks one-hop on %dx%d" % (K, R, C), flush=True)
            return core[0]

        def trace():   # case read, one SIMPLE iteration traced: all the solver's work, none of the machine's
            if a.broken_arm == "ddt-old":
                from ttfluid.solver.ops import EllOps
                ddt = EllOps.ddt
                EllOps.ddt = lambda self, field, rDeltaT, old, c=1.0: ddt(self, field, rDeltaT, 0.0 * old, c)
                print("BROKEN ARM ddt-old: this run is a control and must fail its accuracy gate", flush=True)
            if a.broken_arm in ("no-compression", "no-limiter"):
                from ttfluid.solver.inter import InterFoam
                setattr(InterFoam, {"no-compression": "compress", "no-limiter": "limit"}[a.broken_arm], False)
                print(f"BROKEN ARM {a.broken_arm}: this run is a control and must fail its accuracy gate", flush=True)
            if a.broken_arm == "no-smoothing":
                from ttfluid.solver.inter import InterFoam
                InterFoam.smoothing = False
                print("BROKEN ARM no-smoothing: this run is a control and must fail its accuracy gate", flush=True)
            if a.broken_arm == "no-sst":
                import ttfluid.solver.inter as inter
                inter.turbulence_model = lambda path: "laminar"
                print("BROKEN ARM no-sst: this run is a control and must fail its accuracy gate", flush=True)
            if a.broken_arm == "no-ddes":
                from ttfluid.solver.turbulence import KOmegaSSTDDES, SpalartAllmarasDDES
                SpalartAllmarasDDES.ddes_fd_scale = 0.0
                KOmegaSSTDDES.ddes_fd_scale = 0.0
                print("BROKEN ARM no-ddes: this run is a control and must fail its accuracy gate", flush=True)
            from ttfluid.lower import mesh_cache
            from ttfluid.lower.cache import Cache as _MeshCache
            meshes = CACHE if CACHE is not None else a.mesh_cache and _MeshCache(a.mesh_cache, a.min_free_gb, omit=("hashseed",), keep_gb=a.cache_keep_gb)
            with ST("case"), (mesh_cache.cached(meshes) if meshes else _nullcontext()):
                s = SimpleFoam(a.case, backend="ell", dtype=np.float32, log=lambda *x: None,
                               ell_order=ELL_ORDER, **H_REF)
            if a.layout == "rcb" and K > 1:
                placed(s.mesh)   # before the trace: an unplaceable partition used to surface at plan(), an hour in
            if a.forces and hasattr(s, "alpha"):   # interFoam: the forces function's own sums after each step (Fpx .. Fvz)
                s.step_hook = s.force_hook(a.forces)
            elif a.forces:
                from ttfluid.solver.forces import coeff_hook
                s.force_hook = coeff_hook(s, a.forces)
            # raw polyMesh geometry is only needed during SimpleFoam.__init__ (mesh + wall distance + force_hook);
            # drop it before trace() so 65 M-cell meshes do not carry points/faces/allCf/allSf through AMG + build.
            s.mesh.points = s.mesh.face_offsets = s.mesh.face_points = s.mesh.allCf = s.mesh.allSf = None
            with ST("trace"):
                _mclass = None
                if a.usolve == "auto" or (a.amg and a.amg_kind == "matched" and a.amg_shape == "auto"):
                    from ttfluid.device.amg_auto import PISO, auto_usolve, face_anisotropy
                    from ttfluid.solver.supported import application as _case_app
                    _is_2d = (not all(s.mesh.solutionD)) or (s.ops.e.S <= 4)
                    _app = _case_app(a.case)
                    _aniso = 1.0 if _is_2d or _app not in PISO else face_anisotropy(
                        s.mesh.owner, s.mesh.neighbour, s.mesh.magSf, s.mesh.deltaCoeffs)
                    _mclass = (_app, _is_2d, _aniso)
                if a.usolve == "auto":
                    a.usolve = LOWER["usolve"] = auto_usolve(*_mclass)
                    from ttfluid.resident import krylov as _krylov   # trace() imports ttfluid.* below: no bare name here
                    _krylov.USOLVE = a.usolve
                    print("--usolve %s: auto" % a.usolve, flush=True)
                if a.what == "synth":
                    from ttfluid.resident.synth import synth
                    prog = synth(s, a.n)
                elif a.amg:
                    assert a.layout == "rcb", "--amg: rcb (the owner below is Machine's rcb)"
                    _vshape = VSHAPE
                    _amg_stack = a.amg_stack
                    _amg_lag = a.amg_lag
                    _amg_lag_warm = a.amg_lag_warm
                    if a.amg_kind == "matched" and a.amg_shape == "auto":
                        from ttfluid.device.amg_auto import auto_amg_shape
                        _app, _is_2d, _aniso = _mclass
                        _spec, _want_stack, _amg_lag, _amg_lag_warm, _chunk = auto_amg_shape(
                            _app, _is_2d, a.tabstream, len(s.mesh.C), _amg_lag, _amg_lag_warm, a.amg_chunk, aniso=_aniso)
                        if _chunk is not None:
                            import ttfluid.resident.sa
                            ttfluid.resident.sa.CHUNK = _chunk
                        if _want_stack and not _amg_stack:
                            _amg_stack = True
                            if _auto_jointred:
                                a.jointred = LOWER["jointred"] = 0
                                import ttfluid.resident.krylov as _krylov
                                _krylov.JOINT = False
                        _vshape = _parse_amg_shape(_spec)
                    if _auto_hoist and a.hoist and (_vshape or {}).get("part") == "chip":
                        # hoisted halos around chip-wide (cross-core) AMG levels never finish on the device
                        # (conicalDiffuser 3M, Wave 30): the default stays off for these shapes
                        a.hoist = LOWER["hoist"] = 0
                        print("--hoist 0: chip-wide AMG shape", flush=True)
                    if _auto_tabdense and a.tabdense and (_vshape or {}).get("part") == "chip":
                        # dense tables under a chip-wide AMG cycle leave p at its start state on the device
                        # (conicalDiffuser 3M, Wave 30; also with the AMG zero-fill twins off): the default stays off
                        a.tabdense = 0
                        LOWER.pop("tabdense", None)
                        print("--tabdense 0: chip-wide AMG shape", flush=True)
                    prog = build(s, a.n, phase=2 if a.phase_levels else a.phase, amg_owner=placed(s.mesh), amg_kind=a.amg_kind, amg_smoothed=a.amg_smoothed,
                                 amg_stack=_amg_stack, amg_lag=_amg_lag, amg_lag_warm=_amg_lag_warm, amg_chip_cores=None if a.amg_global else P,
                                 amg_depth=a.amg_depth, amg_min_core=a.amg_min_core, amg_vshape=_vshape, reuse_gu=bool(a.reuse_gu))
                else:
                    prog = build(s, a.n, phase=a.phase, reuse_gu=bool(a.reuse_gu))
            # drop float64 face/metric geometry no longer needed after trace (Machine uses C, owner, neighbour, patches;
            # grid_lanes uses Sf only for box/boxu ordering)
            if not a.cache:
                s.mesh.Cf = s.mesh.magSf = s.mesh.deltaCoeffs = s.mesh.nonOrthDeltaCoeffs = s.mesh.weights = None
                if a.order not in ("box", "boxu"):
                    s.mesh.Sf = None
            return s.mesh, prog

        import ttfluid.resident.machine
        if a.cache:   # the stage's key: every flag, file, environment variable and source file the trace reads (lower/cache.py)
            from ttfluid.lower import cache as lcache
            TRACE_FLAGS = ("what", "n", "layout", "mesh", "strips", "blocks", "arch", "cores", "phase", "phase_levels", "amg", "amg_kind", "amg_shape", "amg_smoothed", "amg_stack", "amg_lag", "amg_lag_warm",
                           "amg_global", "amg_depth", "amg_min_core", "amg_chunk", "vpre", "vpost", "vcoarse", "vgamma", "jointred", "cg1", "bjoint", "hlate", "usolve", "tsolve", "ucad", "uomega", "usolve_break", "reuse_gu", "floor")
            with ST("cache key"):
                key = dict({k: getattr(a, k) for k in TRACE_FLAGS}, ell_order=ELL_ORDER,
                           case=lcache.tree_digest(a.case),
                           forces=a.forces and [a.forces.rsplit(":", 1)[-1], ":" in a.forces and lcache.tree_digest(a.forces.rsplit(":", 1)[0])],
                           owner=a.owner and lcache.tree_digest(a.owner), env={k: v for k, v in os.environ.items() if k.startswith(("CFD_AMG", "WM_PROJECT"))},
                           source=lcache.source_digest(["ttfluid.solver", "ttfluid.resident.trace", "ttfluid.resident.program", "ttfluid.resident.krylov",
                                                        "ttfluid.resident.sa", "ttfluid.resident.amg", "ttfluid.resident.synth",
                                                        "ttfluid.device.amg_auto"]),
                           rcb=a.amg and lcache.source_digest(["ttfluid.resident.machine"]))   # --amg aggregates on the cores' partition
            CACHE = lcache.Cache(a.cache, a.min_free_gb, omit=a.cache_omit.split(","), keep_gb=a.cache_keep_gb)
            # the sizes this exact line came to before: a refusal that took the whole lowering to reach is raised here instead
            NOT_SIZES = ("images", "save", "mcache", "stages", "cache", "cache_omit", "cache_keep_gb", "min_free_gb", "preflight", "workers", "workers_break") + (() if a.l1 == "auto" else ("l1_bytes",))
            SIZES = lcache.Sizes(CACHE, dict(trace=key, flags={k: v for k, v in vars(a).items() if k not in NOT_SIZES},
                                             source=lcache.source_digest(["ttfluid", "ttfluid.resident", "ttfluid.lower", "ttfluid.device"])),
                                 dict(case=key["case"], cores=K * P))
            known = SIZES.known()
            if known:
                print("sizes of this line from an earlier lowering:", json.dumps(known), flush=True)
            if known.get("cb_bytes", 0) > a.l1_bytes and (a.images or a.preflight):
                raise SystemExit("error: CB bytes %d over --l1-bytes %d (halo %d B): more chips or a smaller case (this line lowered to that before)" % (known["cb_bytes"], a.l1_bytes, known["halo_bytes"]))
            if known.get("image_bytes") and a.images:
                check_free(a.images, known["image_bytes"], a.min_free_gb)
            if known.get("peak_gb", 0) > lcache.mem_available_gb():
                raise SystemExit("error: this lowering peaks at %.1f GB resident and the host has %.1f GB available" % (known["peak_gb"], lcache.mem_available_gb()))
            if a.preflight and known.get("image_bytes"):   # every size of this line is known and none refuses
                check_free(a.images or ".", known["image_bytes"], a.min_free_gb)
                sys.exit(print("preflight ok: CB bytes %d of %d, image %.2f GB on disk, peak resident %.1f GB (this line lowered to that before, in %d s)" % (
                    known["cb_bytes"], a.l1_bytes, known["image_bytes"] / 1e9, known["peak_gb"], known["s"]), flush=True))
            if not a.owner:   # the cores' partition is a stage of its own, keyed by the points and faces it cuts: a changed trace keeps it
                import inspect
                _rcb, _busy = ttfluid.resident.machine.rcb, []

                def rcb(xyz, P, chips=None, faces=None):
                    if _busy:   # rcb's own recursion into the strips
                        return _rcb(xyz, P, chips, faces)
                    _busy.append(1)
                    try:
                        k = dict(P=P, chips=chips, xyz=lcache.array_digest(xyz), faces=faces and [lcache.array_digest(f) for f in faces], source=inspect.getsource(_rcb))
                        return CACHE.get("partition", k, lambda: _rcb(xyz, P, chips, faces))
                    finally:
                        _busy.pop()
                ttfluid.resident.machine.rcb = rcb
            with ST("trace stage"):
                mesh, prog = CACHE.get("trace", key, trace)
        else:
            mesh, prog = trace()
        if a.layout == "rcb" and K > 1:
            placed(mesh)   # a cached trace does not vouch for today's partition
        ST.methods(ttfluid.resident.machine, ["cse"])
        ST.methods(Machine, ["_sliced", "_lower", "_fetches", "_split_gathers", "_halos", "_segments", "_scratch", "_allocate", "place"])
        ST.methods(ttfluid.resident.machine.Maps, ["finish"])
        ST.methods(ttfluid.resident.machine.Layout, ["__init__"])
        with ST("machine"):
            _own = placed(mesh) if a.layout == "rcb" else None
            _tiles = (2 if (a.tabstream and not a.tiles) else a.tiles)
            m = Machine(prog, mesh, K * P, layout=a.layout, tiles=_tiles, chip_cores=P, red2=None if a.red2 < 0 else bool(a.red2), chip_line=CHIP_LINE,
                        l1_vec=None if a.l1 in (None, "auto") else int(a.l1), fuse=a.fuse, redm=bool(a.redm), red2_joint=bool(a.red2_joint), sched=a.sched, hoist=bool(a.hoist),
                        joint_red=bool(a.jointred), fold1=bool(a.fold1), fusepart=bool(a.fusepart), gsplit=bool(a.gsplit), wplace=a.wplace,
                        bcast_run=bool(a.bcast), bgather=bool(a.bgather), bscal=bool(a.bscal), scratch_cap=a.cap, narrow=a.narrow,
                        amg_vec=a.amg_vec, ptiles=a.ptiles, lsched=a.lsched, sliced=a.sliced, dedup=a.dedup, cse_ir=a.cse, hlate=bool(a.hlate), hre=a.hre, pseg=a.pseg, span=a.span, lsplit=a.lsplit, order=a.order, hpack=bool(a.hpack), gsmin=a.gsmin, gbatch=bool(a.gbatch), span_homes=bool(a.span_homes), tdefer=bool(a.tdefer), kfold=bool(a.kfold), deadpass=bool(a.deadpass), deadpass_broken=a.deadpass_broken, workers=a.workers, owner=_own, zero_tiles=bool(a.tabstream and a.tabdense and not a.wide))
        if (a.images or a.preflight) and not (a.save or a.mcache):
            del mesh
            import gc
            gc.collect()
        if a.gdump:
            from ttfluid.tools import gcensus
            gcensus.dump(m, prog, a.gdump, [int(x) for x in a.gdump_cores.split(",")] if a.gdump_cores else list(range(0, P, 11)))
            sys.exit(0)
        if a.cx:
            from ttfluid.tools import const_census
            const_census.save_x(const_census.extract(LOWER, prog, m, [int(c) for c in a.cx_cores.split(",")]), a.cx)
            sys.exit(print("census extract -> %s at %.1f s" % (a.cx, time.time() - t0), flush=True))
        if a.mcache:   # the Machine before encoding: an encode-only rerun skips the lowering (Small k1: 17 min, 98 GB)
            import cloudpickle
            with mcache_open("wb") as f:
                cloudpickle.dump((LOWER, prog, m), f, protocol=5)
            print("machine cached to %s at %.1f s" % (a.mcache, time.time() - t0), flush=True)
    if a.solve_census:
        from ttfluid.tools import solve_census
        Path(a.solve_census).write_text(json.dumps(solve_census.report(prog, m, [int(c) for c in a.sc_cores.split(",")], a.gcache if a.gcache >= 0 else m.T + 1), indent=1))
        sys.exit(print("solve census -> %s at %.1f s" % (a.solve_census, time.time() - t0), flush=True))
    mp = m.maps
    chip = lambda g: g // P
    NPL = len(getattr(mp, "plans", [None]))
    _has_rb = any(pq["space"] in ("rb_r", "rb_b") for pq in getattr(mp, "plans", [])[1:])
    for q, pq in enumerate(getattr(mp, "plans", [])[1:], 1):    # without --amg-global coarse plans stay inside a chip
        xs = [(j, i) for (j, i) in pq["send"] if chip(j) != chip(i)]
        assert a.amg_global or pq["space"] in ("rb_r", "rb_b") or not xs, ("halo plan %d (%s) crosses chips" % (q, pq["space"]), xs[:4])


    # ---- the chips' halo plan: gateways, shadows, placement (ttfluid.resident.chipplan, shared with the per-chip lowering)
    from ttfluid.resident import chipplan  # noqa: E402
    cross = {(j, i): (mp.recv_off[(j, i)], len(mp.send[(j, i)])) for (j, i) in mp.send if chip(j) != chip(i)}
    extra_plans = None
    if (a.amg_global or _has_rb) and NPL > 1:
        extra_plans = [
            ({(j, i): (pq["recv_off"][(j, i)], len(pq["send"][(j, i)])) for (j, i) in pq["send"] if chip(j) != chip(i)},
             pq["hmax"],
             {key: (pq["recv_off"][key], len(pq["send"][key])) for key in pq["send"]})
            for pq in mp.plans[1:]
        ]
    pl = chipplan.plan(cross, K, P, R, C, gw=a.gw, nsh=a.nsh, nhalo=m.nhalo,
                       hmax=mp.plans[0]["hmax"] if NPL > 1 else mp.hmax,
                       runs={key: (mp.recv_off[key], len(mp.send[key])) for key in mp.send},
                       extra_plans=extra_plans)
    pairs, nbrs, gw, lane, place, cells = pl["pairs"], pl["nbrs"], pl["gw"], pl["lane"], pl["place"], pl["cells"]
    LINKS = [int(x) for x in a.links.split(",")]
    assert a.gw <= len(LINKS) and a.rlink not in LINKS, ("--gw needs one link per gateway, the reduce has its own", a.gw, LINKS, a.rlink)
    pid_at = {cells[place[k]]: k for k in range(K)}

    assert a.page & (a.page - 1) == 0, "--page: a power of 2"
    SHS, NSH = pl["SHS"], pl["NSH"]            # words per shadow region, shadow regions (ttfluid.resident.chipplan)
    gw_pad = 64
    if pl["nplans"] > 1 and pl["gtab"]:
        from ttfluid.lower import image_dev as _idev  # noqa: E402
        _xy0 = [0] * P
        gw_pad = max(64, max(len(_idev.gw_words(v, _xy0, P)) for v in pl["gtab"].values()))


    def cb_bytes(E, full_gcache=False):
        mm = E.m
        pad = lambda n: -(-n // 16) * 64
        _tokd = 16 if not a.gtile else 64
        _kw = -(-K * P // 4) * 4
        _bw = 4 * (3 if mm.redm else 1) * (-(-max(K, P) // 4) * 4) + 16 if mm.red2 else 8 * _kw + 16
        _gb = 1024 if 1024 + 32 * P <= 4000 else 4096
        _rb = 4096 if _gb == 1024 else _gb + 32 * P
        _e0 = _rb + 2 * _bw
        _syncb = -(-(_e0 + 1600 + 16 + 256 + 256 + 64) // 64) * 64
        fixed = 16384 + 7 * _tokd * 32 + 32 + 4096 + -(-mm.hwords * 4 // 64) * 64
        _r0 = a.ring if a.ring else (8 if a.arch in ("bh", "bh12") and a.tabstream and mm.ndram and not ttfluid.resident.encode.WIDE else 4)
        _asym_cb = (a.ring == 0 and a.arch in ("bh", "bh12") and a.tabstream and mm.ndram and mm.T > 16 and not ttfluid.resident.encode.WIDE)
        _ro0 = 4 if _asym_cb else _r0
        _l1_hi = (a.l1 == "auto" and a.l1_bytes >= 1_000_000) or (a.l1 is not None and a.l1.isdigit() and int(a.l1) >= 12)
        _gc0 = a.arch in ("bh", "bh12") and a.tabstream and mm.T <= 16 and _l1_hi and not ttfluid.resident.encode.WIDE
        gc = a.gcache if a.gcache >= 0 else (0 if _gc0 else ((mm.T if _asym_cb else mm.T + 1) if full_gcache else min(6, mm.T + 1)))
        _rs_extra = 16 * DA if (_asym_cb and gc > 0) else 32 * DA
        rings = (_r0 * (4096 + DA) + _ro0 * 4096 + 4096 + _rs_extra) if mm.ndram else 256
        _xr_fh = (64 + 64) if K == 1 else (512 + 2 * K * (16 if mm.red2 else 12 * PP) + 512)
        mesh = _syncb + _xr_fh + NSH * SHS * 4
        _bwin_cb = 2048 if (mm.ndram and (ttfluid.resident.encode.WIDE or mm.T > 16) and len(E.b) > 2048) else 0
        _bbytes_cb = min(pad(len(E.b)), _bwin_cb * 4) if _bwin_cb else pad(len(E.b))
        code = (a.page * 1024 if a.page else pad(len(E.c))) + _bbytes_cb + (a.nwin * 4 if a.nwin else pad(len(E.n)))
        ts = 2 * (4096 + 2560) if E.tab_stream else 0
        return mm.ntiles * 4096 + code + pad(E.tab.shape[1] + gw_pad) + fixed + rings + mesh + gc * 4096 + ts + (0 if mm.ndram else 2048 * min(a.narrow, 2))


    ttfluid.resident.encode.WIDE = a.wide or m.T > 64   # over 65,536 lanes a core: 22-bit gather entries (ttfluid/resident/encode.py)
    assert a.tabstream or not ttfluid.resident.encode.WIDE, "T=%d > 64 needs --tabstream" % m.T
    if ttfluid.resident.encode.WIDE and a.tabdense:
        print("WIDE (T=%d > 64): disabling --tabdense %d (dense tables are 16-bit only)" % (m.T, a.tabdense), flush=True)
        a.tabdense = 0
        LOWER.pop("tabdense", None)
    assert not (ttfluid.resident.encode.WIDE and a.gtile), "--gtile hands over 16-bit gather entries: not with wide ones"
    stream_chips = bool((a.images or a.preflight) and not (a.save or a.load))
    if not a.load:
        ST.methods(Encoded, ["_tables", "_arena"])
        import ttfluid.resident.tabstream
        ST.methods(ttfluid.resident.tabstream, ["stream"])
        _defer_ts = bool(_auto_tabpin and a.tabstream and not ttfluid.resident.encode.WIDE)
        def _enc(probe=False, tab_pin=None):
            return Encoded(m, page=bool(a.page), pdev=P, tab_stream=a.tabstream, tab_sort=bool(a.tsort), phase=getattr(prog, "phase_at", None), gtile=bool(a.gtile), tab_dense=a.tabdense, tab_break=a.tabdense_break, arena=not stream_chips, kfold_broken=a.kfold_broken, evict=CACHE.evict if CACHE is not None else None, workers=a.workers, tab_pin=a.tabpin if tab_pin is None else tab_pin, probe=probe, defer_stream=(_defer_ts and not probe and tab_pin is None))

        _tab_res = 100_000 if (_auto_tabpin and a.arch in ("bh", "bh12") and m.T > 1 and not ttfluid.resident.encode.WIDE) else 0
        _l1_tgt = a.l1_bytes - _tab_res
        # Sizing probes skip deadpass/kfold/arena/blob-sorting (cb_bytes is a lower bound on the full encode, so any k
        # that fails a probe cannot fit full; the chosen k is then built full once and re-checked).
        _can_probe = (a.l1 == "auto" and not a.tscheck and not a.tabpin
                      and (m.ntiles * 4096 > _l1_tgt
                           or (bool(a.page) and a.l1_bytes >= 1_000_000 and not ttfluid.resident.encode.WIDE)))
        with ST("encode"):
            E = _enc(probe=_can_probe)

        def fit_page(E):   # --l1 auto sizes the code ring too: it must hold the longest tile loop at once
            if a.l1 == "auto" and a.page:
                if E.loop_pages >= a.page:
                    while E.loop_pages >= a.page:
                        a.page *= 2
                    LOWER["page"] = a.page   # the images carry the ring they need
                    print("l1 auto: --page raised to %d (a tile loop spans %d code pages)" % (a.page, E.loop_pages), flush=True)
                elif a.l1_bytes >= 1_000_000 and a.page > 8 and E.loop_pages < a.page // 2:
                    while a.page > 8 and E.loop_pages < a.page // 2:
                        a.page //= 2
                    LOWER["page"] = a.page
                    print("l1 auto: --page shrunk to %d (a tile loop spans %d code pages)" % (a.page, E.loop_pages), flush=True)

        if a.l1 == "auto" and a.page and a.l1_bytes >= 1_000_000 and not ttfluid.resident.encode.WIDE and len(E.c) * 4 <= 128_000:
            a.page = 0
            LOWER["page"] = 0
            if not _can_probe or cb_bytes(E, full_gcache=True) <= _l1_tgt:
                E = _enc(probe=False)
                _can_probe = False
            print("l1 auto: --page disabled (%d B C-code fits in L1)" % (len(E.c) * 4), flush=True)
        fit_page(E)
        # --l1 auto budgets the T + 1 gather-cache slots the run resolves an auto cache to. On WIDE (T > 64) the run keeps
        # at least T (GC_DM) and shrinks the DRAM ring to make room, so budgeting 6 there let the search take an L1 vector
        # slot that hung the one-chip HPC_motorbike Small run (ring 2).
        if a.l1 == "auto" and cb_bytes(E, full_gcache=True) > _l1_tgt:   # as run_vm.py: as many vector slots in L1 as fit
            _cb_non_arena = cb_bytes(E, full_gcache=True) - m.ntiles * 4096
            k = max(0, int((_l1_tgt - _cb_non_arena) // 4096 - m.nsmall) // m.T)
            if k < 6:
                # Below 6 slots the budget is a.l1_bytes (no _tab_res deduction); also non-arena CBs (halo, bwin) can shrink on place.
                k = min(5, max(0, int((a.l1_bytes - _cb_non_arena) // 4096 - m.nsmall) // m.T))
            limit = lambda k: _l1_tgt if k >= 6 else a.l1_bytes
            _failed_min = [1 << 30]
            _said = [None]   # the slot count of the last "vector slots in L1" line: the search ends on its answer

            def at_probe(k):
                m.place(k, print)
                Ep = _enc(probe=True)
                fit_page(Ep)
                cb = cb_bytes(Ep, full_gcache=True)
                return cb <= limit(k) or k == 0, Ep, cb

            def at_full(k):   # lower with k vector slots in L1: (fits, encoding, CB bytes)
                m.place(k, print)
                Ef = _enc(probe=False)
                fit_page(Ef)
                cb = cb_bytes(Ef, full_gcache=True)
                print("l1 auto: %d vector slots in L1, CB bytes %d" % (k, cb), flush=True)
                _said[0] = k
                ok = cb <= limit(k) or k == 0
                if not ok and k < _failed_min[0]:
                    _failed_min[0] = k
                return ok, Ef, cb

            def _keep():
                kept = m.keep()
                return lambda: m.back(kept)

            if _can_probe:
                k, _ = most_slots(at_probe, k, m.T, limit)
                E = _enc(probe=False)
                fit_page(E)
                cb = cb_bytes(E, full_gcache=True)
                print("l1 auto: %d vector slots in L1, CB bytes %d" % (k, cb), flush=True)
                _said[0] = k
                if cb > limit(k) and k > 0:
                    k, E = most_slots(at_full, k - 1, m.T, limit, keep=_keep)
            else:
                k, E = most_slots(at_full, k, m.T, limit, keep=_keep)
            # most_slots stops at the first fit; below 6 slots a placement can shrink non-arena CBs, so climb while the
            # next slot still fits and no larger k already failed (k=2 motorbike Small recovers l1_vec=2 this way).
            while m.ndram > 0 and k + 1 < min(6, _failed_min[0]) and cb_bytes(E, full_gcache=True) + m.T * 4096 <= a.l1_bytes + 65536:
                # one more slot, tried and put back if it does not fit: the probe's CB bytes are a lower bound on the
                # full encoding's, so a failed probe needs no full encoding, and the kept machine needs no second one
                kept = m.keep()
                up = (False,) if _can_probe and not at_probe(k + 1)[0] else at_full(k + 1)
                if not up[0]:
                    m.back(kept)
                    print("l1 auto: %d vector slots do not fit, %d kept" % (k + 1, k), flush=True)
                    break
                k, E = k + 1, up[1]
            if _said[0] != k:   # a step up that did not fit was put back (keep/back): name the kept count last
                print("l1 auto: %d vector slots in L1, CB bytes %d" % (k, cb_bytes(E, full_gcache=True)), flush=True)
        elif _can_probe:
            E = _enc(probe=False)
            fit_page(E)
            if cb_bytes(E, full_gcache=True) > _l1_tgt:
                k = max(0, int((_l1_tgt - (cb_bytes(E, full_gcache=True) - m.ntiles * 4096)) // 4096 - m.nsmall) // m.T)
                limit = lambda k: _l1_tgt if k >= 6 else a.l1_bytes

                def at_full(k):
                    m.place(k, print)
                    Ef = _enc(probe=False)
                    fit_page(Ef)
                    cb = cb_bytes(Ef, full_gcache=True)
                    print("l1 auto: %d vector slots in L1, CB bytes %d" % (k, cb), flush=True)
                    return cb <= limit(k) or k == 0, Ef, cb

                k, E = most_slots(at_full, k, m.T, limit)
        if a.l1 == "auto" and a.tabstream and not m.ndram and m.nvec > 0:
            k_min = max(0, sum(m.vsize0) // m.T - 1)
            m.place(k_min, print)
            E = _enc(probe=False)
            fit_page(E)
        if _auto_tabpin and E.tab_stream is not None and not ttfluid.resident.encode.WIDE:
            _cb_now = cb_bytes(E, full_gcache=True)
            _tabpin_cap = a.l1_bytes
            _spare = max(0, _tabpin_cap - _cb_now)
            _pin_w = min(160000, max(0, _spare - 64) // 4)
            if _pin_w >= 256:
                a.tabpin = _pin_w
                from ttfluid.resident import tabstream as _ts_pin
                if _ts_pin.RUNSTATS is None and hasattr(E, "tab_cursor") and hasattr(E, "finalize_stream"):
                    E.finalize_stream(pin_words=_pin_w)
                else:
                    E = Encoded(m, page=bool(a.page), pdev=P, tab_stream=a.tabstream, tab_sort=bool(a.tsort), phase=getattr(prog, "phase_at", None), gtile=bool(a.gtile), tab_dense=a.tabdense, tab_break=a.tabdense_break, arena=not stream_chips, kfold_broken=a.kfold_broken, evict=CACHE.evict if CACHE is not None else None, workers=a.workers, tab_pin=_pin_w)
                print("tabpin auto: %d words/core pinned in L1 (CB bytes %d)" % (_pin_w, cb_bytes(E, full_gcache=True)), flush=True)
            elif E.tab_stream.get("deferred"):
                E.finalize_stream(pin_words=0)
        if E.tab_stream is not None and E.tab_stream.get("deferred"):
            E.finalize_stream(pin_words=a.tabpin)
        if a.tabdense:
            S_ = E.tab_stream
            print("tabdense %d: %d twin maps, %d of %d (core, twin) tables dense, L1 table %d words, blob %d words a core (staging %d w / %d B)" % (
                a.tabdense, len(S_["dense"]), S_["ndense"], len(S_["l1"]) * len(S_["dense"]), S_["l1_words"], S_["blob_words"], S_["staging_words"], S_["staging_bytes"]), flush=True)
            from ttfluid.resident.tabstream import gcensus
            from ttfluid.resident.program import PHASES
            gc_ = gcensus(E)   # which gathers the dense twin reaches, one execution of every op, means over the cores
            for (ph, cls), (no, nl, nd, nh) in sorted(gc_.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0], -kv[1][1])):
                print("gcensus %-11s %-40s ops %4d  local entries a core %9.0f  through a dense table %9.0f  halo %7.0f" % (
                    "top" if ph is None else PHASES[ph], cls, no, nl, nd, nh), flush=True)
        if a.tscheck:   # as run_vm.py: NCRISC's streamed walk replayed against the cursor tables, every core
            from ttfluid.resident.tabstream import check
            check(E, E.tab_stream, E.tab_cursor)
            print("tabstream check: streamed walk == cursor walk on every core, map and tile (wide %d)" % ttfluid.resident.encode.WIDE, flush=True)
        if a.gtile:
            print("gtile: %d gathers hand over per tile" % E.gtile_n, flush=True)
        if a.kfold:
            from ttfluid.resident.encode import kfold_codes
            cd = kfold_codes(E.kfold, np.arange(m.cpages)[None].repeat(len(E.kfold), 0))
            print("kfold: table at arena tile %d (%d tile), %d constant pages a core, coded per core min %d mean %.0f max %d, coded regs %d; core 0 palette %s%s" % (
                m.kfold_tile, m.kfold_tiles, m.cpages, (cd > 0).sum(1).min(), (cd > 0).sum(1).mean(), (cd > 0).sum(1).max(),
                len(E.kfold_regs) if E.kfold_regs is not None else 0,
                " ".join("%#010x" % x for x in E.kfold[0, :3]), "; BROKEN " + E.kfold_broke if E.kfold_broke else ""), flush=True)
        if a.tabdense and getattr(E, "lds_skipped", 0):
            print("tabdense: skipped %d dense-overwritten split-gather lds blocks" % E.lds_skipped, flush=True)
        if a.deadpass:
            st = E.dp_stats or {}
            brk = E.dp_broke or getattr(m, "mask_split_broke", None)
            print("deadpass: table at arena tile %d (%d tile, max %d words, nw %d), %d masked loops, %d/%d dead tile-passes, %d cell_mask splits%s" % (
                m.dp_tile, m.dp_tiles, st.get("max_words", 0), st.get("nw", 1), st.get("n_loops", 0),
                st.get("dead_passes", 0), st.get("total_passes", 0), st.get("mask_splits", 0),
                "; BROKEN " + brk if brk else ""), flush=True)
    if a.gruns:
        from ttfluid.lower import gruns
        assert E.tab_stream, "--gruns reads the tabstream tables"
        rows = [r for k in map(int, a.gruns_chips.split(",")) for r in range(k * P, (k + 1) * P)]
        out = gruns.census(m, prog, ((E.tab[r], E.tab_blob[r]) for r in rows), log=lambda x: print(x, flush=True))
        Path(a.gruns).write_text(json.dumps(out, indent=1))
        sys.exit(0)
    if a.save:
        with open(a.save, "wb") as f:
            import cloudpickle                       # the lowered machine holds local lambdas (ttfluid.resident.machine.coalesce)
            cloudpickle.dump((LOWER, prog, m, E), f, protocol=5)
        print("saved %s, lowered + encoded in %.1f s" % (a.save, time.time() - t0), flush=True)
        sys.exit(0)
    assert not a.tabstream or m.ndram, "--tabstream streams pages: it needs DRAM-homed vectors (--l1)"
    assert not a.page or E.loop_pages < a.page, f"a tile loop spans {E.loop_pages} code pages: --page must exceed it"
    NMAX = E.n_maxop()
    if a.nwin and a.nwin < NMAX + 255:
        a.nwin = -(-(NMAX + 255) // 256) * 256
        print("--nwin raised to %d words (longest N op %d)" % (a.nwin, NMAX), flush=True)
    with ST("rewrite"):
        if K == 1:
            tab = list(E.tab)
        else:
            tab = [row.copy() if isinstance(row, np.ndarray) else list(row) for row in E.tab]
            chipplan.rewrite(tab, E.tab_halo, range(K * P), pl, NPL)   # halo sections: local ids, remote via gateways
    gtab = pl["gtab"]
    info = dict(K=K, mesh=[R, C], place={k: cells[place[k]] for k in range(K)}, T=m.T, hmax=mp.hmax, nhalo=m.nhalo, shs=SHS, nsh=NSH,
                cross_pairs={f"{x}->{y}": len(v) for (x, y), v in pairs.items()},
                gateways={f"{x}->{y}" + (f".{k}" if a.gw > 1 else ""): g for (x, y, k), g in gw.items()}, shadow_kb=NSH * SHS * 4 / 1024,
                gw_load={g: (v["gP"], v["gR"], len(v["rec"])) for g, v in gtab.items()},
                cells_per_chip=[int(np.sum(m.lay.owner[prog.cells.name] // P == k)) for k in range(K)])
    if pl["nplans"] > 1:
        info["gw_plans"] = pl["nplans"]
        info["mgw"] = pl["max_ngw"]
    if E.tab_stream:
        info["loc"] = list(E.tab_stream["loc"])   # for --bpatch auto on a run from the images
    info["ldr_psync"] = True
    print("plan", json.dumps(info), flush=True)
    def sizes(image_bytes=None):   # kept beside the cache's stages: the next lowering of this line knows them at its start
        rec = dict(cb_bytes=int(cb_bytes(E)), halo_bytes=int(E.m.hwords * 4), image_bytes=image_bytes, peak_gb=round(ST.peak_gb(), 1), s=round(time.time() - T_START))
        if a.cache and not (a.load or a.mcache):
            SIZES.note(**rec)
        return rec

    if cb_bytes(E) > a.l1_bytes:   # images that cannot fit L1 fail only at launch, after the whole lowering: refuse them here
        msg = "CB bytes %d over --l1-bytes %d (halo %d B): more chips or a smaller case" % (cb_bytes(E), a.l1_bytes, E.m.hwords * 4)
        if a.images or a.preflight:
            sizes()
            raise SystemExit("error: " + msg)
        print("warning: " + msg, flush=True)
    if a.images or a.preflight:
        from concurrent.futures import ThreadPoolExecutor
        import shutil
        from ttfluid.lower.image import Image, check_free
        t1 = time.time()
        if stream_chips:
            m.maps.tab = None
            m.mir = None
            if hasattr(E, "tab_cursor"):
                E.tab_cursor = None
            if CACHE is not None:
                CACHE.evict()
            L0 = max(len(t) for t in tab)
            shared = Image.shared_of(m, E, gtab, info, K, P, LOWER, L0)
            # If Encoded.__init__ already built and cached every chip's arena in _enc_arena_once,
            # m.pre / m.pre_h / m.prog_pre / m.code / prog.code (~35-40 GB on Small k2) are never
            # read again; release them before writing chip images so MemAvailable (and Linux
            # dirty-page headroom) stays high.
            _once = getattr(m, "_enc_arena_once", None)
            _all_cached = (
                _once is not None
                and _once[0] == (id(m.phys), m.ntiles, m.hpages, m.cpages)
                and all(E.cores[slice(k * P, (k + 1) * P)].tobytes() in _once[1] for k in range(K))
            )
            if _all_cached:
                if hasattr(m, "pre") and isinstance(m.pre, dict):
                    m.pre.clear()
                if hasattr(m, "pre_h") and isinstance(m.pre_h, dict):
                    m.pre_h.clear()
                if hasattr(m, "prog_pre") and isinstance(m.prog_pre, dict):
                    m.prog_pre.clear()
                if hasattr(m, "code") and isinstance(m.code, list):
                    m.code.clear()
                if getattr(m, "prog", None) is not None and isinstance(getattr(m.prog, "code", None), list):
                    m.prog.code.clear()
                import gc as _gc
                _gc.collect()
            own = {name: np.asarray(m.lay.owner[name]) for name in shared["spaces"]}

            def members(name, k):
                ids = np.nonzero(own[name] // P == k)[0]
                return ids, own[name][ids] - k * P, np.asarray(m.lay.lane[name][ids])

            total_bytes, dig = 0, {}
            existed = bool(a.images) and Path(a.images).exists()
            written = []
            io_lock = threading.Lock()
            used_lock = threading.Lock()
            write_lock = threading.Lock()
            try:
                if a.workers > 1 and K > 1:
                    if not a.preflight:
                        Image(shared, {}).write_shared(a.images)
                        written.append(Path(a.images) / "shared.npz")

                    def _do_chip(k):
                        _tc0 = time.perf_counter()
                        rows = slice(k * P, (k + 1) * P)
                        arrs = E.chip_arena(rows, evict=CACHE.evict if CACHE is not None else None)
                        _tc1 = time.perf_counter()
                        ch = Image.chip_of(E, tab, rows, L0, shared, lambda name: members(name, k), arrays=arrs)
                        del arrs
                        _tc2 = time.perf_counter()
                        if a.workers_break and k > 0:
                            # Broken arm: zero cross-chip halo section on chip > 0 to prove parity gate catches dropped halos
                            ch["tab"] = ch["tab"].copy()
                            for r_i, ho in enumerate(ch["tab_halo"]):
                                ch["tab"][r_i, int(ho):] = 0
                        with used_lock:
                            used_k = Image.used_chip(ch)
                        _tc3 = time.perf_counter()
                        chip_bytes = Image.disk_bytes(used_k)
                        if a.preflight:
                            del ch, used_k
                            return k, None, chip_bytes
                        with io_lock:
                            check_free(a.images, chip_bytes, a.min_free_gb)
                        _tw, _tw_wait, _td = [0.0], [0.0], [0.0]
                        def _run_write():
                            _s0 = time.perf_counter()
                            with write_lock:
                                _s = time.perf_counter()
                                _tw_wait[0] = _s - _s0
                                Image.write_chip_arrays(a.images, k, ch, used_k)
                                _tw[0] = time.perf_counter() - _s
                        def _run_digest():
                            _s = time.perf_counter()
                            r = Image.digest_chip(shared, ch)
                            _td[0] = time.perf_counter() - _s
                            return r
                        with ThreadPoolExecutor(2) as io_ex:
                            fw = io_ex.submit(_run_write)
                            fd = io_ex.submit(_run_digest)
                            fw.result()
                            dig_k = fd.result()
                        _tc4 = time.perf_counter()
                        with io_lock:
                            written.append(Path(a.images) / f"chip{k}")
                        del ch, used_k
                        _tc5 = time.perf_counter()
                        if a.stages:
                            with io_lock:
                                print(
                                    f"[chip{k}] arena={_tc1-_tc0:.2f}s chip_of={_tc2-_tc1:.2f}s "
                                    f"used={_tc3-_tc2:.2f}s write={_tw[0]:.2f}s(wait={_tw_wait[0]:.2f}s) "
                                    f"digest={_td[0]:.2f}s io_wall={_tc4-_tc3:.2f}s "
                                    f"free={_tc5-_tc4:.2f}s total={_tc5-_tc0:.2f}s",
                                    file=sys.stderr, flush=True,
                                )
                        return k, dig_k, chip_bytes

                    with ST("chips_parallel"):
                        with ThreadPoolExecutor(min(a.workers, K)) as ex:
                            chip_res = list(ex.map(_do_chip, range(K)))
                    for k, dig_k, chip_bytes in chip_res:
                        total_bytes += chip_bytes
                        if dig_k is not None:
                            dig[k] = dig_k
                else:
                    for k in range(K):
                        rows = slice(k * P, (k + 1) * P)
                        with ST("chip_arena"):
                            arrs = E.chip_arena(rows, evict=CACHE.evict if CACHE is not None else None)
                        with ST("image"):
                            ch = Image.chip_of(E, tab, rows, L0, shared, lambda name: members(name, k), arrays=arrs)
                            del arrs
                            if a.workers_break and k > 0:
                                ch["tab"] = ch["tab"].copy()
                                for r_i, ho in enumerate(ch["tab_halo"]):
                                    ch["tab"][r_i, int(ho):] = 0
                            used_k = Image.used_chip(ch)
                            chip_bytes = Image.disk_bytes(used_k)
                            total_bytes += chip_bytes
                        if a.preflight:
                            del ch, used_k
                            continue
                        check_free(a.images, chip_bytes, a.min_free_gb)
                        with ST("write+digest"):
                            with ThreadPoolExecutor(3 if k == 0 else 2) as ex:
                                fs = ex.submit(Image(shared, {}).write_shared, a.images) if k == 0 else None
                                fw = ex.submit(Image.write_chip_arrays, a.images, k, ch, used_k)
                                fd = ex.submit(Image.digest_chip, shared, ch)
                                if fs is not None:
                                    fs.result()
                                    written.append(Path(a.images) / "shared.npz")
                                fw.result()
                                dig[k] = fd.result()
                            written.append(Path(a.images) / f"chip{k}")
                        del ch, used_k
            except SystemExit:
                if a.images and not a.preflight:
                    if not existed:
                        shutil.rmtree(a.images, ignore_errors=True)
                    else:
                        for p in written:
                            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                raise
            if a.preflight:
                rec = sizes(total_bytes)
                check_free(a.images or ".", rec["image_bytes"], a.min_free_gb)
                sys.exit(print("preflight ok: CB bytes %d of %d, image %.2f GB on disk, peak resident %.1f GB, %d s" % (
                    rec["cb_bytes"], a.l1_bytes, rec["image_bytes"] / 1e9, rec["peak_gb"], rec["s"]), flush=True))
            Path(a.images, "digests.json").write_text(json.dumps(dig, indent=1))
            print("images %s written in %.1f s, digests %s" % (a.images, time.time() - t1, json.dumps(dig)), flush=True)
            sizes(total_bytes)
            sys.exit(0)
        with ST("image"):
            img = Image.from_lowering(m, E, tab, gtab, info, K, P, LOWER)
            used = img.used()
        if a.preflight:
            rec = sizes(Image.disk_bytes(used))
            check_free(a.images or ".", rec["image_bytes"], a.min_free_gb)
            sys.exit(print("preflight ok: CB bytes %d of %d, image %.2f GB on disk, peak resident %.1f GB, %d s" % (
                rec["cb_bytes"], a.l1_bytes, rec["image_bytes"] / 1e9, rec["peak_gb"], rec["s"]), flush=True))
        with ST("write"):
            img.write(a.images, a.min_free_gb, used)
        with ST("digest"):
            dig = {k: img.digest(k) for k in range(K)}
        Path(a.images, "digests.json").write_text(json.dumps(dig, indent=1))
        print("images %s written in %.1f s, digests %s" % (a.images, time.time() - t1, json.dumps(dig)), flush=True)
        sizes(Image.disk_bytes(used))
        sys.exit(0)


    print("lowered + encoded in %.1f s" % (time.time() - t0), E.sizes(), flush=True)
    if a.plan:
        sys.exit(print("cb_bytes estimate %d" % cb_bytes(E)))

ref = None
if a.ref and not a.emuonly:
    with open(a.ref, "rb") as f:
        ref = pickle.load(f)
    print("emulator reference from", a.ref, flush=True)
elif not a.noemu:
    t0 = time.time()
    me = MachineEmu(m, np.float32)
    me.kfold = E.kfold   # --kfold: the emulator fills from the table the device gets (None: off)
    me.kfold_regs = E.kfold_regs
    me.dp = E.dp         # --deadpass: the emulator skips dead tile-passes from the table the device gets
    me.dp_map = E.dp_map
    me.check = a.emu_check
    me.run(max_outer=a.emu_rows or None)
    ref = (me.history, me.state())
    print("emulated (%d cores) in %.1f s, %d rows" % (K * P, time.time() - t0, len(me.history)), flush=True)
    print("executed tile ops %d, load tiles %d (per core)" % (me.optiles["op"], me.optiles["ld"]), flush=True)
    for ph_, c_ in me.phtiles.items():   # per SIMPLE phase over the whole run (build(phase=True) markers)
        print("emu phase %-12s %s" % (ph_, " ".join("%s %d" % kv for kv in sorted(c_.items()))), flush=True)
    if me.dp is not None and me.dp_total.any():
        print("deadpass emu in %d rows: skipped min %d mean %.0f max %d of %d masked tile-passes (%.1f %%)" % (
            len(me.history), me.dp_skipped.min(), me.dp_skipped.mean(), me.dp_skipped.max(), int(me.dp_total[0]),
            100.0 * me.dp_skipped.mean() / max(float(me.dp_total[0]), 1.0)), flush=True)
    if me.counts["ldr:const"]:   # the census --kfold is judged by: ring pages built from DRAM constants, and the ones it serves
        print("constant pages a core in %d rows: %d read%s" % (len(me.history), me.counts["ldr:const"], "; kfold serves per core min %d mean %.0f max %d, core 0 %d, so core 0 streams %d" % (
            me.kcoded.min(), me.kcoded.mean(), me.kcoded.max(), me.kcoded[0], me.counts["ldr:const"] - me.kcoded[0]) if me.kfold is not None else ""), flush=True)
    if a.emuonly:
        for k_, r_ in enumerate(me.history[:5] + me.history[5:][-1:]):
            print("emu row", k_ if k_ < 5 else len(me.history) - 1, " ".join(f"{n} {v:.6g}" for n, v in sorted(r_.items())), flush=True)
        print("red2", m.red2, "last", json.dumps(me.history[-1]), flush=True)
        if a.devsim:
            from ttfluid.resident.devsim import DevSim
            t0 = time.time()
            r_ = DevSim(E, me.branches, depth=64, ring=a.ring or 4, code_ring=a.page or 16).run(max_steps=10 ** 11)
            print("devsim ok in %.1f s" % (time.time() - t0), r_, flush=True)
        if a.write and a.what == "case":
            import shutil
            from ttfluid.resident.program import apply_state
            from ttfluid.solver.pimple import open_case as _open_case
            out = Path(a.write)
            if not out.exists():
                out.mkdir(parents=True)
                for d in ("0", "constant", "system"):
                    shutil.copytree(Path(a.case) / d, out / d)
            nrow = len(me.history)
            s2 = _open_case(a.case, backend="ell", dtype=np.float64, log=lambda *x: None, ell_order=ELL_ORDER,
                            fields_only=True, **H_REF)
            apply_state(s2, {kk: np.asarray(v, np.float64) for kk, v in ref[1].items()}, nrow)
            s2.write(out)
            print("written", f"{out}/{nrow}", flush=True)
        if a.ref:
            with open(a.ref, "wb") as f:
                pickle.dump(ref, f)
        sys.exit(4 if diverged(me.history) else 0)

# ShardTensorToMesh hands shard d to the mesh device at row-major position d, which holds block pid_at[cells[d]]: with a
# snake or permuted placement (2D) the blocks are not in that order, so every per-chip array is permuted on the way in
# and back on the way out (a 2x4 --strips run gave row 1's chips other blocks' tables and aborted on every core)
DEVBLK = [pid_at[cells[d]] for d in range(K)]
STATE = None
_PRELOADER = None
if IMG is not None and not a.l1_check:
    # A launch from images reads its start state and builds the host side of the large arrays while torch and ttnn
    # load and the mesh opens: either in a forked process (zero GIL contention with open_mesh_device and H2D copies)
    # or on threads when fork is unavailable / disabled.
    filled = lambda name: (image_dev.chip_shape(IMG, P, name),
                           lambda k, out, row=None: image_dev.chip_fill(IMG, k, P, name, out, STATE, row))
    # constants and homes are mostly zero pages: the host writes the pages that hold a value, the chips lay the array.
    # CFD_IMG_STAGE_MB: the most the host stages of an array at a time, over all chips (two such parts are alive)
    staged = {name: image_dev.Staged(DEVBLK, *filled(name), lambda k, name=name: image_dev.chip_pages(IMG, k, P, name, STATE),
                                     int(os.environ.get("CFD_IMG_STAGE_MB", 1536)) << 20)
              for name in ("consts", "home")}

    use_fork = (sys.platform == "linux" and threading.active_count() == 1
                and not os.environ.get("CFD_NO_FORK_PRELOAD"))
    if use_fork:
        if a.state_in:
            STATE = image_dev.load_state(a.state_in)
            so = str(STATE.pop("ell_order", "face"))
            assert so == ELL_ORDER, (f"--state-in: phi is in ELL slot order {so!r}, these images are in {ELL_ORDER!r}: "
                                     f"convert it with ttfluid/lower/state_order.py --to {ELL_ORDER}")
            print("state from %s" % a.state_in, flush=True)
            stamp("state read")
        _PRELOADER = image_dev.ForkPreloader(K, DEVBLK, filled, staged, 2 * P)
        ahead = None
    else:
        state_ready = threading.Event()

        def with_state():   # read start state and build arena; home starts once state_ready and consts part 1 are built
            global STATE
            try:
                if a.state_in:
                    STATE = image_dev.load_state(a.state_in)
                    so = str(STATE.pop("ell_order", "face"))
                    assert so == ELL_ORDER, (f"--state-in: phi is in ELL slot order {so!r}, these images are in {ELL_ORDER!r}: "
                                             f"convert it with ttfluid/lower/state_order.py --to {ELL_ORDER}")
                    print("state from %s" % a.state_in, flush=True)
                    stamp("state read")
            finally:
                state_ready.set()
            ar = image_dev.host_buffer(K, DEVBLK, *filled("arena"))
            return dict(arena=ar)
        early = ThreadPoolExecutor(1)
        ah_consts = image_dev.Ahead(staged["consts"], map_W=2 * P)
        ahead = dict(
            consts=ah_consts,
            state=early.submit(with_state),
            home=image_dev.Ahead(staged["home"], after=(state_ready, ah_consts.first_built), map_W=2 * P),
        )
        early.shutdown(wait=False)
stamp("host tables built")


def _open_writer():   # the host solver --write fills with the device's state; one writes every copy of --pack
    # with a reference height the writer fits the same one: apply_state turns the device's p_rgh back by it
    from ttfluid.solver.pimple import open_case   # a run from images imported no solver
    return open_case(a.case, backend="ell", dtype=np.float64, log=lambda *x: None, ell_order=ELL_ORDER, fields_only=True,
                     **H_REF)


# Deferred until after image upload so writer case setup never contends with host-to-device staging.
_WRITER_EX = None
_WRITER = None
from ttfluid.device import fast_ttnn  # noqa: E402
ttnn = fast_ttnn.load()
from ttfluid.device.fast_ttnn import forget_programs, program_cache_for  # noqa: E402

umd = [int(x) for x in os.environ["TT_VISIBLE_DEVICES"].split(",")]
assert len(umd) == K
FAB = K > 1   # one chip: no fabric at all (a single BH card never starts its Ethernet cores)
if FAB:
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
stamp("python up, opening the mesh")
OVL = bool(a.cases > 1 and a.overlap)
md = ttnn.open_mesh_device(ttnn.MeshShape(R, C), num_command_queues=2 if OVL else 1)
stamp("mesh + fabric up")
# the CB region runs from the allocator's L1 base to the top of L1. Metal sets that base when it opens the device, above a
# kernel config buffer whose size depends on the board and its fabric, so it is the device's L1 + L1 small banks, not a
# per-arch constant
L1_CB = sum(ttnn._ttnn.device.GetMemoryView(md, b).total_bytes_per_bank for b in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL))
gsz = md.compute_with_storage_grid_size()
# the program is lowered for the arch's grid; a chip with a larger one (a Galaxy Blackhole is 12x10, a p300 11x10) runs
# it on the arch grid's corner, the same logical cores as on the smaller board
assert gsz.x >= GRID[0] and gsz.y >= GRID[1], ((gsz.x, gsz.y), GRID, "--arch names the wrong grid")
gsz = ttnn.CoreCoord(*GRID)
phys = lambda x, y: md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))


def tile(j):
    """Copy j's cores: logical coordinates, core range, physical coordinate words and the multicast corners."""
    ox, oy = (j % NX * gsz.x, j // NX * gsz.y) if j else (0, 0)
    cs = [(ox + i % gsz.x, oy + i // gsz.x) for i in range(P)]
    q = [phys(*c) for c in cs]
    return dict(cores=cs, grid=ttnn.CoreRange(ttnn.CoreCoord(*cs[0]), ttnn.CoreCoord(*cs[-1])),
                xyw=[int(v.x) | int(v.y) << 16 for v in q], p0=q[0], p1=q[-1])


TILES = [tile(j) for j in range(a.pack)]
cores, xyw, p0, p1 = (TILES[0][k] for k in ("cores", "xyw", "p0", "p1"))
grid = ttnn.CoreRangeSet([t["grid"] for t in TILES])   # CBs and semaphores: every core that runs a copy
node = {rc: md.get_fabric_node_id(ttnn.MeshCoordinate(*rc)) for rc in cells} if FAB else {}

# the gateway tables now that core coordinates are known
if IMG is not None:
    tab_gw, chip_tab, L = image_dev.gateway_tables(IMG, gtab, xyw, K, P)
else:
    from ttfluid.lower import image_dev as _idev  # noqa: E402
    L0 = max(len(t) for t in tab)
    tab_gw = [0] * (K * P)
    for g, v in gtab.items():
        w = _idev.gw_words(v, xyw, P)
        tab_gw[g] = L0
        tab[g] = tab[g] + [0] * (L0 - len(tab[g])) + w
    L = max(len(t) for t in tab)
    tabarr = np.zeros((K * P, L), np.uint32)
    for g, t in enumerate(tab):
        tabarr[g, :len(t)] = t


def pad16(arr):
    arr = np.ascontiguousarray(np.asarray(arr).view(np.uint32))
    if arr.ndim == 1:
        arr = arr[None]
    w = -(-arr.shape[1] // 16) * 16
    out = np.zeros((arr.shape[0], w), np.uint32)
    out[:, :arr.shape[1]] = arr
    return out


shard = ttnn.ShardTensorToMesh(md, dim=0)




def to_dev(arr):   # (K * rows, words) in block order: block k's rows land on the device that runs block k
    arr = np.ascontiguousarray(arr)
    arr = arr.reshape(K, -1, *arr.shape[1:])[DEVBLK].reshape(arr.shape)
    return ttnn.from_numpy(np.ascontiguousarray(arr).view(np.uint32), dtype=ttnn.uint32,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=shard)


def from_dev(t, dt):   # back to block order
    x = ttnn.to_numpy(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).view(dt)
    return x.reshape(K, -1, *x.shape[1:])[list(place)].reshape(x.shape)





def per_chip(f):
    return np.concatenate([f(k) for k in range(K)])


nv = m.ntiles
HPG = max(m.hpages, 1)
hmax = max(mp.hmax, 1)
H = a.hist
code = {k: pad16(getattr(E, k)) for k in "cbn"}
BWIN = 2048 if (m.ndram and (ttfluid.resident.encode.WIDE or m.T > 16) and code["b"].shape[1] > 2048) else 0
BMAX = 256 if BWIN else 0
if BWIN:
    code["b"] = np.concatenate([code["b"], np.zeros((1, BWIN), np.uint32)], 1)
if a.nwin:   # a window read past the end stays inside
    code["n"] = np.concatenate([code["n"], np.zeros((1, a.nwin), np.uint32)], 1)
cbytes, bbytes, nbytes = (code[k].shape[1] * 4 for k in "cbn")
tbytes = 4 * (L if IMG is not None else pad16(tabarr).shape[1])   # the table width, gateway words included
bfull = bbytes
if BWIN:
    bbytes = min(bbytes, BWIN * 4)     # cb_bcode holds the window; BRISC loads the first one
nfull = nbytes
if a.nwin:
    nbytes = min(nbytes, a.nwin * 4)   # cb_ncode holds the window; BRISC loads the first one

CB_V, CB_CC, CB_BC_, CB_NC_, CB_TAB, CB_HALO, CB_SYNC, CB_STAGE = range(8)
CB_TOK, CB_CB, CB_BC, CB_CN, CB_NC, CB_BN, CB_NB, CB_DONE, CB_HDR = range(8, 17)
CB_IN, CB_OUT, CB_RS, CB_BS, CB_GC, CB_XR, CB_SH, CB_FH, CB_TS, CB_H, CB_OH = range(17, 28)
RING = a.ring if a.ring else (8 if a.arch in ("bh", "bh12") and a.tabstream and m.ndram and not ttfluid.resident.encode.WIDE else 4)
_asym_nw = (a.ring == 0 and a.arch in ("bh", "bh12") and a.tabstream and m.ndram and m.T > 16 and not ttfluid.resident.encode.WIDE)
RING_IN = RING
RING_OUT = RING
if _asym_nw:
    RING_OUT = 4
XB = 16 if m.red2 else 12 * PP   # all-gather block per chip (vm_brisc.cpp): its chip sum, or P partials per sum (up to 3)
KW = -(-K * P // 4) * 4   # partials stride, 16-B aligned (vm_brisc.cpp KW)
BW = 4 * (3 if m.redm else 1) * (-(-max(K, P) // 4) * 4) + 16 if m.red2 else 8 * KW + 16   # broadcast region: up to 3 sums of K chip sums under red2 joint; room for a pair without red2
GB = 1024 if 1024 + 32 * P <= 4000 else 4096   # vm_brisc.cpp gather slots: before the fixed words at 4000, or after
RB = 4096 if GB == 1024 else GB + 32 * P       # reduction broadcast
E0 = RB + 2 * BW    # mesh words to E0 + 1616
_auto_bpatch = a.bpatch is None or a.bpatch < 0
if _auto_bpatch:
    loc = E.tab_stream["loc"] if isinstance(E.tab_stream, dict) else None   # None: no streamed tables, or images lowered before they recorded it
    a.bpatch, lm = bpatch_auto(loc, a.bpatch_min)
    if a.bpatch and ttfluid.resident.encode.WIDE and a.arch.startswith("bh"):
        a.bpatch = 6
    print("--bpatch auto: %.1f local residue entries per patched map tile (min %.0f) -> %d" % (lm, a.bpatch_min, a.bpatch)
          + (" (these images do not record the entries: lower again, or pass --bpatch 4)" if E.tab_stream and not loc else ""), flush=True)
_auto_gshare = a.bgts is None and a.tgts is None
if _auto_gshare:
    print("--bgts / --tgts auto: %d / %d" % gshare(), flush=True)
a.bgts, a.tgts = gshare()
if a.tpat is None:
    if ttfluid.resident.encode.WIDE and a.arch.startswith("bh") and a.tabstream and a.bpatch >= 4 and a.tgts:
        a.tpat = min(3, a.bpatch - 1)
        print("--tpat auto: %d (WIDE)" % a.tpat, flush=True)
    else:
        a.tpat = 0
assert 0 <= a.bpatch < 8 and not (a.bpatch and not a.tabstream), "--bpatch K: 1..7 with --tabstream"
assert 0 <= a.bgts < 8 and not (a.bgts and not a.tabstream), "--bgts K: 1..7 with --tabstream"
assert not a.tsort or a.tabstream, "--tsort 1 needs --tabstream"
assert 0 <= a.tgts < 8 and not (a.tgts and not a.tabstream) and a.tgts < (a.bgts or 8), "--tgts J: 1..7 with --tabstream, below --bgts"
assert 0 <= a.tpat < (a.bpatch or 1) and not (a.tpat and not a.tgts), "--tpat J: 1..7 with --tgts (its mailbox), below --bpatch"
def _parse_share(s, name):
    if not s or s == "off":
        return None
    v = tuple(int(x) for x in s.split(","))
    assert len(v) == 5 and all(x >= 0 for x in v) and sum(v) == 64, "%s: five non-negative ints summing to 64" % name
    return v
if a.dshare == "auto":
    if a.arch in ("bh", "bh12") and a.tabstream and a.tabdense and not ttfluid.resident.encode.WIDE and _auto_gshare and not a.tpat:
        dshare = (11, 12, 13, 14, 14)
        print("--dshare auto: %s" % ",".join(map(str, dshare)), flush=True)
    else:
        dshare = None
else:
    dshare = _parse_share(a.dshare, "--dshare")
pshare = _parse_share(a.pshare, "--pshare") if a.pshare else dshare
assert not (dshare or pshare) or (a.tabstream and a.tabdense), "--dshare/--pshare need --tabstream and --tabdense"
if not a.tabstream and a.arch in ("bh", "bh12") and not ttfluid.resident.encode.WIDE and a.tgts == 0:
    a.tgts = 5
wide_s5 = bool(ttfluid.resident.encode.WIDE and a.arch in ("bh", "bh12") and a.tabstream and a.dshare != "off" and a.bpatch and a.bgts and a.tgts)
has_dm = bool((dshare and dshare[3]) or (pshare and pshare[3]) or wide_s5)
has_dp = bool((dshare and dshare[4]) or (pshare and pshare[4]) or wide_s5)
has_dmp = has_dm or has_dp
need_mb = bool(a.bpatch or a.bgts or a.tgts or (dshare and (dshare[1] or dshare[2])) or (pshare and (pshare[1] or pshare[2])) or has_dmp)
need_tmb = bool(a.tgts or (dshare and dshare[2]) or (pshare and pshare[2]) or has_dmp)
GW_PLANS = int(info.get("gw_plans", 1))
MGW = int(info.get("mgw", 1))
# + the B-patch mailbox (vm_brisc.cpp), the T-gather one before it (vm_compute.cpp), the 64-B D-gather mailbox and the B_SINK dirty log
GLOG_N = 128 if (need_mb and m.ndram) else 0
_mesh_pad = (1600 + 16 * MGW) if K > 1 else 0
_mb_pad = (576 + 4 * GLOG_N) if GLOG_N else ((256 if need_mb else 0) + (256 if need_tmb else 0) + (64 if has_dmp else 0))
SYNCB = -(-(E0 + _mesh_pad + _mb_pad) // 64) * 64


def cbd(i, pages, page, fmt=ttnn.uint32):
    return ttnn.CBDescriptor(total_size=pages * page, core_ranges=grid,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt,
                                                                         page_size=page)])


def out_cb(ring):
    """CB_OUT, plus bf16 views of the same memory under CB_H / CB_OH for --narrow: C_LDRH and C_STWH aim their
    pointers at CB_IN / CB_OUT pages themselves, so the views need a format and a page size but no L1 of their own."""
    fmts = [ttnn.CBFormatDescriptor(buffer_index=CB_OUT, data_format=ttnn.float32, page_size=4096)]
    fmts += [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (CB_H, CB_OH)[:a.narrow]]
    return ttnn.CBDescriptor(total_size=ring * 4096, core_ranges=grid, format_descriptors=fmts)


TOKD = 16 if not a.gtile else 64
cbs = [cbd(CB_V, nv, 4096, ttnn.float32), cbd(CB_CC, a.page, 1024) if a.page else cbd(CB_CC, 1, cbytes), cbd(CB_BC_, 1, bbytes), cbd(CB_NC_, 1, nbytes),
       cbd(CB_TAB, 1, tbytes), cbd(CB_HALO, 1, -(-m.hwords * 4 // 64) * 64), cbd(CB_SYNC, 1, SYNCB),
       cbd(CB_STAGE, 1, 16384)] + [cbd(i, TOKD, 32) for i in range(CB_TOK, CB_DONE)] + \
      [cbd(CB_DONE, 1, 32), cbd(CB_HDR, 1, 4096)]
if m.ndram:
    cbs += [cbd(CB_IN, RING_IN, 4096 + DA, ttnn.float32), out_cb(RING_OUT),
            cbd(CB_RS, 1, 4096 if (_asym_nw and a.gcache != 0) else 4096 + 16 * DA),
            cbd(CB_BS, 1, 16 * DA)] + ([cbd(CB_TS, 1, 2 * (4096 + 2560))] if a.tabstream else [])
else:
    cbs += [cbd(CB_IN, 1, 64, ttnn.float32), cbd(CB_OUT, 1, 64, ttnn.float32), cbd(CB_RS, 1, 64), cbd(CB_BS, 1, 64)]
cbs += [cbd(CB_XR, 1, 64 if K == 1 else 512 + 2 * K * XB), cbd(CB_SH, 1, NSH * SHS * 4), cbd(CB_FH, 1, 64 if K == 1 else 512)]
if a.narrow and not m.ndram:
    cbs += [cbd(i, 1, 2048, ttnn.bfloat16) for i in (CB_H, CB_OH)[:a.narrow]]
if a.gcache < 0:   # at T 39 a 6-tile cache re-read each U-solve source ~30 times (k2 Small: 8x the k4 sweep time)
    _l1_hi = (a.l1 == "auto" and a.l1_bytes >= 1_000_000) or (a.l1 is not None and a.l1.isdigit() and int(a.l1) >= 12)
    if a.arch in ("bh", "bh12") and a.tabstream and m.T <= 16 and _l1_hi and not ttfluid.resident.encode.WIDE:
        a.gcache = 0
    else:
        a.gcache = max(0, min(m.T if _asym_nw else m.T + 1, (L1_CB - sum(c.total_size for c in cbs)) // 4096))
        if _asym_nw and a.gcache == 0:
            for _ci, _c in enumerate(cbs):
                if _c.format_descriptors and _c.format_descriptors[0].buffer_index == CB_RS and _c.total_size == 4096:
                    cbs[_ci] = cbd(CB_RS, 1, 4096 + 16 * DA)
    if a.ring == 0 and m.ndram and a.arch in ("bh", "bh12") and not _asym_nw:
        # Grow RING up to 8 using spare L1 headroom (on WIDE keep full T gcache for GC_DM before growing ring).
        _min_gc = (m.T + 1 if ttfluid.resident.encode.WIDE else min(4, m.T + 1)) if a.gcache > 0 else 0
        _base = sum(c.total_size for c in cbs) - RING * (4096 + DA + 4096)
        _step = 4096 + DA + 4096
        _max_r = min(8, (L1_CB - _base - (_min_gc * 4096 if _min_gc else 64)) // _step)
        if _max_r > RING and not (ttfluid.resident.encode.WIDE and a.gcache > 0):
            RING = RING_IN = RING_OUT = _max_r
            a.ring = RING
            for _ci, _c in enumerate(cbs):
                if _c.format_descriptors and _c.format_descriptors[0].buffer_index == CB_IN:
                    cbs[_ci] = cbd(CB_IN, RING_IN, 4096 + DA, ttnn.float32)
                elif _c.format_descriptors and _c.format_descriptors[0].buffer_index == CB_OUT:
                    cbs[_ci] = out_cb(RING_OUT)
            if a.gcache > 0:
                a.gcache = max(_min_gc, min(m.T + 1, (L1_CB - sum(c.total_size for c in cbs)) // 4096))
        elif ttfluid.resident.encode.WIDE and a.gcache > 0:
            # When gcache > 0, vm_ncrisc never uses CB_RS scr (NGC==0 only); reclaim 16*DA bytes for RING_IN/gcache.
            for _ci, _c in enumerate(cbs):
                if _c.format_descriptors and _c.format_descriptors[0].buffer_index == CB_RS and _c.total_size > 4096:
                    cbs[_ci] = cbd(CB_RS, 1, 4096)
                    _base -= _c.total_size - 4096
            # On WIDE, keep GC_DM (gcache >= T) and grow CB_IN up to 12 (TID_GC = RING + 3 <= 15); widen CB_OUT to 4 when L1 permits.
            _ro = 4 if (L1_CB - _base - m.T * 4096 - 12 * (4096 + DA)) >= 4 * 4096 else 2
            _ri = min(12, (L1_CB - _base - m.T * 4096 - _ro * 4096) // (4096 + DA))
            if (_ri > RING_IN or (a.gcache < m.T and _ri >= 2)):
                RING_IN, RING_OUT = _ri, _ro
                RING = RING_IN
                a.ring = RING_IN
                for _ci, _c in enumerate(cbs):
                    if _c.format_descriptors and _c.format_descriptors[0].buffer_index == CB_IN:
                        cbs[_ci] = cbd(CB_IN, RING_IN, 4096 + DA, ttnn.float32)
                    elif _c.format_descriptors and _c.format_descriptors[0].buffer_index == CB_OUT:
                        cbs[_ci] = out_cb(RING_OUT)
                a.gcache = max(m.T, min(m.T + 1, (L1_CB - sum(c.total_size for c in cbs)) // 4096))
    if a.ring == 0:
        a.ring = RING
    _rstr = "%d" % RING if RING_IN == RING_OUT else "%d/%d" % (RING_IN, RING_OUT)
    print("gcache %d slots (T %d, ring %s)" % (a.gcache, m.T, _rstr), flush=True)
elif a.ring == 0:
    a.ring = RING
cbs += [cbd(CB_GC, max(a.gcache, 1), 4096 if a.gcache else 64)]
l1 = sum(c.total_size for c in cbs)
print("L1 bytes per core %d of %d (sync %d, shadow %d)" % (l1, L1_CB, SYNCB, NSH * SHS * 4), flush=True)
assert l1 <= L1_CB, "CBs %d B per core, %d B over the %d B L1 CB region: shrink --gcache / --nwin / --ring" % (l1, l1 - L1_CB, L1_CB)
if a.l1_check:   # no upload: one-row DRAM tensors (an interleaved accessor's compile-time args carry no shape), so
    # the program built from them is the run's own, kernels, defines and runtime args alike; limit 0 ends every kernel at entry
    dump_tiles = nv
    t_arena, t_c, t_b, t_n, t_tab, t_const, t_hist, t_out, t_home, t_blob = (to_dev(np.zeros((K, 1024), np.uint32)) for _ in range(10))
    TBP, a.limit = 1, 0
elif IMG is not None:   # chip by chip: chip k's arrays are built from its image files only while it is uploaded
    TBP = IMG.s["TBP"]
    host = lambda name, buf=None: image_dev.host_shards(md, K, DEVBLK, *filled(name), buf)
    # a later run of --runs / --cases updates t_home in place
    up = lambda name, out=None, ah=None: image_dev.upload_placed(
        md, cells, grid, cores, DEVBLK, staged[name], name, ah, out=out)
    if _PRELOADER is not None:
        try:
            ar_buf = _PRELOADER.get_array("arena")
            t_arena = image_dev.upload(md, K, DEVBLK, *filled("arena"), "arena",
                                       lambda: host("arena", ar_buf), bg_free=False)
            del ar_buf
            _PRELOADER._close_shm("arena")
            t_const = up("consts", ah=_PRELOADER.ahead("consts"))
            bg_tab = ThreadPoolExecutor(1)
            tab_fut = bg_tab.submit(image_dev.host_shards, md, K, DEVBLK, (P, L), lambda k, out: np.copyto(out, chip_tab(k)))
            bg_tab.shutdown(wait=False)
            t_home = up("home", ah=_PRELOADER.ahead("home"))
            bl_buf = _PRELOADER.get_array("blob")
            t_blob = image_dev.upload(md, K, DEVBLK, *filled("blob"), "blob",
                                      lambda: host("blob", bl_buf), bg_free=False)
            del bl_buf
            _PRELOADER._close_shm("blob")
            t_tab = image_dev.upload(md, K, DEVBLK, (P, L), lambda k, out: np.copyto(out, chip_tab(k)), "tab", tab_fut.result)
        finally:
            _PRELOADER.detach_stop()
    else:
        # the host tensors borrow the buffers built since the start; the blob's is built while the constants are written
        ahead.update(ahead.pop("state").result())
        t_arena = image_dev.upload(md, K, DEVBLK, *filled("arena"), "arena", lambda: host("arena", ahead.pop("arena")))
        ah_consts = ahead.pop("consts", None)
        t_const = up("consts", ah=ah_consts)
        bg_up = ThreadPoolExecutor(2)
        ahead["blob"] = bg_up.submit(host, "blob")
        ahead["tab"] = bg_up.submit(image_dev.host_shards, md, K, DEVBLK, (P, L), lambda k, out: np.copyto(out, chip_tab(k)))
        bg_up.shutdown(wait=False)
        t_home = up("home", ah=ahead.pop("home", None))
        t_blob = image_dev.upload(md, K, DEVBLK, *filled("blob"), "blob", ahead.pop("blob").result)
        t_tab = image_dev.upload(md, K, DEVBLK, (P, L), lambda k, out: np.copyto(out, chip_tab(k)), "tab", ahead.pop("tab").result)
    stamp("images uploaded (arena, consts, home, blob, tab)")
    t_c, t_b, t_n = (to_dev(np.tile(code[k], (K, 1))) for k in "cbn")
    t_hist = to_dev(np.zeros((K * H, 16), np.uint32))
    dump_tiles = image_dev.state_l1_tiles(IMG) if not a.legs else nv
    t_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([P, 1024 + dump_tiles * 1024]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
else:
    dump_tiles = nv
    arena = pad16(E.arena.reshape(K * P, -1))
    tabp = pad16(tabarr)
    HPG = max(m.hpages, 1)
    consts = per_chip(lambda k: E.consts[k * P:(k + 1) * P].reshape(-1, 1024))    # page core * cpages + offset + t
    home = per_chip(lambda k: E.home[k * P:(k + 1) * P].reshape(-1, 1024)).view(np.uint32)
    hmax = max(mp.hmax, 1)
    H = a.hist
    t_arena, t_tab, t_const = to_dev(arena), to_dev(tabp), to_dev(pad16(consts))
    t_c, t_b, t_n = (to_dev(np.tile(code[k], (K, 1))) for k in "cbn")
    t_hist = to_dev(np.zeros((K * H, 16), np.uint32))
    t_home = to_dev(home)
    t_out = to_dev(np.zeros((K * P, 1024 + nv * 1024), np.uint32))
    # streamed residue tables: each core's blob padded to whole 4 KB pages, page (local core) * TBP + k on its chip
    TBP = -(-E.tab_blob.shape[1] // 1024) if E.tab_stream else 1
    blob = np.zeros((K * P * TBP, 1024), np.uint32)
    if E.tab_stream:
        blob.reshape(K * P, TBP * 1024)[:, :E.tab_blob.shape[1]] = E.tab_blob
    t_blob = to_dev(blob)
    for t in TILES[1:]:   # --pack: a copy's own mutable tensors
        t.update(arena=to_dev(arena), hist=to_dev(np.zeros((K * H, 16), np.uint32)), home=to_dev(home),
                 out=to_dev(np.zeros((K * P, 1024 + nv * 1024), np.uint32)))
TILES[0].update(arena=t_arena, hist=t_hist, home=t_home, out=t_out)
if a.write and a.what == "case" and not a.l1_check:
    # Start lightweight boundary-only writer setup behind enqueue + device execution (zero upload contention).
    _WRITER_EX = ThreadPoolExecutor(1)
    _WRITER = _WRITER_EX.submit(_open_writer)
defs = [("CFD_PROF", "1")] * a.prof + [("CFD_STOP", str(a.stop))] * bool(a.stop) + [("CFD_CP", str(m.cpages)), ("CFD_MESH", str(K)), ("CFD_NSH", str(NSH)), ("CFD_SYNCB", str(SYNCB)), ("CFD_GB", str(GB)), ("CFD_RB", str(RB)), ("CFD_CONS", str(E0 + 512))] + ([("CFD_RED2", "1")] if m.red2 else []) + ([("CFD_RED2J", "1")] if m.red2 and m.redm else []) + \
       ([("CFD_GW_MULTI", str(GW_PLANS)), ("CFD_MGW", str(MGW))] if GW_PLANS > 1 else []) + \
       ([("CFD_TABSTREAM", str(CB_TS))] if a.tabstream else []) + ([("CFD_WIDE", "1")] if ttfluid.resident.encode.WIDE else []) + ([("CFD_BSCAL", "1")] if a.bscal else []) + ([("CFD_OS", str(a.os))] if a.os else []) + \
       ([("CFD_KFOLD", str(m.kfold_tile))] if getattr(m, "kfold_tile", None) is not None else []) + \
       ([("CFD_DPT", str(m.dp_tile))] if getattr(m, "dp_tile", None) is not None else []) + \
       ([("CFD_GLOG", str(GLOG_N))] if GLOG_N else []) + \
       ([("CFD_DUMP_TILES", str(dump_tiles))] if dump_tiles != nv else [])


def _max_lane():
    if IMG is not None:
        return IMG.s.get("max_lane")
    lanes = [int(v.max()) for v in m.lay.lane.values() if len(v)]
    return max(lanes) if lanes else None


def _auto_nfaces():
    if a.nfaces in (1, 4):
        return a.nfaces
    if m.T != 1 or m.ndram != 0 or P > 256 or a.narrow:
        return 4
    mx = _max_lane()
    if mx is not None and mx < 256:
        return 1
    return 4


def _auto_nrows(nf):
    if nf != 1 or P > 192 or a.narrow or m.T != 1 or m.ndram != 0:
        return 8
    mx = _max_lane()
    if mx is None:
        return 8
    if mx < 128 and P <= 128:
        return 4
    if mx < 192 and P <= 192:
        return 6
    return 8


nfaces_eff = _auto_nfaces()
nrows_eff = _auto_nrows(nfaces_eff)


def _used_c_ops(c_arr, paged):
    """Walk the compute instruction stream to find which opcodes are actually emitted."""
    c = c_arr.ravel()
    n, pc, used = len(c), 0, set()
    PW = ttfluid.resident.encode.PW
    EXTRA1 = {6, 36, 47, 48, 55, 56, 57, 58}  # C_FILL, C_LDS, C_TBEGM, C_BSUM, C_AFILL, C_ABSUM, C_LD2, C_ALD2
    while pc < n:
        op = int(c[pc]) & 0x7f
        pc += 1
        used.add(op)
        if op == 0:  # C_END
            break
        elif op == 34:  # C_JMP
            pc = ((pc + PW - 1) // PW) * PW if paged else pc + 1
        elif op == 35:  # C_BRT (tile, target)
            pc += 2
        elif op in EXTRA1:
            pc += 1
    return used


_c_ops = _used_c_ops(code["c"], bool(a.page))
_c_no_defs = [
    (d, "1") for op, d in (
        (18, "CFD_NO_SQRT"), (19, "CFD_NO_TANH"), (20, "CFD_NO_LOG"), (21, "CFD_NO_EXP")
    ) if op not in _c_ops
]


def kd(src, ct, cfg, rt=None, crt=None, rng=None):
    k = ttnn.KernelDescriptor(kernel_source=str(DEV / src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=ttnn.CoreRangeSet([rng or TILES[0]["grid"]]), compile_time_args=list(ct), config=cfg)
    if rt is not None:
        k.runtime_args = rt
    if crt is not None:
        k.common_runtime_args = list(crt)
    k.defines = defs + ([("CFD_ICACHE", "1")] if a.icache and src == "vm_compute.cpp" else []) + \
        (_c_no_defs if src == "vm_compute.cpp" else []) + \
        ([("CFD_NO_BGATHER", "1")] if not a.bgather and src == "vm_brisc.cpp" else []) + \
        ([("CFD_PHASE", "1")] if a.phase and src in ("vm_compute.cpp", "vm_brisc.cpp") else []) + \
        ([("CFD_TSORT", "1")] if a.tsort and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_SPREFETCH", "1")] if a.sprefetch and a.tabstream and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_BPATCH", str(a.bpatch))] if a.bpatch and src in ("vm_ncrisc.cpp", "vm_brisc.cpp") else []) + \
        ([("CFD_BGTS", str(a.bgts))] if a.bgts and src in ("vm_ncrisc.cpp", "vm_brisc.cpp") else []) + \
        ([("CFD_DENSE", "1")] if a.tabdense and src in ("vm_ncrisc.cpp", "vm_brisc.cpp", "vm_compute.cpp") else []) + \
        ([("CFD_TGTS", str(a.tgts))] if a.tgts and src in ("vm_ncrisc.cpp", "vm_compute.cpp") else []) + \
        ([("CFD_TPAT", str(a.tpat))] if a.tpat and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_DSHARE", "1"), ("CFD_DN", str(dshare[0])), ("CFD_DB", str(dshare[1])), ("CFD_DU", str(dshare[2])), ("CFD_DM", str(dshare[3])), ("CFD_DP", str(dshare[4]))] if dshare and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_DB", str(dshare[1]))] if dshare and dshare[1] and src == "vm_brisc.cpp" else []) + \
        ([("CFD_DU", str(dshare[2]))] if dshare and dshare[2] and src == "vm_compute.cpp" else []) + \
        ([("CFD_PSHARE", "1"), ("CFD_PN", str(pshare[0])), ("CFD_PB", str(pshare[1])), ("CFD_PU", str(pshare[2])), ("CFD_PM", str(pshare[3])), ("CFD_PP", str(pshare[4]))] if pshare and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_PB", str(pshare[1]))] if pshare and pshare[1] and src == "vm_brisc.cpp" else []) + \
        ([("CFD_PU", str(pshare[2]))] if pshare and pshare[2] and src == "vm_compute.cpp" else []) + \
        ([("CFD_DMP", "1")] if has_dmp and src in ("vm_ncrisc.cpp", "vm_brisc.cpp", "vm_compute.cpp") else []) + \
        ([("CFD_DMP_M", "1")] if has_dm and src in ("vm_ncrisc.cpp", "vm_compute.cpp") else []) + \
        ([("CFD_DMP_P", "1")] if has_dp and src in ("vm_ncrisc.cpp", "vm_compute.cpp") else []) + \
        ([("CFD_PMP_M", "1")] if ((pshare and pshare[3]) or wide_s5) and src == "vm_compute.cpp" else []) + \
        ([("CFD_PMP_P", "1")] if ((pshare and pshare[4]) or wide_s5) and src == "vm_compute.cpp" else []) + \
        ([("CFD_GTILE", "1")] if a.gtile and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_NT", str(m.T))] if m.T > 0 and a.gcache >= m.T and src == "vm_ncrisc.cpp" else []) + \
        ([("CFD_NARROW", str(CB_H))] if a.narrow and src == "vm_compute.cpp" else []) + \
        ([("CFD_NARROW_OUT", str(CB_OH))] if a.narrow >= 2 and src == "vm_compute.cpp" else []) + \
        ([("CFD_NFACES", str(nfaces_eff))] if nfaces_eff == 1 and src == "vm_compute.cpp" else []) + \
        ([("CFD_NROWS", str(nrows_eff))] if nrows_eff < 8 and src == "vm_compute.cpp" else []) + \
        ([("CFD_STOCK_SFPU", "1")] if a.stock_sfpu and src == "vm_compute.cpp" else []) + \
        ([("CFD_BREAK_SFPU", "1")] if a.sfpu_break and src == "vm_compute.cpp" else [])
    return k


acc = []
for t in (t_arena, t_c, t_b, t_n, t_tab, t_const, t_hist, t_out, t_home):
    acc += ttnn.TensorAccessorArgs(t).get_compile_time_args()
acc += [CB_OUT, CB_BS, m.T, m.hpages, RING_OUT, a.page, CB_XR, CB_SH, SHS, CB_FH, BWIN, BMAX, bfull]
nacc = [a.page, CB_CC]
for t in (t_const, t_home, t_c):
    nacc += ttnn.TensorAccessorArgs(t).get_compile_time_args()
nacc += [cbytes, a.nwin, NMAX] + ttnn.TensorAccessorArgs(t_n).get_compile_time_args() + [nfull, CB_GC, a.gcache]
nacc += ttnn.TensorAccessorArgs(t_blob).get_compile_time_args()   # CFD_TABSTREAM: after the gather cache args


def common_args(t):
    return [x.buffer_address() for x in (t["arena"], t_c, t_b, t_n, t_tab, t_const, t["hist"], t["out"])] + \
           [int(t["p0"].x), int(t["p0"].y), int(t["p1"].x), int(t["p1"].y), H, a.limit] + t["xyw"] + \
           [t["home"].buffer_address(), t_blob.buffer_address()]


common = common_args(TILES[0])   # main() repoints its arena and home between runs; the copies of --pack run once
# The B agent runs on BRISC with NoC 1 (multicast acks are reliable there, see run_vm.py --swap): on WH NCRISC
# executes from a 16 KB IRAM, which the fabric sender code overflows. The N agent runs on NCRISC with NoC 0.
_bn, _nn = (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0) if a.bnoc == 1 else (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
BCFG = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=_bn)
NCFG = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=_nn)
DIRS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}   # W E S N in mesh (row, col) steps
run_tag = [0]


def chip_program(rc):
    r, c = rc
    k = pid_at[rc]
    prog = ttnn.ProgramDescriptor()
    # semaphores and CBs first: setup_fabric_connection appends the connection's own semaphores to the program
    prog.semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]
    prog.cbs = cbs
    tail = [run_tag[0], k, c, C, r, R] + [pid_at[cells[q]] for q in range(K)]
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    um = [ttnn.UnpackToDestMode.Default] * NCB
    um[CB_V] = ttnn.UnpackToDestMode.UnpackToDestFp32
    um[CB_IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = um
    kernels = []
    for j, t in enumerate(TILES):
        rt, nrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rows = {}
        for i, (x, y) in enumerate(t["cores"]):
            g = k * P + i
            args = [i, int(E.tab_halo[g]) | (1 << 31 if NPL > 1 else 0), tab_gw[g]] + tail
            if i == 0:
                for d in range(4):
                    nb = (r + DIRS[d][0], c + DIRS[d][1])
                    if nb in node:
                        args += list(ttnn.setup_fabric_connection(node[rc], node[nb], a.rlink, prog, ttnn.CoreCoord(x, y)))
            if g in gtab:
                peer_chip = chip(gtab[g]["peer"])
                nb = cells[place[peer_chip]]
                args += list(ttnn.setup_fabric_connection(node[rc], node[nb], LINKS[gtab[g]["lane"]], prog, ttnn.CoreCoord(x, y)))
            rows[(x, y)] = args
            nrt[x][y] = [i, int(E.tab_halo[g]) | (1 << 31 if NPL > 1 else 0), TBP]
        width = max(len(v) for v in rows.values())
        for (x, y), v in rows.items():
            rt[x][y] = v + [0] * (width - len(v))
        crt = common if j == 0 else common_args(t)
        kernels += [
            kd("vm_brisc.cpp", [CB_V, CB_CC, CB_BC_, CB_NC_, CB_TAB, CB_HALO, CB_SYNC, CB_STAGE, CB_CB, CB_BC, CB_BN,
                                CB_NB, CB_DONE, CB_HDR, nv, P, cbytes, bbytes, nbytes, tbytes, hmax] + acc,
               BCFG, rt=rt, crt=crt, rng=t["grid"]),
            kd("vm_ncrisc.cpp", [CB_V, CB_NC_, CB_TAB, CB_HALO, CB_SYNC, CB_NC, CB_CN, CB_NB, CB_BN, CB_HDR, hmax, P,
                                 CB_IN, CB_RS, m.T, m.hpages, RING_IN] + nacc,
               NCFG, rt=nrt, crt=crt, rng=t["grid"]),
            kd("vm_compute.cpp", [CB_V, CB_CC, CB_TOK, CB_CB, CB_BC, CB_CN, CB_NC, CB_DONE, CB_HDR, nv, CB_SYNC, CB_IN,
                                  CB_OUT, a.page], cc, crt=[a.limit], rng=t["grid"])]
    prog.kernels = kernels
    return prog


class Aiclk:
    """tt_aiclk of every chip of the mesh every 20 ms, read from /sys/class/tenstorrent. The sysfs node of a visible chip
    is its TT_VISIBLE_DEVICES index unless --sysfs-nodes names them (the two numberings differ on some hosts)."""

    def __enter__(self):
        if a.sysfs_nodes:
            nodes = [int(x) for x in a.sysfs_nodes.split(",")]
            self.paths = [f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk" for n in nodes]
        else:
            # UMD indexes devices by PCI bus address; /dev/tenstorrent/N probe order can differ (e.g. qb1).
            by_pci = []
            for d in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
                try:
                    pci = os.path.basename(os.path.realpath(d / "device"))
                    by_pci.append((pci, str(d / "tt_aiclk")))
                except OSError:
                    pass
            by_pci.sort(key=lambda x: x[0])
            if by_pci and all(0 <= u < len(by_pci) for u in umd):
                self.paths = [by_pci[u][1] for u in umd]
            else:
                self.paths = [f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk" for n in umd]
        self.vals, self.stop = [], threading.Event()

        def loop():
            while not self.stop.is_set():
                for p in self.paths:
                    try:
                        v = int(open(p).read().split()[0])
                        if 0 < v < 5000:
                            self.vals.append(v)
                    except Exception:
                        pass
                time.sleep(0.02)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *x):
        self.stop.set()
        self.th.join()

    def summary(self):
        return dict(min=min(self.vals), max=max(self.vals), n=len(self.vals)) if self.vals else dict(min=None, max=None, n=0)


def main():
    global t_home, t_arena
    io = [t_arena, t_c, t_b, t_n, t_tab, t_const, t_hist, t_out, t_home, t_blob] + \
         [t[k] for t in TILES[1:] for k in ("arena", "hist", "out", "home")]
    walls, ticks, clks = [], [], []
    o = None
    assert not a.legs or IMG is not None, "--legs: with --from-images"
    assert not a.cases or (IMG is not None and not a.legs), "--cases: with --from-images, without --legs"
    if a.l1_check:
        return l1_check(io)
    if OVL:
        return main_overlap(io)
    rows_all = []
    nxt = None   # --cases: Ahead(staged["home"]) for the next case, built on the host during this case's run
    rep_ex = ThreadPoolExecutor(1) if a.cases else None
    prev_rep = None
    pr = image_dev.state_pages(IMG) if a.cases else None
    try:
        for rr in range(a.cases or a.legs or a.runs):
            if nxt is not None:   # placed into the same buffer: the program's addresses stay valid
                up("home", out=t_home, ah=nxt)
                nxt = None
                stamp("case %d: homes written" % rr)
            elif rr and a.legs:   # the next leg continues: homes stay on the device, the arena's state registers from the dump
                ttnn.deallocate(t_arena)
                t_arena = image_dev.upload(md, K, DEVBLK, image_dev.chip_shape(IMG, P, "arena"), lambda k, out: np.copyto(
                    out, image_dev.carry_arena(IMG, k, P, o[k * P:(k + 1) * P, 1024:].reshape(P, -1, 1024))))
                io[0] = t_arena
                common[0] = t_arena.buffer_address()
                stamp("leg %d: arena carried" % rr)
            elif rr:   # every run starts from the uploaded state: the DRAM homes were written by the last one
                if IMG is not None:
                    t_home = up("home", out=t_home)
                else:
                    ttnn.deallocate(t_home)
                    t_home = to_dev(home)
                io[-2] = t_home
                common[-2] = t_home.buffer_address()
            launch(rr, io)
            with Aiclk() as clk:
                w0 = time.time()
                enqueue(io)
                print("run %d: enqueued after %.1f s (compile included), waiting for the device" % (rr, time.time() - w0), flush=True)
                if rr + 1 < a.cases:
                    nxt = image_dev.Ahead(staged["home"])
                ttnn.synchronize_device(md)
                walls.append(time.time() - w0)
            clks.append(clk.summary())
            o = from_dev(t_out, np.uint32)
            o = o.reshape(K * P, -1)
            ticks.append(core0_ticks(o))
            print("run %d wall %.3f s core0 ticks %s aiclk %s" % (rr, walls[-1], ticks[-1], clks[-1]), flush=True)
            stamp("run %d done, dump read" % rr)
            if a.legs:   # every leg's history rows, in order
                hl = from_dev(t_hist, np.uint32).reshape(K, H, 16)
                rows_all += [{nm: float(hl[0, q, i:i + 1].view(np.float32)[0]) for i, nm in enumerate(E.out_names)}
                             for q in range(min(int(o.reshape(K * P, -1)[0, 14]), H))]
                if rows_all and not all(np.isfinite(v) for v in rows_all[-1].values()):
                    break   # this leg ended on a non-finite row: the next one would only carry it
            if a.cases:   # read device outputs now so t_home can be overwritten; assemble and save on the host while case rr+1 runs
                hist_c = from_dev(t_hist, np.uint32)
                hp_c = image_dev.download_state(md, cells, grid, cores, DEVBLK, t_home, P, HPG, pr)
                if prev_rep is not None:
                    prev_rep.result()
                prev_rep = rep_ex.submit(report, o, walls[-1:], ticks[-1:], clks[-1:], None, ".c%d" % rr, hist_c, hp_c)
        if prev_rep is not None:
            prev_rep.result()
    finally:
        if rep_ex is not None:
            rep_ex.shutdown(wait=True)
    if a.pack > 1:   # one row, state and written case per copy
        for j, t in enumerate(TILES):
            oj = from_dev(t["out"], np.uint32).reshape(K * P, -1)
            report(oj, walls, [core0_ticks(oj)], clks, None, ".c%d" % j, from_dev(t["hist"], np.uint32), home=from_dev(t["home"], np.float32))
    elif not a.cases:
        report(o, walls, ticks, clks, rows_all if a.legs else None, "")


def l1_check(io):
    """The kernel config buffer (binaries + runtime args + CB and semaphore config per core) is sized by metal when the
    program is enqueued, so the check enqueues it: limit 0 ends every kernel at entry, nothing runs."""
    try:
        vm_program()
        ttnn.generic_op(io, mesh_program())
        ttnn.synchronize_device(md)
    except RuntimeError as e:
        over = re.search(r"Program size \((\d+)\) too large for kernel config buffer \((\d+)\)", str(e))
        if not over:
            raise
        size, cap = map(int, over.groups())
        print("--l1-check: config buffer: over by %d B (program %d, buffer %d)%s" % (
            size - cap, size, cap, ", use --os %d" % (a.os + 1) if a.os < 3 else ""), flush=True)
        raise SystemExit(4)
    print("--l1-check: fits, %d B L1 spare, config buffer OK at --os %d" % (L1_CB - l1, a.os), flush=True)


def launch(rr, io):
    run_tag[0] += 1
    ttnn.synchronize_device(md)
    print("run %d: program built, launching" % rr, flush=True)


def vm_program():   # the solver's binaries are compiled from these defines (--os moves them on a config-buffer refusal)
    program_cache_for(ttnn, md, "vm", tuple(map(tuple, defs)))


def mesh_program():
    mpd = ttnn.MeshProgramDescriptor()
    for rc in cells:
        mc = ttnn.MeshCoordinate(*rc)
        mpd[ttnn.MeshCoordinateRange(mc, mc)] = chip_program(rc)
    return mpd


def _os_hint_path():
    root = os.environ.get("TT_METAL_CACHE") or os.path.expanduser("~/.cache/tt-metal")
    return Path(root) / "cfd_os_hints.json"


def _os_hint_key():
    h = hashlib.blake2b(digest_size=16)
    for fn in ("vm_brisc.cpp", "vm_ncrisc.cpp", "vm_compute.cpp", "vm_common.h"):
        p = DEV / fn
        if p.exists():
            h.update(fn.encode())
            h.update(p.read_bytes())
    d = sorted(kv for kv in defs if kv[0] != "CFD_OS")
    payload = json.dumps([a.arch, K, P, d, a.bpatch, a.bgts, a.tgts, a.tpat, a.tabdense,
                          a.tsort, a.sprefetch, a.icache, a.phase, a.gtile, a.gcache,
                          a.narrow, nfaces_eff, nrows_eff, a.stock_sfpu, a.sfpu_break,
                          dshare, pshare, has_dmp, has_dm, has_dp, wide_s5,
                          h.hexdigest()], separators=(",", ":"))
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()


def _os_hint_load(key):
    try:
        data = json.loads(_os_hint_path().read_text())
        val = data.get(key)
        return int(val) if isinstance(val, int) and 0 <= val <= 3 else None
    except Exception:
        return None


def _os_hint_save(key, val):
    try:
        p = _os_hint_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(p.read_text())
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        data[key] = int(val)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True))
        os.replace(tmp, p)
    except OSError:
        pass


def enqueue(io):
    """generic_op, and with no --os given a program over the kernel config buffer is rebuilt for size (--os 1, 2, then 3)
    instead of aborting: metal refuses it while finalizing offsets, before anything reaches the device. -Os changes
    code size only, never the arithmetic."""
    hkey = None
    bumped = False
    if OS_AUTO and a.os < 3:
        hkey = _os_hint_key()
        hint = _os_hint_load(hkey)
        if hint is not None and hint > a.os:
            a.os = hint
            defs[:] = [d for d in defs if d[0] != "CFD_OS"] + [("CFD_OS", str(a.os))]
    while True:
        try:
            vm_program()
            out = ttnn.generic_op(io, mesh_program())
            if bumped and hkey is not None:
                _os_hint_save(hkey, a.os)
            return out
        except RuntimeError as e:
            over = re.search(r"Program size \((\d+)\) too large for kernel config buffer \((\d+)\)", str(e))
            if not (over and OS_AUTO and a.os < 3):
                raise
            a.os += 1
            bumped = True
            defs[:] = [d for d in defs if d[0] != "CFD_OS"] + [("CFD_OS", str(a.os))]
            print("config buffer: program %s B over %s B, rebuilding at --os %d" % (*over.groups(), a.os), flush=True)


def next_homes():   # the next case's homes as one multi-device host tensor (the image's start or --state-in)
    return image_dev.host_shards(md, K, DEVBLK, *filled("home"))[0]


def core0_ticks(o):
    return [int(o[k * P, 10]) + (int(o[k * P, 58]) << 32) for k in range(K)]


def main_overlap(io):
    """--cases with --overlap 1. Every buffer the program addresses stays where it is; between two cases, on CQ 0 and
    only while no program runs, the case's dump, history and state home pages are copied into fresh device tensors and
    the next case's homes are copied in from a staging tensor, then the next case launches. CQ 1 only moves data
    between the host and DRAM tensors no program uses (never a device op: the program holds every worker core): it
    writes the staging homes during a case and reads the previous case's copies, so the host reads and saves case k
    while case k+1 runs. Per-case states equal the serial path's: the copies are exact, the program is the same."""
    Q0, Q1 = ttnn.QueueId(0), ttnn.QueueId(1)
    pr = image_dev.state_pages(IMG)
    stage = ttnn.allocate_tensor_on_device(t_home.shape, t_home.dtype, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    staged = nxt = None   # CQ 1's event after the staging write of the next case's homes, and those homes on the host
    prev = None     # the previous case's device copies + its wall/clock, read on CQ 1 while this case runs
    for rr in range(a.cases):
        if rr:
            ttnn.wait_for_event(Q0, staged)
            try:
                ttnn.copy(stage, t_home)
                stamp("case %d: homes copied from the stage" % rr)
            except Exception as e:   # a ttnn whose copy op does not take this tensor: the serial path's host write
                print("stage copy failed (%s), writing the homes from the host" % str(e).splitlines()[0][:120], flush=True)
                ttnn.copy_host_to_device_tensor(nxt, t_home)
                stamp("case %d: homes written" % rr)
            nxt = None
        copied = ttnn.record_event(md, cq_id=Q0)   # the stage is free for CQ 1 once this point of CQ 0 has run
        launch(rr, io)
        with Aiclk() as clk:
            w0 = time.time()
            enqueue(io)
            print("run %d: enqueued after %.1f s (compile included), waiting for the device" % (rr, time.time() - w0), flush=True)
            if prev is not None:   # case rr-1's answer, read over CQ 1 while case rr runs
                report_copies(*prev)
                prev = None
            if rr + 1 < a.cases:
                nxt = next_homes()
                stamp("case %d: homes built on the host" % (rr + 1))
                ttnn.wait_for_event(Q1, copied)   # the stage is free once the copy out of it ran
                ttnn.copy_host_to_device_tensor(nxt, stage, cq_id=Q1)
                staged = ttnn.record_event(md, cq_id=Q1)
                stamp("case %d: homes staged" % (rr + 1))
            ttnn.synchronize_device(md, Q0)
            wall = time.time() - w0
        # case rr's outputs out of the buffers the next case overwrites, on the device (the CQ 0 copies run before the next
        # launch; CQ 1 reads them after this event)
        home3 = ttnn.reshape(t_home, ttnn.Shape([P, HPG, image_dev.LANES]))   # each device's homes as (core, page, lane)
        # the dump is read here on CQ 0 (~1.3 s): a row-major clone stages whole rows in L1 and t_out's (1 + nv) * 4 KB
        # rows do not fit (1.58 MB on Small k32); the history and the state pages have narrow rows and are copied
        # one slice over the span of the state page ranges: one program, where a slice per range compiled one per range
        # and nearby ranges can share a program cache key on ttnn 0.68.0 (fast_ttnn.program_cache_for)
        if pr:
            program_cache_for(ttnn, md, "slice", (P, HPG, pr[0][0], pr[-1][1]))
        snap = (ttnn.from_device(t_out), ttnn.clone(t_hist), pr and ttnn.slice(home3, [0, pr[0][0], 0], [P, pr[-1][1], image_dev.LANES]))
        done = ttnn.record_event(md, cq_id=Q0)
        stamp("run %d done (wall %.3f s), outputs copied on the device" % (rr, wall))
        prev = (rr, snap, done, pr, wall, clk.summary())
    report_copies(*prev)
    ttnn.deallocate(stage)


def report_copies(rr, snap, done, pr, wall, clk):
    Q1 = ttnn.QueueId(1)
    ttnn.wait_for_event(Q1, done)
    t_o, t_h, t_span = snap
    rd = lambda t: ttnn.from_device(t, queue_id=Q1)
    o = mesh_np(t_o, np.uint32).reshape(K * P, -1)   # already on the host
    hist = mesh_np(rd(t_h), np.uint32)
    span = pr and ttnn.to_numpy(rd(t_span), mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).view(np.uint32)
    hp = [span[:, lo - pr[0][0]:hi - pr[0][0]] for lo, hi in pr]
    for t in (t_h, t_span) if pr else (t_h,):
        ttnn.deallocate(t)
    stamp("case %d: outputs read on CQ 1" % rr)

    home_pages = image_dev.spread_pages(hp, P, HPG, pr)   # device d's homes with only the state page ranges filled
    tk = core0_ticks(o)
    print("run %d wall %.3f s core0 ticks %s aiclk %s" % (rr, wall, tk, clk), flush=True)
    report(o, [wall], [tk], [clk], None, ".c%d" % rr, hist=hist, home_pages=home_pages)


def mesh_np(h, dt):   # a multi-device HOST tensor back in block order (from_dev without the device read)
    x = ttnn.to_numpy(h, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).view(dt)
    return x.reshape(K, -1, *x.shape[1:])[list(place)].reshape(x.shape)




def report(o, walls, ticks, clks, rows_legs, tag, hist=None, home_pages=None, home=None):
    hdr = o[:, :1024]
    hist_all = from_dev(t_hist, np.uint32) if hist is None else hist
    hist_all = hist_all.reshape(K, H, 16)
    nrow = int(hdr[0, 14])
    rows = [{nm: float(hist_all[0, q, i:i + 1].view(np.float32)[0]) for i, nm in enumerate(E.out_names)}
            for q in range(min(nrow, H))]
    if rows_legs is not None:
        rows, nrow = rows_legs, len(rows_legs)
    state_fn = None
    state_fut = None
    if IMG is not None:   # chip k's DRAM homes come back from the device that ran block k
        dev_of = {DEVBLK[d]: d for d in range(K)}
        pr = image_dev.state_pages(IMG)
        home_pages = home_pages or image_dev.download_state(md, cells, grid, cores, DEVBLK, t_home, P, HPG, pr)
        state_fn = lambda _o=o, _hp=home_pages, _do=dev_of: IMG.state(
            lambda k: _o[k * P:(k + 1) * P, 1024:].reshape(P, -1, 1024).view(np.float32),
            lambda k: _hp(_do[k]).view(np.float32))
        if ref is None:
            # Overlap IMG.state unpack + field write + state save with close_mesh_device.
            dev_state = None
            state_fut = _UNPACK_POOL.submit(state_fn)
        else:
            dev_state = state_fn()
        print("state: %d of %d home pages read, ranges %s" % (sum(h - l for l, h in pr), HPG, pr), flush=True)
        stamp("state downloaded")
    else:
        home_out = from_dev(t_home, np.float32) if home is None else home
        home_out = home_out.reshape(K * P, HPG, 1024)
        dev_state = E.state_from_arena(o[:, 1024:].reshape(K * P, nv, 1024).view(np.float32), home_out)
    amax = max(c["max"] or 0 for c in clks) or 1000
    suspect = clock_suspect(ticks, walls, amax)
    if suspect:
        print("WARNING: " + suspect, flush=True)
    h = hdr.astype(np.int64)
    for w in (48, 50, 51, 52, 53, 54, 56):   # MESH_ACC's carry word is w + 400
        h[:, w] += h[:, w + 400] << 32
    root = [k * P for k in range(K)]
    gws = sorted(gtab)
    res = dict(tabdense=a.tabdense, jointred=a.jointred, cg1=a.cg1, fold1=a.fold1, fusepart=a.fusepart, gsplit=a.gsplit, wplace=a.wplace, bcast=a.bcast, ring=a.ring, page=a.page, nwin=a.nwin, sched=a.sched, dedup=a.dedup, tsort=a.tsort, bpatch=a.bpatch, bgts=a.bgts, tgts=a.tgts, tpat=a.tpat, dshare=a.dshare, pshare=a.pshare, sprefetch=a.sprefetch, usolve=a.usolve, tsolve=a.tsolve, ucad=a.ucad, uomega=a.uomega, gtile=a.gtile, amg=a.amg, amg_kind=a.amg_kind, amg_shape=a.amg_shape, amg_depth=a.amg_depth, amg_min_core=a.amg_min_core, hoist=a.hoist, tabstream=a.tabstream, state_in=a.state_in, gcache=a.gcache, icache=a.icache, red2=m.red2, redm=m.redm, red2_joint=a.red2_joint, fuse=a.fuse, what=a.what, n=a.n, chips=umd, mesh=[R, C], K=K, layout=a.layout, T=m.T, l1_vec=a.l1, ndram=m.ndram, narrow=a.narrow, case=a.case,
               plan=info, sizes=E.sizes(), l1=l1, cores=P, pack=a.pack, rows=nrow, walls=walls, ticks=ticks,
               ms_device=[max(t) / amax / 1e3 for t in ticks], aiclk=clks, aiclk_suspect=suspect,
               same_history_all_chips=bool(all(np.array_equal(hist_all[0, :nrow], hist_all[k, :nrow]) for k in range(K))),
               all_cores_done=bool(np.all(hdr[:, 18] == 0xB0DE0000)),
               abort=dict(cores=int(np.sum(hdr[:, 34] != 0)),
                          brisc=sorted({(int(x), int(q)) for x, q in hdr[:, 30:32] if x}),
                          ncrisc=sorted({(int(x), int(q)) for x, q in hdr[:, 32:34] if x}),
                          # per chip: {reason: cores} for BRISC / NCRISC, and each gateway's own reason
                          chips={k: [dict(sorted(collections.Counter(int(x) for x in hdr[k * P:(k + 1) * P, c] if x).items()))
                                     for c in (30, 32)] for k in range(K)},
                          gw={int(g): int(hdr[g, 30]) for g in gws},
                          compute={k_: sorted({(int(x) >> 24, int(x) & 0xffffff) for x in hdr[:, c_] if x})
                                   for k_, c_ in (("unpack", 35), ("math", 36), ("pack", 37))},
                          cdone_timeout=int(np.sum(hdr[:, 38] != 0))),
               counts=dict(red=int(hdr[0, 13]), halo=int(hdr[0, 17]), rows=nrow),
               stage=dict(root=[int(h[q, 57]) for q in root], gw={int(g): int(h[g, 57]) for g in gws}),
               mesh_cyc=dict(barrier=[int(h[q, 56]) for q in root], xred=[int(h[q, 48]) for q in root],
                             xred_n=[int(h[q, 49]) for q in root],
                             halo_all_max=int(h[:, 54].max()), halo_all_med=float(np.median(h[:, 54])),
                             gw={int(g): dict(relay=int(h[g, 50]), members=int(h[g, 51]), rcred=int(h[g, 52]),
                                              send=int(h[g, 53])) for g in gws}),
               last=rows[-1] if rows else None, diverged=diverged(rows))
    if a.phase:   # hdr 512 + 2 id MATH, 544 BRISC, 576 B_RED, 608 B_HALO, 640 B_WAITC (vm_compute / vm_brisc CFD_PHASE)
        from ttfluid.resident.program import PHASES
        hz = amax * 1e6
        w64 = lambda base, i: o[:, base + 2 * i].astype(np.float64) + o[:, base + 2 * i + 1].astype(np.float64) * 2.0 ** 32
        tot = sum(w64(512, i) for i in range(16))
        ph = {}
        for i, nm in list(enumerate(PHASES)) + [(15, "init")]:
            x = w64(512, i) / hz
            if not x.any():
                continue
            st = lambda v: dict(min=float(v.min()), med=float(np.median(v)), max=float(v.max()))
            ph[nm] = dict(**st(x), share=float(np.median(w64(512, i) / np.maximum(tot, 1))),
                          brisc=st(w64(544, i) / hz), red=st(w64(576, i) / hz), halo=st(w64(608, i) / hz), waitc=st(w64(640, i) / hz))
            print("phase %-12s math s min %.4f med %.4f max %.4f share %5.1f%% | brisc red med %.4f halo med %.4f waitc med %.4f"
                  % (nm, x.min(), np.median(x), x.max(), 100 * ph[nm]["share"], ph[nm]["red"]["med"], ph[nm]["halo"]["med"],
                     ph[nm]["waitc"]["med"]), flush=True)
        res["phase"] = ph
    if a.prof:
        from ttfluid.resident.census import prof
        res["census"] = prof(hdr)
    if ref is not None:
        eh, es = ref
        worst = 0.0
        for x, y in zip(eh, rows):
            for kk in x:
                if not kk.startswith("its"):
                    worst = max(worst, abs(x[kk] - y[kk]) / max(abs(x[kk]), 1e-30))
        res["vs_emu"] = dict(rows=(len(eh), len(rows)), worst_rel=worst,
                             its_equal=all(x.get(kk) == y.get(kk) for x, y in zip(eh, rows) for kk in x if kk.startswith("its")),
                             state={kk: float(np.max(np.abs(np.asarray(es[kk], np.float64) - dev_state[kk])) /
                                              max(float(np.max(np.abs(es[kk]))), 1e-30)) for kk in es if np.size(es[kk])}
                             if len(eh) == len(rows) else None)   # a shorter reference (--emu-rows) ends at another state
    if tag:
        res["case_index"] = int(tag[2:])
    state_path = str(Path(a.out).with_suffix("")) + f"{tag}_{a.what}_{R}x{C}_state.npz"
    if a.write and a.what == "case" and not res["abort"]["cores"]:
        import shutil
        from ttfluid.resident.program import apply_state
        out = Path(a.write + (tag if a.pack > 1 else ""))
        st_src = state_fut if state_fut is not None else dev_state

        def _write(out=out, st_src=st_src, nrow=nrow):   # one writer thread: apply_state + write of a --pack copy in turn
            if not out.exists():
                out.mkdir(parents=True)
                for d in ("0", "constant", "system"):
                    shutil.copytree(Path(a.case) / d, out / d)
            st = st_src.result() if hasattr(st_src, "result") else st_src
            s2 = _WRITER.result()   # apply_state replaces all it writes, so every --pack copy shares it
            apply_state(s2, st, nrow)
            s2.write(out)
            stamp("fields written")

        # Host only: finishes in parallel with close_mesh_device and state save.
        _WRITES.append(_WRITE_POOL.submit(_write))
        res["written"] = f"{out}/{nrow}"
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    _submit_save(state_path, state_fut if state_fut is not None else (state_fn if dev_state is None else {kk: np.asarray(v) for kk, v in dev_state.items()}), json.dumps(rows))
    if res["abort"]["cores"] or not nrow:   # a run that aborted on its bounded waits is a failure, not a row
        raise SystemExit(3)
    if res["diverged"]:   # the state is saved and the row is in the result; the answer is not one
        if not a.cases:
            raise SystemExit(4)
        diverged_cases.append(tag)   # the program ended by itself, so the cases after this one still run


_SAVER = ThreadPoolExecutor(1)
_SAVES = []
_WRITE_POOL = ThreadPoolExecutor(1)   # --write's final fields, waited for after the mesh is closed
_WRITES = []
_UNPACK_POOL = ThreadPoolExecutor(1)  # IMG.state unpack shared by _WRITE_POOL and _SAVER


def _save_state(path, state_dict, hist_json):
    from ttfluid.lower.image import save_state
    if hasattr(state_dict, "result"):
        state_dict = {kk: np.asarray(v) for kk, v in state_dict.result().items()}
    elif callable(state_dict):
        state_dict = {kk: np.asarray(v) for kk, v in state_dict().items()}
    save_state(path, state_dict, hist_json=hist_json, ell_order=ELL_ORDER)
    stamp("state saved")


def _submit_save(path, state_dict, hist_json):
    while _SAVES:
        _SAVES.pop(0).result()
    _SAVES.append(_SAVER.submit(_save_state, path, state_dict, hist_json))


_exit_ok = False
try:
    main()
    if diverged_cases:   # a process with a diverged case fails like a single diverged run, after every case has run
        print("status 4: %d of %d cases diverged (%s)" % (len(diverged_cases), a.cases, " ".join(diverged_cases)), flush=True)
        raise SystemExit(4)
    _exit_ok = True
finally:   # a failed build or run must still release the mesh, or the interpreter hangs at exit
    if _PRELOADER is not None:
        _PRELOADER.close()
    forget_programs(md)
    ttnn.close_mesh_device(md)
    if FAB:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    stamp("mesh closed")
    try:
        while _SAVES:
            _SAVES.pop(0).result()
        while _WRITES:
            _WRITES.pop(0).result()
    finally:
        _SAVER.shutdown(wait=True)
        _WRITE_POOL.shutdown(wait=True)
        _UNPACK_POOL.shutdown(wait=True)
        if _WRITER_EX is not None:
            _WRITER_EX.shutdown(wait=True)
if _exit_ok:
    sys.stdout.flush()
    sys.stderr.flush()
    import ttfluid.device
    if not ttfluid.device.IN_CLI:   # standalone: skip interpreter teardown; under `ttfluid run` the cli still reports
        os._exit(0)

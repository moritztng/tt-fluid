"""Map each parked RISC of a hung tt-fluid run to its kernel source line. The kernel text
address comes from the core launch message (kernel_config_base[TENSIX] + kernel_text_offset[proc], as tt-triage does).
Non-halting reads only. Usage: TT_VISIBLE_DEVICES=8,9 exa_venv/bin/python bench/hang/coremap.py OUT.txt CACHE_KERNELS_DIR FW_BRISC_ELF"""
import collections, glob, os, subprocess, sys
from elftools.elf.elffile import ELFFile
from ttexalens.tt_exalens_init import init_ttexalens
from ttexalens.tt_exalens_lib import read_from_device, parse_elf
from ttexalens.memory_access import MemoryAccess

out, kdir, fw = sys.argv[1], sys.argv[2], sys.argv[3]
REGS = "--regs" in sys.argv
DUMP = [a for a in sys.argv if a.startswith("--dump=")]   # --dump=LO:HI hex L1 window, saved per core for 3 stuck + 2 finished cores per chip
ndump = collections.Counter()
CBS = "--cbs" in sys.argv   # print the core CB table (launch msg local_cb_offset/mask) and save each core cb_sync (index 6)
cbtab = {}   # halt each RISC parked on one PC in a cfd_ helper, dump its GPRs, resume
A2L = glob.glob(os.path.expanduser("~/flx3/venv/lib/python3*/site-packages/ttnn/runtime/sfpi/compiler/bin"))[0] + "/riscv-tt-elf-addr2line"
RISCS = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
KDIRS = {"brisc": "vm_brisc", "ncrisc": "vm_ncrisc", "trisc0": "vm_compute", "trisc1": "vm_compute", "trisc2": "vm_compute"}
var = collections.defaultdict(dict)   # risc -> hash -> (elf, sh_addr, text)
for r in RISCS:
    for e in glob.glob(os.path.join(kdir, KDIRS[r], "*", r, r + ".elf")):
        s = ELFFile(open(e, "rb")).get_section_by_name(".text")
        var[r][e.split("/")[-3]] = (e, s["sh_addr"], s.data())
ctx = init_ttexalens()
F = parse_elf(fw, ctx)
TENSIX = F.get_enum_value("ProgrammableCoreType::TENSIX")
PT = {"brisc": "DM0", "ncrisc": "DM1", "trisc0": "MATH0", "trisc1": "MATH1", "trisc2": "MATH2"}
PT = {r: F.get_enum_value("TensixProcessorTypes::" + v) for r, v in PT.items()}
lines, cnt, nstuck = [], collections.Counter(), collections.Counter()
for did, dev in ctx.devices.items():
    for blk in dev.get_blocks("functional_workers"):
        try:
            loc = blk.location
            mb = F.read_global("mailboxes", MemoryAccess.create_l1(loc))
            rp = int(mb.launch_msg_rd_ptr)
            kc = mb.launch[rp].kernel_config
            base = int(kc.kernel_config_base[TENSIX])
            if base >= 0x180000:
                lines.append("BADBASE dev%s %s base=%#x rd=%d" % (did, loc.to_str("logical"), base, rp)); continue
            if base == 0:
                continue
            go = int(mb.go_messages[0].signal) if hasattr(mb, "go_messages") else -1
            row = []
            for r in RISCS:
                pcs = sorted(set(blk.get_risc_debug(r).get_pc() for _ in range(3)))
                off = base + int(kc.kernel_text_offset[PT[r]])
                if all(pc < off for pc in pcs):
                    row.append("%s fw %s" % (r, ",".join(hex(p) for p in pcs))); continue
                best, score = None, 0.0
                for h, (e, la, data) in var[r].items():
                    l1 = read_from_device(loc, off, did, min(len(data), 2048), context=ctx)
                    sc = sum(x == y for x, y in zip(l1, data)) / len(l1)
                    if sc > score: best, score = h, sc
                e, la, _ = var[r][best]
                locs = []
                for pc in pcs:
                    o = subprocess.run([A2L, "-f", "-i", "-C", "-e", e, hex(pc - off + la)], capture_output=True, text=True).stdout.split("\n")
                    fl = [x.split("/")[-1] for x in o[1::2] if x]
                    locs.append("%#x %s %s" % (pc, o[0][:40], "<".join(fl[:3])))
                    cnt[(r, fl[0] if fl else "?")] += 1
                if REGS and len(pcs) == 1 and "cfd_" in locs[0]:
                    rd = blk.get_risc_debug(r)
                    try:
                        with rd.ensure_halted():
                            g = [rd.read_gpr(i) for i in range(32)]
                        o = subprocess.run([A2L, "-f", "-C", "-e", e, hex(g[1] - off + la)], capture_output=True, text=True).stdout.split("\n")
                        nm = ("ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
                              "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6")
                        locs.append("REGS %s ra->%s %s" % (" ".join("%s=%#x" % (nm[i - 1], g[i]) for i in range(1, 32)), o[0][:30], o[1].split("/")[-1]))
                    except Exception as ex:
                        locs.append("REGS halt failed: %s" % str(ex)[:120])
                nstuck[(did, r)] += 1
                row.append("%s var=%s match=%.3f %s" % (r, best[:8], score, " | ".join(locs)))
            if CBS and base < 0x180000:
                cbo, cbm = int(kc.local_cb_offset), int(kc.local_cb_mask)
                w = read_from_device(loc, base + cbo, did, 4 * 4 * 32, context=ctx)
                w = [int.from_bytes(bytes(w[i:i + 4]), "little") for i in range(0, len(w), 4)]
                tab = {i: tuple(w[4 * i:4 * i + 4]) for i in range(32) if cbm >> i & 1}
                if did not in cbtab:
                    cbtab[did] = tab
                    lines.append("CBTAB dev%s %s mask=%#x %s" % (did, loc.to_str("logical"), cbm, " ".join("%d:%#x+%#x" % (i, t[0], t[1]) for i, t in tab.items())))
                elif tab != cbtab[did]:
                    lines.append("CBTAB-DIFF dev%s %s %s" % (did, loc.to_str("logical"), " ".join("%d:%#x+%#x" % (i, t[0], t[1]) for i, t in tab.items())))
                if 16 in tab:   # CB_HDR: hdr[30] fail reason, hdr[31] pc, hdr[60..63] debug-trap record (code, w0, n, xy)
                    hw = read_from_device(loc, tab[16][0], did, 64 * 4, context=ctx)
                    hw = [int.from_bytes(bytes(hw[i:i + 4]), "little") for i in range(0, 256, 4)]
                    if hw[30] or hw[60]:
                        lines.append("HDR dev%s %s why=%d pc=%d trap=%d w=%#x n=%d xy=%#x" % (did, loc.to_str("logical"), hw[30], hw[31], hw[60], hw[61], hw[62], hw[63]))
                if 6 in tab:
                    a0, sz = tab[6][0], tab[6][1]
                    tail = read_from_device(loc, a0 + sz - 640, did, 640, context=ctx)
                    tw = [int.from_bytes(bytes(tail[i:i + 4]), "little") for i in range(0, 640, 4)]
                    lines.append("SYNCTAIL dev%s %s [%#x..%#x) %s" % (did, loc.to_str("logical"), a0 + sz - 640, a0 + sz, " ".join("%x" % x for x in tw)))
            if DUMP:
                lo, hi = (int(x, 16) for x in DUMP[0][7:].split(":"))
                kind = "stuck" if any("var=" in x for x in row) else "done"
                if ndump[(did, kind)] < (3 if kind == "stuck" else 2):
                    ndump[(did, kind)] += 1
                    open("%s.l1_dev%s_%s_%s.bin" % (out, did, loc.to_str("logical").replace(",", "-"), kind), "wb").write(bytes(read_from_device(loc, lo, did, hi - lo, context=ctx)))
            lines.append("dev%s %s rd=%d base=%#x go=%#x :: %s" % (did, loc.to_str("logical"), rp, base, go, " ;; ".join(row)))
        except Exception as ex:
            lines.append("ERR dev%s %s %s" % (did, blk.location.to_str("logical"), str(ex)[:160]))
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n\nIN-KERNEL cores per (dev, risc): %s\n\nSUMMARY (risc, innermost line): count\n" % dict(nstuck))
    for k, v in cnt.most_common(): f.write("%s %d\n" % (k, v))
print(open(out).read()[-4000:])

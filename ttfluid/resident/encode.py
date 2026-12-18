"""Encode a lowered Machine program for the device: three uint32 instruction streams (compute, BRISC, NCRISC) that
share one control flow, the per-core tables NCRISC and BRISC read, the initial arena of every core and the DRAM
constant store. The kernels in resident/device/ decode exactly this.

Word: op | f0 << 8 | f1 << 12 | f2 << 16 | f3 << 20 (4-bit Dest slot fields), some ops followed by operand words.
Compute LD / ST / RVF / LDS carry their tile in the top 16 bits (op | slot << 8 | tile << 16), C_TBEG its count
there. Branch targets are word offsets in the agent's own stream.

Multi-tile vectors (T > 1): a block touching a cell vector runs once per tile between C_TBEG T and C_TEND; LD, LDS
and ST carrying the TILE bit add the loop counter to their tile operand (a vector's T tiles are contiguous).

DRAM homes (Machine l1_vec): compute loads a DRAM vector's tile with C_LDR from the input ring, whose pages the
reader builds in the same order (N_STREAM: per tile, per ldr: the source read at its shift, or zeros, then the map's
residue patched in), and stores one with C_STW to the output ring, which the writer drains (B_SINK). A source is a
descriptor word kind << 28 | value: 0 an L1 tile, 1 a DRAM home at tile offset value (page core * hpages + value + t),
2 a DRAM constant at tile offset value (page core * cpages + value + t), 3 none. Every slot and constant has its own
tile count, so a coarse multigrid level takes its own pages, not a fine vector's T. A page is written at the 32-B phase of its DRAM source (a DRAM
read must keep the address mod 32), so C_LDR skips `page_phase` 16-B units.
"""
from concurrent.futures import ThreadPoolExecutor
import functools
import threading

import numpy as np


@functools.lru_cache(maxsize=8)
def _enc_pool(nw):
    return ThreadPoolExecutor(max_workers=nw)

from .machine import LANES, DBASE, KBASE, NH, red_pairs, widen_bf16

# compute
C_END, C_ACQ, C_COMMIT, C_REL, C_LD, C_ST, C_FILL, C_RVF = range(8)
C_BIN = {"add": 8, "sub": 9, "mul": 10, "div": 11, "max": 12, "min": 13}
C_WHERE, C_CPD = 14, 15
C_UN = {k: 16 + i for i, k in enumerate(("neg", "abs", "sqrt", "tanh", "log", "exp", "gtz", "gez", "ltz", "lez",
                                         "eqz", "nez"))}
C_FOLD, C_TOK, C_SIGB, C_SIGN, C_WAITB, C_WAITN, C_JMP, C_BRT, C_LDS, C_TBEG, C_TEND, C_LDR, C_STW = range(28, 41)
C_MAD, C_MSB = 41, 42   # a = d + b c, a = d - b c
C_LDRH = 43             # C_LDR of a bf16 page (Machine narrow), widened to fp32 in Dest
C_STWH = 44             # C_STW packed to bf16 (Machine narrow 2)
C_PH = 45               # phase marker (Encoded(phase=...)): phase id in the top 16 bits; vm_compute CFD_PHASE
NARROW = 1 << 27        # desc bit: a bf16 constant page (vm_ncrisc window)
C_LDK = 46              # C_LDR of a constant page the fold table may serve (Machine kfold): bits 12 up = the
#                         constant's page offset; a non-zero code of page offset + tile fills the slot, no page comes
C_TBEGM = 47
C_BSUM, C_ALD, C_CSTR, C_CST, C_STR, C_ALDR, C_CSTWR, C_AFILL, C_ABSUM, C_LD2, C_ALD2, C_LDR2, C_ALDR2 = range(48, 61)             # fused bsum: dst s = sum_{k=0..S-1} lds(r, k*w) using scratch t; word 1 = S | (w//4)<<16            # masked tile loop (--deadpass): bits 8..15 = t0, bits 16..31 = t1; next word = dpid | body_words << 16
FOLD = 1 << 26          # desc bit: the reader skips the pages of this constant that the fold table codes (vm_ncrisc)
TILE = 0x80     # op bit: tile operand += loop counter
# BRISC
B_END, B_SIGC, B_WAITC, B_SIGN, B_WAITN, B_HALO, B_RED, B_OUT, B_FETCH, B_JMP, B_BRT, B_SINK = range(12)
B_SCAL = 16     # bscal: a scalar block on BRISC (lane 0, soft-float; uops in the compute encoding)
B_PH = 17       # phase marker, phase id in bits 8-11 (vm_brisc CFD_PHASE)
B_GATHER = 15   # bgather: a local-only gather on BRISC (prof slots 12..14 are HALO's parts)
# NCRISC
N_END, N_SIGC, N_WAITC, N_SIGB, N_WAITB, N_GATHER, N_HALO, N_JMP, N_BRT, N_STREAM, N_CODE, N_CODEAT = range(12)
PW = 256        # paged compute code: words per page (1 KB)
NONE16 = 0xFFFF


def W(op, a=0, b=0, c=0, d=0):
    return op | a << 8 | b << 12 | c << 16 | d << 20


# Wide gather entries (run_mesh sets WIDE when a core holds more than 65,536 lanes, T > 64): an entry is the low 32 bits
# of lane << 22 | idx, i.e. its destination lane within its tile (10 b) over a 22-bit source lane / halo position, and
# a halo send word is lane | run length << 20. Only with the streamed tables (tabstream.py), whose walk is per tile.
WIDE = False
DA = 32   # DRAM read alignment in bytes (NOC_DRAM_READ_ALIGNMENT_BYTES): 32 Wormhole, 64 Blackhole (run_mesh --arch)


def page_phase(d):
    """16-B units a page built from a source read at lane offset d starts after the page base."""
    return ((4 * d) & (DA - 1)) >> 4


def phase_h(d):
    """page_phase() of a bf16 page: 2 B a lane."""
    return ((2 * d) & (DA - 1)) >> 4


def f32bits(v):
    return int(np.float32(v).view(np.uint32))



def kfold_table(pages, entries):
    """The fold table of one core. pages: (cpages, LANES) uint32, the core's DRAM constant pages as the image stores
    them. A page whose 1,024 words are one bit pattern is uniform; the palette is the three patterns with the most
    uniform pages (ties: the smaller pattern), and such a page gets code 1 + its palette index, every other page and
    every entry past the pages code 0 (streamed). Returns (palette (3,) uint32, codes (entries,) uint8). Content
    only, so the encoder, the emulator and the census (tools/const_census.py) agree on it by calling this."""
    pal, code = np.zeros(3, np.uint32), np.zeros(entries, np.uint8)
    if len(pages):
        uni = (pages == pages[:, :1]).all(1)
        vals, cnt = np.unique(pages[uni, 0], return_counts=True)
        top = vals[np.lexsort((vals, -cnt))[:3]]
        pal[:len(top)] = top
        for k, v in enumerate(top):
            code[:len(pages)][uni & (pages[:, 0] == v)] = k + 1
    return pal, code


def kfold_words(pal, code):
    """The table's words as the arena holds them: palette in words 0-2, word 3 zero, page i's code in bits
    2 (i & 15) of word 4 + (i >> 4)."""
    c = np.zeros(-(-len(code) // 16) * 16, np.uint32)
    c[:len(code)] = code
    return np.r_[pal, np.uint32(0), (c.reshape(-1, 16) << (2 * np.arange(16, dtype=np.uint32))).sum(1, dtype=np.uint32)]


def kfold_codes(words, i):
    """Codes of pages i (any integer array) read back from table words (..., n): kfold_words inverted, as the kernels do."""
    i = np.asarray(i)
    return (np.take_along_axis(words, np.broadcast_to(4 + (i >> 4), words.shape[:-1] + i.shape[-1:]), -1)
            >> (2 * (i & 15)).astype(np.uint32)) & 3


class Stream:
    def __init__(self, paged=False):
        self.w, self.fix, self.lab, self.paged = [], [], {}, paged

    def __call__(self, *words):
        if self.paged and len(self.w) // PW != (len(self.w) + len(words) - 1) // PW:
            while len(self.w) % PW:     # an op never straddles two pages (C_JMP: on to the next page)
                self.w.append(C_JMP)
        self.w.extend(int(x) & 0xFFFFFFFF for x in words)

    def target(self, L):
        if self.paged:              # paged compute ignores jump targets; the word keeps the op's length
            self.w.append(0)
            return
        self.fix.append((len(self.w), L))
        self.w.append(0)

    def label(self, L):
        self.lab[L] = len(self.w)

    def insert(self, pos, words):
        """Insert words at pos (before anything already there); fixups after it move, labels stay."""
        k = len(words)
        self.w[pos:pos] = [int(x) & 0xFFFFFFFF for x in words]
        self.fix = [(q + k if q >= pos else q, L) for q, L in self.fix]

    def done(self):
        for pos, L in self.fix:
            self.w[pos] = self.lab[L]
        return np.array(self.w, np.uint32)


SYNC = {  # MIR ('sync', X, Y) -> (stream, op) pairs: X signals, Y waits
    ("C", "B"): (("c", C_SIGB), ("b", B_WAITC)),
    ("B", "C"): (("b", B_SIGC), ("c", C_WAITB)),
    ("C", "N"): (("c", C_SIGN), ("n", N_WAITC)),
    ("N", "C"): (("n", N_SIGC), ("c", C_WAITN)),
    ("B", "N"): (("b", B_SIGN), ("n", N_WAITB)),
    ("N", "B"): (("n", N_SIGB), ("b", B_WAITN)),
}


def _pad(rows):
    out = np.zeros((len(rows), max(max(len(r) for r in rows), 1)), np.uint32)
    for i, r in enumerate(rows):
        if len(r):
            out[i, :len(r)] = np.fromiter(r, np.uint32, count=len(r)) if isinstance(r, list) else r
    return out


def runs(lanes):
    """A halo send list with its runs marked: a run of consecutive lanes keeps every lane, its first one carries the
    run's length << 16 (1 for a lone value), the others 0 there; readers mask with 0xffff (vm_brisc B_HALO copies runs)."""
    n = len(lanes)
    if not n:
        return []
    w = np.array(lanes, dtype=np.int64, copy=True)
    rs, rmax = (20, 4095) if WIDE else (16, 65535)
    assert w.max() < 1 << rs
    if n == 1:
        w[0] |= 1 << rs
        return w.tolist()
    if WIDE:   # a run longer than the length field splits: every rmax-th lane of a run heads a new one
        head = np.empty(n, dtype=bool)
        head[0] = True
        head[1:] = (w[1:] - w[:-1]) != 1
        idx = np.arange(n)
        k = idx - np.maximum.accumulate(np.where(head, idx, 0))
        head |= (k % rmax) == 0
        h = np.flatnonzero(head)
    else:
        br = np.flatnonzero((w[1:] - w[:-1]) != 1)
        h = np.empty(len(br) + 1, dtype=np.intp)
        h[0] = 0
        h[1:] = br + 1
    rl = np.empty(len(h), dtype=np.int64)
    rl[:-1] = h[1:] - h[:-1]
    rl[-1] = n - h[-1]
    w[h] |= rl << rs
    return w.tolist()


def hrun_words(lane, idx, rmin=8):
    """hrun: a gather part's halo entries (lane << 16 | position, by lane) with every run of >= rmin entries whose lane
    and position both step by one and agree mod 4 replaced by its head (bit 15 set) and its length."""
    out, k, n = [], 0, len(lane)
    while k < n:
        e = k + 1
        while e < n and lane[e] == lane[e - 1] + 1 and idx[e] == idx[e - 1] + 1:
            e += 1
        if e - k >= rmin and lane[k] % 4 == idx[k] % 4:
            out += [int(lane[k]) << 16 | int(idx[k]) | 0x8000, e - k]
        else:
            out += (lane[k:e].astype(np.int64) << 16 | idx[k:e]).tolist()
        k = e
    return out


class Encoded:
    def _all_chips_and(self, v):
        return bool(v)

    def _all_chips_or(self, v):
        return bool(v)

    def _all_chips_max(self, v):
        return int(v)

    def _all_chips_union(self, s):
        return set(s)

    def __init__(self, m, page=False, pdev=None, tab_stream=False, look=False, cores=None, tab_sort=False, phase=None,
                 gtile=False, tab_dense=0, tab_break=0, arena=True, kfold_broken=0, evict=None, workers=1, tab_pin=0,
                 probe=False, defer_stream=False):
        """page: the compute stream is paged from DRAM through a ring NCRISC fills (vm_ncrisc N_CODE): every basic
        block starts on a PW-word page, the padding is C_JMP (in paged mode JMP and BRT end a block and compute moves
        on to the next delivered page), and NCRISC pushes the pages of a MIR instruction before any of its own ops
        for it (N_CODE hi want: pages up to hi; N_CODEAT p: the next page to push is p, at every block start).
        pdev: cores per chip on a mesh of chips (constant pages are per chip), default all of m.P.
        look: an N_CODE also names want, the end of its straight-line compute code (the next label, jump or branch),
        and NCRISC pushes on up to it while the ring has free slots, without waiting for them (want = hi: off).
        tab_sort: with tab_stream, local residue entries sorted by source tile per page tile (tabstream.py sort).
        tab_dense: with tab_stream, N > 0: a reader-patched map with at least N local residue entries per tile on a
            core is stored there as a dense destination-ordered index table (tabstream.py dense; vm_ncrisc.cpp
            CFD_DENSE gathers the page in one pass, no window read). The table is a twin of the map, read by the
            pages whose window and residue come from one L1 vector; the map's other users keep the residue form.
            The page's lanes are the same values.
        cores: the global cores whose tables, arena and constants to build (row r is core cores[r]), default all; the
        per-chip lowering (lower/spmd.py) builds one chip's.
        phase: {label: phase id} (Program.phase_at, build(phase=True)): a C_PH and a B_PH right after each such label.
        None or {}: no marker, the streams are the ones without the option.
        gtile: with tab_stream, a gather followed by its N -> C sync and a tile loop that reads the gathered vector
        plainly hands it over per tile: N_GATHER carries the loop's tile count Tb in bits 16-23 and NCRISC posts a
        token after each of its first Tb - 1 tiles (the N_SIGC is the last), compute waits once per pass right after
        C_TBEG. Paged: that gather's N_CODE also looks ahead over the loop's pages. Same values, same order."""
        phase = phase or {}
        self.m, self.page, self.look = m, page, look
        self.workers = max(1, int(workers))
        self.kfold, self.kfold_broken, self.kfold_broke = None, kfold_broken, None   # --kfold: the tables (P, words), see _arena
        self.kfold_regs = None
        self.dp, self.dp_map, self.dp_broke, self.dp_stats = None, {}, None, None
        self.lds_skipped = 0
        self.cores = np.arange(m.P) if cores is None else np.asarray(cores)
        assert not (tab_stream and getattr(m, "hrun", False)), "hrun marks the L1 gather tables"
        assert not (tab_dense and (not tab_stream or WIDE)), "dense index tables: streamed, 16-bit lanes"
        twin = {}    # (map, shift, zero room) -> the dense twin's map id (tabstream.py dense), in order of first use

        vslot_end = {t: b0 + n0 for b0, n0 in getattr(m, "vslots", ()) for t in range(b0, b0 + n0)}

        def use_twin(key, src):
            # A zero-fill twin points its empty lanes at one word of its source register that vm_ncrisc dense_kick
            # zeroes for the gather and puts back after (tabstream.zero_word), so the word must lie in tiles the source
            # owns for the whole gather: its size, cut at the end of its L1 colour slot. A register overlaid on the
            # one-tile pool (wplace 2) shares its tiles over time with one-tile registers; a zero word in a narrow
            # overlay corrupts the cycle on device (cavity3D 1M), so only a full-width overlay keeps one. Anything
            # The table is shared by every gather of its key, so the room is part of the key: a wide
            # source keeps its zero word when a narrow register reads the same map.
            # else one tile, or a zero tile (Machine.ztiles) up to 63 tiles past the source: always zero, so the zero
            # and restore change nothing.
            room = m.T
            if key[1] in (None, "zero"):
                t = phys[src]
                room = (min(m.size(src), vslot_end[t] - t) if t in vslot_end else
                        m.T if src in getattr(m, "ovl", ()) and m.size(src) >= m.T else 1)
                if room == 1:
                    w = min(m.size(src), m.T)
                    room = next((z - t + 1 for z in getattr(m, "ztiles", ()) if t + w <= z <= t + 63), 1)
            return twin.setdefault(key + (room,), len(m.maps.tab) + len(twin))
        assert tab_stream or not WIDE, "wide gather entries carry the lane within its tile: only the streamed walk"
        self.loop_pages = 1     # paged: the most code pages the ring holds at once (a tile loop's body, or an N_CODE's
        #   pages past compute's release point); the ring needs more than this
        P = pdev or m.P
        phys, hphys = m.phys, m.hphys
        c, b, n = Stream(page), Stream(), Stream()
        c_last = [-2]   # index in c.w of a fusible 1-word compute op (invalidated on label/pad/loop-entry)
        def c_tok():
            if len(c.w) - 1 == c_last[0]:
                pw = c.w[-1]
                pop = pw & 0x7f
                if pop in (C_CSTR, C_STR, C_CSTWR) and ((pw >> 12) & 0xf) == 0:
                    c.w[-1] = pw | (1 << 12)
                    c_last[0] = -2
                    return
                if pop == C_SIGN and ((pw >> 8) & 0xf) == 1:
                    c.w[-1] = W(C_SIGN, 2)
                    c_last[0] = -2
                    return
            c_last[0] = len(c.w)
            c(W(C_TOK))
        def c_sign():
            if len(c.w) - 1 == c_last[0]:
                pw = c.w[-1]
                pop = pw & 0x7f
                if pop in (C_CSTR, C_STR, C_CSTWR) and ((pw >> 12) & 0xf) == 0:
                    c.w[-1] = pw | (2 << 12)
                    return
            c_last[0] = len(c.w)
            c(W(C_SIGN))
        def c_waitn():
            if len(c.w) - 1 == c_last[0]:
                pw = c.w[-1]
                pop = pw & 0x7f
                if pop == C_SIGN and ((pw >> 8) & 0xf) == 0:
                    c.w[-1] = W(C_SIGN, 1)
                    return
                if pop in (C_CSTR, C_STR, C_CSTWR) and ((pw >> 12) & 0xf) == 2:
                    c.w[-1] = (pw & ~(0xf << 12)) | (3 << 12)
                    c_last[0] = -2
                    return
            c(W(C_WAITN))
        S = {"c": c, "b": b, "n": n}
        self.out_names = list(getattr(m.prog, "outs", ()))   # the history row's layout, wherever the outs sit
        halo_slot = lambda h: hphys[("H", h)]
        def desc(r):
            if r is None:
                return 3 << 28
            t = phys[r]
            if t >= KBASE:
                k = m.fetched_from.get(r)
                return 2 << 28 | (NARROW | m.narrow_slot[k] if k in m.narrow else t - KBASE)
            if t >= DBASE:
                return 1 << 28 | (NARROW if r in m.narrow_home else 0) | t - DBASE
            return t
        vec = lambda r: m.T > 1 and r != "__anchor__" and m.is_vec(r) and (phys[r] >= m.nsmall or r in getattr(m, "ovl", ()))
        tf = lambda r: TILE if vec(r) and phys[r] < DBASE else 0

        def unwrap_blks(x):
            if x[0] == "range":
                x = x[3]
            return [bk for bk in x[1] if bk[0] == "blk"] if x[0] == "seg" else [x] if x[0] == "blk" else []

        def blk_rw(x):
            uops = x[1]
            return uops, [u[2] for u in uops if u[0] in ("ld", "lds", "rvf")], [u for u in uops if u[0] == "ldr"], [r for _, r in x[2]]

        # Build tables up front so dense-gather lds skipping, --kfold coded-only C_LDK, and --deadpass whole-pass
        # live-tile bitmaps can guide stream emission. When arena=False (streaming per-chip --images), kfold/deadpass
        # scan one chip's (arena, home, consts) at a time so peak RSS stays bounded by one chip.
        self._tab_stream_flag = bool(tab_stream)
        self._tables()

        gt = {}     # gtile: MIR index of a gather -> its consumer loop's tile count
        if gtile:
            assert tab_stream, "--gtile hands over tabstream gather tiles"
            mir = m.mir
            for j in range(len(mir) - 2):
                g, sy, x = mir[j], mir[j + 1], mir[j + 2]
                if g[0] != "gather" or (len(g) > 4 and g[4] in (3, 4)) or sy[:3] != ("sync", "N", "C") or x[0] != "blk":
                    continue
                uops, lds, ldr, sts = blk_rw(x)
                d = g[1]
                if not (vec(d) and m.tiles([x]) > 1 and any(u[0] == "ld" and u[2] == d for u in uops)):
                    continue
                if d in sts or any(u[0] in ("lds", "rvf") and u[2] == d for u in uops) or \
                        any(d == u[2] or d in [y for y, _ in u[5]] for u in ldr):
                    continue
                gt[j] = m.tiles([x])
            self.gtile_n = len(gt)

        # Item 1 (--tabdense): skip split-gather lds pass when the following dense N_GATHER is dense on every core
        # across all chips and extended to overwrite every tile of its destination vector.
        mir = m.mir
        skip = set()
        dense_gather_j = set()
        dense_ftm = {}   # (orig_mid, shift) -> max force_tm required for skipped split-gather lds
        if tab_stream and tab_dense and getattr(m, "deadpass", False):
            from .tabstream import _sections as _ts_sections, _lane as _ts_lane
            _dense_cache = {}

            def _all_dense(orig_mid):
                if orig_mid not in _dense_cache:
                    ok = m.maps.tab[orig_mid]["nparts"] == 1
                    if ok:
                        for ci in range(len(self.tab)):
                            secs, _ = _ts_sections(self.tab[ci], orig_mid, 1)
                            tm_nat = max([int(_ts_lane(k, e.astype(np.int64)).max()) // 1024 + 1 for k, e in secs if len(e)] or [1])
                            if len(secs[0][1]) < tab_dense * tm_nat:
                                ok = False
                                break
                    _dense_cache[orig_mid] = self._all_chips_and(ok)
                return _dense_cache[orig_mid]

            for j, ins in enumerate(mir):
                if ins[0] != "gather" or (len(ins) > 4 and ins[4]):
                    continue
                jb = j - 1
                while jb >= 0 and mir[jb][0] in ("sync", "tok"):
                    jb -= 1
                xb = mir[jb] if jb >= 0 else ("",)
                split = (len(ins[3]) == 1 and xb[0] == "blk"
                         and [r for _, r in xb[2]] == [ins[1]] and xb[1][-1][0] == "lds"
                         and xb[1][-1][2] == ins[3][0][0] and all(u[2] == "__anchor__" for u in xb[1][:-1]))
                if split and phys[ins[3][0][0]] < DBASE and _all_dense(ins[2]):
                    key = (ins[2], xb[1][-1][3])
                    dense_ftm[key] = max(dense_ftm.get(key, 0), m.tiles([xb]))
                    skip.add(jb)
                    dense_gather_j.add(j)
                    self.lds_skipped += 1

        need_kf = bool(getattr(m, "kfold", False)) and not probe
        need_dp = bool(getattr(m, "deadpass", False)) and not probe
        if arena and not probe:
            self.arena, self.home, self.consts = self.chip_arena(evict=evict, populate_tables=False)
        if need_kf or need_dp:
            n_cores = len(self.cores)
            skip_gtile = {gj + 2 for gj in gt} if need_dp else ()
            _akey = (
                (getattr(m, "_place_gen", 0), id(m.mir), id(m.phys), m.ntiles, m.hpages, m.cpages,
                 self.cores.tobytes(), bool(tab_stream), frozenset(skip), frozenset(dense_gather_j),
                 frozenset(skip_gtile), int(self.kfold_broken), int(getattr(m, "deadpass_broken", 0)),
                 need_kf, need_dp)
                if type(self) is Encoded else None
            )
            _acache = getattr(m, "_enc_analysis_cache", None) if _akey is not None else None
            if _acache is not None and _acache[0] == _akey:
                _, self.kfold, self.kfold_regs, self.kfold_broke, self.dp, self.dp_map, self.dp_broke, self.dp_stats = _acache
                if arena:
                    if need_kf and self.kfold is not None:
                        self.arena[:, m.kfold_tile:m.kfold_tile + m.kfold_tiles].view(np.uint32).reshape(n_cores, -1)[:] = self.kfold
                    if need_dp and self.dp is not None:
                        self.arena[:, m.dp_tile:m.dp_tile + m.dp_tiles].view(np.uint32).reshape(n_cores, -1)[:] = self.dp
            else:
                kf_buf = np.zeros((n_cores, m.kfold_tiles * LANES), np.uint32) if need_kf else None
                coded_orig = set()
                if need_dp:
                    import threading
                    from .deadpass import analyze_deadpass, dp_pack_core, _compile_mir
                    eligible_j, per_core_masks, any_dead, dp_ranges = None, [], None, {}
                    dp_comp = _compile_mir(m, set(skip), set(skip_gtile), bool(tab_stream))
                    dp_core_cache = {}
                    dp_cache_lock = threading.Lock()

                def _analyze_chunk(sl, A_k, H_k, C_k):
                    sub_cores = self.cores[sl]
                    kf_local = None
                    coded_k = set()
                    if need_kf:
                        n_kf = m.cpages + m.T
                        kf_local = np.zeros((len(sub_cores), m.kfold_tiles * LANES), np.uint32)
                        from .. import _native
                        if not self.kfold_broken and _native.kfold_batch(C_k, m.cpages, n_kf, kf_local):
                            pass
                        else:
                            def _kf_core(r):
                                c_u32 = C_k[r, :m.cpages].view(np.uint32)
                                pal, code = kfold_table(c_u32, n_kf)
                                if self.kfold_broken and int(sub_cores[r]) == 0:
                                    self._kfold_break(c_u32, pal, code)
                                w = kfold_words(pal, code)
                                kf_local[r, :len(w)] = w

                            if self.workers > 1 and len(sub_cores) > 1 and not self.kfold_broken:
                                with ThreadPoolExecutor(min(self.workers, len(sub_cores))) as ex:
                                    list(ex.map(_kf_core, range(len(sub_cores))))
                            else:
                                for r in range(len(sub_cores)):
                                    _kf_core(r)
                        if m.cpages > 0:
                            n_cw = (m.cpages + 15) >> 4
                            or_w = np.bitwise_or.reduce(kf_local[:, 4:4 + n_cw], axis=0)
                            shifts = (2 * np.arange(16, dtype=np.uint32))[None, :]
                            any_coded = (((or_w[:, None] >> shifts) & np.uint32(3)) != 0).ravel()[:m.cpages]
                            for r_c, o in m.coff.items():
                                sz = m.size(r_c)
                                if sz > 0 and any_coded[o:o + sz].any():
                                    coded_k.add(r_c)
                    dp_out = None
                    if need_dp:
                        dp_out = analyze_deadpass(
                            m, sub_cores, C_k, A_k, H_k,
                            skip_mir=skip, skip_gtile=skip_gtile, tab_stream=bool(tab_stream),
                            dense_gather_j=dense_gather_j,
                            comp=dp_comp, core_cache=dp_core_cache, cache_lock=dp_cache_lock)
                    return sl, kf_local, coded_k, dp_out

                if arena:
                    chunk_res = [_analyze_chunk(slice(0, n_cores), self.arena, self.home, self.consts)]
                else:
                    slices = [slice(k0, min(k0 + P, n_cores)) for k0 in range(0, n_cores, P)]
                    _chip_bytes = n_cores * (m.ntiles + max(m.hpages, 1) + max(m.cpages, 1)) * LANES * 4
                    if evict is not None:
                        evict()
                    _reuse_cap = 1536 << 20
                    try:
                        from ..lower.cache import mem_available_gb
                        _reuse_cap = max(_reuse_cap, int(mem_available_gb() * 0.45 * (1 << 30)))
                    except Exception:
                        pass
                    _can_reuse = (type(self) is Encoded
                                  and len(slices) <= max(self.workers, 1)
                                  and _chip_bytes <= _reuse_cap)
                    if _can_reuse:
                        _reuse_store = {}
                        m._enc_arena_once = ((id(m.phys), m.ntiles, m.hpages, m.cpages), _reuse_store, threading.Lock())
                    else:
                        if hasattr(m, "_enc_arena_once"):
                            delattr(m, "_enc_arena_once")

                    def _chip_work(sl):
                        A_k, H_k, C_k = self.chip_arena(sl, evict=evict, populate_tables=False)
                        try:
                            res_k = _analyze_chunk(sl, A_k, H_k, C_k)
                            if _can_reuse:
                                _reuse_store[self.cores[sl].tobytes()] = (A_k, H_k, C_k)
                            return res_k
                        finally:
                            del A_k, H_k, C_k

                    from .. import _native as _nat_cw
                    if self.workers > 1 and len(slices) > 1 and _nat_cw.get_lib() is None:
                        with ThreadPoolExecutor(min(self.workers, len(slices))) as ex:
                            chunk_res = list(ex.map(_chip_work, slices))
                    else:
                        chunk_res = [_chip_work(sl) for sl in slices]

                for sl, kf_local, coded_k, dp_out in chunk_res:
                    if need_kf:
                        kf_buf[sl] = kf_local
                        coded_orig.update(coded_k)
                    if need_dp:
                        el_j, pcm_k, ad_k, dpr_k = dp_out
                        if eligible_j is None:
                            eligible_j = el_j
                            any_dead = list(ad_k)
                        else:
                            any_dead = [a or b for a, b in zip(any_dead, ad_k)]
                        per_core_masks.extend(pcm_k)
                        dp_ranges = dpr_k
                del chunk_res
                if need_kf:
                    self.kfold = kf_buf
                    coded_orig = self._all_chips_union(coded_orig)
                    self.kfold_regs = {r for r in phys if phys[r] >= KBASE and (r in coded_orig or m.fetched_from.get(r) in coded_orig)}
                    if arena:
                        self.arena[:, m.kfold_tile:m.kfold_tile + m.kfold_tiles].view(np.uint32).reshape(n_cores, -1)[:] = self.kfold
                if need_dp:
                    dp_loops_local = {eligible_j[k] for k in range(len(eligible_j)) if any_dead[k]}
                    dp_loops = sorted(self._all_chips_union(dp_loops_local))
                    self.dp_map = {j: idx + 1 for idx, j in enumerate(dp_loops)}   # 1-based dpid
                    bt_max = max((dp_ranges[j][1] for j in dp_loops if j in dp_ranges), default=m.T)
                    bt_max = max(bt_max, m.T)
                    nw = max(1, (bt_max + 31) // 32)
                    dead_passes = 0
                    total_passes = 0
                    for ci in range(n_cores):
                        cm = per_core_masks[ci]
                        for j in eligible_j:
                            t0_j, t1_j = dp_ranges[j]
                            n_j = t1_j - t0_j
                            total_passes += n_j
                            dead_passes += n_j - int(cm[j]).bit_count()
                    dp_rows = []
                    for ci, gcore in enumerate(self.cores.tolist()):
                        cm = dict(per_core_masks[ci])
                        if getattr(m, "deadpass_broken", 0) == 1 and gcore == 0 and dp_loops:
                            # Broken arm 1: clear the lowest live tile bit on core 0 across dp_loops (proves the DP bitmap
                            # table in CFD_DPT is actively decoded and obeyed by compute, NCRISC, and BRISC)
                            flipped = []
                            for j in dp_loops:
                                ins_j = mir[j]
                                t0_j, t1_j = dp_ranges.get(j, (ins_j[1], ins_j[2]) if ins_j[0] == "range" else (0, m.tiles(unwrap_blks(ins_j))))
                                mb = cm.get(j, (1 << t1_j) - (1 << t0_j))
                                for t in range(t0_j, t1_j):
                                    if (mb >> t) & 1:
                                        cm[j] = mb & ~(1 << t)
                                        flipped.append((j, t))
                                        break
                            assert flipped, "no live tile in any dp_loop on core 0 for --deadpass-broken 1"
                            self.dp_broke = f"core 0: cleared 1 live tile bit in {len(flipped)} dp_loops (first mir {flipped[0][0]} tile {flipped[0][1]})"
                        mlist = []
                        for j in dp_loops:
                            if j in cm:
                                mlist.append(cm[j])
                            else:
                                ins_j = mir[j]
                                t0_j, t1_j = (ins_j[1], ins_j[2]) if ins_j[0] == "range" else (0, m.tiles(unwrap_blks(ins_j)))
                                mlist.append((1 << t1_j) - (1 << t0_j))
                        dp_rows.append(dp_pack_core(mlist, bt_max))
                    max_w = self._all_chips_max(max((len(w) for w in dp_rows), default=1))
                    need_tiles = max(1, -(-max_w // LANES))
                    if need_tiles > m.dp_tiles:
                        extra = need_tiles - m.dp_tiles
                        if arena:
                            self.arena = np.concatenate([self.arena, np.zeros((n_cores, extra, LANES), np.float32)], axis=1)
                        m.dp_tiles = need_tiles
                        m.ntiles = m.dp_tile + m.dp_tiles
                    dp_buf = np.zeros((n_cores, m.dp_tiles * LANES), np.uint32)
                    for ci, w in enumerate(dp_rows):
                        dp_buf[ci, :len(w)] = w
                    self.dp = dp_buf
                    if arena:
                        self.arena[:, m.dp_tile:m.dp_tile + m.dp_tiles].view(np.uint32).reshape(n_cores, -1)[:] = self.dp
                    self.dp_stats = dict(n_loops=len(dp_loops), max_words=max_w, tiles=m.dp_tiles, nw=nw,
                                         dead_passes=dead_passes, total_passes=total_passes,
                                         mask_splits=getattr(m, "mask_split_n", 0))
                if _akey is not None:
                    m._enc_analysis_cache = (
                        _akey, self.kfold, self.kfold_regs, self.kfold_broke,
                        self.dp, self.dp_map, self.dp_broke, self.dp_stats,
                    )
        kfolds = lambda u: m.kfolds(u) and (self.kfold_regs is None or u[2] in self.kfold_regs)

        waitn = [False, None]   # gtile: a C_WAITN owed after the next C_TBEG; where it went
        # gather census (tabstream.gcensus): one row per patched reader page and per gather op in program order:
        # (class, map, dense twin or None, parts, phase id or None)
        self.gops, cur_ph = [], [None]
        gsrc = lambda xs: "dram" if all(phys[x] >= DBASE for x in xs) else "mixed" if any(phys[x] >= DBASE for x in xs) else "l1"

        def head(blks, t0=0, t1=None, dpid=0, force_loop=False):
            """Open the tile loop of one block or of a fused segment's blocks: TBEG/TBEGM, the reader's one stream of
            every ldr page in program order, the writer's one sink of every DRAM store."""
            uops = [u for x in blks for u in x[1]]
            lds = [u[2] for u in uops if u[0] in ("ld", "lds", "rvf")]
            ldr = [u for u in uops if u[0] == "ldr"]
            sts = [r for x in blks for _, r in x[2]]
            bt = m.tiles(blks)
            if t1 is None:
                t1 = bt
            assert 0 <= t0 < t1 <= bt and t0 < 256 and t1 < 65536 and dpid < 65536
            loop = any(vec(r) for r in lds + sts) or bool(ldr) or t0 > 0 or force_loop
            dm_pos = None
            if loop:
                assert not any(u[0] == "rvf" and vec(u[2]) for u in uops)
                # a shifted load or patched/L1 reader page reads arbitrary tiles: never overlapping a written tile range
                assert not {u[2] for u in uops if u[0] == "lds"} & set(sts)
                assert not {x for u in ldr if u[3] or u[4] is not None
                            for x in [u[2]] + [y for y, _ in u[5]]} & set(sts)
                prange = lambda r: (phys[r], phys[r] + (m.size(r) if phys[r] >= DBASE else (min(m.size(r), m.T) if vec(r) else 1)))
                nl_srcs = {u[2] for u in uops if u[0] == "lds" and u[2] != "__anchor__"}
                for u in ldr:
                    srcs = ([u[2]] if u[2] is not None else []) + [y for y, _ in u[5]]
                    if u[3] or u[4] is not None or u[5]:
                        nl_srcs.update(x for x in srcs if x != "__anchor__")
                    else:
                        nl_srcs.update(x for x in srcs if x != "__anchor__" and phys[x] < DBASE)
                if nl_srcs and sts:
                    drngs = [prange(d) for d in set(sts)]
                    for x in nl_srcs:
                        a1, b1 = prange(x)
                        assert all(b1 <= a2 or b2 <= a1 for a2, b2 in drngs), \
                            f"non-local read {x}@{a1}..{b1} overlaps loop store in {[(d, prange(d)) for d in set(sts)]}"
                if len(blks) > 1:
                    bw_rngs = []
                    for bk in blks:
                        for u in bk[1]:
                            if u[0] == "ldr" and bw_rngs:
                                for x in ([u[2]] if u[2] is not None else []) + [y for y, _ in u[5]]:
                                    if x != "__anchor__":
                                        a1, b1 = prange(x)
                                        assert all(b1 <= a2 or b2 <= a1 for a2, b2 in bw_rngs), \
                                            f"seg ldr {x}@{a1}..{b1} reads DRAM slot written earlier in seg"
                        bw_rngs += [prange(r) for _, r in bk[2] if phys[r] >= DBASE]
                if dpid:
                    assert not waitn[0], "gtile consumer cannot carry a deadpass bitmap"
                    c(W(C_TBEGM) | t0 << 8 | t1 << 16, 0)
                    dm_pos = len(c.w) - 1
                else:
                    c(W(C_TBEG) | t0 << 8 | t1 << 16)
                if waitn[0]:
                    waitn[:] = [False, len(c.w)]
                    c_waitn()
            # pages per stream / sink: a vector's tile count, 0 = T (the multigrid levels have fewer)
            tn = 0 if t1 == m.T else t1
            if ldr:
                # one patched entry per stream, or any number with pseg >= 3 (vm_ncrisc: CFD_TABSTREAM without CFD_TRID)
                assert sum(u[4] is not None for u in ldr) <= 1 or getattr(m, "pseg", 0) >= 3
                n(W(N_STREAM) | t0 << 8 | dpid << 16, len(ldr) | tn << 16)
                for u in ldr:
                    assert len(u[5]) <= 8      # the reader keeps 8 part cursors (vm_ncrisc.cpp)
                    ss = 14 if WIDE else 16     # WIDE: 18-bit shift, 10-bit map (vm_ncrisc SS, SM)
                    mid = u[4]
                    if tab_dense and mid is not None:
                        if u[2] is not None and phys[u[2]] < DBASE and [x for x, _ in u[5]] == [u[2]]:
                            # window and residue from one L1 vector: this page reads the map's dense twin
                            mid = use_twin((mid, u[3]), u[2])
                        elif (getattr(m.prog, "amg", False) and u[2] is None
                              and (mid not in m.base or m.base[mid] is None)
                              and len(u[5]) == 1 and phys[u[5][0][0]] < DBASE):
                            # non-split (or zero-fill base) 1-part L1 gather to a DRAM destination (AMG)
                            mid = use_twin((mid, "zero" if mid in m.base else None), u[5][0][0])
                    if u[4] is not None:
                        xs = [y for y, _ in u[5]]
                        self.gops.append(("page %d-part %s, window %s" % (len(xs), gsrc(xs), "none" if u[2] is None else
                                          "dram" if phys[u[2]] >= DBASE else "same l1" if xs == [u[2]] else "other l1"),
                                          u[4], mid if mid != u[4] else None, len(xs), cur_ph[0]))
                    assert -(1 << 31 - ss) <= u[3] < 1 << 31 - ss and (mid or 0) < (1 << 28 - ss) - 1, (u[3], mid)
                    n(desc(u[2]) | (FOLD if kfolds(u) else 0), (u[3] & (1 << 32 - ss) - 1) << ss | (0 if mid is None else mid + 1) << 4 | len(u[5]))
                    for x, h in u[5]:
                        n(desc(x), NONE16 if h is None else halo_slot(h))
            sink = [r for r in sts if phys[r] >= DBASE]
            if sink:
                assert all(phys[r] < KBASE for r in sink)
                b(W(B_SINK) | t0 << 8 | dpid << 16, len(sink) | tn << 16)
                for r in sink:
                    b(desc(r))
            return loop, lds, sts, dm_pos

        _sp_max = {k: (int(v.max()) if len(v) else 0) for k, v in m.lay.lane.items()} if hasattr(m, "lay") and hasattr(m.lay, "lane") else {}
        _fold_set = set(getattr(m, "fold", ()))
        _fold1_set = set(getattr(m, "fold1_acc", ()))
        _cc = getattr(m.maps, "group", None) if hasattr(m, "maps") else None
        _fold_max = (max(_cc, m.P // _cc) - 1) if (m.red2 and _cc) else (m.P - 1)
        _pre_set = set(getattr(m, "pre", ()))
        def _reg_max_lane(r):
            if r == "__anchor__":
                return 0
            if r in _fold1_set:
                return 1024
            if r in _fold_set:
                return _fold_max
            if isinstance(r, int) and 0 <= r < len(m.space):
                sp = m.space[r]
                if sp.stack:
                    return 1024
                if sp.name == "scalar":
                    return 0
                if sp.name == "scratch":
                    return 1024
                return _sp_max.get(sp.name, 1024)
            return 1024
        def _fold_is_nf1(ins):
            if not _sp_max:
                return False
            uops = ins[1]
            rds = [u[2] for u in uops if u[0] in ("ld", "lds", "rvf")]
            ldr = [u for u in uops if u[0] == "ldr"]
            sts = [r for _, r in ins[2]]
            if any(vec(r) for r in rds + sts) or bool(ldr) or any(u[0] == "lds" for u in uops):
                return False
            return all(_reg_max_lane(r) < 256 for r in rds)


        def _slot_dead(uops_, start, sts, slot):
            for u in uops_[start:]:
                k = u[0]
                if k in ("ld", "lds", "ldr", "fill", "rvf"):
                    if u[1] == slot: return True
                elif k == "cpd":
                    if u[2] == slot: return False
                    if u[1] == slot: return True
                elif k == "op":
                    if u[1] == "where":
                        if slot in (u[3], u[4], u[5]): return False
                        if u[2] == slot: return True
                    elif u[1] in ("mad", "msb"):
                        if slot in (u[3], u[4], u[5]): return False
                        if u[2] == slot: return True
                    else:
                        if slot in (u[3], u[4]): return False
                        if u[2] == slot: return True
                elif k in ("un", "fold"):
                    if u[1] == slot: return False
                else:
                    return False
            return all(s != slot for s, _ in sts)

        def _uop_rw(u):
            k = u[0]
            if k in ("ld", "lds", "ldr", "fill", "rvf"):
                return (), (u[1],)
            if k == "cpd":
                return (u[2],), (u[1],)
            if k == "op":
                if u[1] in ("where", "mad", "msb"):
                    return (u[3], u[4], u[5]), (u[2],)
                return (u[3], u[4]), (u[2],)
            if k in ("un", "fold"):
                return (u[2],) if len(u) > 2 else (u[1],), (u[2],) if len(u) > 2 else (u[1],)
            return None, None

        def _fuse_mad(uops_, sts):
            if len(uops_) < 2:
                return uops_
            out = list(uops_)
            i = 0
            while i < len(out):
                u = out[i]
                if u[0] == "op" and u[1] == "mul":
                    _, _, ma, mb, mc = u
                    j = i + 1
                    fused = False
                    while j < len(out):
                        v = out[j]
                        if v[0] == "op" and v[1] == "add":
                            _, _, na, nb, nc = v
                            if (nb == ma or nc == ma) and nb != nc:
                                d_ = nc if nb == ma else nb
                                if na == ma or _slot_dead(out, j + 1, sts, ma):
                                    if na == d_:
                                        out[j] = ("op", "mad", na, mb, mc, na)
                                        del out[i]
                                        fused = True
                                        break
                                    elif na == mc:
                                        out[j] = ("op", "mad", na, mb, mc, d_)
                                        del out[i]
                                        fused = True
                                        break
                                    elif na == mb:
                                        out[j] = ("op", "mad", na, mc, mb, d_)
                                        del out[i]
                                        fused = True
                                        break
                        elif v[0] == "op" and v[1] == "sub":
                            _, _, na, nb, nc = v
                            if nc == ma and nb != ma:
                                if na == ma or _slot_dead(out, j + 1, sts, ma):
                                    if na == nb:
                                        out[j] = ("op", "msb", na, mb, mc, na)
                                        del out[i]
                                        fused = True
                                        break
                                    elif na == mc:
                                        out[j] = ("op", "msb", na, mb, mc, nb)
                                        del out[i]
                                        fused = True
                                        break
                                    elif na == mb:
                                        out[j] = ("op", "msb", na, mc, mb, nb)
                                        del out[i]
                                        fused = True
                                        break
                        rds, wrs = _uop_rw(v)
                        # If v is an immediate load into mb or mc right before an add/sub consuming (ma, v_dst),
                        # redirect v to a free Dest slot so mul+add/sub fuses into C_MAD/C_MSB.
                        if (j == i + 1 and j + 1 < len(out) and v[0] in ("ld", "ldr", "lds", "fill", "rvf")
                                and v[1] in (mb, mc) and v[1] != ma):
                            v2 = out[j + 1]
                            d_old = v[1]
                            if (v2[0] == "op" and v2[1] in ("add", "sub") and v2[3] != v2[4]
                                    and ((v2[1] == "add" and {v2[3], v2[4]} == {ma, d_old})
                                         or (v2[1] == "sub" and v2[3] == d_old and v2[4] == ma))):
                                na = v2[2]
                                if (na in (d_old, mb, mc)) and (na == ma or _slot_dead(out, j + 2, sts, ma)) and (na == d_old or _slot_dead(out, j + 2, sts, d_old)):
                                    used = {ma, mb, mc, na}
                                    free_s = [s_ for s_ in range(m.nslot) if s_ not in used and _slot_dead(out, j + 2, sts, s_)]
                                    if free_s:
                                        f_ = free_s[0]
                                        out[j] = (v[0], f_) + v[2:]
                                        if na == mb:
                                            out[j + 1] = ("op", "mad" if v2[1] == "add" else "msb", na, mc, mb, f_)
                                        elif na == mc:
                                            out[j + 1] = ("op", "mad" if v2[1] == "add" else "msb", na, mb, mc, f_)
                                        else:
                                            out[j + 1] = ("op", "mad" if v2[1] == "add" else "msb", na, mb, mc, f_)
                                        del out[i]
                                        fused = True
                                        break
                        if rds is None or ma in rds or ma in wrs or mb in wrs or mc in wrs:
                            break
                        j += 1
                    if fused:
                        continue
                i += 1
            return out

        def body(ins):
            _fnf1 = 0x1000 if _fold_is_nf1(ins) else 0
            uops_ = _fuse_mad(ins[1], ins[2])
            ui_ = 0
            need_acq = True
            def _plain_ldr(u_):
                return (u_[0] == "ldr" and not kfolds(u_)
                        and not (u_[2] is not None and (m.fetched_from.get(u_[2]) in m.narrow or u_[2] in m.narrow_home)))
            if uops_:
                u0 = uops_[0]
                if u0[0] == "ld" and len(uops_) >= 2 and uops_[1][0] == "ld":
                    u1 = uops_[1]
                    if len(c.w) - 1 == c_last[0] and (c.w[-1] & 0x7f) == C_TOK:
                        c.w.pop()
                        c_last[0] = -2
                        c(W(C_ALD2, u0[1], u1[1]) | tf(u0[2]) | phys[u0[2]] << 16, 1 | tf(u1[2]) | phys[u1[2]] << 16)
                    else:
                        c(W(C_ALD2, u0[1], u1[1]) | tf(u0[2]) | phys[u0[2]] << 16, tf(u1[2]) | phys[u1[2]] << 16)
                    ui_ = 2
                    need_acq = False
                elif u0[0] == "ld":
                    if len(c.w) - 1 == c_last[0] and (c.w[-1] & 0x7f) == C_TOK:
                        c.w[-1] = W(C_ALD, u0[1], 1) | tf(u0[2]) | phys[u0[2]] << 16
                        c_last[0] = -2
                    else:
                        c(W(C_ALD, u0[1]) | tf(u0[2]) | phys[u0[2]] << 16)
                    ui_ = 1
                    need_acq = False
                elif _plain_ldr(u0) and len(uops_) >= 2 and _plain_ldr(uops_[1]):
                    u1 = uops_[1]
                    ph0 = page_phase(u0[3]) if u0[2] is not None else 0
                    ph1 = page_phase(u1[3]) if u1[2] is not None else 0
                    c(W(C_ALDR2, u0[1], ph0, u1[1], ph1))
                    ui_ = 2
                    need_acq = False
                elif _plain_ldr(u0):
                    c(W(C_ALDR, u0[1], page_phase(u0[3]) if u0[2] is not None else 0))
                    ui_ = 1
                    need_acq = False
                elif u0[0] == "fill":
                    c(W(C_AFILL, u0[1]), f32bits(u0[2]))
                    ui_ = 1
                    need_acq = False
            while ui_ < len(uops_):
                u = uops_[ui_]
                if (u[0] == "lds" and u[3] == 0 and ui_ + 2 < len(uops_)
                        and uops_[ui_ + 1][0] == "lds" and uops_[ui_ + 1][2] == u[2]
                        and uops_[ui_ + 1][1] != u[1] and uops_[ui_ + 1][3] > 0 and uops_[ui_ + 1][3] % 4 == 0
                        and uops_[ui_ + 2] == ("op", "add", u[1], u[1], uops_[ui_ + 1][1])):
                    s_, reg_, t_, w_ = u[1], u[2], uops_[ui_ + 1][1], uops_[ui_ + 1][3]
                    S_ = 1
                    while (ui_ + 2 * S_ < len(uops_)
                           and uops_[ui_ + 2 * S_ - 1] == ("lds", t_, reg_, S_ * w_)
                           and uops_[ui_ + 2 * S_] == ("op", "add", s_, s_, t_)):
                        S_ += 1
                    if S_ >= 2 and (w_ // 4) < 0x10000 and S_ < 0x10000:
                        bop = C_ABSUM if need_acq else C_BSUM
                        need_acq = False
                        c(W(bop, s_, t_) | tf(reg_) | phys[reg_] << 16, S_ | ((w_ // 4) << 16))
                        ui_ += 2 * S_ - 1
                        continue
                if need_acq:
                    c(W(C_ACQ))
                    need_acq = False
                ui_ += 1
                k = u[0]
                if k == "ld":
                    if ui_ < len(uops_) and uops_[ui_][0] == "ld":
                        u1 = uops_[ui_]
                        ui_ += 1
                        c(W(C_LD2, u[1], u1[1]) | tf(u[2]) | phys[u[2]] << 16, tf(u1[2]) | phys[u1[2]] << 16)
                    else:
                        c(W(C_LD, u[1]) | tf(u[2]) | phys[u[2]] << 16)
                elif k == "lds":      # offset load: lane l reads lane l + u[3] (a multiple of 4 = 16 B)
                    assert u[3] % 4 == 0
                    c(W(C_LDS, u[1]) | tf(u[2]) | phys[u[2]] << 16, u[3] // 4)
                elif k == "ldr" and kfolds(u):
                    assert phys[u[2]] - KBASE < 1 << 20 and page_phase(0) == 0
                    c(W(C_LDK, u[1]) | phys[u[2]] - KBASE << 12)
                elif k == "ldr":
                    if u[2] is not None and (m.fetched_from.get(u[2]) in m.narrow or u[2] in m.narrow_home):
                        assert u[3] % 8 == 0 and u[4] is None
                        c(W(C_LDRH, u[1], phase_h(u[3])))
                    elif ui_ < len(uops_) and _plain_ldr(uops_[ui_]):
                        u1 = uops_[ui_]
                        ui_ += 1
                        ph0 = page_phase(u[3]) if u[2] is not None else 0
                        ph1 = page_phase(u1[3]) if u1[2] is not None else 0
                        c(W(C_LDR2, u[1], ph0, u1[1], ph1))
                    else:
                        c(W(C_LDR, u[1], page_phase(u[3]) if u[2] is not None else 0))
                elif k == "fill":
                    c(W(C_FILL, u[1]), f32bits(u[2]))
                elif k == "rvf":
                    c(W(C_RVF, u[1]) | phys[u[2]] << 16)
                elif k == "cpd":
                    c(W(C_CPD, u[1], u[2]))
                elif k == "op":
                    if u[1] == "where":
                        c(W(C_WHERE, u[2], u[3], u[4], u[5]))
                    elif u[1] in ("mad", "msb"):
                        c(W(C_MAD if u[1] == "mad" else C_MSB, u[2], u[3], u[4], u[5]))
                    else:
                        c(W(C_BIN[u[1]], u[2], u[3], u[4]))
                elif k == "un":
                    c(W(C_UN[u[1]], u[2]))
                elif k == "fold":
                    c(W(C_FOLD, u[1]) | _fnf1)
                else:
                    raise NotImplementedError(k)
            if need_acq:
                c(W(C_ACQ))
            sts = ins[2]
            if len(sts) == 1 and phys[sts[0][1]] < DBASE:
                s, r = sts[0]
                c_last[0] = len(c.w); c(W(C_CSTR, s) | tf(r) | phys[r] << 16)
            elif len(sts) == 1 and phys[sts[0][1]] >= DBASE and sts[0][1] not in m.narrow_home:
                s, r = sts[0]
                c_last[0] = len(c.w); c(W(C_CSTWR, s))
            elif len(sts) >= 2 and phys[sts[0][1]] < DBASE and phys[sts[-1][1]] < DBASE:
                s0, r0 = sts[0]
                c(W(C_CST, s0) | tf(r0) | phys[r0] << 16)
                for s, r in sts[1:-1]:
                    if phys[r] >= DBASE:
                        c(W(C_STWH if r in m.narrow_home else C_STW, s))
                    else:
                        c(W(C_ST, s) | tf(r) | phys[r] << 16)
                s1, r1 = sts[-1]
                c_last[0] = len(c.w); c(W(C_STR, s1) | tf(r1) | phys[r1] << 16)
            else:
                c(W(C_COMMIT))
                for s, r in sts:
                    if phys[r] >= DBASE:
                        c(W(C_STWH if r in m.narrow_home else C_STW, s))
                    else:
                        c(W(C_ST, s) | tf(r) | phys[r] << 16)
                c(W(C_REL))

        def pad():
            c_last[0] = -2
            if page:
                while len(c.w) % PW:
                    c(W(C_JMP))

        ncur = 0    # paged: NCRISC's code cursor in straight-line n code (an N_CODE up to it pushes nothing)
        wants = []  # paged: n positions of the want words of the N_CODEs in the current straight-line stretch

        def seal(pg):
            for q in wants:
                if look:
                    n.w[q] = max(n.w[q], pg)
            wants.clear()
        # paged: compute's release point (vm_compute W_CREL) as it runs the code in order. It moves only on entering a
        # page, and inside a tile loop it stays at the body's first page, so a loop ending mid-page keeps its body held
        # while NCRISC pushes the next instruction's pages: the ring must hold both
        rel, tpc = 0, None
        gwant = {}
        for j, ins in enumerate(mir):
            if j in skip:
                continue
            op = ins[0]
            neg = 0
            if op == "jumpif" and j + 2 < len(mir) and mir[j + 1][0] == "jump" and mir[j + 2][:2] == ("label", ins[2]):
                # `jumpif f exit; jump head; label exit`: one branch on f == 0 back to the head. A loop pass then ends
                # on its own page instead of a page that holds only the jump (in paged mode NCRISC fetches every page
                # compute enters, so the back edge cost a DRAM page per iteration)
                ins, neg = ("jumpif", ins[1], mir[j + 1][1]), 1
                skip.add(j + 1)
            n0, c0 = len(n.w), len(c.w)
            if page and op == "label":
                if ncur is None or -(-len(c.w) // PW) > ncur:
                    n(W(N_CODE), -(-len(c.w) // PW), -(-len(c.w) // PW))     # falling into the label: the code before it is pushed first
                seal(-(-len(c.w) // PW))    # N_CODEAT at the label rewinds the cursor: no push may pass it
                pad()
            if op in ("blk", "seg", "range"):
                if op == "range":
                    t0, t1, inner = ins[1], ins[2], ins[3]
                    iop = inner[0]
                    items = [inner] if iop == "blk" else inner[1]
                else:
                    t0, t1, iop = 0, None, op
                    items = [ins] if op == "blk" else ins[1]
                dpid = self.dp_map.get(j, 0)
                loop, lds, sts, dm_pos = head([x for x in items if x[0] == "blk"], t0=t0, t1=t1, dpid=dpid, force_loop=(op == "range"))
                tpc = (len(c.w) if waitn[1] is None else waitn[1]) if loop else None
                assert not waitn[0], "gtile: the consumer loop did not open"
                waitn[1] = None
                for x in items:
                    if x[0] == "blk":
                        body(x)
                    else:
                        c_tok()
                if loop:
                    # one tile carried to the next pass (a partial); a segment's sync pass places its own tokens
                    if iop == "blk" and {r for r in lds if not vec(r)} & set(sts):
                        c_tok()
                    c(W(C_TEND))
                    if dm_pos is not None:
                        bsz = len(c.w) - tpc
                        assert 0 < bsz < (1 << 16), f"C_TBEGM body too large: {bsz} words"
                        c.w[dm_pos] = dpid | bsz << 16
            elif op == "tok":
                c_tok()
            elif op == "sync":
                for st, o in SYNC[(ins[1], ins[2])]:
                    if st == "c" and j - 1 in gt:
                        waitn[0] = True     # compute waits in the consumer loop instead
                    elif st == "c" and o == C_SIGN:
                        c_sign()
                    elif st == "c" and o == C_WAITN:
                        c_waitn()
                    else:
                        S[st](W(o))
            elif op == "gather" and len(ins) > 4 and ins[4] in (3, 4):
                assert not tab_stream, "bgather reads the L1 gather tables"
                b(W(B_GATHER, len(ins[3])), phys[ins[1]], ins[2], *[phys[s] for s, _ in ins[3]])
            elif op == "gather":
                assert phys[ins[1]] < DBASE and len(ins[3]) < 16, "an N_GATHER carries at most 15 parts"
                mid = ins[2]
                # a split gather (machine.py _place): the block in front stored the source read at the map's shift,
                # this op patches the residue
                jb = j - 1
                while jb >= 0 and mir[jb][0] in ("sync", "tok"):
                    jb -= 1
                xb = mir[jb] if jb >= 0 else ("",)
                split = (len(ins[3]) == 1 and not (len(ins) > 4 and ins[4]) and xb[0] == "blk"
                         and [r for _, r in xb[2]] == [ins[1]] and xb[1][-1][0] == "lds"
                         and xb[1][-1][2] == ins[3][0][0] and all(u[2] == "__anchor__" for u in xb[1][:-1]))
                if tab_dense and len(ins[3]) == 1 and not (len(ins) > 4 and ins[4]) and phys[ins[3][0][0]] < DBASE:
                    if split:
                        # from one L1 vector both halves are one dense table: the op reads the twin and writes every
                        # lane of its tiles (the block's copy stays, overwritten)
                        mid = use_twin((mid, xb[1][-1][3]), ins[3][0][0])
                    elif getattr(m.prog, "amg", False) and (mid not in m.base or m.base[mid] is None):
                        # non-split (or zero-fill base) 1-part L1 gather (multigrid coarse SpMV, restrict, prolong):
                        # dense twin with default index 0; halo and zero sections overwrite non-local lanes after gather16
                        mid = use_twin((mid, "zero" if mid in m.base else None), ins[3][0][0])
                xs = [y for y, _ in ins[3]]
                self.gops.append(("gather %d-part %s%s%s" % (len(xs), gsrc(xs), ", split" if split else "",
                                  ", mode %d" % ins[4] if len(ins) > 4 and ins[4] else ""), ins[2], mid if mid != ins[2] else None, len(xs), cur_ph[0]))
                n(W(N_GATHER, len(ins[3]), ins[4] if len(ins) > 4 else 0) | gt.get(j, 0) << 16, phys[ins[1]], mid)
                for src, h in ins[3]:
                    n(desc(src), NONE16 if h is None else halo_slot(h))
            elif op == "bscal":
                ws = []
                for u in ins[1]:
                    k = u[0]
                    if k == "ld":
                        ws += [W(C_LD, u[1]), phys[u[2]]]
                    elif k == "fill":
                        ws += [W(C_FILL, u[1]), f32bits(u[2])]
                    elif k == "cpd":
                        ws.append(W(C_CPD, u[1], u[2]))
                    elif k == "un":
                        ws.append(W(C_UN[u[1]], u[2]))
                    elif u[1] == "where":
                        ws.append(W(C_WHERE, u[2], u[3], u[4], u[5]))
                    elif u[1] in ("mad", "msb"):
                        ws.append(W(C_MAD if u[1] == "mad" else C_MSB, u[2], u[3], u[4], u[5]))
                    else:
                        ws.append(W(C_BIN[u[1]], u[2], u[3], u[4]))
                for s, r in ins[2]:
                    ws += [W(C_ST, s), phys[r]]
                b(W(B_SCAL), len(ws), *ws)
            elif op == "halo":
                b(W(B_HALO), halo_slot(ins[1]), desc(ins[2]))
                n(W(N_HALO), halo_slot(ins[1]), desc(ins[2]))
            elif op == "red":
                b(W(B_RED, 0, ins[3] if len(ins) > 3 else 0), phys[ins[2]], phys[ins[1]])   # mesh scope in bits 12-15
            elif op == "red2":   # two or three partials, one cross-core reduction (vm_brisc B_RED, count - 1)
                pairs, scope = red_pairs(ins)
                b(W(B_RED, len(pairs) - 1, scope), *[phys[x] for f, p in pairs for x in (p, f)])
            elif op == "fetch":
                assert phys[ins[1]] < DBASE, "a fetch into a DRAM home"
                b(W(B_FETCH), phys[ins[1]], m.coff[m.fetched_from[ins[1]]], m.size(ins[1]))
            elif op == "out":
                if ins[1] not in self.out_names:
                    self.out_names.append(ins[1])
                assert len(self.out_names) <= 15, "a history row holds 15 outputs (vm_brisc B_OUT, word 15 is the row count)"
                b(W(B_OUT, 1 if ins[1] == "outer" else 0), phys[ins[2]], self.out_names.index(ins[1]))
            elif op == "label":
                c_last[0] = -2
                for s in S.values():
                    s.label(ins[1])
                if ins[1] in phase:
                    cur_ph[0] = phase[ins[1]]
                    if page:
                        pad()   # the marker opens the label's page (the paged block below starts there)
                    assert 0 <= phase[ins[1]] < 15
                    c(W(C_PH) | phase[ins[1]] << 16)
                    b(W(B_PH, phase[ins[1]]))
            elif op == "jump":
                for s, o in ((c, C_JMP), (b, B_JMP), (n, N_JMP)):
                    if s.paged:
                        s(W(o), 0)
                    else:
                        s(W(o))
                        s.target(ins[1])
            elif op == "jumpif":   # W(.., 1): taken when the flag is zero
                for s, o in ((c, C_BRT), (b, B_BRT), (n, N_BRT)):
                    if s.paged:
                        s(W(o, neg), phys[ins[1]], 0)
                    else:
                        s(W(o, neg), phys[ins[1]])
                        s.target(ins[2])
            elif op == "keep":
                pass
            else:
                raise NotImplementedError(op)
            if page:
                if c0 % PW == 0 and len(c.w) > c0:
                    rel = max(rel, c0 // PW)        # entering the page this instruction starts
                if len(n.w) > n0:   # an N_CODE ahead of this instruction's NCRISC ops
                    self.loop_pages = max(self.loop_pages, -(-len(c.w) // PW) - rel)
                if tpc is not None:     # the body alone stays held through every pass
                    self.loop_pages = max(self.loop_pages, (len(c.w) - 1) // PW - tpc // PW + 1)
                for g in range(c0 // PW + 1, (len(c.w) - 1) // PW + 1):      # pages entered later in it
                    rel = max(rel, tpc // PW if tpc is not None and g * PW > tpc else g)
                tpc = None
                if op == "label":
                    n(W(N_CODEAT), len(c.w) // PW)
                    ncur = len(c.w) // PW
                elif len(n.w) > n0 and (ncur is None or -(-len(c.w) // PW) > ncur or j in gt):
                    n.insert(n0, [W(N_CODE), -(-len(c.w) // PW), -(-len(c.w) // PW)])
                    wants.append(n0 + 2)    # inserts only happen at n0 of the current op, after every earlier want
                    ncur = -(-len(c.w) // PW)
                    if j in gt:
                        gwant[j + 2] = n0 + 2
                if j in gwant:      # gtile: the gather's N_CODE looks ahead over its consumer loop's pages
                    q = gwant.pop(j)
                    n.w[q] = max(n.w[q], -(-len(c.w) // PW))
                if op == "jumpif":
                    pad()
                    seal(len(c.w) // PW)
                    n(W(N_CODEAT), len(c.w) // PW)
                    ncur = len(c.w) // PW
                elif op == "jump":
                    pad()
                    seal(len(c.w) // PW)
                    ncur = None     # only a label follows
        c(W(C_END))
        if page:
            n(W(N_CODE), -(-len(c.w) // PW), -(-len(c.w) // PW))
            seal(-(-len(c.w) // PW))
            pad()
        b(W(B_END)), n(W(N_END))
        assert m.ntiles < 1 << 16
        self.c, self.b, self.n = c.done(), b.done(), n.done()
        if tab_stream:      # residue tables in DRAM, a tile-offset index in L1 (tabstream.py)
            from . import tabstream as _ts
            self.tab_cursor, self.tab_halo_cursor = self.tab, self.tab_halo
            dense_spec = [(o, sh, tab_dense, dense_ftm.get((o, sh), 0), zw) for o, sh, zw in twin]
            self._tab_stream_args = (tab_sort, dense_spec, tab_break)
            if (probe or defer_stream) and not tab_pin and _ts.RUNSTATS is None:
                l1_w = self._stream_tables_l1_words(dense=dense_spec)
                self.tab_stream = {"l1_words": l1_w, "dense": list(dense_spec), "probe": bool(probe), "deferred": bool(defer_stream and not probe)}
                self.tab = np.empty((0, l1_w), np.uint32)
                self.tab_blob = None
                self.tab_halo = None
            else:
                if _ts.RUNSTATS is not None:
                    S = _ts.stream(self, sort=tab_sort, dense=dense_spec, brk=tab_break,
                                   workers=max(8, self.workers), pin_words=tab_pin)
                else:
                    S = self._stream_tables(sort=tab_sort, dense=dense_spec, brk=tab_break, pin_words=tab_pin)
                self.tab_stream = S
                self.tab = _pad(S["l1"])
                self.tab_blob = _pad(S["blob"])
                self.tab_halo = np.array(S["halo_off"], np.uint32)
        else:
            self.tab_stream = None

    def finalize_stream(self, pin_words=0):
        if self.tab_stream is None:
            return
        if not self.tab_stream.get("deferred") and pin_words == 0:
            return
        tab_sort, dense_spec, tab_break = self._tab_stream_args
        self.tab = self.tab_cursor
        self.tab_halo = self.tab_halo_cursor
        S = self._stream_tables(sort=tab_sort, dense=dense_spec, brk=tab_break, pin_words=pin_words)
        self.tab_stream = S
        self.tab = _pad(S["l1"])
        self.tab_blob = _pad(S["blob"])
        self.tab_halo = np.array(S["halo_off"], np.uint32)

    def _stream_tables_l1_words(self, dense=()):
        """Exact max per-core L1 word count of _stream_tables(pin_words=0) without sorting or packing blobs."""
        m = self.m
        dense = list(dense)
        wide = WIDE
        P, T, nm = len(self.tab), m.T, len(m.maps.tab)
        nparts = [t["nparts"] for t in m.maps.tab] + [m.maps.tab[de[0]]["nparts"] for de in dense]
        n_maps = len(nparts)
        nplans = len(m.maps.plans)
        xs = 22 if wide else 16
        dense_meta = [(de[0], de[2], de[3] if len(de) > 3 else 0) for de in dense]
        tab_all = self.tab
        tab_halo_all = self.tab_halo
        halo_dir_all = self.halo_dir
        tab_len_all = self.tab_len
        max_l1 = 0
        for i in range(P):
            tab = tab_all[i]
            l_len = 1 + n_maps
            for mid in range(n_maps):
                if mid < nm:
                    orig, dmin, ftm = mid, 0, 0
                else:
                    orig, dmin, ftm = dense_meta[mid - nm]
                npt = nparts[mid]
                q0 = int(tab[1 + orig])
                if npt == 1:
                    nl0 = int(tab[q0])
                    nh0 = int(tab[q0 + 1])
                    nz0 = int(tab[q0 + 2 + nl0 + nh0])
                    mx_lane = -1
                    if nl0:
                        v = int(tab[q0 + 1 + nl0]) >> xs
                        if v > mx_lane:
                            mx_lane = v
                    if nh0:
                        v = int(tab[q0 + 1 + nl0 + nh0]) >> xs
                        if v > mx_lane:
                            mx_lane = v
                    if nz0:
                        v = int(tab[q0 + 2 + nl0 + nh0 + nz0])
                        if v > mx_lane:
                            mx_lane = v
                    tm_nat = (mx_lane >> 10) + 1 if mx_lane >= 0 else 1
                    n_sec = 3
                    n_ent = nl0 + nh0 + nz0
                    dn = mid >= nm and nl0 >= dmin * tm_nat
                else:
                    mx_lane = -1
                    qp = q0
                    n_ent = 0
                    for _ in range(npt):
                        nl_p = int(tab[qp])
                        nh_p = int(tab[qp + 1])
                        if nl_p:
                            v = int(tab[qp + 1 + nl_p]) >> xs
                            if v > mx_lane:
                                mx_lane = v
                        if nh_p:
                            v = int(tab[qp + 1 + nl_p + nh_p]) >> xs
                            if v > mx_lane:
                                mx_lane = v
                        n_ent += nl_p + nh_p
                        qp += 2 + nl_p + nh_p
                    nz_p = int(tab[qp])
                    if nz_p:
                        v = int(tab[qp + nz_p])
                        if v > mx_lane:
                            mx_lane = v
                    n_ent += nz_p
                    tm_nat = (mx_lane >> 10) + 1 if mx_lane >= 0 else 1
                    n_sec = 2 * npt + 1
                    dn = False
                tm = max(tm_nat, ftm) if dn else tm_nat
                nH = n_sec * tm + 1
                wide_u16 = wide and n_ent < (1 << 16)
                l_len += (2 + ((nH + 1) >> 1)) if (not wide or wide_u16) else (2 + nH)
            d = (NH - 1 + nplans) if halo_dir_all[i] else 0
            l1_i = l_len + (int(tab_len_all[i]) - (int(tab_halo_all[i]) - d))
            if l1_i > max_l1:
                max_l1 = l1_i
        return max_l1

    def _stream_tables(self, sort=False, dense=(), brk=0, pin_words=0):
        """Fast bit-exact builder for tabstream layout with unpinned cache across auto-tabpin retries."""
        from . import tabstream as _ts
        m = self.m
        dense = list(dense)
        wide = WIDE
        assert not (dense and wide), "dense tables index 16-bit lanes"
        P, T, nm = len(self.tab), m.T, len(m.maps.tab)
        nparts = [t["nparts"] for t in m.maps.tab] + [m.maps.tab[de[0]]["nparts"] for de in dense]
        assert all(nparts[nm + j] == 1 for j in range(len(dense))), "a dense twin has one part"

        _skey = (
            (id(self.tab), self.cores.tobytes(), bool(sort), tuple(dense), int(brk), wide)
            if type(self) is Encoded else None
        )
        _scache = getattr(m, "_enc_tabstream_cache", None) if _skey is not None else None
        if _scache is not None and _scache[0] == _skey:
            _, base_S = _scache
        else:
            xs = 22 if wide else 16
            xm = (1 << xs) - 1
            DENSE = _ts.DENSE
            DENSE_Z = _ts.DENSE_Z
            DENSE_ZT = _ts.DENSE_ZT
            WIDE_U16 = _ts.WIDE_U16
            TSB_BYTES = _ts.TSB_BYTES
            _aligned_tile_bytes = _ts._aligned_tile_bytes
            dense_index = _ts.dense_index
            n_maps = len(nparts)
            nplans = len(m.maps.plans)
            _sp_cnt = _ts.lane_extent(m.lay, m.P) if dense else None
            _map_dsp = [m.maps.maps[orig_][0].name for orig_ in range(nm)] if dense else None
            _map_ssp = [m.maps.maps[orig_][1][0][0].name for orig_ in range(nm)] if dense else None
            tile_edges = [np.arange(t + 1, dtype=np.int64) * 1024 for t in range(T + 1)]
            tab_all = self.tab
            tab_halo_all = self.tab_halo
            halo_dir_all = self.halo_dir
            tab_len_all = self.tab_len
            cores_all = self.cores
            dense_meta = [(de[0], de[1], de[2], de[3] if len(de) > 3 else 0, de[4] if len(de) > 4 else T) for de in dense]

            nat_stream = None
            if not brk:
                from .. import _native
                if _native.get_lib() is not None:
                    if dense_meta:
                        d_dsp_cnt = np.empty((len(dense_meta), P), np.int64)
                        d_ssp_cnt = np.empty((len(dense_meta), P), np.int64)
                        for dj, (orig_, _, _, _, _) in enumerate(dense_meta):
                            d_dsp_cnt[dj] = _sp_cnt[_map_dsp[orig_]][cores_all]
                            d_ssp_cnt[dj] = _sp_cnt[_map_ssp[orig_]][cores_all]
                    else:
                        d_dsp_cnt = d_ssp_cnt = None
                    nat_stream = _native.encode_stream_tables(
                        tab_all, tab_halo_all, halo_dir_all, tab_len_all, nparts, nm, dense_meta,
                        d_dsp_cnt, d_ssp_cnt, T, nplans, NH, TSB_BYTES, sort, wide,
                    )
            if nat_stream is not None:
                l1, blob, halo_off, (staging, staging_bytes, loc_sum, loc_cnt, ndense) = nat_stream
                base_S = dict(
                    sort=sort, dense=dense, ndense=ndense, loc=(loc_sum, loc_cnt),
                    l1=l1, blob=blob, halo_off=halo_off,
                    staging_words=staging, staging_bytes=staging_bytes, nparts=nparts,
                    l1_words=max(len(x) for x in l1), blob_words=max(len(x) for x in blob),
                    today_words=self.tab.shape[1],
                )
                if _skey is not None:
                    m._enc_tabstream_cache = (_skey, base_S)

            def _half_u32(arr):
                a = np.asarray(arr, np.uint32)
                if len(a) & 1:
                    out = np.empty((len(a) + 1) >> 1, np.uint32)
                    n2 = len(a) - 1
                    if n2:
                        out[:-1] = a[0:n2:2] | (a[1:n2:2] << np.uint32(16))
                    out[-1] = a[-1]
                    return out
                return a[0::2] | (a[1::2] << np.uint32(16))

            def _sort_src_tile(ent, bounds):
                n_e = len(ent)
                if n_e <= 1:
                    return ent
                keys = ent & (xm & ~1023)
                if len(bounds) == 2:
                    if (keys[1:] >= keys[:-1]).all():
                        return ent
                    return ent[np.argsort(keys, kind="stable")]
                if (keys[1:] >= keys[:-1]).all():
                    return ent
                out_e = None
                for ti in range(len(bounds) - 1):
                    a_i, b_i = int(bounds[ti]), int(bounds[ti + 1])
                    if b_i - a_i > 1:
                        ks = keys[a_i:b_i]
                        if not (ks[1:] >= ks[:-1]).all():
                            if out_e is None:
                                out_e = ent.copy()
                            out_e[a_i:b_i] = ent[a_i:b_i][np.argsort(ks, kind="stable")]
                return ent if out_e is None else out_e

            # Per-core memo of the sorted local sections and dense halves across calls on the same tables: the --l1 auto
            # probes re-stream the same gather tables (the _tables cache hands every probe the same object) and only
            # the dense twin spec moves with the placement, so an entry is keyed by everything that shapes it.
            _memo = getattr(m, "_enc_tabstream_memo", None)
            if _memo is None or _memo[0] is not tab_all or _memo[1] != (bool(sort), wide):
                _memo = (tab_all, (bool(sort), wide), [{} for _ in range(len(tab_all))])
                if type(self) is Encoded:
                    m._enc_tabstream_memo = _memo
            core_memo = _memo[2]

            def _frozen(a):
                a.flags.writeable = False
                return a

            def _core(i):
                tab = tab_all[i]
                memo_i = core_memo[i]
                L_words = [n_maps] + [0] * n_maps
                l_len = 1 + n_maps
                B_chunks = []
                b_len = 0
                stg = 0
                stg_b = 0
                loc_sum = 0
                loc_cnt = 0
                nd_i = 0
                sorted_l_cache = memo_i if sort else None
                for mid in range(n_maps):
                    if mid < nm:
                        orig, dsh, dmin, ftm, zw = mid, 0, 0, 0, T
                    else:
                        orig, dsh, dmin, ftm, zw = dense_meta[mid - nm]
                    npt = nparts[mid]
                    q0 = int(tab[1 + orig])
                    if npt == 1:
                        nl0 = int(tab[q0])
                        nh0 = int(tab[q0 + 1])
                        l0 = tab[q0 + 2:q0 + 2 + nl0]
                        h0 = tab[q0 + 2 + nl0:q0 + 2 + nl0 + nh0]
                        nz0 = int(tab[q0 + 2 + nl0 + nh0])
                        z0 = tab[q0 + 3 + nl0 + nh0:q0 + 3 + nl0 + nh0 + nz0]
                        secs = (("l", l0), ("h", h0), ("z", z0))
                        hmask = 1 if nh0 else 0
                        mx_lane = -1
                        if nl0:
                            v = int(l0[-1]) >> xs
                            if v > mx_lane:
                                mx_lane = v
                        if nh0:
                            v = int(h0[-1]) >> xs
                            if v > mx_lane:
                                mx_lane = v
                        if nz0:
                            v = int(z0[-1])
                            if v > mx_lane:
                                mx_lane = v
                        tm_nat = (mx_lane >> 10) + 1 if mx_lane >= 0 else 1
                    else:
                        secs_l = []
                        hmask = 0
                        mx_lane = -1
                        qp = q0
                        for k_p in range(npt):
                            nl_p = int(tab[qp])
                            nh_p = int(tab[qp + 1])
                            if nh_p:
                                hmask |= 1 << k_p
                            le_p = tab[qp + 2:qp + 2 + nl_p]
                            he_p = tab[qp + 2 + nl_p:qp + 2 + nl_p + nh_p]
                            secs_l.append(("l", le_p))
                            secs_l.append(("h", he_p))
                            if nl_p:
                                v = int(le_p[-1]) >> xs
                                if v > mx_lane:
                                    mx_lane = v
                            if nh_p:
                                v = int(he_p[-1]) >> xs
                                if v > mx_lane:
                                    mx_lane = v
                            qp += 2 + nl_p + nh_p
                        nz_p = int(tab[qp])
                        ze_p = tab[qp + 1:qp + 1 + nz_p]
                        secs_l.append(("z", ze_p))
                        if nz_p:
                            v = int(ze_p[-1])
                            if v > mx_lane:
                                mx_lane = v
                        secs = secs_l
                        tm_nat = (mx_lane >> 10) + 1 if mx_lane >= 0 else 1
                        assert npt <= 32

                    dn = mid >= nm and len(secs[0][1]) >= dmin * tm_nat
                    tm = max(tm_nat, ftm) if dn else tm_nat
                    assert tm <= T and l_len < (1 << 20)
                    L_words[1 + mid] = l_len | (tm << 20)
                    base = b_len
                    secs_eff = secs
                    dz = False
                    dz_idx = 0
                    n16_last = 64

                    if dn:
                        l_ent0, h_ent0, z_ent0 = secs[0][1], secs[1][1], secs[2][1]
                        if dsh == "zero":
                            occ = np.zeros(tm * 1024, dtype=bool)
                            if len(l_ent0):
                                occ[l_ent0 >> xs] = True
                            if len(h_ent0):
                                occ[h_ent0 >> xs] = True
                            secs_eff = (secs[0], secs[1], ("z", np.flatnonzero(~occ).astype(np.uint32)))
                        if dsh in (None, "zero") and len(secs_eff[2][1]) > 0:
                            mx_src = int((l_ent0 & xm).max()) if len(l_ent0) else -1
                            z = _ts.zero_word(mx_src, zw, int(_sp_cnt[_map_ssp[orig]][int(cores_all[i])]))
                            if z is not None:
                                dz, dz_idx = True, z
                                secs_eff = (secs_eff[0], secs_eff[1], ("z", np.zeros(0, np.uint32)))
                        gcore = int(cores_all[i])
                        nc_dst = int(_sp_cnt[_map_dsp[orig]][gcore])
                        in_last = nc_dst - (tm - 1) * 1024
                        if 0 < in_last < 1024:
                            max_l_last = (int(l_ent0[-1] >> xs) + 1 - (tm - 1) * 1024) if len(l_ent0) else 0
                            if max_l_last <= in_last:
                                n16_last = (in_last + 15) // 16
                        H_try = []
                        off_try = 0
                        edges = tile_edges[tm]
                        for si_, (kind_, ent_) in enumerate(secs_eff):
                            if si_ == 0:
                                for t_ in range(tm):
                                    H_try.append(off_try + t_ * 512)
                                off_try += 512 * (tm - 1) + n16_last * 8
                            elif tm == 1:
                                H_try.append(off_try)
                                off_try += len(ent_)
                            else:
                                if len(ent_):
                                    ln_ = ent_ if kind_ == "z" else (ent_ >> xs)
                                    b_ = np.searchsorted(ln_, edges)
                                    H_try.extend((off_try + b_[:tm]).tolist())
                                    off_try += len(ent_)
                                else:
                                    H_try.extend([off_try] * tm)
                        H_try.append(off_try)
                        ns_try = len(secs_eff)
                        fits_off = off_try < (1 << 32 if wide else 1 << 16)
                        fits_tsb = all(
                            _aligned_tile_bytes(
                                [base + H_try[k * tm + t] for k in range(ns_try)],
                                [H_try[k * tm + t + 1] - H_try[k * tm + t] for k in range(ns_try)],
                            ) <= TSB_BYTES
                            for t in range(tm)
                        )
                        dn = fits_off and fits_tsb
                        if not dn:
                            assert not ftm, f"core {i} map {mid}: a forced-tile dense table does not fit and its lds pass is gone"
                            secs_eff = secs

                    if tm == 1 and not dn:
                        # Fast path for single-tile sparse maps (e.g. pitzDaily / coarse AMG): zero searchsorted/diff
                        H = []
                        pt0 = 0
                        lt0 = 0
                        for si, (kind, ent) in enumerate(secs_eff):
                            ne = len(ent)
                            H.append(b_len - base)
                            if ne:
                                if sort and kind == "l":
                                    if npt == 1 and si == 0:
                                        cached = sorted_l_cache.get(orig)
                                        if cached is not None:
                                            ent = cached
                                        else:
                                            ent = _sort_src_tile(ent, (0, ne))
                                            sorted_l_cache[orig] = ent = _frozen(ent)
                                    else:
                                        ent = _sort_src_tile(ent, (0, ne))
                                if wide:
                                    B_chunks.append((ent & 1023).astype(np.uint32) if kind == "z" else (ent & 0xFFFFFFFF).astype(np.uint32))
                                else:
                                    B_chunks.append(ent)
                                b_len += ne
                                pt0 += ne
                                if kind == "l":
                                    lt0 += ne
                        H.append(b_len - base)
                        assert (H[-1] < (1 << 32) if wide else H[-1] < (1 << 16))
                        ns = len(secs_eff)
                        tb = _aligned_tile_bytes(
                            [base + H[k] for k in range(ns)],
                            [H[k + 1] - H[k] for k in range(ns)],
                        )
                        if tb > stg_b:
                            stg_b = tb
                        assert tb <= TSB_BYTES, f"core {i} map {mid} tile 0: aligned staging {tb} B > CB_TS {TSB_BYTES} B"
                        if mid < nm and lt0 > 0:
                            loc_sum += lt0
                            loc_cnt += 1
                        if T and pt0 > stg:
                            stg = pt0
                    else:
                        H = []
                        per_tile = np.zeros(tm, np.int64)
                        loc_tile = np.zeros(tm, np.int64)
                        edges = tile_edges[tm]
                        for si, (kind, ent) in enumerate(secs_eff):
                            ne = len(ent)
                            if tm == 1:
                                bounds = np.array([0, ne], np.int64)
                                lanes = (ent if kind == "z" else (ent >> xs)) if (dn and si == 0) else None
                            elif ne:
                                lanes = ent if kind == "z" else (ent >> xs)
                                bounds = np.searchsorted(lanes, edges)
                                assert bounds[-1] == ne
                            else:
                                lanes = None
                                bounds = np.zeros(tm + 1, np.int64)
                            if dn and si == 0:
                                assert npt == 1 and kind == "l" and (ne <= 1 or (lanes[1:] > lanes[:-1]).all())
                                loc_tile += bounds[1:] - bounds[:-1]
                                H.extend((b_len - base + np.arange(tm) * 512).tolist())
                                n_keep = (tm - 1) * 512 + n16_last * 8
                                dkey = ("d", orig, tm, dsh, dz_idx if dz else 0, n_keep)
                                h_arr = None if brk and i == 0 else memo_i.get(dkey)
                                if h_arr is None:
                                    idx = dense_index(ent, tm, dsh, z_fill=dz_idx if dz else 0)
                                    if brk and i == 0:
                                        ln_brk = lanes[:2 * min(brk, ne // 2)]
                                        idx[ln_brk[0::2]], idx[ln_brk[1::2]] = idx[ln_brk[1::2]].copy(), idx[ln_brk[0::2]].copy()
                                    h_arr = _frozen(_half_u32(idx[:n_keep * 2]))
                                    if not (brk and i == 0):
                                        memo_i[dkey] = h_arr
                                B_chunks.append(h_arr)
                                b_len += len(h_arr)
                                per_tile += 512
                                nd_i += 1
                                continue
                            if sort and kind == "l" and ne > 1:
                                if npt == 1 and si == 0:
                                    cached = sorted_l_cache.get(orig)
                                    if cached is not None:
                                        ent = cached
                                    else:
                                        ent = _sort_src_tile(ent, bounds)
                                        sorted_l_cache[orig] = ent = _frozen(ent)
                                else:
                                    ent = _sort_src_tile(ent, bounds)
                            H.extend((b_len - base + bounds[:tm]).tolist())
                            if ne:
                                if wide:
                                    B_chunks.append((ent & 1023).astype(np.uint32) if kind == "z" else (ent & 0xFFFFFFFF).astype(np.uint32))
                                else:
                                    B_chunks.append(ent)
                                b_len += ne
                            cnts = bounds[1:] - bounds[:-1]
                            per_tile += cnts
                            if kind == "l":
                                loc_tile += cnts
                        H.append(b_len - base)
                        assert (H[-1] < (1 << 32) if wide else H[-1] < (1 << 16))
                        ns = len(secs_eff)
                        for t in range(tm):
                            tb = _aligned_tile_bytes(
                                [base + H[k * tm + t] for k in range(ns)],
                                [H[k * tm + t + 1] - H[k * tm + t] for k in range(ns)],
                            )
                            if tb > stg_b:
                                stg_b = tb
                            assert tb <= TSB_BYTES, f"core {i} map {mid} tile {t}: aligned staging {tb} B > CB_TS {TSB_BYTES} B"
                        if mid < nm:
                            nz_loc = loc_tile > 0
                            if nz_loc.any():
                                loc_sum += int(loc_tile[nz_loc].sum())
                                loc_cnt += int(nz_loc.sum())
                        if T:
                            pmx = int(per_tile.max())
                            if pmx > stg:
                                stg = pmx

                    wide_u16 = wide and H[-1] < (1 << 16)
                    w1 = (hmask
                          | (DENSE if dn else 0)
                          | ((DENSE_Z | (dz_idx >> 10) << DENSE_ZT) if (dn and dz) else 0)
                          | (WIDE_U16 if wide_u16 else 0)
                          | ((n16_last if dn else 64) << 16))
                    L_words.append(base)
                    L_words.append(w1)
                    if not wide or wide_u16:
                        nH = len(H)
                        for k_h in range(0, nH - 1, 2):
                            L_words.append(H[k_h] | (H[k_h + 1] << 16))
                        if nH & 1:
                            L_words.append(H[-1])
                        l_len += 2 + ((nH + 1) >> 1)
                    else:
                        L_words.extend(H)
                        l_len += 2 + len(H)

                d = (NH - 1 + nplans) if halo_dir_all[i] else 0
                h_off = l_len + d
                tail = tab[int(tab_halo_all[i]) - d:tab_len_all[i]]
                L_arr = np.empty(l_len + len(tail), np.uint32)
                L_arr[:l_len] = L_words
                if len(tail):
                    L_arr[l_len:] = tail
                B_arr = np.concatenate(B_chunks) if B_chunks else np.zeros(0, np.uint32)
                return L_arr, B_arr, h_off, stg, stg_b, loc_sum, loc_cnt, nd_i

            if nat_stream is None:
                if self.workers > 1 and P > 1:
                    res = list(_enc_pool(min(self.workers, P)).map(_core, range(P)))
                else:
                    res = [_core(i) for i in range(P)]
                l1 = [r[0] for r in res]
                blob = [r[1] for r in res]
                halo_off = [r[2] for r in res]
                staging = max((r[3] for r in res), default=0)
                staging_bytes = max((r[4] for r in res), default=0)
                loc_sum = sum(r[5] for r in res)
                loc_cnt = sum(r[6] for r in res)
                ndense = sum(r[7] for r in res)
                base_S = dict(
                    sort=sort, dense=dense, ndense=ndense, loc=(loc_sum, loc_cnt),
                    l1=l1, blob=blob, halo_off=halo_off,
                    staging_words=staging, staging_bytes=staging_bytes, nparts=nparts,
                    l1_words=max(len(x) for x in l1), blob_words=max(len(x) for x in blob),
                    today_words=self.tab.shape[1],
                )
                if _skey is not None:
                    m._enc_tabstream_cache = (_skey, base_S)

        if pin_words <= 0:
            return base_S

        map_w, map_d = _ts._map_weights(self, len(nparts), wide)
        l1_base = base_S["l1"]
        blob_base = base_S["blob"]
        n_maps = len(nparts)

        def _pin_core(i):
            L_src = l1_base[i]
            B_arr = blob_base[i]
            b_len = len(B_arr)
            if not b_len:
                return L_src
            L_hdr = L_src.copy()
            cands = []
            for mid in range(n_maps):
                hdr = int(L_hdr[1 + mid])
                q, tm_m = hdr & 0xFFFFF, hdr >> 20
                base_m = int(L_hdr[q])
                next_base = b_len if mid + 1 == n_maps else int(L_hdr[int(L_hdr[1 + mid + 1]) & 0xFFFFF])
                mlen = next_base - base_m
                if mlen > 0:
                    cands.append((-map_d[mid], -map_w[mid] / mlen, tm_m, mlen, q, base_m))
            cands.sort()
            used_pin = 0
            cur_len = len(L_hdr)
            chunks = [L_hdr]
            for _d, _score, tm_m, mlen, q, base_m in cands:
                if used_pin + mlen > pin_words:
                    continue
                L_hdr[q] = np.uint32((1 << 31) | cur_len)
                chunks.append(B_arr[base_m:base_m + mlen])
                cur_len += mlen
                used_pin += mlen
            return np.concatenate(chunks) if len(chunks) > 1 else L_hdr

        if self.workers > 1 and P > 1:
            l1_pinned = list(_enc_pool(min(self.workers, P)).map(_pin_core, range(P)))
        else:
            l1_pinned = [_pin_core(i) for i in range(P)]
        out = dict(base_S)
        out["l1"] = l1_pinned
        out["l1_words"] = max(len(x) for x in l1_pinned)
        if _scache is not None and hasattr(m, "_enc_tabstream_cache"):
            delattr(m, "_enc_tabstream_cache")
        return out

    # ---- per-core tables (uint32 words), same layout on every core, padded to one length
    def _tables(self):
        m = self.m
        maps, cores = m.maps, self.cores
        hrun = getattr(m, "hrun", False)
        _halo_sig = (
            (m.nhalo, tuple(sorted(m.halo_plan.items())), tuple(m.hoff[:m.nhalo]))
            if len(maps.plans) > 1 else ()
        )
        _tkey = (
            (cores.tobytes(), hrun, WIDE, _halo_sig, getattr(m, "_place_gen", 0) if hrun else 0)
            if (type(self) is Encoded and getattr(self, "_tab_stream_flag", False)) else None
        )
        _tcache = getattr(m, "_enc_tables_cache", None) if _tkey is not None else None
        if _tcache is not None and _tcache[0] == _tkey:
            _, self.tab, self.tab_halo, self.halo_off, self.halo_dir, self.tab_len, hrun_stat = _tcache
            self.hrun_stat = list(hrun_stat)
            return
        P = len(cores)
        nm = len(maps.tab)
        # hrun: halo entries of maps no stream patches carry runs (lane and position consecutive, agreeing mod 4) as a
        # head word with bit 15 set and the run's length after it (vm_ncrisc hscatter moves each with one NoC copy)
        def blks(x):
            if x[0] == "range":
                x = x[3]
            return x[1] if x[0] == "seg" else [x] if x[0] == "blk" else []
        smaps = {u[4] for x in m.mir for bk in blks(x) if bk[0] == "blk" for u in bk[1] if u[0] == "ldr"}
        self.hrun_stat = [0, 0]     # halo entries in marked maps, entries a run copy replaces (minus its two words)
        if hrun:
            assert maps.hmax < 0x8000 and not WIDE
        XS = 22 if WIDE else 16   # full-lane words; tabstream keeps their low 32 bits (WIDE: the lane within its tile)
        dt = np.int64 if WIDE else np.uint32
        empty_1p = np.zeros(3, dt)

        from .. import _native
        if not hrun and _native.get_lib() is not None:
            _mb_key = (cores.tobytes(), XS, bool(WIDE), nm)
            _mb_hit = getattr(m, "_enc_map_bufs_cache", None)
            if _mb_hit is not None and _mb_hit[0] == _mb_key:
                map_bufs, map_offs = _mb_hit[1], _mb_hit[2]
            else:
                map_bufs, map_offs = [], []
                for mid in range(nm):
                    buf_m, off_m = _native.encode_tables_map(maps.tab[mid], cores, XS, WIDE)
                    map_bufs.append(buf_m)
                    map_offs.append(off_m)
                m._enc_map_bufs_cache = (_mb_key, map_bufs, map_offs)
            nq = len(maps.plans)
            cores_list = cores.tolist()
            hw_arrs = []
            self.halo_off = []
            self.halo_dir = []
            self.tab_len = []
            for r in range(P):
                i = cores_list[r]
                pos = 1 + nm + sum(int(map_offs[mid][r + 1] - map_offs[mid][r]) for mid in range(nm))
                hw = []
                hdir_r = 0
                if nq > 1:
                    hw += [0] * (NH - 1 + nq)
                    hdir_r = 1
                h_loc = len(hw)
                hoff_r = pos + h_loc
                for q, pl in enumerate(maps.plans):
                    if q:
                        hw[h_loc - NH - q] = len(hw) - h_loc
                    recv = sorted(pl["receivers"].get(i, []))
                    hw.append(len(recv))
                    for x in recv:
                        lanes = pl["send"][(i, x)]
                        hw += [x, pl["recv_off"][(i, x)], len(lanes)] + runs(np.asarray(lanes))
                    snd = sorted(pl["senders"].get(i, []))
                    hw.append(len(snd))
                    hw += snd
                if nq > 1:
                    assert nq < 256 and m.hwords < 1 << 24
                    for s in range(NH):
                        hw[h_loc - 1 - s] = m.halo_plan.get(s, 0) | (m.hoff[s] if s < m.nhalo else 0) << 8
                hw_arr = np.asarray(hw, dt)
                hw_arrs.append(hw_arr)
                self.halo_off.append(hoff_r)
                self.halo_dir.append(hdir_r)
                self.tab_len.append(pos + len(hw_arr))
            for mt in maps.tab:
                if WIDE:
                    assert len(mt["idx"]) == 0 or mt["idx"].max() < 1 << 22
                else:
                    assert len(mt["lane"]) == 0 or max(mt["lane"].max(), mt["idx"].max()) < 1 << 16
            L = max(self.tab_len) if self.tab_len else 0
            self.tab = _native.encode_tables_assemble(P, nm, L, map_bufs, map_offs, hw_arrs, WIDE)
            self.tab_halo = np.array(self.halo_off, np.uint32)
            if len(maps.plans) > 1 and P > 0:
                for s in range(m.nhalo):
                    q = m.halo_plan.get(s, 0)
                    assert m.hoff[s] + maps.hmax_q[q] <= m.hwords, (
                        f"halo slot {s} (plan {q}) [{m.hoff[s]}..{m.hoff[s] + maps.hmax_q[q]}) exceeds hwords={m.hwords}"
                    )
                    assert int(self.tab[0][int(self.tab_halo[0]) - 1 - s]) == (q | (m.hoff[s] << 8))
            if _tkey is not None:
                m._enc_tables_cache = (_tkey, self.tab, self.tab_halo, self.halo_off, self.halo_dir, self.tab_len, list(self.hrun_stat))
            return

        def _build_map(mid):
            t = maps.tab[mid]
            t_core, t_lane, t_idx, t_kind = t["core"], t["lane"], t["idx"], t["kind"]
            n_ent = len(t_core)
            if n_ent:
                order = np.argsort((t_core.astype(np.int64) << 32) | t_lane.astype(np.int64), kind="stable")
                co_s = t_core[order]
                lo = np.searchsorted(co_s, cores, "left")
                hi = np.searchsorted(co_s, cores, "right")
                kind_s = t_kind[order]
                lane_s = t_lane[order].astype(np.int64)
                idx_s = t_idx[order].astype(np.int64)
            else:
                lo = hi = np.zeros(P, np.int64)
                kind_s = lane_s = idx_s = None
            t_zc, t_zl = t["zc"], t["zl"]
            if len(t_zc):
                zo = np.argsort((t_zc.astype(np.int64) << 32) | t_zl.astype(np.int64), kind="stable")
                zc_s = t_zc[zo]
                zlo = np.searchsorted(zc_s, cores, "left")
                zhi = np.searchsorted(zc_s, cores, "right")
                zl_s = t_zl[zo].astype(dt)
            else:
                zlo = zhi = np.zeros(P, np.int64)
                zl_s = None
            use_hrun = hrun and mid not in smaps
            nparts = t["nparts"]
            part_s = None if (nparts == 1 or not n_ent) else t["part"][order]
            words_s = None if (not n_ent or use_hrun) else ((lane_s << XS) | idx_s).astype(dt)
            out = [None] * P
            hs0 = hs1 = 0
            for r in range(P):
                lr, hr = int(lo[r]), int(hi[r])
                zlr, zhr = int(zlo[r]), int(zhi[r])
                nz = zhr - zlr
                if lr == hr and nz == 0 and nparts == 1:
                    out[r] = empty_1p
                    continue
                if nparts == 1 and not use_hrun:
                    if lr < hr:
                        kr = kind_s[lr:hr]
                        wr = words_s[lr:hr]
                        lw = wr[kr == 0]
                        hw = wr[kr == 1]
                        n_ll, n_hl = len(lw), len(hw)
                    else:
                        lw = hw = None
                        n_ll = n_hl = 0
                    arr = np.empty(3 + n_ll + n_hl + nz, dt)
                    arr[0] = n_ll
                    arr[1] = n_hl
                    p = 2
                    if n_ll:
                        arr[p:p + n_ll] = lw
                        p += n_ll
                    if n_hl:
                        arr[p:p + n_hl] = hw
                        p += n_hl
                    arr[p] = nz
                    if nz:
                        arr[p + 1:] = zl_s[zlr:zhr]
                    out[r] = arr
                    continue
                kr = kind_s[lr:hr] if lr < hr else None
                pr = None if (part_s is None or lr == hr) else part_s[lr:hr]
                chunks = []
                for k in range(nparts):
                    if lr == hr:
                        lw = hw = None
                    else:
                        if nparts == 1:
                            loc = kr == 0
                            hal = kr == 1
                        else:
                            sel = pr == k
                            loc = sel & (kr == 0)
                            hal = sel & (kr == 1)
                        if words_s is not None:
                            wr = words_s[lr:hr]
                            lw = wr[loc]
                            hw = wr[hal]
                        else:
                            ll = lane_s[lr:hr][loc]
                            lw = ((ll << XS) | idx_s[lr:hr][loc]).astype(dt) if len(ll) else None
                            hl = lane_s[lr:hr][hal]
                            n_hl = len(hl)
                            if n_hl:
                                hx = idx_s[lr:hr][hal]
                                hw_l = hrun_words(hl, hx)
                                hs0 += n_hl
                                hs1 += n_hl - len(hw_l)
                                hw = np.asarray(hw_l, dt)
                            else:
                                hw = None
                    n_ll = 0 if lw is None else len(lw)
                    n_hl = 0 if hw is None else len(hw)
                    chunks.append(np.array([n_ll, n_hl], dt))
                    if n_ll:
                        chunks.append(lw)
                    if n_hl:
                        chunks.append(hw)
                if nz:
                    chunks.append(np.array([nz], dt))
                    chunks.append(zl_s[zlr:zhr])
                else:
                    chunks.append(np.zeros(1, dt))
                out[r] = np.concatenate(chunks)
            return out, hs0, hs1

        if nm > 1 and self.workers > 1:
            map_res = list(_enc_pool(min(self.workers, nm)).map(_build_map, range(nm)))
        else:
            map_res = [_build_map(mid) for mid in range(nm)]
        for _, hs0, hs1 in map_res:
            self.hrun_stat[0] += hs0
            self.hrun_stat[1] += hs1

        # halo: senders' lists to their receivers, receivers' senders (for credits), per plan. Plan 0 (the cells)
        # sits at tab_halo as in a one-space program; with more plans a directory sits just BELOW tab_halo, read
        # downwards: word tab_halo - 1 - s is halo slot s's plan | its receive buffer's word offset << 8 (slots sized
        # per plan, Machine.hoff), word tab_halo - NH - q plan q's offset from tab_halo (q > 0). RT arg 1 = tab_halo,
        # bit 31 set when the directory exists (tab_halo keeps its full range). One plan: slot s at s * hmax.
        nq = len(maps.plans)
        cores_list = cores.tolist()

        def _assemble_core(r):
            i = cores_list[r]
            hdr = np.zeros(1 + nm, dt)
            hdr[0] = nm
            pos = 1 + nm
            parts_r = [hdr]
            for mid in range(nm):
                hdr[1 + mid] = pos
                arr = map_res[mid][0][r]
                parts_r.append(arr)
                pos += len(arr)
            hw = []
            hdir_r = 0
            if nq > 1:
                hw += [0] * (NH - 1 + nq)
                hdir_r = 1
            h_loc = len(hw)
            hoff_r = pos + h_loc
            for q, pl in enumerate(maps.plans):
                if q:
                    hw[h_loc - NH - q] = len(hw) - h_loc
                recv = sorted(pl["receivers"].get(i, []))
                hw.append(len(recv))
                for x in recv:
                    lanes = pl["send"][(i, x)]
                    hw += [x, pl["recv_off"][(i, x)], len(lanes)] + runs(np.asarray(lanes))
                snd = sorted(pl["senders"].get(i, []))
                hw.append(len(snd))
                hw += snd
            if nq > 1:
                assert nq < 256 and m.hwords < 1 << 24
                for s in range(NH):
                    hw[h_loc - 1 - s] = m.halo_plan.get(s, 0) | (m.hoff[s] if s < m.nhalo else 0) << 8
            hw_arr = np.asarray(hw, dt)
            parts_r.append(hw_arr)
            return parts_r, hoff_r, hdir_r, pos + len(hw_arr)

        if self.workers > 1 and P > 1:
            core_res = list(_enc_pool(min(self.workers, P)).map(_assemble_core, range(P)))
        else:
            core_res = [_assemble_core(r) for r in range(P)]
        core_parts = [x[0] for x in core_res]
        self.halo_off = [x[1] for x in core_res]
        self.halo_dir = [x[2] for x in core_res]
        self.tab_len = [x[3] for x in core_res]
        del core_res
        for mt in maps.tab:
            if WIDE:
                assert len(mt["idx"]) == 0 or mt["idx"].max() < 1 << 22
            else:
                assert len(mt["lane"]) == 0 or max(mt["lane"].max(), mt["idx"].max()) < 1 << 16   # zl is uint16
        L = max(self.tab_len)
        self.tab = np.zeros((P, L), dt)   # WIDE: full lanes until tabstream cuts them
        for r, parts_r in enumerate(core_parts):
            off = 0
            for arr in parts_r:
                ln = len(arr)
                self.tab[r, off:off + ln] = arr
                off += ln
        self.tab_halo = np.array(self.halo_off, np.uint32)
        if len(maps.plans) > 1 and P > 0:
            for s in range(m.nhalo):
                q = m.halo_plan.get(s, 0)
                assert m.hoff[s] + maps.hmax_q[q] <= m.hwords, (
                    f"halo slot {s} (plan {q}) [{m.hoff[s]}..{m.hoff[s] + maps.hmax_q[q]}) exceeds hwords={m.hwords}"
                )
                assert int(self.tab[0][int(self.tab_halo[0]) - 1 - s]) == (q | (m.hoff[s] << 8))
        if _tkey is not None:
            m._enc_tables_cache = (_tkey, self.tab, self.tab_halo, self.halo_off, self.halo_dir, self.tab_len, list(self.hrun_stat))

    def _halo_word(self):
        """RT arg 1 per core: tab_halo, bit 31 set when a halo directory sits below it (more than one plan)."""
        assert self.tab_halo.max() < 1 << 31
        return self.tab_halo | np.array(self.halo_dir, np.uint32) << 31

    # ---- initial arena and the DRAM constants
    def _scatter(self, sp, values, n):
        """Global vector -> (rows, n, LANES) over self.cores (Layout.scatter for a core subset)."""
        m, cores = self.m, self.cores
        own, lane = m.lay.owner[sp.name], m.lay.lane[sp.name]
        if len(cores) == m.P:
            return m.lay.scatter(sp, values, n).reshape(m.P, n, LANES)
        out = np.zeros((len(cores), n * LANES), values.dtype)
        sel = (own >= cores[0]) & (own <= cores[-1])
        out[own[sel] - cores[0], lane[sel]] = values[sel]
        return out.reshape(len(cores), n, LANES)

    def chip_arena(self, rows=None, evict=None, populate_tables=True):
        """Build (arena, home, consts) for self.cores[rows] (default all of self.cores) without faulting zero pages.
        `evict`, when given, is called every 64 constants read from m.pre so mmap'd cache buffers stay out of RSS."""
        m = self.m
        sub = self.cores if rows is None else self.cores[rows]
        nP = len(sub)
        c0 = int(sub[0]) if nP else 0
        assert nP == m.P or np.array_equal(sub, np.arange(c0, c0 + nP))
        if populate_tables and type(self) is Encoded:
            _once = getattr(m, "_enc_arena_once", None)
            if _once is not None:
                _okey, _ostore, _olock = _once
                if _okey == (id(m.phys), m.ntiles, m.hpages, m.cpages):
                    with _olock:
                        cached = _ostore.pop(sub.tobytes(), None)
                        if cached is not None and not _ostore and hasattr(m, "_enc_arena_once"):
                            try:
                                delattr(m, "_enc_arena_once")
                            except AttributeError:
                                pass
                    if cached is not None:
                        A, Hm, C = cached
                        sl = slice(None) if rows is None else rows
                        if getattr(m, "kfold", False) and self.kfold is not None:
                            A[:, m.kfold_tile:m.kfold_tile + m.kfold_tiles].view(np.uint32).reshape(nP, -1)[:] = self.kfold[sl]
                        if getattr(m, "deadpass", False) and self.dp is not None:
                            A[:, m.dp_tile:m.dp_tile + m.dp_tiles].view(np.uint32).reshape(nP, -1)[:] = self.dp[sl]
                        if evict is not None:
                            evict()
                        return A, Hm, C
                else:
                    try:
                        delattr(m, "_enc_arena_once")
                    except AttributeError:
                        pass
        A = np.zeros((nP, m.ntiles, LANES), np.float32)
        Hm = np.zeros((nP, max(m.hpages, 1), LANES), np.float32)   # DRAM homes: page core * hpages + offset + t
        C = np.zeros((nP, max(m.cpages, 1), LANES), np.float32)
        sp_idx = {}

        def _sp(sp):
            key = sp.name
            if key not in sp_idx:
                own, lane = m.lay.owner[key], m.lay.lane[key]
                if nP == m.P:
                    sp_idx[key] = (None, own, lane, int(lane.max()) if lane.size else -1)
                else:
                    idx = np.flatnonzero((own >= c0) & (own < c0 + nP))
                    ln = lane[idx]
                    sp_idx[key] = (idx, own[idx] - c0, ln, int(ln.max()) if ln.size else -1)
            return sp_idx[key]

        def _write_into(dst, sp, values, n):
            idx, oc, ln, lmax = _sp(sp)
            v = np.asarray(values, np.float32)
            if idx is not None:
                v = v[idx]
            if lmax >= n * LANES:   # --sliced: first n tiles only
                keep = ln < n * LANES
                oc, ln, v = oc[keep], ln[keep], v[keep]
            # check uint32 bit pattern (not v != 0) so -0.0 is preserved bit-for-bit while +0.0 pages stay untouched
            vu32 = v.view(np.uint32)
            if not vu32.any():
                return
            dst2 = dst.reshape(nP, n * LANES)
            if vu32.all():
                dst2[oc, ln] = v
            else:
                nz = np.flatnonzero(vu32)
                dst2[oc[nz], ln[nz]] = v[nz]

        ev_n = 0

        def _tick():
            nonlocal ev_n
            if evict is not None:
                ev_n += 1
                if ev_n % 64 == 0:
                    evict()

        tasks = []
        for r, v in m.pre.items():
            t = m.phys.get(r)
            if t is None or t >= KBASE or v is None:
                continue
            n = m.size(r)
            X, t = (Hm, t - DBASE) if t >= DBASE else (A, t)
            tasks.append((0, X[:, t:t + n], m.space[r], v, n))
        for r, o in m.coff.items():
            n = m.size(r)
            tasks.append((0, C[:, o:o + n], m.space[r], m.pre[r], n))
        for r, o in m.narrow_slot.items():   # bf16 shadow: lane 2k in the low half of word k, words 512.. unused
            n = m.size(r)
            tasks.append((1, C[:, o:o + n], m.space[r], m.pre_h[r], n))

        from .. import _native
        has_native = _native.get_lib() is not None
        sp_core_idx = {}

        def _sp_cores(sp):
            key = sp.name
            if key not in sp_core_idx:
                own, lane = m.lay.owner[key], m.lay.lane[key]
                sp_core_idx[key] = _native.chip_arena_group_by_core(own, lane, c0, nP)
            return sp_core_idx[key]

        def _run_task(item):
            kind, dst, sp, vals, n = item
            if kind == 0:
                if has_native:
                    grp = _sp_cores(sp)
                    if grp is not None and _native.chip_arena_scatter_f32_cores(dst, grp[0], grp[1], grp[2], vals, n):
                        return
                    idx, oc, ln, _ = _sp(sp)
                    if _native.chip_arena_scatter_f32(dst, idx, oc, ln, vals, n):
                        return
                _write_into(dst, sp, vals, n)
            else:
                if has_native:
                    grp = _sp_cores(sp)
                    if grp is not None and _native.chip_arena_scatter_bf16_cores(dst, grp[0], grp[1], grp[2], vals, n):
                        return
                    idx, oc, ln, _ = _sp(sp)
                    if _native.chip_arena_scatter_bf16(dst, idx, oc, ln, vals, n):
                        return
                tmp = np.zeros((nP, n, LANES), np.float32)
                _write_into(tmp, sp, widen_bf16(vals), n)
                packed = np.ascontiguousarray((tmp.view(np.uint32) >> 16).astype(np.uint16)).view(np.uint32)
                dst_u = dst.view(np.uint32)[..., :LANES // 2]
                nz = packed != 0
                if nz.any():
                    dst_u[nz] = packed[nz]

        if has_native:
            for item in tasks:
                _run_task(item)
                _tick()
        elif self.workers > 1 and evict is None and len(tasks) >= 4:
            # Precompute space index maps once before fanning out disjoint register slices across threads.
            for _, _, sp, _, _ in tasks:
                _sp(sp)
            list(_enc_pool(min(self.workers, len(tasks))).map(_run_task, tasks))
        else:
            for item in tasks:
                _run_task(item)
                _tick()
        if populate_tables:
            sl = slice(None) if rows is None else rows
            if getattr(m, "kfold", False) and self.kfold is not None:
                A[:, m.kfold_tile:m.kfold_tile + m.kfold_tiles].view(np.uint32).reshape(nP, -1)[:] = self.kfold[sl]
            if getattr(m, "deadpass", False) and self.dp is not None:
                A[:, m.dp_tile:m.dp_tile + m.dp_tiles].view(np.uint32).reshape(nP, -1)[:] = self.dp[sl]
        if evict is not None:
            evict()
        return A, Hm, C

    def _arena(self):
        self.arena, self.home, self.consts = self.chip_arena()

    def _kfold_break(self, pages, pal, code):
        """--kfold-broken on core 0, the arms a gate has to fail on: 1 = one page that is not uniform gets a code (the
        page a stream reads whose words differ most from the palette value); 2 = every non-zero palette value is one
        ulp off (a uniform 1.0 page is mostly a mask, which one ulp does not move: pitzDaily and the hood cut keep
        their state when only that value is off)."""
        m = self.m
        if self.kfold_broken == 2:
            ks = [k for k in range(3) if int(pal[k]) & 0x7fffffff and (code == k + 1).any()]
            assert ks, "no non-zero uniform page on core 0"
            was = pal.copy()
            pal[ks] += 1
            self.kfold_broke = "core 0: palette " + ", ".join("%#010x -> %#010x" % (was[k], pal[k]) for k in ks)
            return
        read = np.zeros(len(code), bool)     # pages some FOLD stream reads
        for x in m.mir:
            if x[0] == "range":
                x = x[3]
            for bk in (x[1] if x[0] == "seg" else [x] if x[0] == "blk" else []):
                if bk[0] != "blk":
                    continue
                for u in bk[1]:
                    if m.kfolds(u):
                        o = m.phys[u[2]] - KBASE
                        read[o:o + m.size(u[2])] = True
        cand = np.nonzero(read[:len(pages)] & (code[:len(pages)] == 0))[0]
        assert len(cand), "no streamed constant page on core 0"
        diff = (pages[cand] != pal[0]).sum(1)
        i = int(cand[np.argmax(diff)])
        code[i] = 1
        self.kfold_broke = "core 0: page %d (%d of %d words differ from %#010x) coded 1" % (i, diff.max(), LANES, pal[0])

    def state_from_arena(self, arena, home=None):
        """arena (P, ntiles, LANES) and DRAM homes (P, hpages, LANES) -> state name -> global arrays."""
        m = self.m
        out = {}
        for name, cr in m.prog.state:
            arrs = []
            for r in cr.ravel():
                r2 = m.ren(r)
                sp = m.space[r2]
                if r2 in m.phys:
                    t = m.phys[r2]
                    X, t = (home, t - DBASE) if t >= DBASE else (arena, t)
                    arrs.append(m.lay.collect(sp, X[:, t:t + m.size(r2)].reshape(m.P, -1)))
                else:
                    arrs.append(np.asarray(m.prog_pre[r2], np.float32))
            out[name] = np.stack(arrs, -1).reshape(arrs[0].shape + cr.shape) if cr.ndim else arrs[0]
        return out

    def n_maxop(self):
        """words of the longest N op (vm_ncrisc.cpp reads an op's words from pc on): an N code window must hold it"""
        n, pc, mx = self.n, 0, 0
        while pc < len(n):
            op = int(n[pc]) & 0xff
            if op == N_GATHER:
                ln = 3 + 2 * ((int(n[pc]) >> 8) & 0xf)
            elif op == N_STREAM:
                p = pc + 2
                for _ in range(int(n[pc + 1]) & 0xFFFF):
                    p += 2 + 2 * (int(n[p + 1]) & 0xf)
                ln = p - pc
            elif op == N_BRT:
                ln = 3
            elif op in (N_HALO, N_CODE):
                ln = 3
            elif op in (N_JMP, N_CODEAT):
                ln = 2
            else:
                assert op <= N_WAITB, op
                ln = 1
            mx, pc = max(mx, ln), pc + ln
        assert pc == len(n)
        return mx

    def b_maxop(self):
        """words of the longest B op (vm_brisc.cpp reads an op's words from pc on): a B code window must hold it"""
        b, pc, mx = self.b, 0, 0
        while pc < len(b):
            w = int(b[pc])
            op, a = w & 0xff, (w >> 8) & 0xf
            ln = {B_HALO: 3, B_OUT: 3, B_FETCH: 4, B_JMP: 2, B_BRT: 3, B_PH: 1}.get(op)
            if op == B_RED:
                ln = 3 + 2 * a
            elif op == B_GATHER:
                ln = 3 + a
            elif op == B_SINK:
                ln = 2 + (int(b[pc + 1]) & 0xffff)
            elif op == B_SCAL:
                ln = 2 + int(b[pc + 1])
            elif ln is None:
                assert op <= B_WAITN, op
                ln = 1
            mx, pc = max(mx, ln), pc + ln
        assert pc == len(b)
        return mx

    def sizes(self):
        m = self.m
        return dict(page=self.page, loop_pages=self.loop_pages, c_words=len(self.c), b_words=len(self.b), n_words=len(self.n), tab_words=self.tab.shape[1],
                    arena_kb=m.ntiles * 4, home_mb=m.hpages * 4 * m.P / 1024, const_mb=m.cpages * 4 * m.P / 1024, halo=(m.nhalo, m.maps.hmax, m.hwords), consts=len(m.streamed))

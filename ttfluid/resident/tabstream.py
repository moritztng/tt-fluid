"""Residue tables streamed from DRAM instead of held in L1.

Today every core holds its whole gather table in L1 (encode.py _tables): per map and part the local and halo residue
entries (lane << 16 | idx, sorted by destination lane), then the zero lanes; NCRISC walks them with one cursor per
section, a tile at a time. At 65M cells on 31 chips that is ~0.9 MB per core.

Streamed layout, per core:
  L1:   [nmaps, map_off | Tm << 20...]; per map: the map's base offset into the core's DRAM blob, a mask of the
        parts that read a halo (bit k), then the sections' tile bounds (loc and halo of each part, then the zeros;
        sections are back to back in the blob, so section k tile t starts at base + H[k * Tm + t]) as uint16 offsets
        from base, two per word, nsec * Tm + 1 of them; then the halo section exactly as today. Tm: tiles up to the
        map's last entry on this core (a multigrid level's map writes a one- or few-tile vector); tiles past Tm have
        no entries.
  DRAM: the sections' entries back to back, in the order the L1 index names them.
Because each section is sorted by lane, tile t's entries of a section are blob[idx[t]:idx[t + 1]]: no cursor state,
and the reader can prefetch tile t + 1 of the patched map while it patches tile t (two staging buffers of one
tile's words; a lane is patched at most once per map, so one tile needs at most 1024 words over all its sections).

Dense maps (stream(dense=), encode.py tab_dense): where nearly every lane of a reader-patched page has a residue entry,
the local section of the map is stored in destination order instead, one uint16 source word index per lane of the
tile (512 words a tile): the residue's source where the lane has one, lane + shift (the window's lane) elsewhere.
The reader then gathers the page in one pass with no window read (vm_ncrisc.cpp gather16: 6.4 cycles a value against
12.1 for a residue entry); the map's header word 1 carries DENSE. Halo and zero sections are unchanged.

Encoded(m, tab_stream=True) uses it: E.tab becomes the L1 part, E.tab_blob the DRAM part, E.tab_halo the halo
section's offset in the new L1 table. stream(E) builds the layout from an Encoded program's cursor tables; check(E, S) replays NCRISC's cursor walk on the L1 table and the
streamed walk on the blob for every core, map and tile and asserts they patch the same lanes from the same sources.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .machine import NH
from . import encode as _enc     # _enc.WIDE: wide entries (encode.py), read at call time


def _xs():
    return 22 if _enc.WIDE else 16


def _xm():
    return (1 << _xs()) - 1


def _cut(kind, x):
    """an entry as the device reads it: WIDE keeps the low 32 bits (the lane within its tile), zero lanes mod 1024"""
    if not _enc.WIDE:
        return x
    return x & 1023 if kind == "z" else x & 0xFFFFFFFF
RUNSTATS = None   # list: per local section, a bincount of run lengths (capped at 64); set by run_vm --runstats


def _sections(tab, mid, nparts):
    """[(kind, entries)] of map mid in one core's L1 table, kind 'l' local, 'h' halo, 'z' zero lanes."""
    q = int(tab[1 + mid])
    out, counts = [], []
    for _ in range(nparts):
        nl, nh = int(tab[q]), int(tab[q + 1])
        counts.append((nl, nh))
        out.append(("l", tab[q + 2:q + 2 + nl]))
        out.append(("h", tab[q + 2 + nl:q + 2 + nl + nh]))
        q += 2 + nl + nh
    nz = int(tab[q])
    out.append(("z", tab[q + 1:q + 1 + nz]))
    return out, counts


def _lane(kind, x):
    return x if kind == "z" else x >> _xs()


def _half(x):
    """uint16 values two per word, value 2k in the low half"""
    a = np.asarray(x, np.uint32)
    if len(a) % 2:
        a = np.r_[a, 0]
    return (a[0::2] | a[1::2] << 16).tolist()


def _hdir(E, i):
    """words of core i's halo directory, just below tab_halo (encode.py _tables): NH slot plans + plan offsets"""
    return NH - 1 + len(E.m.maps.plans) if E.halo_dir[i] else 0


def lane_extent(lay, P):
    """Lanes in use on each core for every space: its last lane + 1 (the dense last-tile trim). Not the row count: a
    stacked space puts slot k at lane k w + lane(row) (sa._chunks), so a core with fewer rows than w leaves gaps and
    its last lane sits past its row count."""
    out = {}
    for name, own in lay.owner.items():
        ext = np.zeros(P, np.int64)
        np.maximum.at(ext, own, np.asarray(lay.lane[name], np.int64) + 1)
        out[name] = ext
    return out


def zero_word(mx_src, zw, src_ext):
    """The source word a DENSE_Z table points its empty lanes at, or None for an explicit zero section. vm_ncrisc.cpp
    dense_kick zeroes it for the gather and puts it back after, so it must be a lane of the source register (zw tiles,
    the narrowest register the twin reads) that no local entry and no other reader of the register touches: the
    register's last lane, when it lies past every local entry and past every lane of the source space on this core
    (src_ext). The header carries its tile (DENSE_ZT)."""
    z = zw * 1024 - 1
    assert z < 1 << 16, "dense index tables are 16-bit"
    return z if mx_src < z and src_ext <= z else None


def _by_src_tile(ent, bounds):
    """sort: within each page tile, a local section's entries by source tile (idx >> 10), so patch() walks runs of one
    cached tile (vm_ncrisc.cpp CFD_TSORT). A lane is patched at most once per map, so the order is free."""
    ent = ent.copy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a > 1:
            seg = ent[a:b]
            ent[a:b] = seg[np.argsort((seg & _xm()) >> 10, kind="stable")]
    return ent


DENSE = 1 << 31
DENSE_Z = 1 << 30
DENSE_ZT = 8         # header word 1 bits 8..13 of a DENSE_Z map (one part, halo mask bit 0 only): its zero word's tile
WIDE_U16 = 1 << 28   # WIDE map with H[-1] < 65536: section offsets packed as uint16 (two per word)


def dense_index(ent, tm, shift, z_fill=0):
    """The source word index of every lane of tiles [0, tm): the local residue entry's source where the lane has
    one, lane + shift elsewhere when shift is an int (what the window read; its own lane where that falls outside the
    16-bit span of the source: a lane no consumer reads, memu._shifted), or z_fill when shift is None or "zero"."""
    if shift is None or shift == "zero":
        idx = np.full(tm * 1024, z_fill, dtype=np.int64)
    else:
        lane = np.arange(tm * 1024, dtype=np.int64)
        idx = lane + shift
        idx = np.where((idx >= 0) & (idx < 1 << 16), idx, lane)
    e = np.asarray(ent, np.int64)
    idx[e >> 16] = e & 0xFFFF
    return idx


TSB_BYTES = 4096 + 2560   # vm_ncrisc.cpp TSB & run_mesh.py CB_TS per half-buffer (DA=64 aligned)


def _aligned_tile_bytes(starts, counts, da=64):
    """Exact byte usage of vm_ncrisc.cpp load_tile for one tile at DRAM alignment da (64 on BH)."""
    st = 0
    for a, n in zip(starts, counts):
        if not n:
            continue
        st += (a * 4) & (da - 1)
        st = (st + n * 4 + da - 1) & ~(da - 1)
    return st


def bpatch_auto(loc, bpatch_min):
    """--bpatch auto: (K, local residue entries per patched map tile). K is 4 when the lowering counted at least
    `bpatch_min` entries per patched (map, tile), else 0. `loc` is stream()'s pair of sums; None when there are no
    streamed tables or the images were lowered before they recorded it."""
    lm = loc[0] / max(loc[1], 1) if loc else 0.0
    return (4 if lm >= bpatch_min else 0), lm



def _map_weights(E, n_maps, wide):
    """Static loop-nested (weight, max_depth) per map id from E.n (for hot-map-first L1 pinning)."""
    w = [0.0] * n_maps
    d = [0] * n_maps
    N = getattr(E, "n", None)
    if N is None or len(N) == 0:
        return w, d
    N = [int(x) for x in N]
    nlen = len(N)
    sm = 0x3ff if wide else 0xfff
    loops = []
    ops = []
    pc = 0
    while pc < nlen:
        word = N[pc]
        op = word & 0xff
        ops.append((pc, op, word))
        pc += 1
        if op in (0, 1, 2, 3, 4):
            pass
        elif op == 5:  # N_GATHER
            np_ = (word >> 8) & 0xf
            pc += 2 + 2 * np_
        elif op == 6:  # N_HALO
            pc += 2
        elif op == 7:  # N_JMP
            tgt = N[pc]
            if tgt < pc - 1:
                loops.append((tgt, pc - 1))
            pc += 1
        elif op == 8:  # N_BRT
            tgt = N[pc + 1]
            if tgt < pc - 1:
                loops.append((tgt, pc - 1))
            pc += 2
        elif op == 9:  # N_STREAM
            ne = N[pc] & 0xffff
            pc += 1
            for _ in range(ne):
                k = N[pc + 1] & 0xf
                pc += 2 + 2 * k
        elif op == 10:  # N_CODE
            pc += 2
        elif op == 11:  # N_CODEAT
            pc += 1
        else:
            break
    for pc0, op, word in ops:
        if op not in (5, 9):
            continue
        depth = sum(1 for lo, hi in loops if lo <= pc0 <= hi)
        wt = 10.0 ** min(depth, 6)
        if op == 5:  # N_GATHER (blocking on tile 0 -> 2x priority)
            mid = N[pc0 + 2]
            if 0 <= mid < n_maps:
                w[mid] += 2.0 * wt
                if depth > d[mid]:
                    d[mid] = depth
        else:  # N_STREAM
            ne = N[pc0 + 1] & 0xffff
            p_ = pc0 + 2
            for _ in range(ne):
                w1 = N[p_ + 1]
                k = w1 & 0xf
                m1 = (w1 >> 4) & sm
                if m1 > 0:
                    mid = m1 - 1
                    if 0 <= mid < n_maps:
                        w[mid] += wt
                        if depth > d[mid]:
                            d[mid] = depth
                p_ += 2 + 2 * k
    return w, d


def stream(E, sort=False, dense=None, brk=0, workers=8, pin_words=0):
    """dense: [(map, shift, min local entries a tile[, force_tm])]: twin j is map nm + j, the same entries as its map,
    stored dense on a core when the local residue entries per tile reach the minimum (encode.py points the pages whose
    window and residue come from one L1 vector at the twin). force_tm > 0: when dense, extend the dense table to at
    least force_tm tiles so N_GATHER overwrites every tile of its destination vector without a preceding split-gather
    lds pass. brk: the broken arm of the dense gate: on core 0 the first brk pairs of residue lanes of every dense
    table read each other's source (the state compare must fail)."""
    m = E.m
    dense = list(dense or [])
    assert not (dense and _enc.WIDE), "dense tables index 16-bit lanes"
    ndense = 0
    P, T, nm = len(E.tab), m.T, len(m.maps.tab)      # E's rows: every core, or the cores of Encoded(cores=)
    nparts = [t["nparts"] for t in m.maps.tab]
    wide = _enc.WIDE
    _sp_cnt = lane_extent(m.lay, m.P)
    _map_dsp = [m.maps.maps[orig_][0].name for orig_ in range(nm)]
    _map_ssp = [m.maps.maps[orig_][1][0][0].name for orig_ in range(nm)]   # part 0's source (a dense twin has one)
    nparts += [nparts[de[0]] for de in dense]
    assert all(nparts[nm + j] == 1 for j in range(len(dense))), "a dense twin has one part"

    map_w, map_d = _map_weights(E, len(nparts), wide) if pin_words > 0 else (None, None)

    def _core(i):
        tab = E.tab[i]
        L = [len(nparts)] + [0] * len(nparts)
        B_chunks, b_len = [], 0
        stg, stg_b, loc_i, nd_i = 0, 0, [], 0
        for mid in range(len(nparts)):
            if mid < nm:
                orig, dsh, dmin, ftm, zw = mid, 0, 0, 0, T
            else:
                de = dense[mid - nm]
                orig, dsh, dmin, ftm = de[0], de[1], de[2], de[3] if len(de) > 3 else 0
                zw = de[4] if len(de) > 4 else T
            secs, counts = _sections(tab, orig, nparts[mid])
            tm_nat = max([int(_lane(k, e.astype(np.int64)).max()) // 1024 + 1 for k, e in secs if len(e)] or [1])
            dn = mid >= nm and len(secs[0][1]) >= dmin * tm_nat
            tm = max(tm_nat, ftm) if dn else tm_nat
            assert tm <= T and len(L) < 1 << 20
            L[1 + mid] = len(L) | tm << 20
            base, H = b_len, []
            per_tile = np.zeros(tm, np.int64)
            loc_tile = np.zeros(tm, np.int64)
            secs_eff = secs
            dz, n16_last = False, 64
            if dn:
                if dsh == "zero":
                    # _split_gathers dropped the map's zero list (relying on the preceding fill(0) block),
                    # which gather16 overwrites; restore every unwritten lane in [0, tm * 1024) as the zero section
                    occ = np.zeros(tm * 1024, dtype=bool)
                    occ[_lane("l", secs[0][1].astype(np.int64))] = True
                    occ[_lane("h", secs[1][1].astype(np.int64))] = True
                    secs_eff = [secs[0], secs[1], ("z", np.flatnonzero(~occ).astype(np.uint32))]
                n16_last = 64
                dz_idx = 0
                if dsh in (None, "zero") and len(secs_eff[2][1]) > 0:
                    loc_src = secs[0][1].astype(np.int64) & _xm()
                    mx_src = int(loc_src.max()) if len(loc_src) else -1
                    z = zero_word(mx_src, zw, int(_sp_cnt[_map_ssp[orig]][int(E.cores[i])]))
                    if z is not None:
                        dz, dz_idx = True, z
                        secs_eff = [secs_eff[0], secs_eff[1], ("z", np.zeros(0, np.uint32))]
                # Trim last tile (t == tm - 1) to ceil(active_cells_in_last_tile / 16) chunks of 16 lanes
                gcore = int(E.cores[i])
                nc_dst = int(_sp_cnt[_map_dsp[orig]][gcore])
                in_last = nc_dst - (tm - 1) * 1024
                if 0 < in_last < 1024:
                    max_l_last = (int(_lane("l", secs[0][1].astype(np.int64)).max()) + 1 - (tm - 1) * 1024) if len(secs[0][1]) else 0
                    if max_l_last <= in_last:
                        n16_last = (in_last + 15) // 16
                # guard exact DA=64 CB_TS staging (TSB_BYTES) and section offset width; fall back to sparse if a tile overflows
                H_try, off_try = [], 0
                for si_, (kind_, ent_) in enumerate(secs_eff):
                    if si_ == 0:
                        H_try += (off_try + np.arange(tm) * 512).tolist()
                        off_try += 512 * (tm - 1) + n16_last * 8
                    else:
                        b_ = np.searchsorted(_lane(kind_, ent_.astype(np.int64)), np.arange(tm + 1) * 1024)
                        H_try += (off_try + b_[:tm]).tolist()
                        off_try += len(ent_)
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
            for si, (kind, ent) in enumerate(secs_eff):
                lanes = _lane(kind, ent.astype(np.int64))
                bounds = np.searchsorted(lanes, np.arange(tm + 1) * 1024)
                assert bounds[-1] == len(ent)
                if dn and si == 0:
                    assert nparts[mid] == 1 and kind == "l" and len(np.unique(lanes)) == len(lanes)
                    loc_tile += np.diff(bounds)
                    H += (b_len - base + np.arange(tm) * 512).tolist()
                    idx = dense_index(ent, tm, dsh, z_fill=dz_idx if dz else 0)
                    if brk and i == 0:
                        ln = lanes[:2 * (min(brk, len(lanes) // 2))]
                        idx[ln[0::2]], idx[ln[1::2]] = idx[ln[1::2]].copy(), idx[ln[0::2]].copy()
                    n_keep = (tm - 1) * 512 + n16_last * 8
                    h_arr = np.asarray(_half(idx[:n_keep * 2]), np.uint32)
                    B_chunks.append(h_arr)
                    b_len += len(h_arr)
                    per_tile += 512
                    nd_i += 1
                    continue
                if sort and kind == "l":
                    ent = _by_src_tile(ent, bounds)
                if RUNSTATS is not None and kind == "l" and len(ent):
                    # runs: consecutive entries with lane and idx both +1, cut at page-tile bounds
                    e64 = ent.astype(np.int64)
                    step = (np.diff(e64 >> _xs()) == 1) & (np.diff(e64 & _xm()) == 1)
                    cut = np.zeros(len(ent), bool)
                    cut[bounds[(bounds > 0) & (bounds < len(ent))]] = True
                    start = np.r_[True, ~step] | cut
                    ln = np.diff(np.r_[np.flatnonzero(start), len(ent)])
                    RUNSTATS.append(np.bincount(np.minimum(ln, 64), minlength=65))
                H += (b_len - base + bounds[:tm]).tolist()
                if len(ent):
                    B_chunks.append(_cut(kind, ent.astype(np.int64)).astype(np.uint32))
                    b_len += len(ent)
                per_tile += np.diff(bounds)
                if kind == "l":
                    loc_tile += np.diff(bounds)
            H.append(b_len - base)
            assert (H[-1] < 1 << 32 if wide else H[-1] < 1 << 16) and len(counts) <= 32
            ns = len(secs_eff)
            for t in range(tm):
                tb = _aligned_tile_bytes(
                    [base + H[k * tm + t] for k in range(ns)],
                    [H[k * tm + t + 1] - H[k * tm + t] for k in range(ns)],
                )
                if tb > stg_b:
                    stg_b = tb
                assert tb <= TSB_BYTES, f"core {i} map {mid} tile {t}: aligned staging {tb} B > CB_TS {TSB_BYTES} B"
            # section offsets: two uint16 a word whenever H[-1] < 65536 (WIDE_U16 marks packed uint16 on WIDE), else uint32
            wide_u16 = wide and H[-1] < (1 << 16)
            L += [base, sum(1 << k for k, (_, nh) in enumerate(counts) if nh) | (DENSE if dn else 0) | ((DENSE_Z | (dz_idx >> 10) << DENSE_ZT) if (dn and dz) else 0) | (WIDE_U16 if wide_u16 else 0) | ((n16_last if dn else 64) << 16)] + (_half(H) if (not wide or wide_u16) else H)
            if mid < nm:
                loc_i.append(loc_tile[loc_tile > 0])
            stg = max(stg, int(per_tile.max()) if T else 0)
        d = _hdir(E, i)    # the halo directory below tab_halo (more than one plan) moves with the plans
        h_off = len(L) + d
        L += tab[int(E.tab_halo[i]) - d:E.tab_len[i]].tolist()   # not the padding up to the longest core's table
        B_arr = np.concatenate(B_chunks) if B_chunks else np.zeros(0, np.uint32)
        if pin_words > 0 and len(B_arr):
            # Pin hottest maps (by static loop-weighted refs per word) directly in L1 (cb_tab); bit 31 of L[q] marks L1-resident.
            cands = []
            for mid in range(len(nparts)):
                hdr = L[1 + mid]
                q, tm_m = hdr & 0xfffff, hdr >> 20
                base_m = L[q]
                # map length is H[-1]: next map's base or len(B_arr)
                next_base = len(B_arr) if mid + 1 == len(nparts) else L[L[1 + mid + 1] & 0xfffff]
                mlen = next_base - base_m
                if mlen > 0:
                    cands.append((-map_d[mid], -map_w[mid] / mlen, tm_m, mlen, q, base_m))
            cands.sort()
            used_pin = 0
            for _d, _score, tm_m, mlen, q, base_m in cands:
                if used_pin + mlen > pin_words:
                    continue
                l1_off = len(L)
                L[q] = (1 << 31) | l1_off
                L += B_arr[base_m:base_m + mlen].tolist()
                used_pin += mlen
        return np.array(L, np.uint32), B_arr, h_off, stg, stg_b, loc_i, nd_i

    if RUNSTATS is None and P > 1:
        with ThreadPoolExecutor(min(max(1, int(workers)), P)) as ex:
            res = list(ex.map(_core, range(P)))
    else:
        res = [_core(i) for i in range(P)]
    l1 = [r[0] for r in res]
    blob = [r[1] for r in res]
    halo_off = [r[2] for r in res]
    staging = max((r[3] for r in res), default=0)
    staging_bytes = max((r[4] for r in res), default=0)
    loc = [x for r in res for x in r[5]]
    ndense = sum(r[6] for r in res)
    loc = np.concatenate(loc) if loc else np.zeros(0)
    # loc: local residue entries and the patched (map, tile)s they sit in, over these cores; run_mesh --bpatch auto
    # tests their ratio. Two integers, so the chips of a per-chip lowering add up to the global lowering's pair.
    return dict(sort=sort, dense=dense, ndense=ndense, loc=(int(loc.sum()), len(loc)), l1=l1, blob=blob, halo_off=halo_off,
                staging_words=staging, staging_bytes=staging_bytes, nparts=nparts,
                l1_words=max(len(x) for x in l1), blob_words=max(len(x) for x in blob),
                today_words=E.tab.shape[1])


def gcensus(E):
    """Static census of the gathered values by path (encode.py gops), one execution of every op (the loop counts are
    the reader's): {(phase id or None, class): [ops, local entries, of them through a dense table, halo entries]},
    entries as means over the cores. Says which gathers a dense twin reaches and which it leaves on the entry loops."""
    S, npt, P = E.tab_stream, E.tab_stream["nparts"], len(E.tab_stream["l1"])
    cache, out = {}, {}
    for cls, mid, tw, _, ph in E.gops:
        if mid not in cache:
            np_m = npt[mid]
            tc = E.tab_cursor
            if np_m == 1:
                arr = np.empty((P, 2), np.float64)
                for i in range(P):
                    t_i = tc[i]
                    q = int(t_i[1 + mid])
                    arr[i, 0] = int(t_i[q])
                    arr[i, 1] = int(t_i[q + 1])
            else:
                arr = np.empty((P, 2), np.float64)
                for i in range(P):
                    t_i = tc[i]
                    q = int(t_i[1 + mid])
                    sl = sh = 0
                    for _ in range(np_m):
                        nl = int(t_i[q])
                        nh = int(t_i[q + 1])
                        sl += nl
                        sh += nh
                        q += 2 + nl + nh
                    arr[i, 0] = sl
                    arr[i, 1] = sh
            cache[mid] = arr
        dn = np.zeros(P)
        if tw is not None:
            dn = np.array([float(int(L[(int(L[1 + tw]) & 0xfffff) + 1]) >> 31) for L in S["l1"]])
        r = out.setdefault((ph, cls), [0, 0.0, 0.0, 0.0])
        r[0] += 1
        r[1] += cache[mid][:, 0].mean()
        r[2] += (cache[mid][:, 0] * dn).mean()
        r[3] += cache[mid][:, 1].mean()
    return out


def _walk_cursor(tab, mid, nparts, T):
    """NCRISC today: per section a cursor advanced while the entry's lane is below the tile's end."""
    secs, _ = _sections(tab, mid, nparts)
    cur = [0] * len(secs)
    out = []
    for t in range(T):
        hi = (t + 1) * 1024
        got = []
        for s, (kind, ent) in enumerate(secs):
            while cur[s] < len(ent) and _lane(kind, int(ent[cur[s]])) < hi:
                got.append((kind, int(ent[cur[s]])))
                cur[s] += 1
        out.append(got)
    assert all(c == len(e) for c, (_, e) in zip(cur, secs)), "entries beyond the last tile"
    return out


def _walk_stream(L, B, mid, nparts, T):
    q, tm = int(L[1 + mid]) & 0xFFFFF, int(L[1 + mid]) >> 20
    kinds = ["l", "h"] * nparts + ["z"]
    base_raw, nh = int(L[q]), len(kinds) * tm + 1
    src_arr = L if (base_raw >> 31) else B
    base = base_raw & 0x7FFFFFFF
    if _enc.WIDE and not (int(L[q + 1]) & WIDE_U16):
        H = base + np.asarray(L[q + 2:q + 2 + nh], np.int64)
    else:
        w = np.asarray(L[q + 2:q + 2 + (nh + 1) // 2], np.int64)
        H = base + np.stack([w & 0xFFFF, w >> 16], 1).ravel()[:nh]
    if int(L[q + 1]) & DENSE:   # 'd': the tile's dense index words as stored
        kinds[0] = "d"
    return [[(kind, int(x)) for k, kind in enumerate(kinds) for x in src_arr[H[k * tm + t]:H[k * tm + t + 1]]] if t < tm
            else [] for t in range(T)]


def _undense(tile, t, shift):
    """a dense tile as the reader applies it, checked against the residue walk: (lane, source) of every lane"""
    w = np.array([x for k, x in tile if k == "d"], np.int64)
    assert 0 < len(w) <= 512
    return np.stack([w & 0xFFFF, w >> 16], 1).ravel()


def check(E, S, tab=None):
    """tab: the cursor tables (E.tab of a tab_stream=False encoding, or E.tab_cursor)."""
    m = E.m
    tab = E.tab if tab is None else tab
    ext = lane_extent(m.lay, m.P)
    for i in range(m.P):
        nm = len(m.maps.tab)
        for mid, nparts in enumerate(S["nparts"]):
            orig = mid if mid < nm else S["dense"][mid - nm][0]    # a twin holds its map's entries
            a = [[(k, _cut(k, x)) for k, x in tile] for tile in _walk_cursor(tab[i], orig, nparts, m.T)]
            b = _walk_stream(S["l1"][i], S["blob"][i], mid, nparts, m.T)
            if not any(k == "d" for tile in b for k, _ in tile) and S.get("sort"):   # same entries per tile, order free
                a, b = [sorted(x) for x in a], [sorted(x) for x in b]
            if any(k == "d" for tile in b for k, _ in tile):
                # a dense map: every lane's index is its residue source, or the window's lane; the rest as stored
                sh = S["dense"][mid - nm][1]
                q_m = int(S["l1"][i][1 + mid]) & 0xFFFFF
                hw1 = int(S["l1"][i][q_m + 1])
                dz = bool(hw1 & DENSE_Z)
                z_fill = ((hw1 >> DENSE_ZT & 63) << 10 | 1023) if dz else 0
                if dz:   # the zero word the kernel borrows: inside the source register, no lane of the source space
                    de = S["dense"][mid - nm]
                    zw = de[4] if len(de) > 4 else m.T
                    ssp = m.maps.maps[orig][1][0][0].name
                    assert z_fill < zw * 1024 and z_fill >= ext[ssp][int(E.cores[i])], \
                        f"core {i} map {mid}: zero word {z_fill} outside the {zw}-tile source register or on a live lane"
                for t, (ta, tb) in enumerate(zip(a, b)):
                    if not tb:
                        assert not ta
                        continue
                    idx = _undense(tb, t, sh)
                    n_lanes = len(idx)
                    if sh is None or sh == "zero":
                        want = np.full(n_lanes, z_fill, dtype=np.int64)
                    else:
                        lane = t * 1024 + np.arange(n_lanes)
                        want = np.where((lane + sh >= 0) & (lane + sh < 1 << 16), lane + sh, lane)
                    for k, x in ta:
                        if k == "l":
                            li = (x >> 16) - t * 1024
                            if li < n_lanes:
                                want[li] = x & 0xFFFF
                    assert (idx == want).all(), f"core {i} map {mid} tile {t}: dense index differs"
                    if dz:
                        assert sorted(e for e in ta if e[0] == "h") == sorted(e for e in tb if e[0] == "h"), \
                            f"core {i} map {mid}: halo walk differs"
                        assert not any(k == "z" for k, _ in tb), f"core {i} map {mid}: DENSE_Z should have empty z"
                    elif sh == "zero":
                        assert sorted(e for e in ta if e[0] == "h") == sorted(e for e in tb if e[0] == "h"), \
                            f"core {i} map {mid}: halo walk differs"
                        occ = {x >> 16 for k, x in ta if k in ("l", "h")}
                        want_z = [l for l in range(t * 1024, (t + 1) * 1024) if l not in occ]
                        assert sorted(x for k, x in tb if k == "z") == want_z, \
                            f"core {i} map {mid} tile {t}: zero complement differs"
                    else:
                        assert sorted(e for e in ta if e[0] != "l") == sorted(e for e in tb if e[0] != "d"), \
                            f"core {i} map {mid}: streamed walk differs"
                continue
            assert a == b, f"core {i} map {mid}: streamed walk differs"
        h0, h1 = int(E.tab_halo_cursor[i] if hasattr(E, "tab_halo_cursor") else E.tab_halo[i]), S["halo_off"][i]
        d = _hdir(E, i)
        n = int(E.tab_len[i]) - h0
        assert (S["l1"][i][h1 - d:h1 + n].astype(np.int64) == tab[i][h0 - d:h0 + n]).all() and not tab[i][h0 + n:].any()
    return True


if __name__ == "__main__":
    # python3 -m ttfluid.resident.tabstream <pkl> P [--fuse]   (from resident/, with solver/ on PYTHONPATH)
    import pickle
    import sys
    import time
    from .machine import Machine
    from .encode import Encoded
    p, mesh = pickle.load(open(sys.argv[1], "rb"))
    t0 = time.time()
    m = Machine(p, mesh, int(sys.argv[2]), layout="rcb", fuse="--fuse" in sys.argv, log=lambda *a: None)
    m.place(0)
    E = Encoded(m, tab_stream=True)
    S = E.tab_stream
    check(E, S, E.tab_cursor)
    print(f"P {m.P} T {m.T}: streamed walk == cursor walk on every core, map and tile ({time.time() - t0:.0f} s). "
          f"L1 table words today {S['today_words']} -> {S['l1_words']} ({S['l1_words'] * 4 / 1000:.0f} KB); DRAM blob "
          f"{S['blob_words']} words/core; staging per tile {S['staging_words']} words", flush=True)

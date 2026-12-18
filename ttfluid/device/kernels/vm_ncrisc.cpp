// Resident VM, NCRISC side. Waits for BRISC's start barrier, then walks the N stream: gathers from the per-core map
// tables (own lanes, halo slots, zeros), halo credits to the senders, signals and waits, branches.
//
// Table (cb_tab, see ttres/encode.py): [nmaps, map_off...]; per map and part: n_loc, n_halo, (lane << 16 | idx)...;
// then n_zero, lanes... . Halo section at tab_halo: [nrecv, (core, off, n, lanes (runs marked)...)..., nsend, senders...].
// A gather part that reads halo slot s waits until data_sem[s] counts every sender's push of the current round;
// at each HALO for slot s this core's earlier reads of s are done, so it credits every sender (the sender pushes
// round k only after all its receivers' k-th credit).
// Waits are bounded and abort like BRISC's (see vm_brisc.cpp for the sync region and header words).
//
// DRAM homes: N_STREAM builds the pages compute's C_LDR loads (ttres/encode.py): per tile, per entry, the source
// read at its lane shift (an L1 window, or the DRAM pages it spans, at the source's 32-B phase), or zeros, then the
// entry's map residue patched in (cursors walk the lane-sorted table one tile at a time). A source is a descriptor:
// kind << 28 | value, kind 0 L1 tile, 1 DRAM home slot, 2 DRAM constant, 3 none. Single DRAM words are read
// 16 at a time into 32-B scratch slots at their phase.
#include "api/dataflow/dataflow_api.h"
#if defined(CFD_BPATCH) || defined(CFD_BGTS) || defined(CFD_DB) || defined(CFD_PB)
#define CFD_BMBOX 1
#endif
#if defined(CFD_TGTS) || defined(CFD_DU) || defined(CFD_PU)
#define CFD_TMBOX 1
#endif
#include "vm_gather.h"

// gather entries dest << XS | src (ttres/encode.py): 16-bit lanes, or CFD_WIDE (T > 64 tiles a core) 22-bit sources
// and the destination lane within its tile (tabstream only: the stream walks one destination tile at a time, WT)
#ifdef CFD_WIDE
#if !defined(CFD_TABSTREAM) || defined(CFD_HRUN)
#error "CFD_WIDE needs CFD_TABSTREAM and no CFD_HRUN"
#endif
constexpr uint32_t XS = 22, XI = 0x3fffff, XT = 0x3ffc00, HI = 0xfffff, WT = 1024;
#else
constexpr uint32_t XS = 16, XI = 0xffff, XT = 0xfc00, HI = 0xffff, WT = 0;
#endif
// N_STREAM entry word: shift << SS | (map + 1) << 4 | nparts; CFD_WIDE shifts reach past 32,767 lanes (18 bits, 10-bit map)
#ifdef CFD_WIDE
constexpr uint32_t SS = 14, SM = 0x3ff;
#else
constexpr uint32_t SS = 16, SM = 0xfff;
#endif

#if defined(CFD_TPAT) && (!defined(CFD_TGTS) || !defined(CFD_BPATCH) || !defined(CFD_TABSTREAM))
#error "CFD_TPAT: the T mailbox of CFD_TGTS and the page shares of CFD_BPATCH, streamed tables"
#endif
#if defined(CFD_DENSE) && (!defined(CFD_TABSTREAM) || defined(CFD_WIDE) || defined(CFD_DEFER) || defined(CFD_TRID))
#error "CFD_DENSE: streamed 16-bit tables, the plain ring (no CFD_DEFER, no CFD_TRID)"
#endif

#if defined(CFD_OS) && CFD_OS >= 3   // run_mesh --os 3: the reader built for size too (see vm_brisc.cpp, vm_compute.cpp)
#pragma GCC optimize("Os")
#endif

enum : uint32_t { N_END = 0, N_SIGC, N_WAITC, N_SIGB, N_WAITB, N_GATHER, N_HALO, N_JMP, N_BRT, N_STREAM, N_CODE, N_CODEAT };
enum : uint32_t { W_NDONE = 1000, W_ABORT = 1004, W_CDONE = 1008, NH = 32 };   // vm_brisc.cpp sync layout

#if defined(CFD_TRID) || defined(CFD_STRID)
static __attribute__((noinline, optimize("Os"))) void cfd_set_trid(uint32_t id) {
    noc_async_read_set_trid(id);
}
#endif

// hsplit: BRISC sends a halo to receivers [0, h), NCRISC to [h, nrecv); h splits the values about in half. t = the
// halo section [nrecv, (core, off, n, lanes...)...]
static __attribute__((noinline, optimize("Os"))) uint32_t hsplit_at(const uint32_t* t) {
    const uint32_t nr = t[0];
    uint32_t total = 0, p = 1;
    for (uint32_t r = 0; r < nr; ++r) {
        total += t[p + 2];
        p += 3 + t[p + 2];
    }
    uint32_t acc = 0, h = 0;
    p = 1;
    while (h < nr && 2 * acc < total) {
        acc += t[p + 2];
        p += 3 + t[p + 2];
        ++h;
    }
    return h;
}

struct CfdNCtx {
    volatile uint32_t* hdr;
    volatile uint32_t* S;
    const uint32_t* pc;
    uint32_t P, core, xy0, sync, limit;
};

static __attribute__((noinline, optimize("Os"), cold)) void cfd_nfail(const CfdNCtx* c, uint32_t why) {
    if (c->hdr[32] == 0) {
        c->hdr[32] = why;
        c->hdr[33] = *c->pc;
    }
    if (c->S[W_ABORT] == 0) {
        c->S[W_ABORT] = 1;
        for (uint32_t j = 0; j < c->P; ++j) {
            if (j == c->core) continue;
            const uint32_t xy = get_common_arg_val<uint32_t>(c->xy0 + j);
            noc_semaphore_inc(get_noc_addr(xy & 0xffff, xy >> 16, c->sync + 4 * W_ABORT), 1);
        }
    }
}

static __attribute__((noinline, optimize("Os"))) bool cfd_nwait_u32(
    const CfdNCtx* c, volatile uint32_t* ptr, uint32_t want, bool ge, uint32_t why) {
    invalidate_l1_cache();
    uint32_t v = *ptr;
    if (ge ? (v >= want) : (v == want)) return true;
    const uint32_t s_ = get_timestamp_32b();
    for (;;) {
        invalidate_l1_cache();
        v = *ptr;
        if (ge ? (v >= want) : (v == want)) return true;
        if (c->S[W_ABORT] || get_timestamp_32b() - s_ > c->limit) {
            cfd_nfail(c, why);
            return false;
        }
    }
}

static __attribute__((noinline, optimize("Os"))) bool cfd_nwait_cb(
    const CfdNCtx* c, uint32_t cb, uint32_t n, bool back, uint32_t why) {
    invalidate_l1_cache();
    if (back ? cb_pages_reservable_at_back(cb, n) : cb_pages_available_at_front(cb, n)) return true;
    const uint32_t s_ = get_timestamp_32b();
    for (;;) {
        invalidate_l1_cache();
        if (back ? cb_pages_reservable_at_back(cb, n) : cb_pages_available_at_front(cb, n)) return true;
        if (c->S[W_ABORT] || get_timestamp_32b() - s_ > c->limit) {
            cfd_nfail(c, why);
            return false;
        }
    }
}

static __attribute__((noinline, optimize("Os"), cold)) void cfd_nabort_drain(
    volatile uint32_t* S, uint32_t limit, uint32_t cb_cn, uint32_t cb_nc, uint32_t cb_bn, uint32_t cb_nb, uint32_t cb_in, uint32_t cb_ccode, uint32_t CR) {
    const uint32_t s0 = get_timestamp_32b();
    while (S[W_CDONE] == 0 && get_timestamp_32b() - s0 < 4 * limit) {
        invalidate_l1_cache();
        if (cb_pages_available_at_front(cb_cn, 1)) { cb_wait_front(cb_cn, 1); cb_pop_front(cb_cn, 1); }
        if (cb_pages_reservable_at_back(cb_nc, 1)) { cb_reserve_back(cb_nc, 1); cb_push_back(cb_nc, 1); }
        if (cb_pages_available_at_front(cb_bn, 1)) { cb_wait_front(cb_bn, 1); cb_pop_front(cb_bn, 1); }
        if (cb_pages_reservable_at_back(cb_nb, 1)) { cb_reserve_back(cb_nb, 1); cb_push_back(cb_nb, 1); }
        if (cb_pages_reservable_at_back(cb_in, 1)) { cb_reserve_back(cb_in, 1); cb_push_back(cb_in, 1); }
        if (CR && cb_pages_reservable_at_back(cb_ccode, 1)) {
            cb_reserve_back(cb_ccode, 1);
            for (uint32_t i = 0; i < 256; ++i) reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_ccode))[i] = 0;
            cb_push_back(cb_ccode, 1);
        }
    }
}

#ifdef CFD_TRACE
// run_vm --trace N: agent g (0 unpack, 1 math, 2 pack, 3 BRISC, 4 NCRISC) records its first N ops issued at least
// CFD_TRACE_AT cycles after its own start, at hdr word 1024 + g * (2N + 2): [count, start, (pc | op << 24, issue tick)...]
#define TR_REC(pc_, op_, t_)                                                         \
    if (!trs_ && hdr[1025] - tre_ < 0x40000000u) trs_ = hdr[1025]; /* UNPACK's start, after ours */ \
    if (trs_ && trn_ < CFD_TRACE && (t_) - trs_ >= CFD_TRACE_AT) {                   \
        tr_[2 + 2 * trn_] = (pc_) | ((op_) << 24);                                   \
        tr_[3 + 2 * trn_] = (t_);                                                    \
        tr_[0] = ++trn_;                                                             \
    }
#endif

void kernel_main() {
#ifdef CFD_TRACE
    const uint32_t tre_ = get_timestamp_32b();   // kernel entry: compute starts after it, a stale start from the last run before it
#endif
    constexpr uint32_t xy0 = 14;   // same common args as BRISC: limit at 13, P words x | y << 16 from 14
    const uint32_t limit = get_common_arg_val<uint32_t>(13);
    if (limit == 0) return;   // run_mesh --l1-check
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t tab_halo = get_arg_val<uint32_t>(1) & 0x7fffffff, hdir = get_arg_val<uint32_t>(1) >> 31;
    constexpr uint32_t cb_v = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ncode = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tab = get_compile_time_arg_val(2);
    constexpr uint32_t cb_halo = get_compile_time_arg_val(3);
    constexpr uint32_t cb_sync = get_compile_time_arg_val(4);
    constexpr uint32_t cb_nc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_cn = get_compile_time_arg_val(6);
    constexpr uint32_t cb_nb = get_compile_time_arg_val(7);
    constexpr uint32_t cb_bn = get_compile_time_arg_val(8);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(9);
    constexpr uint32_t hmax = get_compile_time_arg_val(10);
    constexpr uint32_t P = get_compile_time_arg_val(11);
    constexpr uint32_t cb_in = get_compile_time_arg_val(12);
    constexpr uint32_t cb_rs = get_compile_time_arg_val(13);   // 4096 zero bytes, then 16 x 32-B word slots
    constexpr uint32_t NT = get_compile_time_arg_val(14);      // tiles per cell vector
    constexpr uint32_t HP = get_compile_time_arg_val(15);      // DRAM home pages per core (encode.py: packed slots)
    constexpr uint32_t CP = CFD_CP;                             // DRAM constant pages per core
    constexpr uint32_t RING = get_compile_time_arg_val(16);    // cb_in pages (4096 + 32 bytes each)
    // paged compute code (encode.py page=True): N_CODE pushes the 1-KB DRAM pages of the compute stream into the CR
    // pages of cb_ccode, a slot only once compute released it (sync word W_CREL, written by compute's PACK)
    constexpr uint32_t CR = get_compile_time_arg_val(17);
    constexpr uint32_t cb_ccode = get_compile_time_arg_val(18);
    const uint32_t ccode1 = CR ? get_write_ptr(cb_ccode) + CR * 1024 : 0;
    constexpr uint32_t W_CREL = 1012;
#ifdef CFD_BMBOX
    // B-patch mailbox: the last 256 B of cb_sync (vm_brisc.cpp bsvc; a single chip's cb_sync is 8 KB under CFD_BPATCH)
#ifdef CFD_SYNCB
    constexpr uint32_t MB = CFD_SYNCB / 4 - 64;
#else
    constexpr uint32_t MB = 2048 - 64;
#endif
    enum : uint32_t { M_SEQ = MB, M_DONE = MB + 4, M_N = MB + 8, M_JOB = MB + 12 };
    uint32_t bseq = 0;
#endif
#ifdef CFD_TMBOX
    // T-gather mailbox: the 256 B of cb_sync before the B one, same layout; compute's UNPACK copies its jobs from
    // inside its own waits (vm_compute.cpp tsvc) and answers DONE = SEQ
    constexpr uint32_t TMB = CFD_SYNCB / 4 - 128;
    enum : uint32_t { T_SEQ = TMB, T_DONE = TMB + 4, T_N = TMB + 8, T_JOB = TMB + 12 };
    uint32_t tseq = 0;
#endif
#ifdef CFD_DMP
    // D-gather mailbox: 64 B before TMB for MATH (trisc1) and PACK (trisc2) on dense tiles
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    enum : uint32_t { D_SRC = DMB, D_IX = DMB + 1, D_OUT = DMB + 2,
                      D_MSEQ = DMB + 4, D_MOFF = DMB + 5, D_MDONE = DMB + 6,
                      D_PSEQ = DMB + 8, D_POFF = DMB + 9, D_PDONE = DMB + 10 };
#ifdef CFD_DMP_M
    uint32_t mseq = 0;
#endif
#ifdef CFD_DMP_P
    uint32_t pseq = 0;
#endif
#endif
    constexpr auto a_const = TensorAccessorArgs<19>();
    constexpr auto a_home = TensorAccessorArgs<a_const.next_compile_time_args_offset()>();
    constexpr auto a_code = TensorAccessorArgs<a_home.next_compile_time_args_offset()>();
    const auto t_code = TensorAccessor(a_code, get_common_arg_val<uint32_t>(1), get_compile_time_arg_val(a_code.next_compile_time_args_offset()));
    uint32_t ccur = 0, cpushed = 0;
    // N code window (run_vm --nwin): cb_ncode holds NWIN words of the n stream from word wb on; an op whose NMAX
    // words could leave it refills it from DRAM at pc rounded down to 1 KB (NWIN = 0: the whole stream is in L1)
    constexpr uint32_t xn = a_code.next_compile_time_args_offset() + 1;
    constexpr uint32_t NWIN = get_compile_time_arg_val(xn), NMAX = get_compile_time_arg_val(xn + 1);
    constexpr auto a_ncode = TensorAccessorArgs<xn + 2>();
    const auto t_ncode = TensorAccessor(a_ncode, get_common_arg_val<uint32_t>(3), get_compile_time_arg_val(a_ncode.next_compile_time_args_offset()));
    uint32_t wb = 0, nrefill = 0;   // BRISC loaded the first window
    // gather tile cache (run_vm --gcache K): a DRAM-homed source value is read as its whole 4-KB tile into one of K L1
    // slots (round robin), later values of that tile come from L1. Valid within one N op (reset at N_GATHER/N_STREAM),
    // the span over which the per-value reads it replaces already assumed the source unchanged
    constexpr uint32_t xg = a_ncode.next_compile_time_args_offset() + 1;
    constexpr uint32_t cb_gc = get_compile_time_arg_val(xg), NGC = get_compile_time_arg_val(xg + 1);
#ifdef CFD_NT
    constexpr bool GC_DM = (NGC >= CFD_NT);
#else
#define CFD_NT 0u
    constexpr bool GC_DM = false;
#endif
    uint32_t gcd[NGC ? NGC : 1], gct[NGC && !GC_DM ? NGC : 1], gcn = 0, gmiss = 0;
    uint8_t gidx[NGC > 8 && NGC <= 255 ? 256 : 1] = {};
    // the last tile hit: consecutive values of a part mostly read one source tile, so most skip the tag search
    uint32_t gld = 0xffffffffu, glt = 0;
    const volatile uint32_t* glp = nullptr;
    uint32_t gc_full_d = 0xffffffffu, gc_d = 0xffffffffu, gc_cnt = 0;
    auto ginv = [&]() {
        for (uint32_t j = 0; j < NGC; ++j) gcd[j] = 0xffffffffu;
        gld = 0xffffffffu;
        gc_full_d = 0xffffffffu;
        gc_d = 0xffffffffu;
        gc_cnt = 0;
    };
    ginv();
    const auto t_const = TensorAccessor(a_const, get_common_arg_val<uint32_t>(5), 4096);
    const auto t_home = TensorAccessor(a_home, get_common_arg_val<uint32_t>(xy0 + P), 4096);
    uint32_t xy_tab[128];
    for (uint32_t j = 0; j < P && j < 128; ++j) xy_tab[j] = get_common_arg_val<uint32_t>(xy0 + j);
    auto get_xy = [&](uint32_t j) -> uint32_t { return j < 128 ? xy_tab[j] : get_common_arg_val<uint32_t>(xy0 + j); };
    const uint32_t zero = get_write_ptr(cb_rs), scr = zero + 4096;
    constexpr uint32_t DA = NOC_DRAM_READ_ALIGNMENT_BYTES;   // a DRAM read keeps its address mod DA: 32 B WH, 64 B BH
    constexpr uint32_t PS = 4096 + DA;
    const uint32_t in1 = get_write_ptr(cb_in) + RING * PS;   // cb_in's fifo, nothing written yet
#if defined(CFD_TRID) || defined(CFD_STRID)
    const uint32_t in0 = in1 - RING * PS;
#endif
    if (HP)
        for (uint32_t i = 0; i < 1024; ++i) reinterpret_cast<volatile uint32_t*>(zero)[i] = 0;

    const uint32_t sync = get_write_ptr(cb_sync);
    volatile tt_l1_ptr uint32_t* S = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync);
#if defined(CFD_BMBOX)
    constexpr uint32_t GDMB = CFD_SYNCB / 4 - 144;
    constexpr uint32_t G_VER = GDMB + 3;
#ifdef CFD_GLOG
    constexpr uint32_t GLOG_N = CFD_GLOG;
    constexpr uint32_t GLOG = GDMB - GLOG_N;
#else
    constexpr uint32_t GLOG_N = 4u;
    constexpr uint32_t glog_idx[4] = {GDMB + 7, GDMB + 11, GDMB + 14, GDMB + 15};
#endif
    uint32_t gver_seen = 0;
    auto gsync_slow = [&](uint32_t gv) __attribute__((noinline, optimize("Os"))) {
        const uint32_t diff = gv - gver_seen;
        if (diff <= GLOG_N) {
            if constexpr (GC_DM) {
                if (gc_full_d != 0xffffffffu) {
                    const bool full_home = (gc_full_d >> 28) == 1;
                    const uint32_t fd = gc_full_d & 0x3ffffffu;
                    bool hit = false;
                    for (uint32_t k = gver_seen; k != gv; ++k) {
#ifdef CFD_GLOG
                        const uint32_t v = S[GLOG + (k & (GLOG_N - 1u))];
#else
                        const uint32_t v = S[glog_idx[k & 3u]];
#endif
                        if (full_home && v == fd) { hit = true; break; }
                    }
                    if (!hit) {
                        for (uint32_t k = gver_seen; k != gv; ++k) {
#ifdef CFD_GLOG
                            const uint32_t v = S[GLOG + (k & (GLOG_N - 1u))];
#else
                            const uint32_t v = S[glog_idx[k & 3u]];
#endif
                            if ((gc_d >> 28) == 1 && (gc_d & 0x3ffffffu) == v) { gc_d = 0xffffffffu; gc_cnt = 0; }
                            if ((gld >> 28) == 1 && (gld & 0x3ffffffu) == v) gld = 0xffffffffu;
                        }
                        gver_seen = gv;
                        return;
                    }
                }
            }
            for (uint32_t k = gver_seen; k != gv; ++k) {
#ifdef CFD_GLOG
                const uint32_t v = S[GLOG + (k & (GLOG_N - 1u))];
#else
                const uint32_t v = S[glog_idx[k & 3u]];
#endif
                if ((gc_full_d >> 28) == 1 && (gc_full_d & 0x3ffffffu) == v) gc_full_d = 0xffffffffu;
                if ((gc_d >> 28) == 1 && (gc_d & 0x3ffffffu) == v) { gc_d = 0xffffffffu; gc_cnt = 0; }
                if ((gld >> 28) == 1 && (gld & 0x3ffffffu) == v) gld = 0xffffffffu;
                for (uint32_t j = 0; j < NGC; ++j) {
                    if ((gcd[j] >> 28) == 1 && (gcd[j] & 0x3ffffffu) == v) gcd[j] = 0xffffffffu;
                }
            }
        } else {
            if ((gc_full_d >> 28) == 1) gc_full_d = 0xffffffffu;
            if ((gc_d >> 28) == 1) { gc_d = 0xffffffffu; gc_cnt = 0; }
            if ((gld >> 28) == 1) gld = 0xffffffffu;
            for (uint32_t j = 0; j < NGC; ++j) {
                if ((gcd[j] >> 28) == 1) gcd[j] = 0xffffffffu;
            }
        }
        gver_seen = gv;
    };
    auto gsync = [&]() {
        if constexpr (NGC == 0) return;
        invalidate_l1_cache();
        const uint32_t gv = S[G_VER];
        if (gv != gver_seen) gsync_slow(gv);
    };
#else
    auto gsync = [&]() { if constexpr (NGC != 0) ginv(); };
#endif
    uint32_t* A = reinterpret_cast<uint32_t*>(get_write_ptr(cb_v));
    const uint32_t* H = reinterpret_cast<const uint32_t*>(get_write_ptr(cb_halo));
    const uint32_t* T = reinterpret_cast<const uint32_t*>(get_write_ptr(cb_tab));
    const uint32_t nwl1 = get_write_ptr(cb_ncode);
    const uint32_t* N = reinterpret_cast<const uint32_t*>(nwl1);
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hdr));
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    uint32_t pc = 0;
    const uint32_t arena = get_write_ptr(cb_v);
#ifdef CFD_KFOLD
    // run_mesh --kfold: the core's fold table in arena tile CFD_KFOLD (encode.kfold_words): a 2-bit code per constant
    // page from word 4. A page with a non-zero code is filled by compute (vm_compute.cpp C_LDK): N_STREAM sends
    // nothing for it. Descriptor bit 26 (encode.FOLD) marks the entries the table serves; BRISC loads the arena
    // before `go`
    const uint32_t* KF = reinterpret_cast<const uint32_t*>(arena + CFD_KFOLD * 4096);
    constexpr uint32_t DV = 0x3ffffff;
#else
    constexpr uint32_t DV = 0x7ffffff;
#endif
#if defined(CFD_TRID) || defined(CFD_STRID)
    // run_vm --trid 1 / run_mesh --strid 1: STREAM tags ring slot k's reads with NOC transaction id 1 + k and pushes
    // each slot, in order, as soon as its own reads landed (the id's outstanding count is 0) while later slots stay in
    // flight; without it a batch waits for one full read barrier, i.e. for its last read. Residue-table reads carry
    // TID_TAB + buffer, gather-cache and single-value reads TID_GC, so the patched page and a cache miss wait for their
    // own reads only. Id 0 carries every untagged read and is never waited on: its count is an NIU register no program
    // resets, and a count an earlier program left never drains (da35ea2 hung on it). Any id can be left so, hence a
    // core whose ids 1..TID_GC do not all read 0 at start uses full read barriers for the run (hdr 48: bitmask).
    constexpr uint32_t TID_TAB = RING + 1, TID_GC = RING + 3;
    static_assert(TID_GC <= NOC_MAX_TRANSACTION_ID, "one id per ring slot, two table buffers and the gather cache: --ring <= 12");
    cfd_set_trid(0);   // the read tag is a cmd buffer register: a killed run may have left one set
    uint32_t tdirty = 0;
    for (uint32_t i = 1; i <= TID_GC; ++i)
        if (NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(i)) != 0) tdirty |= 1u << i;
    bool tclean = tdirty == 0, tdead = false;
#ifdef CFD_TRID
    auto slot_id = [&](uint32_t a) { return 1 + (a - in0) / PS; };
#endif
    auto landed = [&](uint32_t id) __attribute__((always_inline)) {
        return tdead || (tclean ? ncrisc_noc_read_with_transaction_id_flushed(noc_index, id) : ncrisc_noc_reads_flushed(noc_index));
    };
    auto tbar = [&](uint32_t id) __attribute__((noinline)) {
        if (!landed(id)) {
            uint32_t s_ = get_timestamp_32b();
            while (!landed(id)) {
                if (get_timestamp_32b() - s_ > limit) {
                    if (hdr[49]++ == 0) {
                        hdr[44] = id;
                        hdr[45] = NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(id));
                        hdr[46] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
                        hdr[47] = noc_reads_num_issued[noc_index];
                    }
                    tclean = false;
                    s_ = get_timestamp_32b();
                    while (!ncrisc_noc_reads_flushed(noc_index))
                        if (get_timestamp_32b() - s_ > limit) {
                            tdead = true;   // the main loop aborts; every later wait returns at once
                            break;
                        }
                    break;
                }
            }
        }
        invalidate_l1_cache();
    };
#ifdef CFD_STRID
    uint32_t gc_slots = 0;
    auto gc_drain = [&]() __attribute__((noinline, optimize("Os"))) {
        while (gc_slots) {
            const uint32_t k_ = static_cast<uint32_t>(__builtin_ctz(gc_slots));
            tbar(1 + k_);
            gc_slots &= ~(1u << k_);
        }
    };
#endif
#endif
#ifdef CFD_TABSTREAM
    // residue tables streamed from DRAM (ttres/tabstream.py): per map [base, halo part mask, uint16 tile bounds...],
    // Tm = T[1 + map] >> 20 (tiles past Tm have no entries); section k tile t is blob[base + H[k * Tm + t],
    // base + H[k * Tm + t + 1]) (pages core * TBP + k), read into cb_ts at its 32-B phase
    constexpr auto a_blob = TensorAccessorArgs<xg + 2>();   // after the gather cache args (cb_gc, NGC)
    const auto t_blob = TensorAccessor(a_blob, get_common_arg_val<uint32_t>(xy0 + P + 1), 4096);
    const uint32_t TBP = get_arg_val<uint32_t>(2);
    const uint32_t ts0 = get_write_ptr(CFD_TABSTREAM);
    // two staging buffers of 4096 + 2560 B (run_mesh.py CB_TS): fits a dense tile (512 loc + 1024 halo/zero = 6144 B)
    // plus DA=64 alignment slack across 3 sections (<= 6528 B) and worst-case 17-section sparse tiles (<= 6272 B)
    constexpr uint32_t TSB = 4096 + 2560;
    const uint32_t* sp_[2][17];
    uint32_t sn_[2][17];
    const uint32_t** sp = sp_[0];
    uint32_t* sn = sn_[0];
    // issue the reads of tile t of sections [qi, qi + ns * (tm + 1)) of the L1 index into buffer b (pointers
    // sp_[b], sizes sn_[b]); noc_async_read_barrier() (CFD_TRID: or tbar(TID_TAB + b)) before use. t >= tm: no entries
    auto load_tile = [&](uint32_t qi, uint32_t ns, uint32_t t, uint32_t b, uint32_t tm) -> bool {
        uint32_t st = ts0 + b * TSB;
        bool issued = false;
#if defined(CFD_TRID) || defined(CFD_STRID)
        cfd_set_trid(TID_TAB + b);
#endif
        const uint32_t** sp = sp_[b];
        uint32_t* sn = sn_[b];
        const uint32_t base_raw = T[qi], base = base_raw & 0x7fffffffu;
        const bool pinned = (base_raw >> 31) != 0;
#ifdef CFD_WIDE
        const bool u16_h = (T[qi + 1] & (1u << 28)) != 0;
        const uint32_t* H32 = T + qi + 2;   // CFD_WIDE: uint16 when bit 28 (WIDE_U16) set, else uint32
        const uint16_t* H16 = reinterpret_cast<const uint16_t*>(H32);
#else
        const uint16_t* H = reinterpret_cast<const uint16_t*>(T + qi + 2);   // section k tile t at H[k * tm + t]
#endif
        for (uint32_t k = 0; k < ns; ++k) {
            const uint32_t j = k * tm + t;
#ifdef CFD_WIDE
            const uint32_t h0 = t < tm ? (u16_h ? static_cast<uint32_t>(H16[j]) : H32[j]) : 0;
            const uint32_t h1 = t < tm ? (u16_h ? static_cast<uint32_t>(H16[j + 1]) : H32[j + 1]) : 0;
            const uint32_t n = h1 - h0;
#else
            const uint32_t h0 = t < tm ? H[j] : 0;
            const uint32_t n = t < tm ? H[j + 1] - h0 : 0;
#endif
            sn[k] = n;
            if (!n) {
                sp[k] = nullptr;
                continue;
            }
            const uint32_t a = base + h0;
            if (pinned) {
                sp[k] = T + a;
                continue;
            }
            uint32_t o = (core * TBP * 1024 + a) * 4;
            st += o & (DA - 1);
            sp[k] = reinterpret_cast<const uint32_t*>(st);
            for (uint32_t r = n * 4, d = st; r;) {
                const uint32_t w = o & 4095, c = r < 4096 - w ? r : 4096 - w;
                noc_async_read_one_packet(t_blob.get_noc_addr(o >> 12, 0) + w, d, c);
                issued = true;
                o += c, d += c, r -= c;
            }
            st = (st + n * 4 + DA - 1) & ~(DA - 1);
        }
#if defined(CFD_TRID) || defined(CFD_STRID)
        cfd_set_trid(0);
#endif
        return issued;
    };
#endif

    // DRAM page of tile t of a kind-1/2 source
    auto dpage = [&](uint32_t d, uint32_t t) -> uint64_t {
        const uint32_t v = d & DV;   // bit 27: a bf16 page (encode.NARROW); bit 26: encode.FOLD
        return (d >> 28) == 1 ? t_home.get_noc_addr(core * HP + v + t, 0) : t_const.get_noc_addr(core * CP + v + t, 0);
    };
    // one value of a source at lane i: L1 now, DRAM through the batch (flush() before using the destination)
    // gpin: gather-cache slots patch() holds pointers to, never evicted (a bit per slot: NGC >= NT may exceed 32)
    constexpr uint32_t NGW = NGC ? (NGC + 31) / 32 : 1;
    uint32_t nq = 0, gpin[NGW] = {};
    volatile uint32_t* qdst[16];
    uint32_t qsrc[16];
    auto flush = [&]() {
        if (nq == 0) return;
#if defined(CFD_TRID) || defined(CFD_STRID)
        tbar(TID_GC);
#else
        noc_async_read_barrier();
#endif
        for (uint32_t j = 0; j < nq; ++j) *qdst[j] = *reinterpret_cast<volatile uint32_t*>(qsrc[j]);
        nq = 0;
    };
    auto value = [&](uint32_t d, uint32_t i, volatile uint32_t* dst) {
        if ((d >> 28) == 0) {
            *dst = A[d * 1024 + i];
            return;
        }
        if constexpr (NGC != 0) {
            const uint32_t t = i >> 10;
            if (d == gld && t == glt) {
                *dst = glp[i & 1023];
                return;
            }
            uint32_t j = 0;
            if constexpr (GC_DM) {
                j = t;
                if (gcd[j] != d) {
#ifdef CFD_STRID
                    gc_drain();
#endif
#if defined(CFD_TRID) || defined(CFD_STRID)
                    cfd_set_trid(TID_GC);
                    noc_async_read(dpage(d, t), get_write_ptr(cb_gc) + j * 4096, 4096);
                    cfd_set_trid(0);
                    tbar(TID_GC);
#else
                    noc_async_read(dpage(d, t), get_write_ptr(cb_gc) + j * 4096, 4096);
                    noc_async_read_barrier();
#endif
                    if (gcd[j] == gc_full_d) gc_full_d = 0xffffffffu;
                    if (gcd[j] == gc_d) { gc_d = 0xffffffffu; gc_cnt = 0; }
                    gcd[j] = d;
                    ++gmiss;
                }
            } else {
                if constexpr (NGC > 8 && NGC <= 255) {
                    const uint32_t h = (t ^ (d * 131u)) & 255u;
                    const uint32_t cand = gidx[h];
                    if (cand < NGC && gcd[cand] == d && gct[cand] == t) {
                        j = cand;
                    } else {
                        while (j < NGC && !(gcd[j] == d && gct[j] == t)) ++j;
                    }
                } else {
                    while (j < NGC && !(gcd[j] == d && gct[j] == t)) ++j;
                }
                if (j == NGC) {
                    while ((gpin[gcn >> 5] >> (gcn & 31)) & 1) gcn = gcn + 1 == NGC ? 0 : gcn + 1;   // patch()'s live tile pointers
                    j = gcn;
                    gcn = gcn + 1 == NGC ? 0 : gcn + 1;
#ifdef CFD_STRID
                    gc_drain();
#endif
#if defined(CFD_TRID) || defined(CFD_STRID)
                    cfd_set_trid(TID_GC);
                    noc_async_read(dpage(d, t), get_write_ptr(cb_gc) + j * 4096, 4096);
                    cfd_set_trid(0);
                    tbar(TID_GC);
#else
                    noc_async_read(dpage(d, t), get_write_ptr(cb_gc) + j * 4096, 4096);
                    noc_async_read_barrier();
#endif
                    gcd[j] = d;
                    gct[j] = t;
                    ++gmiss;
                }
                if constexpr (NGC > 8 && NGC <= 255) gidx[(t ^ (d * 131u)) & 255u] = static_cast<uint8_t>(j);
            }
            gld = d, glt = t;
            glp = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_gc) + j * 4096);
            *dst = glp[i & 1023];
            return;
        }
        const uint32_t off = (i & 1023) * 4;
        const uint32_t l1 = scr + DA * nq + (off & (DA - 1));
#if defined(CFD_TRID) || defined(CFD_STRID)
        cfd_set_trid(TID_GC);
        noc_async_read(dpage(d, i >> 10) + off, l1, 4);
        cfd_set_trid(0);
#else
        noc_async_read(dpage(d, i >> 10) + off, l1, 4);
#endif
        qdst[nq] = dst;
        qsrc[nq] = l1;
        if (++nq == 16) flush();
    };
    // out[x >> XS] = src[x & XI] for n entries x (8-wide Zba lhu asm on !CFD_WIDE, 4-wide scalar on CFD_WIDE)
    auto scatter = [](const uint32_t* src, const uint32_t* xs, uint32_t n, uint32_t* out) {
        if (!n) return;
#ifndef CFD_WIDE
        cfd_scatter8(src, xs, n, out);
#else
        cfd_scatter8_wide(src, xs, n, out);
#endif
    };
#ifdef CFD_HRUN
    // hrun: a halo entry with bit 15 set heads a run (its length in the next word) that agrees with its destination
    // mod 16 B, moved by one NoC copy out of the halo slot instead of word by word (encode.py hrun_words)
    // the copies of a stretch of gathers stay in flight together: the barrier is at the next op that is not a gather
    bool hpend = false;
    auto hscatter = [&](const uint32_t* src, const uint32_t* xs, uint32_t n, uint32_t* out) {
        for (uint32_t e = 0; e < n;) {
            const uint32_t x = xs[e];
            if (x & 0x8000) {
                noc_async_read(get_noc_addr(reinterpret_cast<uint32_t>(src + (x & 0x7fff))),
                               reinterpret_cast<uint32_t>(out + (x >> 16)), 4 * xs[e + 1]);
                hpend = true;
                e += 2;
            } else {
                out[x >> 16] = src[x & 0xffff];
                ++e;
            }
        }
        asm volatile("" ::: "memory");
    };
#else
#define hscatter scatter
#endif
    // one part's residue entries (lane << 16 | source lane) into out, a tight loop per source kind: an L1 source
    // directly, a DRAM-homed one a tile at a time through the gather cache (consecutive entries mostly share a tile).
    // Without the cache the values go through value()'s batch; the caller flushes
    auto patch = [&](uint32_t d, const uint32_t* xs, uint32_t n, uint32_t* out) {
        if ((d >> 28) == 0) {
            scatter(A + d * 1024, xs, n, out);
            return;
        }
#ifdef CFD_TSORT
        // entries sorted by source tile (tabstream.py sort): one cache lookup per run; xs[e + 3] still in the run means
        // xs[e..e + 3] all are
        if constexpr (NGC != 0) {
            uint32_t e = 0, dummy;
#ifdef CFD_WIDE
            uint32_t pf_slot = 0xffffffffu, pf_t = 0;
            const uint32_t gc_base = get_write_ptr(cb_gc);
            while (e < n) {
                const uint32_t tb = xs[e] & XT;
                uint32_t cur_slot = 0xffffffffu;
                const uint32_t* cp = nullptr;
                if (pf_slot != 0xffffffffu) {
#ifdef CFD_TRID
                    tbar(TID_GC);
#else
                    noc_async_read_barrier();
#endif
                    gcd[pf_slot] = d;
                    if constexpr (!GC_DM) {
                        gct[pf_slot] = pf_t;
                        if constexpr (NGC > 8 && NGC <= 255) gidx[(pf_t ^ (d * 131u)) & 255u] = static_cast<uint8_t>(pf_slot);
                    }
                    ++gmiss;
                    cur_slot = pf_slot;
                    gld = d, glt = pf_t;
                    glp = reinterpret_cast<volatile uint32_t*>(gc_base + pf_slot * 4096);
                    cp = const_cast<const uint32_t*>(glp);
                    pf_slot = 0xffffffffu;
                } else if constexpr (GC_DM) {
                    const uint32_t t_cur = tb >> 10;
                    cur_slot = t_cur;
                    if (gcd[t_cur] != d) {
#ifdef CFD_TRID
                        cfd_set_trid(TID_GC);
                        noc_async_read(dpage(d, t_cur), gc_base + t_cur * 4096, 4096);
                        cfd_set_trid(0);
                        tbar(TID_GC);
#else
                        noc_async_read(dpage(d, t_cur), gc_base + t_cur * 4096, 4096);
                        noc_async_read_barrier();
#endif
                        gcd[t_cur] = d;
                        ++gmiss;
                    }
                    gld = d, glt = t_cur;
                    glp = reinterpret_cast<volatile uint32_t*>(gc_base + t_cur * 4096);
                    cp = const_cast<const uint32_t*>(glp);
                } else {
                    value(d, xs[e] & XI, reinterpret_cast<volatile uint32_t*>(&dummy));
                    cp = const_cast<const uint32_t*>(glp);
                    cur_slot = (reinterpret_cast<uint32_t>(cp) - gc_base) >> 12;
                }
                uint32_t e1 = e + 1;
                while (e1 + 8 <= n && (xs[e1 + 7] & XT) == tb) e1 += 8;
                while (e1 < n && (xs[e1] & XT) == tb) ++e1;
                if (e1 < n && NGC >= 2) {
                    const uint32_t t_nxt = (xs[e1] & XT) >> 10;
                    uint32_t j = 0;
                    bool miss = false;
                    if constexpr (GC_DM) {
                        if (gcd[t_nxt] != d) { j = t_nxt; miss = true; }
                    } else {
                        if constexpr (NGC > 8 && NGC <= 255) {
                            const uint32_t cand = gidx[(t_nxt ^ (d * 131u)) & 255u];
                            if (cand < NGC && gcd[cand] == d && gct[cand] == t_nxt) j = cand;
                            else while (j < NGC && !(gcd[j] == d && gct[j] == t_nxt)) ++j;
                        } else {
                            while (j < NGC && !(gcd[j] == d && gct[j] == t_nxt)) ++j;
                        }
                        if (j == NGC) {
                            if (gcn == cur_slot) gcn = gcn + 1 == NGC ? 0 : gcn + 1;
                            j = gcn;
                            gcn = gcn + 1 == NGC ? 0 : gcn + 1;
                            miss = true;
                        }
                    }
                    if (miss) {
#ifdef CFD_TRID
                        cfd_set_trid(TID_GC);
                        noc_async_read(dpage(d, t_nxt), gc_base + j * 4096, 4096);
                        cfd_set_trid(0);
#else
                        noc_async_read(dpage(d, t_nxt), gc_base + j * 4096, 4096);
#endif
                        pf_slot = j;
                        pf_t = t_nxt;
                    }
                }
                asm volatile("" ::: "memory");
                cfd_scatter8_tile_wide(cp, xs + e, e1 - e, out);
                e = e1;
            }
            asm volatile("" ::: "memory");
            return;
#else
            while (e < n) {
                const uint32_t tb = xs[e] & XT;
                value(d, xs[e] & XI, reinterpret_cast<volatile uint32_t*>(&dummy));
                const uint32_t* cp = const_cast<const uint32_t*>(glp);
                asm volatile("" ::: "memory");
                for (; e + 4 <= n && (xs[e + 3] & XT) == tb; e += 4) {
                    const uint32_t x0 = xs[e], x1 = xs[e + 1], x2 = xs[e + 2], x3 = xs[e + 3];
                    const uint32_t v0 = cp[x0 & 1023], v1 = cp[x1 & 1023], v2 = cp[x2 & 1023], v3 = cp[x3 & 1023];
                    out[x0 >> XS] = v0;
                    out[x1 >> XS] = v1;
                    out[x2 >> XS] = v2;
                    out[x3 >> XS] = v3;
                }
                for (; e < n && (xs[e] & XT) == tb; ++e) out[xs[e] >> XS] = cp[xs[e] & 1023];
            }
            asm volatile("" ::: "memory");
            return;
#endif
        }
#endif
        if constexpr (NGC >= NT) {
            // every tile of d fits in the gather cache at once, so keep a pointer per tile (its slot pinned against
            // eviction until the part ends) and stay in the unrolled loop when consecutive entries change tile
            const uint32_t* tp[NT];
            for (uint32_t t = 0; t < NT; ++t) tp[t] = nullptr;
            auto tile = [&](uint32_t i) -> const uint32_t* {
                const uint32_t t = i >> 10;
                if (tp[t] == nullptr) {
                    uint32_t dummy;
                    value(d, i, reinterpret_cast<volatile uint32_t*>(&dummy));
                    tp[t] = const_cast<const uint32_t*>(glp);
                    const uint32_t sl = (reinterpret_cast<uint32_t>(glp) - get_write_ptr(cb_gc)) >> 12;
                    gpin[sl >> 5] |= 1u << (sl & 31);
                    asm volatile("" ::: "memory");
                }
                return tp[t];
            };
            uint32_t e = 0;
            for (; e + 4 <= n; e += 4) {
                const uint32_t x0 = xs[e], x1 = xs[e + 1], x2 = xs[e + 2], x3 = xs[e + 3];
                const uint32_t i0 = x0 & XI, i1 = x1 & XI, i2 = x2 & XI, i3 = x3 & XI;
                const uint32_t *p0 = tile(i0), *p1 = tile(i1), *p2 = tile(i2), *p3 = tile(i3);
                const uint32_t v0 = p0[i0 & 1023], v1 = p1[i1 & 1023], v2 = p2[i2 & 1023], v3 = p3[i3 & 1023];
                out[x0 >> XS] = v0;
                out[x1 >> XS] = v1;
                out[x2 >> XS] = v2;
                out[x3 >> XS] = v3;
            }
            for (; e < n; ++e) {
                const uint32_t x = xs[e], i = x & XI;
                out[x >> XS] = tile(i)[i & 1023];
            }
            for (uint32_t w = 0; w < NGW; ++w) gpin[w] = 0;
            asm volatile("" ::: "memory");
        } else if constexpr (NGC != 0) {
            uint32_t ct = 0xffffffffu, dummy;
            const uint32_t* cp = nullptr;
            uint32_t e = 0;
            while (e < n) {
                for (; e + 4 <= n; e += 4) {   // the common case: four entries in the cached tile, unrolled as in scatter
                    const uint32_t x0 = xs[e], x1 = xs[e + 1], x2 = xs[e + 2], x3 = xs[e + 3];
                    if (((x0 | x1 | x2 | x3) & XT) != (ct << 10) || (x0 & x1 & x2 & x3 & XT) != (ct << 10)) break;
                    const uint32_t v0 = cp[x0 & 1023], v1 = cp[x1 & 1023], v2 = cp[x2 & 1023], v3 = cp[x3 & 1023];
                    out[x0 >> XS] = v0;
                    out[x1 >> XS] = v1;
                    out[x2 >> XS] = v2;
                    out[x3 >> XS] = v3;
                }
                if (e == n) break;
                const uint32_t x = xs[e++], i = x & XI;   // one entry, through the cache when its tile changes
                if ((i >> 10) != ct) {
                    ct = i >> 10;
                    value(d, i, reinterpret_cast<volatile uint32_t*>(&dummy));
                    cp = const_cast<const uint32_t*>(glp);
                    asm volatile("" ::: "memory");
                }
                out[x >> XS] = cp[i & 1023];
            }
            asm volatile("" ::: "memory");
        } else {
            for (uint32_t e = 0; e < n; ++e) {
                const uint32_t x = xs[e];
                value(d, x & XI, reinterpret_cast<volatile uint32_t*>(out + (x >> XS)));
            }
        }
    };
    // tile t of source d read at lane shift sh into dst (dst + phase: see encode.phase); returns true iff cb_gc was read
    auto window = [&](uint32_t d, uint32_t t, int32_t sh, uint32_t dst, bool allow_gc = true) -> bool {
        const uint32_t k = d >> 28;
        if ((k == 1 || k == 2) && (d & (1u << 27))) {   // bf16 constant or home page: 2 B a lane, the first 2048 B of its 4096-B page
            const int32_t o = static_cast<int32_t>(t * 2048) + 2 * sh;
            const int32_t pi = o >> 11;
            const uint32_t w = static_cast<uint32_t>(o) & 2047;
            dst += (2 * sh) & (DA - 1);
            if (pi >= 0 && pi < static_cast<int32_t>(NT)) noc_async_read_one_packet(dpage(d, pi) + w, dst, 2048 - w);
            if (w && pi + 1 >= 0 && pi + 1 < static_cast<int32_t>(NT))
                noc_async_read_one_packet(dpage(d, pi + 1), dst + 2048 - w, w);
            return false;
        }
        const int32_t o = static_cast<int32_t>(t * 4096) + 4 * sh;
        dst += (4 * sh) & (DA - 1);
        if (k == 3) {
            noc_async_read_one_packet(get_noc_addr(zero), dst, 4096);
        } else if (k == 0) {
            noc_async_read_one_packet(get_noc_addr(arena + d * 4096 + o), dst, 4096);
        } else {
            const int32_t pi = o >> 12;
            const uint32_t w = static_cast<uint32_t>(o) & 4095;
            if constexpr (GC_DM) {
                bool used_gc = false;
                const uint32_t dk = d & ~(1u << 26);
                const uint32_t gc_base = get_write_ptr(cb_gc);
                if (pi >= 0 && pi < static_cast<int32_t>(NT)) {
                    const bool h0 = allow_gc && gcd[pi] == dk;
                    used_gc |= h0;
                    const uint64_t s0 = h0 ? get_noc_addr(gc_base + static_cast<uint32_t>(pi) * 4096 + w) : (dpage(d, pi) + w);
                    noc_async_read_one_packet(s0, dst, 4096 - w);
                }
                if (w && pi + 1 >= 0 && pi + 1 < static_cast<int32_t>(NT)) {
                    const bool h1 = allow_gc && gcd[pi + 1] == dk;
                    used_gc |= h1;
                    const uint64_t s1 = h1 ? get_noc_addr(gc_base + static_cast<uint32_t>(pi + 1) * 4096) : dpage(d, pi + 1);
                    noc_async_read_one_packet(s1, dst + 4096 - w, w);
                }
                return used_gc;
            } else {
                (void)allow_gc;
                if (pi >= 0 && pi < static_cast<int32_t>(NT)) noc_async_read_one_packet(dpage(d, pi) + w, dst, 4096 - w);
                if (w && pi + 1 >= 0 && pi + 1 < static_cast<int32_t>(NT))
                    noc_async_read_one_packet(dpage(d, pi + 1), dst + 4096 - w, w);
            }
        }
        return false;
    };

    const CfdNCtx nctx{hdr, S, &pc, P, core, xy0, sync, limit};
    auto fail = [&](uint32_t why) { cfd_nfail(&nctx, why); };
#define NWAIT_EQ(p, v, why) ((*(p) == (v)) || cfd_nwait_u32(&nctx, (p), (v), false, (why)))
#define NWAIT_GE(p, v, why) ((*(p) >= (v)) || cfd_nwait_u32(&nctx, (p), (v), true, (why)))
#define NWAIT_CBB(cb, n, why) (cb_pages_reservable_at_back((cb), (n)) || cfd_nwait_cb(&nctx, (cb), (n), true, (why)))
#define NWAIT_CBF(cb, n, why) (cb_pages_available_at_front((cb), (n)) || cfd_nwait_cb(&nctx, (cb), (n), false, (why)))
#define WAIT_UNTIL(cond, why)                                                    \
    ({                                                                           \
        bool ok_ = true;                                                         \
        if (!(cond)) {                                                           \
            invalidate_l1_cache();                                               \
            if (!(cond)) {                                                       \
                const uint32_t s_ = get_timestamp_32b();                         \
                while (!(cond)) {                                                \
                    invalidate_l1_cache();                                       \
                    if (S[W_ABORT] || get_timestamp_32b() - s_ > limit) {        \
                        fail(why);                                               \
                        ok_ = false;                                             \
                        break;                                                   \
                    }                                                            \
                }                                                                \
            }                                                                    \
        }                                                                        \
        ok_;                                                                     \
    })
#ifdef CFD_DENSE
    // Dispatch a 1,024-lane dense gather across up to 5 RISCs (NCRISC, BRISC, UNPACK, MATH, PACK) with disjoint
    // contiguous lane slices; waits for every active helper before returning so halo/zero overlays stay bit-exact.
    struct DenseCtx { uint32_t nN, nB, nU, nM, nP, zpos, zsav; bool dz; };
    auto dense_kick = [&](const uint32_t* gs, const uint16_t* ix, uint32_t* o,
                          uint32_t nN, uint32_t nB, uint32_t nU, uint32_t nM, uint32_t nP, uint32_t hw1, bool last) __attribute__((always_inline)) -> DenseCtx {
        const bool dz = ((hw1 >> 30) & 1) != 0;
        if (last) {
            const uint32_t n16 = (hw1 >> 16) & 0x7fu;
            if (n16 && n16 < 64u) {
                const uint32_t nh = (nB != 0) + (nU != 0) + (nM != 0) + (nP != 0);
                const uint32_t q16 = n16 / (nh + 1u);
                if (nB) nB = q16 * 16u;
                if (nU) nU = q16 * 16u;
                if (nM) nM = q16 * 16u;
                if (nP) nP = q16 * 16u;
                nN = (n16 - nh * q16) * 16u;
            }
        }
        const uint32_t zpos = ((hw1 >> 8) & 63u) << 10 | 1023u;   // tabstream.DENSE_ZT: the source register's last lane
        uint32_t zsav = 0;
        if (dz) { zsav = gs[zpos]; const_cast<uint32_t*>(gs)[zpos] = 0; }
        uint32_t off = nN;
#ifdef CFD_DMP
        if (nB || nU || nM || nP) {
            S[D_SRC] = reinterpret_cast<uint32_t>(gs);
            S[D_IX] = reinterpret_cast<uint32_t>(ix);
            S[D_OUT] = reinterpret_cast<uint32_t>(o);
#ifdef CFD_BMBOX
            if (nB) { S[M_N] = 0x80000000u | off | (nB << 16); off += nB; }
#endif
#ifdef CFD_TMBOX
            if (nU) { S[T_N] = 0x80000000u | off | (nU << 16); off += nU; }
#endif
#ifdef CFD_DMP_M
            if (nM) { S[D_MOFF] = off | (nM << 16); off += nM; }
#endif
#ifdef CFD_DMP_P
            if (nP) { S[D_POFF] = off | (nP << 16); off += nP; }
#endif
        }
#else
#ifdef CFD_BMBOX
        if (nB) {
            S[M_JOB] = reinterpret_cast<uint32_t>(gs);
            S[M_JOB + 1] = reinterpret_cast<uint32_t>(ix + off);
            S[M_JOB + 2] = nB | (1u << 31);
            S[M_JOB + 3] = reinterpret_cast<uint32_t>(o + off);
            S[M_N] = 1;
            off += nB;
        }
#endif
#ifdef CFD_TMBOX
        if (nU) {
            S[T_JOB] = reinterpret_cast<uint32_t>(gs);
            S[T_JOB + 1] = reinterpret_cast<uint32_t>(ix + off);
            S[T_JOB + 2] = nU | (1u << 31);
            S[T_JOB + 3] = reinterpret_cast<uint32_t>(o + off);
            S[T_N] = 1;
            off += nU;
        }
#endif
#endif
        (void)off; (void)nB; (void)nU; (void)nM; (void)nP;
        asm volatile("" ::: "memory");
#ifdef CFD_DMP_M
        if (nM) S[D_MSEQ] = ++mseq;
#endif
#ifdef CFD_DMP_P
        if (nP) S[D_PSEQ] = ++pseq;
#endif
#ifdef CFD_BMBOX
        if (nB) S[M_SEQ] = ++bseq;
#endif
#ifdef CFD_TMBOX
        if (nU) S[T_SEQ] = ++tseq;
#endif
        return DenseCtx{nN, nB, nU, nM, nP, zpos, zsav, dz};
    };
    auto dense_finish = [&](const uint32_t* gs, const uint16_t* ix, uint32_t* o, const DenseCtx& dc) __attribute__((always_inline)) -> bool {
        if (dc.nN) cfd_gather16(gs, ix, dc.nN, o);
        invalidate_l1_cache();
#ifdef CFD_BMBOX
        if (dc.nB && !NWAIT_EQ(S + M_DONE, bseq, 21)) return false;
#endif
#ifdef CFD_TMBOX
        if (dc.nU && !NWAIT_EQ(S + T_DONE, tseq, 22)) return false;
#endif
#ifdef CFD_DMP_M
        if (dc.nM && !NWAIT_EQ(S + D_MDONE, mseq, 23)) return false;
#endif
#ifdef CFD_DMP_P
        if (dc.nP && !NWAIT_EQ(S + D_PDONE, pseq, 24)) return false;
#endif
        if (dc.dz) const_cast<uint32_t*>(gs)[dc.zpos] = dc.zsav;
        return true;
    };
    auto dense_tile_kick = [&](const uint32_t* gs, const uint16_t* ix, uint32_t* o,
                               uint32_t nN, uint32_t nB, uint32_t nU, uint32_t nM, uint32_t nP, uint32_t hw1, bool last) __attribute__((noinline)) -> DenseCtx {
        return dense_kick(gs, ix, o, nN, nB, nU, nM, nP, hw1, last);
    };
    auto dense_tile_finish = [&](const uint32_t* gs, const uint16_t* ix, uint32_t* o, const DenseCtx& dc) __attribute__((noinline)) -> bool {
        return dense_finish(gs, ix, o, dc);
    };
#endif
#if defined(CFD_BMBOX) && defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && (defined(CFD_DENSE) || defined(CFD_WIDE))
    auto scatter5 = [&](const uint32_t* src_p, const uint32_t* xs_p, uint32_t n, uint32_t* out_p, bool tile_mode = false) -> bool {
        if (n < 32) {
            if (n) {
#ifdef CFD_WIDE
                if (tile_mode) cfd_scatter8_tile_wide(src_p, xs_p, n, out_p);
                else cfd_scatter8_wide(src_p, xs_p, n, out_p);
#else
                (void)tile_mode;
                scatter(src_p, xs_p, n, out_p);
#endif
            }
            return true;
        }
        const uint32_t q5 = (n * 52429u) >> 18;
        const uint32_t oP = n - q5, oM = oP - q5, oB = oM - q5, oU = oB - q5;
        S[D_SRC] = reinterpret_cast<uint32_t>(src_p);
        S[D_IX] = reinterpret_cast<uint32_t>(xs_p);
        S[D_OUT] = reinterpret_cast<uint32_t>(out_p);
#ifdef CFD_WIDE
        const uint32_t d_hi = tile_mode ? 0x80000000u : 0u;
        const uint32_t bt_hi = tile_mode ? 0xc0000000u : 0x80000000u;
#else
        (void)tile_mode;
        constexpr uint32_t d_hi = 0x80000000u;
        constexpr uint32_t bt_hi = 0xc0000000u;
#endif
        S[D_POFF] = d_hi | oP | (q5 << 16);
        S[D_MOFF] = d_hi | oM | (q5 << 16);
        S[M_N] = bt_hi | oB | (q5 << 16);
        S[T_N] = bt_hi | oU | (q5 << 16);
        asm volatile("" ::: "memory");
        S[D_PSEQ] = ++pseq;
        S[D_MSEQ] = ++mseq;
        S[M_SEQ] = ++bseq;
        S[T_SEQ] = ++tseq;
#ifdef CFD_WIDE
        if (tile_mode) cfd_scatter8_tile_wide(src_p, xs_p, oU, out_p);
        else cfd_scatter8_wide(src_p, xs_p, oU, out_p);
#else
        scatter(src_p, xs_p, oU, out_p);
#endif
        invalidate_l1_cache();
        if (!NWAIT_EQ(S + M_DONE, bseq, 21)) return false;
        if (!NWAIT_EQ(S + T_DONE, tseq, 22)) return false;
        if (!NWAIT_EQ(S + D_MDONE, mseq, 23)) return false;
        if (!NWAIT_EQ(S + D_PDONE, pseq, 24)) return false;
        return true;
    };
    auto patch_s5 = [&](uint32_t d, const uint32_t* xs, uint32_t n, uint32_t* out) -> bool {
        if (n == 0) return true;
        if ((d >> 28) == 0) return scatter5(A + d * 1024, xs, n, out, false);
#ifdef CFD_TSORT
        if constexpr (GC_DM) {
            const uint32_t gc_base = get_write_ptr(cb_gc);
            if (gc_full_d != d) {
                const uint32_t t_lo = (xs[0] & XT) >> 10;
                const uint32_t t_hi = (xs[n - 1] & XT) >> 10;
                bool all_hit = true;
                for (uint32_t tq = t_lo; tq <= t_hi; ++tq) {
                    if (gcd[tq] != d) { all_hit = false; break; }
                }
                if (!all_hit) {
                    bool issued = false;
                    const uint32_t tb_last = xs[n - 1] & XT;
                    for (uint32_t e = 0; e < n;) {
                        const uint32_t tb = xs[e] & XT;
                        const uint32_t t_cur = tb >> 10;
                        if (gcd[t_cur] != d) {
#ifdef CFD_STRID
                            gc_drain();
#endif
                            if (gcd[t_cur] == gc_full_d) gc_full_d = 0xffffffffu;
                            if (d != gc_d) { gc_d = d; gc_cnt = 0; }
#if defined(CFD_TRID) || defined(CFD_STRID)
                            cfd_set_trid(TID_GC);
                            noc_async_read(dpage(d, t_cur), gc_base + t_cur * 4096, 4096);
                            cfd_set_trid(0);
#else
                            noc_async_read(dpage(d, t_cur), gc_base + t_cur * 4096, 4096);
#endif
                            gcd[t_cur] = d;
                            ++gmiss;
                            if (++gc_cnt == CFD_NT) gc_full_d = d;
                            issued = true;
                        }
                        if (tb == tb_last) break;
                        uint32_t e1 = e + 1;
                        while (e1 + 32 <= n && (xs[e1 + 31] & XT) == tb) e1 += 32;
                        while (e1 + 8 <= n && (xs[e1 + 7] & XT) == tb) e1 += 8;
                        while (e1 < n && (xs[e1] & XT) == tb) ++e1;
                        e = e1;
                    }
                    if (issued) {
                        gld = 0xffffffffu;
#if defined(CFD_TRID) || defined(CFD_STRID)
                        tbar(TID_GC);
#else
                        noc_async_read_barrier();
#endif
                    }
                }
            }
            return scatter5(reinterpret_cast<const uint32_t*>(gc_base), xs, n, out, false);
        } else {
#ifdef CFD_WIDE
        if constexpr (NGC != 0) {
            uint32_t e = 0, dummy;
            uint32_t pf_slot = 0xffffffffu, pf_t = 0;
            const uint32_t gc_base = get_write_ptr(cb_gc);
            while (e < n) {
                const uint32_t tb = xs[e] & XT;
                uint32_t cur_slot = 0xffffffffu;
                const uint32_t* cp = nullptr;
                if (pf_slot != 0xffffffffu) {
#ifdef CFD_TRID
                    tbar(TID_GC);
#else
                    noc_async_read_barrier();
#endif
                    gcd[pf_slot] = d;
                    if constexpr (!GC_DM) {
                        gct[pf_slot] = pf_t;
                        if constexpr (NGC > 8 && NGC <= 255) gidx[(pf_t ^ (d * 131u)) & 255u] = static_cast<uint8_t>(pf_slot);
                    }
                    ++gmiss;
                    cur_slot = pf_slot;
                    gld = d, glt = pf_t;
                    glp = reinterpret_cast<volatile uint32_t*>(gc_base + pf_slot * 4096);
                    cp = const_cast<const uint32_t*>(glp);
                    pf_slot = 0xffffffffu;
                } else {
                    value(d, xs[e] & XI, reinterpret_cast<volatile uint32_t*>(&dummy));
                    cp = const_cast<const uint32_t*>(glp);
                    cur_slot = (reinterpret_cast<uint32_t>(cp) - gc_base) >> 12;
                }
                uint32_t e1 = e + 1;
                while (e1 + 8 <= n && (xs[e1 + 7] & XT) == tb) e1 += 8;
                while (e1 < n && (xs[e1] & XT) == tb) ++e1;
                auto prefetch_nxt = [&]() __attribute__((always_inline)) {
                    if (e1 < n && NGC >= 2) {
                        const uint32_t t_nxt = (xs[e1] & XT) >> 10;
                        uint32_t j = 0;
                        bool miss = false;
                        if constexpr (GC_DM) {
                            if (gcd[t_nxt] != d) { j = t_nxt; miss = true; }
                        } else {
                            if constexpr (NGC > 8 && NGC <= 255) {
                                const uint32_t cand = gidx[(t_nxt ^ (d * 131u)) & 255u];
                                if (cand < NGC && gcd[cand] == d && gct[cand] == t_nxt) j = cand;
                                else while (j < NGC && !(gcd[j] == d && gct[j] == t_nxt)) ++j;
                            } else {
                                while (j < NGC && !(gcd[j] == d && gct[j] == t_nxt)) ++j;
                            }
                            if (j == NGC) {
                                if (gcn == cur_slot) gcn = gcn + 1 == NGC ? 0 : gcn + 1;
                                j = gcn;
                                gcn = gcn + 1 == NGC ? 0 : gcn + 1;
                                miss = true;
                            }
                        }
                        if (miss) {
#ifdef CFD_TRID
                            cfd_set_trid(TID_GC);
                            noc_async_read(dpage(d, t_nxt), gc_base + j * 4096, 4096);
                            cfd_set_trid(0);
#else
                            noc_async_read(dpage(d, t_nxt), gc_base + j * 4096, 4096);
#endif
                            pf_slot = j;
                            pf_t = t_nxt;
                        }
                    }
                };
                const uint32_t cnt = e1 - e;
                if (cnt < 32) {
                    prefetch_nxt();
                    asm volatile("" ::: "memory");
                    cfd_scatter8_tile_wide(cp, xs + e, cnt, out);
                } else {
                    const uint32_t q5 = ((cnt + 2u) * 52429u) >> 18;
                    const uint32_t oP = cnt - q5, oM = oP - q5, oB = oM - q5, oU = oB - q5;
                    S[D_SRC] = reinterpret_cast<uint32_t>(cp);
                    S[D_IX] = reinterpret_cast<uint32_t>(xs + e);
                    S[D_OUT] = reinterpret_cast<uint32_t>(out);
                    S[D_POFF] = 0x80000000u | oP | (q5 << 16);
                    S[D_MOFF] = 0x80000000u | oM | (q5 << 16);
                    S[M_N] = 0xc0000000u | oB | (q5 << 16);
                    S[T_N] = 0xc0000000u | oU | (q5 << 16);
                    asm volatile("" ::: "memory");
                    S[D_PSEQ] = ++pseq;
                    S[D_MSEQ] = ++mseq;
                    S[M_SEQ] = ++bseq;
                    S[T_SEQ] = ++tseq;
                    prefetch_nxt();
                    asm volatile("" ::: "memory");
                    cfd_scatter8_tile_wide(cp, xs + e, oU, out);
                    invalidate_l1_cache();
                    if (!NWAIT_EQ(S + M_DONE, bseq, 21)) return false;
                    if (!NWAIT_EQ(S + T_DONE, tseq, 22)) return false;
                    if (!NWAIT_EQ(S + D_MDONE, mseq, 23)) return false;
                    if (!NWAIT_EQ(S + D_PDONE, pseq, 24)) return false;
                }
                e = e1;
            }
            asm volatile("" ::: "memory");
            return true;
        }
#endif
        patch(d, xs, n, out);
        return true;
        }
#else
        patch(d, xs, n, out);
        return true;
#endif
    };
#endif

    // BRISC zeroes the sync region and loads the tables before it releases `go` (1 = run, 2 = its barrier failed)
    bool run = true;
    {
        const uint32_t s0 = get_timestamp_32b();
        while (*go == 0 && get_timestamp_32b() - s0 < 2 * limit) {
            invalidate_l1_cache();
        }
        if (*go != 1) {
            if (hdr[32] == 0) hdr[32] = 11;
            run = false;
        }
    }
#if defined(CFD_TRID) || defined(CFD_STRID)
    hdr[48] = tdirty;   // BRISC zeroed the header before `go`
#endif
#ifdef CFD_DPT
    // run_mesh --deadpass: whole-pass live-tile bitmap table in arena tile CFD_DPT (deadpass.dp_pack_core)
    const uint32_t* DP = reinterpret_cast<const uint32_t*>(arena + CFD_DPT * 4096);
    const uint32_t dp_hdr = DP[0];
    const uint32_t dp_np = dp_hdr & 0xffff, dp_nw = (dp_hdr >> 16) & 0x7fff, dp_u16 = dp_hdr >> 31;
    const uint32_t dp_ib = 1 + dp_np * dp_nw;
    auto dp_live = [&](uint32_t id, uint32_t t) -> bool {
        const uint32_t k = id - 1;
        const uint32_t pi = dp_u16
            ? ((DP[dp_ib + (k >> 1)] >> ((k & 1) << 4)) & 0xffff)
            : ((DP[dp_ib + (k >> 2)] >> ((k & 3) << 3)) & 0xff);
        return (DP[1 + pi * dp_nw + (t >> 5)] >> (t & 31)) & 1;
    };
#endif
    // per halo slot its plan's senders (ttres/encode.py: plan 0 at tab_halo, a directory below tab_halo if hdir)
    // and its receive buffer's word offset in the halo CB (slots sized per plan; one plan: s * hmax)
    uint32_t hcnt[NH], nsend[NH], hoff[NH];
    const uint32_t* senders[NH];
    for (uint32_t s = 0; s < NH; ++s) {
        hcnt[s] = 0;
        const uint32_t dw = hdir ? T[tab_halo - 1 - s] : 0, q = dw & 0xff;
        hoff[s] = hdir ? dw >> 8 : s * hmax;
        uint32_t p = tab_halo + (q ? T[tab_halo - NH - q] : 0);
        const uint32_t nrecv = T[p++];
        for (uint32_t r = 0; r < nrecv; ++r) p += 3 + T[p + 2];   // one word per lane (encode.py runs())
        nsend[s] = T[p];
        senders[s] = T + p + 1;
    }
    // a part's halo buffer (NONE16: the part reads no halo, the pointer is never read)
    auto hbuf = [&](uint32_t s) -> const uint32_t* { return H + (s < NH ? hoff[s] : 0); };
    uint32_t nops = 0, ngather = 0, nvals = 0, npages = 0;
#ifdef CFD_PROF
    uint64_t cyc[24];   // stored in 16-cycle units (>> 4), as BRISC
    uint32_t cnt[24];   // census: cycles and counts per op, to hdr 96 + op / 112 + op; parts 16.. to 288 / 296
    for (uint32_t i = 0; i < 24; ++i) cyc[i] = cnt[i] = 0;
    uint32_t tprev = get_timestamp_32b();
    // inside STREAM (hdr 96 + 10..12): waiting for a free cb_in slot, read barriers, the patch; parts 16..17: the
    // patch's barrier and residue entries; inside GATHER (parts 18..19): waiting for the halo, the local and halo scatters
#define PSUB(i, x)                                     \
    {                                                  \
        const uint32_t t0_ = get_timestamp_32b();      \
        x;                                             \
        cyc[i] += get_timestamp_32b() - t0_;           \
        ++cnt[i];                                      \
    }
#else
#define PSUB(i, x) x
#endif
#ifdef CFD_TRACE
    volatile tt_l1_ptr uint32_t* tr_ = hdr + 1024 + 4 * (2 * CFD_TRACE + 2);
    uint32_t trn_ = 0;
    const uint32_t trt0_ = get_timestamp_32b();
    tr_[0] = 0;
    tr_[1] = trt0_;
    uint32_t trs_ = 0;
#endif
#if defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
    uint32_t pf_op_pc = 0;
    bool pf_op_dram = false;
    auto peek_prefetch = [&]() {
        if constexpr (NWIN != 0) return;
        if (pf_op_pc) return;
        uint32_t q = pc;
        for (uint32_t step = 0; step < 6; ++step) {
            const uint32_t nw = N[q], nop = nw & 0xff;
            if (nop == N_WAITC || nop == N_WAITB || nop == N_SIGC || nop == N_SIGB) {
                q += 1;
            } else if (nop == N_HALO) {
                q += 3;
            } else if (nop == N_GATHER) {
                const uint32_t np = (nw >> 8) & 0xf;
                const uint32_t ent = T[1 + N[q + 2]];
                const uint32_t q0 = ent & 0xfffff, tm = ent >> 20;
                if ((T[q0] >> 31) == 0) {
                    pf_op_dram = load_tile(q0, 2 * np + 1, 0, 0, tm);
                    pf_op_pc = q + 1;
                }
                return;
            } else if (nop == N_STREAM) {
#ifdef CFD_SPREFETCH
                const uint32_t t0_ = (nw >> 8) & 0xff;
                const uint32_t ne_ = N[q + 1] & 0xffff, tn_ = N[q + 1] >> 16 ? N[q + 1] >> 16 : NT;
                uint32_t pf_ = 0, pp_ = q + 2;
                for (uint32_t e = 0; e < ne_; ++e) {
                    if ((N[pp_ + 1] >> 4) & SM) { pf_ = pp_; break; }
                    pp_ += 2 + 2 * (N[pp_ + 1] & 0xf);
                }
                if (pf_) {
                    uint32_t tf_ = t0_;
#ifdef CFD_DPT
                    const uint32_t dpid_ = nw >> 16;
                    if (dpid_) while (tf_ < tn_ && !dp_live(dpid_, tf_)) ++tf_;
#endif
                    if (tf_ < tn_) {
                        const uint32_t mw = N[pf_ + 1];
                        const uint32_t ent = T[(mw >> 4) & SM];
                        const uint32_t q0 = ent & 0xfffff, tm = ent >> 20;
                        if ((T[q0] >> 31) == 0) {
                            pf_op_dram = load_tile(q0, 2 * (mw & 0xf) + 1, tf_, 0, tm);
                            pf_op_pc = q + 1;
                        }
                    }
                }
#endif
                return;
            } else {
                return;
            }
        }
    };
#endif
    while (run) {
        if constexpr (NWIN != 0) {
            if (pc < wb || pc + NMAX > wb + NWIN) {
                wb = pc & ~255u;
                noc_async_read(t_ncode.get_noc_addr(0, wb * 4), nwl1, NWIN * 4);
                noc_async_read_barrier();
                N = reinterpret_cast<const uint32_t*>(nwl1 - wb * 4);
                ++nrefill;
            }
        }
        asm volatile("" ::: "memory");   // L1 written by the other agents between ops
#if defined(CFD_TRID) || defined(CFD_STRID)
        if (tdead) {
            fail(21);
            break;
        }
#endif
        const uint32_t w = N[pc++];
        const uint32_t op = w & 0xff;
#ifdef CFD_HRUN
        if (hpend && op != N_GATHER) {
            noc_async_read_barrier();
            hpend = false;
        }
#endif
        ++nops;
#ifdef CFD_TRACE
        {
            const uint32_t t_ = get_timestamp_32b();
            TR_REC(pc - 1, op, t_);
        }
#endif
        switch (op) {
            case N_END:
#if defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                if (pf_op_pc) {
                    if (pf_op_dram) {
#ifdef CFD_STRID
                        tbar(TID_TAB);
#else
                        noc_async_read_barrier();
#endif
                    }
                    pf_op_pc = 0;
                }
#endif
                run = false;
                break;
            case N_SIGC:
                if (!NWAIT_CBB(cb_nc, 1, 12)) { run = false; break; }
                cb_reserve_back(cb_nc, 1);
                cb_push_back(cb_nc, 1);
                break;
            case N_WAITC:
#if defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                if (!cb_pages_available_at_front(cb_cn, 1)) peek_prefetch();
#endif
                if (!NWAIT_CBF(cb_cn, 1, 13)) { run = false; break; }
                cb_wait_front(cb_cn, 1);
                cb_pop_front(cb_cn, 1);
                break;
            case N_SIGB:
                if (!NWAIT_CBB(cb_nb, 1, 14)) { run = false; break; }
                cb_reserve_back(cb_nb, 1);
                cb_push_back(cb_nb, 1);
                break;
            case N_WAITB:
#if defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                if (!cb_pages_available_at_front(cb_bn, 1)) peek_prefetch();
#endif
                if (!NWAIT_CBF(cb_bn, 1, 15)) { run = false; break; }
                cb_wait_front(cb_bn, 1);
                cb_pop_front(cb_bn, 1);
                break;
            case N_GATHER: {
                gsync();
                const uint32_t nparts = (w >> 8) & 0xf;
#ifdef CFD_TABSTREAM
                {
                    uint32_t* dst = A + N[pc] * 1024;
                    const uint32_t q0 = T[1 + N[pc + 1]] & 0xfffff, tm = T[1 + N[pc + 1]] >> 20;
                    const uint32_t op_pc_ = pc;
                    const uint32_t* parts = N + pc + 2;
                    pc += 2 + 2 * nparts;
                    ++ngather;
#ifdef CFD_DENSE
                    const bool dn = (T[q0 + 1] >> 31) != 0;   // this core's table of the map is a dense twin: one part
#endif
                    // tile 0's table reads go out before the halo wait, tile t + 1's before tile t is applied
#if !defined(CFD_TRID) && !defined(CFD_DEFER)
                    if (pf_op_pc == op_pc_) {
                        pf_op_pc = 0;
                    } else {
                        if (pf_op_pc) {
                            if (pf_op_dram) {
#ifdef CFD_STRID
                                tbar(TID_TAB);
#else
                                noc_async_read_barrier();
#endif
                            }
                            pf_op_pc = 0;
                        }
                        load_tile(q0, 2 * nparts + 1, 0, 0, tm);
                    }
#else
                    (void)op_pc_;
                    load_tile(q0, 2 * nparts + 1, 0, 0, tm);
#endif
                    // wait on every active halo slot even when this core has nh == 0 for this map:
                    // multi-plan halos alias cb_halo words (Machine.hoff), so an unawaited B_HALO
                    // can land after a later N_HALO credits another slot sharing the same offset
                    for (uint32_t k = 0; k < nparts && run; ++k) {
                        const uint32_t s = parts[2 * k + 1];
                        if (s < NH && nsend[s]) {
                            if (!NWAIT_GE(S + 4 * s, hcnt[s] * nsend[s], 16)) { run = false; break; }
                        }
                    }
                    if (!run) { noc_async_read_barrier(); break; }
                    asm volatile("" ::: "memory");
#ifdef CFD_GTILE
                    // gtile (encode.py): compute waits once per pass of the consumer loop, gt passes; this gather posts
                    // a token after each of its first gt - 1 tiles (the N_SIGC that follows is the last), into a free
                    // slot only, the ones it could not post at the end. Built only with --gtile: 704 B of NCRISC
                    // pushed the BH k4 Small program past the kernel config buffer
                    const uint32_t gt = (w >> 16) & 0xff;
                    uint32_t gowe = gt ? gt - 1 : 0;
#endif
                    const bool pinned_g = (T[q0] >> 31) != 0;
                    for (uint32_t t = 0; t < tm; ++t) {
                        if (!pinned_g) {
#ifdef CFD_STRID
                            tbar(TID_TAB + (t & 1));
#else
                            noc_async_read_barrier();   // tile t's tables (and the last flush of tile t - 1)
#endif
                        }
                        sp = sp_[t & 1], sn = sn_[t & 1];
                        uint32_t* const dt = dst + WT * t;   // CFD_WIDE: entries carry the lane within tile t
#ifdef CFD_DENSE
                        if (dn) {
                            // dense twin (tabstream.py): kick 4 helpers FIRST, issue tile t + 1's table read while they run!
                            const uint32_t* const gs = A + parts[0] * 1024;
                            const uint16_t* const ix = reinterpret_cast<const uint16_t*>(sp[0]);
                            uint32_t* const o = dst + 1024 * t;
#ifdef CFD_DSHARE
                            static_assert(CFD_DN + CFD_DB + CFD_DU + CFD_DM + CFD_DP == 64, "dshare sum");
                            constexpr uint32_t dN = 16 * CFD_DN, dB = 16 * CFD_DB, dU = 16 * CFD_DU, dM = 16 * CFD_DM, dP = 16 * CFD_DP;
#else
#ifdef CFD_BGTS
                            constexpr uint32_t dB = 1024 - 1024 * CFD_BGTS / 8;
#else
                            constexpr uint32_t dB = 0;
#endif
#ifdef CFD_TGTS
                            constexpr uint32_t dU = 1024 * CFD_TGTS / 8 < (1024 - dB) ? 1024 * CFD_TGTS / 8 : 0;
#else
                            constexpr uint32_t dU = 0;
#endif
                            constexpr uint32_t dN = 1024 - dB - dU, dM = 0, dP = 0;
#endif
                            if constexpr (NGC > 0) {
                                const DenseCtx dc_ = dense_tile_kick(gs, ix, o, dN, dB, dU, dM, dP, T[q0 + 1], t + 1 == tm);
                                if (t + 1 < tm) load_tile(q0, 2 * nparts + 1, t + 1, (t + 1) & 1, tm);
                                if (!dense_tile_finish(gs, ix, o, dc_)) { run = false; break; }
                            } else {
                                const DenseCtx dc_ = dense_kick(gs, ix, o, dN, dB, dU, dM, dP, T[q0 + 1], t + 1 == tm);
                                if (t + 1 < tm) load_tile(q0, 2 * nparts + 1, t + 1, (t + 1) & 1, tm);
                                if (!dense_finish(gs, ix, o, dc_)) { run = false; break; }
                            }
                            {
                                const uint32_t* const hs = hbuf(parts[1]);
                                const uint32_t nh = sn[1];
                                uint32_t hN = nh;
#ifdef CFD_BMBOX
                                bool hb = false;
                                if (nh >= 32) {
#if defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && !defined(CFD_WIDE)
                                    if (!scatter5(hs, sp[1], nh, dt)) { run = false; break; }
                                    hN = 0;
#elif defined(CFD_TMBOX)
                                    const uint32_t q3 = nh / 3;
                                    const uint32_t hB = nh - q3;
                                    S[M_JOB] = reinterpret_cast<uint32_t>(hs);
                                    S[M_JOB + 1] = reinterpret_cast<uint32_t>(sp[1] + hB);
                                    S[M_JOB + 2] = nh - hB;
                                    S[M_JOB + 3] = reinterpret_cast<uint32_t>(dt);
                                    S[M_N] = 1;
                                    const uint32_t hU = hB - q3;
                                    S[T_JOB] = reinterpret_cast<uint32_t>(hs);
                                    S[T_JOB + 1] = reinterpret_cast<uint32_t>(sp[1] + hU);
                                    S[T_JOB + 2] = q3;
                                    S[T_JOB + 3] = reinterpret_cast<uint32_t>(dt);
                                    S[T_N] = 1;
                                    hN = hU;
                                    asm volatile("" ::: "memory");
                                    S[M_SEQ] = ++bseq;
                                    S[T_SEQ] = ++tseq;
                                    hb = true;
#else
                                    const uint32_t hB = nh >> 1;
                                    S[M_JOB] = reinterpret_cast<uint32_t>(hs);
                                    S[M_JOB + 1] = reinterpret_cast<uint32_t>(sp[1] + hB);
                                    S[M_JOB + 2] = nh - hB;
                                    S[M_JOB + 3] = reinterpret_cast<uint32_t>(dt);
                                    S[M_N] = 1;
                                    hN = hB;
                                    asm volatile("" ::: "memory");
                                    S[M_SEQ] = ++bseq;
                                    hb = true;
#endif
                                }
#endif
                                scatter(hs, sp[1], hN, dt);
#ifdef CFD_BMBOX
                                if (hb) {
                                    if (!NWAIT_EQ(S + M_DONE, bseq, 21)) { run = false; break; }
#ifdef CFD_TMBOX
                                    if (!NWAIT_EQ(S + T_DONE, tseq, 22)) { run = false; break; }
#endif
#if defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && !defined(CFD_WIDE)
                                    if (!NWAIT_EQ(S + D_MDONE, mseq, 23)) { run = false; break; }
                                    if (!NWAIT_EQ(S + D_PDONE, pseq, 24)) { run = false; break; }
#endif
                                }
#endif
                            }
                            for (uint32_t e = 0; e < sn[2]; ++e) dt[sp[2][e]] = 0;
                        } else
#endif
                        {
                        if (t + 1 < tm) load_tile(q0, 2 * nparts + 1, t + 1, (t + 1) & 1, tm);
#if defined(CFD_BMBOX) && defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && (defined(CFD_DENSE) || defined(CFD_WIDE))
                        for (uint32_t k = 0; k < nparts && run; ++k) {
                            const uint32_t sd = parts[2 * k];
                            if (!patch_s5(sd, sp[2 * k], sn[2 * k], dt)) { run = false; break; }
                            if ((sd >> 28) != 0) flush();
                            const uint32_t* h = hbuf(parts[2 * k + 1]);
                            if (!scatter5(h, sp[2 * k + 1], sn[2 * k + 1], dt)) { run = false; break; }
                        }
                        if (!run) break;
                        for (uint32_t e = 0; e < sn[2 * nparts]; ++e) dt[sp[2 * nparts][e]] = 0;
#else
#ifdef CFD_BGTS
                        // BRISC scatters the upper (8 - CFD_BGTS) / 8 of every L1-source local and every halo section
                        // of this tile (vm_brisc.cpp bsvc, from inside its waits); this core does the rest and the
                        // DRAM-source and zero entries, then waits for its DONE. Disjoint lanes: the same values
                        uint32_t nj = 0, nk[16];
                        for (uint32_t k = 0; k < 2 * nparts; ++k) {
                            const uint32_t n = sn[k];
                            const uint32_t* src = k & 1 ? hbuf(parts[k]) : A + parts[k] * 1024;
                            nk[k] = n;
                            if (n >= 32 && nj < 15 && ((k & 1) || (parts[k] >> 28) == 0)) {
                                const uint32_t h = n * CFD_BGTS / 8;
                                S[M_JOB + 4 * nj] = reinterpret_cast<uint32_t>(src);
                                S[M_JOB + 4 * nj + 1] = reinterpret_cast<uint32_t>(sp[k] + h);
                                S[M_JOB + 4 * nj + 2] = n - h;
                                S[M_JOB + 4 * nj + 3] = reinterpret_cast<uint32_t>(dt);
                                nk[k] = h;
                                ++nj;
                            }
                        }
                        if (nj) {
                            S[M_N] = nj;
                            asm volatile("" ::: "memory");
                            S[M_SEQ] = ++bseq;
                        }
#elif defined(CFD_TGTS)
                        uint32_t nk[16];
                        for (uint32_t k = 0; k < 2 * nparts; ++k) nk[k] = sn[k];
#else
                        const uint32_t* nk = sn;
#endif
#ifdef CFD_TGTS
                        // compute's UNPACK copies the top CFD_TGTS / 8 of each section (of what BRISC left this core),
                        // from inside its waits; disjoint lanes again
                        uint32_t nt = 0;
                        for (uint32_t k = 0; k < 2 * nparts; ++k) {
                            const uint32_t n = sn[k], h = nk[k], d = n * CFD_TGTS / 8;
                            if (n >= 32 && nt < 12 && d && d <= h && ((k & 1) || (parts[k] >> 28) == 0)) {
                                S[T_JOB + 4 * nt] = reinterpret_cast<uint32_t>(k & 1 ? hbuf(parts[k]) : A + parts[k] * 1024);
                                S[T_JOB + 4 * nt + 1] = reinterpret_cast<uint32_t>(sp[k] + h - d);
                                S[T_JOB + 4 * nt + 2] = d;
                                S[T_JOB + 4 * nt + 3] = reinterpret_cast<uint32_t>(dt);
                                nk[k] = h - d;
                                ++nt;
                            }
                        }
                        if (nt) {
                            S[T_N] = nt;
                            asm volatile("" ::: "memory");
                            S[T_SEQ] = ++tseq;
                        }
#endif
                        for (uint32_t k = 0; k < nparts; ++k) {
                            const uint32_t sd = parts[2 * k];
                            patch(sd, sp[2 * k], nk[2 * k], dt);
                            flush();
                            const uint32_t* h = hbuf(parts[2 * k + 1]);
                            scatter(h, sp[2 * k + 1], nk[2 * k + 1], dt);
                        }
                        for (uint32_t e = 0; e < sn[2 * nparts]; ++e) dt[sp[2 * nparts][e]] = 0;
#ifdef CFD_BGTS
                        if (nj && !NWAIT_EQ(S + M_DONE, bseq, 21)) { run = false; break; }
#endif
#ifdef CFD_TGTS
                        if (nt && !NWAIT_EQ(S + T_DONE, tseq, 22)) { run = false; break; }
#endif
#endif
                        }
#ifdef CFD_GTILE
                        if (gowe + t + 1 >= gt && gowe && cb_pages_reservable_at_back(cb_nc, 1)) {
                            cb_reserve_back(cb_nc, 1);
                            cb_push_back(cb_nc, 1);
                            --gowe;
                        }
#endif
                    }
#ifdef CFD_GTILE
                    for (; gowe && run; --gowe) {
                        if (!NWAIT_CBB(cb_nc, 1, 12)) { run = false; break; }
                        cb_reserve_back(cb_nc, 1);
                        cb_push_back(cb_nc, 1);
                    }
#endif
                    nvals += 1;
                    break;
                }
#else
                uint32_t* dst = A + N[pc] * 1024;
                uint32_t q = T[1 + N[pc + 1]];
                const uint32_t* parts = N + pc + 2;   // per part: source descriptor, halo slot
                pc += 2 + 2 * nparts;
                ++ngather;
                const uint32_t mode = (w >> 12) & 0xf;   // gsplit: 1 local entries + zeros, 2 halo entries only
#if defined(CFD_TGTS) && !defined(CFD_WIDE)
                uint32_t nt = 0;
                uint32_t nkeep_t[16];
                if (mode != 2) {
                    uint32_t qscan = q;
                    for (uint32_t k = 0; k < nparts; ++k) {
                        const uint32_t nl = T[qscan], nh = T[qscan + 1];
                        const uint32_t sd = parts[2 * k];
                        nkeep_t[k] = nl;
                        if ((sd >> 28) == 0 && nl >= 16 && nt < 12) {
                            const uint32_t d = nl * CFD_TGTS / 8;
                            if (d) {
                                S[T_JOB + 4 * nt] = reinterpret_cast<uint32_t>(A + sd * 1024);
                                S[T_JOB + 4 * nt + 1] = reinterpret_cast<uint32_t>(T + qscan + 2 + nl - d);
                                S[T_JOB + 4 * nt + 2] = d;
                                S[T_JOB + 4 * nt + 3] = reinterpret_cast<uint32_t>(dst);
                                nkeep_t[k] = nl - d;
                                ++nt;
                            }
                        }
                        qscan += 2 + nl + nh;
                    }
                    if (nt) {
                        S[T_N] = nt;
                        asm volatile("" ::: "memory");
                        S[T_SEQ] = ++tseq;
                    }
                }
#endif
                for (uint32_t k = 0; k < nparts && run; ++k) {
                    const uint32_t nl = T[q], nh = T[q + 1];
                    q += 2;
                    const uint32_t sd = parts[2 * k];
                    if (mode == 2) {
                    } else if ((sd >> 28) == 0) {
#if defined(CFD_TGTS) && !defined(CFD_WIDE)
                        PSUB(19, scatter(A + sd * 1024, T + q, nkeep_t[k], dst));
#else
                        PSUB(19, scatter(A + sd * 1024, T + q, nl, dst));
#endif
                    } else {
                        for (uint32_t e = 0; e < nl; ++e) {
                            const uint32_t x = T[q + e];
                            value(sd, x & XI, reinterpret_cast<volatile uint32_t*>(dst + (x >> XS)));
                        }
                        flush();
                    }
                    q += nl;
                    if (mode == 1) {
                        q += nh;
                    } else {
                        const uint32_t s = parts[2 * k + 1];
                        if (s < NH && nsend[s]) {
                            bool okw;
                            PSUB(18, okw = WAIT_UNTIL(S[4 * s] >= hcnt[s] * nsend[s], 16));
                            if (!okw) { run = false; break; }
                            asm volatile("" ::: "memory");
                        }
                        if (nh) {
                            const uint32_t* h = hbuf(s);
                            PSUB(19, hscatter(h, T + q, nh, dst));
                            q += nh;
                        }
                    }
                    nvals += nl + nh;
                }
#if defined(CFD_TGTS) && !defined(CFD_WIDE)
                if (nt && !WAIT_UNTIL(S[T_DONE] == tseq, 22)) { run = false; break; }
#endif
                if (!run) break;
                const uint32_t nz = T[q++];
                if (mode != 2)
                    for (uint32_t e = 0; e < nz; ++e) dst[T[q + e]] = 0;
#endif
                break;
            }
            case N_STREAM: {
                gsync();
                // entries: src, shift << SS | (map + 1) << 4 | nparts (map + 1 = 0: no patch), then (part src, halo
                // slot) per part
                const uint32_t t0 = (w >> 8) & 0xff;
#ifdef CFD_DPT
                const uint32_t dpid = w >> 16;
#endif
                const uint32_t ne = N[pc] & 0xffff, tn = N[pc] >> 16 ? N[pc] >> 16 : NT;   // tn: pages per entry
                const uint32_t e0 = pc + 1;
                // pe: the last patched entry's word offset. CFD_TABSTREAM without CFD_TRID patches any number of
                // entries per stream (--pseg 3), each from its own tables; the other builds keep one (encode.py)
                uint32_t p = e0, pe = 0, p_first = 0;
                for (uint32_t e = 0; e < ne; ++e) {
                    if ((N[p + 1] >> 4) & SM) {
                        if (!p_first) p_first = p;
                        pe = p;
                    }
                    p += 2 + 2 * (N[p + 1] & 0xf);
                }
                pc = p;
                uint32_t t_first = t0;
#ifdef CFD_DPT
                if (dpid) {
                    while (t_first < tn && !dp_live(dpid, t_first)) ++t_first;
                }
#endif
                // the patched entry: wait for incoming halo arrivals even if all tiles are dead on this core
                // (so the next N_HALO on the same slot cannot credit a new round while the old round is in flight)
                uint32_t np_ = 0, qz = 0, nz = 0;
                uint32_t ql[8], nl[8], qh[8], nh[8], cl[8], ch[8], cz = 0;   // up to 8 gather parts (encode.py)
#ifdef CFD_TABSTREAM
                uint32_t qi = 0, tm = 0;
#if defined(CFD_SPREFETCH) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                uint32_t pbuf = 0;
                bool pflight = false, pflight_dram = false, pre_win = false;
                auto pf_load = [&](uint32_t pp, uint32_t tt, uint32_t b) {
                    const uint32_t mw = N[pp + 1];
                    const uint32_t npk = mw & 0xf;
                    const uint32_t ent = T[(mw >> 4) & SM];
                    pflight_dram = load_tile(ent & 0xfffff, 2 * npk + 1, tt, b, ent >> 20);
                    pflight = true;
                };
                auto next_pat_after = [&](uint32_t tc, uint32_t ec, uint32_t pc_, uint32_t& nt_o, uint32_t& pp_o) -> bool {
                    uint32_t pp = pc_ + 2 + 2 * (N[pc_ + 1] & 0xf);
                    for (uint32_t ee = ec + 1; ee < ne; ++ee, pp += 2 + 2 * (N[pp + 1] & 0xf))
                        if ((N[pp + 1] >> 4) & SM) { nt_o = tc; pp_o = pp; return true; }
                    uint32_t tc1 = tc + 1;   // the next tile the stream visits
#ifdef CFD_DPT
                    if (dpid) while (tc1 < tn && !dp_live(dpid, tc1)) ++tc1;
#endif
                    if (tc1 < tn) { nt_o = tc1; pp_o = p_first; return true; }
                    return false;
                };
                // overlap the first live tile's first patched table read with the halo waits below (as in N_GATHER)
                if (pf_op_pc == e0 - 1) {
                    pflight = true;
                    pflight_dram = pf_op_dram;
                    pf_op_pc = 0;
                } else {
                    if (pf_op_pc) {
                        if (pf_op_dram) {
#ifdef CFD_STRID
                            tbar(TID_TAB);
#else
                            noc_async_read_barrier();
#endif
                        }
                        pf_op_pc = 0;
                    }
                    if (p_first && run && t_first < tn) pf_load(p_first, t_first, 0);
                }
#endif
                for (uint32_t e = 0, pp = e0; e < ne && run; ++e, pp += 2 + 2 * (N[pp + 1] & 0xf)) {
                    if (!((N[pp + 1] >> 4) & SM)) continue;
                    np_ = N[pp + 1] & 0xf;
                    const uint32_t q = T[(N[pp + 1] >> 4) & SM] & 0xfffff;   // T[1 + map]
                    tm = T[(N[pp + 1] >> 4) & SM] >> 20;
                    qi = q;
                    for (uint32_t k = 0; k < np_; ++k) {
                        const uint32_t s = N[pp + 3 + 2 * k];
                        if (s < NH && nsend[s]) {
                            if (!NWAIT_GE(S + 4 * s, hcnt[s] * nsend[s], 16)) { run = false; break; }
                        }
                    }
                }
                (void)pe, (void)p_first, (void)qi, (void)tm, (void)qz, (void)nz, (void)ql, (void)nl, (void)qh, (void)nh, (void)cl, (void)ch, (void)cz;
#ifdef CFD_TRID
                // tile t_first's tables go out now, next live tile's once tile t is patched (two staging buffers)
                if (pe && run && t_first < tn) load_tile(qi, 2 * np_ + 1, t_first, 0, tm);
#endif
#else
                (void)p_first;
                if (pe) {
                    np_ = N[pe + 1] & 0xf;
                    uint32_t q = T[(N[pe + 1] >> 4) & SM];   // T[1 + map]
                    const uint32_t lo0 = t_first * 1024;
                    for (uint32_t k = 0; k < np_; ++k) {
                        nl[k] = T[q];
                        nh[k] = T[q + 1];
                        ql[k] = q + 2;
                        qh[k] = q + 2 + nl[k];
                        q = qh[k] + nh[k];
                        cl[k] = ch[k] = 0;
                        while (cl[k] < nl[k] && (T[ql[k] + cl[k]] >> 16) < lo0) ++cl[k];
                        while (ch[k] < nh[k] && (T[qh[k] + ch[k]] >> 16) < lo0) ++ch[k];
                        const uint32_t s = N[pe + 3 + 2 * k];
                        if (s < NH && nsend[s]) {
                            if (!WAIT_UNTIL(S[4 * s] >= hcnt[s] * nsend[s], 16)) { run = false; break; }
                        }
                    }
                    nz = T[q];
                    qz = q + 1;
                    while (cz < nz && T[qz + cz] < lo0) ++cz;
                }
#endif
                if (!run || t_first >= tn) {
#if defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
#ifdef CFD_STRID
                    if (pflight && pflight_dram) tbar(TID_TAB + pbuf);
#else
                    if (pflight) noc_async_read_barrier();
#endif
#endif
                    break;
                }
                uint32_t pend = 0;
#ifdef CFD_TRID
                // up to RING pages in flight, slot k's reads under id 1 + k: after every issue the slots whose reads
                // landed are pushed in order (retire), a full ring waits for its slots one at a time oldest first, the
                // patched page waits for its own id. A slot is addressed modulo the ring, so the fifo's end is no stop.
                // Pushing does not free a reservation (pages pushed, not popped, still count), so a full ring is drained
                auto retire = [&](bool wait) {
                    while (pend) {
                        const uint32_t id = slot_id(get_write_ptr(cb_in));
                        if (!landed(id)) {
                            if (!wait) return;
                            PSUB(11, tbar(id));
                        }
                        cb_push_back(cb_in, 1);
                        ++npages;
                        --pend;
                    }
                };
#elif defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                // Per-slot TRID (1..RING) + TID_TAB (RING+1..2) + TID_GC (RING+3): zero full barriers in N_STREAM.
                // Ring cursor widx avoids division by PS and wraps across in1 without draining.
                uint32_t widx = 0;
                {
                    const uint32_t wp_ = get_write_ptr(cb_in);
                    while (in0 + widx * PS < wp_) ++widx;
                }
                auto push_one = [&]() __attribute__((always_inline)) {
                    cb_push_back(cb_in, 1);
                    gc_slots &= ~(1u << widx);
                    if (++widx == RING) widx = 0;
                    ++npages;
                    --pend;
                };
                auto retire_nb = [&]() __attribute__((noinline)) {
                    while (pend && landed(1 + widx)) {
                        push_one();
                    }
                };
                auto retire_one = [&]() __attribute__((noinline)) {
                    if (!pend) return;
                    if (!landed(1 + widx)) PSUB(11, tbar(1 + widx));
                    push_one();
                    while (pend && landed(1 + widx)) push_one();
                };
                auto retire_n = [&](uint32_t m_) __attribute__((noinline)) {
                    while (m_--) {
                        if (!landed(1 + widx)) PSUB(11, tbar(1 + widx));
                        push_one();
                    }
                };
#else
                // up to RING pages in flight: reads are issued into reserved slots and pushed together after one
                // barrier, when the ring is full, when compute would otherwise wait, at the fifo's end (a push may land on
                // it but not cross it), at the patched entry and at the end
#if defined(CFD_DEFER) && defined(CFD_TABSTREAM)
                // CFD_DEFER: a patched page whose reads landed is held (oldest reserved slot, not pushed) and patched
                // after the next entry's reads are issued, so its residue work overlaps their DRAM latency
                volatile uint32_t* hpl = nullptr;
                uint32_t hp = 0, hnp = 0;
                auto unhold = [&]() {
                    if (hpl == nullptr) return;
#ifdef CFD_PROF
                    const uint32_t tp_ = get_timestamp_32b();
#endif
                    for (uint32_t k = 0; k < hnp; ++k) {
                        patch(N[hp + 2 + 2 * k], sp[2 * k], sn[2 * k], const_cast<uint32_t*>(hpl));
                        scatter(hbuf(N[hp + 3 + 2 * k]), sp[2 * k + 1], sn[2 * k + 1], const_cast<uint32_t*>(hpl));
                    }
                    for (uint32_t e = 0; e < sn[2 * hnp]; ++e) hpl[sp[2 * hnp][e]] = 0;
                    flush();
                    nvals += 1;
                    cb_push_back(cb_in, 1);
                    ++npages;
                    --pend;
                    hpl = nullptr;
#ifdef CFD_PROF
                    cyc[12] += get_timestamp_32b() - tp_;
                    ++cnt[12];
#endif
                };
#endif
                auto drain = [&]() {
#if defined(CFD_DEFER) && defined(CFD_TABSTREAM)
                    unhold();
#endif
                    if (pend == 0) return;
                    PSUB(11, noc_async_read_barrier());
                    cb_push_back(cb_in, pend);
                    npages += pend;
                    pend = 0;
                };
#endif
#ifdef CFD_TRID
                uint32_t slot = 0;
#endif
                for (uint32_t t = t_first; t < tn && run; ++t) {
#ifdef CFD_DPT
                    if (dpid && !dp_live(dpid, t)) continue;
#endif
#ifdef CFD_TRID
                    uint32_t t_next = t + 1;
#ifdef CFD_DPT
                    if (dpid) {
                        while (t_next < tn && !dp_live(dpid, t_next)) ++t_next;
                    }
#endif
#endif
                    const uint32_t lo = t * 1024, hi = lo + 1024;
                    p = e0;
                    for (uint32_t e = 0; e < ne && run; ++e) {
#if defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                        if (pre_win) {
                            pre_win = false;
#ifdef CFD_STRID
                            retire_nb();
#else
                            if (get_write_ptr(cb_in) + PS == in1) drain();
#endif
                            p += 2 + 2 * (N[p + 1] & 0xf);
                            continue;
                        }
#endif
                        const uint32_t d = N[p];
                        const int32_t sh = static_cast<int32_t>(N[p + 1]) >> SS;
#ifdef CFD_KFOLD
                        if (d >> 26 & 1) {   // a FOLD entry: a page the table codes takes no ring slot and no read
                            const uint32_t i = (d & DV) + t;
                            if (KF[4 + (i >> 4)] >> (2 * (i & 15)) & 3) {
                                p += 2 + 2 * (N[p + 1] & 0xf);
                                continue;
                            }
                        }
#endif
#ifdef CFD_TRID
                        if (pend && !cb_pages_reservable_at_back(cb_in, pend + 1)) retire(true);
#elif defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                        retire_nb();
                        if (pend && !cb_pages_reservable_at_back(cb_in, pend + 1)) retire_one();
#else
                        if (pend && !cb_pages_reservable_at_back(cb_in, pend + 1)) drain();
#endif
                        bool ok = true;
                        PSUB(10, ok = NWAIT_CBB(cb_in, pend + 1, 17));
                        if (!ok) { run = false; break; }
                        cb_reserve_back(cb_in, pend + 1);
#ifdef CFD_TRID
                        uint32_t pg = get_write_ptr(cb_in) + pend * PS;
                        if (pg >= in1) pg -= RING * PS;
                        const uint32_t id = slot_id(pg);
                        noc_async_read_set_trid(id);
                        window(d, t, sh, pg);
                        cfd_set_trid(0);
#elif defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                        uint32_t k_slot = widx + pend;
                        if (k_slot >= RING) k_slot -= RING;
                        const uint32_t pg = in0 + k_slot * PS;
                        const uint32_t id = 1 + k_slot;
#ifdef CFD_DENSE
                        const uint32_t mq_ = (N[p + 1] >> 4) & SM ? T[(N[p + 1] >> 4) & SM] : 0;
                        const bool dn = mq_ && (T[(mq_ & 0xfffff) + 1] >> 31) && t < (mq_ >> 20);
#else
                        constexpr bool dn = false;
                        (void)dn;
#endif
                        if (!dn) {
                            cfd_set_trid(id);
                            if (window(d, t, sh, pg)) gc_slots |= 1u << k_slot;
                            cfd_set_trid(0);
                        }
#else
                        const uint32_t pg = get_write_ptr(cb_in) + pend * PS;
#ifdef CFD_DENSE
                        // a dense twin's tile (header word 1 bit 31, tabstream.py): gathered below, no window read
                        const uint32_t mq_ = (N[p + 1] >> 4) & SM ? T[(N[p + 1] >> 4) & SM] : 0;
                        const bool dn = mq_ && (T[(mq_ & 0xfffff) + 1] >> 31) && t < (mq_ >> 20);
                        if (!dn) window(d, t, sh, pg);
#else
                        constexpr bool dn = false;
                        (void)dn;
                        window(d, t, sh, pg);
#endif
#endif
                        ++pend;
#if defined(CFD_DEFER) && defined(CFD_TABSTREAM)
                        unhold();   // this entry's reads are in flight now
#endif
                        const bool pat = (N[p + 1] >> 4) & SM;
#if defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                        uint32_t pat_off = 0;
#endif
                        if (pat) {
#ifdef CFD_PROF
                            const uint32_t tp_ = get_timestamp_32b();
#endif
#ifdef CFD_TRID
                            // the page's own reads and tile t's tables (prefetched): earlier slots stay in flight
#ifdef CFD_TABSTREAM
                            PSUB(16, tbar(id); tbar(TID_TAB + slot));
                            sp = sp_[slot], sn = sn_[slot];
#else
                            PSUB(16, tbar(id));
#endif
#elif defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                            // Wait ONLY on this page's window (!dn) and its prefetched table (TID_TAB + pbuf);
                            // earlier unpatched slots stay in flight and land behind patch_s5/dense!
                            if (!dn || pflight_dram) {
                                PSUB(16, { if (!dn) tbar(id); if (pflight_dram) tbar(TID_TAB + pbuf); });
                            }
                            pflight = false;
                            pflight_dram = false;
                            const uint32_t cur_b = pbuf;
                            np_ = N[p + 1] & 0xf;
                            sp = sp_[cur_b], sn = sn_[cur_b];
                            pat_off = pend - 1;
                            while (pat_off && landed(1 + widx)) {
                                push_one();
                                --pat_off;
                            }
                            auto do_sprefetch = [&]() __attribute__((always_inline)) {
                                const uint32_t p_nxt = p + 2 + 2 * np_;
                                bool kf_nxt = false;   // the next entry's page is coded (CFD_KFOLD): no read, no slot
#ifdef CFD_KFOLD
                                if (e + 1 < ne && (N[p_nxt] >> 26 & 1)) {
                                    const uint32_t i = (N[p_nxt] & DV) + t;
                                    kf_nxt = KF[4 + (i >> 4)] >> (2 * (i & 15)) & 3;
                                }
#endif
                                if (e + 1 < ne && !kf_nxt && !((N[p_nxt + 1] >> 4) & SM) &&
                                    cb_pages_reservable_at_back(cb_in, pend + 1)) {
                                    cb_reserve_back(cb_in, pend + 1);
                                    uint32_t kn = widx + pend;
                                    if (kn >= RING) kn -= RING;
                                    cfd_set_trid(1 + kn);
                                    window(N[p_nxt], t, static_cast<int32_t>(N[p_nxt + 1]) >> SS, in0 + kn * PS, false);
                                    cfd_set_trid(0);
                                    ++pend;
                                    pre_win = true;
                                }
                                uint32_t nt_pf = 0, pp_pf = 0;
                                if (next_pat_after(t, e, p, nt_pf, pp_pf)) {
                                    pbuf = cur_b ^ 1;
                                    pf_load(pp_pf, nt_pf, pbuf);
                                }
                            };
                            if (!dn) do_sprefetch();
#elif defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                            // earlier unpatched slots + this page's window (if !dn) + prefetched table in sp_[pbuf]
                            if (pend > 1 || !dn || pflight_dram) {
                                PSUB(16, noc_async_read_barrier());
                            }
                            pflight = false;
                            pflight_dram = false;
                            const uint32_t cur_b = pbuf;
                            np_ = N[p + 1] & 0xf;
                            sp = sp_[cur_b], sn = sn_[cur_b];
                            if (pend > 1) {
                                cb_push_back(cb_in, pend - 1);
                                npages += pend - 1;
                                pend = 1;
                            }
                            auto do_sprefetch = [&]() __attribute__((always_inline)) {
                                const uint32_t p_nxt = p + 2 + 2 * np_;
                                bool kf_nxt = false;   // the next entry's page is coded (CFD_KFOLD): no read, no slot
#ifdef CFD_KFOLD
                                if (e + 1 < ne && (N[p_nxt] >> 26 & 1)) {
                                    const uint32_t i = (N[p_nxt] & DV) + t;
                                    kf_nxt = KF[4 + (i >> 4)] >> (2 * (i & 15)) & 3;
                                }
#endif
                                if (e + 1 < ne && !kf_nxt && !((N[p_nxt + 1] >> 4) & SM) && pg + PS < in1 &&
                                    cb_pages_reservable_at_back(cb_in, 2)) {
                                    cb_reserve_back(cb_in, 2);
                                    window(N[p_nxt], t, static_cast<int32_t>(N[p_nxt + 1]) >> SS, pg + PS, false);
                                    pre_win = true;
                                }
                                uint32_t nt_pf = 0, pp_pf = 0;
                                if (next_pat_after(t, e, p, nt_pf, pp_pf)) {
                                    pbuf = cur_b ^ 1;
                                    pf_load(pp_pf, nt_pf, pbuf);
                                }
                            };
                            if (!dn) do_sprefetch();
#else
#ifdef CFD_TABSTREAM
                            np_ = N[p + 1] & 0xf;
                            qi = T[(N[p + 1] >> 4) & SM] & 0xfffff;
                            load_tile(qi, 2 * np_ + 1, t, 0, T[(N[p + 1] >> 4) & SM] >> 20);
                            sp = sp_[0], sn = sn_[0];
#endif
                            PSUB(16, noc_async_read_barrier());
#endif
                            volatile uint32_t* pl =
                                reinterpret_cast<volatile uint32_t*>(pg + ((4 * sh) & (DA - 1))) - (WT ? 0 : lo);   // CFD_WIDE: lanes within the tile
#if defined(CFD_DEFER) && defined(CFD_TABSTREAM)
                            if (pg + PS != in1) {
#ifdef CFD_PROF
                                for (uint32_t k = 0; k <= 2 * np_; ++k) cyc[17] += sn[k];
                                cyc[12] += get_timestamp_32b() - tp_;
#endif
                                // the earlier slots landed with this page: push them, keep this one reserved
                                if (pend > 1) {
                                    cb_push_back(cb_in, pend - 1);
                                    npages += pend - 1;
                                    pend = 1;
                                }
                                hpl = pl, hp = p, hnp = np_;
                                p += 2 + 2 * (N[p + 1] & 0xf);
                                continue;
                            }
#endif
#ifdef CFD_TABSTREAM
#ifdef CFD_PROF
                            for (uint32_t k = 0; k <= 2 * np_; ++k) cyc[17] += sn[k];
#endif
#ifdef CFD_DENSE
                            uint32_t* const pd = const_cast<uint32_t*>(pl) + lo;   // the page's lane 0
#endif
#ifdef CFD_BPATCH
                            // BRISC scatters the upper (8 - CFD_BPATCH) / 8 of every L1-source local section (vm_brisc.cpp
                            // bsvc); this core does the rest, then waits for its DONE before the page is pushed
                            uint32_t nj = 0, nkeep[8], hkeep[8];
#ifdef CFD_TPAT
                            // compute's UNPACK is a third thread on the page: it takes CFD_TPAT / 8 of every share BRISC
                            // gets a part of, out of what is left to this core (the T mailbox of CFD_TGTS; UNPACK waits for
                            // this very page in TWAIT(cb_in) and copies from inside that wait, vm_compute.cpp tsvc)
                            uint32_t nt = 0;
#endif
#if defined(CFD_BMBOX) && defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && ((defined(CFD_DENSE) && defined(CFD_PSHARE) && (CFD_PM > 0) && (CFD_PP > 0) && !defined(CFD_WIDE)) || defined(CFD_WIDE))
                            constexpr bool use_s5_stream = true;
#else
                            constexpr bool use_s5_stream = false;
#endif
                            if constexpr (!use_s5_stream) {
                            for (uint32_t k = 0; k < np_ && !dn; ++k) {
                                const uint32_t sd = N[p + 2 + 2 * k], n = sn[2 * k], nh = sn[2 * k + 1];
                                nkeep[k] = n;
                                hkeep[k] = nh;
                                if ((sd >> 28) == 0 && n >= 32 && nj < 15) {
                                    const uint32_t h = n * CFD_BPATCH / 8;
                                    S[M_JOB + 4 * nj] = reinterpret_cast<uint32_t>(A + sd * 1024);
                                    S[M_JOB + 4 * nj + 1] = reinterpret_cast<uint32_t>(sp[2 * k] + h);
                                    S[M_JOB + 4 * nj + 2] = n - h;
                                    S[M_JOB + 4 * nj + 3] = reinterpret_cast<uint32_t>(pl);
                                    nkeep[k] = h;
                                    ++nj;
#ifdef CFD_TPAT
                                    const uint32_t ut = n * CFD_TPAT / 8;
                                    if (ut && ut < h) {   // entries [h - ut, h); at most np_ <= 8 jobs, the mailbox holds 13
                                        S[T_JOB + 4 * nt] = reinterpret_cast<uint32_t>(A + sd * 1024);
                                        S[T_JOB + 4 * nt + 1] = reinterpret_cast<uint32_t>(sp[2 * k] + h - ut);
                                        S[T_JOB + 4 * nt + 2] = ut;
                                        S[T_JOB + 4 * nt + 3] = reinterpret_cast<uint32_t>(pl);
                                        nkeep[k] = h - ut;
                                        ++nt;
                                    }
#endif
                                }
                                if (nh >= 32 && nj < 15) {
                                    const uint32_t hh = nh * CFD_BPATCH / 8;
                                    S[M_JOB + 4 * nj] = reinterpret_cast<uint32_t>(hbuf(N[p + 3 + 2 * k]));
                                    S[M_JOB + 4 * nj + 1] = reinterpret_cast<uint32_t>(sp[2 * k + 1] + hh);
                                    S[M_JOB + 4 * nj + 2] = nh - hh;
                                    S[M_JOB + 4 * nj + 3] = reinterpret_cast<uint32_t>(pl);
                                    hkeep[k] = hh;
                                    ++nj;
                                }
                            }
                            if (nj) {
                                S[M_N] = nj;
                                asm volatile("" ::: "memory");
                                S[M_SEQ] = ++bseq;
                            }
#ifdef CFD_TPAT
                            if (nt) {
                                S[T_N] = nt;
                                asm volatile("" ::: "memory");
                                S[T_SEQ] = ++tseq;
                            }
#endif
                            }
#endif
                            for (uint32_t k = 0; k < np_; ++k) {
                                const uint32_t sd = N[p + 2 + 2 * k];
#ifdef CFD_PROF
                                // parts 20..23: local L1-source, local DRAM-source, halo, zero entries (cycles, entries)
                                uint32_t t0_ = get_timestamp_32b();
                                const uint32_t kk_ = (sd >> 28) == 0 ? 20 : 21;
#endif
#ifdef CFD_DENSE
                                if (dn) {
#ifdef CFD_PSHARE
                                    static_assert(CFD_PN + CFD_PB + CFD_PU + CFD_PM + CFD_PP == 64, "pshare sum");
                                    constexpr uint32_t pN = 16 * CFD_PN, pB = 16 * CFD_PB, pU = 16 * CFD_PU, pM = 16 * CFD_PM, pP = 16 * CFD_PP;
#else
#ifdef CFD_BPATCH
                                    constexpr uint32_t pB = 1024 - 1024 * CFD_BPATCH / 8;
#else
                                    constexpr uint32_t pB = 0;
#endif
#if defined(CFD_BPATCH) && defined(CFD_TPAT)
                                    constexpr uint32_t pU = 1024 * CFD_TPAT / 8 < (1024 - pB) ? 1024 * CFD_TPAT / 8 : 0;
#else
                                    constexpr uint32_t pU = 0;
#endif
                                    constexpr uint32_t pN = 1024 - pB - pU, pM = 0, pP = 0;
#endif
                                    const uint32_t* const gs_ = A + sd * 1024;
                                    const uint16_t* const ix_ = reinterpret_cast<const uint16_t*>(sp[0]);
                                    if constexpr (NGC > 0) {
                                        const DenseCtx dc_ = dense_tile_kick(gs_, ix_, pd, pN, pB, pU, pM, pP, T[qi + 1], t + 1 == tm);
#if defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                                        do_sprefetch();
#endif
                                        if (!dense_tile_finish(gs_, ix_, pd, dc_)) {
                                            run = false;
                                            break;
                                        }
                                    } else {
                                        const DenseCtx dc_ = dense_kick(gs_, ix_, pd, pN, pB, pU, pM, pP, T[qi + 1], t + 1 == tm);
#if defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_TRID) && !defined(CFD_DEFER)
                                        do_sprefetch();
#endif
                                        if (!dense_finish(gs_, ix_, pd, dc_)) {
                                            run = false;
                                            break;
                                        }
                                    }
                                } else
#endif
#if defined(CFD_BMBOX) && defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && ((defined(CFD_DENSE) && defined(CFD_PSHARE) && (CFD_PM > 0) && (CFD_PP > 0) && !defined(CFD_WIDE)) || defined(CFD_WIDE))
                                if (!patch_s5(sd, sp[2 * k], sn[2 * k], const_cast<uint32_t*>(pl))) { run = false; break; }
#elif defined(CFD_BPATCH)
                                patch(sd, sp[2 * k], nkeep[k], const_cast<uint32_t*>(pl));
#else
                                patch(sd, sp[2 * k], sn[2 * k], const_cast<uint32_t*>(pl));
#endif
#ifdef CFD_PROF
                                uint32_t t1_ = get_timestamp_32b();
                                cyc[kk_] += t1_ - t0_, cnt[kk_] += sn[2 * k];
#endif
                                const uint32_t* h = hbuf(N[p + 3 + 2 * k]);
#ifdef CFD_BPATCH
                                if (dn) {
                                    const uint32_t nh = sn[2 * k + 1];
                                    if (nh >= 32) {
#if defined(CFD_TMBOX) && defined(CFD_PSHARE) && (CFD_PM > 0) && (CFD_PP > 0) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && !defined(CFD_WIDE)
                                        if (!scatter5(h, sp[2 * k + 1], nh, const_cast<uint32_t*>(pl))) { run = false; break; }
#elif defined(CFD_TMBOX) && defined(CFD_PSHARE)
                                        const uint32_t q3 = nh / 3;
                                        const uint32_t hB = nh - q3;
                                        S[M_JOB] = reinterpret_cast<uint32_t>(h);
                                        S[M_JOB + 1] = reinterpret_cast<uint32_t>(sp[2 * k + 1] + hB);
                                        S[M_JOB + 2] = nh - hB;
                                        S[M_JOB + 3] = reinterpret_cast<uint32_t>(pl);
                                        S[M_N] = 1;
                                        const uint32_t hU = hB - q3;
                                        S[T_JOB] = reinterpret_cast<uint32_t>(h);
                                        S[T_JOB + 1] = reinterpret_cast<uint32_t>(sp[2 * k + 1] + hU);
                                        S[T_JOB + 2] = q3;
                                        S[T_JOB + 3] = reinterpret_cast<uint32_t>(pl);
                                        S[T_N] = 1;
                                        asm volatile("" ::: "memory");
                                        S[M_SEQ] = ++bseq;
                                        S[T_SEQ] = ++tseq;
                                        scatter(h, sp[2 * k + 1], hU, const_cast<uint32_t*>(pl));
                                        if (!WAIT_UNTIL(S[M_DONE] == bseq, 21)) { run = false; break; }
                                        if (!WAIT_UNTIL(S[T_DONE] == tseq, 22)) { run = false; break; }
#else
                                        const uint32_t hh = nh * CFD_BPATCH / 8;
                                        S[M_JOB] = reinterpret_cast<uint32_t>(h);
                                        S[M_JOB + 1] = reinterpret_cast<uint32_t>(sp[2 * k + 1] + hh);
                                        S[M_JOB + 2] = nh - hh;
                                        S[M_JOB + 3] = reinterpret_cast<uint32_t>(pl);
                                        S[M_N] = 1;
                                        asm volatile("" ::: "memory");
                                        S[M_SEQ] = ++bseq;
                                        scatter(h, sp[2 * k + 1], hh, const_cast<uint32_t*>(pl));
                                        if (!WAIT_UNTIL(S[M_DONE] == bseq, 21)) { run = false; break; }
#endif
                                    } else {
                                        scatter(h, sp[2 * k + 1], nh, const_cast<uint32_t*>(pl));
                                    }
                                } else {
#if defined(CFD_BMBOX) && defined(CFD_TMBOX) && defined(CFD_DMP_M) && defined(CFD_DMP_P) && ((defined(CFD_DENSE) && defined(CFD_PSHARE) && (CFD_PM > 0) && (CFD_PP > 0) && !defined(CFD_WIDE)) || defined(CFD_WIDE))
                                    if (!scatter5(h, sp[2 * k + 1], sn[2 * k + 1], const_cast<uint32_t*>(pl))) { run = false; break; }
#else
                                    scatter(h, sp[2 * k + 1], hkeep[k], const_cast<uint32_t*>(pl));
#endif
                                }
#else
                                scatter(h, sp[2 * k + 1], sn[2 * k + 1], const_cast<uint32_t*>(pl));
#endif
#ifdef CFD_PROF
                                cyc[22] += get_timestamp_32b() - t1_, cnt[22] += sn[2 * k + 1];
#endif
                            }
#if defined(CFD_DENSE) || (defined(CFD_WIDE) && defined(CFD_DMP))
                            if (!run) break;   // the scatter5 / dense wait failed
#endif
#ifdef CFD_PROF
                            const uint32_t tz_ = get_timestamp_32b();
#endif
                            for (uint32_t e = 0; e < sn[2 * np_]; ++e) pl[sp[2 * np_][e]] = 0;
#ifdef CFD_PROF
                            cyc[23] += get_timestamp_32b() - tz_, cnt[23] += sn[2 * np_];
#endif
#ifdef CFD_BPATCH
                            if constexpr (!use_s5_stream) {
                            if (nj) {
                                bool okb = true;
                                PSUB(18, okb = NWAIT_EQ(S + M_DONE, bseq, 21));   // part 18 (GATHER halo wait, 0 in STREAM runs)
                                if (!okb) { run = false; break; }
                            }
#ifdef CFD_TPAT
                            if (nt) {
                                bool okt = true;
                                PSUB(18, okt = NWAIT_EQ(S + T_DONE, tseq, 22));
                                if (!okt) { run = false; break; }
                            }
#endif
                            }
#endif
#ifdef CFD_TRID
                            if (t_next < tn) load_tile(qi, 2 * np_ + 1, t_next, slot ^ 1, tm);
                            slot ^= 1;
#endif
#else
                            for (uint32_t k = 0; k < np_; ++k) {
                                const uint32_t sd = N[p + 2 + 2 * k];
                                for (; cl[k] < nl[k]; ++cl[k]) {
                                    const uint32_t x = T[ql[k] + cl[k]];
                                    if ((x >> 16) >= hi) break;
                                    value(sd, x & 0xffff, pl + (x >> 16));
                                }
                                const uint32_t* h = hbuf(N[p + 3 + 2 * k]);
                                for (; ch[k] < nh[k]; ++ch[k]) {
                                    const uint32_t x = T[qh[k] + ch[k]];
                                    if ((x >> 16) >= hi) break;
                                    pl[x >> 16] = h[x & 0xffff];
                                }
                            }
                            for (; cz < nz && T[qz + cz] < hi; ++cz) pl[T[qz + cz]] = 0;
#endif
                            flush();
                            nvals += 1;
#ifdef CFD_PROF
                            cyc[12] += get_timestamp_32b() - tp_;
                            ++cnt[12];
#endif
                        }
#ifdef CFD_TRID
                        retire(false);
#elif defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                        if (pat) {
                            retire_n(pat_off);
                            push_one();
                            retire_nb();
                        } else {
                            retire_nb();
                        }
#elif defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                        if (pat) {
                            cb_push_back(cb_in, 1);
                            ++npages;
                            pend = pre_win ? 1 : 0;
                        } else if (pg + PS == in1 || (RING >= 6 && pend >= (RING >> 1))) {
                            drain();
                        }
#else
                        if (pat || pg + PS == in1) drain();
#endif
                        p += 2 + 2 * (N[p + 1] & 0xf);
                    }
                }
#ifdef CFD_TRID
                if (run) retire(true);
#elif defined(CFD_STRID) && defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                if (run) {
                    retire_n(pend);
                    if (pflight && pflight_dram) tbar(TID_TAB + pbuf);
                } else if (pflight || pend) {
                    noc_async_read_barrier();
                }
#else
                if (run) drain();
#if defined(CFD_SPREFETCH) && defined(CFD_TABSTREAM) && !defined(CFD_DEFER)
                if (!run && (pflight || pend)) noc_async_read_barrier();
#endif
#endif
                break;
            }
            case N_HALO: {
                const uint32_t s = N[pc], tile = N[pc + 1];
                pc += 2;
                ++hcnt[s];
                for (uint32_t j = 0; j < nsend[s]; ++j) {
                    const uint32_t sj = senders[s][j];
                    const uint32_t xy = get_xy(sj & 0x7fff);
#ifdef CFD_MESH
                    // a sender on another chip: credit the gateway that relays it (cons[s], vm_brisc.cpp)
                    const uint32_t at = sj & 0x8000 ? CFD_CONS : 512;
#else
                    constexpr uint32_t at = 512;
#endif
                    noc_semaphore_inc(get_noc_addr(xy & 0xffff, xy >> 16, sync + at + 16 * s), 1);
                }
#ifdef CFD_HSPLIT
                // hsplit: the receivers from hsplit_at() on are ours (L1 sources only; BRISC keeps DRAM-sourced halos):
                // copy into the stage after BRISC's part, write, then signal those receivers
                const uint32_t nrecv = T[tab_halo];   // plan 0 only: hsplit builds have one plan (Machine asserts it)
                if (nrecv && (tile >> 28) == 0) {
                    if (!NWAIT_GE(S + (512 + 16 * s) / 4, hcnt[s] * nrecv, 30)) { run = false; break; }
                    const uint32_t* x = A + tile * 1024;
                    const uint32_t stage = get_write_ptr(CFD_HSPLIT);
                    uint32_t* ST = reinterpret_cast<uint32_t*>(stage);
                    const uint32_t h = hsplit_at(T + tab_halo);
                    // stage words 2048.. (BRISC's halo part starts at 0, its reductions use words < 3 P and >= 4088)
                    uint32_t p = tab_halo + 1, so = 2048;
                    bool fits = true;
                    for (uint32_t r = 0; r < nrecv; ++r) {
                        const uint32_t rc = T[p], off = T[p + 1], n = T[p + 2];
                        p += 3;
                        const uint32_t dw = hoff[s] + off;
                        so = ((so + 3) & ~3u) + (dw & 3);
                        if (so + n > 4088) fits = false;
                        if (r >= h && fits) {
                            const uint32_t* ix = T + p;
                            uint32_t* sd = ST + so;
                            uint32_t q = 0;
                            for (; q + 4 <= n; q += 4) {
                                const uint32_t v0 = x[ix[q] & HI], v1 = x[ix[q + 1] & HI], v2 = x[ix[q + 2] & HI], v3 = x[ix[q + 3] & HI];
                                sd[q] = v0;
                                sd[q + 1] = v1;
                                sd[q + 2] = v2;
                                sd[q + 3] = v3;
                            }
                            for (; q < n; ++q) sd[q] = x[ix[q] & HI];
                            asm volatile("" ::: "memory");
                            const uint32_t xy = get_common_arg_val<uint32_t>(xy0 + rc);
                            noc_async_write(stage + so * 4, get_noc_addr(xy & 0xffff, xy >> 16, get_write_ptr(cb_halo) + dw * 4), n * 4);
                        }
                        p += n;
                        so += n;
                    }
                    if (!fits) {   // the halo outgrew the stage's second half
                        fail(32);
                        run = false;
                        break;
                    }
                    if (!WAIT_UNTIL(ncrisc_noc_nonposted_writes_flushed(noc_index), 31)) { run = false; break; }
                    p = tab_halo + 1;
                    for (uint32_t r = 0; r < nrecv; ++r) {
                        const uint32_t rc = T[p], n = T[p + 2];
                        p += 3 + n;
                        if (r < h) continue;
                        const uint32_t xy = get_common_arg_val<uint32_t>(xy0 + rc);
                        noc_semaphore_inc(get_noc_addr(xy & 0xffff, xy >> 16, sync + 16 * s), 1);
                    }
                }
#else
                (void)tile;
#endif
                break;
            }
            case N_CODE: {
                const uint32_t chi = N[pc], want = N[pc + 1];
                pc += 2;
                while (run && ccur < want) {
                    invalidate_l1_cache();
                    uint32_t avail = CR - (cpushed - S[W_CREL]);
                    if (avail == 0 || !cb_pages_reservable_at_back(cb_ccode, 1)) {
                        if (ccur >= chi) break;
                        if (!WAIT_UNTIL(cpushed - S[W_CREL] < CR && cb_pages_reservable_at_back(cb_ccode, 1), 20)) {
                            run = false;
                            break;
                        }
                        avail = CR - (cpushed - S[W_CREL]);
                    }
                    const uint32_t wp = get_write_ptr(cb_ccode);
                    uint32_t k = want - ccur;
                    if (k > avail) k = avail;
                    const uint32_t to_end = (ccode1 - wp) >> 10;
                    if (k > to_end) k = to_end;
                    if (k > 16u) k = 16u;
                    while (k > 1u && !cb_pages_reservable_at_back(cb_ccode, k)) --k;
                    cb_reserve_back(cb_ccode, k);
                    noc_async_read_one_packet(t_code.get_noc_addr(0, ccur * 1024), wp, k * 1024);
                    noc_async_read_barrier();
                    cb_push_back(cb_ccode, k);
                    ccur += k;
                    cpushed += k;
                }
                break;
            }
            case N_CODEAT: ccur = N[pc++]; break;
            case N_JMP: pc = N[pc]; break;
            case N_BRT: {
                const uint32_t v = reinterpret_cast<volatile uint32_t*>(A)[N[pc] * 1024], target = N[pc + 1];
                pc += 2;
                if (((v & 0x7fffffffu) != 0) != ((w >> 8) & 1)) pc = target;   // bit 8: taken on a zero flag
                break;
            }
            default:
                hdr[21] = 0xBAD00000u | op;
                fail(19);
                run = false;
                break;
        }
#ifdef CFD_PROF
        {
            const uint32_t t = get_timestamp_32b();
            cyc[op & 15] += t - tprev;
            ++cnt[op & 15];
            tprev = t;
        }
#endif
    }
#ifdef CFD_PROF
    for (uint32_t i = 0; i < 16; ++i) {
        hdr[96 + i] = static_cast<uint32_t>(cyc[i] >> 4);
        hdr[112 + i] = cnt[i];
    }
    for (uint32_t i = 0; i < 8; ++i) {
        hdr[288 + i] = static_cast<uint32_t>(cyc[16 + i] >> 4);
        hdr[296 + i] = cnt[16 + i];
    }
#endif
    // drain until BRISC reports compute done: feed compute's and BRISC's waits, swallow their signals
    if (S[W_ABORT] || hdr[32]) {
        cfd_nabort_drain(S, limit, cb_cn, cb_nc, cb_bn, cb_nb, cb_in, cb_ccode, CR);
    }
    {
        const uint32_t s_ = get_timestamp_32b();
        while (!ncrisc_noc_nonposted_atomics_flushed(noc_index) && get_timestamp_32b() - s_ < limit) {
        }
    }
    hdr[22] = nops;
    hdr[23] = ngather;
    hdr[24] = nvals;
    hdr[25] = pc;
    hdr[26] = npages;
    hdr[27] = nrefill;
    hdr[28] = gmiss;
    S[W_NDONE] = 1;
}

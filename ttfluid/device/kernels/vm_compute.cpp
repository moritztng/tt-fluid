// Resident VM, compute side (the three TRISCs). BRISC loads the encoded compute stream into cb_code and the arena
// into cb_v; UNPACK takes the stream's address with get_tile_address (mailboxed to MATH and PACK) and all three
// threads decode the same stream, each doing its own part of every op. Opcodes and word format: ttres/encode.py.
//
// Cross-agent order goes through one-page token CBs: a signal is a push on PACK (after the block's packs have
// landed, llk_push_to_brisc stalls on the packer), a wait is a pop on UNPACK. TOK orders PACK before UNPACK inside
// compute (a packed tile is read back). Values that steer control flow (RVF, BRT) come from read_tile_value, read on
// UNPACK and mailboxed, so the three threads always agree. Each branch also reads the sync region's ABORT word
// the same way and stops if a data mover gave up (they then feed every token compute still waits for).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/eltwise_unary/fill.h"
#if !defined(ARCH_BLACKHOLE) || defined(CFD_STOCK_SFPU)
#include "api/compute/eltwise_unary/addcmul.h"
#endif
#if defined(CFD_TGTS) || defined(CFD_DU) || defined(CFD_PU)
#define CFD_TMBOX 1
#endif
#if defined(CFD_TMBOX) && defined(TRISC_UNPACK)
#include "vm_gather.h"
#elif (defined(CFD_DENSE) || defined(CFD_WIDE)) && ((defined(CFD_DMP_M) && defined(TRISC_MATH)) || (defined(CFD_DMP_P) && defined(TRISC_PACK)))
#include "vm_gather.h"
#endif

#if defined(CFD_OS) && (CFD_OS >= 2 || (CFD_OS == 1 && (defined(TRISC_MATH) || defined(TRISC_UNPACK))))   // run_mesh --os 1: MATH+UNPACK cold paths -Os so NCRISC+PACK stay -O3 and fit 70656 B; --os 2 adds PACK; --os 3 adds NCRISC
#pragma GCC optimize("Os")
#endif

#if defined(CFD_TMBOX) && defined(TRISC_UNPACK)
// Out-of-line UNPACK gather helper at -O3: TWAIT only checks the sequence word inline.
static __attribute__((noinline, optimize("O3"))) void cfd_tsvc_run(volatile uint32_t* mb, uint32_t q) {
    const uint32_t nj = mb[8];
#if (defined(CFD_DENSE) || defined(CFD_WIDE)) && defined(CFD_DMP)
    if (nj >> 31) {
        const volatile uint32_t* dmb = mb - 16;
        const uint32_t off = nj & 0xffffu, len = (nj >> 16) & 0x3fffu;
#ifndef CFD_WIDE
        if (nj & 0x40000000u)
            cfd_scatter8(reinterpret_cast<const uint32_t*>(dmb[0]),
                         reinterpret_cast<const uint32_t*>(dmb[1]) + off,
                         len,
                         reinterpret_cast<uint32_t*>(dmb[2]));
        else
            cfd_gather16(reinterpret_cast<const uint32_t*>(dmb[0]),
                         reinterpret_cast<const uint16_t*>(dmb[1]) + off,
                         len,
                         reinterpret_cast<uint32_t*>(dmb[2]) + off);
#else
        if (nj & 0x40000000u)
            cfd_scatter8_tile_wide(reinterpret_cast<const uint32_t*>(dmb[0]),
                                   reinterpret_cast<const uint32_t*>(dmb[1]) + off,
                                   len,
                                   reinterpret_cast<uint32_t*>(dmb[2]));
        else
            cfd_scatter8_wide(reinterpret_cast<const uint32_t*>(dmb[0]),
                              reinterpret_cast<const uint32_t*>(dmb[1]) + off,
                              len,
                              reinterpret_cast<uint32_t*>(dmb[2]));
#endif
        asm volatile("" ::: "memory");
        mb[4] = q;
        return;
    }
#endif
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(mb[12 + 4 * j]);
        const uint32_t* xs = reinterpret_cast<const uint32_t*>(mb[12 + 4 * j + 1]);
        const uint32_t n = mb[12 + 4 * j + 2];
        uint32_t* out = reinterpret_cast<uint32_t*>(mb[12 + 4 * j + 3]);
#ifdef CFD_DENSE
        if (n >> 31) {   // lanes of a dense gather tile (vm_ncrisc.cpp): out[e] = src[ix[e]]
            cfd_gather16(src, reinterpret_cast<const uint16_t*>(xs), n & 0x7fffffffu, out);
            continue;
        }
#endif
#ifndef CFD_WIDE
        cfd_scatter8(src, xs, n, out);
#else
        cfd_scatter8_wide(src, xs, n, out);
#endif
    }
    asm volatile("" ::: "memory");
    mb[4] = q;
}
#endif

#if (defined(CFD_DENSE) || defined(CFD_WIDE)) && ((defined(CFD_DMP_M) && defined(TRISC_MATH)) || (defined(CFD_DMP_P) && defined(TRISC_PACK)))
// DMB helper for MATH (trisc1) and PACK (trisc2) on the 64-B mailbox below TMB.
static __attribute__((noinline, optimize("O3"))) void cfd_dsvc_run(
    volatile uint32_t* dmb, uint32_t off_idx, uint32_t done_idx, uint32_t q) {
    const uint32_t spec = dmb[off_idx];
    const uint32_t len = (spec >> 16) & 0x7fffu;
    if (len) {
        const uint32_t off = spec & 0xffffu;
#ifndef CFD_WIDE
        if (spec >> 31)
            cfd_scatter8(reinterpret_cast<const uint32_t*>(dmb[0]),
                         reinterpret_cast<const uint32_t*>(dmb[1]) + off,
                         len,
                         reinterpret_cast<uint32_t*>(dmb[2]));
        else
            cfd_gather16(reinterpret_cast<const uint32_t*>(dmb[0]),
                         reinterpret_cast<const uint16_t*>(dmb[1]) + off,
                         len,
                         reinterpret_cast<uint32_t*>(dmb[2]) + off);
#else
        if (spec >> 31)
            cfd_scatter8_tile_wide(reinterpret_cast<const uint32_t*>(dmb[0]),
                                   reinterpret_cast<const uint32_t*>(dmb[1]) + off,
                                   len,
                                   reinterpret_cast<uint32_t*>(dmb[2]));
        else
            cfd_scatter8_wide(reinterpret_cast<const uint32_t*>(dmb[0]),
                              reinterpret_cast<const uint32_t*>(dmb[1]) + off,
                              len,
                              reinterpret_cast<uint32_t*>(dmb[2]));
#endif
    }
    asm volatile("" ::: "memory");
    dmb[done_idx] = q;
}
#endif

// Out-of-line slow-path wait loops at -Os (callers check the fast path inline; gather/scatter helpers stay -O3) so TRISC0/1/2 stay small.
#if defined(CFD_TMBOX) && defined(TRISC_UNPACK)
static __attribute__((noinline, optimize("Os"))) void cfd_twait(
    volatile uint32_t* sw, uint32_t& tseen, volatile uint32_t* rec_ptr, uint16_t acked) {
    constexpr uint32_t TMB = CFD_SYNCB / 4 - 128;
    while (static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(rec_ptr)) - acked) == 0 && !sw[1004]) {
        const uint32_t q = sw[TMB];
        if (q != tseen) {
            cfd_tsvc_run(sw + TMB, q);
            tseen = q;
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void cfd_uwait_ctx(
    volatile uint32_t* sw, uint32_t& tseen) {
    constexpr uint32_t TMB = CFD_SYNCB / 4 - 128;
    while (semaphore_read(semaphore::UNPACK_SYNC) >= 2u && !sw[1004]) {
        const uint32_t q = sw[TMB];
        if (q != tseen) {
            cfd_tsvc_run(sw + TMB, q);
            tseen = q;
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void cfd_uwait_tok(
    volatile uint32_t* sw, uint32_t& tseen) {
    constexpr uint32_t TMB = CFD_SYNCB / 4 - 128;
    while (semaphore_read(semaphore::UNPACK_MATH_DONE) == 0 && !sw[1004]) {
        const uint32_t q = sw[TMB];
        if (q != tseen) {
            cfd_tsvc_run(sw + TMB, q);
            tseen = q;
        }
    }
}
#endif

#if defined(CFD_DMP) && defined(CFD_DMP_M) && defined(TRISC_MATH)
static __attribute__((noinline, optimize("Os"))) void cfd_mwait_u(
    volatile uint32_t* sw, uint32_t sync_off, uint32_t usync, uint32_t& mseen) {
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    while (static_cast<int32_t>(sw[DMB + sync_off] - usync) < 0 && !sw[1004]) {
        const uint32_t q = sw[DMB + 4];
        if (q != mseen) {
            cfd_dsvc_run(sw + DMB, 5, 6, q);
            mseen = q;
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void cfd_mwait_dest(
    volatile uint32_t* sw, uint32_t& mseen) {
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    constexpr uint32_t dmax = (DST_SYNC_MODE == ckernel::DstSync::SyncHalf) ? 2u : 1u;
    while (semaphore_read(semaphore::MATH_PACK) >= dmax && !sw[1004]) {
        const uint32_t q = sw[DMB + 4];
        if (q != mseen) {
            cfd_dsvc_run(sw + DMB, 5, 6, q);
            mseen = q;
        }
    }
}
#endif

#if defined(CFD_DMP) && defined(CFD_DMP_P) && defined(TRISC_PACK)
static __attribute__((noinline, optimize("Os"))) void cfd_pwait_u(
    volatile uint32_t* sw, uint32_t sync_off, uint32_t usync, uint32_t& pseen) {
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    while (static_cast<int32_t>(sw[DMB + sync_off] - usync) < 0 && !sw[1004]) {
        const uint32_t q = sw[DMB + 8];
        if (q != pseen) {
            cfd_dsvc_run(sw + DMB, 9, 10, q);
            pseen = q;
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void cfd_pwait(
    volatile uint32_t* sw, uint32_t& pseen, volatile uint32_t* ack_ptr, uint16_t rec, uint16_t cap) {
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    while (static_cast<uint16_t>(cap - (rec - static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(ack_ptr))))) == 0 && !sw[1004]) {
        const uint32_t q = sw[DMB + 8];
        if (q != pseen) {
            cfd_dsvc_run(sw + DMB, 9, 10, q);
            pseen = q;
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void cfd_pwait_dest(
    volatile uint32_t* sw, uint32_t& pseen) {
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    while (semaphore_read(semaphore::MATH_PACK) == 0 && !sw[1004]) {
        const uint32_t q = sw[DMB + 8];
        if (q != pseen) {
            cfd_dsvc_run(sw + DMB, 9, 10, q);
            pseen = q;
        }
    }
}
#endif

enum : uint32_t {
    C_END = 0, C_ACQ, C_COMMIT, C_REL, C_LD, C_ST, C_FILL, C_RVF,
    C_ADD, C_SUB, C_MUL, C_DIV, C_MAX, C_MIN, C_WHERE, C_CPD,
    C_NEG, C_ABS, C_SQRT, C_TANH, C_LOG, C_EXP, C_GTZ, C_GEZ, C_LTZ, C_LEZ, C_EQZ, C_NEZ,
    C_FOLD, C_TOK, C_SIGB, C_SIGN, C_WAITB, C_WAITN, C_JMP, C_BRT, C_LDS, C_TBEG, C_TEND, C_LDR, C_STW, C_MAD, C_MSB, C_LDRH, C_STWH, C_PH, C_LDK, C_TBEGM, C_BSUM, C_ALD, C_CSTR, C_CST, C_STR, C_ALDR, C_CSTWR, C_AFILL, C_ABSUM, C_LD2, C_ALD2, C_LDR2, C_ALDR2
};
constexpr uint32_t TILE = 0x80;   // op bit: the tile operand is offset by the tile loop counter

#if defined(ARCH_BLACKHOLE) && !defined(CFD_STOCK_SFPU)
#define CFD_FAST_COPY 1
#if defined(TRISC_UNPACK)
static __attribute__((noinline, optimize("Os"))) void cfd_u_copy_enter() {
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);
    TTI_RDCFG(p_gpr_unpack::UNPACK_STRIDE, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    TT_SETDMAREG(
        0,
        LOWER_HALFWORD((FACE_C_DIM * FACE_R_DIM * 4) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
        0,
        LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
}

#if !defined(CFD_ICACHE)
static __attribute__((noinline, optimize("Os"))) void cfd_u_copy_exit() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    TTI_WRCFG(p_gpr_unpack::UNPACK_STRIDE, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
}
#endif

#if defined(CFD_NARROW)
static __attribute__((noinline, optimize("Os"))) void cfd_u_enter_ldrh() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    TTI_WRCFG(p_gpr_unpack::UNPACK_STRIDE, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(static_cast<uint32_t>(DataFormat::Float16_b));
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(static_cast<uint32_t>(DataFormat::Float16_b));
    TT_SETDMAREG(0, LOWER_HALFWORD(2048u >> 4), 0, LO_16(p_gpr_unpack::TILE_SIZE_A));
}

static __attribute__((noinline, optimize("Os"))) void cfd_u_exit_ldrh() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(static_cast<uint32_t>(DataFormat::Float32));
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(static_cast<uint32_t>(DataFormat::Float32));
    TT_SETDMAREG(0, LOWER_HALFWORD(4096u >> 4), 0, LO_16(p_gpr_unpack::TILE_SIZE_A));
    cfd_u_copy_enter();
}
#endif

static __attribute__((noinline, optimize("O3"))) void cfd_u_copy_tile_raw(const uint32_t addr, const uint32_t dst_idx, const uint32_t dest_off) {
    const uint32_t dst_byte_addr = 16u * (4u + dest_off + (dst_idx << 6));
    wait_for_next_context(2);
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    if (unp_cfg_context == 0) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = addr;
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = addr;
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
    }
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG | p_stall::UNPACK0);
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
#if !(defined(CFD_NFACES) && (CFD_NFACES == 1))
    TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
#endif
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}

static __attribute__((noinline, optimize("O3"))) void cfd_u_copy_tile(const uint32_t addr, const uint32_t dst_idx, const uint32_t dest_off) {
    wait_for_dest_available();
    cfd_u_copy_tile_raw(addr, dst_idx, dest_off);
    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
}
#endif
#endif

#if defined(ARCH_BLACKHOLE) && !defined(CFD_STOCK_SFPU) && defined(TRISC_MATH)
#define CFD_FAST_SFPU 1
#if defined(CFD_NROWS) && (CFD_NROWS == 4)
constexpr uint32_t CFD_RP_IP = 1u;   // 2 replays * 2 rows = 4 rows (128 floats)
constexpr uint32_t CFD_RP_OOP = 1u;  // 4 replays * 1 row  = 4 rows (128 floats)
constexpr uint32_t CFD_RP_FILL = 1u; // 1 replay  * 4 rows = 4 rows
constexpr uint32_t CFD_RP_CPD = 2u;  // 2 replays * 2 rows = 4 rows
constexpr uint32_t CFD_RP_UN = 4u;   // 4 replays * 1 row  = 4 rows
constexpr int CFD_SFPU_ROWS = 4;
#elif defined(CFD_NROWS) && (CFD_NROWS == 6)
constexpr uint32_t CFD_RP_IP = 1u;   // 3 replays * 2 rows = 6 rows (192 floats)
constexpr uint32_t CFD_RP_OOP = 1u;  // 6 replays * 1 row  = 6 rows (192 floats)
constexpr uint32_t CFD_RP_FILL = 2u; // 2 replays * 4 rows = 8 rows
constexpr uint32_t CFD_RP_CPD = 3u;  // 3 replays * 2 rows = 6 rows
constexpr uint32_t CFD_RP_UN = 6u;   // 6 replays * 1 row  = 6 rows
constexpr int CFD_SFPU_ROWS = 6;
#elif defined(CFD_NFACES) && (CFD_NFACES == 1)
constexpr uint32_t CFD_RP_IP = 1u;   // 4 replays * 2 rows = 8 rows (256 floats)
constexpr uint32_t CFD_RP_OOP = 2u;  // 8 replays * 1 row  = 8 rows (256 floats)
constexpr uint32_t CFD_RP_FILL = 2u; // 2 replays * 4 rows = 8 rows
constexpr uint32_t CFD_RP_CPD = 4u;  // 4 replays * 2 rows = 8 rows
constexpr uint32_t CFD_RP_UN = 8u;   // 8 replays * 1 row  = 8 rows
constexpr int CFD_SFPU_ROWS = 8;
#else
constexpr int CFD_SFPU_ROWS = 8;
constexpr uint32_t CFD_RP_IP = 4u;
constexpr uint32_t CFD_RP_OOP = 8u;
constexpr uint32_t CFD_RP_FILL = 8u;
constexpr uint32_t CFD_RP_CPD = 16u;
constexpr uint32_t CFD_RP_UN = 32u;
#endif
constexpr uint32_t C_FAST_UNI = 0x100u;
constexpr uint32_t C_FAST_AM  = 0x101u;

enum : uint32_t {
    S23_NONE = 0,
    S23_WHERE_AC,
    S23_WHERE_AB,
    S23_WHERE_AD,
    S23_WHERE_OOP,
    S23_FMA_A,
    S23_FMA_C,
    S23_FMS_A,
    S23_FMS_C,
    S23_SUB,
    S23_RSUB,
    S23_OOP_ADD,
    S23_OOP_SUB,
    S23_OOP_MUL,
};

struct CfdSfpuState {
    uint32_t s23;
    bool i23_sub;
    bool s1_mul;
};

// Unified Blackhole fp32 SFPU ops (ADD/SUB/MUL/WHERE/fused MUL+ADD via SFPLOADMACRO, FILL/CPD/NEG/ABS/FOLD via
// replay): bitwise equal to stock LLK tile ops while keeping ADD, MUL, and WHERE(a==c) resident simultaneously with
// zero SFPCONFIG thrashing, fusing dead-slot MUL+ADD (2 IEEE roundings) at 3 cyc/row, and running WHERE a==d at 3 cyc/row.
static __attribute__((noinline)) void cfd_sfpu_am_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

static inline void cfd_sfpu_cfg_seq(uint32_t idx, uint32_t lo, uint32_t hi) {
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, lo);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, hi);
    ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(0, 4u + idx, 0);
}

static __attribute__((noinline)) void cfd_sfpu_uni_init(CfdSfpuState& st) {
    cfd_sfpu_am_init();
    constexpr uint32_t add_mad = (0u << 3) | 4u;             // I0 (ADD: L0 + VC), delay 0
    constexpr uint32_t mul_mad = 0x80u | (0u << 3) | 5u;     // I1 (MUL: L2 * VB), use_vb, delay 0
    constexpr uint32_t ip_st   = (2u << 3) | 3u;             // store loaded LREG, delay 2
    constexpr uint32_t s_setcc = (0u << 3) | 6u;             // I2 (SETCC EQ0), delay 0
    constexpr uint32_t s_encc  = (0u << 3) | 7u;             // I3 (ENCC), delay 0
    constexpr uint32_t st_d1   = (1u << 3) | 3u;             // store LREG0 from cyc 1 -> cyc 3 (dst == true)
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, 0, 12, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPMUL(p_sfpu::LREG2, 0, p_sfpu::LCONST_0, 13, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPSETCC(0, 0, 14, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    ckernel::instrn_buffer[0] = TT_OP_SFPENCC(0, 0, 15, 0);
    cfd_sfpu_cfg_seq(0u, add_mad << 8, ip_st << 8);
    cfd_sfpu_cfg_seq(1u, mul_mad << 8, ip_st << 8);
    ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(s_setcc, 4u + 2u, 1);
    cfd_sfpu_cfg_seq(3u, s_encc, st_d1 << 8);
    ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(0xcf0u, 8, 1);
    st.s23 = S23_WHERE_AC;
    st.i23_sub = false;
    st.s1_mul = true;
}

static inline void cfd_sfpu_set_i23_sub(CfdSfpuState& st) {
    if (!st.i23_sub) {
        ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, 0, 14, 2);
        ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LCONST_1, 0, p_sfpu::LREG0, 15, 2);
        st.i23_sub = true;
    }
}

// kind: 0 = ADD (a = b + c), 1 = SUB (a = b - c), 2 = MUL (a = b * c)
static __attribute__((noinline)) void cfd_sfpu_bin(
    uint32_t kind, uint32_t a, uint32_t b, uint32_t c, CfdSfpuState& st) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    if (kind != 1u && a == b && a != c) {
        uint32_t t = b;
        b = c;
        c = t;
    }
    if (a == c || (kind == 1u && a == b)) {
        uint32_t seq, src0, src1, l0, r0, r1;
        if (kind == 0u) {
            seq = 0u;
            src0 = b;
            src1 = c;
            l0 = p_sfpu::LREG0;
            r0 = 1u;
            r1 = 2u;
        } else if (kind == 2u) {
            if (!st.s1_mul) {
                constexpr uint32_t mul_mad = 0x80u | (0u << 3) | 5u;
                constexpr uint32_t ip_st = (2u << 3) | 3u;
                cfd_sfpu_cfg_seq(1u, mul_mad << 8, ip_st << 8);
                st.s1_mul = true;
            }
            seq = 1u;
            src0 = b;
            src1 = c;
            l0 = p_sfpu::LREG2;
            r0 = 0u;
            r1 = 1u;
        } else {
            const bool rsub = (a != c);
            cfd_sfpu_set_i23_sub(st);
            const uint32_t want = rsub ? S23_RSUB : S23_SUB;
            if (st.s23 != want) {
                const uint32_t mad = rsub ? (0x80u | (0u << 3) | 7u) : ((0u << 3) | 6u);
                constexpr uint32_t ip_st = (2u << 3) | 3u;
                cfd_sfpu_cfg_seq(2u, mad << 8, ip_st << 8);
                ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(0x0f0u, 8, 1);
                st.s23 = want;
            }
            seq = 2u;
            src0 = rsub ? c : b;
            src1 = rsub ? b : c;
            l0 = p_sfpu::LREG0;
            r0 = 1u;
            r1 = 2u;
        }
        const uint32_t ld = TT_OP_SFPLOAD(l0, FP32, ADDR_MOD_7, src0 << 6);
        const uint32_t m0 = TT_OP_SFPLOADMACRO((seq << 2) | r0, FP32, ADDR_MOD_6, src1 << 6);
        const uint32_t m1 = TT_OP_SFPLOADMACRO((seq << 2) | r1, FP32, ADDR_MOD_6, src1 << 6);
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 4, 0, 1);
        ckernel::instrn_buffer[0] = ld;
        ckernel::instrn_buffer[0] = m0;
        ckernel::instrn_buffer[0] = ld;
        ckernel::instrn_buffer[0] = m1;
        const uint32_t rp = TT_OP_REPLAY(0, 4, 0, 0);
        for (uint32_t r = 0; r < CFD_RP_IP; ++r) {
            ckernel::instrn_buffer[0] = rp;
            ckernel::instrn_buffer[0] = rp;
#if !(defined(CFD_NROWS) && (CFD_NROWS == 4))
            ckernel::instrn_buffer[0] = rp;
#if !(defined(CFD_NROWS) && (CFD_NROWS == 6))
            ckernel::instrn_buffer[0] = rp;
#endif
#endif
        }
    } else {
        if (kind == 1u) cfd_sfpu_set_i23_sub(st);
        const uint32_t want = S23_OOP_ADD + kind;
        if (st.s23 != want) {
            const uint32_t mad = (kind == 0u) ? (0x40u | (0u << 3) | 4u)
                               : (kind == 1u) ? (0x40u | (0u << 3) | 6u)
                                              : (0xc0u | (0u << 3) | 5u);
            constexpr uint32_t oop_st = 0x40u | (1u << 3) | 3u;
            cfd_sfpu_cfg_seq(2u, mad << 8, 0u);
            cfd_sfpu_cfg_seq(3u, 0u, oop_st << 8);
            ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(0x0f0u, 8, 1);
            st.s23 = want;
        }
        const uint32_t l0 = (kind == 2u) ? p_sfpu::LREG2 : p_sfpu::LREG0;
        const uint32_t r0 = (kind == 2u) ? 0u : 1u;
        const uint32_t r1 = (kind == 2u) ? 1u : 2u;
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 3, 0, 1);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(l0, FP32, ADDR_MOD_7, b << 6);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO((2u << 2) | r0, FP32, ADDR_MOD_7, c << 6);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO((3u << 2) | r1, FP32, ADDR_MOD_6, a << 6);
        const uint32_t rp = TT_OP_REPLAY(0, 3, 0, 0);
#if defined(CFD_NROWS) && (CFD_NROWS == 4)
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
#elif defined(CFD_NROWS) && (CFD_NROWS == 6)
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
#else
        for (uint32_t r = 0; r < CFD_RP_OOP; ++r) {
            ckernel::instrn_buffer[0] = rp;
            ckernel::instrn_buffer[0] = rp;
            ckernel::instrn_buffer[0] = rp;
            ckernel::instrn_buffer[0] = rp;
        }
#endif
    }
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    _llk_math_eltwise_binary_sfpu_done_();
}

// Fused MUL then ADD (two IEEE fp32 roundings, bitwise equal to C_MUL + C_ADD) at 3 cyc/row through I0/I1:
// dst_is_c == false: x = x + b * c (stores L16 to x at cyc 2+3+1=6);
// dst_is_c == true:  c = x + b * c (stores L16 to c at cyc 1+4+1=6).
static __attribute__((noinline)) void cfd_sfpu_mul_add(
    uint32_t b, uint32_t c, uint32_t x, bool dst_is_c, bool sub, CfdSfpuState& st) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    if (sub) cfd_sfpu_set_i23_sub(st);
    const uint32_t want = sub ? (dst_is_c ? S23_FMS_C : S23_FMS_A)
                              : (dst_is_c ? S23_FMA_C : S23_FMA_A);
    if (st.s23 != want) {
        constexpr uint32_t mul_mad = 0x80u | (0u << 3) | 5u;            // I1 (MUL: L2 * L0 -> L0), delay 0
        const uint32_t acc_mad = sub ? (0x80u | 0x40u | (1u << 3) | 7u) // I3 (SUB: L1 - L0 -> L16), delay 1
                                     : (0x40u | (1u << 3) | 4u);        // I0 (ADD: L0 + L1 -> L16), delay 1
        constexpr uint32_t st_x    = 0x40u | (3u << 3) | 3u;            // store L16 to x (cyc 2 -> 6)
        constexpr uint32_t st_c    = 0x40u | (4u << 3) | 3u;            // store L16 to c (cyc 1 -> 6)
        cfd_sfpu_cfg_seq(2u, mul_mad << 8, dst_is_c ? (st_c << 8) : 0u);
        cfd_sfpu_cfg_seq(3u, acc_mad << 8, dst_is_c ? 0u : (st_x << 8));
        ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(0x0f0u, 8, 1);
        st.s23 = want;
    }
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 3, 0, 1);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, b << 6);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO((2u << 2) | 0u, FP32, ADDR_MOD_7, c << 6);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO((3u << 2) | 1u, FP32, ADDR_MOD_6, x << 6);
    const uint32_t rp = TT_OP_REPLAY(0, 3, 0, 0);
#if defined(CFD_NROWS) && (CFD_NROWS == 4)
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
#elif defined(CFD_NROWS) && (CFD_NROWS == 6)
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
#else
    for (uint32_t r = 0; r < CFD_RP_OOP; ++r) {
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
    }
#endif
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    _llk_math_eltwise_binary_sfpu_done_();
}

static __attribute__((noinline)) void cfd_sfpu_fill(uint32_t a, uint32_t imm) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, imm >> 16);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, imm & 0xffffu);
    const uint32_t st = TT_OP_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_6, a << 6);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 4, 0, 1);
    ckernel::instrn_buffer[0] = st;
    ckernel::instrn_buffer[0] = st;
    ckernel::instrn_buffer[0] = st;
    ckernel::instrn_buffer[0] = st;
    const uint32_t rp = TT_OP_REPLAY(0, 4, 0, 0);
    for (uint32_t r = 0; r < CFD_RP_FILL; ++r) ckernel::instrn_buffer[0] = rp;
    _llk_math_eltwise_binary_sfpu_done_();
}

static __attribute__((noinline)) void cfd_sfpu_cpd(uint32_t src, uint32_t dst) {
    if (src == dst) return;
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    const uint32_t ld = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, src << 6);
    const uint32_t st = TT_OP_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_6, dst << 6);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 4, 0, 1);
    ckernel::instrn_buffer[0] = ld;
    ckernel::instrn_buffer[0] = st;
    ckernel::instrn_buffer[0] = ld;
    ckernel::instrn_buffer[0] = st;
    const uint32_t rp = TT_OP_REPLAY(0, 4, 0, 0);
    for (uint32_t r = 0; r < CFD_RP_CPD; ++r) ckernel::instrn_buffer[0] = rp;
    _llk_math_eltwise_binary_sfpu_done_();
}

static __attribute__((noinline)) void cfd_sfpu_un(uint32_t src, uint32_t dst, uint32_t op_word) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 3, 0, 1);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, src << 6);
    ckernel::instrn_buffer[0] = op_word;
    ckernel::instrn_buffer[0] = TT_OP_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_6, dst << 6);
    const uint32_t rp = TT_OP_REPLAY(0, 3, 0, 0);
    for (uint32_t r = 0; r < CFD_RP_UN; ++r) ckernel::instrn_buffer[0] = rp;
    _llk_math_eltwise_binary_sfpu_done_();
}

// a = b != 0 ? c : d; 3 cyc/row in-place when a == c, a == b, or a == d, 4 cyc/row otherwise.
static __attribute__((noinline)) void cfd_sfpu_where(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, CfdSfpuState& st) {
    constexpr uint32_t I32 = InstrModLoadStore::INT32;
    constexpr uint32_t s_setcc = (0u << 3) | 6u;
    constexpr uint32_t s_encc  = (0u << 3) | 7u;
    constexpr uint32_t st_d2   = (2u << 3) | 3u;
    constexpr uint32_t st_d1   = (1u << 3) | 3u;
    constexpr uint32_t st_d0   = (0u << 3) | 3u;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    if (st.i23_sub) {
        ckernel::instrn_buffer[0] = TT_OP_SFPSETCC(0, 0, 14, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        ckernel::instrn_buffer[0] = TT_OP_SFPENCC(0, 0, 15, 0);
        st.i23_sub = false;
    }
    const uint32_t want = (a == c) ? S23_WHERE_AC
                        : (a == b) ? S23_WHERE_AB
                        : (a == d) ? S23_WHERE_AD
                                   : S23_WHERE_OOP;
    if (st.s23 != want) {
        if (want == S23_WHERE_AC) {
            ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(s_setcc, 4u + 2u, 1);
            cfd_sfpu_cfg_seq(3u, s_encc, st_d1 << 8);
        } else if (want == S23_WHERE_AB) {
            cfd_sfpu_cfg_seq(2u, s_setcc, st_d2 << 8);
            ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(s_encc, 4u + 3u, 1);
        } else {
            if (st.s23 != S23_WHERE_AD && st.s23 != S23_WHERE_OOP) {
                ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(s_setcc, 4u + 2u, 1);
                ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(s_encc, 4u + 3u, 1);
            }
        }
        ckernel::instrn_buffer[0] = TT_OP_SFPCONFIG(0xcf0u, 8, 1);
        st.s23 = want;
    }
    if (want == S23_WHERE_AD && st.s1_mul) {
        cfd_sfpu_cfg_seq(1u, 0u, st_d0 << 8);
        st.s1_mul = false;
    }
    uint32_t rp;
    if (want != S23_WHERE_OOP) {
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 3, 0, 1);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO(2u << 2, I32, ADDR_MOD_7, b << 6);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO(3u << 2, I32, ADDR_MOD_7, c << 6);
        ckernel::instrn_buffer[0] = (want == S23_WHERE_AD)
            ? TT_OP_SFPLOADMACRO(1u << 2, I32, ADDR_MOD_6, d << 6)
            : TT_OP_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_6, d << 6);
        rp = TT_OP_REPLAY(0, 3, 0, 0);
    } else {
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 4, 0, 1);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO(2u << 2, I32, ADDR_MOD_7, b << 6);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADMACRO(3u << 2, I32, ADDR_MOD_7, c << 6);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_7, d << 6);
        ckernel::instrn_buffer[0] = TT_OP_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_6, a << 6);
        rp = TT_OP_REPLAY(0, 4, 0, 0);
    }
#if defined(CFD_NROWS) && (CFD_NROWS == 4)
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
#elif defined(CFD_NROWS) && (CFD_NROWS == 6)
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = rp;
#else
    for (uint32_t r = 0; r < CFD_RP_OOP; ++r) {
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
        ckernel::instrn_buffer[0] = rp;
    }
#endif
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    _llk_math_eltwise_binary_sfpu_done_();
}

// Conservative single-page check: returns true iff DEST slot `slot` is provably overwritten before any read or
// discarded at C_REL without being stored by C_ST/C_STW/C_STWH. Used to fuse C_MUL(t, b, c) + C_ADD(a, a, t).
#ifdef CFD_FAST_SFPU
static __attribute__((noinline)) void cfd_sfpu_bsum_step(uint32_t a, uint32_t b, uint32_t pairs, bool init_rp) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    if (init_rp) {
        const uint32_t ld = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, b << 6);
        const uint32_t m0 = TT_OP_SFPLOADMACRO((0u << 2) | 1u, FP32, ADDR_MOD_6, a << 6);
        const uint32_t m1 = TT_OP_SFPLOADMACRO((0u << 2) | 2u, FP32, ADDR_MOD_6, a << 6);
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 4, 0, 1);
        ckernel::instrn_buffer[0] = ld;
        ckernel::instrn_buffer[0] = m0;
        ckernel::instrn_buffer[0] = ld;
        ckernel::instrn_buffer[0] = m1;
    }
    const uint32_t rp = TT_OP_REPLAY(0, 4, 0, 0);
    for (uint32_t r = 0; r < pairs; ++r) ckernel::instrn_buffer[0] = rp;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    _llk_math_eltwise_binary_sfpu_done_();
}
#endif

static inline void cfd_sfpu_div_face(const uint dst_in0, const uint dst_in1, const uint dst_out) {
    constexpr uint S = 32;
    for (int d = 0; d < CFD_SFPU_ROWS; ++d) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_in0 * S];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_in1 * S];
        sfpi::dst_reg[dst_out * S] = in0 * ckernel::sfpu::_sfpu_reciprocal_<2>(in1);
        sfpi::dst_reg++;
    }
}

static __attribute__((noinline)) void cfd_sfpu_minmax_fast(uint32_t b, uint32_t c, uint32_t a, bool is_max) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 4, 0, 1);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, b << 6);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, c << 6);
    ckernel::instrn_buffer[0] = TT_OP_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    ckernel::instrn_buffer[0] = TT_OP_SFPSTORE(is_max ? p_sfpu::LREG0 : p_sfpu::LREG1, FP32, ADDR_MOD_6, a << 6);
    const uint32_t rp = TT_OP_REPLAY(0, 4, 0, 0);
    for (uint32_t r = 0; r < CFD_RP_UN; ++r) ckernel::instrn_buffer[0] = rp;
    _llk_math_eltwise_binary_sfpu_done_();
}

static __attribute__((noinline, optimize("Os"))) void cfd_sfpu_cmp_op(uint32_t op, uint32_t a) {
    auto face = [op]() {
        const sfpi::vFloat zero = 0.0f;
        const sfpi::vFloat one = 1.0f;
        for (int d = 0; d < CFD_SFPU_ROWS; ++d) {
            sfpi::vFloat v = sfpi::dst_reg[0];
            if (op == C_GTZ) {
                v_if(v > 0.0f) { v = one; } v_else { v = zero; } v_endif;
            } else if (op == C_GEZ) {
                v_if(v >= 0.0f) { v = one; } v_else { v = zero; } v_endif;
            } else if (op == C_LTZ) {
                v_if(v >= 0.0f) { v = zero; } v_else { v = one; } v_endif;
            } else if (op == C_LEZ) {
                v_if(v > 0.0f) { v = zero; } v_else { v = one; } v_endif;
            } else if (op == C_EQZ) {
                v_if(v == 0.0f) { v = one; } v_else { v = zero; } v_endif;
            } else {
                v_if(v == 0.0f) { v = zero; } v_else { v = one; } v_endif;
            }
            sfpi::dst_reg[0] = v;
            sfpi::dst_reg++;
        }
    };
#if defined(CFD_NFACES) && (CFD_NFACES == 1)
    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(a);
    face();
    _llk_math_eltwise_unary_sfpu_done_();
#else
    _llk_math_eltwise_unary_sfpu_params_<false>(face, a, VectorMode::RC);
#endif
}

static __attribute__((noinline)) void cfd_sfpu_div(uint32_t b, uint32_t c, uint32_t a) {
    sfpi::vConstFloatPrgm0 = 2.0f;
#if defined(CFD_NFACES) && (CFD_NFACES == 1)
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(0);
    cfd_sfpu_div_face(b, c, a);
    _llk_math_eltwise_binary_sfpu_done_();
#else
    _llk_math_eltwise_binary_sfpu_params_<false>(cfd_sfpu_div_face, b, c, a, VectorMode::RC);
#endif
}

static __attribute__((noinline, optimize("Os"))) void cfd_sfpu_fold(uint32_t a, bool nf1) {
    constexpr uint32_t FP32 = InstrModLoadStore::FP32;
    _llk_math_eltwise_binary_sfpu_start_<DST_SYNC_MODE>(a);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 6, 0, 1);
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG1, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
    if (nf1) {
    // Face 0 only (rows 0..15, 256 floats): u=0 in L0..L3, u=2 in L4..L7 in ONE pass!
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, 4);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, 8);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, 12);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, 2);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, 6);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG6, FP32, ADDR_MOD_7, 10);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG7, FP32, ADDR_MOD_7, 14);
    ckernel::instrn_buffer[0] = TT_OP_SFPTRANSP(0, 0, 0, 0);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 6, 0, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPTRANSP(0, 0, 0, 0);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 6, 0, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    } else {
    static constexpr uint8_t U[4] = {0, 2, 16, 18};
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t u = U[i], l = u + 32u;
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, u);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, u + 4u);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, u + 8u);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, u + 12u);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, l);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, l + 4u);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG6, FP32, ADDR_MOD_7, l + 8u);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG7, FP32, ADDR_MOD_7, l + 12u);
        ckernel::instrn_buffer[0] = TT_OP_SFPTRANSP(0, 0, 0, 0);
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 6, 0, 0);
        ckernel::instrn_buffer[0] = TT_OP_SFPTRANSP(0, 0, 0, 0);
        ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 6, 0, 0);
        ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
        ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
        ckernel::instrn_buffer[0] = TT_OP_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, u);
    }
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, 0);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, 2);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, 16);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, 18);
    ckernel::instrn_buffer[0] = TT_OP_REPLAY(0, 6, 0, 0);
    }
    for (uint32_t sh = 4; sh > 0; sh >>= 1) {
        ckernel::instrn_buffer[0] = TT_OP_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        for (uint32_t k = 0; k < sh; ++k) {
            ckernel::instrn_buffer[0] = TT_OP_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
            ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
        }
        ckernel::instrn_buffer[0] = TT_OP_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
    }
    ckernel::instrn_buffer[0] = TT_OP_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG0, 3);
    ckernel::instrn_buffer[0] = TT_OP_SFPNOP;
#ifdef CFD_BREAK_SFPU
    ckernel::instrn_buffer[0] = TT_OP_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, 0);   // broken arm: zero tile fold
#else
    ckernel::instrn_buffer[0] = TT_OP_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, 0);
#endif
    _llk_math_eltwise_binary_sfpu_done_();
}
#endif

#ifdef TRISC_MATH
// Cold/infrequent SFPU ops out-of-line at -Os so trisc1 fits comfortably inside the 69 KB kernel config buffer.
static __attribute__((noinline, optimize("Os"))) void cfd_sfpu_cold(
    uint32_t op, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t& si) {
#ifdef CFD_ICACHE
#define SFI_C(k, init) do { if (si != (k)) { init; si = (k); } } while (0)
#else
#define SFI_C(k, init) init
#endif
    switch (op) {
#ifndef CFD_FAST_SFPU
        case C_DIV: SFI_C(C_DIV, div_binary_tile_init()); div_binary_tile(b, c, a); break;
#endif
#ifndef CFD_FAST_SFPU
        case C_MAX: SFI_C(C_MAX, binary_max_tile_init()); binary_max_tile(b, c, a); break;
        case C_MIN: SFI_C(C_MIN, binary_min_tile_init()); binary_min_tile(b, c, a); break;
        case C_MAD: SFI_C(C_MAD, addcmul_tile_init()); addcmul_tile<DataFormat::Float32>(d, b, c, a, 0x3f800000u); break;
        case C_MSB: SFI_C(C_MAD, addcmul_tile_init()); addcmul_tile<DataFormat::Float32>(d, b, c, a, 0xbf800000u); break;
#endif
#ifndef CFD_NO_SQRT
        case C_SQRT: SFI_C(C_SQRT, sqrt_tile_init()); sqrt_tile<false>(a); break;
#endif
#ifndef CFD_NO_TANH
        case C_TANH: SFI_C(C_TANH, tanh_tile_init<false>()); tanh_tile<false>(a); break;
#endif
#ifndef CFD_NO_LOG
        case C_LOG: SFI_C(C_LOG, log_tile_init<false>()); log_tile<false>(a); break;
#endif
#ifndef CFD_NO_EXP
        case C_EXP: SFI_C(C_EXP, (exp_tile_init<false, false>())); exp_tile<false, false>(a); break;
#endif
#ifdef CFD_FAST_SFPU
        case C_GTZ:
        case C_GEZ:
        case C_LTZ:
        case C_LEZ:
        case C_EQZ:
        case C_NEZ:
            cfd_sfpu_cmp_op(op, a);
            break;
#else
        case C_GTZ: SFI_C(C_GTZ, gtz_tile_init()); gtz_tile(a); break;
        case C_GEZ: SFI_C(C_GEZ, gez_tile_init()); gez_tile(a); break;
        case C_LTZ: SFI_C(C_LTZ, ltz_tile_init()); ltz_tile(a); break;
        case C_LEZ: SFI_C(C_LEZ, lez_tile_init()); lez_tile(a); break;
        case C_EQZ: SFI_C(C_EQZ, eqz_tile_init()); eqz_tile(a); break;
        case C_NEZ: SFI_C(C_NEZ, nez_tile_init()); nez_tile(a); break;
#endif
#ifndef CFD_FAST_SFPU
        case C_FOLD:
            SFI_C(C_FOLD, (sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>()));
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(a);
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(a);
            break;
#endif
        default: break;
    }
#undef SFI_C
}
#endif

#if defined(CFD_NARROW) && defined(CFD_ICACHE) && !defined(CFD_FAST_COPY)
static __attribute__((noinline, optimize("Os"))) void cfd_enter_ldrh(uint32_t cb_in) {
    copy_tile_to_dst_init_short_with_dt(cb_in, CFD_NARROW);
}
static __attribute__((noinline, optimize("Os"))) void cfd_exit_ldrh(uint32_t cb_v) {
    copy_tile_to_dst_init_short_with_dt(CFD_NARROW, cb_v);
}
#endif
#ifdef CFD_NARROW_OUT
static __attribute__((noinline, optimize("Os"))) void cfd_stwh(uint32_t cb_out, uint32_t a) {
    PACK((get_local_cb_interface(CFD_NARROW_OUT).fifo_wr_ptr = get_local_cb_interface(cb_out).fifo_wr_ptr));
    pack_reconfig_data_format(cb_out, CFD_NARROW_OUT);
    pack_tile<true>(a, CFD_NARROW_OUT, 0);
    pack_reconfig_data_format(CFD_NARROW_OUT, cb_out);
}
#endif

void kernel_main() {
    if (get_common_arg_val<uint32_t>(0) == 0) return;   // limit 0: run_mesh --l1-check, nothing runs
    constexpr uint32_t cb_v = get_compile_time_arg_val(0);
    constexpr uint32_t cb_code = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tok = get_compile_time_arg_val(2);
    constexpr uint32_t cb_cb = get_compile_time_arg_val(3);    // C -> B
    constexpr uint32_t cb_bc = get_compile_time_arg_val(4);    // B -> C
    constexpr uint32_t cb_cn = get_compile_time_arg_val(5);    // C -> N
    constexpr uint32_t cb_nc = get_compile_time_arg_val(6);    // N -> C
    constexpr uint32_t cb_done = get_compile_time_arg_val(7);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(8);
    constexpr uint32_t nv = get_compile_time_arg_val(9);
    constexpr uint32_t cb_sync = get_compile_time_arg_val(10);
    constexpr uint32_t cb_in = get_compile_time_arg_val(11);     // reader -> compute ring (DRAM-homed loads)
    constexpr uint32_t cb_out = get_compile_time_arg_val(12);    // compute -> writer ring (DRAM-homed stores)
    constexpr uint32_t W_ABORT = 1004;   // word of the sync region a giving-up BRISC/NCRISC raises (vm_brisc.cpp)
    // paged code (encode.py page=True): cb_code is a ring of CR pages of PW words NCRISC fills in the order the code
    // runs; pc is virtual (page k of it = the k-th delivered page). Entering a new page: UNPACK pops the previous one,
    // waits for it and publishes the count in sync word W_CUNP; MATH publishes its own entries in W_CMATH; pages
    // behind pc (and behind an open tile loop) are released by PACK once MATH is past them, through W_CREL, which
    // NCRISC reads. L1 words, not mailboxes: the mailboxes carry RVF/BRT values and must not fill up. JMP and BRT end
    // a basic block: the next one starts on the next page. CR = 0: BRISC loads the whole stream (one page).
    constexpr uint32_t CR = get_compile_time_arg_val(13), PW = 256, W_CREL = 1012, W_CUNP = 1016, W_CMATH = 1020;

    init_sfpu(cb_v, cb_v);
    if constexpr (CR == 0) cb_wait_front(cb_code, 1);
    cb_wait_front(cb_v, nv);
    const uint32_t* P = reinterpret_cast<const uint32_t*>(get_tile_address(cb_code, 0));
    volatile uint32_t* sw = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_sync, 0));
    uint32_t hi = 0, rel = 0;   // paged: pages acquired (virtual pc below hi * PW is readable), pages released
    volatile uint32_t* hw = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_hdr, 0));
    uint32_t pc = 0, nops = 0, taken = 0;
#ifdef CFD_KFOLD
    // run_mesh --kfold: the core's fold table in arena tile CFD_KFOLD (encode.kfold_words): three palette words, a
    // spare, then a 2-bit code per constant page. Static, so every thread reads it directly
    const uint32_t* KF = reinterpret_cast<const uint32_t*>(get_tile_address(cb_v, CFD_KFOLD));
#endif
#ifdef CFD_DPT
    // run_mesh --deadpass: whole-pass live-tile bitmap table in arena tile CFD_DPT (deadpass.dp_pack_core)
    const uint32_t* DP = reinterpret_cast<const uint32_t*>(get_tile_address(cb_v, CFD_DPT));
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
#ifdef CFD_TMBOX
    // T-gather mailbox (vm_ncrisc.cpp, the 256 B of cb_sync before the B-patch one): NCRISC posts UNPACK's
    // share of each GATHER/STREAM tile (src, entries, n, page) and bumps SEQ; UNPACK copies them from
    // inside every wait on a data mover or PACK and answers DONE = SEQ. Disjoint lanes: the same values, bit-exact
    constexpr uint32_t TMB = CFD_SYNCB / 4 - 128, T_SEQ = TMB;
    UNPACK(uint32_t tseen = 0;)
    // UNPACK spins on TSVC until cb has a page; the cb_wait_front after it then returns at once. Every CB wait of UNPACK
    // is one of these; a TRISC stuck behind a PACK that waits on a full cb_cn would not be, and NCRISC then aborts (22)
#define TWAIT(cb) UNPACK(({ \
    volatile uint32_t* rp_ = get_cb_tiles_received_ptr(cb); \
    const uint16_t ak_ = get_local_cb_interface(cb).tiles_acked; \
    if (static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(rp_)) - ak_) == 0) cfd_twait(sw, tseen, rp_, ak_); \
}))
#define UWAIT_CTX() UNPACK(({ if (semaphore_read(semaphore::UNPACK_SYNC) >= 2u) cfd_uwait_ctx(sw, tseen); }))
#define UWAIT_TOK(op_, pc_) UNPACK(({ \
    if (semaphore_read(semaphore::UNPACK_MATH_DONE) == 0) cfd_uwait_tok(sw, tseen); \
    if (semaphore_read(semaphore::UNPACK_MATH_DONE) != 0) semaphore_get(semaphore::UNPACK_MATH_DONE); \
    else if (!hw[35]) hw[35] = ((op_) << 24) | ((pc_) & 0xffffffu); \
}))
#else
#define TWAIT(cb)
#define UWAIT_CTX()
#define UWAIT_TOK(op_, pc_) UNPACK(({ \
    while (semaphore_read(semaphore::UNPACK_MATH_DONE) == 0 && !sw[W_ABORT]) {} \
    if (semaphore_read(semaphore::UNPACK_MATH_DONE) != 0) semaphore_get(semaphore::UNPACK_MATH_DONE); \
    else if (!hw[35]) hw[35] = ((op_) << 24) | ((pc_) & 0xffffffu); \
}))
#endif
#ifdef CFD_DMP
    // 64-B dense mailbox below TMB: NCRISC posts (src, ix, out) and bumps D_MSEQ/D_PSEQ. Threads that participate in
    // N_STREAM dense patches (CFD_PMP_M/P) sync on D_USYNC at every C_LDR/C_LDRH; threads that only assist N_GATHER
    // (CFD_DMP_M/P without CFD_PMP_M/P) sync on D_MSYNC once per N_STREAM loop (first C_LDR/C_LDRH after C_TBEG/sync)
    // and at every C_WAITB/C_WAITN, removing per-tile MATH stalls behind UNPACK without any deadlock risk.
    constexpr uint32_t DMB = CFD_SYNCB / 4 - 144;
    enum : uint32_t { D_MSEQ = DMB + 4, D_PSEQ = DMB + 8, D_USYNC = DMB + 12, D_MSYNC = DMB + 13 };
#if (defined(CFD_DMP_M) && !defined(CFD_PMP_M)) || (defined(CFD_DMP_P) && !defined(CFD_PMP_P))
#define CFD_DMP_SYNC_ONCE 1
    bool in_stream = false;
    UNPACK(uint32_t msync = 0;)
#define MSYNC() UNPACK(({ asm volatile("" ::: "memory"); sw[D_MSYNC] = ++msync; }))
#define S_CLR() (in_stream = false)
#else
#define MSYNC()
#define S_CLR()
#endif
#if defined(CFD_PMP_M) || defined(CFD_PMP_P)
    UNPACK(uint32_t usync = 0;)
#define USYNC() UNPACK(({ asm volatile("" ::: "memory"); sw[D_USYNC] = ++usync; }))
#else
#define USYNC()
#endif
#ifdef CFD_DMP_M
    MATH(uint32_t usync = 0;)
    MATH(uint32_t mseen = 0;)
#define MSVC() MATH(({ const uint32_t q_ = sw[D_MSEQ]; if (q_ != mseen) { cfd_dsvc_run(sw + DMB, 5, 6, q_); mseen = q_; } }))
#ifdef CFD_PMP_M
#define MWAIT_U() MATH(({ ++usync; if (static_cast<int32_t>(sw[D_USYNC] - usync) < 0) cfd_mwait_u(sw, 12u, usync, mseen); }))
#define MWAIT_L() MWAIT_U()
#else
#define MWAIT_U() MATH(({ ++usync; if (static_cast<int32_t>(sw[D_MSYNC] - usync) < 0) cfd_mwait_u(sw, 13u, usync, mseen); }))
#define MWAIT_L() MATH(({ if (!in_stream) { ++usync; if (static_cast<int32_t>(sw[D_MSYNC] - usync) < 0) cfd_mwait_u(sw, 13u, usync, mseen); } }))
#endif
#else
#define MSVC()
#define MWAIT_U()
#define MWAIT_L()
#endif
#ifdef CFD_DMP_P
    PACK(uint32_t usync = 0;)
    PACK(uint32_t pseen = 0;)
#define PSVC() PACK(({ const uint32_t q_ = sw[D_PSEQ]; if (q_ != pseen) { cfd_dsvc_run(sw + DMB, 9, 10, q_); pseen = q_; } }))
#ifdef CFD_PMP_P
#define PWAIT_U() PACK(({ ++usync; if (static_cast<int32_t>(sw[D_USYNC] - usync) < 0) cfd_pwait_u(sw, 12u, usync, pseen); }))
#define PWAIT_L() PWAIT_U()
#else
#define PWAIT_U() PACK(({ ++usync; if (static_cast<int32_t>(sw[D_MSYNC] - usync) < 0) cfd_pwait_u(sw, 13u, usync, pseen); }))
#define PWAIT_L() PACK(({ if (!in_stream) { ++usync; if (static_cast<int32_t>(sw[D_MSYNC] - usync) < 0) cfd_pwait_u(sw, 13u, usync, pseen); } }))
#endif
#define PWAIT(cb) PACK(({ \
    const uint16_t rec_ = get_local_cb_interface(cb).tiles_received; \
    const uint16_t cap_ = get_local_cb_interface(cb).fifo_num_pages; \
    volatile uint32_t* ap_ = get_cb_tiles_acked_ptr(cb); \
    if (static_cast<uint16_t>(cap_ - (rec_ - static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(ap_))))) == 0) \
        cfd_pwait(sw, pseen, ap_, rec_, cap_); \
}))
#else
#define PSVC()
#define PWAIT_U()
#define PWAIT_L()
#define PWAIT(cb)
#endif
#ifdef CFD_DMP_SYNC_ONCE
#define U_LDR_SYNC() do { USYNC(); UNPACK(({ if (!in_stream) { MSYNC(); } })); MWAIT_L(); PWAIT_L(); in_stream = true; } while (0)
#define U_BAR_SYNC() do { in_stream = false; USYNC(); MSYNC(); MWAIT_U(); PWAIT_U(); } while (0)
#else
#define U_LDR_SYNC() do { USYNC(); MWAIT_L(); PWAIT_L(); } while (0)
#define U_BAR_SYNC() do { USYNC(); MWAIT_U(); PWAIT_U(); } while (0)
#endif
#else
#define S_CLR()
#define MSVC()
#define PSVC()
#define PWAIT(cb)
#define U_LDR_SYNC()
#define U_BAR_SYNC()
#endif
#if defined(CFD_DMP) && defined(CFD_DMP_M)
#define CFD_ACQ() do { \
    MATH(({ constexpr uint32_t dm_ = (DST_SYNC_MODE == ckernel::DstSync::SyncHalf) ? 2u : 1u; \
            if (semaphore_read(semaphore::MATH_PACK) >= dm_) cfd_mwait_dest(sw, mseen); })); \
    tile_regs_acquire(); \
} while (0)
#else
#define CFD_ACQ() tile_regs_acquire()
#endif
#if defined(CFD_DMP) && defined(CFD_DMP_P)
#define CFD_WAIT_REGS() do { \
    PACK(({ if (semaphore_read(semaphore::MATH_PACK) == 0) cfd_pwait_dest(sw, pseen); })); \
    tile_regs_wait(); \
} while (0)
#else
#define CFD_WAIT_REGS() tile_regs_wait()
#endif
    uint32_t tl = 0, tn = 0, tpc = 0;   // tile loop: counter, count, first op of the body
#ifdef CFD_DPT
    uint32_t dp_id = 0;
#endif
    bool run = true;
#ifdef CFD_PROF
    // census: per-op wall-clock cycles of this thread (time from one op's issue to the next's) and op counts
    uint64_t cyc[40];   // stored in 16-cycle units (>> 4): a 100-it mesh run is ~2^35 cycles
    uint32_t cnt[40];
    for (uint32_t i = 0; i < 40; ++i) cyc[i] = cnt[i] = 0;
    uint32_t tprev = static_cast<uint32_t>(ckernel::read_wall_clock());
#endif
#ifdef CFD_PHASE
    // run_mesh --phase: wall-clock cycles of this thread per SIMPLE phase (C_PH opens phase id = w >> 16; id 15 = before
    // the first marker), 64-bit, kept by MATH only and written to hdr 512 + 2 id (low word) / 513 + 2 id (high word)
    uint64_t phc[16];
    for (uint32_t i = 0; i < 16; ++i) phc[i] = 0;
    uint32_t phid = 15;
    uint64_t pht = ckernel::read_wall_clock();
#endif
#ifdef CFD_TRACE
// run_vm --trace N: agent g (0 unpack, 1 math, 2 pack, 3 BRISC, 4 NCRISC) records its first N ops issued at least
// CFD_TRACE_AT cycles after its own start, at hdr word 1024 + g * (2N + 2): [count, start, (pc | op << 24, issue tick)...]
#define TR_REC(pc_, op_, t_)                                                         \
    if (trn_ < CFD_TRACE && (t_) - trt0_ >= CFD_TRACE_AT) {                          \
        tr_[2 + 2 * trn_] = (pc_) | ((op_) << 24);                                   \
        tr_[3 + 2 * trn_] = (t_);                                                    \
        tr_[0] = ++trn_;                                                             \
    }
#endif
#define CW(i) P[CR ? ((i) & (CR * PW - 1)) : (i)]
#ifdef CFD_ICACHE
    // init cache (run_vm --icache): an op's _init only when the last init of its kind was a different one. Loads key on
    // fp32 unpack-to-dest state (cb_v and cb_in are identical fp32 32x32 CBs, so switching between them needs no re-init);
    // SFPU inits key on the op (exp, div, ... program shared SFPU constants, so any other op re-inits)
    uint32_t ci = 0xffffffffu;
    MATH(uint32_t si = 0xffffffffu;)
#ifdef CFD_FAST_COPY
    UNPACK(uint32_t unp_dest_off = 0u;)
    UNPACK(const uint32_t v_rd_base = get_local_cb_interface(cb_v).fifo_rd_ptr - 1u;)
    PACK(const uint32_t v_wr_base = get_local_cb_interface(cb_v).fifo_wr_ptr - 1u;)
    PACK(TTI_SEMINIT(15, 0, p_stall::SEMAPHORE_6);)
    copy_tile_to_dst_init_short(cb_v);
    UNPACK((cfd_u_copy_enter()));
    ci = 1u;
#ifdef CFD_NARROW
    bool ldrh_inited = false;
#define LDI(cb) do { if (ci != 1u) { UNPACK((cfd_u_exit_ldrh())); ci = 1u; } } while (0)
#define LDX() do {} while (0)
#else
#define LDI(cb) do {} while (0)
#define LDX() do {} while (0)
#endif
#define CFD_COPY_TILE(addr_expr, dst_idx) do { \
    UWAIT_CTX(); \
    MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(semaphore::MATH_DONE))); \
    UNPACK(({ \
        TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::MATH_DONE), p_stall::STALL_ON_ZERO); \
        t6_semaphore_get<p_stall::UNPACK0>(semaphore::MATH_DONE); \
        cfd_u_copy_tile((addr_expr), (dst_idx), unp_dest_off); \
    })); \
    MATH((math::math_unpack_to_dest_tile_ready())); \
} while (0)
#else
#ifdef CFD_NARROW
#define LDI(cb) do { if (ci != 1u) { if (ci == 2u) { cfd_exit_ldrh(cb_v); MATH((si = 0xffffffffu)); } else { copy_tile_to_dst_init_short(cb_v); } ci = 1u; } } while (0)
#define LDX() do { if (ci == 2u) { cfd_exit_ldrh(cb_v); MATH((si = 0xffffffffu)); } ci = 0xffffffffu; } while (0)
#else
#define LDI(cb) do { if (ci != 1u) { copy_tile_to_dst_init_short(cb_v); ci = 1u; } } while (0)
#define LDX() (ci = 0xffffffffu)
#endif
#endif
#define SFI(k, init) MATH(({ if (si != (k)) { init; si = (k); } }))
#else
    MATH(uint32_t si = 0xffffffffu;)
#define LDI(cb) copy_tile_to_dst_init_short(cb)
#define LDX()
#define SFI(k, init) MATH((init))
#endif
#ifdef CFD_FAST_SFPU
    CfdSfpuState sfpu_st = {S23_NONE, false, true};
#ifdef CFD_ICACHE
#define SFI_AM() do { if (si != C_FAST_UNI && si != C_FAST_AM) { cfd_sfpu_am_init(); si = C_FAST_AM; } } while (0)
#else
#define SFI_AM() cfd_sfpu_am_init()
#endif
#endif
#ifdef CFD_TRACE
    uint32_t trg_ = 0;
    UNPACK(trg_ = 0);
    MATH(trg_ = 1);
    PACK(trg_ = 2);
    volatile uint32_t* tr_ = hw + 1024 + trg_ * (2 * CFD_TRACE + 2);
    uint32_t trn_ = 0;
    const uint32_t trt0_ = static_cast<uint32_t>(ckernel::read_wall_clock());
    tr_[0] = 0;
    tr_[1] = trt0_;
#endif
    while (run) {
        if constexpr (CR != 0) {
            while (pc >= hi * PW) {   // entering page hi (or skipping past full pages on an all-dead C_TBEGM)
                UNPACK(({
                    if (hi) cb_pop_front(cb_code, 1);
                    TWAIT(cb_code);
                    cb_wait_front(cb_code, 1);
                    sw[W_CUNP] = hi + 1;
                }));
                MATH(({
                    while (sw[W_CUNP] <= hi && !sw[W_ABORT]) {
                        MSVC();
                    }
                    if (sw[W_ABORT] && !hw[36]) hw[36] = (0x7eu << 24) | (pc & 0xffffffu);
                    sw[W_CMATH] = hi + 1;
                }));
                PACK(({
                    while (sw[W_CUNP] <= hi && !sw[W_ABORT]) {
                        PSVC();
                    }
                    if (sw[W_ABORT] && !hw[37]) hw[37] = (0x7eu << 24) | (pc & 0xffffffu);
                }));
                asm volatile("" ::: "memory");
                ++hi;
                const uint32_t r = (tl < tn) ? tpc / PW : hi - 1;   // an open tile loop keeps its body
                if (r > rel) {
                    rel = r;
                    PACK(({
                        while (sw[W_CMATH] < hi && !sw[W_ABORT]) {   // MATH has entered this page, so it left the released ones
                            PSVC();
                        }
                        if (sw[W_ABORT] && !hw[37]) hw[37] = (0x7fu << 24) | (pc & 0xffffffu);
                        sw[W_CREL] = r;
                    }));
                }
            }
        }
        const uint32_t w = CW(pc);
        ++pc;
        const uint32_t op = w & 0x7f, to = (w & TILE) ? tl : 0, a = (w >> 8) & 0xf, b = (w >> 12) & 0xf, c = (w >> 16) & 0xf, d = (w >> 20) & 0xf;
        ++nops;
#ifdef CFD_TRACE
        {
            const uint32_t t_ = static_cast<uint32_t>(ckernel::read_wall_clock());
            TR_REC(pc - 1, op, t_);
        }
#endif
        switch (op) {
            case C_END: run = false; break;
            case C_ACQ: CFD_ACQ(); break;
            case C_COMMIT:
                tile_regs_commit();
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                UNPACK((unp_dest_off ^= DEST_REGISTER_HALF_SIZE));
#endif
                CFD_WAIT_REGS();
                break;
            case C_REL:
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                PACK(({
                    TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::PACK);
                    t6_semaphore_get<p_stall::NONE>(semaphore::MATH_PACK);
                    flip_packer_dest_offset_id();
                    select_packer_dest_registers<DST_SYNC_MODE>();
                }));
#else
                tile_regs_release();
#endif
                break;
            case C_ALD:
                if (b) {
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                    PACK((t6_semaphore_post<p_stall::PACK>(semaphore::UNPACK_MATH_DONE)));
                    UWAIT_TOK(op, pc);
#else
                    PWAIT(cb_tok); cb_reserve_back(cb_tok, 1); cb_push_back(cb_tok, 1);
                    TWAIT(cb_tok); cb_wait_front(cb_tok, 1); cb_pop_front(cb_tok, 1);
#endif
                }
                CFD_ACQ();
                [[fallthrough]];
            case C_LD:
                LDI(cb_v);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                CFD_COPY_TILE(v_rd_base + (((w >> 16) + to) << 8), a);
#else
                UWAIT_CTX();
                copy_tile(cb_v, (w >> 16) + to, a);
#endif
                break;
            case C_ALD2: {
                const uint32_t w2 = CW(pc);
                if (w2 & 1u) {
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                    PACK((t6_semaphore_post<p_stall::PACK>(semaphore::UNPACK_MATH_DONE)));
                    UWAIT_TOK(op, pc);
#else
                    PWAIT(cb_tok); cb_reserve_back(cb_tok, 1); cb_push_back(cb_tok, 1);
                    TWAIT(cb_tok); cb_wait_front(cb_tok, 1); cb_pop_front(cb_tok, 1);
#endif
                }
                CFD_ACQ();
                [[fallthrough]];
            }
            case C_LD2: {
                const uint32_t w2 = CW(pc);
                ++pc;
                const uint32_t to2 = (w2 & TILE) ? tl : 0;
                LDI(cb_v);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(semaphore::MATH_DONE)));
                UNPACK(({
                    UWAIT_CTX();
                    TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::MATH_DONE), p_stall::STALL_ON_ZERO);
                    t6_semaphore_get<p_stall::UNPACK0>(semaphore::MATH_DONE);
                    wait_for_dest_available();
                    cfd_u_copy_tile_raw(v_rd_base + (((w >> 16) + to) << 8), a, unp_dest_off);
                    UWAIT_CTX();
                    cfd_u_copy_tile_raw(v_rd_base + (((w2 >> 16) + to2) << 8), b, unp_dest_off);
                    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
                }));
                MATH((math::math_unpack_to_dest_tile_ready()));
#else
                UWAIT_CTX();
                copy_tile(cb_v, (w >> 16) + to, a);
                UWAIT_CTX();
                copy_tile(cb_v, (w2 >> 16) + to2, b);
#endif
                break;
            }
            case C_ALDR2:
                CFD_ACQ();
                [[fallthrough]];
            case C_LDR2: {
                TWAIT(cb_in);
                cb_wait_front(cb_in, 1);
                U_LDR_SYNC();
                LDI(cb_in);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(semaphore::MATH_DONE)));
                UNPACK(({
                    UWAIT_CTX();
                    TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::MATH_DONE), p_stall::STALL_ON_ZERO);
                    t6_semaphore_get<p_stall::UNPACK0>(semaphore::MATH_DONE);
                    wait_for_dest_available();
                    cfd_u_copy_tile_raw(get_local_cb_interface(cb_in).fifo_rd_ptr + b - 1u, a, unp_dest_off);
                }));
                cb_pop_front(cb_in, 1);
                TWAIT(cb_in);
                cb_wait_front(cb_in, 1);
                U_LDR_SYNC();
                UNPACK(({
                    UWAIT_CTX();
                    cfd_u_copy_tile_raw(get_local_cb_interface(cb_in).fifo_rd_ptr + d - 1u, c, unp_dest_off);
                    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
                }));
                MATH((math::math_unpack_to_dest_tile_ready()));
                cb_pop_front(cb_in, 1);
#else
                UNPACK((get_local_cb_interface(cb_in).fifo_rd_ptr += b));
                UWAIT_CTX();
                copy_tile(cb_in, 0, a);
                UNPACK((get_local_cb_interface(cb_in).fifo_rd_ptr -= b));
                cb_pop_front(cb_in, 1);
                TWAIT(cb_in);
                cb_wait_front(cb_in, 1);
                U_LDR_SYNC();
                UNPACK((get_local_cb_interface(cb_in).fifo_rd_ptr += d));
                UWAIT_CTX();
                copy_tile(cb_in, 0, c);
                UNPACK((get_local_cb_interface(cb_in).fifo_rd_ptr -= d));
                cb_pop_front(cb_in, 1);
#endif
                break;
            }
            case C_LDS: {   // offset load: the unpacker reads the tile from a 16-byte-unit shifted L1 address
                const int32_t units = static_cast<int32_t>(CW(pc));
                ++pc;
                LDI(cb_v);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                CFD_COPY_TILE(v_rd_base + static_cast<uint32_t>(units) + (((w >> 16) + to) << 8), a);
#else
                UNPACK((get_local_cb_interface(cb_v).fifo_rd_ptr += units));
                UWAIT_CTX();
                copy_tile(cb_v, (w >> 16) + to, a);
                UNPACK((get_local_cb_interface(cb_v).fifo_rd_ptr -= units));
#endif
                break;
            }
            case C_ABSUM:
                CFD_ACQ();
                [[fallthrough]];
            case C_BSUM: {
                const uint32_t arg = CW(pc);
                ++pc;
                const uint32_t S_ = arg & 0xffffu, units = arg >> 16;
                const uint32_t tile = (w >> 16) + to;
                LDI(cb_v);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                UNPACK(uint32_t addr = v_rd_base + (tile << 8);)
                CFD_COPY_TILE(addr, a);
#ifdef CFD_FAST_SFPU
                MATH(({ SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st)); }));
                const uint32_t pairs = (units + 15u) >> 4;
                const bool fast_p = pairs > 0u && pairs <= 16u;
#endif
                for (uint32_t k = 1u; k < S_; ++k) {
                    UNPACK(addr += units;)
                    CFD_COPY_TILE(addr, b);
#ifdef CFD_FAST_SFPU
                    MATH(({
                        if (fast_p) cfd_sfpu_bsum_step(a, b, pairs, k == 1u);
                        else cfd_sfpu_bin(0u, a, a, b, sfpu_st);
                    }));
#else
                    SFI(C_ADD, add_binary_tile_init());
                    add_binary_tile(a, b, a);
#endif
                }
#else
                UWAIT_CTX();
                copy_tile(cb_v, tile, a);
                for (uint32_t k = 1u; k < S_; ++k) {
                    UNPACK((get_local_cb_interface(cb_v).fifo_rd_ptr += k * units));
                    UWAIT_CTX();
                    copy_tile(cb_v, tile, b);
                    UNPACK((get_local_cb_interface(cb_v).fifo_rd_ptr -= k * units));
#ifdef CFD_FAST_SFPU
                    MATH(({ SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st)); cfd_sfpu_bin(0u, a, a, b, sfpu_st); }));
#else
                    SFI(C_ADD, add_binary_tile_init());
                    add_binary_tile(a, b, a);
#endif
                }
#endif
                break;
            }
            case C_CSTR:
            case C_CST:
                tile_regs_commit();
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                UNPACK((unp_dest_off ^= DEST_REGISTER_HALF_SIZE));
#endif
                CFD_WAIT_REGS();
                [[fallthrough]];
            case C_STR:
            case C_ST:
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE) && defined(ARCH_BLACKHOLE)
                PACK(({
                    const uint32_t addr = v_wr_base + (((w >> 16) + to) << 8);
                    set_dst_write_addr(a);
                    program_packer_destination(addr);
#if defined(CFD_NROWS) && (CFD_NROWS == 4)
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_1, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
#elif defined(CFD_NROWS) && (CFD_NROWS == 6)
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_1, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
#elif defined(CFD_NFACES) && (CFD_NFACES == 1)
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
                    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_1, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
#else
                    ckernel::ckernel_template::run();
#endif
                    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
                }));
#else
                pack_tile<true>(a, cb_v, (w >> 16) + to);
#endif
                if (op == C_CSTR || op == C_STR) {
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                    PACK(({
                        TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::PACK);
                        t6_semaphore_get<p_stall::NONE>(semaphore::MATH_PACK);
                        flip_packer_dest_offset_id();
                        select_packer_dest_registers<DST_SYNC_MODE>();
                    }));
#else
                    tile_regs_release();
#endif
                    if (b) { if (b == 1u) goto do_tok; if (b == 3u) goto do_swn; goto do_sign; }
                }
                break;
            case C_ALDR:
                CFD_ACQ();
                goto do_ldr;
#ifdef CFD_KFOLD
            case C_LDK: {   // C_LDR (phase 0) of constant page (w >> 12) + tile, unless the table codes it: then MATH fills
                const uint32_t i = (w >> 12) + tl, k = KF[4 + (i >> 4)] >> (2 * (i & 15)) & 3;
                if (k) {   // the reader sent no page (vm_ncrisc.cpp N_STREAM)
#ifdef CFD_FAST_SFPU
                    MATH(({ SFI_AM(); cfd_sfpu_fill(a, KF[k - 1]); }));
#else
                    SFI(C_FILL, fill_tile_init());
                    fill_tile_bitcast(a, KF[k - 1]);
#endif
                   
                   
                    break;
                }
            }
            [[fallthrough]];
#endif
            case C_LDR:
            do_ldr: {   // next reader page; the tile starts ph 16-B units in (the DRAM source's 32-B phase)
                const uint32_t ph =
#ifdef CFD_KFOLD
                    op == C_LDK ? 0 :
#endif
                    b;
                TWAIT(cb_in);
                cb_wait_front(cb_in, 1);
                U_LDR_SYNC();
                LDI(cb_in);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                CFD_COPY_TILE(get_local_cb_interface(cb_in).fifo_rd_ptr + ph - 1u, a);
#else
                UNPACK((get_local_cb_interface(cb_in).fifo_rd_ptr += ph));
                UWAIT_CTX();
                copy_tile(cb_in, 0, a);
                UNPACK((get_local_cb_interface(cb_in).fifo_rd_ptr -= ph));
#endif
                cb_pop_front(cb_in, 1);
                break;
            }
#ifdef CFD_NARROW
            case C_LDRH:   // C_LDR of a bf16 page: CB CFD_NARROW (bfloat16) views cb_in's front page, srcA widens it to fp32
                TWAIT(cb_in);
                cb_wait_front(cb_in, 1);
                U_LDR_SYNC();
#ifdef CFD_ICACHE
#ifdef CFD_FAST_COPY
                if (ci != 2u) {
                    UNPACK((cfd_u_enter_ldrh()));
                    ci = 2u;
                }
                if (!ldrh_inited) {
                    copy_tile_to_dst_init_short(CFD_NARROW);
                    ldrh_inited = true;
                }
#else
                if (ci != 2u) {
                    cfd_enter_ldrh(cb_in);
                    ci = 2u;
                }
#endif
                UNPACK((get_local_cb_interface(CFD_NARROW).fifo_rd_ptr = get_local_cb_interface(cb_in).fifo_rd_ptr + b));
                UWAIT_CTX();
                copy_tile(CFD_NARROW, 0, a);
#else
                LDX();
                copy_tile_to_dst_init_short_with_dt(cb_in, CFD_NARROW);
                UNPACK((get_local_cb_interface(CFD_NARROW).fifo_rd_ptr = get_local_cb_interface(cb_in).fifo_rd_ptr + b));
                UWAIT_CTX();
                copy_tile(CFD_NARROW, 0, a);
                copy_tile_to_dst_init_short_with_dt(CFD_NARROW, cb_in);
                LDX();
#endif
                cb_pop_front(cb_in, 1);
                break;
#endif
#ifdef CFD_NARROW_OUT
            case C_STWH:   // C_STW packed to bf16: CB CFD_NARROW_OUT (bfloat16) views cb_out's back page
                PWAIT(cb_out);
                cb_reserve_back(cb_out, 1);
                cfd_stwh(cb_out, a);
                cb_push_back(cb_out, 1);
                break;
#endif
            case C_CSTWR:
                tile_regs_commit();
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                UNPACK((unp_dest_off ^= DEST_REGISTER_HALF_SIZE));
#endif
                CFD_WAIT_REGS();
                [[fallthrough]];
            case C_STW:
                PWAIT(cb_out);
                cb_reserve_back(cb_out, 1);
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE) && defined(ARCH_BLACKHOLE)
                PACK(({
                    const uint32_t addr = get_local_cb_interface(cb_out).fifo_wr_ptr - 1u;
                    set_dst_write_addr(a);
                    program_packer_destination(addr);
                    ckernel::ckernel_template::run();
                    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
                }));
#else
                pack_tile(a, cb_out);
#endif
                cb_push_back(cb_out, 1);
                if (op == C_CSTWR) {
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                    PACK(({
                        TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::PACK);
                        t6_semaphore_get<p_stall::NONE>(semaphore::MATH_PACK);
                        flip_packer_dest_offset_id();
                        select_packer_dest_registers<DST_SYNC_MODE>();
                    }));
#else
                    tile_regs_release();
#endif
                    if (b) { if (b == 1u) goto do_tok; if (b == 3u) goto do_swn; goto do_sign; }
                }
                break;
            case C_PH:
#ifdef CFD_PHASE
                MATH(({
                    const uint64_t t_ = ckernel::read_wall_clock();
                    phc[phid] += t_ - pht;
                    pht = t_;
                    phid = (w >> 16) & 15;
                }));
#endif
                break;
            case C_TBEG:
                tn = w >> 16;
                tl = (w >> 8) & 0xff;
                tpc = pc;
#ifdef CFD_DPT
                dp_id = 0;
#endif
                S_CLR();
                break;
#ifdef CFD_DPT
            case C_TBEGM: {
                const uint32_t dm = CW(pc);
                ++pc;
                tn = w >> 16;
                tl = (w >> 8) & 0xff;
                tpc = pc;
                dp_id = dm & 0xffff;
                while (tl < tn && !dp_live(dp_id, tl)) ++tl;
                if (tl >= tn) {
                    dp_id = 0;
                    pc = tpc + (dm >> 16);
                }
                S_CLR();
                break;
            }
#endif
            case C_TEND:
                ++tl;
#ifdef CFD_DPT
                if (dp_id) {
                    while (tl < tn && !dp_live(dp_id, tl)) ++tl;
                    if (tl >= tn) dp_id = 0;
                }
#endif
                if (tl < tn) pc = tpc;
                else S_CLR();
                break;
            case C_AFILL:
                CFD_ACQ();
                [[fallthrough]];
            case C_FILL: {
                const uint32_t imm = CW(pc);
                ++pc;
#ifdef CFD_FAST_SFPU
                MATH(({ SFI_AM(); cfd_sfpu_fill(a, imm); }));
#else
                SFI(C_FILL, fill_tile_init());
                fill_tile_bitcast(a, imm);
#endif
               
                break;
            }
            case C_RVF: {
                const uint32_t v = read_tile_value(cb_v, w >> 16, 0);
#ifdef CFD_FAST_SFPU
                MATH(({ SFI_AM(); cfd_sfpu_fill(a, v); }));
#else
                SFI(C_FILL, fill_tile_init());
                fill_tile_bitcast(a, v);
#endif
               
                break;
            }
            // binary: a = b op c
#ifdef CFD_FAST_SFPU
            case C_ADD: MATH(({ SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st)); cfd_sfpu_bin(0u, a, b, c, sfpu_st); })); break;
            case C_SUB: MATH(({ SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st)); cfd_sfpu_bin(1u, a, b, c, sfpu_st); })); break;
            case C_MUL:
#ifdef CFD_FAST_SFPU
                MATH(({ SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st)); cfd_sfpu_bin(2u, a, b, c, sfpu_st); }));
#else
                SFI(C_MUL, mul_binary_tile_init());
                mul_binary_tile(b, c, a);
#endif
                break;
            case C_CPD:
                MATH(({
                    SFI_AM();
                    bool fused = false;
#ifndef CFD_TRACE
                    const uint32_t plim = CR ? (hi * PW) : 0xffffffffu;
                    if (pc < plim) {
                        const uint32_t nw = CW(pc), nop = nw & 0x7fu;
                        if ((nop == C_NEG || nop == C_ABS) && ((nw >> 8) & 0xfu) == b) {
                            cfd_sfpu_un(a, b, nop == C_NEG
                                ? TT_OP_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG0, 1)
                                : TT_OP_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, 1));
                            ++pc;
                            ++nops;
                            fused = true;
                        }
                    }
#endif
                    if (!fused) cfd_sfpu_cpd(a, b);
                }));
               
                break;
            case C_NEG: MATH(({ SFI_AM(); cfd_sfpu_un(a, a, TT_OP_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG0, 1)); })); break;
            case C_ABS: MATH(({ SFI_AM(); cfd_sfpu_un(a, a, TT_OP_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, 1)); })); break;
            // a = b != 0 ? c : d
            case C_WHERE: MATH(({ SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st)); cfd_sfpu_where(a, b, c, d, sfpu_st); })); break;
            case C_FOLD: MATH(({ SFI_AM(); cfd_sfpu_fold(a,
#if defined(CFD_NFACES) && (CFD_NFACES == 1)
                true
#else
                (w & 0x1000u) != 0u
#endif
            ); })); break;
#else
            case C_ADD: SFI(C_ADD, add_binary_tile_init()); add_binary_tile(b, c, a); break;
            case C_SUB: SFI(C_SUB, sub_binary_tile_init()); sub_binary_tile(b, c, a); break;
            case C_MUL: SFI(C_MUL, mul_binary_tile_init()); mul_binary_tile(b, c, a); break;
            case C_CPD: SFI(C_CPD, copy_dest_values_init()); copy_dest_values<DataFormat::Float32>(a, b); break;
            case C_NEG: SFI(C_NEG, negative_tile_init()); negative_tile(a); break;
            case C_ABS: SFI(C_ABS, abs_tile_init()); abs_tile(a); break;
            // a = b != 0 ? c : d
            case C_WHERE: SFI(C_WHERE, where_tile_init()); where_tile<DataFormat::Float32>(b, c, d, a); break;
#endif
#ifdef CFD_FAST_SFPU
            case C_DIV: MATH(({ SFI_AM(); cfd_sfpu_div(b, c, a); })); break;
            case C_MAX: MATH(({ SFI_AM(); cfd_sfpu_minmax_fast(b, c, a, true); })); break;
            case C_MIN: MATH(({ SFI_AM(); cfd_sfpu_minmax_fast(b, c, a, false); })); break;
#else
            case C_DIV:
            case C_MAX:
            case C_MIN:
#endif
#ifdef CFD_FAST_SFPU
            case C_MAD:
            case C_MSB:
                MATH(({
                    const bool is_sub = (op == C_MSB);
                    SFI(C_FAST_UNI, cfd_sfpu_uni_init(sfpu_st));
                    if (a == d) {
                        cfd_sfpu_mul_add(b, c, d, false, is_sub, sfpu_st);
                    } else if (a == c) {
                        cfd_sfpu_mul_add(b, a, d, true, is_sub, sfpu_st);
                    } else if (a == b) {
                        cfd_sfpu_mul_add(c, a, d, true, is_sub, sfpu_st);
                    } else {
                        cfd_sfpu_cpd(d, a);
                        cfd_sfpu_mul_add(b, c, a, false, is_sub, sfpu_st);
                    }
                }));
                break;
#else
            case C_MAD:
            case C_MSB:
#endif
            case C_SQRT:
            case C_TANH:
            case C_LOG:
            case C_EXP:
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE) && defined(CFD_NARROW)
                ldrh_inited = false;
#endif
            case C_GTZ:
            case C_GEZ:
            case C_LTZ:
            case C_LEZ:
            case C_EQZ:
            case C_NEZ:
#ifndef CFD_FAST_SFPU
            case C_FOLD:
#endif
                MATH((cfd_sfpu_cold(op, a, b, c, d, si)));
                break;
            case C_TOK:
            do_tok:
#if defined(CFD_FAST_COPY) && defined(CFD_ICACHE)
                PACK((t6_semaphore_post<p_stall::PACK>(semaphore::UNPACK_MATH_DONE)));
                UWAIT_TOK(op, pc);
#else
                PWAIT(cb_tok);
                cb_reserve_back(cb_tok, 1);   // PACK
                cb_push_back(cb_tok, 1);
                TWAIT(cb_tok);
                cb_wait_front(cb_tok, 1);     // UNPACK
                cb_pop_front(cb_tok, 1);
#endif
                break;
            case C_SIGB: PWAIT(cb_cb); cb_reserve_back(cb_cb, 1); cb_push_back(cb_cb, 1); S_CLR(); break;
            case C_SIGN:
                if (a) {
                    if (a == 1u) goto do_swn;
                    PWAIT(cb_cn); cb_reserve_back(cb_cn, 1); cb_push_back(cb_cn, 1); S_CLR();
                    TWAIT(cb_nc); cb_wait_front(cb_nc, 1); U_BAR_SYNC(); cb_pop_front(cb_nc, 1);
                    goto do_tok;
                }
            do_sign:
                PWAIT(cb_cn); cb_reserve_back(cb_cn, 1); cb_push_back(cb_cn, 1); S_CLR();
                break;
            do_swn:
                PWAIT(cb_cn); cb_reserve_back(cb_cn, 1); cb_push_back(cb_cn, 1); S_CLR();
                goto do_waitn;
            case C_WAITB: TWAIT(cb_bc); cb_wait_front(cb_bc, 1); U_BAR_SYNC(); cb_pop_front(cb_bc, 1); break;
            case C_WAITN:
            do_waitn:
                TWAIT(cb_nc); cb_wait_front(cb_nc, 1); U_BAR_SYNC(); cb_pop_front(cb_nc, 1); break;
            case C_JMP: pc = CR ? (pc + PW - 1) / PW * PW : CW(pc); S_CLR(); break;
            case C_BRT: {
                S_CLR();
                const uint32_t v = read_tile_value(cb_v, CW(pc), 0);
                const uint32_t target = CR ? (pc + 2 + PW - 1) / PW * PW : CW(pc + 1);
                pc += 2;
                if (read_tile_value(cb_sync, 0, W_ABORT)) {   // a data mover gave up: run out to END
                    UNPACK(({ if (!hw[35]) hw[35] = (C_BRT << 24) | (pc & 0xffffffu); }));
                    MATH(({ if (!hw[36]) hw[36] = (C_BRT << 24) | (pc & 0xffffffu); }));
                    PACK(({ if (!hw[37]) hw[37] = (C_BRT << 24) | (pc & 0xffffffu); }));
                    run = false;
                    break;
                }
                if (((v & 0x7fffffffu) != 0) != (a & 1)) {   // a = 1: taken on a zero flag (encoder's fused back edge)
                    pc = target;
                    ++taken;
                } else if (CR) {
                    pc = target;   // paged: the fall-through block starts on the next page too
                }
                break;
            }
            default:
                UNPACK((hw[8] = 0xBAD00000u | op, hw[9] = pc));
                run = false;
                break;
        }
#ifdef CFD_PROF
        {
            const uint32_t t = static_cast<uint32_t>(ckernel::read_wall_clock());
            cyc[op < 40 ? op : 39] += t - tprev;
            ++cnt[op < 40 ? op : 39];
            tprev = t;
        }
#endif
    }
#ifdef CFD_PROF
    // hdr words 128 + 40 * thread + op (UNPACK, MATH, PACK), op counts at 248 + op
    UNPACK(for (uint32_t i = 0; i < 40; ++i) hw[128 + i] = static_cast<uint32_t>(cyc[i] >> 4));
    MATH(for (uint32_t i = 0; i < 40; ++i) hw[168 + i] = static_cast<uint32_t>(cyc[i] >> 4));
    PACK(for (uint32_t i = 0; i < 40; ++i) hw[208 + i] = static_cast<uint32_t>(cyc[i] >> 4));
    UNPACK(for (uint32_t i = 0; i < 40; ++i) hw[248 + i] = cnt[i]);
#endif
#ifdef CFD_PHASE
    MATH(({
        phc[phid] += ckernel::read_wall_clock() - pht;
        for (uint32_t i = 0; i < 16; ++i) {
            hw[512 + 2 * i] = static_cast<uint32_t>(phc[i]);
            hw[513 + 2 * i] = static_cast<uint32_t>(phc[i] >> 32);
        }
    }));
#endif
    if (sw[W_ABORT]) {
        UNPACK(({ if (!hw[35]) hw[35] = (0x7du << 24) | (pc & 0xffffffu); }));
        MATH(({ if (!hw[36]) hw[36] = (0x7du << 24) | (pc & 0xffffffu); }));
        PACK(({ if (!hw[37]) hw[37] = (0x7du << 24) | (pc & 0xffffffu); }));
    }
    UNPACK((hw[0] = 0xC0DE0000u | (taken & 0xffff), hw[4] = nops));
    MATH((hw[1] = 0xC0DE0000u | (taken & 0xffff), hw[5] = nops));
    PACK((hw[2] = 0xC0DE0000u | (taken & 0xffff), hw[6] = nops));
    cb_reserve_back(cb_done, 1);
    cb_push_back(cb_done, 1);
}

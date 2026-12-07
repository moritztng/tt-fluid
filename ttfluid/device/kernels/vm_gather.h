#pragma once
// Hand-scheduled Zba RISC-V gather/scatter helpers compiled noinline at -O3 so -Os / outer register pressure
// cannot collapse them to a single scratch reg:
//  - cfd_gather16:      16-wide dense gather (lane e = src[ix[e]], uint16_t ix)
//  - cfd_halo_gather16: 16-wide halo gather (lane e = src[iq[e] & 0xffff], uint32_t iq; !CFD_WIDE)
//  - cfd_scatter8:       8-wide residue/halo scatter (out[x >> 16] = src[x & 0xffff], uint32_t xs; !CFD_WIDE)
#include <cstdint>

#if defined(__riscv_zba)
#define CFD_LHU(r, k)    "lhu " #r ", 2*" #k "(%[ix])\n"
#define CFD_LHU4(r, k)   "lhu " #r ", 4*" #k "(%[ix])\n"
#define CFD_ADR(r, k)    "sh2add " #r ", " #r ", %[src]\n"
#define CFD_LDV(r, k)    "lw " #r ", 0(" #r ")\n"
#define CFD_STV(r, k)    "sw " #r ", 4*" #k "(%[out])\n"
#define CFD_SL_SRC(r, k) "lhu " #r ", 4*" #k "(%[xs])\n"
#define CFD_SL_DST(r, k) "lhu " #r ", 4*" #k "+2(%[xs])\n"
#define CFD_DADR(r, k)   "sh2add " #r ", " #r ", %[out]\n"
#define CFD_R4(F)  F(t0, 0) F(t1, 1) F(t2, 2) F(t3, 3)
#define CFD_R16(F) \
    F(t0, 0) F(t1, 1) F(t2, 2) F(t3, 3) F(t4, 4) F(t5, 5) F(t6, 6) F(s2, 7) F(s3, 8) \
    F(s4, 9) F(s5, 10) F(s6, 11) F(s7, 12) F(s8, 13) F(s9, 14) F(s10, 15)
#define CFD_S8_V(F) F(t0, 0) F(t1, 1) F(t2, 2) F(t3, 3) F(t4, 4) F(t5, 5) F(t6, 6) F(s2, 7)
#define CFD_S8_D(F) F(s3, 0) F(s4, 1) F(s5, 2) F(s6, 3) F(s7, 4) F(s8, 5) F(s9, 6) F(s10, 7)
#define CFD_S8_ST \
    "sw t0, 0(s3)\nsw t1, 0(s4)\nsw t2, 0(s5)\nsw t3, 0(s6)\n" \
    "sw t4, 0(s7)\nsw t5, 0(s8)\nsw t6, 0(s9)\nsw s2, 0(s10)\n"
#define CFD_S4_V(F) F(t0, 0) F(t1, 1) F(t2, 2) F(t3, 3)
#define CFD_S4_D(F) F(t4, 0) F(t5, 1) F(t6, 2) F(s2, 3)
#define CFD_S4_ST "sw t0, 0(t4)\nsw t1, 0(t5)\nsw t2, 0(t6)\nsw t3, 0(s2)\n"
#define CFD_CLOB "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "memory"
#endif

#if defined(__riscv_zba)
#define CFD_G8_LW     "lw t0, 0(%[ix])\nlw t2, 4(%[ix])\nlw t4, 8(%[ix])\nlw t6, 12(%[ix])\n"     "lw s3, 16(%[ix])\nlw s5, 20(%[ix])\nlw s7, 24(%[ix])\nlw s9, 28(%[ix])\n"
#define CFD_G8_HI     "srli t1, t0, 16\nsrli t3, t2, 16\nsrli t5, t4, 16\nsrli s2, t6, 16\n"     "srli s4, s3, 16\nsrli s6, s5, 16\nsrli s8, s7, 16\nsrli s10, s9, 16\n"
#if defined(__riscv_zbb)
#define CFD_G8_LO     "zext.h t0, t0\nzext.h t2, t2\nzext.h t4, t4\nzext.h t6, t6\n"     "zext.h s3, s3\nzext.h s5, s5\nzext.h s7, s7\nzext.h s9, s9\n"
#else
#define CFD_G8_LO     "and t0, t0, %[msk]\nand t2, t2, %[msk]\nand t4, t4, %[msk]\nand t6, t6, %[msk]\n"     "and s3, s3, %[msk]\nand s5, s5, %[msk]\nand s7, s7, %[msk]\nand s9, s9, %[msk]\n"
#endif
#endif
#ifdef CFD_DENSE
static __attribute__((noinline, optimize("O3"))) void cfd_gather16(
    const uint32_t* src, const uint16_t* ix, uint32_t n, uint32_t* out) {
#if defined(__riscv_zba)
    const uint16_t* const end = ix + (n & ~15u);
    if (ix != end) {
        if ((reinterpret_cast<uintptr_t>(ix) & 3u) == 0)
            asm volatile("1:\n" CFD_G8_LW CFD_G8_HI CFD_G8_LO CFD_R16(CFD_ADR) CFD_R16(CFD_LDV) CFD_R16(CFD_STV)
                         "addi %[ix], %[ix], 32\naddi %[out], %[out], 64\nbne %[ix], %[end], 1b\n"
                         : [ix] "+r"(ix), [out] "+r"(out) : [src] "r"(src), [end] "r"(end), [msk] "r"(0xffffu) : CFD_CLOB);
        else
            asm volatile("1:\n" CFD_R16(CFD_LHU) CFD_R16(CFD_ADR) CFD_R16(CFD_LDV) CFD_R16(CFD_STV)
                         "addi %[ix], %[ix], 32\naddi %[out], %[out], 64\nbne %[ix], %[end], 1b\n"
                         : [ix] "+r"(ix), [out] "+r"(out) : [src] "r"(src), [end] "r"(end) : CFD_CLOB);
    }
    const uint16_t* const e4 = ix + ((n & 15u) & ~3u);
    if (ix != e4)
        asm volatile("1:\n" CFD_R4(CFD_LHU) CFD_R4(CFD_ADR) CFD_R4(CFD_LDV) CFD_R4(CFD_STV)
                     "addi %[ix], %[ix], 8\naddi %[out], %[out], 16\nbne %[ix], %[e4], 1b\n"
                     : [ix] "+r"(ix), [out] "+r"(out) : [src] "r"(src), [e4] "r"(e4) : "t0", "t1", "t2", "t3", "memory");
    for (uint32_t e = n & ~3u; e < n; ++e) *out++ = src[*ix++];
#else
    uint32_t e = 0;
    for (; e + 8 <= n; e += 8) {
        const uint32_t i0 = ix[e], i1 = ix[e + 1], i2 = ix[e + 2], i3 = ix[e + 3];
        const uint32_t i4 = ix[e + 4], i5 = ix[e + 5], i6 = ix[e + 6], i7 = ix[e + 7];
        const uint32_t v0 = src[i0], v1 = src[i1], v2 = src[i2], v3 = src[i3];
        const uint32_t v4 = src[i4], v5 = src[i5], v6 = src[i6], v7 = src[i7];
        out[e] = v0, out[e + 1] = v1, out[e + 2] = v2, out[e + 3] = v3;
        out[e + 4] = v4, out[e + 5] = v5, out[e + 6] = v6, out[e + 7] = v7;
    }
    for (; e < n; ++e) out[e] = src[ix[e]];
#endif
    asm volatile("" ::: "memory");
}
#endif

#ifndef CFD_WIDE
static __attribute__((noinline, optimize("O3"))) void cfd_halo_gather16(
    const uint32_t* src, const uint32_t* ix, uint32_t n, uint32_t* out) {
#if defined(__riscv_zba)
    const uint32_t* const end = ix + (n & ~15u);
    if (ix != end)
        asm volatile("1:\n" CFD_R16(CFD_LHU4) CFD_R16(CFD_ADR) CFD_R16(CFD_LDV) CFD_R16(CFD_STV)
                     "addi %[ix], %[ix], 64\naddi %[out], %[out], 64\nbne %[ix], %[end], 1b\n"
                     : [ix] "+r"(ix), [out] "+r"(out) : [src] "r"(src), [end] "r"(end) : CFD_CLOB);
    const uint32_t* const e4 = ix + ((n & 15u) & ~3u);
    if (ix != e4)
        asm volatile("1:\n" CFD_R4(CFD_LHU4) CFD_R4(CFD_ADR) CFD_R4(CFD_LDV) CFD_R4(CFD_STV)
                     "addi %[ix], %[ix], 16\naddi %[out], %[out], 16\nbne %[ix], %[e4], 1b\n"
                     : [ix] "+r"(ix), [out] "+r"(out) : [src] "r"(src), [e4] "r"(e4) : "t0", "t1", "t2", "t3", "memory");
    for (uint32_t e = n & ~3u; e < n; ++e) *out++ = src[*ix++ & 0xffffu];
#else
    uint32_t e = 0;
    for (; e + 4 <= n; e += 4) {
        const uint32_t v0 = src[ix[e] & 0xffffu], v1 = src[ix[e + 1] & 0xffffu],
                       v2 = src[ix[e + 2] & 0xffffu], v3 = src[ix[e + 3] & 0xffffu];
        out[e] = v0, out[e + 1] = v1, out[e + 2] = v2, out[e + 3] = v3;
    }
    for (; e < n; ++e) out[e] = src[ix[e] & 0xffffu];
#endif
    asm volatile("" ::: "memory");
}

#if defined(__riscv_zba)
#define CFD_SL_LW(r, k)  "lw " #r ", 4*" #k "(%[xs])\n"
#define CFD_SL_HI(rd, rs) "srli " #rd ", " #rs ", 16\n"
#if defined(__riscv_zbb)
#define CFD_SL_LO(r, k)  "zext.h " #r ", " #r "\n"
#else
#define CFD_SL_LO(r, k)  "and " #r ", " #r ", %[msk]\n"
#endif
#define CFD_S8_HI     CFD_SL_HI(s3, t0) CFD_SL_HI(s4, t1) CFD_SL_HI(s5, t2) CFD_SL_HI(s6, t3)     CFD_SL_HI(s7, t4) CFD_SL_HI(s8, t5) CFD_SL_HI(s9, t6) CFD_SL_HI(s10, s2)
#endif
static __attribute__((noinline, optimize("O3"))) void cfd_scatter8(
    const uint32_t* src, const uint32_t* xs, uint32_t n, uint32_t* out) {
#if defined(__riscv_zba)
    const uint32_t* const end = xs + (n & ~7u);
    if (xs != end)
        asm volatile("1:\n" CFD_S8_V(CFD_SL_LW) CFD_S8_HI CFD_S8_V(CFD_SL_LO) CFD_S8_V(CFD_ADR) CFD_S8_V(CFD_LDV)
                     CFD_S8_D(CFD_DADR) CFD_S8_ST
                     "addi %[xs], %[xs], 32\nbne %[xs], %[end], 1b\n"
                     : [xs] "+r"(xs) : [src] "r"(src), [out] "r"(out), [end] "r"(end), [msk] "r"(0xffffu) : CFD_CLOB);
    const uint32_t* const e4 = xs + ((n & 7u) & ~3u);
    if (xs != e4)
        asm volatile("1:\n" CFD_S4_V(CFD_SL_LW)
                     CFD_SL_HI(t4, t0) CFD_SL_HI(t5, t1) CFD_SL_HI(t6, t2) CFD_SL_HI(s2, t3)
                     CFD_S4_V(CFD_SL_LO) CFD_S4_V(CFD_ADR) CFD_S4_V(CFD_LDV)
                     CFD_S4_D(CFD_DADR) CFD_S4_ST
                     "addi %[xs], %[xs], 16\nbne %[xs], %[e4], 1b\n"
                     : [xs] "+r"(xs) : [src] "r"(src), [out] "r"(out), [e4] "r"(e4), [msk] "r"(0xffffu)
                     : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s2", "memory");
    for (uint32_t e = n & ~3u; e < n; ++e) {
        const uint32_t x = *xs++;
        out[x >> 16] = src[x & 0xffffu];
    }
#else
    uint32_t e = 0;
    for (; e + 4 <= n; e += 4) {
        const uint32_t x0 = xs[e], x1 = xs[e + 1], x2 = xs[e + 2], x3 = xs[e + 3];
        const uint32_t v0 = src[x0 & 0xffffu], v1 = src[x1 & 0xffffu], v2 = src[x2 & 0xffffu], v3 = src[x3 & 0xffffu];
        out[x0 >> 16] = v0, out[x1 >> 16] = v1, out[x2 >> 16] = v2, out[x3 >> 16] = v3;
    }
    for (; e < n; ++e) out[xs[e] >> 16] = src[xs[e] & 0xffffu];
#endif
    asm volatile("" ::: "memory");
}
#else
#if defined(__riscv_zba)
#define CFD_WLW(r, k)    "lw " #r ", 4*" #k "(%[xs])\n"
#define CFD_WMK(r, k)    "and " #r ", " #r ", %[mask]\n"
#define CFD_WSR(r, k)    "srli " #r ", " #r ", 22\n"
#define CFD_W8_SPLIT \
    "srli s3, t0, 22\nsrli s4, t1, 22\nsrli s5, t2, 22\nsrli s6, t3, 22\n" \
    "srli s7, t4, 22\nsrli s8, t5, 22\nsrli s9, t6, 22\nsrli s10, s2, 22\n"
#define CFD_W4_SPLIT \
    "srli t4, t0, 22\nsrli t5, t1, 22\nsrli t6, t2, 22\nsrli s2, t3, 22\n"
#endif

static __attribute__((noinline, optimize("O3"))) void cfd_scatter8_wide(
    const uint32_t* src, const uint32_t* xs, uint32_t n, uint32_t* out) {
#if defined(__riscv_zba)
    const uint32_t mask = 0x3fffffu;
    const uint32_t* const end = xs + (n & ~7u);
    if (xs != end)
        asm volatile("1:\n" CFD_S8_V(CFD_WLW) CFD_W8_SPLIT CFD_S8_V(CFD_WMK)
                     CFD_S8_V(CFD_ADR) CFD_S8_V(CFD_LDV) CFD_S8_D(CFD_DADR) CFD_S8_ST
                     "addi %[xs], %[xs], 32\nbne %[xs], %[end], 1b\n"
                     : [xs] "+r"(xs) : [src] "r"(src), [out] "r"(out), [end] "r"(end), [mask] "r"(mask) : CFD_CLOB);
    const uint32_t* const e4 = xs + ((n & 7u) & ~3u);
    if (xs != e4)
        asm volatile("1:\n" CFD_S4_V(CFD_WLW) CFD_W4_SPLIT CFD_S4_V(CFD_WMK)
                     CFD_S4_V(CFD_ADR) CFD_S4_V(CFD_LDV) CFD_S4_D(CFD_DADR) CFD_S4_ST
                     "addi %[xs], %[xs], 16\nbne %[xs], %[e4], 1b\n"
                     : [xs] "+r"(xs) : [src] "r"(src), [out] "r"(out), [e4] "r"(e4), [mask] "r"(mask)
                     : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s2", "memory");
    for (uint32_t e = n & ~3u; e < n; ++e) {
        const uint32_t x = *xs++;
        out[x >> 22] = src[x & 0x3fffffu];
    }
#else
    uint32_t e = 0;
    for (; e + 4 <= n; e += 4) {
        const uint32_t x0 = xs[e], x1 = xs[e + 1], x2 = xs[e + 2], x3 = xs[e + 3];
        const uint32_t v0 = src[x0 & 0x3fffffu], v1 = src[x1 & 0x3fffffu], v2 = src[x2 & 0x3fffffu], v3 = src[x3 & 0x3fffffu];
        out[x0 >> 22] = v0, out[x1 >> 22] = v1, out[x2 >> 22] = v2, out[x3 >> 22] = v3;
    }
    for (; e < n; ++e) out[xs[e] >> 22] = src[xs[e] & 0x3fffffu];
#endif
    asm volatile("" ::: "memory");
}

#if defined(__riscv_zba)
#define CFD_WANDI(r, k)  "andi " #r ", " #r ", 1023\n"
#endif

static __attribute__((noinline, optimize("O3"))) void cfd_scatter8_tile_wide(
    const uint32_t* src, const uint32_t* xs, uint32_t n, uint32_t* out) {
#if defined(__riscv_zba)
    const uint32_t* const end = xs + (n & ~7u);
    if (xs != end)
        asm volatile("1:\n" CFD_S8_V(CFD_WLW) CFD_W8_SPLIT CFD_S8_V(CFD_WANDI)
                     CFD_S8_V(CFD_ADR) CFD_S8_V(CFD_LDV) CFD_S8_D(CFD_DADR) CFD_S8_ST
                     "addi %[xs], %[xs], 32\nbne %[xs], %[end], 1b\n"
                     : [xs] "+r"(xs) : [src] "r"(src), [out] "r"(out), [end] "r"(end) : CFD_CLOB);
    const uint32_t* const e4 = xs + ((n & 7u) & ~3u);
    if (xs != e4)
        asm volatile("1:\n" CFD_S4_V(CFD_WLW) CFD_W4_SPLIT CFD_S4_V(CFD_WANDI)
                     CFD_S4_V(CFD_ADR) CFD_S4_V(CFD_LDV) CFD_S4_D(CFD_DADR) CFD_S4_ST
                     "addi %[xs], %[xs], 16\nbne %[xs], %[e4], 1b\n"
                     : [xs] "+r"(xs) : [src] "r"(src), [out] "r"(out), [e4] "r"(e4)
                     : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s2", "memory");
    for (uint32_t e = n & ~3u; e < n; ++e) {
        const uint32_t x = *xs++;
        out[x >> 22] = src[x & 1023u];
    }
#else
    uint32_t e = 0;
    for (; e + 4 <= n; e += 4) {
        const uint32_t x0 = xs[e], x1 = xs[e + 1], x2 = xs[e + 2], x3 = xs[e + 3];
        const uint32_t v0 = src[x0 & 1023u], v1 = src[x1 & 1023u], v2 = src[x2 & 1023u], v3 = src[x3 & 1023u];
        out[x0 >> 22] = v0, out[x1 >> 22] = v1, out[x2 >> 22] = v2, out[x3 >> 22] = v3;
    }
    for (; e < n; ++e) out[xs[e] >> 22] = src[xs[e] & 1023u];
#endif
    asm volatile("" ::: "memory");
}
#endif

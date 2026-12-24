/*
 * Adreno 640 PM4 command-stream emitter for CepheusMetal.
 * Register offsets and bitfields from Mesa freedreno/registers/adreno/a6xx.xml,
 * adreno_pm4.xml, and fd6_blitter.cc (MIT).
 */
#ifndef CEPHEUS_A640_PM4_USER_H
#define CEPHEUS_A640_PM4_USER_H

#include <stdint.h>

static inline uint32_t a640_pm4_odd(uint32_t v) {
    uint32_t p = 1u;
    while (v) {
        p ^= v & 1u;
        v >>= 1;
    }
    return p;
}

static inline uint32_t a640_pm4_type4(uint32_t reg, uint32_t count) {
    return 0x40000000u |
           (count & 0x7fu) |
           (a640_pm4_odd(count) << 7) |
           ((reg & 0x3ffffu) << 8) |
           (a640_pm4_odd(reg) << 27);
}

static inline uint32_t a640_pm4_type7(uint32_t opcode, uint32_t count) {
    return 0x70000000u |
           (count & 0x3fffu) |
           (a640_pm4_odd(count) << 15) |
           ((opcode & 0x7fu) << 16) |
           (a640_pm4_odd(opcode) << 23);
}

/* Emit CP_MEM_WRITE of one 32-bit value to dst_gpu_va. Returns dwords written. */
static inline uint32_t a640_emit_mem_write32(uint32_t *out, uint64_t dst_gpu_va, uint32_t value) {
    out[0] = a640_pm4_type7(0x3du, 3u); /* CP_MEM_WRITE */
    out[1] = (uint32_t)dst_gpu_va;
    out[2] = (uint32_t)(dst_gpu_va >> 32);
    out[3] = value;
    return 4u;
}

/* Emit CP_MEM_TO_MEM copying one 32-bit word from src_va to dst_va. Returns dwords written. */
static inline uint32_t a640_emit_mem_to_mem32(uint32_t *out, uint64_t dst_va, uint64_t src_va) {
    out[0] = a640_pm4_type7(0x73u, 5u); /* CP_MEM_TO_MEM */
    out[1] = 0u;
    out[2] = (uint32_t)dst_va;
    out[3] = (uint32_t)(dst_va >> 32);
    out[4] = (uint32_t)src_va;
    out[5] = (uint32_t)(src_va >> 32);
    return 6u;
}

/* Common A2D prologue: RM6_BLIT2DSCALE + A640 1 MiB GMEM CCU + invalidate color. */
static inline uint32_t a640_emit_a2d_prologue(uint32_t *out) {
    uint32_t i = 0;
    out[i++] = a640_pm4_type7(0x65u, 1u);       /* CP_SET_MARKER */
    out[i++] = 0x0000000cu;                     /* RM6_BLIT2DSCALE */
    out[i++] = a640_pm4_type4(0x8e07u, 1u);     /* RB_CCU_CNTL */
    out[i++] = 0x700d0400u;                     /* color @ 0xe0000 (128K), depth @ 0xd0000 (64K) */
    out[i++] = a640_pm4_type7(0x46u, 1u);       /* CP_EVENT_WRITE */
    out[i++] = 0x19u;                           /* PC_CCU_INVALIDATE_COLOR */
    out[i++] = a640_pm4_type7(0x26u, 0u);       /* CP_WAIT_FOR_IDLE */
    return i;
}

/* Common A2D epilogue: CP_BLIT(SCALE) + PC_CCU_FLUSH_COLOR_TS (always 4 words!) + WAIT_MEM_WRITES + WFI. */
static inline uint32_t a640_emit_a2d_epilogue(uint32_t *out, uint64_t flush_scratch_va, uint32_t flush_val) {
    uint32_t i = 0;
    out[i++] = a640_pm4_type7(0x2cu, 1u);       /* CP_BLIT */
    out[i++] = 0x00000003u;                     /* BLIT_OP_SCALE */
    if (flush_scratch_va != 0) {
        out[i++] = a640_pm4_type7(0x46u, 4u);   /* CP_EVENT_WRITE */
        out[i++] = 0x1du;                       /* PC_CCU_FLUSH_COLOR_TS */
        out[i++] = (uint32_t)flush_scratch_va;
        out[i++] = (uint32_t)(flush_scratch_va >> 32);
        out[i++] = flush_val;
        out[i++] = a640_pm4_type7(0x12u, 0u);   /* CP_WAIT_MEM_WRITES */
    }
    out[i++] = a640_pm4_type7(0x26u, 0u);       /* CP_WAIT_FOR_IDLE */
    return i;
}

/*
 * Hardware 2D solid-color fill into a linear FMT6_8_8_8_8_UNORM buffer (e.g. BGRA8 IOSurface).
 * With color swap WZYX (0), DW0..DW3 map to bytes [0..3] = [b, g, r, a] (LE 0xAARRGGBB).
 * Needs capacity >= 48 dwords.
 */
static inline uint32_t a640_emit_2d_solid_fill(
    uint32_t *out,
    uint64_t dst_gpu_va,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    uint8_t b, uint8_t g, uint8_t r, uint8_t a,
    uint64_t flush_scratch_va,
    uint32_t flush_val)
{
    uint32_t i = a640_emit_a2d_prologue(out);
    const uint32_t blt_cntl = (1u << 7) | (0x30u << 8) | (0xfu << 20);

    out[i++] = a640_pm4_type4(0x8c00u, 1u);     /* RB_A2D_BLT_CNTL */
    out[i++] = blt_cntl;
    out[i++] = a640_pm4_type4(0x8400u, 1u);     /* GRAS_A2D_BLT_CNTL */
    out[i++] = blt_cntl;
    out[i++] = a640_pm4_type4(0xacc0u, 1u);     /* SP_A2D_OUTPUT_INFO */
    out[i++] = (0x30u << 3) | (0xfu << 12);
    out[i++] = a640_pm4_type4(0x8c01u, 1u);     /* RB_A2D_PIXEL_CNTL */
    out[i++] = 0u;

    out[i++] = a640_pm4_type4(0x8c17u, 4u);     /* RB_A2D_DEST_BUFFER_INFO..PITCH */
    out[i++] = 0x30u;                           /* FMT6_8_8_8_8_UNORM | TILE6_LINEAR | WZYX */
    out[i++] = (uint32_t)dst_gpu_va;
    out[i++] = (uint32_t)(dst_gpu_va >> 32);
    out[i++] = bytes_per_row >> 6;

    out[i++] = a640_pm4_type4(0x8c2cu, 4u);     /* RB_A2D_CLEAR_COLOR_DW0..DW3 */
    out[i++] = b;
    out[i++] = g;
    out[i++] = r;
    out[i++] = a;

    out[i++] = a640_pm4_type4(0x8401u, 4u);     /* GRAS_A2D_SRC_XMIN..YMAX */
    out[i++] = 0u;
    out[i++] = 0u;
    out[i++] = 0u;
    out[i++] = 0u;

    out[i++] = a640_pm4_type4(0x8405u, 2u);     /* GRAS_A2D_DEST_TL..BR */
    out[i++] = 0u;
    out[i++] = ((height - 1u) << 16) | (width - 1u);

    i += a640_emit_a2d_epilogue(out + i, flush_scratch_va, flush_val);
    return i;
}

/*
 * Hardware 2D texture-to-texture copy for linear FMT6_8_8_8_8_UNORM (BGRA8/RGBA8) surfaces.
 * Copies rectangle (sx, sy, w, h) from src -> (dx, dy) in dst.
 * Needs capacity >= 56 dwords.
 */
static inline uint32_t a640_emit_2d_tex_copy(
    uint32_t *out,
    uint64_t src_gpu_va, uint32_t src_width, uint32_t src_height, uint32_t src_bpr,
    uint32_t sx, uint32_t sy,
    uint64_t dst_gpu_va, uint32_t dst_bpr,
    uint32_t dx, uint32_t dy,
    uint32_t w, uint32_t h,
    uint64_t flush_scratch_va, uint32_t flush_val)
{
    uint32_t i = a640_emit_a2d_prologue(out);
    const uint32_t blt_cntl = (0x30u << 8) | (0xfu << 20); /* FMT6_8_8_8_8_UNORM | MASK=0xf */

    out[i++] = a640_pm4_type4(0x8c00u, 1u);     /* RB_A2D_BLT_CNTL */
    out[i++] = blt_cntl;
    out[i++] = a640_pm4_type4(0x8400u, 1u);     /* GRAS_A2D_BLT_CNTL */
    out[i++] = blt_cntl;
    out[i++] = a640_pm4_type4(0xacc0u, 1u);     /* SP_A2D_OUTPUT_INFO */
    out[i++] = (0x30u << 3) | (0xfu << 12);
    out[i++] = a640_pm4_type4(0x8c01u, 1u);     /* RB_A2D_PIXEL_CNTL */
    out[i++] = 0u;

    /* TPL1_A2D_SRC_TEXTURE_INFO..PITCH (0xb4c0..0xb4c4) */
    out[i++] = a640_pm4_type4(0xb4c0u, 5u);
    out[i++] = 0x00500030u;                     /* FMT6_8_8_8_8_UNORM | TILE6_LINEAR | WZYX | UNK20 | UNK22 */
    out[i++] = (src_height << 15) | src_width;
    out[i++] = (uint32_t)src_gpu_va;
    out[i++] = (uint32_t)(src_gpu_va >> 32);
    out[i++] = (src_bpr >> 6) << 9;

    /* TPL1_A2D_SRC_TEXTURE_FLAG_BASE..PITCH (0xb4ca..0xb4cc) */
    out[i++] = a640_pm4_type4(0xb4cau, 3u);
    out[i++] = 0u;
    out[i++] = 0u;
    out[i++] = 0u;

    /* RB_A2D_DEST_BUFFER_INFO..PITCH (0x8c17..0x8c1a) */
    out[i++] = a640_pm4_type4(0x8c17u, 4u);
    out[i++] = 0x30u;                           /* FMT6_8_8_8_8_UNORM | TILE6_LINEAR | WZYX */
    out[i++] = (uint32_t)dst_gpu_va;
    out[i++] = (uint32_t)(dst_gpu_va >> 32);
    out[i++] = dst_bpr >> 6;

    /* GRAS_A2D_SRC_XMIN..YMAX (0x8401..0x8404): 8-bit shifted, inclusive max */
    out[i++] = a640_pm4_type4(0x8401u, 4u);
    out[i++] = sx << 8;
    out[i++] = (sx + w - 1u) << 8;
    out[i++] = sy << 8;
    out[i++] = (sy + h - 1u) << 8;

    /* GRAS_A2D_DEST_TL..BR (0x8405..0x8406): inclusive BR */
    out[i++] = a640_pm4_type4(0x8405u, 2u);
    out[i++] = (dy << 16) | dx;
    out[i++] = ((dy + h - 1u) << 16) | (dx + w - 1u);

    i += a640_emit_a2d_epilogue(out + i, flush_scratch_va, flush_val);
    return i;
}

/*
 * Hardware 2D linear buffer fill (FMT6_8_UNORM = 0x03).
 * dst_gpu_va and size must be 64-byte aligned. Handles arbitrary sizes by
 * emitting 4096-byte-wide strips (max 16384 rows per strip) plus a final 1-row tail.
 */
static inline uint32_t a640_emit_2d_linear_fill(
    uint32_t *out, uint32_t cap,
    uint64_t dst_gpu_va, uint64_t size, uint8_t value,
    uint64_t flush_scratch_va, uint32_t flush_val)
{
    uint32_t i = 0;
    const uint32_t blt_cntl = (1u << 7) | (0x03u << 8) | (0xfu << 20);
    const uint32_t row_w = 4096u;
    uint64_t off = 0;

    while (off < size && i + 56u <= cap) {
        uint64_t rem = size - off;
        uint32_t w, h, bpr;
        if (rem >= row_w) {
            uint64_t rows = rem / row_w;
            if (rows > 16384u) rows = 16384u;
            w = row_w;
            h = (uint32_t)rows;
            bpr = row_w;
        } else {
            w = (uint32_t)rem;
            h = 1u;
            bpr = (w + 63u) & ~63u;
        }
        uint64_t chunk = (uint64_t)w * (uint64_t)h;
        uint64_t va = dst_gpu_va + off;

        i += a640_emit_a2d_prologue(out + i);
        out[i++] = a640_pm4_type4(0x8c00u, 1u);
        out[i++] = blt_cntl;
        out[i++] = a640_pm4_type4(0x8400u, 1u);
        out[i++] = blt_cntl;
        out[i++] = a640_pm4_type4(0xacc0u, 1u); /* SP_A2D_OUTPUT_INFO */
        out[i++] = (0x03u << 3) | (0xfu << 12);
        out[i++] = a640_pm4_type4(0x8c01u, 1u);
        out[i++] = 0u;
        out[i++] = a640_pm4_type4(0x8c17u, 4u);
        out[i++] = 0x03u;                       /* FMT6_8_UNORM | TILE6_LINEAR | WZYX */
        out[i++] = (uint32_t)va;
        out[i++] = (uint32_t)(va >> 32);
        out[i++] = bpr >> 6;
        out[i++] = a640_pm4_type4(0x8c2cu, 4u);
        out[i++] = value;
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = a640_pm4_type4(0x8401u, 4u);
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = a640_pm4_type4(0x8405u, 2u);
        out[i++] = 0u;
        out[i++] = ((h - 1u) << 16) | (w - 1u);

        off += chunk;
        i += a640_emit_a2d_epilogue(out + i, off >= size ? flush_scratch_va : 0, flush_val);
    }
    return i;
}

/*
 * Hardware 2D linear buffer copy (FMT6_8_UNORM = 0x03).
 * src_gpu_va, dst_gpu_va, and size must be 64-byte aligned.
 */
static inline uint32_t a640_emit_2d_linear_copy(
    uint32_t *out, uint32_t cap,
    uint64_t src_gpu_va, uint64_t dst_gpu_va, uint64_t size,
    uint64_t flush_scratch_va, uint32_t flush_val)
{
    uint32_t i = 0;
    const uint32_t blt_cntl = (0x03u << 8) | (0xfu << 20);
    const uint32_t row_w = 4096u;
    uint64_t off = 0;

    while (off < size && i + 72u <= cap) {
        uint64_t rem = size - off;
        uint32_t w, h, bpr;
        if (rem >= row_w) {
            uint64_t rows = rem / row_w;
            if (rows > 16384u) rows = 16384u;
            w = row_w;
            h = (uint32_t)rows;
            bpr = row_w;
        } else {
            w = (uint32_t)rem;
            h = 1u;
            bpr = (w + 63u) & ~63u;
        }
        uint64_t chunk = (uint64_t)w * (uint64_t)h;
        uint64_t sva = src_gpu_va + off;
        uint64_t dva = dst_gpu_va + off;

        i += a640_emit_a2d_prologue(out + i);
        out[i++] = a640_pm4_type4(0x8c00u, 1u);
        out[i++] = blt_cntl;
        out[i++] = a640_pm4_type4(0x8400u, 1u);
        out[i++] = blt_cntl;
        out[i++] = a640_pm4_type4(0xacc0u, 1u); /* SP_A2D_OUTPUT_INFO */
        out[i++] = (0x03u << 3) | (0xfu << 12);
        out[i++] = a640_pm4_type4(0x8c01u, 1u);
        out[i++] = 0u;
        out[i++] = a640_pm4_type4(0xb4c0u, 5u);
        out[i++] = 0x00500003u;                 /* FMT6_8_UNORM | TILE6_LINEAR | WZYX | UNK20 | UNK22 */
        out[i++] = (h << 15) | w;
        out[i++] = (uint32_t)sva;
        out[i++] = (uint32_t)(sva >> 32);
        out[i++] = (bpr >> 6) << 9;
        out[i++] = a640_pm4_type4(0xb4cau, 3u); /* TPL1_A2D_SRC_TEXTURE_FLAG_BASE..PITCH */
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = a640_pm4_type4(0x8c17u, 4u);
        out[i++] = 0x03u;
        out[i++] = (uint32_t)dva;
        out[i++] = (uint32_t)(dva >> 32);
        out[i++] = bpr >> 6;
        out[i++] = a640_pm4_type4(0x8401u, 4u);
        out[i++] = 0u;
        out[i++] = (w - 1u) << 8;
        out[i++] = 0u;
        out[i++] = (h - 1u) << 8;
        out[i++] = a640_pm4_type4(0x8405u, 2u);
        out[i++] = 0u;
        out[i++] = ((h - 1u) << 16) | (w - 1u);

        off += chunk;
        i += a640_emit_a2d_epilogue(out + i, off >= size ? flush_scratch_va : 0, flush_val);
    }
    return i;
}

#endif /* CEPHEUS_A640_PM4_USER_H */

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

/*
 * Pack a 64-byte (16-dword) Adreno 6xx bindless SSBO descriptor matching
 * Mesa freedreno fd6_image.cc / fd6_view.cc (FMT6_32_UINT = 0x4b,
 * TILE6_LINEAR, WZYX, A6XX_TEX_BUFFER = 4).
 */
static inline void a640_pack_ssbo_desc(uint64_t gpu_va, uint64_t size_bytes, uint32_t out[16]) {
    for (int k = 0; k < 16; ++k) out[k] = 0u;
    const uint64_t base = gpu_va & ~0x3full;
    const uint32_t start_texel = (uint32_t)((gpu_va & 0x3full) / 4u);
    const uint64_t raw_elems = size_bytes / 4ull;
    uint32_t elems = raw_elems > 0x07ffffffull ? 0x07ffffffu : (uint32_t)raw_elems;
    if (elems == 0u) elems = 1u;

    /* SWIZ_X=0, Y=1, Z=2, W=3, MIPLVLS=0, SAMPLES=0, FMT6_32_UINT=0x4b (<<22), SWAP=WZYX(0) */
    out[0] = (0u << 4) | (1u << 7) | (2u << 10) | (3u << 13) | (0x4bu << 22);
    out[1] = (elems & 0x7fffu) | ((elems >> 15) << 15);
    /* STRUCTSIZETEXELS=1 (<<4), STARTOFFSETTEXELS (<<16), A6XX_TEX_BUFFER=4 (<<29) */
    out[2] = (1u << 4) | ((start_texel & 0x3fu) << 16) | (4u << 29);
    out[4] = (uint32_t)(base & 0xffffffffull);
    out[5] = (uint32_t)((base >> 32) & 0x1ffffull);
}

/*
 * Pack a 64-byte (16-dword) Adreno 6xx null texture descriptor (SWIZ_ZERO x4,
 * FMT6_8_8_8_8_UNORM, A6XX_TEX_BUFFER, WIDTH=0, HEIGHT=0, BASE=0) matching Mesa Turnip.
 */
static inline void a640_pack_null_tex_desc(uint32_t out[16]) {
    for (int k = 0; k < 16; ++k) out[k] = 0u;
    out[0] = (4u << 4) | (4u << 7) | (4u << 10) | (4u << 13) | (0x30u << 22);
    out[2] = (4u << 29); /* A6XX_TEX_BUFFER */
}

/*
 * Pack a 64-byte (16-dword) Adreno 6xx bindless 2D texture descriptor matching
 * Mesa freedreno fdl6_view_init (TILE6_LINEAR, A6XX_TEX_2D = 1).
 * For BGRA8Unorm: a6xx_fmt = 0x30 (FMT6_8_8_8_8_UNORM), color_swap = 1 (WXYZ).
 * For RGBA8Unorm: a6xx_fmt = 0x30 (FMT6_8_8_8_8_UNORM), color_swap = 0 (WZYX).
 */
static inline void a640_pack_tex2d_desc_swiz(
    uint64_t gpu_va, uint32_t width, uint32_t height, uint32_t bytes_per_row,
    uint32_t a6xx_fmt, uint32_t color_swap, uint32_t srgb,
    uint8_t swiz_x, uint8_t swiz_y, uint8_t swiz_z, uint8_t swiz_w,
    uint32_t out[16])
{
    for (int k = 0; k < 16; ++k) out[k] = 0u;
    const uint64_t base = gpu_va & ~0x1full;
    const uint32_t layer_sz = ((bytes_per_row * height) + 4095u) >> 12;
    /* TILE_MODE=0 (linear), optional SRGB, SWIZ, MIPLVLS=0, SAMPLES=0, FMT, SWAP */
    out[0] = (srgb ? (1u << 2) : 0u) |
             (((uint32_t)swiz_x & 7u) << 4) |
             (((uint32_t)swiz_y & 7u) << 7) |
             (((uint32_t)swiz_z & 7u) << 10) |
             (((uint32_t)swiz_w & 7u) << 13) |
             ((a6xx_fmt & 0xffu) << 22) |
             ((color_swap & 3u) << 30);
    out[1] = (width & 0x7fffu) | ((height & 0x7fffu) << 15);
    /* PITCHALIGN=0 (64B), PITCH=bytes_per_row (<<7), A6XX_TEX_2D=1 (<<29) */
    out[2] = ((bytes_per_row & 0x3fffffu) << 7) | (1u << 29);
    out[3] = layer_sz & 0x7fffffu;
    out[4] = (uint32_t)(base & 0xffffffe0ull);
    out[5] = (uint32_t)((base >> 32) & 0x1ffffull) | (1u << 17); /* DEPTH=1 */
}

static inline void a640_pack_tex2d_desc(
    uint64_t gpu_va, uint32_t width, uint32_t height, uint32_t bytes_per_row,
    uint32_t a6xx_fmt, uint32_t color_swap, uint32_t srgb, uint32_t out[16])
{
    a640_pack_tex2d_desc_swiz(gpu_va, width, height, bytes_per_row,
                              a6xx_fmt, color_swap, srgb, 0u, 1u, 2u, 3u, out);
}

/*
 * Pack a 64-byte (16-dword) Adreno 6xx bindless sampler descriptor matching
 * Mesa freedreno a6xx_descriptors.xml (A6XX_TEX_SAMP) and fd6_texture.cc.
 * wrap values: a6xx_tex_clamp (0=REPEAT, 1=CLAMP_TO_EDGE, 2=MIRROR_REPEAT, 3=CLAMP_TO_BORDER, 4=MIRROR_CLAMP).
 */
static inline void a640_pack_sampler_desc(
    uint32_t mag_linear, uint32_t min_linear, uint32_t mip_linear, uint32_t mip_none,
    uint32_t wrap_s, uint32_t wrap_t, uint32_t unnorm,
    uint32_t out[16])
{
    for (int k = 0; k < 16; ++k) out[k] = 0u;
    /* A6XX_TEX_SAMP_0 */
    out[0] = (mip_linear ? 1u : 0u) |
             ((mag_linear ? 1u : 0u) << 1) |
             ((min_linear ? 1u : 0u) << 3) |
             ((wrap_s & 7u) << 5) |
             ((wrap_t & 7u) << 8) |
             ((wrap_t & 7u) << 11);
    /* A6XX_TEX_SAMP_1: CUBEMAPSEAMLESSFILTOFF (bit 4), UNNORM_COORDS (bit 5),
     * MIPFILTER_LINEAR_FAR (bit 6, set when mipfilter==NONE), MAX_LOD (8..19, 8.8 ufixed) */
    const uint32_t max_lod = mip_none ? 0u : 0xfffu;
    out[1] = (1u << 4) |
             (unnorm ? (1u << 5) : 0u) |
             (mip_none ? (1u << 6) : 0u) |
             (max_lod << 8);
    out[2] = 0u;
}

/*
 * Pack a 64-byte (16-dword) Adreno 6xx bindless UBO/constant-buffer descriptor
 * matching Mesa freedreno A6XX_UBO (0: BASE_LO, 1: BASE_HI | SIZE_VEC4 << 17).
 * Note: For bindless LDC (a6xx/fd6_const.cc), slot holds A6XX_TEX_MEMOBJ buffer descriptor
 * OR A6XX_UBO depending on ir3 emission; let's provide both helpers.
 */
static inline void a640_pack_ubo_desc_dw(uint64_t gpu_va, uint64_t size_bytes, uint32_t out[2]) {
    uint64_t vec4s = (size_bytes + 15ull) >> 4;
    if (vec4s > 0x7fffull) vec4s = 0x7fffull;
    if (vec4s == 0ull) vec4s = 1ull;
    out[0] = (uint32_t)(gpu_va & 0xffffffffull);
    out[1] = (uint32_t)((gpu_va >> 32) & 0x1ffffull) | ((uint32_t)vec4s << 17);
}

static inline void a640_pack_bindless_ubo_desc(uint64_t gpu_va, uint64_t size_bytes, uint32_t out[16]) {
    for (int k = 0; k < 16; ++k) out[k] = 0u;
    /* Match Mesa tu_descriptor_set.cc:1170-1186: A6XX_UBO_0/1 for bindless ldc.u/ldc.k */
    a640_pack_ubo_desc_dw(gpu_va & ~0xfull, size_bytes, out);
}

#define A640_MAX_VERTEX_ATTRS     8u
#define A640_MAX_DIRECT_UBOS      16u
#define A640_MAX_SAMPLER_PREFETCH 4u

struct a640_ubo_binding {
    uint32_t slot;
    uint64_t gpu_va;
    uint32_t size_bytes;
};

struct a640_sampler_prefetch {
    uint8_t  src;
    uint8_t  bindless;
    uint8_t  samp_id;
    uint8_t  tex_id;
    uint8_t  dst;
    uint8_t  wrmask;
    uint8_t  half_precision;
    uint8_t  tex_opc;
    uint16_t samp_bindless_id;
    uint16_t tex_bindless_id;
};

struct a640_vtx_buf {
    uint64_t gpu_va;
    uint32_t size;
    uint32_t stride;
};

struct a640_vtx_attr {
    uint32_t buf_idx;
    uint32_t offset;
    uint32_t a6xx_fmt;
    uint32_t swap;
    uint32_t is_float;
    uint32_t instanced;
    uint32_t step_rate;
    uint32_t writemask;
    uint32_t regid;
};

struct a640_compute_params {
    uint64_t shader_gpu_va;
    uint32_t instrlen_blocks;   /* binary_bytes / 128 */
    uint32_t full_reg_fp;
    uint32_t half_reg_fp;
    uint32_t branchstack;
    uint32_t constlen_vec4s;
    uint32_t wgid_constid;
    uint32_t local_id_regid;
    uint32_t merged_regs;
    uint32_t double_threadsize;
    uint64_t desc_table_gpu_va; /* 64-byte aligned table of 64-byte bindless descriptors */
    const uint32_t *imm_words;
    uint32_t imm_word_count;
    uint32_t imm_const_off_vec4;
    uint32_t local_size[3];
    uint32_t num_groups[3];
    uint64_t ts_gpu_va;
    uint32_t ts_val;
};

/*
 * Emit an Adreno 640 compute dispatch using exact Mesa a6xx.xml / fd6_compute.cc
 * register offsets and CP_LOAD_STATE6_FRAG (0x34) for SB6_CS_SHADER (0xd).
 */
static inline uint32_t a640_emit_compute_dispatch(
    uint32_t *out, uint32_t cap, const struct a640_compute_params *p)
{
    uint32_t need = 96u + p->imm_word_count;
    if (!out || !p || cap < need) return 0u;

    uint32_t i = 0;
    const uint32_t lx = p->local_size[0] ? p->local_size[0] : 1u;
    const uint32_t ly = p->local_size[1] ? p->local_size[1] : 1u;
    const uint32_t lz = p->local_size[2] ? p->local_size[2] : 1u;
    const uint32_t gx = p->num_groups[0] ? p->num_groups[0] : 1u;
    const uint32_t gy = p->num_groups[1] ? p->num_groups[1] : 1u;
    const uint32_t gz = p->num_groups[2] ? p->num_groups[2] : 1u;

    /* CP_SET_MARKER: RM6_COMPUTE (8) */
    out[i++] = a640_pm4_type7(0x65u, 1u);
    out[i++] = 8u;

    /* SP_UPDATE_CNTL (0xbb08): clear pending loads */
    out[i++] = a640_pm4_type4(0xbb08u, 1u);
    out[i++] = 0xffu;

    /* SP_CS_CONST_CONFIG (0xb987): CONSTLEN shr=2 | ENABLED (bit 8) */
    uint32_t cl_enc = (p->constlen_vec4s + 3u) >> 2;
    out[i++] = a640_pm4_type4(0xb987u, 1u);
    out[i++] = (cl_enc & 0xffu) | (1u << 8);

    /* SP_CS_CONFIG (0xa9bb): BINDLESS_UAV (bit 2) | ENABLED (bit 8) */
    out[i++] = a640_pm4_type4(0xa9bbu, 1u);
    out[i++] = (1u << 2) | (1u << 8);

    /* SP_CS_CONST_CONFIG_0 (0xb997) */
    out[i++] = a640_pm4_type4(0xb997u, 1u);
    out[i++] = (p->wgid_constid & 0xffu) |
               (0xfcu << 8) |
               (0xfcu << 16) |
               ((p->local_id_regid & 0xffu) << 24);

    /* SP_CS_WGE_CNTL (0xb998): linear_local=0xfc, threadsize = bit 9 */
    const uint32_t thrsz = p->double_threadsize ? 1u : 0u;
    out[i++] = a640_pm4_type4(0xb998u, 1u);
    out[i++] = 0xfcu | (thrsz << 9);

    /* SP_CS_CNTL_0 (0xa9b0) */
    out[i++] = a640_pm4_type4(0xa9b0u, 1u);
    out[i++] = ((p->half_reg_fp & 0x3fu) << 1) |
               ((p->full_reg_fp & 0x3fu) << 7) |
               ((p->branchstack & 0x7fu) << 13) |
               (thrsz << 20) |
               ((p->merged_regs ? 1u : 0u) << 31);

    /* SP_CS_CNTL_1 (0xa9b1): shared_size=1, CONSTANTRAMMODE */
    const uint32_t cram = p->constlen_vec4s > 192u ? 2u :
                          p->constlen_vec4s > 128u ? 1u : 0u;
    out[i++] = a640_pm4_type4(0xa9b1u, 1u);
    out[i++] = 1u | (cram << 5);

    /* SP_CS_PROGRAM_COUNTER_OFFSET (0xa9b3), SP_CS_BASE (0xa9b4..0xa9b5) */
    out[i++] = a640_pm4_type4(0xa9b3u, 3u);
    out[i++] = 0u;
    out[i++] = (uint32_t)(p->shader_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->shader_gpu_va >> 32);

    /* SP_CS_PVT_MEM_PARAM..SIZE (0xa9b6..0xa9b9) + STACK_OFFSET (0xa9bd) */
    out[i++] = a640_pm4_type4(0xa9b6u, 4u);
    out[i++] = 0u; out[i++] = 0u; out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0xa9bdu, 1u);
    out[i++] = 0u;

    /* SP_CS_INSTR_SIZE (0xa9bc) */
    const uint32_t instrlen = p->instrlen_blocks ? p->instrlen_blocks : 1u;
    out[i++] = a640_pm4_type4(0xa9bcu, 1u);
    out[i++] = instrlen;

    /* CP_LOAD_STATE6_FRAG (0x34): ST6_SHADER (0), SS6_INDIRECT (2), SB6_CS_SHADER (0xd) */
    out[i++] = a640_pm4_type7(0x34u, 3u);
    out[i++] = (0u << 14) | (2u << 16) | (0xdu << 18) | (instrlen << 22);
    out[i++] = (uint32_t)(p->shader_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->shader_gpu_va >> 32);

    /* Optional immediate constants via CP_LOAD_STATE6_FRAG (ST6_CONSTANTS=1, SS6_DIRECT=0) */
    if (p->imm_words && p->imm_word_count >= 4u) {
        const uint32_t nvec4 = p->imm_word_count / 4u;
        const uint32_t ndw = nvec4 * 4u;
        out[i++] = a640_pm4_type7(0x34u, 3u + ndw);
        out[i++] = (p->imm_const_off_vec4 & 0x3fffu) |
                   (1u << 14) | (0u << 16) | (0xdu << 18) | (nvec4 << 22);
        out[i++] = 0u;
        out[i++] = 0u;
        for (uint32_t k = 0; k < ndw; ++k) out[i++] = p->imm_words[k];
    }

    /* Bindless descriptor base 0 (64-byte descriptors = 3) in SP + HLSQ CS mirror */
    const uint64_t bdesc = (p->desc_table_gpu_va & ~0x3full) | 3ull;
    out[i++] = a640_pm4_type4(0xa9e8u, 2u);     /* SP_CS_BINDLESS_BASE[0] */
    out[i++] = (uint32_t)(bdesc & 0xffffffffull);
    out[i++] = (uint32_t)(bdesc >> 32);
    out[i++] = a640_pm4_type4(0xb9c0u, 2u);     /* HLSQ_CS_BINDLESS_BASE[0] */
    out[i++] = (uint32_t)(bdesc & 0xffffffffull);
    out[i++] = (uint32_t)(bdesc >> 32);
    out[i++] = a640_pm4_type4(0xbb20u, 2u);     /* HLSQ_BINDLESS_BASE[0] */
    out[i++] = (uint32_t)(bdesc & 0xffffffffull);
    out[i++] = (uint32_t)(bdesc >> 32);

    /* SP_CS_NDRANGE_0..6 (0xb990..0xb996) */
    out[i++] = a640_pm4_type4(0xb990u, 7u);
    out[i++] = 3u | ((lx - 1u) << 2) | ((ly - 1u) << 12) | ((lz - 1u) << 22);
    out[i++] = gx * lx;
    out[i++] = 0u;
    out[i++] = gy * ly;
    out[i++] = 0u;
    out[i++] = gz * lz;
    out[i++] = 0u;

    /* SP_CS_KERNEL_GROUP_X..Z (0xb999..0xb99b) */
    out[i++] = a640_pm4_type4(0xb999u, 3u);
    out[i++] = gx;
    out[i++] = gy;
    out[i++] = gz;

    /* CP_EXEC_CS (0x33) */
    out[i++] = a640_pm4_type7(0x33u, 4u);
    out[i++] = 0u;
    out[i++] = gx;
    out[i++] = gy;
    out[i++] = gz;

    /* CACHE_FLUSH_TS (0x04) + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE */
    if (p->ts_gpu_va != 0) {
        out[i++] = a640_pm4_type7(0x46u, 4u);
        out[i++] = 0x04u;
        out[i++] = (uint32_t)(p->ts_gpu_va & 0xffffffffull);
        out[i++] = (uint32_t)(p->ts_gpu_va >> 32);
        out[i++] = p->ts_val;
        out[i++] = a640_pm4_type7(0x12u, 0u);
    }
    out[i++] = a640_pm4_type7(0x26u, 0u);
    return i;
}

static inline uint32_t a640_f32_bits(float v) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

struct a640_draw_params {
    /* Render target (linear, default FMT6_8_8_8_8_UNORM) */
    uint64_t dst_gpu_va;
    uint32_t width;
    uint32_t height;
    uint32_t bytes_per_row;
    uint32_t dst_fmt;           /* 0 = default FMT6_8_8_8_8_UNORM (0x30) */
    uint32_t dst_srgb;          /* 1 = enable sRGB MRT0 */
    uint32_t color_swap;        /* 0=WZYX, 1=WXYZ (BGRA8 output) */

    /* Dynamic viewport & scissor (0 = default full target) */
    uint32_t has_viewport;
    float    vp_x, vp_y, vp_w, vp_h, vp_znear, vp_zfar;
    uint32_t has_scissor;
    uint32_t sc_x, sc_y, sc_w, sc_h;

    /* MRT0 color blend & write mask */
    uint32_t blend_en;
    uint32_t color_write_mask;  /* 0 = default 0xf; otherwise 1..0xf (or use write_mask_set) */
    uint32_t write_mask_set;
    uint32_t rgb_src_factor;
    uint32_t rgb_dst_factor;
    uint32_t rgb_blend_op;
    uint32_t alpha_src_factor;
    uint32_t alpha_dst_factor;
    uint32_t alpha_blend_op;
    float    blend_color[4];

    /* Bindless descriptor tables (0 = disabled) */
    uint64_t vs_desc_table_gpu_va; /* SP_GFX_BINDLESS_BASE[0] (desc_set=0) */
    uint64_t fs_desc_table_gpu_va; /* SP_GFX_BINDLESS_BASE[1] (desc_set=1) */

    /* Bindful FS texture/sampler tables (e.g. [[color(0)]] framebuffer fetch t#0/s#0) */
    uint64_t fs_bindful_tex_va;
    uint32_t fs_bindful_tex_cnt;
    uint64_t fs_bindful_samp_va;
    uint32_t fs_bindful_samp_cnt;

    /* FS fragcoord sysval registers (0xFC = unused) */
    uint32_t fs_coord_xy_regid;
    uint32_t fs_coord_zw_regid;
    uint32_t fs_fragcoord_compmask;

    /* Direct hardware ST6_UBO bindings (desc_set == 0xFF, incl. embedded consts_ubo) */
    uint32_t vs_ubo_count;
    struct a640_ubo_binding vs_ubos[A640_MAX_DIRECT_UBOS];
    uint32_t fs_ubo_count;
    struct a640_ubo_binding fs_ubos[A640_MAX_DIRECT_UBOS];

    /* FS initial texture prefetch state */
    uint32_t fs_num_sampler_prefetch;
    uint32_t fs_prefetch_end_of_quad;
    struct a640_sampler_prefetch fs_sampler_prefetch[A640_MAX_SAMPLER_PREFETCH];

    /* Optional vertex buffers & attributes (VFD) */
    uint32_t vtx_buf_count;
    struct a640_vtx_buf vtx_bufs[A640_MAX_VERTEX_ATTRS];
    uint32_t vtx_attr_count;
    struct a640_vtx_attr vtx_attrs[A640_MAX_VERTEX_ATTRS];

    /* Vertex shader */
    uint64_t vs_gpu_va;
    uint32_t vs_instrlen;
    uint32_t vs_full_fp;
    uint32_t vs_half_fp;
    uint32_t vs_branchstack;
    uint32_t vs_constlen_vec4s;
    uint32_t vs_merged_regs;
    uint32_t vs_vtx_id_regid;
    uint32_t vs_inst_id_regid;
    const uint32_t *vs_imm_words;
    uint32_t vs_imm_word_count;
    uint32_t vs_imm_const_off_vec4;

    /* Fragment shader */
    uint64_t fs_gpu_va;
    uint32_t fs_instrlen;
    uint32_t fs_full_fp;
    uint32_t fs_half_fp;
    uint32_t fs_branchstack;
    uint32_t fs_constlen_vec4s;
    uint32_t fs_merged_regs;
    uint32_t fs_double_threadsize;
    uint32_t fs_ij_persp_pix_regid;
    uint32_t fs_mrt0_regid;
    uint32_t fs_mrt0_half;
    const uint32_t *fs_imm_words;
    uint32_t fs_imm_word_count;
    uint32_t fs_imm_const_off_vec4;

    /* VS -> VPC -> FS linkage (from nm_air_link_vs_fs) */
    uint32_t stride_in_vpc;
    uint32_t num_nonpos_var;
    uint32_t pos_loc;
    uint32_t psize_loc;
    uint32_t primid_loc;
    uint32_t viewid_loc;
    uint32_t vs_out_count;
    uint32_t sp_out_reg_count;
    uint32_t sp_vpc_dst_count;
    uint32_t vs_out_reg[16];
    uint32_t vs_vpc_dst[8];
    uint32_t vpc_interp_mode[8];
    uint32_t vpc_ps_repl_mode[8];
    uint32_t varmask[4];

    /* Draw call (non-indexed or indexed) */
    uint32_t prim_type;         /* 0 = DI_PT_TRILIST (4) */
    uint32_t first_vertex;
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t indexed;
    uint32_t index_type_32;     /* 0 = 16-bit (INDEX4_SIZE_16_BIT=1), 1 = 32-bit (2) */
    uint64_t index_gpu_va;
    uint32_t index_count;
    uint32_t first_index;
    uint32_t max_indices;
    uint32_t skip_pre_inv;      /* 1 = skip pre-draw CCU invalidate + WFI (pipelined pass) */
    uint32_t skip_post_flush;   /* 1 = skip post-draw CCU flush + WFI (flush at pass end) */
    uint64_t ts_gpu_va;
    uint32_t ts_val;
};

/*
 * Emit PC_CCU_FLUSH_COLOR_TS (4 words) + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE.
 * Needs cap >= 8 dwords.
 */
static inline uint32_t a640_emit_color_flush_wfi(
    uint32_t *out, uint32_t cap, uint64_t ts_gpu_va, uint32_t ts_val)
{
    if (!out || cap < 8u) return 0u;
    uint32_t i = 0;
    if (ts_gpu_va != 0) {
        out[i++] = a640_pm4_type7(0x46u, 4u);
        out[i++] = 0x1du;                       /* PC_CCU_FLUSH_COLOR_TS */
        out[i++] = (uint32_t)(ts_gpu_va & 0xffffffffull);
        out[i++] = (uint32_t)(ts_gpu_va >> 32);
        out[i++] = ts_val;
        out[i++] = a640_pm4_type7(0x12u, 0u);   /* CP_WAIT_MEM_WRITES */
    }
    out[i++] = a640_pm4_type7(0x26u, 0u);       /* CP_WAIT_FOR_IDLE */
    return i;
}

/*
 * Emit an Adreno 640 direct-render (RM6_DIRECT_RENDER, sysmem) 3D draw into
 * linear BGRA8/RGBA8 MRT0. Supports bindless VS/FS tables, constant-data UBOs,
 * dynamic viewport/scissor, MRT0 alpha blending, VFD vertex buffers/attrs, and
 * indexed or non-indexed primitives.
 * Register offsets & bitfields verified against Mesa freedreno a6xx.xml,
 * adreno_pm4.xml, adreno_common.xml, fd6_draw.cc, fd6_blend.cc, fd6_const.cc,
 * fd6_context.cc, fd6_program.cc, and fd6_format_table.c.
 */
static inline uint32_t a640_emit_3d_draw_simple(
    uint32_t *out, uint32_t cap, const struct a640_draw_params *p)
{
    uint32_t need = 416u + p->vs_imm_word_count + p->fs_imm_word_count +
                    (p->vtx_buf_count * 6u) + (p->vtx_attr_count * 5u) +
                    ((p->vs_ubo_count + p->fs_ubo_count) * 6u) + 16u;
    if (!out || !p || cap < need || p->width == 0 || p->height == 0) return 0u;

    uint32_t i = 0;
    const uint32_t W = p->width;
    const uint32_t H = p->height;
    const uint32_t br = ((H - 1u) << 16) | (W - 1u);

    /* RM6_DIRECT_RENDER (1) + A640 1 MiB GMEM CCU + optional invalidate color & depth */
    out[i++] = a640_pm4_type7(0x65u, 1u);       /* CP_SET_MARKER */
    out[i++] = 1u;                              /* RM6_DIRECT_RENDER */
    out[i++] = a640_pm4_type4(0x8e07u, 1u);     /* RB_CCU_CNTL */
    out[i++] = 0x700d0400u;
    if (!p->skip_pre_inv) {
        out[i++] = a640_pm4_type7(0x46u, 1u);   /* CP_EVENT_WRITE */
        out[i++] = 0x19u;                       /* PC_CCU_INVALIDATE_COLOR */
        out[i++] = a640_pm4_type7(0x46u, 1u);   /* CP_EVENT_WRITE */
        out[i++] = 0x18u;                       /* PC_CCU_INVALIDATE_DEPTH */
        out[i++] = a640_pm4_type7(0x26u, 0u);   /* CP_WAIT_FOR_IDLE */
    }

    /* SP_UPDATE_CNTL (0xbb08) */
    out[i++] = a640_pm4_type4(0xbb08u, 1u);
    out[i++] = 0xffu;

    /* Sysmem bin / MSAA 1x / depth & stencil disabled */
    out[i++] = a640_pm4_type4(0x8800u, 1u);     /* RB_CNTL: BUFFERS_IN_SYSMEM (3 << 22) */
    out[i++] = (3u << 22);
    out[i++] = a640_pm4_type4(0x80a1u, 1u);     /* GRAS_SC_BIN_CNTL */
    out[i++] = (3u << 22);
    out[i++] = a640_pm4_type4(0x8801u, 1u);     /* RB_RENDER_CNTL: CCUSINGLECACHELINESIZE=2 */
    out[i++] = (2u << 3);
    out[i++] = a640_pm4_type4(0x80a0u, 1u);     /* GRAS_SC_CNTL: CCUSINGLECACHELINESIZE=2 */
    out[i++] = 2u;
    out[i++] = a640_pm4_type4(0x80a2u, 3u);     /* GRAS_SC_RAS/DEST_MSAA_CNTL + SAMPLE_POS_CNTL */
    out[i++] = 0u;
    out[i++] = 4u;                              /* MSAA_DISABLE */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8802u, 3u);     /* RB_RAS/DEST_MSAA_CNTL + SAMPLE_POS_CNTL */
    out[i++] = 0u;
    out[i++] = 4u;                              /* MSAA_DISABLE */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8870u, 3u);     /* RB_DEPTH_PLANE_CNTL..RB_DEPTH_BUFFER_INFO */
    out[i++] = 0u; out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8094u, 1u);     /* GRAS_SU_DEPTH_PLANE_CNTL */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8880u, 2u);     /* RB_STENCIL_CONTROL + BUFFER_INFO */
    out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8100u, 1u);     /* GRAS_LRZ_CNTL */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8898u, 1u);     /* RB_LRZ_CNTL */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8890u, 1u);     /* RB_WINDOW_OFFSET */
    out[i++] = 0u;
    const uint32_t dst_fmt = p->dst_fmt ? (p->dst_fmt & 0xffu) : 0x30u;
    const uint32_t dst_srgb = p->dst_srgb ? 1u : 0u;
    out[i++] = a640_pm4_type4(0x880eu, 2u);     /* RB_DITHER_CNTL + RB_SRGB_CNTL */
    out[i++] = 0u; out[i++] = dst_srgb;
    out[i++] = a640_pm4_type4(0xa98au, 1u);     /* SP_SRGB_CNTL */
    out[i++] = dst_srgb;

    /* Viewport (Metal Y-up NDC -> Y-down framebuffer, Z 0..1) & scissors */
    float vx = p->has_viewport ? p->vp_x : 0.0f;
    float vy = p->has_viewport ? p->vp_y : 0.0f;
    float vw = p->has_viewport ? p->vp_w : (float)W;
    float vh = p->has_viewport ? p->vp_h : (float)H;
    float vz0 = p->has_viewport ? p->vp_znear : 0.0f;
    float vz1 = p->has_viewport ? p->vp_zfar : 1.0f;
    uint32_t sx0 = 0u, sy0 = 0u, sx1 = W - 1u, sy1 = H - 1u;
    if (p->has_scissor && p->sc_w > 0u && p->sc_h > 0u) {
        sx0 = p->sc_x < W ? p->sc_x : W - 1u;
        sy0 = p->sc_y < H ? p->sc_y : H - 1u;
        uint32_t ex = p->sc_x + p->sc_w - 1u;
        uint32_t ey = p->sc_y + p->sc_h - 1u;
        sx1 = ex < W ? ex : W - 1u;
        sy1 = ey < H ? ey : H - 1u;
        if (sx1 < sx0) sx1 = sx0;
        if (sy1 < sy0) sy1 = sy0;
    }
    const uint32_t sc_tl = (sy0 << 16) | sx0;
    const uint32_t sc_br = (sy1 << 16) | sx1;

    out[i++] = a640_pm4_type4(0x8000u, 2u);     /* GRAS_CL_CNTL + VS_CLIP_CULL_DISTANCE */
    out[i++] = (1u << 6);                       /* ZERO_GB_SCALE_Z */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8006u, 1u);     /* GRAS_CL_GUARDBAND_CLIP_ADJ */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8090u, 1u);     /* GRAS_SU_CNTL (no culling) */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x8010u, 6u);     /* GRAS_CL_VIEWPORT[0] */
    out[i++] = a640_f32_bits(vx + vw * 0.5f);
    out[i++] = a640_f32_bits(vw * 0.5f);
    out[i++] = a640_f32_bits(vy + vh * 0.5f);
    out[i++] = a640_f32_bits(-vh * 0.5f);
    out[i++] = a640_f32_bits(vz0);
    out[i++] = a640_f32_bits(vz1 - vz0);
    out[i++] = a640_pm4_type4(0x8070u, 2u);     /* GRAS_CL_VIEWPORT_ZCLAMP[0] */
    out[i++] = a640_f32_bits(vz0 < vz1 ? vz0 : vz1);
    out[i++] = a640_f32_bits(vz0 > vz1 ? vz0 : vz1);
    out[i++] = a640_pm4_type4(0x80afu, 1u);     /* GRAS_SC_SCREEN_SCISSOR_CNTL */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x80b0u, 2u);     /* GRAS_SC_SCREEN_SCISSOR[0] */
    out[i++] = sc_tl; out[i++] = sc_br;
    out[i++] = a640_pm4_type4(0x80d0u, 2u);     /* GRAS_SC_VIEWPORT_SCISSOR[0] */
    out[i++] = sc_tl; out[i++] = sc_br;
    out[i++] = a640_pm4_type4(0x80f0u, 2u);     /* GRAS_SC_WINDOW_SCISSOR_TL/BR */
    out[i++] = 0u; out[i++] = br;

    /* MRT0 color target & blend */
    const uint32_t wmask = p->write_mask_set ? (p->color_write_mask & 0xfu) : 0xfu;
    const uint32_t b_en = p->blend_en ? 1u : 0u;
    const uint32_t mrt_ctrl = (b_en ? 3u : 0u) | (wmask << 7);
    const uint32_t blend_ctrl = b_en ? (
        (p->rgb_src_factor & 0x1fu) |
        ((p->rgb_blend_op & 0x7u) << 5) |
        ((p->rgb_dst_factor & 0x1fu) << 8) |
        ((p->alpha_src_factor & 0x1fu) << 16) |
        ((p->alpha_blend_op & 0x7u) << 21) |
        ((p->alpha_dst_factor & 0x1fu) << 24)) : 0u;

    out[i++] = a640_pm4_type4(0x8820u, 8u);     /* RB_MRT[0] */
    out[i++] = mrt_ctrl;                        /* CONTROL */
    out[i++] = blend_ctrl;                      /* BLEND_CONTROL */
    out[i++] = dst_fmt | ((p->color_swap & 3u) << 13); /* BUF_INFO: TILE6_LINEAR | fmt | swap */
    out[i++] = p->bytes_per_row >> 6;           /* PITCH */
    out[i++] = (uint32_t)(((uint64_t)p->bytes_per_row * (uint64_t)H) >> 6); /* ARRAY_PITCH */
    out[i++] = (uint32_t)(p->dst_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->dst_gpu_va >> 32);
    out[i++] = 0u;                              /* BASE_GMEM */
    out[i++] = a640_pm4_type4(0x8860u, 4u);     /* RB_BLEND_CONSTANT_RED_FP32..ALPHA_FP32 */
    out[i++] = a640_f32_bits(p->blend_color[0]);
    out[i++] = a640_f32_bits(p->blend_color[1]);
    out[i++] = a640_f32_bits(p->blend_color[2]);
    out[i++] = a640_f32_bits(p->blend_color[3]);
    out[i++] = a640_pm4_type4(0x8865u, 1u);     /* RB_BLEND_CNTL: BLEND_READS_DEST | SAMPLE_MASK */
    out[i++] = b_en | (0xffffu << 16);
    out[i++] = a640_pm4_type4(0xa989u, 1u);     /* SP_BLEND_CNTL: ENABLE_BLEND */
    out[i++] = b_en;
    out[i++] = a640_pm4_type4(0x880cu, 2u);     /* RB_PS_MRT_CNTL + RB_PS_OUTPUT_MASK */
    out[i++] = 1u;
    out[i++] = 0xfu;
    out[i++] = a640_pm4_type4(0xa98bu, 1u);     /* SP_PS_OUTPUT_MASK */
    out[i++] = 0xfu;
    out[i++] = a640_pm4_type4(0xa98du, 1u);     /* SP_PS_MRT_CNTL */
    out[i++] = 1u;
    out[i++] = a640_pm4_type4(0xa996u, 1u);     /* SP_PS_MRT[0] */
    out[i++] = dst_fmt;

    /* VFD (vertex buffers + attributes + vertex_id/instance_id) */
    const uint32_t nattr = p->vtx_attr_count <= A640_MAX_VERTEX_ATTRS ? p->vtx_attr_count : A640_MAX_VERTEX_ATTRS;
    const uint32_t nbuf = p->vtx_buf_count <= A640_MAX_VERTEX_ATTRS ? p->vtx_buf_count : A640_MAX_VERTEX_ATTRS;
    out[i++] = a640_pm4_type4(0xa000u, 2u);     /* VFD_CNTL_0..1 */
    out[i++] = (nattr & 0x3fu) | ((nattr & 0x3fu) << 8);
    out[i++] = (p->vs_vtx_id_regid & 0xffu) |
               ((p->vs_inst_id_regid & 0xffu) << 8) |
               (0xfcu << 16) | (0xfcu << 24);
    out[i++] = a640_pm4_type4(0xa007u, 1u);     /* VFD_RENDER_MODE */
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0xa009u, 1u);     /* VFD_MODE_CNTL: vertex + instance */
    out[i++] = 3u;
    out[i++] = a640_pm4_type4(0xa00eu, 2u);     /* VFD_INDEX_OFFSET + INSTANCE_START_OFFSET */
    out[i++] = p->first_vertex;
    out[i++] = 0u;
    for (uint32_t b = 0; b < nbuf; ++b) {
        out[i++] = a640_pm4_type4(0xa010u + b * 4u, 4u); /* VFD_VERTEX_BUFFER[b] */
        out[i++] = (uint32_t)(p->vtx_bufs[b].gpu_va & 0xffffffffull);
        out[i++] = (uint32_t)(p->vtx_bufs[b].gpu_va >> 32);
        out[i++] = p->vtx_bufs[b].size;
        out[i++] = p->vtx_bufs[b].stride & 0xfffu;
    }
    for (uint32_t a = 0; a < nattr; ++a) {
        const struct a640_vtx_attr *va = &p->vtx_attrs[a];
        out[i++] = a640_pm4_type4(0xa090u + a * 2u, 2u); /* VFD_FETCH_INSTR[a] */
        out[i++] = (va->buf_idx & 0x1fu) |
                   ((va->offset & 0xfffu) << 5) |
                   ((va->instanced ? 1u : 0u) << 17) |
                   ((va->a6xx_fmt & 0xffu) << 20) |
                   ((va->swap & 3u) << 28) |
                   (1u << 30) |                 /* UNK30 */
                   ((va->is_float ? 1u : 0u) << 31);
        out[i++] = va->step_rate ? va->step_rate : 1u;
        out[i++] = a640_pm4_type4(0xa0d0u + a, 1u);      /* VFD_DEST_CNTL[a] */
        out[i++] = (va->writemask & 0xfu) | ((va->regid & 0xffu) << 4);
    }

    /* Disable HS/DS/GS + streamout */
    out[i++] = a640_pm4_type4(0xa83bu, 1u); out[i++] = 0u; /* SP_HS_CONFIG */
    out[i++] = a640_pm4_type4(0xa863u, 1u); out[i++] = 0u; /* SP_DS_CONFIG */
    out[i++] = a640_pm4_type4(0xa894u, 1u); out[i++] = 0u; /* SP_GS_CONFIG */
    out[i++] = a640_pm4_type4(0xb801u, 3u);                /* SP_HS/DS/GS_CONST_CONFIG */
    out[i++] = 0u; out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x9302u, 2u); out[i++] = 0u; out[i++] = 0u; /* VPC_GS/DS_CNTL */
    out[i++] = a640_pm4_type4(0x9305u, 2u); out[i++] = 0u; out[i++] = 1u; /* VPC_SO_CNTL + OVERRIDE */
    out[i++] = a640_pm4_type4(0x9b00u, 1u); out[i++] = 0u; /* PC_CNTL */
    out[i++] = a640_pm4_type4(0x9b02u, 3u);                /* PC_GS/HS/DS_CNTL */
    out[i++] = 0u; out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0x9b06u, 1u); out[i++] = 0u; /* PC_PRIMITIVE_CNTL_6 */

    /* VS state */
    const uint32_t vs_instrlen = p->vs_instrlen ? p->vs_instrlen : 1u;
    out[i++] = a640_pm4_type4(0xa800u, 1u);     /* SP_VS_CNTL_0 */
    out[i++] = ((p->vs_half_fp & 0x3fu) << 1) |
               ((p->vs_full_fp & 0x3fu) << 7) |
               ((p->vs_branchstack & 0x7fu) << 13) |
               ((p->vs_merged_regs ? 1u : 0u) << 31);
    out[i++] = a640_pm4_type4(0xa802u, 1u);     /* SP_VS_OUTPUT_CNTL */
    out[i++] = p->vs_out_count & 0x3fu;
    if (p->sp_out_reg_count > 0 && p->sp_out_reg_count <= 16u) {
        out[i++] = a640_pm4_type4(0xa803u, p->sp_out_reg_count); /* SP_VS_OUTPUT[0..] */
        for (uint32_t k = 0; k < p->sp_out_reg_count; ++k) out[i++] = p->vs_out_reg[k];
    }
    if (p->sp_vpc_dst_count > 0 && p->sp_vpc_dst_count <= 8u) {
        out[i++] = a640_pm4_type4(0xa813u, p->sp_vpc_dst_count); /* SP_VS_VPC_DEST[0..] */
        for (uint32_t k = 0; k < p->sp_vpc_dst_count; ++k) out[i++] = p->vs_vpc_dst[k];
    }
    out[i++] = a640_pm4_type4(0xa81bu, 7u);     /* PC_OFF, BASE, PVT_MEM_PARAM/BASE/SIZE */
    out[i++] = 0u;
    out[i++] = (uint32_t)(p->vs_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->vs_gpu_va >> 32);
    out[i++] = 0u; out[i++] = 0u; out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0xa823u, 3u);     /* SP_VS_CONFIG, INSTR_SIZE, PVT_MEM_STACK_OFFSET */
    out[i++] = p->vs_desc_table_gpu_va ? 0x10fu : (1u << 8);
    out[i++] = vs_instrlen;
    out[i++] = 0u;
    out[i++] = a640_pm4_type4(0xb800u, 1u);     /* SP_VS_CONST_CONFIG */
    out[i++] = (((p->vs_constlen_vec4s + 3u) >> 2) & 0xffu) | (1u << 8);

    /* VPC + PC linkage */
    out[i++] = a640_pm4_type4(0x9301u, 1u);     /* VPC_VS_CNTL */
    out[i++] = (p->stride_in_vpc & 0xffu) |
               ((p->pos_loc & 0xffu) << 8) |
               ((p->psize_loc & 0xffu) << 16);
    out[i++] = a640_pm4_type4(0x9101u, 1u);     /* VPC_VS_CLIP_CULL_CNTL */
    out[i++] = (0xffu << 16) | (0xffu << 24);
    out[i++] = a640_pm4_type4(0x9104u, 1u);     /* VPC_VS_SIV_CNTL */
    out[i++] = 0xffu | (0xffu << 8);
    out[i++] = a640_pm4_type4(0x9b01u, 1u);     /* PC_VS_CNTL */
    out[i++] = p->stride_in_vpc & 0xffu;
    out[i++] = a640_pm4_type4(0x9304u, 1u);     /* VPC_PS_CNTL */
    out[i++] = (p->num_nonpos_var & 0xffu) |
               ((p->primid_loc & 0xffu) << 8) |
               ((p->num_nonpos_var ? 1u : 0u) << 16) |
               ((p->viewid_loc & 0xffu) << 24);
    out[i++] = a640_pm4_type4(0x9200u, 8u);     /* VPC_VARYING_INTERP_MODE[0..7] */
    for (uint32_t k = 0; k < 8u; ++k) out[i++] = p->vpc_interp_mode[k];
    out[i++] = a640_pm4_type4(0x9208u, 8u);     /* VPC_VARYING_REPLACE_MODE[0..7] */
    for (uint32_t k = 0; k < 8u; ++k) out[i++] = p->vpc_ps_repl_mode[k];
    out[i++] = a640_pm4_type4(0x9212u, 4u);     /* VPC_VARYING_LM_TRANSFER_CNTL[0..3] */
    for (uint32_t k = 0; k < 4u; ++k) out[i++] = ~p->varmask[k];

    /* FS state */
    const uint32_t fs_instrlen = p->fs_instrlen ? p->fs_instrlen : 1u;
    const uint32_t fs_thrsz = p->fs_double_threadsize ? 1u : 0u;
    out[i++] = a640_pm4_type4(0xa980u, 1u);     /* SP_PS_CNTL_0 */
    out[i++] = ((p->fs_half_fp & 0x3fu) << 1) |
               ((p->fs_full_fp & 0x3fu) << 7) |
               ((p->fs_branchstack & 0x7fu) << 13) |
               (fs_thrsz << 20) |
               ((p->num_nonpos_var ? 1u : 0u) << 22) |
               (1u << 24) |                     /* INOUTREGOVERLAP */
               ((p->fs_merged_regs ? 1u : 0u) << 31);
    out[i++] = a640_pm4_type4(0xa982u, 7u);     /* PC_OFF, BASE, PVT_MEM_PARAM/BASE/SIZE */
    out[i++] = 0u;
    out[i++] = (uint32_t)(p->fs_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->fs_gpu_va >> 32);
    out[i++] = 0u; out[i++] = 0u; out[i++] = 0u; out[i++] = 0u;
    out[i++] = a640_pm4_type4(0xa9a9u, 1u);     /* SP_PS_PVT_MEM_STACK_OFFSET */
    out[i++] = 0u;
    uint32_t ps_cfg = p->fs_desc_table_gpu_va ? 0x10fu : (1u << 8);
    if (p->fs_bindful_tex_cnt > 0u) {
        ps_cfg |= ((p->fs_bindful_tex_cnt & 0xffu) << 9);
    }
    if (p->fs_bindful_samp_cnt > 0u) {
        ps_cfg |= ((p->fs_bindful_samp_cnt & 0x1fu) << 17);
    }
    out[i++] = a640_pm4_type4(0xab04u, 2u);     /* SP_PS_CONFIG, INSTR_SIZE */
    out[i++] = ps_cfg;
    out[i++] = fs_instrlen;
    out[i++] = a640_pm4_type4(0xbb10u, 1u);     /* SP_PS_CONST_CONFIG */
    out[i++] = (((p->fs_constlen_vec4s + 3u) >> 2) & 0xffu) | (1u << 8);
    out[i++] = a640_pm4_type4(0xa98cu, 1u);     /* SP_PS_OUTPUT_CNTL */
    out[i++] = (0xfcu << 8) | (0xfcu << 16) | (0xfcu << 24);
    out[i++] = a640_pm4_type4(0xa98eu, 1u);     /* SP_PS_OUTPUT[0] */
    out[i++] = (p->fs_mrt0_regid & 0xffu) | (p->fs_mrt0_half ? (1u << 8) : 0u);
    const uint32_t npf = p->fs_num_sampler_prefetch <= A640_MAX_SAMPLER_PREFETCH ?
                         p->fs_num_sampler_prefetch : A640_MAX_SAMPLER_PREFETCH;
    out[i++] = a640_pm4_type4(0xa99eu, 1u);     /* SP_PS_INITIAL_TEX_LOAD_CNTL */
    out[i++] = (npf & 0x7u) |
               ((p->fs_ij_persp_pix_regid == 0xfcu) ? (1u << 3) : 0u) |
               ((p->fs_prefetch_end_of_quad ? 1u : 0u) << 4);
    if (npf > 0u) {
        out[i++] = a640_pm4_type4(0xa99fu, npf); /* SP_PS_INITIAL_TEX_LOAD_CMD[0..npf-1] */
        for (uint32_t k = 0; k < npf; ++k) {
            const struct a640_sampler_prefetch *pf = &p->fs_sampler_prefetch[k];
            const uint32_t cmd = ((uint32_t)pf->tex_opc + 1u) & 0x7u; /* 0 -> TEX_PREFETCH_SAM (1) */
            out[i++] = ((uint32_t)pf->src & 0x7fu) |
                       (((uint32_t)pf->samp_id & 0xfu) << 7) |
                       (((uint32_t)pf->tex_id & 0x1fu) << 11) |
                       (((uint32_t)pf->dst & 0x3fu) << 16) |
                       (((uint32_t)pf->wrmask & 0xfu) << 22) |
                       ((pf->half_precision ? 1u : 0u) << 26) |
                       ((pf->bindless ? 1u : 0u) << 28) |
                       (cmd << 29);
        }
        out[i++] = a640_pm4_type4(0xa9a3u, npf); /* SP_PS_INITIAL_TEX_INDEX_CMD[0..npf-1] */
        for (uint32_t k = 0; k < npf; ++k) {
            const struct a640_sampler_prefetch *pf = &p->fs_sampler_prefetch[k];
            out[i++] = ((uint32_t)pf->samp_bindless_id & 0xffffu) |
                       (((uint32_t)pf->tex_bindless_id & 0xffffu) << 16);
        }
    }
    out[i++] = a640_pm4_type4(0xb980u, 1u);     /* SP_PS_WAVE_CNTL */
    out[i++] = fs_thrsz | (p->num_nonpos_var ? 2u : 0u);
    out[i++] = a640_pm4_type4(0xb983u, 4u);     /* SP_REG_PROG_ID_0..3 */
    out[i++] = 0xfcfcfcfcu;
    out[i++] = (p->fs_ij_persp_pix_regid & 0xffu) | 0xfcfcfc00u;
    const uint32_t xy_coord = p->fs_fragcoord_compmask ? (p->fs_coord_xy_regid & 0xffu) : 0xfcu;
    const uint32_t zw_coord = p->fs_fragcoord_compmask ? (p->fs_coord_zw_regid & 0xffu) : 0xfcu;
    out[i++] = 0xfcfcu | (xy_coord << 16) | (zw_coord << 24);
    out[i++] = 0xfcfcfcfcu;

    const uint32_t has_ij = (p->fs_ij_persp_pix_regid != 0xfcu || npf > 0u) ? 1u : 0u;
    const uint32_t coord_mask = (p->fs_fragcoord_compmask & 0xfu) << 6;
    out[i++] = a640_pm4_type4(0x8005u, 1u);     /* GRAS_CL_INTERP_CNTL */
    out[i++] = has_ij | coord_mask;
    out[i++] = a640_pm4_type4(0x8809u, 3u);     /* RB_INTERP_CNTL, RB_PS_INPUT_CNTL, RB_PS_OUTPUT_CNTL */
    out[i++] = has_ij | coord_mask | (p->num_nonpos_var ? (1u << 10) : 0u);
    out[i++] = 0u;
    out[i++] = 0u;

    /* Bindful FS texture/sampler tables (e.g. [[color(0)]] framebuffer fetch) */
    if (p->fs_bindful_tex_cnt > 0u || p->fs_bindful_samp_cnt > 0u) {
        const uint64_t b_samp = p->fs_bindful_samp_va & ~0xfull;
        const uint64_t b_tex = p->fs_bindful_tex_va & ~0x3full;
        out[i++] = a640_pm4_type4(0xa9e0u, 2u); /* SP_PS_SAMPLER_BASE */
        out[i++] = (uint32_t)(b_samp & 0xffffffffull);
        out[i++] = (uint32_t)(b_samp >> 32);
        out[i++] = a640_pm4_type4(0xa9e4u, 2u); /* SP_PS_TEXMEMOBJ_BASE */
        out[i++] = (uint32_t)(b_tex & 0xffffffffull);
        out[i++] = (uint32_t)(b_tex >> 32);
        out[i++] = a640_pm4_type4(0xa9a7u, 1u); /* SP_PS_TSIZE */
        out[i++] = p->fs_bindful_tex_cnt & 0xffu;
        if (b_samp && p->fs_bindful_samp_cnt > 0u) {
            out[i++] = a640_pm4_type7(0x34u, 3u); /* CP_LOAD_STATE6_FRAG: ST6_SHADER=0, SS6_INDIRECT=2, SB6_FS_TEX=4 */
            out[i++] = (0u << 14) | (2u << 16) | (0x4u << 18) | ((p->fs_bindful_samp_cnt & 0x3ffu) << 22);
            out[i++] = (uint32_t)(b_samp & 0xffffffffull);
            out[i++] = (uint32_t)(b_samp >> 32);
        }
        if (b_tex && p->fs_bindful_tex_cnt > 0u) {
            out[i++] = a640_pm4_type7(0x34u, 3u); /* CP_LOAD_STATE6_FRAG: ST6_CONSTANTS=1, SS6_INDIRECT=2, SB6_FS_TEX=4 */
            out[i++] = (1u << 14) | (2u << 16) | (0x4u << 18) | ((p->fs_bindful_tex_cnt & 0x3ffu) << 22);
            out[i++] = (uint32_t)(b_tex & 0xffffffffull);
            out[i++] = (uint32_t)(b_tex >> 32);
        }
    }

    /* GFX bindless bases: set 0 (VS) -> 0xab10/0xbb20, set 1 (FS) -> 0xab12/0xbb22 */
    if (p->vs_desc_table_gpu_va) {
        const uint64_t b0 = (p->vs_desc_table_gpu_va & ~0x3full) | 3ull;
        out[i++] = a640_pm4_type4(0xab10u, 2u); /* SP_GFX_BINDLESS_BASE[0] */
        out[i++] = (uint32_t)(b0 & 0xffffffffull);
        out[i++] = (uint32_t)(b0 >> 32);
        out[i++] = a640_pm4_type4(0xbb20u, 2u); /* HLSQ_BINDLESS_BASE[0] */
        out[i++] = (uint32_t)(b0 & 0xffffffffull);
        out[i++] = (uint32_t)(b0 >> 32);
    }
    if (p->fs_desc_table_gpu_va) {
        const uint64_t b1 = (p->fs_desc_table_gpu_va & ~0x3full) | 3ull;
        out[i++] = a640_pm4_type4(0xab12u, 2u); /* SP_GFX_BINDLESS_BASE[1] */
        out[i++] = (uint32_t)(b1 & 0xffffffffull);
        out[i++] = (uint32_t)(b1 >> 32);
        out[i++] = a640_pm4_type4(0xbb22u, 2u); /* HLSQ_BINDLESS_BASE[1] */
        out[i++] = (uint32_t)(b1 & 0xffffffffull);
        out[i++] = (uint32_t)(b1 >> 32);
    }

    /* Load VS shader, immediates, and embedded consts UBO via CP_LOAD_STATE6_GEOM (0x32), SB6_VS_SHADER (0x8) */
    out[i++] = a640_pm4_type7(0x32u, 3u);
    out[i++] = (0u << 14) | (2u << 16) | (0x8u << 18) | (vs_instrlen << 22);
    out[i++] = (uint32_t)(p->vs_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->vs_gpu_va >> 32);
    if (p->vs_imm_words && p->vs_imm_word_count >= 4u) {
        const uint32_t nvec4 = p->vs_imm_word_count / 4u;
        const uint32_t ndw = nvec4 * 4u;
        out[i++] = a640_pm4_type7(0x32u, 3u + ndw);
        out[i++] = (p->vs_imm_const_off_vec4 & 0x3fffu) |
                   (1u << 14) | (0u << 16) | (0x8u << 18) | (nvec4 << 22);
        out[i++] = 0u;
        out[i++] = 0u;
        for (uint32_t k = 0; k < ndw; ++k) out[i++] = p->vs_imm_words[k];
    }
    const uint32_t n_vs_ubo = p->vs_ubo_count <= A640_MAX_DIRECT_UBOS ? p->vs_ubo_count : A640_MAX_DIRECT_UBOS;
    for (uint32_t k = 0; k < n_vs_ubo; ++k) {
        const struct a640_ubo_binding *ub = &p->vs_ubos[k];
        if (!ub->gpu_va || !ub->size_bytes) continue;
        uint32_t ubo_dw[2];
        a640_pack_ubo_desc_dw(ub->gpu_va, ub->size_bytes, ubo_dw);
        out[i++] = a640_pm4_type7(0x32u, 5u);
        out[i++] = (ub->slot & 0x3fffu) |
                   (2u << 14) | (0u << 16) | (0x8u << 18) | (1u << 22); /* ST6_UBO, SS6_DIRECT */
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = ubo_dw[0];
        out[i++] = ubo_dw[1];
    }

    /* Load FS shader, immediates, and direct UBOs via CP_LOAD_STATE6_FRAG (0x34), SB6_FS_SHADER (0xc) */
    out[i++] = a640_pm4_type7(0x34u, 3u);
    out[i++] = (0u << 14) | (2u << 16) | (0xcu << 18) | (fs_instrlen << 22);
    out[i++] = (uint32_t)(p->fs_gpu_va & 0xffffffffull);
    out[i++] = (uint32_t)(p->fs_gpu_va >> 32);
    if (p->fs_imm_words && p->fs_imm_word_count >= 4u) {
        const uint32_t nvec4 = p->fs_imm_word_count / 4u;
        const uint32_t ndw = nvec4 * 4u;
        out[i++] = a640_pm4_type7(0x34u, 3u + ndw);
        out[i++] = (p->fs_imm_const_off_vec4 & 0x3fffu) |
                   (1u << 14) | (0u << 16) | (0xcu << 18) | (nvec4 << 22);
        out[i++] = 0u;
        out[i++] = 0u;
        for (uint32_t k = 0; k < ndw; ++k) out[i++] = p->fs_imm_words[k];
    }
    const uint32_t n_fs_ubo = p->fs_ubo_count <= A640_MAX_DIRECT_UBOS ? p->fs_ubo_count : A640_MAX_DIRECT_UBOS;
    for (uint32_t k = 0; k < n_fs_ubo; ++k) {
        const struct a640_ubo_binding *ub = &p->fs_ubos[k];
        if (!ub->gpu_va || !ub->size_bytes) continue;
        uint32_t ubo_dw[2];
        a640_pack_ubo_desc_dw(ub->gpu_va, ub->size_bytes, ubo_dw);
        out[i++] = a640_pm4_type7(0x34u, 5u);
        out[i++] = (ub->slot & 0x3fffu) |
                   (2u << 14) | (0u << 16) | (0xcu << 18) | (1u << 22); /* ST6_UBO, SS6_DIRECT */
        out[i++] = 0u;
        out[i++] = 0u;
        out[i++] = ubo_dw[0];
        out[i++] = ubo_dw[1];
    }

    /* CP_DRAW_INDX_OFFSET (0x38) */
    const uint32_t prim = p->prim_type ? p->prim_type : 4u; /* DI_PT_TRILIST */
    const uint32_t ninst = p->instance_count ? p->instance_count : 1u;
    if (p->indexed && p->index_gpu_va != 0 && p->index_count > 0) {
        const uint32_t idx_sz = p->index_type_32 ? 2u : 1u; /* INDEX4_SIZE_32_BIT=2, 16_BIT=1 */
        out[i++] = a640_pm4_type7(0x38u, 7u);
        out[i++] = prim | (0u << 6) | (idx_sz << 10); /* DI_SRC_SEL_DMA=0 */
        out[i++] = ninst;
        out[i++] = p->index_count;
        out[i++] = p->first_index;
        out[i++] = (uint32_t)(p->index_gpu_va & 0xffffffffull);
        out[i++] = (uint32_t)(p->index_gpu_va >> 32);
        out[i++] = p->max_indices ? p->max_indices : p->index_count;
    } else {
        out[i++] = a640_pm4_type7(0x38u, 3u);
        out[i++] = prim | (2u << 6); /* DI_SRC_SEL_AUTO_INDEX=2 */
        out[i++] = ninst;
        out[i++] = p->vertex_count;
    }

    /* Flush color cache TS (always 4 words!) + WAIT_MEM_WRITES + WFI */
    if (!p->skip_post_flush) {
        i += a640_emit_color_flush_wfi(out + i, cap - i, p->ts_gpu_va, p->ts_val);
    }
    return i;
}

#endif /* CEPHEUS_A640_PM4_USER_H */

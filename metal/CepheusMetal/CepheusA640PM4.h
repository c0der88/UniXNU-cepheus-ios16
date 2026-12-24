/*
 * Minimal Adreno 640 PM4 command-stream emitter for CepheusMetal.
 * Register offsets and bitfields from Mesa freedreno/registers/adreno/a6xx.xml
 * and adreno_pm4.xml (MIT).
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

/*
 * Emit an Adreno 640 hardware 2D solid-color fill into a linear FMT6_8_8_8_8_UNORM
 * destination buffer (e.g. an imported BGRA8 IOSurface).
 * With color swap WZYX (0), DW0..DW3 map to bytes [0..3] = [b, g, r, a]
 * (little-endian uint32 0xAARRGGBB).
 * Needs capacity >= 48 dwords. Returns dwords written.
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
    uint32_t i = 0;

    /* CP_SET_MARKER: RM6_BLIT2DSCALE (12 = 0xc) */
    out[i++] = a640_pm4_type7(0x65u, 1u);
    out[i++] = 0x0000000cu;

    /* RB_CCU_CNTL (0x8e07): A640 1 MiB GMEM, color @ 0xe0000 (128K), depth @ 0xd0000 (64K) */
    out[i++] = a640_pm4_type4(0x8e07u, 1u);
    out[i++] = 0x700d0400u;

    /* PC_CCU_INVALIDATE_COLOR (0x19) + CP_WAIT_FOR_IDLE */
    out[i++] = a640_pm4_type7(0x46u, 1u);
    out[i++] = 0x19u;
    out[i++] = a640_pm4_type7(0x26u, 0u);

    /* SOLID_COLOR (bit 7) | FMT6_8_8_8_8_UNORM (0x30 << 8) | MASK=0xf (<<20) | R2D_UNORM8 (0) */
    const uint32_t blt_cntl = (1u << 7) | (0x30u << 8) | (0xfu << 20);
    out[i++] = a640_pm4_type4(0x8c00u, 1u); /* RB_A2D_BLT_CNTL */
    out[i++] = blt_cntl;
    out[i++] = a640_pm4_type4(0x8400u, 1u); /* GRAS_A2D_BLT_CNTL */
    out[i++] = blt_cntl;
    out[i++] = a640_pm4_type4(0x8c01u, 1u); /* RB_A2D_PIXEL_CNTL */
    out[i++] = 0u;

    /* RB_A2D_DEST_BUFFER_INFO (0x8c17), BASE_LO/HI (0x8c18..0x8c19), PITCH (0x8c1a) */
    out[i++] = a640_pm4_type4(0x8c17u, 4u);
    out[i++] = 0x30u; /* FMT6_8_8_8_8_UNORM | TILE6_LINEAR | WZYX */
    out[i++] = (uint32_t)dst_gpu_va;
    out[i++] = (uint32_t)(dst_gpu_va >> 32);
    out[i++] = bytes_per_row >> 6;

    /* RB_A2D_CLEAR_COLOR_DW0..DW3 (0x8c2c..0x8c2f) */
    out[i++] = a640_pm4_type4(0x8c2cu, 4u);
    out[i++] = b;
    out[i++] = g;
    out[i++] = r;
    out[i++] = a;

    /* GRAS_A2D_SRC_XMIN..YMAX (0x8401..0x8404) */
    out[i++] = a640_pm4_type4(0x8401u, 4u);
    out[i++] = 0u;
    out[i++] = 0u;
    out[i++] = 0u;
    out[i++] = 0u;

    /* GRAS_A2D_DEST_TL..BR (0x8405..0x8406) */
    out[i++] = a640_pm4_type4(0x8405u, 2u);
    out[i++] = 0u;
    out[i++] = ((height - 1u) << 16) | (width - 1u);

    /* CP_BLIT (0x2c): BLIT_OP_SCALE (3) */
    out[i++] = a640_pm4_type7(0x2cu, 1u);
    out[i++] = 0x00000003u;

    /* CP_EVENT_WRITE (0x46): PC_CCU_FLUSH_COLOR_TS (0x1d) */
    out[i++] = a640_pm4_type7(0x46u, 4u);
    out[i++] = 0x1du;
    out[i++] = (uint32_t)flush_scratch_va;
    out[i++] = (uint32_t)(flush_scratch_va >> 32);
    out[i++] = flush_val;

    /* CP_WAIT_MEM_WRITES (0x12) + CP_WAIT_FOR_IDLE (0x26) */
    out[i++] = a640_pm4_type7(0x12u, 0u);
    out[i++] = a640_pm4_type7(0x26u, 0u);

    return i;
}

#endif /* CEPHEUS_A640_PM4_USER_H */

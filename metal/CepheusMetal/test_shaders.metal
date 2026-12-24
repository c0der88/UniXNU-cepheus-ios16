#include <metal_stdlib>
using namespace metal;

kernel void cepheus_compute_scale(
    device const uint *in_buf [[buffer(0)]],
    device uint *out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    out_buf[gid] = in_buf[gid] * 3u + 7u;
}

struct TriOut {
    float4 position [[position]];
    float4 color;
};

vertex TriOut cepheus_tri_vs(uint vid [[vertex_id]])
{
    const float2 pos[3] = {
        float2(-0.8f, -0.8f),
        float2( 0.8f, -0.8f),
        float2( 0.0f,  0.8f),
    };
    const float4 col[3] = {
        float4(1.0f, 0.2f, 0.2f, 1.0f),
        float4(0.2f, 1.0f, 0.2f, 1.0f),
        float4(0.2f, 0.4f, 1.0f, 1.0f),
    };
    TriOut out;
    out.position = float4(pos[vid], 0.0f, 1.0f);
    out.color = col[vid];
    return out;
}

fragment float4 cepheus_tri_fs(TriOut in [[stage_in]])
{
    return in.color;
}

struct TexQuadOut {
    float4 position [[position]];
    float2 uv;
};

struct CepheusQuadTint {
    float4 tint;
};

vertex TexQuadOut cepheus_tex_quad_vs(uint vid [[vertex_id]])
{
    const float2 pos[4] = {
        float2(-0.5f, -0.5f),
        float2( 0.5f, -0.5f),
        float2(-0.5f,  0.5f),
        float2( 0.5f,  0.5f),
    };
    const float2 uvs[4] = {
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f),
    };
    TexQuadOut out;
    out.position = float4(pos[vid], 0.0f, 1.0f);
    out.uv = uvs[vid];
    return out;
}

fragment float4 cepheus_tex_quad_fs(
    TexQuadOut in [[stage_in]],
    constant CepheusQuadTint &u [[buffer(0)]],
    texture2d<float> tex [[texture(0)]],
    sampler samp [[sampler(0)]])
{
    return tex.sample(samp, in.uv) * u.tint;
}

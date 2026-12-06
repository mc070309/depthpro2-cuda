#include "depthpro2/ops.hpp"
#include "blackwell/mxfp8.hpp"

#include <cmath>

namespace depthpro2 {

namespace {

__device__ __forceinline__ float group4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float group4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(bf16 a, bf16 b) {
    __nv_bfloat162 p{a, b};
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t pack_f2_bf16_u32(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// =============================================================================
// Blackwell Native mma.sync.aligned.m16n8k32.e4m3 Rectangular & Batched FP8 FlashAttention (d=64)
// Directly outputs cuBLASLt 128x4 swizzled MXFP8 (out_fp8 + out_sf) with ZERO intermediate BF16!
// =============================================================================
__global__ void rect_flash_attn_d64_fp8_mxfp8_out_kernel(
    const fp8_e4m3* __restrict__ q,
    const fp8_e4m3* __restrict__ k,
    const fp8_e4m3* __restrict__ v,
    const float*    __restrict__ q_scale,
    const float*    __restrict__ k_scale,
    const float*    __restrict__ v_scale,
    fp8_e4m3*       __restrict__ out_fp8,
    uint8_t*        __restrict__ out_sf,
    int32_t q_len, int32_t kv_len, int32_t num_heads, float attn_scale) {

    constexpr int kHeadDim = 64;
    constexpr int kThreads = 128;
    constexpr int kBr = 64;
    constexpr int kBc = 64;
    constexpr int kDK32 = kHeadDim / 32; // 2
    constexpr int kDN8  = kHeadDim / 8;  // 8
    constexpr int kKN8  = kBc / 8;       // 8
    constexpr int kKK32 = kBc / 32;      // 2
    constexpr int kSmemStride = kHeadDim + 16; // 80 bytes (16-byte aligned!)
    constexpr int kVtStride   = kBc + 4;       // 68 bytes (4-byte aligned, bank-conflict free!)

    __shared__ alignas(16) fp8_e4m3 s_k[kBc * kSmemStride];
    __shared__ alignas(16) fp8_e4m3 s_vt[kHeadDim * kVtStride]; // pre-transposed & MMA-packed V!
    __shared__ float s_ks[kBc];
    __shared__ float s_vs[kBc];

    const int q_block_start = blockIdx.x * kBr;
    const int head_q        = blockIdx.y;
    const int batch_idx     = blockIdx.z;
    if (q_block_start >= q_len) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int r0 = q_block_start + wid * 16 + gid;
    const int r1 = r0 + 8;
    const bool r0_valid = (r0 < q_len);
    const bool r1_valid = (r1 < q_len);

    const int64_t q_tok_off = static_cast<int64_t>(batch_idx) * q_len;
    const int64_t k_tok_off = static_cast<int64_t>(batch_idx) * kv_len;

    const fp8_e4m3* q_batch  = q + q_tok_off * num_heads * kHeadDim;
    const fp8_e4m3* k_batch  = k + k_tok_off * num_heads * kHeadDim;
    const fp8_e4m3* v_batch  = v + k_tok_off * num_heads * kHeadDim;
    const float*    qs_batch = q_scale + q_tok_off * num_heads;
    const float*    ks_batch = k_scale + k_tok_off * num_heads;
    const float*    vs_batch = v_scale + k_tok_off * num_heads;

    const float sq0 = (r0_valid ? qs_batch[static_cast<int64_t>(r0) * num_heads + head_q] : 0.0f) * attn_scale;
    const float sq1 = (r1_valid ? qs_batch[static_cast<int64_t>(r1) * num_heads + head_q] : 0.0f) * attn_scale;

    uint32_t q_frag[kDK32][4];
    const int64_t q_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dk = 0; dk < kDK32; ++dk) {
        const int c0 = dk * 32 + tid * 4;
        const int c1 = c0 + 16;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float v_scale_run = 0.0f;

    constexpr int kVecPerRow = kHeadDim / 16; // 4 uint4 per row (64 FP8 bytes)
    constexpr int kTotalVecs = kBc * kVecPerRow; // 256

    for (int k_base = 0; k_base < kv_len; k_base += kBc) {
        const int tile_len = min(kBc, kv_len - k_base);
        #pragma unroll
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 16;
            const int dst_k = (r & 0x30) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
            if (r < tile_len) {
                const int64_t kv_off = (static_cast<int64_t>(k_base + r) * num_heads + head_q) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k_batch + kv_off);
                kv_v    = *reinterpret_cast<const uint4*>(v_batch + kv_off);
            } else {
                *sk_dst = kv_v;
            }
            const fp8_e4m3* vb = reinterpret_cast<const fp8_e4m3*>(&kv_v);
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_vt[(v_col + c) * kVtStride + dst_k] = vb[c];
            }
        }
        if (threadIdx.x < kBc) {
            const int r = threadIdx.x;
            if (r < tile_len) {
                const int64_t h_idx = static_cast<int64_t>(k_base + r) * num_heads + head_q;
                s_ks[r] = ks_batch[h_idx];
                s_vs[r] = vs_batch[h_idx];
            } else {
                s_ks[r] = 0.0f; s_vs[r] = 0.0f;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;

        #pragma unroll
        for (int dk = 0; dk < kDK32; ++dk) {
            const int d0 = dk * 32 + tid * 4;
            const int d1 = d0 + 16;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const fp8_e4m3* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k32_e4m3(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0 = kn * 8 + tid * 2;
            const int col0 = k_base + c0;
            const int col1 = col0 + 1;
            s_frag[kn][0] = (col0 < kv_len) ? (s_frag[kn][0] * sq0 * s_ks[c0])     : -1e30f;
            s_frag[kn][1] = (col1 < kv_len) ? (s_frag[kn][1] * sq0 * s_ks[c0 + 1]) : -1e30f;
            s_frag[kn][2] = (col0 < kv_len) ? (s_frag[kn][2] * sq1 * s_ks[c0])     : -1e30f;
            s_frag[kn][3] = (col1 < kv_len) ? (s_frag[kn][3] * sq1 * s_ks[c0 + 1]) : -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        float vs_local = 0.0f;
        #pragma unroll
        for (int r = lane; r < kBc; r += 32) vs_local = fmaxf(vs_local, s_vs[r]);
        const float v_scale_tile = fmaxf(warp_max(vs_local), 1e-12f);
        const float v_scale_new  = fmaxf(v_scale_run, v_scale_tile);
        const float v_ratio      = (v_scale_run > 0.0f) ? (v_scale_run / v_scale_new) : 0.0f;
        const float inv_vs_new   = 448.0f / v_scale_new;

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? __expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? __expf(m1 - m1_new) : 1.0f;
        const float os0 = alpha0 * v_ratio, os1 = alpha1 * v_ratio;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= os0; o_frag[dn][1] *= os0;
            o_frag[dn][2] *= os1; o_frag[dn][3] *= os1;
        }

        uint32_t p_frag[kKK32][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int kn0 = kk * 4, kn1 = kn0 + 1, kn2 = kn0 + 2, kn3 = kn0 + 3;
            const int c0  = kk * 32 + tid * 2;
            const float vs0 = s_vs[c0] * inv_vs_new,      vs1 = s_vs[c0 + 1] * inv_vs_new;
            const float vs2 = s_vs[c0 + 8] * inv_vs_new,  vs3 = s_vs[c0 + 9] * inv_vs_new;
            const float vs4 = s_vs[c0 + 16] * inv_vs_new, vs5 = s_vs[c0 + 17] * inv_vs_new;
            const float vs6 = s_vs[c0 + 24] * inv_vs_new, vs7 = s_vs[c0 + 25] * inv_vs_new;

            const float p00 = (s_frag[kn0][0] > -1e29f) ? __expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? __expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? __expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? __expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p04 = (s_frag[kn2][0] > -1e29f) ? __expf(s_frag[kn2][0] - m0_new) : 0.0f;
            const float p05 = (s_frag[kn2][1] > -1e29f) ? __expf(s_frag[kn2][1] - m0_new) : 0.0f;
            const float p06 = (s_frag[kn3][0] > -1e29f) ? __expf(s_frag[kn3][0] - m0_new) : 0.0f;
            const float p07 = (s_frag[kn3][1] > -1e29f) ? __expf(s_frag[kn3][1] - m0_new) : 0.0f;

            const float p10 = (s_frag[kn0][2] > -1e29f) ? __expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? __expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? __expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? __expf(s_frag[kn1][3] - m1_new) : 0.0f;
            const float p14 = (s_frag[kn2][2] > -1e29f) ? __expf(s_frag[kn2][2] - m1_new) : 0.0f;
            const float p15 = (s_frag[kn2][3] > -1e29f) ? __expf(s_frag[kn2][3] - m1_new) : 0.0f;
            const float p16 = (s_frag[kn3][2] > -1e29f) ? __expf(s_frag[kn3][2] - m1_new) : 0.0f;
            const float p17 = (s_frag[kn3][3] > -1e29f) ? __expf(s_frag[kn3][3] - m1_new) : 0.0f;

            l0_tile += ((p00 + p01) + (p02 + p03)) + ((p04 + p05) + (p06 + p07));
            l1_tile += ((p10 + p11) + (p12 + p13)) + ((p14 + p15) + (p16 + p17));

            p_frag[kk][0] = pack_f4_e4m3_u32(p00 * vs0, p01 * vs1, p02 * vs2, p03 * vs3);
            p_frag[kk][1] = pack_f4_e4m3_u32(p10 * vs0, p11 * vs1, p12 * vs2, p13 * vs3);
            p_frag[kk][2] = pack_f4_e4m3_u32(p04 * vs4, p05 * vs5, p06 * vs6, p07 * vs7);
            p_frag[kk][3] = pack_f4_e4m3_u32(p14 * vs4, p15 * vs5, p16 * vs6, p17 * vs7);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;
        v_scale_run = v_scale_new;

        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int k_off0 = kk * 32 + tid * 4;
            const int k_off1 = k_off0 + 16;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const fp8_e4m3* vr = s_vt + d_col * kVtStride;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(vr + k_off0);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(vr + k_off1);
                mma_m16n8k32_e4m3(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float out_s0 = (l0 > 0.0f) ? (v_scale_run / (448.0f * l0)) : 0.0f;
    const float out_s1 = (l1 > 0.0f) ? (v_scale_run / (448.0f * l1)) : 0.0f;
    const int32_t g_r0 = batch_idx * q_len + r0;
    const int32_t g_r1 = batch_idx * q_len + r1;
    const int64_t o_r0_base = (static_cast<int64_t>(g_r0) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(g_r1) * num_heads + head_q) * kHeadDim;

    const int32_t k_tiles = ((num_heads * kHeadDim) / 32 + 3) / 4;
    const int32_t kb_head = (head_q * kHeadDim) / 32;
    #pragma unroll
    for (int kb_l = 0; kb_l < 2; ++kb_l) {
        const int dn0 = kb_l * 4;
        float v0[8], v1[8];
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[2 * j]     = o_frag[dn0 + j][0] * out_s0;
            v0[2 * j + 1] = o_frag[dn0 + j][1] * out_s0;
            v1[2 * j]     = o_frag[dn0 + j][2] * out_s1;
            v1[2 * j + 1] = o_frag[dn0 + j][3] * out_s1;
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * j]), fabsf(v0[2 * j + 1])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * j]), fabsf(v1[2 * j + 1])));
        }
        const uint8_t e0 = blackwell::mxfp8_amax_to_ue8m0(group4_max(amax0));
        const uint8_t e1 = blackwell::mxfp8_amax_to_ue8m0(group4_max(amax1));
        const float inv0 = blackwell::mxfp8_ue8m0_to_inv_scale(e0);
        const float inv1 = blackwell::mxfp8_ue8m0_to_inv_scale(e1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = (dn0 + j) * 8 + tid * 2;
            if (r0_valid) {
                *reinterpret_cast<uint16_t*>(out_fp8 + o_r0_base + col) =
                    __nv_fp8x2_e4m3(make_float2(v0[2 * j] * inv0, v0[2 * j + 1] * inv0)).__x;
            }
            if (r1_valid) {
                *reinterpret_cast<uint16_t*>(out_fp8 + o_r1_base + col) =
                    __nv_fp8x2_e4m3(make_float2(v1[2 * j] * inv1, v1[2 * j + 1] * inv1)).__x;
            }
        }
        if (tid == 0) {
            if (r0_valid) out_sf[blackwell::mxfp8_sf_offset(g_r0, kb_head + kb_l, k_tiles)] = e0;
            if (r1_valid) out_sf[blackwell::mxfp8_sf_offset(g_r1, kb_head + kb_l, k_tiles)] = e1;
        }
    }
}

// =============================================================================
// Blackwell PTX mma.sync.aligned.m16n8k16.bf16 Rectangular & Batched FlashAttention (d=64)
// Supports within-frame (q_len == kv_len), buffered cross-frame, AND Ring FIFO KVCache (q_len != kv_len)!
// =============================================================================
__global__ void rect_flash_attn_d64_bf16_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16*       __restrict__ out,
    int32_t q_len, int32_t kv_len, int32_t num_heads, float attn_scale) {

    constexpr int kHeadDim = 64;
    constexpr int kThreads = 128;
    constexpr int kBr = 64;
    constexpr int kBc = 64;
    constexpr int kSmemStride = 72; // +8 padding avoids SMEM bank conflicts, 16-byte aligned!
    constexpr int kDK16 = kHeadDim / 16; // 4
    constexpr int kDN8  = kHeadDim / 8;  // 8
    constexpr int kKN8  = kBc / 8;       // 8
    constexpr int kKK16 = kBc / 16;      // 4

    const int q_tile_base = blockIdx.x * kBr;
    const int head_q      = blockIdx.y;
    const int batch_idx   = blockIdx.z;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int r0 = q_tile_base + wid * 16 + gid;
    const int r1 = r0 + 8;
    const bool r0_valid = (r0 < q_len);
    const bool r1_valid = (r1 < q_len);

    const bf16* q_batch = q + static_cast<int64_t>(batch_idx) * q_len * num_heads * kHeadDim;
    const bf16* k_batch = k + static_cast<int64_t>(batch_idx) * kv_len * num_heads * kHeadDim;
    const bf16* v_batch = v + static_cast<int64_t>(batch_idx) * kv_len * num_heads * kHeadDim;
    bf16*       o_batch = out + static_cast<int64_t>(batch_idx) * q_len * num_heads * kHeadDim;

    uint32_t q_frag[kDK16][4];
    const int64_t q_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dk = 0; dk < kDK16; ++dk) {
        const int col0 = dk * 16 + tid * 2;
        const int col1 = col0 + 8;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r0_base + col0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r1_base + col0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r0_base + col1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q_batch + q_r1_base + col1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    __shared__ alignas(16) bf16 s_k[kBc * kSmemStride];
    __shared__ alignas(16) bf16 s_v[kBc * kSmemStride];

    constexpr int kVecPerRow = kHeadDim / 8; // 8 uint4 per row
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = 0; k_base < kv_len; k_base += kBc) {
        #pragma unroll
        for (int vi = threadIdx.x; vi < kTotalVecs; vi += kThreads) {
            const int r = vi / kVecPerRow;
            const int v_col = (vi % kVecPerRow) * 8;
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4* sv_dst = reinterpret_cast<uint4*>(s_v + r * kSmemStride + v_col);
            if (k_base + r < kv_len) {
                const int64_t kv_off = (static_cast<int64_t>(k_base + r) * num_heads + head_q) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k_batch + kv_off);
                *sv_dst = *reinterpret_cast<const uint4*>(v_batch + kv_off);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *sk_dst = z; *sv_dst = z;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK16; ++dk) {
            const int d0 = dk * 16 + tid * 2;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const bf16* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k16_bf16(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int col0 = k_base + kn * 8 + tid * 2;
            const int col1 = col0 + 1;
            s_frag[kn][0] = (col0 < kv_len) ? (s_frag[kn][0] * attn_scale) : -1e30f;
            s_frag[kn][1] = (col1 < kv_len) ? (s_frag[kn][1] * attn_scale) : -1e30f;
            s_frag[kn][2] = (col0 < kv_len) ? (s_frag[kn][2] * attn_scale) : -1e30f;
            s_frag[kn][3] = (col1 < kv_len) ? (s_frag[kn][3] * attn_scale) : -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 1.0f;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= alpha0; o_frag[dn][1] *= alpha0;
            o_frag[dn][2] *= alpha1; o_frag[dn][3] *= alpha1;
        }

        uint32_t p_frag[kKK16][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int kn0 = kk * 2, kn1 = kn0 + 1;
            const float p00 = (s_frag[kn0][0] > -1e29f) ? __expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? __expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? __expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? __expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p10 = (s_frag[kn0][2] > -1e29f) ? __expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? __expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? __expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? __expf(s_frag[kn1][3] - m1_new) : 0.0f;
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_frag[kk][0] = pack_f2_bf16_u32(p00, p01);
            p_frag[kk][1] = pack_f2_bf16_u32(p10, p11);
            p_frag[kk][2] = pack_f2_bf16_u32(p02, p03);
            p_frag[kk][3] = pack_f2_bf16_u32(p12, p13);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int k0 = kk * 16 + tid * 2;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const uint32_t vb0 = pack_bf16x2_u32(
                    s_v[(k0 + 0) * kSmemStride + d_col], s_v[(k0 + 1) * kSmemStride + d_col]);
                const uint32_t vb1 = pack_bf16x2_u32(
                    s_v[(k0 + 8) * kSmemStride + d_col], s_v[(k0 + 9) * kSmemStride + d_col]);
                mma_m16n8k16_bf16(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        const int col = dn * 8 + tid * 2;
        if (r0_valid) {
            *reinterpret_cast<uint32_t*>(o_batch + o_r0_base + col) =
                pack_f2_bf16_u32(o_frag[dn][0] * inv_l0, o_frag[dn][1] * inv_l0);
        }
        if (r1_valid) {
            *reinterpret_cast<uint32_t*>(o_batch + o_r1_base + col) =
                pack_f2_bf16_u32(o_frag[dn][2] * inv_l1, o_frag[dn][3] * inv_l1);
        }
    }
}

// =============================================================================
// Exact BF16 Attention for tiny FOVHead (dim=248, heads=4, head_dim=62, L <= 512)
// =============================================================================
__global__ void fov_head_attn_bf16_kernel(
    const bf16* __restrict__ qkv,
    bf16*       __restrict__ out,
    int32_t L, int32_t num_heads, int32_t head_dim, float attn_scale) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_idx = blockIdx.x * 4 + wid;
    const int h = blockIdx.y;
    if (q_idx >= L) return;

    const int C = num_heads * head_dim;
    const bf16* q_ptr = qkv + static_cast<int64_t>(q_idx) * (3 * C) + h * head_dim;

    float q0 = (lane < head_dim) ? __bfloat162float(q_ptr[lane]) * attn_scale : 0.0f;
    float q1 = (lane + 32 < head_dim) ? __bfloat162float(q_ptr[lane + 32]) * attn_scale : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    float m_run = -1e30f, l_run = 0.0f;

    for (int k_idx = 0; k_idx < L; ++k_idx) {
        const bf16* k_ptr = qkv + static_cast<int64_t>(k_idx) * (3 * C) + C + h * head_dim;
        const bf16* v_ptr = k_ptr + C;
        const float k0 = (lane < head_dim) ? __bfloat162float(k_ptr[lane]) : 0.0f;
        const float k1 = (lane + 32 < head_dim) ? __bfloat162float(k_ptr[lane + 32]) : 0.0f;
        const float score = warp_sum(q0 * k0 + q1 * k1);

        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 1.0f;
        const float p = __expf(score - m_new);
        l_run = l_run * alpha + p;
        o0 = o0 * alpha + p * ((lane < head_dim) ? __bfloat162float(v_ptr[lane]) : 0.0f);
        o1 = o1 * alpha + p * ((lane + 32 < head_dim) ? __bfloat162float(v_ptr[lane + 32]) : 0.0f);
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    bf16* o_ptr = out + static_cast<int64_t>(q_idx) * C + h * head_dim;
    if (lane < head_dim) o_ptr[lane] = __float2bfloat16(o0 * inv_l);
    if (lane + 32 < head_dim) o_ptr[lane + 32] = __float2bfloat16(o1 * inv_l);
}

} // namespace

void launch_rect_flash_attn_d64_fp8_mxfp8_out(
    const fp8_e4m3* q, const fp8_e4m3* k, const fp8_e4m3* v,
    const float* q_scale, const float* k_scale, const float* v_scale,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t B, int32_t q_len, int32_t kv_len, int32_t padded_M, int32_t num_heads,
    float attn_scale, cudaStream_t stream) {
    const dim3 grid((q_len + 63) / 64, num_heads, B);
    rect_flash_attn_d64_fp8_mxfp8_out_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, q_scale, k_scale, v_scale, out_fp8, out_sf, q_len, kv_len, num_heads, attn_scale);
    CUDA_CHECK(cudaGetLastError());
    const int32_t M = B * q_len;
    if (padded_M > M) {
        blackwell::launch_mxfp8_zero_pad_rows(out_fp8, out_sf, M, padded_M, num_heads * 64, stream);
    }
}

void launch_rect_flash_attn_d64_bf16(
    const bf16* q, const bf16* k, const bf16* v, bf16* out,
    int32_t B, int32_t q_len, int32_t kv_len, int32_t num_heads, float attn_scale, cudaStream_t stream) {
    const dim3 grid((q_len + 63) / 64, num_heads, B);
    rect_flash_attn_d64_bf16_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, out, q_len, kv_len, num_heads, attn_scale);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fov_head_attn_bf16(
    const bf16* qkv, bf16* out, int32_t L, int32_t num_heads, int32_t head_dim, float attn_scale, cudaStream_t stream) {
    const dim3 grid((L + 3) / 4, num_heads);
    fov_head_attn_bf16_kernel<<<grid, 128, 0, stream>>>(qkv, out, L, num_heads, head_dim, attn_scale);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace depthpro2

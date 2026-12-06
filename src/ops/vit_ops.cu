#include "depthpro2/ops.hpp"
#include "blackwell/mxfp8.hpp"

#include <cmath>

namespace depthpro2 {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// =============================================================================
// 1. ImageNet normalize + replicate pad to 32x + 16x16 patch unfold -> [T*gh*gw, 768]
// =============================================================================
__global__ void image_to_patches_bf16_kernel(
    const uint8_t* __restrict__ rgb_u8,
    bf16*          __restrict__ out,
    int32_t T, int32_t H, int32_t W, int32_t gh, int32_t gw) {
    const int64_t patch_idx = static_cast<int64_t>(blockIdx.x);
    const int32_t N = gh * gw;
    const int32_t t = static_cast<int32_t>(patch_idx / N);
    const int32_t rem = static_cast<int32_t>(patch_idx % N);
    const int32_t py = rem / gw;
    const int32_t px = rem % gw;
    if (t >= T) return;

    constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};

    const uint8_t* frame = rgb_u8 + static_cast<int64_t>(t) * H * W * 3;
    bf16* dst = out + patch_idx * 768;

    // 256 threads = 16x16 pixels in patch, each writes 3 RGB channels -> [ky, kx, c]
    const int32_t tid = threadIdx.x;
    const int32_t ky = tid >> 4;
    const int32_t kx = tid & 15;
    const int32_t sy = min(py * 16 + ky, H - 1);
    const int32_t sx = min(px * 16 + kx, W - 1);
    const int64_t src_off = (static_cast<int64_t>(sy) * W + sx) * 3;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = (static_cast<float>(frame[src_off + c]) * (1.0f / 255.0f) - mean[c]) * inv_std[c];
        dst[tid * 3 + c] = __float2bfloat16(v);
    }
}

__global__ void prepend_prefix_tokens_kernel(
    const bf16* __restrict__ cls_token,
    const bf16* __restrict__ reg_token,
    const bf16* __restrict__ patches,
    bf16*       __restrict__ out,
    int32_t T, int32_t N, int32_t C) {
    const int32_t L = 5 + N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * L * C;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % C);
    const int64_t tok_global = idx / C;
    const int32_t t = static_cast<int32_t>(tok_global / L);
    const int32_t l = static_cast<int32_t>(tok_global % L);

    if (l == 0) {
        out[idx] = cls_token[c];
    } else if (l < 5) {
        out[idx] = reg_token[(l - 1) * C + c];
    } else {
        out[idx] = patches[(static_cast<int64_t>(t) * N + (l - 5)) * C + c];
    }
}

// =============================================================================
// 2. LayerNorm (with weight + bias) & Fused LayerScale + Residual + LayerNorm
// =============================================================================
template <bool kLayerScale, bool kWriteMxFp8>
__global__ void ln_fused_kernel(
    const bf16* __restrict__ sub_out,  // if kLayerScale: sub_out; else input x
    const bf16* __restrict__ sub_bias, // optional bias added to sub_out before gamma!
    const bf16* __restrict__ gamma,    // nullable if !kLayerScale
    bf16*       __restrict__ x_res,    // if kLayerScale: updated in-place
    const bf16* __restrict__ ln_w,     // nullable if kLayerScale && no next norm
    const bf16* __restrict__ ln_b,     // nullable
    bf16*       __restrict__ out_bf16,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t rows, int32_t dim, int32_t k_tiles, float eps) {

    const int32_t row = blockIdx.x;
    if (row >= rows) return;

    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t num_warps = blockDim.x >> 5;

    const int64_t row_off = static_cast<int64_t>(row) * dim;
    const bf16* src_sub = sub_out + row_off;
    bf16* dst_res = kLayerScale ? (x_res + row_off) : nullptr;

    // Pass 1: optional fused bias + LayerScale residual add + accumulate mean & sum_sq
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int32_t kb = wid; kb < dim / 32; kb += num_warps) {
        const int32_t c = kb * 32 + lane;
        float v;
        if constexpr (kLayerScale) {
            float s = __bfloat162float(src_sub[c]);
            if (sub_bias) s += __bfloat162float(sub_bias[c]);
            v = __bfloat162float(dst_res[c]) + __bfloat162float(gamma[c]) * s;
            dst_res[c] = __float2bfloat16(v);
        } else {
            v = __bfloat162float(src_sub[c]);
        }
        sum += v;
        sum_sq += v * v;
    }

    if (!ln_w) return;

    sum = warp_sum(sum);
    sum_sq = warp_sum(sum_sq);

    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    if (lane == 0) {
        s_sum[wid] = sum;
        s_sq[wid] = sum_sq;
    }
    __syncthreads();

    float mean = 0.0f;
    float inv_std = 0.0f;
    if (wid == 0) {
        float t_sum = (lane < num_warps) ? s_sum[lane] : 0.0f;
        float t_sq  = (lane < num_warps) ? s_sq[lane]  : 0.0f;
        t_sum = warp_sum(t_sum);
        t_sq  = warp_sum(t_sq);
        if (lane == 0) {
            const float m = t_sum / static_cast<float>(dim);
            const float var = fmaxf(t_sq / static_cast<float>(dim) - m * m, 0.0f);
            s_sum[0] = m;
            s_sq[0]  = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    mean = s_sum[0];
    inv_std = s_sq[0];

    // Pass 2: normalize and write BF16 or directly quantize each 32-element block to MXFP8
    const bf16* norm_src = kLayerScale ? dst_res : src_sub;
    for (int32_t kb = wid; kb < dim / 32; kb += num_warps) {
        const int32_t c = kb * 32 + lane;
        const float x_v = __bfloat162float(norm_src[c]);
        const float y = (x_v - mean) * inv_std * __bfloat162float(ln_w[c]) + __bfloat162float(ln_b[c]);
        if constexpr (kWriteMxFp8) {
            const float amax = warp_max(fabsf(y));
            const uint8_t e = blackwell::mxfp8_amax_to_ue8m0(amax);
            const float inv_s = blackwell::mxfp8_ue8m0_to_inv_scale(e);
            out_fp8[row_off + c] = fp8_e4m3(y * inv_s);
            if (lane == 0) {
                out_sf[blackwell::mxfp8_sf_offset(row, kb, k_tiles)] = e;
            }
        } else {
            out_bf16[row_off + c] = __float2bfloat16(y);
        }
    }
}

// Generic LayerNorm BF16 for arbitrary dim (e.g. dim = 248 in FOVHead, not divisible by 32)
__global__ void layernorm_generic_bf16_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    const bf16* __restrict__ b,
    bf16*       __restrict__ out,
    int32_t rows, int32_t dim, float eps) {
    const int32_t row = blockIdx.x;
    if (row >= rows) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t num_warps = blockDim.x >> 5;

    const bf16* xr = x + static_cast<int64_t>(row) * dim;
    bf16* yr = out + static_cast<int64_t>(row) * dim;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        sum += v;
        sum_sq += v * v;
    }
    sum = warp_sum(sum);
    sum_sq = warp_sum(sum_sq);
    __shared__ float s_sum[16], s_sq[16];
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float ts = (lane < num_warps) ? s_sum[lane] : 0.0f;
        float tq = (lane < num_warps) ? s_sq[lane]  : 0.0f;
        ts = warp_sum(ts); tq = warp_sum(tq);
        if (lane == 0) {
            const float m = ts / static_cast<float>(dim);
            s_sum[0] = m;
            s_sq[0]  = rsqrtf(fmaxf(tq / static_cast<float>(dim) - m * m, 0.0f) + eps);
        }
    }
    __syncthreads();
    const float mean = s_sum[0], inv_std = s_sq[0];
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        const float y = (__bfloat162float(xr[c]) - mean) * inv_std * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        yr[c] = __float2bfloat16(y);
    }
}

// =============================================================================
// 3. Exact erf GELU (BF16 & direct MXFP8)
// =============================================================================
__global__ void gelu_erf_bf16_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(x[i]);
    const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    out[i] = __float2bfloat16(g);
}

__global__ void gelu_erf_mxfp8_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ bias,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t rows, int32_t dim, int32_t k_tiles) {
    const int32_t blocks_per_row = dim >> 5;
    const int64_t global_warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = static_cast<int32_t>(global_warp / blocks_per_row);
    const int32_t kb  = static_cast<int32_t>(global_warp % blocks_per_row);
    if (row >= rows) return;

    const int32_t c = kb * 32 + lane;
    const int64_t off = static_cast<int64_t>(row) * dim + c;
    float v = __bfloat162float(x[off]);
    if (bias) v += __bfloat162float(bias[c]);
    const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    const float amax = warp_max(fabsf(g));
    const uint8_t e = blackwell::mxfp8_amax_to_ue8m0(amax);
    const float inv_s = blackwell::mxfp8_ue8m0_to_inv_scale(e);
    out_fp8[off] = fp8_e4m3(g * inv_s);
    if (lane == 0) {
        out_sf[blackwell::mxfp8_sf_offset(row, kb, k_tiles)] = e;
    }
}

__global__ void swiglu_bias_mxfp8_kernel(
    const bf16* __restrict__ gate_up,
    const bf16* __restrict__ bias,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t rows, int32_t d_ff, int32_t k_tiles) {
    const int32_t blocks_per_row = d_ff >> 5;
    const int64_t global_warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = static_cast<int32_t>(global_warp / blocks_per_row);
    const int32_t kb  = static_cast<int32_t>(global_warp % blocks_per_row);
    if (row >= rows) return;

    const int32_t c = kb * 32 + lane;
    const int64_t in_row = static_cast<int64_t>(row) * (2 * d_ff);
    float g = __bfloat162float(gate_up[in_row + c]);
    float u = __bfloat162float(gate_up[in_row + d_ff + c]);
    if (bias) {
        g += __bfloat162float(bias[c]);
        u += __bfloat162float(bias[d_ff + c]);
    }
    const float y = (g / (1.0f + __expf(-g))) * u;
    const float amax = warp_max(fabsf(y));
    const uint8_t e = blackwell::mxfp8_amax_to_ue8m0(amax);
    const float inv_s = blackwell::mxfp8_ue8m0_to_inv_scale(e);
    out_fp8[static_cast<int64_t>(row) * d_ff + c] = fp8_e4m3(y * inv_s);
    if (lane == 0) {
        out_sf[blackwell::mxfp8_sf_offset(row, kb, k_tiles)] = e;
    }
}

// Single-pass fused QKV split + DINOv3 2D RoPE + per-(token,head) FP8 quantization (d=64, 1 warp/head!)
__global__ void split_qkv_dinov3_rope_fp8_kernel(
    const bf16*  __restrict__ qkv,
    fp8_e4m3*    __restrict__ q_fp8,
    fp8_e4m3*    __restrict__ k_fp8,
    fp8_e4m3*    __restrict__ v_fp8,
    float*       __restrict__ q_scale,
    float*       __restrict__ k_scale,
    float*       __restrict__ v_scale,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t B, int32_t L, int32_t num_prefix, int32_t N_patches, int32_t num_heads) {

    const int64_t global_warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31; // d = 0..31, paired with d+32!
    const int64_t total_heads = static_cast<int64_t>(B) * L * num_heads;
    if (global_warp >= total_heads) return;

    const int32_t h  = static_cast<int32_t>(global_warp % num_heads);
    const int64_t bl = global_warp / num_heads;
    const int32_t l  = static_cast<int32_t>(bl % L);
    const int32_t C  = num_heads * 64;

    const bf16* src_q = qkv + bl * (3 * C) + h * 64;
    const bf16* src_k = src_q + C;
    const bf16* src_v = src_k + C;

    float q0 = __bfloat162float(src_q[lane]);
    float q1 = __bfloat162float(src_q[lane + 32]);
    float k0 = __bfloat162float(src_k[lane]);
    float k1 = __bfloat162float(src_k[lane + 32]);
    const float v0 = __bfloat162float(src_v[lane]);
    const float v1 = __bfloat162float(src_v[lane + 32]);

    if (cos_tbl != nullptr && l >= num_prefix) {
        const int32_t p = (l - num_prefix) % N_patches;
        const float cs = cos_tbl[static_cast<int64_t>(p) * 32 + lane];
        const float sn = sin_tbl[static_cast<int64_t>(p) * 32 + lane];
        const float rq0 = q0 * cs - q1 * sn;
        const float rq1 = q1 * cs + q0 * sn;
        const float rk0 = k0 * cs - k1 * sn;
        const float rk1 = k1 * cs + k0 * sn;
        q0 = rq0; q1 = rq1; k0 = rk0; k1 = rk1;
    }

    const float qs = fmaxf(warp_max(fmaxf(fabsf(q0), fabsf(q1))) / 448.0f, 1e-12f);
    const float ks = fmaxf(warp_max(fmaxf(fabsf(k0), fabsf(k1))) / 448.0f, 1e-12f);
    const float vs = fmaxf(warp_max(fmaxf(fabsf(v0), fabsf(v1))) / 448.0f, 1e-12f);
    const float inv_qs = 1.0f / qs, inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;

    const int64_t dst_base = global_warp * 64;
    q_fp8[dst_base + lane]      = fp8_e4m3(q0 * inv_qs);
    q_fp8[dst_base + lane + 32] = fp8_e4m3(q1 * inv_qs);
    k_fp8[dst_base + lane]      = fp8_e4m3(k0 * inv_ks);
    k_fp8[dst_base + lane + 32] = fp8_e4m3(k1 * inv_ks);
    v_fp8[dst_base + lane]      = fp8_e4m3(v0 * inv_vs);
    v_fp8[dst_base + lane + 32] = fp8_e4m3(v1 * inv_vs);

    if (lane == 0) {
        q_scale[global_warp] = qs;
        k_scale[global_warp] = ks;
        v_scale[global_warp] = vs;
    }
}

__global__ void ring_write_kv_fp8_kernel(
    const fp8_e4m3* __restrict__ pooled_k,
    const fp8_e4m3* __restrict__ pooled_v,
    const float*    __restrict__ pooled_ks,
    const float*    __restrict__ pooled_vs,
    const fp8_e4m3* __restrict__ cur_k,
    const fp8_e4m3* __restrict__ cur_v,
    const float*    __restrict__ cur_ks,
    const float*    __restrict__ cur_vs,
    fp8_e4m3*       __restrict__ k_ring,
    fp8_e4m3*       __restrict__ v_ring,
    float*          __restrict__ ks_ring,
    float*          __restrict__ vs_ring,
    int32_t slot, int32_t P, int32_t N, int32_t num_heads, int32_t head_dim) {
    const int32_t C = num_heads * head_dim;
    const int64_t p_elems = static_cast<int64_t>(P) * C;
    const int64_t total = static_cast<int64_t>(P + N) * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        if (idx < p_elems) {
            k_ring[idx] = pooled_k[idx];
            v_ring[idx] = pooled_v[idx];
        } else {
            const int64_t local = idx - p_elems;
            const int64_t dst = p_elems + static_cast<int64_t>(slot) * N * C + local;
            k_ring[dst] = cur_k[local];
            v_ring[dst] = cur_v[local];
        }
    }
    const int64_t ps = static_cast<int64_t>(P) * num_heads;
    const int64_t total_s = static_cast<int64_t>(P + N) * num_heads;
    if (idx < total_s) {
        if (idx < ps) {
            ks_ring[idx] = pooled_ks[idx];
            vs_ring[idx] = pooled_vs[idx];
        } else {
            const int64_t local = idx - ps;
            const int64_t dst = ps + static_cast<int64_t>(slot) * N * num_heads + local;
            ks_ring[dst] = cur_ks[local];
            vs_ring[dst] = cur_vs[local];
        }
    }
}

// =============================================================================
// 4. DINOv3 2D RoPE + QKV Split (half-rotate, normalize_coords="max", T=100)
// =============================================================================
__global__ void build_dinov3_rope_kernel(
    float* __restrict__ cos_tbl,
    float* __restrict__ sin_tbl,
    int32_t gh, int32_t gw, int32_t head_dim, float temperature) {
    const int32_t half_d = head_dim >> 1;   // 32
    const int32_t quarter_d = head_dim >> 2; // 16
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t N = gh * gw;
    if (idx >= N * half_d) return;

    const int32_t p = idx / half_d;
    const int32_t j = idx % half_d;
    const int32_t r = p / gw;
    const int32_t c = p % gw;
    const float denom = static_cast<float>(gh > gw ? gh : gw);

    const bool is_x = (j >= quarter_d);
    const int32_t k = is_x ? (j - quarter_d) : j;
    const float coord = is_x
        ? (2.0f * ((static_cast<float>(c) + 0.5f) / denom) - 1.0f)
        : (2.0f * ((static_cast<float>(r) + 0.5f) / denom) - 1.0f);
    const float period = powf(temperature, (2.0f * static_cast<float>(k)) / static_cast<float>(half_d));
    const float angle = (2.0f * kPi * coord) / period;
    float s, cs;
    sincosf(angle, &s, &cs);
    cos_tbl[idx] = cs;
    sin_tbl[idx] = s;
}

__global__ void split_qkv_dinov3_rope_kernel(
    const bf16*  __restrict__ qkv,
    bf16*        __restrict__ q_out,
    bf16*        __restrict__ k_out,
    bf16*        __restrict__ v_out,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t B, int32_t L, int32_t num_prefix, int32_t N_patches,
    int32_t num_heads, int32_t head_dim) {

    const int32_t half_d = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(B) * L * num_heads * half_d;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int32_t d = static_cast<int32_t>(idx % half_d);
    const int64_t t1 = idx / half_d;
    const int32_t h = static_cast<int32_t>(t1 % num_heads);
    const int64_t t2 = t1 / num_heads;
    const int32_t l = static_cast<int32_t>(t2 % L);
    const int32_t b = static_cast<int32_t>(t2 / L);

    const int32_t C = num_heads * head_dim;
    const int64_t bl = static_cast<int64_t>(b) * L + l;
    const bf16* src_q = qkv + bl * (3 * C) + static_cast<int64_t>(h) * head_dim;
    const bf16* src_k = src_q + C;
    const bf16* src_v = src_k + C;

    const int64_t dst_base = (bl * num_heads + h) * head_dim;

    // V has no RoPE
    v_out[dst_base + d]          = src_v[d];
    v_out[dst_base + d + half_d] = src_v[d + half_d];

    const float q0 = __bfloat162float(src_q[d]);
    const float q1 = __bfloat162float(src_q[d + half_d]);
    const float k0 = __bfloat162float(src_k[d]);
    const float k1 = __bfloat162float(src_k[d + half_d]);

    if (cos_tbl != nullptr && l >= num_prefix) {
        const int32_t p = (l - num_prefix) % N_patches;
        const float cs = cos_tbl[static_cast<int64_t>(p) * half_d + d];
        const float sn = sin_tbl[static_cast<int64_t>(p) * half_d + d];
        q_out[dst_base + d]          = __float2bfloat16(q0 * cs - q1 * sn);
        q_out[dst_base + d + half_d] = __float2bfloat16(q1 * cs + q0 * sn);
        k_out[dst_base + d]          = __float2bfloat16(k0 * cs - k1 * sn);
        k_out[dst_base + d + half_d] = __float2bfloat16(k1 * cs + k0 * sn);
    } else {
        q_out[dst_base + d]          = src_q[d];
        q_out[dst_base + d + half_d] = src_q[d + half_d];
        k_out[dst_base + d]          = src_k[d];
        k_out[dst_base + d + half_d] = src_k[d + half_d];
    }
}

// =============================================================================
// 5. Buffered Cross-Frame Pack/Unpack & Ring FIFO KVCache Update
// =============================================================================
__global__ void pack_cross_frame_kernel(
    const bf16* __restrict__ tokens,
    bf16*       __restrict__ x_cf,
    int32_t T, int32_t P, int32_t N, int32_t C) {
    const int64_t L_cf = static_cast<int64_t>(P) + static_cast<int64_t>(T) * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= L_cf * C) return;

    const int32_t c = static_cast<int32_t>(idx % C);
    const int64_t tok = idx / C;
    const int64_t frame_stride = static_cast<int64_t>(P + N) * C;

    if (tok < P) {
        float acc = 0.0f;
        for (int32_t t = 0; t < T; ++t) {
            acc += __bfloat162float(tokens[t * frame_stride + tok * C + c]);
        }
        x_cf[idx] = __float2bfloat16(acc / static_cast<float>(T));
    } else {
        const int64_t p_global = tok - P;
        const int32_t t = static_cast<int32_t>(p_global / N);
        const int32_t n = static_cast<int32_t>(p_global % N);
        x_cf[idx] = tokens[t * frame_stride + (P + n) * C + c];
    }
}

__global__ void unpack_cross_frame_kernel(
    const bf16* __restrict__ x_cf,
    bf16*       __restrict__ tokens,
    int32_t T, int32_t P, int32_t N, int32_t C) {
    const int64_t total = static_cast<int64_t>(T) * N * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % C);
    const int64_t p_global = idx / C;
    const int32_t t = static_cast<int32_t>(p_global / N);
    const int32_t n = static_cast<int32_t>(p_global % N);
    const int64_t frame_stride = static_cast<int64_t>(P + N) * C;

    tokens[t * frame_stride + (P + n) * C + c] = x_cf[(P + p_global) * C + c];
}

__global__ void ring_update_prefix_kernel(
    const bf16* __restrict__ cur_prefix,
    bf16*       __restrict__ prefix_ring,
    bf16*       __restrict__ pooled_prefix,
    int32_t slot, int32_t live_frames, int32_t P, int32_t C) {
    const int32_t pc = P * C;
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc) return;

    prefix_ring[static_cast<int64_t>(slot) * pc + idx] = cur_prefix[idx];
    float acc = 0.0f;
    for (int32_t i = 0; i < live_frames; ++i) {
        acc += __bfloat162float(prefix_ring[static_cast<int64_t>(i) * pc + idx]);
    }
    pooled_prefix[idx] = __float2bfloat16(acc / static_cast<float>(live_frames));
}

__global__ void ring_write_kv_kernel(
    const bf16* __restrict__ pooled_k,
    const bf16* __restrict__ pooled_v,
    const bf16* __restrict__ cur_k,
    const bf16* __restrict__ cur_v,
    bf16*       __restrict__ k_ring,
    bf16*       __restrict__ v_ring,
    int32_t slot, int32_t P, int32_t N, int32_t C) {
    const int64_t total = static_cast<int64_t>(P + N) * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t p_elems = static_cast<int64_t>(P) * C;
    if (idx < p_elems) {
        k_ring[idx] = pooled_k[idx];
        v_ring[idx] = pooled_v[idx];
    } else {
        const int64_t local = idx - p_elems;
        const int64_t dst = p_elems + static_cast<int64_t>(slot) * N * C + local;
        k_ring[dst] = cur_k[local];
        v_ring[dst] = cur_v[local];
    }
}

// =============================================================================
// 6. FOVHead: 2x2 ceil_mode avg_pool2d + 2D sincos positional encoding
// =============================================================================
__global__ void fov_pool_and_sincos_bf16_kernel(
    const bf16* __restrict__ patches_in,
    bf16*       __restrict__ pooled_out,
    int32_t gh, int32_t gw, int32_t ph, int32_t pw, int32_t dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(ph) * pw * dim;
    if (idx >= total) return;

    const int32_t d = static_cast<int32_t>(idx % dim);
    const int32_t pos = static_cast<int32_t>(idx / dim);
    const int32_t py = pos / pw;
    const int32_t px = pos % pw;

    const int32_t y0 = py * 2, y1 = min(y0 + 2, gh);
    const int32_t x0 = px * 2, x1 = min(x0 + 2, gw);
    float acc = 0.0f;
    int32_t cnt = 0;
    for (int32_t y = y0; y < y1; ++y) {
        for (int32_t x = x0; x < x1; ++x) {
            acc += __bfloat162float(patches_in[(static_cast<int64_t>(y) * gw + x) * dim + d]);
            ++cnt;
        }
    }
    const float avg = acc / static_cast<float>(cnt);

    // sincos_2d(ph, pw, dim):
    //   g = max(ph, pw)
    //   ys = (py + 0.5 - ph/2) / g, xs = (px + 0.5 - pw/2) / g
    //   freq = pi * 2^linspace(0, 7, dim/4)
    //   order: [sin(y*f), cos(y*f), sin(x*f), cos(x*f)]
    const int32_t q = dim / 4;
    const int32_t seg = d / q;
    const int32_t k = d % q;
    const float g = static_cast<float>(ph > pw ? ph : pw);
    const float coord = (seg < 2)
        ? ((static_cast<float>(py) + 0.5f - 0.5f * static_cast<float>(ph)) / g)
        : ((static_cast<float>(px) + 0.5f - 0.5f * static_cast<float>(pw)) / g);
    const float t = (q > 1) ? (7.0f * static_cast<float>(k) / static_cast<float>(q - 1)) : 0.0f;
    const float freq = kPi * exp2f(t);
    const float pe = ((seg & 1) == 0) ? sinf(coord * freq) : cosf(coord * freq);
    pooled_out[idx] = __float2bfloat16(avg + pe);
}

__global__ void add_bias_bf16_kernel(bf16* __restrict__ x, const bf16* __restrict__ bias, int32_t rows, int32_t cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[idx % cols]));
}

} // namespace

void launch_image_to_patches_bf16(
    const uint8_t* rgb_u8, bf16* patches_bf16,
    int32_t T, int32_t H, int32_t W, int32_t pad_H, int32_t pad_W, cudaStream_t stream) {
    const int32_t gh = pad_H / 16;
    const int32_t gw = pad_W / 16;
    const int32_t blocks = T * gh * gw;
    image_to_patches_bf16_kernel<<<blocks, 256, 0, stream>>>(rgb_u8, patches_bf16, T, H, W, gh, gw);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepend_prefix_tokens(
    const bf16* cls_token, const bf16* reg_token, const bf16* patches, bf16* tokens_out,
    int32_t T, int32_t N, int32_t C, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * (5 + N) * C;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    prepend_prefix_tokens_kernel<<<blocks, threads, 0, stream>>>(cls_token, reg_token, patches, tokens_out, T, N, C);
    CUDA_CHECK(cudaGetLastError());
}

void launch_layernorm_bf16(
    const bf16* x, const bf16* w, const bf16* b, bf16* out,
    int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if ((dim & 31) == 0) {
        const int32_t num_warps = std::min(dim / 32, 8);
        ln_fused_kernel<false, false><<<rows, num_warps * 32, 0, stream>>>(
            x, nullptr, nullptr, nullptr, w, b, out, nullptr, nullptr, rows, dim, 0, eps);
    } else {
        layernorm_generic_bf16_kernel<<<rows, 128, 0, stream>>>(x, w, b, out, rows, dim, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_layernorm_mxfp8(
    const bf16* x, const bf16* w, const bf16* b,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t dim, float eps, cudaStream_t stream) {
    const int32_t k_tiles = (dim / 32 + 3) / 4;
    const int32_t num_warps = std::min(dim / 32, 8);
    ln_fused_kernel<false, true><<<rows, num_warps * 32, 0, stream>>>(
        x, nullptr, nullptr, nullptr, w, b, nullptr, out_fp8, out_sf, rows, dim, k_tiles, eps);
    CUDA_CHECK(cudaGetLastError());
    if (padded_rows > rows) {
        blackwell::launch_mxfp8_zero_pad_rows(out_fp8, out_sf, rows, padded_rows, dim, stream);
    }
}

void launch_layerscale_res_ln_bf16(
    const bf16* sub_out, const bf16* sub_bias, const bf16* gamma, bf16* x_inout,
    const bf16* next_ln_w, const bf16* next_ln_b, bf16* out_bf16,
    int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    const int32_t num_warps = std::min(dim / 32, 8);
    ln_fused_kernel<true, false><<<rows, num_warps * 32, 0, stream>>>(
        sub_out, sub_bias, gamma, x_inout, next_ln_w, next_ln_b, out_bf16, nullptr, nullptr, rows, dim, 0, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_layerscale_res_ln_mxfp8(
    const bf16* sub_out, const bf16* sub_bias, const bf16* gamma, bf16* x_inout,
    const bf16* next_ln_w, const bf16* next_ln_b,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t dim, float eps, cudaStream_t stream) {
    const int32_t k_tiles = (dim / 32 + 3) / 4;
    const int32_t num_warps = std::min(dim / 32, 8);
    ln_fused_kernel<true, true><<<rows, num_warps * 32, 0, stream>>>(
        sub_out, sub_bias, gamma, x_inout, next_ln_w, next_ln_b, nullptr, out_fp8, out_sf, rows, dim, k_tiles, eps);
    CUDA_CHECK(cudaGetLastError());
    if (padded_rows > rows) {
        blackwell::launch_mxfp8_zero_pad_rows(out_fp8, out_sf, rows, padded_rows, dim, stream);
    }
}

void launch_gelu_erf_bf16(const bf16* x, bf16* out, int32_t rows, int32_t dim, cudaStream_t stream) {
    const int64_t n = static_cast<int64_t>(rows) * dim;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((n + threads - 1) / threads);
    gelu_erf_bf16_kernel<<<blocks, threads, 0, stream>>>(x, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gelu_erf_mxfp8(
    const bf16* x, const bf16* bias, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t dim, cudaStream_t stream) {
    const int32_t k_tiles = (dim / 32 + 3) / 4;
    const int64_t total_warps = static_cast<int64_t>(rows) * (dim / 32);
    const int32_t warps_per_block = 8;
    const int32_t blocks = static_cast<int32_t>((total_warps + warps_per_block - 1) / warps_per_block);
    gelu_erf_mxfp8_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(x, bias, out_fp8, out_sf, rows, dim, k_tiles);
    CUDA_CHECK(cudaGetLastError());
    if (padded_rows > rows) {
        blackwell::launch_mxfp8_zero_pad_rows(out_fp8, out_sf, rows, padded_rows, dim, stream);
    }
}

void launch_swiglu_bias_mxfp8(
    const bf16* gate_up, const bf16* bias, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t d_ff, cudaStream_t stream) {
    const int32_t k_tiles = (d_ff / 32 + 3) / 4;
    const int64_t total_warps = static_cast<int64_t>(rows) * (d_ff / 32);
    const int32_t warps_per_block = 8;
    const int32_t blocks = static_cast<int32_t>((total_warps + warps_per_block - 1) / warps_per_block);
    swiglu_bias_mxfp8_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(gate_up, bias, out_fp8, out_sf, rows, d_ff, k_tiles);
    CUDA_CHECK(cudaGetLastError());
    if (padded_rows > rows) {
        blackwell::launch_mxfp8_zero_pad_rows(out_fp8, out_sf, rows, padded_rows, d_ff, stream);
    }
}

void launch_split_qkv_dinov3_rope_fp8(
    const bf16* qkv, fp8_e4m3* q_fp8, fp8_e4m3* k_fp8, fp8_e4m3* v_fp8,
    float* q_scale, float* k_scale, float* v_scale,
    const float* cos_tbl, const float* sin_tbl,
    int32_t B, int32_t L, int32_t num_prefix, int32_t N_patches, int32_t num_heads, cudaStream_t stream) {
    const int64_t total_warps = static_cast<int64_t>(B) * L * num_heads;
    const int32_t warps_per_block = 8;
    const int32_t blocks = static_cast<int32_t>((total_warps + warps_per_block - 1) / warps_per_block);
    split_qkv_dinov3_rope_fp8_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
        qkv, q_fp8, k_fp8, v_fp8, q_scale, k_scale, v_scale, cos_tbl, sin_tbl, B, L, num_prefix, N_patches, num_heads);
    CUDA_CHECK(cudaGetLastError());
}

void launch_ring_write_kv_fp8(
    const fp8_e4m3* pooled_k, const fp8_e4m3* pooled_v, const float* pooled_ks, const float* pooled_vs,
    const fp8_e4m3* cur_k, const fp8_e4m3* cur_v, const float* cur_ks, const float* cur_vs,
    fp8_e4m3* k_ring, fp8_e4m3* v_ring, float* ks_ring, float* vs_ring,
    int32_t slot, int32_t P, int32_t N, int32_t num_heads, int32_t head_dim, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(P + N) * num_heads * head_dim;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    ring_write_kv_fp8_kernel<<<blocks, threads, 0, stream>>>(
        pooled_k, pooled_v, pooled_ks, pooled_vs, cur_k, cur_v, cur_ks, cur_vs,
        k_ring, v_ring, ks_ring, vs_ring, slot, P, N, num_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void launch_build_dinov3_rope(
    float* cos_tbl, float* sin_tbl, int32_t gh, int32_t gw, int32_t head_dim, float temperature, cudaStream_t stream) {
    const int32_t total = gh * gw * (head_dim / 2);
    const int32_t threads = 256;
    const int32_t blocks = (total + threads - 1) / threads;
    build_dinov3_rope_kernel<<<blocks, threads, 0, stream>>>(cos_tbl, sin_tbl, gh, gw, head_dim, temperature);
    CUDA_CHECK(cudaGetLastError());
}

void launch_split_qkv_dinov3_rope(
    const bf16* qkv, bf16* q_out, bf16* k_out, bf16* v_out,
    const float* cos_tbl, const float* sin_tbl,
    int32_t B, int32_t L, int32_t num_prefix, int32_t N_patches,
    int32_t num_heads, int32_t head_dim, cudaStream_t stream) {
    const int64_t total_pairs = static_cast<int64_t>(B) * L * num_heads * (head_dim / 2);
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total_pairs + threads - 1) / threads);
    split_qkv_dinov3_rope_kernel<<<blocks, threads, 0, stream>>>(
        qkv, q_out, k_out, v_out, cos_tbl, sin_tbl, B, L, num_prefix, N_patches, num_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void launch_pack_cross_frame(
    const bf16* tokens, bf16* x_cf, int32_t T, int32_t P, int32_t N, int32_t C, cudaStream_t stream) {
    const int64_t total = (static_cast<int64_t>(P) + static_cast<int64_t>(T) * N) * C;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    pack_cross_frame_kernel<<<blocks, threads, 0, stream>>>(tokens, x_cf, T, P, N, C);
    CUDA_CHECK(cudaGetLastError());
}

void launch_unpack_cross_frame(
    const bf16* x_cf, bf16* tokens, int32_t T, int32_t P, int32_t N, int32_t C, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * N * C;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    unpack_cross_frame_kernel<<<blocks, threads, 0, stream>>>(x_cf, tokens, T, P, N, C);
    CUDA_CHECK(cudaGetLastError());
}

void launch_ring_update_prefix(
    const bf16* cur_prefix, bf16* prefix_ring, bf16* pooled_prefix,
    int32_t slot, int32_t live_frames, int32_t P, int32_t C, cudaStream_t stream) {
    const int32_t pc = P * C;
    const int32_t threads = 256;
    const int32_t blocks = (pc + threads - 1) / threads;
    ring_update_prefix_kernel<<<blocks, threads, 0, stream>>>(
        cur_prefix, prefix_ring, pooled_prefix, slot, live_frames, P, C);
    CUDA_CHECK(cudaGetLastError());
}

void launch_ring_write_kv(
    const bf16* pooled_k, const bf16* pooled_v, const bf16* cur_k, const bf16* cur_v,
    bf16* k_ring, bf16* v_ring, int32_t slot, int32_t P, int32_t N, int32_t num_heads, int32_t head_dim,
    cudaStream_t stream) {
    const int32_t C = num_heads * head_dim;
    const int64_t total = static_cast<int64_t>(P + N) * C;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    ring_write_kv_kernel<<<blocks, threads, 0, stream>>>(
        pooled_k, pooled_v, cur_k, cur_v, k_ring, v_ring, slot, P, N, C);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fov_pool_and_sincos_bf16(
    const bf16* patches_in, bf16* pooled_out,
    int32_t gh, int32_t gw, int32_t ph, int32_t pw, int32_t dim, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(ph) * pw * dim;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    fov_pool_and_sincos_bf16_kernel<<<blocks, threads, 0, stream>>>(patches_in, pooled_out, gh, gw, ph, pw, dim);
    CUDA_CHECK(cudaGetLastError());
}

void launch_add_bias_bf16(bf16* x, const bf16* bias, int32_t rows, int32_t cols, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    add_bias_bf16_kernel<<<blocks, threads, 0, stream>>>(x, bias, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace depthpro2

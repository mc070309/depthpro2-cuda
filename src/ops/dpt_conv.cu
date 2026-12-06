#include "depthpro2/ops.hpp"
#include "blackwell/mxfp8.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace depthpro2 {

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<bf16>(bf16 v) { return __bfloat162float(v); }
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ bf16 from_f32<bf16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

// Unshuffle non-overlapping ConvTranspose2d output:
// tmp: [H, W, S, S, C_out] -> out: [H*S, W*S, C_out] (+ optional bias[C_out])
template <typename T>
__global__ void deconv_unshuffle_kernel(
    const T* __restrict__ tmp,
    const T* __restrict__ bias,
    T*       __restrict__ out,
    int32_t H, int32_t W, int32_t C_out, int32_t S) {
    const int32_t H_out = H * S;
    const int32_t W_out = W * S;
    const int64_t total = static_cast<int64_t>(H_out) * W_out * C_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t c  = static_cast<int32_t>(idx % C_out);
    const int64_t p  = idx / C_out;
    const int32_t ox = static_cast<int32_t>(p % W_out);
    const int32_t oy = static_cast<int32_t>(p / W_out);
    const int32_t iy = oy / S, ky = oy % S;
    const int32_t ix = ox / S, kx = ox % S;

    const int64_t src_off = ((((static_cast<int64_t>(iy) * W + ix) * S + ky) * S + kx) * C_out) + c;
    float v = to_f32(tmp[src_off]);
    if (bias) v += to_f32(bias[c]);
    out[idx] = from_f32<T>(v);
}

__device__ __forceinline__ float warp_max_dpt(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Single-pass fused NHWC im2col 3x3 -> Blackwell MXFP8 (1 warp = 32 contiguous channels, C_in % 32 == 0)!
__global__ void im2col_3x3_mxfp8_kernel(
    const bf16* __restrict__ in,
    fp8_e4m3*   __restrict__ col_fp8,
    uint8_t*    __restrict__ col_sf,
    int32_t H_in, int32_t W_in, int32_t C_in,
    int32_t stride, int32_t out_y0, int32_t strip_h, int32_t W_out,
    int32_t k_tiles, bool apply_relu) {
    const int32_t blocks_c = C_in >> 5;
    const int32_t blocks_per_row = 9 * blocks_c;
    const int64_t global_warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = static_cast<int32_t>(global_warp / blocks_per_row);
    const int32_t kb  = static_cast<int32_t>(global_warp % blocks_per_row);
    if (row >= strip_h * W_out) return;

    const int32_t ox = row % W_out;
    const int32_t oy = out_y0 + row / W_out;
    const int32_t kk = kb / blocks_c;
    const int32_t cb = kb % blocks_c;
    const int32_t ky = kk / 3;
    const int32_t kx = kk % 3;
    const int32_t iy = oy * stride + ky - 1;
    const int32_t ix = ox * stride + kx - 1;

    float v = 0.0f;
    if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in) {
        v = __bfloat162float(in[(static_cast<int64_t>(iy) * W_in + ix) * C_in + cb * 32 + lane]);
        if (apply_relu && v < 0.0f) v = 0.0f;
    }
    const float amax = warp_max_dpt(fabsf(v));
    const uint8_t e = blackwell::mxfp8_amax_to_ue8m0(amax);
    const float inv_s = blackwell::mxfp8_ue8m0_to_inv_scale(e);
    col_fp8[static_cast<int64_t>(row) * (9 * C_in) + kb * 32 + lane] = fp8_e4m3(v * inv_s);
    if (lane == 0) {
        col_sf[blackwell::mxfp8_sf_offset(row, kb, k_tiles)] = e;
    }
}

// Blazing 1-pass head.4 (32 -> 1 + ReLU) using float4 loads & constant/SMEM weight
__global__ void head4_dot32_relu_f32_kernel(
    const float* __restrict__ in_32,
    const float* __restrict__ w32,
    const float* __restrict__ b1,
    float*       __restrict__ out,
    int32_t M) {
    __shared__ float4 sw[8];
    __shared__ float  sb;
    if (threadIdx.x < 8) sw[threadIdx.x] = reinterpret_cast<const float4*>(w32)[threadIdx.x];
    if (threadIdx.x == 0) sb = b1[0];
    __syncthreads();

    const int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float4* xr = reinterpret_cast<const float4*>(in_32 + static_cast<int64_t>(row) * 32);
    float acc = sb;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 a = xr[i];
        const float4 w = sw[i];
        acc = fmaf(a.x, w.x, acc);
        acc = fmaf(a.y, w.y, acc);
        acc = fmaf(a.z, w.z, acc);
        acc = fmaf(a.w, w.w, acc);
    }
    out[row] = fmaxf(acc, 0.0f);
}

// Vectorized 128-bit uint4 NHWC Strip-Tiled im2col for 3x3 Conv2d (C_in % 8 == 0 for bf16, C_in % 4 == 0 for float)
__global__ void im2col_3x3_bf16_vec8_kernel(
    const bf16* __restrict__ in,
    bf16*       __restrict__ col,
    int32_t H_in, int32_t W_in, int32_t C_in,
    int32_t stride, int32_t out_y0, int32_t strip_h, int32_t W_out, bool apply_relu) {
    const int32_t vec_c = C_in >> 3; // 8 bf16 = 16 bytes = uint4
    const int32_t k_vecs = 9 * vec_c;
    const int64_t total = static_cast<int64_t>(strip_h) * W_out * k_vecs;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t kv  = static_cast<int32_t>(idx % k_vecs);
    const int64_t row = idx / k_vecs;
    const int32_t ox  = static_cast<int32_t>(row % W_out);
    const int32_t oy  = out_y0 + static_cast<int32_t>(row / W_out);

    const int32_t vc = kv % vec_c;
    const int32_t kk = kv / vec_c;
    const int32_t ky = kk / 3;
    const int32_t kx = kk % 3;

    const int32_t iy = oy * stride + ky - 1;
    const int32_t ix = ox * stride + kx - 1;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in) {
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            in + (static_cast<int64_t>(iy) * W_in + ix) * C_in) + vc;
        out_v = *src_ptr;
        if (apply_relu) {
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out_v);
            const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) p[i] = __hmax2(p[i], zero2);
        }
    }
    reinterpret_cast<uint4*>(col)[idx] = out_v;
}

__global__ void im2col_3x3_f32_vec4_kernel(
    const float* __restrict__ in,
    float*       __restrict__ col,
    int32_t H_in, int32_t W_in, int32_t C_in,
    int32_t out_y0, int32_t strip_h, int32_t W_out, bool apply_relu) {
    const int32_t vec_c = C_in >> 2; // 4 float = 16 bytes = float4
    const int32_t k_vecs = 9 * vec_c;
    const int64_t total = static_cast<int64_t>(strip_h) * W_out * k_vecs;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t kv  = static_cast<int32_t>(idx % k_vecs);
    const int64_t row = idx / k_vecs;
    const int32_t ox  = static_cast<int32_t>(row % W_out);
    const int32_t oy  = out_y0 + static_cast<int32_t>(row / W_out);

    const int32_t vc = kv % vec_c;
    const int32_t kk = kv / vec_c;
    const int32_t ky = kk / 3;
    const int32_t kx = kk % 3;

    const int32_t iy = oy + ky - 1;
    const int32_t ix = ox + kx - 1;
    float4 out_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in) {
        out_v = reinterpret_cast<const float4*>(
            in + (static_cast<int64_t>(iy) * W_in + ix) * C_in)[vc];
        if (apply_relu) {
            out_v.x = fmaxf(out_v.x, 0.0f);
            out_v.y = fmaxf(out_v.y, 0.0f);
            out_v.z = fmaxf(out_v.z, 0.0f);
            out_v.w = fmaxf(out_v.w, 0.0f);
        }
    }
    reinterpret_cast<float4*>(col)[idx] = out_v;
}

// Scalar fallback NHWC Strip-Tiled im2col for 3x3 Conv2d
template <typename T>
__global__ void im2col_3x3_kernel(
    const T* __restrict__ in,
    T*       __restrict__ col,
    int32_t H_in, int32_t W_in, int32_t C_in,
    int32_t stride, int32_t out_y0, int32_t strip_h, int32_t W_out, bool apply_relu) {
    const int64_t k_dim = static_cast<int64_t>(9) * C_in;
    const int64_t total = static_cast<int64_t>(strip_h) * W_out * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t k_off = static_cast<int32_t>(idx % k_dim);
    const int64_t row   = idx / k_dim;
    const int32_t ox    = static_cast<int32_t>(row % W_out);
    const int32_t oy    = out_y0 + static_cast<int32_t>(row / W_out);

    const int32_t c  = k_off % C_in;
    const int32_t kk = k_off / C_in;
    const int32_t ky = kk / 3;
    const int32_t kx = kk % 3;

    const int32_t iy = oy * stride + ky - 1;
    const int32_t ix = ox * stride + kx - 1;
    if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in) {
        float v = to_f32(in[(static_cast<int64_t>(iy) * W_in + ix) * C_in + c]);
        if (apply_relu && v < 0.0f) v = 0.0f;
        col[idx] = from_f32<T>(v);
    } else {
        col[idx] = from_f32<T>(0.0f);
    }
}

__global__ void bias_relu_f32_kernel(
    float* __restrict__ x, const float* __restrict__ bias,
    int32_t rows, int32_t cols, bool apply_relu) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    float v = x[idx];
    if (bias) v += bias[idx % cols];
    if (apply_relu && v < 0.0f) v = 0.0f;
    x[idx] = v;
}

__global__ void add_inplace_bf16_kernel(bf16* __restrict__ dst, const bf16* __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void bf16_to_f32_kernel(const bf16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __bfloat162float(src[i]);
}

__global__ void crop_and_depth_f32_kernel(
    const float* __restrict__ inv_padded,
    float*       __restrict__ inv_out,
    float*       __restrict__ depth_out,
    int32_t H, int32_t W, int32_t pad_W, float f_px) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(H) * W;
    if (idx >= total) return;
    const int32_t y = static_cast<int32_t>(idx / W);
    const int32_t x = static_cast<int32_t>(idx % W);
    const float id = inv_padded[static_cast<int64_t>(y) * pad_W + x];
    inv_out[idx] = id;
    if (depth_out) {
        depth_out[idx] = (id > 0.0f) ? (f_px / (static_cast<float>(W) * id)) : __int_as_float(0x7f800000);
    }
}

} // namespace

void launch_deconv_unshuffle_bf16(
    const bf16* tmp, const bf16* bias, bf16* out,
    int32_t H, int32_t W, int32_t C_out, int32_t S, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(H) * S * W * S * C_out;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    deconv_unshuffle_kernel<bf16><<<blocks, threads, 0, stream>>>(tmp, bias, out, H, W, C_out, S);
    CUDA_CHECK(cudaGetLastError());
}

void launch_deconv_unshuffle_f32(
    const float* tmp, const float* bias, float* out,
    int32_t H, int32_t W, int32_t C_out, int32_t S, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(H) * S * W * S * C_out;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    deconv_unshuffle_kernel<float><<<blocks, threads, 0, stream>>>(tmp, bias, out, H, W, C_out, S);
    CUDA_CHECK(cudaGetLastError());
}

void launch_im2col_3x3_bf16(
    const bf16* in, bf16* col,
    int32_t H_in, int32_t W_in, int32_t C_in, int32_t stride,
    int32_t out_y0, int32_t strip_h, int32_t W_out, bool apply_relu, cudaStream_t stream) {
    if ((C_in & 7) == 0) {
        const int64_t total = static_cast<int64_t>(strip_h) * W_out * 9 * (C_in >> 3);
        const int32_t threads = 256;
        const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
        im2col_3x3_bf16_vec8_kernel<<<blocks, threads, 0, stream>>>(
            in, col, H_in, W_in, C_in, stride, out_y0, strip_h, W_out, apply_relu);
    } else {
        const int64_t total = static_cast<int64_t>(strip_h) * W_out * 9 * C_in;
        const int32_t threads = 256;
        const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
        im2col_3x3_kernel<bf16><<<blocks, threads, 0, stream>>>(
            in, col, H_in, W_in, C_in, stride, out_y0, strip_h, W_out, apply_relu);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_im2col_3x3_f32(
    const float* in, float* col,
    int32_t H_in, int32_t W_in, int32_t C_in,
    int32_t out_y0, int32_t strip_h, int32_t W_out, bool apply_relu, cudaStream_t stream) {
    if ((C_in & 3) == 0) {
        const int64_t total = static_cast<int64_t>(strip_h) * W_out * 9 * (C_in >> 2);
        const int32_t threads = 256;
        const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
        im2col_3x3_f32_vec4_kernel<<<blocks, threads, 0, stream>>>(
            in, col, H_in, W_in, C_in, out_y0, strip_h, W_out, apply_relu);
    } else {
        const int64_t total = static_cast<int64_t>(strip_h) * W_out * 9 * C_in;
        const int32_t threads = 256;
        const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
        im2col_3x3_kernel<float><<<blocks, threads, 0, stream>>>(
            in, col, H_in, W_in, C_in, 1, out_y0, strip_h, W_out, apply_relu);
    }
    CUDA_CHECK(cudaGetLastError());
}

void run_conv3x3_nhwc_mxfp8(
    const blackwell::GemmEngine& gemm,
    const bf16* in, const MxFp8Weight& w_mx, const bf16* bias, bf16* out,
    fp8_e4m3* im2col_fp8, uint8_t* im2col_sf, size_t im2col_fp8_elems,
    int32_t H_in, int32_t W_in, int32_t C_in, int32_t C_out,
    int32_t stride, bool apply_in_relu, cudaStream_t stream) {
    const int32_t H_out = (H_in + stride - 1) / stride;
    const int32_t W_out = (W_in + stride - 1) / stride;
    const int32_t K = 9 * C_in;
    const int32_t k_tiles = (K / 32 + 3) / 4;
    const size_t row_elems = static_cast<size_t>(W_out) * K;
    // Align non-final strip height so sh * W_out % 128 == 0 (zero overlap into next strip!)
    int32_t g = 128, w = W_out;
    while (w != 0) { int32_t t = g % w; g = w; w = t; }
    const int32_t row_step = 128 / g;
    const int32_t max_rows_raw = std::max<int32_t>(1, static_cast<int32_t>((im2col_fp8_elems - 128ULL * K) / row_elems));
    int32_t max_strip = (max_rows_raw / row_step) * row_step;
    if (max_strip < 1) max_strip = max_rows_raw;

    for (int32_t y0 = 0; y0 < H_out; y0 += max_strip) {
        const int32_t sh = std::min(max_strip, H_out - y0);
        const int32_t M = sh * W_out;
        const int32_t pM = ((M + 127) / 128) * 128;
        const int64_t total_warps = static_cast<int64_t>(M) * (K / 32);
        const int32_t warps_per_block = 8;
        const int32_t blocks = static_cast<int32_t>((total_warps + warps_per_block - 1) / warps_per_block);
        im2col_3x3_mxfp8_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
            in, im2col_fp8, im2col_sf, H_in, W_in, C_in, stride, y0, sh, W_out, k_tiles, apply_in_relu);
        CUDA_CHECK(cudaGetLastError());
        if (pM > M) {
            blackwell::launch_mxfp8_zero_pad_rows(im2col_fp8, im2col_sf, M, pM, K, stream);
        }
        // NOTE: out must have at least (pM - M) trailing slack OR we only call with pM when safe.
        // Because H_out*W_out is always a multiple of 64 (or 128 except small 1/32 level!), pad out slack in dec_arena!
        gemm.gemm_mxfp8_nt(
            im2col_fp8, im2col_sf, w_mx.data, w_mx.sf,
            out + static_cast<int64_t>(y0) * W_out * C_out,
            pM, C_out, K, stream, bias);
    }
}

void launch_head4_dot32_relu_f32(
    const float* in_32, const float* head4_w, const float* head4_b, float* out_inv,
    int32_t M, cudaStream_t stream) {
    const int32_t threads = 256;
    const int32_t blocks = (M + threads - 1) / threads;
    head4_dot32_relu_f32_kernel<<<blocks, threads, 0, stream>>>(in_32, head4_w, head4_b, out_inv, M);
    CUDA_CHECK(cudaGetLastError());
}

void run_conv3x3_nhwc_bf16(
    const blackwell::GemmEngine& gemm,
    const bf16* in, const bf16* weight_ohwi, const bf16* bias, bf16* out,
    bf16* im2col_buf, size_t im2col_elems,
    int32_t H_in, int32_t W_in, int32_t C_in, int32_t C_out,
    int32_t stride, bool apply_in_relu, cudaStream_t stream) {
    const int32_t H_out = (H_in + stride - 1) / stride;
    const int32_t W_out = (W_in + stride - 1) / stride;
    const int32_t K = 9 * C_in;
    const size_t row_elems = static_cast<size_t>(W_out) * K;
    const int32_t max_strip = std::max<int32_t>(1, static_cast<int32_t>(im2col_elems / row_elems));

    for (int32_t y0 = 0; y0 < H_out; y0 += max_strip) {
        const int32_t sh = std::min(max_strip, H_out - y0);
        launch_im2col_3x3_bf16(in, im2col_buf, H_in, W_in, C_in, stride, y0, sh, W_out, apply_in_relu, stream);
        gemm.gemm_bf16_nt(
            im2col_buf,
            weight_ohwi,
            out + static_cast<int64_t>(y0) * W_out * C_out,
            sh * W_out, C_out, K, stream, bias);
    }
}

namespace {
struct F32Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
struct F32Key {
    cublasLtHandle_t lt;
    int32_t M, N, K;
    bool operator==(const F32Key& o) const noexcept { return lt == o.lt && M == o.M && N == o.N && K == o.K; }
};
struct F32KeyHash {
    size_t operator()(const F32Key& k) const noexcept {
        size_t h = std::hash<void*>()(k.lt);
        h ^= std::hash<int32_t>()(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int32_t>()(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int32_t>()(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};
thread_local std::unordered_map<F32Key, F32Plan, F32KeyHash> g_f32_cache;
} // namespace

void run_gemm_f32_nt(
    cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
    const float* A, const float* B, float* C,
    int32_t M, int32_t N, int32_t K,
    const float* bias, bool apply_relu, cudaStream_t stream) {
    const F32Key key{lt, M, N, K};
    auto it = g_f32_cache.find(key);
    if (it == g_f32_cache.end()) {
        F32Plan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_32F, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_32F, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_32F, N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) throw std::runtime_error("cuBLASLt exact FP32 GEMM heuristic failed");
        p.algo = heur.algo;
        it = g_f32_cache.emplace(key, p).first;
    }

    const auto& p = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        lt, p.op, &alpha, B, p.layA, A, p.layB, &beta, C, p.layC, C, p.layC, &p.algo, lt_ws, lt_ws_bytes, stream));

    if (bias || apply_relu) {
        const int64_t total = static_cast<int64_t>(M) * N;
        const int32_t threads = 256;
        const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
        bias_relu_f32_kernel<<<blocks, threads, 0, stream>>>(C, bias, M, N, apply_relu);
        CUDA_CHECK(cudaGetLastError());
    }
}

void clear_gemm_f32_cache(cublasLtHandle_t lt) {
    for (auto it = g_f32_cache.begin(); it != g_f32_cache.end(); ) {
        if (it->first.lt == lt) {
            if (it->second.layC) cublasLtMatrixLayoutDestroy(it->second.layC);
            if (it->second.layB) cublasLtMatrixLayoutDestroy(it->second.layB);
            if (it->second.layA) cublasLtMatrixLayoutDestroy(it->second.layA);
            if (it->second.op)   cublasLtMatmulDescDestroy(it->second.op);
            it = g_f32_cache.erase(it);
        } else {
            ++it;
        }
    }
}

void run_conv3x3_nhwc_f32(
    cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
    const float* in, const float* weight_ohwi, const float* bias, float* out,
    float* im2col_buf, size_t im2col_elems,
    int32_t H_in, int32_t W_in, int32_t C_in, int32_t C_out,
    bool apply_in_relu, bool apply_out_relu, cudaStream_t stream) {
    const int32_t K = 9 * C_in;
    const size_t row_elems = static_cast<size_t>(W_in) * K;
    const int32_t max_strip = std::max<int32_t>(1, static_cast<int32_t>(im2col_elems / row_elems));

    for (int32_t y0 = 0; y0 < H_in; y0 += max_strip) {
        const int32_t sh = std::min(max_strip, H_in - y0);
        launch_im2col_3x3_f32(in, im2col_buf, H_in, W_in, C_in, y0, sh, W_in, apply_in_relu, stream);
        run_gemm_f32_nt(
            lt, lt_ws, lt_ws_bytes,
            im2col_buf, weight_ohwi, out + static_cast<int64_t>(y0) * W_in * C_out,
            sh * W_in, C_out, K, bias, apply_out_relu, stream);
    }
}

void launch_add_inplace_bf16(bf16* dst, const bf16* src, int64_t n, cudaStream_t stream) {
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((n + threads - 1) / threads);
    add_inplace_bf16_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_bf16_to_f32(const bf16* src, float* dst, int64_t n, cudaStream_t stream) {
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((n + threads - 1) / threads);
    bf16_to_f32_kernel<<<blocks, threads, 0, stream>>>(src, dst, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_crop_and_depth_f32(
    const float* inv_depth_padded, float* inv_depth_out, float* depth_out,
    int32_t H, int32_t W, int32_t pad_W, float f_px, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(H) * W;
    const int32_t threads = 256;
    const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    crop_and_depth_f32_kernel<<<blocks, threads, 0, stream>>>(
        inv_depth_padded, inv_depth_out, depth_out, H, W, pad_W, f_px);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace depthpro2

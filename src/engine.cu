#include "depthpro2/engine.hpp"
#include "depthpro2/ops.hpp"
#include "blackwell/activation.hpp"
#include "blackwell/mxfp8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace depthpro2 {

namespace {

constexpr int32_t kInputMultiple = 32;
constexpr float kPi = 3.14159265358979323846f;

inline int32_t align_up(int32_t x, int32_t a) { return ((x + a - 1) / a) * a; }
inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

struct BumpAlloc {
    uint8_t* base = nullptr;
    size_t   off  = 0;
    size_t   cap  = 0;

    template <typename T>
    T* alloc(size_t n) {
        const size_t bytes = align256(n * sizeof(T));
        if (off + bytes > cap) {
            throw std::runtime_error("DepthPro2 scratch arena overflow");
        }
        T* ptr = reinterpret_cast<T*>(base + off);
        off += bytes;
        return ptr;
    }
};

// Host bilinear resize (exact match to PIL/PyTorch bilinear for FOVEstimator small <=512 image)
void resize_rgb_bilinear_host(
    const uint8_t* src, int32_t H, int32_t W,
    std::vector<uint8_t>& dst, int32_t new_H, int32_t new_W) {
    dst.resize(static_cast<size_t>(new_H) * new_W * 3);
    const float sy_scale = static_cast<float>(H) / static_cast<float>(new_H);
    const float sx_scale = static_cast<float>(W) / static_cast<float>(new_W);
    for (int32_t oy = 0; oy < new_H; ++oy) {
        float fy = (static_cast<float>(oy) + 0.5f) * sy_scale - 0.5f;
        fy = std::clamp(fy, 0.0f, static_cast<float>(H - 1));
        int32_t y0 = static_cast<int32_t>(std::floor(fy));
        int32_t y1 = std::min(y0 + 1, H - 1);
        float wy = fy - static_cast<float>(y0);
        for (int32_t ox = 0; ox < new_W; ++ox) {
            float fx = (static_cast<float>(ox) + 0.5f) * sx_scale - 0.5f;
            fx = std::clamp(fx, 0.0f, static_cast<float>(W - 1));
            int32_t x0 = static_cast<int32_t>(std::floor(fx));
            int32_t x1 = std::min(x0 + 1, W - 1);
            float wx = fx - static_cast<float>(x0);
            const uint8_t* p00 = src + (static_cast<size_t>(y0) * W + x0) * 3;
            const uint8_t* p01 = src + (static_cast<size_t>(y0) * W + x1) * 3;
            const uint8_t* p10 = src + (static_cast<size_t>(y1) * W + x0) * 3;
            const uint8_t* p11 = src + (static_cast<size_t>(y1) * W + x1) * 3;
            uint8_t* out = dst.data() + (static_cast<size_t>(oy) * new_W + ox) * 3;
            for (int c = 0; c < 3; ++c) {
                float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                int v = static_cast<int>(std::lround(top * (1.0f - wy) + bot * wy));
                out[c] = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
    }
}

float lower_median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) / 2];
}

// Residual block: x = x + conv2(relu(conv1(relu(x)))) (MXFP8 when available, else BF16)
void run_resblock_auto(
    const blackwell::GemmEngine& gemm,
    const ResBlockWeights& rb,
    bf16* x_inout, bf16* tmp1, bf16* tmp2,
    bf16* im2col_bf16, size_t im2col_bf16_elems,
    fp8_e4m3* im2col_fp8, uint8_t* im2col_sf, size_t im2col_fp8_elems,
    int32_t H, int32_t W, int32_t C, cudaStream_t stream) {
    if (rb.conv1_mx.data != nullptr) {
        run_conv3x3_nhwc_mxfp8(gemm, x_inout, rb.conv1_mx, rb.conv1_b, tmp1, im2col_fp8, im2col_sf, im2col_fp8_elems, H, W, C, C, 1, true, stream);
        run_conv3x3_nhwc_mxfp8(gemm, tmp1,    rb.conv2_mx, rb.conv2_b, tmp2, im2col_fp8, im2col_sf, im2col_fp8_elems, H, W, C, C, 1, true, stream);
    } else {
        run_conv3x3_nhwc_bf16(gemm, x_inout, rb.conv1_w, rb.conv1_b, tmp1, im2col_bf16, im2col_bf16_elems, H, W, C, C, 1, true, stream);
        run_conv3x3_nhwc_bf16(gemm, tmp1,    rb.conv2_w, rb.conv2_b, tmp2, im2col_bf16, im2col_bf16_elems, H, W, C, C, 1, true, stream);
    }
    launch_add_inplace_bf16(x_inout, tmp2, static_cast<int64_t>(H) * W * C, stream);
}

} // namespace

DepthPro2Engine::DepthPro2Engine(const std::string& model_dir, const std::string& fov_dir, bool use_mxfp8)
    : gemm_(32ULL * 1024 * 1024) {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasLtCreate(&lt_f32_));
    CUDA_CHECK(cudaMalloc(&lt_f32_ws_, lt_f32_ws_bytes_));

    load_depthpro2_weights(model_dir, use_mxfp8, weights_, stream_);
    if (!fov_dir.empty()) {
        load_fov_weights(fov_dir, fov_, stream_);
    }
}

DepthPro2Engine::~DepthPro2Engine() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (scratch_) cudaFree(scratch_);
    if (dec_scratch_) cudaFree(dec_scratch_);
    if (fov_scratch_) cudaFree(fov_scratch_);
    if (lt_f32_ws_) cudaFree(lt_f32_ws_);
    if (lt_f32_) {
        clear_gemm_f32_cache(lt_f32_);
        cublasLtDestroy(lt_f32_);
    }
    if (stream_) cudaStreamDestroy(stream_);
}

void DepthPro2Engine::ensure_scratch(size_t bytes) {
    if (bytes <= scratch_bytes_) return;
    if (scratch_) {
        CUDA_CHECK(cudaFree(scratch_));
        scratch_ = nullptr;
        scratch_bytes_ = 0;
    }
    const size_t alloc_bytes = align256(bytes + 16ULL * 1024 * 1024);
    CUDA_CHECK(cudaMalloc(&scratch_, alloc_bytes));
    scratch_bytes_ = alloc_bytes;
}

void DepthPro2Engine::ensure_dec_scratch(size_t bytes) {
    if (bytes <= dec_scratch_bytes_) return;
    if (dec_scratch_) {
        CUDA_CHECK(cudaFree(dec_scratch_));
        dec_scratch_ = nullptr;
        dec_scratch_bytes_ = 0;
    }
    const size_t alloc_bytes = align256(bytes + 16ULL * 1024 * 1024);
    CUDA_CHECK(cudaMalloc(&dec_scratch_, alloc_bytes));
    dec_scratch_bytes_ = alloc_bytes;
}

void DepthPro2Engine::ensure_fov_scratch(size_t bytes) {
    if (bytes <= fov_scratch_bytes_) return;
    if (fov_scratch_) {
        CUDA_CHECK(cudaFree(fov_scratch_));
        fov_scratch_ = nullptr;
        fov_scratch_bytes_ = 0;
    }
    const size_t alloc_bytes = align256(bytes);
    CUDA_CHECK(cudaMalloc(&fov_scratch_, alloc_bytes));
    fov_scratch_bytes_ = alloc_bytes;
}

void DepthPro2Engine::run_vit_linear(
    const bf16* in_bf16, const fp8_e4m3* in_fp8, const uint8_t* in_sf,
    const MxFp8Weight& w_mx, const bf16* w_bf16, const bf16* bias,
    bf16* out, int32_t M, int32_t padded_M, int32_t N, int32_t K) {
    if (weights_.use_mxfp8 && w_mx.data != nullptr) {
        gemm_.gemm_mxfp8_nt(in_fp8, in_sf, w_mx.data, w_mx.sf, out, padded_M, N, K, stream_, bias);
    } else {
        gemm_.gemm_bf16_nt(in_bf16, w_bf16, out, M, N, K, stream_, bias);
    }
}

void DepthPro2Engine::run_vit_block_standard(
    int32_t layer_idx, bf16* tokens, int32_t B, int32_t L, int32_t num_prefix, int32_t N_patches,
    const float* cos_tbl, const float* sin_tbl,
    bf16* buf_norm, fp8_e4m3* buf_fp8, uint8_t* buf_sf,
    bf16* buf_qkv, bf16* buf_q, bf16* buf_k, bf16* buf_v,
    float* buf_qs, float* buf_ks, float* buf_vs,
    bf16* buf_attn, bf16* buf_proj, bf16* buf_mlp) {

    const auto& c = weights_.cfg;
    const auto& blk = weights_.blocks[layer_idx];
    const int32_t M = B * L;
    const int32_t pM = align_up(M, 128);
    const int32_t C = c.embed_dim;
    const int32_t D_mlp = c.mlp_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    const int32_t fc1_out = c.use_swiglu ? (2 * D_mlp) : D_mlp;

    if (weights_.use_mxfp8) {
        // 1. LayerNorm -> MXFP8 -> QKV GEMM
        launch_layernorm_mxfp8(tokens, blk.norm1_w, blk.norm1_b, buf_fp8, buf_sf, M, pM, C, c.ln_eps, stream_);
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.qkv_w.data, blk.qkv_w.sf, buf_qkv, pM, 3 * C, C, stream_, nullptr);

        // 2. Single-pass fused QKV split + 2D RoPE + FP8 quant -> Blackwell FP8 m16n8k32 FlashAttention -> direct MXFP8!
        fp8_e4m3* q_fp8 = reinterpret_cast<fp8_e4m3*>(buf_q);
        fp8_e4m3* k_fp8 = reinterpret_cast<fp8_e4m3*>(buf_k);
        fp8_e4m3* v_fp8 = reinterpret_cast<fp8_e4m3*>(buf_v);
        launch_split_qkv_dinov3_rope_fp8(
            buf_qkv, q_fp8, k_fp8, v_fp8, buf_qs, buf_ks, buf_vs,
            cos_tbl, sin_tbl, B, L, num_prefix, N_patches, c.num_heads, stream_);
        launch_rect_flash_attn_d64_fp8_mxfp8_out(
            q_fp8, k_fp8, v_fp8, buf_qs, buf_ks, buf_vs,
            buf_fp8, buf_sf, B, L, L, pM, c.num_heads, scale, stream_);

        // 3. attn.proj (NO separate bias kernel — proj_b fused into LayerScale1!)
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.proj_w.data, blk.proj_w.sf, buf_proj, pM, C, C, stream_, nullptr);

        // 4. Fused (proj + proj_b)*gamma_1 + res + norm2 -> MXFP8 -> MLP fc1 (NO separate bias kernel!)
        launch_layerscale_res_ln_mxfp8(buf_proj, blk.proj_b, blk.gamma_1, tokens, blk.norm2_w, blk.norm2_b, buf_fp8, buf_sf, M, pM, C, c.ln_eps, stream_);
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.fc1_w.data, blk.fc1_w.sf, buf_mlp, pM, fc1_out, C, stream_, nullptr);

        // 5. Fused (fc1 + fc1_b) -> SwiGLU/GELU -> MXFP8 -> MLP fc2 (NO separate bias kernel!)
        if (c.use_swiglu) {
            launch_swiglu_bias_mxfp8(buf_mlp, blk.fc1_b, buf_fp8, buf_sf, M, pM, D_mlp, stream_);
        } else {
            launch_gelu_erf_mxfp8(buf_mlp, blk.fc1_b, buf_fp8, buf_sf, M, pM, D_mlp, stream_);
        }
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.fc2_w.data, blk.fc2_w.sf, buf_proj, pM, C, D_mlp, stream_, nullptr);

        // 6. Fused (fc2 + fc2_b)*gamma_2 + res
        launch_layerscale_res_ln_bf16(buf_proj, blk.fc2_b, blk.gamma_2, tokens, nullptr, nullptr, nullptr, M, C, c.ln_eps, stream_);
    } else {
        launch_layernorm_bf16(tokens, blk.norm1_w, blk.norm1_b, buf_norm, M, C, c.ln_eps, stream_);
        gemm_.gemm_bf16_nt(buf_norm, blk.qkv_bf16, buf_qkv, M, 3 * C, C, stream_, nullptr);
        launch_split_qkv_dinov3_rope(buf_qkv, buf_q, buf_k, buf_v, cos_tbl, sin_tbl, B, L, num_prefix, N_patches, c.num_heads, c.head_dim, stream_);
        launch_rect_flash_attn_d64_bf16(buf_q, buf_k, buf_v, buf_attn, B, L, L, c.num_heads, scale, stream_);
        gemm_.gemm_bf16_nt(buf_attn, blk.proj_bf16, buf_proj, M, C, C, stream_, nullptr);
        launch_layerscale_res_ln_bf16(buf_proj, blk.proj_b, blk.gamma_1, tokens, blk.norm2_w, blk.norm2_b, buf_norm, M, C, c.ln_eps, stream_);
        gemm_.gemm_bf16_nt(buf_norm, blk.fc1_bf16, buf_mlp, M, fc1_out, C, stream_, blk.fc1_b);
        if (c.use_swiglu) {
            blackwell::launch_fused_swiglu(buf_mlp, buf_qkv, M, D_mlp, stream_);
        } else {
            launch_gelu_erf_bf16(buf_mlp, buf_mlp, M, D_mlp, stream_);
        }
        gemm_.gemm_bf16_nt(c.use_swiglu ? buf_qkv : buf_mlp, blk.fc2_bf16, buf_proj, M, C, D_mlp, stream_, nullptr);
        launch_layerscale_res_ln_bf16(buf_proj, blk.fc2_b, blk.gamma_2, tokens, nullptr, nullptr, nullptr, M, C, c.ln_eps, stream_);
    }
}

void DepthPro2Engine::run_vit_block_ring_kv(
    int32_t layer_idx, int32_t cf_slot, bf16* tokens_single, int32_t N,
    const float* cos_tbl, const float* sin_tbl,
    bf16* buf_norm, fp8_e4m3* buf_fp8, uint8_t* buf_sf,
    bf16* buf_qkv, bf16* buf_q, bf16* buf_k, bf16* buf_v,
    float* buf_qs, float* buf_ks, float* buf_vs,
    bf16* buf_attn, bf16* buf_proj, bf16* buf_mlp,
    bf16* buf_pooled_prefix, bf16* buf_pooled_qkv) {

    const auto& c = weights_.cfg;
    const auto& blk = weights_.blocks[layer_idx];
    const int32_t P = c.num_prefix_tokens; // 5
    const int32_t C = c.embed_dim;
    const int32_t D_mlp = c.mlp_dim;
    const int32_t pN = align_up(N, 128);
    const int32_t pP = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    const int32_t fc1_out = c.use_swiglu ? (2 * D_mlp) : D_mlp;

    bf16* cur_prefix  = tokens_single;           // [P, C] (kept unmodified!)
    bf16* cur_patches = tokens_single + P * C;   // [N, C]

    const int32_t slot = ring_.seen % ring_.window;
    const int32_t live_frames = std::min(ring_.seen + 1, ring_.window);
    const int32_t kv_len = P + live_frames * N;

    if (weights_.use_mxfp8 && ring_.fp8_mode) {
        // 1. QKV + 2D RoPE + FP8 on current frame's N patches
        launch_layernorm_mxfp8(cur_patches, blk.norm1_w, blk.norm1_b, buf_fp8, buf_sf, N, pN, C, c.ln_eps, stream_);
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.qkv_w.data, blk.qkv_w.sf, buf_qkv, pN, 3 * C, C, stream_, nullptr);
        fp8_e4m3* q_fp8 = reinterpret_cast<fp8_e4m3*>(buf_q);
        fp8_e4m3* k_fp8 = reinterpret_cast<fp8_e4m3*>(buf_k);
        fp8_e4m3* v_fp8 = reinterpret_cast<fp8_e4m3*>(buf_v);
        launch_split_qkv_dinov3_rope_fp8(
            buf_qkv, q_fp8, k_fp8, v_fp8, buf_qs, buf_ks, buf_vs,
            cos_tbl, sin_tbl, 1, N, 0, N, c.num_heads, stream_);

        // 2. Pooled prefix -> FP8 K, V (no RoPE)
        launch_ring_update_prefix(cur_prefix, ring_.prefix_ring[cf_slot], buf_pooled_prefix, slot, live_frames, P, C, stream_);
        launch_layernorm_mxfp8(buf_pooled_prefix, blk.norm1_w, blk.norm1_b, buf_fp8, buf_sf, P, pP, C, c.ln_eps, stream_);
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.qkv_w.data, blk.qkv_w.sf, buf_pooled_qkv, pP, 3 * C, C, stream_, nullptr);

        fp8_e4m3* pq_fp8 = reinterpret_cast<fp8_e4m3*>(buf_pooled_prefix + P * C);
        fp8_e4m3* pk_fp8 = pq_fp8 + P * C;
        fp8_e4m3* pv_fp8 = pk_fp8 + P * C;
        float* pqs = reinterpret_cast<float*>(buf_pooled_prefix + 3 * P * C);
        float* pks = pqs + P * c.num_heads;
        float* pvs = pks + P * c.num_heads;
        launch_split_qkv_dinov3_rope_fp8(
            buf_pooled_qkv, pq_fp8, pk_fp8, pv_fp8, pqs, pks, pvs,
            nullptr, nullptr, 1, P, P, N, c.num_heads, stream_);

        // 3. Write FP8 K, V & scales to FP8 Ring FIFO KV Cache (half VRAM!)
        launch_ring_write_kv_fp8(
            pk_fp8, pv_fp8, pks, pvs, k_fp8, v_fp8, buf_ks, buf_vs,
            ring_.k_ring_fp8[cf_slot], ring_.v_ring_fp8[cf_slot],
            ring_.ks_ring[cf_slot], ring_.vs_ring[cf_slot],
            slot, P, N, c.num_heads, c.head_dim, stream_);

        // 4. Rectangular FP8 m16n8k32 FlashAttention -> direct MXFP8!
        launch_rect_flash_attn_d64_fp8_mxfp8_out(
            q_fp8, ring_.k_ring_fp8[cf_slot], ring_.v_ring_fp8[cf_slot],
            buf_qs, ring_.ks_ring[cf_slot], ring_.vs_ring[cf_slot],
            buf_fp8, buf_sf, 1, N, kv_len, pN, c.num_heads, scale, stream_);

        // 5. proj + LayerScale1 + norm2 + MLP + LayerScale2 with ALL biases fused!
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.proj_w.data, blk.proj_w.sf, buf_proj, pN, C, C, stream_, nullptr);
        launch_layerscale_res_ln_mxfp8(buf_proj, blk.proj_b, blk.gamma_1, cur_patches, blk.norm2_w, blk.norm2_b, buf_fp8, buf_sf, N, pN, C, c.ln_eps, stream_);
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.fc1_w.data, blk.fc1_w.sf, buf_mlp, pN, fc1_out, C, stream_, nullptr);
        if (c.use_swiglu) {
            launch_swiglu_bias_mxfp8(buf_mlp, blk.fc1_b, buf_fp8, buf_sf, N, pN, D_mlp, stream_);
        } else {
            launch_gelu_erf_mxfp8(buf_mlp, blk.fc1_b, buf_fp8, buf_sf, N, pN, D_mlp, stream_);
        }
        gemm_.gemm_mxfp8_nt(buf_fp8, buf_sf, blk.fc2_w.data, blk.fc2_w.sf, buf_proj, pN, C, D_mlp, stream_, nullptr);
        launch_layerscale_res_ln_bf16(buf_proj, blk.fc2_b, blk.gamma_2, cur_patches, nullptr, nullptr, nullptr, N, C, c.ln_eps, stream_);
    } else {
        launch_layernorm_bf16(cur_patches, blk.norm1_w, blk.norm1_b, buf_norm, N, C, c.ln_eps, stream_);
        gemm_.gemm_bf16_nt(buf_norm, blk.qkv_bf16, buf_qkv, N, 3 * C, C, stream_, nullptr);
        launch_split_qkv_dinov3_rope(buf_qkv, buf_q, buf_k, buf_v, cos_tbl, sin_tbl, 1, N, 0, N, c.num_heads, c.head_dim, stream_);
        launch_ring_update_prefix(cur_prefix, ring_.prefix_ring[cf_slot], buf_pooled_prefix, slot, live_frames, P, C, stream_);
        launch_layernorm_bf16(buf_pooled_prefix, blk.norm1_w, blk.norm1_b, buf_norm, P, C, c.ln_eps, stream_);
        gemm_.gemm_bf16_nt(buf_norm, blk.qkv_bf16, buf_pooled_qkv, P, 3 * C, C, stream_, nullptr);
        bf16* pooled_q = buf_pooled_prefix + P * C;
        bf16* pooled_k = pooled_q + P * C;
        bf16* pooled_v = pooled_k + P * C;
        launch_split_qkv_dinov3_rope(buf_pooled_qkv, pooled_q, pooled_k, pooled_v, nullptr, nullptr, 1, P, P, N, c.num_heads, c.head_dim, stream_);
        launch_ring_write_kv(pooled_k, pooled_v, buf_k, buf_v, ring_.k_ring[cf_slot], ring_.v_ring[cf_slot], slot, P, N, c.num_heads, c.head_dim, stream_);
        launch_rect_flash_attn_d64_bf16(buf_q, ring_.k_ring[cf_slot], ring_.v_ring[cf_slot], buf_attn, 1, N, kv_len, c.num_heads, scale, stream_);
        gemm_.gemm_bf16_nt(buf_attn, blk.proj_bf16, buf_proj, N, C, C, stream_, nullptr);
        launch_layerscale_res_ln_bf16(buf_proj, blk.proj_b, blk.gamma_1, cur_patches, blk.norm2_w, blk.norm2_b, buf_norm, N, C, c.ln_eps, stream_);
        gemm_.gemm_bf16_nt(buf_norm, blk.fc1_bf16, buf_mlp, N, fc1_out, C, stream_, blk.fc1_b);
        if (c.use_swiglu) {
            blackwell::launch_fused_swiglu(buf_mlp, buf_qkv, N, D_mlp, stream_);
        } else {
            launch_gelu_erf_bf16(buf_mlp, buf_mlp, N, D_mlp, stream_);
        }
        gemm_.gemm_bf16_nt(c.use_swiglu ? buf_qkv : buf_mlp, blk.fc2_bf16, buf_proj, N, C, D_mlp, stream_, nullptr);
        launch_layerscale_res_ln_bf16(buf_proj, blk.fc2_b, blk.gamma_2, cur_patches, nullptr, nullptr, nullptr, N, C, c.ln_eps, stream_);
    }
}

void DepthPro2Engine::decode_single_frame(
    const std::array<const bf16*, 4>& tapped_patches,
    int32_t gh, int32_t gw, int32_t H, int32_t W, float f_px,
    float* d_inv_out, float* d_depth_out) {

    const auto& c = weights_.cfg;
    const int32_t C = c.embed_dim;
    const int32_t D = c.dim_decoder;
    const int32_t Dh = D / 2;
    const int32_t N = gh * gw;
    const int32_t pad_H = gh * 16;
    const int32_t pad_W = gw * 16;

    // Pyramid spatial sizes:
    const int32_t h0 = 4 * gh, w0 = 4 * gw;
    const int32_t h1 = 2 * gh, w1 = 2 * gw;
    const int32_t h2 = gh,     w2 = gw;
    const int32_t h3 = gh / 2, w3 = gw / 2;
    const int32_t h_half = 8 * gh, w_half = 8 * gw;

    // Fixed 32 MB strip-tiled im2col buffer (BF16 or FP8+SF!) works for ANY resolution up to 6K!
    const size_t im2col_bf16_elems = 16ULL * 1024 * 1024; // 32 MB BF16
    const size_t im2col_fp8_elems  = 32ULL * 1024 * 1024; // 32 MB FP8 (2x more rows per strip!)
    const size_t im2col_sf_bytes   = 4ULL * 1024 * 1024;  // generous swizzled sf buffer
    const size_t im2col_f32_elems  = 16ULL * 1024 * 1024; // 64 MB FP32 (larger strips for TF32 Tensor Cores!)
    const size_t deconv_strip_elems = 32ULL * 1024 * 1024; // 64 MB BF16 strip buffer

    const int32_t max_strip_half = 64;
    const int32_t max_in_half = std::min(h_half, max_strip_half + 4);
    const int32_t max_out_full = max_in_half * 2;

    const size_t slack_D = 128ULL * D; // MXFP8 trailing-row alignment slack
    const size_t p0_elems = static_cast<size_t>(h0) * w0 * D + slack_D;
    const size_t p1_elems = static_cast<size_t>(h1) * w1 * D + slack_D;
    const size_t p2_elems = static_cast<size_t>(h2) * w2 * D + slack_D;
    const size_t p3_elems = static_cast<size_t>(h3) * w3 * D + slack_D;
    const size_t half_elems = static_cast<size_t>(h_half) * w_half * D;

    const size_t re0_elems = static_cast<size_t>(h0) * w0 * c.dims_reassemble[0];
    const size_t re1_elems = static_cast<size_t>(h1) * w1 * c.dims_reassemble[1];
    const size_t re2_elems = static_cast<size_t>(h2) * w2 * c.dims_reassemble[2];
    const size_t re3_elems = static_cast<size_t>(h3) * w3 * c.dims_reassemble[3];
    const size_t re_tmp_max = std::max<size_t>({re0_elems, re1_elems, re2_elems, re3_elems});
    const size_t proj_max_elems = static_cast<size_t>(N) * std::max({c.dims_reassemble[0], c.dims_reassemble[1], c.dims_reassemble[2], c.dims_reassemble[3]});

    const size_t pyramid_bytes = align256(p0_elems * sizeof(bf16)) + align256(p1_elems * sizeof(bf16)) +
                                 align256(p2_elems * sizeof(bf16)) + align256(p3_elems * sizeof(bf16));
    const size_t phaseA_bytes = pyramid_bytes +
        align256(re_tmp_max * sizeof(bf16)) +
        align256(proj_max_elems * sizeof(bf16)) +
        align256(deconv_strip_elems * sizeof(bf16)) +
        align256(im2col_bf16_elems * sizeof(bf16)) +
        align256(im2col_sf_bytes);
    const size_t phaseB_bytes = pyramid_bytes +
        3 * align256(p0_elems * sizeof(bf16)) +
        align256(deconv_strip_elems * sizeof(bf16)) +
        align256(im2col_bf16_elems * sizeof(bf16)) +
        align256(im2col_sf_bytes);
    const size_t phaseC_bytes =
        align256(static_cast<size_t>(max_in_half) * w_half * D * sizeof(float)) +
        align256(static_cast<size_t>(max_in_half) * w_half * Dh * sizeof(float)) +
        align256(static_cast<size_t>(max_in_half) * w_half * 4 * Dh * sizeof(float)) +
        align256(static_cast<size_t>(max_out_full) * pad_W * Dh * sizeof(float)) +
        align256(static_cast<size_t>(max_out_full) * pad_W * 32 * sizeof(float)) +
        align256(static_cast<size_t>(max_out_full) * pad_W * sizeof(float)) +
        align256(static_cast<size_t>(pad_H) * pad_W * sizeof(float)) +
        align256(im2col_f32_elems * sizeof(float));

    const size_t dec_need_bytes = align256(half_elems * sizeof(bf16)) + std::max({phaseA_bytes, phaseB_bytes, phaseC_bytes}) + 4ULL * 1024 * 1024;
    ensure_dec_scratch(dec_need_bytes);
    BumpAlloc dec_arena{static_cast<uint8_t*>(dec_scratch_), 0, dec_scratch_bytes_};

    bf16* dec_half = dec_arena.alloc<bf16>(half_elems);
    const size_t mark_after_half = dec_arena.off;

    auto run_deconv_striped_bf16 = [&](const bf16* in, const bf16* w_deconv, const bf16* bias, bf16* out,
                                       int32_t hi, int32_t wi, int32_t ci, int32_t co, int32_t S, bf16* tmp_buf) {
        const size_t row_elems = static_cast<size_t>(wi) * S * S * co;
        const int32_t max_rows = std::max<int32_t>(1, static_cast<int32_t>(deconv_strip_elems / row_elems));
        for (int32_t y0 = 0; y0 < hi; y0 += max_rows) {
            const int32_t sh = std::min(max_rows, hi - y0);
            gemm_.gemm_bf16_nt(in + static_cast<int64_t>(y0) * wi * ci, w_deconv, tmp_buf, sh * wi, S * S * co, ci, stream_, nullptr);
            launch_deconv_unshuffle_bf16(tmp_buf, bias, out + static_cast<int64_t>(y0 * S) * (wi * S) * co, sh, wi, co, S, stream_);
        }
    };

    // Phase A: Reassemble 4 levels + decoder.convs[i] (MXFP8!) -> p0..p3
    bf16* p0 = dec_arena.alloc<bf16>(p0_elems);
    bf16* p1 = dec_arena.alloc<bf16>(p1_elems);
    bf16* p2 = dec_arena.alloc<bf16>(p2_elems);
    bf16* p3 = dec_arena.alloc<bf16>(p3_elems);
    const size_t mark_after_pyr = dec_arena.off;
    {
        bf16* re_buf      = dec_arena.alloc<bf16>(re_tmp_max);
        bf16* proj_buf    = dec_arena.alloc<bf16>(proj_max_elems);
        bf16* deconv_tmp  = dec_arena.alloc<bf16>(deconv_strip_elems);
        bf16* im2col_bf16 = dec_arena.alloc<bf16>(im2col_bf16_elems);
        uint8_t* im2col_sf = dec_arena.alloc<uint8_t>(im2col_sf_bytes);
        fp8_e4m3* im2col_fp8 = reinterpret_cast<fp8_e4m3*>(im2col_bf16);

        auto run_dec_conv = [&](int idx, const bf16* in, bf16* out, int32_t hi, int32_t wi, int32_t ci) {
            if (weights_.dec_conv_mx[idx].data != nullptr) {
                run_conv3x3_nhwc_mxfp8(gemm_, in, weights_.dec_conv_mx[idx], nullptr, out, im2col_fp8, im2col_sf, im2col_fp8_elems, hi, wi, ci, D, 1, false, stream_);
            } else {
                run_conv3x3_nhwc_bf16(gemm_, in, weights_.dec_conv_w[idx], nullptr, out, im2col_bf16, im2col_bf16_elems, hi, wi, ci, D, 1, false, stream_);
            }
        };

        // Level 0 (1/16 -> 1/4)
        gemm_.gemm_bf16_nt(tapped_patches[0], weights_.re_proj_w[0], proj_buf, N, c.dims_reassemble[0], C, stream_, weights_.re_proj_b[0]);
        run_deconv_striped_bf16(proj_buf, weights_.re0_deconv_w, weights_.re0_deconv_b, re_buf, gh, gw, c.dims_reassemble[0], c.dims_reassemble[0], 4, deconv_tmp);
        run_dec_conv(0, re_buf, p0, h0, w0, c.dims_reassemble[0]);

        // Level 1 (1/16 -> 1/8)
        gemm_.gemm_bf16_nt(tapped_patches[1], weights_.re_proj_w[1], proj_buf, N, c.dims_reassemble[1], C, stream_, weights_.re_proj_b[1]);
        run_deconv_striped_bf16(proj_buf, weights_.re1_deconv_w, weights_.re1_deconv_b, re_buf, gh, gw, c.dims_reassemble[1], c.dims_reassemble[1], 2, deconv_tmp);
        run_dec_conv(1, re_buf, p1, h1, w1, c.dims_reassemble[1]);

        // Level 2 (1/16)
        gemm_.gemm_bf16_nt(tapped_patches[2], weights_.re_proj_w[2], re_buf, N, c.dims_reassemble[2], C, stream_, weights_.re_proj_b[2]);
        run_dec_conv(2, re_buf, p2, h2, w2, c.dims_reassemble[2]);

        // Level 3 (1/16 -> 1/32)
        gemm_.gemm_bf16_nt(tapped_patches[3], weights_.re_proj_w[3], proj_buf, N, c.dims_reassemble[3], C, stream_, weights_.re_proj_b[3]);
        run_conv3x3_nhwc_bf16(gemm_, proj_buf, weights_.re3_conv_w, weights_.re3_conv_b, re_buf, im2col_bf16, im2col_bf16_elems, gh, gw, c.dims_reassemble[3], c.dims_reassemble[3], 2, false, stream_);
        run_dec_conv(3, re_buf, p3, h3, w3, c.dims_reassemble[3]);
    }

    // Phase B: DPTDecoder bottom-up fusion (MXFP8 3x3 ResBlocks!) -> dec_half (1/2 res)
    dec_arena.off = mark_after_pyr;
    {
        bf16* rb_t1       = dec_arena.alloc<bf16>(p0_elems);
        bf16* rb_t2       = dec_arena.alloc<bf16>(p0_elems);
        bf16* fus_cur     = dec_arena.alloc<bf16>(p0_elems);
        bf16* deconv_tmp  = dec_arena.alloc<bf16>(deconv_strip_elems);
        bf16* im2col_bf16 = dec_arena.alloc<bf16>(im2col_bf16_elems);
        uint8_t* im2col_sf = dec_arena.alloc<uint8_t>(im2col_sf_bytes);
        fp8_e4m3* im2col_fp8 = reinterpret_cast<fp8_e4m3*>(im2col_bf16);

        auto run_fusion = [&](int level, bf16* x_in, bf16* skip, bf16* x_out, int32_t hi, int32_t wi) {
            const auto& f = weights_.fusions[level];
            if (f.has_skip && skip != nullptr) {
                run_resblock_auto(gemm_, f.res1, skip, rb_t1, rb_t2, im2col_bf16, im2col_bf16_elems, im2col_fp8, im2col_sf, im2col_fp8_elems, hi, wi, D, stream_);
                launch_add_inplace_bf16(x_in, skip, static_cast<int64_t>(hi) * wi * D, stream_);
            }
            run_resblock_auto(gemm_, f.res2, x_in, rb_t1, rb_t2, im2col_bf16, im2col_bf16_elems, im2col_fp8, im2col_sf, im2col_fp8_elems, hi, wi, D, stream_);
            if (level == 0) {
                run_deconv_striped_bf16(x_in, f.deconv_w, nullptr, dec_half, hi, wi, D, D, 2, deconv_tmp);
                const int32_t strip_rows = std::max<int32_t>(1, static_cast<int32_t>((p0_elems - slack_D) / (static_cast<size_t>(w_half) * D)));
                for (int32_t y0 = 0; y0 < h_half; y0 += strip_rows) {
                    const int32_t sh = std::min(strip_rows, h_half - y0);
                    bf16* row_ptr = dec_half + static_cast<int64_t>(y0) * w_half * D;
                    gemm_.gemm_bf16_nt(row_ptr, f.out_conv_w, rb_t1, sh * w_half, D, D, stream_, f.out_conv_b);
                    CUDA_CHECK(cudaMemcpyAsync(row_ptr, rb_t1, static_cast<size_t>(sh) * w_half * D * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
                }
            } else {
                run_deconv_striped_bf16(x_in, f.deconv_w, nullptr, rb_t1, hi, wi, D, D, 2, deconv_tmp);
                gemm_.gemm_bf16_nt(rb_t1, f.out_conv_w, x_out, (2 * hi) * (2 * wi), D, D, stream_, f.out_conv_b);
            }
        };

        run_fusion(3, p3,      nullptr, fus_cur,  h3, w3);
        run_fusion(2, fus_cur, p2,      fus_cur,  h2, w2);
        run_fusion(1, fus_cur, p1,      fus_cur,  h1, w1);
        run_fusion(0, fus_cur, p0,      dec_half, h0, w0);
    }

    // Phase C: Strip-Tiled TF32 Tensor Core InverseDepthHead + fast direct dot32 head.4!
    dec_arena.off = mark_after_half;
    float* h_in_f32    = dec_arena.alloc<float>(static_cast<size_t>(max_in_half) * w_half * D);
    float* h0_out      = dec_arena.alloc<float>(static_cast<size_t>(max_in_half) * w_half * Dh);
    float* h1_tmp      = dec_arena.alloc<float>(static_cast<size_t>(max_in_half) * w_half * 4 * Dh);
    float* h1_out      = dec_arena.alloc<float>(static_cast<size_t>(max_out_full) * pad_W * Dh);
    float* h2_out      = dec_arena.alloc<float>(static_cast<size_t>(max_out_full) * pad_W * 32);
    float* h4_out      = dec_arena.alloc<float>(static_cast<size_t>(max_out_full) * pad_W);
    float* inv_padded  = dec_arena.alloc<float>(static_cast<size_t>(pad_H) * pad_W);
    float* im2col_f32  = dec_arena.alloc<float>(im2col_f32_elems);

    // 3. Exact Strip-Tiled TF32/FP32 InverseDepthHead (halo = 2 half-res rows = bit-exact!)
    constexpr int32_t kHalo = 2;
    for (int32_t y0 = 0; y0 < h_half; y0 += max_strip_half) {
        const int32_t y1 = std::min(h_half, y0 + max_strip_half);
        const int32_t in_y0 = std::max(0, y0 - kHalo);
        const int32_t in_y1 = std::min(h_half, y1 + kHalo);
        const int32_t in_h  = in_y1 - in_y0;
        const int32_t out_h = in_h * 2;

        launch_bf16_to_f32(
            dec_half + static_cast<int64_t>(in_y0) * w_half * D,
            h_in_f32, static_cast<int64_t>(in_h) * w_half * D, stream_);

        // head.0: 3x3 Conv (D -> Dh) TF32 Tensor Core
        run_conv3x3_nhwc_f32(
            lt_f32_, lt_f32_ws_, lt_f32_ws_bytes_,
            h_in_f32, weights_.head0_w, weights_.head0_b, h0_out,
            im2col_f32, im2col_f32_elems, in_h, w_half, D, Dh, false, false, stream_);

        // head.1: 2x2 Deconv (Dh -> Dh, stride=2) TF32 Tensor Core
        run_gemm_f32_nt(
            lt_f32_, lt_f32_ws_, lt_f32_ws_bytes_,
            h0_out, weights_.head1_w, h1_tmp, in_h * w_half, 4 * Dh, Dh, nullptr, false, stream_);
        launch_deconv_unshuffle_f32(h1_tmp, weights_.head1_b, h1_out, in_h, w_half, Dh, 2, stream_);

        // head.2 + head.3: 3x3 Conv (Dh -> 32) + ReLU TF32 Tensor Core
        run_conv3x3_nhwc_f32(
            lt_f32_, lt_f32_ws_, lt_f32_ws_bytes_,
            h1_out, weights_.head2_w, weights_.head2_b, h2_out,
            im2col_f32, im2col_f32_elems, out_h, pad_W, Dh, 32, false, true, stream_);

        // head.4 + head.5: fast direct dot32 + ReLU (0.3 ms!)
        launch_head4_dot32_relu_f32(h2_out, weights_.head4_w, weights_.head4_b, h4_out, out_h * pad_W, stream_);

        // Copy valid non-halo full-res rows [2*(y0 - in_y0) .. 2*(y1 - in_y0)) into inv_padded[2*y0 .. 2*y1)
        const int32_t valid_off_full = (y0 - in_y0) * 2;
        const int32_t valid_h_full   = (y1 - y0) * 2;
        CUDA_CHECK(cudaMemcpyAsync(
            inv_padded + static_cast<int64_t>(y0 * 2) * pad_W,
            h4_out + static_cast<int64_t>(valid_off_full) * pad_W,
            static_cast<size_t>(valid_h_full) * pad_W * sizeof(float),
            cudaMemcpyDeviceToDevice, stream_));
    }

    // 4. Crop to (H, W) and compute depth = f_px / (W * inverse_depth)
    launch_crop_and_depth_f32(inv_padded, d_inv_out, d_depth_out, H, W, pad_W, f_px, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DepthPro2Engine::estimate_fov(
    const uint8_t* rgb_u8, int32_t H, int32_t W,
    float& out_hfov_deg, float& out_vfov_deg, float& out_f_px) {
    if (!fov_.loaded) {
        throw std::runtime_error("FOVEstimator not loaded (pass fov_dir to depthpro2_create)");
    }

    // 1. Exact FOVEstimator input_size + bilinear resize + 16:9 center crop
    const int32_t min_hw = std::min(H, W);
    const int32_t short_side = std::max(32, std::min(512, (min_hw / 32) * 32));
    const float scale = static_cast<float>(short_side) / static_cast<float>(min_hw);
    const int32_t full_h = std::max(32, static_cast<int32_t>(std::lround(H * scale / 32.0f)) * 32);
    const int32_t full_w = std::max(32, static_cast<int32_t>(std::lround(W * scale / 32.0f)) * 32);

    std::vector<uint8_t> resized;
    resize_rgb_bilinear_host(rgb_u8, H, W, resized, full_h, full_w);

    // Center crop if wider than 1.7778
    int32_t crop_h = full_h, crop_w = full_w;
    std::vector<uint8_t> cropped;
    const uint8_t* img_ptr = resized.data();
    const int32_t lo = std::min(full_h, full_w), hi = std::max(full_h, full_w);
    if (hi > 1.7778f * lo) {
        const int32_t keep = std::max(32, (static_cast<int32_t>(1.7778f * lo) / 32) * 32);
        const int32_t off = (hi - keep) / 2;
        if (full_w > full_h) {
            crop_w = keep;
            cropped.resize(static_cast<size_t>(crop_h) * crop_w * 3);
            for (int32_t y = 0; y < crop_h; ++y) {
                std::memcpy(cropped.data() + static_cast<size_t>(y) * crop_w * 3,
                            resized.data() + (static_cast<size_t>(y) * full_w + off) * 3,
                            static_cast<size_t>(crop_w) * 3);
            }
        } else {
            crop_h = keep;
            cropped.resize(static_cast<size_t>(crop_h) * crop_w * 3);
            std::memcpy(cropped.data(), resized.data() + static_cast<size_t>(off) * full_w * 3,
                        static_cast<size_t>(crop_h) * crop_w * 3);
        }
        img_ptr = cropped.data();
    }

    // 2. Run DINOv3-S trunk (C=384, 12 layers, 6 heads, d=64, BF16) + FOVHead (dim=248, 2 layers)
    const int32_t gh = crop_h / 16, gw = crop_w / 16;
    const int32_t N = gh * gw;
    const int32_t P = 5;
    const int32_t L = P + N;
    const int32_t C = 384;
    const int32_t ph = (gh + 1) / 2, pw = (gw + 1) / 2;
    const int32_t Lh = 1 + P + ph * pw;

    ensure_fov_scratch(64ULL * 1024 * 1024);
    BumpAlloc a{static_cast<uint8_t*>(fov_scratch_), 0, fov_scratch_bytes_};

    uint8_t* d_rgb = a.alloc<uint8_t>(static_cast<size_t>(crop_h) * crop_w * 3);
    CUDA_CHECK(cudaMemcpyAsync(d_rgb, img_ptr, static_cast<size_t>(crop_h) * crop_w * 3, cudaMemcpyHostToDevice, stream_));

    bf16* d_patches_raw = a.alloc<bf16>(static_cast<size_t>(N) * 768);
    bf16* d_patches     = a.alloc<bf16>(static_cast<size_t>(N) * C);
    bf16* d_tokens      = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_saved_pre   = a.alloc<bf16>(static_cast<size_t>(P) * C);
    bf16* d_taps        = a.alloc<bf16>(static_cast<size_t>(L) * (4 * C)); // [L, 4*384]
    bf16* d_norm        = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_qkv         = a.alloc<bf16>(static_cast<size_t>(L) * 3 * C);
    bf16* d_q           = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_k           = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_v           = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_attn        = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_proj        = a.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_mlp         = a.alloc<bf16>(static_cast<size_t>(L) * 4 * C);
    float* d_cos        = a.alloc<float>(static_cast<size_t>(N) * 32);
    float* d_sin        = a.alloc<float>(static_cast<size_t>(N) * 32);

    launch_image_to_patches_bf16(d_rgb, d_patches_raw, 1, crop_h, crop_w, crop_h, crop_w, stream_);
    gemm_.gemm_bf16_nt(d_patches_raw, fov_.patch_embed_w, d_patches, N, C, 768, stream_, fov_.patch_embed_b);
    launch_prepend_prefix_tokens(fov_.cls_token, fov_.reg_token, d_patches, d_tokens, 1, N, C, stream_);
    launch_build_dinov3_rope(d_cos, d_sin, gh, gw, 64, 100.0f, stream_);

    int tap_idx = 0;
    for (int i = 0; i < 12; ++i) {
        const auto& b = fov_.trunk_blocks[i];
        const bool is_cf = (i == 5 || i == 7 || i == 9 || i == 11);
        if (is_cf) {
            CUDA_CHECK(cudaMemcpyAsync(d_saved_pre, d_tokens, static_cast<size_t>(P) * C * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
        }
        launch_layernorm_bf16(d_tokens, b.norm1_w, b.norm1_b, d_norm, L, C, 1e-5f, stream_);
        gemm_.gemm_bf16_nt(d_norm, b.qkv_bf16, d_qkv, L, 3 * C, C, stream_, nullptr);
        launch_split_qkv_dinov3_rope(d_qkv, d_q, d_k, d_v, d_cos, d_sin, 1, L, P, N, 6, 64, stream_);
        launch_rect_flash_attn_d64_bf16(d_q, d_k, d_v, d_attn, 1, L, L, 6, 1.0f / 8.0f, stream_);
        gemm_.gemm_bf16_nt(d_attn, b.proj_bf16, d_proj, L, C, C, stream_, nullptr);
        launch_layerscale_res_ln_bf16(d_proj, b.proj_b, b.gamma_1, d_tokens, b.norm2_w, b.norm2_b, d_norm, L, C, 1e-5f, stream_);
        gemm_.gemm_bf16_nt(d_norm, b.fc1_bf16, d_mlp, L, 4 * C, C, stream_, b.fc1_b);
        launch_gelu_erf_bf16(d_mlp, d_mlp, L, 4 * C, stream_);
        gemm_.gemm_bf16_nt(d_mlp, b.fc2_bf16, d_proj, L, C, 4 * C, stream_, nullptr);
        launch_layerscale_res_ln_bf16(d_proj, b.fc2_b, b.gamma_2, d_tokens, nullptr, nullptr, nullptr, L, C, 1e-5f, stream_);

        if (is_cf) {
            // Single-frame FOVEstimator keeps pre-block prefix tokens on cross-frame blocks
            CUDA_CHECK(cudaMemcpyAsync(d_tokens, d_saved_pre, static_cast<size_t>(P) * C * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
        }

        if (i == 2 || i == 5 || i == 8 || i == 11) {
            // Apply tap_norms[tap_idx] -> d_norm [L, 384] and copy strided into d_taps [L, 4*384]
            launch_layernorm_bf16(d_tokens, fov_.tap_norm_w[tap_idx], fov_.tap_norm_b[tap_idx], d_norm, L, C, 1e-5f, stream_);
            CUDA_CHECK(cudaMemcpy2DAsync(
                d_taps + tap_idx * C, static_cast<size_t>(4 * C) * sizeof(bf16),
                d_norm,               static_cast<size_t>(C) * sizeof(bf16),
                static_cast<size_t>(C) * sizeof(bf16), L,
                cudaMemcpyDeviceToDevice, stream_));
            ++tap_idx;
        }
    }

    // FOVHead: proj(1536->248), split prefix [5,248] + patches [gh*gw,248] -> avg_pool + sincos -> 2L ViT -> Linear(248->2)
    constexpr int32_t HD = 248;
    bf16* d_hproj = a.alloc<bf16>(static_cast<size_t>(L) * HD);
    bf16* d_hx    = a.alloc<bf16>(static_cast<size_t>(Lh) * HD);
    bf16* d_hnorm = a.alloc<bf16>(static_cast<size_t>(Lh) * HD);
    bf16* d_hqkv  = a.alloc<bf16>(static_cast<size_t>(Lh) * 3 * HD);
    bf16* d_hattn = a.alloc<bf16>(static_cast<size_t>(Lh) * HD);
    bf16* d_hsub  = a.alloc<bf16>(static_cast<size_t>(Lh) * HD);
    bf16* d_hmlp  = a.alloc<bf16>(static_cast<size_t>(Lh) * 4 * HD);
    float* d_logits = a.alloc<float>(2);

    gemm_.gemm_bf16_nt(d_taps, fov_.proj_w, d_hproj, L, HD, 4 * C, stream_, fov_.proj_b);

    // Assemble d_hx = [query (1), prefix + prefix_embed (5), pooled_patches + sincos (ph*pw)]
    CUDA_CHECK(cudaMemcpyAsync(d_hx, fov_.query, HD * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_hx + HD, d_hproj, static_cast<size_t>(P) * HD * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
    launch_add_inplace_bf16(d_hx + HD, fov_.prefix_embed, static_cast<int64_t>(P) * HD, stream_);
    launch_fov_pool_and_sincos_bf16(d_hproj + P * HD, d_hx + (1 + P) * HD, gh, gw, ph, pw, HD, stream_);

    const float h_scale = 1.0f / std::sqrt(62.0f);
    for (int i = 0; i < 2; ++i) {
        const auto& hb = fov_.head_blocks[i];
        launch_layernorm_bf16(d_hx, hb.norm1_w, hb.norm1_b, d_hnorm, Lh, HD, 1e-5f, stream_);
        gemm_.gemm_bf16_nt(d_hnorm, hb.qkv_w, d_hqkv, Lh, 3 * HD, HD, stream_, hb.qkv_b);
        launch_fov_head_attn_bf16(d_hqkv, d_hattn, Lh, 4, 62, h_scale, stream_);
        gemm_.gemm_bf16_nt(d_hattn, hb.proj_w, d_hsub, Lh, HD, HD, stream_, hb.proj_b);
        launch_add_inplace_bf16(d_hx, d_hsub, static_cast<int64_t>(Lh) * HD, stream_);

        launch_layernorm_bf16(d_hx, hb.norm2_w, hb.norm2_b, d_hnorm, Lh, HD, 1e-5f, stream_);
        gemm_.gemm_bf16_nt(d_hnorm, hb.fc1_w, d_hmlp, Lh, 4 * HD, HD, stream_, hb.fc1_b);
        launch_gelu_erf_bf16(d_hmlp, d_hmlp, Lh, 4 * HD, stream_);
        gemm_.gemm_bf16_nt(d_hmlp, hb.fc2_w, d_hsub, Lh, HD, 4 * HD, stream_, hb.fc2_b);
        launch_add_inplace_bf16(d_hx, d_hsub, static_cast<int64_t>(Lh) * HD, stream_);
    }

    // Final norm on query token [0] -> Linear(248 -> 2)
    launch_layernorm_bf16(d_hx, fov_.norm_w, fov_.norm_b, d_hnorm, 1, HD, 1e-5f, stream_);
    gemm_.gemm_bf16_nt_f32out(d_hnorm, fov_.out_w, d_logits, 1, 2, HD, stream_);

    float h_logits[2];
    bf16 h_out_b[2];
    CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_out_b, fov_.out_b, 2 * sizeof(bf16), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const float l0 = h_logits[0] + __bfloat162float(h_out_b[0]);
    const float l1 = h_logits[1] + __bfloat162float(h_out_b[1]);
    float hfov = 1.0f + 178.0f / (1.0f + std::exp(-l0));
    float vfov = 1.0f + 178.0f / (1.0f + std::exp(-l1));

    if (crop_h != full_h || crop_w != full_w) {
        const float ch = static_cast<float>(crop_h) * H / static_cast<float>(full_h);
        const float cw = static_cast<float>(crop_w) * W / static_cast<float>(full_w);
        const float fx = (0.5f * cw) / std::tan(0.5f * hfov * kPi / 180.0f);
        const float fy = (0.5f * ch) / std::tan(0.5f * vfov * kPi / 180.0f);
        hfov = 2.0f * std::atan((0.5f * W) / fx) * 180.0f / kPi;
        vfov = 2.0f * std::atan((0.5f * H) / fy) * 180.0f / kPi;
    }

    out_hfov_deg = hfov;
    out_vfov_deg = vfov;
    if (W < H) {
        out_f_px = (0.5f * W) / std::tan(0.5f * hfov * kPi / 180.0f);
    } else {
        out_f_px = (0.5f * H) / std::tan(0.5f * vfov * kPi / 180.0f);
    }
}

void DepthPro2Engine::infer_clip(
    const uint8_t* rgb_u8, int32_t T, int32_t H, int32_t W, float f_px,
    float* inv_depth_out, float* depth_out, RunStats* stats) {

    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    RunStats st{};

    // 1. Focal length estimation if not given
    if (f_px <= 0.0f && fov_.loaded) {
        auto tf0 = Clock::now();
        std::vector<float> hfovs(T), vfovs(T);
        for (int32_t t = 0; t < T; ++t) {
            float dummy_f = 0.0f;
            estimate_fov(rgb_u8 + static_cast<size_t>(t) * H * W * 3, H, W, hfovs[t], vfovs[t], dummy_f);
        }
        const float med_h = lower_median(hfovs);
        const float med_v = lower_median(vfovs);
        f_px = (W < H) ? ((0.5f * W) / std::tan(0.5f * med_h * kPi / 180.0f))
                       : ((0.5f * H) / std::tan(0.5f * med_v * kPi / 180.0f));
        st.fov_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
    }
    st.f_px = f_px;

    const auto& c = weights_.cfg;
    const int32_t pad_H = align_up(H, kInputMultiple);
    const int32_t pad_W = align_up(W, kInputMultiple);
    const int32_t gh = pad_H / 16;
    const int32_t gw = pad_W / 16;
    const int32_t N = gh * gw;
    const int32_t P = c.num_prefix_tokens; // 5
    const int32_t L = P + N;
    const int32_t C = c.embed_dim;
    const int32_t M_std = T * L;
    const int32_t M_cf  = P + T * N;
    const int32_t M_max = std::max(M_std, M_cf);
    const int32_t pM_max = align_up(M_max, 128);
    const int32_t mlp_out = c.use_swiglu ? (2 * c.mlp_dim) : c.mlp_dim;

    st.padded_h = pad_H;
    st.padded_w = pad_W;
    st.num_patches = N;

    // 2. Allocate ViT encoder scratch
    const size_t rgb_bytes = static_cast<size_t>(T) * H * W * 3;
    const size_t fp8_cols_max = static_cast<size_t>(std::max(C, c.mlp_dim));
    const size_t qkv_elems = static_cast<size_t>(pM_max) * std::max(3 * C, c.mlp_dim);
    const size_t need_bytes =
        align256(rgb_bytes) +
        align256(static_cast<size_t>(T) * N * 768 * sizeof(bf16)) +
        align256(static_cast<size_t>(T) * N * C * sizeof(bf16)) +
        align256(static_cast<size_t>(M_max) * C * sizeof(bf16)) * 2 + // tokens + x_cf
        align256(static_cast<size_t>(4) * T * N * C * sizeof(bf16)) + // 4 tapped features
        align256(static_cast<size_t>(pM_max) * C * sizeof(bf16)) +    // norm
        align256(static_cast<size_t>(pM_max) * fp8_cols_max) +        // fp8
        align256(blackwell::mxfp8_sf_bytes(pM_max, static_cast<int32_t>(fp8_cols_max))) +
        align256(qkv_elems * sizeof(bf16)) +
        align256(static_cast<size_t>(M_max) * C * sizeof(bf16)) * 4 + // q, k, v, attn
        align256(static_cast<size_t>(M_max) * c.num_heads * sizeof(float)) * 3 + // qs, ks, vs
        align256(static_cast<size_t>(pM_max) * C * sizeof(bf16)) +    // proj
        align256(static_cast<size_t>(pM_max) * mlp_out * sizeof(bf16)) +
        align256(static_cast<size_t>(P) * C * sizeof(bf16)) +         // saved prefix for T==1 fast path
        align256(static_cast<size_t>(N) * 32 * sizeof(float)) * 2 +   // cos, sin
        align256(static_cast<size_t>(H) * W * sizeof(float)) * 2;     // d_inv_out, d_depth_out

    ensure_scratch(need_bytes);
    BumpAlloc ba{static_cast<uint8_t*>(scratch_), 0, scratch_bytes_};

    uint8_t* d_rgb      = ba.alloc<uint8_t>(rgb_bytes);
    bf16* d_patches_raw = ba.alloc<bf16>(static_cast<size_t>(T) * N * 768);
    bf16* d_patches     = ba.alloc<bf16>(static_cast<size_t>(T) * N * C);
    bf16* d_tokens      = ba.alloc<bf16>(static_cast<size_t>(M_max) * C);
    bf16* d_x_cf        = ba.alloc<bf16>(static_cast<size_t>(M_max) * C);
    std::array<bf16*, 4> d_taps{};
    for (int i = 0; i < 4; ++i) d_taps[i] = ba.alloc<bf16>(static_cast<size_t>(T) * N * C);
    bf16* d_norm        = ba.alloc<bf16>(static_cast<size_t>(pM_max) * C);
    fp8_e4m3* d_fp8     = ba.alloc<fp8_e4m3>(static_cast<size_t>(pM_max) * fp8_cols_max);
    uint8_t* d_sf       = ba.alloc<uint8_t>(blackwell::mxfp8_sf_bytes(pM_max, static_cast<int32_t>(fp8_cols_max)));
    bf16* d_qkv         = ba.alloc<bf16>(qkv_elems);
    bf16* d_q           = ba.alloc<bf16>(static_cast<size_t>(M_max) * C);
    bf16* d_k           = ba.alloc<bf16>(static_cast<size_t>(M_max) * C);
    bf16* d_v           = ba.alloc<bf16>(static_cast<size_t>(M_max) * C);
    bf16* d_attn        = ba.alloc<bf16>(static_cast<size_t>(M_max) * C);
    float* d_qs         = ba.alloc<float>(static_cast<size_t>(M_max) * c.num_heads);
    float* d_ks         = ba.alloc<float>(static_cast<size_t>(M_max) * c.num_heads);
    float* d_vs         = ba.alloc<float>(static_cast<size_t>(M_max) * c.num_heads);
    bf16* d_proj        = ba.alloc<bf16>(static_cast<size_t>(pM_max) * C);
    bf16* d_mlp         = ba.alloc<bf16>(static_cast<size_t>(pM_max) * mlp_out);
    bf16* d_saved_pre   = ba.alloc<bf16>(static_cast<size_t>(P) * C);
    float* d_cos        = ba.alloc<float>(static_cast<size_t>(N) * 32);
    float* d_sin        = ba.alloc<float>(static_cast<size_t>(N) * 32);
    float* d_inv_out    = ba.alloc<float>(static_cast<size_t>(H) * W);
    float* d_depth_out  = ba.alloc<float>(static_cast<size_t>(H) * W);

    // 3. Upload RGB + Patch Embed
    auto tp0 = Clock::now();
    CUDA_CHECK(cudaMemcpyAsync(d_rgb, rgb_u8, rgb_bytes, cudaMemcpyHostToDevice, stream_));
    launch_image_to_patches_bf16(d_rgb, d_patches_raw, T, H, W, pad_H, pad_W, stream_);
    gemm_.gemm_bf16_nt(d_patches_raw, weights_.patch_embed_w, d_patches, T * N, C, 768, stream_, weights_.patch_embed_b);
    launch_prepend_prefix_tokens(weights_.cls_token, weights_.reg_token, d_patches, d_tokens, T, N, C, stream_);
    launch_build_dinov3_rope(d_cos, d_sin, gh, gw, c.head_dim, c.rope_temperature, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    st.preprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

    // 4. MultiViewEncoder (within-frame + buffered cross-frame; zero-copy prefix save when T==1!)
    auto te0 = Clock::now();
    for (int32_t i = 0; i < c.num_layers; ++i) {
        if (!c.is_cross_frame(i)) {
            run_vit_block_standard(i, d_tokens, T, L, P, N, d_cos, d_sin,
                                   d_norm, d_fp8, d_sf, d_qkv, d_q, d_k, d_v, d_qs, d_ks, d_vs, d_attn, d_proj, d_mlp);
        } else if (T == 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_saved_pre, d_tokens, static_cast<size_t>(P) * C * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
            run_vit_block_standard(i, d_tokens, 1, L, P, N, d_cos, d_sin,
                                   d_norm, d_fp8, d_sf, d_qkv, d_q, d_k, d_v, d_qs, d_ks, d_vs, d_attn, d_proj, d_mlp);
            CUDA_CHECK(cudaMemcpyAsync(d_tokens, d_saved_pre, static_cast<size_t>(P) * C * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
        } else {
            launch_pack_cross_frame(d_tokens, d_x_cf, T, P, N, C, stream_);
            run_vit_block_standard(i, d_x_cf, 1, M_cf, P, N, d_cos, d_sin,
                                   d_norm, d_fp8, d_sf, d_qkv, d_q, d_k, d_v, d_qs, d_ks, d_vs, d_attn, d_proj, d_mlp);
            launch_unpack_cross_frame(d_x_cf, d_tokens, T, P, N, C, stream_);
        }
        const int32_t rslot = c.reassemble_slot(i);
        if (rslot >= 0) {
            // Copy each frame's N patch tokens (skip P prefix tokens)
            for (int32_t t = 0; t < T; ++t) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_taps[rslot] + static_cast<size_t>(t) * N * C,
                    d_tokens + (static_cast<size_t>(t) * L + P) * C,
                    static_cast<size_t>(N) * C * sizeof(bf16),
                    cudaMemcpyDeviceToDevice, stream_));
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    st.encoder_ms = std::chrono::duration<double, std::milli>(Clock::now() - te0).count();

    // 5. Decode each frame independently
    auto td0 = Clock::now();
    for (int32_t t = 0; t < T; ++t) {
        std::array<const bf16*, 4> frame_taps{};
        for (int s = 0; s < 4; ++s) frame_taps[s] = d_taps[s] + static_cast<size_t>(t) * N * C;
        decode_single_frame(frame_taps, gh, gw, H, W, f_px, d_inv_out, (depth_out && f_px > 0.0f) ? d_depth_out : nullptr);
        const size_t frame_px = static_cast<size_t>(H) * W;
        CUDA_CHECK(cudaMemcpy(inv_depth_out + t * frame_px, d_inv_out, frame_px * sizeof(float), cudaMemcpyDeviceToHost));
        if (depth_out && f_px > 0.0f) {
            CUDA_CHECK(cudaMemcpy(depth_out + t * frame_px, d_depth_out, frame_px * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    st.decoder_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
    st.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    if (stats) *stats = st;
}

void DepthPro2Engine::stream_reset(int32_t H, int32_t W, int32_t window) {
    if (window < 1) throw std::runtime_error("Ring KVCache window must be >= 1");
    const auto& c = weights_.cfg;
    const int32_t pad_H = align_up(H, kInputMultiple);
    const int32_t pad_W = align_up(W, kInputMultiple);
    const int32_t N = (pad_H / 16) * (pad_W / 16);
    const int32_t P = c.num_prefix_tokens;
    const int32_t C = c.embed_dim;
    const int32_t num_cf = static_cast<int32_t>(c.cross_frame_blocks.size());

    stream_hfovs_.clear();
    stream_vfovs_.clear();
    stream_locked_f_px_ = 0.0f;

    // Release oversized scratch from prior high-res (e.g. 4K) runs so streaming stays 100% in GDDR7!
    if (scratch_bytes_ > 512ULL * 1024 * 1024) {
        CUDA_CHECK(cudaFree(scratch_)); scratch_ = nullptr; scratch_bytes_ = 0;
    }
    if (dec_scratch_bytes_ > 512ULL * 1024 * 1024) {
        CUDA_CHECK(cudaFree(dec_scratch_)); dec_scratch_ = nullptr; dec_scratch_bytes_ = 0;
    }

    if (ring_.window == window && ring_.height == H && ring_.width == W && ring_.arena != nullptr && ring_.fp8_mode == weights_.use_mxfp8) {
        ring_.reset_counters();
        return;
    }

    ring_.window   = window;
    ring_.height   = H;
    ring_.width    = W;
    ring_.pad_h    = pad_H;
    ring_.pad_w    = pad_W;
    ring_.N        = N;
    ring_.seen     = 0;
    ring_.fp8_mode = weights_.use_mxfp8;

    const size_t prefix_elems = static_cast<size_t>(window) * P * C;
    const size_t kv_elems     = static_cast<size_t>(P + window * N) * C;
    const size_t ks_elems     = static_cast<size_t>(P + window * N) * c.num_heads;
    const size_t per_layer = ring_.fp8_mode
        ? (align256(prefix_elems * sizeof(bf16)) + 2 * align256(kv_elems * sizeof(fp8_e4m3)) + 2 * align256(ks_elems * sizeof(float)))
        : (align256(prefix_elems * sizeof(bf16)) + 2 * align256(kv_elems * sizeof(bf16)));
    const size_t total_bytes  = static_cast<size_t>(num_cf) * per_layer + 1024 * 1024;
    ring_.arena = std::make_unique<blackwell::GpuArena>(total_bytes);

    ring_.prefix_ring.resize(num_cf);
    ring_.k_ring.assign(num_cf, nullptr);
    ring_.v_ring.assign(num_cf, nullptr);
    ring_.k_ring_fp8.assign(num_cf, nullptr);
    ring_.v_ring_fp8.assign(num_cf, nullptr);
    ring_.ks_ring.assign(num_cf, nullptr);
    ring_.vs_ring.assign(num_cf, nullptr);
    for (int32_t i = 0; i < num_cf; ++i) {
        ring_.prefix_ring[i] = ring_.arena->alloc<bf16>(prefix_elems);
        if (ring_.fp8_mode) {
            ring_.k_ring_fp8[i] = ring_.arena->alloc<fp8_e4m3>(kv_elems);
            ring_.v_ring_fp8[i] = ring_.arena->alloc<fp8_e4m3>(kv_elems);
            ring_.ks_ring[i]    = ring_.arena->alloc<float>(ks_elems);
            ring_.vs_ring[i]    = ring_.arena->alloc<float>(ks_elems);
        } else {
            ring_.k_ring[i] = ring_.arena->alloc<bf16>(kv_elems);
            ring_.v_ring[i] = ring_.arena->alloc<bf16>(kv_elems);
        }
    }
}

void DepthPro2Engine::stream_step(
    const uint8_t* rgb_u8, float f_px,
    float* inv_depth_out, float* depth_out, RunStats* stats) {

    if (ring_.window <= 0) {
        throw std::runtime_error("Call depthpro2_stream_reset before depthpro2_stream_step");
    }

    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    RunStats st{};

    const int32_t H = ring_.height, W = ring_.width;
    const int32_t pad_H = ring_.pad_h, pad_W = ring_.pad_w;
    const int32_t gh = pad_H / 16, gw = pad_W / 16;
    const int32_t N = ring_.N;
    const auto& c = weights_.cfg;
    const int32_t P = c.num_prefix_tokens;
    const int32_t L = P + N;
    const int32_t C = c.embed_dim;
    const int32_t pL = align_up(L, 128);
    const int32_t mlp_out = c.use_swiglu ? (2 * c.mlp_dim) : c.mlp_dim;

    // 1. Online focal-length estimation (median over frames seen so far, locked once window is full)
    if (f_px <= 0.0f && fov_.loaded) {
        if (stream_locked_f_px_ > 0.0f) {
            f_px = stream_locked_f_px_;
        } else {
            auto tf0 = Clock::now();
            float hf = 0.0f, vf = 0.0f, dummy = 0.0f;
            estimate_fov(rgb_u8, H, W, hf, vf, dummy);
            stream_hfovs_.push_back(hf);
            stream_vfovs_.push_back(vf);
            const float med_h = lower_median(stream_hfovs_);
            const float med_v = lower_median(stream_vfovs_);
            f_px = (W < H) ? ((0.5f * W) / std::tan(0.5f * med_h * kPi / 180.0f))
                           : ((0.5f * H) / std::tan(0.5f * med_v * kPi / 180.0f));
            if (static_cast<int32_t>(stream_hfovs_.size()) >= ring_.window) {
                stream_locked_f_px_ = f_px;
            }
            st.fov_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
        }
    }
    st.f_px = f_px;
    st.padded_h = pad_H;
    st.padded_w = pad_W;
    st.num_patches = N;

    // 2. Single-frame scratch allocation
    const size_t rgb_bytes = static_cast<size_t>(H) * W * 3;
    const size_t fp8_cols_max = static_cast<size_t>(std::max(C, c.mlp_dim));
    const size_t qkv_elems = static_cast<size_t>(pL) * std::max(3 * C, c.mlp_dim);
    const size_t need_bytes =
        align256(rgb_bytes) +
        align256(static_cast<size_t>(N) * 768 * sizeof(bf16)) +
        align256(static_cast<size_t>(N) * C * sizeof(bf16)) +
        align256(static_cast<size_t>(L) * C * sizeof(bf16)) +
        align256(static_cast<size_t>(4) * N * C * sizeof(bf16)) +
        align256(static_cast<size_t>(pL) * C * sizeof(bf16)) +
        align256(static_cast<size_t>(pL) * fp8_cols_max) +
        align256(blackwell::mxfp8_sf_bytes(pL, static_cast<int32_t>(fp8_cols_max))) +
        align256(qkv_elems * sizeof(bf16)) +
        align256(static_cast<size_t>(L) * C * sizeof(bf16)) * 4 +
        align256(static_cast<size_t>(L) * c.num_heads * sizeof(float)) * 3 +
        align256(static_cast<size_t>(pL) * C * sizeof(bf16)) +
        align256(static_cast<size_t>(pL) * mlp_out * sizeof(bf16)) +
        align256(static_cast<size_t>(5 * P) * C * sizeof(bf16)) +
        align256(static_cast<size_t>(128) * 3 * C * sizeof(bf16)) +
        align256(static_cast<size_t>(N) * 32 * sizeof(float)) * 2 +
        align256(static_cast<size_t>(H) * W * sizeof(float)) * 2;

    ensure_scratch(need_bytes);
    BumpAlloc ba{static_cast<uint8_t*>(scratch_), 0, scratch_bytes_};

    uint8_t* d_rgb      = ba.alloc<uint8_t>(rgb_bytes);
    bf16* d_patches_raw = ba.alloc<bf16>(static_cast<size_t>(N) * 768);
    bf16* d_patches     = ba.alloc<bf16>(static_cast<size_t>(N) * C);
    bf16* d_tokens      = ba.alloc<bf16>(static_cast<size_t>(L) * C);
    std::array<bf16*, 4> d_taps{};
    for (int i = 0; i < 4; ++i) d_taps[i] = ba.alloc<bf16>(static_cast<size_t>(N) * C);
    bf16* d_norm        = ba.alloc<bf16>(static_cast<size_t>(pL) * C);
    fp8_e4m3* d_fp8     = ba.alloc<fp8_e4m3>(static_cast<size_t>(pL) * fp8_cols_max);
    uint8_t* d_sf       = ba.alloc<uint8_t>(blackwell::mxfp8_sf_bytes(pL, static_cast<int32_t>(fp8_cols_max)));
    bf16* d_qkv         = ba.alloc<bf16>(qkv_elems);
    bf16* d_q           = ba.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_k           = ba.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_v           = ba.alloc<bf16>(static_cast<size_t>(L) * C);
    bf16* d_attn        = ba.alloc<bf16>(static_cast<size_t>(L) * C);
    float* d_qs         = ba.alloc<float>(static_cast<size_t>(L) * c.num_heads);
    float* d_ks         = ba.alloc<float>(static_cast<size_t>(L) * c.num_heads);
    float* d_vs         = ba.alloc<float>(static_cast<size_t>(L) * c.num_heads);
    bf16* d_proj        = ba.alloc<bf16>(static_cast<size_t>(pL) * C);
    bf16* d_mlp         = ba.alloc<bf16>(static_cast<size_t>(pL) * mlp_out);
    bf16* d_pooled_pre  = ba.alloc<bf16>(static_cast<size_t>(5 * P) * C);
    bf16* d_pooled_qkv  = ba.alloc<bf16>(static_cast<size_t>(128) * 3 * C);
    float* d_cos        = ba.alloc<float>(static_cast<size_t>(N) * 32);
    float* d_sin        = ba.alloc<float>(static_cast<size_t>(N) * 32);
    float* d_inv_out    = ba.alloc<float>(static_cast<size_t>(H) * W);
    float* d_depth_out  = ba.alloc<float>(static_cast<size_t>(H) * W);

    // 3. Patch embed
    auto tp0 = Clock::now();
    CUDA_CHECK(cudaMemcpyAsync(d_rgb, rgb_u8, rgb_bytes, cudaMemcpyHostToDevice, stream_));
    launch_image_to_patches_bf16(d_rgb, d_patches_raw, 1, H, W, pad_H, pad_W, stream_);
    gemm_.gemm_bf16_nt(d_patches_raw, weights_.patch_embed_w, d_patches, N, C, 768, stream_, weights_.patch_embed_b);
    launch_prepend_prefix_tokens(weights_.cls_token, weights_.reg_token, d_patches, d_tokens, 1, N, C, stream_);
    launch_build_dinov3_rope(d_cos, d_sin, gh, gw, c.head_dim, c.rope_temperature, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    st.preprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

    // 4. MultiViewEncoder with FP8 Ring FIFO KV Cache
    auto te0 = Clock::now();
    for (int32_t i = 0; i < c.num_layers; ++i) {
        const int32_t cf_slot = c.cross_frame_slot(i);
        if (cf_slot < 0) {
            run_vit_block_standard(i, d_tokens, 1, L, P, N, d_cos, d_sin,
                                   d_norm, d_fp8, d_sf, d_qkv, d_q, d_k, d_v, d_qs, d_ks, d_vs, d_attn, d_proj, d_mlp);
        } else {
            run_vit_block_ring_kv(i, cf_slot, d_tokens, N, d_cos, d_sin,
                                  d_norm, d_fp8, d_sf, d_qkv, d_q, d_k, d_v, d_qs, d_ks, d_vs, d_attn, d_proj, d_mlp,
                                  d_pooled_pre, d_pooled_qkv);
        }
        const int32_t rslot = c.reassemble_slot(i);
        if (rslot >= 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_taps[rslot], d_tokens + static_cast<size_t>(P) * C,
                static_cast<size_t>(N) * C * sizeof(bf16),
                cudaMemcpyDeviceToDevice, stream_));
        }
    }
    ring_.seen += 1;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    st.encoder_ms = std::chrono::duration<double, std::milli>(Clock::now() - te0).count();

    // 5. Decode frame
    auto td0 = Clock::now();
    std::array<const bf16*, 4> frame_taps{d_taps[0], d_taps[1], d_taps[2], d_taps[3]};
    decode_single_frame(frame_taps, gh, gw, H, W, f_px, d_inv_out, (depth_out && f_px > 0.0f) ? d_depth_out : nullptr);
    const size_t frame_px = static_cast<size_t>(H) * W;
    CUDA_CHECK(cudaMemcpy(inv_depth_out, d_inv_out, frame_px * sizeof(float), cudaMemcpyDeviceToHost));
    if (depth_out && f_px > 0.0f) {
        CUDA_CHECK(cudaMemcpy(depth_out, d_depth_out, frame_px * sizeof(float), cudaMemcpyDeviceToHost));
    }
    st.decoder_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
    st.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    if (stats) *stats = st;
}

} // namespace depthpro2

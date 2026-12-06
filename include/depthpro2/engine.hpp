#pragma once

#include "depthpro2/model.hpp"
#include "blackwell/gemm.hpp"
#include <cublasLt.h>
#include <cstdint>
#include <string>
#include <vector>

namespace depthpro2 {

struct RingKVCache {
    int32_t window = 0;
    int32_t height = 0;
    int32_t width  = 0;
    int32_t pad_h  = 0;
    int32_t pad_w  = 0;
    int32_t N      = 0; // gh * gw
    int32_t seen   = 0;

    std::unique_ptr<blackwell::GpuArena> arena;
    bool fp8_mode = true;
    std::vector<bf16*>     prefix_ring;  // [num_cf_blocks], each [window, 5, C]
    std::vector<bf16*>     k_ring;       // BF16 mode
    std::vector<bf16*>     v_ring;
    std::vector<fp8_e4m3*> k_ring_fp8;   // FP8 mode (half VRAM!)
    std::vector<fp8_e4m3*> v_ring_fp8;
    std::vector<float*>    ks_ring;
    std::vector<float*>    vs_ring;

    double vram_mb() const { return arena ? (static_cast<double>(arena->peak_bytes()) / (1024.0 * 1024.0)) : 0.0; }
    void reset_counters() { seen = 0; }
};

class DepthPro2Engine {
public:
    DepthPro2Engine(const std::string& model_dir, const std::string& fov_dir, bool use_mxfp8);
    ~DepthPro2Engine();

    double weights_vram_mb() const { return weights_.weights_vram_mb() + fov_.weights_vram_mb(); }
    double kv_cache_vram_mb() const { return ring_.vram_mb(); }
    bool   has_fov() const { return fov_.loaded; }

    void estimate_fov(
        const uint8_t* rgb_u8, int32_t H, int32_t W,
        float& out_hfov_deg, float& out_vfov_deg, float& out_f_px);

    void infer_clip(
        const uint8_t* rgb_u8, int32_t T, int32_t H, int32_t W, float f_px,
        float* inv_depth_out, float* depth_out, RunStats* stats);

    void stream_reset(int32_t H, int32_t W, int32_t window);

    void stream_step(
        const uint8_t* rgb_u8, float f_px,
        float* inv_depth_out, float* depth_out, RunStats* stats);

private:
    void run_vit_linear(
        const bf16* in_bf16, const fp8_e4m3* in_fp8, const uint8_t* in_sf,
        const MxFp8Weight& w_mx, const bf16* w_bf16, const bf16* bias,
        bf16* out, int32_t M, int32_t padded_M, int32_t N, int32_t K);

    void run_vit_block_standard(
        int32_t layer_idx, bf16* tokens, int32_t B, int32_t L, int32_t num_prefix, int32_t N_patches,
        const float* cos_tbl, const float* sin_tbl,
        bf16* buf_norm, fp8_e4m3* buf_fp8, uint8_t* buf_sf,
        bf16* buf_qkv, bf16* buf_q, bf16* buf_k, bf16* buf_v,
        float* buf_qs, float* buf_ks, float* buf_vs,
        bf16* buf_attn, bf16* buf_proj, bf16* buf_mlp);

    void run_vit_block_ring_kv(
        int32_t layer_idx, int32_t cf_slot, bf16* tokens_single, int32_t N,
        const float* cos_tbl, const float* sin_tbl,
        bf16* buf_norm, fp8_e4m3* buf_fp8, uint8_t* buf_sf,
        bf16* buf_qkv, bf16* buf_q, bf16* buf_k, bf16* buf_v,
        float* buf_qs, float* buf_ks, float* buf_vs,
        bf16* buf_attn, bf16* buf_proj, bf16* buf_mlp,
        bf16* buf_pooled_prefix, bf16* buf_pooled_qkv);

    void decode_single_frame(
        const std::array<const bf16*, 4>& tapped_patches,
        int32_t gh, int32_t gw, int32_t H, int32_t W, float f_px,
        float* d_inv_out, float* d_depth_out);

    void ensure_scratch(size_t bytes);
    void ensure_dec_scratch(size_t bytes);
    void ensure_fov_scratch(size_t bytes);

    cudaStream_t         stream_ = nullptr;
    blackwell::GemmEngine gemm_;
    cublasLtHandle_t     lt_f32_ = nullptr;
    void*                lt_f32_ws_ = nullptr;
    size_t               lt_f32_ws_bytes_ = 16 * 1024 * 1024;

    DepthPro2Weights     weights_;
    FovWeights           fov_;
    RingKVCache          ring_;

    void*                scratch_ = nullptr;
    size_t               scratch_bytes_ = 0;
    void*                dec_scratch_ = nullptr;
    size_t               dec_scratch_bytes_ = 0;
    void*                fov_scratch_ = nullptr;
    size_t               fov_scratch_bytes_ = 0;

    // Stream focal-length median lock state
    std::vector<float>   stream_hfovs_;
    std::vector<float>   stream_vfovs_;
    float                stream_locked_f_px_ = 0.0f;
};

} // namespace depthpro2

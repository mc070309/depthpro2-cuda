#pragma once

#include "depthpro2/config.hpp"
#include "blackwell/arena.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace depthpro2 {

struct DinoBlockWeights {
    // LayerNorm 1 & 2 (BF16)
    const bf16* norm1_w = nullptr;
    const bf16* norm1_b = nullptr;
    const bf16* norm2_w = nullptr;
    const bf16* norm2_b = nullptr;
    // LayerScale (BF16)
    const bf16* gamma_1 = nullptr;
    const bf16* gamma_2 = nullptr;
    // Attention (MXFP8 weights + BF16 backup if use_mxfp8==false)
    MxFp8Weight qkv_w;
    const bf16* qkv_bf16 = nullptr;
    MxFp8Weight proj_w;
    const bf16* proj_bf16 = nullptr;
    const bf16* proj_b = nullptr;
    // MLP:
    //   use_swiglu == true  (H+): fc1_w is vertical concat [fc1_g; fc1_x] [2*mlp_dim, C]
    //   use_swiglu == false (S/B/L): fc1_w is [mlp_dim, C]
    MxFp8Weight fc1_w;
    const bf16* fc1_bf16 = nullptr;
    const bf16* fc1_b = nullptr;
    MxFp8Weight fc2_w;
    const bf16* fc2_bf16 = nullptr;
    const bf16* fc2_b = nullptr;
};

struct ResBlockWeights {
    const bf16* conv1_w = nullptr; // [C, 9*C] OHWI
    MxFp8Weight conv1_mx;
    const bf16* conv1_b = nullptr;
    const bf16* conv2_w = nullptr; // [C, 9*C] OHWI
    MxFp8Weight conv2_mx;
    const bf16* conv2_b = nullptr;
};

struct FusionBlockWeights {
    bool has_skip = false;
    ResBlockWeights res1;
    ResBlockWeights res2;
    const bf16* deconv_w   = nullptr; // [4*C, C] (ky, kx, co, ci)
    const bf16* out_conv_w = nullptr; // [C, C]
    const bf16* out_conv_b = nullptr;
};

struct DepthPro2Weights {
    DepthPro2Config cfg;
    bool use_mxfp8 = true;
    std::unique_ptr<blackwell::GpuArena> arena;

    // Encoder
    const bf16* patch_embed_w = nullptr; // [C, 768] OHWI
    const bf16* patch_embed_b = nullptr;
    const bf16* cls_token     = nullptr; // [1, C]
    const bf16* reg_token     = nullptr; // [4, C]
    std::vector<DinoBlockWeights> blocks;

    // Reassemble 4 levels (NHWC GEMM / Conv weights in BF16)
    std::array<const bf16*, 4> re_proj_w{}; // [dims_re[i], C]
    std::array<const bf16*, 4> re_proj_b{};
    const bf16* re0_deconv_w = nullptr; // [16*d0, d0] (4x4 stride=4)
    const bf16* re0_deconv_b = nullptr;
    const bf16* re1_deconv_w = nullptr; // [4*d1, d1]  (2x2 stride=2)
    const bf16* re1_deconv_b = nullptr;
    const bf16* re3_conv_w   = nullptr; // [d3, 9*d3]  (3x3 stride=2)
    const bf16* re3_conv_b   = nullptr;

    // DPT Decoder (BF16 + MXFP8 for 3x3 convs when use_mxfp8)
    std::array<const bf16*, 4> dec_conv_w{};  // [dim_dec, 9*dims_re[i]] (no bias)
    std::array<MxFp8Weight, 4> dec_conv_mx{};
    std::array<FusionBlockWeights, 4> fusions;

    // InverseDepthHead (EXACT FP32!)
    const float* head0_w = nullptr; // [D/2, 9*D]
    const float* head0_b = nullptr;
    const float* head1_w = nullptr; // [4*(D/2), D/2] (2x2 deconv)
    const float* head1_b = nullptr;
    const float* head2_w = nullptr; // [32, 9*(D/2)]
    const float* head2_b = nullptr;
    const float* head4_w = nullptr; // [1, 32]
    const float* head4_b = nullptr;

    double weights_vram_mb() const { return arena ? (static_cast<double>(arena->peak_bytes()) / (1024.0 * 1024.0)) : 0.0; }
};

struct FovBlockWeights {
    const bf16* norm1_w = nullptr;
    const bf16* norm1_b = nullptr;
    const bf16* qkv_w   = nullptr; // [744, 248]
    const bf16* qkv_b   = nullptr;
    const bf16* proj_w  = nullptr; // [248, 248]
    const bf16* proj_b  = nullptr;
    const bf16* norm2_w = nullptr;
    const bf16* norm2_b = nullptr;
    const bf16* fc1_w   = nullptr; // [992, 248]
    const bf16* fc1_b   = nullptr;
    const bf16* fc2_w   = nullptr; // [248, 992]
    const bf16* fc2_b   = nullptr;
};

struct FovWeights {
    std::unique_ptr<blackwell::GpuArena> arena;
    bool loaded = false;

    // DINOv3-S trunk (12 layers, C=384, heads=6, head_dim=64, GELU, BF16 for tiny 23.5M model)
    const bf16* patch_embed_w = nullptr; // [384, 768]
    const bf16* patch_embed_b = nullptr;
    const bf16* cls_token     = nullptr; // [1, 384]
    const bf16* reg_token     = nullptr; // [4, 384]
    std::vector<DinoBlockWeights> trunk_blocks;

    // FOVHead (dim=248, depth=2, heads=4, head_dim=62)
    std::array<const bf16*, 4> tap_norm_w{};
    std::array<const bf16*, 4> tap_norm_b{};
    const bf16* proj_w       = nullptr; // [248, 1536]
    const bf16* proj_b       = nullptr;
    const bf16* query        = nullptr; // [1, 248]
    const bf16* prefix_embed = nullptr; // [5, 248]
    std::array<FovBlockWeights, 2> head_blocks;
    const bf16* norm_w = nullptr;
    const bf16* norm_b = nullptr;
    const bf16* out_w  = nullptr; // [2, 248]
    const bf16* out_b  = nullptr;

    double weights_vram_mb() const { return arena ? (static_cast<double>(arena->peak_bytes()) / (1024.0 * 1024.0)) : 0.0; }
};

void load_depthpro2_weights(
    const std::string& model_dir,
    bool               use_mxfp8,
    DepthPro2Weights&  out,
    cudaStream_t       stream);

void load_fov_weights(
    const std::string& fov_dir,
    FovWeights&        out,
    cudaStream_t       stream);

void export_depthpro2_mxfp8(
    const std::string& src_dir,
    const std::string& dst_dir);

} // namespace depthpro2

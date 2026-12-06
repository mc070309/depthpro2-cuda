#pragma once

#include "depthpro2/config.hpp"
#include "blackwell/gemm.hpp"
#include <cstdint>

namespace depthpro2 {

// -----------------------------------------------------------------------------
// 1. Preprocess + Patch Embed Unfold (ImageNet norm + replicate pad to 32x)
// -----------------------------------------------------------------------------
// rgb_u8: [T, H, W, 3] uint8 on device -> patches_bf16: [T * gh * gw, 768] BF16
void launch_image_to_patches_bf16(
    const uint8_t* rgb_u8,
    bf16*          patches_bf16,
    int32_t        T,
    int32_t        H,
    int32_t        W,
    int32_t        pad_H,
    int32_t        pad_W,
    cudaStream_t   stream);

// Prepend cls_token [1, C] + reg_token [4, C] to each frame's patch embeddings [T, N, C]
// -> tokens_out [T, 5 + N, C]
void launch_prepend_prefix_tokens(
    const bf16*  cls_token,
    const bf16*  reg_token,
    const bf16*  patches,
    bf16*        tokens_out,
    int32_t      T,
    int32_t      N,
    int32_t      C,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 2. ViT Norms, LayerScale, Activation, RoPE, Ring KV Cache
// -----------------------------------------------------------------------------
// LayerNorm -> BF16 (with weight + bias)
void launch_layernorm_bf16(
    const bf16*  x,
    const bf16*  w,
    const bf16*  b,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// LayerNorm -> Blackwell MXFP8 (VEC32_UE8M0) directly (zero intermediate BF16 write!)
void launch_layernorm_mxfp8(
    const bf16*  x,
    const bf16*  w,
    const bf16*  b,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Fused LayerScale (+ optional bias on sub_out) + residual add + optional next LayerNorm (-> BF16 or MXFP8):
//   x[r, c] += gamma[c] * (sub_out[r, c] + sub_bias[c])
//   if (next_ln_w) write LayerNorm(x, next_ln_w, next_ln_b) to out_bf16 or out_fp8/out_sf
void launch_layerscale_res_ln_bf16(
    const bf16*  sub_out,
    const bf16*  sub_bias,  // nullable
    const bf16*  gamma,
    bf16*        x_inout,
    const bf16*  next_ln_w, // nullable
    const bf16*  next_ln_b, // nullable
    bf16*        out_bf16,  // nullable
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

void launch_layerscale_res_ln_mxfp8(
    const bf16*  sub_out,
    const bf16*  sub_bias,  // nullable
    const bf16*  gamma,
    bf16*        x_inout,
    const bf16*  next_ln_w,
    const bf16*  next_ln_b,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Exact erf GELU (+ optional bias) -> BF16 or MXFP8
void launch_gelu_erf_bf16(
    const bf16*  x,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    cudaStream_t stream);

void launch_gelu_erf_mxfp8(
    const bf16*  x,
    const bf16*  bias, // nullable
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    cudaStream_t stream);

// Fused SwiGLU (+ optional gate_up bias) -> MXFP8 directly
void launch_swiglu_bias_mxfp8(
    const bf16*  gate_up,
    const bf16*  bias, // [2 * d_ff], nullable
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      d_ff,
    cudaStream_t stream);

// Precompute DINOv3 2D RoPE cos/sin tables: [N, head_dim/2] float32 (normalize_coords="max", T=100)
void launch_build_dinov3_rope(
    float*       cos_tbl,
    float*       sin_tbl,
    int32_t      gh,
    int32_t      gw,
    int32_t      head_dim,
    float        temperature,
    cudaStream_t stream);

// Split QKV [B, L, 3 * H * D] -> Q, K, V [B, L, H, D] and apply half-rotate 2D RoPE to tokens >= num_prefix.
// If rope_repeat_frames > 0, patch index wraps modulo N = gh * gw (for cross-frame concat).
void launch_split_qkv_dinov3_rope(
    const bf16*  qkv,
    bf16*        q_out,
    bf16*        k_out,
    bf16*        v_out,
    const float* cos_tbl,     // [N, D/2] or nullptr
    const float* sin_tbl,     // [N, D/2] or nullptr
    int32_t      B,
    int32_t      L,
    int32_t      num_prefix,
    int32_t      N_patches,
    int32_t      num_heads,
    int32_t      head_dim,
    cudaStream_t stream);

// Buffered cross-frame pack/unpack:
// Pack: tokens [T, P + N, C] -> x_cf [1, P + T*N, C] (first P = mean of T prefixes)
void launch_pack_cross_frame(
    const bf16*  tokens,
    bf16*        x_cf,
    int32_t      T,
    int32_t      P,
    int32_t      N,
    int32_t      C,
    cudaStream_t stream);

// Unpack: x_cf_patches [T*N, C] back into tokens [T, P + N, C] keeping original prefixes [:, :P, :]
void launch_unpack_cross_frame(
    const bf16*  x_cf,
    bf16*        tokens,
    int32_t      T,
    int32_t      P,
    int32_t      N,
    int32_t      C,
    cudaStream_t stream);

// Ring FIFO KVCache helpers (Unbuffered live streaming):
// Store frame prefix [P, C] into prefix_ring[slot, P, C] and compute mean over live_frames -> pooled_prefix [P, C]
void launch_ring_update_prefix(
    const bf16*  cur_prefix,
    bf16*        prefix_ring,
    bf16*        pooled_prefix,
    int32_t      slot,
    int32_t      live_frames,
    int32_t      P,
    int32_t      C,
    cudaStream_t stream);

// Write pooled_k/v [P, H, D] to kv_ring[0..P-1] and cur_k/v [N, H, D] to kv_ring[P + slot*N .. P + (slot+1)*N - 1]
void launch_ring_write_kv(
    const bf16*  pooled_k,
    const bf16*  pooled_v,
    const bf16*  cur_k,
    const bf16*  cur_v,
    bf16*        k_ring,
    bf16*        v_ring,
    int32_t      slot,
    int32_t      P,
    int32_t      N,
    int32_t      num_heads,
    int32_t      head_dim,
    cudaStream_t stream);

// Single-pass fused QKV split + DINOv3 2D RoPE + per-(token,head) FP8 E4M3 quantization (d=64)!
void launch_split_qkv_dinov3_rope_fp8(
    const bf16*  qkv,
    fp8_e4m3*    q_fp8,
    fp8_e4m3*    k_fp8,
    fp8_e4m3*    v_fp8,
    float*       q_scale, // [B * L * num_heads]
    float*       k_scale,
    float*       v_scale,
    const float* cos_tbl, // [N, 32] or nullptr
    const float* sin_tbl, // [N, 32] or nullptr
    int32_t      B,
    int32_t      L,
    int32_t      num_prefix,
    int32_t      N_patches,
    int32_t      num_heads,
    cudaStream_t stream);

// Write FP8 pooled + cur K/V and scales into FP8 Ring FIFO KV Cache (half VRAM!)
void launch_ring_write_kv_fp8(
    const fp8_e4m3* pooled_k,
    const fp8_e4m3* pooled_v,
    const float*    pooled_ks,
    const float*    pooled_vs,
    const fp8_e4m3* cur_k,
    const fp8_e4m3* cur_v,
    const float*    cur_ks,
    const float*    cur_vs,
    fp8_e4m3*       k_ring,
    fp8_e4m3*       v_ring,
    float*          ks_ring,
    float*          vs_ring,
    int32_t         slot,
    int32_t         P,
    int32_t         N,
    int32_t         num_heads,
    int32_t         head_dim,
    cudaStream_t    stream);

// -----------------------------------------------------------------------------
// 3. PTX Tensor Core FlashAttention (d=64 BF16 & FP8->MXFP8 Rectangular/Batched)
// -----------------------------------------------------------------------------
void launch_rect_flash_attn_d64_fp8_mxfp8_out(
    const fp8_e4m3* q,
    const fp8_e4m3* k,
    const fp8_e4m3* v,
    const float*    q_scale,
    const float*    k_scale,
    const float*    v_scale,
    fp8_e4m3*       out_fp8,
    uint8_t*        out_sf,
    int32_t         B,
    int32_t         q_len,
    int32_t         kv_len,
    int32_t         padded_M,
    int32_t         num_heads,
    float           attn_scale,
    cudaStream_t    stream);

// Q: [B, q_len, H, 64], K/V: [B, kv_len, H, 64] -> Out: [B, q_len, H, 64]
void launch_rect_flash_attn_d64_bf16(
    const bf16*  q,
    const bf16*  k,
    const bf16*  v,
    bf16*        out,
    int32_t      B,
    int32_t      q_len,
    int32_t      kv_len,
    int32_t      num_heads,
    float        attn_scale,
    cudaStream_t stream);

// General exact BF16 attention for small FOVHead (dim=248, heads=4, head_dim=62)
void launch_fov_head_attn_bf16(
    const bf16*  qkv, // [L, 3 * H * D]
    bf16*        out, // [L, H * D]
    int32_t      L,
    int32_t      num_heads,
    int32_t      head_dim,
    float        attn_scale,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 4. NHWC DPT Decoder & Strip-Tiled FP32 InverseDepthHead
// -----------------------------------------------------------------------------
// Non-overlapping ConvTranspose2d (S = 2 or 4):
// Step A: GEMM [H*W, C_in] @ W_deconv[S*S*C_out, C_in]^T -> tmp [H*W, S*S*C_out]
// Step B: Unshuffle tmp [H, W, S, S, C_out] (+ optional bias[C_out]) -> out [H*S, W*S, C_out]
void launch_deconv_unshuffle_bf16(
    const bf16*  tmp,
    const bf16*  bias, // nullable
    bf16*        out,
    int32_t      H,
    int32_t      W,
    int32_t      C_out,
    int32_t      S,
    cudaStream_t stream);

void launch_deconv_unshuffle_f32(
    const float* tmp,
    const float* bias, // nullable
    float*       out,
    int32_t      H,
    int32_t      W,
    int32_t      C_out,
    int32_t      S,
    cudaStream_t stream);

// Strip-tiled im2col for 3x3 Conv2d (padding=1, stride=1 or 2) in NHWC:
// Converts output rows [out_y0, out_y0 + strip_h) from input [H_in, W_in, C_in] -> col [strip_h * W_out, 9 * C_in].
// Optionally applies ReLU to input on-the-fly (fuses ResNet ReLU + im2col!).
void launch_im2col_3x3_bf16(
    const bf16*  in,
    bf16*        col,
    int32_t      H_in,
    int32_t      W_in,
    int32_t      C_in,
    int32_t      stride,
    int32_t      out_y0,
    int32_t      strip_h,
    int32_t      W_out,
    bool         apply_relu,
    cudaStream_t stream);

void launch_im2col_3x3_f32(
    const float* in,
    float*       col,
    int32_t      H_in,
    int32_t      W_in,
    int32_t      C_in,
    int32_t      out_y0,
    int32_t      strip_h,
    int32_t      W_out,
    bool         apply_relu,
    cudaStream_t stream);

// Fused strip-tiled im2col -> MXFP8 + cuBLASLt MXFP8 GEMM for 3x3 Conv2d (C_in % 32 == 0)
void run_conv3x3_nhwc_mxfp8(
    const blackwell::GemmEngine& gemm,
    const bf16*  in,
    const MxFp8Weight& w_mx,
    const bf16*  bias,
    bf16*        out,
    fp8_e4m3*    im2col_fp8,
    uint8_t*     im2col_sf,
    size_t       im2col_fp8_elems,
    int32_t      H_in,
    int32_t      W_in,
    int32_t      C_in,
    int32_t      C_out,
    int32_t      stride,
    bool         apply_in_relu,
    cudaStream_t stream);

// Fast direct head.4 (1x1 Conv 32->1 + ReLU) in FP32 — replaces slow N=1 cuBLASLt launch!
void launch_head4_dot32_relu_f32(
    const float* in_32,   // [M, 32] FP32
    const float* head4_w, // [32] FP32
    const float* head4_b, // [1] FP32
    float*       out_inv, // [M] FP32
    int32_t      M,
    cudaStream_t stream);

// Helper: full NHWC 3x3 Conv2d via strip-tiled im2col + cuBLASLt GEMM (BF16 or FP32)
void run_conv3x3_nhwc_bf16(
    const blackwell::GemmEngine& gemm,
    const bf16*  in,          // [H_in, W_in, C_in]
    const bf16*  weight_ohwi, // [C_out, 9 * C_in]
    const bf16*  bias,        // nullable [C_out]
    bf16*        out,         // [H_out, W_out, C_out]
    bf16*        im2col_buf,
    size_t       im2col_elems,
    int32_t      H_in,
    int32_t      W_in,
    int32_t      C_in,
    int32_t      C_out,
    int32_t      stride,
    bool         apply_in_relu,
    cudaStream_t stream);

void run_conv3x3_nhwc_f32(
    cublasLtHandle_t lt,
    void*            lt_ws,
    size_t           lt_ws_bytes,
    const float*     in,          // [H_in, W_in, C_in]
    const float*     weight_ohwi, // [C_out, 9 * C_in]
    const float*     bias,        // nullable [C_out]
    float*           out,         // [H_in, W_in, C_out]
    float*           im2col_buf,
    size_t           im2col_elems,
    int32_t          H_in,
    int32_t          W_in,
    int32_t          C_in,
    int32_t          C_out,
    bool             apply_in_relu,
    bool             apply_out_relu,
    cudaStream_t     stream);

// Exact FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T (+ optional bias[N], optional ReLU)
void run_gemm_f32_nt(
    cublasLtHandle_t lt,
    void*            lt_ws,
    size_t           lt_ws_bytes,
    const float*     A,
    const float*     B,
    float*           C,
    int32_t          M,
    int32_t          N,
    int32_t          K,
    const float*     bias,
    bool             apply_relu,
    cudaStream_t     stream);

void clear_gemm_f32_cache(cublasLtHandle_t lt);

// Elementwise helpers: out = a + b, BF16->FP32 strip cast, crop inverse_depth -> depth
void launch_add_inplace_bf16(bf16* dst, const bf16* src, int64_t n, cudaStream_t stream);
void launch_bf16_to_f32(const bf16* src, float* dst, int64_t n, cudaStream_t stream);
void launch_crop_and_depth_f32(
    const float* inv_depth_padded, // [pad_H, pad_W]
    float*       inv_depth_out,    // [H, W]
    float*       depth_out,        // [H, W] or nullptr
    int32_t      H,
    int32_t      W,
    int32_t      pad_W,
    float        f_px,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 5. FOVHead helpers (2x2 ceil avg_pool + 2D sincos + tap concat)
// -----------------------------------------------------------------------------
void launch_fov_pool_and_sincos_bf16(
    const bf16*  patches_in, // [gh, gw, dim]
    bf16*        pooled_out, // [ph * pw, dim]
    int32_t      gh,
    int32_t      gw,
    int32_t      ph,
    int32_t      pw,
    int32_t      dim,
    cudaStream_t stream);

void launch_add_bias_bf16(bf16* x, const bf16* bias, int32_t rows, int32_t cols, cudaStream_t stream);

} // namespace depthpro2

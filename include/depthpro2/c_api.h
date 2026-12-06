#pragma once

#include <stdint.h>

#ifdef _WIN32
#  ifdef DEPTHPRO2_BUILD_DLL
#    define DEPTHPRO2_API __declspec(dllexport)
#  else
#    define DEPTHPRO2_API __declspec(dllimport)
#  endif
#else
#  define DEPTHPRO2_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DepthPro2Handle DepthPro2Handle;

typedef struct DepthPro2StatsC {
    double  preprocess_ms;
    double  encoder_ms;
    double  decoder_ms;
    double  fov_ms;
    double  total_ms;
    int32_t padded_h;
    int32_t padded_w;
    int32_t num_patches;
    float   f_px;
} DepthPro2StatsC;

// Create engine from DepthPro2 directory (containing config.json + model.safetensors).
// fov_dir may be NULL or empty if you will always provide explicit f_px.
// use_mxfp8: 1 = Blackwell MXFP8 ViT weights (recommended), 0 = pure BF16 ViT weights.
DEPTHPRO2_API DepthPro2Handle* depthpro2_create(
    const char* model_dir,
    const char* fov_dir,
    int32_t     use_mxfp8);

DEPTHPRO2_API void depthpro2_destroy(DepthPro2Handle* h);
DEPTHPRO2_API const char* depthpro2_last_error(void);

DEPTHPRO2_API double depthpro2_weights_vram_mb(const DepthPro2Handle* h);
DEPTHPRO2_API double depthpro2_kv_cache_vram_mb(const DepthPro2Handle* h);

// Estimate horizontal & vertical FoV (degrees) and f_px on an RGB uint8 [H, W, 3] image
// (caller passes pre-resized/cropped image or raw RGB; engine handles exact resize+crop internally via host helper).
DEPTHPRO2_API int32_t depthpro2_estimate_fov(
    DepthPro2Handle* h,
    const uint8_t*   rgb_u8,
    int32_t          height,
    int32_t          width,
    float*           out_hfov_deg,
    float*           out_vfov_deg,
    float*           out_f_px);

// Single-image inference: rgb_u8 [H, W, 3] -> inv_depth_out [H, W] FP32, depth_out [H, W] FP32 (meters, nullable).
// f_px <= 0 uses loaded FOVEstimator (if available); f_px > 0 uses caller's exact focal length in pixels.
DEPTHPRO2_API int32_t depthpro2_infer_image(
    DepthPro2Handle* h,
    const uint8_t*   rgb_u8,
    int32_t          height,
    int32_t          width,
    float            f_px,
    float*           inv_depth_out,
    float*           depth_out,
    DepthPro2StatsC* stats_out);

// Buffered multi-frame clip inference: rgb_u8 [T, H, W, 3] -> inv_depth_out [T, H, W], depth_out [T, H, W] (nullable).
DEPTHPRO2_API int32_t depthpro2_infer_clip(
    DepthPro2Handle* h,
    const uint8_t*   rgb_u8,
    int32_t          num_frames,
    int32_t          height,
    int32_t          width,
    float            f_px,
    float*           inv_depth_out,
    float*           depth_out,
    DepthPro2StatsC* stats_out);

// Unbuffered Live Streaming (Ring FIFO KV Cache):
// Reset/configure stream for fixed frame size (height, width) and ring window length (e.g. 8 or 16).
DEPTHPRO2_API int32_t depthpro2_stream_reset(
    DepthPro2Handle* h,
    int32_t          height,
    int32_t          width,
    int32_t          window);

// Push one RGB frame [H, W, 3] into the Ring FIFO KV Cache -> immediate causal metric depth [H, W].
DEPTHPRO2_API int32_t depthpro2_stream_step(
    DepthPro2Handle* h,
    const uint8_t*   rgb_u8,
    float            f_px,
    float*           inv_depth_out,
    float*           depth_out,
    DepthPro2StatsC* stats_out);

// Export pre-quantized Blackwell MXFP8 safetensors checkpoint (B/L/H/S -> MXFP8+BF16+FP32, focal -> BF16).
DEPTHPRO2_API int32_t depthpro2_export_mxfp8(
    const char* src_dir,
    const char* dst_dir);

#ifdef __cplusplus
}
#endif

#include "depthpro2/c_api.h"
#include "depthpro2/engine.hpp"

#include <exception>
#include <memory>
#include <string>

struct DepthPro2Handle {
    std::unique_ptr<depthpro2::DepthPro2Engine> eng;
};

namespace {

thread_local std::string g_last_err;

void set_err(const std::string& s) { g_last_err = s; }

void copy_stats(const depthpro2::RunStats& s, DepthPro2StatsC* out) {
    if (!out) return;
    out->preprocess_ms = s.preprocess_ms;
    out->encoder_ms    = s.encoder_ms;
    out->decoder_ms    = s.decoder_ms;
    out->fov_ms        = s.fov_ms;
    out->total_ms      = s.total_ms;
    out->padded_h      = s.padded_h;
    out->padded_w      = s.padded_w;
    out->num_patches   = s.num_patches;
    out->f_px          = s.f_px;
}

} // namespace

extern "C" {

DEPTHPRO2_API DepthPro2Handle* depthpro2_create(
    const char* model_dir, const char* fov_dir, int32_t use_mxfp8) {
    try {
        g_last_err.clear();
        auto h = new DepthPro2Handle();
        h->eng = std::make_unique<depthpro2::DepthPro2Engine>(
            model_dir ? std::string(model_dir) : std::string(),
            fov_dir ? std::string(fov_dir) : std::string(),
            use_mxfp8 != 0);
        return h;
    } catch (const std::exception& e) {
        set_err(e.what());
        return nullptr;
    }
}

DEPTHPRO2_API void depthpro2_destroy(DepthPro2Handle* h) {
    delete h;
}

DEPTHPRO2_API const char* depthpro2_last_error(void) {
    return g_last_err.c_str();
}

DEPTHPRO2_API double depthpro2_weights_vram_mb(const DepthPro2Handle* h) {
    return (h && h->eng) ? h->eng->weights_vram_mb() : 0.0;
}

DEPTHPRO2_API double depthpro2_kv_cache_vram_mb(const DepthPro2Handle* h) {
    return (h && h->eng) ? h->eng->kv_cache_vram_mb() : 0.0;
}

DEPTHPRO2_API int32_t depthpro2_estimate_fov(
    DepthPro2Handle* h, const uint8_t* rgb_u8, int32_t height, int32_t width,
    float* out_hfov_deg, float* out_vfov_deg, float* out_f_px) {
    try {
        if (!h || !h->eng) throw std::runtime_error("Null handle");
        float hf = 0.0f, vf = 0.0f, fp = 0.0f;
        h->eng->estimate_fov(rgb_u8, height, width, hf, vf, fp);
        if (out_hfov_deg) *out_hfov_deg = hf;
        if (out_vfov_deg) *out_vfov_deg = vf;
        if (out_f_px) *out_f_px = fp;
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

DEPTHPRO2_API int32_t depthpro2_infer_image(
    DepthPro2Handle* h, const uint8_t* rgb_u8, int32_t height, int32_t width,
    float f_px, float* inv_depth_out, float* depth_out, DepthPro2StatsC* stats_out) {
    return depthpro2_infer_clip(h, rgb_u8, 1, height, width, f_px, inv_depth_out, depth_out, stats_out);
}

DEPTHPRO2_API int32_t depthpro2_infer_clip(
    DepthPro2Handle* h, const uint8_t* rgb_u8, int32_t num_frames, int32_t height, int32_t width,
    float f_px, float* inv_depth_out, float* depth_out, DepthPro2StatsC* stats_out) {
    try {
        if (!h || !h->eng) throw std::runtime_error("Null handle");
        depthpro2::RunStats st{};
        h->eng->infer_clip(rgb_u8, num_frames, height, width, f_px, inv_depth_out, depth_out, &st);
        copy_stats(st, stats_out);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

DEPTHPRO2_API int32_t depthpro2_stream_reset(
    DepthPro2Handle* h, int32_t height, int32_t width, int32_t window) {
    try {
        if (!h || !h->eng) throw std::runtime_error("Null handle");
        h->eng->stream_reset(height, width, window);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

DEPTHPRO2_API int32_t depthpro2_stream_step(
    DepthPro2Handle* h, const uint8_t* rgb_u8, float f_px,
    float* inv_depth_out, float* depth_out, DepthPro2StatsC* stats_out) {
    try {
        if (!h || !h->eng) throw std::runtime_error("Null handle");
        depthpro2::RunStats st{};
        h->eng->stream_step(rgb_u8, f_px, inv_depth_out, depth_out, &st);
        copy_stats(st, stats_out);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

DEPTHPRO2_API int32_t depthpro2_export_mxfp8(const char* src_dir, const char* dst_dir) {
    try {
        g_last_err.clear();
        if (!src_dir || !dst_dir) throw std::runtime_error("Null src_dir or dst_dir");
        depthpro2::export_depthpro2_mxfp8(src_dir, dst_dir);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

} // extern "C"

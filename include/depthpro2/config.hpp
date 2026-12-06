#pragma once

#include "blackwell/common.hpp"
#include <cublasLt.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CUDA_CHECK
#define CUDA_CHECK(expr) BK_CUDA_CHECK(expr)
#endif

#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        char _buf[256]; \
        std::snprintf(_buf, sizeof(_buf), "cuBLASLt error %d at %s:%d", (int)_st, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)
#endif

namespace depthpro2 {

using blackwell::bf16;
using blackwell::fp8_e4m3;
using blackwell::MxFp8Weight;

struct DepthPro2Config {
    std::string backbone_preset;
    int32_t embed_dim = 1280;
    int32_t num_layers = 32;
    int32_t num_heads = 20;
    int32_t head_dim = 64;
    int32_t mlp_dim = 5120;
    int32_t patch_size = 16;
    int32_t num_prefix_tokens = 5; // 1 CLS + 4 Register
    float   ln_eps = 1e-5f;
    float   rope_temperature = 100.0f;
    bool    use_swiglu = true;     // true for H+, false for S/B/L

    std::array<int32_t, 4> reassembled_blocks{7, 15, 23, 31};
    std::array<int32_t, 4> dims_reassemble{256, 512, 1024, 1024};
    std::vector<int32_t>   cross_frame_blocks;
    int32_t dim_decoder = 256;

    bool is_cross_frame(int32_t idx) const {
        for (int32_t b : cross_frame_blocks) {
            if (b == idx) return true;
        }
        return false;
    }

    int32_t cross_frame_slot(int32_t idx) const {
        for (int32_t i = 0; i < static_cast<int32_t>(cross_frame_blocks.size()); ++i) {
            if (cross_frame_blocks[i] == idx) return i;
        }
        return -1;
    }

    int32_t reassemble_slot(int32_t idx) const {
        for (int32_t i = 0; i < 4; ++i) {
            if (reassembled_blocks[i] == idx) return i;
        }
        return -1;
    }
};

struct RunStats {
    double preprocess_ms = 0.0;
    double encoder_ms    = 0.0;
    double decoder_ms    = 0.0;
    double fov_ms        = 0.0;
    double total_ms      = 0.0;
    int32_t padded_h     = 0;
    int32_t padded_w     = 0;
    int32_t num_patches  = 0;
    float   f_px         = 0.0f;
};

DepthPro2Config load_depthpro2_config(const std::string& config_json_path);

} // namespace depthpro2

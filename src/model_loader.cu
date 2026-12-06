#include "depthpro2/model.hpp"
#include "blackwell/mxfp8.hpp"
#include "blackwell/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace depthpro2 {

namespace {

std::string read_file_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string json_get_string(const std::string& s, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return "";
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = s.find('"', p + 1);
    if (p == std::string::npos) return "";
    auto q = s.find('"', p + 1);
    if (q == std::string::npos) return "";
    return s.substr(p + 1, q - p - 1);
}

int32_t json_get_int(const std::string& s, const std::string& key, int32_t def) {
    const std::string pat = "\"" + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return std::stoi(s.substr(p));
}

std::vector<int32_t> json_get_int_array(const std::string& s, const std::string& key) {
    std::vector<int32_t> out;
    const std::string pat = "\"" + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return out;
    p = s.find('[', p + pat.size());
    auto q = s.find(']', p);
    if (p == std::string::npos || q == std::string::npos) return out;
    std::string sub = s.substr(p + 1, q - p - 1);
    size_t i = 0;
    while (i < sub.size()) {
        while (i < sub.size() && !std::isdigit(static_cast<unsigned char>(sub[i])) && sub[i] != '-') ++i;
        if (i >= sub.size()) break;
        size_t j = i;
        if (sub[j] == '-') ++j;
        while (j < sub.size() && std::isdigit(static_cast<unsigned char>(sub[j]))) ++j;
        out.push_back(std::stoi(sub.substr(i, j - i)));
        i = j;
    }
    return out;
}

// Transpose Conv2d [C_out, C_in, kH, kW] -> OHWI [C_out, kH, kW, C_in]
template <typename T>
std::vector<T> transpose_oihw_to_ohwi(const std::vector<T>& src, int32_t Co, int32_t Ci, int32_t kH, int32_t kW) {
    std::vector<T> dst(src.size());
    for (int32_t co = 0; co < Co; ++co) {
        for (int32_t ci = 0; ci < Ci; ++ci) {
            for (int32_t ky = 0; ky < kH; ++ky) {
                for (int32_t kx = 0; kx < kW; ++kx) {
                    const size_t s_idx = (((static_cast<size_t>(co) * Ci + ci) * kH + ky) * kW + kx);
                    const size_t d_idx = (((static_cast<size_t>(co) * kH + ky) * kW + kx) * Ci + ci);
                    dst[d_idx] = src[s_idx];
                }
            }
        }
    }
    return dst;
}

// Transpose ConvTranspose2d [C_in, C_out, S, S] -> [S, S, C_out, C_in] (row-major [S*S*C_out, C_in])
template <typename T>
std::vector<T> transpose_deconv_to_gemm(const std::vector<T>& src, int32_t Ci, int32_t Co, int32_t S) {
    std::vector<T> dst(src.size());
    for (int32_t ci = 0; ci < Ci; ++ci) {
        for (int32_t co = 0; co < Co; ++co) {
            for (int32_t ky = 0; ky < S; ++ky) {
                for (int32_t kx = 0; kx < S; ++kx) {
                    const size_t s_idx = (((static_cast<size_t>(ci) * Co + co) * S + ky) * S + kx);
                    const size_t row = (static_cast<size_t>(ky) * S + kx) * Co + co;
                    const size_t d_idx = row * Ci + ci;
                    dst[d_idx] = src[s_idx];
                }
            }
        }
    }
    return dst;
}

template <typename T>
const T* upload_vec(blackwell::GpuArena& arena, const std::vector<T>& v, cudaStream_t stream) {
    T* d = arena.alloc<T>(v.size());
    CUDA_CHECK(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    return d;
}

MxFp8Weight upload_mxfp8_mat(
    blackwell::GpuArena& arena,
    const std::vector<bf16>& host_bf16,
    int32_t rows, int32_t cols,
    bf16* d_stage, size_t stage_elems,
    cudaStream_t stream) {
    if (host_bf16.size() > stage_elems) {
        throw std::runtime_error("MXFP8 staging buffer too small");
    }
    CUDA_CHECK(cudaMemcpyAsync(d_stage, host_bf16.data(), host_bf16.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    MxFp8Weight w{};
    fp8_e4m3* q_ptr = arena.alloc<fp8_e4m3>(static_cast<size_t>(rows) * cols);
    uint8_t*  sf_ptr = arena.alloc<uint8_t>(blackwell::mxfp8_sf_bytes(rows, cols));
    blackwell::quantize_weight_bf16_to_mxfp8(d_stage, q_ptr, sf_ptr, rows, cols, stream);
    w.data = q_ptr;
    w.sf   = sf_ptr;
    return w;
}

class RawSafetensorsReader {
public:
    explicit RawSafetensorsReader(const std::string& path) : f_(path, std::ios::binary) {
        if (!f_) throw std::runtime_error("Cannot open safetensors for raw read: " + path);
        uint64_t hlen = 0;
        f_.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f_) throw std::runtime_error("Failed reading header len: " + path);
        data_base_ = 8ULL + hlen;
    }

    std::vector<uint8_t> read_bytes(const blackwell::SafetensorInfo& info) {
        const size_t nbytes = static_cast<size_t>(info.data_end - info.data_begin);
        std::vector<uint8_t> out(nbytes);
        f_.seekg(static_cast<std::streamoff>(data_base_ + info.data_begin), std::ios::beg);
        f_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        if (!f_) throw std::runtime_error("Failed raw tensor read: " + info.name);
        return out;
    }

private:
    std::ifstream f_;
    uint64_t      data_base_ = 0;
};

struct SafetensorsEntry {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors_file(
    const std::string&                                   out_path,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    const std::vector<SafetensorsEntry>&                 entries) {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr << "\"__metadata__\":{";
        for (size_t i = 0; i < metadata.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << "\"" << metadata[i].first << "\":\"" << metadata[i].second << "\"";
        }
        hdr << "}";
        first = false;
    }
    uint64_t offset = 0;
    for (const auto& e : entries) {
        if (!first) hdr << ",";
        first = false;
        const uint64_t next = offset + static_cast<uint64_t>(e.bytes.size());
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t j = 0; j < e.shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << e.shape[j];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << next << "]}";
        offset = next;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while (hstr.size() % 8 != 0) hstr.push_back(' ');
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot create safetensors: " + out_path);
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            out.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
    if (!out) throw std::runtime_error("Write failed for safetensors: " + out_path);
}

void load_linear(
    const blackwell::SafetensorsFile& st,
    RawSafetensorsReader* raw_reader,
    const std::string& name,
    int32_t rows, int32_t cols,
    bool use_mxfp8,
    bool prequant,
    blackwell::GpuArena& arena,
    bf16* d_stage, size_t stage_elems,
    MxFp8Weight& out_mx,
    const bf16*& out_bf16,
    cudaStream_t stream) {
    if (prequant) {
        const std::string sf_name = name + "_scale_swizzled";
        auto q_bytes  = raw_reader->read_bytes(st.tensor_info(name));
        auto sf_bytes = raw_reader->read_bytes(st.tensor_info(sf_name));
        if (q_bytes.size() != static_cast<size_t>(rows) * cols) {
            throw std::runtime_error("MXFP8 weight byte size mismatch for " + name);
        }
        if (sf_bytes.size() != blackwell::mxfp8_sf_bytes(rows, cols)) {
            throw std::runtime_error("MXFP8 scale byte size mismatch for " + sf_name);
        }
        fp8_e4m3* q_ptr  = arena.alloc<fp8_e4m3>(q_bytes.size());
        uint8_t*  sf_ptr = arena.alloc<uint8_t>(sf_bytes.size());
        CUDA_CHECK(cudaMemcpyAsync(q_ptr,  q_bytes.data(),  q_bytes.size(),  cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sf_ptr, sf_bytes.data(), sf_bytes.size(), cudaMemcpyHostToDevice, stream));
        out_mx.data = q_ptr;
        out_mx.sf   = sf_ptr;
        out_bf16    = nullptr;
        return;
    }
    auto h = st.read_bf16(name);
    if (use_mxfp8) {
        out_mx = upload_mxfp8_mat(arena, h, rows, cols, d_stage, stage_elems, stream);
        out_bf16 = nullptr;
    } else {
        out_bf16 = upload_vec(arena, h, stream);
    }
}

} // namespace

DepthPro2Config load_depthpro2_config(const std::string& config_json_path) {
    const std::string txt = read_file_text(config_json_path);
    DepthPro2Config cfg;
    cfg.backbone_preset = json_get_string(txt, "backbone_preset");
    cfg.dim_decoder     = json_get_int(txt, "dim_decoder", 256);

    auto cf = json_get_int_array(txt, "cross_frame_blocks");
    cfg.cross_frame_blocks = cf;

    auto rb = json_get_int_array(txt, "reassembled_blocks");
    if (rb.size() == 4) {
        for (int i = 0; i < 4; ++i) cfg.reassembled_blocks[i] = rb[i];
    }
    auto dr = json_get_int_array(txt, "dims_reassemble");
    if (dr.size() == 4) {
        for (int i = 0; i < 4; ++i) cfg.dims_reassemble[i] = dr[i];
    }

    if (cfg.backbone_preset.find("vit_small") != std::string::npos) {
        cfg.embed_dim = 384;  cfg.num_layers = 12; cfg.num_heads = 6;  cfg.mlp_dim = 1536; cfg.use_swiglu = false;
    } else if (cfg.backbone_preset.find("vit_base") != std::string::npos) {
        cfg.embed_dim = 768;  cfg.num_layers = 12; cfg.num_heads = 12; cfg.mlp_dim = 3072; cfg.use_swiglu = false;
    } else if (cfg.backbone_preset.find("vit_large") != std::string::npos) {
        cfg.embed_dim = 1024; cfg.num_layers = 24; cfg.num_heads = 16; cfg.mlp_dim = 4096; cfg.use_swiglu = false;
    } else if (cfg.backbone_preset.find("vit_huge_plus") != std::string::npos) {
        cfg.embed_dim = 1280; cfg.num_layers = 32; cfg.num_heads = 20; cfg.mlp_dim = 5120; cfg.use_swiglu = true;
    } else {
        throw std::runtime_error("Unsupported backbone_preset: " + cfg.backbone_preset);
    }
    cfg.head_dim = cfg.embed_dim / cfg.num_heads; // always 64
    return cfg;
}

void load_depthpro2_weights(
    const std::string& model_dir,
    bool               use_mxfp8,
    DepthPro2Weights&  out,
    cudaStream_t       stream) {
    out.cfg = load_depthpro2_config(model_dir + "/config.json");
    out.use_mxfp8 = use_mxfp8;
    const auto& c = out.cfg;

    const std::string st_path = model_dir + "/model.safetensors";
    blackwell::SafetensorsFile st(st_path);
    const bool prequant = st.has_tensor("encoder.blocks.0.attn.qkv.weight_scale_swizzled");
    if (prequant && !use_mxfp8) {
        throw std::runtime_error("Pre-quantized MXFP8 checkpoint requires use_mxfp8=true");
    }
    std::unique_ptr<RawSafetensorsReader> raw_reader;
    if (prequant) {
        raw_reader = std::make_unique<RawSafetensorsReader>(st_path);
    }

    // Generous upper bound for single-allocation GPU weight arena
    const size_t bytes_per_vit_param = use_mxfp8 ? 2ULL : 3ULL; // incl. sf overhead + alignment
    const size_t vit_params = static_cast<size_t>(c.num_layers) *
        (4ULL * c.embed_dim * c.embed_dim + (c.use_swiglu ? 3ULL : 2ULL) * c.mlp_dim * c.embed_dim);
    const size_t arena_bytes = vit_params * bytes_per_vit_param + 192ULL * 1024 * 1024;
    out.arena = std::make_unique<blackwell::GpuArena>(arena_bytes);
    auto& ar = *out.arena;

    // Temporary GPU BF16 staging buffer for live MXFP8 weight quantization (skipped for prequant checkpoints!)
    const size_t vit_max_elems = static_cast<size_t>(c.use_swiglu ? 2 * c.mlp_dim : std::max(3 * c.embed_dim, c.mlp_dim)) * c.embed_dim;
    const size_t dpt_max_elems = static_cast<size_t>(c.dim_decoder) * 9 * std::max({c.dims_reassemble[0], c.dims_reassemble[1], c.dims_reassemble[2], c.dims_reassemble[3], c.dim_decoder});
    const size_t max_mat_elems = std::max(vit_max_elems, dpt_max_elems);
    bf16* d_stage = nullptr;
    if (use_mxfp8 && !prequant) {
        CUDA_CHECK(cudaMalloc(&d_stage, max_mat_elems * sizeof(bf16)));
    }

    try {
        // Patch embed: [C, 3, 16, 16] -> OHWI [C, 16, 16, 3] = [C, 768]
        {
            auto pe = transpose_oihw_to_ohwi(st.read_bf16("encoder.patch_embed.proj.weight"), c.embed_dim, 3, 16, 16);
            out.patch_embed_w = upload_vec(ar, pe, stream);
            out.patch_embed_b = upload_vec(ar, st.read_bf16("encoder.patch_embed.proj.bias"), stream);
            out.cls_token     = upload_vec(ar, st.read_bf16("encoder.cls_token"), stream);
            out.reg_token     = upload_vec(ar, st.read_bf16("encoder.reg_token"), stream);
        }

        // Encoder blocks
        out.blocks.resize(c.num_layers);
        for (int32_t i = 0; i < c.num_layers; ++i) {
            const std::string p = "encoder.blocks." + std::to_string(i) + ".";
            auto& b = out.blocks[i];
            b.norm1_w = upload_vec(ar, st.read_bf16(p + "norm1.weight"), stream);
            b.norm1_b = upload_vec(ar, st.read_bf16(p + "norm1.bias"), stream);
            b.norm2_w = upload_vec(ar, st.read_bf16(p + "norm2.weight"), stream);
            b.norm2_b = upload_vec(ar, st.read_bf16(p + "norm2.bias"), stream);
            b.gamma_1 = upload_vec(ar, st.read_bf16(p + "gamma_1"), stream);
            b.gamma_2 = upload_vec(ar, st.read_bf16(p + "gamma_2"), stream);

            load_linear(st, raw_reader.get(), p + "attn.qkv.weight", 3 * c.embed_dim, c.embed_dim, use_mxfp8, prequant, ar, d_stage, max_mat_elems, b.qkv_w, b.qkv_bf16, stream);
            load_linear(st, raw_reader.get(), p + "attn.proj.weight", c.embed_dim, c.embed_dim, use_mxfp8, prequant, ar, d_stage, max_mat_elems, b.proj_w, b.proj_bf16, stream);
            b.proj_b = upload_vec(ar, st.read_bf16(p + "attn.proj.bias"), stream);

            if (c.use_swiglu) {
                if (prequant && st.has_tensor(p + "mlp.fc1.weight_scale_swizzled")) {
                    load_linear(st, raw_reader.get(), p + "mlp.fc1.weight", 2 * c.mlp_dim, c.embed_dim, use_mxfp8, true, ar, d_stage, max_mat_elems, b.fc1_w, b.fc1_bf16, stream);
                    b.fc1_b = upload_vec(ar, st.read_bf16(p + "mlp.fc1.bias"), stream);
                } else {
                    // Concatenate [fc1_g; fc1_x] -> [2*mlp_dim, embed_dim]
                    auto wg = st.read_bf16(p + "mlp.fc1_g.weight");
                    auto wx = st.read_bf16(p + "mlp.fc1_x.weight");
                    wg.insert(wg.end(), wx.begin(), wx.end());
                    if (use_mxfp8) {
                        b.fc1_w = upload_mxfp8_mat(ar, wg, 2 * c.mlp_dim, c.embed_dim, d_stage, max_mat_elems, stream);
                    } else {
                        b.fc1_bf16 = upload_vec(ar, wg, stream);
                    }
                    auto bg = st.read_bf16(p + "mlp.fc1_g.bias");
                    auto bx = st.read_bf16(p + "mlp.fc1_x.bias");
                    bg.insert(bg.end(), bx.begin(), bx.end());
                    b.fc1_b = upload_vec(ar, bg, stream);
                }
            } else {
                load_linear(st, raw_reader.get(), p + "mlp.fc1.weight", c.mlp_dim, c.embed_dim, use_mxfp8, prequant, ar, d_stage, max_mat_elems, b.fc1_w, b.fc1_bf16, stream);
                b.fc1_b = upload_vec(ar, st.read_bf16(p + "mlp.fc1.bias"), stream);
            }

            load_linear(st, raw_reader.get(), p + "mlp.fc2.weight", c.embed_dim, c.mlp_dim, use_mxfp8, prequant, ar, d_stage, max_mat_elems, b.fc2_w, b.fc2_bf16, stream);
            b.fc2_b = upload_vec(ar, st.read_bf16(p + "mlp.fc2.bias"), stream);
        }

        // Reassemble pyramid
        for (int i = 0; i < 4; ++i) {
            const std::string p = "encoder.reassemble." + std::to_string(i) + ".";
            // 1x1 conv [d_re, C, 1, 1] is already [d_re, C]
            out.re_proj_w[i] = upload_vec(ar, st.read_bf16(p + "0.weight"), stream);
            out.re_proj_b[i] = upload_vec(ar, st.read_bf16(p + "0.bias"), stream);
        }
        out.re0_deconv_w = upload_vec(ar,
            transpose_deconv_to_gemm(st.read_bf16("encoder.reassemble.0.1.weight"), c.dims_reassemble[0], c.dims_reassemble[0], 4), stream);
        out.re0_deconv_b = upload_vec(ar, st.read_bf16("encoder.reassemble.0.1.bias"), stream);

        out.re1_deconv_w = upload_vec(ar,
            transpose_deconv_to_gemm(st.read_bf16("encoder.reassemble.1.1.weight"), c.dims_reassemble[1], c.dims_reassemble[1], 2), stream);
        out.re1_deconv_b = upload_vec(ar, st.read_bf16("encoder.reassemble.1.1.bias"), stream);

        out.re3_conv_w = upload_vec(ar,
            transpose_oihw_to_ohwi(st.read_bf16("encoder.reassemble.3.1.weight"), c.dims_reassemble[3], c.dims_reassemble[3], 3, 3), stream);
        out.re3_conv_b = upload_vec(ar, st.read_bf16("encoder.reassemble.3.1.bias"), stream);

        // DPT Decoder: keep 3x3 convs in exact BF16 (faster uint4 im2col + higher depth accuracy than MXFP8 on 256ch ResBlocks!)
        const int32_t D = c.dim_decoder;
        auto load_conv3x3_w = [&](const std::string& name, int32_t co, int32_t ci, MxFp8Weight& out_mx, const bf16*& out_bf) {
            auto w = transpose_oihw_to_ohwi(st.read_bf16(name), co, ci, 3, 3);
            out_mx = MxFp8Weight{};
            out_bf = upload_vec(ar, w, stream);
        };
        for (int i = 0; i < 4; ++i) {
            load_conv3x3_w("decoder.convs." + std::to_string(i) + ".weight", D, c.dims_reassemble[i], out.dec_conv_mx[i], out.dec_conv_w[i]);
            auto& f = out.fusions[i];
            const std::string fp = "decoder.fusions." + std::to_string(i) + ".";
            f.has_skip = (i < 3);
            if (f.has_skip) {
                load_conv3x3_w(fp + "resnet1.residual.1.weight", D, D, f.res1.conv1_mx, f.res1.conv1_w);
                f.res1.conv1_b = upload_vec(ar, st.read_bf16(fp + "resnet1.residual.1.bias"), stream);
                load_conv3x3_w(fp + "resnet1.residual.3.weight", D, D, f.res1.conv2_mx, f.res1.conv2_w);
                f.res1.conv2_b = upload_vec(ar, st.read_bf16(fp + "resnet1.residual.3.bias"), stream);
            }
            load_conv3x3_w(fp + "resnet2.residual.1.weight", D, D, f.res2.conv1_mx, f.res2.conv1_w);
            f.res2.conv1_b = upload_vec(ar, st.read_bf16(fp + "resnet2.residual.1.bias"), stream);
            load_conv3x3_w(fp + "resnet2.residual.3.weight", D, D, f.res2.conv2_mx, f.res2.conv2_w);
            f.res2.conv2_b = upload_vec(ar, st.read_bf16(fp + "resnet2.residual.3.bias"), stream);
            f.deconv_w     = upload_vec(ar, transpose_deconv_to_gemm(st.read_bf16(fp + "deconv.weight"), D, D, 2), stream);
            f.out_conv_w   = upload_vec(ar, st.read_bf16(fp + "out_conv.weight"), stream);
            f.out_conv_b   = upload_vec(ar, st.read_bf16(fp + "out_conv.bias"), stream);
        }

        // InverseDepthHead (EXACT FP32)
        const int32_t Dh = D / 2;
        out.head0_w = upload_vec(ar, transpose_oihw_to_ohwi(st.read_f32("head.0.weight"), Dh, D, 3, 3), stream);
        out.head0_b = upload_vec(ar, st.read_f32("head.0.bias"), stream);
        out.head1_w = upload_vec(ar, transpose_deconv_to_gemm(st.read_f32("head.1.weight"), Dh, Dh, 2), stream);
        out.head1_b = upload_vec(ar, st.read_f32("head.1.bias"), stream);
        out.head2_w = upload_vec(ar, transpose_oihw_to_ohwi(st.read_f32("head.2.weight"), 32, Dh, 3, 3), stream);
        out.head2_b = upload_vec(ar, st.read_f32("head.2.bias"), stream);
        out.head4_w = upload_vec(ar, st.read_f32("head.4.weight"), stream);
        out.head4_b = upload_vec(ar, st.read_f32("head.4.bias"), stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        if (d_stage) cudaFree(d_stage);
        throw;
    }
    if (d_stage) CUDA_CHECK(cudaFree(d_stage));
}

void load_fov_weights(
    const std::string& fov_dir,
    FovWeights&        out,
    cudaStream_t       stream) {
    blackwell::SafetensorsFile st(fov_dir + "/model.safetensors");
    out.arena = std::make_unique<blackwell::GpuArena>(96ULL * 1024 * 1024); // ~47 MB BF16 actual
    auto& ar = *out.arena;

    auto pe = transpose_oihw_to_ohwi(st.read_bf16("trunk.patch_embed.proj.weight"), 384, 3, 16, 16);
    out.patch_embed_w = upload_vec(ar, pe, stream);
    out.patch_embed_b = upload_vec(ar, st.read_bf16("trunk.patch_embed.proj.bias"), stream);
    out.cls_token     = upload_vec(ar, st.read_bf16("trunk.cls_token"), stream);
    out.reg_token     = upload_vec(ar, st.read_bf16("trunk.reg_token"), stream);

    out.trunk_blocks.resize(12);
    for (int i = 0; i < 12; ++i) {
        const std::string p = "trunk.blocks." + std::to_string(i) + ".";
        auto& b = out.trunk_blocks[i];
        b.norm1_w  = upload_vec(ar, st.read_bf16(p + "norm1.weight"), stream);
        b.norm1_b  = upload_vec(ar, st.read_bf16(p + "norm1.bias"), stream);
        b.norm2_w  = upload_vec(ar, st.read_bf16(p + "norm2.weight"), stream);
        b.norm2_b  = upload_vec(ar, st.read_bf16(p + "norm2.bias"), stream);
        b.gamma_1  = upload_vec(ar, st.read_bf16(p + "gamma_1"), stream);
        b.gamma_2  = upload_vec(ar, st.read_bf16(p + "gamma_2"), stream);
        b.qkv_bf16 = upload_vec(ar, st.read_bf16(p + "attn.qkv.weight"), stream);
        b.proj_bf16 = upload_vec(ar, st.read_bf16(p + "attn.proj.weight"), stream);
        b.proj_b   = upload_vec(ar, st.read_bf16(p + "attn.proj.bias"), stream);
        b.fc1_bf16 = upload_vec(ar, st.read_bf16(p + "mlp.fc1.weight"), stream);
        b.fc1_b    = upload_vec(ar, st.read_bf16(p + "mlp.fc1.bias"), stream);
        b.fc2_bf16 = upload_vec(ar, st.read_bf16(p + "mlp.fc2.weight"), stream);
        b.fc2_b    = upload_vec(ar, st.read_bf16(p + "mlp.fc2.bias"), stream);
    }

    for (int i = 0; i < 4; ++i) {
        out.tap_norm_w[i] = upload_vec(ar, st.read_bf16("head.tap_norms." + std::to_string(i) + ".weight"), stream);
        out.tap_norm_b[i] = upload_vec(ar, st.read_bf16("head.tap_norms." + std::to_string(i) + ".bias"), stream);
    }
    out.proj_w       = upload_vec(ar, st.read_bf16("head.proj.weight"), stream);
    out.proj_b       = upload_vec(ar, st.read_bf16("head.proj.bias"), stream);
    out.query        = upload_vec(ar, st.read_bf16("head.query"), stream);
    out.prefix_embed = upload_vec(ar, st.read_bf16("head.prefix_embed"), stream);

    for (int i = 0; i < 2; ++i) {
        const std::string p = "head.blocks." + std::to_string(i) + ".";
        auto& hb = out.head_blocks[i];
        hb.norm1_w = upload_vec(ar, st.read_bf16(p + "norm1.weight"), stream);
        hb.norm1_b = upload_vec(ar, st.read_bf16(p + "norm1.bias"), stream);
        hb.qkv_w   = upload_vec(ar, st.read_bf16(p + "attn.qkv.weight"), stream);
        hb.qkv_b   = upload_vec(ar, st.read_bf16(p + "attn.qkv.bias"), stream);
        hb.proj_w  = upload_vec(ar, st.read_bf16(p + "attn.proj.weight"), stream);
        hb.proj_b  = upload_vec(ar, st.read_bf16(p + "attn.proj.bias"), stream);
        hb.norm2_w = upload_vec(ar, st.read_bf16(p + "norm2.weight"), stream);
        hb.norm2_b = upload_vec(ar, st.read_bf16(p + "norm2.bias"), stream);
        hb.fc1_w   = upload_vec(ar, st.read_bf16(p + "mlp.fc1.weight"), stream);
        hb.fc1_b   = upload_vec(ar, st.read_bf16(p + "mlp.fc1.bias"), stream);
        hb.fc2_w   = upload_vec(ar, st.read_bf16(p + "mlp.fc2.weight"), stream);
        hb.fc2_b   = upload_vec(ar, st.read_bf16(p + "mlp.fc2.bias"), stream);
    }

    out.norm_w = upload_vec(ar, st.read_bf16("head.norm.weight"), stream);
    out.norm_b = upload_vec(ar, st.read_bf16("head.norm.bias"), stream);
    out.out_w  = upload_vec(ar, st.read_bf16("head.out.weight"), stream);
    out.out_b  = upload_vec(ar, st.read_bf16("head.out.bias"), stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    out.loaded = true;
}

void export_depthpro2_mxfp8(const std::string& src_dir, const std::string& dst_dir) {
    namespace fs = std::filesystem;
    fs::create_directories(dst_dir);
    fs::copy_file(fs::path(src_dir) / "config.json", fs::path(dst_dir) / "config.json",
                  fs::copy_options::overwrite_existing);

    blackwell::SafetensorsFile st(src_dir + "/model.safetensors");
    std::vector<SafetensorsEntry> entries;

    auto add_bf16 = [&](const std::string& name, const std::vector<bf16>& v, const std::vector<int64_t>& shape) {
        SafetensorsEntry e;
        e.name = name;
        e.dtype = "BF16";
        e.shape = shape;
        e.bytes.resize(v.size() * sizeof(bf16));
        std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
        entries.push_back(std::move(e));
    };
    auto copy_bf16 = [&](const std::string& name) {
        add_bf16(name, st.read_bf16(name), st.tensor_info(name).shape);
    };
    auto copy_f32 = [&](const std::string& name) {
        auto v = st.read_f32(name);
        SafetensorsEntry e;
        e.name = name;
        e.dtype = "F32";
        e.shape = st.tensor_info(name).shape;
        e.bytes.resize(v.size() * sizeof(float));
        std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
        entries.push_back(std::move(e));
    };

    // Case 1: DepthPro2-focal (export clean lossless BF16 -> 47 MB)
    if (st.has_tensor("trunk.patch_embed.proj.weight")) {
        copy_bf16("trunk.patch_embed.proj.weight");
        copy_bf16("trunk.patch_embed.proj.bias");
        copy_bf16("trunk.cls_token");
        copy_bf16("trunk.reg_token");
        for (int i = 0; i < 12; ++i) {
            const std::string p = "trunk.blocks." + std::to_string(i) + ".";
            for (const char* s : {"norm1.weight","norm1.bias","norm2.weight","norm2.bias","gamma_1","gamma_2",
                                  "attn.qkv.weight","attn.proj.weight","attn.proj.bias",
                                  "mlp.fc1.weight","mlp.fc1.bias","mlp.fc2.weight","mlp.fc2.bias"}) {
                copy_bf16(p + s);
            }
        }
        for (int i = 0; i < 4; ++i) {
            copy_bf16("head.tap_norms." + std::to_string(i) + ".weight");
            copy_bf16("head.tap_norms." + std::to_string(i) + ".bias");
        }
        copy_bf16("head.proj.weight");
        copy_bf16("head.proj.bias");
        copy_bf16("head.query");
        copy_bf16("head.prefix_embed");
        for (int i = 0; i < 2; ++i) {
            const std::string p = "head.blocks." + std::to_string(i) + ".";
            for (const char* s : {"norm1.weight","norm1.bias","attn.qkv.weight","attn.qkv.bias",
                                  "attn.proj.weight","attn.proj.bias","norm2.weight","norm2.bias",
                                  "mlp.fc1.weight","mlp.fc1.bias","mlp.fc2.weight","mlp.fc2.bias"}) {
                copy_bf16(p + s);
            }
        }
        copy_bf16("head.norm.weight");
        copy_bf16("head.norm.bias");
        copy_bf16("head.out.weight");
        copy_bf16("head.out.bias");

        write_safetensors_file(
            dst_dir + "/model.safetensors",
            {{"format", "depthpro2_bf16_v1"}, {"source", "apple/DepthPro2-focal"}},
            entries);
        return;
    }

    // Case 2: DepthPro2-{S,B,L,H+} -> Blackwell MXFP8 ViT + BF16 Decoder + FP32 Head
    const auto c = load_depthpro2_config(src_dir + "/config.json");
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const size_t max_elems = static_cast<size_t>(c.use_swiglu ? 2 * c.mlp_dim : std::max(3 * c.embed_dim, c.mlp_dim)) * c.embed_dim;
    const size_t max_sf    = blackwell::mxfp8_sf_bytes(c.use_swiglu ? 2 * c.mlp_dim : std::max(3 * c.embed_dim, c.mlp_dim), std::max(c.embed_dim, c.mlp_dim));
    bf16*     d_bf16 = nullptr;
    fp8_e4m3* d_fp8  = nullptr;
    uint8_t*  d_sf   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bf16, max_elems * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_fp8,  max_elems));
    CUDA_CHECK(cudaMalloc(&d_sf,   max_sf));

    auto quantize_and_add = [&](const std::string& name, const std::vector<bf16>& host_bf16, int32_t rows, int32_t cols) {
        const size_t nbytes = static_cast<size_t>(rows) * cols;
        const size_t sf_bytes = blackwell::mxfp8_sf_bytes(rows, cols);
        CUDA_CHECK(cudaMemcpyAsync(d_bf16, host_bf16.data(), nbytes * sizeof(bf16), cudaMemcpyHostToDevice, stream));
        blackwell::quantize_weight_bf16_to_mxfp8(d_bf16, d_fp8, d_sf, rows, cols, stream);

        SafetensorsEntry eq;
        eq.name  = name;
        eq.dtype = "F8_E4M3";
        eq.shape = {rows, cols};
        eq.bytes.resize(nbytes);
        CUDA_CHECK(cudaMemcpyAsync(eq.bytes.data(), d_fp8, nbytes, cudaMemcpyDeviceToHost, stream));

        SafetensorsEntry es;
        es.name  = name + "_scale_swizzled";
        es.dtype = "U8";
        es.shape = {static_cast<int64_t>(sf_bytes)};
        es.bytes.resize(sf_bytes);
        CUDA_CHECK(cudaMemcpyAsync(es.bytes.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost, stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));
        entries.push_back(std::move(eq));
        entries.push_back(std::move(es));
    };

    try {
        copy_bf16("encoder.patch_embed.proj.weight");
        copy_bf16("encoder.patch_embed.proj.bias");
        copy_bf16("encoder.cls_token");
        copy_bf16("encoder.reg_token");

        for (int32_t i = 0; i < c.num_layers; ++i) {
            const std::string p = "encoder.blocks." + std::to_string(i) + ".";
            copy_bf16(p + "norm1.weight");
            copy_bf16(p + "norm1.bias");
            copy_bf16(p + "norm2.weight");
            copy_bf16(p + "norm2.bias");
            copy_bf16(p + "gamma_1");
            copy_bf16(p + "gamma_2");

            quantize_and_add(p + "attn.qkv.weight", st.read_bf16(p + "attn.qkv.weight"), 3 * c.embed_dim, c.embed_dim);
            quantize_and_add(p + "attn.proj.weight", st.read_bf16(p + "attn.proj.weight"), c.embed_dim, c.embed_dim);
            copy_bf16(p + "attn.proj.bias");

            if (c.use_swiglu) {
                auto wg = st.read_bf16(p + "mlp.fc1_g.weight");
                auto wx = st.read_bf16(p + "mlp.fc1_x.weight");
                wg.insert(wg.end(), wx.begin(), wx.end());
                quantize_and_add(p + "mlp.fc1.weight", wg, 2 * c.mlp_dim, c.embed_dim);
                auto bg = st.read_bf16(p + "mlp.fc1_g.bias");
                auto bx = st.read_bf16(p + "mlp.fc1_x.bias");
                bg.insert(bg.end(), bx.begin(), bx.end());
                add_bf16(p + "mlp.fc1.bias", bg, {2 * c.mlp_dim});
            } else {
                quantize_and_add(p + "mlp.fc1.weight", st.read_bf16(p + "mlp.fc1.weight"), c.mlp_dim, c.embed_dim);
                copy_bf16(p + "mlp.fc1.bias");
            }
            quantize_and_add(p + "mlp.fc2.weight", st.read_bf16(p + "mlp.fc2.weight"), c.embed_dim, c.mlp_dim);
            copy_bf16(p + "mlp.fc2.bias");
        }

        for (int i = 0; i < 4; ++i) {
            const std::string p = "encoder.reassemble." + std::to_string(i) + ".";
            copy_bf16(p + "0.weight");
            copy_bf16(p + "0.bias");
        }
        copy_bf16("encoder.reassemble.0.1.weight");
        copy_bf16("encoder.reassemble.0.1.bias");
        copy_bf16("encoder.reassemble.1.1.weight");
        copy_bf16("encoder.reassemble.1.1.bias");
        copy_bf16("encoder.reassemble.3.1.weight");
        copy_bf16("encoder.reassemble.3.1.bias");

        for (int i = 0; i < 4; ++i) {
            copy_bf16("decoder.convs." + std::to_string(i) + ".weight");
            const std::string fp = "decoder.fusions." + std::to_string(i) + ".";
            if (i < 3) {
                copy_bf16(fp + "resnet1.residual.1.weight");
                copy_bf16(fp + "resnet1.residual.1.bias");
                copy_bf16(fp + "resnet1.residual.3.weight");
                copy_bf16(fp + "resnet1.residual.3.bias");
            }
            copy_bf16(fp + "resnet2.residual.1.weight");
            copy_bf16(fp + "resnet2.residual.1.bias");
            copy_bf16(fp + "resnet2.residual.3.weight");
            copy_bf16(fp + "resnet2.residual.3.bias");
            copy_bf16(fp + "deconv.weight");
            copy_bf16(fp + "out_conv.weight");
            copy_bf16(fp + "out_conv.bias");
        }

        copy_f32("head.0.weight"); copy_f32("head.0.bias");
        copy_f32("head.1.weight"); copy_f32("head.1.bias");
        copy_f32("head.2.weight"); copy_f32("head.2.bias");
        copy_f32("head.4.weight"); copy_f32("head.4.bias");

        write_safetensors_file(
            dst_dir + "/model.safetensors",
            {
                {"format", "blackwell_mxfp8_v1"},
                {"quantization", "mxfp8_e4m3_e8m0_blk32_sm120"},
                {"backbone_preset", c.backbone_preset},
            },
            entries);
    } catch (...) {
        cudaFree(d_bf16); cudaFree(d_fp8); cudaFree(d_sf); cudaStreamDestroy(stream);
        throw;
    }
    cudaFree(d_bf16);
    cudaFree(d_fp8);
    cudaFree(d_sf);
    cudaStreamDestroy(stream);
}

} // namespace depthpro2

<div align="center">

# depthpro2-cuda

**Zero-PyTorch NVIDIA Blackwell (`sm_120a`) MXFP8 + FP8 `m16n8k32` FlashAttention + FP8 Ring FIFO KV Cache Inference Engine for [`apple/DepthPro2`](https://huggingface.co/apple/DepthPro2) (`S / B / L / H+` & `focal`)**

[![CUDA](https://img.shields.io/badge/CUDA-Blackwell%20sm__120a-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Precision](https://img.shields.io/badge/Precision-MXFP8%20%2B%20FP8%20Attn%20%2B%20TF32%20Head-2EA043?style=flat-square)]()
[![VRAM](https://img.shields.io/badge/H%2B%20872M%20Weights-934%20MB-BC8CFF?style=flat-square)]()
[![4K](https://img.shields.io/badge/Native%204K%20on%208GB-1.44s%20(B)%20%7C%206.11s%20(H%2B)-58A6FF?style=flat-square)]()
[![Streaming](https://img.shields.io/badge/Ring%20KV%20Stream-40.6%20FPS%20(B)%20%7C%2011.7%20FPS%20(H%2B)-F0883E?style=flat-square)]()
[![HuggingFace](https://img.shields.io/badge/🤗%20Pre--Quantized%20MXFP8-Friday937%2FDepthPro2--MXFP8--Blackwell-FFD21E?style=flat-square)](https://huggingface.co/Friday937/DepthPro2-MXFP8-Blackwell)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

*Runs the full **872M `DepthPro2-H+`** (DINOv3 ViT + Multi-View Cross-Frame Ring KV Cache + DPT Decoder + `DepthPro2-focal`) all the way to **native 4K (`3840×2160`)** on an **8 GB RTX 5060 Laptop GPU** with **zero PyTorch***

</div>

---

<p align="center">
  <img src="assets/benchmark_blackwell.png" alt="depthpro2-cuda Blackwell sm_120a MXFP8 + FP8 FlashAttention + Ring KV Cache Benchmarks" width="100%"/>
</p>

<p align="center">
  <img src="assets/demo_synthetic_depth.png" alt="DepthPro2-H+ Zero-PyTorch Blackwell Depth Output" width="96%"/>
  <br/>
  <em>Live metric inverse-depth output from <b>DepthPro2-H+ (872M MXFP8 + FP8 Attention)</b> on a synthetic perspective corridor — zero PyTorch, single-pass metric depth + blind focal-length estimation.</em>
</p>

---

## Highlights

1. **One Engine for All Four Tiers (`S / B / L / H+`) + Shared `DepthPro2-focal` (`23.5M`)**:
   - Auto-configures from `config.json` (24M `S`, 97M `B`, 334M `L`, and 872M SwiGLU `H+`), streaming official FP32 `.safetensors` directly into Blackwell **`VEC32_UE8M0` MXFP8** GPU weights (`H+` + `focal` = **`933.9 MB`** total VRAM, `B` + `focal` = **`150.6 MB`**).
   - Preserves **`CosSim = 0.99953–0.99982`** vs exact BF16 with zero tiling seams.
2. **Blackwell Native FP8 `mma.sync.aligned.m16n8k32.e4m3` Rectangular & Batched FlashAttention (`d=64`)**:
   - **Pre-transposed, MMA-packed `s_vt` shared memory layout** reduces inner-loop `P @ V` loads from 8 byte-wise `ld.shared.u8` + shifts down to **2 single-instruction 32-bit `ld.shared.u32` loads** with zero bank conflicts.
   - Directly writes cuBLASLt 128&times;4 swizzled **MXFP8** output from Tensor Core accumulator registers — eliminating intermediate BF16 attention buffers and dynamic quantization kernels.
   - Single-pass fused `split_qkv_dinov3_rope_fp8` computes exact `timm` DINOv3 2D RoPE (`T=100`, `normalize_coords="max"`, `rotate_half=True`) + per-(token, head) FP8 scales in one warp per head.
3. **Half-VRAM FP8 Ring FIFO KV Cache for Real-Time Causal Video Streaming (`Unbuffered Mode`)**:
   - Stores cross-frame keys & values in **FP8 E4M3** inside a fixed-size circular ring buffer (`slot = frame_idx % window`), cutting Ring KV Cache VRAM nearly **2&times;** (`60 MB` for `B` VGA, `275 MB` for `H+` VGA, `841 MB` for `H+` 720p) with **zero memory copies** on wrap-around.
   - Frame-0 stream output matches single-image inference **bit-for-bit (`CosSim = 1.000000`, `AbsRel = 0.0000%`)**.
4. **Native 4K on an 8 GB Laptop GPU (Phase-Aliased DPT + Strip-Tiled TF32 Head)**:
   - Disjoint phase bump-allocation + strip-tiled non-overlapping `ConvTranspose2d` + halo-exact strip-tiled **TF32 Tensor Core `InverseDepthHead`** + single-pass `float4` `head.4` dot32 kernel cuts 4K peak decoder VRAM from `~5.4 GB` to `~2.2 GB` — running native **`3840×2160`** across `B` (`1.44s`), `L` (`3.84s`), and `H+` (`6.11s`) on 8 GB GDDR7 without spilling.
5. **Zero ViT Bias Overhead & Zero PyTorch Runtime**:
   - All ViT biases (`proj_b`, `fc1_b`, `fc2_b`) are fused into `LayerScale + LayerNorm` and `SwiGLU / GELU -> MXFP8`, eliminating `add_bias_rowwise` traffic completely.
   - Pure C++20/CUDA 20 shared library (`depthpro2_cuda.dll`) + `pip install -e .` Python wrapper depending only on `numpy` and `pillow`, with built-in Turbo depth colorizer and binary `.ply` 3D point-cloud export.

---

## Benchmarks (NVIDIA GeForce RTX 5060 Laptop GPU, Blackwell `sm_120a`, 26 SMs, 8 GB GDDR7)

### 1. Single-Image Full-Resolution Latency (`VGA → Native 4K`) & 8-Frame FP8 Ring KV Streaming

| Tier | MXFP8 Weights (+`focal`) | VGA (`640×480`) | 720p (`1280×720`) | 1080p (`1920×1080`) | 2.5K (`2560×1440`) | **Native 4K (`3840×2160`)** | FP8 Ring KV Stream (`VGA, w=8`) | FP8 Ring KV Stream (`720p, w=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DepthPro2-B`** (97M) | `150.6 MB` | **`19.7 ms` (50.7 FPS)** | `68.1 ms` (14.7 FPS) | `181.0 ms` (5.5 FPS) | `399.2 ms` (2.5 FPS) | **`1.44 s`** | **`24.6 ms` (40.6 FPS)** · `60 MB` | **`98.0 ms` (10.2 FPS)** · `184 MB` |
| **`DepthPro2-L`** (334M) | `403.5 MB` | **`52.7 ms` (19.0 FPS)** | `164.0 ms` (6.1 FPS) | `471.2 ms` (2.1 FPS) | `1.04 s` (1.0 FPS) | **`3.84 s`** | **`58.8 ms` (17.0 FPS)** · `160 MB` | **`254.3 ms` (3.9 FPS)** · `490 MB` |
| **`DepthPro2-H+`** (872M) | `933.9 MB` | **`72.9 ms` (13.7 FPS)** | `246.4 ms` (4.1 FPS) | `722.2 ms` (1.4 FPS) | `1.64 s` (0.6 FPS) | **`6.11 s`** | **`85.4 ms` (11.7 FPS)** · `275 MB` | **`387.2 ms` (2.6 FPS)** · `841 MB` |

### 2. Optimization Progression on `DepthPro2-H+` (`1024×576`, End-to-End with `focal`)

| Version | Encoder (`32L`) | Decoder + Head | Total | Speedup vs BF16 | CosSim vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BF16 Baseline (v1) | `186.1 ms` | `118.5 ms` | `327.7 ms` | `1.00&times;` | `1.000000` |
| MXFP8 ViT + BF16 Attn (v1) | `123.5 ms` | `123.2 ms` | `269.9 ms` | `1.21&times;` | `0.999974` |
| **MXFP8 + FP8 `s_vt` `m16n8k32` Attn + Fused Biases + TF32/dot32 Head (v3)** | **`82.5 ms`** (`2.26&times;`) | **`58.2 ms`** (`2.04&times;`) | **`158.9 ms`** | **`2.06&times;`** | **`0.999531`** |

---

## Pre-Quantized MXFP8 Checkpoints (Hugging Face)

Skip the `5.30 GB` upstream FP32 downloads and load pre-quantized Blackwell `sm_120a` MXFP8 `.safetensors` directly via zero-overhead DMA (**up to `7.1×` faster cold start**, **`CosSim = 1.000000`, `MaxAbsDiff = 0.00e+00`** bit-exact vs live quantization):

- **Hugging Face Repo**: [**`Friday937/DepthPro2-MXFP8-Blackwell`**](https://huggingface.co/Friday937/DepthPro2-MXFP8-Blackwell) *(Apple AMLR non-commercial research license)*

| Tier | Upstream FP32 | Pre-Quantized MXFP8 | Size Reduction | Cold Load (`FP32 → MXFP8`) | Parity vs Live MXFP8 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`H+`** (872M) | `3,488.5 MB` | **`932.4 MB`** | **3.74×** | `9.33 s → 1.31 s` (**7.1×**) | `CosSim = 1.000000` (`0.00e+00`) |
| **`L`** (326M) | `1,335.9 MB` | **`376.2 MB`** | **3.55×** | `3.60 s → 0.62 s` (**5.8×**) | `CosSim = 1.000000` (`0.00e+00`) |
| **`B`** (108M) | `386.1 MB` | **`111.0 MB`** | **3.48×** | `1.31 s → 0.23 s` (**5.8×**) | `CosSim = 1.000000` (`0.00e+00`) |
| **`focal`** (23.5M) | `93.8 MB` | **`46.9 MB`** (BF16) | **2.00×** | — | `f_px diff = 0.00e+00` |

```bash
huggingface-cli download Friday937/DepthPro2-MXFP8-Blackwell --local-dir ./DepthPro2-MXFP8
```

Or export your own pre-quantized MXFP8 `.safetensors` checkpoint from any upstream `DepthPro2` tier in one line:
```python
import depthpro2_cuda as dp2
dp2.export_mxfp8("/path/to/DepthPro2-H", "./DepthPro2-MXFP8/H")
```

---

## Quick Start

### 1. Build Native Library (`sm_120a`, CUDA 12.8+ / 13.x)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 2. Install Zero-PyTorch Python Package
```powershell
pip install --no-build-isolation -e .
```

### 3. Single-Image Metric Depth, 3D Point Cloud & Live Ring KV Streaming
```python
import depthpro2_cuda as dp2

# Loads official apple/DepthPro2-H (or B/L/S) + apple/DepthPro2-focal into Blackwell MXFP8
eng = dp2.DepthPro2Engine(
    "/path/to/DepthPro2-H",
    fov_dir="/path/to/DepthPro2-focal",
    use_mxfp8=True,
)

# 1. Single-image metric depth (blind focal estimation or explicit 35mm focal length)
res = eng.infer_image("photo.jpg")                       # auto focal length via DepthPro2-focal
res_120 = eng.infer_image("photo.jpg", focal_35mm=120.0) # or exact known focal length
dp2.colorize_inverse_depth(res.inverse_depth).save("depth_turbo.png")
dp2.save_point_cloud_ply("photo.jpg", res.depth, res.f_px, "scene.ply")

# 2. Real-time causal video streaming via FP8 Ring FIFO KV Cache (zero-copy circular buffer)
eng.stream_reset(height=480, width=640, window=8)
for frame_rgb_u8 in video_frames:
    r = eng.stream_step(frame_rgb_u8)
    # r.depth -> [480, 640] metric depth in meters!
```

---

## Related Blackwell (`sm_120`) Projects

- **[`blackwell-kernels`](https://github.com/mc070309/blackwell-kernels)** — Reusable C++20/CUDA 20 Blackwell `sm_120a` operator library (**NVFP4**, **OCP MXFP8**, W4A16/W8A16 GEMV, PTX Tensor Core BF16/FP8 FlashAttention, Register-Only FlashDecoding).
- **[`molmo3-cuda`](https://github.com/mc070309/molmo3-cuda)** — Zero-PyTorch Blackwell NVFP4 + MXFP8 engine for `allenai/Molmo3-8B` (5.48 GB VRAM, `182 ms` 5-crop TTFT, 3-level pointing + Laplacian mask diffusion + 3D perception).
- **[`lfm3-cuda`](https://github.com/mc070309/lfm3-cuda)** — Zero-PyTorch Blackwell MXFP8 Tri-Hybrid engine for `LiquidAI/LFM3-1.7B` (`26,051 tok/s` prefill, **2.16&times; vs `llama.cpp`**, `332 GB/s` GDDR7).
- **[`glm-ocr-cuda`](https://github.com/mc070309/glm-ocr-cuda)** — Zero-PyTorch Blackwell MXFP8 + Native Layer-16 MTP OCR engine (`829 tok/s`, **2.68&times; vs `llama.cpp` Q8_0**, `96.3%` GPU Active).
- **[`eg2-cuda`](https://github.com/mc070309/eg2-cuda)** — Zero-PyTorch Blackwell MXFP8 engine for EmbeddingGemma 2 (`123,642 tok/s`).

## Credits & License

- Engine source code is released under the **MIT License** — see [LICENSE](LICENSE).
- Model weights are by **Apple Machine Learning Research** ([`apple/DepthPro2`](https://huggingface.co/apple/DepthPro2), [`apple-aiml-research/ml-depth-pro-2`](https://github.com/apple-aiml-research/ml-depth-pro-2)) and remain subject to the Apple Machine Learning Research Model License.

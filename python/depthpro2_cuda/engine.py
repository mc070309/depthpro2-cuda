"""Zero-PyTorch ctypes wrapper for depthpro2_cuda.dll (Blackwell sm_120a MXFP8 + Ring KV Cache)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


class _DepthPro2StatsC(ctypes.Structure):
    _fields_ = [
        ("preprocess_ms", ctypes.c_double),
        ("encoder_ms", ctypes.c_double),
        ("decoder_ms", ctypes.c_double),
        ("fov_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("padded_h", ctypes.c_int32),
        ("padded_w", ctypes.c_int32),
        ("num_patches", ctypes.c_int32),
        ("f_px", ctypes.c_float),
    ]


@dataclass
class DepthResult:
    inverse_depth: np.ndarray            # [H, W] or [T, H, W] float32
    depth: Optional[np.ndarray]          # [H, W] or [T, H, W] float32 in meters
    f_px: float
    preprocess_ms: float
    encoder_ms: float
    decoder_ms: float
    fov_ms: float
    total_ms: float
    padded_hw: tuple[int, int]
    num_patches: int


def _load_dll() -> ctypes.CDLL:
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / "depthpro2_cuda.dll",
        Path(__file__).resolve().parent / "depthpro2_cuda.dll",
    ]
    cuda_bin = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2")
    for p in (Path(cuda_bin) / "bin", Path(cuda_bin) / "bin" / "x64"):
        if p.exists():
            os.add_dll_directory(str(p))
    for cand in candidates:
        if cand.exists():
            os.add_dll_directory(str(cand.parent))
            lib = ctypes.CDLL(str(cand))
            _bind_api(lib)
            return lib
    raise FileNotFoundError(f"depthpro2_cuda.dll not found in {[str(c) for c in candidates]}")


def _bind_api(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    stp = ctypes.POINTER(_DepthPro2StatsC)

    lib.depthpro2_create.argtypes = [cp, cp, i32]
    lib.depthpro2_create.restype = vp
    lib.depthpro2_destroy.argtypes = [vp]
    lib.depthpro2_destroy.restype = None
    lib.depthpro2_last_error.argtypes = []
    lib.depthpro2_last_error.restype = cp
    lib.depthpro2_weights_vram_mb.argtypes = [vp]
    lib.depthpro2_weights_vram_mb.restype = ctypes.c_double
    lib.depthpro2_kv_cache_vram_mb.argtypes = [vp]
    lib.depthpro2_kv_cache_vram_mb.restype = ctypes.c_double

    lib.depthpro2_estimate_fov.argtypes = [vp, u8p, i32, i32, f32p, f32p, f32p]
    lib.depthpro2_estimate_fov.restype = i32
    lib.depthpro2_infer_image.argtypes = [vp, u8p, i32, i32, f32, f32p, f32p, stp]
    lib.depthpro2_infer_image.restype = i32
    lib.depthpro2_infer_clip.argtypes = [vp, u8p, i32, i32, i32, f32, f32p, f32p, stp]
    lib.depthpro2_infer_clip.restype = i32
    lib.depthpro2_stream_reset.argtypes = [vp, i32, i32, i32]
    lib.depthpro2_stream_reset.restype = i32
    lib.depthpro2_stream_step.argtypes = [vp, u8p, f32, f32p, f32p, stp]
    lib.depthpro2_stream_step.restype = i32
    lib.depthpro2_export_mxfp8.argtypes = [cp, cp]
    lib.depthpro2_export_mxfp8.restype = i32


def _as_rgb_u8(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        img = Image.open(image).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
    elif isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 (H, W, 3), got {arr.shape}")
    return np.ascontiguousarray(arr)


def focal_mm_to_px(focal_35mm_equiv: float, width: int, height: int) -> float:
    """Convert 35mm equivalent focal length (mm) to pixel focal length (36x24mm full-frame sensor)."""
    return float(focal_35mm_equiv) * max(width, height) / 36.0


def export_mxfp8(src_dir: str | Path, dst_dir: str | Path) -> None:
    """Export pre-quantized Blackwell MXFP8 safetensors checkpoint (S/B/L/H+ -> MXFP8+BF16+FP32, focal -> BF16)."""
    lib = _load_dll()
    rc = lib.depthpro2_export_mxfp8(str(src_dir).encode("utf-8"), str(dst_dir).encode("utf-8"))
    if rc != 0:
        err = lib.depthpro2_last_error()
        raise RuntimeError(err.decode("utf-8") if err else "depthpro2_export_mxfp8 failed")


class DepthPro2Engine:
    def __init__(
        self,
        model_dir: str | Path,
        fov_dir: Optional[str | Path] = None,
        use_mxfp8: bool = True,
    ) -> None:
        self._lib = _load_dll()
        self._h = self._lib.depthpro2_create(
            str(model_dir).encode("utf-8"),
            str(fov_dir).encode("utf-8") if fov_dir is not None else None,
            1 if use_mxfp8 else 0,
        )
        if not self._h:
            err = self._lib.depthpro2_last_error()
            raise RuntimeError(err.decode("utf-8") if err else "depthpro2_create failed")
        self._stream_hw: Optional[tuple[int, int]] = None

    def __del__(self) -> None:
        if getattr(self, "_h", None):
            self._lib.depthpro2_destroy(self._h)
            self._h = None

    @property
    def weights_vram_mb(self) -> float:
        return float(self._lib.depthpro2_weights_vram_mb(self._h))

    @property
    def kv_cache_vram_mb(self) -> float:
        return float(self._lib.depthpro2_kv_cache_vram_mb(self._h))

    def estimate_fov(self, image: str | Path | Image.Image | np.ndarray) -> tuple[float, float, float]:
        rgb = _as_rgb_u8(image)
        h, w, _ = rgb.shape
        hf, vf, fp = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        rc = self._lib.depthpro2_estimate_fov(
            self._h, rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), h, w,
            ctypes.byref(hf), ctypes.byref(vf), ctypes.byref(fp),
        )
        if rc != 0:
            raise RuntimeError(self._lib.depthpro2_last_error().decode("utf-8"))
        return float(hf.value), float(vf.value), float(fp.value)

    def infer_image(
        self,
        image: str | Path | Image.Image | np.ndarray,
        f_px: Optional[float] = None,
        focal_35mm: Optional[float] = None,
    ) -> DepthResult:
        rgb = _as_rgb_u8(image)
        h, w, _ = rgb.shape
        if f_px is None and focal_35mm is not None:
            f_px = focal_mm_to_px(focal_35mm, w, h)
        inv = np.empty((h, w), dtype=np.float32)
        dep = np.empty((h, w), dtype=np.float32)
        st = _DepthPro2StatsC()
        rc = self._lib.depthpro2_infer_image(
            self._h,
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h, w,
            float(f_px) if f_px is not None else 0.0,
            inv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(self._lib.depthpro2_last_error().decode("utf-8"))
        return DepthResult(
            inverse_depth=inv,
            depth=dep if st.f_px > 0.0 else None,
            f_px=float(st.f_px),
            preprocess_ms=float(st.preprocess_ms),
            encoder_ms=float(st.encoder_ms),
            decoder_ms=float(st.decoder_ms),
            fov_ms=float(st.fov_ms),
            total_ms=float(st.total_ms),
            padded_hw=(int(st.padded_h), int(st.padded_w)),
            num_patches=int(st.num_patches),
        )

    def infer_clip(
        self,
        frames: np.ndarray,
        f_px: Optional[float] = None,
        focal_35mm: Optional[float] = None,
    ) -> DepthResult:
        arr = np.ascontiguousarray(frames, dtype=np.uint8)
        if arr.ndim != 4 or arr.shape[3] != 3:
            raise ValueError(f"Expected (T, H, W, 3) uint8 clip, got {arr.shape}")
        t, h, w, _ = arr.shape
        if f_px is None and focal_35mm is not None:
            f_px = focal_mm_to_px(focal_35mm, w, h)
        inv = np.empty((t, h, w), dtype=np.float32)
        dep = np.empty((t, h, w), dtype=np.float32)
        st = _DepthPro2StatsC()
        rc = self._lib.depthpro2_infer_clip(
            self._h,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            t, h, w,
            float(f_px) if f_px is not None else 0.0,
            inv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(self._lib.depthpro2_last_error().decode("utf-8"))
        return DepthResult(
            inverse_depth=inv,
            depth=dep if st.f_px > 0.0 else None,
            f_px=float(st.f_px),
            preprocess_ms=float(st.preprocess_ms),
            encoder_ms=float(st.encoder_ms),
            decoder_ms=float(st.decoder_ms),
            fov_ms=float(st.fov_ms),
            total_ms=float(st.total_ms),
            padded_hw=(int(st.padded_h), int(st.padded_w)),
            num_patches=int(st.num_patches),
        )

    def stream_reset(self, height: int, width: int, window: int = 16) -> None:
        rc = self._lib.depthpro2_stream_reset(self._h, int(height), int(width), int(window))
        if rc != 0:
            raise RuntimeError(self._lib.depthpro2_last_error().decode("utf-8"))
        self._stream_hw = (int(height), int(width))

    def stream_step(
        self,
        frame: str | Path | Image.Image | np.ndarray,
        f_px: Optional[float] = None,
    ) -> DepthResult:
        rgb = _as_rgb_u8(frame)
        h, w, _ = rgb.shape
        if self._stream_hw != (h, w):
            raise RuntimeError(f"Frame shape {(h, w)} != stream_reset shape {self._stream_hw}")
        inv = np.empty((h, w), dtype=np.float32)
        dep = np.empty((h, w), dtype=np.float32)
        st = _DepthPro2StatsC()
        rc = self._lib.depthpro2_stream_step(
            self._h,
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            float(f_px) if f_px is not None else 0.0,
            inv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(self._lib.depthpro2_last_error().decode("utf-8"))
        return DepthResult(
            inverse_depth=inv,
            depth=dep if st.f_px > 0.0 else None,
            f_px=float(st.f_px),
            preprocess_ms=float(st.preprocess_ms),
            encoder_ms=float(st.encoder_ms),
            decoder_ms=float(st.decoder_ms),
            fov_ms=float(st.fov_ms),
            total_ms=float(st.total_ms),
            padded_hw=(int(st.padded_h), int(st.padded_w)),
            num_patches=int(st.num_patches),
        )


def colorize_inverse_depth(inv_depth: np.ndarray, p_low: float = 1.0, p_high: float = 99.5) -> Image.Image:
    """Fast Turbo-like perceptual colormap (zero matplotlib dependency)."""
    d = np.nan_to_num(inv_depth, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(d, p_low))
    hi = float(np.percentile(d, p_high))
    t = np.clip((d - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    # Google Turbo polynomial approximation
    r = np.clip(0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))), 0.0, 1.0)
    g = np.clip(0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604)))), 0.0, 1.0)
    b = np.clip(0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")


def save_point_cloud_ply(
    image: str | Path | Image.Image | np.ndarray,
    depth_m: np.ndarray,
    f_px: float,
    out_ply: str | Path,
    max_depth_m: float = 80.0,
    stride: int = 2,
) -> int:
    """Export metric 3D colored point cloud (.ply) using pinhole unprojection."""
    rgb = _as_rgb_u8(image)[::stride, ::stride]
    z = depth_m[::stride, ::stride]
    h_orig, w_orig = depth_m.shape
    ys, xs = np.mgrid[0:h_orig:stride, 0:w_orig:stride].astype(np.float32)
    valid = np.isfinite(z) & (z > 0.05) & (z < max_depth_m)
    zv = z[valid]
    xv = (xs[valid] - 0.5 * w_orig) * zv / f_px
    yv = (ys[valid] - 0.5 * h_orig) * zv / f_px
    cv = rgb[valid]
    n = int(zv.size)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xv, -yv, -zv
    rec["r"], rec["g"], rec["b"] = cv[:, 0], cv[:, 1], cv[:, 2]
    with open(out_ply, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
    return n

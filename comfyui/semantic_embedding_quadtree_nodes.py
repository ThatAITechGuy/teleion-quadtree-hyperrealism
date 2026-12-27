#!/usr/bin/env python3
"""
Teleion Semantic Embedding, Material, Relighting & Cinema Finishing — ComfyUI Pack
==================================================================================
Production ComfyUI custom nodes runnable completely model-free in pure Python
stdlib for deterministic double-run SHA-256 verification and seamless integration
with the Teleion Adaptive Quadtree + Optics MTF + Cinema Finishing stack:

  1. SemanticEmbeddingRegionSelector
       Computes a continuous cosine-similarity semantic embedding soft matte
       over 6D perceptual-geometric features + exact He et al. edge-guided
       luminance filtering (snaps smoothly to real contours without aliasing).
  2. OKLabLumaLockedRecolorAndMaterialSwap
       Performs Björn Ottosson OKLab perceptual chroma recoloring with strict
       lightness (L) locking + zero-mean band-limited micro-fabric/material
       texture synthesis strictly isolated inside the continuous soft matte.
  3. ICLightHarmonicRelighter
       Harmonizes subject or swapped-garment linear irradiance against a
       configurable studio key + grazing Fresnel rim + ambient/environment
       spherical-harmonic light vector while preserving underlying albedo.
  4. OpticsGatedRCASCinemaFinisher
       Applies the verified post-tree Cinema Finishing stack: Optics-Gated RCAS
       (DoF Circle-of-Confusion + SNR noise-floor gated), 5-tap YCbCr Chroma
       Lock, 35mm linear optical specular halation, 2x2 Null-Space Exposure
       Lock, R2 midtone micro-dither, and optional ACES Filmic ODT.

Follows exact ComfyUI v0.4 node conventions:
  INPUT_TYPES, RETURN_TYPES, RETURN_NAMES, FUNCTION, CATEGORY,
  NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS.

Pure Python stdlib (zero mandatory external dependencies, zero hardcoded paths).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from core.quadtree_core import (
        StudioReferencePlate,
        aces_filmic,
        compute_luminance,
        generate_studio_reference_plate,
        linear_to_srgb,
    )
    from frontier.physical_optics_mtf_quadtree import compute_optical_blur_map
    from frontier.post_tree_cinema_finishing import (
        _box_blur_rgb,
        _rgb_to_ycbcr,
        _ycbcr_to_rgb,
        apply_optics_gated_rcas,
    )
except ImportError:
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from core.quadtree_core import (
        StudioReferencePlate,
        aces_filmic,
        compute_luminance,
        generate_studio_reference_plate,
        linear_to_srgb,
    )
    from frontier.physical_optics_mtf_quadtree import compute_optical_blur_map
    from frontier.post_tree_cinema_finishing import (
        _box_blur_rgb,
        _rgb_to_ycbcr,
        _ycbcr_to_rgb,
        apply_optics_gated_rcas,
    )


RGB = Tuple[float, float, float]


# ==============================================================================
# Shared Tensor / Color-Space / Signal-Processing Utilities (Pure Python)
# ==============================================================================

def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _srgb_to_linear(v: float) -> float:
    v = _clamp01(v)
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _cbrt(x: float) -> float:
    return math.copysign(abs(x) ** (1.0 / 3.0), x) if x != 0.0 else 0.0


def _srgb_to_oklab(r: float, g: float, b: float) -> Tuple[float, float, float]:
    """Exact Björn Ottosson sRGB -> linear -> OKLab conversion."""
    lr = _srgb_to_linear(r)
    lg = _srgb_to_linear(g)
    lb = _srgb_to_linear(b)

    l_ = _cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb)
    m_ = _cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb)
    s_ = _cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, a, b_ok


def _oklab_to_srgb_gamut_safe(L: float, a: float, b_ok: float) -> RGB:
    """Convert OKLab -> linear sRGB -> sRGB with hue-preserving soft chroma scaling."""
    L = _clamp01(L)

    def _raw_linear(ca: float, cb: float) -> Tuple[float, float, float]:
        l_ = L + 0.3963377774 * ca + 0.2158037573 * cb
        m_ = L - 0.1055613458 * ca - 0.0638541728 * cb
        s_ = L - 0.0894841775 * ca - 1.2914855480 * cb
        l3 = l_ * l_ * l_
        m3 = m_ * m_ * m_
        s3 = s_ * s_ * s_
        lr = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
        lg = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
        lb = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
        return lr, lg, lb

    lr, lg, lb = _raw_linear(a, b_ok)
    if lr < 0.0 or lg < 0.0 or lb < 0.0 or lr > 1.0 or lg > 1.0 or lb > 1.0:
        # 5-step binary chroma attenuation preserves exact OKLab hue and lightness L
        lo, hi = 0.0, 1.0
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            tr, tg, tb = _raw_linear(a * mid, b_ok * mid)
            if 0.0 <= tr <= 1.0 and 0.0 <= tg <= 1.0 and 0.0 <= tb <= 1.0:
                lo = mid
            else:
                hi = mid
        lr, lg, lb = _raw_linear(a * lo, b_ok * lo)

    return (
        _clamp01(linear_to_srgb(lr)),
        _clamp01(linear_to_srgb(lg)),
        _clamp01(linear_to_srgb(lb)),
    )


def _to_python_data(obj: Any) -> Any:
    """Convert optional NumPy/PyTorch tensor-like objects to nested Python lists."""
    if hasattr(obj, "detach") and callable(obj.detach):
        obj = obj.detach()
    if hasattr(obj, "cpu") and callable(obj.cpu):
        obj = obj.cpu()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    return obj


def _extract_rgb_grid(image: Any) -> Tuple[List[List[RGB]], bool]:
    """Accept ComfyUI batched IMAGE [B, H, W, C], unbatched [H, W, C], or StudioReferencePlate."""
    if isinstance(image, StudioReferencePlate):
        return image.rgb, False

    raw = _to_python_data(image)
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("Expected non-empty ComfyUI IMAGE [B, H, W, C] or [H, W, C]")

    first = raw[0]
    was_batched = (
        isinstance(first, (list, tuple))
        and len(first) > 0
        and isinstance(first[0], (list, tuple))
        and len(first[0]) > 0
        and isinstance(first[0][0], (list, tuple))
    )
    frame = raw[0] if was_batched else raw
    grid: List[List[RGB]] = []
    for row in frame:
        grid.append(
            [(_clamp01(float(px[0])), _clamp01(float(px[1])), _clamp01(float(px[2]))) for px in row]
        )
    return grid, was_batched


def _wrap_rgb_grid(grid: List[List[RGB]], batched: bool = True) -> Any:
    """Wrap H x W x 3 tuple grid into deterministic ComfyUI IMAGE [1, H, W, 3] list."""
    frame = [[[round(px[0], 6), round(px[1], 6), round(px[2], 6)] for px in row] for row in grid]
    return [frame] if batched else frame


def _extract_mask_grid(mask: Any, h: int, w: int) -> Optional[List[List[float]]]:
    """Extract 2D [H, W] float grid from a ComfyUI MASK [B, H, W] or [H, W]."""
    if mask is None:
        return None
    raw = _to_python_data(mask)
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        return None
    first = raw[0]
    if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (list, tuple)):
        frame = raw[0]
    else:
        frame = raw
    out = [[0.0] * w for _ in range(h)]
    for y in range(min(h, len(frame))):
        row = frame[y]
        for x in range(min(w, len(row))):
            out[y][x] = _clamp01(float(row[x]))
    return out


def _wrap_mask_grid(grid: List[List[float]], batched: bool = True) -> Any:
    """Wrap H x W scalar matte into deterministic ComfyUI MASK [1, H, W]."""
    frame = [[round(_clamp01(v), 6) for v in row] for row in grid]
    return [frame] if batched else frame


def _box_mean_scalar(grid: List[List[float]], radius: int) -> List[List[float]]:
    """O(H*W) separable box filter using prefix sums for fast edge-guided matte refinement."""
    h = len(grid)
    w = len(grid[0])
    if radius <= 0:
        return [list(row) for row in grid]

    # Horizontal pass
    horiz = [[0.0] * w for _ in range(h)]
    for y in range(h):
        row = grid[y]
        ps = [0.0] * (w + 1)
        acc = 0.0
        for x in range(w):
            acc += row[x]
            ps[x + 1] = acc
        hrow = horiz[y]
        for x in range(w):
            x0 = max(0, x - radius)
            x1 = min(w - 1, x + radius)
            hrow[x] = (ps[x1 + 1] - ps[x0]) / float(x1 - x0 + 1)

    # Vertical pass
    out = [[0.0] * w for _ in range(h)]
    for x in range(w):
        ps = [0.0] * (h + 1)
        acc = 0.0
        for y in range(h):
            acc += horiz[y][x]
            ps[y + 1] = acc
        for y in range(h):
            y0 = max(0, y - radius)
            y1 = min(h - 1, y + radius)
            out[y][x] = (ps[y1 + 1] - ps[y0]) / float(y1 - y0 + 1)
    return out


def _guided_filter_scalar(
    guide: List[List[float]],
    src: List[List[float]],
    radius: int = 3,
    eps: float = 0.008,
) -> List[List[float]]:
    """
    Exact He et al. (ECCV 2010) O(N) Guided Image Filter.
    Snaps a coarse semantic probability matte cleanly onto crisp image contours
    while keeping smooth continuous transitions (zero staircasing!).
    """
    h, w = len(guide), len(guide[0])
    mean_i = _box_mean_scalar(guide, radius)
    mean_p = _box_mean_scalar(src, radius)

    ii = [[guide[y][x] * guide[y][x] for x in range(w)] for y in range(h)]
    ip = [[guide[y][x] * src[y][x] for x in range(w)] for y in range(h)]
    corr_i = _box_mean_scalar(ii, radius)
    corr_ip = _box_mean_scalar(ip, radius)

    a_grid = [[0.0] * w for _ in range(h)]
    b_grid = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            mi = mean_i[y][x]
            mp = mean_p[y][x]
            var_i = max(0.0, corr_i[y][x] - mi * mi)
            cov_ip = corr_ip[y][x] - mi * mp
            a = cov_ip / (var_i + eps)
            a_grid[y][x] = a
            b_grid[y][x] = mp - a * mi

    mean_a = _box_mean_scalar(a_grid, radius)
    mean_b = _box_mean_scalar(b_grid, radius)

    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            out[y][x] = _clamp01(mean_a[y][x] * guide[y][x] + mean_b[y][x])
    return out


def _normalize_vec(vec: Sequence[float]) -> Tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm < 1e-9:
        return tuple(0.0 for _ in vec)
    inv = 1.0 / norm
    return tuple(v * inv for v in vec)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# Centered semantic 6D region prototypes (zero-mean LayerNorm-style embedding space):
# [L_oklab - 0.50, a_oklab * 4.0, b_oklab * 4.0, grad_energy - 0.22, center_prior - 0.45, chroma_mag * 4.0 - 0.15]
_REGION_PROTOTYPES: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "garment_weave": (-0.12, 0.08, -0.10, 0.42, 0.25, 0.14),
    "titanium_hero": (0.14, -0.02, -0.04, 0.24, 0.45, -0.04),
    "glass_lens": (0.18, -0.14, -0.22, 0.30, 0.28, 0.24),
    "skin_portrait": (0.20, 0.24, 0.24, 0.06, 0.38, 0.22),
    "backdrop_cyclorama": (-0.22, -0.04, -0.08, -0.20, -0.35, -0.06),
    "custom_chroma": (0.00, 0.00, 0.00, 0.12, 0.15, 0.10),
}


# ==============================================================================
# ComfyUI Custom Node 1: SemanticEmbeddingRegionSelector
# ==============================================================================

class SemanticEmbeddingRegionSelector:
    """
    Computes a continuous cosine-similarity embedding soft matte from a 6D
    perceptual-geometric pixel embedding field, fuses optional open-vocabulary
    external masks (Florence-2 / SAM 2.1 / CLIPSeg / BiRefNet / FASHN Parser),
    and refines boundaries using an exact O(N) edge-guided luminance filter.
    """

    REGION_PRESETS = list(_REGION_PROTOTYPES.keys())

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "target_region": (cls.REGION_PRESETS, {"default": "garment_weave"}),
                "similarity_threshold": ("FLOAT", {"default": 0.28, "min": -0.50, "max": 0.95, "step": 0.02}),
                "temperature": ("FLOAT", {"default": 0.12, "min": 0.01, "max": 0.50, "step": 0.01}),
                "guided_radius": ("INT", {"default": 3, "min": 0, "max": 12, "step": 1}),
                "guided_eps": ("FLOAT", {"default": 0.008, "min": 0.0005, "max": 0.20, "step": 0.001}),
                "feather_passes": ("INT", {"default": 1, "min": 0, "max": 6, "step": 1}),
            },
            "optional": {
                "external_mask": ("MASK",),
                "quadtree_plan": ("QUADTREE_PLAN",),
                "custom_proto_r": ("FLOAT", {"default": 0.42, "min": 0.0, "max": 1.0, "step": 0.01}),
                "custom_proto_g": ("FLOAT", {"default": 0.48, "min": 0.0, "max": 1.0, "step": 0.01}),
                "custom_proto_b": ("FLOAT", {"default": 0.56, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("soft_matte", "matte_overlay", "coverage_ratio", "embedding_metrics_json")
    FUNCTION = "select_region"
    CATEGORY = "Teleion/SemanticEcosystem"

    def select_region(
        self,
        image: Any,
        target_region: str = "garment_weave",
        similarity_threshold: float = 0.28,
        temperature: float = 0.12,
        guided_radius: int = 3,
        guided_eps: float = 0.008,
        feather_passes: int = 1,
        external_mask: Any = None,
        quadtree_plan: Optional[Dict[str, Any]] = None,
        custom_proto_r: float = 0.42,
        custom_proto_g: float = 0.48,
        custom_proto_b: float = 0.56,
    ) -> Tuple[Any, Any, float, str]:
        rgb, was_batched = _extract_rgb_grid(image)
        h, w = len(rgb), len(rgb[0])
        lum = compute_luminance(rgb)
        ext = _extract_mask_grid(external_mask, h, w)

        # Build centered prototype embedding vector on unit hypersphere S^5
        if target_region == "custom_chroma":
            pL, pa, pb = _srgb_to_oklab(custom_proto_r, custom_proto_g, custom_proto_b)
            chroma = math.hypot(pa, pb)
            proto = _normalize_vec((pL - 0.50, pa * 4.0, pb * 4.0, 0.15, 0.20, chroma * 4.0 - 0.15))
        else:
            raw_proto = _REGION_PROTOTYPES.get(target_region, _REGION_PROTOTYPES["garment_weave"])
            proto = _normalize_vec(raw_proto)

        # Optional spatial focus bias from QUADTREE_PLAN when wired in ComfyUI
        fx, fy = 0.50, 0.55
        if isinstance(quadtree_plan, dict) and "focus_xy" in quadtree_plan:
            fxy = quadtree_plan["focus_xy"]
            if isinstance(fxy, (list, tuple)) and len(fxy) == 2:
                fx, fy = float(fxy[0]), float(fxy[1])

        raw_matte = [[0.0] * w for _ in range(h)]
        sim_sum = 0.0
        sim_max = -1.0
        inv_temp = 1.0 / max(1e-4, temperature)

        for y in range(h):
            yu, yd = max(0, y - 1), min(h - 1, y + 1)
            vn = (y + 0.5) / h
            for x in range(w):
                xl, xr = max(0, x - 1), min(w - 1, x + 1)
                un = (x + 0.5) / w

                r, g, b = rgb[y][x]
                L, a, b_ok = _srgb_to_oklab(r, g, b)
                gx = lum[y][xr] - lum[y][xl]
                gy = lum[yd][x] - lum[yu][x]
                grad_e = min(1.0, math.hypot(gx, gy) * 4.5)
                spatial_prior = math.exp(-((un - fx) ** 2 + (vn - fy) ** 2) / 0.22)
                chroma_mag = math.hypot(a, b_ok)

                feat = _normalize_vec(
                    (L - 0.50, a * 4.0, b_ok * 4.0, grad_e - 0.22, spatial_prior - 0.45, chroma_mag * 4.0 - 0.15)
                )
                cos_sim = _dot(feat, proto)
                sim_sum += cos_sim
                if cos_sim > sim_max:
                    sim_max = cos_sim

                # Smooth continuous logistic probability from cosine similarity
                logit = max(-24.0, min(24.0, (cos_sim - similarity_threshold) * inv_temp))
                prob = 1.0 / (1.0 + math.exp(-logit))

                if ext is not None:
                    # Fuse external open-vocab mask (Florence-2/SAM2/BiRefNet) with embedding matte
                    prob = _clamp01(0.65 * ext[y][x] + 0.35 * prob)
                raw_matte[y][x] = prob

        # Edge-guided refinement snaps soft matte to exact luminance edges without hard aliasing
        refined = _guided_filter_scalar(lum, raw_matte, radius=guided_radius, eps=guided_eps)
        for _ in range(max(0, feather_passes)):
            refined = _box_mean_scalar(refined, radius=1)
        # Clean dead-band clamp removes tiny numerical dust (<0.012) outside foreground
        for y in range(h):
            for x in range(w):
                v = refined[y][x]
                if v < 0.012:
                    refined[y][x] = 0.0
                elif v > 0.988:
                    refined[y][x] = 1.0

        # Build cyan-magenta diagnostic preview overlay and summary metrics
        overlay: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
        cov_sum = 0.0
        soft_band_cnt = 0
        for y in range(h):
            for x in range(w):
                m = refined[y][x]
                cov_sum += m
                if 0.05 < m < 0.95:
                    soft_band_cnt += 1
                c = rgb[y][x]
                tint = (0.12, 0.88, 0.82)
                alpha = 0.42 * m
                inv_a = 1.0 - alpha
                overlay[y][x] = (
                    _clamp01(c[0] * inv_a + tint[0] * alpha),
                    _clamp01(c[1] * inv_a + tint[1] * alpha),
                    _clamp01(c[2] * inv_a + tint[2] * alpha),
                )

        total_px = float(max(1, h * w))
        coverage_ratio = cov_sum / total_px
        metrics = {
            "target_region": target_region,
            "mean_cosine_similarity": round(sim_sum / total_px, 5),
            "max_cosine_similarity": round(sim_max, 5),
            "coverage_ratio": round(coverage_ratio, 5),
            "soft_transition_band_pct": round((soft_band_cnt / total_px) * 100.0, 3),
            "guided_radius": guided_radius,
            "guided_eps": guided_eps,
            "used_external_mask": ext is not None,
        }
        return (
            _wrap_mask_grid(refined, batched=was_batched),
            _wrap_rgb_grid(overlay, batched=was_batched),
            round(coverage_ratio, 5),
            json.dumps(metrics, sort_keys=True),
        )


# ==============================================================================
# ComfyUI Custom Node 2: OKLabLumaLockedRecolorAndMaterialSwap
# ==============================================================================

def _procedural_band_limited_material(
    material_preset: str,
    x: int,
    y: int,
    scale: float,
) -> float:
    """
    Zero-mean band-limited micro-texture displacement in [-1, +1] avoiding
    Nyquist aliasing and keeping DC reflectance strictly unchanged.
    """
    s = max(0.25, scale)
    u = x * s
    v = y * s
    if material_preset == "none":
        return 0.0
    if material_preset == "twill_weave":
        # 2x2 diagonal cotton/denim twill + subtle cross-warp modulation
        diag = math.sin((u + v) * 1.15)
        warp = math.sin(u * 1.55) * math.cos(v * 0.78)
        return 0.62 * diag + 0.38 * warp
    if material_preset == "herringbone_wool":
        chevron = math.sin((u + (v if (int(u / 3.0) % 2 == 0) else -v)) * 1.10)
        nap = math.cos(v * 1.40) * 0.35
        return 0.68 * chevron + 0.32 * nap
    if material_preset == "silk_satin":
        sheen = math.sin(u * 0.52 + math.sin(v * 0.34) * 1.2)
        micro = math.cos(v * 1.35) * 0.25
        return 0.75 * sheen + 0.25 * micro
    if material_preset == "brushed_metal":
        aniso = math.sin(v * 1.45 + math.sin(u * 0.18) * 0.6)
        fine = math.sin(v * 2.20 + u * 0.12) * 0.35
        return 0.70 * aniso + 0.30 * fine
    if material_preset == "linen_slub":
        slub_x = math.sin(u * 1.28) * (0.65 + 0.35 * math.cos(v * 0.31))
        slub_y = math.sin(v * 1.22) * (0.65 + 0.35 * math.cos(u * 0.29))
        return 0.50 * (slub_x + slub_y)
    if material_preset == "micro_grain_leather":
        p1 = math.sin(u * 0.95 + v * 0.62)
        p2 = math.sin(u * 0.58 - v * 1.04)
        return 0.55 * (p1 * p2) + 0.45 * math.cos((u - v) * 0.82)
    return 0.0


class OKLabLumaLockedRecolorAndMaterialSwap:
    """
    Recolors a target region strictly in perceptual OKLab (a, b) chrominance
    space while locking perceptual lightness (L) to preserve natural folds,
    shading, ambient occlusion, and catchlights, then injects zero-mean
    band-limited fabric/material micro-texture strictly inside the soft matte.
    """

    MATERIAL_PRESETS = [
        "twill_weave",
        "herringbone_wool",
        "silk_satin",
        "brushed_metal",
        "linen_slub",
        "micro_grain_leather",
        "none",
    ]

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "soft_matte": ("MASK",),
                "target_hue_deg": ("FLOAT", {"default": 28.0, "min": 0.0, "max": 360.0, "step": 1.0}),
                "target_chroma": ("FLOAT", {"default": 0.11, "min": 0.0, "max": 0.28, "step": 0.005}),
                "recolor_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.02}),
                "luma_lock_strength": ("FLOAT", {"default": 0.96, "min": 0.0, "max": 1.0, "step": 0.01}),
                "material_preset": (cls.MATERIAL_PRESETS, {"default": "twill_weave"}),
                "material_scale": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05}),
                "material_strength": ("FLOAT", {"default": 0.045, "min": 0.0, "max": 0.25, "step": 0.005}),
            },
            "optional": {
                "reference_swatch": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("recolored_image", "luma_drift", "outside_leakage", "material_metrics_json")
    FUNCTION = "recolor_and_swap_material"
    CATEGORY = "Teleion/SemanticEcosystem"

    def recolor_and_swap_material(
        self,
        image: Any,
        soft_matte: Any,
        target_hue_deg: float = 28.0,
        target_chroma: float = 0.11,
        recolor_strength: float = 0.85,
        luma_lock_strength: float = 0.96,
        material_preset: str = "twill_weave",
        material_scale: float = 1.0,
        material_strength: float = 0.045,
        reference_swatch: Any = None,
    ) -> Tuple[Any, float, float, str]:
        rgb, was_batched = _extract_rgb_grid(image)
        h, w = len(rgb), len(rgb[0])
        matte = _extract_mask_grid(soft_matte, h, w)
        if matte is None:
            matte = [[1.0] * w for _ in range(h)]

        # Derive target OKLab (L_ref, a_tgt, b_tgt) either from swatch or hue+chroma
        if reference_swatch is not None:
            sw_rgb, _ = _extract_rgb_grid(reference_swatch)
            sh, sw = len(sw_rgb), len(sw_rgb[0])
            sL = sa = sb = 0.0
            scnt = float(max(1, sh * sw))
            for sy in range(sh):
                for sx in range(sw):
                    l_s, a_s, b_s = _srgb_to_oklab(*sw_rgb[sy][sx])
                    sL += l_s
                    sa += a_s
                    sb += b_s
            L_ref, a_tgt, b_tgt = sL / scnt, sa / scnt, sb / scnt
        else:
            rad = math.radians(target_hue_deg)
            L_ref = 0.58
            a_tgt = target_chroma * math.cos(rad)
            b_tgt = target_chroma * math.sin(rad)

        # Compute raw zero-mean texture field strictly inside weighted mask
        tex_raw = [[0.0] * w for _ in range(h)]
        tex_w_sum = 0.0
        tex_val_sum = 0.0
        for y in range(h):
            for x in range(w):
                m = matte[y][x]
                if m > 1e-4:
                    tv = _procedural_band_limited_material(material_preset, x, y, material_scale)
                    tex_raw[y][x] = tv
                    tex_w_sum += m
                    tex_val_sum += tv * m
        tex_dc = tex_val_sum / max(1e-6, tex_w_sum)

        out: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
        luma_drift_sum = 0.0
        inside_cnt = 0.0
        outside_leak_sum = 0.0
        outside_cnt = 0.0
        chroma_shift_sum = 0.0
        hf_energy_sum = 0.0

        for y in range(h):
            for x in range(w):
                orig = rgb[y][x]
                m = matte[y][x]
                if m <= 1e-5:
                    out[y][x] = orig
                    outside_cnt += 1.0
                    continue

                L_in, a_in, b_in = _srgb_to_oklab(*orig)
                w_col = _clamp01(m * recolor_strength)

                # Strict OKLab perceptual luma-lock preserves shading/folds/speculars
                L_unlocked = L_in * (1.0 - w_col) + L_ref * w_col
                L_base = L_in * luma_lock_strength + L_unlocked * (1.0 - luma_lock_strength)

                # Midtone-gated zero-mean band-limited material micro-relief
                midtone_env = 4.0 * L_in * (1.0 - L_in)
                delta_tex = (tex_raw[y][x] - tex_dc) * material_strength * m * midtone_env
                L_new = _clamp01(L_base + delta_tex)

                # Preserve highlight desaturation roll-off (speculars stay neutral white)
                spec_desat = max(0.0, min(1.0, (0.94 - L_in) / 0.22))
                eff_w = w_col * (0.25 + 0.75 * spec_desat)
                a_new = a_in * (1.0 - eff_w) + a_tgt * eff_w
                b_new = b_in * (1.0 - eff_w) + b_tgt * eff_w

                px_new = _oklab_to_srgb_gamut_safe(L_new, a_new, b_new)
                out[y][x] = px_new

                L_out, a_out, b_out = _srgb_to_oklab(*px_new)
                if m >= 0.50:
                    luma_drift_sum += abs(L_out - L_in)
                    chroma_shift_sum += math.hypot(a_out - a_in, b_out - b_in)
                    hf_energy_sum += abs(delta_tex)
                    inside_cnt += 1.0
                elif m < 0.02:
                    outside_leak_sum += (
                        abs(px_new[0] - orig[0])
                        + abs(px_new[1] - orig[1])
                        + abs(px_new[2] - orig[2])
                    ) / 3.0
                    outside_cnt += 1.0

        mean_luma_drift = luma_drift_sum / max(1.0, inside_cnt)
        outside_leakage = outside_leak_sum / max(1.0, outside_cnt)
        metrics = {
            "target_hue_deg": round(target_hue_deg, 2),
            "target_chroma": round(target_chroma, 4),
            "luma_lock_strength": round(luma_lock_strength, 3),
            "material_preset": material_preset,
            "mean_luma_drift_oklab": round(mean_luma_drift, 6),
            "mean_chroma_shift_oklab": round(chroma_shift_sum / max(1.0, inside_cnt), 5),
            "injected_material_energy": round(hf_energy_sum / max(1.0, inside_cnt), 6),
            "outside_mask_leakage": round(outside_leakage, 6),
            "used_reference_swatch": reference_swatch is not None,
        }
        return (
            _wrap_rgb_grid(out, batched=was_batched),
            round(mean_luma_drift, 6),
            round(outside_leakage, 6),
            json.dumps(metrics, sort_keys=True),
        )


# ==============================================================================
# ComfyUI Custom Node 3: ICLightHarmonicRelighter
# ==============================================================================

class ICLightHarmonicRelighter:
    """
    Physically-inspired linear irradiance relighting harmonizer modeled on
    IC-Light shading transport: fuses surface normals from optional depth maps
    + luminance gradients + matte silhouette borders, evaluates a 3-point
    studio spherical-harmonic rig (key + Fresnel rim + ambient/environment),
    and transfers irradiance cleanly inside the subject matte without washing
    out underlying albedo.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "subject_matte": ("MASK",),
                "key_azimuth_deg": ("FLOAT", {"default": 35.0, "min": -180.0, "max": 180.0, "step": 2.0}),
                "key_elevation_deg": ("FLOAT", {"default": 38.0, "min": 5.0, "max": 85.0, "step": 2.0}),
                "key_intensity": ("FLOAT", {"default": 1.15, "min": 0.10, "max": 3.00, "step": 0.05}),
                "key_warmth": ("FLOAT", {"default": 0.14, "min": -0.50, "max": 0.50, "step": 0.02}),
                "rim_intensity": ("FLOAT", {"default": 0.42, "min": 0.0, "max": 2.00, "step": 0.02}),
                "ambient_fill": ("FLOAT", {"default": 0.48, "min": 0.05, "max": 1.50, "step": 0.02}),
                "relight_strength": ("FLOAT", {"default": 0.72, "min": 0.0, "max": 1.0, "step": 0.02}),
            },
            "optional": {
                "depth_map": ("MASK",),
                "environment_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("relit_image", "irradiance_preview", "harmonic_match_score", "relight_metrics_json")
    FUNCTION = "relight_subject"
    CATEGORY = "Teleion/SemanticEcosystem"

    def relight_subject(
        self,
        image: Any,
        subject_matte: Any,
        key_azimuth_deg: float = 35.0,
        key_elevation_deg: float = 38.0,
        key_intensity: float = 1.15,
        key_warmth: float = 0.14,
        rim_intensity: float = 0.42,
        ambient_fill: float = 0.48,
        relight_strength: float = 0.72,
        depth_map: Any = None,
        environment_image: Any = None,
    ) -> Tuple[Any, Any, float, str]:
        rgb, was_batched = _extract_rgb_grid(image)
        h, w = len(rgb), len(rgb[0])
        matte = _extract_mask_grid(subject_matte, h, w)
        if matte is None:
            matte = [[1.0] * w for _ in range(h)]
        depth = _extract_mask_grid(depth_map, h, w)
        lum = compute_luminance(rgb)

        # Target unit key & opposite rim light directions
        az = math.radians(key_azimuth_deg)
        el = math.radians(key_elevation_deg)
        lx = math.cos(el) * math.cos(az)
        ly = -math.sin(el)
        lz = math.cos(el) * math.sin(az)
        lnorm = math.sqrt(lx * lx + ly * ly + lz * lz)
        key_dir = (lx / lnorm, ly / lnorm, max(0.18, abs(lz) / lnorm))
        key_dir = _normalize_vec(key_dir)
        rim_dir = _normalize_vec((-key_dir[0], -0.25, 0.35))

        # Key & rim RGB spectral tints (physically normalized around D65)
        key_tint = (
            1.0 + 0.36 * key_warmth,
            1.0 + 0.08 * key_warmth,
            1.0 - 0.34 * key_warmth,
        )
        rim_tint = (
            1.0 - 0.24 * key_warmth,
            1.0 + 0.04 * key_warmth,
            1.0 + 0.30 * key_warmth,
        )

        # Optional environment image extracts ambient spherical-harmonic tint
        env_tint = (1.0, 1.0, 1.0)
        if environment_image is not None:
            env_rgb, _ = _extract_rgb_grid(environment_image)
            eh, ew = len(env_rgb), len(env_rgb[0])
            er = eg = eb = 0.0
            ecnt = float(max(1, eh * ew))
            for ey in range(eh):
                for ex in range(ew):
                    px = env_rgb[ey][ex]
                    er += _srgb_to_linear(px[0])
                    eg += _srgb_to_linear(px[1])
                    eb += _srgb_to_linear(px[2])
            er, eg, eb = er / ecnt, eg / ecnt, eb / ecnt
            mean_e = max(1e-4, (er + eg + eb) / 3.0)
            env_tint = (
                max(0.75, min(1.30, er / mean_e)),
                max(0.75, min(1.30, eg / mean_e)),
                max(0.75, min(1.30, eb / mean_e)),
            )

        relit: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
        irr_preview: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]

        # Smooth height field for stable normal estimation
        height_src = depth if depth is not None else lum
        smooth_h = _box_mean_scalar(height_src, radius=1)
        smooth_m = _box_mean_scalar(matte, radius=1)

        match_sum = 0.0
        inside_cnt = 0.0
        mean_irr_sum = 0.0

        for y in range(h):
            yu, yd = max(0, y - 1), min(h - 1, y + 1)
            for x in range(w):
                xl, xr = max(0, x - 1), min(w - 1, x + 1)
                # Fuse shape gradient with matte silhouette gradient for physical rim catchlights
                gx_h = (smooth_h[y][xr] - smooth_h[y][xl]) * 2.4
                gy_h = (smooth_h[yd][x] - smooth_h[yu][x]) * 2.4
                gx_m = (smooth_m[y][xr] - smooth_m[y][xl]) * 2.8
                gy_m = (smooth_m[yd][x] - smooth_m[yu][x]) * 2.8
                nx, ny, nz = _normalize_vec((-(gx_h + gx_m), -(gy_h + gy_m), 1.0))

                # Wrapped half-Lambert diffuse key + grazing Fresnel rim + hemisphere ambient
                ndotl = max(0.0, nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2])
                wrapped_key = ((0.5 * ndotl + 0.5) ** 1.45) * key_intensity
                fresnel = (1.0 - max(0.0, min(1.0, nz))) ** 2.2
                rim_align = max(0.0, 0.55 + 0.45 * (nx * rim_dir[0] + ny * rim_dir[1] + nz * rim_dir[2]))
                rim_term = fresnel * rim_align * rim_intensity
                hemi_amb = ambient_fill * (0.85 + 0.15 * max(-1.0, -ny))

                irr_r = hemi_amb * env_tint[0] + wrapped_key * key_tint[0] + rim_term * rim_tint[0]
                irr_g = hemi_amb * env_tint[1] + wrapped_key * key_tint[1] + rim_term * rim_tint[1]
                irr_b = hemi_amb * env_tint[2] + wrapped_key * key_tint[2] + rim_term * rim_tint[2]

                # Normalize irradiance around studio unity (mean ~1.0) so exposure doesn't blow out
                norm_factor = 1.0 / max(0.35, ambient_fill + 0.62 * key_intensity)
                gain_r = irr_r * norm_factor
                gain_g = irr_g * norm_factor
                gain_b = irr_b * norm_factor

                irr_preview[y][x] = (
                    _clamp01(linear_to_srgb(_clamp01(gain_r * 0.55))),
                    _clamp01(linear_to_srgb(_clamp01(gain_g * 0.55))),
                    _clamp01(linear_to_srgb(_clamp01(gain_b * 0.55))),
                )

                m = matte[y][x]
                w_rel = _clamp01(m * relight_strength)
                orig = rgb[y][x]
                if w_rel <= 1e-5:
                    relit[y][x] = orig
                    continue

                lr = _srgb_to_linear(orig[0])
                lg = _srgb_to_linear(orig[1])
                lb = _srgb_to_linear(orig[2])

                # Soft highlight shoulder prevents clipping during specular rim boosts
                def _soft_shoulder(v: float) -> float:
                    return v / (1.0 + 0.14 * max(0.0, v - 0.82))

                tr = _soft_shoulder(lr * gain_r)
                tg = _soft_shoulder(lg * gain_g)
                tb = _soft_shoulder(lb * gain_b)

                out_r = _clamp01(linear_to_srgb(lr * (1.0 - w_rel) + tr * w_rel))
                out_g = _clamp01(linear_to_srgb(lg * (1.0 - w_rel) + tg * w_rel))
                out_b = _clamp01(linear_to_srgb(lb * (1.0 - w_rel) + tb * w_rel))
                relit[y][x] = (out_r, out_g, out_b)

                if m >= 0.50:
                    mean_gain = (gain_r + gain_g + gain_b) / 3.0
                    mean_irr_sum += mean_gain
                    # Harmonic match measures smooth physical consistency near unit radiance energy
                    match_sum += max(0.0, 1.0 - abs(mean_gain - 1.0) * 0.65)
                    inside_cnt += 1.0

        harmonic_match = match_sum / max(1.0, inside_cnt)
        metrics = {
            "key_azimuth_deg": round(key_azimuth_deg, 2),
            "key_elevation_deg": round(key_elevation_deg, 2),
            "key_intensity": round(key_intensity, 3),
            "rim_intensity": round(rim_intensity, 3),
            "mean_subject_irradiance_gain": round(mean_irr_sum / max(1.0, inside_cnt), 5),
            "harmonic_match_score": round(harmonic_match, 5),
            "used_depth_map": depth is not None,
            "used_environment_image": environment_image is not None,
        }
        return (
            _wrap_rgb_grid(relit, batched=was_batched),
            _wrap_rgb_grid(irr_preview, batched=was_batched),
            round(harmonic_match, 5),
            json.dumps(metrics, sort_keys=True),
        )


# ==============================================================================
# ComfyUI Custom Node 4: OpticsGatedRCASCinemaFinisher
# ==============================================================================

class OpticsGatedRCASCinemaFinisher:
    """
    Production ComfyUI wrapper for the verified Teleion Post-Tree Cinema
    Finishing Stack:
      1. Optics-Gated RCAS (luma-only Robust Contrast-Adaptive Sharpening gated
         by physical DoF Circle-of-Confusion + SNR noise floor -> zero halos),
      2. 5-Tap Cross-Median YCbCr Chroma Lock (kills neural RGB phase fringes),
      3. Subtle 35mm Linear Optical Specular Halation (warm red-biased shoulder),
      4. 2x2 Null-Space Exposure & White-Balance Lock (zero DC color drift),
      5. Midtone-weighted R2 quasi-blue-noise organic micro-dither + optional
         ACES Filmic ODT.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "rcas_sharpness": ("FLOAT", {"default": 0.68, "min": 0.0, "max": 1.20, "step": 0.02}),
                "focus_depth": ("FLOAT", {"default": 0.38, "min": 0.05, "max": 0.95, "step": 0.02}),
                "f_stop": ("FLOAT", {"default": 3.5, "min": 1.4, "max": 16.0, "step": 0.1}),
                "chroma_lock_strength": ("FLOAT", {"default": 0.72, "min": 0.0, "max": 1.0, "step": 0.02}),
                "halation_strength": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.35, "step": 0.01}),
                "halation_threshold": ("FLOAT", {"default": 0.88, "min": 0.65, "max": 0.99, "step": 0.01}),
                "exposure_lock_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.02}),
                "dither_strength": ("FLOAT", {"default": 0.0025, "min": 0.0, "max": 0.015, "step": 0.0005}),
                "aces_filmic_odt": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "depth_map": ("MASK",),
                "preserve_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("finished_image", "exposure_drift", "halo_guard_index", "finisher_metrics_json")
    FUNCTION = "finish_cinema"
    CATEGORY = "Teleion/SemanticEcosystem"

    def finish_cinema(
        self,
        image: Any,
        rcas_sharpness: float = 0.68,
        focus_depth: float = 0.38,
        f_stop: float = 3.5,
        chroma_lock_strength: float = 0.72,
        halation_strength: float = 0.08,
        halation_threshold: float = 0.88,
        exposure_lock_strength: float = 0.85,
        dither_strength: float = 0.0025,
        aces_filmic_odt: bool = False,
        depth_map: Any = None,
        preserve_mask: Any = None,
    ) -> Tuple[Any, float, float, str]:
        rgb, was_batched = _extract_rgb_grid(image)
        h, w = len(rgb), len(rgb[0])
        size = min(h, w)
        square_rgb = [row[:size] for row in rgb[:size]]
        depth = _extract_mask_grid(depth_map, size, size)
        preserve = _extract_mask_grid(preserve_mask, size, size)

        # Build aligned depth & noise-floor buffers for physical DoF CoC calculation
        if depth is None:
            depth = [
                [_clamp01(0.84 - 0.38 * ((y + 0.5) / size)) for _ in range(size)]
                for y in range(size)
            ]
        noise_map = [[0.014] * size for _ in range(size)]
        dummy_plate = StudioReferencePlate(
            size=size,
            rgb=square_rgb,
            depth=depth,
            normal=[[(0.0, 0.0, 1.0)] * size for _ in range(size)],
            saliency=[[0.5] * size for _ in range(size)],
            noise_map=noise_map,
            focus_xy=(0.5, 0.5),
        )
        blur_map = compute_optical_blur_map(
            dummy_plate, focus_depth=focus_depth, f_stop=f_stop, focal_mm=50.0
        )

        # Stage A: 5-Tap Cross-Median YCbCr Chroma Lock (kills sub-pixel RGB phase fringes)
        y_in = [[0.0] * size for _ in range(size)]
        cb_in = [[0.0] * size for _ in range(size)]
        cr_in = [[0.0] * size for _ in range(size)]
        for y in range(size):
            for x in range(size):
                yy, cb, cr = _rgb_to_ycbcr(*square_rgb[y][x])
                y_in[y][x] = yy
                cb_in[y][x] = cb
                cr_in[y][x] = cr

        chroma_clean: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
        for y in range(size):
            yu, yd = max(0, y - 1), min(size - 1, y + 1)
            for x in range(size):
                xl, xr = max(0, x - 1), min(size - 1, x + 1)
                cb_med = sorted([cb_in[y][x], cb_in[yu][x], cb_in[yd][x], cb_in[y][xl], cb_in[y][xr]])[2]
                cr_med = sorted([cr_in[y][x], cr_in[yu][x], cr_in[yd][x], cr_in[y][xl], cr_in[y][xr]])[2]
                cb_c = cb_in[y][x] * (1.0 - chroma_lock_strength) + cb_med * chroma_lock_strength
                cr_c = cr_in[y][x] * (1.0 - chroma_lock_strength) + cr_med * chroma_lock_strength
                chroma_clean[y][x] = _ycbcr_to_rgb(y_in[y][x], cb_c, cr_c)

        # Stage B: Verified Optics-Gated RCAS (zero-halo, DoF-aware luma acutance)
        rcas_rgb = apply_optics_gated_rcas(
            chroma_clean, blur_map, noise_map, sharpness=rcas_sharpness
        )

        # Stage C: Linear 35mm Optical Specular Halation + R2 Midtone Micro-Dither
        hi = [
            [
                (
                    max(0.0, c[0] - halation_threshold),
                    max(0.0, c[1] - halation_threshold),
                    max(0.0, c[2] - halation_threshold),
                )
                for c in row
            ]
            for row in rcas_rgb
        ]
        hi_glow = _box_blur_rgb(hi, radius=2)

        finished: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
        for y in range(size):
            for x in range(size):
                c = rcas_rgb[y][x]
                gl = hi_glow[y][x]
                # 35mm film base halation scatters preferentially in red-orange wavelengths
                r = c[0] + gl[0] * halation_strength
                g = c[1] + gl[1] * (halation_strength * 0.58)
                b = c[2] + gl[2] * (halation_strength * 0.30)
                lum_px = 0.2126 * r + 0.7152 * g + 0.0722 * b
                midtone_w = 4.0 * lum_px * (1.0 - lum_px)
                r2_hash = (x * 0.7548776662 + y * 0.5698402909) % 1.0
                dither = (r2_hash - 0.5) * dither_strength * midtone_w
                finished[y][x] = (_clamp01(r + dither), _clamp01(g + dither), _clamp01(b + dither))

        # Stage D: 2x2 Null-Space Exposure & White-Balance Lock (prevents DC drift!)
        even_h = (size // 2) * 2
        even_w = (size // 2) * 2
        for y in range(0, even_h, 2):
            for x in range(0, even_w, 2):
                for ch in range(3):
                    m_orig = 0.25 * (
                        square_rgb[y][x][ch]
                        + square_rgb[y][x + 1][ch]
                        + square_rgb[y + 1][x][ch]
                        + square_rgb[y + 1][x + 1][ch]
                    )
                    m_new = 0.25 * (
                        finished[y][x][ch]
                        + finished[y][x + 1][ch]
                        + finished[y + 1][x][ch]
                        + finished[y + 1][x + 1][ch]
                    )
                    corr = (m_orig - m_new) * exposure_lock_strength
                    for dy in (0, 1):
                        for dx in (0, 1):
                            px = list(finished[y + dy][x + dx])
                            px[ch] = _clamp01(px[ch] + corr)
                            finished[y + dy][x + dx] = (px[0], px[1], px[2])

        # Optional preserve mask (e.g., protect consented eye sclera / brand logos)
        if preserve is not None:
            for y in range(size):
                for x in range(size):
                    pm = preserve[y][x]
                    if pm > 1e-4:
                        o = square_rgb[y][x]
                        f = finished[y][x]
                        inv_p = 1.0 - pm
                        finished[y][x] = (
                            f[0] * inv_p + o[0] * pm,
                            f[1] * inv_p + o[1] * pm,
                            f[2] * inv_p + o[2] * pm,
                        )

        # Measure exposure drift & local 3x3 halo overshoot BEFORE optional ACES ODT
        lum_in = compute_luminance(square_rgb)
        lum_out = compute_luminance(finished)
        exp_drift = abs(
            sum(sum(r) for r in lum_out) - sum(sum(r) for r in lum_in)
        ) / float(max(1, size * size))

        halo_sum = 0.0
        halo_cnt = 0.0
        for y in range(1, size - 1):
            for x in range(1, size - 1):
                nbs = (
                    lum_in[y - 1][x],
                    lum_in[y + 1][x],
                    lum_in[y][x - 1],
                    lum_in[y][x + 1],
                    lum_in[y][x],
                )
                mn, mx = min(nbs), max(nbs)
                halo_sum += max(0.0, lum_out[y][x] - mx) + max(0.0, mn - lum_out[y][x])
                halo_cnt += 1.0
        halo_guard_index = halo_sum / max(1.0, halo_cnt)

        if aces_filmic_odt:
            for y in range(size):
                for x in range(size):
                    c = finished[y][x]
                    finished[y][x] = (
                        _clamp01(linear_to_srgb(aces_filmic(_srgb_to_linear(c[0]) * 1.10))),
                        _clamp01(linear_to_srgb(aces_filmic(_srgb_to_linear(c[1]) * 1.10))),
                        _clamp01(linear_to_srgb(aces_filmic(_srgb_to_linear(c[2]) * 1.10))),
                    )

        metrics = {
            "rcas_sharpness": round(rcas_sharpness, 3),
            "focus_depth": round(focus_depth, 3),
            "f_stop": round(f_stop, 2),
            "chroma_lock_strength": round(chroma_lock_strength, 3),
            "halation_strength": round(halation_strength, 3),
            "exposure_lock_strength": round(exposure_lock_strength, 3),
            "exposure_drift": round(exp_drift, 6),
            "halo_guard_index": round(halo_guard_index, 6),
            "aces_filmic_odt": aces_filmic_odt,
        }
        return (
            _wrap_rgb_grid(finished, batched=was_batched),
            round(exp_drift, 6),
            round(halo_guard_index, 6),
            json.dumps(metrics, sort_keys=True),
        )


# ==============================================================================
# Standard ComfyUI Node Registry Mappings
# ==============================================================================

NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "SemanticEmbeddingRegionSelector": SemanticEmbeddingRegionSelector,
    "OKLabLumaLockedRecolorAndMaterialSwap": OKLabLumaLockedRecolorAndMaterialSwap,
    "ICLightHarmonicRelighter": ICLightHarmonicRelighter,
    "OpticsGatedRCASCinemaFinisher": OpticsGatedRCASCinemaFinisher,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "SemanticEmbeddingRegionSelector": "Teleion Semantic Embedding Region Selector (Guided Matte)",
    "OKLabLumaLockedRecolorAndMaterialSwap": "Teleion OKLab Luma-Locked Recolor & Material Swap",
    "ICLightHarmonicRelighter": "Teleion IC-Light Harmonic Irradiance Relighter",
    "OpticsGatedRCASCinemaFinisher": "Teleion Optics-Gated RCAS Cinema Finisher",
}


# ==============================================================================
# Model-Free Deterministic Double-Run SHA-256 Verification Suite
# ==============================================================================

def _sha256_canonical(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _execute_single_ecosystem_pass(
    plate: StudioReferencePlate,
    aces_filmic_odt: bool = False,
) -> Dict[str, Any]:
    img_tensor = _wrap_rgb_grid(plate.rgb, batched=True)
    depth_mask = [plate.depth]

    selector = SemanticEmbeddingRegionSelector()
    soft_matte, matte_overlay, coverage, sel_json = selector.select_region(
        image=img_tensor,
        target_region="garment_weave",
        similarity_threshold=0.28,
        temperature=0.12,
        guided_radius=3,
        guided_eps=0.008,
        feather_passes=1,
    )

    recolor = OKLabLumaLockedRecolorAndMaterialSwap()
    recolored_img, luma_drift, outside_leak, mat_json = recolor.recolor_and_swap_material(
        image=img_tensor,
        soft_matte=soft_matte,
        target_hue_deg=32.0,
        target_chroma=0.11,
        recolor_strength=0.85,
        luma_lock_strength=0.96,
        material_preset="twill_weave",
        material_scale=1.0,
        material_strength=0.045,
    )

    relighter = ICLightHarmonicRelighter()
    relit_img, irr_preview, harmonic_score, rel_json = relighter.relight_subject(
        image=recolored_img,
        subject_matte=soft_matte,
        key_azimuth_deg=35.0,
        key_elevation_deg=38.0,
        key_intensity=1.15,
        key_warmth=0.14,
        rim_intensity=0.42,
        ambient_fill=0.48,
        relight_strength=0.72,
        depth_map=depth_mask,
    )

    finisher = OpticsGatedRCASCinemaFinisher()
    final_img, exp_drift, halo_idx, fin_json = finisher.finish_cinema(
        image=relit_img,
        rcas_sharpness=0.68,
        focus_depth=0.38,
        f_stop=3.5,
        chroma_lock_strength=0.72,
        halation_strength=0.08,
        halation_threshold=0.88,
        exposure_lock_strength=0.85,
        dither_strength=0.0025,
        aces_filmic_odt=aces_filmic_odt,
        depth_map=depth_mask,
    )

    hashes = {
        "selector_sha256": _sha256_canonical([soft_matte, matte_overlay, sel_json]),
        "recolor_sha256": _sha256_canonical([recolored_img, mat_json]),
        "relight_sha256": _sha256_canonical([relit_img, irr_preview, rel_json]),
        "finisher_sha256": _sha256_canonical([final_img, fin_json]),
    }
    hashes["pipeline_sha256"] = _sha256_canonical(hashes)

    return {
        "hashes": hashes,
        "coverage_ratio": coverage,
        "luma_drift": luma_drift,
        "outside_leakage": outside_leak,
        "harmonic_match_score": harmonic_score,
        "exposure_drift": exp_drift,
        "halo_guard_index": halo_idx,
        "selector_metrics": json.loads(sel_json),
        "material_metrics": json.loads(mat_json),
        "relight_metrics": json.loads(rel_json),
        "finisher_metrics": json.loads(fin_json),
        "outputs": {
            "soft_matte": soft_matte,
            "recolored_image": recolored_img,
            "relit_image": relit_img,
            "final_image": final_img,
        },
    }


def run_model_free_ecosystem_suite(
    size: int = 64,
    seed: int = 42,
    aces_filmic_odt: bool = False,
) -> Dict[str, Any]:
    """
    Execute all 4 ComfyUI custom nodes end-to-end TWICE on a deterministic
    StudioReferencePlate and verify bit-for-bit identical SHA-256 digests.
    """
    t0 = time.perf_counter()
    plate = generate_studio_reference_plate(size=size, seed=seed)
    run_a = _execute_single_ecosystem_pass(plate, aces_filmic_odt=aces_filmic_odt)
    run_b = _execute_single_ecosystem_pass(plate, aces_filmic_odt=aces_filmic_odt)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    sha_matches = {
        k: (run_a["hashes"][k] == run_b["hashes"][k]) for k in run_a["hashes"]
    }
    all_identical = all(sha_matches.values()) and (
        run_a["outputs"]["final_image"] == run_b["outputs"]["final_image"]
    )

    return {
        "suite": "Teleion Semantic Embedding + OKLab + IC-Light + Optics RCAS Ecosystem Pack",
        "plate_size": size,
        "seed": seed,
        "aces_filmic_odt": aces_filmic_odt,
        "runtime_ms_double_run": elapsed_ms,
        "deterministic_sha256_match": all_identical,
        "stage_sha256_matches": sha_matches,
        "run_a_hashes": run_a["hashes"],
        "run_b_hashes": run_b["hashes"],
        "metrics": {
            "coverage_ratio": run_a["coverage_ratio"],
            "luma_drift": run_a["luma_drift"],
            "outside_leakage": run_a["outside_leakage"],
            "harmonic_match_score": run_a["harmonic_match_score"],
            "exposure_drift": run_a["exposure_drift"],
            "halo_guard_index": run_a["halo_guard_index"],
            "selector": run_a["selector_metrics"],
            "material": run_a["material_metrics"],
            "relight": run_a["relight_metrics"],
            "finisher": run_a["finisher_metrics"],
        },
    }


if __name__ == "__main__":
    summary = run_model_free_ecosystem_suite(size=64, seed=42, aces_filmic_odt=False)
    print(json.dumps(summary, indent=2))

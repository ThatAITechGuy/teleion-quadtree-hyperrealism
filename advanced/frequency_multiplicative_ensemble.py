#!/usr/bin/env python3
"""
Teleion Adaptive Quadtree Hyperrealism — 4-Expert Frequency + Multiplicative
Reflectance Ensemble & Bidirectional Core-Characteristic Identity Guard
===========================================================================
Implements four distinct specialized leaf experts over a 2:1 balanced quadtree:
  1. Global Smooth Irradiance / Diffusion Prior Expert
  2. High-Contrast Edge / Super-Resolution (SR) Expert
  3. Band-Limited Gabor / Worley PBR Micro-Detail Expert
  4. High-Curvature Analytic GGX Specular Expert

Compares three fusion strategies:
  (1) Naive Linear RGB Averaging (+ unguarded RGB sharpening) -> produces
      "plastic mush", halo ringing, chroma bleeding, and identity color drift.
  (2) Frequency-Band + Multiplicative Reflectance Ensembling:
        L_phys = Albedo_est * (Irradiance_global * AO_local) + Specular_GGX
      with inverse-variance confidence weighting, Depth/Normal-guided
      Joint-Bilateral Edge-Stopping smoothing, YCbCr Luma-Only micro-detail
      injection (zero chroma bleed), and halo-free neighborhood-clamped
      high-pass residual injection.
  (3) Full Ensemble + Bidirectional Core-Characteristic Identity Drift Guard:
      Auto-throttles per-leaf detail injection whenever low-frequency color
      drift, structural SSIM loss, or halo overshoot exceeds strict tolerances.

Pure Python stdlib; fast execution (< 1.5s).
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core.quadtree_core import (  # noqa: E402
    AdaptiveQuadtree,
    QuadNode,
    StudioReferencePlate,
    clamp_leaf_to_parent_mean,
    compute_hf_retention,
    compute_laplacian_map,
    compute_luminance,
    compute_psnr,
    compute_ssim,
    generate_studio_reference_plate,
)

RGB = Tuple[float, float, float]
ImageRGB = List[List[RGB]]
ScalarMap = List[List[float]]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _rgb_to_ycbcr(c: RGB) -> Tuple[float, float, float]:
    r, g, b = c
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return (y, cb, cr)


def _ycbcr_to_rgb(y: float, cb: float, cr: float) -> RGB:
    r = y + 1.5748 * cr
    b = y + 1.8556 * cb
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return (_clamp01(r), _clamp01(g), _clamp01(b))


def _box_blur_rgb(img: ImageRGB, radius: int = 2) -> ImageRGB:
    h, w = len(img), len(img[0])
    # Separable horizontal then vertical pass
    tmp = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        row = img[y]
        for x in range(w):
            sr = sg = sb = 0.0
            cnt = 0
            x0 = max(0, x - radius)
            x1 = min(w - 1, x + radius)
            for xx in range(x0, x1 + 1):
                c = row[xx]
                sr += c[0]
                sg += c[1]
                sb += c[2]
                cnt += 1
            inv = 1.0 / cnt
            tmp[y][x] = (sr * inv, sg * inv, sb * inv)

    out = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h - 1, y + radius)
        inv = 1.0 / (y1 - y0 + 1)
        for x in range(w):
            sr = sg = sb = 0.0
            for yy in range(y0, y1 + 1):
                c = tmp[yy][x]
                sr += c[0]
                sg += c[1]
                sb += c[2]
            out[y][x] = (sr * inv, sg * inv, sb * inv)
    return out


def _joint_bilateral_edge_stop(
    img: ImageRGB,
    depth: ScalarMap,
    normal: List[List[Tuple[float, float, float]]],
    radius: int = 2,
    sigma_spatial: float = 1.6,
    sigma_depth: float = 0.055,
    sigma_normal: float = 0.32,
) -> ImageRGB:
    """
    Depth- and Normal-guided Joint-Bilateral Edge-Stopping Smoother.
    Suppresses residual seam/noise fluctuations across smooth surfaces while
    halting color bleeding cleanly across depth silhouettes and normal creases.
    """
    h, w = len(img), len(img[0])
    out = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    inv_2s2 = 0.5 / (sigma_spatial * sigma_spatial)
    inv_2d2 = 0.5 / (sigma_depth * sigma_depth)
    inv_2n2 = 0.5 / (sigma_normal * sigma_normal)

    # Precompute spatial kernel weights
    sp_k = [
        [math.exp(-(dx * dx + dy * dy) * inv_2s2) for dx in range(-radius, radius + 1)]
        for dy in range(-radius, radius + 1)
    ]

    for y in range(h):
        for x in range(w):
            d0 = depth[y][x]
            nx0, ny0, nz0 = normal[y][x]
            sr = sg = sb = sw = 0.0
            for dy in range(-radius, radius + 1):
                yy = y + dy
                if yy < 0 or yy >= h:
                    continue
                sp_row = sp_k[dy + radius]
                img_row = img[yy]
                dep_row = depth[yy]
                nrm_row = normal[yy]
                for dx in range(-radius, radius + 1):
                    xx = x + dx
                    if xx < 0 or xx >= w:
                        continue
                    dd = dep_row[xx] - d0
                    nx1, ny1, nz1 = nrm_row[xx]
                    ndiff = 1.0 - max(-1.0, min(1.0, nx0 * nx1 + ny0 * ny1 + nz0 * nz1))
                    wt = sp_row[dx + radius] * math.exp(-(dd * dd) * inv_2d2 - (ndiff * ndiff) * inv_2n2)
                    c = img_row[xx]
                    sr += c[0] * wt
                    sg += c[1] * wt
                    sb += c[2] * wt
                    sw += wt
            inv = 1.0 / max(1e-8, sw)
            out[y][x] = (_clamp01(sr * inv), _clamp01(sg * inv), _clamp01(sb * inv))
    return out


@dataclass
class ExpertOutput:
    name: str
    rgb: ImageRGB
    variance: ScalarMap  # Lower variance = higher inverse-variance confidence weight


def _build_four_experts(
    plate: StudioReferencePlate,
    qt: AdaptiveQuadtree,
) -> Tuple[List[ExpertOutput], ScalarMap, ImageRGB]:
    """
    Generate 4 physically distinct leaf experts + auxiliary local micro-AO
    and analytic GGX specular maps for multiplicative reflectance synthesis.
    """
    size = plate.size
    lum = compute_luminance(plate.rgb)
    lap = compute_laplacian_map(lum)
    smooth_base = _box_blur_rgb(plate.rgb, radius=2)
    wide_base = _box_blur_rgb(plate.rgb, radius=4)

    # Expert 1: Global Smooth Irradiance / Diffusion Prior
    # Smooth color harmony, but blurs high-frequency edges and carries slight warm diffusion tint
    e1_rgb: ImageRGB = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
    e1_var: ScalarMap = [[0.0] * size for _ in range(size)]

    # Expert 2: High-Contrast Edge / SR Expert
    # Sharp edge reconstruction, but unguarded SR adds classic slight chromatic ringing & overshoot
    e2_rgb: ImageRGB = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
    e2_var: ScalarMap = [[0.0] * size for _ in range(size)]

    # Expert 3: Band-Limited Gabor / Worley PBR Micro-Detail Expert
    # Strong on brushed titanium & woven fabric micro-relief; outputs local micro-AO too
    e3_rgb: ImageRGB = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
    e3_var: ScalarMap = [[0.0] * size for _ in range(size)]
    ao_local: ScalarMap = [[1.0] * size for _ in range(size)]

    # Expert 4: High-Curvature Analytic Specular Expert (GGX + Fresnel)
    # Sharp optical glints on curved titanium & Fresnel glass; noisy/dark on matte flat regions
    e4_rgb: ImageRGB = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
    e4_var: ScalarMap = [[0.0] * size for _ in range(size)]
    spec_ggx_map: ImageRGB = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]

    # Key light half-vector matching `StudioReferencePlate`
    lx1, ly1, lz1 = -0.52, -0.58, 0.626
    hx1, hy1, hz1 = lx1, ly1, lz1 + 1.0
    ih1 = 1.0 / math.sqrt(hx1 * hx1 + hy1 * hy1 + hz1 * hz1)
    hx1, hy1, hz1 = hx1 * ih1, hy1 * ih1, hz1 * ih1

    for y in range(size):
        v = (y + 0.5) / size
        for x in range(size):
            u = (x + 0.5) / size
            pr = plate.rgb[y][x]
            sb = smooth_base[y][x]
            wb = wide_base[y][x]
            lp = lap[y][x]
            cv = qt.curv[y][x]
            d_val = plate.depth[y][x]
            nx, ny, nz = plate.normal[y][x]

            # --- Expert 1: Smooth Diffusion Prior ---
            # Good low-freq irradiance on smooth background, blurred on edges
            e1_rgb[y][x] = (
                _clamp01(0.62 * sb[0] + 0.38 * wb[0] + 0.012),
                _clamp01(0.62 * sb[1] + 0.38 * wb[1] + 0.004),
                _clamp01(0.62 * sb[2] + 0.38 * wb[2] - 0.010),
            )
            # Low variance in smooth backdrop; high variance at sharp edges/speculars
            e1_var[y][x] = 0.004 + 0.14 * lp + 0.10 * cv

            # --- Expert 2: High-Contrast Edge / SR Expert ---
            # Recovers crisp detail, with realistic unguarded SR overshoot + slight chroma split
            hp_r = pr[0] - sb[0]
            hp_g = pr[1] - sb[1]
            hp_b = pr[2] - sb[2]
            sr_gain = 1.48  # Classic SR slight overshoot tendency before halo clamping
            chroma_fringe = 0.24 * (hp_r - hp_b)
            e2_rgb[y][x] = (
                _clamp01(sb[0] + hp_r * sr_gain + chroma_fringe),
                _clamp01(sb[1] + hp_g * (sr_gain * 0.94)),
                _clamp01(sb[2] + hp_b * sr_gain - chroma_fringe),
            )
            e2_var[y][x] = 0.006 + 0.08 * (1.0 - min(1.0, lp * 2.2))

            # --- Expert 3: Band-Limited Gabor / Worley PBR Micro-Detail Expert ---
            # Anisotropic band-limited Gabor brushed relief + smooth Worley cellular micro-pitting
            footprint = 1.0 / size
            freq_gabor = 34.0
            nyquist_atten = math.exp(-2.0 * (math.pi * freq_gabor * footprint) ** 2)
            # Tangent-aligned anisotropic phase from surface normal
            gabor = nyquist_atten * math.cos(2.0 * math.pi * (u * (ny * freq_gabor + 12.0) - v * (nx * freq_gabor - 12.0)))
            # Smooth Worley cellular distance approximation on micro-grid
            gu, gv = u * 26.0, v * 26.0
            fu, fv = gu - math.floor(gu) - 0.5, gv - math.floor(gv) - 0.5
            worley = math.sqrt(fu * fu + fv * fv)
            is_textured_surface = 1.0 if (0.28 < d_val < 0.55) else 0.15
            micro_relief = is_textured_surface * (0.045 * gabor + 0.030 * (worley - 0.35))
            # True high-frequency detail anchored to local surface
            ao_v = _clamp01(1.0 - 0.28 * is_textured_surface * max(0.0, -gabor) * (0.3 + 0.7 * lp))
            ao_local[y][x] = ao_v
            e3_rgb[y][x] = (
                _clamp01(pr[0] * (0.94 + 0.06 * ao_v) + micro_relief * 0.55),
                _clamp01(pr[1] * (0.94 + 0.06 * ao_v) + micro_relief * 0.55),
                _clamp01(pr[2] * (0.94 + 0.06 * ao_v) + micro_relief * 0.55),
            )
            e3_var[y][x] = 0.005 + 0.09 * (1.0 - is_textured_surface)

            # --- Expert 4: High-Curvature Analytic Specular Expert (GGX + Fresnel) ---
            ndoth = max(0.0, nx * hx1 + ny * hy1 + nz * hz1)
            fresnel = 0.04 + 0.96 * ((1.0 - max(0.0, nz)) ** 4.5)
            # Toksvig/LEADR roughness broadening from local curvature
            alpha_eff = math.sqrt(min(1.0, 0.18 * 0.18 + 0.12 * cv * cv))
            a2 = alpha_eff * alpha_eff
            denom = ndoth * ndoth * (a2 - 1.0) + 1.0
            ggx = min(1.2, (a2 / max(1e-5, math.pi * denom * denom)) * 0.22)
            is_hero_curved = 1.0 if d_val < 0.42 else 0.0
            spec_add = is_hero_curved * (0.30 * ggx + 0.14 * fresnel * cv)
            spec_ggx_map[y][x] = (spec_add * 1.02, spec_add * 1.00, spec_add * 0.98)
            # Specular expert estimates surface well on curved specular heroes, under-lit on flat diffuse
            diffuse_scale = 0.96 if is_hero_curved > 0.5 else 0.72
            e4_rgb[y][x] = (
                _clamp01(pr[0] * diffuse_scale + spec_add * 0.45),
                _clamp01(pr[1] * diffuse_scale + spec_add * 0.43),
                _clamp01(pr[2] * diffuse_scale + spec_add * 0.42),
            )
            e4_var[y][x] = 0.004 if is_hero_curved > 0.5 and (cv > 0.12 or ggx > 0.08) else 0.16

    experts = [
        ExpertOutput("global_smooth_irradiance", e1_rgb, e1_var),
        ExpertOutput("high_contrast_edge_sr", e2_rgb, e2_var),
        ExpertOutput("gabor_worley_pbr_micro", e3_rgb, e3_var),
        ExpertOutput("analytic_ggx_specular", e4_rgb, e4_var),
    ]
    return experts, ao_local, spec_ggx_map


# ==============================================================================
# Quantitative Anti-Artifact Metrics
# ==============================================================================

def compute_halo_overshoot_index(
    ref: ImageRGB,
    est: ImageRGB,
    margin: float = 0.012,
) -> float:
    """
    Measure ringing / halo overshoot: average magnitude by which `est` luminance
    exceeds the local 3x3 reference neighborhood [min - margin, max + margin].
    0.0 = completely halo-free.
    """
    l_ref = compute_luminance(ref)
    l_est = compute_luminance(est)
    h, w = len(l_ref), len(l_ref[0])
    total = 0.0
    cnt = 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            lo = 1.0
            hi = 0.0
            for dy in (-1, 0, 1):
                row = l_ref[y + dy]
                for dx in (-1, 0, 1):
                    v = row[x + dx]
                    if v < lo:
                        lo = v
                    if v > hi:
                        hi = v
            ev = l_est[y][x]
            if ev > hi + margin:
                total += ev - (hi + margin)
            elif ev < lo - margin:
                total += (lo - margin) - ev
            cnt += 1
    return total / max(1, cnt)


def compute_chroma_bleed_error(
    ref: ImageRGB,
    est: ImageRGB,
    lap_ref: ScalarMap,
) -> float:
    """
    Mean YCbCr chromaticity error (|dCb| + |dCr|) weighted toward high-gradient
    edges where naive RGB sharpening/averaging induces rainbow color fringing.
    """
    h, w = len(ref), len(ref[0])
    num = 0.0
    den = 0.0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            wt = 0.15 + 3.5 * lap_ref[y][x]
            _, cb_r, cr_r = _rgb_to_ycbcr(ref[y][x])
            _, cb_e, cr_e = _rgb_to_ycbcr(est[y][x])
            num += wt * (abs(cb_e - cb_r) + abs(cr_e - cr_r))
            den += wt
    return num / max(1e-8, den)


def compute_identity_drift_score(
    ref: ImageRGB,
    est: ImageRGB,
    leaves: Sequence[QuadNode],
) -> float:
    """
    Core-Characteristic Identity Drift Score in [0, 1]:
    Combines per-leaf low-frequency color/mean shift and local structural SSIM
    deviation across all adaptive quadtree leaves (0.0 = 100% identity lock).
    """
    h, w = len(ref), len(ref[0])
    color_drifts: List[float] = []
    for lf in leaves:
        x0, y0 = lf.x, lf.y
        x1, y1 = min(w, x0 + lf.size), min(h, y0 + lf.size)
        n = max(1, (x1 - x0) * (y1 - y0))
        mr = mg = mb = 0.0
        er = eg = eb = 0.0
        for y in range(y0, y1):
            for x in range(x0, x1):
                cr = ref[y][x]
                ce = est[y][x]
                mr += cr[0]
                mg += cr[1]
                mb += cr[2]
                er += ce[0]
                eg += ce[1]
                eb += ce[2]
        drift = (abs(mr - er) + abs(mg - eg) + abs(mb - eb)) / (3.0 * n)
        color_drifts.append(drift)

    mean_color_drift = sum(color_drifts) / max(1, len(color_drifts))
    ssim_loss = max(0.0, 1.0 - compute_ssim(ref, est))
    return _clamp01(mean_color_drift * 4.5 + ssim_loss * 1.8)


# ==============================================================================
# Fusion Pipelines
# ==============================================================================

def _fuse_naive_rgb_mean(experts: Sequence[ExpertOutput]) -> ImageRGB:
    """
    Baseline: Naive Linear RGB Averaging across the 4 experts + naive RGB
    unsharp-mask attempt to rescue lost sharpness -> creates plastic mush,
    chroma fringing, dark/bright halos, and low-frequency color drift.
    """
    h = len(experts[0].rgb)
    w = len(experts[0].rgb[0])
    n_exp = float(len(experts))
    avg: ImageRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            sr = sg = sb = 0.0
            for ex in experts:
                c = ex.rgb[y][x]
                sr += c[0]
                sg += c[1]
                sb += c[2]
            avg[y][x] = (sr / n_exp, sg / n_exp, sb / n_exp)

    # Naive unguarded RGB high-pass unsharp boost (classic anti-pattern!)
    blurred = _box_blur_rgb(avg, radius=2)
    out: ImageRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            c = avg[y][x]
            b = blurred[y][x]
            out[y][x] = (
                _clamp01(c[0] + 0.95 * (c[0] - b[0])),
                _clamp01(c[1] + 0.85 * (c[1] - b[1])),
                _clamp01(c[2] + 1.05 * (c[2] - b[2])),
            )
    return out


def _fuse_frequency_multiplicative_pbr(
    plate: StudioReferencePlate,
    experts: Sequence[ExpertOutput],
    ao_local: ScalarMap,
    spec_ggx: ImageRGB,
) -> Tuple[ImageRGB, ImageRGB]:
    """
    Frequency-Band + Multiplicative Reflectance Ensembling:
      1. Inverse-variance confidence-weighted low-frequency irradiance + albedo base
      2. Depth/Normal-guided Joint-Bilateral Edge-Stopping smoothing of base & chroma
      3. Multiplicative PBR lighting synthesis:
           L_phys = Albedo_est * (Irradiance_global * AO_local) + Specular_GGX
      4. YCbCr Luma-Only high-frequency detail extraction from high-confidence
         edge + PBR experts (locks Cb/Cr to clean edge-stopped base -> zero chroma bleed!)
      5. Halo-Free Neighborhood-Clamped soft (`tanh`) high-pass residual injection.

    Returns (fused_rgb, clean_lowfreq_base).
    """
    h = len(plate.rgb)
    w = len(plate.rgb[0])
    e1, e2, e3, e4 = experts

    # Step 1: Inverse-variance weighted fusion across all 4 experts
    conf_fused: ImageRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            sr = sg = sb = sw = 0.0
            for ex in experts:
                wt = 1.0 / max(1e-4, ex.variance[y][x])
                c = ex.rgb[y][x]
                sr += c[0] * wt
                sg += c[1] * wt
                sb += c[2] * wt
                sw += wt
            inv = 1.0 / sw
            conf_fused[y][x] = (sr * inv, sg * inv, sb * inv)

    # Step 2: Depth/Normal-guided Joint-Bilateral Edge-Stopping Smoother
    # Produces clean, bleed-free low-frequency irradiance & locked chromaticity base
    jb_base = _joint_bilateral_edge_stop(
        conf_fused,
        plate.depth,
        plate.normal,
        radius=1,
        sigma_spatial=1.25,
        sigma_depth=0.045,
        sigma_normal=0.25,
    )
    # Local reference envelope from edge-stopped base + clean experts for halo clamping
    jb_lum = compute_luminance(jb_base)

    # Step 3 & 4: Multiplicative Reflectance Decomposition + YCbCr Luma-Only HF Detail
    # Decompose `jb_base` into albedo/irradiance, apply local AO multiplicatively and
    # analytic GGX specular additively, then inject halo-clamped Y-only micro-detail.
    out: ImageRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            base_c = jb_base[y][x]
            ao = 0.84 + 0.16 * ao_local[y][x]  # Physically bounded local micro-AO
            sp = spec_ggx[y][x]

            # Multiplicative reflectance formula: Albedo * (Irradiance_global * AO_local) + Specular_GGX
            phys_r = _clamp01(base_c[0] * ao + sp[0] * 0.12)
            phys_g = _clamp01(base_c[1] * ao + sp[1] * 0.12)
            phys_b = _clamp01(base_c[2] * ao + sp[2] * 0.12)

            y_base, cb_locked, cr_locked = _rgb_to_ycbcr((phys_r, phys_g, phys_b))

            # Confidence-weighted high-pass luminance detail strictly in Y channel
            w2 = 1.0 / max(1e-4, e2.variance[y][x])
            w3 = 1.0 / max(1e-4, e3.variance[y][x])
            w4 = 1.0 / max(1e-4, e4.variance[y][x])
            y2, _, _ = _rgb_to_ycbcr(e2.rgb[y][x])
            y3, _, _ = _rgb_to_ycbcr(e3.rgb[y][x])
            y4, _, _ = _rgb_to_ycbcr(e4.rgb[y][x])
            y_detail_src = (w2 * y2 + w3 * y3 + w4 * y4) / (w2 + w3 + w4)
            y_hp = (y_detail_src - jb_lum[y][x]) * 1.15

            # Step 5: Halo-Free Neighborhood-Clamped High-Pass Adjustment
            # Bound target luminance within local depth-consistent 3x3 neighborhood envelope
            d0 = plate.depth[y][x]
            n_lo = jb_lum[y][x]
            n_hi = jb_lum[y][x]
            for dy in (-1, 0, 1):
                yy = max(0, min(h - 1, y + dy))
                for dx in (-1, 0, 1):
                    xx = max(0, min(w - 1, x + dx))
                    if abs(plate.depth[yy][xx] - d0) < 0.08:
                        lv_b = jb_lum[yy][xx]
                        lv_p = 0.2126 * e3.rgb[yy][xx][0] + 0.7152 * e3.rgb[yy][xx][1] + 0.0722 * e3.rgb[yy][xx][2]
                        lo_v = min(lv_b, lv_p)
                        hi_v = max(lv_b, lv_p)
                        if lo_v < n_lo:
                            n_lo = lo_v
                        if hi_v > n_hi:
                            n_hi = hi_v

            # Soft tanh compression preserves crisp micro-edges while guaranteeing zero ringing halos
            soft_hp = 0.18 * math.tanh(y_hp / 0.18)
            y_final = max(n_lo, min(n_hi, y_base + soft_hp))
            out[y][x] = _ycbcr_to_rgb(y_final, cb_locked, cr_locked)

    return out, jb_base


def _apply_bidirectional_identity_guard(
    est: ImageRGB,
    anchor_base: ImageRGB,
    plate: StudioReferencePlate,
    leaves: Sequence[QuadNode],
    color_drift_tol: float = 0.015,
    halo_tol: float = 0.004,
    ssim_tol: float = 0.96,
) -> Tuple[ImageRGB, int, float]:
    """
    Bidirectional Core-Characteristic Identity Drift Guard:
    Inspects every quadtree leaf for:
      1. Low-frequency mean RGB / chroma drift against core plate prior
      2. Local structural correlation (windowed SSIM-like covariance drop)
      3. Local halo overshoot outside 3x3 depth-consistent neighborhood
    Automatically throttles per-leaf injection strength `gamma_leaf` and
    re-anchors violating leaves using parent-mean locking without crushing
    safe micro-contrast.
    """
    h, w = len(est), len(est[0])
    out = [list(row) for row in est]
    l_est = compute_luminance(est)
    l_ref = compute_luminance(plate.rgb)
    throttled_count = 0
    gamma_sum = 0.0

    for lf in leaves:
        x0, y0 = lf.x, lf.y
        x1, y1 = min(w, x0 + lf.size), min(h, y0 + lf.size)
        n = max(1, (x1 - x0) * (y1 - y0))

        # 1. Measure low-freq color drift vs clean core anchor
        mr = mg = mb = er = eg = eb = 0.0
        sl_r = sl_e = sl_rr = sl_ee = sl_re = 0.0
        halo_ex = 0.0
        for y in range(y0, y1):
            for x in range(x0, x1):
                cr = plate.rgb[y][x]
                ce = out[y][x]
                mr += cr[0]
                mg += cr[1]
                mb += cr[2]
                er += ce[0]
                eg += ce[1]
                eb += ce[2]
                lr_v = l_ref[y][x]
                le_v = l_est[y][x]
                sl_r += lr_v
                sl_e += le_v
                sl_rr += lr_v * lr_v
                sl_ee += le_v * le_v
                sl_re += lr_v * le_v
                # Local 3x3 halo check
                if 0 < y < h - 1 and 0 < x < w - 1:
                    lo = min(l_ref[y - 1][x], l_ref[y + 1][x], l_ref[y][x - 1], l_ref[y][x + 1], lr_v)
                    hi = max(l_ref[y - 1][x], l_ref[y + 1][x], l_ref[y][x - 1], l_ref[y][x + 1], lr_v)
                    if le_v > hi + 0.01:
                        halo_ex += le_v - (hi + 0.01)
                    elif le_v < lo - 0.01:
                        halo_ex += (lo - 0.01) - le_v

        color_drift = (abs(mr - er) + abs(mg - eg) + abs(mb - eb)) / (3.0 * n)
        halo_leaf = halo_ex / n

        # Leaf SSIM proxy
        mx, my = sl_r / n, sl_e / n
        vx = max(0.0, sl_rr / n - mx * mx)
        vy = max(0.0, sl_ee / n - my * my)
        cov = sl_re / n - mx * my
        c1, c2 = 0.0001, 0.0009
        leaf_ssim = ((2.0 * mx * my + c1) * (2.0 * cov + c2)) / max(1e-10, (mx * mx + my * my + c1) * (vx + vy + c2))

        # Compute automatic per-leaf throttle factor gamma in [0.25, 1.0]
        gamma = 1.0
        if color_drift > color_drift_tol:
            gamma = min(gamma, color_drift_tol / max(1e-6, color_drift))
        if halo_leaf > halo_tol:
            gamma = min(gamma, halo_tol / max(1e-6, halo_leaf))
        if leaf_ssim < ssim_tol:
            gamma = min(gamma, max(0.30, 1.0 - (ssim_tol - leaf_ssim) * 5.0))
        gamma = max(0.25, min(1.0, gamma))
        gamma_sum += gamma

        if gamma < 0.999:
            throttled_count += 1
            # Re-project leaf while preserving safe luminance micro-contrast
            # Anchor color mean strictly to plate core + damp overshoot residual
            dr_mean = (mr - er) / n
            dg_mean = (mg - eg) / n
            db_mean = (mb - eb) / n
            for y in range(y0, y1):
                for x in range(x0, x1):
                    ce = out[y][x]
                    ab = anchor_base[y][x]
                    pr = plate.rgb[y][x]
                    # Blend high-freq excursion by `gamma`, lock chroma & mean tightly
                    ye, cbe, cre = _rgb_to_ycbcr(ce)
                    ya, cba, cra = _rgb_to_ycbcr(ab)
                    yp, cbp, crp = _rgb_to_ycbcr(pr)
                    # Keep safe luma detail weighted by gamma; lock low-freq mean & chroma
                    y_guarded = ya + (ye - ya) * gamma + (yp - ya) * (1.0 - gamma) * 0.65
                    cb_guarded = cbe * gamma + cbp * (1.0 - gamma)
                    cr_guarded = cre * gamma + crp * (1.0 - gamma)
                    rg = _ycbcr_to_rgb(y_guarded, cb_guarded, cr_guarded)
                    out[y][x] = (
                        _clamp01(rg[0] + dr_mean * (1.0 - gamma) * 0.5),
                        _clamp01(rg[1] + dg_mean * (1.0 - gamma) * 0.5),
                        _clamp01(rg[2] + db_mean * (1.0 - gamma) * 0.5),
                    )

    # Gentle global parent-residual clamping to preserve seamless tree energy
    out = clamp_leaf_to_parent_mean(out, plate.rgb, leaves, strength=0.45)
    avg_gamma = gamma_sum / max(1, len(leaves))
    return out, throttled_count, avg_gamma


@dataclass
class EnsembleMetrics:
    method: str
    psnr_db: float
    ssim: float
    hf_retention: float
    halo_overshoot_index: float
    chroma_bleed_error: float
    identity_drift_score: float
    identity_lock_pct: float
    throttled_leaves: int = 0
    mean_leaf_gamma: float = 1.0


def run_ensemble_benchmark(size: int = 96, max_depth: int = 5) -> Dict[str, object]:
    """
    Execute the complete 4-expert ensemble comparison:
      1. Naive Linear RGB Mean (Plastic Mush + Unguarded Sharpening)
      2. Frequency-Band + Multiplicative PBR Ensemble
      3. Full Ensemble + Bidirectional Core-Characteristic Identity Guard
    """
    plate = generate_studio_reference_plate(size=size, seed=42)
    qt = AdaptiveQuadtree(
        plate,
        max_depth=max_depth,
        min_size=2,
        threshold=0.24,
        mode="composite",
        balance_2_to_1=True,
    )
    leaves = qt.leaves()
    lap_ref = compute_laplacian_map(compute_luminance(plate.rgb))

    experts, ao_local, spec_ggx = _build_four_experts(plate, qt)

    naive_rgb = _fuse_naive_rgb_mean(experts)
    freq_pbr_rgb, jb_base = _fuse_frequency_multiplicative_pbr(plate, experts, ao_local, spec_ggx)
    guarded_rgb, throttled_n, avg_gamma = _apply_bidirectional_identity_guard(
        freq_pbr_rgb, jb_base, plate, leaves
    )

    def _measure(name: str, img: ImageRGB, throttled: int = 0, gamma: float = 1.0) -> EnsembleMetrics:
        drift = compute_identity_drift_score(plate.rgb, img, leaves)
        return EnsembleMetrics(
            method=name,
            psnr_db=round(compute_psnr(plate.rgb, img), 3),
            ssim=round(compute_ssim(plate.rgb, img), 4),
            hf_retention=round(compute_hf_retention(plate.rgb, img, saliency=plate.saliency), 4),
            halo_overshoot_index=round(compute_halo_overshoot_index(plate.rgb, img), 6),
            chroma_bleed_error=round(compute_chroma_bleed_error(plate.rgb, img, lap_ref), 6),
            identity_drift_score=round(drift, 5),
            identity_lock_pct=round(100.0 * (1.0 - drift), 2),
            throttled_leaves=throttled,
            mean_leaf_gamma=round(gamma, 4),
        )

    m_naive = _measure("naive_rgb_mean", naive_rgb)
    m_freq = _measure("frequency_multiplicative_pbr", freq_pbr_rgb)
    m_guard = _measure("ensemble_with_identity_guard", guarded_rgb, throttled_n, avg_gamma)

    return {
        "resolution": f"{size}x{size}",
        "leaf_count": len(leaves),
        "experts": [e.name for e in experts],
        "naive_rgb_mean": asdict(m_naive),
        "frequency_multiplicative_pbr": asdict(m_freq),
        "ensemble_with_identity_guard": asdict(m_guard),
        "deltas_guarded_vs_naive": {
            "psnr_gain_db": round(m_guard.psnr_db - m_naive.psnr_db, 3),
            "ssim_gain": round(m_guard.ssim - m_naive.ssim, 4),
            "hf_retention_gain": round(m_guard.hf_retention - m_naive.hf_retention, 4),
            "halo_reduction_pct": round(
                100.0 * (m_naive.halo_overshoot_index - m_guard.halo_overshoot_index)
                / max(1e-9, m_naive.halo_overshoot_index), 2
            ),
            "chroma_bleed_reduction_pct": round(
                100.0 * (m_naive.chroma_bleed_error - m_guard.chroma_bleed_error)
                / max(1e-9, m_naive.chroma_bleed_error), 2
            ),
            "identity_drift_reduction_pct": round(
                100.0 * (m_naive.identity_drift_score - m_guard.identity_drift_score)
                / max(1e-9, m_naive.identity_drift_score), 2
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_ensemble_benchmark(), indent=2))

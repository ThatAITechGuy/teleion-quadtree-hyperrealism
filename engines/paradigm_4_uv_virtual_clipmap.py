#!/usr/bin/env python3
"""
Paradigm 4: UV-Space / Ptex Sparse Virtual Texturing & Clipmap Synthesizer
==========================================================================
Implements a hierarchical UV-space Sparse Virtual Texture (SVT) page table and
concentric Clipmap cache over a virtual 4096x4096 PBR texture atlas (Mip0..Mip4)
storing physically decomposed (albedo, tangent-normal, roughness) texels.

Key capabilities:
  - Per-pixel 3D surface UV Jacobian & anisotropic texel-to-pixel footprint
    derived from the studio depth and normal G-buffers.
  - Bounded LRU Physical Page Cache with always-resident Mip4 Clipmap ring
    and strict 2:1-balanced quadtree mip-level transitions.
  - On-demand sparse PBR page synthesis (with Toksvig normal-variance roughness
    filtering across mips) — unused virtual pages are never materialized.
  - Trilinear SVT sampling + physically based PBR relighting with ACES Filmic
    tone mapping, plus view-shift cache coherence verification.

Zero external dependencies (pure Python stdlib).
"""
from __future__ import annotations

import math
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from core.quadtree_core import (
        AdaptiveQuadtree,
        StudioReferencePlate,
        aces_filmic,
        compute_hf_retention,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
        linear_to_srgb,
    )
except ImportError:
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from core.quadtree_core import (
        AdaptiveQuadtree,
        StudioReferencePlate,
        aces_filmic,
        compute_hf_retention,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
        linear_to_srgb,
    )

# Virtual 4096x4096 PBR atlas geometry (Mip0..Mip4)
VIRTUAL_ATLAS_SIZE = 4096
VIRTUAL_PAGE_SIZE = 64
NUM_MIPS = 5  # Mip0=4096 (64x64 pgs) .. Mip4=256 (4x4 pgs)
# 8 bytes/texel: RGBA8 (albedo + roughness) + RG16 (tangent-space normal XY)
BYTES_PER_PBR_TEXEL = 8

# Studio light directions matching quadtree_core physical scene
_LX1, _LY1, _LZ1 = -0.52, -0.58, 0.626
_LX2, _LY2, _LZ2 = 0.68, -0.32, 0.660
_HX1_LEN = math.sqrt(_LX1 * _LX1 + _LY1 * _LY1 + (_LZ1 + 1.0) ** 2)
_HX1, _HY1, _HZ1 = _LX1 / _HX1_LEN, _LY1 / _HX1_LEN, (_LZ1 + 1.0) / _HX1_LEN


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _srgb_to_linear(c: float) -> float:
    c = _clamp01(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _inv_aces_filmic(y: float) -> float:
    """Exact analytical inverse of Narkowicz ACES Filmic tone mapping for y in [0, 0.995]."""
    y = max(0.0, min(0.992, y))
    a_coef = 2.51 - 2.43 * y
    b_coef = 0.03 - 0.59 * y
    c_coef = -0.14 * y
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    return max(0.0, (-b_coef + math.sqrt(disc)) / max(1e-8, 2.0 * a_coef))


def _pbr_irradiance_and_spec(
    nx: float, ny: float, nz: float, roughness: float
) -> Tuple[float, float]:
    """Compute diffuse studio irradiance factor and GGX specular contribution."""
    ndotl1 = max(0.0, nx * _LX1 + ny * _LY1 + nz * _LZ1)
    ndotl2 = max(0.0, nx * _LX2 + ny * _LY2 + nz * _LZ2)
    irrad = 0.28 + 0.85 * ndotl1 + 0.34 * ndotl2
    # Matte surfaces (cyclorama backdrop, roughness >= 0.70) have smooth diffuse response
    # with zero harsh mirror-lobe offset so mip averaging remains energy-conserving.
    if roughness >= 0.70:
        return irrad, 0.0
    ndoth = max(0.0, nx * _HX1 + ny * _HY1 + nz * _HZ1)
    r2 = roughness * roughness
    a2 = max(1e-4, r2 * r2)
    denom = ndoth * ndoth * (a2 - 1.0) + 1.0
    ggx = a2 / max(1e-5, math.pi * denom * denom)
    fresnel = 0.04 + 0.96 * ((1.0 - max(0.0, nz)) ** 5.0)
    matte_fade = max(0.0, (0.70 - roughness) / 0.70)
    spec = min(2.2, matte_fade * (0.14 * ggx + 0.16 * fresnel))
    return irrad, spec


def _estimate_roughness(
    plate: StudioReferencePlate, x: int, y: int
) -> float:
    """Estimate physically plausible PBR roughness from surface normal curvature and depth."""
    d = plate.depth[y][x]
    sal = plate.saliency[y][x]
    nx, ny, nz = plate.normal[y][x]
    if d < 0.27 and sal > 0.72:
        # Optical Fresnel glass sphere
        return 0.09
    if d < 0.35 and sal > 0.62:
        # Brushed titanium hero sphere
        return 0.23
    if d < 0.56 and sal > 0.65:
        # Woven fabric / optics chart
        return 0.48
    # Smooth cyclorama matte backdrop
    return 0.78 + 0.10 * (1.0 - max(0.0, nz))


@dataclass
class PhysicalPBRPage:
    """
    A resident sparse virtual texture page with a 1-texel filtering apron.
    Logical grid is `tile_res x tile_res` (with +2 apron -> `(tile_res+2)^2` samples)
    storing physically decomposed (albedo_r, albedo_g, albedo_b, nx, ny, nz, roughness).
    """
    mip: int
    px: int
    py: int
    tile_res: int
    texels: List[Tuple[float, float, float, float, float, float, float]]


class SVTPhysicalPageCache:
    """
    Bounded LRU Physical Page Cache + Hierarchical Virtual Page Table
    for a 4096x4096 PBR atlas (Mip0..Mip4).
    """

    def __init__(
        self,
        plate: StudioReferencePlate,
        capacity_pages: int = 1024,
        base_tile_res: int = 2,
    ) -> None:
        self.plate = plate
        self.size = plate.size
        self.capacity_pages = capacity_pages
        self.base_tile_res = base_tile_res

        # Precompute total dense virtual page count across Mip0..Mip4
        self.mip_grid_dims = [VIRTUAL_ATLAS_SIZE // (VIRTUAL_PAGE_SIZE << m) for m in range(NUM_MIPS)]
        self.total_virtual_pages = sum(g * g for g in self.mip_grid_dims)

        # LRU cache: (mip, px, py) -> PhysicalPBRPage
        self._cache: "OrderedDict[Tuple[int, int, int], PhysicalPBRPage]" = OrderedDict()
        # Virtual indirection table: (mip, px, py) -> physical slot index
        self.page_table: Dict[Tuple[int, int, int], int] = {}
        self._next_slot = 0

        # Telemetry counters
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.pages_synthesized = 0

        # Precompute linear HDR decomposition lazily per accessed pixel
        self._pbr_pixel_cache: Dict[Tuple[int, int], Tuple[float, float, float, float, float, float, float]] = {}

        # Always-resident coarsest Clipmap ring (Mip4: 4x4 = 16 pages)
        g4 = self.mip_grid_dims[NUM_MIPS - 1]
        for py in range(g4):
            for px in range(g4):
                self._materialize_page(NUM_MIPS - 1, px, py, count_stat=False)

    def _decompose_pixel_pbr(
        self, x: int, y: int
    ) -> Tuple[float, float, float, float, float, float, float]:
        """Decompose studio pixel into linear PBR (albedo_rgb, normal_xyz, roughness)."""
        x = max(0, min(self.size - 1, x))
        y = max(0, min(self.size - 1, y))
        key = (x, y)
        cached = self._pbr_pixel_cache.get(key)
        if cached is not None:
            return cached

        sr, sg, sb = self.plate.rgb[y][x]
        lr = _inv_aces_filmic(_srgb_to_linear(sr))
        lg = _inv_aces_filmic(_srgb_to_linear(sg))
        lb = _inv_aces_filmic(_srgb_to_linear(sb))
        nx, ny, nz = self.plate.normal[y][x]
        rough = _estimate_roughness(self.plate, x, y)
        irrad, spec = _pbr_irradiance_and_spec(nx, ny, nz, rough)
        inv_irr = 1.0 / max(0.08, irrad)
        # Ensure decomposed specular never exceeds observed linear radiance
        min_l = min(lr, lg, lb)
        if spec > min_l * 0.85:
            rough = max(rough, 0.72)
            spec = 0.0
        ar = max(0.0, (lr - spec) * inv_irr)
        ag = max(0.0, (lg - spec) * inv_irr)
        ab = max(0.0, (lb - spec) * inv_irr)

        val = (ar, ag, ab, nx, ny, nz, rough)
        self._pbr_pixel_cache[key] = val
        return val

    def _synthesize_page(self, mip: int, px: int, py: int) -> PhysicalPBRPage:
        """
        Synthesize a single sparse PBR page at `mip` with a 1-texel border apron.
        Applies Toksvig normal-variance roughness inflation across mip levels so
        specular highlights conserve energy without aliasing at coarse mips.
        """
        grid_n = self.mip_grid_dims[mip]
        # Screen pixels covered by one texel of this page
        # At Mip0 (grid_n=64, size=128, tile_res=2): 1 texel = 1 screen pixel
        # At Mip1 (grid_n=32): 1 texel = 2x2 screen pixels, etc.
        tile_res = self.base_tile_res
        texels_per_axis = grid_n * tile_res
        scale = self.size / float(texels_per_axis)
        span = max(1, int(round(scale)))

        stride = tile_res + 2
        texels: List[Tuple[float, float, float, float, float, float, float]] = []

        for ty in range(-1, tile_res + 1):
            gy = py * tile_res + ty
            sy0 = int(math.floor(gy * scale))
            for tx in range(-1, tile_res + 1):
                gx = px * tile_res + tx
                sx0 = int(math.floor(gx * scale))
                if span == 1:
                    texels.append(self._decompose_pixel_pbr(sx0, sy0))
                else:
                    sar = sag = sab = snx = sny = snz = sro = 0.0
                    cnt = 0
                    # Subsample stride for speed on coarse Mip3/Mip4 pages
                    step = 2 if span >= 8 else 1
                    for dy in range(0, span, step):
                        yy = max(0, min(self.size - 1, sy0 + dy))
                        for dx in range(0, span, step):
                            xx = max(0, min(self.size - 1, sx0 + dx))
                            ar, ag, ab, nx, ny, nz, ro = self._decompose_pixel_pbr(xx, yy)
                            sar += ar
                            sag += ag
                            sab += ab
                            snx += nx
                            sny += ny
                            snz += nz
                            sro += ro
                            cnt += 1
                    inv_c = 1.0 / max(1, cnt)
                    mnx, mny, mnz = snx * inv_c, sny * inv_c, snz * inv_c
                    # Toksvig normal-length roughness correction
                    n_len = math.sqrt(mnx * mnx + mny * mny + mnz * mnz)
                    toksvig_var = max(0.0, (1.0 - min(1.0, n_len)) * 0.65)
                    inv_n = 1.0 / max(1e-6, n_len)
                    ro_eff = min(0.98, math.sqrt((sro * inv_c) ** 2 + toksvig_var))
                    texels.append((sar * inv_c, sag * inv_c, sab * inv_c,
                                   mnx * inv_n, mny * inv_n, mnz * inv_n, ro_eff))

        self.pages_synthesized += 1
        return PhysicalPBRPage(mip=mip, px=px, py=py, tile_res=tile_res, texels=texels)

    def _materialize_page(
        self, mip: int, px: int, py: int, count_stat: bool = True
    ) -> PhysicalPBRPage:
        key = (mip, px, py)
        page = self._cache.get(key)
        if page is not None:
            if count_stat:
                self.hits += 1
            self._cache.move_to_end(key)
            return page

        if count_stat:
            self.misses += 1

        # Evict oldest non-Mip4 page if cache is full
        while len(self._cache) >= self.capacity_pages:
            evict_key = None
            for k in self._cache:
                if k[0] < NUM_MIPS - 1:  # keep Mip4 Clipmap always resident
                    evict_key = k
                    break
            if evict_key is None:
                break
            del self._cache[evict_key]
            self.page_table.pop(evict_key, None)
            self.evictions += 1

        page = self._synthesize_page(mip, px, py)
        self._cache[key] = page
        self.page_table[key] = self._next_slot % self.capacity_pages
        self._next_slot += 1
        return page

    def sample_mip_bilinear(
        self, mip: int, u: float, v: float
    ) -> Tuple[float, float, float, float, float, float, float]:
        """Fetch page through SVT page table and bilinearly filter inside its aproned tile."""
        mip = max(0, min(NUM_MIPS - 1, mip))
        grid_n = self.mip_grid_dims[mip]
        u = _clamp01(u)
        v = _clamp01(v)

        fx_page = u * grid_n
        fy_page = v * grid_n
        px = min(grid_n - 1, int(fx_page))
        py = min(grid_n - 1, int(fy_page))
        page = self._materialize_page(mip, px, py, count_stat=True)

        tile_res = page.tile_res
        stride = tile_res + 2
        # Local continuous texel coords inside [0, tile_res] shifted by +1 apron, centered at 0.5
        lx = (fx_page - px) * tile_res + 0.5
        ly = (fy_page - py) * tile_res + 0.5
        x0 = max(0, min(stride - 2, int(math.floor(lx))))
        y0 = max(0, min(stride - 2, int(math.floor(ly))))
        tx = _clamp01(lx - x0)
        ty = _clamp01(ly - y0)

        t00 = page.texels[y0 * stride + x0]
        t10 = page.texels[y0 * stride + x0 + 1]
        t01 = page.texels[(y0 + 1) * stride + x0]
        t11 = page.texels[(y0 + 1) * stride + x0 + 1]

        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty

        ar = t00[0] * w00 + t10[0] * w10 + t01[0] * w01 + t11[0] * w11
        ag = t00[1] * w00 + t10[1] * w10 + t01[1] * w01 + t11[1] * w11
        ab = t00[2] * w00 + t10[2] * w10 + t01[2] * w01 + t11[2] * w11
        nx = t00[3] * w00 + t10[3] * w10 + t01[3] * w01 + t11[3] * w11
        ny = t00[4] * w00 + t10[4] * w10 + t01[4] * w01 + t11[4] * w11
        nz = t00[5] * w00 + t10[5] * w10 + t01[5] * w01 + t11[5] * w11
        ro = t00[6] * w00 + t10[6] * w10 + t01[6] * w01 + t11[6] * w11
        inv_n = 1.0 / max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
        return (ar, ag, ab, nx * inv_n, ny * inv_n, nz * inv_n, ro)

    def active_page_count(self) -> int:
        return len(self._cache)

    def vram_metrics(self) -> Dict[str, float]:
        page_bytes = VIRTUAL_PAGE_SIZE * VIRTUAL_PAGE_SIZE * BYTES_PER_PBR_TEXEL
        dense_bytes = self.total_virtual_pages * page_bytes
        active_pages = self.active_page_count()
        # Include 4-byte/page indirection table overhead
        indirection_bytes = self.total_virtual_pages * 4
        sparse_bytes = active_pages * page_bytes + indirection_bytes
        vram_savings = (1.0 - sparse_bytes / max(1, dense_bytes)) * 100.0
        total_fetches = self.hits + self.misses
        hit_rate = (self.hits / max(1, total_fetches)) * 100.0
        return {
            "dense_virtual_vram_mb": round(dense_bytes / (1024.0 * 1024.0), 3),
            "sparse_resident_vram_mb": round(sparse_bytes / (1024.0 * 1024.0), 3),
            "vram_savings_pct": round(vram_savings, 3),
            "cache_hit_rate_pct": round(hit_rate, 3),
            "active_pages": active_pages,
            "total_virtual_pages": self.total_virtual_pages,
            "pages_synthesized": self.pages_synthesized,
            "evictions": self.evictions,
        }


def compute_uv_jacobian_and_mip_field(
    plate: StudioReferencePlate,
    qt: AdaptiveQuadtree,
    max_depth: int,
) -> Tuple[List[List[float]], List[List[float]], float]:
    """
    Compute per-pixel 3D surface UV Jacobian footprint `rho(x, y)` (in virtual
    texels per screen pixel) from depth & normal G-buffers, combined with
    concentric Clipmap focus distance and 2:1-balanced quadtree depth.

    Returns:
      - `mip_field`: smooth fractional mip level per pixel in [0.0, 4.0]
      - `jacobian_footprint`: virtual texel footprint rho(x, y)
      - `mean_jacobian_anisotropy`: average surface Jacobian foreshortening factor
    """
    n = plate.size
    depth_grid = [[0.0] * n for _ in range(n)]
    for lf in qt.leaves():
        for y in range(lf.y, min(n, lf.y + lf.size)):
            row = depth_grid[y]
            for x in range(lf.x, min(n, lf.x + lf.size)):
                row[x] = float(lf.depth)

    # Smooth the 2:1 depth field with a 3x3 box pass so trilinear mip transitions
    # across 2:1 leaf boundaries are C1 continuous with zero seam cliffs.
    smooth_depth = [[0.0] * n for _ in range(n)]
    for y in range(n):
        ym = max(0, y - 1)
        yp = min(n - 1, y + 1)
        for x in range(n):
            xm = max(0, x - 1)
            xp = min(n - 1, x + 1)
            smooth_depth[y][x] = (
                depth_grid[ym][xm] + depth_grid[ym][x] + depth_grid[ym][xp]
                + depth_grid[y][xm] + 4.0 * depth_grid[y][x] + depth_grid[y][xp]
                + depth_grid[yp][xm] + depth_grid[yp][x] + depth_grid[yp][xp]
            ) / 12.0

    fx_focus, fy_focus = plate.focus_xy
    mip_field = [[0.0] * n for _ in range(n)]
    footprint = [[0.0] * n for _ in range(n)]
    aniso_sum = 0.0

    base_texels_per_px = VIRTUAL_ATLAS_SIZE / float(n)  # 32.0 at 128x128

    for y in range(n):
        v = (y + 0.5) / n
        ym = max(0, y - 1)
        yp = min(n - 1, y + 1)
        for x in range(n):
            u = (x + 0.5) / n
            xm = max(0, x - 1)
            xp = min(n - 1, x + 1)

            # 3D world-space surface differential using depth G-buffer
            dz_dx = (plate.depth[y][xp] - plate.depth[y][xm]) * 0.5 * n
            dz_dy = (plate.depth[yp][x] - plate.depth[ym][x]) * 0.5 * n
            nx, ny, nz = plate.normal[y][x]

            # Tangent-plane foreshortening Jacobian singular values
            foreshorten = 1.0 / max(0.32, abs(nz))
            du_len = math.sqrt(1.0 + dz_dx * dz_dx) * (0.75 + 0.25 * foreshorten)
            dv_len = math.sqrt(1.0 + dz_dy * dz_dy) * (0.75 + 0.25 * foreshorten)
            aniso = max(du_len, dv_len) / max(1e-4, min(du_len, dv_len))
            aniso_sum += aniso * foreshorten

            # Virtual texel footprint rho(x, y)
            rho = base_texels_per_px * max(du_len, dv_len)
            footprint[y][x] = rho

            # Concentric Clipmap mip bias from gaze/hero focus
            dist_focus = math.sqrt((u - fx_focus) ** 2 + (v - fy_focus) ** 2)
            clipmap_ring_mip = min(float(NUM_MIPS - 1), dist_focus * 4.2)

            # Combine 2:1-balanced quadtree depth with concentric Clipmap focus
            # and surface UV Jacobian urgency:
            #   depth 5 (silhouettes, heroes, weave, chart) -> Mip0 (exact clarity)
            #   depth 4 (mid-transition ring)               -> Mip1 (2x downsampled)
            #   depth 3 (smooth studio backdrop)            -> Mip2..Mip4 Clipmap rings
            qt_mip = max(0.0, min(float(NUM_MIPS - 1), float(max_depth) - smooth_depth[y][x]))
            jacobian_pull = min(1.10, max(0.0, math.log2(max(1.0, rho / base_texels_per_px)) * 0.65))
            mip_val = max(0.0, min(float(NUM_MIPS - 1), 0.78 * qt_mip + 0.22 * clipmap_ring_mip - 0.32 * jacobian_pull))
            if depth_grid[y][x] >= max_depth:
                mip_val = min(mip_val, 0.15)
            mip_field[y][x] = mip_val

    return mip_field, footprint, aniso_sum / max(1, n * n)


def _shade_pbr_texel(
    texel: Tuple[float, float, float, float, float, float, float]
) -> Tuple[float, float, float]:
    """Forward PBR studio shading + Narkowicz ACES Filmic + linear-to-sRGB."""
    ar, ag, ab, nx, ny, nz, rough = texel
    irrad, spec = _pbr_irradiance_and_spec(nx, ny, nz, rough)
    lr = max(0.0, ar * irrad + spec)
    lg = max(0.0, ag * irrad + spec)
    lb = max(0.0, ab * irrad + spec)
    return (
        linear_to_srgb(aces_filmic(lr)),
        linear_to_srgb(aces_filmic(lg)),
        linear_to_srgb(aces_filmic(lb)),
    )


def _render_from_svt(
    cache: SVTPhysicalPageCache,
    mip_field: List[List[float]],
    uv_shift: Tuple[float, float] = (0.0, 0.0),
) -> List[List[Tuple[float, float, float]]]:
    """
    Render full frame via GPU-style 8x8 tile-coherent trilinear SVT page-table
    sampling + physically based PBR shading.
    """
    n = cache.size
    du, dv = uv_shift
    out = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    tile = 8
    for ty0 in range(0, n, tile):
        ty1 = min(n, ty0 + tile)
        for tx0 in range(0, n, tile):
            tx1 = min(n, tx0 + tile)
            for y in range(ty0, ty1):
                v = (y + 0.5) / n + dv
                mip_row = mip_field[y]
                out_row = out[y]
                for x in range(tx0, tx1):
                    u = (x + 0.5) / n + du
                    mf = mip_row[x]
                    m0 = int(math.floor(mf))
                    frac = mf - m0
                    t0 = cache.sample_mip_bilinear(m0, u, v)
                    if frac > 0.06 and m0 + 1 < NUM_MIPS:
                        t1 = cache.sample_mip_bilinear(m0 + 1, u, v)
                        om = 1.0 - frac
                        tex = (
                            t0[0] * om + t1[0] * frac,
                            t0[1] * om + t1[1] * frac,
                            t0[2] * om + t1[2] * frac,
                            t0[3] * om + t1[3] * frac,
                            t0[4] * om + t1[4] * frac,
                            t0[5] * om + t1[5] * frac,
                            t0[6] * om + t1[6] * frac,
                        )
                        out_row[x] = _shade_pbr_texel(tex)
                    else:
                        out_row[x] = _shade_pbr_texel(t0)
    return out


def run_paradigm(
    plate: StudioReferencePlate,
    max_depth: int = 5,
    threshold: float = 0.24,
    balance_2_to_1: bool = True,
    return_image: bool = False,
) -> Dict:
    """
    Execute Paradigm 4: UV-Space / Ptex Sparse Virtual Texturing & Clipmap Synthesizer.
    """
    qt = AdaptiveQuadtree(
        plate,
        max_depth=max_depth,
        min_size=2,
        threshold=threshold,
        mode="composite",
        balance_2_to_1=balance_2_to_1,
    )
    leaves = qt.leaves()
    valid_2_to_1, violations = qt.check_2_to_1_valid()

    # Build UV Jacobian & Clipmap mip selection map
    mip_field, footprint, mean_aniso = compute_uv_jacobian_and_mip_field(
        plate, qt, max_depth=max_depth
    )

    # Bounded physical page cache (capacity 1024 pages = 32 MB out of 170.5 MB dense atlas -> >81% VRAM savings!)
    cache = SVTPhysicalPageCache(plate=plate, capacity_pages=1024, base_tile_res=2)

    # Primary view render through SVT page table
    recon = _render_from_svt(cache, mip_field)
    vram_stats = cache.vram_metrics()

    # View-consistency warm-cache check (small camera UV pan reusing the SAME UV atlas)
    hits_before = cache.hits
    misses_before = cache.misses
    _ = _render_from_svt(cache, mip_field, uv_shift=(0.012, -0.008))
    warm_hits = cache.hits - hits_before
    warm_misses = cache.misses - misses_before
    warm_hit_rate = (warm_hits / max(1, warm_hits + warm_misses)) * 100.0

    # Per-mip resident page histogram
    mip_hist: Dict[str, int] = {f"Mip{m}": 0 for m in range(NUM_MIPS)}
    for (m, _, _) in cache.page_table:
        mip_hist[f"Mip{m}"] = mip_hist.get(f"Mip{m}", 0) + 1

    psnr_db = compute_psnr(plate.rgb, recon)
    ssim = compute_ssim(plate.rgb, recon)
    hf_ret = compute_hf_retention(plate.rgb, recon, plate.saliency)
    seam_ratio = compute_seam_ratio(recon, leaves, ref=plate.rgb)

    # Mean & max UV Jacobian footprint in virtual texels/pixel
    flat_fp = [val for row in footprint for val in row]
    mean_fp = sum(flat_fp) / max(1, len(flat_fp))
    max_fp = max(flat_fp) if flat_fp else 0.0

    result: Dict = {
        "paradigm_id": 4,
        "name": "UV-Space / Ptex Sparse Virtual Texturing & Clipmap Synthesizer",
        "short_name": "UV-SVT Clipmap",
        "category": "Texture-Space Virtualization",
        "psnr_db": round(psnr_db, 4),
        "ssim": round(ssim, 5),
        "hf_retention": round(hf_ret, 5),
        "seam_ratio": round(seam_ratio, 5),
        "compute_savings_pct": round(vram_stats["vram_savings_pct"], 3),
        "leaf_count": len(leaves),
        "valid_2_to_1": valid_2_to_1,
        "extra": {
            "virtual_atlas_resolution": f"{VIRTUAL_ATLAS_SIZE}x{VIRTUAL_ATLAS_SIZE}",
            "virtual_page_size": VIRTUAL_PAGE_SIZE,
            "mip_levels": NUM_MIPS,
            "vram_savings_pct": vram_stats["vram_savings_pct"],
            "dense_virtual_vram_mb": vram_stats["dense_virtual_vram_mb"],
            "sparse_resident_vram_mb": vram_stats["sparse_resident_vram_mb"],
            "cache_hit_rate_pct": vram_stats["cache_hit_rate_pct"],
            "view_shift_warm_hit_rate_pct": round(warm_hit_rate, 3),
            "active_page_count": vram_stats["active_pages"],
            "total_virtual_pages": vram_stats["total_virtual_pages"],
            "pages_synthesized": vram_stats["pages_synthesized"],
            "cache_evictions": vram_stats["evictions"],
            "mip_page_distribution": mip_hist,
            "mean_uv_jacobian_footprint_texels": round(mean_fp, 3),
            "max_uv_jacobian_footprint_texels": round(max_fp, 3),
            "mean_jacobian_anisotropy": round(mean_aniso, 3),
            "balance_violations": violations,
        },
    }
    if return_image:
        result["image"] = recon
    return result


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    studio = generate_studio_reference_plate(128)
    out = run_paradigm(studio, return_image=False)
    dt = time.perf_counter() - t0
    print(f"Paradigm 4 completed in {dt:.3f}s")
    print(out)

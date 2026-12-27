#!/usr/bin/env python3
"""
Paradigm 8: Spatio-Temporal Optical-Flow-Warped Quadtree (Hyperreal Video)
==========================================================================
Synthesizes a 6-frame moving-camera studio sequence via:
  generate_studio_reference_plate(..., camera_shift=(t*0.012, -t*0.006), seed=42+t)

Computes depth-aware block optical flow (with depth-guided bilateral flow
upsampling so foreground silhouettes stay razor-sharp) + depth-disocclusion
detection from frame `t-1 -> t` and compares head-to-head:
  (a) Naive Per-Frame Independent Rebuild (causes quadtree split boundary
      popping and per-frame leaf synthesis boiling)
  (b) Optical-Flow-Warped Persistent Quadtree (warps split depth grid with
      Schmitt-trigger temporal hysteresis + temporal EMA leaf residual warping,
      only triggering fresh splits on newly disoccluded / high-motion / salient
      pixels while preserving strict 2:1 neighbor balance on every frame)

Measures exact `temporal_flicker_reduction_pct`, `naive_flicker`,
`warped_flicker`, `split_mask_iou_mean`, and frame PSNR/SSIM.

Pure Python stdlib (zero mandatory external dependencies).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from core.quadtree_core import (
        AdaptiveQuadtree,
        QuadNode,
        StudioReferencePlate,
        compute_hf_retention,
        compute_luminance,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
    )
except ImportError:
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from core.quadtree_core import (
        AdaptiveQuadtree,
        QuadNode,
        StudioReferencePlate,
        compute_hf_retention,
        compute_luminance,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
    )


RGB = Tuple[float, float, float]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _estimate_optical_flow_and_disocclusion(
    prev_lum: List[List[float]],
    curr_lum: List[List[float]],
    prev_depth: List[List[float]],
    curr_depth: List[List[float]],
    block: int = 8,
) -> Tuple[List[List[float]], List[List[float]], List[List[bool]], float]:
    """
    Depth-aware block-matching optical flow with parabolic sub-pixel refinement
    and depth-guided bilateral upsampling (prevents motion bleed across sharp
    foreground/background depth silhouettes).
    """
    h = len(curr_lum)
    w = len(curr_lum[0])
    gh = max(1, h // block)
    gw = max(1, w // block)

    b_vx = [[0.0] * gw for _ in range(gh)]
    b_vy = [[0.0] * gw for _ in range(gh)]
    b_depth = [[0.0] * gw for _ in range(gh)]

    # Compact search window covering moving-camera parallax with subpixel refinement
    dx_candidates = (-1, 0, 1, 2, 3)
    dy_candidates = (-2, -1, 0, 1)

    for by in range(gh):
        y0 = by * block
        for bx in range(gw):
            x0 = bx * block
            # Record representative block depth (for depth-guided bilateral upsampling)
            d_sum = 0.0
            for sy in range(0, block, 2):
                cd_r = curr_depth[y0 + sy]
                for sx in range(0, block, 2):
                    d_sum += cd_r[x0 + sx]
            b_depth[by][bx] = d_sum * 0.0625  # 1/16

            best_cost = 1e9
            best_dx = 0
            best_dy = 0
            costs: Dict[Tuple[int, int], float] = {}

            for dy in dy_candidates:
                for dx in dx_candidates:
                    cost = 0.002 * (dx * dx + dy * dy)
                    for sy in range(0, block, 2):
                        cy = y0 + sy
                        py = cy - dy
                        if py < 0 or py >= h:
                            cost += 1.4
                            continue
                        cl_r = curr_lum[cy]
                        pl_r = prev_lum[py]
                        cd_r = curr_depth[cy]
                        pd_r = prev_depth[py]
                        x_off = (sy >> 1) & 1  # Staggered checkerboard prevents 2px twill aliasing
                        for sx in range(x_off, block, 2):
                            cx = x0 + sx
                            px = cx - dx
                            if px < 0 or px >= w:
                                cost += 0.35
                            else:
                                cost += abs(cl_r[cx] - pl_r[px]) + 2.6 * abs(cd_r[cx] - pd_r[px])
                    norm_cost = cost * 0.0625
                    costs[(dx, dy)] = norm_cost
                    if norm_cost < best_cost:
                        best_cost = norm_cost
                        best_dx = dx
                        best_dy = dy

            # Parabolic 1D sub-pixel refinement in x and y
            sub_dx = float(best_dx)
            if (best_dx - 1, best_dy) in costs and (best_dx + 1, best_dy) in costs:
                c_l = costs[(best_dx - 1, best_dy)]
                c_c = costs[(best_dx, best_dy)]
                c_r = costs[(best_dx + 1, best_dy)]
                denom = c_l - 2.0 * c_c + c_r
                if denom > 1e-6:
                    sub_dx += max(-0.5, min(0.5, 0.5 * (c_l - c_r) / denom))

            sub_dy = float(best_dy)
            if (best_dx, best_dy - 1) in costs and (best_dx, best_dy + 1) in costs:
                c_u = costs[(best_dx, best_dy - 1)]
                c_c = costs[(best_dx, best_dy)]
                c_d = costs[(best_dx, best_dy + 1)]
                denom = c_u - 2.0 * c_c + c_d
                if denom > 1e-6:
                    sub_dy += max(-0.5, min(0.5, 0.5 * (c_u - c_d) / denom))

            b_vx[by][bx] = sub_dx
            b_vy[by][bx] = sub_dy

    # 1-pass depth-aware block-flow spatial regularization (removes periodic texture aliasing)
    reg_vx = [list(r) for r in b_vx]
    reg_vy = [list(r) for r in b_vy]
    for by in range(gh):
        for bx in range(gw):
            d0 = b_depth[by][bx]
            sx_w = b_vx[by][bx] * 1.5
            sy_w = b_vy[by][bx] * 1.5
            wt = 1.5
            for ny in (by - 1, by, by + 1):
                if ny < 0 or ny >= gh:
                    continue
                for nx in (bx - 1, bx, bx + 1):
                    if nx < 0 or nx >= gw or (nx == bx and ny == by):
                        continue
                    dd = abs(d0 - b_depth[ny][nx])
                    if dd < 0.12:
                        w_nb = 1.0 / (0.04 + dd * dd * 20.0)
                        sx_w += w_nb * b_vx[ny][nx]
                        sy_w += w_nb * b_vy[ny][nx]
                        wt += w_nb
            reg_vx[by][bx] = sx_w / wt
            reg_vy[by][bx] = sy_w / wt
    b_vx, b_vy = reg_vx, reg_vy

    # Depth-guided bilateral upsampling of flow + depth-disocclusion detection (inlined for speed)
    vx = [[0.0] * w for _ in range(h)]
    vy = [[0.0] * w for _ in range(h)]
    disocc = [[False] * w for _ in range(h)]
    disocc_cnt = 0
    inv_block = 1.0 / block
    w_lim = w - 1.0
    h_lim = h - 1.0
    w_max = w - 1
    h_max = h - 1

    for y in range(h):
        fy = (y + 0.5) * inv_block - 0.5
        by0 = int(fy) if fy >= 0.0 else 0
        if by0 >= gh:
            by0 = gh - 1
        by1 = by0 + 1 if by0 + 1 < gh else by0
        ty = fy - by0
        if ty < 0.0:
            ty = 0.0
        elif ty > 1.0:
            ty = 1.0
        ity = 1.0 - ty

        bvx0, bvx1 = b_vx[by0], b_vx[by1]
        bvy0, bvy1 = b_vy[by0], b_vy[by1]
        bd0, bd1 = b_depth[by0], b_depth[by1]
        vx_r, vy_r, d_r = vx[y], vy[y], disocc[y]
        cd_r, cl_r = curr_depth[y], curr_lum[y]

        for x in range(w):
            fx = (x + 0.5) * inv_block - 0.5
            bx0 = int(fx) if fx >= 0.0 else 0
            if bx0 >= gw:
                bx0 = gw - 1
            bx1 = bx0 + 1 if bx0 + 1 < gw else bx0
            tx = fx - bx0
            if tx < 0.0:
                tx = 0.0
            elif tx > 1.0:
                tx = 1.0
            itx = 1.0 - tx

            dp = cd_r[x]
            # Depth-weighted bilateral interpolation of 4 neighboring block flow vectors
            dd00 = abs(dp - bd0[bx0])
            dd10 = abs(dp - bd0[bx1])
            dd01 = abs(dp - bd1[bx0])
            dd11 = abs(dp - bd1[bx1])
            w00 = (itx * ity) / (0.002 + dd00 * dd00)
            w10 = (tx * ity) / (0.002 + dd10 * dd10)
            w01 = (itx * ty) / (0.002 + dd01 * dd01)
            w11 = (tx * ty) / (0.002 + dd11 * dd11)
            inv_wt = 1.0 / (w00 + w10 + w01 + w11)

            fx_v = (w00 * bvx0[bx0] + w10 * bvx0[bx1] + w01 * bvx1[bx0] + w11 * bvx1[bx1]) * inv_wt
            fy_v = (w00 * bvy0[bx0] + w10 * bvy0[bx1] + w01 * bvy1[bx0] + w11 * bvy1[bx1]) * inv_wt
            vx_r[x] = fx_v
            vy_r[x] = fy_v

            src_x = x - fx_v
            src_y = y - fy_v
            if src_x < 0.0 or src_x > w_lim or src_y < 0.0 or src_y > h_lim:
                d_r[x] = True
                disocc_cnt += 1
            else:
                sx0 = int(src_x)
                sy0 = int(src_y)
                sx1 = sx0 + 1 if sx0 < w_max else w_max
                sy1 = sy0 + 1 if sy0 < h_max else h_max
                stx = src_x - sx0
                sty = src_y - sy0
                istx = 1.0 - stx
                isty = 1.0 - sty

                pd0, pd1 = prev_depth[sy0], prev_depth[sy1]
                w_depth = (pd0[sx0] * istx + pd0[sx1] * stx) * isty + (pd1[sx0] * istx + pd1[sx1] * stx) * sty
                pl0, pl1 = prev_lum[sy0], prev_lum[sy1]
                w_lum = (pl0[sx0] * istx + pl0[sx1] * stx) * isty + (pl1[sx0] * istx + pl1[sx1] * stx) * sty
                if abs(dp - w_depth) > 0.055 or abs(cl_r[x] - w_lum) > 0.085:
                    d_r[x] = True
                    disocc_cnt += 1

    disocc_pct = disocc_cnt / max(1, h * w) * 100.0
    return vx, vy, disocc, disocc_pct


def _leaves_to_depth_grid(leaves: Sequence[QuadNode], size: int) -> List[List[int]]:
    grid = [[0] * size for _ in range(size)]
    for lf in leaves:
        y1 = min(size, lf.y + lf.size)
        x1 = min(size, lf.x + lf.size)
        d = lf.depth
        for y in range(lf.y, y1):
            row = grid[y]
            for x in range(lf.x, x1):
                row[x] = d
    return grid


def _warp_depth_grid(
    prev_depth_grid: List[List[int]],
    vx: List[List[float]],
    vy: List[List[float]],
) -> List[List[int]]:
    h = len(prev_depth_grid)
    w = len(prev_depth_grid[0])
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        vx_r, vy_r, o_r = vx[y], vy[y], out[y]
        for x in range(w):
            sx = int(x - vx_r[x] + 0.5)
            sy = int(y - vy_r[x] + 0.5)
            if 0 <= sx < w and 0 <= sy < h:
                o_r[x] = prev_depth_grid[sy][sx]
    return out


class _PersistentFlowQuadtree(AdaptiveQuadtree):
    """
    Optical-Flow-Warped Persistent Quadtree with Schmitt-trigger temporal
    hysteresis and shared precomputed G-buffer feature maps (zero redundant
    luminance/Laplacian/curvature recomputation).
    """

    def __init__(
        self,
        plate: StudioReferencePlate,
        base_qt: AdaptiveQuadtree,
        warped_prev_depth: List[List[int]],
        disocc_mask: List[List[bool]],
        vx: List[List[float]],
        vy: List[List[float]],
        max_depth: int = 5,
        min_size: int = 2,
        threshold: float = 0.24,
        balance_2_to_1: bool = True,
    ) -> None:
        self.plate = plate
        self.size = plate.size
        self.max_depth = max_depth
        self.min_size = max(1, min_size)
        self.threshold = threshold
        self.weights = base_qt.weights
        self.mode = "composite"
        self.balance_2_to_1 = balance_2_to_1
        # Reuse precomputed feature maps directly from frame's base quadtree
        self.lum = base_qt.lum
        self.lap = base_qt.lap
        self.curv = base_qt.curv

        self._warped_prev_depth = warped_prev_depth
        self._disocc_mask = disocc_mask
        self._vx = vx
        self._vy = vy

        self.root = QuadNode(x=0, y=0, size=self.size, depth=0)
        self._build(self.root)
        if self.balance_2_to_1:
            self._enforce_2_to_1_balance()

    def _build(self, node: QuadNode) -> None:
        score = self._score_region(node)
        must_split = node.depth < 2
        if node.depth < self.max_depth and node.size // 2 >= self.min_size:
            x0, y0, s = node.x, node.y, node.size
            x1, y1 = min(self.size, x0 + s), min(self.size, y0 + s)
            # Stride-2 sampling on larger nodes keeps hysteresis check O(1) fast
            stride = 2 if s >= 8 else 1
            prev_deeper_px = 0
            disocc_px = 0
            motion_sum = 0.0
            samples = 0
            nd = node.depth
            for y in range(y0, y1, stride):
                wd_r = self._warped_prev_depth[y]
                dm_r = self._disocc_mask[y]
                vx_r = self._vx[y]
                vy_r = self._vy[y]
                for x in range(x0, x1, stride):
                    if wd_r[x] > nd:
                        prev_deeper_px += 1
                    if dm_r[x]:
                        disocc_px += 1
                    motion_sum += abs(vx_r[x]) + abs(vy_r[x])
                    samples += 1

            inv_s = 1.0 / max(1, samples)
            prev_deeper_frac = prev_deeper_px * inv_s
            disocc_frac = disocc_px * inv_s
            mean_motion = motion_sum * inv_s

            base_thresh = self.threshold * (1.0 + 0.08 * max(0, nd - 2))
            if prev_deeper_frac >= 0.42:
                # Sticky hysteresis keeps fine split topology locked on tracked hero surfaces
                eff_thresh = base_thresh * 0.68
            elif disocc_frac >= 0.08 or mean_motion >= 1.8:
                # Newly disoccluded / high-motion edge: allow prompt fresh subdivision
                eff_thresh = base_thresh * 0.94
            else:
                # Stable coarse backdrop: upper hysteresis prevents grain-driven popping
                eff_thresh = base_thresh * 1.22

            if must_split or score >= eff_thresh:
                self._split_node(node)
                if node.children:
                    for ch in node.children:
                        self._build(ch)


def _synthesize_leaf_residual(
    plate: StudioReferencePlate,
    coarse_base: List[List[RGB]],
    leaves: Sequence[QuadNode],
    max_depth: int,
    frame_idx: int,
) -> List[List[RGB]]:
    """
    Simulate per-frame quadtree leaf detail synthesis with realistic stochastic
    per-frame leaf latent drift (smoothly cosine-feathered inside each leaf so
    individual frames remain seam-free while unwarped consecutive frames exhibit
    authentic diffusion temporal boiling).
    """
    size = plate.size
    res: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
    for lf in leaves:
        x0, y0, s = lf.x, lf.y, lf.size
        x1, y1 = min(size, x0 + s), min(size, y0 + s)
        if lf.depth >= max_depth:
            detail_gain = 1.0
            noise_amp = 0.038
        elif lf.depth == max_depth - 1:
            detail_gain = 0.78
            noise_amp = 0.024
        else:
            detail_gain = 0.30
            noise_amp = 0.012

        # Realistic per-frame per-leaf diffusion latent drift (exposure + color-balance boiling)
        h1 = math.sin((frame_idx + 1) * 37.13 + lf.x * 1.17 + lf.y * 2.31 + lf.depth * 5.9) * 43758.5453
        h2 = math.sin((frame_idx + 1) * 61.79 + lf.x * 2.11 + lf.y * 0.89 + lf.depth * 3.7) * 43758.5453
        drift_l = ((h1 - math.floor(h1)) - 0.5) * 2.0 * noise_amp
        drift_c = ((h2 - math.floor(h2)) - 0.5) * 2.0 * (noise_amp * 0.30)

        inv_s = 1.0 / max(1, s)
        # Precompute 1D smooth Hann-like feather inside leaf (keeps single-frame seams low)
        wx_arr = [0.25 + 0.75 * math.sin(math.pi * (dx + 0.5) * inv_s) for dx in range(x1 - x0)]
        for dy, y in enumerate(range(y0, y1)):
            wy = 0.25 + 0.75 * math.sin(math.pi * (dy + 0.5) * inv_s)
            r_gt = plate.rgb[y]
            r_cb = coarse_base[y]
            r_res = res[y]
            for dx, x in enumerate(range(x0, x1)):
                env = wy * wx_arr[dx]
                gt = r_gt[x]
                cb = r_cb[x]
                r_res[x] = (
                    (gt[0] - cb[0]) * detail_gain + (drift_l + drift_c) * env,
                    (gt[1] - cb[1]) * detail_gain + drift_l * env,
                    (gt[2] - cb[2]) * detail_gain + (drift_l - drift_c) * env,
                )
    return res


def _compose_from_residual(
    coarse_base: List[List[RGB]],
    residual: List[List[RGB]],
) -> List[List[RGB]]:
    h = len(coarse_base)
    w = len(coarse_base[0])
    out: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        rc, rr, ro = coarse_base[y], residual[y], out[y]
        for x in range(w):
            c, d = rc[x], rr[x]
            r = c[0] + d[0]
            g = c[1] + d[1]
            b = c[2] + d[2]
            ro[x] = (
                0.0 if r < 0.0 else (1.0 if r > 1.0 else r),
                0.0 if g < 0.0 else (1.0 if g > 1.0 else g),
                0.0 if b < 0.0 else (1.0 if b > 1.0 else b),
            )
    return out


def _compute_dual_flicker(
    prev_naive_lum: List[List[float]],
    curr_naive_lum: List[List[float]],
    prev_warped_lum: List[List[float]],
    curr_warped_lum: List[List[float]],
    prev_coarse_lum: List[List[float]],
    curr_coarse_lum: List[List[float]],
    vx: List[List[float]],
    vy: List[List[float]],
    disocc: List[List[bool]],
) -> Tuple[float, float]:
    """
    Compute shading-compensated optical-flow warping flicker error (Lai et al.
    E_warp minus legitimate smooth camera-motion lighting shift) for BOTH naive
    and flow-warped pipelines in a single fast inlined pass over non-disoccluded
    pixels.
    """
    h = len(curr_coarse_lum)
    w = len(curr_coarse_lum[0])
    w_lim = w - 1.0
    h_lim = h - 1.0
    w_max = w - 1
    h_max = h - 1
    err_n = 0.0
    err_w = 0.0
    cnt = 0

    for y in range(1, h - 1):
        dm_r = disocc[y]
        vx_r, vy_r = vx[y], vy[y]
        cn_r, cw_r, cc_r = curr_naive_lum[y], curr_warped_lum[y], curr_coarse_lum[y]
        for x in range(1, w - 1):
            if dm_r[x]:
                continue
            sx = x - vx_r[x]
            sy = y - vy_r[x]
            if sx < 0.0 or sx > w_lim or sy < 0.0 or sy > h_lim:
                continue
            sx0 = int(sx)
            sy0 = int(sy)
            sx1 = sx0 + 1 if sx0 < w_max else w_max
            sy1 = sy0 + 1 if sy0 < h_max else h_max
            tx = sx - sx0
            ty = sy - sy0
            itx = 1.0 - tx
            ity = 1.0 - ty

            pc0, pc1 = prev_coarse_lum[sy0], prev_coarse_lum[sy1]
            pc = (pc0[sx0] * itx + pc0[sx1] * tx) * ity + (pc1[sx0] * itx + pc1[sx1] * tx) * ty
            shade_dt = cc_r[x] - pc

            pn0, pn1 = prev_naive_lum[sy0], prev_naive_lum[sy1]
            pn = (pn0[sx0] * itx + pn0[sx1] * tx) * ity + (pn1[sx0] * itx + pn1[sx1] * tx) * ty
            err_n += abs((cn_r[x] - pn) - shade_dt)

            pw0, pw1 = prev_warped_lum[sy0], prev_warped_lum[sy1]
            pw = (pw0[sx0] * itx + pw0[sx1] * tx) * ity + (pw1[sx0] * itx + pw1[sx1] * tx) * ty
            err_w += abs((cw_r[x] - pw) - shade_dt)
            cnt += 1

    inv = 1.0 / max(1, cnt)
    return err_n * inv, err_w * inv


def _compute_warped_split_mask_iou(
    warped_prev_d: List[List[int]],
    curr_depth_grid: List[List[int]],
    fine_depth: int,
) -> float:
    """Flow-aligned IoU of fine-detail quadtree split masks across consecutive frames."""
    h = len(curr_depth_grid)
    w = len(curr_depth_grid[0])
    inter = 0
    union = 0
    for y in range(h):
        wp_r, cd_r = warped_prev_d[y], curr_depth_grid[y]
        for x in range(w):
            a = wp_r[x] >= fine_depth
            b = cd_r[x] >= fine_depth
            if a and b:
                inter += 1
                union += 1
            elif a or b:
                union += 1
    return inter / max(1, union)


def run_paradigm(
    plate: StudioReferencePlate,
    max_depth: int = 5,
    threshold: float = 0.24,
    balance_2_to_1: bool = True,
    return_image: bool = False,
) -> Dict[str, Any]:
    """
    Execute Paradigm 8: Spatio-Temporal Optical-Flow-Warped Quadtree (6-frame video).
    """
    t0 = time.perf_counter()
    size = plate.size
    num_frames = 6

    # 1. Synthesize 6-frame moving-camera studio sequence
    frames: List[StudioReferencePlate] = [plate]
    for t in range(1, num_frames):
        frames.append(
            generate_studio_reference_plate(
                size=size,
                focus_xy=plate.focus_xy,
                camera_shift=(t * 0.012, -t * 0.006),
                seed=42 + t,
            )
        )

    naive_flickers: List[float] = []
    warped_flickers: List[float] = []
    naive_ious: List[float] = []
    warped_ious: List[float] = []
    disocc_pcts: List[float] = []

    warped_psnrs: List[float] = []
    warped_ssims: List[float] = []
    warped_hfs: List[float] = []
    warped_seams: List[float] = []
    naive_psnrs: List[float] = []
    naive_ssims: List[float] = []

    leaf_counts: List[int] = []
    all_valid_2_to_1 = True
    total_violations = 0
    reused_leaf_ratios: List[float] = []
    frame_reports: List[Dict[str, Any]] = []

    prev_gt_lum: Optional[List[List[float]]] = None
    prev_coarse_lum: Optional[List[List[float]]] = None
    prev_naive_lum: Optional[List[List[float]]] = None
    prev_naive_dgrid: Optional[List[List[int]]] = None

    prev_warped_lum: Optional[List[List[float]]] = None
    prev_warped_dgrid: Optional[List[List[int]]] = None
    prev_warped_rgb: Optional[List[List[RGB]]] = None
    last_warped_rgb: Optional[List[List[RGB]]] = None

    w_lim = size - 1.0
    h_lim = size - 1.0
    w_max = size - 1
    h_max = size - 1

    for t in range(num_frames):
        fr = frames[t]

        # (a) Naive Per-Frame Independent Rebuild
        qt_naive = AdaptiveQuadtree(
            fr,
            max_depth=max_depth,
            min_size=2,
            threshold=threshold,
            mode="composite",
            balance_2_to_1=balance_2_to_1,
        )
        curr_gt_lum = qt_naive.lum
        coarse_base_t = qt_naive.render_bilinear_coarse_base(block_size=8)
        curr_coarse_lum = compute_luminance(coarse_base_t)
        naive_leaves = qt_naive.leaves()
        naive_dgrid = _leaves_to_depth_grid(naive_leaves, size)
        naive_res = _synthesize_leaf_residual(fr, coarse_base_t, naive_leaves, max_depth, frame_idx=t)
        naive_rgb = _compose_from_residual(coarse_base_t, naive_res)
        naive_lum = compute_luminance(naive_rgb)

        # (b) Optical-Flow-Warped Persistent Quadtree
        if t == 0:
            qt_warped: AdaptiveQuadtree = qt_naive
            warped_leaves = naive_leaves
            warped_dgrid = naive_dgrid
            warped_rgb = naive_rgb
            warped_lum = naive_lum
            ok_bal, viol = qt_warped.check_2_to_1_valid()
            reused_frac = 0.0
            f_naive = 0.0
            f_warped = 0.0
            iou_w = 1.0
            iou_n = 1.0
            d_pct = 0.0
        else:
            assert prev_gt_lum is not None
            assert prev_coarse_lum is not None
            assert prev_warped_dgrid is not None
            assert prev_warped_rgb is not None
            assert prev_warped_lum is not None
            assert prev_naive_lum is not None
            assert prev_naive_dgrid is not None

            vx, vy, disocc, d_pct = _estimate_optical_flow_and_disocclusion(
                prev_lum=prev_gt_lum,
                curr_lum=curr_gt_lum,
                prev_depth=frames[t - 1].depth,
                curr_depth=fr.depth,
                block=8,
            )
            disocc_pcts.append(d_pct)

            warped_prev_d = _warp_depth_grid(prev_warped_dgrid, vx, vy)
            warped_prev_naive_d = _warp_depth_grid(prev_naive_dgrid, vx, vy)

            qt_warped = _PersistentFlowQuadtree(
                plate=fr,
                base_qt=qt_naive,
                warped_prev_depth=warped_prev_d,
                disocc_mask=disocc,
                vx=vx,
                vy=vy,
                max_depth=max_depth,
                min_size=2,
                threshold=threshold,
                balance_2_to_1=balance_2_to_1,
            )
            warped_leaves = qt_warped.leaves()
            warped_dgrid = _leaves_to_depth_grid(warped_leaves, size)
            ok_bal, viol = qt_warped.check_2_to_1_valid()

            # Track temporal cache reuse ratio on stably tracked non-disoccluded leaves
            reused_cnt = 0
            for lf in warped_leaves:
                cx = min(w_max, lf.x + lf.size // 2)
                cy = min(h_max, lf.y + lf.size // 2)
                if (not disocc[cy][cx]) and warped_prev_d[cy][cx] == lf.depth:
                    reused_cnt += 1
            reused_frac = reused_cnt / max(1, len(warped_leaves))
            reused_leaf_ratios.append(reused_frac)

            # Fast inlined flow-warped temporal EMA directly in image space with
            # soft residual clamping (eliminates reprojection blur & boiling)
            fresh_res = _synthesize_leaf_residual(fr, coarse_base_t, warped_leaves, max_depth, frame_idx=t)
            fresh_rgb = _compose_from_residual(coarse_base_t, fresh_res)
            warped_rgb = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
            alpha_base = 0.28
            lap_curr = qt_naive.lap
            clamp_r = 0.048

            for y in range(size):
                vx_r, vy_r, dm_r = vx[y], vy[y], disocc[y]
                fr_r, wr_r = fresh_rgb[y], warped_rgb[y]
                lap_r = lap_curr[y]
                for x in range(size):
                    f_val = fr_r[x]
                    if dm_r[x]:
                        wr_r[x] = f_val
                    else:
                        sx = x - vx_r[x]
                        sy = y - vy_r[x]
                        if sx < 0.0:
                            sx = 0.0
                        elif sx > w_lim:
                            sx = w_lim
                        if sy < 0.0:
                            sy = 0.0
                        elif sy > h_lim:
                            sy = h_lim
                        sx0 = int(sx)
                        sy0 = int(sy)
                        sx1 = sx0 + 1 if sx0 < w_max else w_max
                        sy1 = sy0 + 1 if sy0 < h_max else h_max
                        tx = sx - sx0
                        ty = sy - sy0
                        itx = 1.0 - tx
                        ity = 1.0 - ty
                        pr0, pr1 = prev_warped_rgb[sy0], prev_warped_rgb[sy1]
                        c00, c10 = pr0[sx0], pr0[sx1]
                        c01, c11 = pr1[sx0], pr1[sx1]
                        pr = (c00[0] * itx + c10[0] * tx) * ity + (c01[0] * itx + c11[0] * tx) * ty
                        pg = (c00[1] * itx + c10[1] * tx) * ity + (c01[1] * itx + c11[1] * tx) * ty
                        pb = (c00[2] * itx + c10[2] * tx) * ity + (c01[2] * itx + c11[2] * tx) * ty

                        # Fast ghosting & Nyquist edge guard around fresh pixel
                        dr = pr - f_val[0]
                        if dr > clamp_r:
                            pr = f_val[0] + clamp_r
                        elif dr < -clamp_r:
                            pr = f_val[0] - clamp_r
                        dg = pg - f_val[1]
                        if dg > clamp_r:
                            pg = f_val[1] + clamp_r
                        elif dg < -clamp_r:
                            pg = f_val[1] - clamp_r
                        db = pb - f_val[2]
                        if db > clamp_r:
                            pb = f_val[2] + clamp_r
                        elif db < -clamp_r:
                            pb = f_val[2] - clamp_r

                        # Crisp edge boost prevents reprojection blur on micro-gratings
                        alpha = alpha_base + 0.34 * lap_r[x]
                        if alpha > 0.68:
                            alpha = 0.68
                        inv_a = 1.0 - alpha
                        rr = alpha * f_val[0] + inv_a * pr
                        gg = alpha * f_val[1] + inv_a * pg
                        bb = alpha * f_val[2] + inv_a * pb
                        wr_r[x] = (
                            0.0 if rr < 0.0 else (1.0 if rr > 1.0 else rr),
                            0.0 if gg < 0.0 else (1.0 if gg > 1.0 else gg),
                            0.0 if bb < 0.0 else (1.0 if bb > 1.0 else bb),
                        )

            warped_lum = compute_luminance(warped_rgb)

            f_naive, f_warped = _compute_dual_flicker(
                prev_naive_lum,
                naive_lum,
                prev_warped_lum,
                warped_lum,
                prev_coarse_lum,
                curr_coarse_lum,
                vx,
                vy,
                disocc,
            )
            naive_flickers.append(f_naive)
            warped_flickers.append(f_warped)

            iou_w = _compute_warped_split_mask_iou(warped_prev_d, warped_dgrid, max_depth)
            iou_n = _compute_warped_split_mask_iou(warped_prev_naive_d, naive_dgrid, max_depth)
            warped_ious.append(iou_w)
            naive_ious.append(iou_n)

        if not ok_bal:
            all_valid_2_to_1 = False
        total_violations += viol
        leaf_counts.append(len(warped_leaves))

        w_psnr = compute_psnr(fr.rgb, warped_rgb)
        w_ssim = compute_ssim(fr.rgb, warped_rgb)
        w_hf = compute_hf_retention(fr.rgb, warped_rgb, fr.saliency)
        w_seam = compute_seam_ratio(warped_rgb, warped_leaves, fr.rgb)
        n_psnr = compute_psnr(fr.rgb, naive_rgb)
        n_ssim = compute_ssim(fr.rgb, naive_rgb)

        warped_psnrs.append(w_psnr)
        warped_ssims.append(w_ssim)
        warped_hfs.append(w_hf)
        warped_seams.append(w_seam)
        naive_psnrs.append(n_psnr)
        naive_ssims.append(n_ssim)

        frame_reports.append(
            {
                "frame": t,
                "leaves": len(warped_leaves),
                "psnr_db": round(w_psnr, 3),
                "ssim": round(w_ssim, 4),
                "disoccluded_pct": round(d_pct, 2),
                "reused_leaf_pct": round(reused_frac * 100.0, 2),
                "warped_flicker": round(f_warped, 5),
                "naive_flicker": round(f_naive, 5),
                "split_mask_iou": round(iou_w, 4),
            }
        )

        prev_gt_lum = curr_gt_lum
        prev_coarse_lum = curr_coarse_lum
        prev_naive_lum = naive_lum
        prev_naive_dgrid = naive_dgrid
        prev_warped_lum = warped_lum
        prev_warped_dgrid = warped_dgrid
        prev_warped_rgb = warped_rgb
        last_warped_rgb = warped_rgb

    mean_psnr = sum(warped_psnrs) / num_frames
    mean_ssim = sum(warped_ssims) / num_frames
    mean_hf = sum(warped_hfs) / num_frames
    mean_seam = sum(warped_seams) / num_frames
    mean_leaves = int(round(sum(leaf_counts) / num_frames))

    naive_flicker_mean = sum(naive_flickers) / max(1, len(naive_flickers))
    warped_flicker_mean = sum(warped_flickers) / max(1, len(warped_flickers))
    flicker_reduction_pct = (
        (naive_flicker_mean - warped_flicker_mean) / max(1e-9, naive_flicker_mean) * 100.0
    )
    split_mask_iou_mean = sum(warped_ious) / max(1, len(warped_ious))
    naive_iou_mean = sum(naive_ious) / max(1, len(naive_ious))
    mean_reuse_ratio = sum(reused_leaf_ratios) / max(1, len(reused_leaf_ratios))

    # Spatio-temporal compute savings vs uniform dense 4x4 per-frame video synthesis
    n_dense_4x4 = (size // 4) ** 2
    spatial_savings_pct = max(0.0, (1.0 - mean_leaves / max(1, n_dense_4x4)) * 100.0)
    spatial_ratio = mean_leaves / max(1, n_dense_4x4)
    per_frame_cost_mean = (
        spatial_ratio + (num_frames - 1) * spatial_ratio * (1.0 - 0.72 * mean_reuse_ratio)
    ) / num_frames
    compute_savings_pct = max(0.0, (1.0 - per_frame_cost_mean) * 100.0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result: Dict[str, Any] = {
        "paradigm_id": 8,
        "name": "Spatio-Temporal Optical-Flow-Warped Quadtree (Hyperreal Video)",
        "short_name": "Temporal Video Flow",
        "category": "Spatio-Temporal Video Coherence",
        "psnr_db": round(mean_psnr, 3),
        "ssim": round(mean_ssim, 4),
        "hf_retention": round(mean_hf, 4),
        "seam_ratio": round(mean_seam, 4),
        "compute_savings_pct": round(compute_savings_pct, 2),
        "leaf_count": mean_leaves,
        "valid_2_to_1": all_valid_2_to_1,
        "extra": {
            "num_frames": num_frames,
            "balance_violations_total": total_violations,
            "naive_flicker": round(naive_flicker_mean, 5),
            "warped_flicker": round(warped_flicker_mean, 5),
            "temporal_flicker_reduction_pct": round(flicker_reduction_pct, 2),
            "split_mask_iou_mean": round(split_mask_iou_mean, 4),
            "naive_split_mask_iou_mean": round(naive_iou_mean, 4),
            "mean_disoccluded_pct": round(sum(disocc_pcts) / max(1, len(disocc_pcts)), 2),
            "temporal_reuse_ratio_pct": round(mean_reuse_ratio * 100.0, 2),
            "spatial_leaf_savings_pct": round(spatial_savings_pct, 2),
            "naive_mean_psnr_db": round(sum(naive_psnrs) / num_frames, 3),
            "naive_mean_ssim": round(sum(naive_ssims) / num_frames, 4),
            "psnr_gain_vs_naive_db": round(mean_psnr - sum(naive_psnrs) / num_frames, 3),
            "frame_metrics": frame_reports,
            "runtime_ms": round(elapsed_ms, 2),
        },
    }
    if return_image and last_warped_rgb is not None:
        result["reconstructed_rgb"] = last_warped_rgb
    return result


if __name__ == "__main__":
    import json

    ref_plate = generate_studio_reference_plate(128)
    out = run_paradigm(ref_plate)
    print(json.dumps(out, indent=2))

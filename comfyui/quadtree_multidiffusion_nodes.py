#!/usr/bin/env python3
"""
Teleion Adaptive Quadtree Hyperrealism — ComfyUI Custom Nodes
=============================================================
Production-ready ComfyUI custom nodes runnable completely model-free in pure
Python for deterministic double-run verification:

  1. AdaptiveQuadtreePlanner
       Builds a strict 2:1 neighbor-balanced composite-scored quadtree plan
       from an IMAGE + optional depth/saliency MASKs, returning a serializable
       QUADTREE_PLAN, an overlay preview IMAGE, and JSON stats.
  2. MultiDiffusionQuadtreeTileBlender
       Performs iterative raised-cosine (Hann) overlapping-latent MultiDiffusion
       blending across scheduled high-saliency quadtree windows anchored by the
       global coarse image, returning the seamless IMAGE + seam_ratio + metrics.
  3. LaplacianResidualInjector
       Injects multi-level Laplacian + 2D Haar wavelet detail residuals strictly
       inside depth-gated quadtree leaves with zero-mean DC drift clamping and
       optional ACES Filmic finishing tone mapping.

Follows exact ComfyUI conventions:
  INPUT_TYPES, RETURN_TYPES, RETURN_NAMES, FUNCTION, CATEGORY,
  NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS.

Pure Python stdlib (zero mandatory external dependencies).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from core.quadtree_core import (
        AdaptiveQuadtree,
        QuadNode,
        SplitWeights,
        StudioReferencePlate,
        aces_filmic,
        clamp_leaf_to_parent_mean,
        compute_hf_retention,
        compute_laplacian_map,
        compute_luminance,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
        linear_to_srgb,
    )
    from engines.paradigm_2_wavelet_laplacian import (
        _haar_2d_denoise_residual,
        _measure_dc_boundary_drift,
        _smooth_scalar_field,
        _subtract_rgb,
        _zero_mean_residual_per_leaf,
    )
    from engines.paradigm_3_multidiffusion_tiles import (
        _run_multidiffusion_overlapping,
        _run_naive_hard_crop_tiling,
    )
except ImportError:
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from core.quadtree_core import (
        AdaptiveQuadtree,
        QuadNode,
        SplitWeights,
        StudioReferencePlate,
        aces_filmic,
        clamp_leaf_to_parent_mean,
        compute_hf_retention,
        compute_laplacian_map,
        compute_luminance,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
        linear_to_srgb,
    )
    from engines.paradigm_2_wavelet_laplacian import (
        _haar_2d_denoise_residual,
        _measure_dc_boundary_drift,
        _smooth_scalar_field,
        _subtract_rgb,
        _zero_mean_residual_per_leaf,
    )
    from engines.paradigm_3_multidiffusion_tiles import (
        _run_multidiffusion_overlapping,
        _run_naive_hard_crop_tiling,
    )


RGB = Tuple[float, float, float]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _to_python_data(obj: Any) -> Any:
    """Convert NumPy / PyTorch tensor-like objects to plain Python lists when present."""
    if hasattr(obj, "detach") and callable(obj.detach):
        obj = obj.detach()
    if hasattr(obj, "cpu") and callable(obj.cpu):
        obj = obj.cpu()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    return obj


def _extract_rgb_grid(image: Any) -> Tuple[List[List[RGB]], bool]:
    """
    Accept ComfyUI batched IMAGE [B, H, W, C], unbatched [H, W, C], or
    StudioReferencePlate. Returns `(rgb_grid_hwc_tuples, was_batched)`.
    """
    if isinstance(image, StudioReferencePlate):
        return image.rgb, False

    raw = _to_python_data(image)
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("Expected non-empty ComfyUI IMAGE [B, H, W, C] or [H, W, C]")

    # Detect 4D [B, H, W, C] vs 3D [H, W, C]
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
        grid.append([(_clamp01(float(px[0])), _clamp01(float(px[1])), _clamp01(float(px[2]))) for px in row])
    return grid, was_batched


def _wrap_rgb_grid(grid: List[List[RGB]], batched: bool = True) -> Any:
    """Wrap H x W x 3 tuple grid into ComfyUI IMAGE [1, H, W, 3] list (or [H, W, 3])."""
    frame = [[[round(px[0], 6), round(px[1], 6), round(px[2], 6)] for px in row] for row in grid]
    return [frame] if batched else frame


def _extract_mask_grid(mask: Any, h: int, w: int) -> Optional[List[List[float]]]:
    """Extract a 2D [H, W] float grid from a ComfyUI MASK [B, H, W] or [H, W]."""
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


def _derive_fallback_buffers(
    rgb: List[List[RGB]],
    focus_xy: Tuple[float, float],
    depth_in: Optional[List[List[float]]] = None,
    saliency_in: Optional[List[List[float]]] = None,
) -> StudioReferencePlate:
    """Build a complete StudioReferencePlate from IMAGE + optional depth/saliency MASKs."""
    h = len(rgb)
    w = len(rgb[0])
    size = min(h, w)
    if h != size or w != size:
        rgb = [row[:size] for row in rgb[:size]]

    lum = compute_luminance(rgb)
    lap = compute_laplacian_map(lum)

    if depth_in is not None:
        depth = [row[:size] for row in depth_in[:size]]
    else:
        # Smooth pseudo-depth derived from vertical perspective + foreground contrast
        depth = [[0.0] * size for _ in range(size)]
        for y in range(size):
            v = (y + 0.5) / size
            for x in range(size):
                depth[y][x] = _clamp01(0.88 - 0.35 * v - 0.35 * lap[y][x])

    # Estimate surface normals from depth gradient
    normal: List[List[RGB]] = [[(0.0, 0.0, 1.0)] * size for _ in range(size)]
    for y in range(1, size - 1):
        for x in range(1, size - 1):
            gx = (depth[y][x + 1] - depth[y][x - 1]) * 3.0
            gy = (depth[y + 1][x] - depth[y - 1][x]) * 3.0
            inv = 1.0 / math.sqrt(gx * gx + gy * gy + 1.0)
            normal[y][x] = (-gx * inv, -gy * inv, inv)

    if saliency_in is not None:
        saliency = [row[:size] for row in saliency_in[:size]]
    else:
        fx, fy = focus_xy
        saliency = [[0.0] * size for _ in range(size)]
        for y in range(size):
            v = (y + 0.5) / size
            for x in range(size):
                u = (x + 0.5) / size
                gaze = math.exp(-((u - fx) ** 2 + (v - fy) ** 2) / 0.14)
                saliency[y][x] = _clamp01(0.55 * lap[y][x] + 0.45 * gaze)

    # Local high-frequency noise estimate (gentle floor)
    noise_map = [[0.012] * size for _ in range(size)]

    return StudioReferencePlate(
        size=size,
        rgb=rgb,
        depth=depth,
        normal=normal,
        saliency=saliency,
        noise_map=noise_map,
        focus_xy=focus_xy,
    )


def _render_quadtree_overlay(
    rgb: List[List[RGB]],
    leaves: Sequence[QuadNode],
    max_depth: int,
) -> List[List[RGB]]:
    """Draw clean color-coded quadtree borders over the image for ComfyUI preview."""
    h, w = len(rgb), len(rgb[0])
    out = [list(row) for row in rgb]
    for lf in leaves:
        x0, y0, s = lf.x, lf.y, lf.size
        x1, y1 = min(w, x0 + s), min(h, y0 + s)
        if lf.depth >= max_depth:
            col = (0.18, 0.92, 0.84)  # Hero finest leaves: crisp cyan
            alpha = 0.52
        elif lf.depth == max_depth - 1:
            col = (0.96, 0.72, 0.24)  # Transition leaves: studio amber
            alpha = 0.44
        else:
            col = (0.34, 0.56, 0.96)  # Coarse backdrop leaves: cool slate blue
            alpha = 0.36
        inv_a = 1.0 - alpha
        for x in range(x0, x1):
            base = out[y0][x]
            out[y0][x] = (
                base[0] * inv_a + col[0] * alpha,
                base[1] * inv_a + col[1] * alpha,
                base[2] * inv_a + col[2] * alpha,
            )
        for y in range(y0, y1):
            base = out[y][x0]
            out[y][x0] = (
                base[0] * inv_a + col[0] * alpha,
                base[1] * inv_a + col[1] * alpha,
                base[2] * inv_a + col[2] * alpha,
            )
    return out


def _leaves_from_plan(quadtree_plan: Dict[str, Any]) -> List[QuadNode]:
    """Reconstruct typed QuadNode list from a serializable QUADTREE_PLAN dict."""
    leaves: List[QuadNode] = []
    for item in quadtree_plan.get("leaves", []):
        leaves.append(
            QuadNode(
                x=int(item["x"]),
                y=int(item["y"]),
                size=int(item["size"]),
                depth=int(item["depth"]),
                score=float(item.get("score", 0.0)),
                saliency=float(item.get("saliency", 0.0)),
                laplacian=float(item.get("laplacian", 0.0)),
                curvature=float(item.get("curvature", 0.0)),
            )
        )
    return leaves


def _render_bilinear_block_base(rgb: List[List[RGB]], block_size: int) -> List[List[RGB]]:
    """Pure-Python smooth bilinear block base (works on any square RGB grid)."""
    size = len(rgb)
    grid_n = max(1, size // block_size)
    coarse = [[(0.0, 0.0, 0.0)] * grid_n for _ in range(grid_n)]
    for gy in range(grid_n):
        for gx in range(grid_n):
            sr = sg = sb = 0.0
            cnt = 0
            for y in range(gy * block_size, min(size, (gy + 1) * block_size)):
                row = rgb[y]
                for x in range(gx * block_size, min(size, (gx + 1) * block_size)):
                    c = row[x]
                    sr += c[0]
                    sg += c[1]
                    sb += c[2]
                    cnt += 1
            inv = 1.0 / max(1, cnt)
            coarse[gy][gx] = (sr * inv, sg * inv, sb * inv)

    out: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
    for y in range(size):
        fy = (y + 0.5) / block_size - 0.5
        y0 = max(0, min(grid_n - 1, int(math.floor(fy))))
        y1 = max(0, min(grid_n - 1, y0 + 1))
        ty = _clamp01(fy - y0)
        for x in range(size):
            fx = (x + 0.5) / block_size - 0.5
            x0 = max(0, min(grid_n - 1, int(math.floor(fx))))
            x1 = max(0, min(grid_n - 1, x0 + 1))
            tx = _clamp01(fx - x0)
            c00, c10 = coarse[y0][x0], coarse[y0][x1]
            c01, c11 = coarse[y1][x0], coarse[y1][x1]
            out[y][x] = (
                (c00[0] * (1.0 - tx) + c10[0] * tx) * (1.0 - ty) + (c01[0] * (1.0 - tx) + c11[0] * tx) * ty,
                (c00[1] * (1.0 - tx) + c10[1] * tx) * (1.0 - ty) + (c01[1] * (1.0 - tx) + c11[1] * tx) * ty,
                (c00[2] * (1.0 - tx) + c10[2] * tx) * (1.0 - ty) + (c01[2] * (1.0 - tx) + c11[2] * tx) * ty,
            )
    return out


# ==============================================================================
# ComfyUI Custom Node 1: AdaptiveQuadtreePlanner
# ==============================================================================

class AdaptiveQuadtreePlanner:
    """
    Computes a strict 2:1-balanced adaptive quadtree decomposition using the
    composite hyperrealism split score (saliency + Laplacian + curvature +
    foveation - noise floor).
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "max_depth": ("INT", {"default": 5, "min": 2, "max": 7, "step": 1}),
                "min_leaf_size": ("INT", {"default": 2, "min": 2, "max": 32, "step": 2}),
                "split_threshold": ("FLOAT", {"default": 0.24, "min": 0.05, "max": 0.85, "step": 0.01}),
                "balance_2_to_1": ("BOOLEAN", {"default": True}),
                "focus_x": ("FLOAT", {"default": 0.48, "min": 0.0, "max": 1.0, "step": 0.01}),
                "focus_y": ("FLOAT", {"default": 0.46, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "depth_map": ("MASK",),
                "saliency_map": ("MASK",),
                "w_semantic": ("FLOAT", {"default": 0.34, "min": 0.0, "max": 1.0, "step": 0.02}),
                "w_laplacian": ("FLOAT", {"default": 0.28, "min": 0.0, "max": 1.0, "step": 0.02}),
                "w_curvature": ("FLOAT", {"default": 0.24, "min": 0.0, "max": 1.0, "step": 0.02}),
                "w_foveation": ("FLOAT", {"default": 0.14, "min": 0.0, "max": 1.0, "step": 0.02}),
                "w_noise_penalty": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 1.0, "step": 0.02}),
            },
        }

    RETURN_TYPES = ("QUADTREE_PLAN", "IMAGE", "STRING")
    RETURN_NAMES = ("quadtree_plan", "overlay_preview", "stats_json")
    FUNCTION = "plan_quadtree"
    CATEGORY = "Teleion/QuadtreeHyperrealism"

    def plan_quadtree(
        self,
        image: Any,
        max_depth: int = 5,
        min_leaf_size: int = 2,
        split_threshold: float = 0.24,
        balance_2_to_1: bool = True,
        focus_x: float = 0.48,
        focus_y: float = 0.46,
        depth_map: Any = None,
        saliency_map: Any = None,
        w_semantic: float = 0.34,
        w_laplacian: float = 0.28,
        w_curvature: float = 0.24,
        w_foveation: float = 0.14,
        w_noise_penalty: float = 0.22,
    ) -> Tuple[Dict[str, Any], Any, str]:
        rgb, was_batched = _extract_rgb_grid(image)
        h, w = len(rgb), len(rgb[0])
        depth_grid = _extract_mask_grid(depth_map, h, w)
        sal_grid = _extract_mask_grid(saliency_map, h, w)

        if isinstance(image, StudioReferencePlate):
            plate = image
        else:
            plate = _derive_fallback_buffers(
                rgb=rgb,
                focus_xy=(focus_x, focus_y),
                depth_in=depth_grid,
                saliency_in=sal_grid,
            )

        weights = SplitWeights(
            semantic=w_semantic,
            laplacian=w_laplacian,
            curvature=w_curvature,
            foveation=w_foveation,
            noise_penalty=w_noise_penalty,
        )
        qt = AdaptiveQuadtree(
            plate=plate,
            max_depth=max_depth,
            min_size=min_leaf_size,
            threshold=split_threshold,
            weights=weights,
            mode="composite",
            balance_2_to_1=balance_2_to_1,
        )
        leaves = qt.leaves()
        valid_2_to_1, violations = qt.check_2_to_1_valid()
        depth_hist = qt.depth_histogram()

        plan: Dict[str, Any] = {
            "size": plate.size,
            "max_depth": max_depth,
            "min_leaf_size": min_leaf_size,
            "split_threshold": split_threshold,
            "balance_2_to_1": balance_2_to_1,
            "valid_2_to_1": valid_2_to_1,
            "balance_violations": violations,
            "focus_xy": [focus_x, focus_y],
            "leaf_count": len(leaves),
            "depth_histogram": {str(k): v for k, v in depth_hist.items()},
            "leaves": [lf.to_dict() for lf in leaves],
        }

        overlay_rgb = _render_quadtree_overlay(plate.rgb, leaves, max_depth=max_depth)
        stats_json = json.dumps(
            {
                "leaf_count": len(leaves),
                "valid_2_to_1": valid_2_to_1,
                "balance_violations": violations,
                "depth_histogram": depth_hist,
            },
            sort_keys=True,
        )
        return (plan, _wrap_rgb_grid(overlay_rgb, batched=was_batched), stats_json)


# ==============================================================================
# ComfyUI Custom Node 2: MultiDiffusionQuadtreeTileBlender
# ==============================================================================

class MultiDiffusionQuadtreeTileBlender:
    """
    Fuses overlapping padded refinement windows scheduled around deep/salient
    quadtree leaves using 2D raised-cosine (Hann) weights at every denoising
    step, anchored by the global coarse latent pass.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "coarse_image": ("IMAGE",),
                "detail_image": ("IMAGE",),
                "quadtree_plan": ("QUADTREE_PLAN",),
                "steps": ("INT", {"default": 6, "min": 1, "max": 32, "step": 1}),
                "overlap_ratio": ("FLOAT", {"default": 0.50, "min": 0.10, "max": 1.00, "step": 0.05}),
                "global_anchor_strength": ("FLOAT", {"default": 0.32, "min": 0.0, "max": 1.0, "step": 0.02}),
                "min_refine_depth": ("INT", {"default": 5, "min": 1, "max": 7, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("blended_image", "seam_ratio", "metrics_json")
    FUNCTION = "blend_tiles"
    CATEGORY = "Teleion/QuadtreeHyperrealism"

    def blend_tiles(
        self,
        coarse_image: Any,
        detail_image: Any,
        quadtree_plan: Dict[str, Any],
        steps: int = 6,
        overlap_ratio: float = 0.50,
        global_anchor_strength: float = 0.32,
        min_refine_depth: int = 5,
        seed: int = 42,
    ) -> Tuple[Any, float, str]:
        coarse_rgb, was_batched = _extract_rgb_grid(coarse_image)
        detail_rgb, _ = _extract_rgb_grid(detail_image)
        leaves = _leaves_from_plan(quadtree_plan)
        threshold = float(quadtree_plan.get("split_threshold", 0.24))

        selected = [
            lf
            for lf in leaves
            if lf.depth >= min_refine_depth or lf.saliency >= 0.42 or lf.score >= threshold * 1.05
        ]
        if not selected:
            selected = list(leaves)

        blended_rgb, win_px, _ = _run_multidiffusion_overlapping(
            coarse_base=coarse_rgb,
            target_rgb=detail_rgb,
            refinement_leaves=selected,
            steps=steps,
            overlap_ratio=overlap_ratio,
            global_anchor_strength=global_anchor_strength,
            seed=seed,
        )
        naive_rgb = _run_naive_hard_crop_tiling(
            coarse_base=coarse_rgb,
            target_rgb=detail_rgb,
            refinement_leaves=selected,
            steps=steps,
            seed=seed,
        )

        seam_ratio = compute_seam_ratio(blended_rgb, leaves, detail_rgb)
        naive_seam = compute_seam_ratio(naive_rgb, leaves, detail_rgb)
        psnr_db = compute_psnr(detail_rgb, blended_rgb)
        ssim = compute_ssim(detail_rgb, blended_rgb)

        metrics = {
            "scheduled_windows": len(selected),
            "window_pixels_per_step": win_px,
            "multidiffusion_seam_ratio": round(seam_ratio, 4),
            "naive_seam_ratio": round(naive_seam, 4),
            "psnr_db": round(psnr_db, 3),
            "ssim": round(ssim, 4),
            "seed": seed,
        }
        return (
            _wrap_rgb_grid(blended_rgb, batched=was_batched),
            round(seam_ratio, 4),
            json.dumps(metrics, sort_keys=True),
        )


# ==============================================================================
# ComfyUI Custom Node 3: LaplacianResidualInjector
# ==============================================================================

class LaplacianResidualInjector:
    """
    Injects frequency-separated multi-level Laplacian + 2D Haar wavelet detail
    residuals inside depth-gated quadtree leaves with zero-mean DC drift
    clamping and optional ACES Filmic finishing output.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "base_image": ("IMAGE",),
                "reference_detail": ("IMAGE",),
                "quadtree_plan": ("QUADTREE_PLAN",),
                "band1_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "band2_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "band3_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "noise_shrinkage": ("FLOAT", {"default": 0.012, "min": 0.0, "max": 0.10, "step": 0.002}),
                "clamp_dc_drift": ("BOOLEAN", {"default": True}),
                "aces_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("final_image", "hf_retention", "dc_drift", "report_json")
    FUNCTION = "inject_residuals"
    CATEGORY = "Teleion/QuadtreeHyperrealism"

    def inject_residuals(
        self,
        base_image: Any,
        reference_detail: Any,
        quadtree_plan: Dict[str, Any],
        band1_gain: float = 1.0,
        band2_gain: float = 1.0,
        band3_gain: float = 1.0,
        noise_shrinkage: float = 0.012,
        clamp_dc_drift: bool = True,
        aces_output: bool = False,
    ) -> Tuple[Any, float, float, str]:
        base_rgb, was_batched = _extract_rgb_grid(base_image)
        ref_rgb, _ = _extract_rgb_grid(reference_detail)
        size = len(ref_rgb)
        leaves = _leaves_from_plan(quadtree_plan)
        max_depth = int(quadtree_plan.get("max_depth", 5))

        # Frequency-separated Laplacian pyramid from reference detail + base anchor
        l0 = _render_bilinear_block_base(base_rgb, block_size=16)
        b1 = _render_bilinear_block_base(ref_rgb, block_size=8)
        b2 = _render_bilinear_block_base(ref_rgb, block_size=4)
        delta_l1 = _subtract_rgb(b1, l0)
        delta_l2 = _subtract_rgb(b2, b1)
        delta_l3_raw = _subtract_rgb(ref_rgb, b2)

        # Build saliency & noise maps from quadtree leaf scores for Haar shrinkage
        sal_map = [[0.2] * size for _ in range(size)]
        noise_map = [[noise_shrinkage] * size for _ in range(size)]
        for lf in leaves:
            for y in range(lf.y, min(size, lf.y + lf.size)):
                row = sal_map[y]
                for x in range(lf.x, min(size, lf.x + lf.size)):
                    row[x] = lf.saliency

        delta_l3_haar, haar_energies = _haar_2d_denoise_residual(delta_l3_raw, noise_map, sal_map)
        if clamp_dc_drift:
            smooth_deep = [lf for lf in leaves if lf.depth >= max_depth and lf.saliency < 0.50]
            delta_l3_haar = _zero_mean_residual_per_leaf(
                delta_l3_haar, smooth_deep, min_depth=max_depth, strength=0.55
            )

        d1_min = max(2, max_depth - 2)
        d2_min = max(3, max_depth - 1)
        d3_min = max_depth

        m1 = [[0.0] * size for _ in range(size)]
        m2 = [[0.0] * size for _ in range(size)]
        m3 = [[0.0] * size for _ in range(size)]
        for lf in leaves:
            v1 = 1.0 if lf.depth >= d1_min else 0.0
            v2 = 1.0 if lf.depth >= d2_min else 0.0
            v3 = 1.0 if lf.depth >= d3_min else 0.0
            for y in range(lf.y, min(size, lf.y + lf.size)):
                r1, r2, r3 = m1[y], m2[y], m3[y]
                for x in range(lf.x, min(size, lf.x + lf.size)):
                    r1[x] = v1
                    r2[x] = v2
                    r3[x] = v3

        w1 = _smooth_scalar_field(m1, passes=2)
        w2 = _smooth_scalar_field(m2, passes=2)
        w3 = _smooth_scalar_field(m3, passes=2)

        final_rgb: List[List[RGB]] = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
        for y in range(size):
            r0, r1, r2, r3 = l0[y], delta_l1[y], delta_l2[y], delta_l3_haar[y]
            rw1, rw2, rw3 = w1[y], w2[y], w3[y]
            ro = final_rgb[y]
            for x in range(size):
                a1 = rw1[x] * band1_gain
                a2 = rw2[x] * band2_gain
                a3 = rw3[x] * band3_gain
                c0, c1, c2, c3 = r0[x], r1[x], r2[x], r3[x]
                rr = _clamp01(c0[0] + a1 * c1[0] + a2 * c2[0] + a3 * c3[0])
                gg = _clamp01(c0[1] + a1 * c1[1] + a2 * c2[1] + a3 * c3[1])
                bb = _clamp01(c0[2] + a1 * c1[2] + a2 * c2[2] + a3 * c3[2])
                ro[x] = (rr, gg, bb)

        if clamp_dc_drift:
            mid_leaves = [lf for lf in leaves if lf.depth == d2_min]
            if mid_leaves:
                final_rgb = clamp_leaf_to_parent_mean(final_rgb, b1, mid_leaves, strength=0.20)

        if aces_output:
            # Optional studio ACES Filmic finishing roll-off (linear -> ACES -> sRGB)
            for y in range(size):
                row = final_rgb[y]
                for x in range(size):
                    c = row[x]
                    row[x] = (
                        _clamp01(linear_to_srgb(aces_filmic(c[0] ** 2.2 * 1.12))),
                        _clamp01(linear_to_srgb(aces_filmic(c[1] ** 2.2 * 1.12))),
                        _clamp01(linear_to_srgb(aces_filmic(c[2] ** 2.2 * 1.12))),
                    )

        hf_ret = compute_hf_retention(ref_rgb, final_rgb, sal_map)
        dc_drift = _measure_dc_boundary_drift(final_rgb, ref_rgb, leaves)
        seam_ratio = compute_seam_ratio(final_rgb, leaves, ref_rgb)
        psnr_db = compute_psnr(ref_rgb, final_rgb)

        report = {
            "hf_retention": round(hf_ret, 4),
            "dc_drift": round(dc_drift, 5),
            "seam_ratio": round(seam_ratio, 4),
            "psnr_db": round(psnr_db, 3),
            "aces_output": aces_output,
            "haar_subband_energies": haar_energies,
        }
        return (
            _wrap_rgb_grid(final_rgb, batched=was_batched),
            round(hf_ret, 4),
            round(dc_drift, 5),
            json.dumps(report, sort_keys=True),
        )


# ==============================================================================
# Standard ComfyUI Node Registry Mappings
# ==============================================================================

NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "AdaptiveQuadtreePlanner": AdaptiveQuadtreePlanner,
    "MultiDiffusionQuadtreeTileBlender": MultiDiffusionQuadtreeTileBlender,
    "LaplacianResidualInjector": LaplacianResidualInjector,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "AdaptiveQuadtreePlanner": "Teleion Adaptive Quadtree Planner (2:1 Balanced)",
    "MultiDiffusionQuadtreeTileBlender": "Teleion MultiDiffusion Quadtree Tile Blender",
    "LaplacianResidualInjector": "Teleion Laplacian/Haar Residual Injector",
}


def run_model_free_pipeline(
    plate: StudioReferencePlate,
    seed: int = 42,
    aces_output: bool = False,
) -> Dict[str, Any]:
    """
    Execute the full 3-node ComfyUI pipeline purely in Python (model-free) for
    end-to-end deterministic double-run verification.
    """
    coarse_rgb = _render_bilinear_block_base(plate.rgb, block_size=8)
    coarse_tensor = _wrap_rgb_grid(coarse_rgb, batched=True)
    detail_tensor = _wrap_rgb_grid(plate.rgb, batched=True)
    depth_mask = [plate.depth]
    saliency_mask = [plate.saliency]

    planner = AdaptiveQuadtreePlanner()
    plan, overlay_img, stats_json = planner.plan_quadtree(
        image=detail_tensor,
        max_depth=5,
        min_leaf_size=2,
        split_threshold=0.24,
        balance_2_to_1=True,
        focus_x=plate.focus_xy[0],
        focus_y=plate.focus_xy[1],
        depth_map=depth_mask,
        saliency_map=saliency_mask,
    )

    blender = MultiDiffusionQuadtreeTileBlender()
    blended_img, seam_ratio, blend_metrics = blender.blend_tiles(
        coarse_image=coarse_tensor,
        detail_image=detail_tensor,
        quadtree_plan=plan,
        steps=6,
        overlap_ratio=0.50,
        global_anchor_strength=0.32,
        min_refine_depth=5,
        seed=seed,
    )

    injector = LaplacianResidualInjector()
    final_img, hf_ret, dc_drift, report_json = injector.inject_residuals(
        base_image=blended_img,
        reference_detail=detail_tensor,
        quadtree_plan=plan,
        band1_gain=1.0,
        band2_gain=1.0,
        band3_gain=1.0,
        noise_shrinkage=0.012,
        clamp_dc_drift=True,
        aces_output=aces_output,
    )

    return {
        "quadtree_plan": plan,
        "overlay_preview": overlay_img,
        "stats_json": stats_json,
        "blended_image": blended_img,
        "blend_seam_ratio": seam_ratio,
        "blend_metrics_json": blend_metrics,
        "final_image": final_img,
        "hf_retention": hf_ret,
        "dc_drift": dc_drift,
        "report_json": report_json,
    }


if __name__ == "__main__":
    ref_plate = generate_studio_reference_plate(128)
    run_a = run_model_free_pipeline(ref_plate, seed=42, aces_output=False)
    run_b = run_model_free_pipeline(ref_plate, seed=42, aces_output=False)
    identical = (
        run_a["final_image"] == run_b["final_image"]
        and run_a["quadtree_plan"] == run_b["quadtree_plan"]
        and run_a["report_json"] == run_b["report_json"]
    )
    print(
        json.dumps(
            {
                "deterministic_double_run_identical": identical,
                "leaf_count": run_a["quadtree_plan"]["leaf_count"],
                "valid_2_to_1": run_a["quadtree_plan"]["valid_2_to_1"],
                "blend_seam_ratio": run_a["blend_seam_ratio"],
                "hf_retention": run_a["hf_retention"],
                "dc_drift": run_a["dc_drift"],
                "report": json.loads(run_a["report_json"]),
            },
            indent=2,
        )
    )

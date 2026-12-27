#!/usr/bin/env python3
"""
Frontier Breakthrough #2: Physical Camera Optics MTF-Capped Quadtree
====================================================================
AI upscalers and standard quadtrees routinely ruin photographic realism by
hallucinating razor-sharp detail inside optically defocused f/1.8 bokeh backgrounds
or fast 180-degree shutter motion-blur streaks.

This engine couples quadtree recursion directly to physical camera optics:
  1. Thin-lens Circle-of-Confusion diameter C(z) = K * |z - z_focus| / max(z, eps)
  2. 180-degree shutter motion-blur envelope M(x) = ||v(x)|| * shutter_fraction
  3. Optical MTF max resolvable leaf depth:
       max_depth_optical(q) = floor(log2(size / max(min_size, blur_radius_px)))

Measures compute savings AND Bokeh Anti-Hallucination Fidelity vs uncapped quadtree.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.quadtree_core import (
    AdaptiveQuadtree,
    QuadNode,
    StudioReferencePlate,
    compute_laplacian_map,
    compute_luminance,
    compute_psnr,
    compute_ssim,
    generate_studio_reference_plate,
)


def compute_optical_blur_map(
    plate: StudioReferencePlate,
    focus_depth: float = 0.28,
    f_stop: float = 1.8,
    focal_mm: float = 50.0,
    camera_pan_px: Tuple[float, float] = (2.6, -0.8),
    shutter_angle_deg: float = 180.0,
) -> List[List[float]]:
    """Compute per-pixel optical blur radius (in pixels) from DoF CoC + parallax shutter motion."""
    n = plate.size
    shutter_frac = shutter_angle_deg / 360.0
    # Thin-lens CoC scale proportional to (f / N)
    coc_scale = (focal_mm / max(1.0, f_stop)) * 0.42
    blur_map = [[0.0] * n for _ in range(n)]
    vx0, vy0 = camera_pan_px

    for y in range(n):
        for x in range(n):
            z = max(0.08, plate.depth[y][x])
            coc_px = coc_scale * abs(z - focus_depth) / max(0.22, z)
            # Depth-dependent parallax motion velocity (closer objects sweep faster on pan)
            parallax = 0.35 + 0.65 * (1.0 - z)
            motion_px = math.hypot(vx0 * parallax, vy0 * parallax) * shutter_frac
            blur_map[y][x] = max(coc_px, motion_px * 0.55)
    return blur_map


def apply_physical_optics_blur(
    rgb: List[List[Tuple[float, float, float]]],
    blur_map: List[List[float]],
) -> List[List[Tuple[float, float, float]]]:
    """Generate optically accurate ground-truth camera sensor image (DoF + motion blur)."""
    n = len(rgb)
    out = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            rad = int(min(4, round(blur_map[y][x] * 0.6)))
            if rad <= 0:
                out[y][x] = rgb[y][x]
                continue
            sr = sg = sb = wsum = 0.0
            inv_s2 = 1.0 / max(0.5, (blur_map[y][x] * 0.55) ** 2)
            for dy in range(-rad, rad + 1):
                yy = max(0, min(n - 1, y + dy))
                for dx in range(-rad, rad + 1):
                    xx = max(0, min(n - 1, x + dx))
                    w = math.exp(-(dx * dx + dy * dy) * inv_s2)
                    c = rgb[yy][xx]
                    sr += c[0] * w
                    sg += c[1] * w
                    sb += c[2] * w
                    wsum += w
            out[y][x] = (sr / wsum, sg / wsum, sb / wsum)
    return out


class OpticsMTFCappedQuadtree(AdaptiveQuadtree):
    """AdaptiveQuadtree whose maximum depth per cell is physically bounded by camera lens MTF."""

    def __init__(
        self,
        plate: StudioReferencePlate,
        blur_map: List[List[float]],
        max_depth: int = 5,
        min_size: int = 2,
        threshold: float = 0.22,
        balance_2_to_1: bool = True,
    ) -> None:
        self.blur_map = blur_map
        self.pruned_bokeh_nodes = 0
        super().__init__(
            plate=plate,
            max_depth=max_depth,
            min_size=min_size,
            threshold=threshold,
            mode="composite",
            balance_2_to_1=balance_2_to_1,
        )

    def _build(self, node: QuadNode) -> None:
        score = self._score_region(node)
        x0, y0, s = node.x, node.y, node.size
        x1, y1 = min(self.size, x0 + s), min(self.size, y0 + s)
        # Minimum blur in cell sets the finest physically resolvable feature size
        min_blur = 999.0
        for y in range(y0, y1):
            row = self.blur_map[y]
            for x in range(x0, x1):
                if row[x] < min_blur:
                    min_blur = row[x]

        # Physical MTF ceiling: never subdivide finer than the optical blur disc diameter
        min_resolvable_cell = max(float(self.min_size), min_blur * 1.65)
        optical_depth_cap = max(2, min(self.max_depth, int(math.floor(math.log2(self.size / min_resolvable_cell)))))

        must_split = node.depth < 2
        if node.depth < optical_depth_cap and node.size // 2 >= self.min_size:
            eff_thresh = self.threshold * (1.0 + 0.08 * max(0, node.depth - 2))
            if must_split or score >= eff_thresh:
                self._split_node(node)
                if node.children:
                    for ch in node.children:
                        self._build(ch)
        elif node.depth < self.max_depth and score >= self.threshold:
            self.pruned_bokeh_nodes += 1


def _simulate_detail_injection(
    base: List[List[Tuple[float, float, float]]],
    sharp_source: List[List[Tuple[float, float, float]]],
    leaves: List[QuadNode],
    size: int,
) -> List[List[Tuple[float, float, float]]]:
    """Simulate a generative detail pass whose sharpness scales with leaf depth."""
    out = [list(row) for row in base]
    for lf in leaves:
        # Deep leaves (depth 4-5) inject crisp detail; shallow bokeh leaves (depth 2-3) stay optically soft
        gain = max(0.15, min(1.0, (lf.depth - 1.8) / 3.2))
        for y in range(lf.y, min(size, lf.y + lf.size)):
            for x in range(lf.x, min(size, lf.x + lf.size)):
                rb, rs = base[y][x], sharp_source[y][x]
                out[y][x] = (
                    rb[0] + (rs[0] - rb[0]) * gain,
                    rb[1] + (rs[1] - rb[1]) * gain,
                    rb[2] + (rs[2] - rb[2]) * gain,
                )
    return out


def run_benchmark(plate: Optional[StudioReferencePlate] = None) -> Dict:
    plate = plate or generate_studio_reference_plate(128, film_grain=0.024)
    blur_map = compute_optical_blur_map(plate, focus_depth=0.28, f_stop=1.8, focal_mm=50.0)
    optical_gt = apply_physical_optics_blur(plate.rgb, blur_map)

    qt_uncapped = AdaptiveQuadtree(plate, max_depth=5, min_size=2, threshold=0.18, mode="composite", balance_2_to_1=True)
    qt_optics = OpticsMTFCappedQuadtree(plate, blur_map, max_depth=5, min_size=2, threshold=0.18, balance_2_to_1=True)

    base = qt_uncapped.render_bilinear_coarse_base(block_size=8)
    img_uncapped = _simulate_detail_injection(base, plate.rgb, qt_uncapped.leaves(), plate.size)
    img_optics = _simulate_detail_injection(base, plate.rgb, qt_optics.leaves(), plate.size)

    # Measure Bokeh Anti-Hallucination Error (excess unwanted HF Laplacian energy in defocused zones blur > 3.5px)
    lap_gt = compute_laplacian_map(compute_luminance(optical_gt))
    lap_unc = compute_laplacian_map(compute_luminance(img_uncapped))
    lap_opt = compute_laplacian_map(compute_luminance(img_optics))

    bokeh_err_unc = bokeh_err_opt = bokeh_px = 0.0
    for y in range(plate.size):
        for x in range(plate.size):
            if blur_map[y][x] >= 3.2:
                bokeh_err_unc += max(0.0, lap_unc[y][x] - lap_gt[y][x])
                bokeh_err_opt += max(0.0, lap_opt[y][x] - lap_gt[y][x])
                bokeh_px += 1.0

    bokeh_halluc_unc = bokeh_err_unc / max(1.0, bokeh_px)
    bokeh_halluc_opt = bokeh_err_opt / max(1.0, bokeh_px)
    halluc_reduction_pct = (1.0 - bokeh_halluc_opt / max(1e-9, bokeh_halluc_unc)) * 100.0
    leaf_savings_pct = (1.0 - len(qt_optics.leaves()) / max(1, len(qt_uncapped.leaves()))) * 100.0

    return {
        "name": "Physical Camera Optics MTF-Capped Quadtree (f/1.8 DoF + 180deg Shutter)",
        "uncapped_leaves": len(qt_uncapped.leaves()),
        "optics_capped_leaves": len(qt_optics.leaves()),
        "pruned_bokeh_nodes": qt_optics.pruned_bokeh_nodes,
        "extra_leaf_savings_pct": round(leaf_savings_pct, 2),
        "valid_2_to_1": qt_optics.check_2_to_1_valid()[0],
        "optical_gt_psnr_uncapped_db": round(compute_psnr(optical_gt, img_uncapped), 2),
        "optical_gt_psnr_optics_capped_db": round(compute_psnr(optical_gt, img_optics), 2),
        "optical_gt_ssim_uncapped": round(compute_ssim(optical_gt, img_uncapped), 4),
        "optical_gt_ssim_optics_capped": round(compute_ssim(optical_gt, img_optics), 4),
        "bokeh_hallucination_uncapped": round(bokeh_halluc_unc, 5),
        "bokeh_hallucination_optics_capped": round(bokeh_halluc_opt, 5),
        "bokeh_hallucination_reduction_pct": round(halluc_reduction_pct, 2),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_benchmark(), indent=2))

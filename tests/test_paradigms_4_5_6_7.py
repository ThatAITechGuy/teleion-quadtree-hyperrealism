#!/usr/bin/env python3
"""
Unit & Integration Verification Suite for Track 2:
  - Paradigm 4: UV-Space / Ptex Sparse Virtual Texturing & Clipmap Synthesizer
  - Paradigm 5: Adaptive Hierarchical Neural Field (Multi-Res Hash-Grid + Residual SIREN)
  - Paradigm 6: Hierarchical Quadtree 2D/3D Gaussian Splatting (QuADA-GS / 2DGS Surfels)
  - Paradigm 7: Adaptive Variance + Curvature Ray-Traced Quadtree + A-Trous SVGF Denoiser
  - Benchmark Ablations A & B, GLSL shader validity, and strict path / antipattern guards.

Run with:
  python3 -B -m unittest -v tests/test_paradigms_4_5_6_7.py
"""
from __future__ import annotations

import math
import re
import sys
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.quadtree_core import StudioReferencePlate, generate_studio_reference_plate
from engines import (
    paradigm_4_uv_virtual_clipmap as p4,
    paradigm_5_adaptive_siren_hashgrid as p5,
    paradigm_6_quadtree_2dgs_surfels as p6,
    paradigm_7_adaptive_pathtracer as p7,
)
import benchmark_all_8 as bench

REQUIRED_KEYS = {
    "paradigm_id",
    "name",
    "short_name",
    "category",
    "psnr_db",
    "ssim",
    "hf_retention",
    "seam_ratio",
    "compute_savings_pct",
    "leaf_count",
    "valid_2_to_1",
    "extra",
}


def _check_balanced_delimiters(code: str) -> bool:
    stack = []
    pairs = {")": "(", "}": "{", "]": "["}
    for ch in code:
        if ch in "({[":
            stack.append(ch)
        elif ch in ")}]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0


class TestParadigms4567(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plate: StudioReferencePlate = generate_studio_reference_plate(size=128, seed=42)

    def _assert_standard_contract(self, res: dict, expected_id: int, dt: float) -> None:
        self.assertTrue(REQUIRED_KEYS.issubset(res.keys()), f"Missing keys: {REQUIRED_KEYS - set(res.keys())}")
        self.assertEqual(res["paradigm_id"], expected_id)
        self.assertIsInstance(res["name"], str)
        self.assertIsInstance(res["short_name"], str)
        self.assertIsInstance(res["category"], str)
        self.assertTrue(res["valid_2_to_1"], f"Paradigm {expected_id} failed 2:1 neighbor balance")
        self.assertGreater(res["leaf_count"], 16)
        self.assertTrue(math.isfinite(res["psnr_db"]))
        self.assertGreaterEqual(res["ssim"], 0.0)
        self.assertLessEqual(res["ssim"], 1.0001)
        self.assertLess(dt, 2.5, f"Paradigm {expected_id} exceeded 2.5s budget: {dt:.3f}s")
        # Verify returned image integrity
        self.assertIn("image", res)
        img = res["image"]
        self.assertEqual(len(img), 128)
        self.assertEqual(len(img[0]), 128)
        sample_px = img[64][64]
        self.assertEqual(len(sample_px), 3)
        for ch in sample_px:
            self.assertGreaterEqual(ch, 0.0)
            self.assertLessEqual(ch, 1.0)

    def test_paradigm_4_uv_virtual_clipmap(self) -> None:
        t0 = time.perf_counter()
        res = p4.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        dt = time.perf_counter() - t0
        self._assert_standard_contract(res, expected_id=4, dt=dt)

        ex = res["extra"]
        self.assertEqual(ex["virtual_atlas_resolution"], "4096x4096")
        self.assertEqual(ex["mip_levels"], 5)
        self.assertGreater(ex["vram_savings_pct"], 60.0, "Expected >60% VRAM savings vs dense 4096x4096 PBR atlas")
        self.assertLess(ex["sparse_resident_vram_mb"], ex["dense_virtual_vram_mb"] * 0.4)
        self.assertGreater(ex["cache_hit_rate_pct"], 75.0)
        self.assertGreater(ex["view_shift_warm_hit_rate_pct"], 75.0)
        self.assertLess(ex["active_page_count"], ex["total_virtual_pages"])
        self.assertGreater(res["psnr_db"], 34.0)
        self.assertGreater(res["ssim"], 0.95)
        self.assertLess(res["seam_ratio"], 1.15)

    def test_paradigm_5_adaptive_siren_hashgrid_and_glsl(self) -> None:
        t0 = time.perf_counter()
        res = p5.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        dt = time.perf_counter() - t0
        self._assert_standard_contract(res, expected_id=5, dt=dt)

        ex = res["extra"]
        # Adaptive hierarchical field MUST decisively beat compact uniform SIREN baseline
        self.assertGreater(
            ex["adaptive_psnr_db"],
            ex["uniform_mlp_psnr_db"] + 5.0,
            f"Expected >= +5 dB gain over uniform SIREN: {ex['adaptive_psnr_db']} vs {ex['uniform_mlp_psnr_db']}",
        )
        self.assertGreater(res["ssim"], ex["uniform_mlp_ssim"] + 0.10)
        self.assertLess(ex["total_adaptive_params"], ex["dense_pixel_params"])
        self.assertGreater(ex["parameter_compression_ratio"], 1.5)
        self.assertGreater(res["compute_savings_pct"], 20.0)

        # Verify exported GLSL ES 3.00 fragment shader syntax & structural validity
        glsl = ex["glsl_shader"]
        self.assertIsInstance(glsl, str)
        self.assertTrue(glsl.startswith("#version 300 es"))
        self.assertIn("precision highp float;", glsl)
        self.assertIn("out vec4 fragColor;", glsl)
        self.assertIn("uint spatialHash2D(", glsl)
        self.assertIn("vec3 evalGlobalSIREN(", glsl)
        self.assertIn("vec3 evalMultiResHashGrid(", glsl)
        self.assertIn("float smoothWindowBox(", glsl)
        self.assertIn("void main()", glsl)
        self.assertIn("sin(", glsl)
        self.assertNotIn("nan", glsl.lower())
        self.assertNotIn("inf", glsl.lower())
        self.assertTrue(_check_balanced_delimiters(glsl), "Exported GLSL shader has unbalanced braces/parens")

    def test_paradigm_6_quadtree_2dgs_surfels(self) -> None:
        t0 = time.perf_counter()
        res = p6.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        dt = time.perf_counter() - t0
        self._assert_standard_contract(res, expected_id=6, dt=dt)

        ex = res["extra"]
        self.assertLess(ex["surfel_count"], ex["uniform_fine_surfel_count"])
        self.assertGreater(ex["primitive_reduction_pct"], 45.0)
        self.assertGreater(ex["mean_anisotropy_ratio"], 1.15, "Surfels should exhibit genuine edge anisotropy")
        self.assertGreater(res["psnr_db"], 32.0)
        self.assertGreater(res["ssim"], 0.94)
        self.assertLess(res["seam_ratio"], 1.12)

    def test_paradigm_7_adaptive_pathtracer_svgf(self) -> None:
        t0 = time.perf_counter()
        res = p7.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        dt = time.perf_counter() - t0
        self._assert_standard_contract(res, expected_id=7, dt=dt)

        ex = res["extra"]
        # Exact equal-ray-budget parity (within 2%)
        self.assertGreaterEqual(ex["ray_budget_parity_ratio"], 0.98)
        self.assertLessEqual(ex["ray_budget_parity_ratio"], 1.02)
        # Strict quality ladder: Uniform 4 spp < Adaptive Raw < Adaptive + A-Trous SVGF
        self.assertGreater(
            ex["adaptive_raw_psnr_db"],
            ex["uniform_psnr_db"],
            "Adaptive quadtree raw path tracing must beat equal-budget uniform 4 spp",
        )
        self.assertGreater(
            ex["adaptive_svgf_psnr_db"],
            ex["adaptive_raw_psnr_db"],
            "A-Trous SVGF denoiser must improve PSNR over raw adaptive path tracing",
        )
        self.assertGreater(
            ex["adaptive_svgf_psnr_db"],
            ex["uniform_psnr_db"] + 2.0,
            "Adaptive PT + SVGF must beat equal-budget uniform 4 spp by > 2.0 dB",
        )
        self.assertGreater(ex["adaptive_svgf_ssim"], ex["uniform_ssim"])
        self.assertGreater(ex["edge_sharpness_adaptive_svgf"], ex["edge_sharpness_uniform"])
        self.assertGreaterEqual(res["compute_savings_pct"], 70.0)
        # Verify adaptive SPP genuinely spans from 1 spp background up to 16 spp hero zones
        spp_dist = ex["spp_leaf_distribution"]
        self.assertIn("1spp", spp_dist)
        self.assertIn("16spp", spp_dist)

    def test_ablations_a_and_b(self) -> None:
        abl_a = bench.run_ablation_a_grain_splitting(size=128, max_depth=5, threshold=0.24)
        iso = abl_a["scenarios"]["cinema_iso_grain_0.048"]
        self.assertLess(
            iso["composite"]["wasted_bg_depth5_leaves"],
            iso["rgb_variance"]["wasted_bg_depth5_leaves"],
            "Composite criterion must suppress false grain splits on noisy flat background",
        )
        self.assertGreater(iso["wasted_bg_leaf_reduction_pct"], 40.0)
        self.assertGreater(iso["hero_precision_gain_pts"], 10.0)

        abl_b = bench.run_ablation_b_balancing_and_clamping(self.plate, max_depth=5, threshold=0.24)
        self.assertGreater(abl_b["unbalanced_raw"]["t_junction_2to1_violations"], 0)
        self.assertEqual(abl_b["balanced_2to1_plus_parent_clamp"]["t_junction_2to1_violations"], 0)
        self.assertTrue(abl_b["balanced_2to1_plus_parent_clamp"]["valid_2_to_1"])
        self.assertLess(
            abl_b["balanced_2to1_plus_parent_clamp"]["seam_ratio"],
            abl_b["unbalanced_raw"]["seam_ratio"],
            "2:1 balancing + parent-residual clamping must reduce boundary seam ratio",
        )
        self.assertGreater(abl_b["psnr_gain_db"], 0.5)

    def test_zero_hardcoded_home_paths_and_no_robotic_tts(self) -> None:
        track2_files = [
            PROJECT_ROOT / "engines" / "paradigm_4_uv_virtual_clipmap.py",
            PROJECT_ROOT / "engines" / "paradigm_5_adaptive_siren_hashgrid.py",
            PROJECT_ROOT / "engines" / "paradigm_6_quadtree_2dgs_surfels.py",
            PROJECT_ROOT / "engines" / "paradigm_7_adaptive_pathtracer.py",
            PROJECT_ROOT / "benchmark_all_8.py",
            PROJECT_ROOT / "tests" / "test_paradigms_4_5_6_7.py",
        ]
        home_path_re = re.compile(r"/Users/[A-Za-z0-9_.-]+/")
        tts_re = re.compile(r"\b(pyttsx3|espeak|espeak-ng|gTTS|speechSynthesis\.speak)\b")
        for fpath in track2_files:
            text = fpath.read_text(encoding="utf-8")
            # Avoid matching the regex literal itself inside this test file
            if fpath.name == "test_paradigms_4_5_6_7.py":
                text = "\n".join(ln for ln in text.splitlines() if "re.compile(" not in ln)
            self.assertIsNone(home_path_re.search(text), f"Hardcoded home path found in {fpath.name}")
            self.assertIsNone(tts_re.search(text), f"Banned robotic TTS reference found in {fpath.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

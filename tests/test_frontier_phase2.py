#!/usr/bin/env python3
"""Unit tests for Frontier Phase 2 breakthroughs (#5 Curvature CVT, #6 Null-Space TTA, #7 ReSTIR+NRC)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from frontier.manifold_geodesic_voronoi_tree import run_curvature_cvt_benchmark
from frontier.diffusion_score_distillation_residual import run_nullspace_tta_benchmark
from frontier.neural_importance_radiance_cache import run_restir_nrc_benchmark


class TestFrontierPhase2(unittest.TestCase):
    def test_5_curvature_weighted_cvt(self):
        res = run_curvature_cvt_benchmark()
        self.assertGreater(res["hero_vs_bg_cell_density_ratio"], 2.0)
        self.assertGreater(res["cvt_psnr_db"], 30.0)
        self.assertGreater(res["cvt_ssim"], 0.94)

    def test_6_downsampling_consistent_nullspace_tta(self):
        res = run_nullspace_tta_benchmark()
        self.assertGreater(res["downsampling_error_reduction_pct"], 95.0)
        self.assertLess(res["downsampling_rmse_nullspace_tta"], 0.001)
        self.assertGreater(res["psnr_gain_db"], 4.0)
        self.assertGreater(res["ssim_nullspace_tta"], res["ssim_unconstrained_ai"])

    def test_7_restir_reservoir_resampling(self):
        res = run_restir_nrc_benchmark()
        self.assertGreater(res["psnr_gain_db"], 4.0)
        self.assertGreater(res["variance_reduction_pct"], 55.0)
        self.assertGreater(res["restir_ssim"], res["naive_mc_ssim"])


if __name__ == "__main__":
    unittest.main()

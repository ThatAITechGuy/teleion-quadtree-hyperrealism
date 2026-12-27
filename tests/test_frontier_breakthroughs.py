#!/usr/bin/env python3
"""Unit tests verifying all 4 Frontier outside-the-box adaptive quadtree breakthroughs."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from frontier.anisotropic_structure_tensor_tree import run_benchmark as run_aniso
from frontier.physical_optics_mtf_quadtree import run_benchmark as run_optics
from frontier.pareto_evolutionary_autotuner import run_pareto_autotuner
from frontier.audio_physics_coupled_budget import run_budget_coupled_sequence


class TestFrontierBreakthroughs(unittest.TestCase):
    def test_1_anisotropic_structure_tensor_tree(self):
        res = run_aniso()
        self.assertGreater(res["split_kind_counts"]["split_x"] + res["split_kind_counts"]["split_y"], 0)
        self.assertGreater(res["anisotropic_psnr_db"], 30.0)
        self.assertGreater(res["anisotropic_ssim"], 0.94)

    def test_2_physical_optics_mtf_capped(self):
        res = run_optics()
        self.assertTrue(res["valid_2_to_1"])
        self.assertGreater(res["pruned_bokeh_nodes"], 0)
        self.assertGreater(res["extra_leaf_savings_pct"], 5.0)
        self.assertGreater(res["bokeh_hallucination_reduction_pct"], 10.0)
        self.assertGreaterEqual(res["optical_gt_psnr_optics_capped_db"], res["optical_gt_psnr_uncapped_db"])

    def test_3_pareto_evolutionary_autotuner(self):
        out_json = os.path.join(ROOT, "benchmarks", "pareto_optimal_recipes.json")
        res = run_pareto_autotuner(n_initial=12, n_evolve=8, out_path=out_json)
        self.assertGreaterEqual(res["pareto_frontier_count"], 3)
        self.assertTrue(os.path.exists(out_json))
        for prof in ("cinema_4k_archival", "realtime_60fps_webgl", "macro_pbr_detail", "balanced_knee"):
            self.assertIn(prof, res["profiles"])
            self.assertTrue(res["profiles"][prof]["metrics"]["valid_2_to_1"])

    def test_4_audio_physics_hard_budget(self):
        res = run_budget_coupled_sequence(n_frames=6, max_leaf_budget=340)
        self.assertTrue(res["budget_strictly_respected"])
        self.assertLessEqual(res["max_leaves_observed"], 340)
        self.assertGreater(res["mean_hotspot_vs_periphery_depth_gain"], 0.5)


if __name__ == "__main__":
    unittest.main()

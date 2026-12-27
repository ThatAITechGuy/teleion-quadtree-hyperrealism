#!/usr/bin/env python3
"""Unit tests for Closed-Loop Machine-Vision Inverse-Procedural Texture & Wear Critic."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision_fidelity.inverse_texture_and_wear_critic import run_vision_fidelity_suite


class TestVisionFidelityCritic(unittest.TestCase):
    def test_inverse_procedural_texture_and_wear_fit(self):
        res = run_vision_fidelity_suite()
        tex = res["inverse_procedural_texture_fit"]
        wear = res["physics_wear_regression"]

        self.assertGreater(tex["dists_error_reduction_pct"], 70.0)
        self.assertLess(tex["recovered_angle_error_deg"], 6.0)
        self.assertLessEqual(tex["recovered_freq_error_cycles"], 1.5)
        self.assertGreater(wear["r2_explained_variance"], 0.96)
        self.assertGreater(wear["wear_error_reduction_vs_uniform_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()

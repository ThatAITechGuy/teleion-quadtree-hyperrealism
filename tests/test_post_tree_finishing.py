#!/usr/bin/env python3
"""Unit tests verifying the 8-Stage Post-Quadtree / Post-Octree Cinema Finishing Stack."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from frontier.post_tree_cinema_finishing import run_post_tree_finishing_benchmark


class TestPostTreeCinemaFinishing(unittest.TestCase):
    def test_finishing_beats_raw_and_kills_usm_artifacts(self):
        res = run_post_tree_finishing_benchmark()
        raw = res["raw_quadtree_soft"]
        usm = res["naive_unsharp_mask"]
        cin = res["full_cinema_finishing_stack"]
        imp = res["improvements"]

        # Full cinema finishing improves PSNR and HF detail over soft raw quadtree output
        self.assertGreater(cin["psnr_db"], raw["psnr_db"])
        self.assertGreater(cin["hf_retention"], raw["hf_retention"])
        # Dramatically slashes USM ringing halos, chroma bleed, and bokeh sharpening noise
        self.assertGreater(imp["halo_reduction_vs_usm_pct"], 60.0)
        self.assertGreater(imp["chroma_bleed_reduction_vs_usm_pct"], 40.0)
        self.assertGreater(imp["bokeh_noise_reduction_vs_usm_pct"], 60.0)

    def test_glsl_finishing_shader_complete(self):
        glsl_path = os.path.join(ROOT, "shaders", "post_tree_cinema_finishing.glsl")
        with open(glsl_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("#version 300 es", src)
        for fn in ("opticsGatedRCAS", "directionalEdgeTighten", "subtleOpticalHalation", "stbnR2Dither", "acesFilmicODT"):
            self.assertIn(fn, src)
        self.assertEqual(src.count("{"), src.count("}"))
        self.assertEqual(src.count("("), src.count(")"))


if __name__ == "__main__":
    unittest.main()

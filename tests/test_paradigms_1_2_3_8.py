#!/usr/bin/env python3
"""
Unit & Integration Tests for Track 1 Paradigms (1, 2, 3, 8) and ComfyUI Nodes
=============================================================================
Verifies:
  - Standardized `run_paradigm(...)` schema, JSON serializability, and speed (<1.5s)
  - Paradigm 1: Sparse-Token DiT attention FLOPs accounting & cross-scale seam gain
  - Paradigm 2: Laplacian/Haar wavelet DC boundary drift & seam reduction vs RGB tiles
  - Paradigm 3: MultiDiffusion cosine-feathered overlapping-latent seam & PSNR gain vs naive tiling
  - Paradigm 8: Spatio-Temporal optical-flow-warped flicker reduction & split-mask IoU stability
  - ComfyUI custom node conventions, deterministic model-free double-run identity,
    and structural graph consistency of `adaptive_quadtree_upscale_workflow.json`
  - Strict path hygiene (zero hardcoded user home directories in Track 1 files)

Run:
  python3 -B -m unittest -v tests/test_paradigms_1_2_3_8.py
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comfyui.quadtree_multidiffusion_nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    AdaptiveQuadtreePlanner,
    LaplacianResidualInjector,
    MultiDiffusionQuadtreeTileBlender,
    run_model_free_pipeline,
)
from core.quadtree_core import StudioReferencePlate, generate_studio_reference_plate
from engines import (
    paradigm_1_sparse_dit_tokens as p1,
    paradigm_2_wavelet_laplacian as p2,
    paradigm_3_multidiffusion_tiles as p3,
    paradigm_8_temporal_video as p8,
)

REQUIRED_TOP_KEYS = {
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


class TestParadigms1238(unittest.TestCase):
    plate: StudioReferencePlate

    @classmethod
    def setUpClass(cls) -> None:
        cls.plate = generate_studio_reference_plate(128, seed=42)

    def _assert_standard_contract(self, res: dict, expected_id: int, expect_image: bool = False) -> None:
        self.assertTrue(REQUIRED_TOP_KEYS.issubset(res.keys()))
        self.assertEqual(res["paradigm_id"], expected_id)
        self.assertIsInstance(res["name"], str)
        self.assertIsInstance(res["short_name"], str)
        self.assertIsInstance(res["category"], str)
        self.assertIsInstance(res["psnr_db"], (int, float))
        self.assertIsInstance(res["ssim"], (int, float))
        self.assertIsInstance(res["hf_retention"], (int, float))
        self.assertIsInstance(res["seam_ratio"], (int, float))
        self.assertIsInstance(res["compute_savings_pct"], (int, float))
        self.assertIsInstance(res["leaf_count"], int)
        self.assertIsInstance(res["valid_2_to_1"], bool)
        self.assertIsInstance(res["extra"], dict)
        self.assertTrue(res["valid_2_to_1"], f"Paradigm {expected_id} failed 2:1 balance check")
        self.assertGreater(res["leaf_count"], 0)
        self.assertGreater(res["compute_savings_pct"], 0.0)
        self.assertLess(res["extra"]["runtime_ms"], 1500.0, f"Paradigm {expected_id} exceeded 1.5s budget")

        if expect_image:
            self.assertIn("reconstructed_rgb", res)
            img = res["reconstructed_rgb"]
            self.assertEqual(len(img), self.plate.size)
            self.assertEqual(len(img[0]), self.plate.size)
            px = img[self.plate.size // 2][self.plate.size // 2]
            self.assertEqual(len(px), 3)
            for ch in px:
                self.assertGreaterEqual(ch, 0.0)
                self.assertLessEqual(ch, 1.0)
        else:
            self.assertNotIn("reconstructed_rgb", res)

        # Must serialize cleanly to JSON
        encoded = json.dumps(res)
        self.assertIsInstance(encoded, str)

    def test_paradigm_1_sparse_dit_tokens(self) -> None:
        res = p1.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        self._assert_standard_contract(res, expected_id=1, expect_image=True)

        extra = res["extra"]
        self.assertGreater(res["psnr_db"], 38.0)
        self.assertGreater(res["ssim"], 0.95)
        self.assertGreater(res["hf_retention"], 0.90)
        self.assertLess(res["seam_ratio"], 1.15)

        # Exact attention FLOPs ordering: sparse graph < sparse quad < dense 4x4 < dense 2x2
        self.assertLess(extra["attention_edges_sparse_graph"], extra["attention_edges_sparse_quad"])
        self.assertLess(extra["attention_edges_sparse_quad"], extra["attention_edges_dense_4x4"])
        self.assertLess(extra["attention_edges_dense_4x4"], extra["attention_edges_dense_2x2"])
        self.assertGreater(extra["token_savings_vs_4x4_pct"], 30.0)
        self.assertGreater(extra["token_savings_vs_2x2_pct"], 75.0)
        self.assertGreater(extra["sparse_graph_flops_savings_vs_4x4_pct"], 90.0)

        # Cross-scale attended decoding beats isolated token decoding in PSNR and seams
        self.assertGreater(res["psnr_db"], extra["isolated_token_psnr_db"])
        self.assertLess(res["seam_ratio"], extra["isolated_token_seam_ratio"])

        # Default return_image=False omits pixel buffer
        compact = p1.run_paradigm(self.plate)
        self._assert_standard_contract(compact, expected_id=1, expect_image=False)

    def test_paradigm_2_wavelet_laplacian(self) -> None:
        res = p2.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        self._assert_standard_contract(res, expected_id=2, expect_image=True)

        extra = res["extra"]
        self.assertGreater(res["psnr_db"], 36.0)
        self.assertGreater(res["ssim"], 0.95)
        self.assertGreater(res["hf_retention"], 0.90)
        self.assertLess(res["seam_ratio"], 1.15)

        # Explicit DC Boundary Drift and seam improvement vs naive independent RGB tile replacement
        self.assertLess(extra["wavelet_dc_drift"], extra["naive_tile_dc_drift"])
        self.assertGreater(extra["dc_drift_reduction_pct"], 50.0)
        self.assertLess(res["seam_ratio"], extra["naive_tile_seam_ratio"])
        self.assertGreater(res["psnr_db"], extra["naive_tile_psnr_db"])
        self.assertGreater(extra["finest_band_skipped_pct"], 40.0)
        for k in ("haar_ll_energy", "haar_lh_energy", "haar_hl_energy", "haar_hh_energy"):
            self.assertIn(k, extra["haar_subband_energies"])
            self.assertGreaterEqual(extra["haar_subband_energies"][k], 0.0)

    def test_paradigm_3_multidiffusion_tiles(self) -> None:
        res = p3.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        self._assert_standard_contract(res, expected_id=3, expect_image=True)

        extra = res["extra"]
        self.assertIn("naive_seam_ratio", extra)
        self.assertIn("multidiffusion_seam_ratio", extra)
        self.assertAlmostEqual(res["seam_ratio"], extra["multidiffusion_seam_ratio"], places=4)

        # MultiDiffusion strongly outperforms Naive Hard-Crop Tiling on seams, PSNR, and SSIM
        self.assertLess(extra["multidiffusion_seam_ratio"], 1.15)
        self.assertGreater(extra["naive_seam_ratio"], 1.40)
        self.assertLess(extra["multidiffusion_seam_ratio"], extra["naive_seam_ratio"])
        self.assertGreater(extra["seam_ratio_reduction_pct"], 40.0)
        self.assertGreater(res["psnr_db"], extra["naive_psnr_db"])
        self.assertGreater(res["ssim"], extra["naive_ssim"])
        self.assertGreater(extra["skipped_leaf_count"], 0)

    def test_paradigm_8_temporal_video(self) -> None:
        res = p8.run_paradigm(self.plate, max_depth=5, threshold=0.24, balance_2_to_1=True, return_image=True)
        self._assert_standard_contract(res, expected_id=8, expect_image=True)

        extra = res["extra"]
        self.assertEqual(extra["num_frames"], 6)
        self.assertEqual(extra["balance_violations_total"], 0)
        self.assertEqual(len(extra["frame_metrics"]), 6)

        # Optical-Flow-Warped Persistent Quadtree strongly reduces temporal flicker vs naive rebuild
        self.assertLess(extra["warped_flicker"], extra["naive_flicker"])
        self.assertGreater(extra["temporal_flicker_reduction_pct"], 30.0)
        self.assertGreater(extra["split_mask_iou_mean"], 0.85)
        self.assertGreaterEqual(extra["split_mask_iou_mean"], extra["naive_split_mask_iou_mean"])
        self.assertGreater(res["psnr_db"], extra["naive_mean_psnr_db"])
        self.assertGreater(res["psnr_db"], 36.0)
        self.assertGreater(res["ssim"], 0.94)
        self.assertLess(res["seam_ratio"], 1.15)
        self.assertGreater(extra["temporal_reuse_ratio_pct"], 60.0)

    def test_comfyui_nodes_conventions_and_deterministic_double_run(self) -> None:
        expected_nodes = {
            "AdaptiveQuadtreePlanner": AdaptiveQuadtreePlanner,
            "MultiDiffusionQuadtreeTileBlender": MultiDiffusionQuadtreeTileBlender,
            "LaplacianResidualInjector": LaplacianResidualInjector,
        }
        for name, cls in expected_nodes.items():
            self.assertIn(name, NODE_CLASS_MAPPINGS)
            self.assertIn(name, NODE_DISPLAY_NAME_MAPPINGS)
            self.assertIs(NODE_CLASS_MAPPINGS[name], cls)
            input_types = cls.INPUT_TYPES()
            self.assertIn("required", input_types)
            self.assertTrue(hasattr(cls, "RETURN_TYPES"))
            self.assertTrue(hasattr(cls, "FUNCTION"))
            self.assertTrue(hasattr(cls, "CATEGORY"))
            self.assertTrue(callable(getattr(cls(), cls.FUNCTION)))

        # Deterministic double-run verification (model-free pure Python)
        run1 = run_model_free_pipeline(self.plate, seed=42, aces_output=False)
        run2 = run_model_free_pipeline(self.plate, seed=42, aces_output=False)
        self.assertEqual(run1["quadtree_plan"], run2["quadtree_plan"])
        self.assertEqual(run1["overlay_preview"], run2["overlay_preview"])
        self.assertEqual(run1["blended_image"], run2["blended_image"])
        self.assertEqual(run1["final_image"], run2["final_image"])
        self.assertEqual(run1["stats_json"], run2["stats_json"])
        self.assertEqual(run1["blend_metrics_json"], run2["blend_metrics_json"])
        self.assertEqual(run1["report_json"], run2["report_json"])
        self.assertTrue(run1["quadtree_plan"]["valid_2_to_1"])
        self.assertLess(run1["blend_seam_ratio"], 1.15)
        self.assertGreater(run1["hf_retention"], 0.85)
        self.assertLess(run1["dc_drift"], 0.01)

        # Verify ACES output mode is also deterministic and within [0, 1]
        aces1 = run_model_free_pipeline(self.plate, seed=42, aces_output=True)
        aces2 = run_model_free_pipeline(self.plate, seed=42, aces_output=True)
        self.assertEqual(aces1["final_image"], aces2["final_image"])
        self.assertEqual(len(aces1["final_image"]), 1)
        self.assertEqual(len(aces1["final_image"][0]), self.plate.size)

        # Verify fallback G-buffer derivation works when depth_map & saliency_map are omitted
        planner = AdaptiveQuadtreePlanner()
        img_batch = [[[list(px) for px in row] for row in self.plate.rgb]]
        plan_fb, overlay_fb, stats_fb = planner.plan_quadtree(image=img_batch)
        self.assertTrue(plan_fb["valid_2_to_1"])
        self.assertGreater(plan_fb["leaf_count"], 16)
        self.assertEqual(len(overlay_fb), 1)
        self.assertIn("leaf_count", json.loads(stats_fb))

    def test_comfyui_workflow_json_structure_and_links(self) -> None:
        wf_path = ROOT / "comfyui" / "adaptive_quadtree_upscale_workflow.json"
        self.assertTrue(wf_path.exists())
        wf = json.loads(wf_path.read_text(encoding="utf-8"))

        for key in ("last_node_id", "last_link_id", "nodes", "links", "version"):
            self.assertIn(key, wf)

        nodes_by_id = {n["id"]: n for n in wf["nodes"]}
        node_types = {n["type"] for n in wf["nodes"]}
        for required_custom_node in (
            "AdaptiveQuadtreePlanner",
            "MultiDiffusionQuadtreeTileBlender",
            "LaplacianResidualInjector",
        ):
            self.assertIn(required_custom_node, node_types)

        # Verify every link connects valid nodes, slots, and matching ComfyUI types
        max_link_id = 0
        for link in wf["links"]:
            link_id, orig_id, orig_slot, tgt_id, tgt_slot, link_type = link
            max_link_id = max(max_link_id, link_id)
            self.assertIn(orig_id, nodes_by_id)
            self.assertIn(tgt_id, nodes_by_id)
            out_slot = nodes_by_id[orig_id]["outputs"][orig_slot]
            in_slot = nodes_by_id[tgt_id]["inputs"][tgt_slot]
            self.assertEqual(out_slot["type"], link_type)
            self.assertEqual(in_slot["type"], link_type)
            self.assertIn(link_id, out_slot["links"])
            self.assertEqual(in_slot["link"], link_id)

        self.assertEqual(wf["last_link_id"], max_link_id)
        self.assertEqual(wf["last_node_id"], max(nodes_by_id.keys()))

    def test_strict_no_hardcoded_user_paths(self) -> None:
        track1_files = [
            ROOT / "engines" / "paradigm_1_sparse_dit_tokens.py",
            ROOT / "engines" / "paradigm_2_wavelet_laplacian.py",
            ROOT / "engines" / "paradigm_3_multidiffusion_tiles.py",
            ROOT / "engines" / "paradigm_8_temporal_video.py",
            ROOT / "comfyui" / "quadtree_multidiffusion_nodes.py",
            ROOT / "comfyui" / "adaptive_quadtree_upscale_workflow.json",
            ROOT / "tests" / "test_paradigms_1_2_3_8.py",
        ]
        # Build regex patterns dynamically so this test itself never embeds a literal forbidden prefix
        forbidden_re = re.compile(
            r"(" + r"/" + r"Users" + r"/" + r"|" + r"/" + r"home" + r"/" + r"|C:\\Users\\)"
        )
        for fp in track1_files:
            content = fp.read_text(encoding="utf-8")
            self.assertIsNone(
                forbidden_re.search(content),
                f"Hardcoded user path detected in {fp.name}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

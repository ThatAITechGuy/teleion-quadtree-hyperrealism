#!/usr/bin/env python3
"""
Stdlib verification suite for:
  1. Real FlightGear CAD .glb models + 2.5D Photometric Atlases & Relief Guide
  2. Massive 200+ Real Gov Image / 30+ Min Video Motion-Learning Corpus Harness
  3. Research Brain 42-Paper Knowledge Graph & 7 Beyond-Forza / KV-Cache / MoE / Fluid Experiments
  4. Offline Zero-CDN & Zero-Hardcoded-Path Hygiene for Real-CAD & Beyond-Forza Studios
"""
from __future__ import annotations

import json
import re
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_brain.literature_and_prompt_learning_engine import (
    KNOWLEDGE_GRAPH_42,
    run_all_research_experiments,
)
from vision_fidelity.massive_photo_video_motion_harness import (
    compute_sampling_bias_audit,
    evaluate_first_principles_motion_learning,
)


class TestRealCADAndResearchBrain(unittest.TestCase):
    def test_all_five_real_cad_glbs_and_25d_atlases_exist_and_valid(self) -> None:
        models_dir = REPO_ROOT / "aerospace_3d" / "models"
        self.assertTrue((models_dir / "THIRD_PARTY_LICENSES.md").exists())
        for aid in ("sr71", "f22", "f35", "b2", "f14"):
            glb = models_dir / f"{aid}_real_cad.glb"
            self.assertTrue(glb.exists(), f"Missing {glb}")
            raw = glb.read_bytes()
            magic, ver, length = struct.unpack_from("<III", raw, 0)
            self.assertEqual(magic, 0x46546C67)
            self.assertEqual(ver, 2)
            self.assertEqual(length, len(raw))
            self.assertLess(len(raw), int(1.65 * 1024 * 1024), f"{glb.name} exceeds 1.65 MiB")
            for suffix in ("albedo.jpg", "normal.jpg", "orm.jpg"):
                tex = models_dir / f"{aid}_25d_{suffix}"
                self.assertTrue(tex.exists(), f"Missing {tex}")
                self.assertGreater(tex.stat().st_size, 15_000)
        relief = models_dir / "sr71_25d_relief_guide.glb"
        self.assertTrue(relief.exists())
        self.assertEqual(struct.unpack_from("<I", relief.read_bytes(), 0)[0], 0x46546C67)

    def test_research_brain_42_papers_and_7_experiments_pass_gates(self) -> None:
        self.assertGreaterEqual(len(KNOWLEDGE_GRAPH_42), 42)
        res = run_all_research_experiments()
        ex = res["experiments"]
        self.assertGreater(ex["exp1_agx_vs_aces_hue_preservation"]["agx_hue_skew_reduction_vs_clip_pct"], 50.0)
        self.assertTrue(ex["exp2_kulla_conty_white_furnace"]["energy_conserved_above_98_5_pct"])
        self.assertTrue(ex["exp3_neural_texture_compression_ntc"]["meets_8x_36db_gate"])
        self.assertGreater(ex["exp4_lagarde_specular_cavity_occlusion"]["false_crevice_glare_eliminated_pct"], 85.0)
        self.assertGreater(ex["exp5_kv_cache_compression_30min_video_agent"]["kv_memory_compression_ratio_x"], 20.0)
        self.assertGreater(ex["exp6_adaptive_moe_pacer_and_lossfree_routing"]["load_imbalance_reduction_pct"], 80.0)
        self.assertGreater(ex["exp6_adaptive_moe_pacer_and_lossfree_routing"]["pacer_mod_compute_saved_pct"], 40.0)
        self.assertGreater(ex["exp7_fluid_on_material_and_aero_physics"]["roughness_collapse_at_saturated_pct"], 70.0)

    def test_sampling_bias_and_6dof_motion_learning_offline(self) -> None:
        synthetic_imgs = [
            {"view_bin": "three_quarter", "lighting_bin": "high_noon_clear"} for _ in range(80)
        ] + [
            {"view_bin": "top_planform", "lighting_bin": "overcast_diffuse"} for _ in range(10)
        ] + [
            {"view_bin": "macro_detail", "lighting_bin": "golden_hour"} for _ in range(10)
        ]
        bias = compute_sampling_bias_audit(synthetic_imgs)
        self.assertGreater(bias["kl_bias_reduction_pct"], 95.0)
        motion = evaluate_first_principles_motion_learning()
        self.assertGreater(motion["motion_realism_error_reduction_pct"], 50.0)

    def test_new_studios_zero_cdn_and_zero_home_paths(self) -> None:
        files = [
            REPO_ROOT / "aerospace_3d" / "Teleion-RealCAD-25D-Matched-Showroom.html",
            REPO_ROOT / "aerospace_3d" / "Teleion-UltraPoly-Aerospace-Showroom.html",
            REPO_ROOT / "Beyond-Forza-PBR-Macro-Lab.html",
            REPO_ROOT / "threejs_hyperrealism" / "TeleionBeyondForzaMaterials.js",
            REPO_ROOT / "docs" / "BEYOND_FORZA_20MB_KVCACHE_MOE_FLUIDS_AND_ARXIV_SYNTHESIS.md",
        ]
        home_re = re.compile(r"/(Users|home)/[A-Za-z0-9_.-]+/")
        cdn_re = re.compile(r"https?://(cdn\.|unpkg\.|cdnjs\.|fonts\.googleapis)", re.I)
        for p in files:
            txt = p.read_text(encoding="utf-8")
            self.assertIsNone(home_re.search(txt), f"Hardcoded home path in {p.name}")
            if p.suffix in (".html", ".js"):
                self.assertIsNone(cdn_re.search(txt), f"External CDN in {p.name}")


if __name__ == "__main__":
    unittest.main()

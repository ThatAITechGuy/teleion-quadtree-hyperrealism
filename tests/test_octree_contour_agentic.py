#!/usr/bin/env python3
"""
Unit & Integration Test Suite for Track 5:
  - 3D Analytical SDF & Contour-Vector-Guided Hermite QEF Octree
  - Specialist Micro-Model Fleet vs Adaptive FiLM+LoRA HyperNetwork vs Monolithic MLP
  - 4-Agent Closed-Loop Autonomous Critic-Refiner Orchestrator & Rollback Guards
  - Benchmark JSON Schema & Offline Cinema-Quality HTML Hygiene Verification

Pure Python stdlib (`python3 -B -m unittest -v tests/test_octree_contour_agentic.py`).
"""
from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from octree_agentic.contour_vector_octree import (
    ContourVectorOctree,
    IsotropicSparseOctree,
    StudioSDFScene,
    run_contour_octree_benchmark,
    solve_qef_3x3_tikhonov,
)
from octree_agentic.micromodel_hypernet_film import (
    SPECIALIST_NAMES,
    run_micromodel_hypernet_benchmark,
)
from octree_agentic.agentic_critic_refiner_loop import (
    AgenticCriticRefinerOrchestrator,
    PerceptualQACriticAgent,
    run_agentic_loop_and_save_benchmark,
)


class TestContourVectorOctree(unittest.TestCase):
    def test_qef_snaps_exact_3d_90_degree_corner(self) -> None:
        """Verify 3x3 Tikhonov QEF snaps exact intersection of 3 orthogonal planes (sharp corner)."""
        # Corner at (0.5, 0.5, 0.5) intersected by planes x=0.5, y=0.5, z=0.5
        pts = [(0.5, 0.2, 0.3), (0.2, 0.5, 0.3), (0.2, 0.3, 0.5)]
        nrms = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        v_qef, p_mean, rms = solve_qef_3x3_tikhonov(
            pts, nrms, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), reg_lambda=1e-5
        )
        # QEF snaps within 1e-4 of exact corner (0.5, 0.5, 0.5), whereas p_mean is chamfered inward!
        err_qef = math.dist(v_qef, (0.5, 0.5, 0.5))
        err_mid = math.dist(p_mean, (0.5, 0.5, 0.5))
        self.assertLess(err_qef, 1e-4)
        self.assertGreater(err_mid, 0.25)
        self.assertLess(rms, 1e-4)

    def test_analytical_sdf_scene_primitives_and_unit_normals(self) -> None:
        scene = StudioSDFScene()
        # Center of titanium sphere is inside solid (d < 0)
        self.assertLess(scene.eval_sdf(-0.34, 0.08, 0.0), -0.30)
        # Center of machined equatorial bevel groove exterior rim is carved out (d > 0)
        self.assertGreater(scene.eval_sdf(-0.34 + 0.36, 0.08, 0.0), 0.01)
        # Center of glass sphere is inside solid (d < 0)
        self.assertLess(scene.eval_sdf(0.42, 0.02, 0.12), -0.20)
        # Far studio corner is empty air (d > 0)
        self.assertGreater(scene.eval_sdf(0.95, 0.95, 0.95), 0.30)
        # Check analytic normals are unit length across all material primitives
        for pt in [
            (-0.34, 0.08 + 0.36, 0.0),      # titanium top pole
            (-0.34 + 0.316, 0.08, 0.0),     # machined groove floor
            (0.42 + 0.25, 0.02, 0.12),      # optical glass surface
            (0.0, -0.30, 0.0),              # calibration plinth top face
        ]:
            n, _, _, _, _ = scene.eval_normal_curvature_crease(*pt)
            mag = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
            self.assertAlmostEqual(mag, 1.0, places=5)

    def test_contour_octree_benchmark_beats_isotropic_and_valid_3d_2_to_1(self) -> None:
        res = run_contour_octree_benchmark(max_depth=6)
        self.assertEqual(res["dense_voxels"], 262144)
        self.assertLess(res["runtime_ms"], 2500.0)

        hm = res["headline_metrics"]
        self.assertGreater(hm["voxel_compression_pct"], 95.0)
        self.assertGreater(hm["crease_surface_error_reduction_pct"], 40.0)
        self.assertGreater(hm["contour_leaf_savings_pct"], 35.0)
        self.assertLess(hm["normal_fidelity_deg"], 2.0)
        self.assertTrue(hm["valid_3d_2_to_1"])

        iso = res["isotropic_sparse_octree"]
        cv = res["contour_vector_qef_octree"]
        self.assertEqual(iso["balance_violations"], 0)
        self.assertEqual(cv["balance_violations"], 0)
        self.assertLess(cv["total_leaves"], iso["total_leaves"])
        self.assertLess(cv["mean_crease_sdf_error"], iso["mean_crease_sdf_error"])
        self.assertGreater(cv["extracted_contour_vectors"], 500)


class TestMicroModelAndFiLMHyperNet(unittest.TestCase):
    def test_neural_training_hierarchy_and_film_telemetry(self) -> None:
        res = run_micromodel_hypernet_benchmark(size=64)
        self.assertLess(res["runtime_ms"], 2500.0)

        mono = res["monolithic_uniform_mlp"]
        fleet = res["specialist_micro_model_fleet"]
        hyper = res["adaptive_film_lora_hypernet"]

        # Genuine training convergence: final loss strictly lower than initial loss for all 3 models
        self.assertLess(mono["final_loss"], mono["initial_loss"])
        self.assertLess(fleet["final_loss"], fleet["initial_loss"])
        self.assertLess(hyper["final_loss"], hyper["initial_loss"])

        # Specialist fleet routes leaves to all 5 required specialists with fewer active params/leaf
        self.assertEqual(tuple(fleet["specialists"]), SPECIALIST_NAMES)
        for sname in SPECIALIST_NAMES:
            self.assertGreater(fleet["routed_leaf_counts"][sname], 0)
        self.assertLess(fleet["active_params_per_leaf"], mono["active_params_per_leaf"])

        # Strict quality hierarchy: Adaptive FiLM+LoRA HyperNet > 5-Specialist Fleet > Monolithic MLP
        self.assertGreater(fleet["psnr_db"], mono["psnr_db"])
        self.assertGreater(hyper["psnr_db"], fleet["psnr_db"])
        self.assertGreater(hyper["hypernet_psnr_gain_db"], 0.8)
        self.assertGreater(hyper["ssim"], mono["ssim"])
        self.assertGreater(hyper["crease_hf_retention"], fleet["crease_hf_retention"])
        self.assertGreater(fleet["crease_hf_retention"], mono["crease_hf_retention"])

        # FiLM modulation telemetry present for all 5 regimes
        tel = hyper["film_lora_modulation_by_regime"]
        for sname in SPECIALIST_NAMES:
            self.assertIn(sname, tel)
            self.assertGreater(tel[sname]["mean_lora_delta_w_norm"], 0.0)


class TestAgenticCriticRefinerLoop(unittest.TestCase):
    def test_four_pass_monotonic_convergence_rollbacks_and_strict_gates(self) -> None:
        orch = AgenticCriticRefinerOrchestrator(size=64, seed=42)
        res = orch.run_all_passes()

        self.assertEqual(res["num_passes"], 4)
        self.assertLess(res["runtime_ms"], 2500.0)
        self.assertTrue(res["monotonic_psnr"])
        self.assertTrue(res["monotonic_ssim"])
        self.assertGreater(res["total_psnr_gain_db"], 8.0)

        # Automatic Critic rollback mechanism genuinely triggered & logged structured records
        self.assertGreater(res["total_rollbacks"], 0)
        rb0 = res["rollback_events"][0]
        self.assertEqual(rb0["action"], "ROLLED_BACK")
        self.assertIn("reason", rb0)

        # Strict final QA gates on Pass 3
        fq = res["final_qa_report"]
        self.assertEqual(fq["pass_idx"], 3)
        self.assertEqual(fq["gate_status"], "PASS")
        self.assertLessEqual(fq["seam_ratio"], PerceptualQACriticAgent.SEAM_RATIO_MAX)
        self.assertLessEqual(fq["halo_index"], PerceptualQACriticAgent.HALO_INDEX_MAX)
        self.assertGreaterEqual(fq["identity_lock_pct"], PerceptualQACriticAgent.IDENTITY_LOCK_MIN)
        self.assertTrue(fq["valid_2_to_1"])
        self.assertEqual(fq["balance_violations"], 0)
        self.assertGreaterEqual(fq["psnr_db"], 34.0)
        self.assertGreaterEqual(fq["ssim"], 0.96)

    def test_saved_benchmark_json_exists_and_clean(self) -> None:
        bench_path = REPO_ROOT / "benchmarks" / "octree_agentic_results.json"
        if not bench_path.exists():
            run_agentic_loop_and_save_benchmark(bench_path)
        raw = bench_path.read_text(encoding="utf-8")
        # Zero hardcoded machine-local home paths
        self.assertIsNone(re.search(r"/(?:Users|home)/[A-Za-z0-9._-]+/", raw))
        data = json.loads(raw)
        self.assertTrue(data["pure_python_stdlib"])
        self.assertIn("contour_vector_octree", data)
        self.assertIn("micromodel_hypernet_film", data)
        self.assertIn("agentic_critic_refiner_loop", data)
        self.assertEqual(data["agentic_critic_refiner_loop"]["final_qa_report"]["gate_status"], "PASS")


class TestOfflineStudioHTMLHygiene(unittest.TestCase):
    def test_octree_contour_agentic_studio_offline_and_cinema_compliant(self) -> None:
        html_path = REPO_ROOT / "Octree-Contour-Agentic-Studio.html"
        self.assertTrue(html_path.exists())
        text = html_path.read_text(encoding="utf-8")

        # Zero external CDN / http / https URLs
        self.assertNotIn("http://", text)
        self.assertNotIn("https://", text)
        # Local offline Three.js importmap
        self.assertIn("./vendor/three.module.js", text)
        self.assertIn("./vendor/OrbitControls.js", text)
        # ACES Filmic & tabular-nums & all 4 modes + Agentic controls
        self.assertIn("ACESFilmicToneMapping", text)
        self.assertIn("tabular-nums", text)
        for mode_id in ('data-mode="octree"', 'data-mode="contour"', 'data-mode="hypernet"', 'data-mode="agentic"'):
            self.assertIn(mode_id, text)
        self.assertIn("btnStepPass", text)
        self.assertIn("btnAutoConverge", text)
        self.assertIn("btnExportTrace", text)
        # Zero low-poly / wireframe / local path leaks
        self.assertIsNone(re.search(r"\bflatShading\s*:\s*true\b", text))
        self.assertIsNone(re.search(r"\bwireframe\s*:\s*true\b", text))
        self.assertIsNone(re.search(r"/(?:Users|home)/[A-Za-z0-9._-]+/", text))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
Unit Tests for Track F: Multi-View Orthographic Silhouette Critic,
Differentiable Inverse-GGX PBR Optimizer, Cross-Asset Wear Transfer &
Pure-Python 1024x512 Proof Plate Verification.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_fidelity.multiview_silhouette_and_pbr_reconstructor import (
    AIRCRAFT_SPECS,
    AEROSPACE_PBR_MATERIALS,
    INIT_PBR_GUESS,
    _build_sphere_probe_geometry,
    _precompute_capture_samples,
    eval_ggx_sample,
    ggx_loss_and_analytic_grad,
    run_full_multiview_inverse_pbr_suite,
)

JSON_PATH = os.path.join(ROOT, "benchmarks", "multiview_inverse_pbr_results.json")
PNG_PATH = os.path.join(ROOT, "media", "images", "12_multiview_silhouette_and_inverse_ggx_audit.png")
DOC_PATH = os.path.join(ROOT, "docs", "MACHINE_VISION_FIDELITY_AND_INVERSE_PROCEDURAL_ARCHITECTURE.md")


def _parse_png_ihdr_and_verify_idat(png_path: str) -> tuple[int, int, int, int, int]:
    """Pure-stdlib PNG header, CRC32, and IDAT zlib decompression verifier."""
    with open(png_path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("Invalid PNG magic signature")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks = bytearray()
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        crc_read = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        crc_calc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        if crc_read != crc_calc:
            raise AssertionError(f"CRC mismatch in PNG chunk {tag!r}")
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            idat_chunks.extend(payload)
        elif tag == b"IEND":
            saw_iend = True
            break
        pos += 12 + length

    if not saw_iend:
        raise AssertionError("PNG missing IEND chunk")
    raw = zlib.decompress(bytes(idat_chunks))
    expected_len = height * (1 + width * 3)
    if len(raw) != expected_len:
        raise AssertionError(f"Decompressed PNG byte size {len(raw)} != expected {expected_len}")
    return width, height, bit_depth, color_type, len(data)


class TestMultiviewInversePBRSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = run_full_multiview_inverse_pbr_suite(
            write_outputs=True,
            json_path=JSON_PATH,
            png_path=PNG_PATH,
        )

    def test_01_fast_pure_stdlib_runtime_and_overall_gates(self) -> None:
        gates = self.results["overall_gates"]
        self.assertEqual(gates["status"], "PASS")
        self.assertTrue(gates["pass3_mean_3view_iou_ge_0_965"])
        self.assertTrue(gates["chamfer_reduction_ge_85pct"])
        self.assertTrue(gates["all_aircraft_monotonic_p1_p2_p3"])
        self.assertTrue(gates["inverse_ggx_mae_le_2_0_pct"])
        self.assertTrue(gates["inverse_ggx_psnr_ge_42_db"])
        self.assertTrue(gates["cross_asset_wear_corr_ge_0_98"])
        self.assertLess(self.results["runtime_seconds"]["total_s"], 10.0)

    def test_02_module1_multiview_silhouette_monotonic_progression(self) -> None:
        m1 = self.results["module1_multiview_silhouette_critic"]
        self.assertEqual(m1["grid_resolution"], [96, 96])
        self.assertEqual(m1["views_evaluated"], ["top", "side", "front"])
        self.assertEqual(m1["aircraft_configs_evaluated"], 6)
        self.assertTrue(m1["all_monotonic_pass1_to_pass3"])

        # All 5 aircraft (including F-14D unswept & swept) must be present and strictly monotonic
        for ac_id in ("sr71", "f22", "f35", "b2", "f14_unswept", "f14_swept"):
            self.assertIn(ac_id, m1["aircraft"])
            ac = m1["aircraft"][ac_id]
            self.assertTrue(ac["monotonic_pass1_to_pass3"], f"{ac_id} not monotonic")
            p1 = ac["passes"]["pass1"]
            p2 = ac["passes"]["pass2"]
            p3 = ac["passes"]["pass3"]
            self.assertLess(p1["mean_3view_iou"], p2["mean_3view_iou"])
            self.assertLess(p2["mean_3view_iou"], p3["mean_3view_iou"])
            self.assertLess(p1["mean_3view_dice_f1"], p2["mean_3view_dice_f1"])
            self.assertLess(p2["mean_3view_dice_f1"], p3["mean_3view_dice_f1"])
            self.assertGreater(p1["mean_3view_chamfer_px"], p2["mean_3view_chamfer_px"])
            self.assertGreater(p2["mean_3view_chamfer_px"], p3["mean_3view_chamfer_px"])
            self.assertGreater(p1["mean_3view_chamfer_m"], p2["mean_3view_chamfer_m"])
            self.assertGreater(p2["mean_3view_chamfer_m"], p3["mean_3view_chamfer_m"])
            self.assertGreaterEqual(p3["mean_3view_iou"], 0.965)
            self.assertGreaterEqual(ac["chamfer_px_reduction_p1_to_p3_pct"], 85.0)
            self.assertGreaterEqual(ac["chamfer_m_reduction_p1_to_p3_pct"], 85.0)

        fleet = m1["fleet_pass_progression"]
        self.assertGreaterEqual(fleet["pass3"]["mean_3view_iou"], 0.965)
        self.assertGreaterEqual(m1["fleet_chamfer_px_reduction_p1_to_p3_pct"], 85.0)
        self.assertGreaterEqual(m1["fleet_chamfer_m_reduction_p1_to_p3_pct"], 85.0)
        self.assertEqual(len(AIRCRAFT_SPECS), 6)

    def test_03_module2_analytic_ggx_gradients_match_finite_differences(self) -> None:
        probe_pts = _build_sphere_probe_geometry(n_rings=5, n_sectors=6)
        mat = AEROSPACE_PBR_MATERIALS[0]
        samples = _precompute_capture_samples(probe_pts, mat["anisotropy"])
        gt = (mat["albedo"][0], mat["albedo"][1], mat["albedo"][2], mat["roughness"], mat["metallic"])
        targets = [eval_ggx_sample(s, gt) for s in samples]
        test_p = (0.31, 0.35, 0.42, 0.44, 0.52)

        _, g_ana = ggx_loss_and_analytic_grad(samples, targets, test_p)
        eps = 1e-6
        for i in range(5):
            pp = list(test_p)
            pm = list(test_p)
            pp[i] += eps
            pm[i] -= eps
            lp, _ = ggx_loss_and_analytic_grad(samples, targets, tuple(pp))
            lm, _ = ggx_loss_and_analytic_grad(samples, targets, tuple(pm))
            g_fd = (lp - lm) / (2.0 * eps)
            rel_err = abs(g_ana[i] - g_fd) / max(1e-6, abs(g_fd))
            self.assertLess(rel_err, 1e-5, f"Analytic grad mismatch on param {i}: rel_err={rel_err}")

    def test_04_module2_inverse_ggx_pbr_recovery_all_5_materials(self) -> None:
        m2 = self.results["module2_inverse_ggx_pbr_optimizer"]
        self.assertEqual(m2["studio_lights_count"], 8)
        self.assertEqual(len(m2["materials"]), 5)
        self.assertLessEqual(m2["mean_param_mae_pct"], 2.0)
        self.assertLessEqual(m2["max_material_mae_pct"], 2.0)
        self.assertGreaterEqual(m2["mean_final_psnr_db"], 42.0)
        self.assertGreaterEqual(m2["min_material_psnr_db"], 42.0)
        self.assertLess(m2["max_analytic_vs_fd_grad_rel_err"], 1e-5)

        expected_ids = {
            "sr71_titanium", "f22_ram_camo", "f35_have_glass_v",
            "gold_ito_canopy", "carbon_nozzle",
        }
        seen_ids = set()
        for mat in m2["materials"]:
            seen_ids.add(mat["id"])
            self.assertEqual(mat["initial_guess"]["roughness"], INIT_PBR_GUESS[3])
            self.assertLessEqual(mat["param_mae_pct"], 2.0, f"{mat['id']} MAE > 2.0%")
            self.assertGreaterEqual(mat["final_psnr_db"], 42.0, f"{mat['id']} PSNR < 42 dB")
            self.assertGreater(mat["final_psnr_db"], mat["initial_psnr_db"] + 25.0)
            self.assertLess(mat["final_loss"], mat["initial_loss"] * 0.01)
        self.assertEqual(seen_ids, expected_ids)

    def test_05_module3_cross_asset_octant_wear_transfer(self) -> None:
        m3 = self.results["module3_cross_asset_octant_wear_transfer"]
        self.assertEqual(m3["source_asset"], "sr71")
        self.assertEqual(m3["novel_target_octants_total"], 1024)
        self.assertTrue(m3["all_targets_meet_correlation_0_98"])
        self.assertGreaterEqual(m3["mean_cross_asset_physics_correlation_r"], 0.98)
        self.assertGreaterEqual(m3["min_cross_asset_physics_correlation_r"], 0.98)
        self.assertGreater(
            m3["mean_cross_asset_physics_correlation_r"],
            m3["mean_naive_uv_copy_correlation_r"] + 0.50,
        )
        for asset_id in ("f22", "f35", "b2", "f14"):
            t = m3["target_assets"][asset_id]
            self.assertTrue(t["meets_correlation_0_98"])
            self.assertGreaterEqual(t["physics_correlation_r"], 0.98)
            self.assertGreater(t["rmse_reduction_vs_uv_copy_pct"], 85.0)
            self.assertLess(t["streamline_tangent_alignment_err_deg"], 2.0)

    def test_06_json_schema_png_integrity_and_portable_doc(self) -> None:
        # Verify JSON artifact on disk
        self.assertTrue(os.path.isfile(JSON_PATH))
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            disk_json = json.load(f)
        for req_key in (
            "schema_version",
            "runtime_seconds",
            "module1_multiview_silhouette_critic",
            "module2_inverse_ggx_pbr_optimizer",
            "module3_cross_asset_octant_wear_transfer",
            "proof_plate_artifact",
            "overall_gates",
        ):
            self.assertIn(req_key, disk_json)
        self.assertEqual(disk_json["overall_gates"]["status"], "PASS")

        # Verify 1024x512 RGB PNG integrity (magic, CRCs, zlib stream)
        self.assertTrue(os.path.isfile(PNG_PATH))
        w, h, bd, ct, nbytes = _parse_png_ihdr_and_verify_idat(PNG_PATH)
        self.assertEqual((w, h), (1024, 512))
        self.assertEqual(bd, 8)
        self.assertEqual(ct, 2)  # Truecolor RGB
        self.assertGreater(nbytes, 15000)

        # Verify Monograph exists, covers all 7 pillars, and leaks zero local home paths
        self.assertTrue(os.path.isfile(DOC_PATH))
        with open(DOC_PATH, "r", encoding="utf-8") as f:
            doc_text = f.read()
        self.assertNotIn("/Users/", doc_text)
        self.assertNotIn("/home/", doc_text)
        for keyword in (
            "Chamfer", "DISTS", "Sliced Wasserstein", "Delta E",
            "Structure Tensor", "1/f^", "64x", "Cook-Torrance",
            "MatFormer", "ControlMat", "SAM2", "DINOv2", "CLIP", "Atomic Rollback",
        ):
            self.assertIn(keyword, doc_text, f"Missing expected section/topic in monograph: {keyword}")


if __name__ == "__main__":
    unittest.main()

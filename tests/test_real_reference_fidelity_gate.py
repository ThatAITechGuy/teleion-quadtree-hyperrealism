#!/usr/bin/env python3
"""Unit tests for the Real-Reference 3D, Photo & Video Fidelity Gate (AP-R01..AP-R07)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_fidelity.real_reference_fidelity_gate import (
    append_learning_ledger,
    evaluate_asset_audit,
    evaluate_setpoints_and_macros,
    run_gate,
)


class TestRealReferenceFidelityGate(unittest.TestCase):
    def test_blocks_under_detailed_toy_assets_and_flat_environments(self) -> None:
        toy_audit = {
            "aircraft": {
                "b2": {
                    "measured_webgl2_box3": {
                        "triangle_count": 4600,
                        "mesh_count": 19,
                        "instanced_rivets": 0,
                        "texture_resolution": 1024,
                        "pbr_channels": 3,
                        "has_glazed_cockpit_interior": False,
                        "nozzle_petal_count": 0,
                        "has_micro_detail_stack": False,
                    }
                }
            },
            "environment": {
                "terrain_or_water_triangles": 2000,
                "landmark_triangles": 48,
            },
        }
        findings = evaluate_asset_audit(toy_audit)
        rule_ids = {f.rule_id for f in findings if f.severity == "BLOCK"}
        self.assertIn("AP-R01", rule_ids)
        self.assertIn("AP-R02", rule_ids)
        self.assertIn("AP-R03", rule_ids)
        self.assertIn("AP-R04", rule_ids)

    def test_passes_pass5_ultrapoly_asset_and_real_environment(self) -> None:
        ultra_audit = {
            "aircraft": {
                "sr71": {
                    "measured_webgl2_box3": {
                        "total_triangles": 185000,
                        "subassembly_count": 72,
                        "instanced_rivets": 4800,
                        "texture_resolution": 2048,
                        "pbr_channels": 5,
                        "has_glazed_cockpit_interior": True,
                        "nozzle_petal_count": 24,
                        "has_micro_detail_stack": True,
                    }
                }
            },
            "environment": {
                "terrain_or_water_triangles": 100352,
                "landmark_triangles": 24500,
            },
        }
        findings = evaluate_asset_audit(ultra_audit)
        self.assertEqual([f for f in findings if f.severity == "BLOCK"], [])

    def test_blocks_low_real_photo_score_and_missing_macros(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "wide_only.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            findings = evaluate_setpoints_and_macros(
                {"render_evaluations": {"f22": {"real_photo_fidelity_score": 52.0, "prescriptions": [{"camo_contrast_scale": 0.45}]}}},
                render_dir=d,
            )
            rule_ids = {f.rule_id for f in findings if f.severity == "BLOCK"}
            self.assertIn("AP-R05", rule_ids)
            self.assertIn("AP-R07", rule_ids)

    def test_learning_ledger_atomic_rollback_on_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            e1 = append_learning_ledger(lp, "sr71", 88.0, 0, 0, {"pass": 5})
            self.assertEqual(e1["decision"], "ACCEPT")
            e2 = append_learning_ledger(lp, "sr71", 74.0, 0, 1, {"pass": 5, "bad_mutation": True})
            self.assertEqual(e2["decision"], "ROLLBACK")
            self.assertLess(e2["delta_vs_best"], 0.0)
            e3 = append_learning_ledger(lp, "sr71", 92.5, 0, 0, {"pass": 5, "good_mutation": True})
            self.assertEqual(e3["decision"], "ACCEPT")
            self.assertGreater(e3["delta_vs_best"], 0.0)

    def test_end_to_end_gate_detects_old_lowpoly_audit(self) -> None:
        old_audit = REPO_ROOT / "benchmarks" / "aerospace_fleet_fidelity_audit.json"
        if old_audit.exists():
            rep = run_gate(audit_json=old_audit)
            self.assertEqual(rep["status"], "BLOCKED")
            self.assertGreater(rep["blocks"], 0)


if __name__ == "__main__":
    unittest.main()

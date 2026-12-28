#!/usr/bin/env python3
"""
Automated verification tests for the Teleion 10X Forza Hyperdetail
Real-CAD Aerospace & Cinema 3D Upgrade (AP-R01 through AP-R12).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_JS = REPO_ROOT / "aerospace_3d" / "forza_10x_hyperdetail_engine.js"
STUDIO_HTML = REPO_ROOT / "aerospace_3d" / "Teleion-10X-Forza-Cinema-Studio.html"
CINEMA_HTML = REPO_ROOT / "cinema_3d" / "ThreeJS-Full-3D-Animated-Cinema-Studio.html"
CONTRACT_PATH = REPO_ROOT / "contracts" / "forza_10x_hyperdetail.humanlang"
AUDIT_JSON = REPO_ROOT / "benchmarks" / "forza_10x_hyperdetail_audit.json"
LEDGER_JSONL = REPO_ROOT / "benchmarks" / "forza_10x_ratchet_ledger.jsonl"


class TestForza10xHyperdetail(unittest.TestCase):
    def test_01_files_offline_and_zero_antipatterns(self) -> None:
        for p in (ENGINE_JS, STUDIO_HTML, CINEMA_HTML, CONTRACT_PATH):
            self.assertTrue(p.is_file(), f"Missing required 10X deliverable: {p}")
        src = STUDIO_HTML.read_text(encoding="utf-8") + "\n" + ENGINE_JS.read_text(encoding="utf-8")
        self.assertNotIn("cdn.jsdelivr.net", src)
        self.assertNotIn("unpkg.com", src)
        self.assertNotIn("flatShading: true", src)
        self.assertNotIn("flatShading:true", src)
        self.assertIn("ACESFilmicToneMapping", src)
        self.assertIn("dFdx", src)
        self.assertIn("dFdy", src)
        self.assertIn("2048", src)
        for token in (
            "roughnessMap",
            "normalMap",
            "metalnessMap",
            "aoMap",
            "displacementMap",
            "clearcoat",
            "emissiveMap",
            "PMREMGenerator",
            "sheen",
            "macro_cockpit",
            "macro_nozzle",
            "macro_rivets",
        ):
            self.assertIn(token, src, f"Missing 10-channel PBR / macro token: {token}")

    def test_02_cinema3d_all_scenes_10x_escalator_wired(self) -> None:
        csrc = CINEMA_HTML.read_text(encoding="utf-8")
        self.assertIn("escalateCinemaScene10x", csrc)
        self.assertIn("subdivideGeometryPN10x", csrc)
        self.assertIn("getShared2048MicroPBRKit", csrc)

    def test_03_audit_proves_10x_multiplier_and_rust_ratchet_pass(self) -> None:
        self.assertTrue(AUDIT_JSON.is_file(), "Missing forza_10x_hyperdetail_audit.json")
        audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        self.assertEqual(audit.get("console_errors"), [], "WebGL2 console errors detected")

        fleet = audit["fleet_10x_stats"]
        for aid in ("sr71", "f22", "f35", "b2", "f14"):
            st = fleet[f"fleet_{aid}"]
            self.assertGreaterEqual(st["totalHeroTriangles"], 450_000, f"{aid} hero tris below 450K")
            self.assertGreaterEqual(st["rivetCount"], 5_500, f"{aid} rivets below 5,500")
            self.assertGreaterEqual(st["detailMultiplierVsBaseCad"], 10.0, f"{aid} multiplier < 10x")
            self.assertEqual(st["pbrChannels"], 10)
            self.assertEqual(st["microTextureResolution"], 2048)

        c3d = audit["cinema3d_10x_stats"]
        for sc in ("scene1", "scene2", "scene3", "scene4"):
            self.assertGreaterEqual(c3d[sc]["triangles"], 500_000, f"{sc} tris below 500K")
            self.assertTrue(c3d[sc]["isWebGL2"])

        metrics = audit["render_metrics"]
        self.assertGreaterEqual(len(metrics), 7)
        for name, m in metrics.items():
            self.assertGreaterEqual(m["shannon_entropy_bits"], 6.0, f"{name} entropy < 6.0")
            self.assertGreaterEqual(m["edge_density"], 0.14, f"{name} edge density < 0.14")
            self.assertLessEqual(m["bytes"], int(1.8 * 1024 * 1024), f"{name} exceeds 1.8 MiB cap")

        ratchet = audit.get("rust_forza_ratchet", {})
        if ratchet.get("executed"):
            self.assertTrue(ratchet.get("passed"), f"Rust forza-ratchet failed: {ratchet}")
            self.assertTrue(LEDGER_JSONL.is_file(), "Missing persistent Rust ratchet ledger JSONL")

    def test_04_10x_videos_and_stills_present_and_under_size_cap(self) -> None:
        required_media = [
            REPO_ROOT / "media" / "images" / "24_10x_forza_sr71_stratosphere_hero.png",
            REPO_ROOT / "media" / "images" / "25_10x_forza_f14_nimitz_carrier_wide.png",
            REPO_ROOT / "media" / "images" / "26_10x_forza_macro_cockpit_hud.png",
            REPO_ROOT / "media" / "images" / "27_10x_forza_macro_nozzle_mach_diamonds.png",
            REPO_ROOT / "media" / "images" / "28_10x_forza_macro_rivets_titanium_skin.png",
            REPO_ROOT / "media" / "images" / "29_10x_forza_f22_alpine_canyon_10x.png",
            REPO_ROOT / "media" / "images" / "30_10x_forza_cinema3d_hypercar.png",
            REPO_ROOT / "media" / "videos" / "3d_flight_05_10x_forza_hyperdetail_cinema.mp4",
            REPO_ROOT / "media" / "videos" / "3d_scene_05_10x_forza_cinema_reel.mp4",
        ]
        for p in required_media:
            self.assertTrue(p.is_file(), f"Missing 10X media artifact: {p.name}")
            self.assertLessEqual(p.stat().st_size, int(1.8 * 1024 * 1024), f"{p.name} exceeds 1.8 MiB")

    def test_05_compiled_rust_ratchet_live_replay(self) -> None:
        ratchet_bin = None
        for cand in (
            os.environ.get("FORZA_RATCHET_BIN"),
            str(Path.home() / "projects" / "omnilayer-studio" / "ratchet-rs" / "target" / "release" / "forza-ratchet"),
            shutil.which("forza-ratchet"),
        ):
            if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
                ratchet_bin = cand
                break
        if not ratchet_bin:
            self.skipTest("Compiled Rust forza-ratchet binary not present on this machine")
        audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        max_verts = max(
            v["sceneVertices"]
            for v in audit["fleet_10x_stats"].values()
            if isinstance(v, dict) and "sceneVertices" in v
        )
        mean_edge = sum(m["edge_density"] for m in audit["render_metrics"].values()) / len(audit["render_metrics"])
        renders = [
            str(REPO_ROOT / "media" / "images" / "26_10x_forza_macro_cockpit_hud.png"),
            str(REPO_ROOT / "media" / "images" / "27_10x_forza_macro_nozzle_mach_diamonds.png"),
            str(REPO_ROOT / "media" / "images" / "28_10x_forza_macro_rivets_titanium_skin.png"),
        ]
        proc = subprocess.run(
            [
                ratchet_bin,
                str(CONTRACT_PATH),
                str(STUDIO_HTML),
                "--verts",
                str(max_verts),
                "--edge",
                f"{mean_edge:.4f}",
                "--glb",
                str(REPO_ROOT / "aerospace_3d" / "models" / "sr71_real_cad.glb"),
                "--renders",
                *renders,
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"forza-ratchet exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("100.0/100", proc.stdout)


if __name__ == "__main__":
    unittest.main()

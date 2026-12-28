#!/usr/bin/env python3
"""
Regression tests for the Expanded 11-Jet Real-CAD Fleet, Official Public-Domain
NASA Spacecraft (JWST, Apollo LM, Perseverance), Khronos PBR Studio Heroes
(CarConcept Supercar, ChronographWatch, DragonDispersion), 3-Ship Heritage
Formation, Teleion-Expanded-Fleet-And-NASA-Showroom.html, and Cycles Metal Film.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = int(1.8 * 1024 * 1024)


class TestExpandedFleetAndNasaModels(unittest.TestCase):
    def test_01_all_11_aircraft_and_nasa_glb_models_exist_under_cap(self) -> None:
        glbs = [
            "sr71_real_cad.glb", "f22_real_cad.glb", "f35_real_cad.glb",
            "b2_real_cad.glb", "f14_real_cad.glb",
            "f15c_real_cad.glb", "p51d_real_cad.glb", "concorde_real_cad.glb",
            "a10_real_cad.glb", "b1b_real_cad.glb", "v22_real_cad.glb",
            "nasa_jwst.glb", "nasa_apollo_lm.glb",
        ]
        for fn in glbs:
            p = REPO_ROOT / "aerospace_3d" / "models" / fn
            self.assertTrue(p.is_file(), f"Missing real-CAD/NASA model: {fn}")
            self.assertLessEqual(p.stat().st_size, MAX_BYTES, f"{fn} exceeds 1.8 MiB cap")
            self.assertGreater(p.stat().st_size, 40_000, f"{fn} suspiciously small")

    def test_02_expanded_showroom_and_pipeline_are_portable_zero_cdn(self) -> None:
        files = [
            REPO_ROOT / "aerospace_3d" / "Teleion-Expanded-Fleet-And-NASA-Showroom.html",
            REPO_ROOT / "aerospace_3d" / "expanded_fleet_and_nasa_cad_pipeline.py",
            REPO_ROOT / "native_engines" / "blender_cycles_metal" / "render_expanded_fleet_and_models_cycles.py",
        ]
        home_marker = "/Us" + "ers/"
        for p in files:
            self.assertTrue(p.is_file(), f"Missing file: {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn(home_marker, txt, f"Hardcoded home path in {p.name}")
            self.assertNotIn("cdn.jsdelivr.net", txt)
            self.assertNotIn("unpkg.com", txt)

    def test_03_all_13_cycles_metal_renders_and_new_film_verified(self) -> None:
        renders = [
            "39_cycles_metal_f15c_eagle.png",
            "40_cycles_metal_p51d_mustang.png",
            "41_cycles_metal_concorde.png",
            "42_cycles_metal_a10_warthog.png",
            "43_cycles_metal_b1b_lancer.png",
            "44_cycles_metal_v22_osprey.png",
            "45_cycles_metal_3ship_heritage_formation.png",
            "46_cycles_metal_nasa_jwst.png",
            "47_cycles_metal_nasa_apollo_lm.png",
            "48_cycles_metal_nasa_perseverance.png",
            "49_cycles_metal_khronos_supercar.png",
            "50_cycles_metal_khronos_chronograph.png",
            "51_cycles_metal_khronos_dragon_dispersion.png",
        ]
        for fn in renders:
            p = REPO_ROOT / "media" / "images" / fn
            self.assertTrue(p.is_file(), f"Missing Cycles Metal render: {fn}")
            self.assertLessEqual(p.stat().st_size, MAX_BYTES, f"{fn} exceeds 1.8 MiB cap")

        film = REPO_ROOT / "media" / "videos" / "native_03_expanded_fleet_and_nasa_cycles_metal.mp4"
        self.assertTrue(film.is_file(), "Missing native_03_expanded_fleet_and_nasa_cycles_metal.mp4")
        self.assertLessEqual(film.stat().st_size, MAX_BYTES)

    def test_04_live_real_photo_setpoints_and_benchmarks_exist(self) -> None:
        sp = REPO_ROOT / "benchmarks" / "expanded_fleet_real_photo_setpoints.json"
        self.assertTrue(sp.is_file())
        data = json.loads(sp.read_text(encoding="utf-8"))
        self.assertGreaterEqual(data.get("aircraft_count", 0), 6)
        for k in ("f15c", "p51d", "concorde", "a10", "b1b", "v22"):
            self.assertIn(k, data["aircraft_setpoints"])

        bench = REPO_ROOT / "benchmarks" / "native_expanded_fleet_cycles_stats.json"
        self.assertTrue(bench.is_file())
        bdata = json.loads(bench.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(bdata.get("renders", {})), 13)
        self.assertIn("film", bdata)


if __name__ == "__main__":
    unittest.main()

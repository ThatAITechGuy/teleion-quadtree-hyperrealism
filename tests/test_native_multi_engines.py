#!/usr/bin/env python3
"""
Regression tests for all 7 Independent 3D Rendering Engines (C++23, Rust 2021,
Apple M2 Metal GPU, Blender 5.3 Cycles Metal, Godot 4.8 Forward+ Metal,
Go 1.27 CSP Goroutine BVH, and WebGL2 Three.js 10X Flush), polyglot paradigm
modules (C#, Zig, Blood), Google Colab GPU farm notebook, AI macro material
reference plates, and Native-MultiEngine-Showdown.html.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestNativeMultiEngines(unittest.TestCase):
    def test_01_all_native_engine_sources_exist_and_are_portable(self) -> None:
        required = [
            REPO_ROOT / "native_engines" / "cpp_pathtracer" / "teleion_pathtracer.cpp",
            REPO_ROOT / "native_engines" / "cpp_pathtracer" / "CMakeLists.txt",
            REPO_ROOT / "native_engines" / "rust_ray_engine" / "Cargo.toml",
            REPO_ROOT / "native_engines" / "rust_ray_engine" / "src" / "main.rs",
            REPO_ROOT / "native_engines" / "apple_metal_gpu" / "TeleionMetalRayEngine.swift",
            REPO_ROOT / "native_engines" / "blender_cycles_metal" / "render_cycles_metal_aerospace.py",
            REPO_ROOT / "native_engines" / "godot4_flight_engine" / "project.godot",
            REPO_ROOT / "native_engines" / "godot4_flight_engine" / "scenes" / "MainAerospaceWorld.tscn",
            REPO_ROOT / "native_engines" / "godot4_flight_engine" / "scripts" / "FlightShowcase.gd",
            REPO_ROOT / "native_engines" / "godot4_flight_engine" / "shaders" / "flush_aerospace_25d.gdshader",
            REPO_ROOT / "native_engines" / "go_goroutine_raytracer" / "main.go",
            REPO_ROOT / "native_engines" / "polyglot_paradigms" / "AerospaceFlushPBRJob.cs",
            REPO_ROOT / "native_engines" / "polyglot_paradigms" / "aerospace_soa_bvh.zig",
            REPO_ROOT / "native_engines" / "polyglot_paradigms" / "render_effects.blood",
            REPO_ROOT / "native_engines" / "colab_cloud_gpu" / "Teleion_Blender_Cycles_OptiX_and_AI_Material_Ref_Colab.ipynb",
            REPO_ROOT / "docs" / "POLYGLOT_LANGUAGES_COLAB_AND_AI_REFERENCE_ARCHITECTURE.md",
            REPO_ROOT / "Native-MultiEngine-Showdown.html",
        ]
        home_marker = "/Us" + "ers/"
        for p in required:
            self.assertTrue(p.is_file(), f"Missing native engine file: {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn(home_marker, txt, f"Hardcoded local home path in {p.name}")
            self.assertNotIn("cdn.jsdelivr.net", txt)

    def test_02_all_native_renders_and_videos_verified_under_cap(self) -> None:
        media = [
            REPO_ROOT / "media" / "images" / "31_native_cpp23_pathtraced_sr71.png",
            REPO_ROOT / "media" / "images" / "32_native_cpp23_pathtraced_f22.png",
            REPO_ROOT / "media" / "images" / "33_native_rust_spectral_sr71.png",
            REPO_ROOT / "media" / "images" / "34_native_apple_metal_gpu_sr71.png",
            REPO_ROOT / "media" / "images" / "35_native_blender_cycles_metal_sr71.png",
            REPO_ROOT / "media" / "images" / "36_native_blender_cycles_metal_f22.png",
            REPO_ROOT / "media" / "images" / "37_native_godot4_metal_sr71.png",
            REPO_ROOT / "media" / "images" / "38_native_go_goroutine_sr71.png",
            REPO_ROOT / "media" / "reference_plates" / "ai_macro_sr71_titanium_ref.jpg",
            REPO_ROOT / "media" / "reference_plates" / "ai_macro_f22_haveglass_ref.jpg",
            REPO_ROOT / "media" / "videos" / "native_01_cpp23_bvh_pathtraced_sr71.mp4",
            REPO_ROOT / "media" / "videos" / "native_02_blender_cycles_metal_pathtraced.mp4",
        ]
        for p in media:
            self.assertTrue(p.is_file(), f"Missing native media artifact: {p.name}")
            self.assertLessEqual(p.stat().st_size, int(1.8 * 1024 * 1024), f"{p.name} exceeds 1.8 MiB")

    def test_03_showdown_benchmark_covers_all_7_engines(self) -> None:
        bench = REPO_ROOT / "benchmarks" / "native_multi_engine_showdown.json"
        self.assertTrue(bench.is_file(), "Missing native_multi_engine_showdown.json")
        data = json.loads(bench.read_text(encoding="utf-8"))
        self.assertEqual(data["summary"]["engines_benchmarked"], 7)
        self.assertTrue(data["summary"]["zero_protruding_crazy_rivets"])
        for k in (
            "blender_cycles_metal",
            "cpp23_pathtracer",
            "rust_spectral_ray",
            "apple_metal_gpu",
            "godot4_metal",
            "go_goroutine_ray",
            "webgl2_threejs_10x_flush",
        ):
            self.assertIn(k, data["engines"])
            self.assertGreaterEqual(data["engines"][k]["shannon_entropy_bits"], 6.0)
            self.assertLessEqual(data["engines"][k]["oklab_chroma_p90"], 0.15)


if __name__ == "__main__":
    unittest.main()

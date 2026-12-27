#!/usr/bin/env python3
"""
Unit & Quantitative Regression Tests for Track 4:
  - Bidirectional Multigrid V-Cycle vs Top-Down-Only
  - Bidirectional Temporal Video Flow (t-1 -> t <- t+1) + FB-Consistency + STBN
  - 4-Expert Frequency + Multiplicative PBR Ensemble + Identity Drift Guard
  - GLSL ES 3.00 Shader Toolkit Verification & Toksvig/LEADR + STBN Benchmarks
  - Offline Studio HTML & Zero-Hardcoded-Path Hygiene Checks
"""
from __future__ import annotations

import os
import re
import sys
import time
import unittest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from advanced.bidirectional_vcycle_and_flow import (  # noqa: E402
    run_bidirectional_temporal_flow_benchmark,
    run_bidirectional_vcycle_benchmark,
    stbn_blue_noise,
)
from advanced.frequency_multiplicative_ensemble import (  # noqa: E402
    run_ensemble_benchmark,
)
from advanced.procedural_antishimmer_shaders import (  # noqa: E402
    REQUIRED_GLSL_SYMBOLS,
    benchmark_gabor_worley_bandlimit,
    benchmark_stbn_blue_noise,
    benchmark_toksvig_leadr_zoom,
    toksvig_leadr_effective_roughness,
    verify_glsl_toolkit,
)

LOCAL_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")


class TestBidirectionalVCycleAndFlow(unittest.TestCase):
    def test_multigrid_vcycle_beats_top_down_only(self) -> None:
        t0 = time.perf_counter()
        res = run_bidirectional_vcycle_benchmark(size=96, max_depth=5)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5, f"V-Cycle benchmark too slow: {elapsed:.2f}s")

        td = res["top_down_only"]
        vc = res["bidirectional_vcycle"]
        deltas = res["deltas"]

        # Energy conservation error dramatically reduced (> 85%)
        self.assertLess(vc["energy_conservation_error"], td["energy_conservation_error"] * 0.15)
        self.assertGreater(deltas["energy_conservation_error_reduction_pct"], 85.0)
        # Higher PSNR, higher SSIM, and strictly lower seam ratio
        self.assertGreater(vc["psnr_db"], td["psnr_db"] + 5.0)
        self.assertGreater(vc["ssim"], td["ssim"])
        self.assertLess(vc["seam_ratio"], td["seam_ratio"])

    def test_bidirectional_temporal_flow_beats_per_frame_and_forward_only(self) -> None:
        t0 = time.perf_counter()
        res = run_bidirectional_temporal_flow_benchmark(size=64, num_frames=6, max_depth=5)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5, f"Temporal flow benchmark too slow: {elapsed:.2f}s")

        self.assertEqual(res["frames"], 6)
        self.assertGreater(res["detected_disocclusion_pixels"], 100)

        naive = res["naive_per_frame"]
        fwd = res["forward_only_flow"]
        bidir = res["bidirectional_fb_stbn"]

        # Bidirectional beats Naive Per-Frame on temporal flicker & mask IoU
        self.assertLess(bidir["temporal_flicker"], naive["temporal_flicker"] * 0.70)
        self.assertGreater(bidir["mask_iou"], naive["mask_iou"] + 0.04)

        # Bidirectional beats Forward-Only on flicker, ghosting error, occlusion PSNR, and mean PSNR
        self.assertLess(bidir["temporal_flicker"], fwd["temporal_flicker"])
        self.assertLess(bidir["ghosting_error"], fwd["ghosting_error"] * 0.25)
        self.assertGreater(bidir["occlusion_recovery_psnr"], fwd["occlusion_recovery_psnr"] + 8.0)
        self.assertGreater(bidir["mean_psnr_db"], fwd["mean_psnr_db"] + 2.0)
        self.assertGreater(bidir["mean_psnr_db"], naive["mean_psnr_db"])

    def test_stbn_dither_bounds_and_zero_mean(self) -> None:
        vals = [stbn_blue_noise(x, y, t) for t in range(4) for y in range(16) for x in range(16)]
        self.assertTrue(all(-0.5 <= v <= 0.5 for v in vals))
        self.assertLess(abs(sum(vals) / len(vals)), 0.05)


class TestFrequencyMultiplicativeEnsemble(unittest.TestCase):
    def test_four_expert_ensemble_and_identity_guard_beat_naive_mean(self) -> None:
        t0 = time.perf_counter()
        res = run_ensemble_benchmark(size=96, max_depth=5)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5, f"Ensemble benchmark too slow: {elapsed:.2f}s")

        self.assertEqual(len(res["experts"]), 4)
        naive = res["naive_rgb_mean"]
        freq = res["frequency_multiplicative_pbr"]
        guard = res["ensemble_with_identity_guard"]

        # Both Frequency+PBR and Identity-Guarded beat Naive Mean across all 6 metrics
        for cand in (freq, guard):
            self.assertGreater(cand["psnr_db"], naive["psnr_db"] + 4.0)
            self.assertGreater(cand["ssim"], naive["ssim"])
            self.assertGreater(cand["hf_retention"], naive["hf_retention"] + 0.03)
            self.assertLess(cand["halo_overshoot_index"], naive["halo_overshoot_index"] * 0.15)
            self.assertLess(cand["chroma_bleed_error"], naive["chroma_bleed_error"] * 0.55)
            self.assertLess(cand["identity_drift_score"], naive["identity_drift_score"] * 0.75)

        # Bidirectional Identity Guard further improves PSNR, identity lock, and halo suppression
        self.assertGreater(guard["throttled_leaves"], 0)
        self.assertLess(guard["mean_leaf_gamma"], 1.0)
        self.assertGreater(guard["psnr_db"], freq["psnr_db"])
        self.assertLess(guard["identity_drift_score"], freq["identity_drift_score"])
        self.assertLess(guard["halo_overshoot_index"], freq["halo_overshoot_index"])
        self.assertGreater(guard["identity_lock_pct"], 90.0)


class TestProceduralAntiShimmerShaders(unittest.TestCase):
    def test_glsl_toolkit_syntax_and_required_symbols(self) -> None:
        res = verify_glsl_toolkit()
        self.assertTrue(res["passed"], f"GLSL verification failed: {res}")
        self.assertTrue(res["has_version_300_es"])
        self.assertTrue(res["has_precision_highp"])
        self.assertEqual(res["brace_balance"], 0)
        self.assertEqual(res["paren_balance"], 0)
        self.assertEqual(res["bracket_balance"], 0)
        self.assertEqual(res["missing_symbols"], [])
        for sym in REQUIRED_GLSL_SYMBOLS:
            self.assertIn(sym, res["found_symbols"])

    def test_toksvig_leadr_reduces_zoom_firefly_variance_over_70_pct(self) -> None:
        # Sanity check monotonicity: shorter avg normal -> broader effective roughness
        r_unit = toksvig_leadr_effective_roughness((0.0, 0.0, 1.0), 0.14)
        r_short = toksvig_leadr_effective_roughness((0.0, 0.0, 0.75), 0.14)
        self.assertGreater(r_short, r_unit)

        t0 = time.perf_counter()
        res = benchmark_toksvig_leadr_zoom()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5, f"Toksvig/LEADR benchmark too slow: {elapsed:.2f}s")

        summary = res["multi_zoom_summary"]
        self.assertGreater(summary["firefly_variance_reduction_pct"], 70.0)
        self.assertGreater(summary["peak_shimmer_reduction_pct"], 70.0)
        self.assertLess(summary["leadr_firefly_variance"], summary["naive_firefly_variance"] * 0.30)

        # Verify every zoom level >= 2x independently beats naive variance by > 70%
        for row in res["per_zoom"]:
            if row["zoom"] >= 2.0:
                self.assertGreater(row["variance_reduction_pct"], 70.0)

    def test_stbn_blue_noise_high_frequency_spectral_concentration(self) -> None:
        res = benchmark_stbn_blue_noise(tile_size=32, num_frames=8)
        w_psd = res["white_noise_psd"]
        s_psd = res["stbn_blue_noise_psd"]

        self.assertGreater(s_psd["high_freq_energy_ratio"], 0.90)
        self.assertGreater(s_psd["high_freq_energy_ratio"], w_psd["high_freq_energy_ratio"] + 0.15)
        self.assertLess(s_psd["low_freq_energy_ratio"], w_psd["low_freq_energy_ratio"] * 0.25)
        self.assertGreater(res["low_freq_clumping_reduction_pct"], 75.0)
        self.assertLess(abs(res["mean_temporal_lag1_correlation"]), 0.35)

    def test_gabor_worley_bandlimit_attenuates_far_aliasing(self) -> None:
        res = benchmark_gabor_worley_bandlimit()
        self.assertGreater(res["near_detail_variance_preserved"], 0.25)
        self.assertGreater(res["far_aliasing_suppression_pct"], 90.0)
        self.assertLess(res["far_bandlimited_aliasing_variance"], 0.01)


class TestTrack4HygieneAndOfflineStudio(unittest.TestCase):
    TRACK4_FILES = (
        "advanced/__init__.py",
        "advanced/bidirectional_vcycle_and_flow.py",
        "advanced/frequency_multiplicative_ensemble.py",
        "advanced/procedural_antishimmer_shaders.py",
        "shaders/hyperreal_quadtree_toolkit.glsl",
        "Bidirectional-Ensemble-Lab.html",
        "docs/ADVANCED_BIDIRECTIONAL_ENSEMBLE_AND_ANTI_ARTIFACT_PLAYBOOK.md",
        "tests/test_advanced_bidirectional_ensemble.py",
    )

    def test_zero_hardcoded_user_home_paths(self) -> None:
        for rel in self.TRACK4_FILES:
            abs_p = os.path.join(_REPO_ROOT, rel)
            self.assertTrue(os.path.isfile(abs_p), f"Missing Track 4 file: {rel}")
            with open(abs_p, "r", encoding="utf-8") as fh:
                content = fh.read()
            m = LOCAL_HOME_PATH_RE.search(content)
            self.assertIsNone(m, f"Hardcoded local home path found in {rel}: {m.group(0) if m else ''}")

    def test_html_lab_offline_zero_cdn_and_craft_standards(self) -> None:
        html_path = os.path.join(_REPO_ROOT, "Bidirectional-Ensemble-Lab.html")
        with open(html_path, "r", encoding="utf-8") as fh:
            html = fh.read()

        # Zero external CDN links
        self.assertNotRegex(html, r"""https?://""")
        # Craft & required UI elements
        self.assertIn("tabular-nums", html)
        self.assertIn("acesFilmic", html)
        self.assertIn("toksvigLeadrRoughness", html)
        self.assertIn("gaborBandLimited", html)
        self.assertIn("worleyCellular", html)
        self.assertIn("stbnNoise", html)
        self.assertIn("Export JSON Recipe", html)
        self.assertIn("Halo-Free Soft Clamp", html)
        self.assertIn("Luma-Only Chroma Lock", html)
        self.assertIn("Joint-Bilateral Depth/Normal Smoother", html)
        self.assertIn("Core Identity Drift Guard", html)


if __name__ == "__main__":
    unittest.main()

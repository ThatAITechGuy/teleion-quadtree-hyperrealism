#!/usr/bin/env python3
"""
Unit & Playwright End-to-End Verification Suite for Power Track A:
Embedding-Driven Semantic Region Selection & Transformation Engine + Offline Studio.

Runs in pure Python stdlib (`python3 -B -m unittest -v tests/test_semantic_embedding_studio.py`),
and automatically runs full headless Chromium Playwright studio verification when executed
inside a Playwright-enabled Python environment.
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import math
import re
import socketserver
import struct
import sys
import threading
import time
import unittest
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from semantic_embeddings import (
    EMBEDDING_DIM,
    REGION_NAMES,
    REGION_PROTOTYPES,
    generate_portrait_fashion_plate,
    probe_embedding_at,
    run_all_semantic_embedding_benchmarks,
    select_region_by_embedding,
    transform_consented_warmth_identity_guard,
    transform_face_micro_detail_quadtree,
    transform_fold_preserving_clothing_swap,
    transform_ic_light_relight,
    transform_luma_preserving_recolor,
    transform_material_fabric_swap,
)

try:
    from playwright.sync_api import sync_playwright  # type: ignore
    HAS_PLAYWRIGHT = True
except Exception:
    sync_playwright = None  # type: ignore
    HAS_PLAYWRIGHT = False


def _png_luma_stats(png_bytes: bytes) -> Dict[str, float]:
    """Pure-stdlib PNG decoder returning mean luma, std dev, and short SHA-256."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG header"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: List[bytes] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break

    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp
    prev = bytearray(stride)
    luma_sum = 0.0
    luma_sq = 0.0
    samples = 0

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        return b if pb <= pc else c

    idx = 0
    for y in range(height):
        flt = raw[idx]
        idx += 1
        row = bytearray(raw[idx : idx + stride])
        idx += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + paeth(left, up, ul)) & 0xFF
        prev = row
        if y % 4 == 0:
            for x in range(0, width, 4):
                o = x * bpp
                yl = 0.2126 * row[o] + 0.7152 * row[o + 1] + 0.0722 * row[o + 2]
                luma_sum += yl
                luma_sq += yl * yl
                samples += 1

    mean = luma_sum / max(1, samples)
    var = max(0.0, luma_sq / max(1, samples) - mean * mean)
    return {
        "width": float(width),
        "height": float(height),
        "mean_luma": round(mean, 2),
        "std_luma": round(math.sqrt(var), 2),
        "sha256": hashlib.sha256(png_bytes).hexdigest()[:16],
    }


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestSemanticEmbeddingEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plate = generate_portrait_fashion_plate(size=96)

    def test_reference_plate_and_8d_embeddings(self) -> None:
        p = self.plate
        self.assertEqual(p.size, 96)
        self.assertEqual(len(REGION_NAMES), 7)
        # Check unit L2 norm on sampled 8D embeddings & valid sRGB bounds
        for y in range(0, p.size, 8):
            for x in range(0, p.size, 8):
                emb = p.embeddings[y][x]
                self.assertEqual(len(emb), EMBEDDING_DIM)
                norm = math.sqrt(sum(v * v for v in emb))
                self.assertAlmostEqual(norm, 1.0, places=4)
                r, g, b = p.rgb[y][x]
                self.assertTrue(0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0)
        # All 7 semantic regions must have non-trivial pixel presence
        for rname in REGION_NAMES:
            total = sum(sum(row) for row in p.region_masks[rname])
            self.assertGreater(total, 20.0, f"Region {rname} missing or too small")

    def test_continuous_cosine_selection_and_probe(self) -> None:
        # Probe directly inside upper garment, face skin, and studio backdrop
        emb_garm, reg_garm = probe_embedding_at(self.plate, 0.36, 0.84)
        self.assertEqual(reg_garm, "upper_garment")
        emb_face, reg_face = probe_embedding_at(self.plate, 0.50, 0.39)
        self.assertEqual(reg_face, "face_skin")
        emb_bg, reg_bg = probe_embedding_at(self.plate, 0.08, 0.12)
        self.assertEqual(reg_bg, "studio_backdrop")

        sel = select_region_by_embedding(self.plate, emb_garm, temperature=0.06, edge_guided=True)
        self.assertGreater(sel.coverage_pct, 15.0)
        self.assertGreater(sel.mean_cosine_selected, 0.94)
        # Must have genuine continuous soft transitions (NOT binary 0/1 cutouts)
        self.assertGreater(sel.boundary_softness_ratio, 0.02)

        # Verify soft Dice agreement for all 7 regions
        for rname in REGION_NAMES:
            s = select_region_by_embedding(self.plate, REGION_PROTOTYPES[rname], temperature=0.06, edge_guided=True)
            gt = self.plate.region_masks[rname]
            inter = sum(min(s.alpha_matte[y][x], gt[y][x]) for y in range(96) for x in range(96))
            union_sum = sum(s.alpha_matte[y][x] + gt[y][x] for y in range(96) for x in range(96))
            dice = 2.0 * inter / max(1e-9, union_sum)
            self.assertGreater(dice, 0.80, f"Low soft Dice ({dice:.3f}) for {rname}")

    def test_transformation_1_luma_preserving_recolor(self) -> None:
        for rname, rgb_target in (
            ("upper_garment", (0.05, 0.44, 0.34)),
            ("hair", (0.46, 0.14, 0.10)),
            ("eyes_iris", (0.10, 0.46, 0.62)),
        ):
            sel = select_region_by_embedding(self.plate, REGION_PROTOTYPES[rname], temperature=0.06, edge_guided=True)
            _, metrics = transform_luma_preserving_recolor(
                self.plate, sel.alpha_matte, target_srgb=rgb_target, target_region=rname
            )
            self.assertLess(metrics["unmasked_skin_leakage"], 0.002, f"Leakage on {rname}: {metrics}")
            self.assertGreater(metrics["luminance_fold_correlation"], 0.96, f"Fold corr on {rname}: {metrics}")
            self.assertGreater(metrics["mean_oklab_chroma_shift"], 0.03)

    def test_transformation_2_material_fabric_swap(self) -> None:
        sel = select_region_by_embedding(self.plate, REGION_PROTOTYPES["upper_garment"], temperature=0.06, edge_guided=True)
        sigs = set()
        for mat in ("emerald_silk_satin", "carbon_twill", "crimson_velvet", "brushed_leather"):
            out, metrics = transform_material_fabric_swap(self.plate, sel.alpha_matte, material_name=mat)
            self.assertLess(metrics["unmasked_skin_leakage"], 0.002)
            self.assertGreater(metrics["irradiance_fold_correlation"], 0.90)
            self.assertGreater(metrics["micro_texture_hf_ratio"], 1.05)
            # Sample interior garment pixels to confirm all 4 materials are visually distinct
            sample = tuple(round(v, 3) for v in out[80][34])
            sigs.add(sample)
        self.assertEqual(len(sigs), 4)

    def test_transformation_3_ic_light_relight(self) -> None:
        bg_sel = select_region_by_embedding(self.plate, REGION_PROTOTYPES["studio_backdrop"], temperature=0.06, edge_guided=True)
        fg_matte = [[max(0.0, 1.0 - bg_sel.alpha_matte[y][x]) for x in range(96)] for y in range(96)]
        out_warm, m_warm = transform_ic_light_relight(
            self.plate, fg_matte, key_azimuth_deg=48.0, key_kelvin=3500.0, rim_kelvin=7600.0
        )
        out_cool, m_cool = transform_ic_light_relight(
            self.plate, fg_matte, key_azimuth_deg=-52.0, key_kelvin=6800.0, rim_kelvin=3400.0
        )
        self.assertGreater(m_warm["normal_lighting_consistency"], 0.92)
        self.assertGreater(m_warm["shadow_falloff_monotonicity"], 0.95)
        self.assertGreater(m_warm["subject_garment_harmonization"], 0.92)
        self.assertGreater(m_cool["normal_lighting_consistency"], 0.92)
        # Relighting azimuth/Kelvin change must significantly change foreground illumination
        diff = abs(out_warm[38][42][0] - out_cool[38][42][0]) + abs(out_warm[38][54][2] - out_cool[38][54][2])
        self.assertGreater(diff, 0.05)

    def test_transformation_4_face_micro_detail_quadtree(self) -> None:
        s_skin = select_region_by_embedding(self.plate, REGION_PROTOTYPES["face_skin"]).alpha_matte
        s_eyes = select_region_by_embedding(self.plate, REGION_PROTOTYPES["eyes_iris"]).alpha_matte
        s_lips = select_region_by_embedding(self.plate, REGION_PROTOTYPES["lips"]).alpha_matte
        focus = [[min(1.0, s_skin[y][x] + s_eyes[y][x] + s_lips[y][x]) for x in range(96)] for y in range(96)]
        _, m = transform_face_micro_detail_quadtree(self.plate, focus, max_depth=5)
        self.assertEqual(m["balance_2_to_1_violations"], 0)
        self.assertLess(m["backdrop_pixel_delta"], 0.001)
        self.assertGreater(m["backdrop_compute_saved_pct"], 70.0)
        self.assertGreater(m["face_psnr_gain_db"], 5.0)
        self.assertGreater(m["face_hf_detail_recovery_ratio"], 1.20)

    def test_transformation_5_consented_warmth_identity_lock_guard(self) -> None:
        s_skin = select_region_by_embedding(self.plate, REGION_PROTOTYPES["face_skin"]).alpha_matte
        s_lips = select_region_by_embedding(self.plate, REGION_PROTOTYPES["lips"]).alpha_matte
        s_eyes = select_region_by_embedding(self.plate, REGION_PROTOTYPES["eyes_iris"]).alpha_matte
        _, m_norm = transform_consented_warmth_identity_guard(
            self.plate, s_skin, s_lips, s_eyes, warmth_shift=0.20, contour_sculpt=0.14, smile_lift=0.12
        )
        _, m_adv = transform_consented_warmth_identity_guard(
            self.plate, s_skin, s_lips, s_eyes, warmth_shift=1.80, contour_sculpt=1.40, smile_lift=1.20
        )
        self.assertGreaterEqual(m_norm["identity_lock_pct"], 95.0)
        self.assertLess(m_norm["unmasked_leakage"], 0.002)
        self.assertGreaterEqual(m_adv["identity_lock_pct"], 95.0)
        self.assertTrue(m_adv["guard_triggered"])
        self.assertLess(m_adv["effective_transfer_scale"], 0.8)

    def test_transformation_6_fold_preserving_clothing_swap(self) -> None:
        sel = select_region_by_embedding(self.plate, REGION_PROTOTYPES["upper_garment"])
        for pat in ("tailored_pinstripe_navy", "emerald_jacquard"):
            _, m = transform_fold_preserving_clothing_swap(self.plate, sel.alpha_matte, pattern_name=pat)
            self.assertGreater(m["fold_preservation_corr"], 0.94, f"Fold corr failed for {pat}: {m}")
            self.assertGreater(m["intrinsic_shading_corr"], 0.98)
            self.assertLess(m["unmasked_leakage"], 0.002)

    def test_benchmark_export_runtime_and_hygiene(self) -> None:
        out_json = REPO_ROOT / "benchmarks" / "semantic_embedding_results.json"
        t0 = time.perf_counter()
        res = run_all_semantic_embedding_benchmarks(size=96, export_json_path=out_json)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5, f"Benchmark exceeded 2.5s budget: {elapsed:.2f}s")
        self.assertTrue(out_json.is_file())
        for gate_name, passed in res["quality_gates"].items():
            self.assertTrue(passed, f"Quality gate failed: {gate_name}")

        # Verify zero hardcoded user home paths in exported JSON
        raw_json = out_json.read_text(encoding="utf-8")
        home_re = re.compile(r"/" + r"(?:Users|home)/[A-Za-z0-9._-]+/")
        self.assertIsNone(home_re.search(raw_json))

    def test_offline_html_studio_static_compliance(self) -> None:
        html_path = REPO_ROOT / "Embedding-Region-Transform-Studio.html"
        self.assertTrue(html_path.is_file())
        src = html_path.read_text(encoding="utf-8")
        # Strictly zero external http:// or https:// CDN URLs
        self.assertIsNone(re.search(r"https?://", src, re.IGNORECASE))
        # Strictly zero local home paths
        home_re = re.compile(r"/" + r"(?:Users|home)/[A-Za-z0-9._-]+/")
        self.assertIsNone(home_re.search(src))
        # Required UI components & craft standards
        for token in (
            'width="512" height="512"',
            "tabular-nums",
            'data-region="upper_garment"',
            'data-region="hair"',
            'data-region="eyes_iris"',
            'data-region="lips"',
            'data-region="face_skin"',
            'data-region="metallic_trim"',
            'data-region="studio_backdrop"',
            'data-material="emerald_silk_satin"',
            'data-material="crimson_velvet"',
            'data-material="carbon_twill"',
            'data-material="champagne_linen"',
            'data-material="iridescent_shell"',
            'data-overlay="final"',
            'data-overlay="cosine"',
            'data-overlay="matte"',
            'data-overlay="quadtree"',
            'data-overlay="diff"',
            'id="lightCompass"',
            'id="tRcas"',
            'id="btnExport"',
        ):
            self.assertIn(token, src, f"Missing studio feature token: {token}")


class TestEmbeddingStudioPlaywright(unittest.TestCase):
    @unittest.skipUnless(HAS_PLAYWRIGHT, "Playwright not installed in stdlib python3 environment")
    def test_playwright_headless_studio_interactions(self) -> None:
        handler = functools.partial(_QuietHandler, directory=str(REPO_ROOT))
        server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(viewport={"width": 1380, "height": 920})
                page = context.new_page()

                console_errors: List[str] = []
                page_errors: List[str] = []
                bad_responses: List[Tuple[int, str]] = []

                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: page_errors.append(str(e)))
                page.on("response", lambda r: bad_responses.append((r.status, r.url)) if r.status >= 400 else None)

                page.goto(f"{base_url}/Embedding-Region-Transform-Studio.html", wait_until="networkidle")
                page.wait_for_timeout(250)

                # 1. Verify initial 512x512 photographic portrait render (non-black, high dynamic contrast)
                canvas = page.locator("#viewport")
                init_png = canvas.screenshot()
                init_stats = _png_luma_stats(init_png)
                self.assertGreater(init_stats["mean_luma"], 25.0)
                self.assertGreater(init_stats["std_luma"], 18.0)

                # 2. Verify all 6 Garment Materials render distinctly (move wipe to 0% so full transform visible)
                page.locator("#sWipe").fill("0")
                page.locator("#sWipe").dispatch_event("input")
                mat_hashes = set()
                for mat in (
                    "original",
                    "emerald_silk_satin",
                    "crimson_velvet",
                    "carbon_twill",
                    "champagne_linen",
                    "iridescent_shell",
                ):
                    page.locator(f'#materialPills .pill[data-material="{mat}"]').click()
                    page.wait_for_timeout(60)
                    st = _png_luma_stats(canvas.screenshot())
                    mat_hashes.add(st["sha256"])
                self.assertEqual(len(mat_hashes), 6, "All 6 garment materials must produce distinct renders")

                # 3. Verify all 7 Semantic Region Pills update coverage & active badge
                region_coverages = []
                for reg in REGION_NAMES:
                    page.locator(f'#regionPills .pill[data-region="{reg}"]').click()
                    page.wait_for_timeout(50)
                    cov_txt = page.locator("#mCoverage").inner_text()
                    cos_txt = page.locator("#mCosine").inner_text()
                    self.assertTrue(cov_txt.endswith("%"))
                    self.assertGreater(float(cos_txt), 0.85)
                    region_coverages.append(cov_txt)
                self.assertGreaterEqual(len(set(region_coverages)), 5)

                # 4. Verify IC-Light Relighting compass & Kelvin slider produce distinct lighting
                page.locator('#regionPills .pill[data-region="upper_garment"]').click()
                page.locator("#sRelightMix").fill("85")
                page.locator("#sRelightMix").dispatch_event("input")
                page.locator("#sAzimuth").fill("-70")
                page.locator("#sAzimuth").dispatch_event("input")
                page.locator("#sKelvin").fill("3000")
                page.locator("#sKelvin").dispatch_event("input")
                page.wait_for_timeout(60)
                relight_warm_hash = _png_luma_stats(canvas.screenshot())["sha256"]

                page.locator("#sAzimuth").fill("75")
                page.locator("#sAzimuth").dispatch_event("input")
                page.locator("#sKelvin").fill("7400")
                page.locator("#sKelvin").dispatch_event("input")
                page.wait_for_timeout(60)
                relight_cool_hash = _png_luma_stats(canvas.screenshot())["sha256"]
                self.assertNotEqual(relight_warm_hash, relight_cool_hash)

                # 5. Verify all 5 Diagnostic Overlays produce 5 distinct renders
                overlay_hashes = set()
                for ov in ("final", "cosine", "matte", "quadtree", "diff"):
                    page.locator(f'#overlayPills .pill[data-overlay="{ov}"]').click()
                    page.wait_for_timeout(60)
                    overlay_hashes.add(_png_luma_stats(canvas.screenshot())["sha256"])
                self.assertEqual(len(overlay_hashes), 5, "All 5 diagnostic overlays must render distinctly")
                page.locator('#overlayPills .pill[data-overlay="final"]').click()

                # 6. Verify Click-to-Probe Embedding directly on the portrait canvas
                box = canvas.bounding_box()
                assert box is not None
                # Click upper garment region (u=0.35, v=0.84)
                page.mouse.click(box["x"] + box["width"] * 0.35, box["y"] + box["height"] * 0.84)
                page.wait_for_timeout(60)
                self.assertIn("UPPER GARMENT", page.locator("#regionBadge").inner_text())
                self.assertIn("PROBED", page.locator("#probeCoordLbl").inner_text())

                # Click face skin region (u=0.50, v=0.39)
                page.mouse.click(box["x"] + box["width"] * 0.50, box["y"] + box["height"] * 0.39)
                page.wait_for_timeout(60)
                self.assertIn("FACE SKIN", page.locator("#regionBadge").inner_text())

                # Click studio backdrop region (u=0.08, v=0.10)
                page.mouse.click(box["x"] + box["width"] * 0.08, box["y"] + box["height"] * 0.10)
                page.wait_for_timeout(60)
                self.assertIn("STUDIO BACKDROP", page.locator("#regionBadge").inner_text())

                # 7. Toggle RCAS finishing & Export JSON Recipe
                page.locator("#tRcas").click()
                page.wait_for_timeout(50)
                page.locator("#btnExport").click()
                page.wait_for_timeout(50)
                recipe_text = page.locator("#recipeOut").inner_text()
                recipe = json.loads(recipe_text)
                self.assertEqual(len(recipe["query_embedding_8d"]), 8)
                self.assertEqual(recipe["active_region"], "studio_backdrop")
                self.assertIn("measured_telemetry", recipe)
                for key in (
                    "cosine_match",
                    "mask_coverage_pct",
                    "fold_correlation",
                    "skin_identity_lock_pct",
                    "unmasked_leakage",
                    "seam_ratio",
                ):
                    self.assertIn(key, recipe["measured_telemetry"])

                self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
                self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
                self.assertEqual(bad_responses, [], f"HTTP errors: {bad_responses}")
                browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

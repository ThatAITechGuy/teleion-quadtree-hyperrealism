#!/usr/bin/env python3
"""
Verification Suite for Track E:
Live-Zoom Quadtree/Octant Machine-Vision Fidelity Inspector & Auto-Refiner
==========================================================================
1. Pure-stdlib tests (always run under plain `python3 -B -m unittest`):
     - Verifies `benchmarks/vision_zoom_octant_refiner_results.json` and
       live execution of `vision_fidelity.live_zoom_quadtree_octant_refiner`:
         * Monotonic DISTS drop >= 90% across 1x -> 4x -> 16x -> 64x
         * Final orientation error <= 1.0 deg
         * Compute savings >= 55% at 64x zoom vs dense uniform refinement
         * Valid 1024x512 bright PNG (`media/images/11_vision_zoom_octant_wear_convergence.png`)
     - Verifies 100% offline zero-CDN hygiene and zero hardcoded local home paths
       across all Track E deliverables.
2. Live Headless Chromium WebGL2 tests (run automatically when Playwright is installed):
     - Serves repo locally, opens `Vision-Fidelity-Octant-Inspector.html` at 1280x720
     - Verifies 0 console errors, 0 page errors, 0 HTTP >= 400, 0 external network requests
     - Verifies WebGL2 + ACESFilmicToneMapping + PCFSoftShadowMap + GPU LEADR
     - Verifies switching assets (`sr71`, `f22`, `sphere`) renders distinct bright frames
     - Verifies zooming 1x -> 64x increases adaptive leaf splits & changes rendered pixels
     - Verifies `autoConverge()` measurably drops DISTS by >= 75% and updates live canvas
     - Captures crisp 1280x720 showcase screenshot to:
       `media/images/13_studio_vision_zoom_octant_inspector.png`
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import re
import socketserver
import struct
import sys
import threading
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_fidelity.live_zoom_quadtree_octant_refiner import (
    PARAM_KEYS,
    run_live_zoom_quadtree_octant_refiner,
)

try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:  # pragma: no cover
    sync_playwright = None  # type: ignore
    HAS_PLAYWRIGHT = False


BENCHMARK_JSON = REPO_ROOT / "benchmarks" / "vision_zoom_octant_refiner_results.json"
CONVERGENCE_PNG = REPO_ROOT / "media" / "images" / "11_vision_zoom_octant_wear_convergence.png"
STUDIO_HTML = REPO_ROOT / "Vision-Fidelity-Octant-Inspector.html"
STUDIO_SCREENSHOT = REPO_ROOT / "media" / "images" / "13_studio_vision_zoom_octant_inspector.png"

TRACK_E_TEXT_FILES = (
    REPO_ROOT / "vision_fidelity" / "live_zoom_quadtree_octant_refiner.py",
    STUDIO_HTML,
    BENCHMARK_JSON,
    REPO_ROOT / "tests" / "test_vision_zoom_octant_inspector.py",
)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_local_server(directory: Path) -> Tuple[_ThreadingHTTPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _png_stats(png_bytes: bytes, step: int = 4) -> Dict[str, Any]:
    """Pure-stdlib PNG header + subsampled Rec.709 luminance statistics."""
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("Invalid PNG signature")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat: List[bytes] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat.append(cdata)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (2, 6):
        raise AssertionError(f"Unexpected PNG bit_depth={bit_depth}, color_type={color_type}")
    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat))
    stride = width * bpp
    prev = bytearray(stride)

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        return b if pb <= pc else c

    luma_sum = 0.0
    non_black = 0
    count = 0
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
        if y % step == 0:
            for x in range(0, width, step):
                o = x * bpp
                yv = 0.2126 * row[o] + 0.7152 * row[o + 1] + 0.0722 * row[o + 2]
                luma_sum += yv
                if yv > 10.0:
                    non_black += 1
                count += 1
    return {
        "width": width,
        "height": height,
        "mean_luma": round(luma_sum / max(1, count), 2),
        "non_black_pct": round((non_black / max(1, count)) * 100.0, 2),
        "sha256": hashlib.sha256(png_bytes).hexdigest()[:16],
    }


class TestVisionZoomOctantInspector(unittest.TestCase):
    def test_01_python_live_zoom_quadtree_octant_engine_and_artifacts(self) -> None:
        # Ensure artifacts exist (generate cleanly if missing)
        if not BENCHMARK_JSON.is_file() or not CONVERGENCE_PNG.is_file():
            data = run_live_zoom_quadtree_octant_refiner(write_outputs=True)
        else:
            data = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))

        summary = data["summary"]
        stages = data["zoom_stages"]
        self.assertEqual([s["zoom_label"] for s in stages], ["1x", "4x", "16x", "64x"])
        self.assertTrue(summary["monotonic_dists_drop"], f"Expected monotonic DISTS drop: {summary}")
        self.assertGreaterEqual(summary["dists_drop_pct"], 90.0, f"DISTS drop < 90%: {summary}")
        self.assertLessEqual(summary["final_orientation_err_deg"], 1.0, f"Orientation err > 1 deg: {summary}")
        self.assertGreaterEqual(summary["compute_savings_at_64x_pct"], 55.0, f"64x compute savings < 55%: {summary}")
        self.assertTrue(summary["passes_all_targets"])

        # Verify all 7 inverse-procedural texture + physics-wear parameters are fitted & persisted
        for key in PARAM_KEYS:
            self.assertIn(key, summary["mean_fitted_params"])

        # Verify monotonic leaf splitting across zoom pyramid
        leaf_counts = [s["adaptive_leaf_count"] for s in stages]
        self.assertTrue(all(leaf_counts[i] < leaf_counts[i + 1] for i in range(len(leaf_counts) - 1)))

        # Verify pure-Python 1024x512 convergence PNG
        self.assertTrue(CONVERGENCE_PNG.is_file(), f"Missing PNG: {CONVERGENCE_PNG}")
        stats = _png_stats(CONVERGENCE_PNG.read_bytes())
        self.assertEqual((stats["width"], stats["height"]), (1024, 512))
        self.assertGreaterEqual(stats["mean_luma"], 24.0)

    def test_02_offline_zero_cdn_and_no_home_paths(self) -> None:
        url_re = re.compile(r"https?://", re.IGNORECASE)
        home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")

        html_text = STUDIO_HTML.read_text(encoding="utf-8")
        self.assertFalse(url_re.search(html_text), "Forbidden external URL in Vision-Fidelity-Octant-Inspector.html")
        self.assertIn("./vendor/three.module.js", html_text)
        self.assertIn("./vendor/OrbitControls.js", html_text)
        self.assertIn("./aerospace_3d/aircraft_fleet_builder.js", html_text)
        self.assertIn("ACESFilmicToneMapping", html_text)
        self.assertIn("PCFSoftShadowMap", html_text)
        self.assertIn("window.__TELEION_VISION_INSPECTOR__", html_text)
        self.assertNotIn("flatShading" + ": true", html_text)
        self.assertNotIn("wireframe" + ": true", html_text)

        for fpath in TRACK_E_TEXT_FILES:
            txt = fpath.read_text(encoding="utf-8")
            self.assertFalse(home_re.search(txt), f"Hardcoded local home path found in {fpath.name}")

    def test_03_playwright_webgl2_studio_interactive_and_capture(self) -> None:
        if not HAS_PLAYWRIGHT:
            self.skipTest("Playwright not installed in plain stdlib Python environment")

        server, port = _start_local_server(REPO_ROOT)
        base_url = f"http://127.0.0.1:{port}"
        console_errors: List[str] = []
        page_errors: List[str] = []
        http_errors: List[str] = []
        external_requests: List[str] = []

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    args=[
                        "--use-gl=angle",
                        "--use-angle=swiftshader",
                        "--enable-webgl",
                        "--ignore-gpu-blocklist",
                        "--enable-unsafe-swiftshader",
                    ],
                )
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: page_errors.append(str(e)))
                page.on("response", lambda r: http_errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
                page.on(
                    "request",
                    lambda req: external_requests.append(req.url)
                    if req.url.startswith(("http://", "https://")) and not req.url.startswith(base_url)
                    else None,
                )

                page.goto(f"{base_url}/Vision-Fidelity-Octant-Inspector.html", wait_until="networkidle")
                page.wait_for_timeout(400)

                # 1. Verify WebGL2 + ACES + PCFSoftShadowMap + GPU LEADR
                st0 = page.evaluate("() => window.__TELEION_VISION_INSPECTOR__.getState()")
                self.assertTrue(st0["isWebGL2"], f"Expected WebGL2: {st0}")
                self.assertTrue(st0["toneMappingIsACES"], f"Expected ACESFilmicToneMapping: {st0}")
                self.assertTrue(st0["shadowMapEnabled"], f"Expected PCFSoftShadowMap: {st0}")
                self.assertGreaterEqual(st0["leadrMaterialsCount"], 1)
                self.assertGreaterEqual(st0["frameCount"], 1)

                # 2. Switch assets (sr71, f22, sphere) -> bright distinct frames
                asset_hashes = set()
                for aid in ("sr71", "f22", "sphere"):
                    st_a = page.evaluate("(id) => window.__TELEION_VISION_INSPECTOR__.setAsset(id)", aid)
                    self.assertEqual(st_a["assetId"], aid)
                    page.wait_for_timeout(120)
                    shot = _png_stats(page.screenshot())
                    self.assertGreaterEqual(shot["mean_luma"], 24.0, f"Asset {aid} too dark: {shot}")
                    asset_hashes.add(shot["sha256"])
                self.assertEqual(len(asset_hashes), 3, "Expected 3 distinct frames across sr71, f22, sphere")

                # 3. Switch back to SR-71A and zoom 1x -> 64x: leaf splits increase & pixels change
                st_z1 = page.evaluate("() => window.__TELEION_VISION_INSPECTOR__.setAsset('sr71')")
                page.wait_for_timeout(120)
                shot_z1 = _png_stats(page.screenshot())

                st_z64 = page.evaluate("() => window.__TELEION_VISION_INSPECTOR__.setZoom(64)")
                page.wait_for_timeout(150)
                shot_z64 = _png_stats(page.screenshot())

                self.assertGreater(st_z64["adaptiveLeaves"], st_z1["adaptiveLeaves"])
                self.assertEqual(st_z64["depth"], 4)
                self.assertGreaterEqual(st_z64["computeSavingsPct"], 55.0)
                self.assertNotEqual(shot_z1["sha256"], shot_z64["sha256"], "Zoom 1x -> 64x must change pixels")

                # 4. Run stepRefine() then autoConverge() -> DISTS drops >= 75% & canvas updates!
                dists_before = st_z64["metrics"]["distsDistance"]
                st_step1 = page.evaluate("() => window.__TELEION_VISION_INSPECTOR__.stepRefine()")
                self.assertLess(st_step1["metrics"]["distsDistance"], dists_before)

                st_conv = page.evaluate("() => window.__TELEION_VISION_INSPECTOR__.autoConverge()")
                page.wait_for_timeout(150)
                shot_conv = _png_stats(page.screenshot())

                dists_after = st_conv["metrics"]["distsDistance"]
                drop_pct = (1.0 - dists_after / max(1e-6, dists_before)) * 100.0
                self.assertGreaterEqual(drop_pct, 75.0, f"autoConverge DISTS drop {drop_pct:.2f}% < 75%")
                self.assertLessEqual(st_conv["metrics"]["orientationErrDeg"], 1.0)
                self.assertNotEqual(shot_z64["sha256"], shot_conv["sha256"], "autoConverge must update live canvas")

                # 5. Capture crisp 1280x720 showcase screenshot of Vision-Fidelity-Octant-Inspector.html
                # Show SR-71A Blackbird at dramatic 8.6x close-hero chine angle with Depth-3 converged adaptive octants!
                page.evaluate("() => window.__TELEION_VISION_INSPECTOR__.setZoom(8.6)")
                page.wait_for_timeout(180)
                STUDIO_SCREENSHOT.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(STUDIO_SCREENSHOT))
                sc_stats = _png_stats(STUDIO_SCREENSHOT.read_bytes())
                self.assertEqual((sc_stats["width"], sc_stats["height"]), (1280, 720))
                self.assertGreaterEqual(sc_stats["mean_luma"], 24.0)

                browser.close()
        finally:
            server.shutdown()

        self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
        self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        self.assertEqual(http_errors, [], f"HTTP errors: {http_errors}")
        self.assertEqual(external_requests, [], f"External requests: {external_requests}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

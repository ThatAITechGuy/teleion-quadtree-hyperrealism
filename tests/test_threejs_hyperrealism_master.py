#!/usr/bin/env python3
"""
Automated Playwright + Chromium WebGL2 Verification Suite
for ThreeJS-Hyperrealism-Master-Renderer.html & TeleionHyperrealPipeline.js
===========================================================================
Verifies end-to-end GPU execution in headless Chromium WebGL2:
  1. Zero console errors, zero page errors, zero HTTP >= 400 responses, and zero
     external network requests (100% offline 127.0.0.1 execution).
  2. Renderer capabilities: isWebGL2 === True, toneMappingIsACES === True,
     halfFloatSupported === True.
  3. All 6 diagnostic modes (0..5) render distinct, non-black photographic or
     diagnostic frames (6 unique SHA-256 hashes).
  4. All 5 lighting rigs visibly update the rendered frame (5 unique SHA-256 hashes).
  5. Live GPU toggles/sliders for LEADR, RCAS, Halation, and Split Wipe each
     measurably alter rendered canvas pixels (isolated with autoOrbit=False &
     grainStrength=0.0 so deltas are 100% attributable to the shader stage).
  6. Export Recipe JSON returns valid structured schema via both UI modal and API.
  7. Static offline & path hygiene checks: zero http(s):// URLs in HTML/JS and
     zero hardcoded home-directory paths across all 4 deliverables.
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import re
import socketserver
import struct
import threading
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:  # pragma: no cover
    sync_playwright = None  # type: ignore
    HAS_PLAYWRIGHT = False

REPO_ROOT = Path(__file__).resolve().parent.parent

DELIVERABLE_FILES = [
    REPO_ROOT / "threejs_hyperrealism" / "TeleionHyperrealPipeline.js",
    REPO_ROOT / "ThreeJS-Hyperrealism-Master-Renderer.html",
    REPO_ROOT / "docs" / "THREEJS_HYPERREALISM_UPGRADE_GUIDE.md",
    REPO_ROOT / "tests" / "test_threejs_hyperrealism_master.py",
]

HTML_JS_FILES = [
    REPO_ROOT / "threejs_hyperrealism" / "TeleionHyperrealPipeline.js",
    REPO_ROOT / "ThreeJS-Hyperrealism-Master-Renderer.html",
]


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


def _decode_png_rgb_grid(png_bytes: bytes, step: int = 4) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    """Pure-Python stdlib PNG decoder returning subsampled RGB pixels for luma & diff checks."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"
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

    assert bit_depth == 8 and color_type in (2, 6), f"Unsupported PNG format: {bit_depth}, {color_type}"
    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp
    prev = bytearray(stride)
    samples: List[Tuple[int, int, int]] = []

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

        if y % step == 0:
            for x in range(0, width, step):
                o = x * bpp
                samples.append((row[o], row[o + 1], row[o + 2]))

    return width, height, samples


def _png_stats(png_bytes: bytes) -> Dict[str, object]:
    width, height, samples = _decode_png_rgb_grid(png_bytes, step=4)
    luma_sum = 0.0
    luma_sq = 0.0
    non_black = 0
    for r, g, b in samples:
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma_sum += y
        luma_sq += y * y
        if y > 8.0:
            non_black += 1
    n = max(1, len(samples))
    mean = luma_sum / n
    std = max(0.0, (luma_sq / n) - mean * mean) ** 0.5
    return {
        "width": width,
        "height": height,
        "mean_luma": round(mean, 2),
        "std_luma": round(std, 2),
        "non_black_pct": round((non_black / n) * 100.0, 2),
        "sha256": hashlib.sha256(png_bytes).hexdigest()[:16],
        "_samples": samples,
    }


def _pixel_mae(samples_a: List[Tuple[int, int, int]], samples_b: List[Tuple[int, int, int]]) -> float:
    assert len(samples_a) == len(samples_b) and len(samples_a) > 0
    diff_sum = 0.0
    for (r1, g1, b1), (r2, g2, b2) in zip(samples_a, samples_b):
        diff_sum += abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)
    return round(diff_sum / (len(samples_a) * 3.0), 4)


def _check_static_offline_and_paths() -> Dict[str, object]:
    url_re = re.compile(r"https?://", re.IGNORECASE)
    home_path_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
    url_hits: List[str] = []
    home_hits: List[str] = []

    for fpath in HTML_JS_FILES:
        text = fpath.read_text(encoding="utf-8")
        if url_re.search(text):
            url_hits.append(fpath.name)

    for fpath in DELIVERABLE_FILES:
        text = fpath.read_text(encoding="utf-8")
        if home_path_re.search(text):
            home_hits.append(fpath.name)

    assert len(url_hits) == 0, f"Found forbidden http(s):// URLs in offline HTML/JS: {url_hits}"
    assert len(home_hits) == 0, f"Found hardcoded home paths in deliverables: {home_hits}"
    return {"external_url_files": 0, "hardcoded_home_path_files": 0}


def run_master_renderer_verification() -> Dict[str, object]:
    assert HAS_PLAYWRIGHT, "Playwright is required to run WebGL2 verification"
    static_report = _check_static_offline_and_paths()

    server, port = _start_local_server(REPO_ROOT)
    base_url = f"http://127.0.0.1:{port}"
    report: Dict[str, object] = {"static_checks": static_report}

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
            context = browser.new_context(viewport={"width": 1160, "height": 720})
            page = context.new_page()

            console_errors: List[str] = []
            page_errors: List[str] = []
            http_errors: List[str] = []
            external_requests: List[str] = []

            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on(
                "response",
                lambda r: http_errors.append(f"{r.status} {r.url}") if r.status >= 400 else None,
            )
            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if req.url.startswith(("http://", "https://")) and not req.url.startswith(base_url)
                else None,
            )

            page.goto(f"{base_url}/ThreeJS-Hyperrealism-Master-Renderer.html", wait_until="load")
            page.wait_for_function("() => window.__TELEION_3D_MASTER__ && window.__TELEION_3D_MASTER__.getTelemetry().frameCount >= 2")

            # Pause background RAF loop after proving live rendering works, for deterministic fast step captures
            page.evaluate("""() => {
              const api = window.__TELEION_3D_MASTER__;
              api.setPaused(true);
              api.setParam('autoOrbit', false);
              api.renderNow();
            }""")
            page.wait_for_timeout(80)

            telem = page.evaluate("() => window.__TELEION_3D_MASTER__.getTelemetry()")
            assert telem["isWebGL2"] is True, f"Expected WebGL2 context: {telem}"
            assert telem["toneMappingIsACES"] is True, f"Expected ACESFilmicToneMapping: {telem}"
            assert telem["halfFloatSupported"] is True, f"Expected HalfFloatType HDR RT: {telem}"
            assert telem["frameCount"] >= 1, f"Expected rendered frames >= 1: {telem}"

            # -----------------------------------------------------------------
            # 1. Verify all 6 diagnostic modes produce distinct, non-black frames
            # -----------------------------------------------------------------
            mode_results: Dict[str, Dict[str, object]] = {}
            mode_hashes = set()
            for mode_idx in range(6):
                page.evaluate(f"() => window.__TELEION_3D_MASTER__.setViewMode({mode_idx})")
                page.wait_for_timeout(60)
                png = page.locator("#glCanvas").screenshot(type="png")
                st = _png_stats(png)
                assert st["mean_luma"] > 10.0 and st["non_black_pct"] > 30.0, (
                    f"Mode {mode_idx} rendered dark/blank frame: {st}"
                )
                mode_hashes.add(st["sha256"])
                mode_results[f"mode_{mode_idx}"] = {
                    "mean_luma": st["mean_luma"],
                    "std_luma": st["std_luma"],
                    "non_black_pct": st["non_black_pct"],
                    "sha256": st["sha256"],
                }

            assert len(mode_hashes) == 6, f"Expected 6 unique diagnostic mode hashes, got {len(mode_hashes)}"
            report["diagnostic_modes"] = {
                "modes_tested": 6,
                "unique_hashes": len(mode_hashes),
                "details": mode_results,
            }

            # -----------------------------------------------------------------
            # 2. Verify all 5 lighting rigs visibly update rendered output
            # -----------------------------------------------------------------
            page.evaluate("() => window.__TELEION_3D_MASTER__.setViewMode(0)")
            rigs = [
                "tungsten_cyan",
                "golden_hour",
                "overcast_softbox",
                "noir_contrast",
                "automotive_showroom",
            ]
            rig_results: Dict[str, Dict[str, object]] = {}
            rig_hashes = set()
            for rig_id in rigs:
                page.evaluate(f"() => window.__TELEION_3D_MASTER__.setLightingRig('{rig_id}')")
                page.wait_for_timeout(60)
                png = page.locator("#glCanvas").screenshot(type="png")
                st = _png_stats(png)
                assert st["mean_luma"] > 10.0 and st["non_black_pct"] > 25.0, (
                    f"Lighting rig '{rig_id}' rendered dark/blank frame: {st}"
                )
                rig_hashes.add(st["sha256"])
                rig_results[rig_id] = {
                    "mean_luma": st["mean_luma"],
                    "std_luma": st["std_luma"],
                    "sha256": st["sha256"],
                }

            assert len(rig_hashes) == 5, f"Expected 5 unique lighting rig hashes, got {len(rig_hashes)}"
            report["lighting_rigs"] = {
                "rigs_tested": 5,
                "unique_hashes": len(rig_hashes),
                "details": rig_results,
            }

            # -----------------------------------------------------------------
            # 3. Verify LEADR / RCAS / Halation / Split Wipe visibly alter pixels
            #    (set grainStrength = 0 so 100% of measured diff is the stage!)
            # -----------------------------------------------------------------
            page.evaluate("""() => {
              const api = window.__TELEION_3D_MASTER__;
              api.setLightingRig('tungsten_cyan');
              api.setViewMode(0);
              api.setParam('grainStrength', 0.0);
              api.setParam('leadrKappa', 0.0);
              api.setParam('rcasSharpness', 0.0);
              api.setParam('halationStrength', 0.0);
              api.renderNow();
            }""")
            page.wait_for_timeout(60)
            base_png = page.locator("#glCanvas").screenshot(type="png")
            base_st = _png_stats(base_png)

            # 3a. LEADR Roughness Broadening delta
            page.evaluate("() => window.__TELEION_3D_MASTER__.setParam('leadrKappa', 1.8)")
            page.wait_for_timeout(60)
            leadr_st = _png_stats(page.locator("#glCanvas").screenshot(type="png"))
            leadr_mae = _pixel_mae(base_st["_samples"], leadr_st["_samples"])
            assert leadr_st["sha256"] != base_st["sha256"] and leadr_mae > 0.02, (
                f"LEADR toggle did not visibly alter pixels: mae={leadr_mae}"
            )
            page.evaluate("() => window.__TELEION_3D_MASTER__.setParam('leadrKappa', 0.0)")

            # 3b. Optics-Gated RCAS delta
            page.evaluate("() => window.__TELEION_3D_MASTER__.setParam('rcasSharpness', 1.15)")
            page.wait_for_timeout(60)
            rcas_st = _png_stats(page.locator("#glCanvas").screenshot(type="png"))
            rcas_mae = _pixel_mae(base_st["_samples"], rcas_st["_samples"])
            assert rcas_st["sha256"] != base_st["sha256"] and rcas_mae > 0.05, (
                f"RCAS toggle did not visibly alter pixels: mae={rcas_mae}"
            )
            page.evaluate("() => window.__TELEION_3D_MASTER__.setParam('rcasSharpness', 0.0)")

            # 3c. Linear HDR 35mm Halation delta
            page.evaluate("() => window.__TELEION_3D_MASTER__.setParam('halationStrength', 0.55)")
            page.wait_for_timeout(60)
            hal_st = _png_stats(page.locator("#glCanvas").screenshot(type="png"))
            hal_mae = _pixel_mae(base_st["_samples"], hal_st["_samples"])
            assert hal_st["sha256"] != base_st["sha256"] and hal_mae > 0.15, (
                f"Halation toggle did not visibly alter pixels: mae={hal_mae}"
            )

            # 3d. Split-Screen Wipe delta (Mode 1: wipe at 0.15 vs 0.85)
            page.evaluate("""() => {
              const api = window.__TELEION_3D_MASTER__;
              api.setParam('leadrKappa', 0.85);
              api.setParam('rcasSharpness', 0.85);
              api.setParam('halationStrength', 0.35);
              api.setViewMode(1);
              api.setParam('splitWipe', 0.15);
            }""")
            page.wait_for_timeout(60)
            wipe_left = _png_stats(page.locator("#glCanvas").screenshot(type="png"))

            page.evaluate("() => window.__TELEION_3D_MASTER__.setParam('splitWipe', 0.85)")
            page.wait_for_timeout(60)
            wipe_right = _png_stats(page.locator("#glCanvas").screenshot(type="png"))
            wipe_mae = _pixel_mae(wipe_left["_samples"], wipe_right["_samples"])
            assert wipe_left["sha256"] != wipe_right["sha256"] and wipe_mae > 0.20, (
                f"Split Wipe slider did not visibly alter pixels: mae={wipe_mae}"
            )

            report["live_gpu_controls"] = {
                "leadr_mae": leadr_mae,
                "rcas_mae": rcas_mae,
                "halation_mae": hal_mae,
                "split_wipe_mae": wipe_mae,
                "all_distinct": True,
            }

            # -----------------------------------------------------------------
            # 4. Verify Export Recipe JSON (UI modal + JS API)
            # -----------------------------------------------------------------
            page.locator("#btnExportRecipe").click()
            page.wait_for_timeout(100)
            recipe_modal_raw = page.locator("#jsonArea").input_value()
            recipe_modal = json.loads(recipe_modal_raw)
            recipe_api = page.evaluate("() => window.__TELEION_3D_MASTER__.exportRecipe()")
            page.locator("#btnCloseModal").click()

            for rec in (recipe_modal, recipe_api):
                assert rec["schema"] == "teleion.threejs_hyperrealism.recipe.v1"
                assert rec["renderer"]["webgl2"] is True
                assert rec["renderer"]["half_float_hdr"] is True
                assert rec["renderer"]["tone_mapping"] == "ACESFilmicToneMapping"
                assert "pipeline_params" in rec and len(rec["pipeline_params"]["stages"]) == 8
                assert "material_enhancements" in rec

            report["recipe_export"] = {
                "schema": recipe_modal["schema"],
                "stages_count": len(recipe_modal["pipeline_params"]["stages"]),
                "modal_and_api_valid": True,
            }

            assert len(console_errors) == 0, f"Console errors detected: {console_errors}"
            assert len(page_errors) == 0, f"Page errors detected: {page_errors}"
            assert len(http_errors) == 0, f"HTTP >= 400 errors detected: {http_errors}"
            assert len(external_requests) == 0, f"External CDN requests detected: {external_requests}"

            report["renderer_telemetry"] = {
                "is_webgl2": telem["isWebGL2"],
                "half_float_supported": telem["halfFloatSupported"],
                "aces_filmic_tonemapping": telem["toneMappingIsACES"],
                "console_errors": 0,
                "page_errors": 0,
                "http_errors": 0,
                "external_requests": 0,
            }

            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    return report


def test_threejs_hyperrealism_master() -> None:
    """Pytest entrypoint for ThreeJS-Hyperrealism-Master-Renderer.html."""
    rep = run_master_renderer_verification()
    assert rep["renderer_telemetry"]["is_webgl2"] is True
    assert rep["diagnostic_modes"]["unique_hashes"] == 6
    assert rep["lighting_rigs"]["unique_hashes"] == 5
    assert rep["live_gpu_controls"]["all_distinct"] is True
    assert rep["recipe_export"]["modal_and_api_valid"] is True


if __name__ == "__main__":
    summary = run_master_renderer_verification()
    print(json.dumps(summary, indent=2))
    print("\nALL THREE.JS HYPERREALISM MASTER RENDERER PLAYWRIGHT + WEBGL2 TESTS PASSED.")

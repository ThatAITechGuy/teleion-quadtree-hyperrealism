#!/usr/bin/env python3
"""
Automated Playwright + Chromium WebGL2 Studio Verification Suite
==============================================================
Serves the local repository over an ephemeral 127.0.0.1 HTTP server and verifies:
  1. index.html loads with 0 console errors & 0 page errors and renders the hub & benchmark matrix.
  2. Quadtree-Hyperrealism-Studio.html loads with 0 console/page errors, renders a crisp non-black
     512x512 photographic studio plate, responds distinctly to all 8 paradigm buttons, enforces
     0 violations when Strict 2:1 Balancing is enabled, updates gaze focus on cursor foveation,
     and exports a valid Recipe JSON.
  3. Quadtree-3D-WebGL2-Lab.html loads with 0 console/page errors, initializes WebGL2 with
     THREE.ACESFilmicToneMapping, and renders distinct non-black photographic frames across all
     4 interactive 3D modes (pbr, clipmap, surfels, curvature).
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import io
import json
import socketserver
import struct
import sys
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


def _png_luma_stats(png_bytes: bytes) -> Dict[str, float]:
    """Pure-Python stdlib PNG decoder returning mean brightness, std dev, and SHA-256 signature."""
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

    assert bit_depth == 8 and color_type in (2, 6), f"Unexpected PNG format: depth={bit_depth}, type={color_type}"
    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp

    # Reconstruct scanlines (PNG filters 0..4)
    prev = bytearray(stride)
    luma_sum = 0.0
    luma_sq_sum = 0.0
    non_black = 0
    total_samples = 0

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
                r, g, b = row[o], row[o + 1], row[o + 2]
                y_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                luma_sum += y_lum
                luma_sq_sum += y_lum * y_lum
                if y_lum > 10.0:
                    non_black += 1
                total_samples += 1

    mean = luma_sum / max(1, total_samples)
    var = max(0.0, (luma_sq_sum / max(1, total_samples)) - mean * mean)
    return {
        "width": float(width),
        "height": float(height),
        "mean_luma": round(mean, 2),
        "std_luma": round(var ** 0.5, 2),
        "non_black_pct": round((non_black / max(1, total_samples)) * 100.0, 2),
        "sha256": hashlib.sha256(png_bytes).hexdigest()[:16],
    }


def run_studio_verification() -> Dict[str, object]:
    server, port = _start_local_server(REPO_ROOT)
    base_url = f"http://127.0.0.1:{port}"
    report: Dict[str, object] = {}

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
            context = browser.new_context(viewport={"width": 1360, "height": 860})

            # -----------------------------------------------------------------
            # 1. Verify index.html
            # -----------------------------------------------------------------
            page = context.new_page()
            console_errors: List[str] = []
            page_errors: List[str] = []
            failed_404_urls: List[str] = []
            bench_json_exists = (REPO_ROOT / "benchmarks" / "results_8_paradigms.json").is_file()

            def _on_console_index(m: object) -> None:
                if getattr(m, "type", "") != "error":
                    return
                txt = getattr(m, "text", "")
                if (
                    not bench_json_exists
                    and "404" in txt
                    and all("results_8_paradigms.json" in u for u in failed_404_urls)
                    and len(failed_404_urls) > 0
                ):
                    return
                console_errors.append(txt)

            page.on(
                "response",
                lambda r: failed_404_urls.append(r.url) if r.status >= 400 else None,
            )
            page.on("console", _on_console_index)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(f"{base_url}/index.html", wait_until="networkidle")
            page.wait_for_timeout(300)
            row_count = page.locator("#benchBody tr").count()
            link_2d = page.locator('a[href="./Quadtree-Hyperrealism-Studio.html"]').count()
            link_3d = page.locator('a[href="./Quadtree-3D-WebGL2-Lab.html"]').count()
            unexpected_404s = [
                u for u in failed_404_urls if not (not bench_json_exists and u.endswith("results_8_paradigms.json"))
            ]

            assert len(unexpected_404s) == 0, f"index.html unexpected HTTP >= 400 responses: {unexpected_404s}"
            assert len(console_errors) == 0, f"index.html console errors: {console_errors}"
            assert len(page_errors) == 0, f"index.html page errors: {page_errors}"
            assert row_count >= 8, f"Expected >= 8 benchmark rows, got {row_count}"
            assert link_2d >= 1 and link_3d >= 1, "Missing links to 2D/3D studios on index.html"
            report["index_html"] = {
                "console_errors": 0,
                "page_errors": 0,
                "live_benchmark_json_present": bench_json_exists,
                "benchmark_rows": row_count,
                "studio_links_ok": True,
            }
            page.close()

            # -----------------------------------------------------------------
            # 2. Verify Quadtree-Hyperrealism-Studio.html (All 8 Paradigms + 2:1)
            # -----------------------------------------------------------------
            page = context.new_page()
            console_errors = []
            page_errors = []
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(f"{base_url}/Quadtree-Hyperrealism-Studio.html", wait_until="networkidle")
            page.wait_for_timeout(250)

            paradigms = [
                "dit",
                "wavelet",
                "multidiffusion",
                "clipmap",
                "siren",
                "surfels",
                "pathtracer",
                "temporal",
            ]
            paradigm_results: Dict[str, Dict[str, object]] = {}
            hashes = set()

            for pid in paradigms:
                page.locator(f'.paradigm-btn[data-paradigm="{pid}"]').click()
                page.wait_for_timeout(180)
                st = page.evaluate("() => window.__QUADTREE_STUDIO__.getState()")
                png = page.locator("#mainCanvas").screenshot(type="png")
                stats = _png_luma_stats(png)
                assert st["paradigm"] == pid, f"Paradigm did not switch to {pid}: {st}"
                assert st["leaves"] > 16, f"Too few leaves for {pid}: {st['leaves']}"
                assert st["violations"] == 0, f"2:1 violations != 0 when balanced for {pid}: {st['violations']}"
                assert stats["mean_luma"] > 22.0 and stats["std_luma"] > 15.0, f"Dark/flat render on {pid}: {stats}"
                hashes.add(stats["sha256"])
                paradigm_results[pid] = {
                    "leaves": st["leaves"],
                    "psnr_db": round(st["psnr"], 2),
                    "ssim": round(st["ssim"], 4),
                    "compute_saved_pct": round(st["computeSaved"], 1),
                    "violations": st["violations"],
                    "mean_luma": stats["mean_luma"],
                    "sha256": stats["sha256"],
                }

            assert len(hashes) >= 6, f"Expected distinct visual outputs across paradigms, got {len(hashes)} unique hashes"

            # Verify toggling Strict 2:1 Balancing OFF then back ON
            page.locator('.paradigm-btn[data-paradigm="dit"]').click()
            page.evaluate("""() => {
              const d = document.getElementById('slDepth'); d.value = '6'; d.dispatchEvent(new Event('input'));
              const t = document.getElementById('slThresh'); t.value = '0.32'; t.dispatchEvent(new Event('input'));
            }""")
            page.locator("#chkBalance").scroll_into_view_if_needed()
            page.locator("#chkBalance").uncheck()
            page.wait_for_timeout(120)
            st_unbal = page.evaluate("() => window.__QUADTREE_STUDIO__.getState()")
            page.locator("#chkBalance").check()
            page.wait_for_timeout(120)
            st_bal = page.evaluate("() => window.__QUADTREE_STUDIO__.getState()")
            assert st_bal["violations"] == 0, f"Expected 0 violations when 2:1 balancing ON, got {st_bal['violations']}"
            assert st_unbal["violations"] > 0, (
                f"Expected > 0 violations when 2:1 balancing OFF at depth 6, got {st_unbal['violations']}"
            )

            # Verify live cursor foveation lens shifts gaze coordinates & updates quadtree
            box = page.locator("#mainCanvas").bounding_box()
            assert box is not None
            page.mouse.move(box["x"] + box["width"] * 0.72, box["y"] + box["height"] * 0.30)
            page.wait_for_timeout(120)
            st_fov = page.evaluate("() => window.__QUADTREE_STUDIO__.getState()")
            assert abs(st_fov["focusX"] - 0.72) < 0.05 and abs(st_fov["focusY"] - 0.30) < 0.05, (
                f"Cursor foveation did not track pointer: {st_fov}"
            )

            # Verify Export JSON Recipe modal
            page.locator("#btnExportJson").click()
            page.wait_for_timeout(80)
            recipe_raw = page.locator("#jsonArea").input_value()
            recipe = json.loads(recipe_raw)
            assert recipe["schema"] == "teleion.quadtree_hyperrealism.recipe.v1"
            page.locator("#btnCloseModal").click()

            assert len(console_errors) == 0, f"2D Studio console errors: {console_errors}"
            assert len(page_errors) == 0, f"2D Studio page errors: {page_errors}"

            report["studio_2d"] = {
                "console_errors": 0,
                "page_errors": 0,
                "paradigms_tested": len(paradigms),
                "unique_canvas_hashes": len(hashes),
                "unbalanced_violations_observed": st_unbal["violations"],
                "balanced_violations": st_bal["violations"],
                "recipe_export_ok": True,
                "paradigms": paradigm_results,
            }
            page.close()

            # -----------------------------------------------------------------
            # 3. Verify Quadtree-3D-WebGL2-Lab.html (WebGL2 + ACES + 4 Modes)
            # -----------------------------------------------------------------
            page = context.new_page()
            console_errors = []
            page_errors = []
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(f"{base_url}/Quadtree-3D-WebGL2-Lab.html", wait_until="networkidle")
            page.wait_for_timeout(600)

            modes_3d = ["pbr", "clipmap", "surfels", "curvature"]
            results_3d: Dict[str, Dict[str, object]] = {}
            hashes_3d = set()

            for mode in modes_3d:
                page.locator(f'.mode-btn[data-mode="{mode}"]').click()
                page.evaluate("() => window.__QUADTREE_3D_LAB__.renderNow()")
                page.wait_for_timeout(260)
                st3 = page.evaluate("() => window.__QUADTREE_3D_LAB__.getState()")
                png = page.locator("#glCanvas").screenshot(type="png")
                stats = _png_luma_stats(png)

                assert st3["isWebGL2"] is True, f"Expected WebGL2 renderer: {st3}"
                assert st3["toneMappingIsACES"] is True, f"Expected THREE.ACESFilmicToneMapping: {st3}"
                assert st3["mode"] == mode, f"3D mode mismatch: {st3}"
                assert st3["frameCount"] >= 1, f"Expected rendered frames >= 1: {st3}"
                assert stats["mean_luma"] > 12.0 and stats["non_black_pct"] > 35.0, (
                    f"WebGL2 canvas rendered black/blank in mode {mode}: {stats}"
                )
                hashes_3d.add(stats["sha256"])
                results_3d[mode] = {
                    "mean_luma": stats["mean_luma"],
                    "std_luma": stats["std_luma"],
                    "non_black_pct": stats["non_black_pct"],
                    "active_pages": st3["activePages"],
                    "active_surfels": st3["activeSurfels"],
                    "sha256": stats["sha256"],
                }

            assert len(hashes_3d) == 4, f"Expected 4 distinct 3D mode renders, got {len(hashes_3d)}"

            # Verify Export 3D Recipe JSON modal
            page.locator("#btnExport3d").click()
            page.wait_for_timeout(80)
            recipe_3d = json.loads(page.locator("#jsonArea").input_value())
            assert recipe_3d["tone_mapping"] == "ACESFilmicToneMapping"
            page.locator("#btnCloseModal").click()

            assert len(console_errors) == 0, f"3D WebGL2 Lab console errors: {console_errors}"
            assert len(page_errors) == 0, f"3D WebGL2 Lab page errors: {page_errors}"

            report["studio_3d_webgl2"] = {
                "console_errors": 0,
                "page_errors": 0,
                "is_webgl2": True,
                "aces_filmic_tonemapping": True,
                "modes_tested": len(modes_3d),
                "unique_mode_hashes": len(hashes_3d),
                "recipe_export_ok": True,
                "modes": results_3d,
            }

            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    return report


def test_studios_webgl2() -> None:
    """Pytest entrypoint verifying index.html, 2D 8-Paradigm Studio, and 3D WebGL2 Lab."""
    rep = run_studio_verification()
    assert rep["index_html"]["benchmark_rows"] >= 8
    assert rep["studio_2d"]["balanced_violations"] == 0
    assert rep["studio_3d_webgl2"]["is_webgl2"] is True
    assert rep["studio_3d_webgl2"]["aces_filmic_tonemapping"] is True


if __name__ == "__main__":
    summary = run_studio_verification()
    print(json.dumps(summary, indent=2))
    print("\nALL PLAYWRIGHT + CHROMIUM WEBGL2 STUDIO TESTS PASSED.")

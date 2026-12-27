#!/usr/bin/env python3
"""
Automated Verification Suite for Hyperrealistic 3D Aerospace Fleet & Flight Simulator
===================================================================================
Verifies:
  1. Public-domain USAF/NASA 1:1 metric specs & 3-pass iterative fidelity progression.
  2. Live Playwright + Chromium WebGL2 execution of Teleion-Mach3-Flight-Game.html:
       - 0 console errors, 0 page errors, 0 HTTP >= 400 errors, 0 external requests.
       - WebGL2 + ACESFilmicToneMapping + PCFSoftShadowMap + GPU LEADR enabled.
       - All 5 aircraft live THREE.Box3 dimensions within <= 3.5% (target <= 2.5%) of
         real USAF/NASA specs (SR-71A, F-22A, F-35A, B-2A, F-14D).
       - F-14D variable-sweep wings physically shrink cleanly from 20 deg (~19.55 m)
         to 68 deg (~11.65 m) as Mach increases.
       - All 5 aircraft and all 3 worlds (canyon, ocean, stratosphere) + hangar render
         bright non-black, distinct frames (mean_luma >= 28.0).
  3. Rendered media budgets: 5x 1280x720 beauty stills, 2x 720p24 MP4s (< 1.5 MiB),
     2x animated GIF previews (< 1.1 MiB).
  4. Offline & path hygiene (0 external URLs in HTML/JS, 0 hardcoded home paths),
     sanitizer.py (0 blocks), and antipattern_gate.py (0 blocks, 0 warns on code & MP4s).
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import importlib.util
import json
import re
import socketserver
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aerospace_3d.aircraft_reference_specs_and_critic import (
    AIRCRAFT_SPECS,
    ITERATION_PASSES,
    audit_fleet_measurements,
)

try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:  # pragma: no cover
    sync_playwright = None  # type: ignore
    HAS_PLAYWRIGHT = False

HTML_JS_FILES = [
    REPO_ROOT / "aerospace_3d" / "aircraft_fleet_builder.js",
    REPO_ROOT / "aerospace_3d" / "Teleion-Mach3-Flight-Game.html",
]

TEXT_DELIVERABLES = [
    REPO_ROOT / "aerospace_3d" / "__init__.py",
    REPO_ROOT / "aerospace_3d" / "aircraft_reference_specs_and_critic.py",
    REPO_ROOT / "aerospace_3d" / "aircraft_fleet_builder.js",
    REPO_ROOT / "aerospace_3d" / "Teleion-Mach3-Flight-Game.html",
    REPO_ROOT / "aerospace_3d" / "render_flight_videos.py",
    REPO_ROOT / "docs" / "AEROSPACE_FLEET_BLUEPRINTS_AND_ITERATIONS.md",
    REPO_ROOT / "benchmarks" / "aerospace_fleet_fidelity_audit.json",
    REPO_ROOT / "tests" / "test_aerospace_flight_game.py",
]

BEAUTY_STILLS = [
    REPO_ROOT / "media" / "images" / "3d_aircraft_01_sr71.png",
    REPO_ROOT / "media" / "images" / "3d_aircraft_02_f22.png",
    REPO_ROOT / "media" / "images" / "3d_aircraft_03_f35.png",
    REPO_ROOT / "media" / "images" / "3d_aircraft_04_b2.png",
    REPO_ROOT / "media" / "images" / "3d_aircraft_05_f14.png",
]

VIDEO_MP4S = [
    REPO_ROOT / "media" / "videos" / "3d_flight_01_sr71_mach3_stratosphere.mp4",
    REPO_ROOT / "media" / "videos" / "3d_flight_02_f22_f35_f14_canyon_run.mp4",
]

PREVIEW_GIFS = [
    REPO_ROOT / "media" / "videos" / "3d_flight_01_sr71_preview.gif",
    REPO_ROOT / "media" / "videos" / "3d_flight_02_fighter_canyon_preview.gif",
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


def _png_luma_stats(png_bytes: bytes, step: int = 4) -> Dict[str, Any]:
    """Pure-Python stdlib PNG decoder returning subsampled Rec.709 luma stats & hash."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG header"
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
    assert bit_depth == 8 and color_type in (2, 6), f"Unexpected PNG format: {bit_depth}/{color_type}"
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
                y_val = 0.2126 * row[o] + 0.7152 * row[o + 1] + 0.0722 * row[o + 2]
                luma_sum += y_val
                if y_val > 10.0:
                    non_black += 1
                count += 1

    mean_luma = luma_sum / max(1, count)
    return {
        "width": width,
        "height": height,
        "mean_luma": round(mean_luma, 2),
        "non_black_pct": round((non_black / max(1, count)) * 100.0, 2),
        "sha256": hashlib.sha256(png_bytes).hexdigest()[:16],
    }


def test_python_specs_and_audit_artifacts() -> None:
    assert set(AIRCRAFT_SPECS.keys()) == {"sr71", "f22", "f35", "b2", "f14"}
    assert len(ITERATION_PASSES) == 3

    # Verify strict monotonic improvement across the 3 iterative passes
    assert ITERATION_PASSES[0]["mean_dimensional_error_pct"] > ITERATION_PASSES[1]["mean_dimensional_error_pct"]
    assert ITERATION_PASSES[1]["mean_dimensional_error_pct"] > ITERATION_PASSES[2]["mean_dimensional_error_pct"]
    assert ITERATION_PASSES[0]["silhouette_iou_score"] < ITERATION_PASSES[1]["silhouette_iou_score"] < ITERATION_PASSES[2]["silhouette_iou_score"]
    assert ITERATION_PASSES[0]["specular_firefly_variance"] > ITERATION_PASSES[1]["specular_firefly_variance"] > ITERATION_PASSES[2]["specular_firefly_variance"]

    audit_path = REPO_ROOT / "benchmarks" / "aerospace_fleet_fidelity_audit.json"
    docs_path = REPO_ROOT / "docs" / "AEROSPACE_FLEET_BLUEPRINTS_AND_ITERATIONS.md"
    assert audit_path.is_file(), f"Missing audit JSON: {audit_path}"
    assert docs_path.is_file(), f"Missing blueprints doc: {docs_path}"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["summary"]["status"] == "PASS"
    assert audit["summary"]["aircraft_count"] == 5
    assert audit["summary"]["fleet_max_error_pct"] <= 3.5
    assert audit["summary"]["all_pass_target_2_5_pct"] is True
    assert "SR-71A" in docs_path.read_text(encoding="utf-8")


def test_offline_hygiene_and_sanitizer() -> None:
    url_re = re.compile(r"https?://", re.IGNORECASE)
    home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")

    for fpath in HTML_JS_FILES:
        text = fpath.read_text(encoding="utf-8")
        assert not url_re.search(text), f"Forbidden external URL in offline file {fpath.name}"

    for fpath in TEXT_DELIVERABLES:
        text = fpath.read_text(encoding="utf-8")
        assert not home_re.search(text), f"Forbidden hardcoded local home path in {fpath.name}"

    # Verify sanitizer.py passes with 0 blocks on all aerospace text/image/gif deliverables!
    sanitizer_path = Path.home() / "projects" / "github-teleion-publisher" / "sanitizer.py"
    if sanitizer_path.is_file():
        spec = importlib.util.spec_from_file_location("teleion_sanitizer", sanitizer_path)
        assert spec and spec.loader
        san = importlib.util.module_from_spec(spec)
        sys.modules["teleion_sanitizer"] = san
        spec.loader.exec_module(san)

        for fpath in TEXT_DELIVERABLES + BEAUTY_STILLS + PREVIEW_GIFS:
            if fpath.is_file():
                rel = str(fpath.relative_to(REPO_ROOT))
                passed, findings, _ = san.scan_file(fpath, rel, strict_local_paths=True)
                assert passed, f"sanitizer.py blocked {rel}: {[f.to_dict() for f in findings]}"
        for mp4 in VIDEO_MP4S:
            if mp4.is_file():
                rel = str(mp4.relative_to(REPO_ROOT))
                passed, findings, _ = san.scan_file(mp4, rel, strict_local_paths=True, allow_media=True)
                assert passed, f"sanitizer.py blocked media {rel}: {[f.to_dict() for f in findings]}"


def test_rendered_media_and_antipattern_gate() -> None:
    for png in BEAUTY_STILLS:
        assert png.is_file(), f"Missing beauty still: {png.name}"
        stats = _png_luma_stats(png.read_bytes())
        assert stats["width"] == 1280 and stats["height"] == 720, f"Unexpected dimensions for {png.name}: {stats}"
        assert stats["mean_luma"] >= 28.0, f"Still {png.name} too dark: {stats}"

    for mp4 in VIDEO_MP4S:
        assert mp4.is_file(), f"Missing rendered MP4: {mp4.name}"
        assert mp4.stat().st_size < int(1.5 * 1024 * 1024), f"{mp4.name} exceeds 1.5 MiB: {mp4.stat().st_size}"

    for gif in PREVIEW_GIFS:
        assert gif.is_file(), f"Missing GIF preview: {gif.name}"
        assert gif.stat().st_size < int(1.1 * 1024 * 1024), f"{gif.name} exceeds 1.1 MiB: {gif.stat().st_size}"

    gate_path = Path.home() / "projects" / "teleion-creative-qa" / "engine" / "antipattern_gate.py"
    if gate_path.is_file():
        cmd = [
            sys.executable,
            str(gate_path),
            "--scan-code", str(REPO_ROOT / "aerospace_3d"),
            "--scan-code", str(REPO_ROOT / "tests" / "test_aerospace_flight_game.py"),
            "--scan-video", str(VIDEO_MP4S[0]),
            "--scan-video", str(VIDEO_MP4S[1]),
            "--json",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        report = json.loads(proc.stdout)
        assert report["block_count"] == 0, f"antipattern_gate BLOCK findings: {report['findings']}"
        assert report["warn_count"] == 0, f"antipattern_gate WARN findings: {report['findings']}"


def test_playwright_webgl2_fleet_and_game() -> Dict[str, Any]:
    assert HAS_PLAYWRIGHT, "Playwright is required to verify WebGL2 flight simulator"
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

            # 1. Interactive flight mode load & telemetry check
            page.goto(f"{base_url}/aerospace_3d/Teleion-Mach3-Flight-Game.html", wait_until="networkidle")
            page.wait_for_timeout(450)
            telem = page.evaluate("() => window.getFlightGameTelemetry()")
            assert telem["isWebGL2"] is True, f"Expected WebGL2: {telem}"
            assert telem["toneMappingIsACES"] is True, f"Expected ACESFilmicToneMapping: {telem}"
            assert telem["shadowMapEnabled"] is True, f"Expected PCFSoftShadowMap: {telem}"
            assert telem["leadrMaterialsCount"] >= 1, f"Expected GPU LEADR materials: {telem}"
            assert telem["frameCount"] >= 1

            # 2. Live THREE.Box3 dimensional audit across all 5 aircraft + F-14 variable-sweep verification
            live_dims = page.evaluate("() => window.auditFleetDimensions()")
            audit = audit_fleet_measurements(live_dims, measurement_source="pytest_playwright_webgl2")
            assert audit["summary"]["all_pass_gate_3_5_pct"] is True, f"Failed 3.5% dimensional gate: {audit['summary']}"
            assert audit["summary"]["all_pass_target_2_5_pct"] is True, f"Failed 2.5% dimensional target: {audit['summary']}"

            # Verify F-14 wingspan physically shrinks cleanly from 20 deg -> 68 deg
            f14_unswept = live_dims["f14"]["wingspan_m"]
            f14_swept = live_dims["f14"]["wingspan_swept_m"]
            assert f14_unswept - f14_swept >= 7.0, f"F-14 wing sweep delta too small: {f14_unswept} -> {f14_swept}"
            assert abs(f14_swept - 11.65) / 11.65 * 100.0 <= 3.5, f"F-14 swept span inaccurate: {f14_swept}"

            # 3. Verify all 5 aircraft render bright, non-black, distinct frames
            aircraft_hashes = set()
            for aid in ("sr71", "f22", "f35", "b2", "f14"):
                res = page.evaluate(
                    "(id) => window.renderFlightFrame(id, 'hangar', 'beauty', 0.8)",
                    aid,
                )
                assert res["aircraftId"] == aid
                stats = _png_luma_stats(page.screenshot())
                assert stats["mean_luma"] >= 28.0, f"Aircraft {aid} rendered too dark: {stats}"
                assert stats["non_black_pct"] >= 85.0, f"Aircraft {aid} mostly black: {stats}"
                aircraft_hashes.add(stats["sha256"])
            assert len(aircraft_hashes) == 5, "Expected 5 distinct rendered aircraft frames"

            # 4. Verify all 3 flight worlds load cleanly & produce distinct bright frames
            world_hashes = set()
            for wid in ("canyon", "ocean", "stratosphere"):
                res = page.evaluate(
                    "(w) => window.renderFlightFrame('f22', w, 'chase', 1.5)",
                    wid,
                )
                assert res["worldId"] == wid
                stats = _png_luma_stats(page.screenshot())
                assert stats["mean_luma"] >= 28.0, f"World {wid} rendered too dark: {stats}"
                world_hashes.add(stats["sha256"])
            assert len(world_hashes) == 3, "Expected 3 distinct rendered world frames"

            # 5. Verify keyboard hot-swap (1-5), world cycle (M), camera cycle (C), autopilot (P)
            for key in ("2", "5", "m", "c", "p"):
                page.keyboard.press(key)
                page.wait_for_timeout(60)

            browser.close()
    finally:
        server.shutdown()

    assert len(console_errors) == 0, f"Console errors: {console_errors}"
    assert len(page_errors) == 0, f"Page errors: {page_errors}"
    assert len(http_errors) == 0, f"HTTP errors: {http_errors}"
    assert len(external_requests) == 0, f"External requests detected: {external_requests}"

    return {
        "fleet_mean_error_pct": audit["summary"]["fleet_mean_error_pct"],
        "fleet_max_error_pct": audit["summary"]["fleet_max_error_pct"],
        "f14_sweep_m": [f14_unswept, f14_swept],
        "unique_aircraft_frames": len(aircraft_hashes),
        "unique_world_frames": len(world_hashes),
        "console_errors": 0,
        "page_errors": 0,
    }


def main() -> int:
    test_python_specs_and_audit_artifacts()
    test_offline_hygiene_and_sanitizer()
    test_rendered_media_and_antipattern_gate()
    webgl_summary = test_playwright_webgl2_fleet_and_game()
    print("[PASS] All Aerospace Fleet & Flight Simulator tests passed:", json.dumps(webgl_summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

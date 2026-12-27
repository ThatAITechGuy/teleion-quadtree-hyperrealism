#!/usr/bin/env python3
"""
Automated Headless Chromium WebGL2 Verification & Beauty Capture Suite
for TeleionBeyondForzaMaterials.js & Beyond-Forza-PBR-Macro-Lab.html
====================================================================
Verifies:
  1. Zero console errors, zero page errors, zero HTTP >= 400 responses,
     zero WebGL2 shader compile errors, and zero external network requests.
  2. High-poly hero calibration assembly (>= 65,000 smooth curved triangles,
     >= 35 structural sub-assemblies, >= 1,500 instanced fasteners, 2048^2 PBR).
  3. All 6 calibrated presets render distinct, bright, photographic frames.
  4. Toggling POM, Iridescence, Kulla-Conty, Wetness, and Split-Wipe each
     produce measurable GPU canvas pixel deltas (> 0.5% changed pixels).
  5. Captures 1280x720 beauty render to media/images/23_studio_beyond_forza_pbr_lab.png.
  6. Static hygiene: zero http(s):// URLs in HTML/JS and zero hardcoded home paths.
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
import unittest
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
BEAUTY_PNG = REPO_ROOT / "media" / "images" / "23_studio_beyond_forza_pbr_lab.png"

DELIVERABLE_TEXT_FILES = [
    REPO_ROOT / "threejs_hyperrealism" / "TeleionBeyondForzaMaterials.js",
    REPO_ROOT / "Beyond-Forza-PBR-Macro-Lab.html",
    REPO_ROOT / "tests" / "test_beyond_forza_pbr.py",
]

HTML_JS_FILES = [
    REPO_ROOT / "threejs_hyperrealism" / "TeleionBeyondForzaMaterials.js",
    REPO_ROOT / "Beyond-Forza-PBR-Macro-Lab.html",
]

EXPECTED_PRESETS = [
    "sr71_titanium",
    "f22_ram_flake",
    "f35_have_glass",
    "gold_ito_canopy",
    "navy_riveted_alu",
    "forged_carbon_rain",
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


def _decode_png_rgb_grid(png_bytes: bytes, step: int = 3) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    """Pure-Python stdlib PNG decoder returning subsampled RGB pixels."""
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
    width, height, samples = _decode_png_rgb_grid(png_bytes, step=3)
    luma_sum = 0.0
    luma_sq = 0.0
    non_black = 0
    for r, g, b in samples:
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma_sum += y
        luma_sq += y * y
        if y > 10.0:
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


def _pixel_delta(
    samples_a: List[Tuple[int, int, int]],
    samples_b: List[Tuple[int, int, int]],
    threshold: int = 2,
) -> Dict[str, float]:
    assert len(samples_a) == len(samples_b) and len(samples_a) > 0
    diff_sum = 0.0
    changed = 0
    for (r1, g1, b1), (r2, g2, b2) in zip(samples_a, samples_b):
        dr = abs(r1 - r2)
        dg = abs(g1 - g2)
        db = abs(b1 - b2)
        diff_sum += dr + dg + db
        if max(dr, dg, db) >= threshold:
            changed += 1
    n = len(samples_a)
    return {
        "changed_pct": round((changed / n) * 100.0, 3),
        "mae": round(diff_sum / (n * 3.0), 4),
    }


def check_static_offline_and_hygiene() -> Dict[str, object]:
    url_re = re.compile(r"https?://", re.IGNORECASE)
    home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
    bad_urls: List[str] = []
    bad_homes: List[str] = []

    for fpath in HTML_JS_FILES:
        text = fpath.read_text(encoding="utf-8")
        if url_re.search(text):
            bad_urls.append(fpath.name)
        assert not re.search(r"\bflatShading\s*:\s*true\b", text), f"flatShading in {fpath.name}"
        assert not re.search(r"\bwireframe\s*:\s*true\b", text), f"wireframe in {fpath.name}"

    for fpath in DELIVERABLE_TEXT_FILES:
        text = fpath.read_text(encoding="utf-8")
        if home_re.search(text):
            bad_homes.append(fpath.name)

    assert len(bad_urls) == 0, f"Forbidden http(s):// URLs found: {bad_urls}"
    assert len(bad_homes) == 0, f"Hardcoded local home paths found: {bad_homes}"

    mat_src = (REPO_ROOT / "threejs_hyperrealism" / "TeleionBeyondForzaMaterials.js").read_text(encoding="utf-8")
    for preset in EXPECTED_PRESETS:
        assert preset in mat_src, f"Missing preset {preset} in TeleionBeyondForzaMaterials.js"
    for symbol in ("BEYOND_FORZA_PRESETS", "createBeyondForzaMaterial", "bfSteepPOM", "bfPomSelfShadow", "bfKullaDFG", "bfAirySpectralIridescence", "bfEvaluateFlakeGlint", "bfBlendRNM"):
        assert symbol in mat_src, f"Missing core PBR implementation symbol: {symbol}"

    return {"external_url_files": 0, "hardcoded_home_path_files": 0, "presets_declared": len(EXPECTED_PRESETS)}


def run_beyond_forza_verification(capture_beauty: bool = True, macro_out_dir: Path | None = None) -> Dict[str, object]:
    assert HAS_PLAYWRIGHT, "Playwright is required to run WebGL2 GPU verification"
    static_info = check_static_offline_and_hygiene()

    server, port = _start_local_server(REPO_ROOT)
    base_url = f"http://127.0.0.1:{port}"
    report: Dict[str, object] = {"static": static_info}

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
            context = browser.new_context(viewport={"width": 1280, "height": 720})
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

            page.goto(f"{base_url}/Beyond-Forza-PBR-Macro-Lab.html", wait_until="load")
            page.wait_for_function(
                "() => window.__TELEION_BEYOND_FORZA__ && window.__TELEION_BEYOND_FORZA__.getState().frameCount >= 2",
                timeout=30000,
            )
            page.evaluate("() => window.__TELEION_BEYOND_FORZA__.waitForHdri()")
            page.evaluate(
                """() => {
                  const api = window.__TELEION_BEYOND_FORZA__;
                  api.setParam('paused', true);
                  api.setParam('autoOrbit', false);
                  api.setParam('heroYaw', 0.16);
                  api.renderNow();
                }"""
            )
            page.wait_for_timeout(100)

            state = page.evaluate("() => window.__TELEION_BEYOND_FORZA__.getState()")
            assert state["isWebGL2"] is True, f"Expected WebGL2 context: {state}"
            assert state["halfFloatSupported"] is True, f"Expected FP16 HDR RT support: {state}"
            assert state["shaderCompileErrors"] == [], f"Shader compile errors: {state['shaderCompileErrors']}"
            assert state["triangleCount"] >= 65000, f"Expected >= 65,000 smooth triangles, got {state['triangleCount']}"
            assert state["subAssemblyCount"] >= 35, f"Expected >= 35 sub-assemblies, got {state['subAssemblyCount']}"
            assert state["rivetCount"] >= 1500, f"Expected >= 1,500 instanced fasteners, got {state['rivetCount']}"
            assert state["textureResolution"] >= 2048, f"Expected >= 2048px PBR maps, got {state['textureResolution']}"
            report["telemetry"] = state

            # Capture 1280x720 beauty plate (SR-71A titanium hero assembly with live 50% Split Wipe!)
            if capture_beauty:
                BEAUTY_PNG.parent.mkdir(parents=True, exist_ok=True)
                page.evaluate(
                    """() => {
                      const api = window.__TELEION_BEYOND_FORZA__;
                      api.setPreset('sr71_titanium');
                      api.setParam('cameraView', 'hero');
                      api.setZoom(1.15);
                      api.setSplit(0.46);
                      api.renderNow();
                    }"""
                )
                page.wait_for_timeout(60)
                page.screenshot(path=str(BEAUTY_PNG), type="png")
                beauty_stats = _png_stats(BEAUTY_PNG.read_bytes())
                assert beauty_stats["width"] == 1280 and beauty_stats["height"] == 720
                assert float(beauty_stats["mean_luma"]) >= 22.0, f"Beauty plate too dark: {beauty_stats}"
                report["beauty_still"] = {
                    k: v for k, v in beauty_stats.items() if k != "_samples"
                }

            # Optional 3-macro close-up crops for visual QA inspection
            if macro_out_dir is not None:
                macro_out_dir.mkdir(parents=True, exist_ok=True)
                macro_specs = [
                    ("macro_01_rivets_pom.png", "navy_riveted_alu", "rivets", 1.8, 0.0),
                    ("macro_02_optical_dome_irid.png", "gold_ito_canopy", "dome", 1.4, 0.0),
                    ("macro_03_turbine_forged_rain.png", "forged_carbon_rain", "turbine", 1.35, 0.0),
                ]
                for fname, pid, cview, zm, split_pos in macro_specs:
                    page.evaluate(
                        """([pid, cview, zm, sp]) => {
                          const api = window.__TELEION_BEYOND_FORZA__;
                          api.setPreset(pid);
                          api.setParam('cameraView', cview);
                          api.setZoom(zm);
                          api.setSplit({ enabled: false, position: sp });
                          api.renderNow();
                        }""",
                        [pid, cview, zm, split_pos],
                    )
                    page.wait_for_timeout(50)
                    page.locator("#glCanvas").screenshot(path=str(macro_out_dir / fname), type="png")

            # Prepare deterministic canvas-only testing (grain=0, split OFF, hero framing)
            canvas_loc = page.locator("#glCanvas")
            page.evaluate(
                """() => {
                  const api = window.__TELEION_BEYOND_FORZA__;
                  api.setParam('grainStrength', 0.0);
                  api.setParam('cameraView', 'hero');
                  api.setZoom(1.35);
                  api.setSplit({ enabled: false, position: 0.0 });
                  api.renderNow();
                }"""
            )
            page.wait_for_timeout(50)

            # 1. Verify all 6 presets render distinct, bright, photographic frames
            preset_hashes = set()
            preset_metrics: Dict[str, Dict[str, object]] = {}
            for pid in EXPECTED_PRESETS:
                page.evaluate("(pid) => window.__TELEION_BEYOND_FORZA__.setPreset(pid)", pid)
                page.wait_for_timeout(40)
                png = canvas_loc.screenshot(type="png")
                st = _png_stats(png)
                assert float(st["mean_luma"]) >= 18.0, f"Preset {pid} too dark: {st}"
                assert float(st["std_luma"]) >= 14.0, f"Preset {pid} low contrast: {st}"
                assert float(st["non_black_pct"]) >= 40.0, f"Preset {pid} too much black: {st}"
                preset_hashes.add(st["sha256"])
                preset_metrics[pid] = {k: v for k, v in st.items() if k != "_samples"}

            assert len(preset_hashes) == len(EXPECTED_PRESETS), (
                f"Expected 6 distinct preset renders, got {len(preset_hashes)}: {preset_metrics}"
            )
            report["presets"] = preset_metrics

            # 2. Verify measurable GPU canvas deltas (> 0.5% frame diff) for:
            #    POM, Iridescence, Kulla-Conty, Wetness, and Split-Wipe
            def capture_samples(js_body: str) -> List[Tuple[int, int, int]]:
                page.evaluate(f"() => {{ const api = window.__TELEION_BEYOND_FORZA__; {js_body}; api.renderNow(); }}")
                page.wait_for_timeout(40)
                return _png_stats(canvas_loc.screenshot(type="png"))["_samples"]  # type: ignore[return-value]

            layer_deltas: Dict[str, Dict[str, float]] = {}

            # 2a. Steep POM + Self-Shadows (on SR-71A corrugated titanium at close macro angle)
            base_pom = capture_samples(
                "api.setPreset('sr71_titanium'); api.setParam('cameraView', 'rivets'); api.setZoom(1.4); api.setSplit({enabled:false}); api.setLayerToggle('pom', true);"
            )
            off_pom = capture_samples("api.setLayerToggle('pom', false);")
            layer_deltas["pom"] = _pixel_delta(base_pom, off_pom)
            assert layer_deltas["pom"]["changed_pct"] > 0.5, f"POM toggle delta <= 0.5%: {layer_deltas['pom']}"

            # 2b. Thin-Film Airy Iridescence (on Gold ITO Canopy + dome framing)
            base_irid = capture_samples(
                "api.setLayerToggle('pom', true); api.setPreset('gold_ito_canopy'); api.setParam('cameraView', 'hero'); api.setZoom(1.35); api.setLayerToggle('iridescence', true);"
            )
            off_irid = capture_samples("api.setLayerToggle('iridescence', false);")
            layer_deltas["iridescence"] = _pixel_delta(base_irid, off_irid)
            assert layer_deltas["iridescence"]["changed_pct"] > 0.5, (
                f"Iridescence toggle delta <= 0.5%: {layer_deltas['iridescence']}"
            )

            # 2c. Kulla-Conty Multi-Scattering Energy Conservation (on rough SR-71A metal)
            base_kulla = capture_samples(
                "api.setLayerToggle('iridescence', true); api.setPreset('sr71_titanium'); api.setLayerToggle('kulla', true);"
            )
            off_kulla = capture_samples("api.setLayerToggle('kulla', false);")
            layer_deltas["kulla_conty"] = _pixel_delta(base_kulla, off_kulla)
            assert layer_deltas["kulla_conty"]["changed_pct"] > 0.5, (
                f"Kulla-Conty toggle delta <= 0.5%: {layer_deltas['kulla_conty']}"
            )

            # 2d. Dynamic Wetness / Rain Film (0.0 -> 0.92 on US Navy Riveted Aluminum)
            base_dry = capture_samples(
                "api.setLayerToggle('kulla', true); api.setPreset('navy_riveted_alu'); api.setWetness(0.0);"
            )
            wet_frame = capture_samples("api.setWetness(0.92);")
            layer_deltas["wetness"] = _pixel_delta(base_dry, wet_frame)
            assert layer_deltas["wetness"]["changed_pct"] > 0.5, (
                f"Wetness toggle delta <= 0.5%: {layer_deltas['wetness']}"
            )

            # 2e. Live Split-Screen Wipe (Stock Three.js Standard PBR vs Beyond-Forza 8-Layer PBR)
            split_full_bf = capture_samples(
                "api.setPreset('sr71_titanium'); api.setSplit({enabled: true, position: 0.05});"
            )
            split_half = capture_samples("api.setSplit({enabled: true, position: 0.65});")
            layer_deltas["split_wipe"] = _pixel_delta(split_full_bf, split_half)
            assert layer_deltas["split_wipe"]["changed_pct"] > 0.5, (
                f"Split-wipe delta <= 0.5%: {layer_deltas['split_wipe']}"
            )

            report["layer_deltas"] = layer_deltas

            # Restore beauty state and verify zero errors across the entire run
            final_state = page.evaluate("() => window.__TELEION_BEYOND_FORZA__.getState()")
            assert console_errors == [], f"Console errors detected: {console_errors}"
            assert page_errors == [], f"Page errors detected: {page_errors}"
            assert http_errors == [], f"HTTP >= 400 responses detected: {http_errors}"
            assert external_requests == [], f"External network requests detected: {external_requests}"
            assert final_state["shaderCompileErrors"] == [], (
                f"WebGL2 shader compile errors: {final_state['shaderCompileErrors']}"
            )

            report["errors"] = {
                "console_errors": 0,
                "page_errors": 0,
                "http_errors": 0,
                "external_requests": 0,
                "shader_compile_errors": 0,
            }
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    return report


class TestBeyondForzaPBR(unittest.TestCase):
    def test_static_offline_and_hygiene(self) -> None:
        res = check_static_offline_and_hygiene()
        self.assertEqual(res["external_url_files"], 0)
        self.assertEqual(res["hardcoded_home_path_files"], 0)
        self.assertEqual(res["presets_declared"], 6)

    @unittest.skipUnless(HAS_PLAYWRIGHT, "Playwright not installed in this Python environment")
    def test_webgl2_beyond_forza_pbr_lab(self) -> None:
        report = run_beyond_forza_verification(capture_beauty=False)
        self.assertEqual(report["errors"]["console_errors"], 0)
        self.assertEqual(report["errors"]["shader_compile_errors"], 0)
        self.assertEqual(len(report["presets"]), 6)
        for key, delta in report["layer_deltas"].items():
            self.assertGreater(delta["changed_pct"], 0.5, f"{key} delta too low: {delta}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify Beyond-Forza 8-Layer PBR Lab in Chromium WebGL2")
    parser.add_argument("--capture-beauty", action="store_true", help="Write 1280x720 beauty still PNG")
    parser.add_argument("--macro-dir", type=Path, default=None, help="Optional dir for 3 macro close-up crops")
    args = parser.parse_args()

    out = run_beyond_forza_verification(capture_beauty=args.capture_beauty, macro_out_dir=args.macro_dir)
    print(json.dumps(out, indent=2))

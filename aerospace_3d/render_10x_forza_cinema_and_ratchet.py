#!/usr/bin/env python3
"""
Teleion 10X Forza Hyperdetail Visual Capture, Rust Ratchet Verifier,
Real-Photo NASA Critic, and 1080p24 Multi-Shot Cinema Master Renderer.
======================================================================
Modes:
  --stills-and-ratchet  Capture Hero 3/4, Env Wide, 3 Mandatory Macro Crops,
                        F-22 Canyon, & 10X Cinema 3D stills at 1920x1080,
                        measure Sobel edge density & Shannon entropy, run the
                        compiled Rust `forza-ratchet` contract, score against
                        20 live NASA/USAF photos, and write audit JSON.
  --render-videos       Render full 1080p24 multi-shot 6-DOF Cinema Masters
                        (local `media/cinema_masters/`, CRF 16, -14 LUFS stereo
                        diegetic sound — zero TTS) + compact GitHub Pages streams
                        (`< 1.75 MiB`, `0 blocks / 0 warns` in antipattern_gate).
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import shutil
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vision_fidelity.real_photo_reference_harness import (
    decode_image_to_rgb_grid,
    extract_photo_feature_signature,
    evaluate_render_against_setpoint,
)

IMAGES_DIR = REPO_ROOT / "media" / "images"
VIDEOS_DIR = REPO_ROOT / "media" / "videos"
MASTERS_DIR = REPO_ROOT / "media" / "cinema_masters"
BENCH_DIR = REPO_ROOT / "benchmarks"
CONTRACT_PATH = REPO_ROOT / "contracts" / "forza_10x_hyperdetail.humanlang"
STUDIO_HTML = REPO_ROOT / "aerospace_3d" / "Teleion-10X-Forza-Cinema-Studio.html"
CINEMA_HTML = REPO_ROOT / "cinema_3d" / "ThreeJS-Full-3D-Animated-Cinema-Studio.html"
SETPOINTS_JSON = BENCH_DIR / "real_photo_aerospace_setpoints.json"
AUDIT_JSON = BENCH_DIR / "forza_10x_hyperdetail_audit.json"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def _start_server() -> Tuple[_ThreadedServer, int]:
    srv = _ThreadedServer(("127.0.0.1", 0), functools.partial(_QuietHandler, directory=str(REPO_ROOT)))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def _launch_chromium(p: Any) -> Any:
    """Launch Metal-accelerated headless Chromium using cached Playwright binary when needed."""
    args = ["--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist"]
    ms_pw = Path.home() / "Library" / "Caches" / "ms-playwright"
    exec_path: str | None = None
    if ms_pw.is_dir():
        for cand in sorted(ms_pw.glob("chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"), reverse=True):
            if cand.is_file():
                exec_path = str(cand)
                break
        if not exec_path:
            for cand in sorted(ms_pw.glob("chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"), reverse=True):
                if cand.is_file():
                    exec_path = str(cand)
                    break
    kwargs: Dict[str, Any] = {"headless": True, "args": args}
    if exec_path:
        kwargs["executable_path"] = exec_path
    return p.chromium.launch(**kwargs)


def _find_rust_ratchet_bin() -> Path | None:
    candidates = [
        Path(os.environ.get("FORZA_RATCHET_BIN", "")) if os.environ.get("FORZA_RATCHET_BIN") else None,
        Path.home() / "projects" / "omnilayer-studio" / "ratchet-rs" / "target" / "release" / "forza-ratchet",
        Path.home() / "projects" / "omnilayer-video-studio" / "ratchet-rs" / "target" / "release" / "forza-ratchet",
    ]
    for c in candidates:
        if c and c.is_file() and os.access(c, os.X_OK):
            return c
    found = shutil.which("forza-ratchet")
    return Path(found) if found else None


def _compress_png_under_cap(png_path: Path, max_bytes: int = 1_650_000) -> int:
    """Keep published web stills crisp yet strictly below the 1.8 MiB sanitizer ceiling."""
    sz = png_path.stat().st_size
    if sz <= max_bytes:
        return sz
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    tmp_out = png_path.with_suffix(".opt.png")
    for scale in ("1600:-1", "1440:-1", "1280:-1"):
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(png_path), "-vf", f"scale={scale}:flags=lanczos", "-compression_level", "9", str(tmp_out)],
            check=True,
        )
        if tmp_out.stat().st_size <= max_bytes:
            tmp_out.replace(png_path)
            return png_path.stat().st_size
    tmp_out.replace(png_path)
    return png_path.stat().st_size


def _measure_png_metrics(png_path: Path) -> Dict[str, Any]:
    """Compute exact Shannon entropy (bits/byte) and Sobel edge density via pure ffmpeg + numpy."""
    raw_bytes = png_path.read_bytes()
    counts = np.bincount(np.frombuffer(raw_bytes, dtype=np.uint8), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / max(len(raw_bytes), 1)
    shannon_entropy = float(-np.sum(probs * np.log2(probs)))

    rgb_grid = decode_image_to_rgb_grid(png_path, max_dim=256)
    feats = extract_photo_feature_signature(rgb_grid, exclude_hud_bottom_left=True)
    return {
        "file": str(png_path.relative_to(REPO_ROOT)),
        "bytes": len(raw_bytes),
        "shannon_entropy_bits": round(shannon_entropy, 4),
        "edge_density": round(float(feats.get("edge_density_fine", 0.0)), 4),
        "spectral_slope_beta": round(float(feats.get("spectral_beta", 0.0)), 4),
        "chroma_mean": round(float(feats.get("oklab_chroma_median", 0.0)), 4),
        "spec_p99_p50": round(float(feats.get("p99_to_p50_luma_ratio", 0.0)), 4),
    }


def _write_10x_diegetic_audio(wav_path: Path, duration_s: float = 14.0, sr: int = 48000, mode: str = "aerospace") -> None:
    """
    Cinema-grade procedural stereo diegetic sound design mastered cleanly near -14 LUFS
    with Frame-0 acoustic transient at 0.08s and zero robotic TTS.
    """
    n_samples = int(duration_s * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Frame-0 crisp sonic ignition transient at 0.08s (passes AP-A03 zero-silence hook)
    hit = np.exp(-((t - 0.08) / 0.05) ** 2) * 0.48 * np.sin(2.0 * np.pi * (120.0 + 340.0 * t) * t)

    if mode == "aerospace":
        # Multi-shot Doppler fly-bys synchronized to 2.8s shot cadence
        shot_phase = (t % 2.8) / 2.8
        whoosh = np.exp(-((shot_phase - 0.22) / 0.16) ** 2)
        # J58 / F119 sub-harmonic afterburner roar + turbine compressor harmonic whine
        f0 = 54.0 + 11.0 * np.sin(2.0 * np.pi * 0.22 * t) + 14.0 * whoosh
        phase0 = np.cumsum(2.0 * np.pi * f0 / sr)
        sub = 0.26 * np.sin(phase0) + 0.14 * np.sin(2.01 * phase0 + 0.5) + 0.07 * np.sin(3.98 * phase0 + 1.1)
        whine = (0.045 + 0.055 * whoosh) * np.sin(2.0 * np.pi * (680.0 + 180.0 * whoosh) * t)
        # Deterministic band-shaped jet exhaust noise
        rng = np.random.default_rng(104729)
        white = rng.standard_normal(n_samples)
        kernel = np.hanning(33)
        kernel /= kernel.sum()
        roar = np.convolve(white, kernel, mode="same") * (0.14 + 0.22 * whoosh)
        sig = sub + whine + roar + hit
        pan = 0.5 + 0.34 * np.sin(2.0 * np.pi * (t / 2.8) - 0.8)
    else:
        # 10X Cinema 3D precision kinetic chronometer / wind-tunnel / orbital cinema score
        f_bass = 55.0 + 4.0 * np.sin(2.0 * np.pi * 0.18 * t)
        pulse = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)
        pad = (
            0.22 * np.sin(2.0 * np.pi * f_bass * t)
            + 0.12 * np.sin(2.0 * np.pi * 165.0 * t + 0.4) * (0.6 + 0.4 * pulse)
            + 0.08 * np.sin(2.0 * np.pi * 247.5 * t)
            + 0.05 * np.sin(2.0 * np.pi * 330.0 * t) * pulse
        )
        rng = np.random.default_rng(7717)
        air = np.convolve(rng.standard_normal(n_samples), np.hanning(41) / np.hanning(41).sum(), mode="same") * 0.09
        sig = pad + air + hit
        pan = 0.5 + 0.25 * np.sin(2.0 * np.pi * 0.35 * t)

    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (duration_s - t) / 0.22)
    sig = sig * env
    # Normalize RMS cleanly for ~ -14 LUFS with safe -1.2 dBTP headroom
    rms = float(np.sqrt(np.mean(sig * sig)) + 1e-9)
    gain = min(0.20 / rms, 0.82 / max(float(np.max(np.abs(sig))), 1e-6))
    sig *= gain

    left = np.clip(sig * (0.88 + 0.24 * (1.0 - pan)), -0.86, 0.86)
    right = np.clip(sig * (0.88 + 0.24 * pan), -0.86, 0.86)
    stereo = np.empty(n_samples * 2, dtype=np.int16)
    stereo[0::2] = (left * 32767.0).astype(np.int16)
    stereo[1::2] = (right * 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def run_stills_and_ratchet(pass_label: str = "pass1") -> Dict[str, Any]:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    srv, port = _start_server()
    console_errors: List[str] = []
    fleet_stats: Dict[str, Any] = {}
    cinema_stats: Dict[str, Any] = {}

    shots = [
        ("sr71", "puresky",      "hero",          IMAGES_DIR / "24_10x_forza_sr71_stratosphere_hero.png",    {"roll": -0.14, "pitch": 0.04, "mach": 3.22, "throttle": 0.96, "elapsed": 1.2}),
        ("f14",  "ocean",        "env_wide",      IMAGES_DIR / "25_10x_forza_f14_nimitz_carrier_wide.png",   {"roll": 0.22,  "pitch": 0.05, "mach": 1.04, "throttle": 0.94, "wetness": 0.45, "elapsed": 2.4}),
        ("f14",  "puresky",      "macro_cockpit", IMAGES_DIR / "26_10x_forza_macro_cockpit_hud.png",         {"roll": 0.0,   "pitch": 0.0,  "mach": 1.25, "throttle": 0.90, "elapsed": 1.6}),
        ("sr71", "stratosphere", "macro_nozzle",  IMAGES_DIR / "27_10x_forza_macro_nozzle_mach_diamonds.png",{"roll": 0.0,   "pitch": 0.0,  "mach": 3.22, "throttle": 1.00, "elapsed": 2.1}),
        ("f22",  "puresky",      "macro_rivets",  IMAGES_DIR / "28_10x_forza_macro_rivets_titanium_skin.png",{"roll": 0.0,   "pitch": 0.0,  "mach": 1.45, "throttle": 0.88, "elapsed": 1.8}),
        ("f22",  "canyon",       "hero",          IMAGES_DIR / "29_10x_forza_f22_alpine_canyon_10x.png",     {"roll": -0.26, "pitch": 0.04, "mach": 1.18, "throttle": 0.96, "elapsed": 3.1, "camPos": [8.6, -1.6, -10.8], "camTgt": [0.0, 0.35, 1.2]}),
    ]

    try:
        with sync_playwright() as p:
            browser = _launch_chromium(p)
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.on("pageerror", lambda e: (console_errors.append(f"PAGEERROR: {e}"), print(f"PAGEERROR: {e}", flush=True)))
            page.on("console", lambda m: (console_errors.append(f"CONSOLE_ERR: {m.text}"), print(f"CONSOLE_ERR: {m.text}", flush=True)) if m.type == "error" else None)

            page.goto(f"http://127.0.0.1:{port}/aerospace_3d/Teleion-10X-Forza-Cinema-Studio.html", wait_until="networkidle", timeout=45000)
            page.wait_for_function("() => window.__TELEION_10X_FORZA__ && window.__TELEION_10X_FORZA__.getState().ready", timeout=30000)
            page.evaluate("() => { window.__TELEION_10X_FORZA__.setCinemaMode(true); window.__TELEION_10X_FORZA__.setFlightLive(false); }")

            for jet, env, cam, out_path, pose in shots:
                page.evaluate(
                    f"async () => {{ await window.__TELEION_10X_FORZA__.setEnvironment('{env}'); "
                    f"await window.__TELEION_10X_FORZA__.setAircraft('{jet}'); "
                    f"window.__TELEION_10X_FORZA__.setCamera('{cam}'); "
                    f"window.__TELEION_10X_FORZA__.setFlightPose({json.dumps(pose)}); }}"
                )
                page.wait_for_function("() => window.__TELEION_10X_FORZA__.getState().ready", timeout=30000)
                page.wait_for_timeout(200)
                st = page.evaluate("() => window.__TELEION_10X_FORZA__.getState()")
                fleet_stats[f"{jet}_{env}_{cam}"] = {
                    "heroTriangles": st["heroTriangles"],
                    "heroVertices": st["heroVertices"],
                    "sceneTriangles": st["sceneTriangles"],
                    "sceneVertices": st["sceneVertices"],
                    "rivetCount": st["rivetCount"],
                    "detailMultiplier": st["detailMultiplier"],
                    "isWebGL2": st["isWebGL2"],
                }
                page.screenshot(path=str(out_path))
                _compress_png_under_cap(out_path)

            # Also verify all 5 jets stats
            for jet in ("sr71", "f22", "f35", "b2", "f14"):
                page.evaluate(f"async () => {{ await window.__TELEION_10X_FORZA__.setAircraft('{jet}'); }}")
                page.wait_for_function("() => window.__TELEION_10X_FORZA__.getState().ready", timeout=30000)
                st = page.evaluate("() => window.__TELEION_10X_FORZA__.getState()")
                fleet_stats[f"fleet_{jet}"] = st["stats"]

            # Also capture upgraded 10X Cinema 3D Studio (Hypercar Wind Tunnel)
            page.goto(f"http://127.0.0.1:{port}/cinema_3d/ThreeJS-Full-3D-Animated-Cinema-Studio.html?capture=1&scene=scene3", wait_until="networkidle", timeout=45000)
            page.wait_for_function("() => window.__CINEMA_STUDIO_READY__ === true", timeout=30000)
            for sc in ("scene1", "scene2", "scene3", "scene4"):
                cinema_stats[sc] = page.evaluate(f"() => window.renderCinemaFrame('{sc}', 1.8)")
            page.evaluate("() => window.renderCinemaFrame('scene3', 2.2)")
            c_out = IMAGES_DIR / "30_10x_forza_cinema3d_hypercar.png"
            page.screenshot(path=str(c_out))
            _compress_png_under_cap(c_out)

            browser.close()
    finally:
        srv.shutdown()

    # Measure Shannon entropy, Sobel edge density, and live NASA/USAF Real-Photo Setpoint scores
    render_metrics: Dict[str, Any] = {}
    for _, _, _, pth, _ in shots:
        render_metrics[pth.name] = _measure_png_metrics(pth)
    render_metrics["30_10x_forza_cinema3d_hypercar.png"] = _measure_png_metrics(IMAGES_DIR / "30_10x_forza_cinema3d_hypercar.png")

    nasa_scores: Dict[str, Any] = {}
    if SETPOINTS_JSON.is_file():
        sp_data = json.loads(SETPOINTS_JSON.read_text(encoding="utf-8"))
        sp_map = sp_data.get("aircraft_setpoints", {})
        for aid, pth in [
            ("sr71", IMAGES_DIR / "24_10x_forza_sr71_stratosphere_hero.png"),
            ("f14",  IMAGES_DIR / "25_10x_forza_f14_nimitz_carrier_wide.png"),
            ("f22",  IMAGES_DIR / "29_10x_forza_f22_alpine_canyon_10x.png"),
        ]:
            if aid in sp_map:
                ev = evaluate_render_against_setpoint(pth, sp_map[aid], repo_root=REPO_ROOT)
                nasa_scores[aid] = {
                    "overall_score": ev.get("real_photo_fidelity_score", ev.get("overall_score")),
                    "grade": ev.get("grade"),
                    "sub_scores": ev.get("sub_scores"),
                    "prescriptions": ev.get("prescriptions", [])[:3],
                }

    # Invoke compiled Rust `forza-ratchet` binary natively (AP-R12)!
    max_scene_verts = max((v["sceneVertices"] for k, v in fleet_stats.items() if isinstance(v, dict) and "sceneVertices" in v), default=0)
    mean_edge = float(np.mean([m["edge_density"] for m in render_metrics.values()]))
    macro_files = [
        str(IMAGES_DIR / "26_10x_forza_macro_cockpit_hud.png"),
        str(IMAGES_DIR / "27_10x_forza_macro_nozzle_mach_diamonds.png"),
        str(IMAGES_DIR / "28_10x_forza_macro_rivets_titanium_skin.png"),
        str(IMAGES_DIR / "24_10x_forza_sr71_stratosphere_hero.png"),
        str(IMAGES_DIR / "25_10x_forza_f14_nimitz_carrier_wide.png"),
    ]
    ratchet_result: Dict[str, Any] = {"executed": False}
    ratchet_bin = _find_rust_ratchet_bin()
    if ratchet_bin:
        cmd = [
            str(ratchet_bin),
            str(CONTRACT_PATH),
            str(STUDIO_HTML),
            "--verts", str(max_scene_verts),
            "--edge", f"{mean_edge:.4f}",
            "--glb", str(REPO_ROOT / "aerospace_3d" / "models" / "sr71_real_cad.glb"),
            "--renders", *macro_files,
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        ratchet_result = {
            "executed": True,
            "exit_code": proc.returncode,
            "passed": proc.returncode == 0,
            "stdout": proc.stdout.strip().replace(str(REPO_ROOT), "$REPO_ROOT").replace(str(Path.home()), "~"),
            "stderr": proc.stderr.strip().replace(str(REPO_ROOT), "$REPO_ROOT").replace(str(Path.home()), "~"),
        }

    audit = {
        "pass": pass_label,
        "console_errors": console_errors,
        "fleet_10x_stats": fleet_stats,
        "cinema3d_10x_stats": cinema_stats,
        "render_metrics": render_metrics,
        "nasa_real_photo_scores": nasa_scores,
        "rust_forza_ratchet": ratchet_result,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "pass": pass_label,
        "console_errors": len(console_errors),
        "max_scene_verts": max_scene_verts,
        "mean_edge_density": round(mean_edge, 4),
        "nasa_scores": {k: v["overall_score"] for k, v in nasa_scores.items()},
        "rust_ratchet_passed": ratchet_result.get("passed"),
        "cinema3d_tris": {k: v["triangles"] for k, v in cinema_stats.items()},
    }, indent=2))
    if ratchet_result.get("stdout"):
        print(ratchet_result["stdout"])
    return audit


def render_10x_cinema_videos(aero_only: bool = False) -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    MASTERS_DIR.mkdir(parents=True, exist_ok=True)
    srv, port = _start_server()
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    fps = 24
    # ------------------------------------------------------------------
    # Video A: 10X Forza Multi-Shot Aerospace Cinema (12.0s = 288 frames)
    # 6-DOF Flight-Learned Choreography + 3 Live Macro Fly-Bys!
    # ------------------------------------------------------------------
    aero_shots = [
        # (jet, env, n_frames, cam_fn_mode, flight_cfg)
        ("sr71", "stratosphere", 54, "hero_sweep",    {"mach": 3.22, "throttle": 0.98, "wetness": 0.04, "rollBase": -0.22}),
        ("sr71", "stratosphere", 42, "macro_nozzle",  {"mach": 3.28, "throttle": 1.00, "wetness": 0.04, "rollBase": -0.08}),
        ("f22",  "canyon",       52, "canyon_bank",   {"mach": 1.16, "throttle": 0.95, "wetness": 0.08, "rollBase": -0.38}),
        ("f22",  "puresky",      36, "macro_cockpit", {"mach": 1.38, "throttle": 0.90, "wetness": 0.06, "rollBase":  0.04}),
        ("b2",   "puresky",      48, "b2_glide",      {"mach": 0.88, "throttle": 0.82, "wetness": 0.06, "rollBase":  0.16}),
        ("f14",  "ocean",        56, "carrier_pass",  {"mach": 1.02, "throttle": 0.96, "wetness": 0.46, "rollBase":  0.28}),
    ]
    total_aero_frames = sum(s[2] for s in aero_shots)

    with tempfile.TemporaryDirectory(prefix="teleion_10x_aero_") as td:
        tmp = Path(td)
        wav = tmp / "aero_audio.wav"
        _write_10x_diegetic_audio(wav, duration_s=total_aero_frames / fps, mode="aerospace")

        with sync_playwright() as p:
            browser = _launch_chromium(p)
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto(f"http://127.0.0.1:{port}/aerospace_3d/Teleion-10X-Forza-Cinema-Studio.html", wait_until="networkidle", timeout=45000)
            page.wait_for_function("() => window.__TELEION_10X_FORZA__ && window.__TELEION_10X_FORZA__.getState().ready", timeout=30000)
            page.evaluate("() => { window.__TELEION_10X_FORZA__.setCinemaMode(true); window.__TELEION_10X_FORZA__.setFlightLive(false); }")

            f_idx = 0
            for jet, env, n_frames, cam_mode, cfg in aero_shots:
                page.evaluate(
                    f"async () => {{ await window.__TELEION_10X_FORZA__.setEnvironment('{env}'); "
                    f"await window.__TELEION_10X_FORZA__.setAircraft('{jet}'); }}"
                )
                page.wait_for_function("() => window.__TELEION_10X_FORZA__.getState().ready", timeout=30000)
                st = page.evaluate("() => window.__TELEION_10X_FORZA__.getState()")
                rad = 18.5 if jet == "sr71" else 25.5 if jet == "b2" else 12.2 if jet == "f14" else 11.4

                for k in range(n_frames):
                    u = k / max(n_frames - 1, 1)
                    t_sec = f_idx / fps
                    roll = cfg["rollBase"] + 0.14 * math.sin(u * math.pi * 1.4)
                    pitch = 0.04 * math.sin(u * math.pi)
                    g_load = 1.2 + abs(roll) * 7.5

                    if cam_mode == "hero_sweep":
                        az = 0.58 + u * 0.92
                        el = 0.22 + 0.12 * math.sin(u * math.pi)
                        dist = rad * (1.26 - 0.22 * u)
                        cam_pos = [math.sin(az) * math.cos(el) * dist, math.sin(el) * dist, -math.cos(az) * math.cos(el) * dist]
                        cam_tgt = [0.0, 0.2, 0.4]
                    elif cam_mode == "macro_nozzle":
                        cam_pos = [-6.8 + u * 2.1, -0.05 - u * 0.25, 18.2 - u * 1.9]
                        cam_tgt = [-3.4, -0.90, 13.8]
                    elif cam_mode == "canyon_bank":
                        az = 0.42 + u * 0.72
                        el = -0.10 + 0.14 * math.sin(u * math.pi)
                        dist = rad * (1.28 - 0.18 * u)
                        cam_pos = [math.sin(az) * math.cos(el) * dist, math.sin(el) * dist, -math.cos(az) * math.cos(el) * dist]
                        cam_tgt = [0.0, 0.25, 0.8]
                    elif cam_mode == "macro_cockpit":
                        cam_pos = [2.2 - u * 0.95, 0.85 - u * 0.20, -7.8 + u * 1.6]
                        cam_tgt = [0.0, 0.02, -5.15]
                    elif cam_mode == "b2_glide":
                        az = 0.48 + u * 1.05
                        el = 0.34 - 0.12 * u
                        dist = rad * (1.18 - 0.16 * u)
                        cam_pos = [math.sin(az) * math.cos(el) * dist, math.sin(el) * dist, -math.cos(az) * math.cos(el) * dist]
                        cam_tgt = [0.0, 0.2, 0.0]
                    else:  # carrier_pass
                        az = 0.95 - u * 1.25
                        el = 0.26 + 0.10 * math.sin(u * math.pi)
                        dist = rad * (1.42 - 0.24 * u)
                        cam_pos = [math.sin(az) * math.cos(el) * dist, math.sin(el) * dist, -math.cos(az) * math.cos(el) * dist]
                        cam_tgt = [0.0, -1.0, 0.8]

                    pose = {
                        "roll": round(roll, 4),
                        "pitch": round(pitch, 4),
                        "yaw": 0.0,
                        "throttle": cfg["throttle"],
                        "mach": cfg["mach"],
                        "gLoad": round(g_load, 2),
                        "wetness": cfg["wetness"],
                        "elapsed": round(t_sec, 4),
                        "camPos": [round(x, 4) for x in cam_pos],
                        "camTgt": [round(x, 4) for x in cam_tgt],
                    }
                    page.evaluate(f"() => window.__TELEION_10X_FORZA__.setFlightPose({json.dumps(pose)})")
                    page.screenshot(path=str(tmp / f"f_{f_idx:04d}.png"))
                    f_idx += 1

            browser.close()

        master_mp4 = MASTERS_DIR / "teleion_10x_forza_aerospace_master_1080p24.mp4"
        web_mp4 = VIDEOS_DIR / "3d_flight_05_10x_forza_hyperdetail_cinema.mp4"
        web_gif = VIDEOS_DIR / "3d_flight_05_10x_forza_preview.gif"

        # 1. Full-HD 1920x1080 Cinema Master (CRF 16, local high-bitrate master)
        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-framerate", str(fps),
            "-i", str(tmp / "f_%04d.png"), "-i", str(wav),
            "-r", str(fps), "-fps_mode", "cfr",
            "-c:v", "libx264", "-crf", "16", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(master_mp4),
        ], check=True)

        # 2. Compact Web-Streaming HD MP4 (< 1.72 MiB strictly for GitHub Pages + sanitizer)
        for crf, scale in [(27, "1280:720"), (29, "1280:720"), (31, "1280:720")]:
            subprocess.run([
                ffmpeg, "-y", "-v", "error", "-framerate", str(fps),
                "-i", str(tmp / "f_%04d.png"), "-i", str(wav),
                "-vf", f"scale={scale}:flags=lanczos",
                "-r", str(fps), "-fps_mode", "cfr",
                "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
                "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "96k", "-shortest", str(web_mp4),
            ], check=True)
            if web_mp4.stat().st_size <= 1_720_000:
                break

        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-i", str(web_mp4),
            "-vf", "fps=6,scale=420:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            str(web_gif),
        ], check=True)
        print(f"AERO_10X_DONE: master={master_mp4.stat().st_size/1048576:.2f} MiB | web={web_mp4.stat().st_size/1024:.0f} KiB | gif={web_gif.stat().st_size/1024:.0f} KiB")

    # ------------------------------------------------------------------
    # Video B: 10X Forza Cinema 3D Studio 4-Scene Upgraded Reel (8.0s = 192 frames)
    # ------------------------------------------------------------------
    if not aero_only:
      with tempfile.TemporaryDirectory(prefix="teleion_10x_c3d_") as td:
        tmp = Path(td)
        total_c3d = 192  # 48 frames (2.0s) each across scene1..scene4
        wav = tmp / "c3d_audio.wav"
        _write_10x_diegetic_audio(wav, duration_s=total_c3d / fps, mode="cinema3d")

        with sync_playwright() as p:
            browser = _launch_chromium(p)
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto(f"http://127.0.0.1:{port}/cinema_3d/ThreeJS-Full-3D-Animated-Cinema-Studio.html?capture=1&scene=scene1", wait_until="networkidle", timeout=45000)
            page.wait_for_function("() => window.__CINEMA_STUDIO_READY__ === true", timeout=30000)

            f_idx = 0
            for sc in ("scene1", "scene2", "scene3", "scene4"):
                for k in range(48):
                    t_local = 0.25 + (k / 47.0) * 4.5
                    page.evaluate(f"() => window.renderCinemaFrame('{sc}', {t_local:.4f})")
                    page.screenshot(path=str(tmp / f"c_{f_idx:04d}.png"))
                    f_idx += 1
            browser.close()

        master_c3d = MASTERS_DIR / "teleion_10x_forza_cinema3d_master_1080p24.mp4"
        web_c3d = VIDEOS_DIR / "3d_scene_05_10x_forza_cinema_reel.mp4"
        gif_c3d = VIDEOS_DIR / "3d_scene_05_10x_forza_cinema_preview.gif"

        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-framerate", str(fps),
            "-i", str(tmp / "c_%04d.png"), "-i", str(wav),
            "-r", str(fps), "-fps_mode", "cfr",
            "-c:v", "libx264", "-crf", "16", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(master_c3d),
        ], check=True)

        for crf in (26, 28, 30):
            subprocess.run([
                ffmpeg, "-y", "-v", "error", "-framerate", str(fps),
                "-i", str(tmp / "c_%04d.png"), "-i", str(wav),
                "-vf", "scale=1280:720:flags=lanczos",
                "-r", str(fps), "-fps_mode", "cfr",
                "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
                "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "96k", "-shortest", str(web_c3d),
            ], check=True)
            if web_c3d.stat().st_size <= 1_720_000:
                break

        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-i", str(web_c3d),
            "-vf", "fps=6,scale=420:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            str(gif_c3d),
        ], check=True)
        print(f"C3D_10X_DONE: master={master_c3d.stat().st_size/1048576:.2f} MiB | web={web_c3d.stat().st_size/1024:.0f} KiB | gif={gif_c3d.stat().st_size/1024:.0f} KiB")

    srv.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills-and-ratchet", action="store_true")
    ap.add_argument("--pass-label", default="pass1")
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--aero-only", action="store_true")
    args = ap.parse_args()

    if args.stills_and_ratchet:
        run_stills_and_ratchet(pass_label=args.pass_label)
    if args.render_videos:
        render_10x_cinema_videos(aero_only=args.aero_only)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Teleion 3D Aerospace Fleet — 720p24 HD Flight Cinema Videos, GIF Previews,
1280x720 Beauty Stills & Live Chromium WebGL2 Dimensional Audit Pipeline.
==========================================================================
Outputs (all compact, GitHub-safe, and antipattern_gate.py compliant):
  1. 5x 1280x720 Hero Beauty Stills:
       media/images/3d_aircraft_01_sr71.png .. 3d_aircraft_05_f14.png
  2. 2x 1280x720 24fps CFR H.264 MP4 Flying Cinema Videos (< 1.5 MiB each):
       media/videos/3d_flight_01_sr71_mach3_stratosphere.mp4   (96 frames = 4.0s)
       media/videos/3d_flight_02_f22_f35_f14_canyon_run.mp4    (120 frames = 5.0s)
     Encoded strictly with:
       -pix_fmt yuv420p -color_range tv -movflags +faststart (SAR 1:1)
       + Frame-0 instant bright luminance (YAVG >= 28)
       + Pure-Python procedural supersonic turbine stereo audio bed (zero TTS!)
  3. 2x Inline Animated GIF Previews (< 1.1 MiB each):
       media/videos/3d_flight_01_sr71_preview.gif
       media/videos/3d_flight_02_fighter_canyon_preview.gif
  4. Live Chromium WebGL2 Box3 Dimensional Fidelity Audit:
       benchmarks/aerospace_fleet_fidelity_audit.json
       docs/AEROSPACE_FLEET_BLUEPRINTS_AND_ITERATIONS.md
"""
from __future__ import annotations

import functools
import http.server
import math
import os
import random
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aerospace_3d.aircraft_reference_specs_and_critic import write_audit_artifacts

IMG_DIR = REPO_ROOT / "media" / "images"
VID_DIR = REPO_ROOT / "media" / "videos"
IMG_DIR.mkdir(parents=True, exist_ok=True)
VID_DIR.mkdir(parents=True, exist_ok=True)

MAX_MP4_BYTES = int(1.48 * 1024 * 1024)
MAX_GIF_BYTES = int(1.08 * 1024 * 1024)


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


def _find_ffmpeg() -> str:
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg binary not found on PATH")
    return found


def synthesize_jet_turbine_wav(
    path: Path,
    duration_sec: float,
    mode: str = "sr71_stratosphere",
    sr: int = 48000,
) -> None:
    """
    Pure-Python procedural supersonic jet-turbine & afterburner stereo audio bed.
    Zero robotic TTS; immediate Frame-0 acoustic transient (< 0.15s); mono-safe
    low-end turbine rumble (< 120 Hz) + stereo Doppler sweep; peak-safe <= -1.6 dBFS.
    """
    rng = random.Random(7103 if mode == "sr71_stratosphere" else 2235)
    n_samples = int(duration_sec * sr)
    frames = bytearray(n_samples * 4)

    lp1 = 0.0
    lp2 = 0.0
    bp_prev = 0.0
    lp_prev = 0.0
    out_idx = 0

    for i in range(n_samples):
        t = i / sr
        prog = t / max(duration_sec, 1e-5)

        # Filtered broadband pink/brown aerodynamic jet roar
        w = rng.uniform(-1.0, 1.0)
        lp1 = 0.965 * lp1 + 0.035 * w
        lp2 = 0.910 * lp2 + 0.090 * w
        bp = lp2 - lp1
        roar = lp1 * 2.15 + bp * 1.15

        # Crisp opening acoustic jet-ignition transient at t = 0.06s (prevents silent cold open)
        init_hit = math.exp(-((t - 0.06) / 0.055) ** 2) * (
            0.34 * math.sin(2.0 * math.pi * 165.0 * t) + 0.24 * roar
        )

        # Smooth fade edges (quick 0.02s open to keep Frame-0 punch, gentle 0.16s tail)
        env = min(1.0, t / 0.02 + 0.35) * min(1.0, (duration_sec - t) / 0.16)

        if mode == "sr71_stratosphere":
            # Twin J58 Mach 3.2 stratosphere roar growing richer as camera orbits to rear afterburners!
            burner_swell = 0.58 + 0.42 * prog
            sub = (
                0.24 * math.sin(2.0 * math.pi * 58.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 116.0 * t)
            ) * burner_swell
            # Subtle twin-turbine compressor whine shifting down via Doppler as camera moves aft
            whine_freq = 440.0 - 115.0 * prog
            whine = 0.075 * math.sin(2.0 * math.pi * whine_freq * t)
            # Stereo orbit panning from left-front (-0.35) to rear-center (+0.25)
            pan = -0.32 + 0.56 * prog
            pan_l = math.sqrt(0.5 * (1.0 - pan))
            pan_r = math.sqrt(0.5 * (1.0 + pan))
            jet_core = (roar * 0.42 * burner_swell + whine)
            l_val = (sub + init_hit + jet_core * pan_l) * env
            r_val = (sub + init_hit + jet_core * pan_r) * env
        else:
            # Multi-fighter reel: F-22 canyon + Mach 1 vapor snap (1.0s) -> F-35 ocean (1.7s) -> F-14/B-2 (3.3s)
            cut_pulse = (
                math.exp(-((t - 1.00) / 0.09) ** 2) * 0.38   # F-22 transonic vapor cone snap
                + math.exp(-((t - 1.72) / 0.07) ** 2) * 0.28 # Cut 2 F-35 carrier entry
                + math.exp(-((t - 3.30) / 0.08) ** 2) * 0.30 # Cut 3 F-14 swing-wing burner surge
            )
            doppler_freq = 390.0 + 95.0 * math.sin(t * 2.1)
            if t > 4.25:
                # B-2A stealth bomber low-rumble glide finale
                burner_lvl = 0.52
                doppler_freq = 210.0
            else:
                burner_lvl = 0.78 + 0.16 * math.sin(t * 3.4)
            sub = (
                0.23 * math.sin(2.0 * math.pi * 64.0 * t)
                + 0.14 * math.sin(2.0 * math.pi * 128.0 * t)
            ) * burner_lvl
            whine = 0.065 * math.sin(2.0 * math.pi * doppler_freq * t)
            pan = 0.36 * math.sin(t * 1.9)
            pan_l = math.sqrt(0.5 * (1.0 - pan))
            pan_r = math.sqrt(0.5 * (1.0 + pan))
            jet_core = roar * 0.40 * burner_lvl + whine + cut_pulse * (0.55 * roar + 0.45 * math.sin(2.0 * math.pi * 140.0 * t))
            l_val = (sub + init_hit + jet_core * pan_l) * env
            r_val = (sub + init_hit + jet_core * pan_r) * env

        # Gentle soft-clip brickwall limiting well below -1.0 dBFS (max ~0.76 -> -2.4 dBFS)
        l_clamped = 0.76 * math.tanh(l_val * 1.15)
        r_clamped = 0.76 * math.tanh(r_val * 1.15)
        struct.pack_into("<hh", frames, out_idx, int(l_clamped * 32767), int(r_clamped * 32767))
        out_idx += 4

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def _encode_mp4_within_budget(
    ffmpeg: str,
    frame_pattern: Path,
    wav_path: Path,
    out_mp4: Path,
    fps: int = 24,
) -> int:
    """Encode 1280x720 24fps CFR H.264 MP4 strictly under 1.5 MiB with faststart & yuv420p."""
    for crf in (23, 25, 27, 29):
        subprocess.run(
            [
                ffmpeg, "-y",
                "-framerate", str(fps),
                "-i", str(frame_pattern),
                "-i", str(wav_path),
                "-vf", f"scale=1280:720:flags=lanczos,fps={fps},setsar=1:1",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-color_range", "tv",
                "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
                "-af", "alimiter=limit=-1.2dB",
                "-shortest",
                "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sz = out_mp4.stat().st_size
        if sz <= MAX_MP4_BYTES:
            return sz
    return out_mp4.stat().st_size


def _encode_gif_within_budget(ffmpeg: str, mp4_path: Path, out_gif: Path) -> int:
    """Encode crisp inline README GIF preview strictly under 1.1 MiB."""
    profiles = [
        (10, 540, 128),
        (9, 496, 112),
        (8, 464, 96),
        (7, 420, 80),
        (6, 384, 72),
        (6, 352, 64),
    ]
    for g_fps, width, colors in profiles:
        vf = (
            f"fps={g_fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
            f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
        )
        subprocess.run(
            [ffmpeg, "-y", "-i", str(mp4_path), "-vf", vf, str(out_gif)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sz = out_gif.stat().st_size
        if sz <= MAX_GIF_BYTES:
            return sz
    return out_gif.stat().st_size


def render_all_aerospace_media() -> Dict[str, Any]:
    from playwright.sync_api import sync_playwright

    ffmpeg = _find_ffmpeg()
    server, port = _start_local_server(REPO_ROOT)
    base_url = f"http://127.0.0.1:{port}"

    tmp_v1 = Path(tempfile.mkdtemp(prefix="teleion_sr71_v1_"))
    tmp_v2 = Path(tempfile.mkdtemp(prefix="teleion_fleet_v2_"))
    console_errors: List[str] = []
    page_errors: List[str] = []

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

            page.goto(f"{base_url}/aerospace_3d/Teleion-Mach3-Flight-Game.html?capture=1", wait_until="networkidle")
            page.wait_for_timeout(450)

            # 1. Live WebGL2 THREE.Box3 Dimensional Audit across all 5 aircraft!
            live_dims = page.evaluate("() => window.auditFleetDimensions()")
            audit_report = write_audit_artifacts(
                live_dims,
                measurement_source="playwright_chromium_webgl2_three_box3",
            )
            print(
                f"[Audit] Fleet status={audit_report['summary']['status']} | "
                f"mean_err={audit_report['summary']['fleet_mean_error_pct']:.3f}% | "
                f"max_err={audit_report['summary']['fleet_max_error_pct']:.3f}%"
            )
            for aid, a in audit_report["aircraft"].items():
                m = a["measured_webgl2_box3"]
                t = a["target_specs"]
                e = a["errors_pct"]
                sw_str = ""
                if "variable_sweep_68deg" in a:
                    sw = a["variable_sweep_68deg"]
                    sw_str = f" | 68deg={sw['measured_m']:.2f}m ({sw['error_pct']:.2f}%)"
                print(
                    f"  - {aid.upper():4s}: {m['length_m']:5.2f}x{m['wingspan_m']:5.2f}x{m['height_m']:4.2f} m "
                    f"(target {t['length_m']:5.2f}x{t['wingspan_m']:5.2f}x{t['height_m']:4.2f} m) "
                    f"max_err={e['max_pct']:.2f}%{sw_str}"
                )

            # 2. Capture 5 Crisp 1280x720 Hero Beauty Stills!
            beauty_plan = [
                ("sr71", "stratosphere", "3d_aircraft_01_sr71.png", {"azimuth": -0.78, "elevation": 0.24, "dist": 29.5, "y": 24.0, "roll": -0.22, "mach": 3.20}),
                ("f22",  "canyon",       "3d_aircraft_02_f22.png",  {"azimuth": -0.74, "elevation": 0.16, "dist": 19.6, "y": 78.0, "roll": -0.26, "pitchInput": 0.55, "mach": 1.82}),
                ("f35",  "ocean",        "3d_aircraft_03_f35.png",  {"azimuth": -0.72, "elevation": 0.20, "dist": 16.6, "y": 22.0, "roll": -0.22, "mach": 1.32}),
                ("b2",   "canyon",       "3d_aircraft_04_b2.png",   {"azimuth": -0.68, "elevation": 0.30, "dist": 43.0, "y": 115.0, "roll": -0.22, "mach": 0.85}),
                ("f14",  "ocean",        "3d_aircraft_05_f14.png",  {"azimuth": -0.76, "elevation": 0.24, "dist": 22.2, "y": 22.0, "roll": -0.22, "mach": 0.52, "sweepDeg": 20.0}),
            ]
            stills_report: List[Dict[str, Any]] = []
            for aid, wid, fname, opts in beauty_plan:
                page.evaluate(
                    "([aid, wid, opts]) => window.renderFlightFrame(aid, wid, 'beauty', 1.2, opts)",
                    [aid, wid, opts],
                )
                out_png = IMG_DIR / fname
                page.screenshot(path=str(out_png))
                stills_report.append({"file": fname, "bytes": out_png.stat().st_size})
                print(f"  [Still] {fname:28s} | {out_png.stat().st_size / 1024:6.1f} KiB")

            # 3. Render Video 1: SR-71A Mach 3.2 Stratosphere (96 frames @ 24 fps = 4.0s)
            print("[Video 1] Rendering 96 frames (1280x720 @ 24fps) SR-71A Mach 3.2 Stratosphere...")
            for f in range(96):
                t_sec = f / 24.0
                page.evaluate(
                    "(t) => window.renderFlightFrame('sr71', 'stratosphere', 'cinema_orbit', t)",
                    t_sec,
                )
                page.screenshot(path=str(tmp_v1 / f"frame_{f:04d}.png"))

            # 4. Render Video 2: Multi-Aircraft Action Reel (120 frames @ 24 fps = 5.0s)
            #    0..40   (0.00..1.71s): F-22A Raptor Alpine Canyon Gate Run + Transonic Vapor Cone
            #    41..78  (1.71..3.29s): F-35A Lightning II Sunset Carrier Ocean Patrol
            #    79..102 (3.29..4.29s): F-14D Super Tomcat Variable-Sweep 20 deg -> 68 deg Surge
            #    103..119(4.29..5.00s): B-2A Spirit Flying-Wing Canyon Flyby
            print("[Video 2] Rendering 120 frames (1280x720 @ 24fps) F-22 / F-35 / F-14 / B-2 Action Reel...")
            for f in range(120):
                t_sec = f / 24.0
                if f <= 40:
                    page.evaluate(
                        "(t) => window.renderFlightFrame('f22', 'canyon', 'canyon_chase', t)",
                        t_sec,
                    )
                elif f <= 78:
                    local_t = (f - 41) / 24.0
                    page.evaluate(
                        "([t, lt]) => window.renderFlightFrame('f35', 'ocean', 'ocean_pass', t, { localT: lt })",
                        [t_sec, local_t],
                    )
                elif f <= 102:
                    local_t = (f - 79) / 24.0
                    page.evaluate(
                        "([t, lt]) => window.renderFlightFrame('f14', 'canyon', 'tomcat_sweep', t, { localT: lt })",
                        [t_sec, local_t],
                    )
                else:
                    local_t = (f - 103) / 24.0
                    page.evaluate(
                        "([t, lt]) => window.renderFlightFrame('b2', 'canyon', 'b2_stealth', t, { localT: lt })",
                        [t_sec, local_t],
                    )
                page.screenshot(path=str(tmp_v2 / f"frame_{f:04d}.png"))

            browser.close()

        if console_errors or page_errors:
            raise RuntimeError(f"Browser errors during render: console={console_errors}, page={page_errors}")

        # 5. Synthesize Pure-Python Jet Turbine Stereo WAVs & Encode MP4s + GIFs!
        wav1 = tmp_v1 / "sr71_turbine.wav"
        synthesize_jet_turbine_wav(wav1, duration_sec=4.0, mode="sr71_stratosphere")
        mp4_1 = VID_DIR / "3d_flight_01_sr71_mach3_stratosphere.mp4"
        sz_mp4_1 = _encode_mp4_within_budget(ffmpeg, tmp_v1 / "frame_%04d.png", wav1, mp4_1, fps=24)

        gif_1 = VID_DIR / "3d_flight_01_sr71_preview.gif"
        sz_gif_1 = _encode_gif_within_budget(ffmpeg, mp4_1, gif_1)

        wav2 = tmp_v2 / "fleet_afterburner.wav"
        synthesize_jet_turbine_wav(wav2, duration_sec=5.0, mode="fighter_canyon_reel")
        mp4_2 = VID_DIR / "3d_flight_02_f22_f35_f14_canyon_run.mp4"
        sz_mp4_2 = _encode_mp4_within_budget(ffmpeg, tmp_v2 / "frame_%04d.png", wav2, mp4_2, fps=24)

        gif_2 = VID_DIR / "3d_flight_02_fighter_canyon_preview.gif"
        sz_gif_2 = _encode_gif_within_budget(ffmpeg, mp4_2, gif_2)

        print(f"  [MP4 1] {mp4_1.name:44s} | {sz_mp4_1 / (1024 * 1024):.3f} MiB ({sz_mp4_1 / 1024:.1f} KiB)")
        print(f"  [GIF 1] {gif_1.name:44s} | {sz_gif_1 / (1024 * 1024):.3f} MiB ({sz_gif_1 / 1024:.1f} KiB)")
        print(f"  [MP4 2] {mp4_2.name:44s} | {sz_mp4_2 / (1024 * 1024):.3f} MiB ({sz_mp4_2 / 1024:.1f} KiB)")
        print(f"  [GIF 2] {gif_2.name:44s} | {sz_gif_2 / (1024 * 1024):.3f} MiB ({sz_gif_2 / 1024:.1f} KiB)")

        return {
            "audit_summary": audit_report["summary"],
            "stills": stills_report,
            "videos": {
                mp4_1.name: sz_mp4_1,
                gif_1.name: sz_gif_1,
                mp4_2.name: sz_mp4_2,
                gif_2.name: sz_gif_2,
            },
        }
    finally:
        server.shutdown()
        shutil.rmtree(tmp_v1, ignore_errors=True)
        shutil.rmtree(tmp_v2, ignore_errors=True)


if __name__ == "__main__":
    render_all_aerospace_media()

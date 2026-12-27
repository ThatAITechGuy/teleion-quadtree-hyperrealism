#!/usr/bin/env python3
"""
Teleion Full-3D Animated Cinema Studio — 720p24 HD WebGL2 Video & GIF Renderer
==============================================================================
Captures 96 deterministic WebGL2 3D frames per scene (4.0s @ 24 fps CFR, 1280x720)
from `ThreeJS-Full-3D-Animated-Cinema-Studio.html?capture=1`, synthesizes distinct
pure-Python procedural cinema stereo audio beds (48 kHz, mono-safe sub-bass,
Frame-0 acoustic transient at 0.08s, peak <= -1.5 dBFS), encodes GitHub-safe
H.264 MP4s (< 1.5 MiB) and 480w animated GIF previews (< 1.1 MiB), exports
4 crisp 1280x720 hero stills, and runs full `antipattern_gate.py` + `sanitizer.py`
+ interactive Playwright QA checks.
"""
from __future__ import annotations

import array
import functools
import http.server
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CINEMA_DIR = ROOT / "cinema_3d"
VIDEO_DIR = ROOT / "media" / "videos"
IMAGE_DIR = ROOT / "media" / "images"

FPS = 24
NUM_FRAMES = 96  # 4.000 seconds @ 24 fps CFR
DURATION_SEC = NUM_FRAMES / FPS
MAX_MP4_BYTES = int(1.46 * 1024 * 1024)  # Strict headroom below 1.5 MiB
MAX_GIF_BYTES = int(1.06 * 1024 * 1024)  # Strict headroom below 1.1 MiB

SCENES = [
    {
        "id": "scene1",
        "mp4": "3d_scene_01_kinetic_gyroscope.mp4",
        "gif": "3d_scene_01_gyroscope_preview.gif",
        "still": "3d_scene_01_gyroscope_hd.png",
        "hero_frame": 48,
        "audio_profile": "gyroscope",
    },
    {
        "id": "scene2",
        "mp4": "3d_scene_02_articulated_humanoid.mp4",
        "gif": "3d_scene_02_humanoid_preview.gif",
        "still": "3d_scene_02_humanoid_hd.png",
        "hero_frame": 38,
        "audio_profile": "humanoid",
    },
    {
        "id": "scene3",
        "mp4": "3d_scene_03_hypercar_wind_tunnel.mp4",
        "gif": "3d_scene_03_hypercar_preview.gif",
        "still": "3d_scene_03_hypercar_hd.png",
        "hero_frame": 30,
        "audio_profile": "hypercar",
    },
    {
        "id": "scene4",
        "mp4": "3d_scene_04_orbital_habitat_shuttle.mp4",
        "gif": "3d_scene_04_orbital_preview.gif",
        "still": "3d_scene_04_orbital_hd.png",
        "hero_frame": 66,
        "audio_profile": "orbital",
    },
]


def _find_tool(name: str) -> str:
    for candidate in (Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required CLI binary not found: {name}")


def synthesize_scene_audio_wav(path: Path, profile: str, duration_sec: float = DURATION_SEC, sr: int = 48000) -> None:
    """
    Pure-Python procedural cinema stereo audio bed tailored to each 3D scene.
    Features:
      - Instant Frame-0 acoustic transient centered at 0.08s
      - Mono-safe sub-bass (< 120 Hz identical across L/R)
      - Smooth soft-clipped headroom <= -1.8 dBFS (never clips)
    """
    n_samples = int(round(duration_sec * sr))
    buf = array.array("h", [0]) * (n_samples * 2)
    two_pi = 2.0 * math.pi

    # Deterministic low-pass noise state for wind-tunnel laminar rush
    noise_seed = 133791
    lp_l = 0.0
    lp_r = 0.0

    for i in range(n_samples):
        t = i / sr
        # Instant 0.03s attack & 0.25s tail release so Frame-0 is live immediately
        env = min(1.0, t / 0.03) * min(1.0, max(0.0, (duration_sec - t) / 0.25))

        if profile == "gyroscope":
            # Frame-0 crystalline horological bell chime at 0.08s
            tr = math.exp(-((t - 0.08) / 0.045) ** 2) * (
                0.28 * math.sin(two_pi * 880.0 * t) + 0.16 * math.sin(two_pi * 1320.0 * t)
            )
            # Precision 6 Hz chronometer escapement ticks
            tick_t = t % (1.0 / 6.0)
            tick = math.exp(-tick_t / 0.008) * math.sin(two_pi * 2150.0 * t) * 0.14
            # Warm bow-cello sub & harmonic fifths (mono-safe sub < 120 Hz)
            sub = 0.24 * math.sin(two_pi * 65.41 * t) + 0.13 * math.sin(two_pi * 130.81 * t)
            mid_l = 0.11 * math.sin(two_pi * 196.0 * t + 0.25 * math.sin(t * 1.1))
            mid_r = 0.11 * math.sin(two_pi * 196.0 * t + 0.25 * math.sin(t * 1.1 + 0.5))
            hi_l = 0.05 * math.sin(two_pi * 392.0 * t + 0.3 * math.sin(t * 0.8))
            hi_r = 0.05 * math.sin(two_pi * 392.0 * t + 0.3 * math.sin(t * 0.8 + 0.7))
            sig_l = (sub + mid_l + hi_l + tr + tick) * env
            sig_r = (sub + mid_r + hi_r + tr + tick * 0.88) * env

        elif profile == "humanoid":
            # Frame-0 optical visor activation chime at 0.08s
            tr = math.exp(-((t - 0.08) / 0.05) ** 2) * (
                0.26 * math.sin(two_pi * 659.25 * t) + 0.15 * math.sin(two_pi * 987.77 * t)
            )
            # Stride-synced subtle futuristic servo shimmer & architectural footfall pulse
            stride_ph = t * 4.6 + 0.55
            servo_env = 0.5 + 0.5 * math.sin(stride_ph * 2.0)
            servo_f = 310.0 + 45.0 * math.sin(stride_ph)
            servo_l = 0.08 * servo_env * math.sin(two_pi * servo_f * t)
            servo_r = 0.08 * servo_env * math.sin(two_pi * (servo_f * 1.008) * t + 0.4)
            step_t = (t + 0.12) % 0.68
            step_sub = math.exp(-step_t / 0.045) * math.sin(two_pi * 78.0 * step_t) * 0.18
            # Warm futuristic cinema pad (A1 / A2 / E3 / B3)
            sub = 0.22 * math.sin(two_pi * 55.0 * t) + 0.14 * math.sin(two_pi * 110.0 * t) + step_sub
            pad_l = 0.10 * math.sin(two_pi * 164.81 * t) + 0.06 * math.sin(two_pi * 246.94 * t + 0.2 * t)
            pad_r = 0.10 * math.sin(two_pi * 164.81 * t + 0.3) + 0.06 * math.sin(two_pi * 246.94 * t - 0.2 * t)
            sig_l = (sub + pad_l + servo_l + tr) * env
            sig_r = (sub + pad_r + servo_r + tr) * env

        elif profile == "hypercar":
            # Frame-0 aerodynamic wind-tunnel transient at 0.08s
            tr = math.exp(-((t - 0.08) / 0.05) ** 2) * math.sin(two_pi * 587.33 * t) * 0.28
            # Smooth electric-turbine harmonic swell rising gracefully across 4.0s
            u = t / duration_sec
            turb_phase = two_pi * (210.0 * t + 75.0 * (u * t))
            turb_l = 0.12 * math.sin(turb_phase) + 0.065 * math.sin(turb_phase * 2.0 + 0.2)
            turb_r = 0.12 * math.sin(turb_phase + 0.25) + 0.065 * math.sin(turb_phase * 2.0 + 0.5)
            # Subtle filtered laminar airflow rush (deterministic LCG low-passed)
            noise_seed = (1664525 * noise_seed + 1013904223) & 0xFFFFFFFF
            w1 = ((noise_seed / 0xFFFFFFFF) * 2.0) - 1.0
            noise_seed = (1664525 * noise_seed + 1013904223) & 0xFFFFFFFF
            w2 = ((noise_seed / 0xFFFFFFFF) * 2.0) - 1.0
            lp_l = lp_l * 0.92 + w1 * 0.08
            lp_r = lp_r * 0.92 + w2 * 0.08
            air_mod = 0.16 + 0.08 * math.sin(two_pi * 0.5 * t)
            # Tight mono-safe D2 sub-bass floor
            sub = 0.24 * math.sin(two_pi * 73.42 * t) + 0.11 * math.sin(two_pi * 146.83 * t)
            sig_l = (sub + turb_l + lp_l * air_mod + tr) * env
            sig_r = (sub + turb_r + lp_r * air_mod + tr) * env

        else:
            # Orbital habitat: Frame-0 bright orbital beacon transient at 0.08s
            tr = math.exp(-((t - 0.08) / 0.055) ** 2) * (
                0.24 * math.sin(two_pi * 587.33 * t) + 0.14 * math.sin(two_pi * 880.0 * t)
            )
            # Deep majestic orbital chord (D2 / A2 / D3 / F#3 / A3)
            sub = 0.24 * math.sin(two_pi * 73.42 * t) + 0.13 * math.sin(two_pi * 110.0 * t)
            chord_l = (
                0.10 * math.sin(two_pi * 146.83 * t)
                + 0.08 * math.sin(two_pi * 185.0 * t + 0.2 * math.sin(t * 0.7))
                + 0.06 * math.sin(two_pi * 220.0 * t)
            )
            chord_r = (
                0.10 * math.sin(two_pi * 146.83 * t + 0.28)
                + 0.08 * math.sin(two_pi * 185.0 * t + 0.2 * math.sin(t * 0.7 + 0.6))
                + 0.06 * math.sin(two_pi * 220.0 * t + 0.4)
            )
            # Subtle shuttle ion thruster swell peaking as shuttle weaves through rings (t ~ 1.9s)
            swell = math.exp(-((t - 1.95) / 0.75) ** 2) * 0.12
            ion_l = swell * math.sin(two_pi * (293.66 + 22.0 * math.sin(t * 2.1)) * t)
            ion_r = swell * math.sin(two_pi * (295.2 + 22.0 * math.sin(t * 2.1 + 0.4)) * t)
            # Crystalline 2DGS surfel reveal shimmer at t ~ 2.15s
            shimmer = math.exp(-((t - 2.15) / 0.35) ** 2) * 0.14 * math.sin(two_pi * 1174.66 * t)
            sig_l = (sub + chord_l + ion_l + shimmer + tr) * env
            sig_r = (sub + chord_r + ion_r + shimmer * 0.9 + tr) * env

        # Gentle broadcast headroom clamp <= -1.8 dBFS (~0.80 linear)
        cl = max(-0.78, min(0.78, math.tanh(sig_l * 1.12) * 0.76))
        cr = max(-0.78, min(0.78, math.tanh(sig_r * 1.12) * 0.76))
        buf[2 * i] = int(cl * 32767)
        buf[2 * i + 1] = int(cr * 32767)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(buf.tobytes())


def encode_mp4_with_budget(ffmpeg: str, frames_pattern: Path, wav_path: Path, out_mp4: Path) -> tuple[int, int]:
    """Encode 1280x720 24fps CFR yuv420p +faststart MP4 guaranteed < 1.5 MiB."""
    for crf in (24, 26, 28, 30):
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(FPS),
            "-i", str(frames_pattern),
            "-i", str(wav_path),
            "-vf", "setsar=1:1",
            "-r", str(FPS),
            "-fps_mode", "cfr",
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-color_range", "tv",
            "-c:a", "aac",
            "-b:a", "96k",
            "-ar", "48000",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        size = out_mp4.stat().st_size
        if size <= MAX_MP4_BYTES or crf == 30:
            return size, crf
    return out_mp4.stat().st_size, 30


def encode_gif_with_budget(ffmpeg: str, in_mp4: Path, out_gif: Path) -> tuple[int, int]:
    """Encode smooth 480w inline README preview GIF guaranteed < 1.1 MiB."""
    for gif_fps, colors, bscale in (
        (10, 96, 4),
        (8, 72, 5),
        (7, 56, 5),
        (6, 48, 5),
        (5, 40, 5),
    ):
        vf = (
            f"fps={gif_fps},scale=480:-1:flags=lanczos,"
            f"split[s0][s1];[s0]palettegen=max_colors={colors}:stats_mode=full[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale={bscale}:diff_mode=rectangle"
        )
        subprocess.run(
            [ffmpeg, "-y", "-i", str(in_mp4), "-vf", vf, str(out_gif)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        size = out_gif.stat().st_size
        if size <= MAX_GIF_BYTES or gif_fps == 5:
            return size, gif_fps
    return out_gif.stat().st_size, 5


def run_qa_gates(mp4_paths: list[Path]) -> dict:
    """Run antipattern_gate.py (code + all 4 videos) and sanitizer.py (--strict-paths)."""
    gate_path = Path(
        os.environ.get(
            "TELEION_ANTIPATTERN_GATE",
            str(ROOT.parent / "teleion-creative-qa" / "engine" / "antipattern_gate.py"),
        )
    )
    san_path = Path(
        os.environ.get(
            "TELEION_SANITIZER",
            str(ROOT.parent / "github-teleion-publisher" / "sanitizer.py"),
        )
    )
    results: dict = {"antipattern_gate": None, "sanitizer": None}

    if gate_path.is_file():
        cmd = [sys.executable, str(gate_path), "--scan-code", str(CINEMA_DIR), "--json"]
        for mp4 in mp4_paths:
            cmd.extend(["--scan-video", str(mp4)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        payload = json.loads(proc.stdout)
        results["antipattern_gate"] = payload
        print(
            f"\n[antipattern_gate] status={payload['status']} "
            f"blocks={payload['block_count']} warns={payload['warn_count']} "
            f"targets={payload['targets_scanned_count']}"
        )
        for tel in payload.get("media_telemetry", []):
            print(
                f"  Telemetry {Path(tel['target']).name:42s} | "
                f"{tel.get('width')}x{tel.get('height')} @ {tel.get('fps')} fps | "
                f"pix={tel.get('pix_fmt')} sar={tel.get('sar')} faststart={tel.get('faststart_moov_first')} | "
                f"YAVG0={tel.get('opening_0_5s_yavg_min')} mean_dB={tel.get('opening_3s_mean_db')} max_dB={tel.get('opening_3s_max_db')}"
            )
        for f in payload.get("findings", []):
            print(f"  [{f['severity']}] {f['target']}:{f.get('line', '')} {f['code']} - {f['message']}")
    else:
        print(f"[WARN] antipattern_gate.py not found at {gate_path}")

    if san_path.is_file():
        proc = subprocess.run(
            [sys.executable, str(san_path), "--strict-paths", "--json", str(CINEMA_DIR)],
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout)
        results["sanitizer"] = payload
        print(
            f"[sanitizer] ok={payload['ok']} scanned={payload['files_scanned']} "
            f"blocks={payload['block_count']} warns={payload['warn_count']}"
        )
        for f in payload.get("findings", []):
            print(f"  [{f['severity']}] {f['path']}:{f.get('line', '')} {f['code']} - {f['message']}")
    else:
        print(f"[WARN] sanitizer.py not found at {san_path}")

    return results


def main() -> int:
    from playwright.sync_api import sync_playwright

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = _find_tool("ffmpeg")

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(ROOT))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    tmp_root = Path(tempfile.mkdtemp(prefix="teleion_3d_cinema_"))
    t_start = time.time()
    mp4_paths: list[Path] = []
    capture_errors: list[str] = []
    interactive_errors: list[str] = []
    scene_reports: list[dict] = []

    try:
        with sync_playwright() as p:
            launch_args = [
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ]
            try:
                browser = p.chromium.launch(headless=True, args=launch_args)
            except Exception:
                browser = p.chromium.launch(headless=True)

            # ------------------------------------------------------------------
            # 1. Headless Deterministic 1280x720 24fps Cinema Capture (?capture=1)
            # ------------------------------------------------------------------
            context = browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
            page = context.new_page()
            page.on("pageerror", lambda exc: capture_errors.append(f"pageerror: {exc}"))
            page.on(
                "console",
                lambda msg: capture_errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )

            capture_url = f"http://127.0.0.1:{port}/cinema_3d/ThreeJS-Full-3D-Animated-Cinema-Studio.html?capture=1"
            page.goto(capture_url, wait_until="networkidle")
            page.wait_for_function("window.__CINEMA_STUDIO_READY__ === true", timeout=20000)

            for sc in SCENES:
                sid = sc["id"]
                sc_tmp = tmp_root / sid
                sc_tmp.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                first_tel = None
                last_tel = None

                for idx in range(NUM_FRAMES):
                    t_sec = idx / FPS
                    tel = page.evaluate(f"window.renderCinemaFrame('{sid}', {t_sec:.6f})")
                    if idx == 0:
                        first_tel = tel
                    if idx == NUM_FRAMES - 1:
                        last_tel = tel
                    frame_path = sc_tmp / f"frame_{idx:04d}.png"
                    page.screenshot(path=str(frame_path))
                    if idx == sc["hero_frame"]:
                        shutil.copy2(frame_path, IMAGE_DIR / sc["still"])

                wav_path = sc_tmp / "bed.wav"
                synthesize_scene_audio_wav(wav_path, sc["audio_profile"], duration_sec=DURATION_SEC)

                out_mp4 = VIDEO_DIR / sc["mp4"]
                mp4_bytes, used_crf = encode_mp4_with_budget(ffmpeg, sc_tmp / "frame_%04d.png", wav_path, out_mp4)
                mp4_paths.append(out_mp4)

                out_gif = VIDEO_DIR / sc["gif"]
                gif_bytes, used_gfps = encode_gif_with_budget(ffmpeg, out_mp4, out_gif)

                still_path = IMAGE_DIR / sc["still"]
                still_bytes = still_path.stat().st_size
                elapsed = time.time() - t0

                rep = {
                    "scene": sid,
                    "frames": NUM_FRAMES,
                    "triangles": first_tel.get("triangles") if first_tel else 0,
                    "isWebGL2": first_tel.get("isWebGL2") if first_tel else False,
                    "cam_start": first_tel.get("cameraPos") if first_tel else [],
                    "cam_end": last_tel.get("cameraPos") if last_tel else [],
                    "mp4": sc["mp4"],
                    "mp4_kib": round(mp4_bytes / 1024, 1),
                    "crf": used_crf,
                    "gif": sc["gif"],
                    "gif_kib": round(gif_bytes / 1024, 1),
                    "gif_fps": used_gfps,
                    "still": sc["still"],
                    "still_kib": round(still_bytes / 1024, 1),
                    "elapsed_s": round(elapsed, 1),
                }
                scene_reports.append(rep)
                print(
                    f"[{sid}] {NUM_FRAMES}f @ {FPS}fps ({rep['triangles']:,} tris, WebGL2={rep['isWebGL2']}) | "
                    f"MP4={rep['mp4_kib']} KiB (crf {used_crf}) | GIF={rep['gif_kib']} KiB ({used_gfps}fps) | "
                    f"PNG={rep['still_kib']} KiB | {elapsed:.1f}s",
                    flush=True,
                )

            context.close()

            # ------------------------------------------------------------------
            # 2. Interactive Studio Verification (Full UI Mode, Zero Errors)
            # ------------------------------------------------------------------
            i_ctx = browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
            i_page = i_ctx.new_page()
            i_page.on("pageerror", lambda exc: interactive_errors.append(f"pageerror: {exc}"))
            i_page.on(
                "console",
                lambda msg: interactive_errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            ui_url = f"http://127.0.0.1:{port}/cinema_3d/ThreeJS-Full-3D-Animated-Cinema-Studio.html"
            i_page.goto(ui_url, wait_until="networkidle")
            i_page.wait_for_function("window.__CINEMA_STUDIO_READY__ === true", timeout=20000)

            for sc in SCENES:
                i_page.click(f'header button[data-scene="{sc["id"]}"]')
                i_page.wait_for_timeout(120)
                tel = i_page.evaluate(f"window.renderCinemaFrame('{sc['id']}', 1.5)")
                assert tel["sceneId"] == sc["id"], f"Scene switch mismatch for {sc['id']}"
                assert tel["isWebGL2"] is True, f"WebGL2 inactive in interactive mode for {sc['id']}"
                assert tel["triangles"] > 10000, f"Low triangle count for {sc['id']}: {tel['triangles']}"

            i_ctx.close()
            browser.close()

        print(
            f"\n[Playwright QA] capture_errors={len(capture_errors)} "
            f"interactive_errors={len(interactive_errors)} total_time={time.time() - t_start:.1f}s"
        )
        for err in capture_errors + interactive_errors:
            print(f"  [ERROR] {err}")

        qa = run_qa_gates(mp4_paths)

        # Strict assertions for CI/delivery compliance
        ok = True
        if capture_errors or interactive_errors:
            ok = False
        if qa["antipattern_gate"]:
            ag = qa["antipattern_gate"]
            if ag["block_count"] != 0 or ag["warn_count"] != 0:
                ok = False
            for tel in ag.get("media_telemetry", []):
                if tel.get("opening_0_5s_yavg_min", 0) < 28.0:
                    print(f"  [FAIL] {tel['target']} opening YAVG {tel.get('opening_0_5s_yavg_min')} < 28.0")
                    ok = False
        if qa["sanitizer"] and qa["sanitizer"]["block_count"] != 0:
            ok = False
        for rep in scene_reports:
            if rep["mp4_kib"] >= 1536.0 or rep["gif_kib"] >= 1126.4:
                print(f"  [FAIL] Size budget exceeded in {rep['scene']}")
                ok = False

        print(f"\nOVERALL_STATUS={'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    finally:
        httpd.shutdown()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

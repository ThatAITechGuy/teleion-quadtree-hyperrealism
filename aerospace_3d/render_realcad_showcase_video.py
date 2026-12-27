#!/usr/bin/env python3
"""
Render 720p24 HD Cinema Showcase Video #11:
  Real Human-Sculpted FlightGear CAD 3D Fleet + 2.5D Photometric Relief PBR
  under Real Photographed CC0 Poly Haven HDRI Skies & Carrier/Canyon Worlds
Outputs:
  media/videos/3d_flight_04_realcad_25d_beyond_forza.mp4 (< 1.5 MiB, 0 blocks / 0 warns)
  media/videos/3d_flight_04_realcad_25d_preview.gif (< 1.2 MiB)
"""
from __future__ import annotations

import functools
import http.server
import math
import shutil
import socketserver
import struct
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_MP4 = REPO_ROOT / "media" / "videos" / "3d_flight_04_realcad_25d_beyond_forza.mp4"
OUT_GIF = REPO_ROOT / "media" / "videos" / "3d_flight_04_realcad_25d_preview.gif"


class _Q(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


class _S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _write_diegetic_jet_audio(wav_path: Path, duration_s: float = 6.0, sr: int = 48000) -> None:
    """Procedural stereo jet-turbine harmonic drone + Frame-0 sonic transient at 0.08s (zero TTS)."""
    n_samples = int(duration_s * sr)
    frames = bytearray()
    for i in range(n_samples):
        t = i / sr
        # Frame-0 crisp cinematic turbine spool transient at 0.08s
        hit = math.exp(-((t - 0.08) / 0.045) ** 2) * 0.42 * math.sin(2 * math.pi * (140.0 + 260.0 * t) * t)
        # Smooth multi-harmonic turbofan/ramjet stereo bed with subtle spatial sweep across 5 aircraft cuts
        cut_phase = (t % 1.2) / 1.2
        whoosh = math.exp(-((cut_phase - 0.12) / 0.14) ** 2) * 0.14
        base_f = 58.0 + 8.0 * math.sin(2 * math.pi * 0.35 * t)
        drone = (
            0.22 * math.sin(2 * math.pi * base_f * t)
            + 0.13 * math.sin(2 * math.pi * base_f * 2.01 * t + 0.4)
            + 0.07 * math.sin(2 * math.pi * base_f * 3.98 * t + 1.1)
            + 0.04 * math.sin(2 * math.pi * 412.0 * t) * (0.4 + 0.6 * whoosh)
        )
        # Deterministic pseudo-noise turbine air rush
        h = math.sin(i * 12.9898 + 78.233) * 43758.5453
        n_val = (h - math.floor(h)) * 2.0 - 1.0
        rush = n_val * (0.045 + 0.08 * whoosh)
        env = min(1.0, t / 0.05) * min(1.0, (duration_s - t) / 0.18)
        pan = 0.5 + 0.25 * math.sin(2 * math.pi * 0.45 * t)
        sig = (drone + rush + hit) * env
        left = max(-0.82, min(0.82, sig * (0.85 + 0.30 * (1.0 - pan))))
        right = max(-0.82, min(0.82, sig * (0.85 + 0.30 * pan)))
        frames += struct.pack("<hh", int(left * 32767), int(right * 32767))

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def render() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    srv = _S(("127.0.0.1", 0), functools.partial(_Q, directory=str(REPO_ROOT)))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    fps = 24
    total_frames = 144  # 6.0 seconds across all 5 Real-CAD jets (SR-71, F-22, F-35, B-2, F-14)
    segments = [
        ("sr71", "puresky", "hero", 0, 30),
        ("f22",  "puresky", "hero", 30, 60),
        ("f35",  "cyclorama", "hero", 60, 88),
        ("b2",   "puresky", "hero", 88, 116),
        ("f14",  "ocean",   "hero", 116, 144),
    ]

    with tempfile.TemporaryDirectory(prefix="realcad_vid_") as td:
        tmp = Path(td)
        wav = tmp / "audio.wav"
        _write_diegetic_jet_audio(wav, duration_s=total_frames / fps)

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist"],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.goto(
                f"http://127.0.0.1:{port}/aerospace_3d/Teleion-RealCAD-25D-Matched-Showroom.html",
                wait_until="networkidle",
                timeout=30000,
            )
            page.wait_for_function("() => window.__TELEION_REALCAD__ && window.__TELEION_REALCAD__.getState().ready", timeout=20000)
            # Clean cinema framing: keep sleek bottom telemetry bar, hide top button clusters for film look
            page.evaluate("""() => {
                const top = document.querySelector('.hud-top');
                if (top) top.style.display = 'none';
            }""")

            for jet, env, cam, f0, f1 in segments:
                page.evaluate(
                    f"async () => {{ await window.__TELEION_REALCAD__.setEnvironment('{env}'); "
                    f"await window.__TELEION_REALCAD__.setAircraft('{jet}'); "
                    f"await window.__TELEION_REALCAD__.setMode('photo25d'); "
                    f"window.__TELEION_REALCAD__.setCamera('{cam}'); }}"
                )
                page.wait_for_function("() => window.__TELEION_REALCAD__.getState().ready", timeout=20000)
                page.wait_for_timeout(250)
                seg_len = max(1, f1 - f0)
                for f in range(f0, f1):
                    u = (f - f0) / seg_len
                    azim = 0.62 + u * 1.15
                    elev = 0.24 + 0.14 * math.sin(u * math.pi)
                    dist = 1.24 - 0.14 * u
                    page.evaluate(f"() => window.__TELEION_REALCAD__.setOrbitPose({azim:.5f}, {elev:.5f}, {dist:.5f})")
                    page.screenshot(path=str(tmp / f"frame_{f:04d}.png"))

            browser.close()
        srv.shutdown()

        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-framerate", str(fps),
                "-i", str(tmp / "frame_%04d.png"),
                "-i", str(wav),
                "-r", str(fps), "-fps_mode", "cfr",
                "-c:v", "libx264", "-crf", "22", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-color_range", "tv",
                "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(OUT_MP4),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(OUT_MP4),
                "-vf", "fps=10,scale=540:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer",
                str(OUT_GIF),
            ],
            check=True,
        )
    print(f"RENDERED {OUT_MP4.name}: {OUT_MP4.stat().st_size/1024:.1f} KiB | {OUT_GIF.name}: {OUT_GIF.stat().st_size/1024:.1f} KiB")


if __name__ == "__main__":
    render()

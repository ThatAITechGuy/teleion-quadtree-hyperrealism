#!/usr/bin/env python3
"""
Real-Photo Aerospace Reference Discovery, Feature/Facet/Edge/Material Extractor
& Closed-Loop Fidelity Setpoint Critic Harness (Track J)
================================================================================
Pure Python 3.10+ stdlib (zero pip installs required; decodes real JPEG/PNG
photos via `ffmpeg` -> binary P6 PPM pipe, with pure-Python PNG + macOS `sips`
fallbacks).

Pipeline Stages:
  Stage 1: Live Public-Domain Real-Photo Discovery & Anti-CGI Provenance Filter
           - Official NASA Images & Video Library API (images-api.nasa.gov)
           - Wikimedia Commons API (USAF / US Navy / NASA public-domain / CC0)
           - Strict anti-CGI / anti-drawing / anti-portrait / anti-grayscale
             filtering + SHA-256 & 64-bit perceptual dHash deduplication
           - Local non-committed disk cache (`~/.cache/teleion-photo-setpoints`)
             with full `--offline` / `--cached` replay support
  Stage 2: Foreground-Masked Multi-Feature Computer-Vision Extractor
           - Facet & Edge Geometry: Multi-scale Sobel (`fine`, `coarse`),
             top-5% crease/ridge energy, 8-bin Edge Orientation Histogram (EOH),
             Shi-Tomasi corner-junction density (rivets/hatches/fasteners)
           - Multi-Scale Spectral & Texture Richness: 64x64 2D FFT radial PSD
             (`low`, `mid`, `high`, `micro_hf_ratio`), `1/f^beta` roughness
             slope `spectral_beta`, 5x5 Structure-Tensor anisotropy coherence
           - Physical Material & Lighting Signature: exact OKLab `(L*, a*, b*, C*)`,
             saturation ratio, specular dynamic range (`p99/p50`), highlight
             kurtosis, shadow depth (`p05`), Shannon entropy & RMS micro-contrast
  Stage 3: Aggregate Fidelity Reference Setpoint Target (`median` + `[p20, p80]`)
           per aircraft across N >= 3 verified real photographs with full
           source URLs, licenses, and SHA-256 digests
  Stage 4: Closed-Loop CG Render vs. Real-Photo Setpoint Critic & Actionable
           Auto-Mutation Prescription Generator emitting exact 3D/PBR engine
           parameter deltas for `aerospace_detail_escalator.js` &
           `aerospace_pbr_2k_textures.js`.
"""
from __future__ import annotations

import argparse
import cmath
import hashlib
import html
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"
USER_AGENT = "TeleionAerospacePhotoHarness/1.0 (https://teleionlabs.com; research@teleionlabs.com)"
DEFAULT_CACHE_REL = "~/.cache/teleion-photo-setpoints"

# Precomputed 8-bit sRGB -> linear LUT for fast pure-Python OKLab conversion
_SRGB_LUT: Tuple[float, ...] = tuple(
    (i / 255.0) / 12.92
    if (i / 255.0) <= 0.04045
    else (((i / 255.0) + 0.055) / 1.055) ** 2.4
    for i in range(256)
)

# ---------------------------------------------------------------------------
# Aircraft Discovery Profiles (100% Public-Domain NASA + USAF/USN Wikimedia)
# ---------------------------------------------------------------------------

AIRCRAFT_DISCOVERY_PROFILES: Dict[str, Dict[str, Any]] = {
    "sr71": {
        "id": "sr71",
        "designation": "SR-71A",
        "name": "Lockheed SR-71A Blackbird",
        "render_filename": "3d_aircraft_01_sr71.png",
        "required_identity_tokens": ("sr-71", "sr71", "blackbird", "habu"),
        "nasa_queries": (
            "SR-71 Blackbird flight",
            "SR-71 Dryden flight",
        ),
        "wikimedia_categories": (
            "Category:Lockheed SR-71 Blackbird in flight",
        ),
        "wikimedia_queries": (
            "SR-71 Blackbird NASA",
        ),
    },
    "f22": {
        "id": "f22",
        "designation": "F-22A",
        "name": "Lockheed Martin F-22A Raptor",
        "render_filename": "3d_aircraft_02_f22.png",
        "required_identity_tokens": ("f-22", "f22", "raptor"),
        "nasa_queries": (
            "F-22 Raptor",
        ),
        "wikimedia_categories": (
            "Category:F-22 Raptor in flight",
        ),
        "wikimedia_queries": (),
    },
    "f35": {
        "id": "f35",
        "designation": "F-35A",
        "name": "Lockheed Martin F-35A Lightning II",
        "render_filename": "3d_aircraft_03_f35.png",
        "required_identity_tokens": ("f-35", "f35", "lightning ii"),
        "nasa_queries": (
            "F-35 Lightning II",
        ),
        "wikimedia_categories": (
            "Category:F-35A Lightning II in flight",
            "Category:F-35 Lightning II in flight",
        ),
        "wikimedia_queries": (),
    },
    "b2": {
        "id": "b2",
        "designation": "B-2A",
        "name": "Northrop Grumman B-2A Spirit",
        "render_filename": "3d_aircraft_04_b2.png",
        "required_identity_tokens": ("b-2", "b2", "spirit"),
        "nasa_queries": (
            "B-2 Spirit bomber",
        ),
        "wikimedia_categories": (
            "Category:Northrop Grumman B-2 Spirit in flight",
        ),
        "wikimedia_queries": (
            "B-2 Spirit stealth bomber USAF",
        ),
    },
    "f14": {
        "id": "f14",
        "designation": "F-14D",
        "name": "Grumman F-14D Super Tomcat",
        "render_filename": "3d_aircraft_05_f14.png",
        "required_identity_tokens": ("f-14", "f14", "tomcat"),
        "nasa_queries": (
            "F-14 Tomcat",
        ),
        "wikimedia_categories": (
            "Category:Grumman F-14 Tomcat in flight",
        ),
        "wikimedia_queries": (
            "F-14 Tomcat US Navy",
        ),
    },
}

# Strict Anti-CGI / Anti-Drawing / Anti-Toy / Anti-Graphic Rejection Patterns
ANTI_CGI_REJECT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cgi_render", re.compile(r"\b(?:render(?:ed|ing)?|3d\s+model|cgi|blender|unreal\s+engine|maya\s+3d|cinema\s*4d)\b", re.I)),
    ("drawing_diagram", re.compile(r"\b(?:drawing|diagram|blueprint|schematic|cutaway|orthographic|line\s+art|vector|illustration|sketch|chart|infographic|silhouette|3-view|three-view)\b", re.I)),
    ("icon_logo_patch", re.compile(r"\b(?:icon|logo|stamp|patch|insignia|emblem|crest|badge|coin|medal|seal|flag|poster|emblems|roundel)\b", re.I)),
    ("model_toy", re.compile(r"\b(?:model\s+kit|scale\s+model|plastic\s+model|diecast|toy|rc\s+model|remote\s+control|revell|tamiya|hasegawa|miniature|lego)\b", re.I)),
    ("simulator_game", re.compile(r"\b(?:flight\s+simulator|dcs\s+world|x-plane|ace\s+combat|war\s+thunder|screenshot|video\s+game)\b", re.I)),
    ("svg_non_photo", re.compile(r"(?:\.svg\b|\.pdf\b|\.gif\b|image/svg|application/pdf)", re.I)),
)

# Reject portraits / interior cockpit-only / ground ceremony / non-airframe subjects
NON_EXTERIOR_REJECT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("person_portrait", re.compile(r"\b(?:administrator|thumbs[\s-]up|actors\s+visit|ceremony|handshake|portrait|ribbon\s+cutting|flight\s+suit|helmet|commander's\s+seat|checks\s+the\s+middeck|checklist|crewman\s+aboard|golden\s+knights|parachut|pilot\s+waves|speaks\s+to|greets|award|retirement)\b", re.I)),
    ("interior_only", re.compile(r"\b(?:instrument\s+panel|cockpit\s+interior|ejection\s+seat\s+close|inside\s+the\s+cockpit)\b", re.I)),
    ("other_aircraft_focus", re.compile(r"\b(?:thunderbirds|blue\s+angels|space\s+shuttle\s+endeavour|hasselblad)\b", re.I)),
)

# Positive authentic military/NASA photography tokens
POSITIVE_PROVENANCE_PATTERNS: Tuple[Tuple[str, re.Pattern[str], float], ...] = (
    ("virin_dod_id", re.compile(r"\b\d{6}-[FNMAZG]-[A-Z0-9]{4,5}-\d{3,4}[A-Z]?\b"), 14.0),
    ("official_agency", re.compile(r"\b(?:usaf|u\.s\.\s+air\s+force|u\.s\.\s+navy|us\s+navy|nasa|dryden|armstrong|edwards|dod|department\s+of\s+defense|dvidshub|air\s+force\s+photo|navy\s+photo)\b", re.I), 12.0),
    ("air_to_air_flight", re.compile(r"\b(?:air-to-air|air\s+to\s+air|in\s+flight|flies|flying|banks|soars|airborne|refueling|afterburner|over\s+the|flyover|fly-by|demonstration|formation)\b", re.I), 12.0),
)

PUBLIC_DOMAIN_LICENSE_RE = re.compile(
    r"(?:public\s+domain|\bpd\b|cc0|no\s+restrictions|us\s+government|nasa|usaf|us\s+navy|usgov)",
    re.I,
)
PERMISSIVE_CC_LICENSE_RE = re.compile(r"(?:cc\s+by(?:-sa)?\s+[234]\.0)", re.I)

# Scalar feature keys tracked in aircraft setpoint targets
SETPOINT_SCALAR_METRICS: Tuple[str, ...] = (
    "edge_density_fine",
    "edge_density_coarse",
    "crease_ridge_energy_frac",
    "corner_density",
    "eoh_entropy_bits",
    "spectral_band_low",
    "spectral_band_mid",
    "spectral_band_high",
    "micro_hf_ratio",
    "spectral_beta",
    "mean_coherence",
    "oklab_L_median",
    "oklab_L_iqr",
    "oklab_chroma_median",
    "oklab_chroma_p90",
    "saturation_ratio_p90",
    "oklab_a_median",
    "oklab_b_median",
    "p99_to_p50_luma_ratio",
    "highlight_kurtosis",
    "shadow_depth_p05",
    "shannon_entropy_bits",
    "rms_local_contrast",
)

# ---------------------------------------------------------------------------
# Basic Numeric & Path Helpers (Zero Machine-Local Home Path Leaks)
# ---------------------------------------------------------------------------


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = _clamp(q, 0.0, 1.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _strip_html(text: str) -> str:
    if not text:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", text)
    return " ".join(html.unescape(no_tags).split())


def sanitize_portable_path(path: Path | str, repo_root: Optional[Path] = None) -> str:
    """Ensure zero machine-local home directories ever leak into JSON outputs."""
    p = Path(path)
    if repo_root is not None:
        try:
            return str(p.resolve().relative_to(repo_root.resolve())).replace("\\", "/")
        except ValueError:
            pass
    raw = str(p).replace("\\", "/")
    home_str = str(Path.home()).replace("\\", "/")
    if raw == home_str:
        return "~"
    if raw.startswith(home_str + "/"):
        return "~/" + raw[len(home_str) + 1 :]
    return re.sub(r"/(?:Users|home)/[A-Za-z0-9._-]+/", "~/", raw)


def get_default_cache_dir(cache_dir: Optional[str | Path] = None) -> Path:
    if cache_dir is not None:
        return Path(os.path.expanduser(str(cache_dir)))
    env_dir = os.environ.get("TELEION_PHOTO_CACHE_DIR")
    if env_dir:
        return Path(os.path.expanduser(env_dir))
    return Path.home() / ".cache" / "teleion-photo-setpoints"


# ---------------------------------------------------------------------------
# Pure-Stdlib Image Decoding (ffmpeg -> P6 PPM pipe + Pure-Python PNG fallback)
# ---------------------------------------------------------------------------


def _parse_ppm_p6(ppm_bytes: bytes) -> List[List[Tuple[float, float, float]]]:
    """Parse binary P6 PPM bytes into an H x W grid of normalized (r, g, b) tuples."""
    n = len(ppm_bytes)
    idx = 0
    tokens: List[bytes] = []
    while len(tokens) < 4 and idx < n:
        # Skip whitespace and comments
        while idx < n and ppm_bytes[idx] in (9, 10, 13, 32):
            idx += 1
        if idx < n and ppm_bytes[idx] == 35:  # '#'
            while idx < n and ppm_bytes[idx] != 10:
                idx += 1
            continue
        start = idx
        while idx < n and ppm_bytes[idx] not in (9, 10, 13, 32, 35):
            idx += 1
        if idx > start:
            tokens.append(ppm_bytes[start:idx])
    if len(tokens) < 4 or tokens[0] != b"P6":
        raise ValueError("Invalid P6 PPM header")
    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    # Single whitespace byte follows maxval
    if idx < n and ppm_bytes[idx] in (9, 10, 13, 32):
        idx += 1
    expected = width * height * 3
    pixel_data = ppm_bytes[idx : idx + expected]
    if len(pixel_data) < expected:
        raise ValueError(f"Truncated PPM payload: {len(pixel_data)} < {expected}")
    inv = 1.0 / float(max(1, maxval))
    grid: List[List[Tuple[float, float, float]]] = []
    stride = width * 3
    for y in range(height):
        base = y * stride
        row = [
            (
                pixel_data[base + x3] * inv,
                pixel_data[base + x3 + 1] * inv,
                pixel_data[base + x3 + 2] * inv,
            )
            for x3 in range(0, stride, 3)
        ]
        grid.append(row)
    return grid


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_pure_python(
    png_bytes: bytes, max_dim: int = 256
) -> List[List[Tuple[float, float, float]]]:
    """Pure-Python 8-bit RGB/RGBA/Grayscale PNG decoder + box downscaler."""
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        tag = png_bytes[pos + 4 : pos + 8]
        payload = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", payload)
            if bit_depth != 8 or interlace != 0:
                raise ValueError(f"Unsupported PNG format bit_depth={bit_depth} interlace={interlace}")
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"Unsupported PNG color_type={color_type}")
    bpp = bpp_map[color_type]
    raw = zlib.decompress(bytes(idat))
    stride = width * bpp
    recon = bytearray(height * stride)
    for y in range(height):
        f_type = raw[y * (stride + 1)]
        row_in = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        row_off = y * stride
        prev_off = (y - 1) * stride
        for x in range(stride):
            val = row_in[x]
            left = recon[row_off + x - bpp] if x >= bpp else 0
            up = recon[prev_off + x] if y > 0 else 0
            up_left = recon[prev_off + x - bpp] if (y > 0 and x >= bpp) else 0
            if f_type == 0:
                out = val
            elif f_type == 1:
                out = (val + left) & 0xFF
            elif f_type == 2:
                out = (val + up) & 0xFF
            elif f_type == 3:
                out = (val + ((left + up) >> 1)) & 0xFF
            elif f_type == 4:
                out = (val + _paeth_predictor(left, up, up_left)) & 0xFF
            else:
                raise ValueError(f"Unknown PNG filter {f_type}")
            recon[row_off + x] = out

    # Downsample preserving aspect ratio
    scale = min(1.0, max_dim / float(max(width, height)))
    out_w = max(8, int(round(width * scale)))
    out_h = max(8, int(round(height * scale)))
    inv = 1.0 / 255.0
    grid: List[List[Tuple[float, float, float]]] = []
    for oy in range(out_h):
        sy0 = int(oy * height / out_h)
        sy1 = max(sy0 + 1, int((oy + 1) * height / out_h))
        row: List[Tuple[float, float, float]] = []
        for ox in range(out_w):
            sx0 = int(ox * width / out_w)
            sx1 = max(sx0 + 1, int((ox + 1) * width / out_w))
            r_sum = g_sum = b_sum = 0.0
            cnt = 0
            for sy in range(sy0, min(height, sy1)):
                base = sy * stride
                for sx in range(sx0, min(width, sx1)):
                    p = base + sx * bpp
                    if bpp == 1 or bpp == 2:
                        v = recon[p] * inv
                        r_sum += v
                        g_sum += v
                        b_sum += v
                    else:
                        r_sum += recon[p] * inv
                        g_sum += recon[p + 1] * inv
                        b_sum += recon[p + 2] * inv
                    cnt += 1
            inv_c = 1.0 / max(1, cnt)
            row.append((r_sum * inv_c, g_sum * inv_c, b_sum * inv_c))
        grid.append(row)
    return grid


def decode_image_to_rgb_grid(
    source: Path | str | bytes, max_dim: int = 256
) -> List[List[Tuple[float, float, float]]]:
    """
    Decode any real JPEG/PNG/WebP/PPM image (path or raw bytes) into an H x W
    grid of normalized RGB tuples in [0.0, 1.0], downscaled to <= max_dim.
    Uses ffmpeg -> P6 PPM pipe when available, with pure-Python PNG & sips fallbacks.
    """
    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        path_obj: Optional[Path] = None
    else:
        path_obj = Path(source)
        raw_bytes = path_obj.read_bytes()

    if raw_bytes.startswith(b"P6"):
        return _parse_ppm_p6(raw_bytes)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        vf = f"scale={max_dim}:{max_dim}:force_original_aspect_ratio=decrease"
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True)
        if proc.returncode == 0 and proc.stdout.startswith(b"P6"):
            return _parse_ppm_p6(proc.stdout)

    # Pure-Python PNG fallback
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return _decode_png_pure_python(raw_bytes, max_dim=max_dim)

    # macOS built-in `sips` fallback for JPEG -> PNG -> pure-Python PNG decoder
    sips_bin = shutil.which("sips")
    if sips_bin:
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in_img"
            out_p = Path(tmp) / "out.png"
            in_p.write_bytes(raw_bytes)
            proc = subprocess.run(
                [sips_bin, "-Z", str(max_dim), "-s", "format", "png", str(in_p), "--out", str(out_p)],
                capture_output=True,
            )
            if proc.returncode == 0 and out_p.exists():
                return _decode_png_pure_python(out_p.read_bytes(), max_dim=max_dim)

    raise RuntimeError(f"Unable to decode image source ({path_obj or 'bytes'})")


def compute_dhash_hex(rgb_grid: Sequence[Sequence[Tuple[float, float, float]]]) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) to deduplicate crops/re-uploads."""
    h = len(rgb_grid)
    w = len(rgb_grid[0]) if h else 0
    if h < 2 or w < 2:
        return "0" * 16
    bits = 0
    for r in range(8):
        sy = int((r + 0.5) * h / 8.0)
        vals: List[float] = []
        for c in range(9):
            sx = int((c + 0.5) * w / 9.0)
            rr, gg, bb = rgb_grid[sy][sx]
            vals.append(0.2126 * rr + 0.7152 * gg + 0.0722 * bb)
        for c in range(8):
            bits = (bits << 1) | (1 if vals[c] > vals[c + 1] else 0)
    return f"{bits:016x}"


def dhash_hamming_distance(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def check_photo_pixel_sanity(
    rgb_grid: Sequence[Sequence[Tuple[float, float, float]]]
) -> Tuple[bool, str]:
    """
    Post-download computer-vision hygiene check:
      - Rejects corrupted / near-uniform flat images or pure logos/clip-art
      - Rejects archival B&W / grayscale scans that would corrupt color/chroma PBR setpoints
    """
    h = len(rgb_grid)
    w = len(rgb_grid[0]) if h else 0
    if h < 48 or w < 48:
        return False, f"decoded_dimensions_too_small:{w}x{h}"

    # Sample ~2,500 evenly spaced pixels
    step_y = max(1, h // 50)
    step_x = max(1, w // 50)
    lumas: List[float] = []
    rgb_spreads: List[float] = []
    hist = [0] * 32
    for y in range(0, h, step_y):
        row = rgb_grid[y]
        for x in range(0, w, step_x):
            r, g, b = row[x]
            y_val = 0.2126 * r + 0.7152 * g + 0.0722 * b
            lumas.append(y_val)
            rgb_spreads.append(max(r, g, b) - min(r, g, b))
            hist[min(31, int(y_val * 32.0))] += 1

    n = len(lumas)
    mean_y = sum(lumas) / n
    var_y = sum((v - mean_y) ** 2 for v in lumas) / n
    std_y = math.sqrt(max(0.0, var_y))
    entropy = -sum((c / n) * math.log2(c / n) for c in hist if c > 0)
    rgb_spreads.sort()
    spread_p95 = _quantile(rgb_spreads, 0.95)

    if std_y < 0.045:
        return False, f"low_contrast_flat_image:std={std_y:.4f}"
    if entropy < 2.2:
        return False, f"low_entropy_graphic_or_logo:bits={entropy:.2f}"
    if spread_p95 < 0.032:
        return False, f"grayscale_or_bw_archival_scan:rgb_spread_p95={spread_p95:.4f}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Stage 1: Public-Domain Photo Discovery & Anti-CGI Provenance Classifier
# ---------------------------------------------------------------------------


def classify_photo_candidate(
    *,
    title: str,
    description: str,
    url: str,
    mime: str,
    width: int,
    height: int,
    license_str: str,
    aircraft_id: str,
    source: str = "wikimedia_commons",
) -> Dict[str, Any]:
    """
    Strict Anti-CGI / Anti-Drawing / Anti-Portrait photographic authenticity filter.
    Returns {accepted: bool, score: float, reject_reason: str | None, signals: list[str]}.
    """
    profile = AIRCRAFT_DISCOVERY_PROFILES.get(aircraft_id)
    if profile is None:
        return {"accepted": False, "score": 0.0, "reject_reason": f"unknown_aircraft:{aircraft_id}", "signals": []}

    clean_title = _strip_html(title)
    clean_desc = _strip_html(description)
    combined = f"{clean_title} {clean_desc} {url}".strip()
    lower_combined = combined.lower()
    lower_mime = (mime or "").lower()
    lower_url = (url or "").lower()

    # 1. File format / MIME filter
    if lower_mime and not any(m in lower_mime for m in ("image/jpeg", "image/jpg", "image/png", "image/webp")):
        return {"accepted": False, "score": 0.0, "reject_reason": f"unsupported_mime:{lower_mime}", "signals": []}
    if any(lower_url.endswith(ext) for ext in (".svg", ".gif", ".pdf", ".tif", ".tiff", ".ogv", ".webm", ".mp4")):
        return {"accepted": False, "score": 0.0, "reject_reason": "non_photo_file_extension", "signals": []}

    # 2. Strict Anti-CGI / Anti-Drawing / Anti-Toy filter
    for label, pat in ANTI_CGI_REJECT_PATTERNS:
        if pat.search(combined):
            return {"accepted": False, "score": 0.0, "reject_reason": f"anti_cgi_rejected:{label}", "signals": []}

    # 3. Non-exterior / portrait / ground ceremony filter
    for label, pat in NON_EXTERIOR_REJECT_PATTERNS:
        if pat.search(combined):
            return {"accepted": False, "score": 0.0, "reject_reason": f"non_exterior_rejected:{label}", "signals": []}

    # 4. Aircraft identity match (prevents e.g. 'Lens: 35' matching F-35)
    id_tokens = profile["required_identity_tokens"]
    if not any(tok in lower_combined for tok in id_tokens):
        return {"accepted": False, "score": 0.0, "reject_reason": "aircraft_identity_mismatch", "signals": []}

    # 5. Resolution & aspect ratio guard (if dimensions known)
    if width > 0 and height > 0:
        if width < 400 or height < 240:
            return {"accepted": False, "score": 0.0, "reject_reason": f"low_resolution:{width}x{height}", "signals": []}
        aspect = width / float(height)
        if aspect < 0.65 or aspect > 2.8:
            return {"accepted": False, "score": 0.0, "reject_reason": f"extreme_aspect:{aspect:.2f}", "signals": []}

    # 6. License check
    lic_text = f"{license_str} {source}".strip()
    is_pd = bool(PUBLIC_DOMAIN_LICENSE_RE.search(lic_text)) or source == "nasa_images_api"
    is_cc = bool(PERMISSIVE_CC_LICENSE_RE.search(lic_text))
    if not is_pd and not is_cc:
        return {"accepted": False, "score": 0.0, "reject_reason": f"non_open_license:{license_str or 'unknown'}", "signals": []}

    # 7. Authenticity & framing quality scoring
    score = 50.0
    signals: List[str] = []
    if is_pd:
        score += 18.0
        signals.append("public_domain_or_usgov")
    else:
        score += 6.0
        signals.append("permissive_cc")

    for label, pat, bonus in POSITIVE_PROVENANCE_PATTERNS:
        if pat.search(combined):
            score += bonus
            signals.append(label)

    if "jpeg" in lower_mime or lower_url.endswith(".jpg") or lower_url.endswith(".jpeg"):
        score += 6.0
        signals.append("jpeg_photo")

    if width > 0 and height > 0:
        aspect = width / float(height)
        if 1.15 <= aspect <= 2.05:
            score += 6.0
            signals.append("landscape_framing")
        elif aspect < 1.0:
            score -= 8.0
            signals.append("portrait_framing_penalty")
        if width >= 1200:
            score += 4.0
            signals.append("high_res_source")

    if re.search(r"\b(?:museum|static\s+display|hangar|modified|cropped|black\s+and\s+white|b&w)\b", lower_combined):
        score -= 14.0
        signals.append("static_or_modified_penalty")

    return {
        "accepted": True,
        "score": round(_clamp(score, 0.0, 100.0), 2),
        "reject_reason": None,
        "signals": signals,
    }


def _http_get_bytes(url: str, timeout: float = 20.0, retries: int = 2) -> bytes:
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                retry_after = exc.headers.get("Retry-After")
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * (attempt + 1))
                time.sleep(min(delay, 6.0))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _query_nasa_candidates(aircraft_id: str) -> List[Dict[str, Any]]:
    profile = AIRCRAFT_DISCOVERY_PROFILES[aircraft_id]
    candidates: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for query in profile["nasa_queries"]:
        url = "https://images-api.nasa.gov/search?" + urllib.parse.urlencode(
            {"q": query, "media_type": "image", "page_size": 16}
        )
        try:
            payload = json.loads(_http_get_bytes(url, timeout=15.0).decode("utf-8"))
        except Exception:
            continue
        for item in payload.get("collection", {}).get("items", []):
            data_list = item.get("data", [])
            links = item.get("links", [])
            if not data_list or not links:
                continue
            meta = data_list[0]
            nasa_id = str(meta.get("nasa_id", "")).strip()
            if not nasa_id or nasa_id in seen_ids:
                continue
            seen_ids.add(nasa_id)
            img_href = ""
            for lnk in links:
                if lnk.get("render") == "image" or lnk.get("rel") == "preview":
                    img_href = str(lnk.get("href", ""))
                    break
            if not img_href:
                continue
            # Prefer NASA ~medium.jpg when thumb is returned for clean detail
            download_url = img_href.replace("~thumb.jpg", "~medium.jpg")
            candidates.append(
                {
                    "source": "nasa_images_api",
                    "source_id": nasa_id,
                    "title": _strip_html(str(meta.get("title", nasa_id))),
                    "description": _strip_html(str(meta.get("description", ""))),
                    "download_url": download_url,
                    "fallback_url": img_href,
                    "info_url": f"https://images.nasa.gov/details/{urllib.parse.quote(nasa_id)}",
                    "license": "Public domain (NASA / US Government)",
                    "credit": _strip_html(
                        str(meta.get("secondary_creator") or meta.get("photographer") or meta.get("center") or "NASA")
                    ),
                    "mime": "image/jpeg" if download_url.lower().endswith((".jpg", ".jpeg")) else "image/png",
                    "width": 1280,
                    "height": 853,
                }
            )
    return candidates


def _parse_wikimedia_pages(pages: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for page in pages.values():
        title = str(page.get("title", "")).strip()
        ii_list = page.get("imageinfo", [])
        if not title or not ii_list:
            continue
        ii = ii_list[0]
        ext = ii.get("extmetadata", {})
        lic = _strip_html(str(ext.get("LicenseShortName", {}).get("value", "")))
        desc = _strip_html(str(ext.get("ImageDescription", {}).get("value", "")))
        artist = _strip_html(str(ext.get("Artist", {}).get("value", "")))
        credit = _strip_html(str(ext.get("Credit", {}).get("value", ""))) or artist or "Wikimedia Commons"
        thumb_url = str(ii.get("thumburl", "") or ii.get("url", ""))
        orig_url = str(ii.get("url", "") or thumb_url)
        if not thumb_url:
            continue
        out.append(
            {
                "source": "wikimedia_commons",
                "source_id": title,
                "title": title.removeprefix("File:"),
                "description": desc,
                "download_url": thumb_url,
                "fallback_url": orig_url,
                "info_url": str(ii.get("descriptionurl", f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(title)}")),
                "license": lic or "Unknown",
                "credit": credit[:120],
                "mime": str(ii.get("mime", "")),
                "width": int(ii.get("width", 0) or 0),
                "height": int(ii.get("height", 0) or 0),
            }
        )
    return out


def _query_wikimedia_candidates(aircraft_id: str) -> List[Dict[str, Any]]:
    profile = AIRCRAFT_DISCOVERY_PROFILES[aircraft_id]
    candidates: List[Dict[str, Any]] = []
    seen_titles: set[str] = set()

    for cat in profile["wikimedia_categories"]:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": cat,
                "gcmtype": "file",
                "gcmlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
                "iiurlwidth": 640,
                "format": "json",
            }
        )
        try:
            payload = json.loads(_http_get_bytes(url, timeout=15.0).decode("utf-8"))
        except Exception:
            continue
        for c in _parse_wikimedia_pages(payload.get("query", {}).get("pages", {})):
            if c["source_id"] not in seen_titles:
                seen_titles.add(c["source_id"])
                candidates.append(c)

    for q in profile["wikimedia_queries"]:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": q,
                "gsrlimit": 20,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
                "iiurlwidth": 640,
                "format": "json",
            }
        )
        try:
            payload = json.loads(_http_get_bytes(url, timeout=15.0).decode("utf-8"))
        except Exception:
            continue
        for c in _parse_wikimedia_pages(payload.get("query", {}).get("pages", {})):
            if c["source_id"] not in seen_titles:
                seen_titles.add(c["source_id"])
                candidates.append(c)

    return candidates


def _load_cache_manifest(cache_dir: Path) -> Dict[str, Any]:
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"schema_version": SCHEMA_VERSION, "aircraft": {}}


def _save_cache_manifest(cache_dir: Path, manifest: Dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def scan_real_aircraft_photos(
    aircraft_id: str,
    max_photos: int = 4,
    cache_dir: Optional[str | Path] = None,
    offline: bool = False,
    polite_delay_s: float = 0.35,
) -> Dict[str, Any]:
    """
    Stage 1 Discovery: Scan official NASA Images API & Wikimedia Commons for
    verified public-domain exterior aircraft photographs, filter out CGI/drawings/
    portraits/grayscale scans, deduplicate via SHA-256 + 64-bit dHash, and cache
    downloaded bytes outside the git repository (`~/.cache/teleion-photo-setpoints`).
    """
    if aircraft_id not in AIRCRAFT_DISCOVERY_PROFILES:
        raise ValueError(f"Unsupported aircraft_id: {aircraft_id}")

    cache_root = get_default_cache_dir(cache_dir)
    ac_cache_dir = cache_root / aircraft_id
    manifest = _load_cache_manifest(cache_root)

    if offline:
        cached_entries = manifest.get("aircraft", {}).get(aircraft_id, [])
        verified: List[Dict[str, Any]] = []
        for entry in cached_entries:
            local_file = ac_cache_dir / entry["cache_filename"]
            if local_file.exists():
                rec = dict(entry)
                rec["local_path"] = str(local_file)
                verified.append(rec)
            if len(verified) >= max_photos:
                break
        return {
            "aircraft_id": aircraft_id,
            "mode": "offline_cache",
            "candidates_inspected": len(cached_entries),
            "accepted_after_metadata_filter": len(cached_entries),
            "rejected_counts": {},
            "verified_photos": verified,
        }

    ac_cache_dir.mkdir(parents=True, exist_ok=True)
    raw_candidates = _query_nasa_candidates(aircraft_id) + _query_wikimedia_candidates(aircraft_id)

    scored: List[Dict[str, Any]] = []
    rejected_counts: Dict[str, int] = {}
    for cand in raw_candidates:
        verdict = classify_photo_candidate(
            title=cand["title"],
            description=cand["description"],
            url=cand["download_url"],
            mime=cand["mime"],
            width=cand["width"],
            height=cand["height"],
            license_str=cand["license"],
            aircraft_id=aircraft_id,
            source=cand["source"],
        )
        if not verdict["accepted"]:
            reason = str(verdict["reject_reason"] or "rejected")
            rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            continue
        item = dict(cand)
        item["authenticity_score"] = verdict["score"]
        item["authenticity_signals"] = verdict["signals"]
        scored.append(item)

    # Sort highest authenticity first; reserve priority diversity between NASA & Wikimedia
    nasa_pool = sorted(
        [c for c in scored if c["source"] == "nasa_images_api"],
        key=lambda x: (-x["authenticity_score"], x["source_id"]),
    )
    wiki_pool = sorted(
        [c for c in scored if c["source"] != "nasa_images_api"],
        key=lambda x: (-x["authenticity_score"], x["source_id"]),
    )
    ordered_pool: List[Dict[str, Any]] = []
    # Interleave up to 2 NASA + Wikimedia so NASA Dryden/KSC & USAF/USN both contribute
    ni = wi = 0
    while ni < len(nasa_pool) or wi < len(wiki_pool):
        if ni < len(nasa_pool) and (ni < 2 or wi >= len(wiki_pool)):
            ordered_pool.append(nasa_pool[ni])
            ni += 1
        elif wi < len(wiki_pool):
            ordered_pool.append(wiki_pool[wi])
            wi += 1
        elif ni < len(nasa_pool):
            ordered_pool.append(nasa_pool[ni])
            ni += 1

    # Load existing cache index by source_id to avoid re-downloading identical images
    existing_by_id: Dict[str, Dict[str, Any]] = {
        e["source_id"]: e for e in manifest.get("aircraft", {}).get(aircraft_id, [])
    }

    verified_photos: List[Dict[str, Any]] = []
    seen_sha256: set[str] = set()
    seen_dhashes: List[str] = []

    for cand in ordered_pool:
        if len(verified_photos) >= max_photos:
            break

        # Reuse cached file if already downloaded
        cached = existing_by_id.get(cand["source_id"])
        raw_bytes: Optional[bytes] = None
        if cached:
            local_file = ac_cache_dir / cached["cache_filename"]
            if local_file.exists():
                raw_bytes = local_file.read_bytes()

        if raw_bytes is None:
            try:
                raw_bytes = _http_get_bytes(cand["download_url"], timeout=20.0, retries=2)
                if polite_delay_s > 0:
                    time.sleep(polite_delay_s)
            except Exception:
                # Fallback URL (e.g. NASA preview or Wikimedia full URL)
                try:
                    raw_bytes = _http_get_bytes(cand["fallback_url"], timeout=20.0, retries=1)
                    if polite_delay_s > 0:
                        time.sleep(polite_delay_s)
                except Exception:
                    rejected_counts["download_error"] = rejected_counts.get("download_error", 0) + 1
                    continue

        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in seen_sha256:
            rejected_counts["duplicate_sha256"] = rejected_counts.get("duplicate_sha256", 0) + 1
            continue

        try:
            rgb_grid = decode_image_to_rgb_grid(raw_bytes, max_dim=256)
        except Exception:
            rejected_counts["decode_error"] = rejected_counts.get("decode_error", 0) + 1
            continue

        ok_px, sanity_reason = check_photo_pixel_sanity(rgb_grid)
        if not ok_px:
            key = sanity_reason.split(":")[0]
            rejected_counts[f"pixel_sanity:{key}"] = rejected_counts.get(f"pixel_sanity:{key}", 0) + 1
            continue

        dhash = compute_dhash_hex(rgb_grid)
        if any(dhash_hamming_distance(dhash, prev) <= 6 for prev in seen_dhashes):
            rejected_counts["duplicate_perceptual_dhash"] = (
                rejected_counts.get("duplicate_perceptual_dhash", 0) + 1
            )
            continue

        seen_sha256.add(sha)
        seen_dhashes.append(dhash)

        ext = ".png" if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        cache_filename = f"{aircraft_id}_{sha[:12]}{ext}"
        local_file = ac_cache_dir / cache_filename
        if not local_file.exists():
            local_file.write_bytes(raw_bytes)

        record = {
            "aircraft_id": aircraft_id,
            "source": cand["source"],
            "source_id": cand["source_id"],
            "title": cand["title"][:160],
            "source_url": cand["download_url"],
            "info_url": cand["info_url"],
            "license": cand["license"],
            "credit": cand["credit"],
            "native_resolution": [cand["width"], cand["height"]],
            "bytes_size": len(raw_bytes),
            "sha256": sha,
            "dhash_hex": dhash,
            "authenticity_score": cand["authenticity_score"],
            "authenticity_signals": cand["authenticity_signals"],
            "cache_filename": cache_filename,
            "local_path": str(local_file),
            "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        verified_photos.append(record)

    # Persist lightweight cache manifest (strip local_path so manifest stays portable)
    manifest.setdefault("aircraft", {})[aircraft_id] = [
        {k: v for k, v in rec.items() if k != "local_path"} for rec in verified_photos
    ]
    manifest["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _save_cache_manifest(cache_root, manifest)

    return {
        "aircraft_id": aircraft_id,
        "mode": "live_api_scan",
        "candidates_inspected": len(raw_candidates),
        "accepted_after_metadata_filter": len(scored),
        "rejected_counts": dict(sorted(rejected_counts.items())),
        "verified_photos": verified_photos,
    }


# ---------------------------------------------------------------------------
# Stage 2: Multi-Feature Computer-Vision Feature/Facet/Edge/Material Extractor
# ---------------------------------------------------------------------------


def _rgb_to_oklab_and_luma(
    r: float, g: float, b: float
) -> Tuple[float, float, float, float, float]:
    """Exact Björn Ottosson OKLab (L, a, b, C) + linear luminance Y."""
    rl = _SRGB_LUT[int(_clamp01(r) * 255.0 + 0.5)]
    gl = _SRGB_LUT[int(_clamp01(g) * 255.0 + 0.5)]
    bl = _SRGB_LUT[int(_clamp01(b) * 255.0 + 0.5)]
    y_lin = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl

    l_v = 0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl
    m_v = 0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl
    s_v = 0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl

    l_c = l_v ** (1.0 / 3.0) if l_v > 0.0 else 0.0
    m_c = m_v ** (1.0 / 3.0) if m_v > 0.0 else 0.0
    s_c = s_v ** (1.0 / 3.0) if s_v > 0.0 else 0.0

    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_ok = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    C = math.hypot(a, b_ok)
    return L, a, b_ok, C, y_lin


def _box_mean_separable(arr: List[float], w: int, h: int, radius: int) -> List[float]:
    """Exact O(W*H) separable box filter (2*radius+1 window)."""
    tmp = [0.0] * (w * h)
    out = [0.0] * (w * h)
    # Horizontal pass
    for y in range(h):
        row_off = y * w
        prefix = [0.0] * (w + 1)
        acc = 0.0
        for x in range(w):
            acc += arr[row_off + x]
            prefix[x + 1] = acc
        for x in range(w):
            x0 = max(0, x - radius)
            x1 = min(w, x + radius + 1)
            tmp[row_off + x] = (prefix[x1] - prefix[x0]) / float(x1 - x0)
    # Vertical pass
    for x in range(w):
        prefix = [0.0] * (h + 1)
        acc = 0.0
        for y in range(h):
            acc += tmp[y * w + x]
            prefix[y + 1] = acc
        for y in range(h):
            y0 = max(0, y - radius)
            y1 = min(h, y + radius + 1)
            out[y * w + x] = (prefix[y1] - prefix[y0]) / float(y1 - y0)
    return out


def _fft_1d_radix2(vec: List[complex]) -> List[complex]:
    """Iterative Cooley-Tukey radix-2 FFT (pure Python stdlib, power-of-2 length)."""
    n = len(vec)
    a = list(vec)
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def _compute_2d_radial_spectral_features(
    l_flat: List[float],
    w: int,
    h: int,
    bbox: Tuple[int, int, int, int],
) -> Dict[str, float]:
    """
    Crop foreground aircraft bounding box, resample to 64x64 with 2D Hann window,
    compute exact 2D separable radix-2 FFT radial PSD, frequency energy bands
    (low/mid/high), micro_hf_ratio, and 1/f^beta roughness slope `spectral_beta`.
    """
    x0, y0, x1, y1 = bbox
    bw = max(8, x1 - x0 + 1)
    bh = max(8, y1 - y0 + 1)
    N = 64

    # Resample foreground ROI to 64x64 bilinear
    patch = [0.0] * (N * N)
    for py in range(N):
        fy = y0 + (py + 0.5) * bh / N
        iy = min(h - 2, max(0, int(fy)))
        ty = _clamp01(fy - iy)
        row0 = iy * w
        row1 = (iy + 1) * w
        for px in range(N):
            fx = x0 + (px + 0.5) * bw / N
            ix = min(w - 2, max(0, int(fx)))
            tx = _clamp01(fx - ix)
            v00 = l_flat[row0 + ix]
            v10 = l_flat[row0 + ix + 1]
            v01 = l_flat[row1 + ix]
            v11 = l_flat[row1 + ix + 1]
            v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
            patch[py * N + px] = v

    mean_p = sum(patch) / float(N * N)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (N - 1))) for i in range(N)]

    # 2D separable FFT: rows then cols
    rows_fft: List[List[complex]] = []
    for py in range(N):
        wy = hann[py]
        base = py * N
        row_c = [complex((patch[base + px] - mean_p) * wy * hann[px], 0.0) for px in range(N)]
        rows_fft.append(_fft_1d_radix2(row_c))

    cols_fft: List[List[complex]] = []
    for px in range(N):
        col_c = [rows_fft[py][px] for py in range(N)]
        cols_fft.append(_fft_1d_radix2(col_c))

    # Radial power spectrum bins r = 1..31
    radial_sum = [0.0] * 32
    radial_cnt = [0] * 32
    e_low = e_mid = e_high = 0.0
    for ky in range(N):
        fy = ky if ky <= 32 else ky - N
        for kx in range(N):
            fx = kx if kx <= 32 else kx - N
            if fx == 0 and fy == 0:
                continue
            r = math.hypot(fx, fy)
            if r > 31.5:
                continue
            val = cols_fft[kx][ky]
            pwr = (val.real * val.real + val.imag * val.imag) / float((N * N) ** 2)
            ri = min(31, max(1, int(round(r))))
            radial_sum[ri] += pwr
            radial_cnt[ri] += 1
            if r < 4.0:
                e_low += pwr
            elif r < 14.0:
                e_mid += pwr
            else:
                e_high += pwr

    total_ac = max(1e-12, e_low + e_mid + e_high)
    b_low = e_low / total_ac
    b_mid = e_mid / total_ac
    b_high = e_high / total_ac
    micro_hf_ratio = b_high / max(1e-6, b_low + b_mid)

    # Power-law roughness slope spectral_beta (1 / f^beta) over k in [2, 26]
    xs: List[float] = []
    ys: List[float] = []
    for k in range(2, 27):
        if radial_cnt[k] > 0:
            p_mean = radial_sum[k] / radial_cnt[k]
            if p_mean > 1e-15:
                xs.append(math.log10(float(k)))
                ys.append(math.log10(p_mean))

    spectral_beta = 2.0
    if len(xs) >= 5:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        if den > 1e-12:
            slope = num / den
            spectral_beta = _clamp(-slope, 0.2, 5.5)

    return {
        "spectral_band_low": round(b_low, 5),
        "spectral_band_mid": round(b_mid, 5),
        "spectral_band_high": round(b_high, 5),
        "micro_hf_ratio": round(micro_hf_ratio, 5),
        "spectral_beta": round(spectral_beta, 4),
    }


def extract_photo_feature_signature(
    rgb_grid: Sequence[Sequence[Tuple[float, float, float]]],
    exclude_hud_bottom_left: bool = False,
) -> Dict[str, Any]:
    """
    Stage 2 Multi-Feature Computer-Vision Extractor (foreground-focused,
    center-weighted + sky/backdrop-masked).

    Extracts:
      1. Facet & Edge Geometry (`edge_density_fine`, `edge_density_coarse`,
         `crease_ridge_energy_frac`, `edge_orientation_hist_8`, `corner_density`)
      2. Multi-Scale Spectral & Texture Richness (`spectral_band_low/mid/high`,
         `micro_hf_ratio`, `spectral_beta`, `mean_coherence`, `dominant_angle_deg`)
      3. Physical Material & Lighting Signature (OKLab `L*`, `a*`, `b*`, `C*`,
         `saturation_ratio_p90`, `p99_to_p50_luma_ratio`, `highlight_kurtosis`,
         `shadow_depth_p05`, `shannon_entropy_bits`, `rms_local_contrast`)
    """
    h = len(rgb_grid)
    w = len(rgb_grid[0]) if h else 0
    if h < 16 or w < 16:
        raise ValueError(f"Image too small for feature extraction: {w}x{h}")
    total_px = w * h

    # 1. Convert RGB -> OKLab (L, a, b, C) & linear luminance Y
    l_flat = [0.0] * total_px
    a_flat = [0.0] * total_px
    b_flat = [0.0] * total_px
    c_flat = [0.0] * total_px
    y_flat = [0.0] * total_px
    for y in range(h):
        row = rgb_grid[y]
        off = y * w
        for x in range(w):
            r, g, b = row[x]
            L, a, b_ok, C, y_lin = _rgb_to_oklab_and_luma(r, g, b)
            idx = off + x
            l_flat[idx] = L
            a_flat[idx] = a
            b_flat[idx] = b_ok
            c_flat[idx] = C
            y_flat[idx] = y_lin

    # 2. Fine Sobel gradients (scale = 1) on perceptual L*
    gx1 = [0.0] * total_px
    gy1 = [0.0] * total_px
    mag1 = [0.0] * total_px
    gxx = [0.0] * total_px
    gyy = [0.0] * total_px
    gxy = [0.0] * total_px
    for y in range(1, h - 1):
        rm1 = (y - 1) * w
        r0 = y * w
        rp1 = (y + 1) * w
        for x in range(1, w - 1):
            tl = l_flat[rm1 + x - 1]
            tc = l_flat[rm1 + x]
            tr = l_flat[rm1 + x + 1]
            ml = l_flat[r0 + x - 1]
            mr = l_flat[r0 + x + 1]
            bl = l_flat[rp1 + x - 1]
            bc = l_flat[rp1 + x]
            br = l_flat[rp1 + x + 1]
            gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25
            gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25
            idx = r0 + x
            gx1[idx] = gx
            gy1[idx] = gy
            mag1[idx] = math.hypot(gx, gy)
            gxx[idx] = gx * gx
            gyy[idx] = gy * gy
            gxy[idx] = gx * gy

    # 3. Foreground Aircraft Masking (Sky/Backdrop Separation + Center Prior)
    local_edge = _box_mean_separable(mag1, w, h, radius=3)

    def _median_oklab(indices: List[int]) -> Tuple[float, float, float]:
        if not indices:
            return (0.5, 0.0, 0.0)
        ls = sorted(l_flat[i] for i in indices)
        as_ = sorted(a_flat[i] for i in indices)
        bs = sorted(b_flat[i] for i in indices)
        return (_quantile(ls, 0.5), _quantile(as_, 0.5), _quantile(bs, 0.5))

    top_idx = [y * w + x for y in range(max(1, int(0.10 * h))) for x in range(0, w, 2)]
    bot_idx = [
        y * w + x
        for y in range(int(0.90 * h), h)
        for x in range(int(0.45 * w) if exclude_hud_bottom_left else 0, w, 2)
    ]
    side_idx = [
        y * w + x
        for y in range(int(0.10 * h), int(0.82 * h), 2)
        for x in (list(range(0, max(1, int(0.06 * w)))) + list(range(int(0.94 * w), w)))
    ]
    bg_clusters = [_median_oklab(top_idx), _median_oklab(bot_idx), _median_oklab(side_idx)]

    fg_scores = [0.0] * total_px
    hud_x_cut = int(0.43 * w)
    hud_y_cut = int(0.77 * h)
    inv_w = 1.0 / float(w)
    inv_h = 1.0 / float(h)
    for y in range(2, h - 2):
        yn = (y * inv_h - 0.50) / 0.28
        row_off = y * w
        if y > int(0.95 * h):
            continue
        for x in range(2, w - 2):
            if exclude_hud_bottom_left and x < hud_x_cut and y >= hud_y_cut:
                continue
            xn = (x * inv_w - 0.50) / 0.34
            g_center = math.exp(-0.5 * (xn * xn + yn * yn))
            idx = row_off + x
            L = l_flat[idx]
            a = a_flat[idx]
            b_ok = b_flat[idx]
            # Minimum OKLab perceptual distance to border sky/backdrop clusters
            d_bg = 9.9
            for bL, ba, bb in bg_clusters:
                d = math.sqrt((L - bL) ** 2 + 1.6 * ((a - ba) ** 2 + (b_ok - bb) ** 2))
                if d < d_bg:
                    d_bg = d
            color_fg = _clamp01((d_bg - 0.035) / 0.14)
            edge_fg = _clamp01(local_edge[idx] / 0.075)
            fg_scores[idx] = g_center * (0.16 + 0.84 * color_fg) + 0.45 * g_center * edge_fg

    # Adaptive foreground selection targeting 14%..52% of frame
    nonzero_scores = sorted(s for s in fg_scores if s > 0.0)
    if not nonzero_scores:
        fg_indices = [y * w + x for y in range(h // 4, 3 * h // 4) for x in range(w // 4, 3 * w // 4)]
    else:
        thr_hi = _quantile(nonzero_scores, 0.68)
        thr_lo = _quantile(nonzero_scores, 0.50)
        thr = _clamp(thr_hi, 0.28, 0.72)
        fg_indices = [i for i, s in enumerate(fg_scores) if s >= thr]
        min_px = int(0.14 * total_px)
        max_px = int(0.54 * total_px)
        if len(fg_indices) < min_px:
            thr_adapt = _quantile(nonzero_scores, max(0.0, 1.0 - min_px / float(len(nonzero_scores))))
            fg_indices = [i for i, s in enumerate(fg_scores) if s >= thr_adapt]
        elif len(fg_indices) > max_px:
            thr_adapt = _quantile(nonzero_scores, max(0.0, 1.0 - max_px / float(len(nonzero_scores))))
            fg_indices = [i for i, s in enumerate(fg_scores) if s >= thr_adapt]
        if not fg_indices:
            fg_indices = [i for i, s in enumerate(fg_scores) if s >= thr_lo]

    fg_count = max(1, len(fg_indices))
    fg_coverage = fg_count / float(total_px)

    # Compute foreground bounding box (with 6% padding for 2D FFT ROI)
    xs_fg = [i % w for i in fg_indices]
    ys_fg = [i // w for i in fg_indices]
    pad_x = max(2, int(0.04 * w))
    pad_y = max(2, int(0.04 * h))
    bbox = (
        max(0, min(xs_fg) - pad_x),
        max(0, min(ys_fg) - pad_y),
        min(w - 1, max(xs_fg) + pad_x),
        min(h - 1, max(ys_fg) + pad_y),
    )

    # 4. Coarse Sobel gradients (scale = 2 on 3x3 smoothed L*)
    l_smooth = _box_mean_separable(l_flat, w, h, radius=1)
    mag2_fg: List[float] = []
    for idx in fg_indices:
        y = idx // w
        x = idx % w
        if 2 <= y < h - 2 and 2 <= x < w - 2:
            rm2 = (y - 2) * w
            r0 = y * w
            rp2 = (y + 2) * w
            gx2 = (
                -l_smooth[rm2 + x - 2] + l_smooth[rm2 + x + 2]
                - 2.0 * l_smooth[r0 + x - 2] + 2.0 * l_smooth[r0 + x + 2]
                - l_smooth[rp2 + x - 2] + l_smooth[rp2 + x + 2]
            ) * 0.25
            gy2 = (
                -l_smooth[rm2 + x - 2] - 2.0 * l_smooth[rm2 + x] - l_smooth[rm2 + x + 2]
                + l_smooth[rp2 + x - 2] + 2.0 * l_smooth[rp2 + x] + l_smooth[rp2 + x + 2]
            ) * 0.25
            mag2_fg.append(math.hypot(gx2, gy2))

    # 5. Facet & Edge Geometry metrics
    fg_mag1 = [mag1[i] for i in fg_indices]
    edge_density_fine = sum(1 for m in fg_mag1 if m > 0.065) / float(fg_count)
    edge_density_coarse = (
        sum(1 for m in mag2_fg if m > 0.055) / float(max(1, len(mag2_fg)))
    )

    # Top-5% crisp crease/ridge gradient energy fraction
    sorted_mag1 = sorted(fg_mag1)
    total_grad_e = sum(sorted_mag1)
    top5_start = max(0, int(0.95 * len(sorted_mag1)))
    crease_ridge_energy_frac = (
        sum(sorted_mag1[top5_start:]) / total_grad_e if total_grad_e > 1e-9 else 0.0
    )

    # 8-bin Edge Orientation Histogram (EOH) over [0, 180 deg)
    eoh_bins = [0.0] * 8
    for idx in fg_indices:
        m = mag1[idx]
        if m > 0.025:
            # Edge tangent angle (perpendicular to gradient) in [0, 180)
            ang = (math.degrees(math.atan2(gy1[idx], gx1[idx])) + 90.0) % 180.0
            b_idx = int(((ang + 11.25) % 180.0) // 22.5)
            eoh_bins[b_idx] += m * max(0.1, fg_scores[idx])
    eoh_sum = sum(eoh_bins)
    if eoh_sum > 1e-9:
        eoh_norm = [v / eoh_sum for v in eoh_bins]
    else:
        eoh_norm = [0.125] * 8
    eoh_entropy_bits = -sum(p * math.log2(p) for p in eoh_norm if p > 1e-12)
    eoh_dom_bin = max(range(8), key=lambda i: eoh_norm[i])
    eoh_dominant_angle_deg = eoh_dom_bin * 22.5

    # 6. Shi-Tomasi Corner-Junction Density (3x3 window) & Structure-Tensor Coherence (5x5 window)
    ixx3 = _box_mean_separable(gxx, w, h, radius=1)
    iyy3 = _box_mean_separable(gyy, w, h, radius=1)
    ixy3 = _box_mean_separable(gxy, w, h, radius=1)

    corner_hits = 0
    for idx in fg_indices:
        tr = ixx3[idx] + iyy3[idx]
        disc = math.sqrt(max(0.0, (ixx3[idx] - iyy3[idx]) ** 2 + 4.0 * ixy3[idx] * ixy3[idx]))
        lam_min = 0.5 * (tr - disc)
        if lam_min > 0.0012:
            corner_hits += 1
    corner_density = corner_hits / float(fg_count)

    jxx5 = _box_mean_separable(gxx, w, h, radius=2)
    jyy5 = _box_mean_separable(gyy, w, h, radius=2)
    jxy5 = _box_mean_separable(gxy, w, h, radius=2)

    coh_num = coh_den = 0.0
    sum_jxx = sum_jyy = sum_jxy = 0.0
    for idx in fg_indices:
        a_j = jxx5[idx]
        b_j = jyy5[idx]
        c_j = jxy5[idx]
        tr = a_j + b_j
        if tr > 1e-5:
            coh = math.sqrt(max(0.0, (a_j - b_j) ** 2 + 4.0 * c_j * c_j)) / tr
            coh_num += coh * tr
            coh_den += tr
            sum_jxx += a_j
            sum_jyy += b_j
            sum_jxy += c_j
    mean_coherence = coh_num / coh_den if coh_den > 1e-12 else 0.0
    dom_rad = 0.5 * math.atan2(2.0 * sum_jxy, sum_jxx - sum_jyy)
    dominant_angle_deg = (math.degrees(dom_rad) + 90.0) % 180.0

    # 7. Multi-Scale 2D FFT Spectral & Texture Richness
    spectral = _compute_2d_radial_spectral_features(l_flat, w, h, bbox)

    # 8. Physical Material & Lighting Signature (OKLab + Specular + Entropy + Micro-Contrast)
    fg_L = sorted(l_flat[i] for i in fg_indices)
    fg_a = sorted(a_flat[i] for i in fg_indices)
    fg_b = sorted(b_flat[i] for i in fg_indices)
    fg_C = sorted(c_flat[i] for i in fg_indices)
    fg_Y = sorted(y_flat[i] for i in fg_indices)
    fg_sat = sorted(c_flat[i] / max(0.08, l_flat[i]) for i in fg_indices)

    oklab_L_median = _quantile(fg_L, 0.50)
    oklab_L_iqr = _quantile(fg_L, 0.75) - _quantile(fg_L, 0.25)
    oklab_chroma_median = _quantile(fg_C, 0.50)
    oklab_chroma_p90 = _quantile(fg_C, 0.90)
    saturation_ratio_p90 = _quantile(fg_sat, 0.90)
    oklab_a_median = _quantile(fg_a, 0.50)
    oklab_b_median = _quantile(fg_b, 0.50)
    shadow_depth_p05 = _quantile(fg_L, 0.05)

    y_p50 = _quantile(fg_Y, 0.50)
    y_p99 = _quantile(fg_Y, 0.99)
    p99_to_p50_luma_ratio = _clamp(y_p99 / max(0.015, y_p50), 1.0, 25.0)

    mean_y = sum(fg_Y) / float(fg_count)
    m2 = sum((v - mean_y) ** 2 for v in fg_Y) / float(fg_count)
    m4 = sum((v - mean_y) ** 4 for v in fg_Y) / float(fg_count)
    highlight_kurtosis = _clamp((m4 / (m2 * m2 + 1e-12)) - 3.0, -2.0, 25.0)

    # 64-bin Shannon entropy on foreground perceptual L*
    hist64 = [0] * 64
    for v in fg_L:
        hist64[min(63, max(0, int(v * 64.0)))] += 1
    shannon_entropy_bits = -sum(
        (c / float(fg_count)) * math.log2(c / float(fg_count)) for c in hist64 if c > 0
    )

    # 5x5 local RMS contrast on L* (O(W*H) via E[L^2] - E[L]^2)
    l_sq = [v * v for v in l_flat]
    mean_l5 = _box_mean_separable(l_flat, w, h, radius=2)
    mean_l5_sq = _box_mean_separable(l_sq, w, h, radius=2)
    var_sum = 0.0
    for idx in fg_indices:
        var_sum += max(0.0, mean_l5_sq[idx] - mean_l5[idx] * mean_l5[idx])
    rms_local_contrast = math.sqrt(var_sum / float(fg_count))

    return {
        "decoded_size": [w, h],
        "foreground_coverage_frac": round(fg_coverage, 4),
        "foreground_bbox": list(bbox),
        # 1. Facet & Edge Geometry
        "edge_density_fine": round(edge_density_fine, 5),
        "edge_density_coarse": round(edge_density_coarse, 5),
        "crease_ridge_energy_frac": round(crease_ridge_energy_frac, 5),
        "corner_density": round(corner_density, 5),
        "edge_orientation_hist_8": [round(v, 5) for v in eoh_norm],
        "eoh_entropy_bits": round(eoh_entropy_bits, 4),
        "eoh_dominant_angle_deg": round(eoh_dominant_angle_deg, 2),
        # 2. Multi-Scale Spectral & Texture Richness
        "spectral_band_low": spectral["spectral_band_low"],
        "spectral_band_mid": spectral["spectral_band_mid"],
        "spectral_band_high": spectral["spectral_band_high"],
        "micro_hf_ratio": spectral["micro_hf_ratio"],
        "spectral_beta": spectral["spectral_beta"],
        "mean_coherence": round(mean_coherence, 5),
        "dominant_angle_deg": round(dominant_angle_deg, 2),
        # 3. Physical Material & Lighting Signature
        "oklab_L_median": round(oklab_L_median, 5),
        "oklab_L_iqr": round(oklab_L_iqr, 5),
        "oklab_chroma_median": round(oklab_chroma_median, 5),
        "oklab_chroma_p90": round(oklab_chroma_p90, 5),
        "saturation_ratio_p90": round(saturation_ratio_p90, 5),
        "oklab_a_median": round(oklab_a_median, 5),
        "oklab_b_median": round(oklab_b_median, 5),
        "p99_to_p50_luma_ratio": round(p99_to_p50_luma_ratio, 4),
        "highlight_kurtosis": round(highlight_kurtosis, 4),
        "shadow_depth_p05": round(shadow_depth_p05, 5),
        "shannon_entropy_bits": round(shannon_entropy_bits, 4),
        "rms_local_contrast": round(rms_local_contrast, 5),
    }


# ---------------------------------------------------------------------------
# Stage 3: Aggregate Fidelity Reference Setpoint Target per Aircraft
# ---------------------------------------------------------------------------


def build_aircraft_setpoint_target(
    aircraft_id: str,
    photo_records_with_signatures: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate N >= 3 verified real aircraft photo signatures into a mathematical
    Fidelity Reference Setpoint Target (`median` + `[p20, p80]` tolerance band)
    complete with source provenance URLs, licenses, and SHA-256 digests.
    """
    if not photo_records_with_signatures:
        raise ValueError(f"Cannot build setpoint for {aircraft_id} with zero photos")

    profile = AIRCRAFT_DISCOVERY_PROFILES.get(
        aircraft_id, {"id": aircraft_id, "designation": aircraft_id.upper(), "name": aircraft_id}
    )
    sigs = [rec["signature"] for rec in photo_records_with_signatures]
    n = len(sigs)

    scalar_targets: Dict[str, Dict[str, float]] = {}
    for key in SETPOINT_SCALAR_METRICS:
        vals = sorted(float(s[key]) for s in sigs)
        mean_v = sum(vals) / float(n)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / float(n))
        p20 = _quantile(vals, 0.20)
        p25 = _quantile(vals, 0.25)
        med = _quantile(vals, 0.50)
        p75 = _quantile(vals, 0.75)
        p80 = _quantile(vals, 0.80)
        scalar_targets[key] = {
            "median": round(med, 5),
            "p20": round(p20, 5),
            "p80": round(p80, 5),
            "iqr": round(p75 - p25, 5),
            "mean": round(mean_v, 5),
            "std": round(std_v, 5),
            "min": round(vals[0], 5),
            "max": round(vals[-1], 5),
        }

    # Aggregate 8-bin Edge Orientation Histogram
    eoh_med = []
    eoh_p20 = []
    eoh_p80 = []
    for b in range(8):
        bvals = sorted(float(s["edge_orientation_hist_8"][b]) for s in sigs)
        eoh_med.append(_quantile(bvals, 0.50))
        eoh_p20.append(round(_quantile(bvals, 0.20), 5))
        eoh_p80.append(round(_quantile(bvals, 0.80), 5))
    eoh_total = sum(eoh_med) or 1.0
    eoh_med = [round(v / eoh_total, 5) for v in eoh_med]

    provenance = []
    for rec in photo_records_with_signatures:
        provenance.append(
            {
                "source": rec.get("source", "unknown"),
                "source_id": rec.get("source_id", ""),
                "title": rec.get("title", ""),
                "source_url": rec.get("source_url", ""),
                "info_url": rec.get("info_url", ""),
                "license": rec.get("license", ""),
                "credit": rec.get("credit", ""),
                "native_resolution": rec.get("native_resolution", [0, 0]),
                "bytes_size": rec.get("bytes_size", 0),
                "sha256": rec.get("sha256", ""),
                "dhash_hex": rec.get("dhash_hex", ""),
                "authenticity_score": rec.get("authenticity_score", 0.0),
                "signature": rec["signature"],
            }
        )

    return {
        "aircraft_id": aircraft_id,
        "designation": profile["designation"],
        "name": profile["name"],
        "photo_count": n,
        "meets_min_n3_quorum": n >= 3,
        "tolerance_band_percentiles": [20, 80],
        "targets": scalar_targets,
        "edge_orientation_hist_8_target": {
            "bin_centers_deg": [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5],
            "median": eoh_med,
            "p20": eoh_p20,
            "p80": eoh_p80,
        },
        "source_photos": provenance,
    }


# ---------------------------------------------------------------------------
# Stage 4: Closed-Loop CG Render vs. Real-Photo Setpoint Critic + Prescriptions
# ---------------------------------------------------------------------------

# Floor normalization scale per metric so tight real-photo bands do not blow up scores
_METRIC_SCALE_FLOOR: Dict[str, float] = {
    "edge_density_fine": 0.045,
    "edge_density_coarse": 0.045,
    "crease_ridge_energy_frac": 0.035,
    "corner_density": 0.025,
    "eoh_entropy_bits": 0.25,
    "spectral_band_low": 0.08,
    "spectral_band_mid": 0.06,
    "spectral_band_high": 0.015,
    "micro_hf_ratio": 0.018,
    "spectral_beta": 0.35,
    "mean_coherence": 0.06,
    "oklab_L_median": 0.08,
    "oklab_L_iqr": 0.05,
    "oklab_chroma_median": 0.016,
    "oklab_chroma_p90": 0.024,
    "saturation_ratio_p90": 0.045,
    "oklab_a_median": 0.014,
    "oklab_b_median": 0.020,
    "p99_to_p50_luma_ratio": 1.6,
    "highlight_kurtosis": 2.0,
    "shadow_depth_p05": 0.06,
    "shannon_entropy_bits": 0.40,
    "rms_local_contrast": 0.016,
}


def _score_scalar_against_band(
    val: float, target: Dict[str, float], scale_floor: float
) -> Tuple[float, str, float]:
    """
    Score a rendered scalar value against a real-photo setpoint [p20, p80] + median.
    Returns (score_0_100, status: 'in_band'|'too_low'|'too_high', normalized_delta).
    """
    med = float(target["median"])
    p20 = float(target["p20"])
    p80 = float(target["p80"])
    band_half = max(0.5 * (p80 - p20), scale_floor * 0.5)
    norm_scale = max(p80 - p20, scale_floor)

    if p20 <= val <= p80:
        # Inside natural photographic variation band: 88..100
        rel_center = abs(val - med) / max(1e-9, band_half)
        score = 100.0 - 12.0 * _clamp01(rel_center)
        return round(score, 2), "in_band", round((val - med) / norm_scale, 3)

    if val < p20:
        dist = p20 - val
        norm_dist = dist / norm_scale
        score = 88.0 * math.exp(-0.55 * norm_dist)
        return round(score, 2), "too_low", round(-norm_dist, 3)

    dist = val - p80
    norm_dist = dist / norm_scale
    score = 88.0 * math.exp(-0.55 * norm_dist)
    return round(score, 2), "too_high", round(norm_dist, 3)


def _generate_prescriptions(
    aircraft_id: str,
    render_sig: Dict[str, Any],
    setpoint: Dict[str, Any],
    metric_audits: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Translate measured render-vs-real-photo deficits into actionable 3D/PBR engine
    auto-mutation prescriptions for `aerospace_detail_escalator.js` &
    `aerospace_pbr_2k_textures.js`.
    """
    targets = setpoint["targets"]
    prescriptions: List[Dict[str, Any]] = []
    engine_deltas: Dict[str, float] = {
        "subdivision_pass_delta": 0,
        "panel_normal_depth_delta": 0.0,
        "rivet_density_delta": 0.0,
        "camo_contrast_scale": 1.0,
        "albedo_saturation_scale": 1.0,
        "roughness_variance_delta": 0.0,
        "specular_env_intensity_delta": 0.0,
    }

    def _add_rx(
        axis: str,
        metric: str,
        severity: str,
        diagnosis: str,
        deltas: Dict[str, float],
        modules: List[str],
    ) -> None:
        t = targets[metric]
        prescriptions.append(
            {
                "axis": axis,
                "severity": severity,
                "metric": metric,
                "render_value": render_sig[metric],
                "target_median": t["median"],
                "target_band_p20_p80": [t["p20"], t["p80"]],
                "deficit_direction": metric_audits[metric]["status"],
                "diagnosis": diagnosis,
                "target_modules": modules,
                "parameter_deltas": deltas,
            }
        )
        for k, v in deltas.items():
            if k in ("camo_contrast_scale", "albedo_saturation_scale"):
                engine_deltas[k] = round(engine_deltas[k] * v, 3)
            elif k == "subdivision_pass_delta":
                engine_deltas[k] = int(max(-1, min(3, engine_deltas[k] + int(v))))
            else:
                engine_deltas[k] = round(engine_deltas[k] + float(v), 3)

    # 1. Material Chroma / Color Cast (catches overly blue/saturated CGI camo vs muted USAF coatings!)
    chr_audit = metric_audits["oklab_chroma_p90"]
    sat_audit = metric_audits["saturation_ratio_p90"]
    b_audit = metric_audits["oklab_b_median"]
    if chr_audit["status"] == "too_high" or sat_audit["status"] == "too_high":
        ratio = targets["oklab_chroma_p90"]["median"] / max(1e-4, float(render_sig["oklab_chroma_p90"]))
        sat_scale = round(_clamp(ratio, 0.30, 0.85), 3)
        sev = "HIGH" if abs(chr_audit["normalized_delta"]) > 1.2 or abs(sat_audit["normalized_delta"]) > 1.2 else "MEDIUM"
        tint_note = (
            " Noticeable blue/cool color cast (OKLab b* shifted negative)."
            if b_audit["status"] == "too_low"
            else ""
        )
        _add_rx(
            axis="material_chroma",
            metric="oklab_chroma_p90",
            severity=sev,
            diagnosis=(
                f"Foreground OKLab chroma P90 ({render_sig['oklab_chroma_p90']:.4f}) exceeds real "
                f"{setpoint['designation']} photo band [{targets['oklab_chroma_p90']['p20']:.4f}, "
                f"{targets['oklab_chroma_p90']['p80']:.4f}]: rendered coating reads overly saturated "
                f"compared to authentic muted military paint/RAM.{tint_note}"
            ),
            deltas={"albedo_saturation_scale": sat_scale},
            modules=["aerospace_pbr_2k_textures.js"],
        )
    elif chr_audit["status"] == "too_low":
        _add_rx(
            axis="material_chroma",
            metric="oklab_chroma_p90",
            severity="LOW",
            diagnosis=(
                f"Foreground OKLab chroma P90 ({render_sig['oklab_chroma_p90']:.4f}) falls below real "
                f"photo band [{targets['oklab_chroma_p90']['p20']:.4f}, {targets['oklab_chroma_p90']['p80']:.4f}]: "
                f"add subtle atmospheric/metallic sky tint and natural weathering warmth."
            ),
            deltas={"albedo_saturation_scale": 1.15},
            modules=["aerospace_pbr_2k_textures.js"],
        )

    # 2. Facet & Edge Geometry (fine/coarse edges, crisp panel creases, corner rivets/hatches)
    ef_audit = metric_audits["edge_density_fine"]
    ec_audit = metric_audits["edge_density_coarse"]
    cn_audit = metric_audits["corner_density"]
    if ef_audit["status"] == "too_low" or ec_audit["status"] == "too_low":
        low_metric = (
            "edge_density_fine"
            if (ef_audit["status"] == "too_low" and (ec_audit["status"] != "too_low" or ef_audit["score"] <= ec_audit["score"]))
            else "edge_density_coarse"
        )
        low_audit = metric_audits[low_metric]
        sev = "HIGH" if low_audit["score"] < 65.0 else "MEDIUM"
        subdiv_d = 2 if ec_audit["status"] == "too_low" and ec_audit["score"] < 60.0 else 1
        norm_d = round(_clamp(0.15 + 0.12 * abs(low_audit["normalized_delta"]), 0.12, 0.45), 3)
        _add_rx(
            axis="edge_facet",
            metric=low_metric,
            severity=sev,
            diagnosis=(
                f"Airframe {low_metric} ({render_sig[low_metric]:.4f}) trails real {setpoint['designation']} "
                f"setpoint band [{targets[low_metric]['p20']:.4f}, {targets[low_metric]['p80']:.4f}]: "
                f"escalate mesh bevel/chine subdivision and sharpen structural crease/panel-seam normal maps."
            ),
            deltas={
                "subdivision_pass_delta": subdiv_d,
                "panel_normal_depth_delta": norm_d,
            },
            modules=["aerospace_detail_escalator.js", "aerospace_pbr_2k_textures.js"],
        )
    if ef_audit["status"] == "too_high":
        sev = "HIGH" if ef_audit["score"] < 60.0 else "MEDIUM"
        _add_rx(
            axis="edge_facet",
            metric="edge_density_fine",
            severity=sev,
            diagnosis=(
                f"Fine edge density ({render_sig['edge_density_fine']:.4f}) overshoots real photo band "
                f"[{targets['edge_density_fine']['p20']:.4f}, {targets['edge_density_fine']['p80']:.4f}]: "
                f"procedural panel seams or surface ribbing are over-embossed; soften normal bump depth."
            ),
            deltas={"panel_normal_depth_delta": -0.18},
            modules=["aerospace_pbr_2k_textures.js"],
        )

    if cn_audit["status"] == "too_low":
        sev = "HIGH" if cn_audit["score"] < 62.0 else "MEDIUM"
        rivet_d = round(_clamp(0.20 + 0.18 * abs(cn_audit["normalized_delta"]), 0.15, 0.65), 3)
        _add_rx(
            axis="edge_facet",
            metric="corner_density",
            severity=sev,
            diagnosis=(
                f"Shi-Tomasi corner-junction density ({render_sig['corner_density']:.4f}) is below real "
                f"aircraft fasteners/hatches/antennas band [{targets['corner_density']['p20']:.4f}, "
                f"{targets['corner_density']['p80']:.4f}]: inject denser rivet rows, maintenance hatches, "
                f"and sensor/pitot junctions."
            ),
            deltas={"rivet_density_delta": rivet_d},
            modules=["aerospace_detail_escalator.js", "aerospace_pbr_2k_textures.js"],
        )

    # 3. Multi-Scale High-Frequency Micro-Texture & Roughness Slope (1/f^beta)
    hf_audit = metric_audits["micro_hf_ratio"]
    beta_audit = metric_audits["spectral_beta"]
    rms_audit = metric_audits["rms_local_contrast"]
    if hf_audit["status"] == "too_low" or beta_audit["status"] == "too_high":
        trig_metric = "micro_hf_ratio" if hf_audit["status"] == "too_low" else "spectral_beta"
        trig_audit = metric_audits[trig_metric]
        sev = "HIGH" if trig_audit["score"] < 62.0 else "MEDIUM"
        rgh_d = round(_clamp(0.10 + 0.08 * abs(trig_audit["normalized_delta"]), 0.08, 0.30), 3)
        riv_d = round(_clamp(0.15 + 0.12 * abs(trig_audit["normalized_delta"]), 0.12, 0.40), 3)
        _add_rx(
            axis="micro_texture_hf",
            metric=trig_metric,
            severity=sev,
            diagnosis=(
                f"High-frequency micro-detail ratio ({render_sig['micro_hf_ratio']:.5f}, "
                f"1/f^beta={render_sig['spectral_beta']:.2f}) is smoother than real photographed skin "
                f"(target micro_hf={targets['micro_hf_ratio']['median']:.5f}, "
                f"beta={targets['spectral_beta']['median']:.2f}): boost 2K PBR micro-grain, "
                f"rivet rows, and weathered roughness variance."
            ),
            deltas={
                "rivet_density_delta": riv_d,
                "roughness_variance_delta": rgh_d,
            },
            modules=["aerospace_pbr_2k_textures.js"],
        )
    elif hf_audit["status"] == "too_high" or beta_audit["status"] == "too_low":
        trig_metric = "micro_hf_ratio" if hf_audit["status"] == "too_high" else "spectral_beta"
        trig_audit = metric_audits[trig_metric]
        sev = "HIGH" if trig_audit["score"] < 55.0 else "MEDIUM"
        _add_rx(
            axis="micro_texture_hf",
            metric=trig_metric,
            severity=sev,
            diagnosis=(
                f"High-frequency spectral energy ({render_sig['micro_hf_ratio']:.5f}, "
                f"1/f^beta={render_sig['spectral_beta']:.2f}) exceeds real photographed skin "
                f"(target micro_hf={targets['micro_hf_ratio']['median']:.5f}, "
                f"beta={targets['spectral_beta']['median']:.2f}): suppress synthetic high-frequency "
                f"sawtooth/normal aliasing via stronger GPU LEADR roughness filtering and softer seam depth."
            ),
            deltas={
                "panel_normal_depth_delta": -0.14,
                "roughness_variance_delta": 0.10,
            },
            modules=["aerospace_pbr_2k_textures.js"],
        )
    if rms_audit["status"] == "too_low":
        _add_rx(
            axis="micro_texture_hf",
            metric="rms_local_contrast",
            severity="MEDIUM",
            diagnosis=(
                f"Local 5x5 RMS micro-contrast ({render_sig['rms_local_contrast']:.4f}) trails real "
                f"weathered aircraft skin [{targets['rms_local_contrast']['p20']:.4f}, "
                f"{targets['rms_local_contrast']['p80']:.4f}]: increase panel-to-panel albedo & "
                f"roughness micro-weathering variance."
            ),
            deltas={"roughness_variance_delta": 0.14, "camo_contrast_scale": 1.16},
            modules=["aerospace_pbr_2k_textures.js"],
        )

    # 4. Specular Highlight Roll-Off & Dynamic Range (Sunlight Metallic Response)
    spec_audit = metric_audits["p99_to_p50_luma_ratio"]
    kurt_audit = metric_audits["highlight_kurtosis"]
    iqr_audit = metric_audits["oklab_L_iqr"]
    if spec_audit["status"] == "too_high":
        sev = "HIGH" if spec_audit["score"] < 62.0 else "MEDIUM"
        env_d = round(-_clamp(0.20 + 0.14 * abs(spec_audit["normalized_delta"]), 0.15, 0.50), 3)
        _add_rx(
            axis="specular_lighting",
            metric="p99_to_p50_luma_ratio",
            severity=sev,
            diagnosis=(
                f"Specular P99/P50 ratio ({render_sig['p99_to_p50_luma_ratio']:.2f}) overshoots real "
                f"photo band [{targets['p99_to_p50_luma_ratio']['p20']:.2f}, "
                f"{targets['p99_to_p50_luma_ratio']['p80']:.2f}]: reduce excessive metallic/glint "
                f"hotspots and widen LEADR/base roughness on matte stealth composite panels."
            ),
            deltas={
                "specular_env_intensity_delta": env_d,
                "roughness_variance_delta": 0.08,
            },
            modules=["aerospace_pbr_2k_textures.js"],
        )
    elif spec_audit["status"] == "too_low":
        sev = "HIGH" if spec_audit["score"] < 62.0 else "MEDIUM"
        env_d = round(_clamp(0.22 + 0.15 * abs(spec_audit["normalized_delta"]), 0.18, 0.55), 3)
        _add_rx(
            axis="specular_lighting",
            metric="p99_to_p50_luma_ratio",
            severity=sev,
            diagnosis=(
                f"Specular dynamic range P99/P50 ({render_sig['p99_to_p50_luma_ratio']:.2f}) falls below "
                f"real sunlight aircraft photography [{targets['p99_to_p50_luma_ratio']['p20']:.2f}, "
                f"{targets['p99_to_p50_luma_ratio']['p80']:.2f}]: boost HDR sun/PMREM grazing specular "
                f"intensity and canopy/leading-edge glint response."
            ),
            deltas={"specular_env_intensity_delta": env_d},
            modules=["aerospace_pbr_2k_textures.js", "aerospace_detail_escalator.js"],
        )
    elif kurt_audit["status"] == "too_high":
        sev = "HIGH" if kurt_audit["score"] < 55.0 else "MEDIUM"
        _add_rx(
            axis="specular_lighting",
            metric="highlight_kurtosis",
            severity=sev,
            diagnosis=(
                f"Highlight kurtosis ({render_sig['highlight_kurtosis']:.2f}) exceeds real photo band "
                f"[{targets['highlight_kurtosis']['p20']:.2f}, {targets['highlight_kurtosis']['p80']:.2f}]: "
                f"broaden specular lobe roughness to soften harsh pinpoint glints."
            ),
            deltas={"specular_env_intensity_delta": -0.22, "roughness_variance_delta": 0.08},
            modules=["aerospace_pbr_2k_textures.js"],
        )
    elif kurt_audit["status"] == "too_low":
        _add_rx(
            axis="specular_lighting",
            metric="highlight_kurtosis",
            severity="LOW",
            diagnosis=(
                f"Highlight kurtosis ({render_sig['highlight_kurtosis']:.2f}) falls below real photo band "
                f"[{targets['highlight_kurtosis']['p20']:.2f}, {targets['highlight_kurtosis']['p80']:.2f}]: "
                f"add sharper clearcoat/metallic leading-edge grazing glints."
            ),
            deltas={"specular_env_intensity_delta": 0.18},
            modules=["aerospace_pbr_2k_textures.js"],
        )

    if iqr_audit["status"] == "too_high":
        _add_rx(
            axis="specular_lighting",
            metric="oklab_L_iqr",
            severity="MEDIUM",
            diagnosis=(
                f"Foreground tonal spread OKLab L* IQR ({render_sig['oklab_L_iqr']:.4f}) exceeds real "
                f"photo band [{targets['oklab_L_iqr']['p20']:.4f}, {targets['oklab_L_iqr']['p80']:.4f}]: "
                f"temper camo/panel luminance contrast and lift deep shadow fill."
            ),
            deltas={"camo_contrast_scale": 0.84},
            modules=["aerospace_pbr_2k_textures.js"],
        )
    elif iqr_audit["status"] == "too_low":
        _add_rx(
            axis="specular_lighting",
            metric="oklab_L_iqr",
            severity="MEDIUM",
            diagnosis=(
                f"Foreground tonal spread OKLab L* IQR ({render_sig['oklab_L_iqr']:.4f}) is flatter than "
                f"real photo band [{targets['oklab_L_iqr']['p20']:.4f}, {targets['oklab_L_iqr']['p80']:.4f}]: "
                f"deepen self-shadowing, intake occlusion, and panel camo tonal separation."
            ),
            deltas={"camo_contrast_scale": 1.22},
            modules=["aerospace_pbr_2k_textures.js", "aerospace_detail_escalator.js"],
        )

    # 5. Anisotropy & Directional Groove Structure Coherence
    coh_audit = metric_audits["mean_coherence"]
    if coh_audit["status"] == "too_high":
        _add_rx(
            axis="anisotropy_structure",
            metric="mean_coherence",
            severity="MEDIUM",
            diagnosis=(
                f"Structure-tensor coherence ({render_sig['mean_coherence']:.4f}) exceeds real photo band "
                f"[{targets['mean_coherence']['p20']:.4f}, {targets['mean_coherence']['p80']:.4f}]: "
                f"procedural ribbing/UV striping reads overly uniform; break up with cross-panel seams "
                f"and isotropic weathering patches."
            ),
            deltas={
                "panel_normal_depth_delta": -0.10,
                "roughness_variance_delta": 0.12,
            },
            modules=["aerospace_pbr_2k_textures.js"],
        )
    elif coh_audit["status"] == "too_low":
        _add_rx(
            axis="anisotropy_structure",
            metric="mean_coherence",
            severity="LOW",
            diagnosis=(
                f"Directional structure coherence ({render_sig['mean_coherence']:.4f}) is below real "
                f"airflow/panel alignment band [{targets['mean_coherence']['p20']:.4f}, "
                f"{targets['mean_coherence']['p80']:.4f}]: strengthen chordwise airflow streaks and "
                f"aligned fuselage corrugation/panel lines."
            ),
            deltas={"panel_normal_depth_delta": 0.12},
            modules=["aerospace_pbr_2k_textures.js"],
        )

    # Sort prescriptions by severity (HIGH -> MEDIUM -> LOW)
    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    prescriptions.sort(key=lambda r: (sev_rank.get(r["severity"], 9), r["axis"]))
    return prescriptions, engine_deltas


def evaluate_render_against_setpoint(
    render_source: Path | str | Sequence[Sequence[Tuple[float, float, float]]],
    setpoint: Dict[str, Any],
    *,
    exclude_hud_bottom_left: bool = True,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stage 4 Critic: Compare a rendered 3D aircraft image (file path or RGB grid)
    against its real-photo aerospace setpoint target, returning per-axis sub-scores
    (0..100), overall `real_photo_fidelity_score`, per-metric audit table, and
    concrete actionable auto-mutation `prescriptions[]`.
    """
    if isinstance(render_source, (str, Path)):
        render_path_str = sanitize_portable_path(render_source, repo_root=repo_root)
        rgb_grid = decode_image_to_rgb_grid(render_source, max_dim=256)
    else:
        render_path_str = "<in_memory_rgb_grid>"
        rgb_grid = list(render_source)

    render_sig = extract_photo_feature_signature(
        rgb_grid, exclude_hud_bottom_left=exclude_hud_bottom_left
    )
    targets = setpoint["targets"]

    metric_audits: Dict[str, Dict[str, Any]] = {}
    for key in SETPOINT_SCALAR_METRICS:
        sc, status, ndelta = _score_scalar_against_band(
            float(render_sig[key]),
            targets[key],
            _METRIC_SCALE_FLOOR.get(key, 0.05),
        )
        metric_audits[key] = {
            "render": render_sig[key],
            "target_median": targets[key]["median"],
            "target_p20": targets[key]["p20"],
            "target_p80": targets[key]["p80"],
            "score": sc,
            "status": status,
            "normalized_delta": ndelta,
        }

    # EOH 8-bin cosine + L1 histogram similarity (orientation facet match)
    eoh_r = render_sig["edge_orientation_hist_8"]
    eoh_t = setpoint["edge_orientation_hist_8_target"]["median"]
    eoh_l1 = sum(abs(a - b) for a, b in zip(eoh_r, eoh_t))
    eoh_dot = sum(a * b for a, b in zip(eoh_r, eoh_t))
    eoh_n1 = math.sqrt(sum(a * a for a in eoh_r)) or 1e-9
    eoh_n2 = math.sqrt(sum(b * b for b in eoh_t)) or 1e-9
    eoh_cos = _clamp01(eoh_dot / (eoh_n1 * eoh_n2))
    eoh_hist_score = round(100.0 * (0.55 * eoh_cos + 0.45 * _clamp01(1.0 - 0.5 * eoh_l1)), 2)

    # Hue neutrality distance in OKLab (a*, b*)
    da = float(render_sig["oklab_a_median"]) - float(targets["oklab_a_median"]["median"])
    db = float(render_sig["oklab_b_median"]) - float(targets["oklab_b_median"]["median"])
    hue_dist = math.hypot(da, db)
    hue_neutrality_score = round(100.0 * math.exp(-hue_dist / 0.045), 2)

    # 5 Axis Sub-Scores (0..100)
    edge_facet_score = round(
        0.26 * metric_audits["edge_density_fine"]["score"]
        + 0.22 * metric_audits["edge_density_coarse"]["score"]
        + 0.16 * metric_audits["crease_ridge_energy_frac"]["score"]
        + 0.22 * metric_audits["corner_density"]["score"]
        + 0.14 * eoh_hist_score,
        2,
    )
    micro_texture_hf_score = round(
        0.28 * metric_audits["micro_hf_ratio"]["score"]
        + 0.20 * metric_audits["spectral_band_high"]["score"]
        + 0.20 * metric_audits["spectral_beta"]["score"]
        + 0.16 * metric_audits["shannon_entropy_bits"]["score"]
        + 0.16 * metric_audits["rms_local_contrast"]["score"],
        2,
    )
    material_chroma_score = round(
        0.20 * metric_audits["oklab_L_median"]["score"]
        + 0.22 * metric_audits["oklab_chroma_median"]["score"]
        + 0.24 * metric_audits["oklab_chroma_p90"]["score"]
        + 0.18 * metric_audits["saturation_ratio_p90"]["score"]
        + 0.16 * hue_neutrality_score,
        2,
    )
    specular_lighting_score = round(
        0.34 * metric_audits["p99_to_p50_luma_ratio"]["score"]
        + 0.24 * metric_audits["highlight_kurtosis"]["score"]
        + 0.20 * metric_audits["shadow_depth_p05"]["score"]
        + 0.22 * metric_audits["oklab_L_iqr"]["score"],
        2,
    )
    anisotropy_structure_score = round(
        0.46 * metric_audits["mean_coherence"]["score"]
        + 0.27 * metric_audits["eoh_entropy_bits"]["score"]
        + 0.27 * metric_audits["spectral_band_mid"]["score"],
        2,
    )

    real_photo_fidelity_score = round(
        0.24 * edge_facet_score
        + 0.24 * micro_texture_hf_score
        + 0.22 * material_chroma_score
        + 0.16 * specular_lighting_score
        + 0.14 * anisotropy_structure_score,
        2,
    )

    prescriptions, consolidated_deltas = _generate_prescriptions(
        setpoint["aircraft_id"], render_sig, setpoint, metric_audits
    )

    return {
        "aircraft_id": setpoint["aircraft_id"],
        "designation": setpoint["designation"],
        "render_path": render_path_str,
        "real_photo_fidelity_score": real_photo_fidelity_score,
        "sub_scores": {
            "edge_facet_score": edge_facet_score,
            "micro_texture_hf_score": micro_texture_hf_score,
            "material_chroma_score": material_chroma_score,
            "specular_lighting_score": specular_lighting_score,
            "anisotropy_structure_score": anisotropy_structure_score,
            "eoh_orientation_match_score": eoh_hist_score,
            "hue_neutrality_score": hue_neutrality_score,
        },
        "render_signature": render_sig,
        "metric_audits": metric_audits,
        "prescriptions": prescriptions,
        "consolidated_engine_deltas": consolidated_deltas,
    }


# ---------------------------------------------------------------------------
# End-to-End Fleet Runner & CLI Entrypoint
# ---------------------------------------------------------------------------


def run_fleet_real_photo_harness(
    aircraft_ids: Sequence[str],
    *,
    max_photos: int = 4,
    cache_dir: Optional[str | Path] = None,
    offline: bool = False,
    compare_dir: Optional[str | Path] = None,
    out_path: Optional[str | Path] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    resolved_root = repo_root or Path(__file__).resolve().parent.parent
    cache_root = get_default_cache_dir(cache_dir)

    setpoints: Dict[str, Any] = {}
    discovery_audit: Dict[str, Any] = {}
    render_evaluations: Dict[str, Any] = {}

    total_real_photos = 0
    total_candidates = 0

    for ac_id in aircraft_ids:
        scan_res = scan_real_aircraft_photos(
            ac_id,
            max_photos=max_photos,
            cache_dir=cache_root,
            offline=offline,
        )
        enriched_photos: List[Dict[str, Any]] = []
        for photo in scan_res["verified_photos"]:
            rgb_grid = decode_image_to_rgb_grid(photo["local_path"], max_dim=256)
            sig = extract_photo_feature_signature(rgb_grid, exclude_hud_bottom_left=False)
            rec = {k: v for k, v in photo.items() if k != "local_path"}
            rec["signature"] = sig
            enriched_photos.append(rec)

        total_candidates += scan_res["candidates_inspected"]
        total_real_photos += len(enriched_photos)
        discovery_audit[ac_id] = {
            "mode": scan_res["mode"],
            "candidates_inspected": scan_res["candidates_inspected"],
            "accepted_after_metadata_filter": scan_res["accepted_after_metadata_filter"],
            "verified_photo_count": len(enriched_photos),
            "rejected_counts": scan_res["rejected_counts"],
        }

        if enriched_photos:
            sp = build_aircraft_setpoint_target(ac_id, enriched_photos)
            setpoints[ac_id] = sp

            if compare_dir is not None:
                cdir = Path(compare_dir)
                render_fname = AIRCRAFT_DISCOVERY_PROFILES[ac_id]["render_filename"]
                render_file = cdir / render_fname
                if render_file.exists():
                    render_evaluations[ac_id] = evaluate_render_against_setpoint(
                        render_file,
                        sp,
                        exclude_hud_bottom_left=True,
                        repo_root=resolved_root,
                    )

    fleet_scores = [ev["real_photo_fidelity_score"] for ev in render_evaluations.values()]
    fleet_mean_score = round(sum(fleet_scores) / len(fleet_scores), 2) if fleet_scores else None
    all_meet_n3 = bool(setpoints) and all(sp["meets_min_n3_quorum"] for sp in setpoints.values())

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "offline_cache" if offline else "live_public_domain_scan",
        "cache_dir_portable": sanitize_portable_path(cache_root, repo_root=resolved_root),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "summary": {
            "aircraft_evaluated": list(aircraft_ids),
            "aircraft_count": len(setpoints),
            "total_candidates_inspected": total_candidates,
            "total_verified_real_photos": total_real_photos,
            "all_aircraft_meet_min_n3_quorum": all_meet_n3,
            "renders_evaluated_count": len(render_evaluations),
            "fleet_mean_real_photo_fidelity_score": fleet_mean_score,
            "zero_committed_photo_bloat": True,
            "anti_cgi_filter_enabled": True,
        },
        "discovery_audit": discovery_audit,
        "aircraft_setpoints": setpoints,
        "render_evaluations": render_evaluations,
    }

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _print_summary_table(report: Dict[str, Any]) -> None:
    s = report["summary"]
    print(
        f"\n=== Real-Photo Aerospace Reference Setpoint Harness ({report['mode']}) ==="
    )
    print(
        f"Verified real photos: {s['total_verified_real_photos']} across "
        f"{s['aircraft_count']} aircraft (inspected {s['total_candidates_inspected']} candidates) "
        f"in {report['runtime_seconds']:.2f}s"
    )
    if report["render_evaluations"]:
        print(
            f"\n{'ID':<6} {'N':>2} {'Overall':>8} {'Edge':>7} {'MicroHF':>8} "
            f"{'Chroma':>7} {'Spec':>7} {'Aniso':>7}  Top Auto-Prescriptions"
        )
        print("-" * 102)
        for ac_id, ev in report["render_evaluations"].items():
            n_ph = report["aircraft_setpoints"][ac_id]["photo_count"]
            sub = ev["sub_scores"]
            rxs = ", ".join(
                f"{rx['axis']}:{rx['metric']}({rx['deficit_direction']})"
                for rx in ev["prescriptions"][:3]
            ) or "in_band"
            print(
                f"{ac_id:<6} {n_ph:>2} {ev['real_photo_fidelity_score']:>8.2f} "
                f"{sub['edge_facet_score']:>7.2f} {sub['micro_texture_hf_score']:>8.2f} "
                f"{sub['material_chroma_score']:>7.2f} {sub['specular_lighting_score']:>7.2f} "
                f"{sub['anisotropy_structure_score']:>7.2f}  {rxs}"
            )
        print(
            f"\nFleet Mean Real-Photo Fidelity Score: "
            f"{s['fleet_mean_real_photo_fidelity_score']:.2f} / 100.0"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan public-domain NASA & Wikimedia Commons real aircraft photos, "
            "extract multi-feature facet/edge/material setpoints, and evaluate 3D renders."
        )
    )
    parser.add_argument(
        "--scan-live",
        action="store_true",
        help="Query live NASA Images API and Wikimedia Commons for public-domain aircraft photos.",
    )
    parser.add_argument(
        "--offline",
        "--cached",
        dest="offline",
        action="store_true",
        help="Run strictly offline using previously cached real photos in cache-dir.",
    )
    parser.add_argument(
        "--aircraft",
        default="sr71,f22,f35,b2,f14",
        help="Comma-separated aircraft IDs (default: sr71,f22,f35,b2,f14).",
    )
    parser.add_argument(
        "--max-photos",
        type=int,
        default=4,
        help="Maximum verified real photos to aggregate per aircraft (default: 4).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=f"Non-committed local cache directory (default: {DEFAULT_CACHE_REL}).",
    )
    parser.add_argument(
        "--compare-dir",
        default=None,
        help="Optional directory containing 3d_aircraft_01..05_*.png renders to critique.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON setpoint & evaluation report path.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal summary table.",
    )
    args = parser.parse_args(argv)

    if not args.scan_live and not args.offline:
        # Default to offline if cache exists, else live scan
        args.offline = False

    aircraft_ids = [a.strip().lower() for a in args.aircraft.split(",") if a.strip()]
    report = run_fleet_real_photo_harness(
        aircraft_ids,
        max_photos=max(3, args.max_photos),
        cache_dir=args.cache_dir,
        offline=args.offline,
        compare_dir=args.compare_dir,
        out_path=args.out,
    )
    if not args.quiet:
        _print_summary_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

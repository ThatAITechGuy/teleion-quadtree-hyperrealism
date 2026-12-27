#!/usr/bin/env python3
"""
Forza-Grade 10 MB Three.js LOD Budget Enforcer & Open Public-Domain / CC0 Asset-Lake Harvester
==============================================================================================
Pure Python 3.10+ stdlib (zero pip installs required).

Capabilities:
  1. Live Open-Dataset Harvester (`--harvest-live`):
     - Poly Haven CC0 API (`api.polyhaven.com/assets?t=hdris|textures|models` + `/files/<id>`):
       Indexes all CC0 HDRIs, scanned PBR texture sets, and scanned 3D models, plus pulls
       verified direct 1K/2K download links for curated aerospace/automotive/showroom packs.
     - AmbientCG CC0 API (`ambientcg.com/api/v2/full_json`):
       Queries real CC0 scanned materials across `metal`, `asphalt`, `concrete`, `rock`,
       `fabric`, `rust`, and `paint` with direct asset IDs and CC0 1.0 license URLs.
     - US Government Public-Domain Media (`images-api.nasa.gov/search`):
       Indexes verified NASA real flight-test, aircraft, and Earth-limb photos and videos
       with strict anti-CGI / anti-illustration provenance filtering.
     - Open-Source CAD 3D Aircraft & Vehicle Repository Index:
       Curated verified index of FlightGear FGAddon/FGMEMBERS, Zaretto, NASA-3D-Resources,
       KhronosGroup/glTF-Sample-Assets, and OpenVSP repositories with licenses & target paths.
     - Offline CC0 Photographed HDRI Fetcher:
       Downloads 2 real photographed Poly Haven 1K `.hdr` skies/studios (strictly <= 1.4 MiB
       each, verified `#?RADIANCE` header + MD5/SHA-256) into `media/hdri/` with full
       `media/hdri/LICENSE_CC0.md` attribution.
     - Two-tier storage: raw multi-GB packs live in `~/.cache/teleion-asset-lake/` (outside Git)
       while the searchable catalog manifest lives in `benchmarks/open_asset_lake_manifest.json`
       (strictly < 1.2 MiB).
  2. Forza 10 MB Three.js LOD Budget Enforcer (`validate_forza_10mb_bundle`):
     Enforces all 6 Forza-Tier WebGL2 Budget & Quality Gates (`AP-F01` through `AP-F06`) with
     exact wire byte-budget breakdowns, Draco/Meshopt & KTX2/BasisU compression savings,
     WebGL2 GPU VRAM footprint estimation (`<= 64 MiB`), draw-call ceiling (`<= 15`), and
     CI-ready `--enforce` exit code 2 on any `BLOCKED` gate.
  3. Offline Replay Mode (`--offline`):
     Validates local HDRI files, manifest schema, and Forza 10 MB reference bundles with zero
     network requests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"
USER_AGENT = "TeleionForzaAssetLake/1.0 (+https://teleionlabs.com; research@teleionlabs.com)"

MIB = 1024 * 1024
FORZA_10MB_BUDGET_BYTES = 10 * MIB  # 10,485,760 bytes (10.0 MiB)
FORZA_COMPONENT_CAPS_BYTES: Dict[str, int] = {
    "geometry_bytes": int(3.5 * MIB),      # <= 3.5 MiB Draco/Meshopt GLB (LOD0+LOD1+LOD2)
    "macro_pbr_bytes": int(4.5 * MIB),     # <= 4.5 MiB 2048^2 KTX2 UASTC/ETC1S Albedo+Normal+ORM
    "micro_detail_bytes": int(1.2 * MIB),  # <= 1.2 MiB 1024^2 16x+ tiled scanned micro-detail normal
    "hdri_bytes": int(1.5 * MIB),          # <= 1.5 MiB 1K photographed Radiance .hdr -> PMREM
}

MAX_REPO_HDRI_BYTES = int(1.4 * MIB)      # 1,468,006 bytes (safely under 1.8 MiB repo sanitizer cap)
MAX_MANIFEST_BYTES = int(1.2 * MIB)       # 1,258,291 bytes (< 1.2 MiB searchable catalog cap)
MAX_GPU_VRAM_BYTES = 64 * MIB             # 67,108,864 bytes (<= 64 MiB GPU VRAM per hero)
MAX_HERO_DRAW_CALLS = 15                  # <= 15 draw calls per hero (instanced fasteners/wheels)
MIN_LOD0_TRIANGLES = 75_000               # >= 75,000 tris hard floor (target 150K-350K)
TARGET_LOD0_TRIANGLES_RANGE = (150_000, 350_000)
MIN_MACRO_PBR_RES = 2048                  # >= 2048x2048 macro PBR textures
MIN_MICRO_DETAIL_TILING = 16              # >= 16x runtime tiled scanned micro-detail normal
MIN_CRITIC_SCORE = 78.0                   # >= 78/100 real-photo setpoint critic floor

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "benchmarks" / "open_asset_lake_manifest.json"
DEFAULT_HDRI_DIR = REPO_ROOT / "media" / "hdri"
DEFAULT_CACHE_REL = "~/.cache/teleion-asset-lake"

CC0_LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
US_GOV_PD_LICENSE = "US Government Public Domain (17 U.S.C. 105)"

# ---------------------------------------------------------------------------
# Curated Aerospace / Automotive / Showroom Packs
# ---------------------------------------------------------------------------

# The 2 real photographed CC0 1K HDRIs committed to media/hdri/ (strictly <= 1.4 MiB each!)
DEFAULT_DOWNLOAD_HDRIS: Tuple[Dict[str, str], ...] = (
    {
        "id": "kloppenheim_06_puresky",
        "role": "outdoor_golden_sky",
        "filename": "kloppenheim_06_puresky_1k.hdr",
        "use_case": "Outdoor golden-hour flight, runway tarmac, and open-sky aerospace/automotive IBL.",
    },
    {
        "id": "cyclorama_hard_light",
        "role": "studio_showroom_cyclorama",
        "filename": "cyclorama_hard_light_1k.hdr",
        "use_case": "26-EV studio cyclorama showroom lighting for clearcoat, titanium, and macro PBR inspection.",
    },
)

DEFAULT_CURATED_HDRI_PACK: Tuple[str, ...] = (
    "kloppenheim_06_puresky",
    "cyclorama_hard_light",
    "kloofendal_48d_partly_cloudy_puresky",
    "derelict_airfield_01",
    "small_hangar_01",
    "aircraft_workshop_01",
    "hangar_interior",
    "studio_kontrast_04",
    "spruit_sunrise",
    "overcast_industrial_courtyard",
)

DEFAULT_CURATED_PBR_PACK: Tuple[str, ...] = (
    "metal_plate",
    "green_metal_rust",
    "rust_coarse_01",
    "rusty_metal_04",
    "asphalt_02",
    "aerial_asphalt_01",
    "asphalt_01",
    "concrete_floor_worn_001",
    "granite_tile",
    "granite_tile_04",
    "fabric_pattern_07",
    "painted_plaster_wall",
)

DEFAULT_CURATED_MODEL_PACK: Tuple[str, ...] = (
    "Barrel_01",
    "power_box_01",
    "covered_car",
    "Lantern_01",
    "Television_01",
)

AMBIENTCG_CATEGORIES: Tuple[str, ...] = (
    "metal",
    "asphalt",
    "concrete",
    "rock",
    "fabric",
    "rust",
    "paint",
)

NASA_MEDIA_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("SR-71 Blackbird flight", "image"),
    ("F-15 NASA Armstrong flight", "image"),
    ("X-59 QueSST aircraft", "image"),
    ("Earth horizon ISS limb", "image"),
    ("F-18 NASA Dryden flight", "image"),
    ("Space Shuttle runway landing", "image"),
    ("X-59", "video"),
    ("F-15", "video"),
    ("F-18", "video"),
    ("Armstrong flight test", "video"),
    ("Space Shuttle landing", "video"),
)

# Strict Anti-CGI / Anti-Illustration / Anti-Graphic Rejection Patterns for US Gov Real Media
ANTI_CGI_REJECT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cgi_render", re.compile(r"\b(?:artist'?s?\s+concept|artist\s+rendering|computer\s+generated|cgi|3d\s+model|3d\s+render|blender|unreal\s+engine|maya\s+3d)\b", re.I)),
    ("illustration_drawing", re.compile(r"\b(?:illustration|drawing|diagram|blueprint|schematic|cutaway|infographic|cartoon|sketch|poster|patch|logo|emblem|animation|animated|simulation)\b", re.I)),
    ("portrait_ceremony", re.compile(r"\b(?:portrait|headshot|ceremony|award|ribbon\s+cutting|group\s+photo|press\s+conference|interview)\b", re.I)),
)

# Curated Verified Index of Open-Source CAD 3D Aircraft, Spacecraft & Vehicle Repositories
OPEN_CAD_3D_REPOSITORIES: Tuple[Dict[str, Any], ...] = (
    {
        "id": "fgmembers_flightgear_aircraft",
        "name": "FlightGear FGAddon / FGMEMBERS Aircraft Hangar (600+ Real-Scale Aircraft)",
        "repo_url": "https://github.com/FGMEMBERS",
        "upstream_mirror": "https://sourceforge.net/p/flightgear/fgaddon/HEAD/tree/trunk/Aircraft/",
        "license": "GNU GPL v2.0",
        "license_url": "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
        "asset_count_estimate": 600,
        "formats": [".ac", ".xml", ".png", ".dds", ".gltf"],
        "target_paths": [
            "F-15/Models/f15c.ac",
            "f-14b/Models/f14.ac",
            "f16/Models/F-16.ac",
            "SR71-BlackBird/Models/sr71.ac",
            "c172p/Models/c172p.ac",
            "A320-family/Models/A320-200-CFM.ac",
        ],
        "typical_lod0_tris": [95000, 260000],
        "forza_10mb_conversion": "Convert .ac -> glTF 2.0 via Blender headless -> gltfpack -cc (Meshopt+Zstd) + LOD0/1/2 + KTX2 UASTC/ETC1S.",
    },
    {
        "id": "zaretto_fg_aircraft",
        "name": "Zaretto High-Fidelity FlightGear Aerospace Hangar (F-15C/D/E, F-14A/B/D)",
        "repo_url": "https://github.com/Zaretto/fg-aircraft",
        "license": "GNU GPL v2.0",
        "license_url": "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
        "asset_count_estimate": 12,
        "formats": [".ac", ".blend", ".xml", ".png"],
        "target_paths": [
            "aircraft/F-15/Models/f15c.ac",
            "aircraft/F-15/Models/Cockpit/f15-cockpit.ac",
            "aircraft/f-14b/Models/f14.ac",
            "aircraft/f-14b/Models/Cockpit/cockpit.ac",
        ],
        "typical_lod0_tris": [140000, 320000],
        "forza_10mb_conversion": "Preserve 3D cockpit instruments + articulated turkey-feather nozzles; bake 2K ORM + Draco/Meshopt compress <= 3.2 MiB.",
    },
    {
        "id": "nasa_3d_resources",
        "name": "NASA 3D Resources Official Public-Domain Aerospace & Spacecraft Archive",
        "repo_url": "https://github.com/nasa/NASA-3D-Resources",
        "license": US_GOV_PD_LICENSE,
        "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
        "asset_count_estimate": 250,
        "formats": [".glb", ".gltf", ".stl", ".obj", ".blend"],
        "target_paths": [
            "3D Models/International Space Station (ISS) (A)/ISSComplete16.glb",
            "3D Models/Mars 2020 Perseverance Rover/Perseverance.glb",
            "3D Models/James Webb Space Telescope (A)/JWST.glb",
            "3D Models/Apollo Lunar Module/Apollo_Lunar_Module.glb",
            "3D Models/Space Shuttle (A)/SpaceShuttle.glb",
        ],
        "typical_lod0_tris": [80000, 450000],
        "forza_10mb_conversion": "Decimate multi-million STL/CAD to 200K-300K LOD0 + 35%/10% LOD1/LOD2; compress via Meshopt/Draco + KTX2.",
    },
    {
        "id": "khronos_gltf_sample_assets",
        "name": "KhronosGroup glTF-Sample-Assets (Calibrated PBR, Clearcoat, Sheen, KTX2 & Draco)",
        "repo_url": "https://github.com/KhronosGroup/glTF-Sample-Assets",
        "license": "CC0 1.0 / CC-BY-4.0 (per-model LICENSE)",
        "license_url": "https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/README.md",
        "asset_count_estimate": 95,
        "formats": [".glb", ".gltf", ".ktx2", ".bin"],
        "target_paths": [
            "Models/CarConcept/glTF-Binary/CarConcept.glb",
            "Models/DamagedHelmet/glTF-Binary/DamagedHelmet.glb",
            "Models/FlightHelmet/glTF/FlightHelmet.gltf",
            "Models/ClearcoatCarPaint/glTF-Binary/ClearcoatCarPaint.glb",
            "Models/DragonAttenuation/glTF-Binary/DragonAttenuation.glb",
        ],
        "typical_lod0_tris": [15000, 180000],
        "forza_10mb_conversion": "Reference ground-truth clearcoat/IOR/sheen/transmission calibration models for WebGL2 ACES + PMREM shaders.",
    },
    {
        "id": "nasa_openvsp_hangar",
        "name": "NASA OpenVSP Parametric Aerospace CAD Hangar (Exact NACA Airfoil Lofting)",
        "repo_url": "https://github.com/OpenVSP/OpenVSP",
        "hangar_url": "https://hangar.openvsp.org/",
        "license": "NOSA v1.3 / Public Domain User Models",
        "license_url": "https://openvsp.org/",
        "asset_count_estimate": 180,
        "formats": [".vsp3", ".step", ".iges", ".stl", ".obj"],
        "target_paths": [
            "examples/airfoil/NACA_2412.vsp3",
            "hangar/supersonic_transport_vsp3",
            "hangar/fighter_fuselage_area_rule_vsp3",
        ],
        "typical_lod0_tris": [120000, 350000],
        "forza_10mb_conversion": "Tessellate parametric NURBS fuselage/wings to 180K-300K smooth quads/tris, add instanced fasteners, pack KTX2+Draco.",
    },
)

OPEN_GOVERNMENT_AND_GEOSPATIAL_SOURCES: Tuple[Dict[str, Any], ...] = (
    {
        "id": "polyhaven_cc0",
        "name": "Poly Haven CC0 HDRIs, Scanned PBR Textures & 3D Models",
        "api_url": "https://api.polyhaven.com/assets",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "modality": ["hdri_1k_to_24k", "pbr_textures_1k_to_8k", "scanned_3d_models"],
        "auth_required": False,
    },
    {
        "id": "ambientcg_cc0",
        "name": "AmbientCG CC0 Scanned PBR Materials, Decals & Environments",
        "api_url": "https://ambientcg.com/api/v2/full_json",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "modality": ["pbr_materials_1k_to_8k", "decals", "terrain_displacement"],
        "auth_required": False,
    },
    {
        "id": "nasa_images_and_video",
        "name": "NASA Images and Video Library API",
        "api_url": "https://images-api.nasa.gov/search",
        "license": US_GOV_PD_LICENSE,
        "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
        "modality": ["real_aerospace_photos", "real_flight_test_video", "earth_limb_imagery"],
        "auth_required": False,
    },
    {
        "id": "dvids_dod_public_domain",
        "name": "DVIDS (Defense Visual Information Distribution Service - US DoD)",
        "api_url": "https://www.dvidshub.net/",
        "license": US_GOV_PD_LICENSE,
        "license_url": "https://www.dvidshub.net/about/copyright",
        "modality": ["usaf_usn_aircraft_4k_photos", "cockpit_macros", "flight_deck_4k_video"],
        "auth_required": False,
    },
    {
        "id": "wikimedia_commons_pd",
        "name": "Wikimedia Commons Public-Domain Aviation & Engineering Media",
        "api_url": "https://commons.wikimedia.org/w/api.php",
        "license": "Public Domain / CC0 / CC-BY",
        "license_url": "https://commons.wikimedia.org/wiki/Commons:Licensing",
        "modality": ["real_aircraft_photos", "surface_weathering_plates", "hangar_references"],
        "auth_required": False,
    },
    {
        "id": "usgs_3dep_lidar",
        "name": "USGS 3DEP 1-Meter National Elevation & LiDAR Point Cloud Dataset",
        "api_url": "https://tnmaccess.nationalmap.gov/api/v1/products",
        "license": US_GOV_PD_LICENSE,
        "license_url": "https://www.usgs.gov/3d-elevation-program",
        "modality": ["1m_dem_heightmaps", "lidar_point_clouds", "triplanar_terrain_baking"],
        "auth_required": False,
    },
)

# ---------------------------------------------------------------------------
# HTTP & Cache Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------


def resolve_cache_dir(cache_dir: Optional[str | Path] = None) -> Path:
    """Resolve external multi-GB raw cache directory (outside Git repo)."""
    raw = str(cache_dir) if cache_dir is not None else os.environ.get("TELEION_ASSET_LAKE_CACHE", DEFAULT_CACHE_REL)
    return Path(raw).expanduser().resolve()


def _http_get_bytes(url: str, *, timeout: int = 25, retries: int = 2) -> bytes:
    """Fetch raw bytes with polite User-Agent and bounded exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, */*;q=0.8",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed for {url}: {last_exc}")


def _http_get_json(url: str, *, timeout: int = 25, retries: int = 2) -> Any:
    raw = _http_get_bytes(url, timeout=timeout, retries=retries)
    return json.loads(raw.decode("utf-8"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def is_real_non_cgi_media(title: str, description: str = "", keywords: Sequence[str] = ()) -> Tuple[bool, Optional[str]]:
    """Strict anti-CGI / anti-illustration / anti-portrait provenance filter."""
    blob = " ".join([title or "", description or "", " ".join(keywords or ())]).strip()
    if not blob:
        return False, "empty_metadata"
    for reason, pat in ANTI_CGI_REJECT_PATTERNS:
        if pat.search(blob):
            return False, reason
    return True, None


# ---------------------------------------------------------------------------
# Radiance .hdr Binary Header Verifier
# ---------------------------------------------------------------------------


def verify_radiance_hdr_file(
    hdr_path: Path | str,
    *,
    max_bytes: int = MAX_REPO_HDRI_BYTES,
) -> Dict[str, Any]:
    """Validate a Radiance RGBE `.hdr` file header, resolution, hashes, and size ceiling."""
    p = Path(hdr_path)
    if not p.exists() or not p.is_file():
        return {
            "ok": False,
            "error": f"HDR file not found: {p.name}",
            "size_bytes": 0,
            "size_mib": 0.0,
        }
    raw = p.read_bytes()
    size_bytes = len(raw)
    size_mib = round(size_bytes / MIB, 4)

    head_slice = raw[:4096]
    # Header lines terminate at blank line followed by resolution line `-Y H +X W\n`
    lines: List[str] = []
    pos = 0
    header_magic = ""
    fmt = ""
    width = 0
    height = 0
    exposure = 1.0
    gamma = 1.0
    res_re = re.compile(r"^\s*-Y\s+(\d+)\s+\+X\s+(\d+)\s*$")

    while pos < len(head_slice) and len(lines) < 64:
        nl = head_slice.find(b"\n", pos)
        if nl == -1:
            break
        line = head_slice[pos:nl].decode("ascii", errors="replace").strip("\r")
        pos = nl + 1
        lines.append(line)
        if len(lines) == 1:
            header_magic = line
        elif line.startswith("FORMAT="):
            fmt = line.split("=", 1)[1].strip()
        elif line.startswith("EXPOSURE="):
            try:
                exposure = float(line.split("=", 1)[1].strip())
            except ValueError:
                pass
        elif line.startswith("GAMMA="):
            try:
                gamma = float(line.split("=", 1)[1].strip())
            except ValueError:
                pass
        else:
            m_res = res_re.match(line)
            if m_res:
                height = int(m_res.group(1))
                width = int(m_res.group(2))
                break

    has_radiance_magic = header_magic.startswith("#?RADIANCE") or header_magic.startswith("#?RGBE")
    has_valid_format = fmt == "32-bit_rle_rgbe"
    has_valid_dims = width >= 256 and height >= 128
    within_cap = 0 < size_bytes <= max_bytes
    has_payload = (size_bytes - pos) >= (width * 2)

    ok = bool(has_radiance_magic and has_valid_format and has_valid_dims and within_cap and has_payload)
    reasons: List[str] = []
    if not has_radiance_magic:
        reasons.append(f"invalid_magic:{header_magic!r}")
    if not has_valid_format:
        reasons.append(f"invalid_format:{fmt!r}")
    if not has_valid_dims:
        reasons.append(f"invalid_dimensions:{width}x{height}")
    if not within_cap:
        reasons.append(f"exceeds_cap:{size_bytes}>{max_bytes}")
    if not has_payload:
        reasons.append("truncated_pixel_payload")

    return {
        "ok": ok,
        "filename": p.name,
        "magic": header_magic,
        "format": fmt,
        "width": width,
        "height": height,
        "exposure": exposure,
        "gamma": gamma,
        "size_bytes": size_bytes,
        "size_mib": size_mib,
        "max_bytes": max_bytes,
        "sha256": _sha256_bytes(raw),
        "md5": _md5_bytes(raw),
        "errors": reasons,
    }


# ---------------------------------------------------------------------------
# Live Dataset Harvesters (Poly Haven, AmbientCG, NASA Images & Video)
# ---------------------------------------------------------------------------


def _compact_polyhaven_entry(asset_id: str, meta: Dict[str, Any], asset_type: str) -> Dict[str, Any]:
    """Build compact searchable index entry so 2,400+ items stay strictly < 1.2 MiB."""
    entry: Dict[str, Any] = {
        "id": asset_id,
        "n": str(meta.get("name", asset_id))[:64],
        "c": [str(c) for c in meta.get("categories", [])[:4]],
        "dl": int(meta.get("download_count", 0) or 0),
    }
    if asset_type == "hdris":
        if meta.get("evs_cap") is not None:
            entry["ev"] = int(meta["evs_cap"])
    elif asset_type in ("textures", "models"):
        mr = meta.get("max_resolution")
        if isinstance(mr, list) and len(mr) == 2:
            entry["res"] = int(mr[0])
    return entry


def _extract_polyhaven_hdri_files(asset_id: str, files_json: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    hdri_node = files_json.get("hdri", {})
    downloads: Dict[str, Dict[str, Any]] = {}
    for res_key in ("1k", "2k", "4k"):
        res_block = hdri_node.get(res_key, {})
        for fmt_key in ("hdr", "exr"):
            finfo = res_block.get(fmt_key)
            if isinstance(finfo, dict) and finfo.get("url"):
                downloads[f"{res_key}_{fmt_key}"] = {
                    "url": finfo["url"],
                    "size_bytes": int(finfo.get("size", 0) or 0),
                    "size_mib": round((int(finfo.get("size", 0) or 0)) / MIB, 4),
                    "md5": finfo.get("md5", ""),
                }
    return {
        "id": asset_id,
        "name": meta.get("name", asset_id),
        "page_url": f"https://polyhaven.com/a/{asset_id}",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "authors": list((meta.get("authors") or {}).keys()),
        "categories": meta.get("categories", [])[:6],
        "evs_cap": meta.get("evs_cap"),
        "whitebalance_k": meta.get("whitebalance"),
        "max_resolution": meta.get("max_resolution"),
        "download_count": int(meta.get("download_count", 0) or 0),
        "downloads": downloads,
    }


def _extract_polyhaven_texture_files(asset_id: str, files_json: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    channels_1k: Dict[str, Dict[str, Any]] = {}
    channels_2k: Dict[str, Dict[str, Any]] = {}
    for ch_key in ("Diffuse", "nor_gl", "Rough", "arm", "AO", "Displacement"):
        ch_node = files_json.get(ch_key)
        if not isinstance(ch_node, dict):
            continue
        for res_label, target_map in (("1k", channels_1k), ("2k", channels_2k)):
            res_node = ch_node.get(res_label, {})
            if not isinstance(res_node, dict):
                continue
            # Prefer jpg for albedo/roughness/arm wire efficiency, png/exr for normals if available
            preferred = ("png", "jpg", "exr") if ch_key == "nor_gl" else ("jpg", "png", "exr")
            for ext in preferred:
                finfo = res_node.get(ext)
                if isinstance(finfo, dict) and finfo.get("url"):
                    target_map[ch_key] = {
                        "format": ext,
                        "url": finfo["url"],
                        "size_bytes": int(finfo.get("size", 0) or 0),
                        "md5": finfo.get("md5", ""),
                    }
                    break
    return {
        "id": asset_id,
        "name": meta.get("name", asset_id),
        "page_url": f"https://polyhaven.com/a/{asset_id}",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "authors": list((meta.get("authors") or {}).keys()),
        "categories": meta.get("categories", [])[:6],
        "max_resolution": meta.get("max_resolution"),
        "download_count": int(meta.get("download_count", 0) or 0),
        "channels_1k": channels_1k,
        "channels_2k": channels_2k,
    }


def _extract_polyhaven_model_files(asset_id: str, files_json: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    gltf_node = files_json.get("gltf", {})
    downloads: Dict[str, Dict[str, Any]] = {}
    for res_key in ("1k", "2k"):
        ginfo = (gltf_node.get(res_key) or {}).get("gltf")
        if isinstance(ginfo, dict) and ginfo.get("url"):
            downloads[f"{res_key}_gltf"] = {
                "url": ginfo["url"],
                "size_bytes": int(ginfo.get("size", 0) or 0),
                "md5": ginfo.get("md5", ""),
            }
    return {
        "id": asset_id,
        "name": meta.get("name", asset_id),
        "page_url": f"https://polyhaven.com/a/{asset_id}",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "authors": list((meta.get("authors") or {}).keys()),
        "categories": meta.get("categories", [])[:6],
        "download_count": int(meta.get("download_count", 0) or 0),
        "downloads": downloads,
    }


def harvest_polyhaven_catalog(
    *,
    curated_hdris: Sequence[str] = DEFAULT_CURATED_HDRI_PACK,
    curated_textures: Sequence[str] = DEFAULT_CURATED_PBR_PACK,
    curated_models: Sequence[str] = DEFAULT_CURATED_MODEL_PACK,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Query live Poly Haven CC0 API across all HDRIs, textures, models + curated file URLs."""
    raw_by_type: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {
            t: ex.submit(_http_get_json, f"https://api.polyhaven.com/assets?t={t}")
            for t in ("hdris", "textures", "models")
        }
        for t, fut in futs.items():
            raw_by_type[t] = fut.result()

    # Build category histograms + compact full indexes (all 2,400+ CC0 items!)
    cat_counts: Dict[str, Dict[str, int]] = {}
    compact_index: Dict[str, List[Dict[str, Any]]] = {}
    for t in ("hdris", "textures", "models"):
        counts: Dict[str, int] = {}
        items: List[Dict[str, Any]] = []
        for aid, meta in sorted(raw_by_type[t].items()):
            for c in meta.get("categories", []):
                counts[c] = counts.get(c, 0) + 1
            items.append(_compact_polyhaven_entry(aid, meta, t))
        cat_counts[t] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25])
        compact_index[t] = items

    # Pull verified direct 1K/2K file URLs for curated packs
    curated_ids = [
        ("hdris", aid) for aid in curated_hdris if aid in raw_by_type["hdris"]
    ] + [
        ("textures", aid) for aid in curated_textures if aid in raw_by_type["textures"]
    ] + [
        ("models", aid) for aid in curated_models if aid in raw_by_type["models"]
    ]

    def _fetch_curated(pair: Tuple[str, str]) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        t, aid = pair
        try:
            fjson = _http_get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(aid)}")
            return t, aid, fjson
        except Exception:
            return t, aid, None

    curated_packs: Dict[str, List[Dict[str, Any]]] = {"hdris": [], "textures": [], "models": []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for t, aid, fjson in ex.map(_fetch_curated, curated_ids):
            if fjson is None:
                continue
            meta = raw_by_type[t][aid]
            if t == "hdris":
                curated_packs["hdris"].append(_extract_polyhaven_hdri_files(aid, fjson, meta))
            elif t == "textures":
                curated_packs["textures"].append(_extract_polyhaven_texture_files(aid, fjson, meta))
            else:
                curated_packs["models"].append(_extract_polyhaven_model_files(aid, fjson, meta))

    return {
        "source": "Poly Haven API",
        "api_base": "https://api.polyhaven.com",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "counts": {
            "hdris": len(raw_by_type["hdris"]),
            "textures": len(raw_by_type["textures"]),
            "models": len(raw_by_type["models"]),
            "total": sum(len(v) for v in raw_by_type.values()),
        },
        "top_categories": cat_counts,
        "curated_packs": curated_packs,
        "index": compact_index,
    }


def harvest_ambientcg_materials(
    *,
    categories: Sequence[str] = AMBIENTCG_CATEGORIES,
    limit_per_category: int = 100,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Query live AmbientCG CC0 v2 JSON API across core industrial/aerospace PBR categories."""

    def _fetch_cat(cat: str) -> Tuple[str, Dict[str, Any]]:
        qs = urllib.parse.urlencode({"type": "Material", "limit": str(limit_per_category), "q": cat})
        url = f"https://ambientcg.com/api/v2/full_json?{qs}"
        data = _http_get_json(url, timeout=25)
        return cat, data

    per_category_totals: Dict[str, int] = {}
    deduped: Dict[str, Dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for cat, payload in ex.map(_fetch_cat, categories):
            per_category_totals[cat] = int(payload.get("numberOfResults", 0) or 0)
            for item in payload.get("foundAssets", []):
                aid = str(item.get("assetId", "")).strip()
                if not aid:
                    continue
                if aid not in deduped:
                    deduped[aid] = {
                        "id": aid,
                        "name": str(item.get("displayName", aid)),
                        "category": str(item.get("displayCategory", cat)),
                        "query_buckets": [cat],
                        "creation_method": str(item.get("creationMethod", "")),
                        "maps": list(item.get("maps") or [])[:8],
                        "url": str(item.get("shortLink", f"https://ambientcg.com/a/{aid}")),
                        "license_url": CC0_LICENSE_URL,
                    }
                elif cat not in deduped[aid]["query_buckets"]:
                    deduped[aid]["query_buckets"].append(cat)

    items_sorted = sorted(deduped.values(), key=lambda x: x["id"])
    return {
        "source": "AmbientCG API v2",
        "api_url": "https://ambientcg.com/api/v2/full_json",
        "license": "CC0 1.0 Universal",
        "license_url": CC0_LICENSE_URL,
        "queried_categories": list(categories),
        "category_reported_totals": per_category_totals,
        "indexed_unique_materials": len(items_sorted),
        "materials": items_sorted,
    }


def harvest_nasa_public_domain_media(
    *,
    queries: Sequence[Tuple[str, str]] = NASA_MEDIA_QUERIES,
    per_query_limit: int = 8,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Query live NASA Images & Video Library with strict anti-CGI provenance verification."""

    def _fetch_query(pair: Tuple[str, str]) -> Tuple[str, str, Dict[str, Any]]:
        query, media_type = pair
        qs = urllib.parse.urlencode({"q": query, "media_type": media_type, "page_size": str(per_query_limit * 2)})
        url = f"https://images-api.nasa.gov/search?{qs}"
        data = _http_get_json(url, timeout=25)
        return query, media_type, data

    query_totals: Dict[str, int] = {}
    rejected_cgi_count = 0
    seen_ids: Dict[str, Dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for query, media_type, payload in ex.map(_fetch_query, queries):
            coll = payload.get("collection", {})
            total_hits = int((coll.get("metadata") or {}).get("total_hits", 0) or 0)
            query_totals[f"{media_type}:{query}"] = total_hits
            accepted_for_query = 0
            for raw_item in coll.get("items", []):
                data_list = raw_item.get("data") or []
                if not data_list:
                    continue
                meta = data_list[0]
                nasa_id = str(meta.get("nasa_id", "")).strip()
                title = str(meta.get("title", "")).strip()
                desc = str(meta.get("description", "")).strip()
                kws = [str(k) for k in (meta.get("keywords") or [])]
                is_real, _reason = is_real_non_cgi_media(title, desc, kws)
                if not is_real:
                    rejected_cgi_count += 1
                    continue
                if not nasa_id or nasa_id in seen_ids:
                    continue
                preview_url = ""
                for lk in raw_item.get("links") or []:
                    if lk.get("rel") == "preview" and lk.get("href"):
                        preview_url = str(lk["href"])
                        break
                seen_ids[nasa_id] = {
                    "nasa_id": nasa_id,
                    "media_type": str(meta.get("media_type", media_type)),
                    "title": title[:120],
                    "center": str(meta.get("center", "")),
                    "date_created": str(meta.get("date_created", ""))[:10],
                    "photographer": str(meta.get("photographer", "")),
                    "query_source": query,
                    "preview_url": preview_url,
                    "collection_url": str(raw_item.get("href", "")),
                    "details_url": f"https://images.nasa.gov/details/{urllib.parse.quote(nasa_id)}",
                    "license": US_GOV_PD_LICENSE,
                    "anti_cgi_verified": True,
                }
                accepted_for_query += 1
                if accepted_for_query >= per_query_limit:
                    break

    items_list = sorted(seen_ids.values(), key=lambda x: (x["media_type"], x["nasa_id"]))
    image_count = sum(1 for x in items_list if x["media_type"] == "image")
    video_count = sum(1 for x in items_list if x["media_type"] == "video")

    return {
        "source": "NASA Images and Video Library API",
        "api_url": "https://images-api.nasa.gov/search",
        "license": US_GOV_PD_LICENSE,
        "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
        "query_reported_hits": query_totals,
        "total_reported_hits_sum": sum(query_totals.values()),
        "anti_cgi_rejected_count": rejected_cgi_count,
        "verified_counts": {
            "images": image_count,
            "videos": video_count,
            "total": len(items_list),
        },
        "items": items_list,
    }


def download_curated_polyhaven_hdris(
    polyhaven_catalog: Dict[str, Any],
    *,
    hdri_dir: Path = DEFAULT_HDRI_DIR,
    specs: Sequence[Dict[str, str]] = DEFAULT_DOWNLOAD_HDRIS,
    max_bytes: int = MAX_REPO_HDRI_BYTES,
) -> List[Dict[str, Any]]:
    """Download curated 1K CC0 Poly Haven .hdr files (<= 1.4 MiB each) + write LICENSE_CC0.md."""
    hdri_dir.mkdir(parents=True, exist_ok=True)
    curated_by_id = {
        entry["id"]: entry
        for entry in (polyhaven_catalog.get("curated_packs") or {}).get("hdris", [])
    }

    downloaded_records: List[Dict[str, Any]] = []
    for spec in specs:
        aid = spec["id"]
        entry = curated_by_id.get(aid)
        if not entry:
            fjson = _http_get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(aid)}")
            assets_all = _http_get_json("https://api.polyhaven.com/assets?t=hdris")
            entry = _extract_polyhaven_hdri_files(aid, fjson, assets_all.get(aid, {"name": aid}))

        dl_1k = (entry.get("downloads") or {}).get("1k_hdr")
        if not dl_1k or not dl_1k.get("url"):
            raise RuntimeError(f"Poly Haven HDRI {aid!r} has no 1k .hdr download entry")
        advertised_size = int(dl_1k.get("size_bytes", 0))
        if advertised_size <= 0 or advertised_size > max_bytes:
            raise ValueError(
                f"Poly Haven HDRI {aid!r} 1k .hdr size {advertised_size:,} B exceeds cap {max_bytes:,} B ({max_bytes / MIB:.2f} MiB)"
            )

        target_path = hdri_dir / spec["filename"]
        raw = _http_get_bytes(dl_1k["url"], timeout=60, retries=2)
        if len(raw) > max_bytes:
            raise ValueError(f"Downloaded {spec['filename']} ({len(raw):,} B) exceeds {max_bytes:,} B cap")

        expected_md5 = str(dl_1k.get("md5", "")).lower().strip()
        actual_md5 = _md5_bytes(raw)
        if expected_md5 and actual_md5 != expected_md5:
            raise ValueError(f"MD5 mismatch for {spec['filename']}: expected {expected_md5}, got {actual_md5}")

        target_path.write_bytes(raw)
        verification = verify_radiance_hdr_file(target_path, max_bytes=max_bytes)
        if not verification["ok"]:
            target_path.unlink(missing_ok=True)
            raise ValueError(f"Radiance HDR verification failed for {spec['filename']}: {verification['errors']}")

        downloaded_records.append({
            "id": aid,
            "name": entry.get("name", aid),
            "role": spec["role"],
            "use_case": spec["use_case"],
            "repo_rel_path": f"media/hdri/{spec['filename']}",
            "source_url": dl_1k["url"],
            "page_url": entry.get("page_url", f"https://polyhaven.com/a/{aid}"),
            "authors": entry.get("authors", []),
            "evs_cap": entry.get("evs_cap"),
            "whitebalance_k": entry.get("whitebalance_k"),
            "license": "CC0 1.0 Universal",
            "license_url": CC0_LICENSE_URL,
            "verification": verification,
        })

    _write_hdri_license_markdown(hdri_dir / "LICENSE_CC0.md", downloaded_records)
    return downloaded_records


def _write_hdri_license_markdown(license_path: Path, records: Sequence[Dict[str, Any]]) -> None:
    lines: List[str] = [
        "# Photographed HDRI Environment Maps — CC0 1.0 Public Domain Attribution",
        "",
        "All `.hdr` Radiance RGBE equirectangular environment maps in this directory are",
        "**real photographed unclipped HDRIs** sourced from [Poly Haven](https://polyhaven.com/hdris)",
        "and dedicated to the public domain under the **Creative Commons Zero (CC0 1.0 Universal)** license:",
        "",
        f"- License Deed: <{CC0_LICENSE_URL}>",
        "- Offline Three.js Loader: `vendor/RGBELoader.js` -> `THREE.PMREMGenerator` (zero external CDN URLs)",
        f"- Per-File Repo Cap: `<= {MAX_REPO_HDRI_BYTES / MIB:.2f} MiB` (`{MAX_REPO_HDRI_BYTES:,}` bytes)",
        "",
        "## Included Environment Maps",
        "",
        "| File | Poly Haven Asset | Role | Photographers | EVs | Resolution | Size | SHA-256 (prefix) |",
        "|---|---|---|---|---:|---|---:|---|",
    ]
    for rec in records:
        ver = rec["verification"]
        authors_str = ", ".join(rec.get("authors") or ["Poly Haven"])
        evs = rec.get("evs_cap") if rec.get("evs_cap") is not None else "n/a"
        res_str = f"{ver['width']}x{ver['height']}"
        sz_str = f"{ver['size_mib']:.3f} MiB ({ver['size_bytes']:,} B)"
        sha_short = ver["sha256"][:16]
        lines.append(
            f"| `{ver['filename']}` | [{rec['name']}]({rec['page_url']}) | `{rec['role']}` | {authors_str} | {evs} | `{res_str}` | {sz_str} | `{sha_short}` |"
        )

    lines.extend([
        "",
        "## Verification & Provenance",
        "",
        "Each file is verified by `asset_lake/forza_10mb_asset_lake.py` to confirm:",
        "1. Authentic Radiance header (`#?RADIANCE` and `FORMAT=32-bit_rle_rgbe`).",
        "2. Exact MD5 checksum match against `https://api.polyhaven.com/files/<asset_id>`.",
        "3. File size strictly `<= 1.40 MiB` so Git repositories remain lightweight while higher-resolution 2K/4K/8K HDRIs cache outside Git in `~/.cache/teleion-asset-lake/`.",
        "",
    ])
    license_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Forza 10 MB Three.js LOD Budget Enforcer (`AP-F01` through `AP-F06`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ForzaBudgetFinding:
    rule_id: str
    severity: str  # "BLOCK" or "WARN"
    subject: str
    message: str
    measured: Any
    required: Any
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ForzaBundleReport:
    bundle_id: str
    name: str
    status: str  # "PASS" or "BLOCKED"
    ok: bool
    block_count: int
    warn_count: int
    budget_breakdown: Dict[str, Any]
    compression_savings: Dict[str, Any]
    vram_breakdown: Dict[str, Any]
    gates: Dict[str, Dict[str, Any]]
    findings: List[ForzaBudgetFinding]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "name": self.name,
            "status": self.status,
            "ok": self.ok,
            "block_count": self.block_count,
            "warn_count": self.warn_count,
            "budget_breakdown": self.budget_breakdown,
            "compression_savings": self.compression_savings,
            "vram_breakdown": self.vram_breakdown,
            "gates": self.gates,
            "findings": [f.to_dict() for f in self.findings],
        }


def estimate_draco_meshopt_bytes(
    lod0_triangles: int,
    *,
    lod1_ratio: float = 0.35,
    lod2_ratio: float = 0.10,
    compression: str = "meshopt+zstd",
) -> Dict[str, Any]:
    """Estimate uncompressed GLB vs Draco / Meshopt+Zstd wire size across LOD0+LOD1+LOD2."""
    total_tris = max(0, int(round(lod0_triangles * (1.0 + max(0.0, lod1_ratio) + max(0.0, lod2_ratio)))))
    # Uncompressed interleaved glTF mesh: ~38 bytes/tri (float32 pos/normal/uv/tangent + uint32 indices)
    raw_bytes = total_tris * 38
    comp_low = (compression or "none").lower()
    if "draco" in comp_low:
        bytes_per_tri = 4.8
    elif "meshopt" in comp_low:
        bytes_per_tri = 6.2
    else:
        bytes_per_tri = 38.0
    compressed_bytes = int(round(total_tris * bytes_per_tri))
    savings_pct = round((1.0 - (compressed_bytes / raw_bytes)) * 100.0, 2) if raw_bytes > 0 else 0.0
    return {
        "total_lod_triangles": total_tris,
        "compression": compression,
        "raw_glb_bytes": raw_bytes,
        "raw_glb_mib": round(raw_bytes / MIB, 4),
        "estimated_compressed_bytes": compressed_bytes,
        "estimated_compressed_mib": round(compressed_bytes / MIB, 4),
        "wire_savings_pct": savings_pct,
    }


def estimate_ktx2_vram_bytes(
    *,
    macro_pbr_resolution: int = 2048,
    pbr_channels: Sequence[str] = ("albedo", "tangent_normal", "orm"),
    texture_compression: str = "ktx2_uastc_etc1s",
    micro_detail_resolution: int = 1024,
    pmrem_cube_size: int = 256,
    lod0_triangles: int = 220_000,
    lod1_ratio: float = 0.35,
    lod2_ratio: float = 0.10,
) -> Dict[str, Any]:
    """Estimate WebGL2 GPU VRAM footprint with KTX2 (UASTC/ETC1S -> BC7/ASTC/BC1) vs RGBA8."""
    mip_factor = 4.0 / 3.0
    macro_px = max(1, int(macro_pbr_resolution)) ** 2
    micro_px = max(1, int(micro_detail_resolution)) ** 2

    comp_low = (texture_compression or "rgba8").lower()
    uses_ktx2 = "ktx2" in comp_low or "basisu" in comp_low or "uastc" in comp_low or "etc1s" in comp_low

    # Count effective GPU texture surfaces: packed ORM is 1 surface, unpacked AO+Rough+Metal is 3 surfaces
    norm_channels = [c.lower().strip() for c in pbr_channels]
    gpu_surfaces: List[Tuple[str, float]] = []
    for ch in norm_channels:
        if ch in ("albedo", "diffuse", "basecolor", "emissive"):
            # ETC1S transcodes to BC1/ETC2 (~0.5 B/px); UASTC transcodes to BC7/ASTC (~1.0 B/px)
            bpp = 0.5 if ("etc1s" in comp_low and uses_ktx2) else (1.0 if uses_ktx2 else 4.0)
            gpu_surfaces.append((ch, bpp))
        else:
            # Tangent Normal, Packed ORM, Clearcoat: UASTC -> BC7/BC5/ASTC (1.0 B/px)
            bpp = 1.0 if uses_ktx2 else 4.0
            gpu_surfaces.append((ch, bpp))

    macro_vram_bytes = int(round(sum(macro_px * bpp * mip_factor for _, bpp in gpu_surfaces)))
    macro_rgba8_bytes = int(round(len(gpu_surfaces) * macro_px * 4.0 * mip_factor))

    micro_bpp = 1.0 if uses_ktx2 else 4.0
    # 2 micro-detail tiled surfaces (micro tangent normal + micro roughness/grain)
    micro_vram_bytes = int(round(2 * micro_px * micro_bpp * mip_factor))
    micro_rgba8_bytes = int(round(2 * micro_px * 4.0 * mip_factor))

    # PMREM cubeUV / FP16 cubemap (6 faces * size^2 * 8 B/px RGBA16F * mip_factor)
    pmrem_vram_bytes = int(round(6 * (pmrem_cube_size ** 2) * 8.0 * mip_factor))

    # GPU vertex/index buffers across LOD0+LOD1+LOD2 (~32 bytes/tri quantized in WebGL2)
    total_tris = int(round(lod0_triangles * (1.0 + max(0.0, lod1_ratio) + max(0.0, lod2_ratio))))
    geom_vram_bytes = total_tris * 32

    total_vram_bytes = macro_vram_bytes + micro_vram_bytes + pmrem_vram_bytes + geom_vram_bytes
    uncompressed_vram_bytes = macro_rgba8_bytes + micro_rgba8_bytes + pmrem_vram_bytes + geom_vram_bytes
    vram_savings_pct = (
        round((1.0 - (total_vram_bytes / uncompressed_vram_bytes)) * 100.0, 2)
        if uncompressed_vram_bytes > 0
        else 0.0
    )

    # Wire estimate for KTX2 vs PNG macro textures
    wire_ktx2_bytes = int(round(macro_vram_bytes * 0.34)) if uses_ktx2 else int(round(macro_rgba8_bytes * 0.48))
    wire_png_bytes = int(round(macro_rgba8_bytes * 0.45))

    return {
        "texture_compression": texture_compression,
        "uses_ktx2_gpu_compression": uses_ktx2,
        "gpu_surface_count": len(gpu_surfaces),
        "macro_pbr_vram_bytes": macro_vram_bytes,
        "micro_detail_vram_bytes": micro_vram_bytes,
        "pmrem_hdri_vram_bytes": pmrem_vram_bytes,
        "geometry_vram_bytes": geom_vram_bytes,
        "total_vram_bytes": total_vram_bytes,
        "total_vram_mib": round(total_vram_bytes / MIB, 4),
        "uncompressed_rgba8_vram_bytes": uncompressed_vram_bytes,
        "uncompressed_rgba8_vram_mib": round(uncompressed_vram_bytes / MIB, 4),
        "vram_savings_pct": vram_savings_pct,
        "estimated_macro_ktx2_wire_bytes": wire_ktx2_bytes,
        "estimated_macro_png_wire_bytes": wire_png_bytes,
        "estimated_ktx2_wire_savings_pct": (
            round((1.0 - (wire_ktx2_bytes / wire_png_bytes)) * 100.0, 2) if wire_png_bytes > 0 else 0.0
        ),
    }


def _resolve_bundle_file_size(path_val: Optional[str], repo_root: Path) -> Optional[Path]:
    if not path_val:
        return None
    p = Path(path_val)
    if not p.is_absolute():
        p = (repo_root / p).resolve()
    return p


def validate_forza_10mb_bundle(
    bundle_spec: Dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    strict_critic: bool = False,
) -> ForzaBundleReport:
    """Enforce all 6 Forza-Tier WebGL2 10 MB LOD Budget & Quality Gates (AP-F01 through AP-F06)."""
    bundle_id = str(bundle_spec.get("bundle_id", "unnamed_bundle"))
    name = str(bundle_spec.get("name", bundle_id))
    findings: List[ForzaBudgetFinding] = []
    gates: Dict[str, Dict[str, Any]] = {}

    # Resolve optional real HDRI file on disk to measure actual size & verify #?RADIANCE header
    hdri_path_str = bundle_spec.get("hdri_path")
    hdri_file = _resolve_bundle_file_size(hdri_path_str, repo_root)
    hdri_verification: Optional[Dict[str, Any]] = None
    if hdri_file is not None and hdri_file.exists():
        hdri_verification = verify_radiance_hdr_file(
            hdri_file, max_bytes=FORZA_COMPONENT_CAPS_BYTES["hdri_bytes"]
        )

    # Extract byte counts (allow actual file measurement override if hdri_bytes omitted)
    geom_bytes = int(bundle_spec.get("geometry_bytes", 0) or 0)
    macro_bytes = int(bundle_spec.get("macro_pbr_bytes", 0) or 0)
    micro_bytes = int(bundle_spec.get("micro_detail_bytes", 0) or 0)
    hdri_bytes = int(
        bundle_spec.get("hdri_bytes")
        if bundle_spec.get("hdri_bytes") is not None
        else (hdri_verification["size_bytes"] if hdri_verification else 0)
    )
    meta_audio_bytes = int(bundle_spec.get("metadata_audio_bytes", 0) or 0)
    total_bytes = geom_bytes + macro_bytes + micro_bytes + hdri_bytes + meta_audio_bytes

    # ---- AP-F01: Total <= 10.0 MiB + Per-Component Budget Ceilings ----
    f01_blocks: List[str] = []
    if total_bytes > FORZA_10MB_BUDGET_BYTES:
        f01_blocks.append("total_bundle_over_10mb")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F01",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Total compressed bundle {total_bytes / MIB:.3f} MiB exceeds Forza 10.000 MiB hard ceiling.",
            measured=total_bytes,
            required=FORZA_10MB_BUDGET_BYTES,
            remediation="Apply Draco/Meshopt quantization to GLB (<= 3.5 MiB) and KTX2 ETC1S/UASTC supercompression to 2K PBR maps (<= 4.5 MiB).",
        ))
    elif total_bytes <= 0:
        f01_blocks.append("empty_bundle")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F01",
            severity="BLOCK",
            subject=bundle_id,
            message="Total compressed bundle size is 0 bytes.",
            measured=total_bytes,
            required="> 0 and <= 10.0 MiB",
            remediation="Provide real compressed geometry, PBR, micro-detail, and HDRI byte sizes.",
        ))

    component_measured = {
        "geometry_bytes": geom_bytes,
        "macro_pbr_bytes": macro_bytes,
        "micro_detail_bytes": micro_bytes,
        "hdri_bytes": hdri_bytes,
    }
    for comp_key, cap_bytes in FORZA_COMPONENT_CAPS_BYTES.items():
        val = component_measured[comp_key]
        if val > cap_bytes:
            f01_blocks.append(comp_key)
            findings.append(ForzaBudgetFinding(
                rule_id="AP-F01",
                severity="BLOCK",
                subject=bundle_id,
                message=f"Component `{comp_key}` is {val / MIB:.3f} MiB, exceeding cap {cap_bytes / MIB:.3f} MiB.",
                measured=val,
                required=cap_bytes,
                remediation=f"Reduce `{comp_key}` below {cap_bytes / MIB:.2f} MiB via quantization, KTX2 supercompression, or 1K HDRI downscaling.",
            ))
    gates["AP-F01"] = {
        "status": "BLOCK" if f01_blocks else "PASS",
        "total_mib": round(total_bytes / MIB, 4),
        "cap_mib": 10.0,
        "failed_components": f01_blocks,
    }

    # ---- AP-F02: Real CAD / Scan / High-Poly LOD0 >= 75,000 tris + LOD1/LOD2 Ratios ----
    lod0_tris = int(bundle_spec.get("lod0_triangles", 0) or 0)
    geom_source = str(bundle_spec.get("geometry_source", "unknown")).lower()
    geom_comp = str(bundle_spec.get("geometry_compression", "none")).lower()
    lod_ratios = bundle_spec.get("lod_ratios") or {}
    lod0_r = float(lod_ratios.get("lod0", 0.0) or 0.0)
    lod1_r = float(lod_ratios.get("lod1", 0.0) or 0.0)
    lod2_r = float(lod_ratios.get("lod2", 0.0) or 0.0)

    f02_blocks: List[str] = []
    banned_sources = {"primitive_lowpoly", "box_proxy", "toy_mesh", "unknown", ""}
    if lod0_tris < MIN_LOD0_TRIANGLES:
        f02_blocks.append("lod0_below_75k")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F02",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Hero LOD0 geometry has {lod0_tris:,} triangles (< {MIN_LOD0_TRIANGLES:,} hard floor; target 150K-350K).",
            measured=lod0_tris,
            required=MIN_LOD0_TRIANGLES,
            remediation="Source a real open-source CAD/scan mesh (FlightGear, NASA-3D-Resources, OpenVSP) or escalate subdivision to >= 75,000 tris (target 150K-350K).",
        ))
    if geom_source in banned_sources:
        f02_blocks.append("unverified_geometry_source")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F02",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Geometry source `{geom_source}` violates real CAD / scan / escalated high-poly requirement.",
            measured=geom_source,
            required="real_cad | photogrammetry_scan | subd_escalated_cad | gltf_draco_cad | meshopt_cad",
            remediation="Replace primitive/toy geometry with a real CAD or photogrammetry asset.",
        ))
    lod_chain_valid = (
        abs(lod0_r - 1.0) <= 1e-6
        and 0.20 <= lod1_r <= 0.50
        and 0.05 <= lod2_r <= 0.20
        and lod0_r > lod1_r > lod2_r > 0.0
    )
    if not lod_chain_valid:
        f02_blocks.append("invalid_lod_chain")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F02",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Missing or non-monotonic LOD reduction ratios (got lod0={lod0_r}, lod1={lod1_r}, lod2={lod2_r}).",
            measured={"lod0": lod0_r, "lod1": lod1_r, "lod2": lod2_r},
            required={"lod0": 1.0, "lod1": "0.25-0.45 (target 0.35)", "lod2": "0.05-0.18 (target 0.10)"},
            remediation="Define full 3-tier LOD chain (`100% -> 35% -> 10%`) via meshoptimizer/gltfpack simplification.",
        ))
    gates["AP-F02"] = {
        "status": "BLOCK" if f02_blocks else "PASS",
        "lod0_triangles": lod0_tris,
        "lod_ratios": {"lod0": lod0_r, "lod1": lod1_r, "lod2": lod2_r},
        "geometry_source": geom_source,
        "geometry_compression": geom_comp,
    }

    # ---- AP-F03: Real Photographed CC0 HDRI bound via PMREM ----
    hdri_enabled = bool(bundle_spec.get("hdri_enabled", False))
    pmrem_prefiltered = bool(bundle_spec.get("pmrem_prefiltered", False))
    hdri_source_type = str(bundle_spec.get("hdri_source_type", "synthetic_only")).lower()
    hdri_format = str(bundle_spec.get("hdri_format", "")).lower().lstrip(".")
    f03_blocks: List[str] = []

    if not hdri_enabled or hdri_source_type in ("synthetic_only", "procedural_only", "none", ""):
        f03_blocks.append("synthetic_only_lighting")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F03",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Synthetic-only lighting detected (`hdri_enabled={hdri_enabled}`, `hdri_source_type={hdri_source_type!r}`).",
            measured={"hdri_enabled": hdri_enabled, "hdri_source_type": hdri_source_type},
            required="Real photographed CC0/PD .hdr or .exr bound via THREE.PMREMGenerator",
            remediation="Load a real photographed Poly Haven CC0 1K .hdr via vendor/RGBELoader.js and bind via PMREMGenerator.fromEquirectangular().",
        ))
    if not pmrem_prefiltered:
        f03_blocks.append("missing_pmrem")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F03",
            severity="BLOCK",
            subject=bundle_id,
            message="HDRI environment map is not prefiltered through PMREMGenerator.",
            measured=pmrem_prefiltered,
            required=True,
            remediation="Prefilter loaded HDRI with `pmremGenerator.fromEquirectangular(hdrTex).texture` and assign to `scene.environment`.",
        ))
    if hdri_format not in ("hdr", "exr"):
        f03_blocks.append("invalid_hdri_format")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F03",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Unsupported HDRI format `{hdri_format!r}` (expected Radiance `.hdr` or `.exr`).",
            measured=hdri_format,
            required="hdr | exr",
            remediation="Use unclipped 32-bit Radiance `.hdr` (`#?RADIANCE`) or OpenEXR `.exr` environment maps.",
        ))
    if hdri_path_str and hdri_file is not None:
        if not hdri_file.exists():
            f03_blocks.append("hdri_file_missing")
            findings.append(ForzaBudgetFinding(
                rule_id="AP-F03",
                severity="BLOCK",
                subject=bundle_id,
                message=f"Referenced HDRI file `{hdri_path_str}` does not exist on disk.",
                measured=hdri_path_str,
                required="existing valid .hdr/.exr file",
                remediation="Run `python3 asset_lake/forza_10mb_asset_lake.py --harvest-live` to fetch curated CC0 HDRIs.",
            ))
        elif hdri_format == "hdr" and hdri_verification is not None and not hdri_verification["ok"]:
            f03_blocks.append("hdri_header_invalid")
            findings.append(ForzaBudgetFinding(
                rule_id="AP-F03",
                severity="BLOCK",
                subject=bundle_id,
                message=f"HDRI `{hdri_path_str}` failed #?RADIANCE header/size verification: {hdri_verification['errors']}.",
                measured=hdri_verification["errors"],
                required="valid #?RADIANCE 32-bit_rle_rgbe <= 1.5 MiB",
                remediation="Replace with a verified Poly Haven 1K .hdr file.",
            ))
    gates["AP-F03"] = {
        "status": "BLOCK" if f03_blocks else "PASS",
        "hdri_enabled": hdri_enabled,
        "pmrem_prefiltered": pmrem_prefiltered,
        "hdri_source_type": hdri_source_type,
        "hdri_format": hdri_format,
        "hdri_verified_on_disk": bool(hdri_verification and hdri_verification.get("ok")),
    }

    # ---- AP-F04: >= 2048^2 Macro PBR (Albedo + Normal + Packed ORM) + >= 16x Micro-Detail + GPU LEADR ----
    macro_res = int(bundle_spec.get("macro_pbr_resolution", 0) or 0)
    raw_channels = [str(c).lower().strip() for c in (bundle_spec.get("pbr_channels") or [])]
    channel_set = set(raw_channels)
    has_albedo = bool(channel_set & {"albedo", "diffuse", "basecolor"})
    has_normal = bool(channel_set & {"tangent_normal", "normal", "nor_gl"})
    has_orm = ("orm" in channel_set) or ({"ao", "roughness", "metalness"}.issubset(channel_set))
    macro_source = str(bundle_spec.get("macro_pbr_source", "unknown")).lower()
    micro_tiling = float(bundle_spec.get("micro_detail_tiling", 0.0) or 0.0)
    gpu_leadr = bool(bundle_spec.get("gpu_leadr_enabled", False))
    f04_blocks: List[str] = []

    if macro_res < MIN_MACRO_PBR_RES:
        f04_blocks.append("macro_pbr_below_2048")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F04",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Macro PBR resolution {macro_res}px is below 2048px Forza hero floor.",
            measured=macro_res,
            required=MIN_MACRO_PBR_RES,
            remediation="Bake or source >= 2048x2048 Albedo, Tangent Normal, and Packed ORM maps via Poly Haven/AmbientCG or 2.5D projection.",
        ))
    if not (has_albedo and has_normal and has_orm):
        f04_blocks.append("missing_pbr_channels")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F04",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Incomplete PBR channel set {sorted(channel_set)} (requires Albedo + Tangent Normal + Packed ORM).",
            measured=sorted(channel_set),
            required=["albedo", "tangent_normal", "orm"],
            remediation="Pack AO (R), Roughness (G), and Metalness (B) into a single KTX2 ORM texture alongside Albedo and Tangent Normal.",
        ))
    if macro_source in ("flat_procedural_camo", "solid_color", "cartoon_blotch", "unknown", ""):
        f04_blocks.append("non_photoreal_pbr_source")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F04",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Macro PBR source `{macro_source}` is banned (requires scanned CC0 or 2.5D-projected real textures).",
            measured=macro_source,
            required="scanned_cc0 | photogrammetry_baked | projected_2_5d_real_photo",
            remediation="Replace flat procedural camo with scanned Poly Haven / AmbientCG CC0 PBR materials or 2.5D photo-projected atlases.",
        ))
    if micro_tiling < MIN_MICRO_DETAIL_TILING:
        f04_blocks.append("micro_tiling_below_16x")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F04",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Tiled micro-detail normal repeat {micro_tiling}x is below {MIN_MICRO_DETAIL_TILING}x minimum.",
            measured=micro_tiling,
            required=MIN_MICRO_DETAIL_TILING,
            remediation="Tile a 1024^2 scanned micro-detail normal map (brushed metal, carbon weave, rivets, paint peel) at >= 16x UV repeat.",
        ))
    if not gpu_leadr:
        f04_blocks.append("missing_gpu_leadr")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F04",
            severity="BLOCK",
            subject=bundle_id,
            message="GPU dFdx/dFdy LEADR specular roughness broadening is disabled.",
            measured=gpu_leadr,
            required=True,
            remediation="Enable GPU LEADR normal-variance roughness broadening in fragment shader to eliminate sub-pixel specular fireflies.",
        ))
    gates["AP-F04"] = {
        "status": "BLOCK" if f04_blocks else "PASS",
        "macro_pbr_resolution": macro_res,
        "pbr_channels": sorted(channel_set),
        "macro_pbr_source": macro_source,
        "micro_detail_tiling": micro_tiling,
        "gpu_leadr_enabled": gpu_leadr,
    }

    # ---- AP-F05: Runtime WebGL2 Budget (<= 15 Draw Calls + <= 64 MiB GPU VRAM via KTX2) ----
    draw_calls = int(bundle_spec.get("hero_draw_calls", 999) or 999)
    instanced_fasteners = int(bundle_spec.get("instanced_fasteners", 0) or 0)
    instanced_enabled = bool(bundle_spec.get("instanced_details_enabled", instanced_fasteners >= 1500))
    tex_comp = str(bundle_spec.get("texture_compression", "ktx2_uastc_etc1s"))
    micro_res = int(bundle_spec.get("micro_detail_resolution", 1024) or 1024)
    pmrem_size = int(bundle_spec.get("pmrem_cube_size", 256) or 256)

    vram_est = estimate_ktx2_vram_bytes(
        macro_pbr_resolution=max(macro_res, 512),
        pbr_channels=raw_channels or ("albedo", "tangent_normal", "orm"),
        texture_compression=tex_comp,
        micro_detail_resolution=micro_res,
        pmrem_cube_size=pmrem_size,
        lod0_triangles=max(lod0_tris, 1000),
        lod1_ratio=lod1_r if lod1_r > 0 else 0.35,
        lod2_ratio=lod2_r if lod2_r > 0 else 0.10,
    )
    gpu_vram_bytes = int(bundle_spec.get("gpu_vram_bytes") or vram_est["total_vram_bytes"])
    f05_blocks: List[str] = []

    if draw_calls > MAX_HERO_DRAW_CALLS:
        f05_blocks.append("draw_calls_over_15")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F05",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Hero vehicle uses {draw_calls} draw calls (> {MAX_HERO_DRAW_CALLS} Forza WebGL2 budget).",
            measured=draw_calls,
            required=MAX_HERO_DRAW_CALLS,
            remediation="Merge static opaque sub-meshes by material and use THREE.InstancedMesh for fasteners, bolts, turbine blades, and wheels.",
        ))
    if not instanced_enabled:
        f05_blocks.append("non_instanced_micro_parts")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F05",
            severity="BLOCK",
            subject=bundle_id,
            message="Instanced detail batching (`InstancedMesh` for fasteners/wheels/bolts) is disabled.",
            measured={"instanced_details_enabled": instanced_enabled, "instanced_fasteners": instanced_fasteners},
            required="instanced_details_enabled=True (or >= 1,500 instanced fasteners)",
            remediation="Batch repeating rivets, bolts, lug nuts, and nozzle actuators into InstancedMesh draw calls.",
        ))
    if gpu_vram_bytes > MAX_GPU_VRAM_BYTES:
        f05_blocks.append("vram_over_64mb")
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F05",
            severity="BLOCK",
            subject=bundle_id,
            message=f"Estimated GPU VRAM {gpu_vram_bytes / MIB:.2f} MiB exceeds 64.00 MiB Forza WebGL2 hero cap.",
            measured=gpu_vram_bytes,
            required=MAX_GPU_VRAM_BYTES,
            remediation="Transcode 2K/4K PNGs to KTX2 BasisU (ETC1S for Albedo, UASTC for Normal/ORM) to keep GPU texture VRAM <= 35 MiB.",
        ))
    gates["AP-F05"] = {
        "status": "BLOCK" if f05_blocks else "PASS",
        "hero_draw_calls": draw_calls,
        "max_draw_calls": MAX_HERO_DRAW_CALLS,
        "instanced_details_enabled": instanced_enabled,
        "gpu_vram_mib": round(gpu_vram_bytes / MIB, 4),
        "max_gpu_vram_mib": 64.0,
    }

    # ---- AP-F06: Real-Photo Setpoint Critic Floor >= 78/100 (or documented gap + auto-mutation prescription) ----
    critic_score_raw = bundle_spec.get("real_photo_critic_score")
    documented_gap = str(bundle_spec.get("documented_gap", "") or "").strip()
    auto_prescription = bundle_spec.get("auto_mutation_prescription") or []
    f06_status = "PASS"

    if critic_score_raw is None:
        f06_status = "BLOCK"
        findings.append(ForzaBudgetFinding(
            rule_id="AP-F06",
            severity="BLOCK",
            subject=bundle_id,
            message="Missing real-photo setpoint critic evaluation (`real_photo_critic_score` is None).",
            measured=None,
            required=f">= {MIN_CRITIC_SCORE}/100",
            remediation="Score candidate renders with `vision_fidelity/real_photo_reference_harness.py` before shipping.",
        ))
    else:
        critic_score = float(critic_score_raw)
        if critic_score < MIN_CRITIC_SCORE:
            gap_delta = round(MIN_CRITIC_SCORE - critic_score, 2)
            has_doc_remediation = bool(documented_gap) and bool(auto_prescription)
            if has_doc_remediation and not strict_critic:
                f06_status = "WARN"
                findings.append(ForzaBudgetFinding(
                    rule_id="AP-F06",
                    severity="WARN",
                    subject=bundle_id,
                    message=f"Real-photo critic score {critic_score:.2f}/100 is {gap_delta:.2f} pts below {MIN_CRITIC_SCORE} (documented gap with {len(auto_prescription)} auto-mutation prescriptions).",
                    measured=critic_score,
                    required=MIN_CRITIC_SCORE,
                    remediation=f"Apply documented prescription ({documented_gap}) and re-score.",
                ))
            else:
                f06_status = "BLOCK"
                findings.append(ForzaBudgetFinding(
                    rule_id="AP-F06",
                    severity="BLOCK",
                    subject=bundle_id,
                    message=f"Real-photo critic score {critic_score:.2f}/100 is below {MIN_CRITIC_SCORE}/100 floor without documented gap & auto-mutation prescription.",
                    measured=critic_score,
                    required=MIN_CRITIC_SCORE,
                    remediation="Run real-photo critic loop (`real_photo_reference_harness.py`) and either reach >= 78/100 or attach documented_gap + auto_mutation_prescription.",
                ))
    gates["AP-F06"] = {
        "status": f06_status,
        "real_photo_critic_score": critic_score_raw,
        "floor_score": MIN_CRITIC_SCORE,
        "has_documented_gap": bool(documented_gap),
        "auto_mutation_count": len(auto_prescription),
    }

    geom_est = estimate_draco_meshopt_bytes(
        max(lod0_tris, 1),
        lod1_ratio=lod1_r if lod1_r > 0 else 0.35,
        lod2_ratio=lod2_r if lod2_r > 0 else 0.10,
        compression=geom_comp or "meshopt+zstd",
    )

    block_count = sum(1 for f in findings if f.severity == "BLOCK")
    warn_count = sum(1 for f in findings if f.severity == "WARN")
    ok = block_count == 0
    headroom = FORZA_10MB_BUDGET_BYTES - total_bytes

    budget_breakdown = {
        "geometry_bytes": geom_bytes,
        "geometry_mib": round(geom_bytes / MIB, 4),
        "macro_pbr_bytes": macro_bytes,
        "macro_pbr_mib": round(macro_bytes / MIB, 4),
        "micro_detail_bytes": micro_bytes,
        "micro_detail_mib": round(micro_bytes / MIB, 4),
        "hdri_bytes": hdri_bytes,
        "hdri_mib": round(hdri_bytes / MIB, 4),
        "metadata_audio_bytes": meta_audio_bytes,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / MIB, 4),
        "budget_cap_bytes": FORZA_10MB_BUDGET_BYTES,
        "budget_cap_mib": 10.0,
        "headroom_bytes": headroom,
        "headroom_mib": round(headroom / MIB, 4),
        "utilization_pct": round((total_bytes / FORZA_10MB_BUDGET_BYTES) * 100.0, 2),
    }

    raw_total_wire = geom_est["raw_glb_bytes"] + vram_est["estimated_macro_png_wire_bytes"] + micro_bytes * 3 + hdri_bytes
    compression_savings = {
        "geometry_draco_meshopt": geom_est,
        "estimated_uncompressed_wire_bytes": raw_total_wire,
        "estimated_uncompressed_wire_mib": round(raw_total_wire / MIB, 4),
        "actual_compressed_wire_bytes": total_bytes,
        "actual_compressed_wire_mib": round(total_bytes / MIB, 4),
        "total_wire_savings_pct": round((1.0 - (total_bytes / raw_total_wire)) * 100.0, 2) if raw_total_wire > 0 else 0.0,
        "ktx2_wire_savings_pct": vram_est["estimated_ktx2_wire_savings_pct"],
    }

    return ForzaBundleReport(
        bundle_id=bundle_id,
        name=name,
        status="PASS" if ok else "BLOCKED",
        ok=ok,
        block_count=block_count,
        warn_count=warn_count,
        budget_breakdown=budget_breakdown,
        compression_savings=compression_savings,
        vram_breakdown=vram_est,
        gates=gates,
        findings=findings,
    )


def build_reference_forza_bundles(repo_root: Path = REPO_ROOT) -> List[Dict[str, Any]]:
    """Build two canonical Forza-grade 10 MB reference bundle specifications backed by local CC0 HDRIs."""
    sky_hdr = repo_root / "media" / "hdri" / "kloppenheim_06_puresky_1k.hdr"
    studio_hdr = repo_root / "media" / "hdri" / "cyclorama_hard_light_1k.hdr"
    sky_bytes = sky_hdr.stat().st_size if sky_hdr.exists() else 1_173_154
    studio_bytes = studio_hdr.stat().st_size if studio_hdr.exists() else 1_409_707

    return [
        {
            "bundle_id": "forza_aerospace_f22_raptor_10mb",
            "name": "Forza-Tier 10 MB Aerospace Hero Bundle (F-22A Raptor + Golden Sky HDRI)",
            "geometry_bytes": int(2.65 * MIB),
            "macro_pbr_bytes": int(3.80 * MIB),
            "micro_detail_bytes": int(0.85 * MIB),
            "hdri_bytes": sky_bytes,
            "metadata_audio_bytes": int(0.10 * MIB),
            "lod0_triangles": 240_000,
            "lod_ratios": {"lod0": 1.0, "lod1": 0.35, "lod2": 0.10},
            "geometry_source": "real_cad",
            "geometry_compression": "meshopt+zstd",
            "hdri_enabled": True,
            "pmrem_prefiltered": True,
            "hdri_source_type": "photographed_cc0",
            "hdri_format": "hdr",
            "hdri_path": "media/hdri/kloppenheim_06_puresky_1k.hdr",
            "macro_pbr_resolution": 2048,
            "pbr_channels": ["albedo", "tangent_normal", "orm"],
            "macro_pbr_source": "scanned_cc0",
            "texture_compression": "ktx2_uastc_etc1s",
            "micro_detail_resolution": 1024,
            "micro_detail_tiling": 24,
            "gpu_leadr_enabled": True,
            "hero_draw_calls": 11,
            "instanced_fasteners": 2400,
            "instanced_details_enabled": True,
            "real_photo_critic_score": 84.6,
        },
        {
            "bundle_id": "forza_showroom_hypercar_10mb",
            "name": "Forza-Tier 10 MB Showroom Hypercar Bundle (CAD + 26-EV Cyclorama HDRI)",
            "geometry_bytes": int(3.10 * MIB),
            "macro_pbr_bytes": int(3.95 * MIB),
            "micro_detail_bytes": int(0.90 * MIB),
            "hdri_bytes": studio_bytes,
            "metadata_audio_bytes": int(0.08 * MIB),
            "lod0_triangles": 285_000,
            "lod_ratios": {"lod0": 1.0, "lod1": 0.35, "lod2": 0.10},
            "geometry_source": "gltf_draco_cad",
            "geometry_compression": "draco",
            "hdri_enabled": True,
            "pmrem_prefiltered": True,
            "hdri_source_type": "photographed_cc0",
            "hdri_format": "hdr",
            "hdri_path": "media/hdri/cyclorama_hard_light_1k.hdr",
            "macro_pbr_resolution": 2048,
            "pbr_channels": ["albedo", "tangent_normal", "orm", "clearcoat"],
            "macro_pbr_source": "scanned_cc0",
            "texture_compression": "ktx2_uastc_etc1s",
            "micro_detail_resolution": 1024,
            "micro_detail_tiling": 20,
            "gpu_leadr_enabled": True,
            "hero_draw_calls": 13,
            "instanced_fasteners": 1850,
            "instanced_details_enabled": True,
            "real_photo_critic_score": 86.2,
        },
    ]


# ---------------------------------------------------------------------------
# Live Harvest Orchestrator, Manifest Writer & Offline Replay
# ---------------------------------------------------------------------------


def run_live_harvest(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    hdri_dir: Path = DEFAULT_HDRI_DIR,
    cache_dir: Optional[str | Path] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Execute live zero-key open dataset harvest, download 2 CC0 HDRIs, and write manifest (< 1.2 MiB)."""
    t0 = time.monotonic()
    resolved_cache = resolve_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)

    polyhaven = harvest_polyhaven_catalog()
    ambientcg = harvest_ambientcg_materials()
    nasa_pd = harvest_nasa_public_domain_media()
    downloaded_hdris = download_curated_polyhaven_hdris(polyhaven, hdri_dir=hdri_dir)

    # Validate reference Forza 10 MB bundles against the newly downloaded real HDRIs
    ref_bundles = [
        validate_forza_10mb_bundle(spec, repo_root=repo_root).to_dict()
        for spec in build_reference_forza_bundles(repo_root=repo_root)
    ]

    cad_total_est = sum(int(r["asset_count_estimate"]) for r in OPEN_CAD_3D_REPOSITORIES)
    total_indexed_assets = (
        polyhaven["counts"]["total"]
        + ambientcg["indexed_unique_materials"]
        + nasa_pd["verified_counts"]["total"]
        + len(OPEN_CAD_3D_REPOSITORIES)
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "harvest_mode": "live",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "storage_architecture": {
            "tier_1_git_manifest_rel_path": "benchmarks/open_asset_lake_manifest.json",
            "tier_1_git_manifest_cap_mib": round(MAX_MANIFEST_BYTES / MIB, 2),
            "tier_1_git_hdri_dir": "media/hdri",
            "tier_1_git_hdri_per_file_cap_mib": round(MAX_REPO_HDRI_BYTES / MIB, 2),
            "tier_2_external_raw_cache": DEFAULT_CACHE_REL,
            "tier_2_cdn_recommendations": ["Cloudflare R2", "Hugging Face Dataset LFS", "Backblaze B2"],
        },
        "summary_counts": {
            "polyhaven_hdris": polyhaven["counts"]["hdris"],
            "polyhaven_textures": polyhaven["counts"]["textures"],
            "polyhaven_models": polyhaven["counts"]["models"],
            "polyhaven_total": polyhaven["counts"]["total"],
            "ambientcg_unique_indexed": ambientcg["indexed_unique_materials"],
            "nasa_verified_images": nasa_pd["verified_counts"]["images"],
            "nasa_verified_videos": nasa_pd["verified_counts"]["videos"],
            "nasa_verified_total": nasa_pd["verified_counts"]["total"],
            "open_cad_repositories": len(OPEN_CAD_3D_REPOSITORIES),
            "open_cad_models_estimated": cad_total_est,
            "total_indexed_cc0_pd_assets": total_indexed_assets,
            "local_offline_hdris_downloaded": len(downloaded_hdris),
        },
        "forza_10mb_budget_spec": {
            "total_cap_bytes": FORZA_10MB_BUDGET_BYTES,
            "total_cap_mib": 10.0,
            "component_caps_bytes": FORZA_COMPONENT_CAPS_BYTES,
            "max_hero_draw_calls": MAX_HERO_DRAW_CALLS,
            "max_gpu_vram_mib": 64.0,
            "min_lod0_triangles": MIN_LOD0_TRIANGLES,
            "target_lod0_triangles": list(TARGET_LOD0_TRIANGLES_RANGE),
            "min_macro_pbr_resolution": MIN_MACRO_PBR_RES,
            "min_micro_detail_tiling": MIN_MICRO_DETAIL_TILING,
            "min_real_photo_critic_score": MIN_CRITIC_SCORE,
            "reference_bundle_validations": ref_bundles,
        },
        "local_offline_hdris": downloaded_hdris,
        "open_dataset_registry": list(OPEN_GOVERNMENT_AND_GEOSPATIAL_SOURCES),
        "open_cad_3d_repositories": list(OPEN_CAD_3D_REPOSITORIES),
        "polyhaven": polyhaven,
        "ambientcg": ambientcg,
        "nasa_public_domain": nasa_pd,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact UTF-8 JSON keeps 2,900+ real assets comfortably under 1.2 MiB
    encoded = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"Manifest size {len(encoded):,} bytes ({len(encoded)/MIB:.3f} MiB) exceeds cap {MAX_MANIFEST_BYTES:,} bytes ({MAX_MANIFEST_BYTES/MIB:.2f} MiB)"
        )
    manifest_path.write_bytes(encoded)
    manifest["manifest_size_bytes"] = len(encoded)
    manifest["manifest_size_mib"] = round(len(encoded) / MIB, 4)
    return manifest


def load_offline_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> Dict[str, Any]:
    """Load cached open_asset_lake_manifest.json with zero network access."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Offline manifest not found at {manifest_path}. Run with `--harvest-live` first."
        )
    raw = manifest_path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    data["_manifest_size_bytes"] = len(raw)
    data["_manifest_size_mib"] = round(len(raw) / MIB, 4)
    return data


def query_manifest_assets(
    manifest: Dict[str, Any],
    *,
    keyword: str = "",
    source: str = "all",
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """Fast offline search across all indexed Poly Haven, AmbientCG, NASA, and CAD assets."""
    kw = keyword.lower().strip()
    src = source.lower().strip()
    matches: List[Dict[str, Any]] = []

    def _matches(text_parts: Iterable[str]) -> bool:
        if not kw:
            return True
        hay = " ".join(text_parts).lower()
        return kw in hay

    if src in ("all", "polyhaven", "hdri", "hdris", "textures", "models"):
        ph_idx = (manifest.get("polyhaven") or {}).get("index") or {}
        buckets = (
            ["hdris"] if src in ("hdri", "hdris")
            else [src] if src in ("textures", "models")
            else ["hdris", "textures", "models"]
        )
        for b in buckets:
            for item in ph_idx.get(b, []):
                if _matches([item.get("id", ""), item.get("n", ""), " ".join(item.get("c", []))]):
                    matches.append({
                        "source": f"polyhaven:{b}",
                        "id": item["id"],
                        "name": item.get("n", item["id"]),
                        "categories": item.get("c", []),
                        "license": "CC0 1.0 Universal",
                        "url": f"https://polyhaven.com/a/{item['id']}",
                    })
                    if len(matches) >= limit:
                        return matches

    if src in ("all", "ambientcg"):
        for item in (manifest.get("ambientcg") or {}).get("materials", []):
            if _matches([item.get("id", ""), item.get("name", ""), item.get("category", ""), " ".join(item.get("query_buckets", []))]):
                matches.append({
                    "source": "ambientcg",
                    "id": item["id"],
                    "name": item.get("name", item["id"]),
                    "categories": item.get("query_buckets", []),
                    "license": "CC0 1.0 Universal",
                    "url": item.get("url", ""),
                })
                if len(matches) >= limit:
                    return matches

    if src in ("all", "nasa"):
        for item in (manifest.get("nasa_public_domain") or {}).get("items", []):
            if _matches([item.get("nasa_id", ""), item.get("title", ""), item.get("query_source", "")]):
                matches.append({
                    "source": f"nasa:{item.get('media_type', 'image')}",
                    "id": item["nasa_id"],
                    "name": item.get("title", ""),
                    "categories": [item.get("center", ""), item.get("media_type", "")],
                    "license": item.get("license", US_GOV_PD_LICENSE),
                    "url": item.get("details_url", ""),
                })
                if len(matches) >= limit:
                    return matches

    if src in ("all", "cad"):
        for repo in manifest.get("open_cad_3d_repositories", []):
            if _matches([repo.get("id", ""), repo.get("name", ""), " ".join(repo.get("target_paths", []))]):
                matches.append({
                    "source": "open_cad",
                    "id": repo["id"],
                    "name": repo["name"],
                    "categories": repo.get("formats", []),
                    "license": repo.get("license", ""),
                    "url": repo.get("repo_url", ""),
                })
                if len(matches) >= limit:
                    return matches

    return matches


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Forza-Grade 10 MB Three.js LOD Budget Enforcer & Open Asset-Lake Harvester"
    )
    p.add_argument("--harvest-live", action="store_true", help="Run live zero-key harvest across Poly Haven, AmbientCG, NASA + download 2 CC0 HDRIs.")
    p.add_argument("--offline", action="store_true", help="Offline replay mode (zero network calls): verify manifest, local HDRIs, and Forza 10 MB bundles.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Manifest JSON path (default: benchmarks/open_asset_lake_manifest.json).")
    p.add_argument("--hdri-dir", type=Path, default=DEFAULT_HDRI_DIR, help="Directory for offline 1K CC0 .hdr files (default: media/hdri).")
    p.add_argument("--cache-dir", type=str, default=None, help="External multi-GB raw cache directory (default: ~/.cache/teleion-asset-lake).")
    p.add_argument("--validate-bundle", type=Path, default=None, help="Validate a Forza 10 MB bundle JSON spec against AP-F01..AP-F06.")
    p.add_argument("--strict-critic", action="store_true", help="Treat AP-F06 documented gaps below 78/100 as hard BLOCKs.")
    p.add_argument("--enforce", action="store_true", help="Exit with code 2 if any validated bundle or HDRI check is BLOCKED.")
    p.add_argument("--query", type=str, default=None, help="Search indexed assets offline by keyword.")
    p.add_argument("--source", type=str, default="all", help="Filter `--query` by source: all|polyhaven|hdris|textures|models|ambientcg|nasa|cad.")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    if args.harvest_live and args.offline:
        print("Error: --harvest-live and --offline are mutually exclusive.", file=sys.stderr)
        return 2

    any_blocked = False
    summary_out: Dict[str, Any] = {}

    if args.harvest_live:
        manifest = run_live_harvest(
            manifest_path=args.manifest,
            hdri_dir=args.hdri_dir,
            cache_dir=args.cache_dir,
        )
        summary_out["harvest"] = {
            "mode": "live",
            "manifest_size_bytes": manifest["manifest_size_bytes"],
            "manifest_size_mib": manifest["manifest_size_mib"],
            "summary_counts": manifest["summary_counts"],
            "local_offline_hdris": [
                {
                    "file": h["repo_rel_path"],
                    "size_bytes": h["verification"]["size_bytes"],
                    "size_mib": h["verification"]["size_mib"],
                    "magic": h["verification"]["magic"],
                    "resolution": f"{h['verification']['width']}x{h['verification']['height']}",
                    "ok": h["verification"]["ok"],
                }
                for h in manifest["local_offline_hdris"]
            ],
        }
        for b in manifest["forza_10mb_budget_spec"]["reference_bundle_validations"]:
            if not b["ok"]:
                any_blocked = True
    elif args.offline or args.query is not None or args.validate_bundle is None:
        manifest = load_offline_manifest(args.manifest)
        hdri_checks = []
        for spec in DEFAULT_DOWNLOAD_HDRIS:
            ver = verify_radiance_hdr_file(args.hdri_dir / spec["filename"])
            hdri_checks.append(ver)
            if not ver["ok"]:
                any_blocked = True
        ref_reports = [
            validate_forza_10mb_bundle(s, repo_root=REPO_ROOT, strict_critic=args.strict_critic).to_dict()
            for s in build_reference_forza_bundles(repo_root=REPO_ROOT)
        ]
        for r in ref_reports:
            if not r["ok"]:
                any_blocked = True
        summary_out["offline_replay"] = {
            "manifest_size_bytes": manifest["_manifest_size_bytes"],
            "manifest_size_mib": manifest["_manifest_size_mib"],
            "summary_counts": manifest.get("summary_counts", {}),
            "hdri_checks": hdri_checks,
            "reference_bundle_validations": [
                {
                    "bundle_id": r["bundle_id"],
                    "status": r["status"],
                    "total_mib": r["budget_breakdown"]["total_mib"],
                    "vram_mib": r["vram_breakdown"]["total_vram_mib"],
                    "block_count": r["block_count"],
                }
                for r in ref_reports
            ],
        }
        if args.query is not None:
            summary_out["query_results"] = query_manifest_assets(
                manifest, keyword=args.query, source=args.source
            )

    if args.validate_bundle is not None:
        bundle_spec = json.loads(args.validate_bundle.read_text(encoding="utf-8"))
        report = validate_forza_10mb_bundle(
            bundle_spec, repo_root=REPO_ROOT, strict_critic=args.strict_critic
        )
        summary_out["bundle_validation"] = report.to_dict()
        if not report.ok:
            any_blocked = True

    if args.json:
        print(json.dumps(summary_out, indent=2))
    else:
        print(json.dumps(summary_out, indent=2))

    if args.enforce and any_blocked:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

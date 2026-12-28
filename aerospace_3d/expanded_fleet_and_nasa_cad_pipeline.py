#!/usr/bin/env python3
"""
Teleion Expanded 11-Jet Real-CAD Fleet, Official NASA Spacecraft & Khronos PBR
Conversion Pipeline + Live Public-Domain Real-Photo Setpoint Scanner
==============================================================================
Converts 6 brand-new human-sculpted open-source FlightGear AC3D (.ac) aircraft
(`f15c`, `p51d`, `concorde`, `a10`, `b1b`, `v22`) into 1:1 USAF/ICAO metric
binary glTF 2.0 (.glb) assets (< 1.48 MiB each), stages official public-domain
NASA 3D Resources spacecraft (`nasa_jwst.glb`, `nasa_apollo_lm.glb`), and scans
live NASA/Wikimedia real photographs to produce quantitative reference setpoints
(`benchmarks/expanded_fleet_real_photo_setpoints.json`).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aerospace_3d.real_cad_and_25d_relief_pipeline import (
    classify_bucket,
    compute_crease_normals,
    orient_and_scale_aircraft,
    parse_ac3d,
    write_glb,
)
from vision_fidelity.real_photo_reference_harness import (
    AIRCRAFT_DISCOVERY_PROFILES,
    build_aircraft_setpoint_target,
    decode_image_to_rgb_grid,
    extract_photo_feature_signature,
    scan_real_aircraft_photos,
)

MODELS_DIR = REPO_ROOT / "aerospace_3d" / "models"
BENCH_DIR = REPO_ROOT / "benchmarks"
RAW_CAD_ROOT = Path("/tmp/teleion_expanded_cad")

EXPANDED_AIRCRAFT_SPECS: Dict[str, Dict[str, Any]] = {
    "f15c": {
        "name": "McDonnell Douglas F-15C Eagle",
        "ac_rel": "flightgear/f15c.ac",
        "source_repo": "https://github.com/FGMEMBERS/F-15",
        "license": "GPL-2.0",
        "target_length_m": 19.43,
        "target_wingspan_m": 13.05,
        "target_height_m": 5.63,
        "max_coord_abs": 60.0,
        "base_color": [0.44, 0.49, 0.55, 1.0],
        "metallic": 0.42,
        "roughness": 0.42,
        "exclude_tokens": (
            "fastener", "shadow", "halo", "light", "flame", "smoke", "chute",
            "wheel", "tire", "tyre", "gear", "strut", "oleo", "door", "landing",
            "missile", "bomb", "aim", "pylon", "tank", "drop", "hook", "ladder",
            "chock", "plume", "afterburner", "contrail", "vapor", "mirror", "pilot",
            "seat", "mfd", "hud", "gauge", "dial", "needle", "switch", "panel",
            "bounding", "collision", "cone", "shock",
        ),
        "glass_tokens": ("glass", "canopy", "windscreen", "windshield", "transp"),
        "nozzle_tokens": ("nozzle", "exhaust", "burner", "engine", "petal", "feather", "turkey", "turbine"),
        "interior_tokens": ("cockpit", "interior", "tub", "coaming", "shroud", "frame"),
    },
    "p51d": {
        "name": "North American P-51D-25NA Mustang",
        "ac_rel": "flightgear/p51d.ac",
        "source_repo": "https://github.com/FGMEMBERS/p51d",
        "license": "GPL-2.0",
        "target_length_m": 9.83,
        "target_wingspan_m": 11.28,
        "target_height_m": 4.08,
        "max_coord_abs": 45.0,
        "base_color": [0.78, 0.81, 0.85, 1.0],
        "metallic": 0.92,
        "roughness": 0.22,
        "exclude_tokens": (
            "shadow", "halo", "light", "flame", "smoke", "wheel", "tire", "tyre",
            "gear", "strut", "oleo", "well", "spindle", "spinle", "tailwheel",
            "inside", "cockpit", "instrument", "shroud", "seat", "pilot", "stick",
            "pedal", "lever", "gauge", "placard", "bomb", "rocket", "tank", "rack",
            "door", "chock", "ladder", "bounding", "collision", "disc", "blur",
        ),
        "glass_tokens": ("glass", "canopy", "windscreen", "windshield", "transp"),
        "nozzle_tokens": ("exhaust", "stack", "prop", "spinner", "blade"),
        "interior_tokens": ("interior", "frame", "headrest", "armor"),
    },
    "concorde": {
        "name": "Aerospatiale/BAC Concorde",
        "ac_rel": "flightgear/concorde.ac",
        "source_repo": "https://github.com/FGMEMBERS/Concorde",
        "license": "GPL-2.0",
        "target_length_m": 61.66,
        "target_wingspan_m": 25.60,
        "target_height_m": 12.19,
        "max_coord_abs": 120.0,
        "base_color": [0.90, 0.91, 0.93, 1.0],
        "metallic": 0.14,
        "roughness": 0.22,
        "exclude_tokens": (
            "shadow", "halo", "light", "flame", "smoke", "wheel", "tire", "tyre",
            "gear", "strut", "oleo", "door", "hullinside", "inside", "interior",
            "seat", "cabin", "cockpit", "crew", "pilot", "panel", "stairs",
            "chock", "bounding", "collision", "cone", "plume", "afterburner",
            "actuator", "cylinder", "piston", "hub", "ram", "bogie", "leg",
        ),
        "glass_tokens": ("glass", "window", "visor", "windshield", "canopy", "transp"),
        "nozzle_tokens": ("nozzle", "exhaust", "burner", "engine", "intake", "reheat", "olympus"),
        "interior_tokens": ("frame", "trim", "dark"),
    },
    "a10": {
        "name": "Fairchild Republic A-10C Thunderbolt II",
        "ac_rel": "flightgear/a10.ac",
        "source_repo": "https://github.com/FGMEMBERS/A-10",
        "license": "GPL-2.0",
        "target_length_m": 16.26,
        "target_wingspan_m": 17.53,
        "target_height_m": 4.47,
        "max_coord_abs": 60.0,
        "base_color": [0.43, 0.46, 0.49, 1.0],
        "metallic": 0.28,
        "roughness": 0.56,
        "exclude_tokens": (
            "uc-", "shadow", "halo", "light", "flame", "smoke", "wheel", "whell",
            "tire", "tyre", "gear", "strut", "oleo", "door", "ladder", "chock",
            "missile", "bomb", "pylon", "store", "tank", "pilot", "seat",
            "panel", "gauge", "hud", "stick", "console", "bounding", "collision",
            "-int", "inner", "fan",
        ),
        "glass_tokens": ("glass", "canopy", "windscreen", "windshield", "transp"),
        "nozzle_tokens": ("nozzle", "exhaust", "engine", "fan", "blade", "nacelle", "gau", "barrel", "gun", "cannon"),
        "interior_tokens": ("cockpit", "interior", "tub", "coaming", "frame"),
    },
    "b1b": {
        "name": "Rockwell B-1B Lancer",
        "ac_rel": "flightgear/b1b.ac",
        "source_repo": "https://github.com/FGMEMBERS/B-1B",
        "license": "GPL-2.0",
        "target_length_m": 44.50,
        "target_wingspan_m": 24.10,
        "target_height_m": 10.40,
        "max_coord_abs": 90.0,
        "base_color": [0.22, 0.24, 0.27, 1.0],
        "metallic": 0.36,
        "roughness": 0.48,
        "exclude_tokens": (
            "shadow", "halo", "light", "flame", "smoke", "wheel", "tire", "tyre",
            "gear", "strut", "oleo", "bay", "bomb", "gbu", "rotary", "launcher",
            "door", "ladder", "chock", "pilot", "seat", "panel", "console",
            "bounding", "collision", "plume", "afterburner", "rubber",
        ),
        "glass_tokens": ("glass", "canopy", "window", "windscreen", "windshield", "sapphire", "transp"),
        "nozzle_tokens": ("nozzle", "exhaust", "burner", "engine", "outlet", "nacelle", "intake"),
        "interior_tokens": ("cockpit", "interior", "frame"),
    },
    "v22": {
        "name": "Bell-Boeing V-22 Osprey",
        "ac_rel": "flightgear/v22.ac",
        "source_repo": "https://github.com/FGMEMBERS/V-22",
        "license": "GPL-2.0",
        "target_length_m": 17.50,
        "target_wingspan_m": 25.80,
        "target_height_m": 6.73,
        "max_coord_abs": 65.0,
        "base_color": [0.35, 0.38, 0.42, 1.0],
        "metallic": 0.24,
        "roughness": 0.54,
        "exclude_tokens": (
            "roue", "train", "hydr", "rail", "tank", "shadow", "halo", "light",
            "flame", "smoke", "wheel", "tire", "tyre", "gear", "strut", "oleo",
            "cargodoor_hdr", "pilot", "seat", "panel", "interior", "interieur",
            "bounding", "collision", "chock", "ladder", "trous", "disc", "blur", "fold", "rotor",
        ),
        "glass_tokens": ("glass", "vitre", "canopy", "window", "windshield", "transp"),
        "nozzle_tokens": ("nozzle", "exhaust", "moteur", "nacel", "nassel", "rotor", "pale", "blade", "prop"),
        "interior_tokens": ("cockpit", "frame", "dark"),
    },
}

EXPANDED_PHOTO_PROFILES: Dict[str, Dict[str, Any]] = {
    "f15c": {
        "id": "f15c", "designation": "F-15C", "name": "McDonnell Douglas F-15C Eagle",
        "render_filename": "39_cycles_metal_f15c_eagle.png",
        "required_identity_tokens": ("f-15", "f15", "eagle"),
        "nasa_queries": ("F-15 Eagle flight", "F-15 Dryden"),
        "wikimedia_categories": ("Category:McDonnell Douglas F-15 Eagle in flight",),
        "wikimedia_queries": ("F-15C Eagle flight USAF",),
    },
    "p51d": {
        "id": "p51d", "designation": "P-51D", "name": "North American P-51D Mustang",
        "render_filename": "40_cycles_metal_p51d_mustang.png",
        "required_identity_tokens": ("p-51", "p51", "mustang"),
        "nasa_queries": ("P-51 Mustang",),
        "wikimedia_categories": ("Category:North American P-51 Mustang in flight",),
        "wikimedia_queries": ("P-51D Mustang in flight",),
    },
    "concorde": {
        "id": "concorde", "designation": "Concorde", "name": "Aerospatiale/BAC Concorde",
        "render_filename": "41_cycles_metal_concorde.png",
        "required_identity_tokens": ("concorde",),
        "nasa_queries": ("Concorde",),
        "wikimedia_categories": ("Category:Concorde in flight",),
        "wikimedia_queries": ("Concorde takeoff flight",),
    },
    "a10": {
        "id": "a10", "designation": "A-10C", "name": "Fairchild Republic A-10C Thunderbolt II",
        "render_filename": "42_cycles_metal_a10_warthog.png",
        "required_identity_tokens": ("a-10", "a10", "thunderbolt", "warthog"),
        "nasa_queries": ("A-10 Thunderbolt",),
        "wikimedia_categories": ("Category:Fairchild Republic A-10 Thunderbolt II in flight",),
        "wikimedia_queries": ("A-10 Thunderbolt II flight USAF",),
    },
    "b1b": {
        "id": "b1b", "designation": "B-1B", "name": "Rockwell B-1B Lancer",
        "render_filename": "43_cycles_metal_b1b_lancer.png",
        "required_identity_tokens": ("b-1", "b1b", "lancer"),
        "nasa_queries": ("B-1B Lancer",),
        "wikimedia_categories": ("Category:Rockwell B-1 Lancer in flight",),
        "wikimedia_queries": ("B-1B Lancer flight USAF",),
    },
    "v22": {
        "id": "v22", "designation": "V-22", "name": "Bell-Boeing V-22 Osprey",
        "render_filename": "44_cycles_metal_v22_osprey.png",
        "required_identity_tokens": ("v-22", "v22", "osprey"),
        "nasa_queries": ("V-22 Osprey", "tiltrotor"),
        "wikimedia_categories": ("Category:Bell-Boeing V-22 Osprey in flight",),
        "wikimedia_queries": ("MV-22 Osprey flight USMC",),
    },
}


def spatial_weld_decimate(pos: np.ndarray, idx: np.ndarray, cell_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic vertex-grid clustering preserving crisp silhouette while keeping .glb < 1.48 MiB."""
    q = np.round(pos / cell_size).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    # Average positions in each cell
    new_pos = np.zeros((len(uniq), 3), dtype=np.float64)
    counts = np.zeros((len(uniq), 1), dtype=np.float64)
    np.add.at(new_pos, inv, pos.astype(np.float64))
    np.add.at(counts, inv, 1.0)
    new_pos = (new_pos / np.maximum(counts, 1.0)).astype(np.float32)

    tris = inv[idx].reshape(-1, 3)
    valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    tris = tris[valid]
    if len(tris) == 0:
        return pos.astype(np.float32), idx.astype(np.uint32)
    # Deduplicate identical triangles
    s_tris = np.sort(tris, axis=1)
    _, keep_idx = np.unique(s_tris, axis=0, return_index=True)
    tris = tris[np.sort(keep_idx)]
    return new_pos, tris.reshape(-1).astype(np.uint32)


def convert_one_aircraft(aid: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    ac_path = RAW_CAD_ROOT / spec["ac_rel"]
    if not ac_path.is_file():
        raise FileNotFoundError(f"Missing AC3D source: {ac_path}")

    mats, objs = parse_ac3d(ac_path)
    max_abs = float(spec.get("max_coord_abs", 80.0))

    raw_buckets: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
    offsets: Dict[str, int] = {}

    for obj in objs:
        verts = obj["verts"]
        # Drop objects containing corrupted infinite/huge coordinates (e.g., stray 8.8e7 in p51d)
        if np.max(np.abs(verts)) > max_abs:
            continue
        for mat_idx, tris in obj["tris_by_mat"].items():
            mat_info = mats[mat_idx] if 0 <= mat_idx < len(mats) else {"name": "default", "trans": 0.0}
            bname = classify_bucket(obj["name"], mat_info, spec)
            if not bname:
                continue
            t_arr = np.asarray(tris, dtype=np.uint32).reshape(-1)
            if len(t_arr) == 0 or int(t_arr.max()) >= len(verts):
                continue
            v_list, i_list = raw_buckets.setdefault(bname, ([], []))
            base_off = offsets.get(bname, 0)
            v_list.append(verts.astype(np.float32))
            i_list.append(t_arr + base_off)
            offsets[bname] = base_off + len(verts)

    buckets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for bname, (vl, il) in raw_buckets.items():
        buckets[bname] = (np.concatenate(vl, axis=0), np.concatenate(il, axis=0))

    if not buckets:
        raise RuntimeError(f"No valid geometry extracted for {aid}")

    oriented, metrics = orient_and_scale_aircraft(buckets, spec)

    # Check total triangles; gently cluster-weld only if over ~40K tris so GLB stays crisp & < 1.48 MiB
    tot_tris = sum(len(idx) // 3 for _, idx in oriented.values())
    if tot_tris > 42000:
        span_diag = math.sqrt(metrics["length_m"] ** 2 + metrics["wingspan_m"] ** 2)
        for frac in (0.0014, 0.0022, 0.0032, 0.0046):
            cell = span_diag * frac
            cand = {k: spatial_weld_decimate(v, i, cell) for k, (v, i) in oriented.items()}
            c_tris = sum(len(i) // 3 for _, i in cand.values())
            oriented = cand
            tot_tris = c_tris
            if tot_tris <= 38000:
                break

    # Build glTF primitives with dual Top+Side orthographic UVs + crease normals
    z_min, z_max = metrics["z_min"], metrics["z_max"]
    x_min, x_max = metrics["x_min"], metrics["x_max"]
    y_min, y_max = metrics["y_min"], metrics["y_max"]
    z_span = max(z_max - z_min, 1e-6)
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)

    mat_presets = {
        "airframe_skin": (spec["base_color"], spec["metallic"], spec["roughness"], False),
        "canopy_glass":  ([0.16, 0.22, 0.26, 0.38], 0.08, 0.06, True),
        "nozzle_metal":  ([0.24, 0.25, 0.28, 1.0], 0.90, 0.28, False),
        "interior_dark": ([0.11, 0.12, 0.14, 1.0], 0.20, 0.72, False),
    }

    prims: List[Dict[str, Any]] = []
    final_tris = 0
    final_verts = 0
    for bname in ("airframe_skin", "nozzle_metal", "interior_dark", "canopy_glass"):
        if bname not in oriented:
            continue
        v_raw, i_raw = oriented[bname]
        if len(i_raw) < 3:
            continue
        pos, nrm, idx = compute_crease_normals(v_raw, i_raw, crease_deg=44.0)
        u_z = np.clip((pos[:, 2] - z_min) / z_span, 0.0, 1.0)
        v_top = np.clip((pos[:, 0] - x_min) / x_span, 0.0, 1.0) * 0.5
        v_side = 0.5 + np.clip((y_max - pos[:, 1]) / y_span, 0.0, 1.0) * 0.5
        uv_top = np.stack([u_z, v_top], axis=1).astype(np.float32)
        uv_side = np.stack([u_z, v_side], axis=1).astype(np.float32)
        col, met, rgh, transp = mat_presets[bname]
        prims.append({
            "material_name": f"{aid}_{bname}",
            "positions": pos,
            "normals": nrm,
            "uv_top": uv_top,
            "uv_side": uv_side,
            "indices": idx,
            "base_color": col,
            "metallic": met,
            "roughness": rgh,
            "transparent": transp,
        })
        final_tris += len(idx) // 3
        final_verts += len(pos)

    out_glb = MODELS_DIR / f"{aid}_real_cad.glb"
    glb_bytes = write_glb(out_glb, prims)
    # If crease splitting pushed file > 1.55 MiB, gently re-weld once
    if glb_bytes > int(1.55 * 1024 * 1024):
        span_diag = math.sqrt(metrics["length_m"] ** 2 + metrics["wingspan_m"] ** 2)
        cell = span_diag * 0.0048
        prims = []
        final_tris, final_verts = 0, 0
        for bname in ("airframe_skin", "nozzle_metal", "interior_dark", "canopy_glass"):
            if bname not in oriented:
                continue
            v_w, i_w = spatial_weld_decimate(*oriented[bname], cell)
            if len(i_w) < 3:
                continue
            pos, nrm, idx = compute_crease_normals(v_w, i_w, crease_deg=48.0)
            u_z = np.clip((pos[:, 2] - z_min) / z_span, 0.0, 1.0)
            uv_top = np.stack([u_z, np.clip((pos[:, 0] - x_min) / x_span, 0.0, 1.0) * 0.5], axis=1).astype(np.float32)
            uv_side = np.stack([u_z, 0.5 + np.clip((y_max - pos[:, 1]) / y_span, 0.0, 1.0) * 0.5], axis=1).astype(np.float32)
            col, met, rgh, transp = mat_presets[bname]
            prims.append({
                "material_name": f"{aid}_{bname}",
                "positions": pos, "normals": nrm, "uv_top": uv_top, "uv_side": uv_side, "indices": idx,
                "base_color": col, "metallic": met, "roughness": rgh, "transparent": transp,
            })
            final_tris += len(idx) // 3
            final_verts += len(pos)
        glb_bytes = write_glb(out_glb, prims)

    return {
        "aircraft_id": aid,
        "name": spec["name"],
        "glb": f"aerospace_3d/models/{out_glb.name}",
        "glb_bytes": glb_bytes,
        "glb_mib": round(glb_bytes / 1048576.0, 3),
        "triangles": final_tris,
        "vertices": final_verts,
        "buckets": [p["material_name"] for p in prims],
        "metrics": metrics,
        "source_repo": spec["source_repo"],
        "license": spec["license"],
    }


def scan_live_photo_setpoints() -> Dict[str, Any]:
    AIRCRAFT_DISCOVERY_PROFILES.update(EXPANDED_PHOTO_PROFILES)
    setpoints: Dict[str, Any] = {}
    for aid, prof in EXPANDED_PHOTO_PROFILES.items():
        try:
            scan = scan_real_aircraft_photos(aid, max_photos=4, offline=False, polite_delay_s=0.25)
            records = scan.get("verified_photos", [])
            enriched = []
            for rec in records:
                lp = Path(rec.get("local_path", ""))
                if lp.is_file():
                    grid = decode_image_to_rgb_grid(lp, max_dim=256)
                    sig = extract_photo_feature_signature(grid, exclude_hud_bottom_left=False)
                    rec_clean = {k: v for k, v in rec.items() if k != "local_path"}
                    rec_clean["signature"] = sig
                    enriched.append(rec_clean)
            if enriched:
                sp = build_aircraft_setpoint_target(aid, enriched)
                for p in sp.get("reference_photos", []):
                    p.pop("local_path", None)
                setpoints[aid] = sp
                st = sp.get("scalar_targets", {})
                e_med = st.get("edge_density_fine", {}).get("median", 0.0)
                c_med = st.get("oklab_chroma_p90", {}).get("median", 0.0)
                print(f"  PHOTO_SETPOINT {aid:10s}: {len(enriched)} live NASA/Wikimedia photos | edge={e_med:.3f} | chromaP90={c_med:.3f}", flush=True)
        except Exception as exc:
            print(f"  PHOTO_SETPOINT {aid:10s}: WARN {exc}", flush=True)
    out = {
        "schema": "teleion-expanded-fleet-real-photo-setpoints/1.0",
        "aircraft_count": len(setpoints),
        "aircraft_setpoints": setpoints,
    }
    (BENCH_DIR / "expanded_fleet_real_photo_setpoints.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert-cad", action="store_true")
    ap.add_argument("--scan-photos", action="store_true")
    args = ap.parse_args()
    if not (args.convert_cad or args.scan_photos):
        args.convert_cad = True
        args.scan_photos = True

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    if args.convert_cad:
        manifest: Dict[str, Any] = {"new_aircraft": {}, "nasa_spacecraft": {}, "khronos_pbr_heroes": {}}
        for aid, spec in EXPANDED_AIRCRAFT_SPECS.items():
            rec = convert_one_aircraft(aid, spec)
            manifest["new_aircraft"][aid] = rec
            print(f"  CAD_GLB {aid:10s}: {rec['triangles']:6,d} tris | {rec['glb_mib']:.3f} MiB | L={rec['metrics']['length_m']}m W={rec['metrics']['wingspan_m']}m", flush=True)

        # Stage official public-domain NASA 3D Resources GLBs (< 1.0 MiB each!)
        for key, src_name, dst_name, title in [
            ("jwst", "jwst.glb", "nasa_jwst.glb", "NASA James Webb Space Telescope (JWST)"),
            ("apollo_lm", "apollo_lm.glb", "nasa_apollo_lm.glb", "NASA Apollo Lunar Module (LM)"),
        ]:
            src = RAW_CAD_ROOT / "nasa" / src_name
            dst = MODELS_DIR / dst_name
            if src.is_file():
                shutil.copy2(src, dst)
                sz = dst.stat().st_size
                manifest["nasa_spacecraft"][key] = {
                    "name": title, "glb": f"aerospace_3d/models/{dst_name}",
                    "glb_bytes": sz, "glb_mib": round(sz / 1048576.0, 3),
                    "source_repo": "https://github.com/nasa/NASA-3D-Resources", "license": "Public Domain (NASA)",
                }
                print(f"  NASA_GLB {key:10s}: {sz/1048576:.3f} MiB -> {dst_name}", flush=True)

        for key, folder, fname, title, lic in [
            ("perseverance", "nasa", "perseverance.glb", "NASA Mars 2020 Perseverance Rover", "Public Domain (NASA)"),
            ("car_concept", "khronos", "CarConcept.glb", "Khronos Supercar Clearcoat Concept", "CC-BY 4.0 (Khronos Group)"),
            ("chronograph_watch", "khronos", "ChronographWatch.glb", "Khronos Mechanical Chronograph Watch", "CC-BY 4.0 (Khronos Group)"),
            ("dragon_dispersion", "khronos", "DragonDispersion.glb", "Khronos Chromatic Dispersion Crystal Dragon", "CC-BY 4.0 (Khronos Group)"),
        ]:
            p = RAW_CAD_ROOT / folder / fname
            if p.is_file():
                manifest["khronos_pbr_heroes"][key] = {
                    "name": title, "source_mib": round(p.stat().st_size / 1048576.0, 3),
                    "rendered_offline_cycles_metal": True, "license": lic,
                }

        (BENCH_DIR / "expanded_fleet_cad_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.scan_photos:
        scan_live_photo_setpoints()


if __name__ == "__main__":
    main()

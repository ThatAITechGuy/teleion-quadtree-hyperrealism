#!/usr/bin/env python3
"""
Teleion Real-Reference 3D, Photo & Video Fidelity Gate + Continuous Learning Ledger
===================================================================================
Hard pre-delivery enforcement gate (`AP-R01` through `AP-R07`) preventing under-detailed,
low-polygon, cartoon-textured, or flat-environment 3D assets and videos from ever shipping.

Zero third-party Python dependencies (pure Python 3.10+ stdlib; uses `ffmpeg` when
available for temporal optical-flow & shimmer analysis on MP4 videos).

Gates enforced:
  AP-R01  Hero Polygon, Sub-Assembly & Instanced Fastener Floor
          (>= 75,000 tris, >= 35 sub-assemblies, >= 1,500 instanced rivets/fasteners)
  AP-R02  Glazed Transparent Cockpit Interior & Multi-Petal Exhaust Nozzle Articulation
  AP-R03  Multi-Channel >= 2048x2048 PBR (>= 4 channels) + Micro-Detail Normal + GPU LEADR
  AP-R04  Real-World Environment Complexity Floor (>= 50,000 terrain/water tris, >= 10,000 landmark tris)
  AP-R05  Real-Photo Setpoint Critic Floor (real_photo_fidelity_score >= 75.0 / 100)
  AP-R06  Real-Video Temporal Motion Smoothness, Shimmer & Dynamic Range Envelope
          (+ optional live NASA `media_type=video` reference discovery)
  AP-R07  3-Macro Close-Up Inspection Artifact Check + Atomic Rollback Learning Ledger
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "min_hero_triangles": 75000,
    "min_subassemblies": 35,
    "min_instanced_rivets": 1500,
    "min_nozzle_petals": 16,
    "min_texture_resolution": 2048,
    "min_pbr_channels": 4,
    "min_env_terrain_triangles": 50000,
    "min_env_landmark_triangles": 10000,
    "min_real_photo_score": 75.0,
    "max_video_motion_jerk": 0.45,
    "max_video_hf_flicker": 0.35,
    "min_video_mean_luma": 18.0,
    "min_video_dynamic_range": 45.0,
    "min_macro_inspection_shots": 3,
}


@dataclass
class GateFinding:
    rule_id: str
    severity: str  # "BLOCK" or "WARN"
    subject: str
    message: str
    measured: Any
    required: Any
    prescription: Dict[str, Any]


def _read_ppm_rgb(raw: bytes) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    """Parse binary P6 PPM bytes emitted by ffmpeg into (w, h, [(r,g,b), ...])."""
    i = 0
    n = len(raw)
    tokens: List[bytes] = []
    while len(tokens) < 4 and i < n:
        while i < n and raw[i] in b" \t\r\n":
            i += 1
        if i < n and raw[i] == ord("#"):
            while i < n and raw[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < n and raw[i] not in b" \t\r\n":
            i += 1
        if i > start:
            tokens.append(raw[start:i])
    if len(tokens) < 4 or tokens[0] != b"P6":
        raise ValueError("Invalid P6 PPM stream")
    w = int(tokens[1])
    h = int(tokens[2])
    # Skip single whitespace delimiter after maxval
    if i < n and raw[i] in b" \t\r\n":
        i += 1
    body = raw[i : i + w * h * 3]
    pixels = [(body[k], body[k + 1], body[k + 2]) for k in range(0, len(body) - 2, 3)]
    return w, h, pixels


def _extract_video_frames_luma(video_path: Path, max_frames: int = 16, width: int = 160) -> Tuple[int, int, List[List[float]]]:
    """Decode sampled video frames via ffmpeg into grayscale luma arrays [0..255]."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return 0, 0, []
    cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-i", str(video_path),
        "-vf", f"fps=4,scale={width}:-2",
        "-frames:v", str(max_frames),
        "-f", "image2pipe",
        "-vcodec", "ppm",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return 0, 0, []

    data = proc.stdout
    frames: List[List[float]] = []
    pos = 0
    w = h = 0
    while pos < len(data):
        idx = data.find(b"P6", pos)
        if idx < 0:
            break
        # Parse header to find exact frame byte span
        p = idx
        toks: List[bytes] = []
        while len(toks) < 4 and p < len(data):
            while p < len(data) and data[p] in b" \t\r\n":
                p += 1
            if p < len(data) and data[p] == ord("#"):
                while p < len(data) and data[p] != ord("\n"):
                    p += 1
                continue
            s = p
            while p < len(data) and data[p] not in b" \t\r\n":
                p += 1
            if p > s:
                toks.append(data[s:p])
        if len(toks) < 4:
            break
        w, h = int(toks[1]), int(toks[2])
        if p < len(data) and data[p] in b" \t\r\n":
            p += 1
        end = p + w * h * 3
        if end > len(data):
            break
        chunk = data[p:end]
        luma = [
            0.2126 * chunk[k] + 0.7152 * chunk[k + 1] + 0.0722 * chunk[k + 2]
            for k in range(0, len(chunk), 3)
        ]
        frames.append(luma)
        pos = end
    return w, h, frames


def analyze_video_temporal_fidelity(video_path: Path) -> Dict[str, Any]:
    """
    Measure temporal motion smoothness, high-frequency shimmer/flicker,
    frozen-frame ratio, and photographic dynamic range on an MP4 clip.
    """
    w, h, frames = _extract_video_frames_luma(video_path, max_frames=16, width=160)
    if len(frames) < 3 or w < 16 or h < 16:
        return {
            "video": video_path.name,
            "frames_analyzed": len(frames),
            "status": "SKIP_OR_UNREADABLE",
        }

    frame_diffs: List[float] = []
    hf_flickers: List[float] = []
    mean_lumas: List[float] = []
    dyn_ranges: List[float] = []
    frozen_pairs = 0

    for f in frames:
        mean_lumas.append(sum(f) / len(f))
        s = sorted(f)
        p05 = s[int(0.05 * len(s))]
        p95 = s[int(0.95 * len(s))]
        dyn_ranges.append(p95 - p05)

    for idx in range(1, len(frames)):
        prev_f = frames[idx - 1]
        curr_f = frames[idx]
        mad = sum(abs(a - b) for a, b in zip(curr_f, prev_f)) / len(curr_f)
        frame_diffs.append(mad / 255.0)
        if mad < 0.08:
            frozen_pairs += 1
        # High-frequency temporal flicker: temporal delta of horizontal Laplacian
        hf_delta = 0.0
        hf_energy = 1e-6
        count = 0
        for y in range(1, h - 1, 2):
            row = y * w
            for x in range(1, w - 1, 2):
                k = row + x
                lap_c = abs(2.0 * curr_f[k] - curr_f[k - 1] - curr_f[k + 1])
                lap_p = abs(2.0 * prev_f[k] - prev_f[k - 1] - prev_f[k + 1])
                hf_delta += abs(lap_c - lap_p)
                hf_energy += max(lap_c, lap_p)
                count += 1
        # Normalized against global motion so smooth camera panning isn't misread as pixel shimmer
        raw_ratio = hf_delta / max(hf_energy, 1e-6)
        motion_norm = max(0.08, (mad / 255.0) * 6.0)
        hf_flickers.append(min(1.0, raw_ratio / (1.0 + motion_norm * 2.5)))

    # Motion jerk: std of second-order temporal frame-diff acceleration normalized by mean motion
    accels = [abs(frame_diffs[i] - frame_diffs[i - 1]) for i in range(1, len(frame_diffs))]
    mean_diff = sum(frame_diffs) / max(1, len(frame_diffs))
    motion_jerk = (sum(accels) / max(1, len(accels))) / max(0.015, mean_diff)
    mean_hf_flicker = sum(hf_flickers) / max(1, len(hf_flickers))

    return {
        "video": video_path.name,
        "frames_analyzed": len(frames),
        "mean_luma": round(sum(mean_lumas) / len(mean_lumas), 2),
        "mean_dynamic_range_p95_p05": round(sum(dyn_ranges) / len(dyn_ranges), 2),
        "mean_interframe_motion": round(mean_diff, 4),
        "motion_jerk_ratio": round(motion_jerk, 4),
        "hf_temporal_flicker": round(mean_hf_flicker, 4),
        "frozen_pair_ratio": round(frozen_pairs / max(1, len(frame_diffs)), 4),
        "status": "ANALYZED",
    }


def discover_nasa_reference_videos(query: str = "SR-71 Blackbird flight", limit: int = 3) -> List[Dict[str, str]]:
    """Query NASA's public-domain video library API for real flight reference clips."""
    url = "https://images-api.nasa.gov/search?" + urllib.parse.urlencode(
        {"q": query, "media_type": "video"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "teleion-fidelity-gate/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []
    out: List[Dict[str, str]] = []
    for item in payload.get("collection", {}).get("items", []):
        data = (item.get("data") or [{}])[0]
        title = str(data.get("title", ""))
        nasa_id = str(data.get("nasa_id", ""))
        if not nasa_id or any(b in title.lower() for b in ("animation", "cgi", "render", "simulation")):
            continue
        out.append(
            {
                "nasa_id": nasa_id,
                "title": title,
                "date_created": str(data.get("date_created", ""))[:10],
                "collection_href": str(item.get("href", "")),
            }
        )
        if len(out) >= limit:
            break
    return out


def evaluate_asset_audit(
    audit_data: Dict[str, Any],
    thresholds: Dict[str, Any] = DEFAULT_THRESHOLDS,
) -> List[GateFinding]:
    """Enforce AP-R01..AP-R04 on a 3D asset / environment audit JSON."""
    findings: List[GateFinding] = []
    assets = audit_data.get("aircraft") or audit_data.get("assets") or {}
    if isinstance(assets, list):
        assets = {str(a.get("id", f"asset_{i}")): a for i, a in enumerate(assets)}

    for asset_id, info in assets.items():
        m = info.get("measured_webgl2_box3") or info.get("metrics") or info
        tris = int(m.get("total_triangles", m.get("triangle_count", 0)))
        subs = int(m.get("subassembly_count", m.get("mesh_count", 0)))
        rivets = int(m.get("instanced_rivets", 0))
        tex_res = int(m.get("texture_resolution", 1024))
        pbr_ch = int(m.get("pbr_channels", 3))
        has_cockpit = bool(m.get("has_glazed_cockpit_interior", False))
        nozzle_petals = int(m.get("nozzle_petal_count", 0))
        has_micro_stack = bool(m.get("has_micro_detail_stack", False))

        if tris < thresholds["min_hero_triangles"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R01",
                    severity="BLOCK",
                    subject=asset_id,
                    message=f"Hero mesh polygon count {tris:,} is below the {thresholds['min_hero_triangles']:,} ultra-poly floor.",
                    measured=tris,
                    required=thresholds["min_hero_triangles"],
                    prescription={"escalate_detail_pass": 5, "subdivision_iterations": "+1"},
                )
            )
        if subs < thresholds["min_subassemblies"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R01",
                    severity="BLOCK",
                    subject=asset_id,
                    message=f"Structural sub-assembly count {subs} is below minimum {thresholds['min_subassemblies']}.",
                    measured=subs,
                    required=thresholds["min_subassemblies"],
                    prescription={"enable_structural_greebles": True, "add_flap_fairings_antennas_ordnance": True},
                )
            )
        if rivets < thresholds["min_instanced_rivets"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R01",
                    severity="BLOCK",
                    subject=asset_id,
                    message=f"Instanced 3D micro-fastener/rivet count {rivets} is below {thresholds['min_instanced_rivets']}.",
                    measured=rivets,
                    required=thresholds["min_instanced_rivets"],
                    prescription={"instanced_rivets_target": 4000},
                )
            )
        if not has_cockpit:
            findings.append(
                GateFinding(
                    rule_id="AP-R02",
                    severity="BLOCK",
                    subject=asset_id,
                    message="Opaque solid canopy detected: missing transparent Fresnel glass + sculpted 3D cockpit interior.",
                    measured=False,
                    required=True,
                    prescription={"build_3d_cockpit_interior": True, "add_hud_seat_pilot_frame": True},
                )
            )
        if nozzle_petals < thresholds["min_nozzle_petals"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R02",
                    severity="BLOCK",
                    subject=asset_id,
                    message=f"Articulated exhaust nozzle petals ({nozzle_petals}) below minimum {thresholds['min_nozzle_petals']}.",
                    measured=nozzle_petals,
                    required=thresholds["min_nozzle_petals"],
                    prescription={"nozzle_petal_count": 20, "add_internal_compressor_blades": True},
                )
            )
        if tex_res < thresholds["min_texture_resolution"] or pbr_ch < thresholds["min_pbr_channels"] or not has_micro_stack:
            findings.append(
                GateFinding(
                    rule_id="AP-R03",
                    severity="BLOCK",
                    subject=asset_id,
                    message=f"PBR material stack ({tex_res}px, {pbr_ch}ch, micro_stack={has_micro_stack}) below 2048px/4ch+micro-detail floor.",
                    measured={"tex_res": tex_res, "pbr_channels": pbr_ch, "micro_stack": has_micro_stack},
                    required={"tex_res": 2048, "pbr_channels": 4, "micro_stack": True},
                    prescription={"upgrade_pbr_2k_5ch": True, "enable_16x_micro_detail_normal_leadr": True},
                )
            )

    env = audit_data.get("environment") or {}
    if env:
        env_tris = int(env.get("terrain_or_water_triangles", 0))
        lm_tris = int(env.get("landmark_triangles", 0))
        if env_tris < thresholds["min_env_terrain_triangles"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R04",
                    severity="BLOCK",
                    subject="environment.terrain_water",
                    message=f"Environment terrain/water triangles ({env_tris:,}) below {thresholds['min_env_terrain_triangles']:,} floor.",
                    measured=env_tris,
                    required=thresholds["min_env_terrain_triangles"],
                    prescription={"use_photoreal_gerstner_and_triplanar_canyon": True},
                )
            )
        if lm_tris < thresholds["min_env_landmark_triangles"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R04",
                    severity="BLOCK",
                    subject="environment.landmark",
                    message=f"Environment hero landmark triangles ({lm_tris:,}) below {thresholds['min_env_landmark_triangles']:,} (flat-box ban).",
                    measured=lm_tris,
                    required=thresholds["min_env_landmark_triangles"],
                    prescription={"use_detailed_nimitz_carrier_or_skunkworks_hangar": True},
                )
            )
    return findings


def evaluate_setpoints_and_macros(
    setpoints_data: Optional[Dict[str, Any]],
    render_dir: Optional[Path],
    thresholds: Dict[str, Any] = DEFAULT_THRESHOLDS,
) -> List[GateFinding]:
    """Enforce AP-R05 (real-photo fidelity score) and AP-R07 (3-macro inspection artifacts)."""
    findings: List[GateFinding] = []
    if setpoints_data:
        evals = setpoints_data.get("render_evaluations") or setpoints_data.get("comparisons") or {}
        if isinstance(evals, dict):
            for aid, ev in evals.items():
                score = float(ev.get("real_photo_fidelity_score", 0.0))
                if score < thresholds["min_real_photo_score"]:
                    findings.append(
                        GateFinding(
                            rule_id="AP-R05",
                            severity="BLOCK",
                            subject=str(aid),
                            message=f"Real-photo fidelity score {score:.1f}/100 is below gate {thresholds['min_real_photo_score']:.1f}.",
                            measured=score,
                            required=thresholds["min_real_photo_score"],
                            prescription={"apply_setpoint_prescriptions": ev.get("prescriptions", [])},
                        )
                    )

    if render_dir and render_dir.exists():
        macro_pngs = sorted(
            p.name for p in render_dir.glob("*.png")
            if any(tok in p.name.lower() for tok in ("macro", "ultrapoly", "cockpit", "nozzle", "rivet", "zoom"))
        )
        if len(macro_pngs) < thresholds["min_macro_inspection_shots"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R07",
                    severity="BLOCK",
                    subject=str(render_dir.name),
                    message=f"Found only {len(macro_pngs)} macro/ultra-poly inspection stills; >= {thresholds['min_macro_inspection_shots']} required.",
                    measured=len(macro_pngs),
                    required=thresholds["min_macro_inspection_shots"],
                    prescription={"render_3_macro_crops": ["cockpit_macro", "nozzle_macro", "skin_rivet_macro"]},
                )
            )
    return findings


def evaluate_videos(
    video_dir: Optional[Path],
    thresholds: Dict[str, Any] = DEFAULT_THRESHOLDS,
) -> Tuple[List[GateFinding], List[Dict[str, Any]]]:
    """Enforce AP-R06 temporal motion, shimmer, frozen-frame, and dynamic range checks."""
    findings: List[GateFinding] = []
    analyses: List[Dict[str, Any]] = []
    if not video_dir or not video_dir.exists():
        return findings, analyses

    for mp4 in sorted(video_dir.glob("*.mp4")):
        rep = analyze_video_temporal_fidelity(mp4)
        analyses.append(rep)
        if rep.get("status") != "ANALYZED":
            continue
        if rep["motion_jerk_ratio"] > thresholds["max_video_motion_jerk"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R06",
                    severity="WARN",
                    subject=mp4.name,
                    message=f"Camera/motion jerk ratio {rep['motion_jerk_ratio']} exceeds smooth telephoto target {thresholds['max_video_motion_jerk']}.",
                    measured=rep["motion_jerk_ratio"],
                    required=thresholds["max_video_motion_jerk"],
                    prescription={"apply_critically_damped_chase_camera_inertia": True},
                )
            )
        if rep["hf_temporal_flicker"] > thresholds["max_video_hf_flicker"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R06",
                    severity="BLOCK",
                    subject=mp4.name,
                    message=f"High-frequency temporal shimmer {rep['hf_temporal_flicker']} exceeds gate {thresholds['max_video_hf_flicker']}.",
                    measured=rep["hf_temporal_flicker"],
                    required=thresholds["max_video_hf_flicker"],
                    prescription={"increase_leadr_kappa": "+0.25", "enable_stbn_dither": True},
                )
            )
        if rep["mean_luma"] < thresholds["min_video_mean_luma"] or rep["mean_dynamic_range_p95_p05"] < thresholds["min_video_dynamic_range"]:
            findings.append(
                GateFinding(
                    rule_id="AP-R06",
                    severity="BLOCK",
                    subject=mp4.name,
                    message=f"Underexposed/flat video (luma={rep['mean_luma']}, dyn_range={rep['mean_dynamic_range_p95_p05']}).",
                    measured={"luma": rep["mean_luma"], "dyn_range": rep["mean_dynamic_range_p95_p05"]},
                    required={"luma": thresholds["min_video_mean_luma"], "dyn_range": thresholds["min_video_dynamic_range"]},
                    prescription={"boost_pmrem_key_exposure": "+0.25"},
                )
            )
        if rep["frozen_pair_ratio"] > 0.25:
            findings.append(
                GateFinding(
                    rule_id="AP-R06",
                    severity="BLOCK",
                    subject=mp4.name,
                    message=f"Video has {rep['frozen_pair_ratio']*100:.1f}% frozen frame pairs.",
                    measured=rep["frozen_pair_ratio"],
                    required=0.25,
                    prescription={"verify_deterministic_clock_step_per_frame": True},
                )
            )
    return findings, analyses


def append_learning_ledger(
    ledger_path: Path,
    run_id: str,
    composite_score: float,
    blocks: int,
    warns: int,
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Append an iteration entry to the persistent JSONL learning ledger with
    automatic regression detection & rollback recommendation against prior best.
    """
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    prior_best = -1.0
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row.get("run_id") == run_id and row.get("decision") == "ACCEPT":
                    prior_best = max(prior_best, float(row.get("composite_score", -1.0)))
            except json.JSONDecodeError:
                continue

    decision = "ACCEPT" if (composite_score >= prior_best - 1e-6 and blocks == 0) else ("ROLLBACK" if prior_best > 0 and composite_score < prior_best else "ITERATE")
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "composite_score": round(composite_score, 3),
        "prior_best_score": round(prior_best, 3) if prior_best >= 0 else None,
        "delta_vs_best": round(composite_score - prior_best, 3) if prior_best >= 0 else None,
        "blocks": blocks,
        "warns": warns,
        "decision": decision,
        "summary": summary,
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def run_gate(
    audit_json: Optional[Path] = None,
    setpoints_json: Optional[Path] = None,
    render_dir: Optional[Path] = None,
    video_dir: Optional[Path] = None,
    scan_nasa_videos: bool = False,
    record_ledger: bool = False,
    ledger_path: Optional[Path] = None,
    run_id: str = "aerospace_3d_fleet",
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    findings: List[GateFinding] = []

    if audit_json and audit_json.exists():
        audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
        findings.extend(evaluate_asset_audit(audit_data))

    setpoints_data = None
    if setpoints_json and setpoints_json.exists():
        setpoints_data = json.loads(setpoints_json.read_text(encoding="utf-8"))
    findings.extend(evaluate_setpoints_and_macros(setpoints_data, render_dir))

    vid_findings, vid_analyses = evaluate_videos(video_dir)
    findings.extend(vid_findings)

    nasa_ref_videos = discover_nasa_reference_videos() if scan_nasa_videos else []

    blocks = [f for f in findings if f.severity == "BLOCK"]
    warns = [f for f in findings if f.severity == "WARN"]
    composite_score = max(0.0, 100.0 - 14.0 * len(blocks) - 3.0 * len(warns))

    report: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "status": "PASS" if not blocks else "BLOCKED",
        "blocks": len(blocks),
        "warns": len(warns),
        "composite_gate_score": round(composite_score, 2),
        "findings": [asdict(f) for f in findings],
        "video_temporal_analyses": vid_analyses,
        "nasa_reference_videos": nasa_ref_videos,
    }

    if record_ledger:
        lp = ledger_path or (Path.home() / ".cache" / "teleion-photo-setpoints" / "learning_ledger.jsonl")
        report["ledger_entry"] = append_learning_ledger(
            lp,
            run_id=run_id,
            composite_score=composite_score,
            blocks=len(blocks),
            warns=len(warns),
            summary={"videos_checked": len(vid_analyses), "status": report["status"]},
        )

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Real-Reference 3D, Photo & Video Fidelity Gate (AP-R01..AP-R07)")
    parser.add_argument("--audit-json", type=Path, default=None)
    parser.add_argument("--setpoints-json", type=Path, default=None)
    parser.add_argument("--render-dir", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--scan-nasa-videos", action="store_true")
    parser.add_argument("--record-ledger", action="store_true")
    parser.add_argument("--ledger-path", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default="aerospace_3d_fleet")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rep = run_gate(
        audit_json=args.audit_json,
        setpoints_json=args.setpoints_json,
        render_dir=args.render_dir,
        video_dir=args.video_dir,
        scan_nasa_videos=args.scan_nasa_videos,
        record_ledger=args.record_ledger,
        ledger_path=args.ledger_path,
        run_id=args.run_id,
        out_json=args.out,
    )
    print(
        f"[{rep['status']}] composite={rep['composite_gate_score']}/100 "
        f"blocks={rep['blocks']} warns={rep['warns']} videos={len(rep['video_temporal_analyses'])}"
    )
    for f in rep["findings"][:12]:
        print(f"  - [{f['severity']}] {f['rule_id']} ({f['subject']}): {f['message']}")
    return 0 if rep["blocks"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

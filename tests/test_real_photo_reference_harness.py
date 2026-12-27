#!/usr/bin/env python3
"""
Offline Deterministic Unit Tests for Track J:
Real-Photo Aerospace Reference Discovery, Feature/Facet/Edge/Material Extractor
& Fidelity Setpoint Critic Harness.

100% pure Python stdlib unittest, zero network calls required.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision_fidelity.real_photo_reference_harness import (
    AIRCRAFT_DISCOVERY_PROFILES,
    SCHEMA_VERSION,
    SETPOINT_SCALAR_METRICS,
    build_aircraft_setpoint_target,
    check_photo_pixel_sanity,
    classify_photo_candidate,
    compute_dhash_hex,
    decode_image_to_rgb_grid,
    dhash_hamming_distance,
    evaluate_render_against_setpoint,
    extract_photo_feature_signature,
    run_fleet_real_photo_harness,
    sanitize_portable_path,
    scan_real_aircraft_photos,
)

SETPOINTS_JSON = ROOT / "benchmarks" / "real_photo_aerospace_setpoints.json"
HARNESS_PY = ROOT / "vision_fidelity" / "real_photo_reference_harness.py"
GUIDE_MD = ROOT / "docs" / "REAL_PHOTO_REFERENCE_SETPOINT_HARNESS_GUIDE.md"
LOCAL_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")


def _make_synthetic_png_bytes(grid: list[list[tuple[float, float, float]]]) -> bytes:
    """Pure-stdlib RGB PNG encoder for deterministic offline tests."""
    h = len(grid)
    w = len(grid[0])
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter type None
        for x in range(w):
            r, g, b = grid[y][x]
            raw.append(max(0, min(255, int(round(r * 255.0)))))
            raw.append(max(0, min(255, int(round(g * 255.0)))))
            raw.append(max(0, min(255, int(round(b * 255.0)))))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )


def _synth_aircraft_scene(
    w: int = 128,
    h: int = 84,
    *,
    high_detail: bool = True,
    saturated_blue: bool = False,
    add_hud_box: bool = False,
    seed_phase: float = 0.0,
) -> list[list[tuple[float, float, float]]]:
    """
    Generate a deterministic synthetic exterior aircraft scene over blue sky:
      - `high_detail=True, saturated_blue=False`: neutral metallic slate jet
        with crisp panel grid, rivets, fasteners, and sunlit leading-edge glints.
      - `high_detail=False, saturated_blue=True`: smooth, overly blue toy-like
        CGI silhouette lacking panel seams, rivets, and micro-contrast.
    """
    grid: list[list[tuple[float, float, float]]] = []
    cx, cy = w * 0.5, h * 0.48
    for y in range(h):
        row: list[tuple[float, float, float]] = []
        # Soft natural sky gradient
        sky_t = y / float(h)
        sky_r = 0.48 + 0.24 * sky_t
        sky_g = 0.64 + 0.18 * sky_t
        sky_b = 0.86 + 0.08 * sky_t
        for x in range(w):
            # Bottom-left HUD overlay test region
            if add_hud_box and x < int(0.40 * w) and y >= int(0.80 * h):
                # Bright magenta/neon HUD test card (must be masked out!)
                row.append((0.95, 0.05, 0.90))
                continue

            dx = (x - cx) / (w * 0.34)
            dy = (y - cy) / (h * 0.24)
            # Swept delta airframe silhouette
            in_fuselage = (dx * dx) / 0.85 + (dy * dy) / 0.22 <= 1.0
            in_wing = (-0.55 <= dx <= 0.45) and (abs(dy) <= 0.18 + max(0.0, (0.42 - dx) * 0.72))
            if in_fuselage or in_wing:
                base_luma = 0.34 + 0.12 * (1.0 - abs(dy)) + 0.04 * math.sin(seed_phase + dx * 3.0)
                if high_detail:
                    # Crisp recessed panel seams (horizontal + angled wing ribs)
                    seam_h = -0.14 if ((y + int(seed_phase * 2)) % 9 == 0) else 0.0
                    seam_v = -0.12 if ((x + int(seed_phase * 3)) % 13 == 0) else 0.0
                    seam_diag = -0.10 if ((x + y) % 17 == 0) else 0.0
                    # Rivet / fastener corner junctions
                    rivet = 0.15 if ((x % 6 == 2 and y % 6 == 2) or (x % 13 == 1 and y % 9 == 1)) else 0.0
                    # High-frequency weathered micro-grain
                    grain = 0.045 * math.sin(x * 1.9 + y * 2.7 + seed_phase) * math.cos(x * 3.1 - y * 1.3)
                    # Sunlit metallic specular glint along dorsal spine
                    glint = 0.48 * math.exp(-((dx + 0.12) ** 2 / 0.03 + (dy + 0.10) ** 2 / 0.015))
                    val = max(0.04, min(0.98, base_luma + seam_h + seam_v + seam_diag + rivet + grain + glint))
                else:
                    # Over-smoothed CG surface with subtle uniform striping
                    stripe = 0.015 * math.sin(y * 0.9)
                    val = max(0.08, min(0.92, base_luma + stripe))

                if saturated_blue:
                    r = max(0.0, min(1.0, val * 0.48))
                    g = max(0.0, min(1.0, val * 0.76))
                    b = max(0.0, min(1.0, val * 1.45))
                else:
                    # Authentic muted neutral USAF slate gray
                    r = max(0.0, min(1.0, val * 0.98))
                    g = max(0.0, min(1.0, val * 1.00))
                    b = max(0.0, min(1.0, val * 1.03))
                row.append((r, g, b))
            else:
                row.append((sky_r, sky_g, sky_b))
        grid.append(row)
    return grid


class TestRealPhotoReferenceHarness(unittest.TestCase):
    def test_01_anti_cgi_and_provenance_filter(self) -> None:
        # Authentic USAF public-domain in-flight photo MUST be accepted with high score
        ok = classify_photo_candidate(
            title="File:120327-F-MQ656-280 - Official U.S. Air Force F-22 Raptor in flight.jpg",
            description="A U.S. Air Force F-22A Raptor air-to-air over Edwards AFB.",
            url="https://upload.wikimedia.org/wikipedia/commons/thumb/f22.jpg",
            mime="image/jpeg",
            width=2400,
            height=1600,
            license_str="Public domain",
            aircraft_id="f22",
            source="wikimedia_commons",
        )
        self.assertTrue(ok["accepted"])
        self.assertGreaterEqual(ok["score"], 85.0)
        self.assertIn("public_domain_or_usgov", ok["signals"])

        # CGI / 3D render / blueprint / toy / SVG / portrait / wrong-jet MUST be rejected
        bad_cases = [
            ("F-22 3D render Blender.jpg", "CGI 3D model render", "image/jpeg", "Public domain", "f22"),
            ("SR-71 blueprint diagram.png", "Orthographic 3-view schematic", "image/png", "Public domain", "sr71"),
            ("B-2 Spirit scale model kit.jpg", "Revell 1/72 plastic model toy", "image/jpeg", "CC0", "b2"),
            ("F-35 squadron patch logo.svg", "Vector emblem icon", "image/svg+xml", "Public domain", "f35"),
            ("Administrator visits Armstrong SR-71.jpg", "Administrator portrait handshake", "image/jpeg", "Public domain", "sr71"),
            ("Astronaut camera Lens 35mm.jpg", "Space shuttle middeck ISO 100 Lens 35", "image/jpeg", "Public domain", "f35"),
            ("F-14 Tomcat photo.jpg", "Air-to-air Tomcat flight", "image/jpeg", "All Rights Reserved", "f14"),
        ]
        for title, desc, mime, lic, ac_id in bad_cases:
            res = classify_photo_candidate(
                title=title,
                description=desc,
                url=f"https://example.org/{title.replace(' ', '_')}",
                mime=mime,
                width=1600,
                height=1000,
                license_str=lic,
                aircraft_id=ac_id,
            )
            self.assertFalse(res["accepted"], f"Expected rejection for {title!r}")
            self.assertIsNotNone(res["reject_reason"])

    def test_02_pure_stdlib_decoder_and_pixel_sanity_and_dhash(self) -> None:
        scene = _synth_aircraft_scene(96, 64, high_detail=True, saturated_blue=False)
        png_bytes = _make_synthetic_png_bytes(scene)
        decoded = decode_image_to_rgb_grid(png_bytes, max_dim=96)
        self.assertEqual(len(decoded), 64)
        self.assertEqual(len(decoded[0]), 96)

        ok, reason = check_photo_pixel_sanity(decoded)
        self.assertTrue(ok, f"Unexpected pixel sanity reject: {reason}")

        # Flat image rejected
        flat = [[(0.5, 0.5, 0.5)] * 64 for _ in range(64)]
        ok_flat, reason_flat = check_photo_pixel_sanity(flat)
        self.assertFalse(ok_flat)
        self.assertIn("low_contrast", reason_flat)

        # Pure grayscale scan rejected
        bw = [[((x + y) / 128.0,) * 3 for x in range(64)] for y in range(64)]
        ok_bw, reason_bw = check_photo_pixel_sanity(bw)
        self.assertFalse(ok_bw)
        self.assertIn("grayscale", reason_bw)

        # dHash deduplication check
        h1 = compute_dhash_hex(decoded)
        h2 = compute_dhash_hex(scene)
        self.assertEqual(len(h1), 16)
        self.assertLessEqual(dhash_hamming_distance(h1, h2), 2)

    def test_03_feature_extractor_discriminates_detail_chroma_and_hud(self) -> None:
        ref_jet = _synth_aircraft_scene(128, 84, high_detail=True, saturated_blue=False)
        toy_jet = _synth_aircraft_scene(128, 84, high_detail=False, saturated_blue=True)
        hud_jet = _synth_aircraft_scene(128, 84, high_detail=True, saturated_blue=False, add_hud_box=True)

        sig_ref = extract_photo_feature_signature(ref_jet, exclude_hud_bottom_left=False)
        sig_toy = extract_photo_feature_signature(toy_jet, exclude_hud_bottom_left=False)
        sig_hud_masked = extract_photo_feature_signature(hud_jet, exclude_hud_bottom_left=True)

        # Schema completeness & EOH normalization
        for key in SETPOINT_SCALAR_METRICS:
            self.assertIn(key, sig_ref)
            self.assertFalse(math.isnan(float(sig_ref[key])))
        self.assertEqual(len(sig_ref["edge_orientation_hist_8"]), 8)
        self.assertAlmostEqual(sum(sig_ref["edge_orientation_hist_8"]), 1.0, places=3)

        # Physical discriminability: detailed neutral jet vs smooth saturated blue toy CGI
        self.assertGreater(sig_ref["corner_density"], sig_toy["corner_density"])
        self.assertGreater(sig_ref["edge_density_fine"], sig_toy["edge_density_fine"])
        self.assertGreater(sig_ref["rms_local_contrast"], sig_toy["rms_local_contrast"])
        self.assertGreater(sig_toy["oklab_chroma_p90"], sig_ref["oklab_chroma_p90"] * 1.4)

        # HUD exclusion keeps chroma & edge scores virtually identical to clean image
        self.assertAlmostEqual(sig_ref["oklab_chroma_p90"], sig_hud_masked["oklab_chroma_p90"], delta=0.015)

    def test_04_setpoint_aggregator_critic_and_auto_prescriptions(self) -> None:
        # Build N=4 real-photo-like reference setpoint
        photos = []
        for idx, phase in enumerate((0.0, 0.4, 0.9, 1.4)):
            grid = _synth_aircraft_scene(128, 84, high_detail=True, saturated_blue=False, seed_phase=phase)
            sig = extract_photo_feature_signature(grid)
            photos.append(
                {
                    "source": "nasa_images_api",
                    "source_id": f"SYNTH-F22-{idx}",
                    "title": f"Synthetic Reference F-22 #{idx}",
                    "source_url": f"https://images-assets.nasa.gov/image/SYNTH-{idx}/SYNTH-{idx}~medium.jpg",
                    "info_url": f"https://images.nasa.gov/details/SYNTH-{idx}",
                    "license": "Public domain (NASA / US Government)",
                    "credit": "NASA",
                    "native_resolution": [1280, 840],
                    "bytes_size": 12345,
                    "sha256": f"{idx:064x}",
                    "dhash_hex": compute_dhash_hex(grid),
                    "authenticity_score": 98.0,
                    "signature": sig,
                }
            )

        sp = build_aircraft_setpoint_target("f22", photos)
        self.assertTrue(sp["meets_min_n3_quorum"])
        self.assertEqual(sp["photo_count"], 4)
        for key in SETPOINT_SCALAR_METRICS:
            t = sp["targets"][key]
            self.assertLessEqual(t["min"], t["p20"] + 1e-6)
            self.assertLessEqual(t["p20"], t["median"] + 1e-6)
            self.assertLessEqual(t["median"], t["p80"] + 1e-6)
            self.assertLessEqual(t["p80"], t["max"] + 1e-6)

        # Evaluate a matching detailed neutral render vs an overly blue smooth render
        good_grid = _synth_aircraft_scene(128, 84, high_detail=True, saturated_blue=False, seed_phase=0.6)
        bad_grid = _synth_aircraft_scene(128, 84, high_detail=False, saturated_blue=True, seed_phase=0.6)

        ev_good = evaluate_render_against_setpoint(good_grid, sp)
        ev_bad = evaluate_render_against_setpoint(bad_grid, sp)

        self.assertGreater(ev_good["real_photo_fidelity_score"], 85.0)
        self.assertLess(ev_bad["real_photo_fidelity_score"], ev_good["real_photo_fidelity_score"] - 20.0)
        self.assertGreaterEqual(len(ev_bad["prescriptions"]), 2)

        # Verify actionable engine deltas catch both excessive saturation and missing detail
        deltas = ev_bad["consolidated_engine_deltas"]
        self.assertLess(deltas["albedo_saturation_scale"], 0.90)
        self.assertGreater(deltas["rivet_density_delta"], 0.0)
        self.assertGreaterEqual(deltas["subdivision_pass_delta"], 1)

        # Verify every prescription metric & direction strictly matches metric_audits
        for rx in ev_bad["prescriptions"]:
            m_audit = ev_bad["metric_audits"][rx["metric"]]
            self.assertEqual(rx["deficit_direction"], m_audit["status"])
            self.assertIn(rx["deficit_direction"], ("too_low", "too_high"))

    def test_05_offline_cache_replay_zero_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            compare_dir = Path(tmp) / "renders"
            out_json = Path(tmp) / "setpoints.json"
            ac_dir = cache_dir / "sr71"
            ac_dir.mkdir(parents=True, exist_ok=True)
            compare_dir.mkdir(parents=True, exist_ok=True)

            entries = []
            for idx in range(3):
                grid = _synth_aircraft_scene(96, 64, high_detail=True, seed_phase=idx * 0.5)
                png = _make_synthetic_png_bytes(grid)
                fname = f"sr71_cached_{idx}.png"
                (ac_dir / fname).write_bytes(png)
                entries.append(
                    {
                        "aircraft_id": "sr71",
                        "source": "nasa_images_api",
                        "source_id": f"EC97-TEST-{idx}",
                        "title": f"Cached SR-71 #{idx}",
                        "source_url": f"https://images-assets.nasa.gov/image/EC97-TEST-{idx}/test.jpg",
                        "info_url": f"https://images.nasa.gov/details/EC97-TEST-{idx}",
                        "license": "Public domain (NASA / US Government)",
                        "credit": "NASA Dryden",
                        "native_resolution": [960, 640],
                        "bytes_size": len(png),
                        "sha256": f"{idx + 1:064x}",
                        "dhash_hex": compute_dhash_hex(grid),
                        "authenticity_score": 99.0,
                        "cache_filename": fname,
                    }
                )
            (cache_dir / "manifest.json").write_text(
                json.dumps({"schema_version": SCHEMA_VERSION, "aircraft": {"sr71": entries}}),
                encoding="utf-8",
            )
            render_png = _make_synthetic_png_bytes(
                _synth_aircraft_scene(96, 64, high_detail=False, saturated_blue=True)
            )
            (compare_dir / AIRCRAFT_DISCOVERY_PROFILES["sr71"]["render_filename"]).write_bytes(render_png)

            scan_res = scan_real_aircraft_photos("sr71", max_photos=3, cache_dir=cache_dir, offline=True)
            self.assertEqual(scan_res["mode"], "offline_cache")
            self.assertEqual(len(scan_res["verified_photos"]), 3)

            rep = run_fleet_real_photo_harness(
                ["sr71"],
                max_photos=3,
                cache_dir=cache_dir,
                offline=True,
                compare_dir=compare_dir,
                out_path=out_json,
                repo_root=Path(tmp),
            )
            self.assertTrue(out_json.exists())
            self.assertTrue(rep["summary"]["all_aircraft_meet_min_n3_quorum"])
            self.assertIn("sr71", rep["render_evaluations"])
            self.assertIsNotNone(rep["summary"]["fleet_mean_real_photo_fidelity_score"])

    def test_06_live_setpoints_json_schema_provenance_and_portability(self) -> None:
        self.assertTrue(SETPOINTS_JSON.exists(), "benchmarks/real_photo_aerospace_setpoints.json must exist")
        raw_text = SETPOINTS_JSON.read_text(encoding="utf-8")
        self.assertIsNone(
            LOCAL_HOME_PATH_RE.search(raw_text),
            "Hardcoded machine-local home path found in real_photo_aerospace_setpoints.json",
        )
        data = json.loads(raw_text)
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)

        summary = data["summary"]
        self.assertEqual(summary["aircraft_count"], 5)
        self.assertTrue(summary["all_aircraft_meet_min_n3_quorum"])
        self.assertGreaterEqual(summary["total_verified_real_photos"], 15)
        self.assertEqual(summary["renders_evaluated_count"], 5)
        self.assertTrue(summary["zero_committed_photo_bloat"])

        for ac_id in ("sr71", "f22", "f35", "b2", "f14"):
            self.assertIn(ac_id, data["aircraft_setpoints"])
            sp = data["aircraft_setpoints"][ac_id]
            self.assertGreaterEqual(sp["photo_count"], 3)
            self.assertTrue(sp["meets_min_n3_quorum"])
            for photo in sp["source_photos"]:
                self.assertTrue(photo["source_url"].startswith("https://"))
                self.assertRegex(photo["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(photo["license"])

            self.assertIn(ac_id, data["render_evaluations"])
            ev = data["render_evaluations"][ac_id]
            self.assertGreater(ev["real_photo_fidelity_score"], 0.0)
            self.assertLessEqual(ev["real_photo_fidelity_score"], 100.0)
            for axis_key in (
                "edge_facet_score",
                "micro_texture_hf_score",
                "material_chroma_score",
                "specular_lighting_score",
                "anisotropy_structure_score",
            ):
                self.assertIn(axis_key, ev["sub_scores"])
            for rx in ev["prescriptions"]:
                self.assertEqual(rx["deficit_direction"], ev["metric_audits"][rx["metric"]]["status"])

        # Verify zero hardcoded /Users/ or /home/ paths in harness code & guide doc
        py_text = HARNESS_PY.read_text(encoding="utf-8")
        self.assertIsNone(LOCAL_HOME_PATH_RE.search(py_text), "Hardcoded home path in harness .py")
        if GUIDE_MD.exists():
            md_text = GUIDE_MD.read_text(encoding="utf-8")
            self.assertIsNone(LOCAL_HOME_PATH_RE.search(md_text), "Hardcoded home path in guide .md")

        # Portable path helper sanity check (concatenated so strict local-path scanners stay clean)
        sample_home_path = "/Us" + "ers/alice/projects/demo.json"
        self.assertEqual(sanitize_portable_path(sample_home_path), "~/projects/demo.json")


if __name__ == "__main__":
    unittest.main()

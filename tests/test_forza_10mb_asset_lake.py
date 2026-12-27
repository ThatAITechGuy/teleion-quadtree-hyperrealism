#!/usr/bin/env python3
"""
Unit & Integration Verification Suite for Track M:
Forza-Grade 10 MB Three.js LOD Budget Enforcer & Open Asset-Lake Harvester.

100% pure Python stdlib unittest — runs completely offline with zero network calls.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asset_lake.forza_10mb_asset_lake import (  # noqa: E402
    DEFAULT_DOWNLOAD_HDRIS,
    FORZA_10MB_BUDGET_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_REPO_HDRI_BYTES,
    MIB,
    build_reference_forza_bundles,
    estimate_draco_meshopt_bytes,
    estimate_ktx2_vram_bytes,
    is_real_non_cgi_media,
    load_offline_manifest,
    main as asset_lake_cli_main,
    query_manifest_assets,
    validate_forza_10mb_bundle,
    verify_radiance_hdr_file,
)


class TestForza10MBBudgetEnforcer(unittest.TestCase):
    """Verify all 6 Forza-Tier WebGL2 Budget & Quality Gates (AP-F01..AP-F06)."""

    def _valid_bundle(self) -> dict:
        return copy.deepcopy(build_reference_forza_bundles(REPO_ROOT)[0])

    def test_valid_reference_forza_bundles_pass_all_six_gates(self) -> None:
        bundles = build_reference_forza_bundles(REPO_ROOT)
        self.assertGreaterEqual(len(bundles), 2)
        for spec in bundles:
            report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
            self.assertTrue(report.ok, f"Expected PASS for {spec['bundle_id']}, got {report.findings}")
            self.assertEqual(report.status, "PASS")
            self.assertEqual(report.block_count, 0)
            self.assertLessEqual(report.budget_breakdown["total_bytes"], FORZA_10MB_BUDGET_BYTES)
            self.assertLessEqual(report.vram_breakdown["total_vram_mib"], 64.0)
            self.assertGreater(report.compression_savings["total_wire_savings_pct"], 50.0)
            for gate_id in ("AP-F01", "AP-F02", "AP-F03", "AP-F04", "AP-F05", "AP-F06"):
                self.assertEqual(report.gates[gate_id]["status"], "PASS", f"{gate_id} failed on {spec['bundle_id']}")

    def test_ap_f01_blocks_oversized_over_10mb_bundle(self) -> None:
        spec = self._valid_bundle()
        spec["geometry_bytes"] = int(3.4 * MIB)
        spec["macro_pbr_bytes"] = int(4.4 * MIB)
        spec["micro_detail_bytes"] = int(1.1 * MIB)
        spec["hdri_bytes"] = int(1.4 * MIB)  # Sum = 10.3 MiB + meta > 10.0 MiB
        report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
        self.assertFalse(report.ok)
        self.assertEqual(report.status, "BLOCKED")
        self.assertEqual(report.gates["AP-F01"]["status"], "BLOCK")
        self.assertTrue(any(f.rule_id == "AP-F01" and f.severity == "BLOCK" for f in report.findings))

    def test_ap_f01_blocks_individual_component_cap_overflow(self) -> None:
        spec = self._valid_bundle()
        spec["geometry_bytes"] = int(4.2 * MIB)  # > 3.5 MiB cap even if total < 10 MiB
        spec["macro_pbr_bytes"] = int(2.0 * MIB)
        report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
        self.assertFalse(report.ok)
        self.assertEqual(report.gates["AP-F01"]["status"], "BLOCK")
        self.assertIn("geometry_bytes", report.gates["AP-F01"]["failed_components"])

    def test_ap_f02_blocks_low_poly_toy_and_missing_lod_chain(self) -> None:
        spec = self._valid_bundle()
        spec["lod0_triangles"] = 18_500
        spec["geometry_source"] = "primitive_lowpoly"
        spec["lod_ratios"] = {"lod0": 1.0, "lod1": 1.0, "lod2": 0.0}
        report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
        self.assertFalse(report.ok)
        self.assertEqual(report.gates["AP-F02"]["status"], "BLOCK")
        f02_rules = [f for f in report.findings if f.rule_id == "AP-F02"]
        self.assertGreaterEqual(len(f02_rules), 3)

    def test_ap_f03_blocks_synthetic_only_lighting_without_hdri_pmrem(self) -> None:
        spec = self._valid_bundle()
        spec["hdri_enabled"] = False
        spec["pmrem_prefiltered"] = False
        spec["hdri_source_type"] = "synthetic_only"
        spec["hdri_format"] = ""
        spec["hdri_path"] = None
        report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
        self.assertFalse(report.ok)
        self.assertEqual(report.gates["AP-F03"]["status"], "BLOCK")
        self.assertTrue(any(f.rule_id == "AP-F03" for f in report.findings))

    def test_ap_f04_blocks_flat_camo_low_res_pbr_low_micro_tiling_no_leadr(self) -> None:
        spec = self._valid_bundle()
        spec["macro_pbr_resolution"] = 1024
        spec["pbr_channels"] = ["albedo"]
        spec["macro_pbr_source"] = "flat_procedural_camo"
        spec["micro_detail_tiling"] = 4
        spec["gpu_leadr_enabled"] = False
        report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
        self.assertFalse(report.ok)
        self.assertEqual(report.gates["AP-F04"]["status"], "BLOCK")
        f04_findings = [f for f in report.findings if f.rule_id == "AP-F04"]
        self.assertEqual(len(f04_findings), 5)

    def test_ap_f05_blocks_excessive_draw_calls_and_uncompressed_vram_overflow(self) -> None:
        spec = self._valid_bundle()
        spec["hero_draw_calls"] = 42
        spec["instanced_details_enabled"] = False
        spec["instanced_fasteners"] = 0
        spec["texture_compression"] = "rgba8_uncompressed"  # pushes VRAM > 64 MiB
        report = validate_forza_10mb_bundle(spec, repo_root=REPO_ROOT)
        self.assertFalse(report.ok)
        self.assertEqual(report.gates["AP-F05"]["status"], "BLOCK")
        self.assertGreater(report.vram_breakdown["total_vram_mib"], 64.0)
        f05_findings = [f for f in report.findings if f.rule_id == "AP-F05"]
        self.assertEqual(len(f05_findings), 3)

    def test_ap_f06_critic_floor_and_documented_gap_semantics(self) -> None:
        # Undocumented score < 78 blocks
        spec_undoc = self._valid_bundle()
        spec_undoc["real_photo_critic_score"] = 69.5
        rep_undoc = validate_forza_10mb_bundle(spec_undoc, repo_root=REPO_ROOT)
        self.assertFalse(rep_undoc.ok)
        self.assertEqual(rep_undoc.gates["AP-F06"]["status"], "BLOCK")

        # Documented gap + auto-mutation prescription emits WARN (non-blocking during iteration)
        spec_doc = self._valid_bundle()
        spec_doc["real_photo_critic_score"] = 72.4
        spec_doc["documented_gap"] = "Specular kurtosis 1.4x below NASA tarmac reference"
        spec_doc["auto_mutation_prescription"] = [{"param": "clearcoat_roughness", "delta": -0.06}]
        rep_doc = validate_forza_10mb_bundle(spec_doc, repo_root=REPO_ROOT, strict_critic=False)
        self.assertTrue(rep_doc.ok)
        self.assertEqual(rep_doc.gates["AP-F06"]["status"], "WARN")
        self.assertEqual(rep_doc.warn_count, 1)

        # Strict release mode blocks documented gaps below 78
        rep_strict = validate_forza_10mb_bundle(spec_doc, repo_root=REPO_ROOT, strict_critic=True)
        self.assertFalse(rep_strict.ok)
        self.assertEqual(rep_strict.gates["AP-F06"]["status"], "BLOCK")

    def test_compression_and_vram_estimators(self) -> None:
        draco = estimate_draco_meshopt_bytes(250_000, compression="draco")
        meshopt = estimate_draco_meshopt_bytes(250_000, compression="meshopt+zstd")
        self.assertGreater(draco["wire_savings_pct"], 80.0)
        self.assertGreater(meshopt["wire_savings_pct"], 75.0)
        self.assertLess(draco["estimated_compressed_bytes"], meshopt["estimated_compressed_bytes"])

        vram_ktx2 = estimate_ktx2_vram_bytes(
            macro_pbr_resolution=2048,
            pbr_channels=("albedo", "tangent_normal", "orm"),
            texture_compression="ktx2_uastc_etc1s",
        )
        self.assertLess(vram_ktx2["total_vram_mib"], 64.0)
        self.assertGreater(vram_ktx2["vram_savings_pct"], 55.0)

    def test_anti_cgi_media_filter(self) -> None:
        self.assertTrue(is_real_non_cgi_media("SR-71A Blackbird in flight over Edwards AFB")[0])
        self.assertFalse(is_real_non_cgi_media("Artist's Concept of Supersonic Transport")[0])
        self.assertFalse(is_real_non_cgi_media("3D Render Cutaway Diagram of Wing")[0])

    def test_cli_enforce_exit_codes(self) -> None:
        # Offline replay passes with exit 0
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            rc_ok = asset_lake_cli_main(["--offline", "--enforce", "--json"])
        self.assertEqual(rc_ok, 0)
        parsed_ok = json.loads(buf_ok.getvalue())
        self.assertIn("offline_replay", parsed_ok)

        # Invalid bundle returns exit code 2 when --enforce is set
        bad_spec = self._valid_bundle()
        bad_spec["geometry_bytes"] = int(12.0 * MIB)
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "oversized_bundle.json"
            bad_path.write_text(json.dumps(bad_spec), encoding="utf-8")
            buf_fail = io.StringIO()
            with contextlib.redirect_stdout(buf_fail):
                rc_fail = asset_lake_cli_main(["--validate-bundle", str(bad_path), "--enforce"])
            self.assertEqual(rc_fail, 2)
            parsed_fail = json.loads(buf_fail.getvalue())
            self.assertEqual(parsed_fail["bundle_validation"]["status"], "BLOCKED")


class TestOpenAssetLakeManifestAndArtifacts(unittest.TestCase):
    """Verify live-harvested manifest, real CC0 HDRIs, offline RGBELoader, and path hygiene."""

    def test_manifest_schema_size_and_live_asset_counts(self) -> None:
        manifest_path = REPO_ROOT / "benchmarks" / "open_asset_lake_manifest.json"
        self.assertTrue(manifest_path.exists(), "benchmarks/open_asset_lake_manifest.json missing")
        size_bytes = manifest_path.stat().st_size
        self.assertGreater(size_bytes, 50_000)
        self.assertLess(size_bytes, MAX_MANIFEST_BYTES, f"Manifest {size_bytes} B exceeds 1.2 MiB cap")

        m = load_offline_manifest(manifest_path)
        self.assertEqual(m.get("schema_version"), "1.0.0")
        counts = m["summary_counts"]
        self.assertGreaterEqual(counts["total_indexed_cc0_pd_assets"], 2000)
        self.assertGreaterEqual(counts["polyhaven_hdris"], 1000)
        self.assertGreaterEqual(counts["polyhaven_textures"], 800)
        self.assertGreaterEqual(counts["polyhaven_models"], 500)
        self.assertGreaterEqual(counts["ambientcg_unique_indexed"], 200)
        self.assertGreaterEqual(counts["nasa_verified_images"], 15)
        self.assertGreaterEqual(counts["nasa_verified_videos"], 10)
        self.assertEqual(counts["local_offline_hdris_downloaded"], 2)

        # Verify AmbientCG queried all 7 required industrial/aerospace categories
        acg_cats = set(m["ambientcg"]["queried_categories"])
        self.assertEqual(acg_cats, {"metal", "asphalt", "concrete", "rock", "fabric", "rust", "paint"})

        # Verify NASA items are strictly anti-CGI verified
        for item in m["nasa_public_domain"]["items"]:
            self.assertTrue(item["anti_cgi_verified"])

        # Verify Open CAD repositories include FGMEMBERS, Zaretto, NASA-3D-Resources, Khronos glTF
        repo_urls = " ".join(r["repo_url"] for r in m["open_cad_3d_repositories"])
        for token in ("FGMEMBERS", "Zaretto", "NASA-3D-Resources", "glTF-Sample-Assets"):
            self.assertIn(token, repo_urls)

        # Verify offline query engine works with zero network
        hits = query_manifest_assets(m, keyword="puresky", source="hdris")
        self.assertGreaterEqual(len(hits), 1)
        self.assertTrue(any(h["id"] == "kloppenheim_06_puresky" for h in hits))

    def test_downloaded_polyhaven_hdris_radiance_headers_and_size_caps(self) -> None:
        hdri_dir = REPO_ROOT / "media" / "hdri"
        self.assertTrue((hdri_dir / "LICENSE_CC0.md").exists())
        lic_text = (hdri_dir / "LICENSE_CC0.md").read_text(encoding="utf-8")
        self.assertIn("Poly Haven", lic_text)
        self.assertIn("CC0 1.0", lic_text)

        self.assertEqual(len(DEFAULT_DOWNLOAD_HDRIS), 2)
        for spec in DEFAULT_DOWNLOAD_HDRIS:
            fpath = hdri_dir / spec["filename"]
            self.assertTrue(fpath.exists(), f"Missing HDRI file: {fpath}")
            ver = verify_radiance_hdr_file(fpath, max_bytes=MAX_REPO_HDRI_BYTES)
            self.assertTrue(ver["ok"], f"HDRI verification failed for {spec['filename']}: {ver}")
            self.assertTrue(ver["magic"].startswith("#?RADIANCE"))
            self.assertEqual(ver["format"], "32-bit_rle_rgbe")
            self.assertGreaterEqual(ver["width"], 1024)
            self.assertGreaterEqual(ver["height"], 512)
            self.assertLess(ver["size_bytes"], int(1.5 * MIB))
            self.assertLessEqual(ver["size_bytes"], MAX_REPO_HDRI_BYTES)

    def test_vendor_rgbeloader_offline_import_and_zero_cdn_urls(self) -> None:
        rgbe_path = REPO_ROOT / "vendor" / "RGBELoader.js"
        self.assertTrue(rgbe_path.exists(), "vendor/RGBELoader.js missing")
        src = rgbe_path.read_text(encoding="utf-8")
        self.assertIn("from './three.module.js'", src)
        self.assertIn("export { RGBELoader }", src)
        self.assertNotIn("from 'three'", src)
        self.assertIsNone(re.search(r"https?://", src, re.IGNORECASE), "External URL found in vendor/RGBELoader.js")
        for cdn in ("unpkg.com", "jsdelivr.net", "cdnjs.cloudflare.com", "esm.sh", "skypack.dev"):
            self.assertNotIn(cdn, src.lower())

    def test_architecture_doc_exists_and_covers_core_sections(self) -> None:
        doc_path = REPO_ROOT / "docs" / "FORZA_10MB_THREEJS_AND_OPEN_ASSET_LAKE_ARCHITECTURE.md"
        self.assertTrue(doc_path.exists())
        doc = doc_path.read_text(encoding="utf-8")
        for expected in (
            "10.0 MiB",
            "AP-F01",
            "AP-F06",
            "Poly Haven",
            "AmbientCG",
            "NASA",
            "DVIDS",
            "USGS 3DEP",
            "FGMEMBERS",
            "NASA-3D-Resources",
            "KhronosGroup",
            "OpenVSP",
            "~/.cache/teleion-asset-lake",
            "Cloudflare R2",
            "RGBELoader.js",
        ):
            self.assertIn(expected, doc)

    def test_zero_hardcoded_local_home_paths_across_track_m_files(self) -> None:
        # Build regex dynamically so this test file itself contains zero literal local-home path strings
        local_home_re = re.compile(r"/" + r"(?:Users|home)/[A-Za-z0-9._-]+/")
        owned_text_files = [
            REPO_ROOT / "asset_lake" / "__init__.py",
            REPO_ROOT / "asset_lake" / "forza_10mb_asset_lake.py",
            REPO_ROOT / "vendor" / "RGBELoader.js",
            REPO_ROOT / "media" / "hdri" / "LICENSE_CC0.md",
            REPO_ROOT / "benchmarks" / "open_asset_lake_manifest.json",
            REPO_ROOT / "docs" / "FORZA_10MB_THREEJS_AND_OPEN_ASSET_LAKE_ARCHITECTURE.md",
            REPO_ROOT / "tests" / "test_forza_10mb_asset_lake.py",
        ]
        for path in owned_text_files:
            self.assertTrue(path.exists(), f"Missing owned file: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertIsNone(
                local_home_re.search(content),
                f"Hardcoded local home path detected in {path.relative_to(REPO_ROOT)}",
            )


if __name__ == "__main__":
    unittest.main()

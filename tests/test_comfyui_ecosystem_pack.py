#!/usr/bin/env python3
"""
Unit & Integration Tests for Power Track B:
  - Production ComfyUI Semantic Embedding / OKLab / IC-Light / Optics RCAS Pack
  - Deterministic Double-Run SHA-256 Verification (< 2.0s pure Python stdlib)
  - Structural ComfyUI v0.4 Graph & Link Validation across ALL 3 Workflow JSONs
  - Model & Embedding Ecosystem Catalog Coverage Audit (42+ models, 7 categories)
  - Strict Path & Secret Hygiene Gate (zero hardcoded local user paths)

Run:
  python3 -B -m unittest -v tests/test_comfyui_ecosystem_pack.py
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comfyui.semantic_embedding_quadtree_nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    ICLightHarmonicRelighter,
    OKLabLumaLockedRecolorAndMaterialSwap,
    OpticsGatedRCASCinemaFinisher,
    SemanticEmbeddingRegionSelector,
    run_model_free_ecosystem_suite,
)
from core.quadtree_core import StudioReferencePlate, generate_studio_reference_plate

WORKFLOW_FILES = [
    ROOT / "comfyui" / "workflow_semantic_color_and_material_swap.json",
    ROOT / "comfyui" / "workflow_face_identity_and_osd_restoration.json",
    ROOT / "comfyui" / "workflow_clothing_swap_vton_quadtree.json",
]

CATALOG_FILE = ROOT / "docs" / "MODEL_EMBEDDING_ECOSYSTEM_AND_TRANSFORMATION_CATALOG.md"

POWER_TRACK_B_FILES = [
    CATALOG_FILE,
    ROOT / "comfyui" / "semantic_embedding_quadtree_nodes.py",
    *WORKFLOW_FILES,
    ROOT / "tests" / "test_comfyui_ecosystem_pack.py",
]


class TestComfyUIEcosystemPack(unittest.TestCase):
    plate: StudioReferencePlate

    @classmethod
    def setUpClass(cls) -> None:
        cls.plate = generate_studio_reference_plate(64, seed=42)

    def test_comfyui_node_registry_and_conventions(self) -> None:
        expected = {
            "SemanticEmbeddingRegionSelector": SemanticEmbeddingRegionSelector,
            "OKLabLumaLockedRecolorAndMaterialSwap": OKLabLumaLockedRecolorAndMaterialSwap,
            "ICLightHarmonicRelighter": ICLightHarmonicRelighter,
            "OpticsGatedRCASCinemaFinisher": OpticsGatedRCASCinemaFinisher,
        }
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(expected.keys()))
        self.assertEqual(set(NODE_DISPLAY_NAME_MAPPINGS.keys()), set(expected.keys()))

        for name, cls in expected.items():
            self.assertIs(NODE_CLASS_MAPPINGS[name], cls)
            inp = cls.INPUT_TYPES()
            self.assertIn("required", inp)
            self.assertIsInstance(cls.RETURN_TYPES, tuple)
            self.assertIsInstance(cls.RETURN_NAMES, tuple)
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES))
            self.assertEqual(cls.CATEGORY, "Teleion/SemanticEcosystem")
            self.assertTrue(callable(getattr(cls(), cls.FUNCTION)))

    def test_individual_node_physics_and_guardrails(self) -> None:
        img_batch = [[[list(px) for px in row] for row in self.plate.rgb]]
        depth_batch = [self.plate.depth]

        # 1. SemanticEmbeddingRegionSelector
        selector = SemanticEmbeddingRegionSelector()
        soft_matte, overlay, cov, sel_json = selector.select_region(
            image=img_batch,
            target_region="garment_weave",
            similarity_threshold=0.28,
            temperature=0.12,
            guided_radius=3,
            guided_eps=0.008,
            feather_passes=1,
        )
        self.assertEqual(len(soft_matte), 1)
        self.assertEqual(len(soft_matte[0]), 64)
        self.assertEqual(len(overlay[0]), 64)
        self.assertGreater(cov, 0.05)
        self.assertLess(cov, 0.90)
        sel_meta = json.loads(sel_json)
        self.assertGreater(sel_meta["soft_transition_band_pct"], 0.0)
        self.assertLess(sel_meta["soft_transition_band_pct"], 75.0)
        interior_cnt = 0
        exterior_cnt = 0
        for row in soft_matte[0]:
            for v in row:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)
                if v >= 0.90:
                    interior_cnt += 1
                elif v <= 0.02:
                    exterior_cnt += 1
        self.assertGreater(interior_cnt, 0, "Soft matte must cleanly isolate interior target pixels")
        self.assertGreater(exterior_cnt, 0, "Soft matte must cleanly zero exterior background pixels")

        # 2. OKLabLumaLockedRecolorAndMaterialSwap
        recolor = OKLabLumaLockedRecolorAndMaterialSwap()
        recolored, luma_drift, leakage, mat_json = recolor.recolor_and_swap_material(
            image=img_batch,
            soft_matte=soft_matte,
            target_hue_deg=32.0,
            target_chroma=0.11,
            recolor_strength=0.85,
            luma_lock_strength=0.96,
            material_preset="twill_weave",
            material_scale=1.0,
            material_strength=0.045,
        )
        mat_meta = json.loads(mat_json)
        # Strict OKLab luma-lock keeps perceptual lightness drift minimal & zero leak outside matte
        self.assertLess(luma_drift, 0.035)
        self.assertLess(leakage, 0.0025)
        self.assertGreater(mat_meta["mean_chroma_shift_oklab"], 0.01)
        self.assertGreater(mat_meta["injected_material_energy"], 0.0)

        # 3. ICLightHarmonicRelighter
        relighter = ICLightHarmonicRelighter()
        relit_a, irr_a, h_score, rel_json = relighter.relight_subject(
            image=recolored,
            subject_matte=soft_matte,
            key_azimuth_deg=35.0,
            key_elevation_deg=38.0,
            key_intensity=1.15,
            key_warmth=0.14,
            rim_intensity=0.42,
            ambient_fill=0.48,
            relight_strength=0.72,
            depth_map=depth_batch,
            environment_image=img_batch,
        )
        relit_b, _, _, _ = relighter.relight_subject(
            image=recolored,
            subject_matte=soft_matte,
            key_azimuth_deg=-135.0,
            key_elevation_deg=25.0,
            key_intensity=1.35,
            key_warmth=-0.18,
            rim_intensity=0.55,
            ambient_fill=0.42,
            relight_strength=0.72,
            depth_map=depth_batch,
        )
        self.assertGreater(h_score, 0.45)
        self.assertLessEqual(h_score, 1.0)
        self.assertEqual(len(irr_a[0]), 64)
        self.assertNotEqual(relit_a, relit_b, "Changing light azimuth/warmth must change irradiance")
        self.assertTrue(json.loads(rel_json)["used_environment_image"])

        # 4. OpticsGatedRCASCinemaFinisher (both linear & ACES ODT)
        finisher = OpticsGatedRCASCinemaFinisher()
        fin_std, exp_drift, halo_idx, fin_json = finisher.finish_cinema(
            image=relit_a,
            rcas_sharpness=0.68,
            focus_depth=0.38,
            f_stop=3.5,
            chroma_lock_strength=0.72,
            halation_strength=0.08,
            halation_threshold=0.88,
            exposure_lock_strength=0.85,
            dither_strength=0.0025,
            aces_filmic_odt=False,
            depth_map=depth_batch,
        )
        self.assertLess(exp_drift, 0.015, "2x2 Null-Space Exposure Lock must prevent DC exposure drift")
        self.assertLess(halo_idx, 0.025, "Optics-Gated RCAS must keep halo guard index tightly bounded")
        self.assertIn("exposure_drift", json.loads(fin_json))

        fin_aces, _, _, aces_json = finisher.finish_cinema(
            image=relit_a,
            aces_filmic_odt=True,
            depth_map=depth_batch,
            preserve_mask=soft_matte,
        )
        self.assertTrue(json.loads(aces_json)["aces_filmic_odt"])
        self.assertEqual(len(fin_std[0]), 64)
        self.assertEqual(len(fin_aces[0]), 64)

    def test_deterministic_double_run_sha256_and_speed(self) -> None:
        suite = run_model_free_ecosystem_suite(size=64, seed=42, aces_filmic_odt=False)
        self.assertTrue(suite["deterministic_sha256_match"])
        for stage_key, matched in suite["stage_sha256_matches"].items():
            self.assertTrue(matched, f"SHA-256 mismatch on stage {stage_key}")
            self.assertEqual(len(suite["run_a_hashes"][stage_key]), 64)
            self.assertEqual(suite["run_a_hashes"][stage_key], suite["run_b_hashes"][stage_key])
        self.assertLess(suite["runtime_ms_double_run"], 1900.0, "Double-run suite must finish under 1.9s")

        # Confirm ACES ODT double-run is also deterministic
        suite_aces = run_model_free_ecosystem_suite(size=64, seed=42, aces_filmic_odt=True)
        self.assertTrue(suite_aces["deterministic_sha256_match"])
        self.assertNotEqual(
            suite["run_a_hashes"]["finisher_sha256"],
            suite_aces["run_a_hashes"]["finisher_sha256"],
        )

    def test_all_three_comfyui_workflow_jsons_valid_v04_graphs(self) -> None:
        seen_custom_nodes: set[str] = set()
        expected_custom_nodes = set(NODE_CLASS_MAPPINGS.keys())

        for wf_path in WORKFLOW_FILES:
            with self.subTest(workflow=wf_path.name):
                self.assertTrue(wf_path.exists(), f"Missing workflow file: {wf_path.name}")
                wf = json.loads(wf_path.read_text(encoding="utf-8"))

                for req_key in ("id", "revision", "last_node_id", "last_link_id", "nodes", "links", "groups", "extra", "version"):
                    self.assertIn(req_key, wf)
                self.assertEqual(wf["version"], 0.4)

                nodes = wf["nodes"]
                links = wf["links"]
                self.assertGreaterEqual(len(nodes), 8)
                self.assertGreaterEqual(len(links), 10)

                nodes_by_id: dict[int, dict] = {}
                for node in nodes:
                    for field in ("id", "type", "pos", "size", "inputs", "outputs", "title", "widgets_values"):
                        self.assertIn(field, node)
                    nid = node["id"]
                    self.assertNotIn(nid, nodes_by_id, f"Duplicate node id {nid} in {wf_path.name}")
                    nodes_by_id[nid] = node
                    if node["type"] in expected_custom_nodes:
                        seen_custom_nodes.add(node["type"])

                self.assertEqual(wf["last_node_id"], max(nodes_by_id.keys()))

                # Bidirectional link integrity (zero dangling links!)
                links_by_id: dict[int, list] = {}
                for link in links:
                    self.assertEqual(len(link), 6)
                    link_id, orig_id, orig_slot, tgt_id, tgt_slot, link_type = link
                    self.assertNotIn(link_id, links_by_id, f"Duplicate link id {link_id}")
                    links_by_id[link_id] = link

                    self.assertIn(orig_id, nodes_by_id)
                    self.assertIn(tgt_id, nodes_by_id)
                    out_slots = nodes_by_id[orig_id]["outputs"]
                    in_slots = nodes_by_id[tgt_id]["inputs"]
                    self.assertLess(orig_slot, len(out_slots))
                    self.assertLess(tgt_slot, len(in_slots))

                    out_slot = out_slots[orig_slot]
                    in_slot = in_slots[tgt_slot]
                    self.assertEqual(out_slot["type"], link_type)
                    self.assertEqual(in_slot["type"], link_type)
                    self.assertIsInstance(out_slot["links"], list)
                    self.assertIn(link_id, out_slot["links"])
                    self.assertEqual(in_slot["link"], link_id)

                self.assertEqual(wf["last_link_id"], max(links_by_id.keys()))

                # Ensure NO dangling link references inside any node input/output slot
                for nid, node in nodes_by_id.items():
                    for slot_idx, inp in enumerate(node["inputs"]):
                        lid = inp.get("link")
                        if lid is not None:
                            self.assertIn(lid, links_by_id, f"Dangling input link {lid} on node {nid}")
                            _, _, _, tgt_id, tgt_slot, _ = links_by_id[lid]
                            self.assertEqual((tgt_id, tgt_slot), (nid, slot_idx))
                    for slot_idx, outp in enumerate(node["outputs"]):
                        out_links = outp.get("links")
                        if out_links is not None:
                            for lid in out_links:
                                self.assertIn(lid, links_by_id, f"Dangling output link {lid} on node {nid}")
                                _, orig_id, orig_slot, _, _, _ = links_by_id[lid]
                                self.assertEqual((orig_id, orig_slot), (nid, slot_idx))

        # All 4 custom nodes from our pack must be exercised across the 3 workflows
        self.assertEqual(seen_custom_nodes, expected_custom_nodes)

        # Face workflow must explicitly enforce consent verification metadata
        face_wf = json.loads(WORKFLOW_FILES[1].read_text(encoding="utf-8"))
        self.assertTrue(face_wf["extra"].get("consent_verification_required"))

    def test_catalog_markdown_completeness_and_model_count(self) -> None:
        self.assertTrue(CATALOG_FILE.exists())
        doc = CATALOG_FILE.read_text(encoding="utf-8")

        required_tokens = [
            "microsoft/Florence-2-large",
            "facebook/sam2.1-hiera-large",
            "CIDAS/clipseg-rd64-refined",
            "IDEA-Research/grounding-dino",
            "ZhengPeng7/BiRefNet",
            "BiRefNet-portrait",
            "briaai/RMBG-2.0",
            "fashn-AI/fashn-human-parser",
            "mattmdjaga/segformer_b2_clothes",
            "jonathandinu/face-parsing",
            "MediaPipe FaceLandmarker",
            "MediaPipe SelfieMulticlass",
            "DeepLabV3+",
            "FLUX.1-Kontext",
            "Qwen-Image-Edit",
            "lllyasviel/IC-Light",
            "h94/IP-Adapter",
            "ControlNet",
            "PuLID-FLUX",
            "InstantX/InstantID",
            "IP-Adapter-FaceID-PlusV2",
            "LivePortrait",
            "OSDFace",
            "RestorerID",
            "CodeFormer",
            "ADetailer",
            "FaceDetailer",
            "CatVTON",
            "CatVTON-FLUX",
            "Leffa",
            "FitDiT",
            "IDM-VTON",
            "OOTDiffusion",
            "FASHN VTON",
            "FLUX.1-Fill",
            "Concept Slider LoRAs",
            "Skin-Realism",
            "Negative Textual Inversion",
            "Tensor.Art",
            "Local ComfyUI Execution",
            "Commercial License Safety Matrix",
            "Apache 2.0",
            "CC BY-NC-SA",
            "Optics MTF",
            "Bidirectional",
            "Cinema Finishing",
            "```mermaid",
            "Consent",
            "VTuber",
        ]
        for tok in required_tokens:
            self.assertIn(tok, doc, f"Catalog missing required coverage token: {tok}")

        # Verify at least 42 numbered catalog entries exist in markdown tables
        numbered_rows = re.findall(r"^\|\s*(\d+)\s*\|\s*\*\*", doc, flags=re.MULTILINE)
        unique_ids = {int(n) for n in numbered_rows}
        self.assertGreaterEqual(len(unique_ids), 42, f"Expected 42+ catalog entries, found {len(unique_ids)}")

    def test_strict_no_hardcoded_user_paths_or_secrets(self) -> None:
        # Construct patterns dynamically so this test never embeds forbidden literals
        forbidden_path_re = re.compile(
            r"(" + r"/" + r"Users" + r"/" + r"[A-Za-z0-9._-]+/"
            + r"|" + r"/" + r"home" + r"/" + r"[A-Za-z0-9._-]+/"
            + r"|C:\\Users\\)"
        )
        forbidden_secret_re = re.compile(
            r"(-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bhf_[A-Za-z0-9]{20,}\b|\bsk-[A-Za-z0-9_-]{20,}\b)"
        )
        for fp in POWER_TRACK_B_FILES:
            text = fp.read_text(encoding="utf-8")
            self.assertIsNone(forbidden_path_re.search(text), f"Hardcoded home path in {fp.name}")
            self.assertIsNone(forbidden_secret_re.search(text), f"Secret-like token in {fp.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

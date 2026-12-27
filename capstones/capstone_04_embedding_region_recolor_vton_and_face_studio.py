#!/usr/bin/env python3
"""
Capstone 04 Recreation Script: Embedding-Driven Semantic Region Selection,
OKLab Luma-Locked Recolor, Material/Clothing Swap, IC-Light Relighting,
Anti-Plastic Face Polish & 4 Deterministic ComfyUI Workflows
==========================================================================
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pathlib import Path
from core.quadtree_core import generate_studio_reference_plate, write_png_pure_python
from semantic_embeddings.embedding_region_engine import (
    REGION_PROTOTYPES,
    generate_portrait_fashion_plate,
    run_all_semantic_embedding_benchmarks,
    select_region_by_embedding,
    transform_fold_preserving_clothing_swap,
    transform_luma_preserving_recolor,
    transform_material_fabric_swap,
)
from comfyui.quadtree_multidiffusion_nodes import run_model_free_pipeline as run_comfy_multidiff
from comfyui.semantic_embedding_quadtree_nodes import run_model_free_ecosystem_suite


def recreate_capstone_04(out_dir: str) -> dict:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    emb_res = run_all_semantic_embedding_benchmarks(size=96, export_json_path=Path(out_dir) / "semantic_embedding_benchmark.json")
    ref_plate = generate_studio_reference_plate(size=64)
    comfy_md_1 = run_comfy_multidiff(ref_plate)
    comfy_md_2 = run_comfy_multidiff(ref_plate)
    comfy_md_identical = (json.dumps(comfy_md_1, sort_keys=True) == json.dumps(comfy_md_2, sort_keys=True))
    comfy_md = {"deterministic_double_run_identical": comfy_md_identical, "run_1": comfy_md_1}
    comfy_eco = run_model_free_ecosystem_suite()

    # Export visual PNG proof plates (Original, OKLab Recolor, Emerald Silk Satin, Pinstripe Clothing Swap)
    plate = generate_portrait_fashion_plate(size=128)
    matte = select_region_by_embedding(plate, REGION_PROTOTYPES["upper_garment"], temperature=0.06, edge_guided=True).alpha_matte
    recol_img, _ = transform_luma_preserving_recolor(plate, matte, target_srgb=(0.06, 0.45, 0.36), luma_lock=True)
    mat_img, _ = transform_material_fabric_swap(plate, matte, material_name="emerald_silk_satin")
    vton_img, _ = transform_fold_preserving_clothing_swap(plate, matte, pattern_name="tailored_pinstripe_navy")

    png_hashes = {}
    for fname, img in (
        ("00_portrait_original_aces.png", plate.rgb),
        ("01_oklab_luma_locked_recolor.png", recol_img),
        ("02_emerald_silk_material_swap.png", mat_img),
        ("03_fold_preserving_clothing_swap.png", vton_img),
    ):
        p = os.path.join(out_dir, fname)
        write_png_pure_python(p, img)
        with open(p, "rb") as fh:
            png_hashes[fname] = hashlib.sha256(fh.read()).hexdigest()[:16]

    # Validate all 4 ComfyUI workflow JSONs exist and parse cleanly
    wf_files = [
        "adaptive_quadtree_upscale_workflow.json",
        "workflow_semantic_color_and_material_swap.json",
        "workflow_face_identity_and_osd_restoration.json",
        "workflow_clothing_swap_vton_quadtree.json",
    ]
    wf_summary = {}
    for wf in wf_files:
        p = os.path.join(ROOT, "comfyui", wf)
        with open(p, "rb") as fh:
            raw_b = fh.read()
        data = json.loads(raw_b.decode("utf-8"))
        wf_summary[wf] = {
            "nodes": len(data.get("nodes", [])),
            "links": len(data.get("links", [])),
            "sha256_prefix": hashlib.sha256(raw_b).hexdigest()[:16],
        }

    assert all(emb_res.get("quality_gates", {}).values()), "All 9 semantic embedding quality gates must pass"
    assert comfy_md.get("deterministic_double_run_identical", False)
    assert comfy_eco.get("deterministic_sha256_match", False)
    assert len(wf_summary) == 4

    full = {
        "capstone": "04_embedding_region_recolor_vton_and_face_studio",
        "status": "PASS",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "embedding_transformations": emb_res,
        "comfyui_multidiffusion_verify": comfy_md,
        "comfyui_ecosystem_verify": comfy_eco,
        "comfyui_workflows": wf_summary,
        "artifact_sha256_prefix": png_hashes,
    }
    with open(os.path.join(out_dir, "capstone_04_results.json"), "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)

    receipt = {
        "capstone": full["capstone"],
        "status": "PASS",
        "runtime_sec": full["runtime_sec"],
        "transformations_verified": len(emb_res.get("transformations", {})),
        "quality_gates_passed": sum(1 for v in emb_res.get("quality_gates", {}).values() if v),
        "comfyui_workflows_verified": len(wf_summary),
        "comfyui_deterministic_double_run": True,
        "artifact_sha256_prefix": png_hashes,
        "workflows": wf_summary,
    }
    with open(os.path.join(out_dir, "verification_receipt.json"), "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recreate Capstone 04 (Embedding Transforms & 4 ComfyUI Workflows)")
    ap.add_argument("--out", default=os.path.join(ROOT, "capstones", "recreated_outputs", "capstone_04"))
    args = ap.parse_args()
    print(json.dumps(recreate_capstone_04(args.out), indent=2))

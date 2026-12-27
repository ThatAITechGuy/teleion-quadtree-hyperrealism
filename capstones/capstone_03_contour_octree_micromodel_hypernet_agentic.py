#!/usr/bin/env python3
"""
Capstone 03 Recreation Script: 3D Contour-Vector QEF Octree, Micro-Model Fleet,
Adaptive Weights & Bias FiLM+LoRA HyperNetwork & 4-Agent Autonomous Critic-Refiner
==================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from octree_agentic.agentic_critic_refiner_loop import run_agentic_loop_and_save_benchmark


def recreate_capstone_03(out_dir: str) -> dict:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    from pathlib import Path
    full_path = os.path.join(out_dir, "capstone_03_results.json")
    full = run_agentic_loop_and_save_benchmark(out_path=Path(full_path))

    oct_hm = full["contour_vector_octree"]["headline_metrics"]
    neu_hm = full["micromodel_hypernet_film"]["headline_metrics"]
    ag = full["agentic_critic_refiner_loop"]

    # Strict acceptance gates
    assert oct_hm["voxel_compression_pct"] > 95.0, "3D Contour-Vector Octree must exceed 95% voxel compression"
    assert oct_hm["valid_3d_2_to_1"], "3D Octree must satisfy strict 6-face 2:1 balance"
    assert oct_hm["crease_surface_error_reduction_pct"] > 35.0
    assert neu_hm["hypernet_psnr_gain_db"] > 0.5
    assert ag["monotonic_psnr"]
    assert ag["final_qa_report"]["valid_2_to_1"]

    receipt = {
        "capstone": "03_contour_octree_micromodel_hypernet_agentic",
        "status": "PASS",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "octree_voxel_compression_pct": oct_hm["voxel_compression_pct"],
        "octree_leaf_savings_vs_isotropic_pct": oct_hm["contour_leaf_savings_pct"],
        "octree_crease_error_reduction_pct": oct_hm["crease_surface_error_reduction_pct"],
        "hypernet_psnr_gain_vs_monolithic_db": neu_hm["hypernet_psnr_gain_db"],
        "agentic_pass0_to_pass3_psnr_db": [
            ag["psnr_progression_db"][0],
            ag["psnr_progression_db"][-1],
        ],
        "agentic_final_ssim": ag["final_qa_report"]["ssim"],
        "agentic_total_atomic_rollbacks": ag["total_rollbacks"],
    }
    with open(os.path.join(out_dir, "verification_receipt.json"), "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recreate Capstone 03 (3D Contour Octree, HyperNet & Agentic Loop)")
    ap.add_argument("--out", default=os.path.join(ROOT, "capstones", "recreated_outputs", "capstone_03"))
    args = ap.parse_args()
    print(json.dumps(recreate_capstone_03(args.out), indent=2))

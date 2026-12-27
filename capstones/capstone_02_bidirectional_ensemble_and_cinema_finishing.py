#!/usr/bin/env python3
"""
Capstone 02 Recreation Script: Bidirectional V-Cycle & Flow, 4-Expert Guarded
PBR Ensemble, Anti-Shimmer GLSL Verification & 8-Stage Cinema Finishing Stack
=============================================================================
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

from advanced.bidirectional_vcycle_and_flow import run_all as run_bidir
from advanced.frequency_multiplicative_ensemble import run_ensemble_benchmark
from advanced.procedural_antishimmer_shaders import run_all as run_shader_verification_suite
from frontier.post_tree_cinema_finishing import (
    _simulate_post_quadtree_soft_reconstruction,
    apply_full_cinema_finishing_stack,
    apply_naive_usm,
    run_post_tree_finishing_benchmark,
)
from frontier.physical_optics_mtf_quadtree import compute_optical_blur_map
from frontier.end_to_end_hyperrealism_composer import run_composable_super_pipeline
from core.quadtree_core import generate_studio_reference_plate, write_png_pure_python


def recreate_capstone_02(out_dir: str) -> dict:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    bidir = run_bidir()
    ensemble = run_ensemble_benchmark()
    shaders = run_shader_verification_suite()
    finishing = run_post_tree_finishing_benchmark()
    waterfall = run_composable_super_pipeline(size=96)

    # Save visual PNG proofs comparing Soft Raw vs Naive USM vs Full 8-Stage Cinema Finishing
    plate = generate_studio_reference_plate(size=128, film_grain=0.018)
    blur_map = compute_optical_blur_map(plate, focus_depth=0.38, f_stop=3.5, focal_mm=50.0)
    raw_qt = _simulate_post_quadtree_soft_reconstruction(plate)
    usm_img = apply_naive_usm(raw_qt, amount=2.40)
    cin_img = apply_full_cinema_finishing_stack(raw_qt, plate, blur_map)

    hashes = {}
    for fname, img in (
        ("00_ground_truth_aces.png", plate.rgb),
        ("01_raw_post_quadtree_soft.png", raw_qt),
        ("02_naive_usm_halos_and_chroma.png", usm_img),
        ("03_full_8stage_cinema_finishing.png", cin_img),
    ):
        p = os.path.join(out_dir, fname)
        write_png_pure_python(p, img)
        hashes[fname] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]

    # Strict acceptance gates
    assert shaders["glsl_verification"]["passed"], "GLSL ES 3.00 toolkit must pass verification"
    assert shaders["toksvig_leadr_zoom_benchmark"]["multi_zoom_summary"]["firefly_variance_reduction_pct"] > 90.0
    assert finishing["improvements"]["halo_reduction_vs_usm_pct"] > 70.0
    assert waterfall["net_gain"]["final_psnr_db"] > 45.0
    assert waterfall["net_gain"]["final_downsampling_rmse"] < 0.001

    full = {
        "capstone": "02_bidirectional_ensemble_and_cinema_finishing",
        "status": "PASS",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "bidirectional_vcycle_and_flow": bidir,
        "four_expert_ensemble": ensemble,
        "procedural_antishimmer_shaders": shaders,
        "post_tree_cinema_finishing": finishing,
        "super_pipeline_waterfall": waterfall,
        "artifact_sha256_prefix": hashes,
    }
    with open(os.path.join(out_dir, "capstone_02_results.json"), "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)

    receipt = {
        "capstone": full["capstone"],
        "status": "PASS",
        "runtime_sec": full["runtime_sec"],
        "vcycle_energy_error_reduction_pct": bidir["multigrid_vcycle"]["deltas"]["energy_conservation_error_reduction_pct"],
        "bidir_ghosting_reduction_vs_fwd_pct": bidir["temporal_video_flow"]["deltas"]["ghosting_reduction_vs_forward_pct"],
        "ensemble_halo_reduction_pct": ensemble["deltas_guarded_vs_naive"]["halo_reduction_pct"],
        "leadr_firefly_reduction_pct": shaders["toksvig_leadr_zoom_benchmark"]["multi_zoom_summary"]["firefly_variance_reduction_pct"],
        "finishing_halo_reduction_vs_usm_pct": finishing["improvements"]["halo_reduction_vs_usm_pct"],
        "super_pipeline_final_psnr_db": waterfall["net_gain"]["final_psnr_db"],
        "artifact_sha256_prefix": hashes,
    }
    with open(os.path.join(out_dir, "verification_receipt.json"), "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recreate Capstone 02 (Bidirectional Ensembles & Cinema Finishing)")
    ap.add_argument("--out", default=os.path.join(ROOT, "capstones", "recreated_outputs", "capstone_02"))
    args = ap.parse_args()
    print(json.dumps(recreate_capstone_02(args.out), indent=2))

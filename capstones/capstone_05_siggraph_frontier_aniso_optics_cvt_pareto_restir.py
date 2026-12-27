#!/usr/bin/env python3
"""
Capstone 05 Recreation Script: All 7 SIGGRAPH-Frontier Adaptive Architectures
=============================================================================
Recreates and verifies every frontier breakthrough + exports Pareto optimal recipes.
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

from frontier.anisotropic_structure_tensor_tree import run_benchmark as run_aniso
from frontier.physical_optics_mtf_quadtree import run_benchmark as run_optics
from frontier.pareto_evolutionary_autotuner import run_pareto_autotuner
from frontier.audio_physics_coupled_budget import run_budget_coupled_sequence
from frontier.manifold_geodesic_voronoi_tree import run_curvature_cvt_benchmark
from frontier.diffusion_score_distillation_residual import run_nullspace_tta_benchmark
from frontier.neural_importance_radiance_cache import run_restir_nrc_benchmark


def recreate_capstone_05(out_dir: str) -> dict:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    f1 = run_aniso()
    f2 = run_optics()
    f3 = run_pareto_autotuner(n_initial=16, n_evolve=12, out_path=os.path.join(out_dir, "pareto_recipes.json"))
    f4 = run_budget_coupled_sequence(n_frames=6, max_leaf_budget=340)
    f5 = run_curvature_cvt_benchmark()
    f6 = run_nullspace_tta_benchmark()
    f7 = run_restir_nrc_benchmark()

    # Strict acceptance gates
    assert f1["leaf_reduction_pct_equal_depth"] > 35.0
    assert f2["bokeh_hallucination_reduction_pct"] > 20.0
    assert f3["pareto_frontier_count"] >= 3
    assert f4["budget_strictly_respected"]
    assert f5["hero_vs_bg_cell_density_ratio"] > 2.5
    assert f6["downsampling_error_reduction_pct"] > 99.0
    assert f7["variance_reduction_pct"] > 80.0

    full = {
        "capstone": "05_siggraph_frontier_aniso_optics_cvt_pareto_restir",
        "status": "PASS",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "frontier_1_anisotropic_kd": f1,
        "frontier_2_optics_mtf_bokeh_cap": f2,
        "frontier_3_pareto_autotuner": {k: v for k, v in f3.items() if k != "pareto_frontier"},
        "frontier_4_audio_physics_budget": {k: v for k, v in f4.items() if k != "frames"},
        "frontier_5_curvature_cvt": f5,
        "frontier_6_nullspace_ddnm_tta": f6,
        "frontier_7_restir_nrc": f7,
    }
    with open(os.path.join(out_dir, "capstone_05_results.json"), "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)

    receipt = {
        "capstone": full["capstone"],
        "status": "PASS",
        "runtime_sec": full["runtime_sec"],
        "f1_aniso_leaf_reduction_pct": f1["leaf_reduction_pct_equal_depth"],
        "f2_optics_bokeh_halluc_drop_pct": f2["bokeh_hallucination_reduction_pct"],
        "f3_pareto_champions": list(f3["profiles"].keys()),
        "f4_hard_budget_max_leaves": f4["max_leaves_observed"],
        "f5_cvt_density_ratio": f5["hero_vs_bg_cell_density_ratio"],
        "f6_ddnm_psnr_gain_db": f6["psnr_gain_db"],
        "f7_restir_variance_reduction_pct": f7["variance_reduction_pct"],
    }
    with open(os.path.join(out_dir, "verification_receipt.json"), "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recreate Capstone 05 (7 SIGGRAPH Frontier Breakthroughs)")
    ap.add_argument("--out", default=os.path.join(ROOT, "capstones", "recreated_outputs", "capstone_05"))
    args = ap.parse_args()
    print(json.dumps(recreate_capstone_05(args.out), indent=2))

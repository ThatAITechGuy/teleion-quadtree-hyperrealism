#!/usr/bin/env python3
"""
Capstone 01 Recreation Script: All-8 Adaptive Quadtree Hyperrealism & Ablations
===============================================================================
Recreates all 8 paradigms (P1..P8), Ablations A (film grain) & B (2:1 balancing),
visual PNG proof plates (reference + coarse base + P1/P2/P3 reconstructions),
and deterministic JSON verification receipts in a single zero-dependency command.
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

from core.quadtree_core import AdaptiveQuadtree, generate_studio_reference_plate, write_png_pure_python
import benchmark_all_8


def recreate_capstone_01(out_dir: str, size: int = 128) -> dict:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    # 1. Run full All-8 paradigm benchmark + Ablations A & B
    import importlib
    plate = generate_studio_reference_plate(size=size)
    mods = benchmark_all_8.discover_paradigm_modules()
    paradigms = []
    for pid, mod_ref in sorted(mods.items()):
        mod = importlib.import_module(mod_ref) if isinstance(mod_ref, str) else mod_ref
        r = mod.run_paradigm(plate, max_depth=5, threshold=0.24, balance_2_to_1=True)
        paradigms.append(r)
    ab_a = benchmark_all_8.run_ablation_a_grain_splitting(size=size)
    ab_b = benchmark_all_8.run_ablation_b_balancing_and_clamping(plate)
    bench = {"size": size, "paradigms": paradigms, "ablation_a": ab_a, "ablation_b": ab_b}
    bench_path = os.path.join(out_dir, "capstone_01_benchmark.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)

    # 2. Export visual PNG proof plates (pure stdlib PNG writer — zero Pillow needed!)
    qt = AdaptiveQuadtree(plate, max_depth=5, min_size=2, threshold=0.24, mode="composite", balance_2_to_1=True)
    coarse = qt.render_bilinear_coarse_base(block_size=8)

    from engines.paradigm_1_sparse_dit_tokens import run_paradigm as run_p1
    from engines.paradigm_2_wavelet_laplacian import run_paradigm as run_p2
    from engines.paradigm_3_multidiffusion_tiles import run_paradigm as run_p3

    p1_res = run_p1(plate, return_image=True)
    p2_res = run_p2(plate, return_image=True)
    p3_res = run_p3(plate, return_image=True)

    pngs = {
        "00_reference_studio_aces.png": plate.rgb,
        "01_coarse_L0_base.png": coarse,
        "02_p1_sparse_dit_tokens.png": p1_res["reconstructed_rgb"],
        "03_p2_wavelet_laplacian.png": p2_res["reconstructed_rgb"],
        "04_p3_multidiffusion_tiles.png": p3_res["reconstructed_rgb"],
    }
    artifact_hashes = {}
    for fname, img in pngs.items():
        p = os.path.join(out_dir, fname)
        write_png_pure_python(p, img)
        artifact_hashes[fname] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]

    # 3. Verify strict acceptance gates
    assert len(paradigms) == 8, f"Expected 8 paradigms, got {len(paradigms)}"
    assert all(p.get("valid_2_to_1", False) for p in paradigms), "All 8 paradigms must satisfy strict 2:1 balance"
    assert all(p.get("psnr_db", 0.0) >= 27.0 for p in paradigms), "All 8 paradigms must exceed 27 dB PSNR"

    receipt = {
        "capstone": "01_8_paradigm_quadtree_hyperrealism",
        "status": "PASS",
        "size": size,
        "paradigms_verified": len(paradigms),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "best_psnr_db": max(p["psnr_db"] for p in paradigms),
        "artifact_sha256_prefix": artifact_hashes,
        "summary_table": [
            {
                "id": p["paradigm_id"],
                "short_name": p["short_name"],
                "psnr_db": p["psnr_db"],
                "ssim": p["ssim"],
                "compute_savings_pct": p["compute_savings_pct"],
            }
            for p in paradigms
        ],
    }
    with open(os.path.join(out_dir, "verification_receipt.json"), "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recreate Capstone 01 (All-8 Quadtree Paradigms)")
    ap.add_argument("--out", default=os.path.join(ROOT, "capstones", "recreated_outputs", "capstone_01"))
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    res = recreate_capstone_01(args.out, size=args.size)
    print(json.dumps(res, indent=2))

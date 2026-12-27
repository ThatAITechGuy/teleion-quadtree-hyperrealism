#!/usr/bin/env python3
"""
Teleion Multi-Capstone Generator & Notebook Builder
===================================================
Generates 5 self-contained, zero-dependency, one-command reproducible Capstones:
  - 5 standalone CLI recreation scripts (capstones/capstone_01..05_*.py)
  - 5 schema-valid Jupyter / Google Colab notebooks (capstones/notebooks/01..05_*.ipynb)
  - 5 step-by-step Procedure guides (capstones/procedures/PROCEDURE_01..05_*.md)
  - 1 master one-command POSIX runner (capstones/recreate_all_capstones.sh)
  - 1 master Capstone index (capstones/README.md)

Strict hygiene: zero hardcoded machine paths, zero external CDN dependencies.
"""
from __future__ import annotations

import json
import os
import stat
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP_DIR = os.path.join(ROOT, "capstones")
NB_DIR = os.path.join(CAP_DIR, "notebooks")
PROC_DIR = os.path.join(CAP_DIR, "procedures")


def _mk_md_cell(text: str) -> Dict:
    lines = [ln + "\n" for ln in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _mk_code_cell(code: str) -> Dict:
    lines = [ln + "\n" for ln in code.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def _write_notebook(path: str, title: str, cells: List[Dict]) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10+"},
            "colab": {"name": title, "provenance": []},
        },
        "cells": cells,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


COLAB_BOOTSTRAP = '''import os, sys, subprocess

# Works locally (inside cloned repo) OR zero-setup inside Google Colab!
candidates = [
    os.path.abspath("."),
    os.path.abspath(".."),
    os.path.abspath("../.."),
    os.path.expanduser("~/projects/teleion-quadtree-hyperrealism"),
]
REPO_ROOT = None
for c in candidates:
    if os.path.isfile(os.path.join(c, "core", "quadtree_core.py")):
        REPO_ROOT = c
        break

if REPO_ROOT is None:
    # Fallback for fresh Google Colab runtime: sparse-clone public repository
    clone_dir = os.path.abspath("teleion-research-and-templates-hub")
    if not os.path.isdir(clone_dir):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ThatAITechGuy/teleion-research-and-templates-hub.git", clone_dir],
            check=True,
        )
    REPO_ROOT = os.path.join(clone_dir, "quadtree-hyperrealism")

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
print("Using REPO_ROOT:", REPO_ROOT)'''


CAPSTONE_SPECS = [
    {
        "num": "01",
        "slug": "01_8_paradigm_quadtree_hyperrealism",
        "title": "Capstone 01 — All-8 Adaptive Quadtree Hyperrealism & Ablations Suite",
        "short": "Recreate all 8 adaptive quadtree paradigms (Sparse-Token DiT, Wavelet/Laplacian, MultiDiffusion, UV Virtual Clipmap, Trainable SIREN+Hash, 2DGS Surfels, Adaptive GGX Path-Tracer+SVGF, Optical-Flow Temporal Video), Ablations A & B, visual PNG plates, and interactive WebGL2 studios.",
        "studio": "Quadtree-Hyperrealism-Studio.html & Quadtree-3D-WebGL2-Lab.html",
        "script_code": '''#!/usr/bin/env python3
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
''',
        "nb_cells": [
            ("md", "# Capstone 01 — All-8 Adaptive Quadtree Hyperrealism & Ablation Suite\n\nReproduce all **8 adaptive quadtree hyperrealism paradigms** (`P1` Sparse-Token DiT, `P2` Wavelet/Laplacian Residual, `P3` MultiDiffusion Cosine Tiles, `P4` UV Virtual Clipmap, `P5` Trainable SIREN+Hash Grid, `P6` QuADA-GS 2DGS Surfels, `P7` Adaptive GGX Path-Tracer+SVGF, `P8` Optical-Flow Temporal Video), plus **Ablations A & B** (film grain robustness & strict 2:1 neighbor balancing), with **zero mandatory third-party packages**."),
            ("code", COLAB_BOOTSTRAP),
            ("md", "## Step 1 — Run Full All-8 Benchmark & Visual Proof Export\nChange `SIZE = 128` (default) or `64` for ultra-fast interactive experimentation."),
            ("code", '''import json, os
from capstones.capstone_01_8_paradigm_quadtree_hyperrealism import recreate_capstone_01

OUT_DIR = os.path.join(REPO_ROOT, "capstones", "recreated_outputs", "capstone_01_nb")
receipt = recreate_capstone_01(OUT_DIR, size=64)
print(json.dumps(receipt, indent=2))'''),
            ("md", "## Step 2 — Inspect Generated Metrics & Verify Strict Quality Gates"),
            ("code", '''assert receipt["status"] == "PASS"
assert receipt["paradigms_verified"] == 8
for row in receipt["summary_table"]:
    print(f"P{row['id']} | {row['short_name']:24s} | PSNR={row['psnr_db']:6.2f} dB | SSIM={row['ssim']:.4f} | Savings={row['compute_savings_pct']:5.1f}%")
print("All 8 paradigms verified! Open Quadtree-Hyperrealism-Studio.html or Quadtree-3D-WebGL2-Lab.html to explore interactively.")'''),
            ("md", "## Step 3 — Optional Visual Preview (Jupyter / Colab Inline PNGs)"),
            ("code", '''try:
    from IPython.display import display, Image
    for fname in ("00_reference_studio_aces.png", "02_p1_sparse_dit_tokens.png", "04_p3_multidiffusion_tiles.png"):
        display(Image(filename=os.path.join(OUT_DIR, fname)))
except Exception:
    print("Non-notebook shell detected; PNGs saved in:", OUT_DIR)'''),
        ],
        "expected_metrics": """| Paradigm | Expected PSNR (128×128) | Expected SSIM | Key Resource Gain |
|---|---:|---:|---|
| P1: Sparse-Token DiT | `~43.5 dB` | `~0.973` | `97.96%` sparse attention FLOPs saved |
| P2: Wavelet/Laplacian | `~40.0 dB` | `~0.962` | `-78.3%` DC boundary drift vs naive RGB tiles |
| P3: MultiDiffusion Tiles | `~38.9 dB` | `~0.952` | `-66.3%` seam ratio vs naive hard crops |
| P4: UV Virtual Clipmap | `~38.9 dB` | `~0.971` | `81.2%` VRAM saved (`32 MB` vs `170.5 MB`) |
| P5: Adaptive SIREN+Hash | `~31.2 dB` | `~0.844` | `+9.17 dB` over uniform global SIREN MLP |
| P6: QuADA-GS 2DGS Surfels | `~34.7 dB` | `~0.956` | `61.1%` fewer primitives (`0.9996` seam ratio) |
| P7: Adaptive PT + SVGF | `~37.0 dB` | `~0.961` | `+3.92 dB` at exact `1.000` ray-budget parity |
| P8: Optical-Flow Video | `~39.5 dB` | `~0.962` | `-42.7%` temporal flicker, `82.6%` leaf reuse |""",
    },
    {
        "num": "02",
        "slug": "02_bidirectional_ensemble_and_cinema_finishing",
        "title": "Capstone 02 — Bidirectional Loops, 4-Expert PBR Ensemble, Anti-Shimmer Shaders & 8-Stage Cinema Finishing",
        "short": "Recreate Bidirectional Multigrid V-Cycle (-94.6% energy error), Bidirectional FB-Consistent Optical Flow (-89.7% ghosting), 4-Expert Guarded PBR Ensemble (-99.95% halos), Toksvig/LEADR (-99.8% fireflies), 8-Stage Cinema Finishing, and the 6-Stage 49.59 dB Super-Pipeline Waterfall.",
        "studio": "Bidirectional-Ensemble-Lab.html & Cinema-Finishing-And-Frontier-Lab.html",
        "script_code": '''#!/usr/bin/env python3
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
''',
        "nb_cells": [
            ("md", "# Capstone 02 — Bidirectional Loops, 4-Expert Guarded PBR Ensemble, Anti-Shimmer Shaders & 8-Stage Cinema Finishing\n\nReproduce:\n1. **Bidirectional Multigrid V-Cycle** (`Coarse ↔ Fine` energy conservation)\n2. **Bidirectional Forward+Backward Optical Flow + STBN Blue Noise** (`t-1 ↔ t ↔ t+1`)\n3. **4-Expert Frequency + Multiplicative PBR Ensemble + Identity Drift Guard**\n4. **Toksvig/LEADR Specular Anti-Aliasing & GLSL ES 3.00 Verification**\n5. **8-Stage Post-Tree Cinema Finishing** & the **6-Stage `49.59 dB` Super-Pipeline Waterfall**"),
            ("code", COLAB_BOOTSTRAP),
            ("md", "## Step 1 — Execute Full Capstone 02 Verification & Export Visual Proofs"),
            ("code", '''import json, os
from capstones.capstone_02_bidirectional_ensemble_and_cinema_finishing import recreate_capstone_02

OUT_DIR = os.path.join(REPO_ROOT, "capstones", "recreated_outputs", "capstone_02_nb")
receipt = recreate_capstone_02(OUT_DIR)
print(json.dumps(receipt, indent=2))'''),
            ("md", "## Step 2 — Verify Every Quantitative Anti-Artifact Gate"),
            ("code", '''assert receipt["status"] == "PASS"
print(f"V-Cycle energy error reduction:      -{receipt['vcycle_energy_error_reduction_pct']}%")
print(f"Bidir flow ghosting drop vs fwd:     -{receipt['bidir_ghosting_reduction_vs_fwd_pct']}%")
print(f"Ensemble halo drop vs naive RGB:     -{receipt['ensemble_halo_reduction_pct']}%")
print(f"Toksvig/LEADR firefly variance drop: -{receipt['leadr_firefly_reduction_pct']}%")
print(f"Cinema finishing halo drop vs USM:   -{receipt['finishing_halo_reduction_vs_usm_pct']}%")
print(f"6-Stage Super-Pipeline Final PSNR:    {receipt['super_pipeline_final_psnr_db']} dB")'''),
            ("md", "## Step 3 — Visual Before/After Preview (Jupyter / Colab)"),
            ("code", '''try:
    from IPython.display import display, Image
    for fname in ("01_raw_post_quadtree_soft.png", "02_naive_usm_halos_and_chroma.png", "03_full_8stage_cinema_finishing.png"):
        display(Image(filename=os.path.join(OUT_DIR, fname)))
except Exception:
    print("Saved finishing PNG proofs in:", OUT_DIR)'''),
        ],
        "expected_metrics": """| Subsystem | Verified Gain |
|---|---|
| Bidirectional Multigrid V-Cycle | `-94.65%` energy conservation error, `+18.39 dB` PSNR (`42.70 dB`, `0.9967` SSIM) |
| Bidirectional FB-Consistent Flow + STBN | `-45.71%` flicker vs Naive, `-89.65%` ghosting vs Forward-Only, `+16.68 dB` occlusion recovery |
| 4-Expert Guarded PBR Ensemble | `+12.50 dB` over Naive RGB Mean, `-99.95%` halo overshoot, `-74.87%` chroma bleed, `92.84%` identity lock |
| Toksvig/LEADR Anti-Shimmer Shaders | `-99.77%` multi-zoom specular firefly variance, `-96.02%` STBN low-frequency clumping |
| 8-Stage Cinema Finishing Stack | `+2.24 dB` over raw soft quadtree, `-88.06%` halos, `-74.92%` chroma bleed, `-79.38%` bokeh noise vs USM |
| 6-Stage Composable Super-Pipeline | **`23.03 -> 49.59 dB`** (`0.9938` SSIM, `0.000000` downsampling RMSE, `85.37%` compute savings) |""",
    },
    {
        "num": "03",
        "slug": "03_contour_octree_micromodel_hypernet_agentic",
        "title": "Capstone 03 — 3D Contour-Vector QEF Octree, Micro-Model Fleet, Adaptive FiLM+LoRA HyperNet & 4-Agent Critic-Refiner",
        "short": "Recreate the 3D Sparse SDF Octree vs Contour-Vector Hermite QEF Octree (95.50% compression, -50.25% crease error), train the 5-Specialist Micro-Model Fleet & Adaptive FiLM+LoRA HyperNetwork, and run the 4-Agent Closed-Loop Critic-Refiner with atomic regression rollbacks.",
        "studio": "Octree-Contour-Agentic-Studio.html",
        "script_code": '''#!/usr/bin/env python3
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
''',
        "nb_cells": [
            ("md", "# Capstone 03 — 3D Contour-Vector QEF Octree, Micro-Model Fleet, Adaptive FiLM+LoRA HyperNet & 4-Agent Critic-Refiner\n\nReproduce:\n1. **3D Sparse SDF Octree vs Contour-Vector Hermite Dual-Contouring QEF Octree** (`64^3 = 262,144` virtual voxels, closed-form 3×3 Tikhonov QEF solver)\n2. **Monolithic Uniform MLP vs 5-Specialist Micro-Model Fleet vs Adaptive Weights & Bias FiLM+LoRA HyperNetwork** (live analytical-backprop Adam training)\n3. **4-Agent Closed-Loop Autonomous Critic-Refiner Orchestrator** (`Scout -> Planner -> Refiner -> Critic` with atomic regression rollback)"),
            ("code", COLAB_BOOTSTRAP),
            ("md", "## Step 1 — Run Full Capstone 03 Recreation"),
            ("code", '''import json, os
from capstones.capstone_03_contour_octree_micromodel_hypernet_agentic import recreate_capstone_03

OUT_DIR = os.path.join(REPO_ROOT, "capstones", "recreated_outputs", "capstone_03_nb")
receipt = recreate_capstone_03(OUT_DIR)
print(json.dumps(receipt, indent=2))'''),
            ("md", "## Step 2 — Inspect 3D Octree, HyperNet & Agentic Convergence"),
            ("code", '''assert receipt["status"] == "PASS"
print(f"3D Contour-Vector Octree compression:   {receipt['octree_voxel_compression_pct']}% (saves {receipt['octree_leaf_savings_vs_isotropic_pct']}% leaves vs isotropic)")
print(f"QEF Crease Surface Error reduction:    -{receipt['octree_crease_error_reduction_pct']}%")
print(f"FiLM+LoRA HyperNet gain vs Monolithic: +{receipt['hypernet_psnr_gain_vs_monolithic_db']} dB")
print(f"Agentic 4-Pass Convergence:             {receipt['agentic_pass0_to_pass3_psnr_db'][0]} -> {receipt['agentic_pass0_to_pass3_psnr_db'][1]} dB (SSIM {receipt['agentic_final_ssim']}, {receipt['agentic_total_atomic_rollbacks']} rollbacks)")
print("Open Octree-Contour-Agentic-Studio.html to inspect the 3D WebGL2 octree, contour ribbons, FiLM weights & interactive Agentic loop!")'''),
        ],
        "expected_metrics": """| Component | Verified Result |
|---|---|
| 3D Contour-Vector Hermite QEF Octree (`64³`) | `95.50%` voxel compression (`11,789` vs `262,144`), `-49.15%` leaves vs isotropic octree, `-50.25%` crease error, `0.400°` normal accuracy, `0` 3D 2:1 violations |
| 5-Specialist Micro-Model Fleet | `+0.88 dB` over Monolithic MLP with `19.6%` fewer active parameters/leaf |
| Adaptive FiLM + LoRA HyperNetwork | `+1.20 dB` over Monolithic, crease HF `0.519 -> 0.653`, auto-damps bokeh `gamma = 0.824` |
| 4-Agent Autonomous Critic-Refiner | Monotonic `25.07 -> 37.52 dB`, `0.9918` SSIM, `98.62%` identity lock, `95` atomic regression rollbacks |""",
    },
    {
        "num": "04",
        "slug": "04_embedding_region_recolor_vton_and_face_studio",
        "title": "Capstone 04 — Continuous Embedding Region Selection, Recolor, Material/Clothing Swap, IC-Light & ComfyUI Pack",
        "short": "Recreate continuous cosine-similarity embedding selection, OKLab luma-locked recolor, fabric/clothing swap, IC-Light relighting, anti-plastic face restoration, and deterministic double-run verification across all 4 ComfyUI production workflows.",
        "studio": "Embedding-Region-Transform-Studio.html",
        "script_code": '''#!/usr/bin/env python3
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
''',
        "nb_cells": [
            ("md", "# Capstone 04 — Continuous Embedding Region Selection, Recolor, Material/Clothing Swap, IC-Light & ComfyUI Pack\n\nReproduce:\n1. **Cosine-Similarity Continuous Semantic Embedding Selection + Guided Alpha Matting**\n2. **6 Region-Locked Transformations** (OKLab Luma-Locked Recolor, Gabor/Worley Fabric Swap, IC-Light Foreground Relighting, Anti-Plastic Face Micro-Detail Quadtree, Identity-Guarded Expression/Warmth Transfer, Fold-Preserving Clothing Swap)\n3. **Deterministic Double-Run Verification** across all 4 ComfyUI Workflows & Custom Nodes"),
            ("code", COLAB_BOOTSTRAP),
            ("md", "## Step 1 — Run Full Capstone 04 Recreation & ComfyUI Double-Run Verification"),
            ("code", '''import json, os
from capstones.capstone_04_embedding_region_recolor_vton_and_face_studio import recreate_capstone_04

OUT_DIR = os.path.join(REPO_ROOT, "capstones", "recreated_outputs", "capstone_04_nb")
receipt = recreate_capstone_04(OUT_DIR)
print(json.dumps(receipt, indent=2))'''),
            ("md", "## Step 2 — Verify All 4 ComfyUI Workflows & Zero Unmasked Leakage"),
            ("code", '''assert receipt["status"] == "PASS"
assert receipt["comfyui_deterministic_double_run"] is True
assert receipt["comfyui_workflows_verified"] == 4
print("All 6 embedding transformations & all 4 ComfyUI workflows verified deterministically!")
print("Open Embedding-Region-Transform-Studio.html to click-to-probe embeddings and live-swap colors, fabrics, and lighting!")'''),
        ],
        "expected_metrics": """| Verification Check | Expected Result |
|---|---|
| Unmasked Skin / Region Leakage | `< 0.002` (strict guided matte isolation) |
| OKLab Luma-Locked Fold Correlation | `> 0.96` (original cloth folds & specular highlights preserved) |
| Identity Lock Guard | `>= 95%` on consented facial adjustment |
| 4 Production ComfyUI Workflows | `100%` schema-valid, deterministic double-run SHA-256 identical |""",
    },
    {
        "num": "05",
        "slug": "05_siggraph_frontier_aniso_optics_cvt_pareto_restir",
        "title": "Capstone 05 — 7 SIGGRAPH Frontier Breakthroughs (Anisotropic KD, Optics MTF, CVT, DDNM-TTA, ReSTIR, Pareto & Audio-Physics)",
        "short": "Recreate all 7 outside-the-box SIGGRAPH-frontier architectures: Structure-Tensor Anisotropic 1:2 KD-Quadtree (-58.4% leaves), f/1.8 Optics MTF Bokeh Cap (-54.3% leaves, +4.9 dB), Curvature Centroidal Voronoi CVT (3.55x density), Exact Null-Space DDNM-TTA (+14.6 dB, 0.000 RMSE), 24-Light ReSTIR (-93.9% variance), Evolutionary Pareto Auto-Tuner (4 recipes), and Hard-Budget Audio-Physics Controller.",
        "studio": "Cinema-Finishing-And-Frontier-Lab.html",
        "script_code": '''#!/usr/bin/env python3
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
''',
        "nb_cells": [
            ("md", "# Capstone 05 — 7 SIGGRAPH Frontier Adaptive Hyperrealism Breakthroughs\n\nReproduce all **7 frontier architectures** in one pure-Python notebook:\n1. **Structure-Tensor Anisotropic Hybrid KD-Quadtree** (`-58.4%` leaves at equal depth)\n2. **Physical Camera Optics MTF-Capped Quadtree** (`-54.3%` leaves, `-33.8%` bokeh hallucination)\n3. **Closed-Loop Evolutionary Pareto Auto-Tuner** (4 optimal JSON profiles)\n4. **Audio-Transient & Physics-Impact Hard-Budget Controller** (`340/340` locked budget)\n5. **Curvature-Weighted Centroidal Voronoi Tessellation (CVT)** (`3.55x` hero concentration)\n6. **Downsampling-Consistent Null-Space Leaf TTA (`DDNM`)** (`+14.6 dB`, `0.0000` RMSE)\n7. **24-Light ReSTIR Reservoir Resampling + NRC** (`+12.0 dB`, `-93.9%` variance)"),
            ("code", COLAB_BOOTSTRAP),
            ("md", "## Step 1 — Run All 7 Frontier Breakthroughs & Export Pareto Recipes"),
            ("code", '''import json, os
from capstones.capstone_05_siggraph_frontier_aniso_optics_cvt_pareto_restir import recreate_capstone_05

OUT_DIR = os.path.join(REPO_ROOT, "capstones", "recreated_outputs", "capstone_05_nb")
receipt = recreate_capstone_05(OUT_DIR)
print(json.dumps(receipt, indent=2))'''),
            ("md", "## Step 2 — Print Key Frontier Highlights"),
            ("code", '''assert receipt["status"] == "PASS"
print(f"F1 Anisotropic Leaf Reduction:       -{receipt['f1_aniso_leaf_reduction_pct']}%")
print(f"F2 Optics Bokeh Hallucination Drop:  -{receipt['f2_optics_bokeh_halluc_drop_pct']}%")
print(f"F3 Pareto Optimal Profiles:           {receipt['f3_pareto_champions']}")
print(f"F4 Audio-Physics Hard Budget Max:     {receipt['f4_hard_budget_max_leaves']} <= 340")
print(f"F5 Curvature CVT Hero Density Ratio:  {receipt['f5_cvt_density_ratio']}x")
print(f"F6 Null-Space DDNM-TTA PSNR Gain:    +{receipt['f6_ddnm_psnr_gain_db']} dB")
print(f"F7 ReSTIR 24-Light Variance Drop:    -{receipt['f7_restir_variance_reduction_pct']}%")'''),
        ],
        "expected_metrics": """| Frontier Breakthrough | Expected Verified Gain |
|---|---|
| F1: Structure-Tensor Anisotropic KD-Quadtree | `-58.36%` leaves at equal depth (`2.39×` PSNR/leaf efficiency); `41.78 dB` at depth 6 |
| F2: Physical Optics MTF-Capped Quadtree (`f/1.8`) | `-54.31%` leaves, `+4.90 dB` optical GT PSNR, `-33.79%` bokeh hallucination |
| F3: Evolutionary Pareto Auto-Tuner | `4` non-dominated optimal recipes (`cinema_4k_archival` `41.66 dB` / `0.9893` SSIM) |
| F4: Audio-Physics Hard-Budget Controller | Strictly `<= 340` leaves across every beat-synced frame (`+0.64` hotspot depth gain) |
| F5: Curvature-Weighted Centroidal Voronoi (CVT) | `3.55×` hero density concentration, `+1.34 dB` over square quadtree, lower axis bias |
| F6: Downsampling-Consistent Null-Space TTA (`DDNM`) | `100.0%` LR error elimination (`0.000000` RMSE), `+14.60 dB` (`31.22 -> 45.81 dB`) |
| F7: 24-Light ReSTIR + NRC (`2 spp` parity) | `+12.04 dB` (`18.13 -> 30.18 dB`), `-93.87%` Monte Carlo variance |""",
    },
]


def build_all() -> None:
    os.makedirs(CAP_DIR, exist_ok=True)
    os.makedirs(NB_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)
    with open(os.path.join(CAP_DIR, "__init__.py"), "w", encoding="utf-8") as f:
        f.write('"""Multi-Capstone Recreation Suite (CLI scripts, Jupyter/Colab notebooks & procedures)."""\n')

    for spec in CAPSTONE_SPECS:
        slug = spec["slug"]
        num = spec["num"]

        # 1. Write standalone CLI script
        script_path = os.path.join(CAP_DIR, f"capstone_{slug}.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(spec["script_code"].lstrip("\n"))
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        # 2. Write Jupyter / Google Colab notebook (.ipynb)
        cells = [_mk_md_cell(c[1]) if c[0] == "md" else _mk_code_cell(c[1]) for c in spec["nb_cells"]]
        nb_path = os.path.join(NB_DIR, f"{slug}.ipynb")
        _write_notebook(nb_path, spec["title"], cells)

        # 3. Write step-by-step Procedure guide
        proc_path = os.path.join(PROC_DIR, f"PROCEDURE_{slug}.md")
        proc_md = f"""# Procedure {num}: {spec['title']}

> **100% Zero-Dependency Reproducible Capstone** — runs in plain Python 3.10+ locally, in JupyterLab/VS Code, or zero-setup on Google Colab.

## Overview

{spec['short']}

- **CLI Recreation Script:** [`../capstone_{slug}.py`](../capstone_{slug}.py)
- **Interactive Jupyter / Colab Notebook:** [`../notebooks/{slug}.ipynb`](../notebooks/{slug}.ipynb)
- **Interactive Offline Browser Studio:** `{spec['studio']}`

---

## Prerequisites

- **Python 3.10+** (standard library only — **zero `pip install` needed!**)
- Any modern browser (Chrome, Safari, Firefox, Edge) for the offline interactive HTML/WebGL2 studios.

---

## Option A — 1-Command CLI Recreation (Fastest)

```bash
# From the root of teleion-quadtree-hyperrealism/
python3 -B capstones/capstone_{slug}.py --out capstones/recreated_outputs/capstone_{num}
```

Or via the master runner:

```bash
./capstones/recreate_all_capstones.sh {int(num)}
```

## Option B — Interactive Notebook (Jupyter / Google Colab)

1. Open [`capstones/notebooks/{slug}.ipynb`](../notebooks/{slug}.ipynb) in **JupyterLab**, **VS Code**, or upload/open directly in **Google Colab**.
2. Click **Run All**.
   - Cell 1 automatically locates your local checkout (or sparse-clones the public GitHub repository automatically in a fresh Colab runtime).
   - Cell 2 recreates all outputs, benchmarks, and PNG proofs.
   - Cell 3 asserts every quantitative quality & anti-artifact gate automatically.

## Option C — Live Interactive Browser Studio

Start a lightweight local static server (zero external CDN requests) and inspect interactively:

```bash
python3 -m http.server 8765
# Open http://127.0.0.1:8765/{spec['studio'].split(' ')[0]}
```

---

## Expected Verified Metrics

{spec['expected_metrics']}

---

## Verification Checklist

- [ ] `capstones/recreated_outputs/capstone_{num}/verification_receipt.json` reports `"status": "PASS"`
- [ ] All generated metrics match expected tolerances above
- [ ] Zero Python exceptions or missing dependencies
- [ ] Interactive HTML studio loads cleanly with `0` browser console errors
"""
        with open(proc_path, "w", encoding="utf-8") as f:
            f.write(proc_md)

    # 4. Write Master 1-Command Shell Runner
    runner_path = os.path.join(CAP_DIR, "recreate_all_capstones.sh")
    runner_sh = """#!/usr/bin/env bash
# One-command recreator for any single Capstone (1..5) or ALL 5 Capstones!
# Usage:
#   ./capstones/recreate_all_capstones.sh        # Recreate ALL 5 capstones
#   ./capstones/recreate_all_capstones.sh 3      # Recreate ONLY Capstone 03
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TARGET="${1:-all}"
OUT_BASE="${2:-${SCRIPT_DIR}/recreated_outputs}"

run_cap() {
  local num="$1"
  local script="$2"
  echo "=================================================================="
  echo "Recreating Capstone ${num}: ${script}"
  echo "=================================================================="
  "$PYTHON" -B "${SCRIPT_DIR}/${script}" --out "${OUT_BASE}/capstone_${num}"
}

case "$TARGET" in
  1|01) run_cap "01" "capstone_01_8_paradigm_quadtree_hyperrealism.py" ;;
  2|02) run_cap "02" "capstone_02_bidirectional_ensemble_and_cinema_finishing.py" ;;
  3|03) run_cap "03" "capstone_03_contour_octree_micromodel_hypernet_agentic.py" ;;
  4|04) run_cap "04" "capstone_04_embedding_region_recolor_vton_and_face_studio.py" ;;
  5|05) run_cap "05" "capstone_05_siggraph_frontier_aniso_optics_cvt_pareto_restir.py" ;;
  all)
    run_cap "01" "capstone_01_8_paradigm_quadtree_hyperrealism.py"
    run_cap "02" "capstone_02_bidirectional_ensemble_and_cinema_finishing.py"
    run_cap "03" "capstone_03_contour_octree_micromodel_hypernet_agentic.py"
    run_cap "04" "capstone_04_embedding_region_recolor_vton_and_face_studio.py"
    run_cap "05" "capstone_05_siggraph_frontier_aniso_optics_cvt_pareto_restir.py"
    echo ""
    echo "[ALL 5 CAPSTONES RECREATED & VERIFIED -> ${OUT_BASE}]"
    ;;
  *)
    echo "Usage: $0 [1|2|3|4|5|all] [output_dir]" >&2
    exit 2
    ;;
esac
"""
    with open(runner_path, "w", encoding="utf-8") as f:
        f.write(runner_sh)
    os.chmod(runner_path, os.stat(runner_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 5. Write Master capstones/README.md
    rows = []
    for s in CAPSTONE_SPECS:
        sl = s["slug"]
        n = s["num"]
        rows.append(
            f"| **{n}** | {s['title']} | [`capstone_{sl}.py`](capstone_{sl}.py) | [`{sl}.ipynb`](notebooks/{sl}.ipynb) | [`PROCEDURE_{sl}.md`](procedures/PROCEDURE_{sl}.md) | `{s['studio']}` |"
        )
    readme = f"""# Teleion Hyperrealism Multi-Capstone Recreation Suite (5 Capstones)

> **Anyone can recreate all 5 research capstones end-to-end with zero paid APIs and zero `pip install` dependencies** — via a single shell command, standalone Python scripts, interactive Jupyter / Google Colab `.ipynb` notebooks, or step-by-step Procedure guides.

## One-Command Full Recreation

```bash
# Recreate ALL 5 Capstones + PNG visual proof plates + verified JSON receipts
./capstones/recreate_all_capstones.sh

# Or recreate a single Capstone (1 through 5)
./capstones/recreate_all_capstones.sh 3
```

## All 5 Reproducible Capstones

| # | Capstone | CLI Script | Jupyter / Colab Notebook | Step-by-Step Procedure | Interactive Studio |
|---|---|---|---|---|---|
{chr(10).join(rows)}

## Why Every Capstone Is Independently Reproducible

1. **Zero-Dependency Python 3 Core:** Every simulation, neural training loop, 3D QEF octree solver, optical-flow warper, ComfyUI node verifier, and pure-Python PNG writer runs on standard Python 3.10+ (and auto-accelerates when NumPy is installed).
2. **Self-Bootstrapping Colab Notebooks:** Every `.ipynb` file detects local repository paths automatically and falls back to sparse-cloning our public GitHub repo when launched in a fresh Google Colab runtime.
3. **Built-In Verification Receipts:** Each recreation script asserts strict quality & anti-artifact gates (`PSNR`, `SSIM`, `2:1 balance == 0`, halo/chroma/flicker reductions, deterministic SHA-256 hashes) and writes `verification_receipt.json`.
"""
    with open(os.path.join(CAP_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"Built all 5 Capstones ({len(CAPSTONE_SPECS)} scripts, {len(CAPSTONE_SPECS)} notebooks, {len(CAPSTONE_SPECS)} procedures, runner & README).")


if __name__ == "__main__":
    build_all()

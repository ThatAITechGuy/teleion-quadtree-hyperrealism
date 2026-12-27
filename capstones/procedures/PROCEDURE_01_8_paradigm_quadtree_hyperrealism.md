# Procedure 01: Capstone 01 — All-8 Adaptive Quadtree Hyperrealism & Ablations Suite

> **100% Zero-Dependency Reproducible Capstone** — runs in plain Python 3.10+ locally, in JupyterLab/VS Code, or zero-setup on Google Colab.

## Overview

Recreate all 8 adaptive quadtree paradigms (Sparse-Token DiT, Wavelet/Laplacian, MultiDiffusion, UV Virtual Clipmap, Trainable SIREN+Hash, 2DGS Surfels, Adaptive GGX Path-Tracer+SVGF, Optical-Flow Temporal Video), Ablations A & B, visual PNG plates, and interactive WebGL2 studios.

- **CLI Recreation Script:** [`../capstone_01_8_paradigm_quadtree_hyperrealism.py`](../capstone_01_8_paradigm_quadtree_hyperrealism.py)
- **Interactive Jupyter / Colab Notebook:** [`../notebooks/01_8_paradigm_quadtree_hyperrealism.ipynb`](../notebooks/01_8_paradigm_quadtree_hyperrealism.ipynb)
- **Interactive Offline Browser Studio:** `Quadtree-Hyperrealism-Studio.html & Quadtree-3D-WebGL2-Lab.html`

---

## Prerequisites

- **Python 3.10+** (standard library only — **zero `pip install` needed!**)
- Any modern browser (Chrome, Safari, Firefox, Edge) for the offline interactive HTML/WebGL2 studios.

---

## Option A — 1-Command CLI Recreation (Fastest)

```bash
# From the root of teleion-quadtree-hyperrealism/
python3 -B capstones/capstone_01_8_paradigm_quadtree_hyperrealism.py --out capstones/recreated_outputs/capstone_01
```

Or via the master runner:

```bash
./capstones/recreate_all_capstones.sh 1
```

## Option B — Interactive Notebook (Jupyter / Google Colab)

1. Open [`capstones/notebooks/01_8_paradigm_quadtree_hyperrealism.ipynb`](../notebooks/01_8_paradigm_quadtree_hyperrealism.ipynb) in **JupyterLab**, **VS Code**, or upload/open directly in **Google Colab**.
2. Click **Run All**.
   - Cell 1 automatically locates your local checkout (or sparse-clones the public GitHub repository automatically in a fresh Colab runtime).
   - Cell 2 recreates all outputs, benchmarks, and PNG proofs.
   - Cell 3 asserts every quantitative quality & anti-artifact gate automatically.

## Option C — Live Interactive Browser Studio

Start a lightweight local static server (zero external CDN requests) and inspect interactively:

```bash
python3 -m http.server 8765
# Open http://127.0.0.1:8765/Quadtree-Hyperrealism-Studio.html
```

---

## Expected Verified Metrics

| Paradigm | Expected PSNR (128×128) | Expected SSIM | Key Resource Gain |
|---|---:|---:|---|
| P1: Sparse-Token DiT | `~43.5 dB` | `~0.973` | `97.96%` sparse attention FLOPs saved |
| P2: Wavelet/Laplacian | `~40.0 dB` | `~0.962` | `-78.3%` DC boundary drift vs naive RGB tiles |
| P3: MultiDiffusion Tiles | `~38.9 dB` | `~0.952` | `-66.3%` seam ratio vs naive hard crops |
| P4: UV Virtual Clipmap | `~38.9 dB` | `~0.971` | `81.2%` VRAM saved (`32 MB` vs `170.5 MB`) |
| P5: Adaptive SIREN+Hash | `~31.2 dB` | `~0.844` | `+9.17 dB` over uniform global SIREN MLP |
| P6: QuADA-GS 2DGS Surfels | `~34.7 dB` | `~0.956` | `61.1%` fewer primitives (`0.9996` seam ratio) |
| P7: Adaptive PT + SVGF | `~37.0 dB` | `~0.961` | `+3.92 dB` at exact `1.000` ray-budget parity |
| P8: Optical-Flow Video | `~39.5 dB` | `~0.962` | `-42.7%` temporal flicker, `82.6%` leaf reuse |

---

## Verification Checklist

- [ ] `capstones/recreated_outputs/capstone_01/verification_receipt.json` reports `"status": "PASS"`
- [ ] All generated metrics match expected tolerances above
- [ ] Zero Python exceptions or missing dependencies
- [ ] Interactive HTML studio loads cleanly with `0` browser console errors

# Procedure 03: Capstone 03 — 3D Contour-Vector QEF Octree, Micro-Model Fleet, Adaptive FiLM+LoRA HyperNet & 4-Agent Critic-Refiner

> **100% Zero-Dependency Reproducible Capstone** — runs in plain Python 3.10+ locally, in JupyterLab/VS Code, or zero-setup on Google Colab.

## Overview

Recreate the 3D Sparse SDF Octree vs Contour-Vector Hermite QEF Octree (95.50% compression, -50.25% crease error), train the 5-Specialist Micro-Model Fleet & Adaptive FiLM+LoRA HyperNetwork, and run the 4-Agent Closed-Loop Critic-Refiner with atomic regression rollbacks.

- **CLI Recreation Script:** [`../capstone_03_contour_octree_micromodel_hypernet_agentic.py`](../capstone_03_contour_octree_micromodel_hypernet_agentic.py)
- **Interactive Jupyter / Colab Notebook:** [`../notebooks/03_contour_octree_micromodel_hypernet_agentic.ipynb`](../notebooks/03_contour_octree_micromodel_hypernet_agentic.ipynb)
- **Interactive Offline Browser Studio:** `Octree-Contour-Agentic-Studio.html`

---

## Prerequisites

- **Python 3.10+** (standard library only — **zero `pip install` needed!**)
- Any modern browser (Chrome, Safari, Firefox, Edge) for the offline interactive HTML/WebGL2 studios.

---

## Option A — 1-Command CLI Recreation (Fastest)

```bash
# From the root of teleion-quadtree-hyperrealism/
python3 -B capstones/capstone_03_contour_octree_micromodel_hypernet_agentic.py --out capstones/recreated_outputs/capstone_03
```

Or via the master runner:

```bash
./capstones/recreate_all_capstones.sh 3
```

## Option B — Interactive Notebook (Jupyter / Google Colab)

1. Open [`capstones/notebooks/03_contour_octree_micromodel_hypernet_agentic.ipynb`](../notebooks/03_contour_octree_micromodel_hypernet_agentic.ipynb) in **JupyterLab**, **VS Code**, or upload/open directly in **Google Colab**.
2. Click **Run All**.
   - Cell 1 automatically locates your local checkout (or sparse-clones the public GitHub repository automatically in a fresh Colab runtime).
   - Cell 2 recreates all outputs, benchmarks, and PNG proofs.
   - Cell 3 asserts every quantitative quality & anti-artifact gate automatically.

## Option C — Live Interactive Browser Studio

Start a lightweight local static server (zero external CDN requests) and inspect interactively:

```bash
python3 -m http.server 8765
# Open http://127.0.0.1:8765/Octree-Contour-Agentic-Studio.html
```

---

## Expected Verified Metrics

| Component | Verified Result |
|---|---|
| 3D Contour-Vector Hermite QEF Octree (`64³`) | `95.50%` voxel compression (`11,789` vs `262,144`), `-49.15%` leaves vs isotropic octree, `-50.25%` crease error, `0.400°` normal accuracy, `0` 3D 2:1 violations |
| 5-Specialist Micro-Model Fleet | `+0.88 dB` over Monolithic MLP with `19.6%` fewer active parameters/leaf |
| Adaptive FiLM + LoRA HyperNetwork | `+1.20 dB` over Monolithic, crease HF `0.519 -> 0.653`, auto-damps bokeh `gamma = 0.824` |
| 4-Agent Autonomous Critic-Refiner | Monotonic `25.07 -> 37.52 dB`, `0.9918` SSIM, `98.62%` identity lock, `95` atomic regression rollbacks |

---

## Verification Checklist

- [ ] `capstones/recreated_outputs/capstone_03/verification_receipt.json` reports `"status": "PASS"`
- [ ] All generated metrics match expected tolerances above
- [ ] Zero Python exceptions or missing dependencies
- [ ] Interactive HTML studio loads cleanly with `0` browser console errors

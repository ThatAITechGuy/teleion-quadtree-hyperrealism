# Procedure 04: Capstone 04 — Continuous Embedding Region Selection, Recolor, Material/Clothing Swap, IC-Light & ComfyUI Pack

> **100% Zero-Dependency Reproducible Capstone** — runs in plain Python 3.10+ locally, in JupyterLab/VS Code, or zero-setup on Google Colab.

## Overview

Recreate continuous cosine-similarity embedding selection, OKLab luma-locked recolor, fabric/clothing swap, IC-Light relighting, anti-plastic face restoration, and deterministic double-run verification across all 4 ComfyUI production workflows.

- **CLI Recreation Script:** [`../capstone_04_embedding_region_recolor_vton_and_face_studio.py`](../capstone_04_embedding_region_recolor_vton_and_face_studio.py)
- **Interactive Jupyter / Colab Notebook:** [`../notebooks/04_embedding_region_recolor_vton_and_face_studio.ipynb`](../notebooks/04_embedding_region_recolor_vton_and_face_studio.ipynb)
- **Interactive Offline Browser Studio:** `Embedding-Region-Transform-Studio.html`

---

## Prerequisites

- **Python 3.10+** (standard library only — **zero `pip install` needed!**)
- Any modern browser (Chrome, Safari, Firefox, Edge) for the offline interactive HTML/WebGL2 studios.

---

## Option A — 1-Command CLI Recreation (Fastest)

```bash
# From the root of teleion-quadtree-hyperrealism/
python3 -B capstones/capstone_04_embedding_region_recolor_vton_and_face_studio.py --out capstones/recreated_outputs/capstone_04
```

Or via the master runner:

```bash
./capstones/recreate_all_capstones.sh 4
```

## Option B — Interactive Notebook (Jupyter / Google Colab)

1. Open [`capstones/notebooks/04_embedding_region_recolor_vton_and_face_studio.ipynb`](../notebooks/04_embedding_region_recolor_vton_and_face_studio.ipynb) in **JupyterLab**, **VS Code**, or upload/open directly in **Google Colab**.
2. Click **Run All**.
   - Cell 1 automatically locates your local checkout (or sparse-clones the public GitHub repository automatically in a fresh Colab runtime).
   - Cell 2 recreates all outputs, benchmarks, and PNG proofs.
   - Cell 3 asserts every quantitative quality & anti-artifact gate automatically.

## Option C — Live Interactive Browser Studio

Start a lightweight local static server (zero external CDN requests) and inspect interactively:

```bash
python3 -m http.server 8765
# Open http://127.0.0.1:8765/Embedding-Region-Transform-Studio.html
```

---

## Expected Verified Metrics

| Verification Check | Expected Result |
|---|---|
| Unmasked Skin / Region Leakage | `< 0.002` (strict guided matte isolation) |
| OKLab Luma-Locked Fold Correlation | `> 0.96` (original cloth folds & specular highlights preserved) |
| Identity Lock Guard | `>= 95%` on consented facial adjustment |
| 4 Production ComfyUI Workflows | `100%` schema-valid, deterministic double-run SHA-256 identical |

---

## Verification Checklist

- [ ] `capstones/recreated_outputs/capstone_04/verification_receipt.json` reports `"status": "PASS"`
- [ ] All generated metrics match expected tolerances above
- [ ] Zero Python exceptions or missing dependencies
- [ ] Interactive HTML studio loads cleanly with `0` browser console errors

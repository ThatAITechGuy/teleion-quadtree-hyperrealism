# Procedure 02: Capstone 02 — Bidirectional Loops, 4-Expert PBR Ensemble, Anti-Shimmer Shaders & 8-Stage Cinema Finishing

> **100% Zero-Dependency Reproducible Capstone** — runs in plain Python 3.10+ locally, in JupyterLab/VS Code, or zero-setup on Google Colab.

## Overview

Recreate Bidirectional Multigrid V-Cycle (-94.6% energy error), Bidirectional FB-Consistent Optical Flow (-89.7% ghosting), 4-Expert Guarded PBR Ensemble (-99.95% halos), Toksvig/LEADR (-99.8% fireflies), 8-Stage Cinema Finishing, and the 6-Stage 49.59 dB Super-Pipeline Waterfall.

- **CLI Recreation Script:** [`../capstone_02_bidirectional_ensemble_and_cinema_finishing.py`](../capstone_02_bidirectional_ensemble_and_cinema_finishing.py)
- **Interactive Jupyter / Colab Notebook:** [`../notebooks/02_bidirectional_ensemble_and_cinema_finishing.ipynb`](../notebooks/02_bidirectional_ensemble_and_cinema_finishing.ipynb)
- **Interactive Offline Browser Studio:** `Bidirectional-Ensemble-Lab.html & Cinema-Finishing-And-Frontier-Lab.html`

---

## Prerequisites

- **Python 3.10+** (standard library only — **zero `pip install` needed!**)
- Any modern browser (Chrome, Safari, Firefox, Edge) for the offline interactive HTML/WebGL2 studios.

---

## Option A — 1-Command CLI Recreation (Fastest)

```bash
# From the root of teleion-quadtree-hyperrealism/
python3 -B capstones/capstone_02_bidirectional_ensemble_and_cinema_finishing.py --out capstones/recreated_outputs/capstone_02
```

Or via the master runner:

```bash
./capstones/recreate_all_capstones.sh 2
```

## Option B — Interactive Notebook (Jupyter / Google Colab)

1. Open [`capstones/notebooks/02_bidirectional_ensemble_and_cinema_finishing.ipynb`](../notebooks/02_bidirectional_ensemble_and_cinema_finishing.ipynb) in **JupyterLab**, **VS Code**, or upload/open directly in **Google Colab**.
2. Click **Run All**.
   - Cell 1 automatically locates your local checkout (or sparse-clones the public GitHub repository automatically in a fresh Colab runtime).
   - Cell 2 recreates all outputs, benchmarks, and PNG proofs.
   - Cell 3 asserts every quantitative quality & anti-artifact gate automatically.

## Option C — Live Interactive Browser Studio

Start a lightweight local static server (zero external CDN requests) and inspect interactively:

```bash
python3 -m http.server 8765
# Open http://127.0.0.1:8765/Bidirectional-Ensemble-Lab.html
```

---

## Expected Verified Metrics

| Subsystem | Verified Gain |
|---|---|
| Bidirectional Multigrid V-Cycle | `-94.65%` energy conservation error, `+18.39 dB` PSNR (`42.70 dB`, `0.9967` SSIM) |
| Bidirectional FB-Consistent Flow + STBN | `-45.71%` flicker vs Naive, `-89.65%` ghosting vs Forward-Only, `+16.68 dB` occlusion recovery |
| 4-Expert Guarded PBR Ensemble | `+12.50 dB` over Naive RGB Mean, `-99.95%` halo overshoot, `-74.87%` chroma bleed, `92.84%` identity lock |
| Toksvig/LEADR Anti-Shimmer Shaders | `-99.77%` multi-zoom specular firefly variance, `-96.02%` STBN low-frequency clumping |
| 8-Stage Cinema Finishing Stack | `+2.24 dB` over raw soft quadtree, `-88.06%` halos, `-74.92%` chroma bleed, `-79.38%` bokeh noise vs USM |
| 6-Stage Composable Super-Pipeline | **`23.03 -> 49.59 dB`** (`0.9938` SSIM, `0.000000` downsampling RMSE, `85.37%` compute savings) |

---

## Verification Checklist

- [ ] `capstones/recreated_outputs/capstone_02/verification_receipt.json` reports `"status": "PASS"`
- [ ] All generated metrics match expected tolerances above
- [ ] Zero Python exceptions or missing dependencies
- [ ] Interactive HTML studio loads cleanly with `0` browser console errors

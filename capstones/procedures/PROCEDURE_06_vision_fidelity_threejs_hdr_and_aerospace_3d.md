# Procedure 06: Capstone 06 — Closed-Loop Vision Fidelity, Three.js HDR LEADR & 1:1 Metric Aerospace 3D

> **100% Zero-Dependency Reproducible Capstone** — runs in plain Python 3.10+ locally, in JupyterLab/VS Code, or zero-setup on Google Colab.

## Overview

Reproduce and verify the three end-to-end 3D & machine-vision hyperrealism pillars in a single command:
1. **Closed-Loop Vision Fidelity & Inverse-Procedural Wear Critic (`vision_fidelity/inverse_texture_and_wear_critic.py`)** — recovers corrugated titanium Gabor orientation (`0.38°` error) and spatial frequency (`0.0` cycle error) via shift-invariant DISTS optimization (`0.5867 -> 0.0084`, `-98.56%`) plus 256-octant physics wear regression (`R² = 0.9928`, `-91.50%` RMSE vs uniform baseline).
2. **USAF/NASA 1:1 Metric Aerospace 3D Fleet & 3-Pass Audit (`aerospace_3d/aircraft_reference_specs_and_critic.py`)** — audits all 5 measurement-accurate aircraft (`SR-71A`, `F-22A`, `F-35A`, `B-2A`, and `F-14D` variable-sweep `20° -> 68°`) across Pass 1 (`6.84%`) -> Pass 2 (`1.18%`) -> Pass 3 (`0.062%` fleet mean error, well inside the `<= 2.5%` target gate).
3. **Three.js HDR LEADR Pipeline & All 9 Offline Interactive HTML Studios** — statically audits `threejs_hyperrealism/TeleionHyperrealPipeline.js` (`dFdx/dFdy` LEADR + Gabor/Worley micro-relief + 8-stage GLSL ES 3.00 finishing) and all 9 offline HTML studios/games for zero external CDNs, `ACESFilmicToneMapping`, and `NO_LOWPOLY_OR_OLD_FRACTAL` compliance, writing a deterministic JSON summary, pure-Python 640×360 PNG proof chart, and SHA-256 verification receipt under `capstones/outputs/capstone_06/`.

- **CLI Recreation Script:** [`../capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py`](../capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py)
- **Interactive Jupyter / Colab Notebook:** [`../notebooks/06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb`](../notebooks/06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb)
- **Interactive Offline Browser Studios:** `ThreeJS-Hyperrealism-Master-Renderer.html`, `cinema_3d/ThreeJS-Full-3D-Animated-Cinema-Studio.html`, and `aerospace_3d/Teleion-Mach3-Flight-Game.html`

---

## Prerequisites

- **Python 3.10+** (standard library only — **zero `pip install` needed!**)
- Any modern WebGL2 browser (Chrome, Safari, Firefox, Edge) for the offline interactive HTML studios and playable flight game.

---

## Option A — 1-Command CLI Recreation (Fastest)

```bash
# From the root of teleion-quadtree-hyperrealism/
python3 -B capstones/capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py --out capstones/outputs/capstone_06
```

Or via the master runner (Capstones `1..6`):

```bash
./capstones/recreate_all_capstones.sh 6
```

## Option B — Interactive Notebook (Jupyter / Google Colab)

1. Open [`capstones/notebooks/06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb`](../notebooks/06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb) in **JupyterLab**, **VS Code**, or upload/open directly in **Google Colab**.
2. Click **Run All**.
   - Cell 1 automatically locates your local repository checkout (or sparse-clones the public GitHub repository in a fresh Colab runtime).
   - Cell 2 executes the Vision Critic, 1:1 Aerospace Fleet audit, Three.js HDR LEADR & 9-studio offline checks, and writes `capstone_06_results.json`, `capstone_06_proof_chart.png`, and `verification_receipt.json`.
   - Cell 3 asserts every quantitative fidelity, offline-hygiene, and SHA-256 integrity gate automatically.

## Option C — Live Interactive Browser Studios

Start a lightweight local static server (zero external CDN requests) and inspect the Three.js HDR LEADR Master Renderer & 1:1 Metric Mach 3+ Flight Simulator interactively:

```bash
python3 -m http.server 8765
# Three.js HDR LEADR Master Renderer:
#   http://127.0.0.1:8765/ThreeJS-Hyperrealism-Master-Renderer.html
# 1:1 Metric Mach 3+ Aerospace Flight Game:
#   http://127.0.0.1:8765/aerospace_3d/Teleion-Mach3-Flight-Game.html
```

---

## Expected Verified Metrics

| Pillar & Component | Expected Verified Metric |
|---|---|
| Vision Critic: Shift-Invariant DISTS Error | `0.5867 -> 0.0084` (**`-98.56%`** error reduction) |
| Vision Critic: Gabor Orientation & Frequency Fit | **`0.38°`** angle error, **`0.0`** cycles frequency error |
| Vision Critic: 256-Octant Physics Wear Regression | **`R² = 0.9928`**, **`-91.50%`** RMSE vs uniform baseline |
| Aerospace 3D: 3-Pass Dimensional Error Progression | Pass 1 `6.84%` -> Pass 2 `1.18%` -> Pass 3 **`0.062%`** (`<= 2.5%` target) |
| Aerospace 3D: Live 5-Aircraft Fleet (`SR-71A`, `F-22A`, `F-35A`, `B-2A`, `F-14D`) | `5/5` verified; F-14D `20° -> 68°` sweep `19.55 m -> 11.65 m` (`0.00%` swept err) |
| Three.js HDR LEADR + All 9 Offline HTML Studios | `TeleionHyperrealPipeline.js` + **`9/9`** studios pass zero-CDN, ACES & smooth-mesh checks |
| Deterministic Proof Artifacts (`capstones/outputs/capstone_06/`) | `capstone_06_results.json`, `capstone_06_proof_chart.png` (`640×360`), `verification_receipt.json` (SHA-256) |

---

## Verification Checklist

- [ ] `capstones/outputs/capstone_06/verification_receipt.json` reports `"status": "PASS"`
- [ ] `capstones/outputs/capstone_06/capstone_06_proof_chart.png` renders a valid 640×360 RGB PNG with deterministic SHA-256 hash
- [ ] All Vision Fidelity, Aerospace 1:1 Box3, and 9/9 Offline Studio static checks pass with zero external URLs
- [ ] Repeated runs produce identical `deterministic_results_sha256` and PNG hashes

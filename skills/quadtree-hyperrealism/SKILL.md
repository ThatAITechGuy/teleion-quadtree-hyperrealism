---
name: quadtree-hyperrealism
description: >-
  Operate, benchmark, extend, and verify the Teleion Adaptive Quadtree Hyperrealism
  Lab across all 8 generative, neural, and 3D paradigms (Sparse-Token DiT, Wavelet
  Laplacian Residual, MultiDiffusion Overlap Tiles, UV Virtual Clipmap, Adaptive
  SIREN Tree, Quadtree 2DGS Surfels, Adaptive GGX Path-Tracer + SVGF, and
  Optical-Flow Temporal Video), plus the offline 2D/3D WebGL2 interactive studios
  and ComfyUI node pack.
---

# Teleion Adaptive Quadtree Hyperrealism Skill

Use this skill whenever operating, tuning, benchmarking, or extending the
Adaptive Quadtree Hyperrealism Lab at `$HOME/projects/teleion-quadtree-hyperrealism`
(or override via `QUADTREE_LAB_DIR`).

## Core Capabilities

1. **Offline Interactive Studios (Zero CDN, ACES Filmic PBR):**
   - `index.html`: Master landing hub + dynamic `benchmarks/results_8_paradigms.json` explorer.
   - `Quadtree-Hyperrealism-Studio.html`: 512×512 analytical ACES PBR studio plate with all 8 interactive paradigms, cursor foveation lens, split-screen wipe, 6 diagnostic views, strict 2:1 balance toggle, and JSON recipe export.
   - `Quadtree-3D-WebGL2-Lab.html`: Local vendored Three.js WebGL2 studio with 64×64 smooth brushed titanium + optical Fresnel glass + woven carbon-silk swatch across 4 live 3D modes (`pbr`, `clipmap`, `surfels`, `curvature`).
2. **8-Paradigm Python Engines & Benchmarks (`core/`, `engines/`, `benchmarks/`):**
   - Shared composite split scorer (`w1*Semantic + w2*Laplacian + w3*Curvature + w4*Foveation - w5*NoiseFloor`) with strict 2:1 neighbor balancing and PSNR/SSIM/HF-energy/Seam/Compute metrics.
3. **ComfyUI Integration (`comfyui/`) & Deep Reference (`docs/DEEP_EXPLORATION_ALL_8_PARADIGMS.md`).**

## Portable Commands

Run via the bundled `$HOME`-portable launcher:

```bash
# Serve the offline 2D & 3D WebGL2 studios locally (default port 8765)
bash "$HOME/projects/teleion-quadtree-hyperrealism/skills/quadtree-hyperrealism/scripts/run.sh" serve 8765

# Run the 8-paradigm benchmark suite
bash "$HOME/projects/teleion-quadtree-hyperrealism/skills/quadtree-hyperrealism/scripts/run.sh" bench

# Run automated unit tests and Playwright + Chromium WebGL2 studio tests
bash "$HOME/projects/teleion-quadtree-hyperrealism/skills/quadtree-hyperrealism/scripts/run.sh" test
```

## Non-Negotiable Craft Guardrails

- **NO_LOWPOLY_OR_OLD_FRACTAL:** Keep all 3D curved primitives `>= 32` segments (default `64×64`), never set `flatShading: true` or `wireframe: true`, always apply `THREE.ACESFilmicToneMapping`, and avoid un-toned procedural plasma/fractal fillers.
- **100% Offline & Portable:** Use only `./vendor/three.module.js` and `./vendor/OrbitControls.js` (zero external CDN URLs, zero machine-local home paths).
- **Strict 2:1 Balance & Seam Hygiene:** Verify `0` balance violations when 2:1 balancing is enabled and verify cosine-feathered aprons + parent-residual clamping keep seam ratios near `1.0x`.

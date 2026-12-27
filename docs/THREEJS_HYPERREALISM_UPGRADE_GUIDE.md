# Three.js Hyperrealism Upgrade Guide

**Production GPU Drop-In Pipeline for Three.js WebGL2 (`TeleionHyperrealPipeline.js`)**

This guide shows how to upgrade any stock Three.js WebGL2 scene into a cinema-grade, artifact-free photographic renderer using the self-contained ES module [`threejs_hyperrealism/TeleionHyperrealPipeline.js`](../threejs_hyperrealism/TeleionHyperrealPipeline.js) and reference showroom [`ThreeJS-Hyperrealism-Master-Renderer.html`](../ThreeJS-Hyperrealism-Master-Renderer.html).

---

## 1. Drop-In 10-Line Quickstart

Import `enhanceMaterialWithLEADRAndGabor` and `TeleionHyperrealComposer`, wrap your hero PBR materials, and call `composer.render(scene, camera)` instead of `renderer.render(scene, camera)`:

```js
import * as THREE from 'three';
import { enhanceMaterialWithLEADRAndGabor, TeleionHyperrealComposer }
  from './threejs_hyperrealism/TeleionHyperrealPipeline.js';

renderer.toneMapping = THREE.ACESFilmicToneMapping;
const composer = new TeleionHyperrealComposer(renderer, { apertureFstop: 2.0, focusDist: 5.4 });

const leadrHandle = enhanceMaterialWithLEADRAndGabor(heroMaterial, { leadrKappa: 0.65, gaborStrength: 0.42 });
composer.trackMaterial(leadrHandle);          // Enables true Stock vs Teleion split-screen compare
composer.setSize(window.innerWidth, window.innerHeight);

// Inside your requestAnimationFrame loop:
composer.render(scene, camera);
```

All material uniforms (`uLeadrKappa`, `uGaborStrength`, `uGaborFreq`, `uWorleyStrength`, `uMicroEnabled`) and post-pass parameters (`composer.setParams(...)`) update live at **60 FPS with zero shader recompilation**.

---

## 2. Why Stock Three.js Looks "CG" — And Which GPU Stage Fixes Each Artifact

| Classic CG Artifact | Root Physical / Mathematical Cause | Teleion GPU Fix | Key Parameter(s) |
| :--- | :--- | :--- | :--- |
| **Specular Fireflies & Grazing Shimmer** | Stock `lights_physical_fragment` only evaluates geometric `nonPerturbedNormal` derivatives and ignores sub-pixel normal-map & micro-relief slope variance. Glossy GGX lobes alias wildly during camera orbit/zoom. | **GPU `dFdx/dFdy` Toksvig / LEADR Normal-Variance Broadening** injected after `#include <normal_fragment_maps>`: `roughnessFactor = clamp(sqrt(r² + κ·normalVar), 0.04, 1.0)`. | `leadrKappa` (`0.50–1.00`) |
| **Procedural Texture Moiré & Distance Shimmer** | Unfiltered procedural noise or high-frequency normal maps exceed Nyquist frequency as surfaces recede from the camera. | **Analytically Band-Limited Gabor Anisotropy & Smooth Worley Micro-Pores**: attenuates harmonic energy analytically by `exp(-2·(π·freq·fwidth(uv))²)` with exact analytical UV gradients for Gabor grooves. | `gaborStrength`, `gaborFreq`, `worleyStrength`, `microEnabled` |
| **Flat "Infinite Focus" CG Depth** | Pinhole camera projection keeps foreground heroes and far background identically crisp, destroying photographic scale cues. | **Stage 1 — Physical Thin-Lens Linear HDR Disc Bokeh**: computes exact 35mm sensor Circle-of-Confusion (`CoC`) from linear depth G-Buffer and runs a 16-tap depth-guarded Vogel spiral gather in **linear FP16 HDR** so bright background fixtures form luminous bokeh discs. | `apertureFstop` (`1.4–11.0`), `focusDist`, `dofEnabled` |
| **USM Halo Ringing & Sharpened Bokeh Noise** | Classic unsharp masking overshoots edges symmetrically across RGB, producing glowing halos, chromatic fringes, and crunchy noise in blurred backgrounds. | **Stage 2 — Optics-Gated RCAS** (exact fixed AMD FSR negative-lobe YCbCr luma-only sharpening fading smoothly to `0` where `CoC > 1.8 px`) + **Stage 3 — Coherence-Gated Directional Edge Tightening** + **Stage 4 — Luma-Guided Chroma-Fringe Lock**. | `rcasSharpness` (`0.65–0.90`), `edgeTighten`, `chromaLock` |
| **Harsh Clipped Digital Highlights** | Standard 8-bit render targets clamp radiance at `1.0` before post-processing, turning intense specular reflections into flat white stickers. | **Stage 5 — 35mm Warm Linear HDR Specular Halation (`> 1.0`)**: captures scene radiance into a `THREE.HalfFloatType` linear target and blooms strictly `> 1.0` excess energy with warm crimson-amber emulsion scatter **before** tone mapping. | `halationStrength` (`0.18–0.35`), `halationThreshold` (`1.0`) |
| **Washed Shadows & Desaturated Midtones** | Linear display output or naive Reinhard compression flattens filmic contrast curves. | **Stage 6 — Narkowicz ACES Filmic ODT + Piecewise sRGB**: rich cinematic shoulder roll-off and deep shadow toe. | `exposure` (`0.95–1.30`) |
| **8-Bit Banding Across Smooth Studio Cycloramas** | Smooth low-frequency shading gradients quantize into visible contour steps on 8-bit sRGB displays. | **Stage 7 — Midtone-Weighted Spatio-Temporal R2 Blue-Noise (`STBN`) Dither**: injects high-pass R2 plastic-constant blue noise weighted by `4·Y·(1-Y)` to eliminate banding while keeping deep blacks and pure highlights spotless. | `grainStrength` (`0.004–0.009`) |
| **Flat Plastic Stock Lighting** | Low-dynamic-range (`0..1`) ambient fill lacks real directional highlight contrast. | **Procedural HDR `PMREMGenerator` Softbox Environment**: bakes unclamped linear HDR emissive softbox panels (`RGB > 4.0–9.0`) directly on the GPU — zero external `.hdr`/`.exr` files required. | 5 Studio Lighting Rig Presets |

---

## 3. Material Injection Architecture (`onBeforeCompile`)

Inside Three.js's `meshphysical` fragment shader, `#include <roughnessmap_fragment>` executes **before** `#include <normal_fragment_maps>`. Injecting LEADR too early would miss normal-map variance entirely.

`enhanceMaterialWithLEADRAndGabor` therefore:
1. Declares an independent `varying vec2 vTeleionUv;` in the vertex shader (`uv * uTeleionUvScale`), guaranteeing compatibility even on untextured materials where Three.js omits `vUv`.
2. Injects immediately **after** `#include <normal_fragment_maps>` and **before** `#include <lights_physical_fragment>`:
   - Computes exact screen-space UV footprint via `length(fwidth(vTeleionUv))`.
   - Evaluates band-limited anisotropic Gabor micro-grooves (with exact analytical UV gradient) and smooth Worley micro-pores, perturbing `normal` via tangent-free Mikkelsen surface-gradient math (`teleionPerturbNormalArb`) calibrated in world meters.
   - Evaluates `dFdx(normal)` and `dFdy(normal)` on the **final perturbed normal** and applies energy-conserving Toksvig / LEADR variance broadening directly to `roughnessFactor`.
3. Sets a deterministic `customProgramCacheKey` (`teleion-leadr-gabor-v1`) so Three.js cleanly shares compiled programs without colliding with unenhanced materials.

---

## 4. Multi-Pass WebGL2 Frame Graph (`TeleionHyperrealComposer`)

```text
Pass 1 (FP16 HDR):     Scene (with LEADR + Gabor/Worley) ──► hdrTarget (HalfFloatType, LinearSRGB)
Pass 2 (G-Buffer):     Scene (overrideMaterial)          ──► gBufferTarget (R = depth/range, GBA = worldNormal)
Pass 3 (Mode 1 only):  Scene (LEADR & Micro bypassed)    ──► stockHdrTarget (for true A/B split wipe)
Pass 4 (GLSL ES 3.00): Full-Screen 8-Stage Cinema Finishing + 6 Diagnostic Views ──► Display Canvas
```

### Diagnostic View Modes (`viewMode: 0..5`)

| Mode | Name | What It Verifies |
| :---: | :--- | :--- |
| `0` | **Full Hyperreal** | Complete 8-stage GPU finishing pipeline + LEADR + Gabor/Worley micro-surfaces. |
| `1` | **Split Compare** | Live `splitWipe` (`0.0–1.0`): Left = raw Stock Three.js ACES (LEADR/Micro/DoF/RCAS/Halation/STBN off); Right = Full Teleion Hyperreal Pipeline. |
| `2` | **LEADR Normal-Variance** | Toksvig / screen-space normal slope variance heatmap scaled by `leadrKappa` — verify high-curvature chamfers broaden roughness smoothly. |
| `3` | **Optics DoF CoC** | Physical thin-lens Circle-of-Confusion map: emerald-teal = crisp focal plane (`CoC < 1.2 px`), cobalt = near defocus, amber-crimson = far bokeh. |
| `4` | **World Normal & Depth** | Encoded world-space normals (`GBA`) with linearized depth falloff and 1-meter spatial isolines. |
| `5` | **Linear HDR Halation** | Isolated `> 1.0` linear HDR specular excess & 35mm warm scatter overlay over a dimmed reference silhouette. |

---

## 5. Geometry, Craft & Production Hygiene Checklist

To preserve photographic fidelity and pass automated cinema QA (`antipattern_gate.py --scan-code` and `sanitizer.py --strict-paths`):

- **Smooth Curved Tessellation (`NO_LOWPOLY_OR_OLD_FRACTAL`):** Use `>= 32` segments on every curved primitive (`64×64` spheres, `96`-segment lathes, `128×48` torus knots). Never enable `flatShading: true` or `wireframe: true`.
- **True HDR Lighting:** Give emissive practical lights and `PMREMGenerator` softbox panels unclamped linear RGB intensities (`4.0–9.5`) so `HalfFloatType` buffers contain genuine `> 1.0` specular energy.
- **100% Offline Portability:** Serve Three.js from local `./vendor/three.module.js` and `./vendor/OrbitControls.js` via `<script type="importmap">`, with zero external CDN URLs and zero machine-local home paths.
- **Typography & Telemetry:** Use `font-variant-numeric: tabular-nums` on every live HUD readout, `cubic-bezier(0.16, 1, 0.3, 1)` UI easing, and WCAG `>= 4.5:1` contrast over dark scrims.
- **Automated Verification:** Run the Playwright + Chromium WebGL2 test suite:

```bash
python3 tests/test_threejs_hyperrealism_master.py
```

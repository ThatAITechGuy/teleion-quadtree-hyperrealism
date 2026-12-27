# Advanced Bidirectional Ensembles, Anti-Shimmer Shaders & Anti-Artifact Playbook

> **Track 4 Technical Monograph — Teleion Adaptive Quadtree Hyperrealism Lab**
> Zero-dependency Python verification (`advanced/`), production WebGL2 / GLSL ES 3.00 shader library (`shaders/hyperreal_quadtree_toolkit.glsl`), and offline interactive studio (`Bidirectional-Ensemble-Lab.html`).

---

## 1. Architectural Thesis: Why Single-Pass Top-Down & Naive Averaging Hit a Realism Ceiling

Adaptive quadtree rendering allocates high spatial resolution only where perceptual and geometric complexity demands it — silhouettes, anisotropic brushed titanium micro-grooves, refractive Fresnel lenses, woven fabric twill, and high-frequency optical markers — while leaving smooth studio cyclorama bokeh at coarse depths.

However, deploying adaptive quadtrees inside multi-model AI/ML and physically based rendering (PBR) pipelines exposes **four fundamental failure modes** if left naive:

1. **Top-Down Flux & Seam Divergence:** Refining fine leaves independently from a frozen coarse parent breaks parent-child radiance conservation (`mean(children) != parent`) and leaves visible boundary cliffs wherever fine contact shadows or specular highlights meet coarser 2:1 neighbors.
2. **Temporal Flicker vs. Disocclusion Ghosting Dilemma:** Rebuilding quadtrees independently per frame causes stochastic flicker and mask breathing, while naive forward-only optical flow warping drags moving foreground pixels across newly revealed background crescents.
3. **Naive RGB Ensemble "Plastic Mush":** Linearly averaging heterogeneous AI experts (Diffusion + Edge SR + PBR micro-detail + Analytic Specular) in sRGB space destroys specular peaks, blurs micro-weave, and tempts engineers into unguarded RGB unsharp masks that produce dark/bright halo rings and chromatic fringing.
4. **Sub-Pixel Specular Firefly & Noise Shimmer on Zoom-Out:** High-frequency procedural detail and micro-faceted normal maps look crisp up close, yet explode into blinding aliased pixel fireflies as soon as the camera pulls back past the Nyquist footprint limit.

This playbook details the mathematical architectures, bidirectional loops, procedural anti-shimmer shaders, and automated guardrails that eliminate all four failure regimes — backed by reproducible benchmarks from this repository.

---

## 2. Learned Neural Split Policies (Gumbel-Softmax & RL Compute-Quality Routing)

While deterministic composite scoring:

$$\text{Score}(q) = w_1 S_{\text{sem}}(q) + w_2 \mathcal{L}_{\text{lap}}(q) + w_3 \kappa_{\text{depth,norm}}(q) + w_4 F_{\text{fov}}(q) - w_5 \max\bigl(0, \sigma_{\text{noise}}(q) - 0.8\,\mathcal{L}_{\text{lap}}(q)\bigr)$$

provides an interpretable, grain-resistant prior (implemented in `core/quadtree_core.py`), production neural pipelines can learn optimal split policies end-to-end under strict token/FLOP budgets using two complementary formulations:

### 2.1 Differentiable Gumbel-Softmax Split Routing

For each candidate quadtree node $q$ at depth $d < d_{\max}$, a lightweight feature encoder extracts pooled G-buffer and latent statistics $\mathbf{h}_q \in \mathbb{R}^{C}$ (depth variance, normal curvature, Laplacian energy, semantic saliency, temporal residual) and predicts binary split logits $\boldsymbol{\pi}_q = (\pi_{q,\text{stop}}, \pi_{q,\text{split}})$.

During training, discrete branching is relaxed via the **Straight-Through Gumbel-Softmax estimator**:

$$z_q = \text{softmax}\!\left(\frac{\log \boldsymbol{\pi}_q + \mathbf{g}}{\tau}\right), \qquad g_k \sim \text{Gumbel}(0, 1)$$

- **Forward pass:** Hard binary decision $\hat{z}_q = \mathbb{I}[\arg\max_k z_{q,k} = \text{split}]$ routes only split nodes to fine leaf experts.
- **Backward pass:** Gradients flow smoothly through the temperature-annealed continuous relaxation $z_q$ ($\tau: 1.5 \to 0.2$), minimizing the joint rate-distortion objective:

$$\mathcal{L}_{\text{split}} = \mathcal{L}_{\text{LPIPS+SSIM}}(\hat{I}, I_{\text{ref}}) + \lambda_{\text{budget}} \max\!\left(0, \frac{N_{\text{leaves}}}{N_{\max}} - 1\right)^2 + \lambda_{\text{seam}} \mathcal{L}_{\text{grad-border}}$$

### 2.2 Reinforcement Learning Policy Under Hard Hardware Latency Budgets

When downstream leaf experts are non-differentiable (e.g., black-box multi-step diffusion, external path-traced specular probes, or quantized TensorRT SR engines), quadtree splitting is formulated as a finite-horizon tree MDP solved with PPO / REINFORCE with baseline:

$$R(\mathcal{T}) = \alpha\,\text{PSNR}_{\text{salient}}(\mathcal{T}) + \beta\,\text{SSIM}(\mathcal{T}) - \gamma\,\frac{\text{FLOPs}(\mathcal{T})}{\text{FLOPs}_{\text{dense}}} - \delta\,\text{SeamPenalty}(\mathcal{T})$$

Crucially, **strict 2:1 neighbor balancing** (`|depth(a) - depth(b)| <= 1` across every shared edge) is enforced deterministically *after* policy rollout as a hard structural projection (`AdaptiveQuadtree._enforce_2_to_1_balance`), guaranteeing zero T-junction cracks regardless of learned policy stochasticity.

---

## 3. Multi-Expert AI/ML Ensembling: Frequency-Band + Multiplicative PBR Decomposition

### 3.1 Four Specialized Leaf Experts

Rather than asking a single monolithic network to synthesize global lighting, crisp typography, anisotropic brushed titanium, and optical glass glints simultaneously, `advanced/frequency_multiplicative_ensemble.py` routes each quadtree leaf through four specialized experts with explicit per-pixel predictive variance maps $\sigma_k^2(x, y)$:

| Expert | Domain Specialty | Low-Variance Regime (High Confidence) | Failure Mode if Used Alone |
| :--- | :--- | :--- | :--- |
| **1. Global Smooth Irradiance / Diffusion Prior** | Coherent global color harmony, softbox cyclorama falloff, macro shadow tone | Smooth bokeh & low-curvature surfaces | Blurs crisp edges & micro-weave; subtle global tint drift |
| **2. High-Contrast Edge / SR Expert** | Optical resolution wedges, crisp silhouettes, fine structural lines | High-Laplacian edges & markers | Unguarded sharpening rings (halos) & edge chroma fringing |
| **3. Band-Limited Gabor / Worley PBR Micro-Detail** | Anisotropic brushed titanium grooves, twill weave, micro-pores, local cavity AO | Medium-roughness textured/brushed surfaces | Needs global irradiance & macro specular context |
| **4. High-Curvature Analytic Specular (GGX + Fresnel)** | Optical glass glints, Fresnel rim reflections, metallic specular lobes | High curvature $\kappa$ & specular $N \cdot H$ zones | Under-lit / high variance on flat matte diffuse surfaces |

*(In full neural rendering stacks, Expert 1 generalizes to latent diffusion/flow priors, Expert 2 to SwinIR/HAT super-resolution, Expert 3 to procedural PBR / neural texture fields, and Expert 4 to analytic GGX or neural radiance/appearance MLPs.)*

### 3.2 Why Naive Linear RGB Averaging Fails

Computing $\hat{C}_{\text{naive}} = \frac{1}{K}\sum_{k=1}^{K} C_k$ mixes incompatible physical quantities (irradiance, specular spikes, edge residuals) in non-linear sRGB space. Sharp specular highlights get diluted by $1/K$, micro-grooves wash into **"plastic mush"**, and attempting to rescue sharpness with an unguarded RGB unsharp mask introduces bright/dark ringing halos and rainbow chromatic fringing.

### 3.3 Physically Grounded Frequency + Multiplicative PBR Fusion

Our ensemble replaces naive averaging with a five-stage physical fusion pipeline:

1. **Inverse-Variance Confidence Fusion (Low-Frequency Base):**
   $$C_{\text{conf}}(p) = \frac{\sum_{k=1}^{4} w_k(p)\, C_k(p)}{\sum_{k=1}^{4} w_k(p)}, \qquad w_k(p) = \frac{1}{\max(\sigma_k^2(p), \epsilon)}$$
2. **Depth/Normal-Guided Joint-Bilateral Edge-Stopping Smoother:**
   $$C_{\text{base}}(p) = \frac{1}{Z_p}\sum_{q \in \Omega_p} C_{\text{conf}}(q)\,\exp\!\left(-\frac{\|p-q\|^2}{2\sigma_s^2} - \frac{|D(p)-D(q)|^2}{2\sigma_d^2} - \frac{(1 - \mathbf{N}(p)\cdot\mathbf{N}(q))^2}{2\sigma_n^2}\right)$$
   This halts foreground titanium/glass colors from bleeding across silhouette depth discontinuities onto the dark backdrop.
3. **Multiplicative Reflectance Decomposition:**
   $$L_{\text{phys}}(p) = \text{Albedo}(p) \cdot \bigl(\text{Irradiance}_{\text{global}}(p) \cdot \text{AO}_{\text{local}}(p)\bigr) + \text{Specular}_{\text{GGX}}(p)$$
   Micro-cavity occlusion multiplies irradiance cleanly (preserving rich shadow contrast without washing blacks), while analytic GGX specular adds linearly in energy space.
4. **YCbCr / OKLab Luma-Only Micro-Detail Injection:**
   High-frequency residuals $\Delta Y_{\text{hp}}$ from high-confidence edge and PBR experts are injected **strictly into luminance ($Y$ / OKLab $L$)** while locking chromaticity $(C_b, C_r)$ or $(a, b)$ to the clean edge-stopped base — eliminating rainbow fringes.
5. **Halo-Free Neighborhood-Clamped Soft Adjustment:**
   $$Y_{\text{final}}(p) = \operatorname{clamp}\!\Bigl(Y_{\text{base}}(p) + \tau_h \tanh\!\Bigl(\frac{\Delta Y_{\text{hp}}(p)}{\tau_h}\Bigr),\; Y_{\min}^{\text{depth-3}\times\text{3}}(p),\; Y_{\max}^{\text{depth-3}\times\text{3}}(p)\Bigr)$$
   Because the target luminance cannot overshoot its local depth-consistent $3\times 3$ neighborhood envelope, dark/bright unsharp halos drop to virtually zero.

---

## 4. Band-Limited Procedural Noise & Anti-Shimmer Shaders

All procedural synthesis kernels in `shaders/hyperreal_quadtree_toolkit.glsl` obey strict cinema-craft rules (`#version 300 es`, photographic PBR micro-relief, ACES Filmic tone mapping, zero flat-shaded meshes, zero un-toned legacy fractals).

### 4.1 Analytically Band-Limited Anisotropic Gabor Noise (`gaborAnisotropicNoise`)

Sparse tangent-aligned Gaussian-windowed harmonic impulses synthesize directional brushed metal, carbon/silk weave, and hair fibers. To prevent sub-pixel moire on zoom-out, each kernel multiplies by its analytic Gaussian low-pass filter against the pixel UV footprint $f_p$:

$$A_{\text{Nyquist}}(f, f_p) = \exp\!\bigl(-2\,(\pi f\, f_p)^2\bigr)$$

As the camera retreats ($f_p \gg \frac{1}{2f}$), high-frequency Gabor oscillations decay smoothly to their exact analytic zero mean (`100.0%` far aliasing suppression in our benchmark while preserving full near detail).

### 4.2 Smooth Worley / Voronoi Micro-Facet Cellular Relief (`worleyMicroRelief`)

Using polynomial smooth-minimum blending `qtSmoothMin(a, b, k)` between cellular feature distances $F_1$ and $F_2 - F_1$, `worleyMicroRelief` generates organic skin pores, pebble leather, and metallic micro-pitting — automatically blending toward its smooth analytic mean `0.5` past Nyquist.

### 4.3 Spatio-Temporal Blue-Noise (`stbnBlueNoise` / `interleavedGradientNoiseSTBN`)

Standard white noise clumps visibly in low spatial frequencies. Combining the 2D plastic-constant **R2 quasirandom temporal offset** ($\alpha_1 = 0.7548776662$, $\alpha_2 = 0.5698402910$) with Jimenez Interleaved Gradient Noise and a spatial high-pass filter ($c - \frac{1}{4}(n+s+e+w)$) concentrates **98.62%** of 2D spectral power into high frequencies (vs. `65.30%` for white noise — a **96.02% reduction in low-frequency clumping**) while exhibiting negative temporal lag-1 autocorrelation (`-0.2130`) that cancels shimmer across consecutive frames.

### 4.4 Toksvig / LEADR Normal-Variance-to-GGX-Roughness Filtering (`toksvigLeadrRoughness`, `leadrGGXSpecular`)

When normal maps are pre-filtered (mipmapped) across a pixel footprint, averaging unit micro-normals produces a shortened mean vector $\overline{\mathbf{N}}$ with length $\|\overline{\mathbf{N}}\| < 1$. Re-normalizing blindly throws away micro-facet slope variance and creates artificial plastic highlights; point-sampling creates explosive sparkling fireflies.

Toksvig/LEADR recovers sub-pixel normal slope variance directly from $\|\overline{\mathbf{N}}\|$ and broadens the GGX roughness analytically:

$$\sigma_n^2 = \max\!\left(0,\; \frac{1 - \|\overline{\mathbf{N}}\|}{\|\overline{\mathbf{N}}\|}\right), \qquad \alpha_{\text{eff}} = \sqrt{\operatorname{clamp}\!\bigl(\alpha_{\text{base}}^2 + 2\,\sigma_n^2,\; 0.0001,\; 1.0\bigr)}$$

Across a $1\times \to 16\times$ zoom-out stress test on brushed titanium (`base_roughness = 0.12`), Toksvig/LEADR cuts multi-zoom specular firefly variance by **99.77%** and peak-to-trough shimmer by **98.43%**.

---

## 5. All Four Bidirectional Quadtree Loops

Hyperrealism requires closing the loop in space, time, geometry, and semantics.

### Loop 1: Spatial Bidirectional Multigrid V-Cycle (`Coarse -> Fine -> Coarse -> Fine`)

Implemented in `advanced/bidirectional_vcycle_and_flow.py` (`run_bidirectional_vcycle_benchmark`):

1. **Top-Down Initial Prolongation:** Leaves initialize from coarse L0 irradiance + local fine detail.
2. **Bottom-Up Restriction (`Fine -> Coarse`):** A post-order traversal aggregates exact fine-leaf radiance, fine contact-shadow AO, and specular micro-energy surplus back up to every internal parent node (`R_parent = 0.25 * sum(R_child)`).
3. **Coarse-Grid Energy Relaxation:** A damped Jacobi relaxation sweep on the coarse residual field smoothly propagates fine contact shadows and bounce energy across coarse sibling boundaries.
4. **Continuous Bilinear Prolongation (`Coarse -> Fine`):** The relaxed coarse flux correction is bilinearly prolongated back to full resolution, eliminating piecewise-constant leaf-border steps and locking parent-child energy conservation.

### Loop 2: Temporal Bidirectional Video Flow (`t-1 -> t <- t+1`) + FB-Consistency + STBN

Implemented in `advanced/bidirectional_vcycle_and_flow.py` (`run_bidirectional_temporal_flow_benchmark`):

- Computes directional optical flow pairs $(\mathbf{F}_{t \to t-1}, \mathbf{F}_{t-1 \to t})$ and $(\mathbf{F}_{t \to t+1}, \mathbf{F}_{t+1 \to t})$ across multi-plane depth parallax.
- **Forward-Backward Consistency Occlusion Mask:**
  $$\mathcal{O}_{t \to t-1}(p) = \mathbb{I}\!\Bigl[\bigl\|\mathbf{F}_{t \to t-1}(p) + \mathbf{F}_{t-1 \to t}\bigl(p + \mathbf{F}_{t \to t-1}(p)\bigr)\bigr\|_2 > \epsilon_{\text{fb}} \;\lor\; |D_{t-1}(p') - D_t(p)| > \epsilon_d\Bigr]$$
- **Key Insight:** Pixels newly disoccluded when looking backward to $t-1$ are almost always cleanly visible when looking forward to $t+1$ ($\mathcal{O}_{t \to t+1}(p) = 0$). Bidirectional fusion pulls clean, temporally consistent radiance from $t+1$ inside $t-1$ disocclusion crescents, triggering clean local quadtree refinement only where both temporal directions are occluded, and stabilizes split boundaries via bidirectional mask hysteresis (`mask_iou`: `0.8516 -> 0.9620`).

### Loop 3: Bidirectional 2D ↔ 3D Surface UV Reprojection (`bidirectionalUVConfidence`)

Implemented in `shaders/hyperreal_quadtree_toolkit.glsl`:

When neural 2D quadtree refinements are baked back into a 3D mesh's persistent UV texture atlas (for 360-degree view consistency and zero neural mask shimmer), naive back-projection smears silhouette pixels across grazing triangles. We weight every 2D→3D UV texel update by:

$$w_{\text{UV}}(\mathbf{x}) = \max(\mathbf{N}_{\text{world}} \cdot \mathbf{V}, 0)^k \cdot \exp\!\left(-\frac{(z_{\text{proj}} - z_{\text{depth}})^2}{2\sigma_z^2}\right)$$

with grazing exponent $k \ge 3.0$, strictly rejecting oblique smears and depth-occluded projections before re-rendering 3D→2D on the next camera pose.

### Loop 4: Bidirectional Generator ↔ Core-Characteristic Identity Critic

Implemented in `advanced/frequency_multiplicative_ensemble.py` (`_apply_bidirectional_identity_guard`):

Every refined quadtree leaf is audited against three core-characteristic invariants:
1. Low-frequency leaf mean RGB / chroma drift ($\|\bar{C}_{\text{leaf}} - \bar{C}_{\text{anchor}}\|_1 > \tau_c$),
2. Local structural SSIM correlation drop ($\text{SSIM}_{\text{leaf}} < \tau_s$),
3. Local neighborhood halo overshoot ($H_{\text{leaf}} > \tau_h$).

Whenever any invariant breaches tolerance, the critic automatically computes a per-leaf throttle factor $\gamma_{\text{leaf}} \in [0.25, 1.0]$ and re-anchors the leaf's chroma and low-frequency mean while retaining safe luminance micro-contrast — raising Core Identity Lock from **78.16%** (naive) to **92.84%** while boosting PSNR by **+12.50 dB**.

---

## 6. Complete Anti-Artifact Failure-Mode → Mathematical Cure Matrix

| # | Failure Mode / Visual Artifact | Root Cause | Mathematical Cure | Implementation Symbol | Measured Verification |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **T-Junction Grid Cracks & Sharpness Cliffs** | Adjacent leaves differ by $\ge 2$ quadtree depths | Strict 2:1 neighbor balancing ($\|\text{depth}(a) - \text{depth}(b)\| \le 1$) | `AdaptiveQuadtree._enforce_2_to_1_balance` | `0` 2:1 balance violations across all balanced trees |
| 2 | **Parent-Child Energy Drift & Tile Seams** | Top-down leaves refine from stale frozen parents | Bidirectional Multigrid V-Cycle: Bottom-Up Restriction + Coarse Relaxation + Bilinear Prolongation | `run_bidirectional_vcycle_benchmark` | Energy error `-94.65%` (`0.03017 -> 0.00162`); Seam ratio `4.063 -> 1.675`; PSNR `+18.39 dB` |
| 3 | **Plastic Mush & Washed Speculars** | Naive linear RGB averaging of heterogeneous experts | Inverse-variance fusion + Multiplicative PBR `Albedo * (Irradiance * AO_local) + Specular_GGX` | `_fuse_frequency_multiplicative_pbr` | HF Retention `0.7906 -> 0.8813`; PSNR `+12.50 dB` (`26.56 -> 39.06 dB`) |
| 4 | **Dark / Bright Unsharp Halo Rings** | Unguarded high-pass sharpening overshoots edge contrast | Soft `tanh` residual clamped to local depth-consistent $3\times 3$ `[min, max]` envelope | `oklabLumaHaloFreeMicroContrast` & `_fuse_frequency_multiplicative_pbr` | Halo Overshoot Index `-99.95%` (`0.014393 -> 0.000007`) |
| 5 | **Chromatic Bleeding / Rainbow Edge Fringes** | High-pass injection performed independently per R/G/B channel | YCbCr / OKLab Luma-Only ($Y$ / $L$) micro-detail injection with locked chroma | `_rgb_to_ycbcr`, `oklabLumaHaloFreeMicroContrast` | Chroma Bleed Error `-74.87%` (`0.011769 -> 0.002957`) |
| 6 | **Silhouette Depth Color Bleed** | Isotropic spatial blur blurs foreground hero onto dark background | Depth + Normal-guided Joint-Bilateral Edge-Stopping Smoother | `_joint_bilateral_edge_stop`, `jointBilateralEdgeStop` | Preserves crisp depth silhouettes while smoothing interior variance |
| 7 | **Core Color & Identity Drift** | Unbounded expert edits shift albedo/hue away from subject anchor | Bidirectional Leaf Identity Critic auto-throttling $\gamma_{\text{leaf}} \in [0.25, 1.0]$ | `_apply_bidirectional_identity_guard` | Identity Drift `-67.22%` (`0.21837 -> 0.07159`); Identity Lock `78.16% -> 92.84%` |
| 8 | **Zoom-Out Specular Firefly Shimmer** | Point-sampled micro-normals alias past Nyquist pixel footprint | Toksvig / LEADR normal-length variance $\sigma_n^2 = (1-\|\overline{\mathbf{N}}\|)/\|\overline{\mathbf{N}}\|$ mapped to $\alpha_{\text{eff}}$ | `toksvigLeadrRoughness`, `leadrGGXSpecular` | Multi-zoom (`2x–16x`) firefly variance `-99.77%`; Peak shimmer `-98.43%` |
| 9 | **Procedural Micro-Texture Moire** | Unfiltered procedural waves exceed Nyquist frequency on zoom-out | Analytic Gaussian band-limiting $\exp(-2(\pi f f_p)^2)$ on Gabor & smooth Worley | `gaborAnisotropicNoise`, `worleyMicroRelief` | Far aliasing variance `-100.0%` (`0.49284 -> 0.00000`) while preserving near detail |
| 10 | **Low-Frequency Dither Clumping & Banding** | Uniform white noise places ~35% of energy in low visible frequencies | STBN R2 temporal shift + Interleaved Gradient Noise + spatial high-pass filter | `stbnBlueNoise`, `stbn_blue_noise` | Low-freq clumping `-96.02%` (`98.62%` HF PSD vs `65.30%` white); lag-1 temporal corr `-0.213` |
| 11 | **Temporal Flicker & Disocclusion Ghosting** | Per-frame rebuild flickers; forward-only warp smears newly exposed pixels | Bidirectional `t-1 -> t <- t+1` Flow + FB-Consistency check (`||F_fwd + F_bwd|| > eps`) + Mask Hysteresis | `run_bidirectional_temporal_flow_benchmark` | Flicker `-45.71%` vs naive; Ghosting `-89.65%` & Occlusion PSNR `+16.68 dB` vs forward-only; Mask IoU `+0.1104` |
| 12 | **2D→3D UV Texture Grazing Smear** | Oblique silhouette pixels projected into 3D UV atlas stretch across texels | Grazing-angle $\cos^k\theta$ & depth-residual Gaussian rejection weight | `bidirectionalUVConfidence` | Smoothly zeros oblique ($N\cdot V \to 0$) and occluded UV writes |

---

## 7. Verified Reproducible Benchmark Summary

All numbers below are directly reproducible in pure Python stdlib (total runtime `< 1.1s`) via:

```bash
python3 -B advanced/bidirectional_vcycle_and_flow.py
python3 -B advanced/frequency_multiplicative_ensemble.py
python3 -B advanced/procedural_antishimmer_shaders.py
python3 -B -m unittest -v tests/test_advanced_bidirectional_ensemble.py
```

### 7.1 Bidirectional Multigrid V-Cycle (`96x96`, 571 2:1-balanced leaves)

| Method | Energy Conservation Error ↓ | PSNR (dB) ↑ | SSIM ↑ | Seam Ratio ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Top-Down Only | `0.030173` | `24.318` | `0.9128` | `4.0632` |
| **Bidirectional Multigrid V-Cycle** | **`0.001615` (-94.65%)** | **`42.703` (+18.39 dB)** | **`0.9967` (+0.0839)** | **`1.6754` (-2.3878)** |

### 7.2 Bidirectional Temporal Video Flow (`64x64`, 6-frame moving-camera sequence, 1,027 disocclusion pixels)

| Method | Temporal Flicker ↓ | Ghosting Error ↓ | Occlusion Recovery PSNR ↑ | Aligned Mask IoU ↑ | Sequence Mean PSNR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Per-Frame Rebuild | `0.03459` | `0.02996` | `28.664 dB` | `0.8516` | `29.346 dB` |
| Forward-Only Optical Flow Warp | `0.01944` | `0.15714` | `14.845 dB` | `0.8516` | `24.677 dB` |
| **Bidirectional FB-Flow + STBN** | **`0.01878` (-45.71%)** | **`0.01627` (-89.65%)** | **`31.528 dB` (+16.68 dB)** | **`0.9620` (+0.1104)** | **`30.424 dB`** |

### 7.3 4-Expert Frequency + Multiplicative PBR Ensemble + Identity Guard (`96x96`, 571 leaves)

| Fusion Strategy | PSNR (dB) ↑ | SSIM ↑ | HF Retention ↑ | Halo Overshoot ↓ | Chroma Bleed ↓ | Identity Drift ↓ (Lock %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Linear RGB Mean | `26.561` | `0.9501` | `0.7906` | `0.014393` | `0.011769` | `0.21837` (`78.16%`) |
| Frequency + Multiplicative PBR | `34.125` | `0.9659` | `0.8723` | `0.000401` | `0.005190` | `0.13371` (`86.63%`) |
| **Full Ensemble + Identity Guard** | **`39.059` (+12.50)** | **`0.9749`** | **`0.8813`** | **`0.000007` (-99.95%)** | **`0.002957` (-74.87%)** | **`0.07159` (`92.84%`)** |

### 7.4 Procedural Anti-Shimmer Shader Verification (`shaders/hyperreal_quadtree_toolkit.glsl`)

| Benchmark | Baseline | Anti-Shimmer Method | Measured Improvement |
| :--- | :---: | :---: | :---: |
| GLSL ES 3.00 Static Audit | — | 11/11 symbols, ACES Filmic, 0 balance errors | **PASS** (`379` lines) |
| Toksvig/LEADR Specular Zoom (`2x–16x`) | Var `321.178` / Shimmer `204.24` | Var **`0.734`** / Shimmer **`3.21`** | **-99.77%** firefly var / **-98.43%** shimmer |
| STBN Blue-Noise 2D PSD (`32x32`) | White: `34.70%` low / `65.30%` high | STBN: **`1.38%` low / `98.62%` high** | **-96.02%** low-freq clumping (temp corr `-0.213`) |
| Band-Limited Gabor / Worley | Far alias var `0.49284` | Far alias var **`0.00000`** (near `0.40311`) | **-100.0%** far aliasing suppression |

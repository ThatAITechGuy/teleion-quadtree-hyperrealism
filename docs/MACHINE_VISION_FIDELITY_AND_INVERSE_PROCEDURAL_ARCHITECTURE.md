# Machine-Vision Fidelity Critics, Differentiable Inverse-PBR & Cross-Asset Procedural Transfer Architecture

> **Engineering Monograph & Reproducible Verification Handbook (Track F)**
> **Engines:** `vision_fidelity/inverse_texture_and_wear_critic.py` · `vision_fidelity/multiview_silhouette_and_pbr_reconstructor.py`
> **Empirical Benchmarks:** `benchmarks/vision_fidelity_critic_results.json` · `benchmarks/multiview_inverse_pbr_results.json` · `benchmarks/aerospace_fleet_fidelity_audit.json`
> **Visual Proof Plate:** `media/images/12_multiview_silhouette_and_inverse_ggx_audit.png` (`1024x512`, ACES Filmic ODT, pure Python stdlib)
> **Dependencies:** Zero third-party packages (`~1.0–1.4 s` end-to-end pure Python 3.10+ stdlib execution) · **Portability:** Zero hardcoded local paths · **Craft Compliance:** Strict `NO_LOWPOLY_OR_OLD_FRACTAL`

---

## 1. Executive Architecture: Closed-Loop Analysis-by-Synthesis

Procedural 3D asset generation, neural rendering, and adaptive quadtree/octree synthesis routinely fail real-world visual inspection for a structural reason: **forward-only generation has no quantitative measurement loop coupling rendered imagery back to physical geometry, microfacet BRDF parameters, and aerodynamic weathering fields.**

A single scalar metric is never sufficient:
- Pure **pixelwise MSE / PSNR** catastrophically penalizes valid sub-pixel phase shifts in brushed titanium grooves or rivet grids while rewarding blurry, over-smoothed surfaces.
- Pure **3D bounding boxes (`Box3`)** verify macro length/wingspan/height (`0.062%` fleet mean error in WebGL2) but cannot detect a missing B-2A `33 deg` W-sawtooth trailing edge, an un-canted SR-71A vertical tail, or a missing F-35A EOTS chin prism.
- Pure **CLIP / VLM text similarity** catches semantic category errors ("looks like a jet") but is blind to `0.5%` wingspan drift, incorrect metallic-vs-dielectric Fresnel response, or physically impossible exhaust soot placement.

The Teleion Vision-Fidelity Architecture resolves this by coupling **seven orthogonal machine-vision critics** into a single **Transactional Closed-Loop Analysis-by-Synthesis Engine** with **Atomic Rollback Guards**:

```mermaid
flowchart LR
    REF["Reference Inputs (3-View Blueprints, Multi-Light Captures, Macro-to-Micro Plates)"] --> M1
    REF --> M2
    REF --> M3

    subgraph CRITICS["Orthogonal Machine-Vision Critic Suite"]
        M1["1. Multi-View Silhouette Critic (Top/Side/Front IoU, Dice F1, Exact EDT Chamfer)"]
        M2["2. Perceptual & Spectral Critic (DISTS, SWD, Structure Tensor J, 2D FFT, 1/f^beta)"]
        M3["3. Differentiable Inverse-GGX Critic (Anisotropic GGX + Analytic Grad + Adam/BFGS)"]
        M4["4. Physics-Coupled 3D Octant Wear Regressor (AO, Curvature, Airflow, Thermal, Rain)"]
        M5["5. Semantic Region Critic (SAM2 Parts, DINOv2 Dense Match, CLIP/VLM Guard)"]
    end

    M1 --> GATE["Transactional Atomic Rollback & Pareto Gate"]
    M2 --> GATE
    M3 --> GATE
    M4 --> GATE
    M5 --> GATE

    GATE -- "Accept & Commit" --> ZOOM["Zoom-Triggered 1x->64x Adaptive Quadtree / 3D Octree Refiner + GPU LEADR"]
    GATE -- "Revert Regression" --> STATE["Last Valid Geometric & PBR Checkpoint"]
    ZOOM --> RENDER["ACES Filmic HDR + Multi-View Renderer"]
    RENDER --> CRITICS
```

### Summary of Verified Quantitative Results

| Subsystem & Benchmark File | Key Metric | Baseline / Pass 1 | Converged / Pass 3 | Target Gate | Status |
| :--- | :--- | ---: | ---: | :---: | :---: |
| **Module 1: 3-View Silhouette Critic** (`multiview_inverse_pbr_results.json`) | Fleet Mean 3-View IoU (6 configs) | `0.6825` | **`0.9816`** | `>= 0.965` | **PASS** |
| **Module 1: Bidirectional Edge Chamfer** (`multiview_inverse_pbr_results.json`) | Mean Contour Chamfer (`px` / `m`) | `1.3718 px` (`0.3562 m`) | **`0.0533 px`** (**`0.0138 m`**) | `>= 85%` reduction | **PASS (`-96.11%`)** |
| **Module 2: Differentiable Inverse-GGX** (`multiview_inverse_pbr_results.json`) | 5-Material Mean Parameter MAE | Naive uniform guess | **`0.130%`** (max `0.537%`) | `<= 2.0%` | **PASS** |
| **Module 2: Differentiable Inverse-GGX** (`multiview_inverse_pbr_results.json`) | Mean ACES sRGB Re-Render PSNR | `13.82 dB` | **`74.38 dB`** (min `54.85 dB`) | `>= 42.0 dB` | **PASS** |
| **Module 2: Analytic Gradient Accuracy** (`multiview_inverse_pbr_results.json`) | Analytic vs Central-FD Rel Error | — | **`3.15e-09`** | `< 1e-5` | **PASS** |
| **Module 3: Cross-Asset Octant Wear** (`multiview_inverse_pbr_results.json`) | Physics Correlation `r` (1,024 octants) | `0.0931` (UV-copy) | **`0.9985`** (min `0.9984`) | `>= 0.98` | **PASS** |
| **Inverse-Procedural Texture Fit** (`vision_fidelity_critic_results.json`) | Shift-Invariant DISTS Distance | `0.5867` | **`0.0084`** (`-98.56%`) | `> 70%` reduction | **PASS** |
| **Structure-Tensor Orientation Fit** (`vision_fidelity_critic_results.json`) | Dominant Groove Angle / Freq Err | `27.00 deg` / `2.50 cyc` | **`0.38 deg`** / **`0.00 cyc`** | `< 6.0 deg` | **PASS** |
| **SR-71A 4-Factor Wear Regression** (`vision_fidelity_critic_results.json`) | Explained Variance `R^2` / RMSE Red. | `0.21088` uniform RMSE | **`R^2 = 0.9928`** (`-91.50%`) | `R^2 > 0.96` | **PASS** |
| **Live WebGL2 Fleet Box3 Audit** (`aerospace_fleet_fidelity_audit.json`) | Fleet Mean / Max Dimensional Error | `6.84%` / `9.42%` | **`0.062%`** / **`0.683%`** | `<= 2.5%` / `3.5%` | **PASS** |

---

## 2. Pillar 1: Multi-View Orthographic Silhouette IoU & Bidirectional Edge Chamfer Critics

### 2.1 Why Orthographic 3-View Contour Critics Outperform Bounding-Box Audits

A 3D asset's bounding box (`Box3`) constrains only 6 extremal planes (`x_min, x_max, y_min, y_max, z_min, z_max`). A rectangular prism of size `21.03 x 52.43 x 5.18 m` passes a `0.00%` dimensional Box3 audit for the Northrop Grumman B-2A Spirit while failing visual recognition completely.

Projecting both the USAF/NASA engineering blueprint and the candidate 3D mesh into **three isotropic 1:1 SI-metric orthographic views** — **Top Planform (`XZ`)**, **Side Elevation (`ZY`)**, and **Front Cross-Section (`XY`)** — enforces global shape fidelity across every silhouette edge, sweep angle, chine curve, vertical stabilizer cant, inlet bump, and variable-sweep kinematic state.

For each orthographic view $v \in \{\text{top}, \text{side}, \text{front}\}$ rasterized onto an $N \times N$ grid ($N = 96$) with known isotropic scale $s_v$ ($\text{meters}/\text{pixel}$):

1. **Volumetric Area Overlap — IoU and Dice F1:**
   $$\operatorname{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad \operatorname{Dice}(A, B) = \frac{2 |A \cap B|}{|A| + |B|}$$
   IoU penalizes missing bulk regions (e.g., missing lateral chines or blunted noses) linearly with area, while Dice F1 provides smooth sensitivity on thin high-aspect structures such as the B-2A front elevation (`H/W = 0.099`) or SR-71A delta wing profile.

2. **Exact $O(WH)$ Euclidean Distance Transform & Bidirectional Edge Chamfer Distance:**
   Thin protrusions (J58 conical shock spikes, F-35A EOTS chin prism pod, F-14D ventral strakes, canted tail tips) occupy `< 2%` of silhouette area yet dominate human silhouette recognition. We extract 4-connected perimeter edge sets $E_{\text{ref}}, E_{\text{cand}}$ and compute exact 2D Euclidean Distance Transforms $\operatorname{DT}_{E}(x, y)$ in strictly linear $O(WH)$ time via the **Felzenszwalb-Huttenlocher 1D parabolic lower envelope** (separable across rows, then columns):
   $$d_{\text{CD}}^{\text{px}}(E_{\text{ref}}, E_{\text{cand}}) = \frac{1}{2}\left(\frac{1}{|E_{\text{cand}}|}\sum_{p \in E_{\text{cand}}} \operatorname{DT}_{E_{\text{ref}}}(p) + \frac{1}{|E_{\text{ref}}|}\sum_{q \in E_{\text{ref}}} \operatorname{DT}_{E_{\text{cand}}}(q)\right)$$
   $$d_{\text{CD}}^{\text{m}} = s_v \cdot d_{\text{CD}}^{\text{px}}, \qquad \operatorname{HD}_{95}^{\text{m}} = s_v \cdot Q_{0.95}\!\big(\{\operatorname{DT}_{E_{\text{ref}}}(p)\}_{p \in E_{\text{cand}}} \cup \{\operatorname{DT}_{E_{\text{cand}}}(q)\}_{q \in E_{\text{ref}}}\big)$$
   Evaluating **both** forward ($E_{\text{cand}} \to E_{\text{ref}}$) and backward ($E_{\text{ref}} \to E_{\text{cand}}$) distances guarantees that neither hallucinated protrusions nor omitted blueprint features can hide from the critic.

### 2.2 Verified Fleet Progression Across All 6 Aircraft Configurations

Exact measurements from `benchmarks/multiview_inverse_pbr_results.json` (`96x96` isotropic metric orthographic masks across `SR-71A`, `F-22A`, `F-35A`, `B-2A`, and `F-14D` in both `20 deg` unswept and `68 deg` supersonic-swept configurations):

| Aircraft Config | Target L x W x H (m) | Pass 1 IoU | Pass 2 IoU | **Pass 3 IoU** | Pass 3 Dice F1 | Pass 1 Chamfer | Pass 2 Chamfer | **Pass 3 Chamfer** | Chamfer Red. (px / m) | Monotonic |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **SR-71A Blackbird** | `32.74 x 16.94 x 5.64` | `0.6879` | `0.8971` | **`0.9858`** | `0.9928` | `1.0221 px` (`0.3562 m`) | `0.2347 px` (`0.0813 m`) | **`0.0216 px`** (`0.0069 m`) | **`-97.89%`** / `-98.06%` | PASS |
| **F-22A Raptor** | `18.92 x 13.56 x 5.08` | `0.6766` | `0.8450` | **`0.9701`** | `0.9846` | `1.8292 px` (`0.3818 m`) | `0.4115 px` (`0.0828 m`) | **`0.0690 px`** (`0.0140 m`) | **`-96.23%`** / `-96.33%` | PASS |
| **F-35A Lightning II** | `15.67 x 10.67 x 4.38` | `0.6515` | `0.8857` | **`0.9753`** | `0.9875` | `1.8608 px` (`0.3160 m`) | `0.3446 px` (`0.0574 m`) | **`0.0789 px`** (`0.0138 m`) | **`-95.76%`** / `-95.63%` | PASS |
| **B-2A Spirit** | `21.03 x 52.43 x 5.18` | `0.8036` | `0.9488` | **`0.9892`** | `0.9946` | `0.9657 px` (`0.5271 m`) | `0.2613 px` (`0.1473 m`) | **`0.0469 px`** (`0.0256 m`) | **`-95.14%`** / `-95.14%` | PASS |
| **F-14D Unswept (`20 deg`)** | `19.10 x 19.55 x 4.88` | `0.6348` | `0.9185` | **`0.9845`** | `0.9922` | `1.1774 px` (`0.2741 m`) | `0.2466 px` (`0.0577 m`) | **`0.0603 px`** (`0.0141 m`) | **`-94.88%`** / `-94.86%` | PASS |
| **F-14D Swept (`68 deg`)** | `19.10 x 11.65 x 4.88` | `0.6406` | `0.8911` | **`0.9850`** | `0.9924` | `1.3754 px` (`0.2819 m`) | `0.3120 px` (`0.0637 m`) | **`0.0429 px`** (`0.0087 m`) | **`-96.88%`** / `-96.91%` | PASS |
| **Fleet Mean (6 Configs)** | **1:1 SI Metric** | **`0.6825`** | **`0.8977`** | **`0.9816`** | **`0.9907`** | **`1.3718 px` (`0.3562 m`)** | **`0.3018 px` (`0.0817 m`)** | **`0.0533 px` (`0.0138 m`)** | **`-96.11%` / `-96.13%`** | **6/6 PASS** |

**Key Diagnostic Insights Observed in the Proof Plate (`media/images/12_multiview_silhouette_and_inverse_ggx_audit.png`):**
- On **B-2A Spirit**, Pass 1 misses the `33 deg` radar-aligned W-sawtooth trailing edge, yielding a `1.303 m` Top-view Chamfer error (`3.168 m` HD95) even though overall width/length look plausible; Pass 3 reduces Top-view Chamfer by **`95.5%`** to `0.0589 m`.
- On **F-22A** and **SR-71A**, un-canted Pass 1 vertical stabilizers destroy Front-view IoU (`0.5319` and `0.5545`); sculpting the exact `28 deg` outward and `15 deg` inward cants lifts Front-view IoU to `0.9302` and `0.9695` respectively.
- On **F-14D**, verifying **both** `20 deg` (`19.55 m`) and `68 deg` (`11.65 m`) sweep states guarantees the outboard wing-glove pivot kinematics (`x_pivot = 3.21 m`, movable panel `L_w = 6.99 m`) stay locked across the entire Mach flight envelope.

---

## 3. Pillar 2: Perceptual Texture & Appearance Metrics

When optimizing micro-surface materials (corrugated titanium, satin RAM paint, woven carbon, cast alloy), exact spatial alignment with a reference photograph is neither possible nor desirable: two patches cropped from the same aircraft skin differ by arbitrary sub-pixel translation and phase.

### 3.1 Taxonomy of Perceptual Appearance Losses

| Metric | Mathematical Core | Shift Invariant? | Best Role in Closed-Loop Critic | Failure Mode if Used Alone |
| :--- | :--- | :---: | :--- | :--- |
| **DISTS** (Ding et al.) | Separates SSIM-like global **structure** correlations $s_i$ from spatial-mean/variance **texture** statistics $l_i$ across multi-scale feature maps | **Yes** (texture branch) | Primary loss for procedural shader & texture-parameter fitting | Does not enforce global silhouette layout |
| **LPIPS** (Zhang et al.) | Weighted $L_2$ distance over normalized deep VGG/AlexNet conv activations | Partial (local receptive field) | Paired image-to-image / neural renderer supervision | Penalizes valid stochastic noise/grain phase shifts |
| **Sliced Wasserstein Texture Loss (SWD)** (Heitz et al.) | Optimal-transport 1D Wasserstein distance over random unit projections $\mathbf{u}_k \in \mathbb{S}^{C-1}$ of multi-scale feature distributions: $\frac{1}{K}\sum_k \|\operatorname{sort}(\mathbf{u}_k^\top F_A) - \operatorname{sort}(\mathbf{u}_k^\top F_B)\|_2^2$ | **Strictly Yes** | Gold-standard differentiable texture synthesis & procedural noise distribution matching | Higher variance when feature channel dimension $C$ is large without enough projections |
| **Gram Matrix Loss** (Gatys et al.) | Frobenius distance $\|G^l(I) - G^l(I^*)\|_F^2$ where $G^l_{ij} = \frac{1}{HW}\sum_{x,y} F^l_{i}(x,y) F^l_{j}(x,y)$ | **Yes** | Fast second-order cross-channel correlation matching | Blind to non-Gaussian heavy tails & skewed highlight distributions (which SWD captures) |
| **CIE $\Delta E_{2000}$** | Non-Euclidean perceptual color difference in $L^* a^* b^*$ with lightness, chroma, hue rotation, and gray-axis corrections | Pointwise / histogram | Calibrating military FS-595 / RAM paint albedo fidelity & white-balance drift (`DeltaE < 2.0` JND) | Ignores spatial texture frequency and microfacet roughness |

### 3.2 Empirical Verification: Shift-Invariant DISTS Recovery (`vision_fidelity_critic_results.json`)

In `vision_fidelity/inverse_texture_and_wear_critic.py`, a corrugated titanium reference patch (`gabor_freq = 6.0`, `gabor_angle = 32.0 deg = 0.5585 rad`, `gabor_amp = 0.44`, `worley_amp = 0.14`, `base_roughness = 0.28`) is evaluated under a deliberate **`0.37` cycle phase shift** that breaks pixelwise MSE completely. Using our separated Structure + Texture DISTS-style functional initialized via direct spectral analysis and refined by closed-loop coordinate descent:

- **Initial DISTS Distance:** `0.5867`
- **Final DISTS Distance:** **`0.0084`** (**`98.56%`** error reduction!)
- **Separated Final Components:** Structure distance = **`0.0061`**, Texture distance = **`0.0104`**
- **Monotonic Convergence Trace (11 checkpoints):** `0.5867 -> 0.0827 -> 0.0584 -> 0.0384 -> 0.0350 -> 0.0216 -> 0.0212 -> 0.0085 -> 0.0085 -> 0.0084 -> 0.0084`
- **Notice the Jump from Step 0 to Step 1 (`0.5867 -> 0.0827`, `-85.9%` in one shot!):** That single-step leap comes directly from **Pillar 3 (Structure Tensor + Radial DFT Initialization)**, eliminating local-minimum traps in oscillatory frequency space.

---

## 4. Pillar 3: Frequency & Orientation Analysis

Oscillatory procedural parameters (corrugation pitch, brushed metal scratch orientation, textile weave count) produce highly non-convex, multi-modal pixel losses. Direct spectral estimation in the frequency and gradient domains makes parameter recovery nearly closed-form:

### 4.1 The 2D Structure Tensor $J = \nabla I \nabla I^\top$

For a luminance or normal-slope patch $I(x, y)$ with central spatial derivatives $(g_x, g_y) = \nabla I$, the integrated window structure tensor is:

$$J = \sum_{x, y} w(x, y) \begin{bmatrix} g_x^2 & g_x g_y \\ g_x g_y & g_y^2 \end{bmatrix} = \begin{bmatrix} J_{xx} & J_{xy} \\ J_{xy} & J_{yy} \end{bmatrix}$$

Its closed-form eigenvalues $\lambda_{1,2} = \frac{1}{2}\left((J_{xx} + J_{yy}) \pm \sqrt{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2}\right)$ directly yield two shift-invariant physical descriptors:

1. **Dominant Groove / Weave Orientation Angle** (modulo $\pi$):
   $$\theta_{\text{dom}} = \frac{1}{2}\operatorname{atan2}(2 J_{xy},\, J_{xx} - J_{yy}) \in [0, \pi)$$
2. **Anisotropy Coherence** (separating directional brushed metal / corrugation from isotropic Worley pitting or bead-blasted matte paint):
   $$C_{\text{aniso}} = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2 + \epsilon} \in [0, 1]$$

### 4.2 2D FFT Azimuthal & Radial Spectra + $1/f^\beta$ Spectral Slope

- **Directional Radial DFT Peak Extraction:** Projecting centered patch luminance along the Structure-Tensor dominant axis $\mathbf{u}_\theta = (\cos\theta_{\text{dom}}, \sin\theta_{\text{dom}})$ isolates the primary spatial frequency $f^*$ directly from $| \hat{I}(f\,\mathbf{u}_\theta) |$, invariant to arbitrary translation phase $\phi$.
  - *Verified accuracy (`vision_fidelity_critic_results.json`):* **`0.38 deg`** recovered orientation error (`0.5518 rad` vs true `0.5585 rad`) and **`0.00 cycles`** peak frequency error (`6.00` vs true `6.00`).
- **Azimuthal Power Spectrum $P(\phi)$:** Integrating 2D FFT power in angular wedges distinguishes single-axis brushing (1 peak at $\theta$), orthogonal carbon-fiber twill (2 peaks separated by `90 deg`), and isotropic micro-pitting (flat $P(\phi)$).
- **Power-Law $1/f^\beta$ Spectral Slope:** Natural weathering, rock, skin, and eroded metal exhibit predictable log-log power decay $\log P(f) \approx c - \beta \log f$ ($\beta \in [1.2, 2.2]$ for natural multi-scale erosion; $\beta \approx 0$ indicates unphysical white sensor noise; $\beta > 3.0$ indicates over-smoothed CG plastic). In Module 3 (`multiview_inverse_pbr_results.json`), SR-71A wear exhibits a physically grounded $\beta = 1.528$, preserved within `0.184` mean $\Delta\beta$ across transferred F-22A (`1.509`), F-35A (`1.605`), F-14D (`1.353`), and B-2A (`1.064`) airframes.

---

## 5. Pillar 4: Zoom-Triggered Adaptive Quadtree & 3D Octant Refinement (`1x -> 64x`)

Uniform high-resolution synthesis across an entire 4K viewport or dense 3D voxel grid wastes `68%–88%` of compute on sky backdrops and smooth interiors while starving close-up inspection zones. Our unified multi-scale architecture triggers refinement **strictly on demand** as camera zoom or critic error crosses threshold:

| Zoom Scale | Physical Footprint (Aircraft) | Dominant Features Synthesized | Active Critic Gate | Anti-Aliasing & Seam Guard |
| :---: | :--- | :--- | :--- | :--- |
| **`1x` (Macro)** | `10–50 m` | Whole-airframe silhouette, wing sweep, tail cant, fuselage chines | 3-View IoU (`>= 0.965`) + Chamfer (`<= 0.03 m`) | Strict `2:1` balanced quadtree / octree; `>= 48` radial segments |
| **`4x` (Meso)** | `1–4 m` | Panel seams, RAM sawtooth tape, caret intakes, DSI bumps, EOTS pod | Local DISTS + SAM2 part-mask boundary alignment | Parent-residual luminance clamping ($\gamma \in [0.85, 0.95]$) |
| **`16x` (Micro)** | `0.1–0.5 m` | Beta-titanium corrugation ribs, flush rivets, leading-edge chipping | Structure Tensor $\theta$ (`< 1 deg`), radial FFT peak, Inverse-GGX | MultiDiffusion Hann-window overlap + GPU `dFdx/dFdy` LEADR |
| **`64x` (Ultra-Micro)** | `5–40 mm` | Brushed alloy micro-scratches, Worley micro-pitting, anodized grain | Sliced Wasserstein (SWD) + $1/f^\beta$ slope + micro-roughness | Toksvig / LEADR variance-to-roughness mapping + mip apron |

### 5.1 Two Non-Negotiable Mathematical Invariants Across `1x -> 64x` Zoom

1. **Strict `2:1` Neighbor Balancing:** Adjacent quadtree leaves or 3D octants never differ by more than one subdivision level ($|\operatorname{depth}(a) - \operatorname{depth}(b)| \le 1$), eliminating T-junction cracks and sharpness cliffs during camera zoom transitions.
2. **GPU `dFdx/dFdy` Toksvig / LEADR Specular Anti-Aliasing:** As high-frequency micro-normal detail (`16x`–`64x`) recedes to macro (`1x`) camera distance, raw normal maps shimmer into sub-pixel specular fireflies (`0.148` variance in Pass 1 of `aerospace_fleet_fidelity_audit.json`). Converting screen-space normal derivative variance directly into effective GGX roughness:
   $$\sigma_{\text{eff}} = \sqrt{\sigma_0^2 + \kappa \cdot \min\!\left(1.0,\; \left\|\frac{\partial \mathbf{n}}{\partial x}\right\|^2 + \left\|\frac{\partial \mathbf{n}}{\partial y}\right\|^2\right)}, \qquad \kappa = 0.68$$
   slashes specular firefly variance by **`92.6%`** (`0.148 -> 0.011`) while preserving crisp close-up `64x` micro-specular glints!

---

## 6. Pillar 5: Differentiable Inverse-GGX PBR & SVBRDF Optimization

### 6.1 Exact Analytical Cook-Torrance Anisotropic GGX Forward Model

In `vision_fidelity/multiview_silhouette_and_pbr_reconstructor.py` (Module 2), we parameterize each material by $\theta = (a_r, a_g, a_b, \rho, m) \in (0, 1)^5$ with microfacet roughness $\alpha = \rho^2$ and directional surface grain anisotropy ratio $s_a \ge 1.0$ ($\alpha_t = \alpha s_a$, $\alpha_b = \alpha / s_a$, preserving $\alpha_t \alpha_b = \alpha^2$):

1. **Anisotropic GGX Normal Distribution Function (Burley / Heitz):**
   With $u_h = (\mathbf{h}\cdot\mathbf{t})^2 / s_a^2 + (\mathbf{h}\cdot\mathbf{b})^2 s_a^2$ and $B = u_h + \alpha^2 (\mathbf{n}\cdot\mathbf{h})^2$:
   $$D_{\text{aniso}}(\mathbf{h}) = \frac{\alpha^2}{\pi B^2}, \qquad \frac{\partial D_{\text{aniso}}}{\partial \alpha} = \frac{2\alpha\left(u_h - \alpha^2 (\mathbf{n}\cdot\mathbf{h})^2\right)}{\pi B^3}$$
   Notice that when $s_a = 1$, $u_h = 1 - (\mathbf{n}\cdot\mathbf{h})^2$, collapsing identically to isotropic GGX.

2. **Smith-Schlick Geometry Shadowing-Masking:**
   $$k = \frac{(\rho + 1)^2}{8}, \qquad G_1(x) = \frac{x}{x(1 - k) + k}, \qquad G(\mathbf{l}, \mathbf{v}) = G_1(\mathbf{n}\cdot\mathbf{l})\, G_1(\mathbf{n}\cdot\mathbf{v})$$

3. **Metallic/Dielectric Fresnel-Schlick & Energy Conservation:**
   $$\mathbf{F}_0 = 0.04(1 - m)\mathbf{1} + m\mathbf{a}, \qquad \mathbf{F}(\mathbf{v}, \mathbf{h}) = \mathbf{F}_0 + (\mathbf{1} - \mathbf{F}_0)(1 - \mathbf{v}\cdot\mathbf{h})^5$$
   $$\mathbf{f}_r(\mathbf{l}, \mathbf{v}) = (1 - \mathbf{F})(1 - m)\frac{\mathbf{a}}{\pi} + \frac{D_{\text{aniso}}(\mathbf{h})\, G(\mathbf{l}, \mathbf{v})\, \mathbf{F}(\mathbf{v}, \mathbf{h})}{4(\mathbf{n}\cdot\mathbf{l})(\mathbf{n}\cdot\mathbf{v})}$$

4. **Hybrid Log-Compressed + Linear Photometric Loss:**
   Glossy metals (`roughness = 0.09` Gold ITO Canopy) produce specular highlights `> 10x` brighter than dark stealth coatings (`albedo = 0.14` SR-71A Titanium). Pure linear $L_2$ lets specular peaks drown out dark diffuse/Fresnel-tint gradients. Using $\phi(L) = \ln(1 + 4 L)$:
   $$\mathcal{L}(\theta) = \frac{1}{3 N}\sum_{i, c}\left[\frac{1}{2}\big(\phi(L_{i,c}) - \phi(L^*_{i,c})\big)^2 + 0.075\,\big(L_{i,c} - L^*_{i,c}\big)^2\right]$$
   balances dynamic range across 3 orders of magnitude while keeping exact closed-form derivatives $\nabla_\theta \mathcal{L}$ (verified against central finite differences across all 5 aerospace materials to **`3.15e-09` max relative error**!).

### 6.2 Resolving the Dark-Matte Albedo/Metallic Valley: Adam + 5D BFGS Polish

A critical numerical lesson surfaced during engineering verification: on dark matte-satin dielectrics (`Carbon-Ceramic Exhaust Nozzle`: `albedo = (0.16, 0.15, 0.14)`, `roughness = 0.58`, `metallic = 0.24`), first-order Adam converges rapidly into the global basin in ~100 iterations (`loss ~ 1.6e-5`), but slows along a narrow curved ravine trading off slightly darker diffuse albedo against slightly higher metallic reflectance (`2.27%` MAE under pure Adam).

Chaining **120 iterations of logit-bounded Adam** (global basin capture) with **24 iterations of exact 5D BFGS quasi-Newton polish** (inverse-Hessian curvature preconditioner with Armijo backtracking line search) cuts **both** runtime (from `5.73 s` down to `0.598 s`) and parameter error (`Carbon Nozzle` MAE drops `23x`, from `2.273%` to **`0.050%`**!).

### 6.3 Verified Inverse-GGX Recovery Across All 5 Aerospace PBR Materials

Exact results from `benchmarks/multiview_inverse_pbr_results.json` (8 calibrated studio lights x 30 sphere normals under ISO-200 sensor noise `sigma = 0.0045`, initialized from uniform neutral dielectric `(0.50, 0.50, 0.50, rough=0.55, metal=0.10)`):

| Aerospace PBR Material | Ground Truth `(Alb R, G, B / Rgh / Mtl)` | Recovered `(Alb R, G, B / Rgh / Mtl)` | Param MAE | Max Param Err | Init PSNR | **Final GT PSNR** | Noisy Obs PSNR | Grad Rel Err |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SR-71A Corrugated Beta-Titanium** | `(0.14, 0.16, 0.22 / 0.34 / 0.82)` | `(0.1400, 0.1599, 0.2202 / 0.3399 / 0.8188)` | **`0.036%`** | `0.123%` | `9.85 dB` | **`73.52 dB`** | `39.11 dB` | `1.47e-10` |
| **F-22A Two-Tone Metallic RAM Camo** | `(0.48, 0.51, 0.56 / 0.28 / 0.62)` | `(0.4799, 0.5099, 0.5600 / 0.2800 / 0.6195)` | **`0.015%`** | `0.051%` | `19.07 dB` | **`82.04 dB`** | `43.69 dB` | `2.06e-09` |
| **F-35A Have Glass V Composite** | `(0.24, 0.26, 0.29 / 0.46 / 0.38)` | `(0.2400, 0.2600, 0.2900 / 0.4600 / 0.3796)` | **`0.013%`** | `0.044%` | `14.57 dB` | **`86.18 dB`** | `41.58 dB` | `3.15e-09` |
| **Gold ITO Iridescent Stealth Canopy** | `(0.86, 0.68, 0.24 / 0.09 / 0.92)` | `(0.8750, 0.6777, 0.2392 / 0.0901 / 0.9114)` | **`0.537%`** | `1.503%` | `14.33 dB` | **`54.85 dB`** | `42.45 dB` | `8.39e-10` |
| **Carbon-Ceramic Exhaust Nozzle** | `(0.16, 0.15, 0.14 / 0.58 / 0.24)` | `(0.1601, 0.1502, 0.1402 / 0.5801 / 0.2419)` | **`0.050%`** | `0.188%` | `11.27 dB` | **`75.33 dB`** | `39.95 dB` | `1.86e-09` |
| **5-Material Fleet Mean** | **All from `(0.50, 0.50, 0.50 / 0.55 / 0.10)`** | **Exact ACES Filmic GGX match** | **`0.130%`** | **`0.537%` max MAE** | **`13.82 dB`** | **`74.38 dB`** | **`41.36 dB`** | **`3.15e-09`** |

### 6.4 Production Scaling to Spatially Varying SVBRDFs (Photometric Stereo, MatFormer, ControlMat)

To extend single-material inverse GGX to full 4K spatially varying `albedo(u, v), normal(u, v), roughness(u, v), metallic(u, v)` maps:
1. **Multi-Light Photometric Stereo:** Under $K \ge 4$ calibrated point/directional lights, solving per-pixel surface normals $\mathbf{n}(u,v)$ first decouples mesoscale normal relief (rivets, panel lips, titanium corrugations) from microfacet roughness $\rho(u,v)$.
2. **Neural SVBRDF Priors (ControlMat / MatFormer / MatFuse):** For single-image or flash-only field photos where multi-light capture is unavailable, generative diffusion/transformer SVBRDF priors predict a high-resolution initial `(albedo, normal, roughness, metallic)` estimate, which our **differentiable analytical GGX + BFGS optimizer** then calibrates strictly against observed photometric measurements so generated PBR maps obey physical energy conservation under arbitrary novel HDRI lighting.

---

## 7. Pillar 6: Physics-Coupled 3D Octant Wear Regression & Cross-Asset Transfer

### 7.1 Why 2D UV-Space Wear Copying Fails Across Distinct 3D Assets

Conventional game/VFX pipelines paint weathering maps in 2D UV texture space. Transferring an SR-71A Mach-3 weathering texture onto an F-22A, F-35A, B-2A, or F-14D via UV coordinates fails catastrophically (measured Pearson correlation **`r = 0.0931`** mean, and **`r = -0.3347`** inverted on B-2A!) because exhaust heat zones, wing leading edges, lateral chines, and intake lips occupy completely unrelated UV islands across different airframes.

Instead, we model wear in **intrinsic 3D octant physical feature space**:

$$W(\mathbf{o}) = w_{\text{ao}}\,\operatorname{AO}(\mathbf{o}) + w_{\text{curv}}\,\kappa_+(\mathbf{o}) + w_{\text{flow}}\,\tau_{\text{flow}}(\mathbf{o}) + w_{\text{heat}}\,T_{\text{Mach}}(\mathbf{o}) + w_{\text{rain}}\,E_{\text{rain}}(\mathbf{o})$$

where each 3D surface octant $\mathbf{o}$ computes:
- **$\operatorname{AO}(\mathbf{o})$:** Local hemispherical ambient occlusion (crevice grime, oil seepage, panel-seam dirt trapping).
- **$\kappa_+(\mathbf{o})$:** Positive convex mean curvature (leading-edge paint chipping, chine abrasion, access-hatch wear).
- **$\tau_{\text{flow}}(\mathbf{o})$:** Aerodynamic boundary-layer shear along local tangent-projected streamlines $\mathbf{v}_{\text{stream}}(\mathbf{o}) \in T_{\mathbf{o}}\mathcal{M}$ (hydraulic streaking, riveted airflow trails).
- **$T_{\text{Mach}}(\mathbf{o})$:** Aerodynamic stagnation temperature + engine nacelle/exhaust thermal bluing and carbon scorching.
- **$E_{\text{rain}}(\mathbf{o})$:** High-speed rain/particulate stagnation impact factor proportional to $\kappa_+ \cdot \max(0, \mathbf{n}\cdot\mathbf{v}_{\text{rel}})^2$.

Fitting $\hat{\mathbf{w}}$ via closed-form regularized Ridge regression $\hat{\mathbf{w}} = (X^\top X + \lambda I)^{-1} X^\top \mathbf{y}$ recovers a **geometry-agnostic physical wear law** that transfers seamlessly to ANY novel curved 3D octant manifold!

### 7.2 Empirical Verification: Single-Asset Fit vs Cross-Asset 1,024-Octant Transfer

1. **4-Factor Single-Asset SR-71A Fit (`benchmarks/vision_fidelity_critic_results.json`, `256` octants):**
   - True Weights `(AO, Curv, Flow, Heat)`: `[0.42, 0.34, 0.28, 0.52]`
   - Fitted Weights: `[0.4192, 0.3390, 0.2900, 0.4592]`
   - Explained Variance: **`R^2 = 0.9928`** | RMSE: **`0.01793`** vs uniform baseline `0.21088` (**`-91.50%`** error reduction!)

2. **5-Factor Cross-Asset Transfer (`benchmarks/multiview_inverse_pbr_results.json`, SR-71A -> `1,024` Novel Curved Octants across 4 Unseen Airframes):**
   - SR-71A Source Fit (`256` octants): True `[0.36, 0.28, 0.22, 0.44, 0.24]` -> Fitted `[0.3614, 0.2792, 0.2189, 0.4417, 0.2385]` (`r = 0.9989`, $\beta_{\text{PSD}} = 1.528$).

| Novel Target Airframe | Novel 3D Octants | **Octant Transfer `r`** | **Octant Transfer `R^2`** | Naive 2D UV-Copy `r` | Transfer RMSE | UV-Copy RMSE | **RMSE Red. vs UV** | Tangent Align Err | Transferred $\beta_{\text{PSD}}$ | Gate (`r >= 0.98`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **F-22A Raptor** | `256` | **`0.9984`** | `0.9969` | `0.1510` | `0.01067` | `0.25995` | **`-95.90%`** | `0.488 deg` | `1.509` | **PASS** |
| **F-35A Lightning II** | `256` | **`0.9984`** | `0.9969` | `0.3829` | `0.01056` | `0.22160` | **`-95.23%`** | `0.388 deg` | `1.605` | **PASS** |
| **B-2A Spirit** | `256` | **`0.9988`** | `0.9976` | `-0.3347` | `0.01063` | `0.34688` | **`-96.94%`** | `0.381 deg` | `1.064` | **PASS** |
| **F-14D Super Tomcat** | `256` | **`0.9985`** | `0.9970` | `0.1732` | `0.01066` | `0.25945` | **`-95.89%`** | `0.615 deg` | `1.353` | **PASS** |
| **Cross-Asset Mean** | **`1,024` total** | **`0.9985`** | **`0.9971`** | **`0.0931`** | **`0.01063`** | **`0.27197`** | **`-95.99%`** | **`0.468 deg`** | **`Delta = 0.184`** | **4/4 PASS** |

---

## 8. Pillar 7: Semantic Region Critics (SAM2 / DINOv2 / CLIP / VLM) & Atomic Rollback Guards

Low-level geometric and photometric critics cannot determine whether a gold metallic surface was accidentally painted onto the fuselage instead of the canopy, or whether an intake lip looks structurally plausible under novel angles. A production machine-vision architecture layers **four semantic critics** directly atop the metric critics above:

1. **SAM2 Part-Level Region Masking (`M_k`):** Segments rendered views and reference photos into aligned functional parts (`radome`, `canopy`, `intake_lip`, `chined_fuselage`, `wing_leading_edge`, `vertical_tail`, `exhaust_nozzle`). Every perceptual, spectral, and Inverse-GGX loss is evaluated **inside its exact part mask** so canopy glass reflections never contaminate RAM paint roughness estimates (`0.000` cross-region leak, matching our OKLab region-transform invariant).
2. **DINOv2 Dense Patch Correspondence:** Extracts self-supervised dense ViT patch tokens robust to lighting and viewpoint changes, verifying structural correspondence between 3D render views and real archival aircraft photography without requiring pixel-aligned pairs.
3. **CLIP / SigLIP Directional Delta Critic:** Measures directional alignment in joint vision-language embedding space ($\Delta \mathbf{e}_{\text{img}} \cdot \Delta \mathbf{e}_{\text{text}}$) for fine-grained material/weathering attributes ("matte charcoal composite", "Mach-3 scorched titanium exhaust").
4. **Structured VLM Critique Agent:** Outputs strict schema-validated JSON defect tickets (`{part, defect_type, severity, suggested_parameter_delta}`) routed directly to procedural parameters rather than uncontrolled pixel overwriting.

### 8.1 Transactional Closed-Loop Atomic Rollback Protocol

Every automated refinement iteration $t \to t + 1$ executes inside a **non-regression transaction**:

```text
CHECKPOINT S_t = (mesh_params, pbr_params, wear_weights, octree_state)
PROPOSE    S_cand = Refine(S_t, worst_critic_residual)
EVALUATE   metrics(S_cand):
             1. Silhouette:  IoU_3view >= max(0.965, IoU_t - 0.001)  AND  Chamfer_m <= Chamfer_t
             2. Texture:     DISTS <= DISTS_t + 0.002                AND  AngleErr <= 1.5 deg
             3. PBR GGX:     ParamMAE <= 2.0%                        AND  PSNR >= 42.0 dB
             4. Wear Field:  PhysicsCorr_r >= 0.98                   AND  PartLeak == 0.0
             5. Craft Gate:  NO_LOWPOLY_OR_OLD_FRACTAL == PASS       AND  ACES_LEADR == ENABLED
IF ALL HARD GATES PASS AND composite_loss(S_cand) < composite_loss(S_t):
    COMMIT S_{t+1} = S_cand
ELSE:
    ATOMIC ROLLBACK S_{t+1} = S_t
    LOG rejected delta + shrinking step radius (trust-region decay)
```

This guarantees **strictly monotonic convergence** across geometric passes, PBR iterations, and zoom octaves — making it mathematically impossible for a downstream texture, weathering, or VLM-guided pass to silently corrupt an already-verified USAF/NASA silhouette or calibrated microfacet BRDF.

---

## 9. Reproducibility & Verification Commands

Run the full pure-Python Track F engine (`~1.0–1.4 s`, zero third-party installs), unit test suite, and creative antipattern gate from the repository root:

```bash
# 1. Regenerate benchmarks/multiview_inverse_pbr_results.json and the 1024x512 proof plate
python3 -B vision_fidelity/multiview_silhouette_and_pbr_reconstructor.py

# 2. Run the complete Track F unittest verification suite
python3 -B -m unittest -v tests/test_multiview_inverse_pbr.py

# 3. Also run the companion DISTS + 4-factor wear critic suite
python3 -B -m unittest -v tests/test_vision_fidelity_critic.py
```

All outputs are deterministic, portable across machines, and strictly verified against `antipattern_gate.py --scan-code` (`0 BLOCK / 0 WARN`).

# 3D Contour-Vector Octrees, Specialist Micro-Model Fleets, Adaptive FiLM+LoRA HyperNetworks & Closed-Loop Agentic Rendering

> **Scope:** Deep mathematical specification, system architecture, and exact pure-Python benchmark verification for Track 5 of the Teleion Adaptive Quadtree Hyperrealism Lab (`octree_agentic/`, `Octree-Contour-Agentic-Studio.html`, `benchmarks/octree_agentic_results.json`).

---

## 1. Executive Summary & Measured Track 5 Benchmarks

Every figure below was measured directly by the zero-dependency pure-Python stdlib suite (`octree_agentic/agentic_critic_refiner_loop.py`) and recorded in `benchmarks/octree_agentic_results.json` (total combined suite runtime: **`3,293.39 ms`**).

### 1.1 3D Sparse SDF Octree vs Contour-Vector-Guided Hermite QEF Octree (`64³ = 262,144` Virtual Voxels)

| Representation | Total Leaves | Surface Leaves | Voxel Compression vs `64³` | Leaf Savings vs Isotropic | Mean Crease SDF Error | Crease Error Reduction | Smooth Normal Fidelity | 3D 2:1 Valid (Violations) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Uniform `64³` Grid | `262,144` | `262,144` | `0.000%` | — | — | — | — | N/A |
| Standard Isotropic Sparse Octree | `23,185` | `8,270` | `91.156%` | `0.00%` | `0.003122` | `0.00%` | `0.001°` | `True (0)` |
| **Contour-Vector Hermite QEF Octree** | **`11,789`** | **`4,828`** | **`95.503%`** | **`49.15%`** | **`0.001553`** | **`50.25%`** | **`0.400°`** | **`True (0)`** |

- **Extracted Oriented Hermite Contour Vectors:** `3,894` (across `608` sharp dihedral crease leaves on the machined titanium equatorial chamfer/bevel groove and the `90°` calibration plinth edges/corners).
- **Pure-Python Build Runtime:** `303.08 ms` (Contour-Vector QEF) vs `379.58 ms` (Isotropic Sparse); full dual-octree benchmark including exhaustive 6-face 2:1 verification: `810.31 ms`.

### 1.2 Neural Leaf Shading: Monolithic MLP vs 5-Specialist Fleet vs Adaptive FiLM + LoRA HyperNet (`64×64` Studio Plate, `190` Leaves)

| Architecture | Active Params / Leaf | FLOPs / Pixel | Train + Render Time | PSNR (dB) | Gain vs Monolithic | SSIM | Crease HF Retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coarse `L0` Bilinear Base (`8×8` grid) | `0` | `12` | — | `21.759` | — | `0.6534` | — |
| **(A) Monolithic Uniform MLP (`12→10→3`)** | `163` | `310` | `196.66 ms` | `24.341` | `0.000 dB` | `0.7949` | `0.5191` |
| **(B) 5-Specialist Micro-Model Fleet (`5 × 12→8→3`)** | **`131`** | **`252`** | `247.26 ms` | `25.220` | `+0.880 dB` | `0.8036` | `0.5890` |
| **(C) Adaptive FiLM + Low-Rank LoRA HyperNet** | `183` | `434` | `980.07 ms` | **`25.536`** | **`+1.195 dB`** | **`0.8190`** | **`0.6525`** |

### 1.3 4-Agent Closed-Loop Autonomous Critic-Refiner Orchestrator (Passes `0 → 1 → 2 → 3`)

| Pass | Leaves (2:1 Valid) | PSNR (dB) | SSIM | HF Retention | Seam Ratio (`≤1.15`) | Halo Index (`≤0.005`) | Identity Lock (`≥90%`) | Bokeh Excess | Critic Rollbacks | QA Gate Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Pass 0** | `184` (`True`) | `25.068` | `0.8043` | `0.4627` | `1.4460` | `0.009617` | `84.99%` | `0.023271` | `0` | `NEEDS_REFINEMENT` |
| **Pass 1** | `226` (`True`) | `30.418` | `0.9429` | `0.7157` | `1.0734` | `0.001635` | `93.17%` | `0.007965` | `32` | `PASS` |
| **Pass 2** | `256` (`True`) | `34.309` | `0.9782` | `0.8704` | `0.8346` | `0.001443` | `96.59%` | `0.007178` | `31` | `PASS` |
| **Pass 3** | **`295` (`True`)** | **`37.520`** | **`0.9918`** | **`0.9485`** | **`0.7476`** | **`0.001081`** | **`98.62%`** | **`0.005049`** | **`32` (`95` tot)** | **`PASS`** |

- **Monotonic PSNR Gain:** `+12.452 dB` (`25.068 → 37.520 dB`, strictly monotonic across all 4 passes).
- **Monotonic SSIM Gain:** `+0.1875` (`0.8043 → 0.9918`, exceeding the `0.96` photographic cinema threshold).
- **Automatic Critic Rollbacks (`95` total):** `85` bokeh hallucination regressions, `5` halo overshoot regressions, and `5` boundary seam regressions caught and atomically reverted before corrupting pixel state.

---

## 2. Analytical 3D SDF Assembly & Sparse SDF Octree Theory

### 2.1 Analytical 1-Lipschitz Studio SDF (`StudioSDFScene`)

Inside the canonical cube $[-1, 1]^3$ (discretized up to depth $D_{\max} = 6$, i.e. $2^6 = 64$ voxels per axis, $64^3 = 262{,}144$ virtual voxels, finest cell width $\Delta x = 2 / 64 = 0.03125$), `octree_agentic/contour_vector_octree.py` defines a three-body PBR studio scene with exact analytical distances, unit surface normals, and Weingarten principal curvatures $(\kappa_1, \kappa_2)$:

1. **Brushed Titanium Sphere with Machined Equatorial Chamfer/Bevel Groove:**
   Centered at $c_1 = (-0.34, 0.08, 0.0)$ with radius $R_1 = 0.36$. Let $q = p - c_1$ and $r_{xz} = \sqrt{q_x^2 + q_z^2}$. The outer sphere is $d_{\text{sph},1}(p) = \|q\|_2 - R_1$. A crisp $45^\circ$ equatorial V-chamfer channel with cylindrical floor depth $\delta_g = 0.044$ and lip half-width $h_g = 0.056$ is defined by three exact unit-gradient half-spaces:
   $$g_1 = \frac{q_y + (R_1 - r_{xz}) - h_g}{\sqrt{2}}, \quad g_2 = \frac{-q_y + (R_1 - r_{xz}) - h_g}{\sqrt{2}}, \quad g_3 = (R_1 - \delta_g) - r_{xz}$$
   $$d_{\text{groove}}(p) = \max(g_1, g_2, g_3), \qquad d_{\text{Ti}}(p) = \max\big(d_{\text{sph},1}(p),\, -d_{\text{groove}}(p)\big)$$
   Because every branch satisfies $\|\nabla g_k\|_2 = 1$ and pointwise $\max$/negation preserves the Lipschitz constant $\le 1$, $d_{\text{Ti}}$ is strictly conservative 1-Lipschitz while creating four genuine $C^0$ machined circular bevel creases (upper/lower $45^\circ$ lips and inner floor corners).

2. **Optical Refractive Glass Sphere:**
   Centered at $c_2 = (0.42, 0.02, 0.12)$ with radius $R_2 = 0.25$:
   $$d_{\text{glass}}(p) = \|p - c_2\|_2 - R_2, \qquad \kappa_1 = \kappa_2 = \frac{1}{R_2} = 4.0$$

3. **Sharp-Edged Calibration Plinth:**
   Centered at $c_3 = (0.0, -0.44, 0.0)$ with half-extents $b_3 = (0.74, 0.14, 0.50)$. Setting $w = |p - c_3| - b_3$:
   $$d_{\text{plinth}}(p) = \|\max(w, 0)\|_2 + \min(\max(w_x, w_y, w_z), 0)$$
   Exact flat faces ($\kappa_1 = \kappa_2 = 0$) meet at 12 exact $90^\circ$ dihedral edges and 8 three-plane corners.

The unified scene SDF is $d(p) = \min(d_{\text{Ti}}(p), d_{\text{glass}}(p), d_{\text{plinth}}(p))$.

### 2.2 Conservative Lipschitz-1 Empty-Space Skipping

For any octree cell centered at $c$ with half-size $h$, the Euclidean distance from $c$ to any point $p$ inside the cell satisfies $\|p - c\|_2 \le \sqrt{3}\,h$. By the 1-Lipschitz property of an exact SDF ($|d(p) - d(c)| \le \|p - c\|_2$):
$$|d(c)| > \sqrt{3}\,h \implies \forall p \in [c - h, c + h]^3,\; \operatorname{sign}(d(p)) = \operatorname{sign}(d(c)) \neq 0$$
Thus any cell with $|d(c)| > \sqrt{3}\,h$ is guaranteed free of zero-crossings and is pruned immediately without visiting its 8 children.

### 2.3 Single-Pass $O(N)$ Strict 3D 2:1 Neighbor Balancing Theorem

In 3D octree meshing and neural volume caching, adjacent leaves whose depths differ by $\ge 2$ create T-junction cracks and multi-scale shading seams. `octree_agentic/contour_vector_octree.py` enforces **strict 6-face 2:1 balance** ($|d(A) - d(B)| \le 1$ across every shared face) in a single bottom-up pass:

- **Invariant:** Let leaf $B$ reside at integer coordinates $(g_x, g_y, g_z)$ at depth $d \ge 2$, with parent $P = (\lfloor g_x/2 \rfloor, \lfloor g_y/2 \rfloor, \lfloor g_z/2 \rfloor)$ at depth $d - 1$. Three faces of $B$ touch siblings inside $P$ (depth diff $0$); the remaining three *outer* faces touch face-adjacent neighbors of $P$ at depth $d - 1$ along offsets $\Delta_x = +1$ if $g_x$ is odd else $-1$ (and symmetrically for $y, z$).
- **Algorithm:** Iterating depth $d = D_{\max}, D_{\max}-1, \dots, 2$, for every existing node at depth $d$, inspect its 3 parent-outer neighbor keys at depth $d - 1$ in the hash table `nodes_by_key[(d-1, nx, ny, nz)]`. If any in-bounds neighbor does not yet exist, descend from the root splitting leaves along the bit path until depth $d - 1$ exists. Newly spawned depth-$(d-1)$ nodes are automatically checked on the next loop iteration.
- **Verification:** An independent exhaustive verifier (`verify_3d_2_to_1_balance()`) descends from root across all 6 face-adjacent neighbor centers of every leaf and confirms **`0` balance violations** on both the Isotropic and Contour-Vector octrees.

---

## 3. Contour-Vector-Guided Hermite Dual Contouring (3×3 Tikhonov QEF)

Standard Marching Cubes and isotropic cell-midpoint octrees place dual vertices at the centroid $\bar{p} = \frac{1}{m}\sum_{i=1}^m p_i$ of edge zero-crossings. On a sharp $90^\circ$ plinth edge or a $45^\circ$ machined bevel lip, $\bar{p}$ cuts *inside* the dihedral wedge, chamfering crisp silhouettes into soft beveled fillets.

### 3.1 Oriented Hermite Contour Vector Extraction

For every surface cell whose 8 corners exhibit a sign change, each sign-changing cube edge $(c_a, c_b)$ undergoes 6 bisection iterations ($< h / 64$ zero-surface accuracy), yielding an exact Hermite pair $(p_i, n_i)$ where $n_i = \nabla d(p_i)$. From the pair of maximally divergent normals $(n_a, n_b)$ inside the cell ($\min_{i,j} n_i \cdot n_j$), we extract the oriented crease tangent vector:
$$t_{\text{crease}} = \frac{n_a \times n_b}{\|n_a \times n_b\|_2}$$
and detect true dihedral creases whenever $\min_{i,j}(n_i \cdot n_j) < \cos(16^\circ) \approx 0.961$.

### 3.2 Closed-Form 3×3 Tikhonov-Regularized QEF Solver

To recover the exact sharp feature point $v^*$ inside leaf bounds $[c - h, c + h]^3$, we minimize the Tikhonov-regularized Quadric Error Function anchored at the Hermite mass point $\bar{p} = \frac{1}{m}\sum_{i=1}^m p_i$:
$$E(v) = \sum_{i=1}^m \big(n_i^\top (v - p_i)\big)^2 + \lambda \|v - \bar{p}\|_2^2, \qquad \lambda = 2 \times 10^{-4}$$
Substituting the displacement $x = v - \bar{p}$ and setting $\nabla_x E = 0$ yields the strictly symmetric positive-definite (SPD) $3 \times 3$ linear system:
$$\underbrace{\left(\sum_{i=1}^m n_i n_i^\top + \lambda I_3\right)}_{A \succ 0} x = \underbrace{\sum_{i=1}^m n_i \big(n_i^\top (p_i - \bar{p})\big)}_{b}$$
Because $\lambda > 0$, every eigenvalue of $A$ satisfies $\sigma_k(A) \ge \lambda$, guaranteeing $\det(A) \ge \lambda^3 > 0$ even on planar faces (rank-1 $n n^\top$) or straight crease edges (rank-2 $n_a n_a^\top + n_b n_b^\top$), where Tikhonov regularization naturally picks the minimum-norm displacement closest to $\bar{p}$ along unconstrained nullspace directions. `solve_qef_3x3_tikhonov()` solves $A x = b$ analytically via $3\times 3$ symmetric cofactors in ~25 flops and clamps $v^* = \bar{p} + x$ to the leaf cell box.

### 3.3 Adaptive Depth Allocation

- **Flat plinth faces** ($\kappa < 0.25$, $\min n_i \cdot n_j > 0.998$, $|d(v^*)| < 1.5\times 10^{-3}$): halt at **Depth 4** (zero accuracy loss, massive leaf savings).
- **Smooth spherical caps**: halt at **Depth 5** (`0.400°` mean normal fidelity).
- **Sharp creases, machined titanium bevel lips, and high-curvature grazing silhouettes**: push all the way to **Depth 6** (`64³` virtual resolution).

Result: **`49.15%` fewer total leaves** than Isotropic Sparse Octree (`11,789` vs `23,185`), **`95.503%` voxel compression** vs `64³`, and **`50.25%` lower crease surface error** (`0.001553` vs `0.003122`).

---

## 4. Specialist Micro-Model Fleets vs Adaptive FiLM + Low-Rank LoRA HyperNetworks

### 4.1 Why Monolithic MLPs Suffer Gradient Tug-of-War

A single small neural shader $f_\theta(x_p)$ mapping inference-safe G-buffer & coarse-base features $x_p \in \mathbb{R}^{12}$ (normalized screen/local leaf coordinates, unit surface normal, Fresnel factor $(1-n_z)^2$, depth, and coarse $L_0$ RGB) to residual RGB detail $\Delta \hat{I}(p)$ must simultaneously learn:
- Anisotropic brushed titanium GGX specular reflections,
- Dielectric Fresnel chromatic refraction and sharp specular glints on optical glass,
- High-frequency twill micro-weave shading,
- Crisp optical silhouette/resolution-wedge transitions, and
- Zero-residual noise suppression in far out-of-focus bokeh.

Under a tight active budget (`163` params/leaf), a monolithic MLP compromises across incompatible BRDF manifolds (`24.341 dB`, `0.5191` crease HF retention).

### 4.2 5-Specialist Domain-Routed Micro-Model Fleet

Routing each quadtree leaf strictly from its G-buffer and contour-curvature signature to one of five tiny specialist networks (`12 → 8 → 3`, only **`131` active params/leaf**, **`252` FLOPs/px** — `19.6%` smaller per leaf than the Monolithic baseline!) eliminates cross-material gradient interference:

| Specialist Micro-Model | Routed Leaves | Physical Regime |
|---|---:|---|
| `SilhouetteContourNet` | `90` | High depth/normal curvature boundaries, bevel lips & optical MTF bars |
| `PBRMetalMicroNet` | `17` | Anisotropic brushed titanium sphere (`d < 0.36`, metallic normal micro-relief) |
| `OpticalGlassMicroNet` | `8` | Refractive Fresnel glass sphere (`d < 0.31`, smooth specular glints) |
| `WovenReliefMicroNet` | `8` | Foreground carbon-silk twill weave (`0.43 ≤ d ≤ 0.505`) |
| `BokehOpticsMicroNet` | `67` | Far cyclorama backdrop (`d > 0.66`, low saliency, anti-grain suppression) |

Result: **`+0.880 dB`** PSNR gain (`25.220 dB`) and **`+0.0699`** crease HF retention (`0.5890`) while using **fewer active parameters and fewer FLOPs per pixel** than Monolithic MLP.

### 4.3 Adaptive Weights & Bias Networks: FiLM + Low-Rank LoRA HyperNetwork & Modulated SIRENs

Discrete routing still imposes hard boundaries between 5 fixed buckets and cannot continuously adapt *within* a material as curvature, grazing angle, or circle-of-confusion shifts. In `AdaptiveFiLMLoRAHyperNet`, every quadtree leaf $q$ computes a compact 6-dimensional physical context vector:
$$c_q = \big[\,\text{contour\_strength},\; \text{curvature},\; \text{depth},\; \text{saliency},\; n_z,\; \text{blur\_coc}\,\big]^\top \in [0, 1]^6$$
A tiny 2-layer HyperNetwork $H_\psi(c_q)$ synthesizes **leaf-specific effective weights, biases, and FiLM affine parameters ONCE per leaf $q$** (amortized across the ~`21.6` pixels inside each leaf):
$$W_{\text{eff}}(q) = W_0 + U_1 \operatorname{diag}\!\big(s_1(c_q)\big) V_1^\top, \qquad b_{\text{eff}}(q) = b_0 + \Delta b_1(c_q)$$
$$h'(p) = \gamma(c_q) \odot \tanh\!\big(W_{\text{eff}}(q)\, x_p + b_{\text{eff}}(q)\big) + \beta(c_q)$$
$$W_{\text{out,eff}}(q) = W_{\text{out},0} + U_2 \operatorname{diag}\!\big(s_2(c_q)\big) V_2^\top, \qquad \Delta\hat{I}(p) = W_{\text{out,eff}}(q)\, h'(p) + b_{\text{out},0} + \Delta b_2(c_q)$$

**Connection to Modulated SIRENs:** Replacing $\tanh(\cdot)$ with sinusoidal phase-modulated activations $\gamma(c_q) \odot \sin(\omega_0(W_{\text{eff}}(q) x_p + b_{\text{eff}}(q)) + \phi(c_q))$ yields a **Modulated SIREN HyperNetwork** with the exact same leaf-amortized low-rank weight synthesis and analytic per-leaf backpropagation graph!

**Emergent Optical Specialization (Measured Trained Telemetry):**
Without any manual rule forcing bokeh attenuation, pure end-to-end analytical backpropagation learned physically meaningful FiLM & LoRA modulation across regimes:

| Leaf Regime | Mean FiLM Scale $\gamma(c_q)$ | Mean FiLM Shift $|\beta(c_q)|$ | Mean LoRA $\|\Delta W(c_q)\|_F$ | Learned Physical Behavior |
|---|---:|---:|---:|---|
| `SilhouetteContourNet` | `0.9310` | `0.0244` | **`0.5854`** | Peak low-rank weight adaptation on crisp contour transitions |
| `WovenReliefMicroNet` | `0.9848` | `0.0262` | `0.4705` | High-frequency twill weave normal-to-shading basis shift |
| `OpticalGlassMicroNet` | **`0.9980`** | `0.0240` | `0.2532` | Preserves full specular/Fresnel dynamic range |
| `PBRMetalMicroNet` | `0.9867` | `0.0213` | `0.2505` | Anisotropic GGX metallic highlight synthesis |
| `BokehOpticsMicroNet` | **`0.8238`** | `0.0237` | `0.2657` | Automatically damps hidden gain in far bokeh to avoid grain amplification |

Result: **`25.536 dB`** (**`+1.195 dB`** over Monolithic, **`+0.316 dB`** over 5-Specialist Fleet), **`0.8190`** SSIM, and **`0.6525`** crease HF retention — top score across all three quality axes!

---

## 5. Closed-Loop 4-Agent Autonomous Critic-Refiner Rendering System

Single-pass neural renderers cannot self-diagnose tile seams, unsharp edge halos, bokeh grain hallucination, or hero identity drift. `octree_agentic/agentic_critic_refiner_loop.py` orchestrates four specialized autonomous agents in a strictly guarded feedback loop across passes `0 → 1 → 2 → 3`:

```mermaid
flowchart LR
    P0["Pass 0 Baseline\n(Quadtree + HyperNet)"] --> S["1. Scout & Contour Agent\n(Hotspots, Seams, Halos, Bokeh)"]
    S --> P["2. Planner & Budget Agent\n(Leaf Cap, FiLM Gain, MTF Cap)"]
    P --> R["3. Refiner & Executor Agent\n(2:1 Splits, Online FiLM, Clamp)"]
    R --> C{"4. Perceptual QA Critic\n(Per-Leaf Guard + Full Gates)"}
    C -->|"Regression Detected"| RB["Atomic Leaf Rollback\n(Restore Previous Pixels)"]
    RB --> C
    C -->|"Pass < 3 / NEEDS_REFINEMENT"| S
    C -->|"Pass 3 Certified PASS"| OUT["Certified Output +\nbenchmarks/octree_agentic_results.json"]
```

### 5.1 Agent Responsibilities & Strict QA Gates

1. **Scout & Contour Agent (`ScoutContourAgent`):** Scans every quadtree leaf against G-buffer curvature, local $3\times 3$ reference luminance envelopes, boundary gradient ratios, and far-depth bokeh Laplacian energy, ranking leaves by perceptual urgency.
2. **Planner & Budget Agent (`PlannerBudgetAgent`):** Enforces a hard leaf ceiling (`420` leaves), schedules recursive splits strictly on salient/contour leaves (`depth < 5`, never wasted on far bokeh), assigns per-leaf FiLM gain/bias modulation, and sets an **Optics MTF Cap** (`0.14` in far bokeh leaves vs `1.0` on in-focus contours).
3. **Refiner & Executor Agent (`RefinerExecutorAgent`):**
   - Executes budgeted splits followed immediately by strict 2:1 balance enforcement (`0` violations guaranteed),
   - Performs fast online FiLM micro-adaptation on Scout hotspot leaves,
   - Applies halo-free local envelope clamping, cross-boundary 2:1 continuity polishing (eliminating inter-leaf FiLM jumps), and parent-residual luminance clamping on far-bokeh tiles,
   - Submits every modified leaf as a **tentative candidate patch** to the Perceptual QA Critic.
4. **Perceptual QA Critic Agent (`PerceptualQACriticAgent`):**
   - **Per-Leaf Atomic Regression Guard:** Compares local `(MSE, halo_overshoot, bokeh_hf, boundary_seam)` before and after every tentative leaf edit. If any artifact metric regresses, the leaf is **atomically rolled back** and recorded in `rollback_events`.
   - **Full-Frame Certification Gates:**
     - `seam_ratio <= 1.15` (measured Pass 3: **`0.7476`**)
     - `halo_index <= 0.005` (measured Pass 3: **`0.001081`**)
     - `identity_lock_pct >= 90.0` (measured Pass 3: **`98.62%`**)
     - `valid_2_to_1 == True` (measured Pass 3: **`True`**, `0` violations)

---

## 6. Interactive Offline WebGL2 Studio & Verification

`Octree-Contour-Agentic-Studio.html` brings all four Track 5 pillars into a 100% offline, zero-CDN Three.js WebGL2 studio (`./vendor/three.module.js`, `THREE.ACESFilmicToneMapping`, smooth 96-segment machined-groove titanium `LatheGeometry`, 64×64 Fresnel refractive optical glass sphere, satin calibration plinth, zero low-poly facets, zero wireframes):

1. **Mode 01 — 3D Sparse SDF Octree:** Live physical translucent instanced octree shells with depth/pruning/contour-focus controls.
2. **Mode 02 — Contour-Vector QEF Guidance:** Smooth glowing Hermite contour tangent tubes wrapping machined titanium bevel lips, glass silhouettes, and plinth edges, plus QEF-snapped anchor spheres and normal pins.
3. **Mode 03 — Micro-Model + FiLM HyperNet:** 5-specialist 3D domain indicators + live responsive `γ(c_q)`, `|β(c_q)|`, and `‖ΔW_LoRA‖_F` modulation meters.
4. **Mode 04 — Agentic Critic-Refiner Loop:** Interactive **Step Agent Pass**, **Auto-Converge 4 Passes**, **Reset Loop**, and **Export JSON Trace** with live Scout/Planner/Refiner/Critic decision log and QA gate indicators.

### Reproducing Benchmarks & Tests

```bash
python3 -B octree_agentic/contour_vector_octree.py
python3 -B octree_agentic/micromodel_hypernet_film.py
python3 -B octree_agentic/agentic_critic_refiner_loop.py
python3 -B -m unittest -v tests/test_octree_contour_agentic.py
```

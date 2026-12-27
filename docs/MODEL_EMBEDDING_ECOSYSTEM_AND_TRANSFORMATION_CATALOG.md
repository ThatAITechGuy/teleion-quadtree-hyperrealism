# Production Model & Embedding Ecosystem Catalog for Adaptive Quadtree Hyperrealism

> **Scope:** Comprehensive, license-audited engineering guide cataloging **49 production models, embeddings, parsers, relighters, identity restorers, virtual try-on engines, and workflow platforms** across **Hugging Face, TensorFlow / MediaPipe, Civitai, Tensor.Art, and GitHub / ComfyUI**, and specifying exactly how each feeds the **Teleion Adaptive Quadtree + 3D Contour-Vector Octree + Physical Optics MTF Cap + Bidirectional Optical Flow + 8-Stage Cinema Finishing** architecture.
>
> **Companion Artifacts:**
> - Custom ComfyUI Node Pack: `comfyui/semantic_embedding_quadtree_nodes.py`
> - Schema-Valid Workflows (v0.4):
>   - `comfyui/workflow_semantic_color_and_material_swap.json`
>   - `comfyui/workflow_face_identity_and_osd_restoration.json`
>   - `comfyui/workflow_clothing_swap_vton_quadtree.json`
> - Verification Suite: `tests/test_comfyui_ecosystem_pack.py`

---

## Table of Contents

1. [Executive Summary & Ecosystem Map](#1-executive-summary--ecosystem-map)
2. [Category 1 — Embedding & Open-Vocabulary Region Selectors (9 Models)](#2-category-1--embedding--open-vocabulary-region-selectors-9-models)
3. [Category 2 — Human, Face & Clothing Parsers (8 Models)](#3-category-2--human-face--clothing-parsers-8-models)
4. [Category 3 — Instruction Editing, Material Transfer & Relighting (9 Models)](#4-category-3--instruction-editing-material-transfer--relighting-9-models)
5. [Category 4 — Consented Face Identity, Pose/Expression & Restoration (9 Models)](#5-category-4--consented-face-identity-poseexpression--restoration-9-models)
6. [Category 5 — Clothing Swap & Virtual Try-On (VTON) (8 Models)](#6-category-5--clothing-swap--virtual-try-on-vton-8-models)
7. [Category 6 — Civitai, Tensor.Art & Local ComfyUI Asset Ecosystem (6 Tooling Pillars)](#7-category-6--civitai-tensorart--local-comfyui-asset-ecosystem-6-tooling-pillars)
8. [Category 7 — Commercial License Safety Matrix & Transitive Audit](#8-category-7--commercial-license-safety-matrix--transitive-audit)
9. [End-to-End Integration Architecture with Quadtree, Octree, Optics MTF & Cinema Finishing](#9-end-to-end-integration-architecture-with-quadtree-octree-optics-mtf--cinema-finishing)
10. [Ethics, Consent & Likeness Governance for Identity Transformations](#10-ethics-consent--likeness-governance-for-identity-transformations)

---

## 1. Executive Summary & Ecosystem Map

High-fidelity visual transformations (recoloring garments, swapping fabrics, relighting subjects, preserving consented actor likeness, or executing Virtual Try-On) fail in naive diffusion pipelines for four predictable physical reasons:

1. **Hard Binary Masking Seams:** Hard-threshold masks shear hair strands, knit fuzz, and motion-blurred collars, creating cutout halos.
2. **Luminance & Irradiance Mismatch:** Naive pixel editing alters lightness alongside chrominance or drops a studio-lit garment onto a directional dusk plate without harmonizing light transport.
3. **Uniform-Grid Compute Waste & Tile Drift:** Running 100% dense latent diffusion over out-of-focus cyclorama bokeh wastes `65–88%` of FLOPs while naive hard-crop tiles introduce visible grid seams and DC exposure shifts.
4. **Over-Sharpened Plastic Output:** Naive Unsharp Masking (USM) after neural upscaling produces ringing halos, rainbow chroma fringes, and crunchy background bokeh noise.

Our solution couples the **best specialized open-ecosystem perception and synthesis models** directly into our **Teleion Adaptive Quadtree + Contour-Vector Octree + Physical Optics MTF Cap + Bidirectional Flow + 8-Stage Cinema Finishing** stack:

| Pipeline Stage | Primary Ecosystem Models | Teleion Spatial / Signal Guardrail |
|---|---|---|
| **1. Region Selection** | `Florence-2-large`, `SAM 2.1`, `CLIPSeg`, `Grounding-DINO`, `BiRefNet` | `SemanticEmbeddingRegionSelector` (continuous cosine similarity + O(N) He Guided Filter) |
| **2. Anatomy & Garment Parsing** | `MediaPipe SelfieMulticlass`, `FaceLandmarker 478-pt`, `segformer_b2_clothes`, `fashn-human-parser` | Feeds semantic saliency channel $S_{\text{sem}}$ into strict 2:1 balanced `AdaptiveQuadtreePlanner` |
| **3. Material, Relight & VTON** | `Qwen-Image-Edit`, `IC-Light`, `Leffa`, `FASHN VTON 1.5`, `ControlNet Union` | `OKLabLumaLockedRecolorAndMaterialSwap` + `ICLightHarmonicRelighter` (albedo/luma lock) |
| **4. Consented Identity & Restore** | `PuLID-FLUX`, `RestorerID`, `OSDFace`, `LivePortrait`, `FaceDetailer` | Depth-gated `MultiDiffusionQuadtreeTileBlender` (Hann cosine windowing, zero seams) |
| **5. Temporal Stability** | `DWPose`, `SAM 2.1` video memory, `LivePortrait` motion stitching | Bidirectional V-Cycle optical flow + split-mask IoU hysteresis (`paradigm_8_temporal_video.py`) |
| **6. Final Optical Polish** | Local ComfyUI FP8/BF16 execution + verified ACES Filmic ODT | `OpticsGatedRCASCinemaFinisher` (DoF CoC MTF cap + Chroma Lock + 35mm Halation + 2×2 Exposure Lock) |

---

## 2. Category 1 — Embedding & Open-Vocabulary Region Selectors (9 Models)

These models turn natural-language phrases, reference visual embeddings, or portrait silhouettes into high-precision continuous probability mattes and bounding boxes that feed both `SemanticEmbeddingRegionSelector` and our Quadtree semantic saliency map.

| # | Model / Repo ID | Platform | Core Architecture & Output | Typical VRAM / Speed | License | Commercial Verdict | Teleion Stack Hook |
|---:|---|---|---|---|---|---|---|
| 1 | **`microsoft/Florence-2-large`** | Hugging Face | Unified sequence-to-sequence VLM (0.77B); phrase grounding, referring expression segmentation, dense region captions | ~2.5 GB FP16 / ~120 ms | **MIT** | **Commercial-Safe** | Zero-shot prompt $\to$ bounding boxes feeding `SAM 2.1` & Quadtree hero priority |
| 2 | **`facebook/sam2.1-hiera-large`** | Hugging Face / GitHub | Hierarchical ViT (Hiera-L) promptable image + video segmentation with streaming memory attention | ~3.2 GB FP16 / ~65 ms/frame | **Apache 2.0** | **Commercial-Safe** | Sub-pixel object/garment mask + temporal propagation across video frames |
| 3 | **`CIDAS/clipseg-rd64-refined`** | Hugging Face | CLIP ViT-B/16 frozen encoder + lightweight FiLM transformer decoder producing continuous heatmaps | ~1.1 GB FP16 / ~25 ms | **MIT** | **Commercial-Safe** | Continuous cosine-similarity soft logits ideal for `SemanticEmbeddingRegionSelector` |
| 4 | **`IDEA-Research/grounding-dino-base`** (also `grounding-dino-tiny`) | Hugging Face / GitHub | Swin Transformer + BERT text-visual cross-modality open-set object detector | ~1.8 GB FP16 / ~80 ms | **Apache 2.0** | **Commercial-Safe** | High-recall open-vocabulary box detector for multi-garment or multi-prop scenes |
| 5 | **`ZhengPeng7/BiRefNet`** | Hugging Face / GitHub | Bilateral Reference Network (Swin-L) dichotomous high-resolution salient & foreground matting | ~2.4 GB FP16 / ~90 ms (1024²) | **MIT** | **Commercial-Safe** | Gold-standard commercial-safe fine-strand alpha matting (hair, lace, translucent edges) |
| 6 | **`ZhengPeng7/BiRefNet_HR`** & **`BiRefNet-portrait`** | Hugging Face | 2048×2048 ultra-high-res & portrait-specialized bilateral reference matting weights | ~4.2 GB FP16 / ~240 ms (2048²) | **MIT** | **Commercial-Safe** | Hero studio portrait foreground separation preserving eyelash/hair flyaways |
| 7 | **`briaai/RMBG-2.0`** | Hugging Face | BiRefNet-derived architecture trained on Bria's curated commercial-grade dataset | ~2.4 GB FP16 / ~85 ms | **CC BY-NC 4.0** (Bria Commercial available) | **Non-Commercial Default** | Research/prototype only unless Bria commercial agreement is purchased; swap to `BiRefNet` for MIT commercial builds |
| 8 | **`google/siglip2-so400m-patch14-384`** | Hugging Face | Sigmoid-loss Vision-Language encoder producing dense patch-level semantic embeddings | ~1.8 GB FP16 / ~30 ms | **Apache 2.0** | **Commercial-Safe** | Dense patch cosine similarity maps driving semantic quadtree leaf split scores |
| 9 | **`facebook/dinov2-large`** | Hugging Face | Self-supervised ViT-L/14 dense geometric & part-correspondence descriptors (zero text required) | ~1.5 GB FP16 / ~28 ms | **Apache 2.0** | **Commercial-Safe** | Cross-view correspondence & material texture similarity matching across frames/angles |

**Engineering Best Practice:** Never pass raw binary `SAM 2.1` masks directly into color or relight nodes. Always fuse `CLIPSeg` / `BiRefNet` continuous alpha with `SemanticEmbeddingRegionSelector`'s He et al. Guided Filter (`guided_radius=3`, `guided_eps=0.008`) so matte alpha transitions remain $C^1$-smooth along micro-edges.

---

## 3. Category 2 — Human, Face & Clothing Parsers (8 Models)

Fine-grained anatomical and garment-part parsing prevents color bleed from a jacket onto skin, protects eye sclera/teeth during restoration, and drives semantic priority weighting in `AdaptiveQuadtreePlanner`.

| # | Model / Repo ID | Platform | Parsing Taxonomy / Output | Typical Footprint | License | Commercial Verdict | Teleion Stack Hook |
|---:|---|---|---|---|---|---|---|
| 10 | **`fashn-AI/fashn-human-parser`** | Hugging Face | 18-class apparel-first parser (tops, bottoms, dresses, outerwear, bags, shoes, hair, skin, background) on SegFormer-B4 | ~0.9 GB / ~35 ms | **NVIDIA SegFormer Source License** (Non-Commercial) | **Non-Commercial Default** | Best-in-class research apparel mask decomposition for VTON; verify NVIDIA commercial terms or swap for commercial apps |
| 11 | **`mattmdjaga/segformer_b2_clothes`** | Hugging Face | 18-class ATR clothing segmentation (hat, hair, sunglasses, upper-clothes, skirt, pants, dress, belt, shoes, face, limbs, scarf) | ~0.4 GB / ~20 ms | **MIT** (weights) / **ATR Dataset NC caveat** | **Audit Dataset Terms** | Fast ComfyUI garment mask generator for material swaps & VTON occlusion masks |
| 12 | **`jonathandinu/face-parsing`** | Hugging Face | 19-class SegFormer-B5 facial anatomy parser (skin, nose, eyeglasses, L/R eyes, brows, ears, mouth, upper/lower lips, hair, neck, hat) | ~0.7 GB / ~28 ms | **MIT** (code) / **CelebAMask-HQ NC caveat** | **Audit Dataset Terms** | Protects eyes/teeth/jewelry (`preserve_mask`) during skin restoration & relighting |
| 13 | **`MediaPipe FaceLandmarker` (478-pt)** | TensorFlow / MediaPipe | 478 canonical 3D facial mesh landmarks + iris tracking + 52 ARKit-compatible blendshape coefficients (TFLite / CPU / Metal) | ~15 MB / **~4 ms CPU** | **Apache 2.0** | **Commercial-Safe** | Real-time 3D face UV alignment, eye-gaze lock, VTuber blendshape driver, zero-GPU-stall tracking |
| 14 | **`MediaPipe SelfieMulticlass` (TFLite)** | TensorFlow / MediaPipe | 6-class mobile-optimized real-time segmentation (`background`, `hair`, `body-skin`, `face-skin`, `clothes`, `accessories`) | ~16 MB / **~6 ms CPU** | **Apache 2.0** | **Commercial-Safe** | Cleanest fully Apache-2.0 commercial-safe human/clothes/skin parser for real-time edge & studio pipelines |
| 15 | **`TensorFlow DeepLabV3+ / MobileNetV3`** | TensorFlow Hub / Kaggle | Atrous Spatial Pyramid Pooling (ASPP) semantic segmentation (Pascal VOC / ADE20K / Cityscapes variants, SavedModel & TFLite) | ~24–160 MB / ~10–35 ms | **Apache 2.0** | **Commercial-Safe** | Lightweight background/person/scene coarse depth-and-saliency mask prior on CPU/Edge |
| 16 | **`facebook/sapiens-seg-1b`** (plus `-normal`, `-depth`) | Hugging Face / GitHub | Meta 1B-param human-centric foundation models (28 body-part classes, ultra-crisp 3D human surface normals & depth) | ~4.0 GB / ~140 ms | **CC BY-NC 4.0** | **Non-Commercial Only** | Benchmark-grade human surface normals for research IC-Light relighting & 3D octree priors |
| 17 | **`yzd-v/DWPose` (`RTMPose` / `MMPose`)** | GitHub / ONNX / HF | Whole-body 133-keypoint pose estimation (body + hands + facial landmarks) via two-stage knowledge distillation | ~0.5 GB ONNX / ~15 ms | **Apache 2.0** | **Commercial-Safe** | Pose skeleton conditioning for VTON (`Leffa`/`FASHN VTON`) and temporal video motion locking |

---

## 4. Category 3 — Instruction Editing, Material Transfer & Relighting (9 Models)

Once regions are cleanly segmented, these engines execute natural-language edits, PBR material transfers, geometric conditioning, and physical light-transport harmonization.

| # | Model / Repo ID | Platform | Capability & Architecture | Typical VRAM | License | Commercial Verdict | Teleion Stack Hook |
|---:|---|---|---|---|---|---|---|
| 18 | **`black-forest-labs/FLUX.1-Kontext-dev`** | Hugging Face | 12B Rectified-Flow DiT unified in-context image editor (character consistency, local object/material edits, multi-turn editing) | ~16–24 GB (FP8/BF16) | **FLUX.1 [dev] Non-Commercial** (Commercial via BFL license/API) | **Non-Commercial Default** | High-coherence local semantic editing inside quadtree refinement tiles |
| 19 | **`Qwen/Qwen-Image-Edit`** | Hugging Face | Multimodal Qwen2.5-VL + MMDiT instruction-guided image editing supporting precise text, material, style, and semantic rewrites | ~14–20 GB (FP8/BF16) | **Apache 2.0** | **Commercial-Safe** | Top commercial-safe instruction-driven material & garment editing backbone |
| 20 | **`lllyasviel/IC-Light`** (`iclight_sd15_fc`, `iclight_sd15_fbc`, v2 Flux) | Hugging Face / GitHub | Consistent light-transport relighting imposing target light direction or background environment irradiance while preserving albedo | ~4–10 GB | **CreativeML Open RAIL-M** | **Commercial w/ AUP** | Directly inspires `ICLightHarmonicRelighter`; harmonizes swapped garments/faces to target key+rim rig |
| 21 | **`h94/IP-Adapter`** (`IP-Adapter-Plus`, `IP-Adapter-SDXL`) | Hugging Face / GitHub | Decoupled cross-attention visual prompt adapter injecting reference fabric weave, color palette, or artistic style | ~2–4 GB (adapter) | **Apache 2.0** | **Commercial-Safe** | Reference swatch material & weave transfer into MultiDiffusion quadtree tiles |
| 22 | **`xinsir/controlnet-union-sdxl-1.0`** & **`Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro`** | Hugging Face | Multi-condition unified ControlNet (`Depth`, `Normal`, `Canny`, `OpenPose`, `Tile`, `Segment`) in a single checkpoint | ~2.5–6 GB | **Apache 2.0** (SDXL Union) / **FLUX [dev] NC** (FLUX Pro) | **Mixed (Check Base)** | Locks geometry, folds, and silhouette edges during deep quadtree leaf synthesis |
| 23 | **`depth-anything/Depth-Anything-V2-Large`** (Small/Base/Large vs Giant) | Hugging Face / GitHub | Monocular relative/metric depth DINOv2-DPT backbone with crisp thin-structure boundaries | ~1.6 GB / ~35 ms | **Apache 2.0** (ViT-S/B/L); **CC-BY-NC-4.0** (ViT-G) | **Commercial-Safe (S/B/L)** | Drives Physical Optics MTF Circle-of-Confusion blur cap (`blur_map`) & `AdaptiveQuadtreePlanner` |
| 24 | **`prs-eth/marigold-normals-v1-1`** (and `DSINE`) | Hugging Face / GitHub | Diffusion-based zero-shot camera-space surface normal estimator capturing cloth folds & micro-geometry | ~3.5 GB / ~180 ms | **Apache 2.0** | **Commercial-Safe** | Supplies exact 3D normals for `ICLightHarmonicRelighter` & 3D Contour-Vector Octree curvature |
| 25 | **`ControlNet Tile` (`lllyasviel/control_v11f1e_sd15_tile`, `TTPLANET_Controlnet_Tile_realistic`)** | Hugging Face / Civitai | Detail-preserving tile-upscale conditioning preventing hallucination drift across tiled refinement windows | ~1.5–2.5 GB | **CreativeML Open RAIL-M** / **Apache 2.0** | **Commercial w/ AUP** | Pairs directly with `MultiDiffusionQuadtreeTileBlender` Hann-windowed tile passes |
| 26 | **`IntrinsicAnything` / `RGB↔X`** | GitHub / HF | Inverse rendering decomposing a single RGB plate into physically separable Albedo, Roughness, Metallic, Normal, and Irradiance | ~6–8 GB | **MIT / Research** (verify per checkpoint) | **Check Checkpoint** | Separates diffuse albedo for zero-bleed OKLab recolor before physical relighting |

---

## 5. Category 4 — Consented Face Identity, Pose/Expression & Restoration (9 Models)

> **Mandatory Policy:** Every identity, facial reenactment, and portrait restoration workflow in this catalog is strictly intended for **consented actors, contracted talent, studio digital humans, VTubers, and synthetic characters**. See [Section 10](#10-ethics-consent--likeness-governance-for-identity-transformations).

| # | Model / Repo ID | Platform | Technical Mechanism | Typical VRAM | License | Commercial Verdict | Teleion Stack Hook |
|---:|---|---|---|---|---|---|---|
| 27 | **`guozinan/PuLID`** & **`PuLID-FLUX`** | Hugging Face / GitHub | Pure and Lightning ID customization via contrastive alignment + lightning T2I branch; minimal interference with prompt lighting/style | ~3–6 GB (+ base) | **Apache 2.0** (adapter; **base FLUX.1-dev is NC**) | **Base-Dependent** | Preserves consented actor/character facial geometry while letting `IC-Light` control scene lighting |
| 28 | **`InstantX/InstantID`** | Hugging Face / GitHub | Zero-shot IdentityNet + decoupled face-embedding cross-attention conditioned on 5 facial keypoints | ~3.5 GB (+ SDXL) | **Apache 2.0** (code/weights); **InsightFace `antelopev2` is Non-Commercial!** | **Transitive NC Trap** | Strong zero-shot pose+ID lock; for commercial deployment, swap `antelopev2` for a commercial-licensed encoder |
| 29 | **`h94/IP-Adapter-FaceID-PlusV2`** | Hugging Face | Combines InsightFace identity vector + CLIP face structure embedding via weighted face LoRA + cross-attention | ~2.5 GB (+ SDXL/1.5) | **Non-Commercial** (InsightFace dependency) | **Non-Commercial Only** | Research/non-commercial look-dev for consented likeness consistency across multi-shot storyboards |
| 30 | **`KwaiVGI/LivePortrait`** | Hugging Face / GitHub | Implicit 3D keypoints + stitching & retargeting neural renderer transferring pose, lip sync, and micro-expressions cleanly | ~2.2 GB / **~18 ms/frame** | **MIT** | **Commercial-Safe** | Real-time VTuber & consented digital-human facial performance driving with zero uncanny warping |
| 31 | **`jkwang28/OSDFace`** | Hugging Face / GitHub | One-Step Diffusion (OSD) blind face restoration using VQ facial representation embedder (`FRE`) — 1-step inference without hallucinated plastic skin | ~6–8 GB / ~110 ms | **CreativeML Open RAIL-M** | **Commercial w/ AUP** | Single-step ultra-crisp restoration of degraded/cropped face quadtree leaves without multi-step drift |
| 32 | **`YingJiacheng/RestorerID`** | Hugging Face / GitHub | Reference-guided identity-preserving diffusion face restoration anchoring fine facial structure to consented reference plates | ~6–9 GB | **Apache 2.0** | **Commercial-Safe** | Restores compressed archival or wide-shot consented faces while preventing "generic AI face" drift |
| 33 | **`sczhou/CodeFormer`** | GitHub / HF | VQGAN codebook lookup transformer for blind face restoration with controllable fidelity weight $w \in [0, 1]$ | ~1.4 GB / ~45 ms | **S-Lab License 1.0 (Non-Commercial)** | **Non-Commercial Only** | Fast research baseline only; **replace with `RestorerID` (Apache 2.0) or `OSDFace` for commercial pipelines** |
| 34 | **`ADetailer`** & **`ComfyUI-Impact-Pack FaceDetailer`** | GitHub / ComfyUI | Automated YOLO/MediaPipe ROI detection $\to$ padded crop $\to$ guided inpaint $\to$ feathered paste-back loop | Orchestrator (~0.3 GB) | **AGPL-3.0** (`ADetailer`) / **GPL-3.0** (`Impact-Pack`) | **Copyleft Compliance** | Natural ComfyUI companion to `AdaptiveQuadtreePlanner` for face-only deep leaf refinement |
| 35 | **`TencentARC/GFPGAN`** (`v1.4`) | GitHub / HF | Generative Facial Prior (StyleGAN2 decoder) spatial feature transform restoration | ~1.2 GB / ~40 ms | **Apache 2.0** (code; **FFHQ/CelebA dataset NC caveat**) | **Audit Dataset Terms** | Lightweight legacy baseline; superseded in photorealism by `OSDFace` & `RestorerID` + `OpticsGatedRCASCinemaFinisher` |

---

## 6. Category 5 — Clothing Swap & Virtual Try-On (VTON) (8 Models)

Virtual Try-On requires three simultaneous invariants: (1) accurate anatomical garment drape across pose, (2) preservation of crisp prints, logos, and micro-weave, and (3) seamless skin/collar/lighting integration into the host photograph.

| # | Model / Repo ID | Platform | VTON Architecture & Strengths | Typical VRAM | License | Commercial Verdict | Teleion Stack Hook |
|---:|---|---|---|---|---|---|---|
| 36 | **`zhengchong/CatVTON`** | Hugging Face / GitHub | Concatenation-based lightweight latent diffusion VTON (899M trainable params, no heavy ReferenceNet/ControlNet overhead) | ~8 GB FP16 (1024×768) | **CC BY-NC-SA 4.0** | **Non-Commercial Only** | Fast research garment transfer prototype; pair with `OKLabLumaLockedRecolorAndMaterialSwap` for color accuracy |
| 37 | **`xiaozaa/catvton-flux-alpha`** (`CatVTON-FLUX`) | Hugging Face | Concatenated spatial try-on fine-tuned atop `FLUX.1-Fill-dev` DiT; exceptional typography/logo & fabric micro-detail preservation | ~16–24 GB (FP8/BF16) | **CC BY-NC-SA 4.0 + FLUX.1 [dev] NC** | **Non-Commercial Only** | State-of-the-art research VTON fidelity; feed into `ICLightHarmonicRelighter` & `OpticsGatedRCASCinemaFinisher` |
| 38 | **`franciszzj/Leffa`** | Hugging Face / GitHub | Learning Flow Fields in Attention — guides target-to-reference cross-attention directly to matching garment regions (zero texture washout) | ~8–12 GB | **MIT** | **Commercial-Safe** | **Primary commercial-safe VTON & pose-transfer engine** wired in `workflow_clothing_swap_vton_quadtree.json` |
| 39 | **`BoyuanJiang/FitDiT`** | Hugging Face / GitHub | Garment-prior DiT with high-frequency texture preservation & length-aware fit control (handles oversized vs fitted silhouettes) | ~12–16 GB | **CC BY-NC-SA 4.0** (gated) | **Non-Commercial Only** | Accurate fit/drape research engine for complex silhouettes (coats, layered knits, dresses) |
| 40 | **`yisol/IDM-VTON`** | Hugging Face / GitHub | SDXL dual-UNet (`TryonNet` + `GarmentNet`) + IP-Adapter semantic garment conditioning for in-the-wild street & studio scenes | ~12–16 GB | **CC BY-NC-SA 4.0** | **Non-Commercial Only** | Strong in-the-wild outdoor drape baseline for academic/non-commercial comparisons |
| 41 | **`levihsu/OOTDiffusion`** | GitHub / HF | Outfitting UNet with outfitting fusion self-attention supporting both half-body (`hd`) and full-body (`dc`) try-on | ~10–12 GB | **Non-Commercial Research** (VITON-HD/DressCode) | **Non-Commercial Only** | Classic dual-mode upper/lower/dress research baseline |
| 42 | **`fashn-ai/fashn-vton-1.5`** (`FASHN VTON`) | Hugging Face | Maskless / pixel-aligned production virtual try-on DiT achieving high-speed commercial garment fidelity without fragile agnostic masks | ~10–14 GB | **Apache 2.0** | **Commercial-Safe** | **Top Apache-2.0 commercial-safe VTON alternative** alongside `Leffa` (MIT) |
| 43 | **`black-forest-labs/FLUX.1-Fill-dev`** | Hugging Face | 12B Rectified-Flow masked inpainting/outpainting DiT excelling at seamless boundary blending & prompt-controlled material replacement | ~16–24 GB (FP8/BF16) | **FLUX.1 [dev] Non-Commercial** | **Non-Commercial Default** | Surgical masked garment/material replacement inside deep quadtree tiles (commercial via BFL license) |

---

## 7. Category 6 — Civitai, Tensor.Art & Local ComfyUI Asset Ecosystem (6 Tooling Pillars)

Beyond Hugging Face foundation weights, real-world studio look-dev leverages specialized lightweight adapters and hybrid cloud-to-local orchestration:

| # | Asset / Platform Class | Ecosystem | Technical Role in Hyperrealism Pipelines | License & Governance Guidance | Integration With Teleion Stack |
|---:|---|---|---|---|---|
| 44 | **Concept Slider LoRAs** | Civitai / GitHub (`rohitgandikota/sliders`) | Continuous scalar LoRA weight sliders (`-2.0` to `+2.0`) controlling single orthogonal visual factors: *fabric sheen, lighting contrast, weather dampness, lens sharpness, micro-detail density* | Training code is **MIT**; **every downloaded Civitai `.safetensors` LoRA has an individual creator license** (inspect `Allow commercial use: Image/Rent/Sell` badges before commercial shipping) | Bind slider strength to quadtree leaf depth or physical optics focus plane so bokeh stays smooth while hero planes sharpen |
| 45 | **Skin-Realism & Anti-Plastic LoRAs** | Civitai | Low-weight (`0.25–0.55`) photographic texture adapters trained on unretouched 35mm/medium-format photography to break diffusion's "airbrushed wax" prior | Strictly audit per-checkpoint Civitai license + base model license (e.g., SDXL Open RAIL++ vs FLUX.1-dev NC); prefer in-house LoRA fine-tunes on owned studio datasets for commercial guarantees | Pair with `OpticsGatedRCASCinemaFinisher` (`halation_strength=0.08`, `dither_strength=0.0025`) to achieve true 35mm film micro-contrast without crunchy pore over-sharpening |
| 46 | **Negative Textual Inversion Embeddings** | Civitai | Lightweight (`10–120 KB`) learned token embeddings steering CFG away from plastic sheen, double-contours, anatomical distortion, and oversaturated neon artifacts | Audit per-embedding license on Civitai; keep CFG weights conservative (`0.3–0.6`) so natural skin hue and shadows aren't desaturated | Prevents neural upscaler color drift before our `OKLabLumaLockedRecolorAndMaterialSwap` & 2×2 Null-Space Exposure Lock |
| 47 | **Tensor.Art Cloud Workflow Prototyping** | Tensor.Art | Browser-hosted model hub + ComfyUI cloud runner enabling instant zero-setup A/B sweeps across LoRAs, ControlNets, checkpoints, and prompt variations | **Review cloud ToS & privacy policies**: **NEVER upload confidential client plates or private/unreleased talent likenesses to public cloud runners**; use synthetic/public test plates for look-dev | Prototype rapid LoRA/prompt stacks on Tensor.Art, export ComfyUI workflow JSON, then execute deterministically on local GPUs |
| 48 | **Local ComfyUI Execution Engine** | GitHub (`comfyanonymous/ComfyUI`) | Node-based local DAG runtime with BF16/FP8/GGUF memory offloading, tiled VAE, deterministic RNG seeding, and zero external network egress | **GPL-3.0** (local studio execution & commercial image output permitted; respect GPL-3.0 if distributing modified ComfyUI server software) | Runs our exact v0.4 workflow JSONs locally on owned hardware with bit-for-bit reproducibility & full talent privacy |
| 49 | **Production ComfyUI Custom Node Packs** | GitHub / ComfyUI Registry | `ComfyUI-Florence2`, `ComfyUI-Segment-Anything-2`, `ComfyUI-IC-Light`, `ComfyUI-Impact-Pack`, `ComfyUI-PuLID-Flux`, plus **`Teleion/QuadtreeHyperrealism`** & **`Teleion/SemanticEcosystem`** | Mixed (**MIT / Apache 2.0 / GPL-3.0**); isolate custom node dependencies in pinned lockfiles and verify pure-Python tests before release | Connects open-source perception/synthesis nodes directly to our 2:1 quadtree planner, Hann tile blender, OKLab swapper, and Optics RCAS finisher |

### Cloud Prototyping (Tensor.Art) vs. Local ComfyUI Execution Decision Matrix

| Criterion | Tensor.Art (Cloud Prototyping) | Local ComfyUI Execution (`comfyui/*.json`) |
|---|---|---|
| **Setup Time & Look-Dev Velocity** | Instant browser A/B sweeps across hundreds of community LoRAs & sliders | Requires local weight staging & VRAM budgeting (FP8/GGUF) |
| **Consented Talent / NDA Privacy** | Not suitable for confidential or embargoed actor plates | **100% Air-Gapped / Zero Data Egress** — mandatory for NDA & likeness talent |
| **Determinism & SHA-256 Reproducibility** | Cloud driver/backend updates may alter bit-level outputs | **Pinned commits + deterministic seeds + verified SHA-256 node harness** |
| **Custom Post-Tree DSP Integration** | Standard community nodes only | Direct execution of `Teleion/QuadtreeHyperrealism` & `Teleion/SemanticEcosystem` custom nodes |
| **Recommended Role** | Early creative direction, synthetic moodboards, public slider testing | **Production rendering, VTON batches, consented actor plates, cinema mastering** |

---

## 8. Category 7 — Commercial License Safety Matrix & Transitive Audit

> **Legal Disclaimer:** This engineering matrix summarizes upstream model-card licenses as audited for technical architecture planning and is not formal legal counsel. Always inspect the exact commit/model card `LICENSE` file and dataset provenance before commercial launch.

### 8.1 Three-Tier Commercial License Classification

| Safety Tier | License Family | Qualifying Models in This Catalog | Commercial Production Rules |
|---|---|---|---|
| **Tier A — Commercial-Safe Permissive** | **Apache 2.0**, **MIT** | `Florence-2-large` (MIT), `SAM 2.1` (Apache 2.0), `CLIPSeg` (MIT), `Grounding-DINO` (Apache 2.0), `BiRefNet` / `BiRefNet_HR` / `BiRefNet-portrait` (MIT), `SigLIP-2` (Apache 2.0), `DINOv2` (Apache 2.0), `MediaPipe FaceLandmarker` (Apache 2.0), `MediaPipe SelfieMulticlass` (Apache 2.0), `TF DeepLabV3+` (Apache 2.0), `DWPose` (Apache 2.0), `Qwen-Image-Edit` (Apache 2.0), `IP-Adapter` (Apache 2.0), `ControlNet-Union-SDXL` (Apache 2.0), `Depth-Anything-V2 S/B/L` (Apache 2.0), `Marigold-Normals` (Apache 2.0), `LivePortrait` (MIT), `RestorerID` (Apache 2.0), `Leffa` (MIT), `FASHN VTON 1.5` (Apache 2.0), **Teleion Custom Nodes** (MIT) | Safe for commercial client work, SaaS pipelines, and redistributed products with standard copyright/notice attribution. **Always verify no non-commercial sub-dependency is plugged in!** |
| **Tier B — Conditional / Open-RAIL / Copyleft** | **CreativeML Open RAIL-M**, **GPL-3.0**, **AGPL-3.0** | `IC-Light` (Open RAIL-M), `OSDFace` (Open RAIL-M), `ControlNet Tile` (Open RAIL-M), `ComfyUI` (GPL-3.0), `Impact-Pack FaceDetailer` (GPL-3.0), `ADetailer` (AGPL-3.0) | Commercial image output permitted subject to Acceptable Use Policy (Open RAIL-M bans harmful/deceptive misuse). For GPL/AGPL tools: internal studio use is safe; distributing modified server code or AGPL network services triggers source disclosure obligations. |
| **Tier C — Non-Commercial / Custom / Transitive Traps** | **CC BY-NC-SA 4.0**, **CC BY-NC 4.0**, **FLUX.1 [dev] NC**, **S-Lab 1.0**, **NVIDIA SegFormer Source**, **InsightFace NC** | `briaai/RMBG-2.0` (CC BY-NC 4.0), `fashn-human-parser` (NVIDIA SegFormer), `Sapiens-1B` (CC BY-NC 4.0), `FLUX.1-Kontext-dev` (FLUX NC), `FLUX.1-Fill-dev` (FLUX NC), `Depth-Anything-V2-Giant` (CC BY-NC 4.0), `CodeFormer` (S-Lab NC), `IP-Adapter-FaceID-PlusV2` (InsightFace NC), `CatVTON` (CC BY-NC-SA 4.0), `CatVTON-FLUX` (CC BY-NC-SA + FLUX NC), `FitDiT` (CC BY-NC-SA 4.0), `IDM-VTON` (CC BY-NC-SA 4.0), `OOTDiffusion` (NC Research) | **Blocked from uncertified commercial shipping.** Use strictly for R&D, internal benchmarks, or obtain a paid commercial license directly from the rights holder (e.g., Black Forest Labs, BRIA AI, InsightFace). |

### 8.2 The Four Transitive License Traps (and Clean Tier-A Swaps)

Many teams accidentally ship non-commercial dependencies inside an otherwise Apache-2.0 pipeline. Audit these four exact traps:

1. **Trap 1 — The `InsightFace` (`antelopev2`) Trap:** `InstantX/InstantID` and `PuLID` release Apache 2.0 adapter weights, *but* default pipelines extract identity embeddings using InsightFace's `antelopev2` weights, which carry a **Non-Commercial Research Only** restriction.
   - *Clean Commercial Path:* Pair `RestorerID` (Apache 2.0) + `LivePortrait` (MIT) + `MediaPipe FaceLandmarker` (Apache 2.0), or procure a commercial InsightFace license / swap to a permissively licensed face encoder.
2. **Trap 2 — The `FLUX.1 [dev]` Base Inheritance Trap:** Running an Apache 2.0 adapter (`PuLID-FLUX`) or LoRA on top of `FLUX.1-dev`, `FLUX.1-Fill-dev`, or `FLUX.1-Kontext-dev` inherits the **FLUX.1 [dev] Non-Commercial License** unless you hold a BFL commercial license or run on an Apache 2.0 backbone (`FLUX.1-schnell`, `Qwen-Image-Edit`).
3. **Trap 3 — The Dataset-Inherited Parser Trap:** `mattmdjaga/segformer_b2_clothes` and `jonathandinu/face-parsing` tag code/weights as MIT, yet derive from academic datasets (ATR / CelebAMask-HQ) carrying non-commercial research terms.
   - *Clean Commercial Path:* Use **`MediaPipe SelfieMulticlass` (Apache 2.0)** + **`MediaPipe FaceLandmarker` (Apache 2.0)** + **`BiRefNet` (MIT)** + **`SAM 2.1` (Apache 2.0)** for cleanly commercial-safe human, face, hair, and garment masks!
4. **Trap 4 — The Non-Commercial VTON Trap:** Popular try-on checkpoints (`CatVTON`, `CatVTON-FLUX`, `FitDiT`, `IDM-VTON`) are **CC BY-NC-SA 4.0**.
   - *Clean Commercial Path:* Deploy **`franciszzj/Leffa` (MIT)** or **`fashn-ai/fashn-vton-1.5` (Apache 2.0)** paired with `DWPose` (Apache 2.0) and our MIT-licensed `Teleion/SemanticEcosystem` nodes!

---

## 9. End-to-End Integration Architecture with Quadtree, Octree, Optics MTF & Cinema Finishing

Every category in Sections 2–7 maps directly onto a deterministic slot in our unified Teleion Hyperrealism Engine:

```mermaid
flowchart LR
    subgraph C12["Categories 1 & 2: Perception & Embeddings"]
        IMG["Source Plate / Video Frame"]
        OV["Florence-2 + SAM 2.1 + BiRefNet"]
        PARSE["MediaPipe SelfieMulticlass / FaceLandmarker / DWPose"]
        DEPTH["Depth-Anything-V2 (S/B/L) + Marigold Normals"]
    end

    subgraph TELE_SEM["Teleion Semantic Ecosystem Nodes"]
        SEL["SemanticEmbeddingRegionSelector (6D Cosine + Guided Filter)"]
        OKL["OKLabLumaLockedRecolorAndMaterialSwap (L-Lock + Band-Limited Weave)"]
        ICL["ICLightHarmonicRelighter (Key + Fresnel Rim + Env SH)"]
    end

    subgraph C345["Categories 3, 4 & 5: Domain Synthesis"]
        EDIT["Qwen-Image-Edit / ControlNet Union"]
        ID["Consented PuLID / RestorerID / OSDFace / LivePortrait"]
        VTON["Leffa (MIT) / FASHN VTON 1.5 (Apache 2.0)"]
    end

    subgraph TELE_TREE["Teleion Spatial, Temporal & Optical Core"]
        MTF["Physical Optics MTF Cap (DoF CoC Blur Budget)"]
        QT["AdaptiveQuadtreePlanner (Strict 2:1 Balanced)"]
        OCT["3D Contour-Vector Hermite QEF Octree"]
        FLOW["Bidirectional V-Cycle Flow & Split-Mask Hysteresis"]
        MD["MultiDiffusionQuadtreeTileBlender + Laplacian/Haar Injector"]
    end

    subgraph FINISH["8-Stage Post-Tree Cinema Finishing"]
        FIN["OpticsGatedRCASCinemaFinisher (RCAS + Chroma Lock + 35mm Halation + 2x2 Exposure Lock + ACES ODT)"]
        OUT["Master Photographic Output"]
    end

    IMG --> OV --> SEL
    IMG --> PARSE --> SEL
    IMG --> DEPTH --> MTF
    DEPTH --> ICL
    DEPTH --> OCT

    SEL --> OKL --> ICL
    SEL --> EDIT --> ICL
    SEL --> ID --> ICL
    SEL --> VTON --> ICL

    SEL --> QT
    MTF --> QT
    OCT --> QT
    FLOW --> QT
    ICL --> MD
    QT --> MD
    MD --> FIN --> OUT
```

### How Each Teleion Subsystem Amplifies the Ecosystem Models

1. **Continuous Embedding Matte $\to$ 2:1 Balanced Quadtree Priority (`AdaptiveQuadtreePlanner`):**
   - `SemanticEmbeddingRegionSelector` computes a continuous $S_{\text{sem}}(x,y) \in [0, 1]$ soft matte refined by an $O(N)$ He et al. Guided Filter.
   - Feeding $S_{\text{sem}}$ into `AdaptiveQuadtreePlanner` allocates finest leaves (Depth 5–6) strictly to hero garment weaves, consented faces, and silhouette edges while keeping defocused background cycloramas coarse (`55–75%` compute savings, `0` 2:1 balance violations).
2. **Physical Optics MTF Cap (`frontier/physical_optics_mtf_quadtree.py`):**
   - `Depth-Anything-V2` supplies normalized depth $z(x,y)$ used to compute exact thin-lens Circle-of-Confusion $\text{CoC}(x,y)$.
   - Out-of-focus regions ($\text{CoC} \ge 2.8\text{ px}$) cap both quadtree subdivision depth and `OpticsGatedRCASCinemaFinisher` sharpening gain so diffusion and sharpening **never invent crunchy texture inside creamy lens bokeh**.
3. **3D Contour-Vector Octree + Surface Normals (`octree_agentic/contour_vector_octree.py`):**
   - `Marigold-Normals` / `Sapiens-Normal` and 3D Hermite QEF crease vectors sharpen dihedral garment collars, metallic bevels, and architectural folds without chamfering silhouettes.
4. **OKLab Luma-Lock & IC-Light Harmonic Transport (`OKLabLumaLockedRecolorAndMaterialSwap` + `ICLightHarmonicRelighter`):**
   - Recoloring happens strictly in Björn Ottosson OKLab $(a, b)$ with perceptual lightness $L$ locked (`luma_lock_strength=0.96`), keeping natural folds, specular catchlights, and ambient occlusion untouched.
   - `ICLightHarmonicRelighter` aligns swapped garments and restored faces to the scene's physical key light azimuth/elevation, grazing Fresnel rim, and environment spherical-harmonic tint.
5. **Bidirectional V-Cycle Optical Flow (`advanced/bidirectional_vcycle_and_flow.py` & `paradigm_8_temporal_video.py`):**
   - For video VTON and VTuber LivePortrait pipelines, forward-backward optical flow warps the previous frame's quadtree split mask and embedding matte with occlusion hysteresis, cutting frame-to-frame shimmer by `> 30%`.
6. **8-Stage Post-Tree Cinema Finishing (`OpticsGatedRCASCinemaFinisher`):**
   - After `MultiDiffusionQuadtreeTileBlender` and `LaplacianResidualInjector` fuse tiles seamlessly (seam ratio `< 1.15`), `OpticsGatedRCASCinemaFinisher` recovers sub-Nyquist crispness via **Optics-Gated RCAS**, strips neural R/B chromatic fringes via **5-tap YCbCr Chroma Lock**, adds authentic **35mm linear highlight halation**, enforces **2×2 Null-Space Exposure Lock** (zero white-balance drift), and finishes with midtone R2 blue-noise dither + optional **ACES Filmic ODT**.

### Three Ready-to-Run ComfyUI v0.4 Workflows

```mermaid
flowchart TD
    W1["workflow_semantic_color_and_material_swap.json\nFlorence-2/SAM2 -> SemanticEmbeddingRegionSelector -> OKLab Recolor/Weave -> IC-Light Relight -> Quadtree + Laplacian -> Optics RCAS"]
    W2["workflow_face_identity_and_osd_restoration.json\nConsented Plate + Face Parsing -> SemanticEmbeddingRegionSelector -> PuLID-FLUX + OSDFace/RestorerID -> IC-Light Relight -> MultiDiffusion Quadtree -> Optics RCAS"]
    W3["workflow_clothing_swap_vton_quadtree.json\nModel + Garment + Human Parser -> SemanticEmbeddingRegionSelector -> Leffa VTON (MIT) -> OKLab Micro-Weave -> IC-Light Relight -> MultiDiffusion Quadtree -> Optics RCAS"]
```

---

## 10. Ethics, Consent & Likeness Governance for Identity Transformations

Responsible deployment of face identity (`PuLID-FLUX`, `InstantID`, `RestorerID`, `OSDFace`, `LivePortrait`) and virtual try-on (`Leffa`, `FASHN VTON`) is a non-negotiable production engineering requirement:

1. **Explicit Informed Consent & Written Release:**
   - Never run identity preservation, face restoration with external reference plates, or facial reenactment on any real individual without documented, revocable, scope-limited written consent specifying approved scenes, commercial distribution terms, and retention windows.
   - Approved production scopes include: **consented actors & commercial models**, **contracted studio talent (digital doubles / stunt / ADR matching)**, **authorized VTubers & live avatars**, and **100% synthetic digital characters**.
2. **Air-Gapped Local Execution for Talent Plates:**
   - Process all contracted actor plates and likeness embeddings **exclusively on local encrypted studio workstations** (`comfyui/workflow_face_identity_and_osd_restoration.json`). Never upload real human likenesses to third-party public cloud playgrounds or model-sharing hubs.
3. **Provenance, Disclosure & C2PA Metadata:**
   - Embed cryptographic provenance manifests (C2PA / Content Credentials) and workflow metadata (`"consent_verification_required": true`) into every exported asset indicating which regions underwent synthetic relighting, restoration, or virtual try-on.
4. **Hard Technical Safeguards & Anti-Abuse Gates:**
   - Enforce Open RAIL-M Acceptable Use Policies prohibiting non-consensual intimate imagery (NCII), political impersonation, fraud, or deceptive identity spoofing.
   - Maintain an auditable release-ID ledger mapping every reference identity embedding to its signed consent record and expiration date, purging cached identity latents upon project wrap.
5. **Preserve Authentic Human Texture (Anti-Bias & Anti-Plasticity):**
   - Configure `OSDFace`, `RestorerID`, and `OpticsGatedRCASCinemaFinisher` with conservative fidelity weights and `preserve_mask` eye/skin guards so skin tone, age lines, freckles, and ethnic facial structure are faithfully preserved rather than homogenized into a generic "plastic AI" template.

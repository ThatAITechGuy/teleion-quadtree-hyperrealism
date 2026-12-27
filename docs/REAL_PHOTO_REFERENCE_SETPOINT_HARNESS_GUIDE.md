# Real-Photo Aerospace Reference Discovery, Feature Extraction & Closed-Loop Fidelity Setpoint Harness

**Module:** `vision_fidelity/real_photo_reference_harness.py`  
**Live Setpoints & Audit Artifact:** `benchmarks/real_photo_aerospace_setpoints.json`  
**Unit Test Suite:** `tests/test_real_photo_reference_harness.py`  
**Dependencies:** Pure Python 3.10+ stdlib + built-in `ffmpeg` (or macOS `sips` / pure-Python PNG fallback) — zero `pip install`, zero API keys.

---

## 1. Answering the Core Question: Continuous Real-Photo Setpoint Architecture

To keep 3D aircraft models, PBR skin shaders, and lighting grounded against real-world physics rather than subjective eye-balling, the harness treats **verified public-domain aircraft photographs** as a continuously refreshed quantitative **Fidelity Reference Setpoint Target** (per-metric `median` + `[p20, p80]` natural photographic tolerance band) that directly drives closed-loop 3D/PBR engine mutations.

```mermaid
flowchart TD
    A["Public-Domain Photo Sources\nNASA Images API + Wikimedia Commons\n(+ DVIDS DoD Public Affairs)"] --> B["Stage 1: Anti-CGI & Provenance Filter\nReject renders/CGI/drawings/toys/portraits\nSHA-256 + 64-bit dHash Dedup\nB&W/Logo Pixel Sanity Check"]
    B --> C["Non-Committed Local Image Cache\n~/.cache/teleion-photo-setpoints/\n(Zero Git Repo Bloat)"]
    C --> D["Stage 2: Airframe Masking & Feature Extraction\nCenter-Weighted OKLab Sky Masking\n(+ Optional Grounded-SAM2 & Pose Binning)"]
    D --> E["Multi-Feature Vector (23 Scalars + 8-Bin EOH)\nSobel Fine/Coarse | Creases | Shi-Tomasi Corners\n64x64 2D FFT PSD & 1/f^beta | 5x5 Coherence\nOKLab L*/a*/b*/C* | Specular P99/P50 & Kurtosis"]
    E --> F["Stage 3: Setpoint Aggregator (N >= 3 per Jet)\nMedian + [p20, p80] Tolerance Bands\nCommitted JSON + Provenance URLs & SHA-256"]
    G["3D WebGL2 / Blender Candidate Render\nmedia/images/3d_aircraft_01..05_*.png"] --> H["Stage 4: Closed-Loop Render vs. Setpoint Critic\n5-Axis Sub-Scores (0..100) + Overall Score"]
    F --> H
    H --> I["Actionable Auto-Mutation Prescriptions\nsubdivision_pass_delta | panel_normal_depth_delta\nrivet_density_delta | albedo_saturation_scale\ncamo_contrast_scale | roughness_variance_delta\nspecular_env_intensity_delta"]
    I --> J["Aerospace 3D/PBR Engine Update\naerospace_detail_escalator.js\naerospace_pbr_2k_textures.js"]
    J -->|"Re-Render & Atomic Critic Rollback"| G
```

### Stage-by-Stage Engineering Breakdown

1. **Public-Domain Source Discovery (Zero API Keys Required):**
   - **NASA Images & Video Library API (`https://images-api.nasa.gov/search?q=...&media_type=image`):** 100% public-domain US Government flight-test photography from NASA Dryden / Armstrong Flight Research Center and Kennedy Space Center (e.g., `EC97-44295-114`, `EC98-44440-4` SR-71A/B).
   - **Wikimedia Commons API (`https://commons.wikimedia.org/w/api.php`):** Queries curated official in-flight categories (`Category:Lockheed SR-71 Blackbird in flight`, `Category:F-22 Raptor in flight`, `Category:F-35A Lightning II in flight`, `Category:F-35 Lightning II in flight`, `Category:Northrop Grumman B-2 Spirit in flight`, `Category:Grumman F-14 Tomcat in flight`) and prioritizes official DoD VIRIN-coded (`YYMMDD-F/N-...`) Public Domain / CC0 photographs from USAF Air Combat Command, Whiteman AFB 509th Bomb Wing, and US Navy carrier air wings.
   - **DVIDS Expansion Connector (`https://api.dvidshub.net/search`):** Optional Phase-2 connector for freshly released USAF/USN/USMC high-resolution public-affairs photography using identical VIRIN provenance and anti-CGI filtering.

2. **Strict Anti-CGI, Anti-Drawing & Pixel Sanity Firewall:**
   - **Metadata & Regex Firewall (`classify_photo_candidate`):** Hard-rejects `render`, `3d model`, `cgi`, `blender`, `drawing`, `diagram`, `blueprint`, `schematic`, `cutaway`, `icon`, `logo`, `stamp`, `patch`, `model kit`, `scale model`, `toy`, `illustration`, `svg`, `flight simulator`, `dcs world`, ground portraits/ceremonies (`administrator`, `thumbs-up`, `actors visit`, `flight suit`, `helmet`, `crewman`), and non-matching aircraft (`required_identity_tokens` prevents NASA camera metadata like `Lens: 35` from contaminating `f35`).
   - **Post-Download Computer-Vision Sanity Gate (`check_photo_pixel_sanity`):** Decodes every downloaded photo into RGB (`ffmpeg` -> binary P6 PPM pipe, with pure-Python PNG & macOS `sips` fallbacks) and rejects low-contrast flat graphics (`std < 0.045`), low-entropy logos (`entropy < 2.2 bits`), and archival monochrome/B&W film scans (`RGB channel spread P95 < 0.032`) so grayscale scans never distort OKLab color/chroma setpoints.
   - **Dual-Layer Deduplication:** Eliminates byte-identical duplicates via `SHA-256` AND near-duplicate crops/re-uploads via 64-bit perceptual difference hash (`dHash` Hamming distance `<= 6`).

3. **Foreground Airframe Masking & Pose-Binning Roadmap:**
   - **Tier 1 (Live Today — Zero Dependencies):** Estimates upper-sky, lower-horizon, and side-border backdrop prototypes in perceptual OKLab `(L*, a*, b*)`, combines color distance with smoothed Sobel edge affinity and a central elliptical spatial prior, and masks out render HUD overlays (`x < 0.43W, y >= 0.77H`) + bottom watermark margins.
   - **Tier 2 (Production Multi-Aircraft Upgrade):** Drop in **Grounded-SAM2** (`prompt="single primary military aircraft airframe"`) before Stage 2 extraction. This cleanly strips tanker aircraft (e.g., KC-135T refueling SR-71B), chase aircraft (e.g., T-38 alongside B-2A), and formation wingmen so 100% of extracted pixels belong exclusively to the target airframe.
   - **Tier 3 (Multi-View Pose Binning):** Bucket verified airframe masks by silhouette aspect ratio, dominant EOH wing-sweep angle, and optional DINOv2/CLIP viewpoint embeddings into four setpoint buckets — **`[Top/Planform | Side Profile | 3/4 Hero | Close-Up Macro]`** — so a 3/4 flight render is always scored strictly against 3/4 real photographs and macro texture plates against macro hangar/flight-line close-ups.

4. **Multi-Feature Computer-Vision Feature/Facet/Edge/Material Signature (`extract_photo_feature_signature`):**
   - **Facet & Edge Geometry:** Multi-scale Sobel edge density (`edge_density_fine` at stride 1, `edge_density_coarse` at stride 2 on 3x3 smoothed `L*`), top-5% sharp crease/ridge energy (`crease_ridge_energy_frac`), 8-bin **Edge Orientation Histogram (`edge_orientation_hist_8`)** at `22.5°` increments capturing wing-sweep / chine / sawtooth alignment, and 3x3 **Shi-Tomasi minimum-eigenvalue corner-junction density (`corner_density`)** measuring rivets, fasteners, hatches, and antenna mounts.
   - **Multi-Scale Spectral & Texture Richness:** Foreground-cropped 64×64 Hann-windowed **2D separable radix-2 FFT** radial power spectral density split into `spectral_band_low` (`r in [1, 4)`), `spectral_band_mid` (`r in [4, 14)`), `spectral_band_high` (`r in [14, 31]`), `micro_hf_ratio`, power-law roughness slope **`spectral_beta` (`1/f^β`)**, plus 5×5 **Structure-Tensor Anisotropy & Coherence (`mean_coherence`, `dominant_angle_deg`)**.
   - **Physical Material & Lighting Signature:** Exact Björn Ottosson **OKLab** foreground `oklab_L_median`, `oklab_L_iqr`, `oklab_chroma_median`, `oklab_chroma_p90`, `saturation_ratio_p90`, color-cast medians (`oklab_a_median`, `oklab_b_median`), linear-luminance specular dynamic range (`p99_to_p50_luma_ratio`), excess `highlight_kurtosis`, `shadow_depth_p05`, 64-bin `shannon_entropy_bits`, and 5×5 `rms_local_contrast`.

5. **Closed-Loop Auto-Mutation Prescription Engine (`evaluate_render_against_setpoint`):**
   - Scores every rendered image against the aircraft's `[p20, p80]` photographic band across 5 weighted axes:
     - `edge_facet_score` (`24%`)
     - `micro_texture_hf_score` (`24%`)
     - `material_chroma_score` (`22%`)
     - `specular_lighting_score` (`16%`)
     - `anisotropy_structure_score` (`14%`)
   - Maps every out-of-band deficit directly to concrete JSON parameter deltas (`subdivision_pass_delta`, `panel_normal_depth_delta`, `rivet_density_delta`, `camo_contrast_scale`, `albedo_saturation_scale`, `roughness_variance_delta`, `specular_env_intensity_delta`) ready to feed `aerospace_detail_escalator.js` and `aerospace_pbr_2k_textures.js` with automatic rollback whenever a candidate mutation decreases `real_photo_fidelity_score`.

---

## 2. Live Measured Benchmark: Pass-3 Fleet Renders vs. 20 Real NASA / USAF / US Navy Photographs

Executed live against NASA Images API (`images-api.nasa.gov`) and Wikimedia Commons API (`commons.wikimedia.org`) across **319 inspected candidates**, filtering down to **20 verified, deduplicated, full-color public-domain/open real exterior photographs (`N = 4` per aircraft)** and evaluating our existing Pass-3 renders (`media/images/3d_aircraft_01_sr71.png` .. `3d_aircraft_05_f14.png`).

- **Fleet Mean Real-Photo Fidelity Score (Pass-3 Baseline):** **`67.99 / 100.0`**
- **All 5 Aircraft Meet `N >= 3` Real-Photo Quorum:** **`True` (`20` verified real photos total)**
- **Committed Photo Bloat in Git Repo:** **`0 bytes`** (all 20 JPEGs stored in `~/.cache/teleion-photo-setpoints/`)

### 2.1 Per-Aircraft Fidelity Scoreboard & Top Real-Photo Deficits Caught

| Aircraft | Real Photos (`N`) | Overall (`0–100`) | Edge / Facet | Micro-HF | Material / Chroma | Specular | Anisotropy | Primary Real-Photo Deficits Caught by Critic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SR-71A** (`sr71`) | `4` (2 NASA, 2 USAF PD) | **65.38** | 78.62 | 87.41 | **24.35** | 86.49 | **45.24** | Blue chroma overshoot (`C* p90`: `0.1593` vs `[0.0419, 0.0709]`, `b*=-0.109`), overly uniform procedural ribbing (`coherence=0.933` vs `[0.793, 0.833]`), low fastener/hatch corners (`0.0659` vs `[0.1006, 0.1340]`), low sunlit glint dynamic range (`P99/P50=3.08` vs `[5.09, 14.34]`). |
| **F-22A** (`f22`) | `4` (4 USAF VIRIN) | **66.77** | 75.49 | **55.15** | **57.13** | **58.57** | 96.26 | Over-saturated blue camo tint (`C* p90`: `0.1037` vs `[0.0588, 0.0896]`, `b*=-0.0445` vs real neutral `-0.0027`), synthetic HF aliasing (`micro_hf=0.364` vs `0.164`, `beta=1.92` vs `2.30`), over-peaky specular hotspot (`P99/P50=9.61` vs `[2.50, 6.90]`), lower coarse structural crease contrast (`0.444` vs `[0.472, 0.537]`). |
| **F-35A** (`f35`) | `4` (4 USAF VIRIN PD) | **59.11** | 94.11 | **39.92** | **28.95** | **57.03** | 81.79 | Strong sunset/purple chroma bleed (`C* p90`: `0.1867` vs real muted Have Glass V `[0.0373, 0.0613]`), HF sawtooth/normal aliasing (`micro_hf=0.287` vs `[0.092, 0.125]`, `beta=1.73` vs `2.50`), overly glossy specular hotspots (`P99/P50=4.22` vs `[1.70, 3.22]`), high tonal spread (`L* IQR=0.315`). |
| **B-2A** (`b2`) | `4` (4 USAF 509th BW PD) | **78.73** | 96.50 | 83.08 | **49.01** | 82.48 | 83.20 | Navy-blue coating cast (`C* p90`: `0.1190` vs matte charcoal `[0.0297, 0.0742]`, `b*=-0.0570` vs `-0.0117`), excessive specular gloss (`P99/P50=5.65` vs matte stealth `[1.57, 4.53]`), uniform panel coherence (`0.896` vs `[0.686, 0.854]`). |
| **F-14D** (`f14`) | `4` (4 US Navy PD) | **69.95** | 75.71 | 69.57 | **50.63** | 78.45 | 81.37 | Large rivet/fastener/hatch deficit (`corner_density=0.0741` vs real Navy `[0.2456, 0.3424]`), missing fine panel seams (`edge_fine=0.291` vs `[0.348, 0.563]`) & weathered micro-contrast (`rms_contrast=0.064` vs `[0.100, 0.131]`), sunset chroma bleed (`C* p90=0.1859` vs gull-gray `[0.0360, 0.0687]`), harsh specular kurtosis (`4.98` vs `[-0.82, 1.07]`). |
| **Fleet Mean** | **`20` Verified Real Photos** | **67.99** | **84.09** | **67.03** | **42.01** | **72.60** | **77.57** | **#1 Fleet-Wide Finding:** All 5 Pass-3 renders over-saturate airframe coatings in OKLab (`Material/Chroma mean = 42.01`) and exhibit overly uniform procedural striping (`mean_coherence`) or missing fastener/weathering micro-contrast compared to real military/NASA photography. |

### 2.2 Actionable Consolidated Engine Auto-Mutation Prescriptions

Emitted directly by Stage 4 into `benchmarks/real_photo_aerospace_setpoints.json` (`render_evaluations.<id>.consolidated_engine_deltas`) for closed-loop consumption by `aerospace_detail_escalator.js` and `aerospace_pbr_2k_textures.js`:

| Aircraft | `subdivision_pass_delta` | `panel_normal_depth_delta` | `rivet_density_delta` | `camo_contrast_scale` | `albedo_saturation_scale` | `roughness_variance_delta` | `specular_env_intensity_delta` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SR-71A** | `0` | `-0.240` | `+0.387` | `1.000` | **`0.336`** | `+0.220` | `+0.253` |
| **F-22A** | `+1` | `-0.117` | `0.000` | `1.415` | **`0.678`** | `+0.320` | `-0.286` |
| **F-35A** | `0` | `-0.240` | `0.000` | `0.840` | **`0.300`** | `+0.300` | `-0.288` |
| **B-2A** | `0` | `-0.240` | `0.000` | `0.840` | **`0.495`** | `+0.300` | `-0.253` |
| **F-14D** | `+1` | `+0.081` | **`+0.721`** | `1.160` | **`0.300`** | `+0.475` | `-0.220` |

### 2.3 Verified Real-Photo Provenance Manifest (20 Public-Domain / Open Photos)

Full provenance URLs, licenses, resolutions, 64-bit `dHash`, and 64-hex `SHA-256` digests are locked in `benchmarks/real_photo_aerospace_setpoints.json`:

- **SR-71A (`sr71`):** NASA `EC97-44295-114` (`7dbf60f1069e`), NASA `EC98-44440-4` (`a4a3100cf228`), Wikimedia USAF PD `File:Blackbird in Flight.jpg` (`d25f393ee130`), Wikimedia USAF PD `File:KC-135T refuels SR-71B in 1995.jpg` (`f65b031ee332`).
- **F-22A (`f22`):** Wikimedia USAF PD `File:100217-F-4684-266 (4367744565).jpg` (`c92882864b87`), USAF PD `File:120327-F-MQ656-280 - Flickr - Official U.S. Air Force.jpg` (`b02ce188cf61`), USAF VIRIN `File:130301-F-MQ656-747 (8522188299).jpg` (`243770c33560`), USAF PD `File:131023-F-GR156-273 (10479596403).jpg` (`75d3503932b8`).
- **F-35A (`f35`):** Wikimedia USAF PD `File:130516-F-BU402-566 (8793397581).jpg` (`0999c23d8f96`), USAF PD `File:134th Fighter Squadron – Lockheed Martin F-35A Z-FV494...` (`47759887428a`), USAF PD `File:150902-F-LS255-015 (20622510284).jpg` (`0a012207fedc`), USAF PD `File:170330-F-OD616-0073.jpg` (`e8838cf0fd6c`).
- **B-2A (`b2`):** Wikimedia USAF PD `File:120102-F-IT949-001 - Flickr - Official U.S. Air Force.jpg` (`e8947b80363b`), USAF PD `File:2017 Scott AFB Centennial Air Show 170611-F-OH119-235.jpg` (`49711144960f`), USAF PD `File:28 days in Global Strike (12839047444).jpg` (`be17bea2bfc8`), USAF PD `File:28 days in Global Strike 140220-F-RH756-590.jpg` (`1aa986b05cac`).
- **F-14D (`f14`):** Wikimedia US Navy PD `File:US Navy 020916-N-1058W-019 F-14's fly over USS San Jacinto...` (`66dc7909370a`), US Navy PD `File:A Fighter Squadron 32 (VF-32) F-14A Tomcat aircraft...` (`f2fa00d30bf0`), US Navy PD `File:F-14 Tomcats, A-7E Corsairs and S-3 Viking...` (`2a37f4f7ea90`), US Navy PD `File:AIM-54 6 Pack.jpg` (`94251abb5c75`).

---

## 3. Running the Harness & Continuous Watch Automation

### 3.1 One-Command Live & Offline CLI Usage

```bash
# 1. Live public-domain scan (NASA + Wikimedia Commons) & critique against renders
python3 vision_fidelity/real_photo_reference_harness.py \
  --scan-live \
  --aircraft sr71,f22,f35,b2,f14 \
  --max-photos 4 \
  --compare-dir media/images \
  --out benchmarks/real_photo_aerospace_setpoints.json

# 2. Fast 100% offline replay using local ~/.cache/teleion-photo-setpoints (zero network)
python3 vision_fidelity/real_photo_reference_harness.py \
  --offline \
  --aircraft sr71,f22,f35,b2,f14 \
  --compare-dir media/images \
  --out benchmarks/real_photo_aerospace_setpoints.json

# 3. Run deterministic offline unit test suite
python3 -B -m unittest -v tests/test_real_photo_reference_harness.py
```

### 3.2 Scheduled Continuous Scanning via `cron` (Zero API Keys, Zero Git Bloat)

Keep downloaded reference JPEGs strictly outside git (`~/.cache/teleion-photo-setpoints`) and refresh the lightweight mathematical setpoint JSON (`benchmarks/real_photo_aerospace_setpoints.json`) on a weekly cadence:

```cron
# Every Sunday at 03:30 local time: refresh NASA/USAF/USN real-photo setpoints & re-score renders
30 3 * * 0 cd "$HOME/projects/teleion-quadtree-hyperrealism" && \
  /usr/bin/env python3 vision_fidelity/real_photo_reference_harness.py \
    --scan-live \
    --aircraft sr71,f22,f35,b2,f14 \
    --max-photos 6 \
    --cache-dir "$HOME/.cache/teleion-photo-setpoints" \
    --compare-dir media/images \
    --out benchmarks/real_photo_aerospace_setpoints.json \
    >> "$HOME/.cache/teleion-photo-setpoints/cron.log" 2>&1
```

### 3.3 Native macOS `launchd` LaunchAgent (Recommended on macOS)

Save as `~/Library/LaunchAgents/com.teleion.aerospace-photo-setpoints.plist` (replace `$HOME` at install time with `sed` so no personal home path is hardcoded in version control):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.teleion.aerospace-photo-setpoints</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string>
    <string>-lc</string>
    <string>cd "$HOME/projects/teleion-quadtree-hyperrealism" &amp;&amp; python3 vision_fidelity/real_photo_reference_harness.py --scan-live --aircraft sr71,f22,f35,b2,f14 --max-photos 6 --compare-dir media/images --out benchmarks/real_photo_aerospace_setpoints.json</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Weekday</key>
    <integer>0</integer>
    <key>Hour</key>
    <integer>3</integer>
    <key>Minute</key>
    <integer>30</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>/tmp/teleion_photo_setpoints.out.log</string>
  <key>StandardErrorPath</key>
  <string>/tmp/teleion_photo_setpoints.err.log</string>
</dict>
</plist>
```

Load & verify with:

```bash
launchctl load -w "$HOME/Library/LaunchAgents/com.teleion.aerospace-photo-setpoints.plist"
launchctl start com.teleion.aerospace-photo-setpoints
```

---

## 4. Closed-Loop Optimization Contract (Connecting Setpoints to 3D Asset Escalation)

When iterating an aircraft asset (Pass 3 -> Pass 4 -> Pass 5):
1. Read `render_evaluations.<aircraft_id>.consolidated_engine_deltas` from `benchmarks/real_photo_aerospace_setpoints.json`.
2. Apply the emitted deltas to `aerospace_detail_escalator.js` (`subdivision_pass_delta`, `rivet_density_delta`) and `aerospace_pbr_2k_textures.js` (`albedo_saturation_scale`, `panel_normal_depth_delta`, `camo_contrast_scale`, `roughness_variance_delta`, `specular_env_intensity_delta`).
3. Re-render the candidate showcase PNG + 3 macro crops (`Cockpit`, `Exhaust`, `Grazing Skin`).
4. Re-run `real_photo_reference_harness.py --offline --compare-dir media/images`.
5. **Atomic Rollback Gate:** Commit the parameter mutation ONLY if `real_photo_fidelity_score` improves monotonically AND no single sub-axis regresses by more than `3.0` points.

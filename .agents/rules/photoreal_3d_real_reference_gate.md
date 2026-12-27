---
description: Mandatory Anti-Toy 3D, High-Polygon Escalation, and Real-Photo / Real-Video Reference Fidelity Gate (AP-R01 to AP-R07)
---

# Non-Negotiable Real-Reference 3D & Cinema Fidelity Rules (`AP-R01`–`AP-R07`)

Never ship under-detailed, primitive-looking, toy-like, or flat-environment 3D models, games, or videos. Every 3D vehicle, aircraft, machine, architecture, or character asset MUST pass all seven rules below before being declared done:

1. **`AP-R01` — Hero Polygon & Structural Sub-Assembly Floor:**
   - Hero 3D vehicles/aircraft/machines MUST reach **`>= 75,000` triangles** (target `120K–250K+` via iterative Pass 1→5 curvature subdivision) AND contain **`>= 35` discrete structural sub-assemblies** AND **`>= 1,500` instanced surface fasteners/rivets** (or equivalent procedural micro-geometry). Never stop at `5K–20K` triangle blockouts.
2. **`AP-R02` — Glazed Transparent Interiors & Articulated Mechanical Sub-Parts:**
   - Never ship opaque painted blobs for cockpits/cabins. Canopies/windshields MUST be physically transmissive/tinted Fresnel glass revealing a sculpted 3D interior (tub, seats, glowing HUD/instruments, pilot/controls, CNC frame & hinges).
   - Jet nozzles, engines, wheels, and joints MUST use multi-part articulated geometry (`>= 16` individual overlapping iris nozzle petals, inner ceramic liners, actuator rods, and recessed spinning turbine/compressor blades inside ducts).
3. **`AP-R03` — Multi-Channel 2K PBR + Micro-Detail Stacking + Realistic Palette Discipline:**
   - Hero skins MUST use **`>= 2048×2048`** resolution across **`>= 4` PBR channels** (`Albedo + Sobel/Bevel Normal + Roughness + Metalness/AO`) derived from a shared physical height/panel/rivet stack, PLUS a **`>= 8×` runtime tiled micro-detail normal map** and **GPU `dFdx/dFdy` Toksvig/LEADR** anti-firefly roughness broadening.
   - Ban loud cartoonish camo blotches: match authentic real-world desaturated metallic/composite sheen, bevelled panel grooves, low-vis stencils, airflow oil streaks, heat-tarnish bluing, and leading-edge erosion.
4. **`AP-R04` — Real-World Environment Complexity Floor (Zero Flat Boxes / Sine Grids):**
   - Never place hero 3D models over flat grey carrier rectangles, simple 1D sine-grid oceans, or stretched-stripe canyon walls.
   - Oceans MUST use multi-octave **GLSL Gerstner waves + capillary ripples + Fresnel sky/sun glitter** (`>= 50,000` tris); canyons/terrain MUST use **multi-octave ridged geometry (`>= 75,000` tris) + world-space triplanar rock/snow/scree PBR shaders**; landmark structures (carriers, hangars, stadiums) MUST be detailed multi-part 3D assemblies (`>= 10,000` tris).
5. **`AP-R05` — Mandatory Real-Photo Reference Setpoint Critic (`real_photo_reference_harness.py`):**
   - Before shipping, scan/load public-domain real photographs (NASA Images API, Wikimedia Commons, DVIDS — strictly filtering out CGI/drawings) and score every 3D hero render against the real-photo setpoint target across:
     - Edge/Facet density & orientation histogram
     - High-frequency `1/f^β` spectral richness
     - OKLab chroma/saturation envelope (blocking cartoon overshoot)
     - Specular highlight dynamic range (`P99/P50` & kurtosis)
     - Structure-tensor directional anisotropy
   - Any render scoring `< 75/100` triggers mandatory iterative escalation using the emitted auto-mutation prescription JSON.
6. **`AP-R06` — Mandatory Real-Video Temporal Motion & Shimmer Critic (`real_reference_fidelity_gate.py`):**
   - Rendered 3D MP4s MUST pass both `antipattern_gate.py --scan-video` (`0 blocks / 0 warns`, zero robotic TTS, `720p24+` CFR `yuv420p` `+faststart`) AND temporal motion/shimmer verification against real public-domain reference video envelopes (smooth telephoto inertia, zero pixel-pop shimmer, zero black/frozen frames).
7. **`AP-R07` — Mandatory 3-Macro Visual Inspection & Atomic Rollback Loop:**
   - Never judge a 3D asset from a distant wide shot alone. Before completion, capture and visually inspect **3 close-up macro renders** (`Cockpit/Interior Macro`, `Exhaust/Mechanical Joint Macro`, `Grazing-Light Skin/Rivet Macro`) alongside `Hero 3/4` and `Environment Wide`.
   - Log every iteration to the persistent learning ledger and atomically roll back any change that lowers the composite real-reference fidelity score.

## Enforcement Gate Command

```bash
python3 "$HOME/projects/teleion-quadtree-hyperrealism/vision_fidelity/real_reference_fidelity_gate.py" \
  --audit-json <asset_audit.json> \
  --setpoints-json "$HOME/projects/teleion-quadtree-hyperrealism/benchmarks/real_photo_aerospace_setpoints.json" \
  --render-dir <renders_dir> \
  --video-dir <videos_dir>
```

Zero `BLOCK` findings (`exit 0`) are required before declaring any 3D asset, game, or video complete.

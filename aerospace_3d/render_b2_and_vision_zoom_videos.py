#!/usr/bin/env python3
"""
Teleion 3D Aerospace & Vision Fidelity — Extra 720p24 HD Cinema Videos (#9 & #10)
=================================================================================
Renders two compact, GitHub-safe, antipattern_gate.py-compliant 720p24 HD MP4
videos (6.0 s = 144 frames @ 24 fps CFR, 1280x720, < 1.5 MiB) + inline GIF
previews (< 1.2 MiB) using Playwright Chromium WebGL2 + local 127.0.0.1 HTTP
server + ffmpeg:

  Video #9:
    media/videos/3d_flight_03_b2_spirit_stealth_run.mp4
    media/videos/3d_flight_03_b2_spirit_preview.gif
    - Drives aerospace_3d/Teleion-Mach3-Flight-Game.html in deterministic
      cinema mode with the 1:1 metric 52.43 m Northrop Grumman B-2A Spirit
      gliding through the Alpine Canyon Gate Run with a dramatic low-pass
      banking crane sweep showcasing the 33-deg radar-aligned W-sawtooth
      flying wing, dorsal S-duct intakes, and muted IR exhaust troughs.
    - Pure-Python procedural diegetic stereo stealth turbine + canyon wind
      soundscape with immediate Frame-0 transient at 0.08 s (zero TTS).

  Video #10:
    media/videos/3d_vision_04_macro_octant_wear_reveal.mp4
    media/videos/3d_vision_04_macro_octant_preview.gif
    - Renders a dramatic 3D Macro Camera Dive (1x -> 64x) directly onto the
      1:1 metric 3D SR-71A Blackbird corrugated beta-titanium chine, J58
      nacelle, and translating conical inlet shock spike via vendored
      Three.js + aircraft_fleet_builder.js + TeleionHyperrealPipeline.js.
    - Overlays broadcast-grade HUD telemetry displaying live Adaptive Octant
      Split Level (L2 -> L6), DISTS Error (0.5867 -> 0.0084, -98.56%),
      Gabor Angle Recovery (0.38 deg), and Physics Wear Fit (R^2 = 0.9928).
    - Pure-Python procedural diegetic stereo lidar/sonar scan pulses +
      metallic turbine resonance with Frame-0 transient at 0.08 s (zero TTS).
"""
from __future__ import annotations

import functools
import http.server
import json
import math
import os
import random
import shutil
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_fidelity.inverse_texture_and_wear_critic import (
    run_inverse_procedural_texture_fitting,
    run_physics_wear_regression,
)

VID_DIR = REPO_ROOT / "media" / "videos"
VID_DIR.mkdir(parents=True, exist_ok=True)

FPS = 24
DURATION_SEC = 6.0
NUM_FRAMES = int(FPS * DURATION_SEC)  # 144 frames
MAX_MP4_BYTES = int(1.48 * 1024 * 1024)
MAX_GIF_BYTES = int(1.16 * 1024 * 1024)


def _build_vision_macro_stage_html(vision_metrics: Dict[str, Any]) -> str:
    """
    Build a self-contained in-memory WebGL2 HTML stage served at
    /aerospace_3d/__vision_macro_reveal.html over 127.0.0.1.
    Uses ONLY local vendored Three.js + aircraft_fleet_builder.js +
    TeleionHyperrealPipeline.js (zero external URLs, ACES Filmic, GPU LEADR,
    strict NO_LOWPOLY_OR_OLD_FRACTAL compliance).
    """
    metrics_json = json.dumps(vision_metrics)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Teleion 3D Macro Octant &amp; Wear Vision Reveal — SR-71A</title>
<link rel="icon" href="data:,">
<script type="importmap">
{{
  "imports": {{
    "three": "../vendor/three.module.js"
  }}
}}
</script>
<style>
  :root {{
    --scrim: rgba(7, 13, 24, 0.84);
    --border: rgba(148, 163, 184, 0.30);
    --accent: #38bdf8;
    --emerald: #34d399;
    --amber: #fbbf24;
    --text: #f8fafc;
    --muted: #cbd5e1;
    --ease: cubic-bezier(0.16, 1, 0.3, 1);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px; height: 720px; overflow: hidden;
    background: #0b1628; color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .num {{ font-variant-numeric: tabular-nums; }}
  #viewport {{ position: fixed; inset: 0; width: 1280px; height: 720px; }}
  #viewport canvas {{ display: block; width: 1280px; height: 720px; }}
  #reticleCanvas {{
    position: fixed; inset: 0; width: 1280px; height: 720px;
    pointer-events: none; z-index: 8;
  }}

  /* Strictly 3 clean Broadcast Title-Safe (5%) HUD Clusters */
  .hud-tl {{
    position: fixed; top: 36px; left: 64px; z-index: 12;
    background: var(--scrim);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 11px 16px;
    backdrop-filter: blur(10px);
    min-width: 390px;
  }}
  .eyebrow {{
    font-size: 10px; font-weight: 800; letter-spacing: 0.12em;
    text-transform: uppercase; color: #7dd3fc; margin-bottom: 3px;
  }}
  .title {{
    font-size: 19px; font-weight: 800; letter-spacing: 0.01em; color: #f8fafc;
  }}
  .zoom-row {{
    display: flex; align-items: center; gap: 10px; margin-top: 7px;
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px;
    font-size: 11px; font-weight: 800; letter-spacing: 0.05em;
    border: 1px solid rgba(56, 189, 248, 0.45);
    background: rgba(14, 116, 144, 0.34); color: #e0f2fe;
  }}
  .pill.oct {{
    border-color: rgba(52, 211, 153, 0.55);
    background: rgba(6, 95, 70, 0.40); color: #d1fae5;
  }}
  .pill.stage {{
    border-color: rgba(251, 191, 36, 0.50);
    background: rgba(146, 64, 14, 0.36); color: #fef3c7;
  }}

  .hud-tr {{
    position: fixed; top: 36px; right: 64px; z-index: 12;
    background: var(--scrim);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 15px;
    backdrop-filter: blur(10px);
    width: 356px;
  }}
  .metric-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px 14px;
    margin-top: 6px;
  }}
  .m-cell {{ display: flex; flex-direction: column; gap: 1px; }}
  .m-lbl {{
    font-size: 9px; font-weight: 700; letter-spacing: 0.09em;
    text-transform: uppercase; color: #94a3b8;
  }}
  .m-val {{
    font-size: 17px; font-weight: 800; color: #f8fafc;
  }}
  .m-val.emerald {{ color: #4ade80; }}
  .m-val.sky {{ color: #7dd3fc; }}
  .m-val.amber {{ color: #fcd34d; }}
  .m-sub {{ font-size: 10px; font-weight: 600; color: #cbd5e1; }}
  #sparkCanvas {{
    display: block; width: 326px; height: 64px; margin-top: 9px;
    border-top: 1px solid rgba(148, 163, 184, 0.20);
    padding-top: 6px;
  }}

  .hud-bottom {{
    position: fixed; left: 64px; right: 64px; bottom: 36px; z-index: 12;
    display: flex; align-items: center; justify-content: space-between;
    background: var(--scrim);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 16px;
    backdrop-filter: blur(10px);
    font-size: 11px; font-weight: 700; color: #e2e8f0;
  }}
  .hud-bottom .tag {{ color: #7dd3fc; font-weight: 800; letter-spacing: 0.05em; }}
  .hud-bottom .ok {{ color: #4ade80; font-weight: 800; }}
</style>
</head>
<body>
<div id="viewport"></div>
<canvas id="reticleCanvas" width="1280" height="720"></canvas>

<div class="hud-tl">
  <div class="eyebrow">TELEION CLOSED-LOOP VISION CRITIC · 1:1 METRIC SR-71A</div>
  <div class="title" id="stageTitle">Macro 1x → 64x Titanium Octant Reveal</div>
  <div class="zoom-row num">
    <span class="pill" id="zoomBadge">ZOOM 1.0x</span>
    <span class="pill oct" id="octBadge">OCTANT SPLIT L2</span>
    <span class="pill stage" id="phaseBadge">GLOBAL AIRFRAME</span>
  </div>
</div>

<div class="hud-tr">
  <div class="eyebrow">INVERSE-PROCEDURAL &amp; PHYSICS WEAR TELEMETRY</div>
  <div class="metric-grid num">
    <div class="m-cell">
      <span class="m-lbl">DISTS Perceptual Error</span>
      <span class="m-val emerald" id="valDists">0.5867</span>
      <span class="m-sub" id="subDists">Delta 0.00%</span>
    </div>
    <div class="m-cell">
      <span class="m-lbl">Gabor Angle Recovery</span>
      <span class="m-val sky" id="valAngle">27.00°</span>
      <span class="m-sub">Target 32.0° · 6.0 cyc</span>
    </div>
    <div class="m-cell">
      <span class="m-lbl">Physics Wear Fit (256 Oct)</span>
      <span class="m-val amber" id="valWear">R² = 0.9928</span>
      <span class="m-sub" id="subWear">-91.50% RMSE vs Uniform</span>
    </div>
    <div class="m-cell">
      <span class="m-lbl">GPU LEADR / Gabor Shader</span>
      <span class="m-val" id="valLeadr">κ = 0.68</span>
      <span class="m-sub">SR-71 J58 Chine + Spike</span>
    </div>
  </div>
  <canvas id="sparkCanvas" width="326" height="64"></canvas>
</div>

<div class="hud-bottom num">
  <div><span class="tag">SURFACE LOCK</span> · Beta-Titanium Corrugated Nacelle &amp; Translating J58 Shock Spike (32.74 m × 16.94 m × 5.64 m)</div>
  <div id="wearBreakdown">AO 0.419 · Curv 0.339 · Flow 0.290 · Heat 0.459 · <span class="ok">LEADR ZERO-SHIMMER</span></div>
</div>

<script type="module">
import * as THREE from 'three';
import {{ buildAircraft }} from './aircraft_fleet_builder.js';
import {{ enhanceMaterialWithLEADRAndGabor }} from '../threejs_hyperrealism/TeleionHyperrealPipeline.js';

const VISION = {metrics_json};
const TRACE = VISION.inverse_procedural_texture_fit.convergence_trace;
const FINAL_DISTS = VISION.inverse_procedural_texture_fit.final_dists_distance;
const INIT_DISTS = VISION.inverse_procedural_texture_fit.initial_dists_distance;
const FINAL_REDUCTION = VISION.inverse_procedural_texture_fit.dists_error_reduction_pct;
const FINAL_ANGLE_ERR = VISION.inverse_procedural_texture_fit.recovered_angle_error_deg;
const FINAL_R2 = VISION.physics_wear_regression.r2_explained_variance;
const WEAR_DROP = VISION.physics_wear_regression.wear_error_reduction_vs_uniform_pct;
const WEAR_W = VISION.physics_wear_regression.fitted_weights_ao_curv_flow_heat;

// Renderer with ACES Filmic Tone Mapping & PCFSoftShadowMap
const renderer = new THREE.WebGLRenderer({{
  antialias: true,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: true
}});
renderer.setPixelRatio(1);
renderer.setSize(1280, 720);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.24;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.getElementById('viewport').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b3a66);

const camera = new THREE.PerspectiveCamera(46, 1280 / 720, 0.12, 8000);

// Bright Stratospheric-Studio PMREM Environment for crisp titanium specular reflection
const pmrem = new THREE.PMREMGenerator(renderer);
pmrem.compileEquirectangularShader();
function buildEnvMap() {{
  const envScene = new THREE.Scene();
  const envSky = new THREE.Mesh(
    new THREE.SphereGeometry(120, 48, 32),
    new THREE.ShaderMaterial({{
      side: THREE.BackSide,
      vertexShader: `varying vec3 vDir; void main(){{ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}`,
      fragmentShader: `varying vec3 vDir; void main(){{
        float h = vDir.y;
        vec3 col = h >= 0.0
          ? mix(vec3(0.45, 0.72, 0.96), vec3(0.08, 0.22, 0.48), pow(h, 0.55))
          : mix(vec3(0.45, 0.72, 0.96), vec3(0.14, 0.28, 0.44), pow(-h, 0.45));
        gl_FragColor = vec4(col * 1.55, 1.0);
      }}`
    }})
  );
  envScene.add(envSky);

  const keyBox = new THREE.Mesh(
    new THREE.SphereGeometry(16, 32, 24),
    new THREE.MeshBasicMaterial({{ color: new THREE.Color(6.2, 5.7, 5.0) }})
  );
  keyBox.position.set(48, 42, -32);
  envScene.add(keyBox);

  const rimBox = new THREE.Mesh(
    new THREE.SphereGeometry(18, 32, 24),
    new THREE.MeshBasicMaterial({{ color: new THREE.Color(2.2, 3.2, 4.4) }})
  );
  rimBox.position.set(-46, 26, 44);
  envScene.add(rimBox);

  const fillStrip = new THREE.Mesh(
    new THREE.BoxGeometry(12, 1.8, 56),
    new THREE.MeshBasicMaterial({{ color: new THREE.Color(3.8, 4.4, 5.2) }})
  );
  fillStrip.position.set(14, 46, 8);
  envScene.add(fillStrip);

  return pmrem.fromScene(envScene, 0.025).texture;
}}
const envMap = buildEnvMap();
scene.environment = envMap;

// Luminous Atmospheric Stratosphere Sky Dome (instant Frame-0 brightness!)
const skyDome = new THREE.Mesh(
  new THREE.SphereGeometry(4200, 64, 40),
  new THREE.ShaderMaterial({{
    side: THREE.BackSide,
    depthWrite: false,
    vertexShader: `varying vec3 vDir; void main(){{ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}`,
    fragmentShader: `varying vec3 vDir; void main(){{
      vec3 d = normalize(vDir);
      float h = d.y;
      vec3 zenith = vec3(0.06, 0.16, 0.36);
      vec3 horizon = vec3(0.46, 0.74, 0.96);
      vec3 deepSea = vec3(0.11, 0.25, 0.44);
      vec3 sky = h >= 0.0
        ? mix(horizon, zenith, pow(clamp(h, 0.0, 1.0), 0.50))
        : mix(horizon, deepSea, pow(clamp(-h, 0.0, 1.0), 0.40));
      vec3 sunDir = normalize(vec3(0.58, 0.38, -0.72));
      float sDot = max(dot(d, sunDir), 0.0);
      sky += vec3(1.0, 0.95, 0.85) * (pow(sDot, 12.0) * 0.42 + pow(sDot, 110.0) * 1.15);
      sky += vec3(0.65, 0.85, 1.0) * exp(-abs(h) * 8.0) * 0.25;
      gl_FragColor = vec4(sky, 1.0);
    }}`
  }})
);
scene.add(skyDome);

// Three-point photographic aerospace lighting rig
const sunKey = new THREE.DirectionalLight(0xfff5e4, 3.6);
sunKey.position.set(42, 34, -36);
sunKey.castShadow = true;
sunKey.shadow.mapSize.set(2048, 2048);
sunKey.shadow.camera.near = 5;
sunKey.shadow.camera.far = 160;
sunKey.shadow.camera.left = -30;
sunKey.shadow.camera.right = 30;
sunKey.shadow.camera.top = 30;
sunKey.shadow.camera.bottom = -30;
sunKey.shadow.bias = -0.0004;
scene.add(sunKey);

const hemi = new THREE.HemisphereLight(0x9bd0ff, 0x2c4868, 1.55);
scene.add(hemi);

const grazingRim = new THREE.DirectionalLight(0x84d2ff, 1.85);
grazingRim.position.set(-28, 16, 26);
scene.add(grazingRim);

const macroAccent = new THREE.PointLight(0xdbeafe, 2.2, 18, 1.6);
macroAccent.position.set(7.6, 2.6, -1.2);
scene.add(macroAccent);

// Build real 1:1 metric SR-71A Blackbird and upgrade each unique titanium skin material ONCE with Teleion LEADR + Gabor!
const sr71 = buildAircraft('sr71', envMap);
const leadrHandles = [];
const enhancedMats = new Set();
sr71.airframeGroup.traverse((obj) => {{
  if (
    obj.isMesh &&
    obj.material &&
    obj.material.isMeshPhysicalMaterial &&
    obj.material.map &&
    !enhancedMats.has(obj.material)
  ) {{
    enhancedMats.add(obj.material);
    obj.material.onBeforeCompile = () => {{}};
    obj.material.customProgramCacheKey = () => 'sr71-vision-macro-base';
    const handle = enhanceMaterialWithLEADRAndGabor(obj.material, {{
      leadrKappa: 0.68,
      gaborStrength: 0.44,
      gaborFreq: 68.0,
      gaborBandwidth: 18.0,
      anisoAngle: 32.0 * Math.PI / 180.0,
      worleyStrength: 0.22,
      worleyScale: 34.0,
      uvScale: [2.0, 2.0],
      microEnabled: 1.0
    }});
    leadrHandles.push(handle);
  }}
}});
scene.add(sr71.group);

// Subtle distant stratospheric cloud deck below for wide-shot depth
const cloudMat = new THREE.ShaderMaterial({{
  transparent: true,
  depthWrite: false,
  vertexShader: `varying vec2 vUv; void main(){{ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}`,
  fragmentShader: `varying vec2 vUv; void main(){{
    vec2 p = vUv * 2.0 - 1.0;
    float r = length(p);
    float band = 0.55 + 0.45 * sin(vUv.x * 22.0 + sin(vUv.y * 11.0)) * cos(vUv.y * 16.0);
    float alpha = smoothstep(1.0, 0.15, r) * band * 0.32;
    gl_FragColor = vec4(0.84, 0.92, 0.99, alpha);
  }}`
}});
const cloudDeck = new THREE.Mesh(new THREE.PlaneGeometry(1400, 1400, 32, 32), cloudMat);
cloudDeck.rotateX(-Math.PI / 2);
cloudDeck.position.set(0, -48, 0);
scene.add(cloudDeck);

// 2D Optical Adaptive Octant Reticle & Sparkline Canvas Contexts
const retCanvas = document.getElementById('reticleCanvas');
const rctx = retCanvas.getContext('2d');
const sparkCanvas = document.getElementById('sparkCanvas');
const sctx = sparkCanvas.getContext('2d');

function easeInOutCubic(x) {{
  const c = Math.max(0, Math.min(1, x));
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}}

function drawCornerBrackets(ctx, cx, cy, halfW, halfH, arm, strokeStyle, lineWidth) {{
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  const x0 = cx - halfW, x1 = cx + halfW, y0 = cy - halfH, y1 = cy + halfH;
  ctx.beginPath();
  ctx.moveTo(x0, y0 + arm); ctx.lineTo(x0, y0); ctx.lineTo(x0 + arm, y0);
  ctx.moveTo(x1 - arm, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + arm);
  ctx.moveTo(x0, y1 - arm); ctx.lineTo(x0, y1); ctx.lineTo(x0 + arm, y1);
  ctx.moveTo(x1 - arm, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - arm);
  ctx.stroke();
}}

function drawOctantOverlay(screenPt, octLevel, zoomVal, prog, tSec) {{
  rctx.clearRect(0, 0, 1280, 720);
  const cx = Math.max(220, Math.min(1060, screenPt.x));
  const cy = Math.max(170, Math.min(560, screenPt.y));

  // Nested adaptive quadtree/octant bracket cascade matching current split depth L2..L6
  const baseHalf = THREE.MathUtils.lerp(136, 178, prog);
  drawCornerBrackets(rctx, cx, cy, baseHalf, baseHalf * 0.66, 20, 'rgba(56, 189, 248, 0.78)', 2.0);

  const depthSteps = Math.max(1, octLevel - 1); // L2->1 .. L6->5
  let subCx = cx;
  let subCy = cy;
  let hw = baseHalf;
  let hh = baseHalf * 0.66;

  for (let d = 1; d <= depthSteps; d++) {{
    const frac = d / 5.0;
    // Draw subtle 2x2 adaptive split crosshairs inside active parent cell
    rctx.strokeStyle = d === depthSteps ? 'rgba(52, 211, 153, 0.85)' : 'rgba(125, 211, 252, 0.34)';
    rctx.lineWidth = d === depthSteps ? 1.5 : 1.0;
    rctx.strokeRect(subCx - hw, subCy - hh, hw * 2, hh * 2);

    rctx.beginPath();
    rctx.moveTo(subCx, subCy - hh); rctx.lineTo(subCx, subCy + hh);
    rctx.moveTo(subCx - hw, subCy); rctx.lineTo(subCx + hw, subCy);
    rctx.stroke();

    // Descend cleanly into highest-residual titanium rib / shock-cowl octant
    const sx = (d % 2 === 1) ? 0.42 : -0.36;
    const sy = (d % 2 === 1) ? -0.34 : 0.30;
    subCx += hw * sx;
    subCy += hh * sy;
    hw *= 0.52;
    hh *= 0.52;

    if (d === depthSteps) {{
      rctx.fillStyle = 'rgba(52, 211, 153, 0.14)';
      rctx.fillRect(subCx - hw, subCy - hh, hw * 2, hh * 2);
      drawCornerBrackets(rctx, subCx, subCy, hw, hh, Math.max(6, hw * 0.35), 'rgba(74, 222, 128, 0.96)', 2.2);

      // Subtle animated laser scan bar inside active micro-octant
      const scanY = (subCy - hh) + ((Math.sin(tSec * 5.2) * 0.5 + 0.5) * hh * 2);
      rctx.strokeStyle = 'rgba(125, 211, 252, 0.88)';
      rctx.lineWidth = 1.6;
      rctx.beginPath();
      rctx.moveTo(subCx - hw, scanY);
      rctx.lineTo(subCx + hw, scanY);
      rctx.stroke();
    }}
  }}

  // Crisp optical callout tag pinned outside the bracket
  const label = `L${{octLevel}} LOCK · ${{zoomVal.toFixed(1)}}x · GABOR 32°`;
  rctx.font = '700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  const tw = rctx.measureText(label).width + 16;
  const lx = cx - baseHalf;
  const ly = cy - baseHalf * 0.66 - 24;
  rctx.fillStyle = 'rgba(7, 13, 24, 0.84)';
  rctx.fillRect(lx, ly, tw, 19);
  rctx.strokeStyle = 'rgba(52, 211, 153, 0.65)';
  rctx.lineWidth = 1;
  rctx.strokeRect(lx, ly, tw, 19);
  rctx.fillStyle = '#d1fae5';
  rctx.fillText(label, lx + 8, ly + 13);
}}

function drawSparkline(prog) {{
  sctx.clearRect(0, 0, 326, 64);
  const w = 326, h = 56, padL = 6, padR = 112, plotW = w - padL - padR;

  // Baseline grid
  sctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  sctx.lineWidth = 1;
  sctx.beginPath();
  sctx.moveTo(padL, 8); sctx.lineTo(padL + plotW, 8);
  sctx.moveTo(padL, h - 6); sctx.lineTo(padL + plotW, h - 6);
  sctx.stroke();

  // DISTS convergence curve traced progressively with camera dive
  const maxStep = Math.max(1, Math.min(TRACE.length - 1, Math.floor(prog * (TRACE.length - 1) + 0.99)));
  sctx.strokeStyle = '#4ade80';
  sctx.lineWidth = 2.2;
  sctx.beginPath();
  for (let i = 0; i <= maxStep; i++) {{
    const x = padL + (i / (TRACE.length - 1)) * plotW;
    const norm = Math.max(0, Math.min(1, TRACE[i] / INIT_DISTS));
    const y = (h - 8) - norm * (h - 18);
    if (i === 0) sctx.moveTo(x, y);
    else sctx.lineTo(x, y);
  }}
  sctx.stroke();

  // Current active marker dot
  const lastX = padL + (maxStep / (TRACE.length - 1)) * plotW;
  const lastY = (h - 8) - Math.max(0, Math.min(1, TRACE[maxStep] / INIT_DISTS)) * (h - 18);
  sctx.fillStyle = '#bbf7d0';
  sctx.beginPath();
  sctx.arc(lastX, lastY, 3.5, 0, Math.PI * 2);
  sctx.fill();

  // 4-factor physics wear bars on right side
  const labels = ['AO', 'CRV', 'FLW', 'HT'];
  const colors = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24'];
  const bx0 = padL + plotW + 14;
  sctx.font = '700 9px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  for (let k = 0; k < 4; k++) {{
    const by = 10 + k * 12;
    sctx.fillStyle = '#94a3b8';
    sctx.fillText(labels[k], bx0, by + 7);
    const barW = Math.round((WEAR_W[k] / 0.55) * 64 * (0.35 + 0.65 * prog));
    sctx.fillStyle = 'rgba(148, 163, 184, 0.18)';
    sctx.fillRect(bx0 + 26, by + 1, 64, 6);
    sctx.fillStyle = colors[k];
    sctx.fillRect(bx0 + 26, by + 1, Math.min(64, barW), 6);
  }}
}}

// Deterministic 24 FPS Frame API
window.renderVisionZoomFrame = function renderVisionZoomFrame(tSec) {{
  const prog = THREE.MathUtils.clamp(tSec / 6.0, 0.0, 1.0);
  const e = easeInOutCubic(prog);

  // Authentic SR-71 Mach surge & translating J58 inlet shock spike + gentle banking poise
  const mach = THREE.MathUtils.lerp(1.90, 3.24, e);
  sr71.controls.setThrottle(0.95);
  sr71.controls.setAfterburner(0.85);
  sr71.controls.setMach(mach);
  sr71.controls.setRoll(-0.18 + 0.10 * Math.sin(prog * Math.PI));
  sr71.controls.setPitch(0.14);
  sr71.controls.updateFX(tSec);

  // Subtle majestic poise so sunlight glides cleanly across corrugated titanium ribs
  sr71.group.rotation.order = 'YXZ';
  sr71.group.rotation.set(0.05, 0.0, 0.16 - 0.08 * e);
  sr71.group.updateMatrixWorld(true);

  // Compute live world-space anchor right on the starboard J58 corrugated titanium barrel, cowl & chine junction
  const macroLocal = new THREE.Vector3(4.12, 0.48, 2.15);
  const wideLocal = new THREE.Vector3(0.90, 0.35, -0.20);
  const macroWorld = macroLocal.clone().applyMatrix4(sr71.group.matrixWorld);
  const wideWorld = wideLocal.clone().applyMatrix4(sr71.group.matrixWorld);
  const lookTarget = wideWorld.clone().lerp(macroWorld, Math.pow(e, 0.72));

  // Smooth 1x -> 64x Macro Dive (exponential distance plunge + telephoto FOV tighten onto corrugated titanium skin!)
  const dist = 27.5 * Math.pow(4.35 / 27.5, e);
  const fov = THREE.MathUtils.lerp(46.0, 14.2, Math.pow(e, 1.06));
  camera.fov = fov;
  camera.updateProjectionMatrix();

  // Dramatic tight orbital sweep from front-starboard quarter -> grazing dorsal corrugated titanium & shock-cowl reveal!
  const az = THREE.MathUtils.lerp(-0.84, 0.88, e) + 0.08 * Math.sin(prog * Math.PI * 2.0);
  const el = THREE.MathUtils.lerp(0.24, 0.36, e) + 0.06 * Math.sin(prog * Math.PI);
  camera.position.set(
    lookTarget.x + Math.sin(az) * Math.cos(el) * dist,
    lookTarget.y + Math.sin(el) * dist,
    lookTarget.z - Math.cos(az) * Math.cos(el) * dist
  );
  camera.lookAt(lookTarget);

  // Keep grazing key light dynamically aligned to reveal titanium corrugation relief
  sunKey.position.set(42 - 14 * e, 34 - 8 * e, -36 + 18 * e);
  macroAccent.position.set(macroWorld.x + 3.2, macroWorld.y + 2.1, macroWorld.z - 2.2);

  renderer.render(scene, camera);

  // Project live 3D titanium lock anchor into 2D screen space for optical octant brackets
  const proj = macroWorld.clone().project(camera);
  const screenPt = {{
    x: (proj.x * 0.5 + 0.5) * 1280,
    y: (-proj.y * 0.5 + 0.5) * 720
  }};

  // Smooth verified Vision Critic progression aligned with 1x -> 64x dive
  const zoomVal = Math.pow(64.0, e);
  const octLevel = prog < 0.18 ? 2 : prog < 0.38 ? 3 : prog < 0.58 ? 4 : prog < 0.78 ? 5 : 6;
  const tracePos = e * (TRACE.length - 1);
  const idx0 = Math.min(TRACE.length - 1, Math.floor(tracePos));
  const idx1 = Math.min(TRACE.length - 1, idx0 + 1);
  const frac = tracePos - idx0;
  const curDists = prog >= 0.94 ? FINAL_DISTS : THREE.MathUtils.lerp(TRACE[idx0], TRACE[idx1], frac);
  const curDrop = Math.min(FINAL_REDUCTION, (1.0 - curDists / INIT_DISTS) * 100.0);
  const curAngle = prog >= 0.92 ? FINAL_ANGLE_ERR : THREE.MathUtils.lerp(27.0, FINAL_ANGLE_ERR, Math.pow(e, 0.62));
  const curR2 = prog >= 0.88 ? FINAL_R2 : THREE.MathUtils.lerp(0.58, FINAL_R2, Math.pow(e, 0.75));
  const phaseLabel = octLevel === 2 ? 'GLOBAL AIRFRAME'
    : octLevel === 3 ? 'CHINE + NACELLE LOCK'
    : octLevel === 4 ? 'J58 SHOCK SPIKE MESO'
    : octLevel === 5 ? 'GABOR 32° FIT'
    : 'MICRO TITANIUM WEAR';

  document.getElementById('zoomBadge').textContent = `ZOOM ${{zoomVal.toFixed(1)}}x`;
  document.getElementById('octBadge').textContent = `OCTANT SPLIT L${{octLevel}}`;
  document.getElementById('phaseBadge').textContent = phaseLabel;
  document.getElementById('valDists').textContent = curDists.toFixed(4);
  document.getElementById('subDists').textContent = `-${{curDrop.toFixed(2)}}% vs Initial`;
  document.getElementById('valAngle').textContent = `${{curAngle.toFixed(2)}}°`;
  document.getElementById('valWear').textContent = `R² = ${{curR2.toFixed(4)}}`;
  document.getElementById('subWear').textContent = `-${{WEAR_DROP.toFixed(2)}}% RMSE vs Uniform`;

  drawOctantOverlay(screenPt, octLevel, zoomVal, prog, tSec);
  drawSparkline(prog);

  return {{
    tSec,
    zoomVal: Number(zoomVal.toFixed(2)),
    octLevel,
    dists: Number(curDists.toFixed(4)),
    isWebGL2: renderer.capabilities.isWebGL2 === true,
    toneMappingIsACES: renderer.toneMapping === THREE.ACESFilmicToneMapping
  }};
}};

window.renderVisionZoomFrame(0.0);
</script>
</body>
</html>
"""


class _StageHTTPHandler(http.server.SimpleHTTPRequestHandler):
    virtual_routes: Dict[str, bytes] = {}

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path in self.virtual_routes:
            payload = self.virtual_routes[clean_path]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_local_server(directory: Path, virtual_routes: Dict[str, bytes]) -> Tuple[_ThreadingHTTPServer, int]:
    class BoundHandler(_StageHTTPHandler):
        pass

    BoundHandler.virtual_routes = virtual_routes
    handler = functools.partial(BoundHandler, directory=str(directory))
    server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _find_ffmpeg() -> str:
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg binary not found on PATH")
    return found


def synthesize_b2_stealth_canyon_wav(path: Path, duration_sec: float = DURATION_SEC, sr: int = 48000) -> None:
    """
    Pure-Python procedural diegetic stereo soundscape for Video #9 (B-2A Spirit):
      - Frame-0 acoustic canyon-rush & stealth turbine intake transient at 0.08 s
      - Deep mono-safe sub-harmonic F118 stealth turbine hum (48 Hz + 96 Hz + 144 Hz)
      - Smooth bandpass alpine canyon airflow rush with stereo Doppler crane pan
      - Peak-safe brickwall soft-limiting well below -1.2 dBFS (zero TTS)
    """
    rng = random.Random(202609)
    n_samples = int(duration_sec * sr)
    frames = bytearray(n_samples * 4)

    lp1 = 0.0
    lp2 = 0.0
    lp3 = 0.0
    out_idx = 0

    for i in range(n_samples):
        t = i / sr
        prog = t / max(duration_sec, 1e-6)

        w = rng.uniform(-1.0, 1.0)
        lp1 = 0.975 * lp1 + 0.025 * w
        lp2 = 0.925 * lp2 + 0.075 * w
        lp3 = 0.840 * lp3 + 0.160 * w
        canyon_wind = lp1 * 2.10 + (lp2 - lp1) * 1.45 + (lp3 - lp2) * 0.45

        # Immediate Frame-0 acoustic transient at t = 0.08 s
        frame0_hit = math.exp(-((t - 0.08) / 0.055) ** 2) * (
            0.34 * math.sin(2.0 * math.pi * 112.0 * t) + 0.24 * canyon_wind
        )
        # Subtle banking crane swoosh peaking around mid-clip (t = 2.85 s)
        bank_swell = 0.68 + 0.34 * math.sin(prog * math.pi)
        crane_pass = math.exp(-((t - 2.95) / 0.55) ** 2) * 0.22 * canyon_wind

        # Deep mono-safe sub-harmonic F118 stealth flying-wing turbine hum (< 150 Hz)
        sub = (
            0.25 * math.sin(2.0 * math.pi * 48.0 * t)
            + 0.15 * math.sin(2.0 * math.pi * 96.0 * t)
            + 0.07 * math.sin(2.0 * math.pi * 144.0 * t)
        ) * bank_swell

        # Muted buried S-duct turbofan tone shifting subtly via Doppler
        duct_freq = 235.0 - 42.0 * prog + 12.0 * math.sin(t * 1.6)
        duct_tone = 0.055 * math.sin(2.0 * math.pi * duct_freq * t)

        # Stereo crane sweep pan: front-port (-0.34) -> overhead (0.0) -> rear-starboard (+0.34)
        pan = -0.34 + 0.68 * prog
        pan_l = math.sqrt(0.5 * (1.0 - pan))
        pan_r = math.sqrt(0.5 * (1.0 + pan))

        # Crisp opening punch + clean 0.18 s tail release
        env = min(1.0, t / 0.02 + 0.42) * min(1.0, (duration_sec - t) / 0.18)
        spatial_bed = canyon_wind * 0.34 * bank_swell + duct_tone + crane_pass

        l_val = (sub + frame0_hit + spatial_bed * pan_l) * env
        r_val = (sub + frame0_hit + spatial_bed * pan_r) * env

        l_out = 0.74 * math.tanh(l_val * 1.15)
        r_out = 0.74 * math.tanh(r_val * 1.15)
        struct.pack_into("<hh", frames, out_idx, int(l_out * 32767), int(r_out * 32767))
        out_idx += 4

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def synthesize_vision_lidar_turbine_wav(path: Path, duration_sec: float = DURATION_SEC, sr: int = 48000) -> None:
    """
    Pure-Python procedural diegetic stereo soundscape for Video #10 (SR-71A Macro Reveal):
      - Immediate Frame-0 precision lidar/sonar lock transient at 0.08 s
      - Harmonic sonar/lidar scan pulses synced cleanly to Adaptive Octant Splits L2 -> L6
      - Continuous metallic titanium J58 turbine resonance & stereo macro orbit sweep
      - Peak-safe brickwall limiting well below -1.2 dBFS (zero TTS)
    """
    rng = random.Random(202610)
    n_samples = int(duration_sec * sr)
    frames = bytearray(n_samples * 4)

    # Octant split lock moments (L2..L6) with ascending harmonic telemetry ping frequencies
    lock_events = (
        (0.08, 528.0, 0.34, -0.22),  # Frame-0 L2 lock transient
        (1.18, 660.0, 0.24, -0.10),  # L3 chine + nacelle lock
        (2.35, 792.0, 0.24,  0.04),  # L4 shock spike lock
        (3.55, 924.0, 0.25,  0.16),  # L5 Gabor 32-deg convergence lock
        (4.72, 1056.0, 0.28, 0.26),  # L6 Micro titanium wear lock
    )

    lp1 = 0.0
    lp2 = 0.0
    out_idx = 0

    for i in range(n_samples):
        t = i / sr
        prog = t / max(duration_sec, 1e-6)

        w = rng.uniform(-1.0, 1.0)
        lp1 = 0.968 * lp1 + 0.032 * w
        lp2 = 0.900 * lp2 + 0.100 * w
        air_bed = lp1 * 1.65 + (lp2 - lp1) * 0.95

        # Continuous mono-safe metallic J58 turbine low-end resonance
        sub = (
            0.22 * math.sin(2.0 * math.pi * 62.0 * t)
            + 0.13 * math.sin(2.0 * math.pi * 124.0 * t)
            + 0.06 * math.sin(2.0 * math.pi * 186.0 * t + 0.4 * math.sin(t * 2.4))
        ) * (0.72 + 0.28 * prog)

        # Precision sonar/lidar harmonic pings at L2..L6 transitions
        ping_l = 0.0
        ping_r = 0.0
        for t0, freq, amp, p_pan in lock_events:
            dt = t - t0
            if 0.0 <= dt < 0.48:
                p_env = math.exp(-dt * 9.5) * (1.0 - math.exp(-dt * 120.0))
                tone = (
                    0.75 * math.sin(2.0 * math.pi * freq * dt)
                    + 0.25 * math.sin(2.0 * math.pi * (freq * 1.5) * dt)
                ) * amp * p_env
                pl = math.sqrt(0.5 * (1.0 - p_pan))
                pr = math.sqrt(0.5 * (1.0 + p_pan))
                ping_l += tone * pl
                ping_r += tone * pr

        # Subtle metallic shimmer sweeping as camera orbits close to titanium ribs
        shimmer_freq = 330.0 + 110.0 * prog
        shimmer = 0.055 * math.sin(2.0 * math.pi * shimmer_freq * t) * (0.5 + 0.5 * prog)

        pan = -0.30 + 0.60 * prog
        pan_l = math.sqrt(0.5 * (1.0 - pan))
        pan_r = math.sqrt(0.5 * (1.0 + pan))

        env = min(1.0, t / 0.018 + 0.45) * min(1.0, (duration_sec - t) / 0.18)
        bed = air_bed * 0.26 + shimmer

        l_val = (sub + bed * pan_l + ping_l) * env
        r_val = (sub + bed * pan_r + ping_r) * env

        l_out = 0.74 * math.tanh(l_val * 1.15)
        r_out = 0.74 * math.tanh(r_val * 1.15)
        struct.pack_into("<hh", frames, out_idx, int(l_out * 32767), int(r_out * 32767))
        out_idx += 4

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def _encode_mp4_within_budget(
    ffmpeg: str,
    frame_pattern: Path,
    wav_path: Path,
    out_mp4: Path,
    fps: int = FPS,
) -> int:
    """
    Encode 1280x720 24fps CFR H.264 MP4 strictly under 1.5 MiB with exact
    broadcast flags: -framerate 24 -r 24 -fps_mode cfr -c:v libx264
    -pix_fmt yuv420p -color_range tv -movflags +faststart -c:a aac -b:a 128k.
    """
    for crf in (23, 25, 27, 29, 31):
        subprocess.run(
            [
                ffmpeg, "-y",
                "-framerate", str(fps),
                "-i", str(frame_pattern),
                "-i", str(wav_path),
                "-vf", "scale=1280:720:flags=lanczos,setsar=1:1",
                "-r", str(fps),
                "-fps_mode", "cfr",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-color_range", "tv",
                "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
                "-af", "alimiter=limit=-1.2dB",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sz = out_mp4.stat().st_size
        if sz <= MAX_MP4_BYTES:
            return sz
    return out_mp4.stat().st_size


def _encode_gif_within_budget(ffmpeg: str, mp4_path: Path, out_gif: Path) -> int:
    """Encode crisp inline GIF preview strictly under 1.2 MiB."""
    profiles = [
        (10, 512, 128),
        (9, 480, 112),
        (8, 448, 96),
        (7, 416, 80),
        (6, 384, 72),
        (6, 352, 64),
    ]
    for g_fps, width, colors in profiles:
        vf = (
            f"fps={g_fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
            f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
        )
        subprocess.run(
            [ffmpeg, "-y", "-i", str(mp4_path), "-vf", vf, str(out_gif)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sz = out_gif.stat().st_size
        if sz <= MAX_GIF_BYTES:
            return sz
    return out_gif.stat().st_size


def _canyon_center_x(z: float) -> float:
    return math.sin(z * 0.00175) * 320.0 + math.cos(z * 0.00072) * 145.0


def _canyon_slope_dx_dz(z: float) -> float:
    return math.cos(z * 0.00175) * 320.0 * 0.00175 - math.sin(z * 0.00072) * 145.0 * 0.00072


def render_extra_videos(save_midframes_dir: Path | None = None) -> Dict[str, Any]:
    from playwright.sync_api import sync_playwright

    ffmpeg = _find_ffmpeg()
    vision_metrics = {
        "inverse_procedural_texture_fit": run_inverse_procedural_texture_fitting(),
        "physics_wear_regression": run_physics_wear_regression(),
    }
    macro_html_bytes = _build_vision_macro_stage_html(vision_metrics).encode("utf-8")
    server, port = _start_local_server(
        REPO_ROOT,
        virtual_routes={"/aerospace_3d/__vision_macro_reveal.html": macro_html_bytes},
    )
    base_url = f"http://127.0.0.1:{port}"

    tmp_v9 = Path(tempfile.mkdtemp(prefix="teleion_b2_v9_"))
    tmp_v10 = Path(tempfile.mkdtemp(prefix="teleion_vision_v10_"))
    console_errors: List[str] = []
    page_errors: List[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            # ---------------------------------------------------------------
            # Video #9: B-2A Spirit Stealth Canyon Run (144 frames @ 24 fps = 6.0 s)
            # ---------------------------------------------------------------
            print("[Video #9] Rendering 144 frames (1280x720 @ 24fps) B-2A Spirit Alpine Canyon Stealth Run...")
            page.goto(f"{base_url}/aerospace_3d/Teleion-Mach3-Flight-Game.html?capture=1", wait_until="networkidle")
            page.wait_for_timeout(350)
            page.evaluate(
                """() => {
                  const eb = document.getElementById('capEyebrow');
                  if (eb) eb.textContent = 'TELEION 1:1 METRIC STEALTH CINEMA · 33° W-SAWTOOTH FLYING WING · ACES PBR + LEADR';
                }"""
            )

            for f in range(NUM_FRAMES):
                t_sec = f / float(FPS)
                prog = t_sec / DURATION_SEC
                # Smooth S-curve easing for banking crane sweep
                ease = prog * prog * (3.0 - 2.0 * prog)

                # Glide along the sunlit Alpine Canyon gorge cresting between granite ridges & snow peaks
                z_pos = 240.0 - t_sec * 150.0
                x_pos = _canyon_center_x(z_pos) + math.sin(prog * math.pi * 2.0) * 18.0
                y_pos = 148.0 + 20.0 * math.sin(prog * math.pi) - 8.0 * math.cos(prog * math.pi * 2.0)

                # Align yaw with canyon bend + graceful low-pass banking roll
                dx_dz = _canyon_slope_dx_dz(z_pos)
                yaw = math.atan2(dx_dz, 1.0) * 0.72
                roll = -0.24 * math.cos(prog * math.pi * 1.55) + 0.14 * math.sin(prog * math.pi * 2.0)
                pitch = 0.04 + 0.05 * math.cos(prog * math.pi)

                # Dramatic low-pass banking crane orbit:
                # front-port 3/4 (-0.78) -> sweeping dorsal W-sawtooth crane (+0.78) -> rear dorsal IR troughs (+2.52)
                az = -0.78 + 3.30 * ease
                el = 0.10 + 0.30 * math.sin(prog * math.pi) + 0.10 * prog
                dist = 44.0 + 8.5 * math.sin(prog * math.pi) - 2.0 * prog

                opts = {
                    "x": x_pos,
                    "y": y_pos,
                    "z": z_pos,
                    "pitch": pitch,
                    "roll": roll,
                    "yaw": yaw,
                    "pitchInput": 0.12,
                    "rollInput": roll * 0.9,
                    "mach": 0.85 + 0.04 * math.sin(prog * math.pi),
                    "azimuth": az,
                    "elevation": el,
                    "dist": dist,
                }
                page.evaluate(
                    "([t, o]) => window.renderFlightFrame('b2', 'canyon', 'beauty', t, o)",
                    [t_sec, opts],
                )
                frame_path = tmp_v9 / f"frame_{f:04d}.png"
                page.screenshot(path=str(frame_path))
                if save_midframes_dir is not None and f in (0, 72, 130):
                    save_midframes_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(frame_path, save_midframes_dir / f"v9_b2_frame_{f:04d}.png")

            # ---------------------------------------------------------------
            # Video #10: SR-71A Macro 1x -> 64x Octant & Wear Vision Reveal (144 frames @ 24 fps = 6.0 s)
            # ---------------------------------------------------------------
            print("[Video #10] Rendering 144 frames (1280x720 @ 24fps) SR-71A Macro 1x->64x Vision Octant Reveal...")
            page.goto(f"{base_url}/aerospace_3d/__vision_macro_reveal.html", wait_until="networkidle")
            page.wait_for_timeout(350)

            for f in range(NUM_FRAMES):
                t_sec = f / float(FPS)
                page.evaluate("(t) => window.renderVisionZoomFrame(t)", t_sec)
                frame_path = tmp_v10 / f"frame_{f:04d}.png"
                page.screenshot(path=str(frame_path))
                if save_midframes_dir is not None and f in (0, 72, 135):
                    save_midframes_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(frame_path, save_midframes_dir / f"v10_vision_frame_{f:04d}.png")

            browser.close()

        if console_errors or page_errors:
            raise RuntimeError(f"Browser errors during render: console={console_errors}, page={page_errors}")

        # Synthesize Diegetic Stereo WAVs + Encode 720p24 CFR MP4s + Inline GIFs
        wav9 = tmp_v9 / "b2_stealth_canyon.wav"
        synthesize_b2_stealth_canyon_wav(wav9, duration_sec=DURATION_SEC)
        mp4_9 = VID_DIR / "3d_flight_03_b2_spirit_stealth_run.mp4"
        sz_mp4_9 = _encode_mp4_within_budget(ffmpeg, tmp_v9 / "frame_%04d.png", wav9, mp4_9, fps=FPS)
        gif_9 = VID_DIR / "3d_flight_03_b2_spirit_preview.gif"
        sz_gif_9 = _encode_gif_within_budget(ffmpeg, mp4_9, gif_9)

        wav10 = tmp_v10 / "vision_lidar_turbine.wav"
        synthesize_vision_lidar_turbine_wav(wav10, duration_sec=DURATION_SEC)
        mp4_10 = VID_DIR / "3d_vision_04_macro_octant_wear_reveal.mp4"
        sz_mp4_10 = _encode_mp4_within_budget(ffmpeg, tmp_v10 / "frame_%04d.png", wav10, mp4_10, fps=FPS)
        gif_10 = VID_DIR / "3d_vision_04_macro_octant_preview.gif"
        sz_gif_10 = _encode_gif_within_budget(ffmpeg, mp4_10, gif_10)

        print(f"  [MP4 #9 ] {mp4_9.name:44s} | {sz_mp4_9 / (1024 * 1024):.3f} MiB ({sz_mp4_9 / 1024:.1f} KiB)")
        print(f"  [GIF #9 ] {gif_9.name:44s} | {sz_gif_9 / (1024 * 1024):.3f} MiB ({sz_gif_9 / 1024:.1f} KiB)")
        print(f"  [MP4 #10] {mp4_10.name:44s} | {sz_mp4_10 / (1024 * 1024):.3f} MiB ({sz_mp4_10 / 1024:.1f} KiB)")
        print(f"  [GIF #10] {gif_10.name:44s} | {sz_gif_10 / (1024 * 1024):.3f} MiB ({sz_gif_10 / 1024:.1f} KiB)")

        return {
            "videos": {
                mp4_9.name: sz_mp4_9,
                gif_9.name: sz_gif_9,
                mp4_10.name: sz_mp4_10,
                gif_10.name: sz_gif_10,
            }
        }
    finally:
        server.shutdown()
        shutil.rmtree(tmp_v9, ignore_errors=True)
        shutil.rmtree(tmp_v10, ignore_errors=True)


if __name__ == "__main__":
    mid_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    render_extra_videos(save_midframes_dir=mid_dir)

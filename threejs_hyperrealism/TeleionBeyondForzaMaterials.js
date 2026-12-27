/**
 * Teleion Beyond-Forza 8-Layer PBR & PBR-Adjacent WebGL2/Three.js Engine
 * ======================================================================
 * 100% Offline, reusable Three.js MeshPhysicalMaterial + GLSL ES 3.00
 * `onBeforeCompile` architecture pushing past Forza-tier material realism
 * with 8 independently toggleable, real-time physical shading layers:
 *
 *   1. Steep Parallax Occlusion Mapping (16 raymarch steps + secant refine)
 *      & Tangent-Space Self-Shadowed Micro-Crevices (8 shadow steps)
 *   2. Kulla-Conty Multi-Scattering Microfacet Energy Conservation (E_ms)
 *   3. Thin-Film Airy Spectral Iridescence (380-700 nm, 6-band CIE XYZ)
 *   4. Stochastic Micro-Flake Metallic Glint BRDF (footprint-filtered)
 *      + Independent Clearcoat Circular Micro-Swirl
 *   5. Anisotropic Tangent-Flow Specular Stretching (alpha_x != alpha_y)
 *   6. 3-Scale Reoriented Normal Mapping (RNM exact quaternion rotation:
 *      2048^2 Macro + 8x Meso + 32x Micro) + GPU dFdx/dFdy Toksvig/LEADR
 *   7. Lagarde / de Rousiers Specular Cavity Occlusion + Bent-Normal Crevice
 *   8. Dynamic Physics-Coupled Weathering (Raindrop Wetness Film & Animated
 *      Ripples + Airflow Oil Streaks + Curvature Edge-Chipping + Heat Tarnish)
 *
 * Exports:
 *   - BEYOND_FORZA_PRESETS (6 museum-grade calibrated presets)
 *   - createBeyondForzaMaterial(presetId, options)
 *   - clearBeyondForzaTextureCache()
 */

import * as THREE from '../vendor/three.module.js';

// ============================================================================
// 1. Six Museum-Grade Calibrated Beyond-Forza Material Presets
// ============================================================================

export const BEYOND_FORZA_PRESETS = Object.freeze({
  sr71_titanium: {
    id: 'sr71_titanium',
    name: 'SR-71A Mach-3 Heat-Blued Corrugated Beta-Titanium',
    shortName: 'SR-71A Titanium',
    category: 'Mach-3 Aerospace',
    swatch: ['#343b48', '#52498a', '#2c69a8'],
    description:
      'Corrugated Ti-6Al-4V beta-titanium ribs, countersunk flush rivets, and Mach-3 thermal oxide interference bands.',
    defaults: {
      uvScale: [2.0, 2.0],
      pomDepth: 0.038,
      pomShadowStrength: 0.88,
      kullaStrength: 1.15,
      iridStrength: 0.82,
      iridThicknessNm: 415.0,
      iridIor: 2.18,
      flakeDensity: 0.36,
      flakeScale: 210.0,
      flakeRoughness: 0.20,
      clearcoatBase: 0.24,
      clearcoatRoughness: 0.26,
      clearcoatSwirl: 0.28,
      anisoStrength: 0.78,
      anisoAngle: 0.0,
      anisoFlowVar: 0.45,
      mesoScale: 8.0,
      microScale: 32.0,
      mesoStrength: 0.48,
      microStrength: 0.42,
      leadrKappa: 0.65,
      specAoStrength: 1.08,
      wetness: 0.0,
      thermalBluing: 0.78,
      edgeWear: 0.44,
      grimeStreaks: 0.36,
      envMapIntensity: 1.55
    }
  },
  f22_ram_flake: {
    id: 'f22_ram_flake',
    name: 'F-22A Metallic Micro-Flake Pewter RAM + Sawtooth Tape',
    shortName: 'F-22A RAM Flake',
    category: '5th-Gen Stealth',
    swatch: ['#697382', '#95a1b3', '#525c6b'],
    description:
      'Pewter-slate metallic micro-flake stealth topcoat with matte dielectric sawtooth RAM access-panel seams.',
    defaults: {
      uvScale: [2.0, 2.0],
      pomDepth: 0.028,
      pomShadowStrength: 0.80,
      kullaStrength: 1.10,
      iridStrength: 0.44,
      iridThicknessNm: 265.0,
      iridIor: 1.78,
      flakeDensity: 0.92,
      flakeScale: 260.0,
      flakeRoughness: 0.14,
      clearcoatBase: 0.48,
      clearcoatRoughness: 0.20,
      clearcoatSwirl: 0.42,
      anisoStrength: 0.56,
      anisoAngle: 0.52,
      anisoFlowVar: 0.65,
      mesoScale: 8.0,
      microScale: 32.0,
      mesoStrength: 0.38,
      microStrength: 0.36,
      leadrKappa: 0.62,
      specAoStrength: 1.0,
      wetness: 0.0,
      thermalBluing: 0.16,
      edgeWear: 0.26,
      grimeStreaks: 0.24,
      envMapIntensity: 1.62
    }
  },
  f35_have_glass: {
    id: 'f35_have_glass',
    name: 'F-35A Have Glass V Charcoal Carbon-Composite',
    shortName: 'F-35A Have Glass V',
    category: 'Stealth Composite',
    swatch: ['#343b45', '#6e7784', '#222831'],
    description:
      'Have Glass V radar-absorbent charcoal carbon-ferrite skin contrasted with pale zig-zag RAM maintenance tape.',
    defaults: {
      uvScale: [2.0, 2.0],
      pomDepth: 0.032,
      pomShadowStrength: 0.84,
      kullaStrength: 1.18,
      iridStrength: 0.34,
      iridThicknessNm: 310.0,
      iridIor: 1.86,
      flakeDensity: 0.74,
      flakeScale: 290.0,
      flakeRoughness: 0.18,
      clearcoatBase: 0.34,
      clearcoatRoughness: 0.24,
      clearcoatSwirl: 0.30,
      anisoStrength: 0.46,
      anisoAngle: 0.785,
      anisoFlowVar: 0.55,
      mesoScale: 10.0,
      microScale: 36.0,
      mesoStrength: 0.44,
      microStrength: 0.40,
      leadrKappa: 0.68,
      specAoStrength: 1.05,
      wetness: 0.0,
      thermalBluing: 0.22,
      edgeWear: 0.30,
      grimeStreaks: 0.32,
      envMapIntensity: 1.50
    }
  },
  gold_ito_canopy: {
    id: 'gold_ito_canopy',
    name: 'Stealth Gold ITO Thin-Film Iridescent Canopy',
    shortName: 'Gold ITO Canopy',
    category: 'Optical Thin-Film',
    swatch: ['#d69c32', '#f0cf6a', '#8c52b8'],
    description:
      'Vacuum-deposited Indium-Tin-Oxide + Gold stealth canopy coating with precision titanium bow-frame fasteners.',
    defaults: {
      uvScale: [1.5, 1.5],
      pomDepth: 0.022,
      pomShadowStrength: 0.72,
      kullaStrength: 0.95,
      iridStrength: 1.18,
      iridThicknessNm: 475.0,
      iridIor: 1.98,
      flakeDensity: 0.22,
      flakeScale: 320.0,
      flakeRoughness: 0.12,
      clearcoatBase: 0.96,
      clearcoatRoughness: 0.045,
      clearcoatSwirl: 0.24,
      anisoStrength: 0.28,
      anisoAngle: 0.0,
      anisoFlowVar: 0.18,
      mesoScale: 8.0,
      microScale: 32.0,
      mesoStrength: 0.16,
      microStrength: 0.18,
      leadrKappa: 0.52,
      specAoStrength: 0.92,
      wetness: 0.0,
      thermalBluing: 0.28,
      edgeWear: 0.14,
      grimeStreaks: 0.08,
      envMapIntensity: 1.78
    }
  },
  navy_riveted_alu: {
    id: 'navy_riveted_alu',
    name: 'US Navy Weathered Riveted Carrier Aluminum (F-14D)',
    shortName: 'USN Riveted Alu',
    category: 'Carrier Naval',
    swatch: ['#7e8791', '#b4bdc7', '#4e555e'],
    description:
      'Tactical Paint Scheme gull-gray carrier aluminum with dense countersunk rivets, oil bleed streaks, and chipped metal edges.',
    defaults: {
      uvScale: [2.0, 2.0],
      pomDepth: 0.040,
      pomShadowStrength: 0.92,
      kullaStrength: 1.12,
      iridStrength: 0.22,
      iridThicknessNm: 540.0,
      iridIor: 1.48,
      flakeDensity: 0.30,
      flakeScale: 190.0,
      flakeRoughness: 0.26,
      clearcoatBase: 0.18,
      clearcoatRoughness: 0.34,
      clearcoatSwirl: 0.20,
      anisoStrength: 0.52,
      anisoAngle: 0.0,
      anisoFlowVar: 0.80,
      mesoScale: 8.0,
      microScale: 32.0,
      mesoStrength: 0.52,
      microStrength: 0.44,
      leadrKappa: 0.66,
      specAoStrength: 1.18,
      wetness: 0.0,
      thermalBluing: 0.10,
      edgeWear: 0.80,
      grimeStreaks: 0.76,
      envMapIntensity: 1.46
    }
  },
  forged_carbon_rain: {
    id: 'forged_carbon_rain',
    name: 'Hypercar Forged Carbon + Clearcoat Rain Film',
    shortName: 'Forged Carbon Rain',
    category: 'Hypercar Composite',
    swatch: ['#1f242e', '#4c5566', '#38bdf8'],
    description:
      'Multi-orientation chopped forged carbon chips under deep urethane clearcoat with polish micro-swirl and live raindrop film.',
    defaults: {
      uvScale: [2.2, 2.2],
      pomDepth: 0.026,
      pomShadowStrength: 0.78,
      kullaStrength: 1.05,
      iridStrength: 0.32,
      iridThicknessNm: 510.0,
      iridIor: 1.52,
      flakeDensity: 0.64,
      flakeScale: 240.0,
      flakeRoughness: 0.16,
      clearcoatBase: 0.98,
      clearcoatRoughness: 0.045,
      clearcoatSwirl: 0.66,
      anisoStrength: 0.86,
      anisoAngle: 0.35,
      anisoFlowVar: 3.14159,
      mesoScale: 9.0,
      microScale: 36.0,
      mesoStrength: 0.42,
      microStrength: 0.38,
      leadrKappa: 0.60,
      specAoStrength: 1.02,
      wetness: 0.62,
      thermalBluing: 0.08,
      edgeWear: 0.18,
      grimeStreaks: 0.12,
      envMapIntensity: 1.72
    }
  }
});

// ============================================================================
// 2. Deterministic Tileable Noise Bank + Shared Meso & Micro Normal Maps
// ============================================================================

const PRESET_TEX_CACHE = new Map();
let NOISE_BANK = null;
let SHARED_MESO_MICRO = null;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeTileableValueGrid(size, rng) {
  const g = new Float32Array(size * size);
  for (let i = 0; i < g.length; i++) g[i] = rng();
  return g;
}

function sampleTileableBilinear(grid, gSize, u, v) {
  const mask = gSize - 1;
  const x = u * gSize;
  const y = v * gSize;
  const x0 = Math.floor(x) & mask;
  const y0 = Math.floor(y) & mask;
  const x1 = (x0 + 1) & mask;
  const y1 = (y0 + 1) & mask;
  const fx = x - Math.floor(x);
  const fy = y - Math.floor(y);
  const sx = fx * fx * (3.0 - 2.0 * fx);
  const sy = fy * fy * (3.0 - 2.0 * fy);
  const v00 = grid[y0 * gSize + x0];
  const v10 = grid[y0 * gSize + x1];
  const v01 = grid[y1 * gSize + x0];
  const v11 = grid[y1 * gSize + x1];
  const a = v00 + (v10 - v00) * sx;
  const b = v01 + (v11 - v01) * sx;
  return a + (b - a) * sy;
}

function getNoiseBank() {
  if (NOISE_BANK) return NOISE_BANK;
  const N = 256;
  const rng = mulberry32(0x54454c49);
  const g8 = makeTileableValueGrid(8, rng);
  const g16 = makeTileableValueGrid(16, rng);
  const g32 = makeTileableValueGrid(32, rng);
  const g64 = makeTileableValueGrid(64, rng);
  const gBrush = makeTileableValueGrid(64, rng);

  const fbm = new Float32Array(N * N);
  const grain = new Float32Array(N * N);
  const brush = new Float32Array(N * N);

  for (let y = 0; y < N; y++) {
    const v = y / N;
    for (let x = 0; x < N; x++) {
      const u = x / N;
      const idx = y * N + x;
      const n1 = sampleTileableBilinear(g8, 8, u, v);
      const n2 = sampleTileableBilinear(g16, 16, u, v);
      const n3 = sampleTileableBilinear(g32, 32, u, v);
      const n4 = sampleTileableBilinear(g64, 64, u, v);
      fbm[idx] = n1 * 0.46 + n2 * 0.28 + n3 * 0.16 + n4 * 0.10;
      grain[idx] = n3 * 0.55 + n4 * 0.45;
      // Anisotropic horizontal brushed metal rolling streaks
      const b1 = sampleTileableBilinear(gBrush, 64, (u * 0.25) % 1.0, (v * 2.0) % 1.0);
      const b2 = sampleTileableBilinear(g64, 64, (u * 0.125) % 1.0, (v * 4.0) % 1.0);
      brush[idx] = b1 * 0.58 + b2 * 0.42;
    }
  }

  NOISE_BANK = { N, fbm, grain, brush };
  return NOISE_BANK;
}

function buildNormalDataTextureFromHeight(heightField, size, strength) {
  const data = new Uint8Array(size * size * 4);
  const mask = size - 1;
  for (let y = 0; y < size; y++) {
    const ym = ((y - 1) & mask) * size;
    const y0 = y * size;
    const yp = ((y + 1) & mask) * size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;
      // Scharr 3x3 rotational-symmetry gradient operator
      const gx =
        (heightField[ym + xp] * 3.0 + heightField[y0 + xp] * 10.0 + heightField[yp + xp] * 3.0) -
        (heightField[ym + xm] * 3.0 + heightField[y0 + xm] * 10.0 + heightField[yp + xm] * 3.0);
      const gy =
        (heightField[yp + xm] * 3.0 + heightField[yp + x] * 10.0 + heightField[yp + xp] * 3.0) -
        (heightField[ym + xm] * 3.0 + heightField[ym + x] * 10.0 + heightField[ym + xp] * 3.0);
      const nx = -gx * (strength / 32.0);
      const ny = gy * (strength / 32.0);
      const nz = 1.0;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      const o = (y0 + x) * 4;
      data[o] = Math.max(0, Math.min(255, Math.round((nx * inv * 0.5 + 0.5) * 255)));
      data[o + 1] = Math.max(0, Math.min(255, Math.round((ny * inv * 0.5 + 0.5) * 255)));
      data[o + 2] = Math.max(0, Math.min(255, Math.round((nz * inv * 0.5 + 0.5) * 255)));
      data[o + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function getSharedMesoMicroNormals() {
  if (SHARED_MESO_MICRO) return SHARED_MESO_MICRO;
  const size = 512;
  const bank = getNoiseBank();
  const maskB = bank.N - 1;
  const mesoH = new Float32Array(size * size);
  const microH = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const by = y & maskB;
    const by2 = (y * 2) & maskB;
    for (let x = 0; x < size; x++) {
      const bx = x & maskB;
      const bx2 = (x * 2) & maskB;
      const idx = y * size + x;
      const f = bank.fbm[by * bank.N + bx];
      const g = bank.grain[by2 * bank.N + bx2];
      // Meso: subtle sheet-metal oil-canning + fine cross-milled texture
      const wave = 0.5 + 0.5 * Math.sin((x / size) * Math.PI * 16.0) * Math.cos((y / size) * Math.PI * 16.0);
      mesoH[idx] = f * 0.62 + g * 0.24 + wave * 0.14;

      // Micro: razor-fine directional brushed rolling lines + micro-pits
      const br = bank.brush[by2 * bank.N + bx];
      const fine = bank.grain[((y * 3 + x) & maskB) * bank.N + ((x * 2) & maskB)];
      const scratch = Math.sin((y * 0.42) + f * 5.0) * 0.5 + 0.5;
      microH[idx] = br * 0.52 + fine * 0.26 + scratch * 0.22;
    }
  }

  SHARED_MESO_MICRO = {
    mesoNormalMap: buildNormalDataTextureFromHeight(mesoH, size, 3.2),
    microNormalMap: buildNormalDataTextureFromHeight(microH, size, 2.6)
  };
  return SHARED_MESO_MICRO;
}

// ============================================================================
// 3. 2048x2048 Procedural Multi-Channel Aerospace & Hypercar PBR Synthesizer
// ============================================================================

function makeOffscreenCanvas(size) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  return canvas;
}

function drawRivet(hCtx, mCtx, cx, cy, r, style = 'countersunk') {
  // Countersunk chamfered ring + recessed well + raised/flush head + screw/Torx slot
  hCtx.fillStyle = 'rgb(28,28,28)';
  hCtx.beginPath();
  hCtx.arc(cx, cy, r * 1.38, 0, Math.PI * 2);
  hCtx.fill();

  const headShade = style === 'raised' ? 232 : 178;
  hCtx.fillStyle = `rgb(${headShade},${headShade},${headShade})`;
  hCtx.beginPath();
  hCtx.arc(cx, cy, r * 0.96, 0, Math.PI * 2);
  hCtx.fill();

  // Subtle center Torx / cross slot
  hCtx.strokeStyle = 'rgb(52,52,52)';
  hCtx.lineWidth = Math.max(1.2, r * 0.26);
  hCtx.beginPath();
  hCtx.moveTo(cx - r * 0.48, cy);
  hCtx.lineTo(cx + r * 0.48, cy);
  if (style !== 'slotted') {
    hCtx.moveTo(cx, cy - r * 0.48);
    hCtx.lineTo(cx, cy + r * 0.48);
  }
  hCtx.stroke();

  // Material mask G = bare metal fastener
  mCtx.fillStyle = 'rgb(0,255,140)';
  mCtx.beginPath();
  mCtx.arc(cx, cy, r * 1.15, 0, Math.PI * 2);
  mCtx.fill();
}

function drawRivetRow(hCtx, mCtx, x0, y0, x1, y1, count, r, style = 'countersunk') {
  for (let i = 0; i <= count; i++) {
    const t = i / Math.max(1, count);
    drawRivet(hCtx, mCtx, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, style);
  }
}

function drawSawtoothBand(ctx, x0, y0, x1, y1, toothW, toothH, fillStyle) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  const steps = Math.max(4, Math.floor(len / toothW));
  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;

  ctx.fillStyle = fillStyle;
  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const bx = x0 + dx * t;
    const by = y0 + dy * t;
    const side = i % 2 === 0 ? 1 : -1;
    const px = bx + nx * toothH * (0.45 + 0.55 * side);
    const py = by + ny * toothH * (0.45 + 0.55 * side);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  for (let i = steps; i >= 0; i--) {
    const t = i / steps;
    const bx = x0 + dx * t;
    const by = y0 + dy * t;
    const side = i % 2 === 0 ? -1 : 1;
    const px = bx + nx * (-toothH * (0.45 + 0.55 * side));
    const py = by + ny * (-toothH * (0.45 + 0.55 * side));
    ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
}

function drawMachinedLouvers(hCtx, mCtx, x, y, w, h, count) {
  const stepY = h / count;
  for (let i = 0; i < count; i++) {
    const ly = y + i * stepY + stepY * 0.14;
    const lh = stepY * 0.66;
    const grad = hCtx.createLinearGradient(x, ly, x, ly + lh);
    grad.addColorStop(0.0, 'rgb(24,24,24)');
    grad.addColorStop(0.28, 'rgb(54,54,54)');
    grad.addColorStop(0.65, 'rgb(218,218,218)');
    grad.addColorStop(1.0, 'rgb(172,172,172)');
    hCtx.fillStyle = grad;
    hCtx.fillRect(x, ly, w, lh);

    mCtx.fillStyle = 'rgb(0,210,200)';
    mCtx.fillRect(x, ly, w, lh);
  }
}

function drawPreset2KGeometry(presetId, size) {
  const hCanvas = makeOffscreenCanvas(size);
  const hCtx = hCanvas.getContext('2d', { willReadFrequently: true });
  const mCanvas = makeOffscreenCanvas(size);
  const mCtx = mCanvas.getContext('2d', { willReadFrequently: true });
  const rng = mulberry32(
    presetId.split('').reduce((acc, ch) => ((acc * 33) ^ ch.charCodeAt(0)) >>> 0, 5381)
  );

  // Neutral baseline height = 166/255 (~0.65)
  hCtx.fillStyle = 'rgb(166,166,166)';
  hCtx.fillRect(0, 0, size, size);

  // Mask channels: R = RAM tape / secondary coating, G = bare fastener / trim, B = flow/heat/panel ID
  mCtx.fillStyle = 'rgb(0,0,128)';
  mCtx.fillRect(0, 0, size, size);

  const panelGrid = [0, 512, 1024, 1536, 2048];

  if (presetId === 'sr71_titanium') {
    // Panel tonal & flow variation
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        const shade = Math.round(156 + rng() * 24);
        const flow = Math.round(70 + rng() * 140);
        hCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
        hCtx.fillRect(panelGrid[gx], panelGrid[gy], 512, 512);
        mCtx.fillStyle = `rgb(0,0,${flow})`;
        mCtx.fillRect(panelGrid[gx], panelGrid[gy], 512, 512);
      }
    }

    // Iconic SR-71A Mach-3 thermal-expansion corrugated beta-titanium bands
    const bandY = [88, 598, 1112, 1624];
    for (const by of bandY) {
      for (let r = 0; r < 11; r++) {
        const ry = by + r * 28;
        const g = hCtx.createLinearGradient(0, ry, 0, ry + 26);
        g.addColorStop(0.0, 'rgb(64,64,64)');
        g.addColorStop(0.22, 'rgb(148,148,148)');
        g.addColorStop(0.50, 'rgb(246,246,246)');
        g.addColorStop(0.78, 'rgb(148,148,148)');
        g.addColorStop(1.0, 'rgb(58,58,58)');
        hCtx.fillStyle = g;
        hCtx.fillRect(28, ry, size - 56, 26);
      }
    }

    // Chamfered recessed panel seams
    hCtx.strokeStyle = 'rgb(24,24,24)';
    hCtx.lineWidth = 8;
    for (let i = 1; i < 4; i++) {
      hCtx.beginPath();
      hCtx.moveTo(panelGrid[i], 0);
      hCtx.lineTo(panelGrid[i], size);
      hCtx.moveTo(0, panelGrid[i]);
      hCtx.lineTo(size, panelGrid[i]);
      hCtx.stroke();
    }

    // Machined titanium louver banks & chamfered inspection hatches
    drawMachinedLouvers(hCtx, mCtx, 110, 420, 320, 74, 6);
    drawMachinedLouvers(hCtx, mCtx, 1140, 932, 320, 74, 6);

    // Double-row titanium countersunk rivets along every seam
    for (let i = 0; i < 4; i++) {
      const p = panelGrid[i];
      drawRivetRow(hCtx, mCtx, p + 22, 24, p + 22, size - 24, 30, 6.2);
      drawRivetRow(hCtx, mCtx, p + 490, 24, p + 490, size - 24, 30, 6.2);
      drawRivetRow(hCtx, mCtx, 24, p + 22, size - 24, p + 22, 30, 6.2);
    }
  } else if (presetId === 'f22_ram_flake' || presetId === 'f35_have_glass') {
    const isF35 = presetId === 'f35_have_glass';
    // Subtle multi-panel stealth sheen variation
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        const shade = Math.round(160 + rng() * 18);
        const flow = Math.round(85 + rng() * 95);
        hCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
        hCtx.fillRect(panelGrid[gx], panelGrid[gy], 512, 512);
        mCtx.fillStyle = `rgb(0,0,${flow})`;
        mCtx.fillRect(panelGrid[gx], panelGrid[gy], 512, 512);
      }
    }

    // Sawtooth radar-deflecting RAM maintenance tapes (R=255 in mask)
    const toothW = isF35 ? 36 : 44;
    const toothH = isF35 ? 24 : 30;
    const tapeColorH = 'rgb(198,198,198)';
    const tapeColorM = 'rgb(255,0,128)';

    const lines = [
      [0, 512, 2048, 512],
      [0, 1024, 2048, 1024],
      [0, 1536, 2048, 1536],
      [512, 0, 512, 2048],
      [1024, 0, 1024, 2048],
      [1536, 0, 1536, 2048],
      [120, 120, 900, 900],
      [1140, 1140, 1920, 1920]
    ];
    for (const [x0, y0, x1, y1] of lines) {
      drawSawtoothBand(hCtx, x0, y0, x1, y1, toothW, toothH, tapeColorH);
      drawSawtoothBand(mCtx, x0, y0, x1, y1, toothW, toothH, tapeColorM);
      // Fine recessed hairline seam inside tape center
      hCtx.strokeStyle = 'rgb(42,42,42)';
      hCtx.lineWidth = 4.5;
      hCtx.beginPath();
      hCtx.moveTo(x0, y0);
      hCtx.lineTo(x1, y1);
      hCtx.stroke();
    }

    // Recessed diamond avionics service panels
    const diamonds = [
      [256, 256, 110],
      [1280, 768, 130],
      [768, 1280, 125],
      [1792, 1792, 105]
    ];
    for (const [cx, cy, rad] of diamonds) {
      hCtx.strokeStyle = 'rgb(26,26,26)';
      hCtx.lineWidth = 7;
      hCtx.beginPath();
      hCtx.moveTo(cx, cy - rad);
      hCtx.lineTo(cx + rad, cy);
      hCtx.lineTo(cx, cy + rad);
      hCtx.lineTo(cx - rad, cy);
      hCtx.closePath();
      hCtx.stroke();
      drawRivet(hCtx, mCtx, cx, cy - rad * 0.72, 6.0, 'slotted');
      drawRivet(hCtx, mCtx, cx + rad * 0.72, cy, 6.0, 'slotted');
      drawRivet(hCtx, mCtx, cx, cy + rad * 0.72, 6.0, 'slotted');
      drawRivet(hCtx, mCtx, cx - rad * 0.72, cy, 6.0, 'slotted');
    }

    // Flush low-observable stealth fasteners along access rows
    for (let i = 0; i < 4; i++) {
      const p = panelGrid[i];
      drawRivetRow(hCtx, mCtx, p + 42, 46, p + 42, size - 46, 22, 5.2, 'slotted');
      drawRivetRow(hCtx, mCtx, 46, p + 42, size - 46, p + 42, 22, 5.2, 'slotted');
    }

    // Subtle carbon twill micro-pattern for Have Glass V
    if (isF35) {
      hCtx.strokeStyle = 'rgba(215,215,215,0.14)';
      hCtx.lineWidth = 2;
      for (let d = -size; d < size * 2; d += 12) {
        hCtx.beginPath();
        hCtx.moveTo(d, 0);
        hCtx.lineTo(d + size, size);
        hCtx.stroke();
      }
    }
  } else if (presetId === 'gold_ito_canopy') {
    // Ultra-clean optical polycarbonate canopy surface with thin precision bow ribs
    hCtx.fillStyle = 'rgb(196,196,196)';
    hCtx.fillRect(0, 0, size, size);
    mCtx.fillStyle = 'rgb(0,0,128)';
    mCtx.fillRect(0, 0, size, size);

    // Subtle optical deposition thickness gradient encoded in mask B
    const depGrad = mCtx.createLinearGradient(0, 0, size, size);
    depGrad.addColorStop(0.0, 'rgb(0,0,70)');
    depGrad.addColorStop(0.5, 'rgb(0,0,165)');
    depGrad.addColorStop(1.0, 'rgb(0,0,235)');
    mCtx.fillStyle = depGrad;
    mCtx.fillRect(0, 0, size, size);

    // Precision chamfered titanium canopy sill & bow frame strips (R=255 -> dark titanium frame)
    const frames = [
      [0, 0, size, 96],
      [0, 996, size, 56],
      [0, 1952, size, 96]
    ];
    for (const [fx, fy, fw, fh] of frames) {
      hCtx.fillStyle = 'rgb(138,138,138)';
      hCtx.fillRect(fx, fy, fw, fh);
      hCtx.strokeStyle = 'rgb(28,28,28)';
      hCtx.lineWidth = 8;
      hCtx.strokeRect(fx, fy, fw, fh);
      mCtx.fillStyle = 'rgb(255,140,128)';
      mCtx.fillRect(fx, fy, fw, fh);
      drawRivetRow(hCtx, mCtx, 36, fy + fh * 0.5, size - 36, fy + fh * 0.5, 28, 7.0, 'countersunk');
    }
  } else if (presetId === 'navy_riveted_alu') {
    // Overlapping US Navy F-14D carrier aluminum skin sheets with repair patches
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        const shade = Math.round(150 + rng() * 32);
        const flow = Math.round(60 + rng() * 165);
        hCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
        hCtx.fillRect(panelGrid[gx], panelGrid[gy], 512, 512);
        mCtx.fillStyle = `rgb(${rng() > 0.72 ? 185 : 0},0,${flow})`;
        mCtx.fillRect(panelGrid[gx], panelGrid[gy], 512, 512);
      }
    }

    // Heavy sheet-metal recessed seams + secondary sub-panel borders
    hCtx.strokeStyle = 'rgb(18,18,18)';
    hCtx.lineWidth = 9;
    for (let i = 1; i < 4; i++) {
      hCtx.beginPath();
      hCtx.moveTo(panelGrid[i], 0);
      hCtx.lineTo(panelGrid[i], size);
      hCtx.moveTo(0, panelGrid[i]);
      hCtx.lineTo(size, panelGrid[i]);
      hCtx.stroke();
    }
    hCtx.strokeStyle = 'rgb(34,34,34)';
    hCtx.lineWidth = 5;
    for (let i = 256; i < size; i += 512) {
      hCtx.beginPath();
      hCtx.moveTo(i, 0);
      hCtx.lineTo(i, size);
      hCtx.stroke();
    }

    // Recessed carrier inspection hatches & gun-gas vent louvers
    drawMachinedLouvers(hCtx, mCtx, 580, 140, 340, 110, 7);
    drawMachinedLouvers(hCtx, mCtx, 1120, 1160, 340, 110, 7);

    // Dense double-row countersunk rivets everywhere
    for (let i = 0; i < 4; i++) {
      const p = panelGrid[i];
      drawRivetRow(hCtx, mCtx, p + 20, 20, p + 20, size - 20, 34, 6.5, 'countersunk');
      drawRivetRow(hCtx, mCtx, p + 492, 20, p + 492, size - 20, 34, 6.5, 'countersunk');
      drawRivetRow(hCtx, mCtx, 20, p + 20, size - 20, p + 20, 34, 6.5, 'countersunk');
      drawRivetRow(hCtx, mCtx, 20, p + 492, size - 20, p + 492, 34, 6.5, 'countersunk');
    }
  } else if (presetId === 'forged_carbon_rain') {
    // Chopped marbled Forged Carbon Composite: 1,400 overlapping random-angle fiber chips!
    hCtx.fillStyle = 'rgb(142,142,142)';
    hCtx.fillRect(0, 0, size, size);
    mCtx.fillStyle = 'rgb(0,0,128)';
    mCtx.fillRect(0, 0, size, size);

    for (let i = 0; i < 1400; i++) {
      const cx = rng() * size;
      const cy = rng() * size;
      const cw = 26 + rng() * 76;
      const ch = 12 + rng() * 34;
      const ang = rng() * Math.PI;
      const hVal = Math.round(115 + rng() * 112);
      const orientByte = Math.round((ang / Math.PI) * 255);
      const sheenByte = Math.round(90 + rng() * 165);

      // Wrap-around draw for seamless tiling
      for (const ox of [-size, 0, size]) {
        for (const oy of [-size, 0, size]) {
          const px = cx + ox;
          const py = cy + oy;
          if (px < -100 || px > size + 100 || py < -100 || py > size + 100) continue;

          hCtx.save();
          hCtx.translate(px, py);
          hCtx.rotate(ang);
          hCtx.fillStyle = `rgb(${hVal},${hVal},${hVal})`;
          hCtx.beginPath();
          hCtx.moveTo(-cw * 0.5, -ch * 0.42);
          hCtx.lineTo(cw * 0.48, -ch * 0.5);
          hCtx.lineTo(cw * 0.52, ch * 0.44);
          hCtx.lineTo(-cw * 0.46, ch * 0.48);
          hCtx.closePath();
          hCtx.fill();
          // Fine carbon filament ridges along chip axis
          hCtx.strokeStyle = `rgba(${Math.min(255, hVal + 24)},${Math.min(255, hVal + 24)},${Math.min(255, hVal + 24)},0.45)`;
          hCtx.lineWidth = 1.6;
          for (let s = -ch * 0.32; s <= ch * 0.32; s += 5.5) {
            hCtx.beginPath();
            hCtx.moveTo(-cw * 0.44, s);
            hCtx.lineTo(cw * 0.44, s);
            hCtx.stroke();
          }
          hCtx.restore();

          mCtx.save();
          mCtx.translate(px, py);
          mCtx.rotate(ang);
          mCtx.fillStyle = `rgb(${sheenByte},0,${orientByte})`;
          mCtx.fillRect(-cw * 0.5, -ch * 0.45, cw, ch * 0.9);
          mCtx.restore();
        }
      }
    }

    // Precision automotive body panel seam + flush titanium fasteners
    hCtx.strokeStyle = 'rgb(20,20,20)';
    hCtx.lineWidth = 7;
    hCtx.beginPath();
    hCtx.moveTo(1024, 0);
    hCtx.lineTo(1024, size);
    hCtx.moveTo(0, 1024);
    hCtx.lineTo(size, 1024);
    hCtx.stroke();
    drawRivetRow(hCtx, mCtx, 1054, 48, 1054, size - 48, 16, 6.2, 'countersunk');
    drawRivetRow(hCtx, mCtx, 994, 48, 994, size - 48, 16, 6.2, 'countersunk');
  }

  return {
    hData: hCtx.getImageData(0, 0, size, size).data,
    mData: mCtx.getImageData(0, 0, size, size).data
  };
}

function getPresetPalette(presetId) {
  switch (presetId) {
    case 'sr71_titanium':
      return {
        baseRgb: [56, 64, 78],
        secRgb: [78, 86, 102],
        rivetRgb: [152, 162, 178],
        baseRough: 0.36,
        secRough: 0.46,
        baseMetal: 0.94,
        secMetal: 0.88,
        normalStrength: 4.8
      };
    case 'f22_ram_flake':
      return {
        baseRgb: [122, 132, 148],
        secRgb: [138, 146, 158],
        rivetRgb: [164, 174, 188],
        baseRough: 0.28,
        secRough: 0.64,
        baseMetal: 0.88,
        secMetal: 0.16,
        normalStrength: 3.6
      };
    case 'f35_have_glass':
      return {
        baseRgb: [62, 70, 82],
        secRgb: [128, 136, 148],
        rivetRgb: [148, 156, 168],
        baseRough: 0.34,
        secRough: 0.62,
        baseMetal: 0.78,
        secMetal: 0.14,
        normalStrength: 3.8
      };
    case 'gold_ito_canopy':
      return {
        baseRgb: [222, 172, 72],
        secRgb: [58, 66, 78],
        rivetRgb: [168, 176, 190],
        baseRough: 0.09,
        secRough: 0.38,
        baseMetal: 0.92,
        secMetal: 0.86,
        normalStrength: 3.0
      };
    case 'navy_riveted_alu':
      return {
        baseRgb: [136, 146, 156],
        secRgb: [110, 118, 128],
        rivetRgb: [192, 200, 210],
        baseRough: 0.46,
        secRough: 0.56,
        baseMetal: 0.40,
        secMetal: 0.30,
        normalStrength: 4.6
      };
    case 'forged_carbon_rain':
    default:
      return {
        baseRgb: [32, 37, 46],
        secRgb: [78, 86, 102],
        rivetRgb: [162, 170, 182],
        baseRough: 0.25,
        secRough: 0.18,
        baseMetal: 0.34,
        secMetal: 0.56,
        normalStrength: 3.4
      };
  }
}

function buildPreset2KTextures(presetId) {
  if (PRESET_TEX_CACHE.has(presetId)) {
    return PRESET_TEX_CACHE.get(presetId);
  }

  const size = 2048;
  const mask = size - 1;
  const bank = getNoiseBank();
  const nMask = bank.N - 1;
  const pal = getPresetPalette(presetId);
  const { hData, mData } = drawPreset2KGeometry(presetId, size);

  const heightBuf = new Float32Array(size * size);
  const albedoBytes = new Uint8Array(size * size * 4);
  const normalBytes = new Uint8Array(size * size * 4);
  const ormBytes = new Uint8Array(size * size * 4);
  const heightPackBytes = new Uint8Array(size * size * 4);

  // Pass 1: Combine crisp 2K geometric height + tileable physical micro-relief
  for (let y = 0; y < size; y++) {
    const ny = (y >> 1) & nMask;
    const by = (y * 2) & nMask;
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const idx = row + x;
      const o = idx * 4;
      const nx = (x >> 1) & nMask;
      const bx = (x * 2) & nMask;
      const f = bank.fbm[ny * bank.N + nx];
      const br = bank.brush[by * bank.N + bx];
      const hRaw = hData[o] / 255.0;
      const mod = presetId === 'gold_ito_canopy' ? 0.015 : 0.075;
      heightBuf[idx] = Math.max(0.0, Math.min(1.0, hRaw + (f - 0.5) * mod + (br - 0.5) * (mod * 0.45)));
    }
  }

  // Pass 2: Synthesize coupled Albedo, Scharr Normal, ORM (AO/Rough/Metal), and Height/AO/Curv/Flow
  const nStr = pal.normalStrength / 32.0;
  for (let y = 0; y < size; y++) {
    const ym = ((y - 1) & mask) * size;
    const y0 = y * size;
    const yp = ((y + 1) & mask) * size;
    const ny = (y >> 1) & nMask;
    const by = (y * 2) & nMask;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;
      const idx = y0 + x;
      const o = idx * 4;

      const hC = heightBuf[idx];
      const hTL = heightBuf[ym + xm];
      const hT = heightBuf[ym + x];
      const hTR = heightBuf[ym + xp];
      const hL = heightBuf[y0 + xm];
      const hR = heightBuf[y0 + xp];
      const hBL = heightBuf[yp + xm];
      const hB = heightBuf[yp + x];
      const hBR = heightBuf[yp + xp];

      // Scharr tangent-space macro normal
      const gx = (hTR * 3.0 + hR * 10.0 + hBR * 3.0) - (hTL * 3.0 + hL * 10.0 + hBL * 3.0);
      const gy = (hBL * 3.0 + hB * 10.0 + hBR * 3.0) - (hTL * 3.0 + hT * 10.0 + hTR * 3.0);
      const snx = -gx * nStr;
      const sny = gy * nStr;
      const invN = 1.0 / Math.hypot(snx, sny, 1.0);
      normalBytes[o] = Math.max(0, Math.min(255, Math.round((snx * invN * 0.5 + 0.5) * 255)));
      normalBytes[o + 1] = Math.max(0, Math.min(255, Math.round((sny * invN * 0.5 + 0.5) * 255)));
      normalBytes[o + 2] = Math.max(0, Math.min(255, Math.round((invN * 0.5 + 0.5) * 255)));
      normalBytes[o + 3] = 255;

      // Height-based cavity AO + positive bevel curvature
      const hAvg = (hTL + hT + hTR + hL + hR + hBL + hB + hBR) * 0.125;
      const lap = hC - hAvg;
      const cavity = Math.max(0.14, Math.min(1.0, 0.30 + hC * 0.88 + Math.min(0.0, lap * 4.5)));
      const edgeCurv = Math.max(0.0, Math.min(1.0, Math.max(0.0, lap * 9.5) + Math.hypot(gx, gy) * 0.22));

      // Material zone masks
      const secM = mData[o] / 255.0;
      const rivetM = mData[o + 1] / 255.0;
      const flowByte = mData[o + 2];

      const nx = (x >> 1) & nMask;
      const bx = (x * 2) & nMask;
      const f = bank.fbm[ny * bank.N + nx];
      const gr = bank.grain[by * bank.N + bx];
      const br = bank.brush[by * bank.N + bx];
      const panelVar = ((flowByte / 255.0) - 0.5) * 0.16;
      const toneMod = 0.88 + f * 0.18 + (br - 0.5) * 0.08 + panelVar;

      // Coupled Albedo
      let ar = (pal.baseRgb[0] * (1.0 - secM) + pal.secRgb[0] * secM) * toneMod;
      let ag = (pal.baseRgb[1] * (1.0 - secM) + pal.secRgb[1] * secM) * toneMod;
      let ab = (pal.baseRgb[2] * (1.0 - secM) + pal.secRgb[2] * secM) * toneMod;
      if (rivetM > 0.05) {
        ar = ar * (1.0 - rivetM) + pal.rivetRgb[0] * rivetM * (0.92 + gr * 0.16);
        ag = ag * (1.0 - rivetM) + pal.rivetRgb[1] * rivetM * (0.92 + gr * 0.16);
        ab = ab * (1.0 - rivetM) + pal.rivetRgb[2] * rivetM * (0.92 + gr * 0.16);
      }
      // Subtle seam crevice tint inside deep grooves
      const seamDark = 0.42 + 0.58 * cavity;
      albedoBytes[o] = Math.max(0, Math.min(255, Math.round(ar * seamDark)));
      albedoBytes[o + 1] = Math.max(0, Math.min(255, Math.round(ag * seamDark)));
      albedoBytes[o + 2] = Math.max(0, Math.min(255, Math.round(ab * seamDark)));
      albedoBytes[o + 3] = 255;

      // Coupled Roughness & Metalness
      let rough = pal.baseRough * (1.0 - secM) + pal.secRough * secM + (f - 0.5) * 0.14 + (gr - 0.5) * 0.07;
      let metal = pal.baseMetal * (1.0 - secM) + pal.secMetal * secM;
      if (rivetM > 0.05) {
        rough = rough * (1.0 - rivetM) + 0.24 * rivetM;
        metal = metal * (1.0 - rivetM) + 0.96 * rivetM;
      }
      // Deep crevices are rougher (dust/oxide buildup)
      rough = Math.max(0.06, Math.min(0.95, rough + (1.0 - cavity) * 0.22));
      metal = Math.max(0.02, Math.min(0.99, metal * (0.65 + 0.35 * cavity)));

      ormBytes[o] = Math.round(cavity * 255);
      ormBytes[o + 1] = Math.round(rough * 255);
      ormBytes[o + 2] = Math.round(metal * 255);
      ormBytes[o + 3] = 255;

      heightPackBytes[o] = Math.round(hC * 255);
      heightPackBytes[o + 1] = Math.round(cavity * 255);
      heightPackBytes[o + 2] = Math.round(edgeCurv * 255);
      heightPackBytes[o + 3] = flowByte;
    }
  }

  const makeTex = (bytes, isSRGB) => {
    const tex = new THREE.DataTexture(bytes, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.anisotropy = 8;
    tex.channel = 0;
    tex.needsUpdate = true;
    return tex;
  };

  const bundle = {
    resolution: size,
    map: makeTex(albedoBytes, true),
    normalMap: makeTex(normalBytes, false),
    ormMap: makeTex(ormBytes, false),
    heightMap: makeTex(heightPackBytes, false)
  };
  PRESET_TEX_CACHE.set(presetId, bundle);
  return bundle;
}

export function clearBeyondForzaTextureCache() {
  for (const bundle of PRESET_TEX_CACHE.values()) {
    bundle.map.dispose();
    bundle.normalMap.dispose();
    bundle.ormMap.dispose();
    bundle.heightMap.dispose();
  }
  PRESET_TEX_CACHE.clear();
  if (SHARED_MESO_MICRO) {
    SHARED_MESO_MICRO.mesoNormalMap.dispose();
    SHARED_MESO_MICRO.microNormalMap.dispose();
    SHARED_MESO_MICRO = null;
  }
}

// ============================================================================
// 4. Beyond-Forza 8-Layer GLSL ES 3.00 Shader Core (`onBeforeCompile`)
// ============================================================================

const BF_VERTEX_DECLS = /* glsl */ `
uniform vec2 uBfUvScale;
varying vec2 vBfUv;
varying vec3 vBfWorldPos;
varying vec3 vBfWorldNormal;
`;

const BF_VERTEX_BODY = /* glsl */ `
vBfUv = uv * uBfUvScale;
vec4 bfWorldPosition = modelMatrix * vec4( transformed, 1.0 );
vBfWorldPos = bfWorldPosition.xyz;
vBfWorldNormal = normalize( mat3( modelMatrix ) * objectNormal );
`;

const BF_FRAG_HELPERS = /* glsl */ `
// Master + Composer split-compare uniforms
uniform float uMicroEnabled;
uniform float uLeadrKappa;
uniform float uTime;
uniform vec3 uKeyLightWorldDir;
uniform vec3 uFillLightWorldDir;

// Layer 1: Steep POM (16 steps) + Self-Shadowed Micro-Crevices (8 steps)
uniform sampler2D uHeightMap;
uniform float uPomEnabled;
uniform float uPomDepth;
uniform float uPomShadowStrength;

// Layer 2: Kulla-Conty Multi-Scattering Microfacet Energy Conservation
uniform float uKullaEnabled;
uniform float uKullaStrength;

// Layer 3: Thin-Film Airy Spectral Iridescence (380-700 nm)
uniform float uIridEnabled;
uniform float uIridStrength;
uniform float uIridThicknessNm;
uniform float uIridIor;

// Layer 4: Stochastic Micro-Flake Glint BRDF + Independent Clearcoat Micro-Swirl
uniform float uFlakeEnabled;
uniform float uFlakeDensity;
uniform float uFlakeScale;
uniform float uFlakeRoughness;
uniform float uClearcoatBase;
uniform float uClearcoatRoughBase;
uniform float uClearcoatSwirl;

// Layer 5: Anisotropic Tangent-Flow Specular Stretching (alpha_x != alpha_y)
uniform float uAnisoEnabled;
uniform float uAnisoStrength;
uniform float uAnisoAngle;
uniform float uAnisoFlowVar;

// Layer 6: 3-Scale Reoriented Normal Mapping (RNM) + GPU LEADR
uniform sampler2D uMesoNormalMap;
uniform sampler2D uMicroNormalMap;
uniform float uRnmLeadrEnabled;
uniform float uMesoScale;
uniform float uMicroScale;
uniform float uMesoStrength;
uniform float uMicroStrength;

// Layer 7: Lagarde / de Rousiers Specular Cavity Occlusion + Bent-Normal
uniform float uSpecAoEnabled;
uniform float uSpecAoStrength;

// Layer 8: Dynamic Physics-Coupled Weathering
uniform float uWeatherEnabled;
uniform float uWetness;
uniform float uThermalBluing;
uniform float uEdgeWear;
uniform float uGrimeStreaks;

varying vec2 vBfUv;
varying vec3 vBfWorldPos;
varying vec3 vBfWorldNormal;

vec2 bfHash22( vec2 p ) {
  vec3 p3 = fract( vec3( p.xyx ) * vec3( 0.1031, 0.1030, 0.0973 ) );
  p3 += dot( p3, p3.yzx + 33.33 );
  return fract( ( p3.xx + p3.yz ) * p3.zy );
}

float bfValueNoise( vec2 p ) {
  vec2 i = floor( p );
  vec2 f = fract( p );
  vec2 u = f * f * ( 3.0 - 2.0 * f );
  float a = fract( sin( dot( i, vec2( 127.1, 311.7 ) ) ) * 43758.5453 );
  float b = fract( sin( dot( i + vec2( 1.0, 0.0 ), vec2( 127.1, 311.7 ) ) ) * 43758.5453 );
  float c = fract( sin( dot( i + vec2( 0.0, 1.0 ), vec2( 127.1, 311.7 ) ) ) * 43758.5453 );
  float d = fract( sin( dot( i + vec2( 1.0, 1.0 ), vec2( 127.1, 311.7 ) ) ) * 43758.5453 );
  return mix( mix( a, b, u.x ), mix( c, d, u.x ), u.y );
}

float bfFbm3( vec2 p ) {
  float v = 0.0;
  float a = 0.52;
  for ( int i = 0; i < 3; ++i ) {
    v += a * bfValueNoise( p );
    p = p * 2.04 + vec2( 17.3, 9.7 );
    a *= 0.48;
  }
  return v;
}

// Analytical Mikkelsen cotangent frame for tangent-space POM, RNM, and Anisotropy
mat3 bfCotangentFrame( vec3 N, vec3 posView, vec2 uv ) {
  vec3 dp1 = dFdx( posView );
  vec3 dp2 = dFdy( posView );
  vec2 duv1 = dFdx( uv );
  vec2 duv2 = dFdy( uv );
  vec3 dp2perp = cross( dp2, N );
  vec3 dp1perp = cross( N, dp1 );
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt( max( dot( T, T ), dot( B, B ) ) + 1e-8 );
  return mat3( T * invmax, B * invmax, N );
}

// Layer 6: Exact Barre-Brisebois / Colin Hill Reoriented Normal Mapping (RNM)
vec3 bfBlendRNM( vec3 n1, vec3 n2 ) {
  vec3 t = n1 + vec3( 0.0, 0.0, 1.0 );
  vec3 u = n2 * vec3( -1.0, -1.0, 1.0 );
  return normalize( t * ( dot( t, u ) / max( t.z, 1e-4 ) ) - u );
}

// Layer 1: 16-Step Steep Parallax Occlusion Mapping + Secant Refinement
vec2 bfSteepPOM( vec2 baseUv, vec3 viewDirTS, float depthScale, out float outHeight ) {
  const int POM_STEPS = 16;
  float zSafe = max( abs( viewDirTS.z ), 0.24 );
  vec2 maxShift = ( viewDirTS.xy / zSafe ) * depthScale;
  vec2 stepUv = maxShift / float( POM_STEPS );
  float stepLayer = 1.0 / float( POM_STEPS );

  vec2 curUv = baseUv;
  float curLayer = 0.0;
  float curH = texture2D( uHeightMap, curUv ).r;
  float prevLayer = 0.0;
  float prevH = curH;
  vec2 prevUv = curUv;

  for ( int i = 0; i < POM_STEPS; ++i ) {
    if ( curLayer >= ( 1.0 - curH ) ) {
      break;
    }
    prevUv = curUv;
    prevLayer = curLayer;
    prevH = curH;
    curUv -= stepUv;
    curLayer += stepLayer;
    curH = texture2D( uHeightMap, curUv ).r;
  }

  float afterD = ( 1.0 - curH ) - curLayer;
  float beforeD = ( 1.0 - prevH ) - prevLayer;
  float w = clamp( afterD / ( afterD - beforeD + 1e-5 ), 0.0, 1.0 );
  vec2 finalUv = mix( curUv, prevUv, w );
  outHeight = texture2D( uHeightMap, finalUv ).r;
  return finalUv;
}

// Layer 1b: 8-Step Tangent-Space Self-Shadowing Micro-Crevice Raymarch
float bfPomSelfShadow( vec2 pomUv, float baseH, vec3 lightDirTS, float depthScale, float shadowStr ) {
  if ( lightDirTS.z <= 0.04 || shadowStr <= 0.001 ) {
    return 1.0;
  }
  const int SHADOW_STEPS = 8;
  float zSafe = max( lightDirTS.z, 0.22 );
  vec2 maxShift = ( lightDirTS.xy / zSafe ) * depthScale * 1.15;
  vec2 stepUv = maxShift / float( SHADOW_STEPS );
  float stepH = ( 1.0 - baseH ) / float( SHADOW_STEPS );

  float maxOcc = 0.0;
  vec2 sUv = pomUv;
  float rayH = baseH;
  for ( int i = 1; i <= SHADOW_STEPS; ++i ) {
    sUv += stepUv;
    rayH += stepH;
    float sH = texture2D( uHeightMap, sUv ).r;
    float delta = sH - rayH;
    if ( delta > 0.0 ) {
      float falloff = 1.0 - float( i - 1 ) / float( SHADOW_STEPS );
      maxOcc = max( maxOcc, delta * falloff * 3.1 );
    }
  }
  return 1.0 - clamp( maxOcc * shadowStr, 0.0, 0.86 );
}

// Layer 2: Analytical Directional Albedo Polynomial for Kulla-Conty E_ms
vec2 bfKullaDFG( float NoV, float rough ) {
  const vec4 c0 = vec4( -1.0, -0.0275, -0.572, 0.022 );
  const vec4 c1 = vec4( 1.0, 0.0425, 1.04, -0.04 );
  vec4 r = rough * c0 + c1;
  float a004 = min( r.x * r.x, exp2( -9.28 * NoV ) ) * r.x + r.y;
  return vec2( -1.04, 1.04 ) * a004 + r.zw;
}

// Layer 3: Genuine Thin-Film Airy Spectral Iridescence (380-700 nm, 6 spectral bands)
vec3 bfAirySpectralIridescence( float cosTheta1, float thicknessNm, float nFilm, vec3 baseF0 ) {
  float sin2T2 = ( 1.0 - cosTheta1 * cosTheta1 ) / max( nFilm * nFilm, 1.01 );
  float cosTheta2 = sqrt( max( 1.0 - sin2T2, 0.001 ) );
  float opd = 2.0 * nFilm * max( thicknessNm, 20.0 ) * cosTheta2;

  // Air -> film Fresnel amplitude
  float r12 = ( 1.0 - nFilm ) / ( 1.0 + nFilm );
  float r12_2 = r12 * r12;
  // Substrate Fresnel amplitude estimate
  float subR = clamp( max( max( baseF0.r, baseF0.g ), baseF0.b ), 0.08, 0.96 );
  float r23 = sqrt( subR );
  float r23_2 = r23 * r23;
  float phaseShift = ( subR > 0.45 ) ? 2.15 : 3.14159265;

  // 6 spectral wavelengths spanning 420 nm .. 665 nm with calibrated linear RGB weights
  float wls[6];
  wls[0] = 425.0; wls[1] = 468.0; wls[2] = 515.0;
  wls[3] = 558.0; wls[4] = 605.0; wls[5] = 655.0;

  vec3 rgbW[6];
  rgbW[0] = vec3( 0.14, 0.02, 0.44 );
  rgbW[1] = vec3( 0.02, 0.14, 0.56 );
  rgbW[2] = vec3( 0.04, 0.46, 0.14 );
  rgbW[3] = vec3( 0.34, 0.44, 0.02 );
  rgbW[4] = vec3( 0.56, 0.16, 0.01 );
  rgbW[5] = vec3( 0.42, 0.03, 0.01 );

  vec3 specRGB = vec3( 0.0 );
  for ( int i = 0; i < 6; ++i ) {
    float phi = ( 6.2831853 * opd ) / wls[i] + phaseShift;
    float cPhi = cos( phi );
    float num = r12_2 + r23_2 + 2.0 * r12 * r23 * cPhi;
    float den = 1.0 + r12_2 * r23_2 + 2.0 * r12 * r23 * cPhi;
    float R = clamp( num / max( den, 1e-4 ), 0.0, 1.0 );
    specRGB += rgbW[i] * R;
  }
  return clamp( specRGB * 1.18, 0.0, 1.35 );
}

// Layer 4: Footprint-Filtered Stochastic Micro-Flake Glint BRDF (Dual-Octave Anti-Aliased)
vec3 bfEvaluateFlakeGlint( vec2 uv, mat3 tbn, vec3 viewDir, vec3 keyDir, vec3 fillDir, float scale, float tiltRough, float density ) {
  if ( density <= 0.001 ) return vec3( 0.0 );
  float fp = max( length( fwidth( uv ) ), 1e-5 );
  float targetOct = log2( max( 1.0, fp * scale * 2.2 ) );
  float oct0 = floor( targetOct );
  float octFrac = fract( targetOct );
  float s0 = max( 16.0, scale / exp2( oct0 ) );
  float s1 = max( 16.0, s0 * 0.5 );

  vec3 glintAcc = vec3( 0.0 );
  for ( int k = 0; k < 2; ++k ) {
    float curS = ( k == 0 ) ? s0 : s1;
    float wOct = ( k == 0 ) ? ( 1.0 - octFrac ) : octFrac;
    vec2 cell = floor( uv * curS );
    vec2 rndA = bfHash22( cell );
    vec2 rndB = bfHash22( cell + vec2( 41.7, 19.3 ) );

    // Flake spatial presence density gate
    float activeFlake = smoothstep( 1.0 - density * 0.92, 1.0 - density * 0.42 + 0.08, rndB.x );
    vec2 tilt = ( rndA * 2.0 - 1.0 ) * tiltRough * 1.85;
    vec3 flakeN_ts = normalize( vec3( tilt.x, tilt.y, 1.0 ) );
    vec3 flakeN = normalize( tbn * flakeN_ts );

    vec3 hKey = normalize( keyDir + viewDir );
    vec3 hFill = normalize( fillDir + viewDir );
    float nhK = max( dot( flakeN, hKey ), 0.0 );
    float nhF = max( dot( flakeN, hFill ), 0.0 );
    float sparkK = pow( nhK, 140.0 ) * 2.8 + pow( nhK, 28.0 ) * 0.28;
    float sparkF = pow( nhF, 110.0 ) * 1.35;

    // Subtle metallic color glint shift per flake
    vec3 flakeTint = mix( vec3( 0.86, 0.91, 1.0 ), vec3( 1.0, 0.94, 0.84 ), rndB.y );
    glintAcc += flakeTint * ( sparkK + sparkF ) * activeFlake * wOct;
  }

  // Smooth footprint convergence: avoids sub-pixel twinkle aliasing at extreme distance
  float atten = exp( -0.08 * max( 0.0, targetOct ) );
  return glintAcc * density * atten;
}

// Layer 4b: Independent Clearcoat Circular Polish Micro-Swirl Normal (Tangent Space)
vec3 bfClearcoatSwirlNormal( vec2 uv, float strength ) {
  if ( strength <= 0.001 ) return vec3( 0.0, 0.0, 1.0 );
  float fp = max( length( fwidth( uv ) ), 1e-5 );
  float band = exp( -140.0 * fp * fp );
  vec2 p = uv * 18.0;
  vec2 cell = floor( p );
  vec2 f = fract( p ) - 0.5;
  vec2 rnd = bfHash22( cell + vec2( 7.1, 13.9 ) );
  vec2 d = f - ( rnd - 0.5 ) * 0.35;
  float r = length( d );
  float rings = sin( r * 92.0 + rnd.x * 6.283 ) * exp( -r * 4.5 );
  vec2 dir = d / max( r, 1e-3 );
  vec2 grad = dir * rings * strength * 0.14 * band;
  return normalize( vec3( grad.x, grad.y, 1.0 ) );
}

// Layer 8: Animated Raindrop Ripples + Clinging Micro-Beads (Tangent Space Normal)
vec3 bfRaindropNormal( vec2 uv, float wetness, float t ) {
  if ( wetness <= 0.01 ) return vec3( 0.0, 0.0, 1.0 );
  vec2 grad = vec2( 0.0 );
  // 2 staggered ripple layers + static surface beads
  for ( int layer = 0; layer < 2; ++layer ) {
    float scale = ( layer == 0 ) ? 10.5 : 17.0;
    vec2 p = uv * scale;
    vec2 cell = floor( p );
    vec2 f = fract( p );
    vec2 rnd = bfHash22( cell + vec2( float( layer ) * 31.7, 5.3 ) );
    float phase = fract( t * ( 0.42 + rnd.x * 0.35 ) + rnd.y );
    vec2 d = f - ( 0.2 + 0.6 * rnd );
    float dist = length( d );
    float ringR = phase * 0.46;
    float env = exp( -pow( ( dist - ringR ) * 18.0, 2.0 ) ) * ( 1.0 - phase );
    float wave = cos( ( dist - ringR ) * 55.0 ) * env;
    grad += ( d / max( dist, 1e-3 ) ) * wave * 0.24;

    // Clinging glossy rain micro-beads
    vec2 beadP = uv * ( 28.0 + float( layer ) * 14.0 );
    vec2 bCell = floor( beadP );
    vec2 bF = fract( beadP ) - 0.5;
    vec2 bRnd = bfHash22( bCell + vec2( 11.4, 23.8 + float( layer ) ) );
    if ( bRnd.x > 0.42 ) {
      vec2 bd = bF - ( bRnd - 0.5 ) * 0.36;
      float br = length( bd );
      float rad = 0.14 + 0.12 * bRnd.y;
      if ( br < rad ) {
        grad += ( bd / max( rad, 1e-3 ) ) * 0.42 * ( 1.0 - br / rad );
      }
    }
  }
  return normalize( vec3( grad * wetness, 1.0 ) );
}
`;

const BF_POM_PREAMBLE = /* glsl */ `
#include <logdepthbuf_fragment>
// Beyond-Forza Pre-Sampling: Tangent Frame, Layer 1 Steep POM (16-step) + Self-Shadow (8-step)
float bfMaster = clamp( uMicroEnabled, 0.0, 1.0 );
vec3 bfViewDir = normalize( vViewPosition );
vec3 bfGeomN = normalize( vNormal ) * ( gl_FrontFacing ? 1.0 : -1.0 );
mat3 bfTBN = bfCotangentFrame( bfGeomN, -vViewPosition, vBfUv );
vec3 bfViewTS = normalize( vec3( dot( bfViewDir, bfTBN[0] ), dot( bfViewDir, bfTBN[1] ), dot( bfViewDir, bfTBN[2] ) ) );

float bfPomH = 0.65;
vec2 bfPomUv = vBfUv;
float bfPomShadow = 1.0;
if ( bfMaster > 0.5 && uPomEnabled > 0.5 && uPomDepth > 0.0005 ) {
  bfPomUv = bfSteepPOM( vBfUv, bfViewTS, uPomDepth, bfPomH );
  vec3 bfKeyView = normalize( mat3( viewMatrix ) * uKeyLightWorldDir );
  vec3 bfKeyTS = normalize( vec3( dot( bfKeyView, bfTBN[0] ), dot( bfKeyView, bfTBN[1] ), dot( bfKeyView, bfTBN[2] ) ) );
  bfPomShadow = bfPomSelfShadow( bfPomUv, bfPomH, bfKeyTS, uPomDepth, uPomShadowStrength );
} else {
  bfPomH = texture2D( uHeightMap, vBfUv ).r;
}
vec2 bfPomDelta = bfPomUv - vBfUv;
vec4 bfHeightSample = texture2D( uHeightMap, bfPomUv );

// Layer 8: Precompute Curvature Edge-Chipping, Airflow Oil Streaks, and Wetness masks
float bfWeatherMask = bfMaster * uWeatherEnabled;
vec3 bfWn = normalize( vBfWorldNormal );
float bfGeoCurv = clamp(
  ( length( dFdx( bfWn ) ) + length( dFdy( bfWn ) ) ) /
  max( length( dFdx( vBfWorldPos ) ) + length( dFdy( vBfWorldPos ) ), 1e-4 ) * 0.075,
  0.0,
  1.0
);
float bfChipNoise = bfFbm3( bfPomUv * 19.0 );
float bfEdgeChip = smoothstep( 0.34, 0.72, ( bfGeoCurv * 0.65 + bfHeightSample.b * 0.85 ) * ( 0.55 + 0.85 * bfChipNoise ) ) * uEdgeWear * bfWeatherMask;
float bfStreakN = bfFbm3( vec2( bfPomUv.x * 2.4, bfPomUv.y * 18.0 + bfHeightSample.a * 4.0 ) );
float bfGrime = smoothstep( 0.42, 0.84, bfStreakN * ( 1.25 - bfHeightSample.g * 0.55 ) ) * uGrimeStreaks * bfWeatherMask;
float bfWet = clamp( uWetness * bfWeatherMask, 0.0, 1.0 );
float bfTherm = clamp( uThermalBluing * bfWeatherMask, 0.0, 1.0 );
`;

const BF_MAP_FRAGMENT = /* glsl */ `
#ifdef USE_MAP
  vec4 sampledDiffuseColor = texture2D( map, bfPomUv );
  diffuseColor *= sampledDiffuseColor;
#endif
if ( bfWeatherMask > 0.001 ) {
  // Bare titanium/aluminum edge chipping exposes bright metallic substrate
  diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.76, 0.79, 0.83 ), bfEdgeChip * 0.85 );
  // Airflow hydraulic oil / soot streaks darken recessed trailing zones
  diffuseColor.rgb = mix( diffuseColor.rgb, diffuseColor.rgb * vec3( 0.36, 0.33, 0.30 ), bfGrime * 0.72 );
  // Thermal oxide heat-tarnish straw -> bronze -> cobalt tint on hot titanium panels
  float heatBand = clamp( ( bfHeightSample.a * 0.65 + bfFbm3( bfPomUv * 3.8 ) * 0.55 ), 0.0, 1.0 );
  vec3 heatTint = mix( vec3( 1.08, 0.90, 0.62 ), vec3( 0.52, 0.64, 1.18 ), smoothstep( 0.25, 0.82, heatBand ) );
  diffuseColor.rgb *= mix( vec3( 1.0 ), heatTint, bfTherm * 0.42 );
}
`;

const BF_ROUGHNESS_FRAGMENT = /* glsl */ `
float roughnessFactor = roughness;
#ifdef USE_ROUGHNESSMAP
  vec4 texelRoughness = texture2D( roughnessMap, bfPomUv );
  roughnessFactor *= texelRoughness.g;
#endif
if ( bfWeatherMask > 0.001 ) {
  roughnessFactor = mix( roughnessFactor, 0.22, bfEdgeChip * 0.75 );
  roughnessFactor = mix( roughnessFactor, 0.34, bfGrime * 0.45 );
}
`;

const BF_METALNESS_FRAGMENT = /* glsl */ `
float metalnessFactor = metalness;
#ifdef USE_METALNESSMAP
  vec4 texelMetalness = texture2D( metalnessMap, bfPomUv );
  metalnessFactor *= texelMetalness.b;
#endif
if ( bfWeatherMask > 0.001 ) {
  metalnessFactor = mix( metalnessFactor, 0.96, bfEdgeChip * 0.88 );
  metalnessFactor = mix( metalnessFactor, metalnessFactor * 0.55, bfGrime * 0.55 );
  // Wet porosity darkening (stronger on dielectric paint/composite than bare metal)
  float porous = 1.0 - metalnessFactor * 0.65;
  diffuseColor.rgb = mix( diffuseColor.rgb, pow( max( diffuseColor.rgb, vec3( 1e-4 ) ), vec3( 1.48 ) ) * 0.76, bfWet * porous );
  // Water sheet collapses surface roughness toward glossy liquid film
  roughnessFactor = mix( roughnessFactor, 0.045, bfWet * 0.82 );
}
`;

const BF_NORMAL_MAPS_FRAGMENT = /* glsl */ `
#ifdef USE_NORMALMAP_TANGENTSPACE
  vec3 bfMacroN = texture2D( normalMap, bfPomUv ).xyz * 2.0 - 1.0;
  bfMacroN.xy *= normalScale;
  bfMacroN = normalize( bfMacroN );
#else
  vec3 bfMacroN = vec3( 0.0, 0.0, 1.0 );
#endif

vec3 bfFinalTSN = bfMacroN;
if ( bfMaster > 0.5 && uRnmLeadrEnabled > 0.5 ) {
  float bfFootprint = max( length( fwidth( bfPomUv ) ), 1e-5 );
  float mesoAtten = exp( -1.6 * pow( 3.14159 * uMesoScale * bfFootprint * 0.22, 2.0 ) );
  float microAtten = exp( -1.6 * pow( 3.14159 * uMicroScale * bfFootprint * 0.14, 2.0 ) );

  vec3 bfMesoN = texture2D( uMesoNormalMap, bfPomUv * uMesoScale ).xyz * 2.0 - 1.0;
  bfMesoN.xy *= uMesoStrength * mesoAtten;
  bfMesoN = normalize( bfMesoN );

  vec3 bfMicroN = texture2D( uMicroNormalMap, bfPomUv * uMicroScale ).xyz * 2.0 - 1.0;
  bfMicroN.xy *= uMicroStrength * microAtten;
  bfMicroN = normalize( bfMicroN );

  // Layer 6: Exact 3-Scale Quaternion Reoriented Normal Mapping (RNM)
  bfFinalTSN = bfBlendRNM( bfBlendRNM( bfMacroN, bfMesoN ), bfMicroN );
}

vec3 bfRainTSN = bfRaindropNormal( bfPomUv, bfWet, uTime );
if ( bfWet > 0.01 ) {
  bfFinalTSN = bfBlendRNM( bfFinalTSN, normalize( vec3( bfRainTSN.xy * 0.55, 1.0 ) ) );
}

normal = normalize( bfTBN * bfFinalTSN );

// Layer 6b: GPU dFdx/dFdy Toksvig / LEADR Anti-Firefly Roughness Broadening
if ( bfMaster > 0.5 && uRnmLeadrEnabled > 0.5 && uLeadrKappa > 0.001 ) {
  vec3 bfDNdx = dFdx( normal );
  vec3 bfDNdy = dFdy( normal );
  float bfNormVar = clamp( dot( bfDNdx, bfDNdx ) + dot( bfDNdy, bfDNdy ), 0.0, 2.5 );
  roughnessFactor = clamp( sqrt( roughnessFactor * roughnessFactor + uLeadrKappa * bfNormVar ), 0.04, 1.0 );
}
`;

const BF_CLEARCOAT_NORMAL_FRAGMENT = /* glsl */ `
#include <clearcoat_normal_fragment_maps>
#ifdef USE_CLEARCOAT
if ( bfMaster > 0.5 ) {
  vec3 ccTS = vec3( 0.0, 0.0, 1.0 );
  if ( uFlakeEnabled > 0.5 && uClearcoatSwirl > 0.001 ) {
    ccTS = bfClearcoatSwirlNormal( bfPomUv, uClearcoatSwirl );
  }
  if ( bfWet > 0.01 ) {
    ccTS = bfBlendRNM( ccTS, bfRainTSN );
  }
  clearcoatNormal = normalize( bfTBN * ccTS );
}
#endif
`;

const BF_LIGHTS_PHYSICAL_INJECT = /* glsl */ `
#include <lights_physical_fragment>
// Layer 4 & 8: Live Clearcoat control (disabled in Stock Three.js compare pass)
#ifdef USE_CLEARCOAT
  float bfActiveCC = max( uClearcoatBase * uFlakeEnabled, bfWet * 0.96 ) * bfMaster;
  material.clearcoat = clamp( bfActiveCC, 0.0, 1.0 );
  material.clearcoatRoughness = clamp( mix( uClearcoatRoughBase, 0.042, bfWet ), 0.04, 1.0 );
#endif

// Layer 5: Anisotropic Tangent-Flow Specular Stretching (alpha_x != alpha_y)
#ifdef USE_ANISOTROPY
  float bfAnisoAmt = clamp( uAnisoStrength * uAnisoEnabled * bfMaster, 0.0, 0.95 );
  float bfFlowAngle = uAnisoAngle + ( bfHeightSample.a - 0.5 ) * uAnisoFlowVar;
  vec2 bfAnisoDir = vec2( cos( bfFlowAngle ), sin( bfFlowAngle ) );
  material.anisotropy = bfAnisoAmt;
  material.alphaT = mix( pow2( material.roughness ), 1.0, pow2( bfAnisoAmt ) );
  material.anisotropyT = normalize( bfTBN[0] * bfAnisoDir.x + bfTBN[1] * bfAnisoDir.y );
  material.anisotropyB = normalize( bfTBN[1] * bfAnisoDir.x - bfTBN[0] * bfAnisoDir.y );
#endif
`;

const BF_POST_LIGHTS_INJECT = /* glsl */ `
#include <lights_fragment_end>
if ( bfMaster > 0.5 ) {
  float bfNoV = saturate( dot( geometryNormal, geometryViewDir ) );

  // Layer 1b: Apply 8-step Steep POM self-shadowing inside micro-crevices & rivet wells
  reflectedLight.directDiffuse *= bfPomShadow;
  reflectedLight.directSpecular *= bfPomShadow;

  // Layer 2: Kulla-Conty Multi-Scattering Microfacet Energy Conservation (E_ms)
  if ( uKullaEnabled > 0.5 && uKullaStrength > 0.001 ) {
    vec2 bfDfg = bfKullaDFG( bfNoV, material.roughness );
    float bfEss = clamp( bfDfg.x + bfDfg.y, 0.08, 1.0 );
    float bfEms = 1.0 - bfEss;
    vec3 bfF0 = material.specularColor;
    vec3 bfFavg = bfF0 + ( vec3( 1.0 ) - bfF0 ) * 0.047619;
    // Direct specular multi-bounce recovery omitted by single-scatter Stock GGX
    vec3 bfDirectKulla = vec3( 1.0 ) + bfF0 * ( 1.0 / bfEss - 1.0 ) * ( 0.85 * uKullaStrength );
    reflectedLight.directSpecular *= bfDirectKulla;
    // Indirect rough-metal multi-bounce energy recovery
    vec3 bfMultiBoost = bfFavg * bfEms / max( vec3( 0.05 ), vec3( 1.0 ) - bfFavg * bfEms );
    reflectedLight.indirectSpecular += reflectedLight.indirectSpecular * bfMultiBoost * ( 0.72 * uKullaStrength );
  }

  // Layer 3: Thin-Film Airy Spectral Iridescence (380-700 nm + Thermal Bluing Oxide)
  float effIrid = clamp( ( uIridStrength * uIridEnabled ) + bfTherm * 0.85, 0.0, 1.65 );
  if ( effIrid > 0.005 ) {
    float localThick = uIridThicknessNm + ( bfHeightSample.a - 0.5 ) * 170.0 + bfTherm * ( 130.0 * bfFbm3( bfPomUv * 3.2 ) );
    vec3 airyF = bfAirySpectralIridescence( bfNoV, localThick, uIridIor, material.specularColor );
    float grazingBoost = mix( 0.58, 1.15, pow( 1.0 - bfNoV, 1.35 ) );
    float blendW = clamp( effIrid * grazingBoost * 0.68, 0.0, 0.88 );
    vec3 iridTint = mix( vec3( 1.0 ), airyF / max( vec3( 0.14 ), material.specularColor + vec3( 0.14 ) ), blendW );
    reflectedLight.directSpecular *= mix( vec3( 1.0 ), iridTint, 0.82 );
    reflectedLight.indirectSpecular = mix( reflectedLight.indirectSpecular, reflectedLight.indirectSpecular * airyF * 1.45, blendW * 0.78 );
  }

  // Layer 4: Stochastic Micro-Flake Metallic Glint BRDF
  if ( uFlakeEnabled > 0.5 && uFlakeDensity > 0.005 ) {
    vec3 bfKeyV = normalize( mat3( viewMatrix ) * uKeyLightWorldDir );
    vec3 bfFillV = normalize( mat3( viewMatrix ) * uFillLightWorldDir );
    vec3 flakeGlint = bfEvaluateFlakeGlint(
      bfPomUv, bfTBN, geometryViewDir, bfKeyV, bfFillV,
      uFlakeScale, uFlakeRoughness, uFlakeDensity
    );
    vec3 flakeCol = mix( vec3( 0.85, 0.90, 0.96 ), material.specularColor * 1.35, metalnessFactor );
    reflectedLight.directSpecular += flakeGlint * flakeCol * bfPomShadow * 0.58;
  }
}
`;

const BF_AOMAP_FRAGMENT = /* glsl */ `
#ifdef USE_AOMAP
  float bfStockAo = ( texture2D( aoMap, bfPomUv ).r - 1.0 ) * aoMapIntensity + 1.0;
#else
  float bfStockAo = 1.0;
#endif
if ( bfMaster > 0.5 && uSpecAoEnabled > 0.5 ) {
  float bfDotNV = saturate( dot( geometryNormal, geometryViewDir ) );
  float bfCavity = mix( 1.0, bfHeightSample.g, clamp( uSpecAoStrength, 0.0, 1.35 ) );
  bfCavity = clamp( bfCavity, 0.05, 1.0 );
  // Layer 7: Lagarde / de Rousiers Specular Cavity Occlusion
  float bfSpecAO = clamp( pow( bfDotNV + bfCavity, exp2( -16.0 * material.roughness - 1.0 ) ) - 1.0 + bfCavity, 0.0, 1.0 );
  // Bent-Normal crevice horizon darkening prevents glowing HDRI leakage in seams & rivet wells
  float bfBentHorizon = mix( 0.34 + 0.66 * smoothstep( 0.0, 0.72, bfDotNV ), 1.0, smoothstep( 0.35, 0.88, bfCavity ) );
  float bfTotalSpecAO = bfSpecAO * bfBentHorizon;

  reflectedLight.indirectDiffuse *= pow( bfCavity, 1.25 );
  reflectedLight.indirectSpecular *= bfTotalSpecAO;
  #if defined( USE_CLEARCOAT )
    clearcoatSpecularIndirect *= mix( 1.0, bfTotalSpecAO, 0.75 );
  #endif
} else {
  reflectedLight.indirectDiffuse *= bfStockAo;
  #if defined( USE_ENVMAP ) && defined( STANDARD )
    float bfDotNVStock = saturate( dot( geometryNormal, geometryViewDir ) );
    reflectedLight.indirectSpecular *= computeSpecularOcclusion( bfDotNVStock, bfStockAo, material.roughness );
  #endif
}
`;

// ============================================================================
// 5. Public Factory: createBeyondForzaMaterial(presetId, options)
// ============================================================================

export function createBeyondForzaMaterial(presetId = 'sr71_titanium', options = {}) {
  const preset = BEYOND_FORZA_PRESETS[presetId] || BEYOND_FORZA_PRESETS.sr71_titanium;
  const cfg = { ...preset.defaults, ...options };
  const texBundle = buildPreset2KTextures(preset.id);
  const sharedMM = getSharedMesoMicroNormals();

  const uvScaleArr = Array.isArray(cfg.uvScale) ? cfg.uvScale : [cfg.uvScale || 2.0, cfg.uvScale || 2.0];

  const uniforms = {
    // Master & TeleionHyperrealComposer split-compare hooks
    uMicroEnabled: { value: 1.0 },
    uLeadrKappa: { value: cfg.leadrKappa },
    uTime: { value: 0.0 },
    uBfUvScale: { value: new THREE.Vector2(uvScaleArr[0], uvScaleArr[1]) },
    uKeyLightWorldDir: { value: new THREE.Vector3(0.55, 0.72, 0.42).normalize() },
    uFillLightWorldDir: { value: new THREE.Vector3(-0.68, 0.36, 0.63).normalize() },

    // Layer 1: Steep POM + Self-Shadows
    uHeightMap: { value: texBundle.heightMap },
    uPomEnabled: { value: 1.0 },
    uPomDepth: { value: cfg.pomDepth },
    uPomShadowStrength: { value: cfg.pomShadowStrength },

    // Layer 2: Kulla-Conty Multi-Scattering
    uKullaEnabled: { value: 1.0 },
    uKullaStrength: { value: cfg.kullaStrength },

    // Layer 3: Thin-Film Airy Spectral Iridescence
    uIridEnabled: { value: 1.0 },
    uIridStrength: { value: cfg.iridStrength },
    uIridThicknessNm: { value: cfg.iridThicknessNm },
    uIridIor: { value: cfg.iridIor },

    // Layer 4: Stochastic Micro-Flake Glint + Clearcoat Swirl
    uFlakeEnabled: { value: 1.0 },
    uFlakeDensity: { value: cfg.flakeDensity },
    uFlakeScale: { value: cfg.flakeScale },
    uFlakeRoughness: { value: cfg.flakeRoughness },
    uClearcoatBase: { value: cfg.clearcoatBase },
    uClearcoatRoughBase: { value: cfg.clearcoatRoughness },
    uClearcoatSwirl: { value: cfg.clearcoatSwirl },

    // Layer 5: Anisotropy
    uAnisoEnabled: { value: 1.0 },
    uAnisoStrength: { value: cfg.anisoStrength },
    uAnisoAngle: { value: cfg.anisoAngle },
    uAnisoFlowVar: { value: cfg.anisoFlowVar },

    // Layer 6: 3-Scale RNM + LEADR
    uMesoNormalMap: { value: sharedMM.mesoNormalMap },
    uMicroNormalMap: { value: sharedMM.microNormalMap },
    uRnmLeadrEnabled: { value: 1.0 },
    uMesoScale: { value: cfg.mesoScale },
    uMicroScale: { value: cfg.microScale },
    uMesoStrength: { value: cfg.mesoStrength },
    uMicroStrength: { value: cfg.microStrength },

    // Layer 7: Lagarde Specular Cavity AO + Bent-Normal
    uSpecAoEnabled: { value: 1.0 },
    uSpecAoStrength: { value: cfg.specAoStrength },

    // Layer 8: Physics Weathering
    uWeatherEnabled: { value: 1.0 },
    uWetness: { value: cfg.wetness },
    uThermalBluing: { value: cfg.thermalBluing },
    uEdgeWear: { value: cfg.edgeWear },
    uGrimeStreaks: { value: cfg.grimeStreaks }
  };

  // Ensure USE_CLEARCOAT & USE_ANISOTROPY always compile with zero runtime recompilation
  const material = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(0xffffff),
    map: texBundle.map,
    normalMap: texBundle.normalMap,
    normalScale: new THREE.Vector2(1.0, 1.0),
    roughnessMap: texBundle.ormMap,
    metalnessMap: texBundle.ormMap,
    aoMap: texBundle.ormMap,
    aoMapIntensity: 0.75,
    roughness: 1.0,
    metalness: 1.0,
    clearcoat: Math.max(0.02, cfg.clearcoatBase),
    clearcoatRoughness: cfg.clearcoatRoughness,
    anisotropy: Math.max(0.02, cfg.anisoStrength),
    anisotropyRotation: cfg.anisoAngle,
    envMapIntensity: cfg.envMapIntensity,
    ior: 1.52
  });

  material.customProgramCacheKey = () => 'teleion-beyond-forza-8layer-v1';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\n${BF_VERTEX_DECLS}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\n${BF_VERTEX_BODY}`);

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\n${BF_FRAG_HELPERS}`)
      .replace('#include <logdepthbuf_fragment>', BF_POM_PREAMBLE)
      .replace('#include <map_fragment>', BF_MAP_FRAGMENT)
      .replace('#include <roughnessmap_fragment>', BF_ROUGHNESS_FRAGMENT)
      .replace('#include <metalnessmap_fragment>', BF_METALNESS_FRAGMENT)
      .replace('#include <normal_fragment_maps>', BF_NORMAL_MAPS_FRAGMENT)
      .replace('#include <clearcoat_normal_fragment_maps>', BF_CLEARCOAT_NORMAL_FRAGMENT)
      .replace('#include <lights_physical_fragment>', BF_LIGHTS_PHYSICAL_INJECT)
      .replace('#include <lights_fragment_end>', BF_POST_LIGHTS_INJECT)
      .replace('#include <aomap_fragment>', BF_AOMAP_FRAGMENT);
  };

  material.needsUpdate = true;

  const textures = {
    resolution: texBundle.resolution,
    map: texBundle.map,
    normalMap: texBundle.normalMap,
    ormMap: texBundle.ormMap,
    heightMap: texBundle.heightMap,
    mesoNormalMap: sharedMM.mesoNormalMap,
    microNormalMap: sharedMM.microNormalMap
  };

  const applyPreset = (nextPresetId) => {
    const nextPreset = BEYOND_FORZA_PRESETS[nextPresetId] || BEYOND_FORZA_PRESETS.sr71_titanium;
    const nextTex = buildPreset2KTextures(nextPreset.id);
    const d = nextPreset.defaults;

    material.map = nextTex.map;
    material.normalMap = nextTex.normalMap;
    material.roughnessMap = nextTex.ormMap;
    material.metalnessMap = nextTex.ormMap;
    material.aoMap = nextTex.ormMap;
    material.envMapIntensity = d.envMapIntensity;

    uniforms.uHeightMap.value = nextTex.heightMap;
    uniforms.uBfUvScale.value.set(d.uvScale[0], d.uvScale[1]);
    uniforms.uPomDepth.value = d.pomDepth;
    uniforms.uPomShadowStrength.value = d.pomShadowStrength;
    uniforms.uKullaStrength.value = d.kullaStrength;
    uniforms.uIridStrength.value = d.iridStrength;
    uniforms.uIridThicknessNm.value = d.iridThicknessNm;
    uniforms.uIridIor.value = d.iridIor;
    uniforms.uFlakeDensity.value = d.flakeDensity;
    uniforms.uFlakeScale.value = d.flakeScale;
    uniforms.uFlakeRoughness.value = d.flakeRoughness;
    uniforms.uClearcoatBase.value = d.clearcoatBase;
    uniforms.uClearcoatRoughBase.value = d.clearcoatRoughness;
    uniforms.uClearcoatSwirl.value = d.clearcoatSwirl;
    uniforms.uAnisoStrength.value = d.anisoStrength;
    uniforms.uAnisoAngle.value = d.anisoAngle;
    uniforms.uAnisoFlowVar.value = d.anisoFlowVar;
    uniforms.uMesoScale.value = d.mesoScale;
    uniforms.uMicroScale.value = d.microScale;
    uniforms.uMesoStrength.value = d.mesoStrength;
    uniforms.uMicroStrength.value = d.microStrength;
    uniforms.uLeadrKappa.value = d.leadrKappa;
    uniforms.uSpecAoStrength.value = d.specAoStrength;
    uniforms.uWetness.value = d.wetness;
    uniforms.uThermalBluing.value = d.thermalBluing;
    uniforms.uEdgeWear.value = d.edgeWear;
    uniforms.uGrimeStreaks.value = d.grimeStreaks;

    textures.map = nextTex.map;
    textures.normalMap = nextTex.normalMap;
    textures.ormMap = nextTex.ormMap;
    textures.heightMap = nextTex.heightMap;
    return nextPreset;
  };

  const dispose = () => {
    material.dispose();
  };

  const handle = {
    presetId: preset.id,
    material,
    uniforms,
    textures,
    applyPreset,
    dispose
  };
  material.userData = material.userData || {};
  material.userData.teleionBeyondForza = handle;
  return handle;
}

export default createBeyondForzaMaterial;

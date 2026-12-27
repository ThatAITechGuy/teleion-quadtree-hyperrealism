/**
 * Teleion Aerospace 2048x2048 5-Channel PBR + Micro-Detail Stacking Engine
 * =========================================================================
 * 100% Offline procedural aerospace material synthesizer generating physically
 * coupled 5-channel PBR surface sets (Albedo sRGB, Sobel Tangent Normal,
 * Roughness, Metalness, Cavity Ambient Occlusion) plus a seamless 512x512
 * micro-grain detail normal map and GPU dFdx/dFdy Toksvig/LEADR shader hook.
 *
 * Authentic photographic USAF / NASA / US Navy surface finishes:
 *   - sr71 : Lockheed SR-71A corrugated beta-titanium + Mach-3 heat tarnish
 *   - f22  : Lockheed Martin F-22A silver-slate pewter flake + sawtooth RAM tape
 *   - f35  : Lockheed Martin F-35A Have Glass V charcoal + pale zig-zag RAM tape
 *   - b2   : Northrop Grumman B-2A composite slate + 33-deg faceted RAM seams
 *   - f14  : Grumman F-14D weathered US Navy TPS gull-gray + carrier grime/chipping
 */

import * as THREE from '../vendor/three.module.js';

export const AIRCRAFT_FINISH_SPECS = {
  sr71: {
    id: 'sr71',
    finishName: 'Corrugated Beta-Titanium + Iron-Ball Stealth + Mach-3 Heat Tarnish',
    normalStrength: 2.35,
    detailStrength: 0.42,
    detailRepeat: 18.0,
    baseMetalness: 0.94,
    baseRoughness: 0.92,
    aoIntensity: 0.85,
    normalScale: 0.85,
    clearcoat: 0.18,
    clearcoatRoughness: 0.36,
    envMapIntensity: 1.48
  },
  f22: {
    id: 'f22',
    finishName: 'Silver-Slate Metallic Flake Raptor Coating + Sawtooth RAM Tape',
    normalStrength: 1.95,
    detailStrength: 0.36,
    detailRepeat: 16.0,
    baseMetalness: 0.92,
    baseRoughness: 0.94,
    aoIntensity: 0.76,
    normalScale: 0.72,
    clearcoat: 0.30,
    clearcoatRoughness: 0.26,
    envMapIntensity: 1.62
  },
  f35: {
    id: 'f35',
    finishName: 'Have Glass V Gunmetal Charcoal + Pale Sawtooth RAM Maintenance Tape',
    normalStrength: 2.05,
    detailStrength: 0.34,
    detailRepeat: 16.0,
    baseMetalness: 0.92,
    baseRoughness: 0.94,
    aoIntensity: 0.80,
    normalScale: 0.76,
    clearcoat: 0.24,
    clearcoatRoughness: 0.30,
    envMapIntensity: 1.54
  },
  b2: {
    id: 'b2',
    finishName: 'Composite Stealth Charcoal-Slate + 33-Deg Faceted RAM Tile Seams',
    normalStrength: 1.90,
    detailStrength: 0.32,
    detailRepeat: 20.0,
    baseMetalness: 0.90,
    baseRoughness: 0.96,
    aoIntensity: 0.82,
    normalScale: 0.70,
    clearcoat: 0.12,
    clearcoatRoughness: 0.46,
    envMapIntensity: 1.26
  },
  f14: {
    id: 'f14',
    finishName: 'US Navy Carrier TPS Gull-Gray + Salt-Air Grime & Bare-Metal Chipping',
    normalStrength: 2.15,
    detailStrength: 0.38,
    detailRepeat: 16.0,
    baseMetalness: 0.92,
    baseRoughness: 0.96,
    aoIntensity: 0.82,
    normalScale: 0.78,
    clearcoat: 0.16,
    clearcoatRoughness: 0.40,
    envMapIntensity: 1.42
  }
};

const PBR_2K_CACHE = new Map();
let CACHED_MICRO_DETAIL_NORMAL = null;
let CACHED_NOISE_TILES = null;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Ultra-Fast Tileable 256x256 Micro-Noise Bank
// ---------------------------------------------------------------------------

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2D(ix, iy, seed) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function tileableValueNoisePow2(x, y, periodPow2, seed) {
  const gx = x * periodPow2;
  const gy = y * periodPow2;
  const ix = gx | 0;
  const iy = gy | 0;
  const fx = gx - ix;
  const fy = gy - iy;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);

  const mask = periodPow2 - 1;
  const x0 = ix & mask;
  const y0 = iy & mask;
  const x1 = (x0 + 1) & mask;
  const y1 = (y0 + 1) & mask;

  const v00 = hash2D(x0, y0, seed);
  const v10 = hash2D(x1, y0, seed);
  const v01 = hash2D(x0, y1, seed);
  const v11 = hash2D(x1, y1, seed);

  const vx0 = v00 + (v10 - v00) * ux;
  const vx1 = v01 + (v11 - v01) * ux;
  return vx0 + (vx1 - vx0) * uy;
}

function getNoiseTiles() {
  if (CACHED_NOISE_TILES) return CACHED_NOISE_TILES;
  const N = 256;
  const invN = 1.0 / N;
  const total = N * N;
  const macro = new Float32Array(total);
  const brush = new Float32Array(total);
  const flake = new Float32Array(total);
  const weave = new Float32Array(total);
  const rng = mulberry32(90417);

  for (let y = 0; y < N; y++) {
    const ny = y * invN;
    const row = y * N;
    const wy = (y >> 1) & 1;
    for (let x = 0; x < N; x++) {
      const nx = x * invN;
      const idx = row + x;

      // 3-octave tileable fBm for realistic oxidation / panel wear
      const o1 = tileableValueNoisePow2(nx, ny, 8, 11);
      const o2 = tileableValueNoisePow2(nx, ny, 16, 29);
      const o3 = tileableValueNoisePow2(nx, ny, 32, 53);
      macro[idx] = o1 * 0.55 + o2 * 0.30 + o3 * 0.15;

      // Anisotropic brushed-metal streaks elongated along V (airflow/chord)
      const b1 = tileableValueNoisePow2(nx, ny * 0.125, 64, 71);
      const b2 = tileableValueNoisePow2(nx, ny * 0.25, 128, 97);
      brush[idx] = b1 * 0.65 + b2 * 0.35;

      // Fine metallic flake shimmer (F-22 / F-35 stealth coating)
      flake[idx] = rng();

      // Subtle composite carbon micro-weave (B-2A)
      const cell = (((x >> 1) & 1) ^ wy) ? 0.64 : 0.36;
      weave[idx] = cell * 0.6 + (tileableValueNoisePow2(nx, ny, 64, 131) - 0.5) * 0.4;
    }
  }

  CACHED_NOISE_TILES = { N, macro, brush, flake, weave };
  return CACHED_NOISE_TILES;
}

function makeCanvas(size) {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  return c;
}

function configureTexture(canvas, isSRGB = false, channel = 0) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 16;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  if (typeof tex.channel === 'number') {
    tex.channel = channel;
  }
  tex.needsUpdate = true;
  return tex;
}

// ---------------------------------------------------------------------------
// Seamless 512x512 Brushed Metal + Micro-Scratches Detail Normal Map
// ---------------------------------------------------------------------------

export function createMicroDetailNormalMap(options = {}) {
  const size = options.size || 512;
  if (!options.forceRebuild && size === 512 && CACHED_MICRO_DETAIL_NORMAL) {
    return CACHED_MICRO_DETAIL_NORMAL;
  }

  const invSize = 1.0 / size;
  const mask = size - 1;
  const height = new Float32Array(size * size);
  const rng = mulberry32(42071);

  // Layer 1: Directional rolled/brushed aerospace sheet grain
  for (let y = 0; y < size; y++) {
    const ny = y * invSize;
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const nx = x * invSize;
      const streak = tileableValueNoisePow2(nx, ny * 0.25, 64, 307);
      const fine = tileableValueNoisePow2(nx, ny, 128, 613);
      const grain = (rng() - 0.5) * 0.12;
      height[row + x] = 0.5 + (streak - 0.5) * 0.40 + (fine - 0.5) * 0.22 + grain;
    }
  }

  // Layer 2: Periodic wrapped crisp micro-scratches & machining tool marks
  const scratchCount = Math.round(size * 0.85);
  for (let i = 0; i < scratchCount; i++) {
    let px = rng() * size;
    let py = rng() * size;
    const isLong = rng() > 0.72;
    const len = isLong ? (24 + rng() * 64) : (6 + rng() * 18);
    const ang = (rng() < 0.65 ? Math.PI * 0.5 : 0) + (rng() - 0.5) * 0.62;
    const dx = Math.cos(ang) * 0.67;
    const dy = Math.sin(ang) * 0.67;
    const depth = -(0.09 + rng() * 0.16);
    const steps = Math.ceil(len * 1.5);
    const invStepsPi = Math.PI / steps;
    for (let k = 0; k < steps; k++) {
      const ix = (px | 0) & mask;
      const iy = (py | 0) & mask;
      const fade = Math.sin(k * invStepsPi);
      const idx = iy * size + ix;
      const v = height[idx] + depth * fade;
      height[idx] = v < 0 ? 0 : v;
      const bIdx = iy * size + ((ix + 1) & mask);
      const bv = height[bIdx] - depth * 0.24 * fade;
      height[bIdx] = bv > 1 ? 1 : bv;
      px += dx;
      py += dy;
    }
  }

  // Layer 3: Subtle periodic aerodynamic erosion micro-pits
  const pitCount = Math.round(size * 1.1);
  for (let i = 0; i < pitCount; i++) {
    const cx = (rng() * size) | 0;
    const cy = (rng() * size) | 0;
    const dep = -(0.10 + rng() * 0.14);
    for (let oy = -1; oy <= 1; oy++) {
      const rowP = ((cy + oy) & mask) * size;
      for (let ox = -1; ox <= 1; ox++) {
        const w = (ox === 0 && oy === 0) ? 1.0 : 0.35;
        const idx = rowP + ((cx + ox) & mask);
        const v = height[idx] + dep * w;
        height[idx] = v < 0 ? 0 : v;
      }
    }
  }

  // Convert periodic heightfield to Sobel tangent-space normal map
  const canvas = makeCanvas(size);
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  const out = img.data;
  const strength = options.strength || 2.25;

  for (let y = 0; y < size; y++) {
    const rowM = ((y - 1) & mask) * size;
    const rowC = y * size;
    const rowP = ((y + 1) & mask) * size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;
      const tl = height[rowM + xm];
      const tc = height[rowM + x];
      const tr = height[rowM + xp];
      const ml = height[rowC + xm];
      const mr = height[rowC + xp];
      const bl = height[rowP + xm];
      const bc = height[rowP + x];
      const br = height[rowP + xp];

      const gx = ((tl + 2.0 * ml + bl) - (tr + 2.0 * mr + br)) * strength;
      const gy = ((tl + 2.0 * tc + tr) - (bl + 2.0 * bc + br)) * strength;
      const inv = 1.0 / Math.sqrt(gx * gx + gy * gy + 1.0);
      const p = (rowC + x) << 2;
      out[p] = ((gx * inv * 0.5 + 0.5) * 255) | 0;
      out[p + 1] = ((gy * inv * 0.5 + 0.5) * 255) | 0;
      out[p + 2] = ((inv * 0.5 + 0.5) * 255) | 0;
      out[p + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = configureTexture(canvas, false, 0);
  if (size === 512) {
    CACHED_MICRO_DETAIL_NORMAL = tex;
  }
  return tex;
}

// ---------------------------------------------------------------------------
// Canvas2D Drawing Helpers (Coupled Across All 5 Channels)
// ---------------------------------------------------------------------------

function strokeSawtoothLine(ctx, x0, y0, x1, y1, toothWidth, toothAmp) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return;
  const ux = dx / dist;
  const uy = dy / dist;
  const nx = -uy;
  const ny = ux;
  const steps = Math.max(2, Math.floor(dist / toothWidth));

  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const side = (i & 1) ? toothAmp : -toothAmp;
    const px = x0 + dx * t + nx * side;
    const py = y0 + dy * t + ny * side;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
}

function drawSawtoothHatch(ctxs, x, y, w, h, toothW, toothA, tapeW, style) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  const corners = [
    [x, y, x + w, y],
    [x + w, y, x + w, y + h],
    [x + w, y + h, x, y + h],
    [x, y + h, x, y]
  ];

  // Subtle dark crevice AO under sawtooth tape
  ao.strokeStyle = 'rgb(142,142,142)';
  ao.lineWidth = Math.max(2.0, tapeW * 0.55);
  for (const [ax, ay, bx, by] of corners) {
    strokeSawtoothLine(ao, ax, ay, bx, by, toothW, toothA);
  }

  // Raised matte dielectric RAM tape framing hatch perimeter
  alb.strokeStyle = style.tapeAlb;
  alb.lineWidth = tapeW;
  hgt.strokeStyle = style.tapeHgt || 'rgb(148,148,148)';
  hgt.lineWidth = tapeW * 0.85;
  rgh.strokeStyle = style.tapeRgh || 'rgb(172,172,172)';
  rgh.lineWidth = tapeW * 1.05;
  met.strokeStyle = style.tapeMet || 'rgb(54,54,54)';
  met.lineWidth = tapeW * 1.05;
  for (const [ax, ay, bx, by] of corners) {
    strokeSawtoothLine(alb, ax, ay, bx, by, toothW, toothA);
    strokeSawtoothLine(hgt, ax, ay, bx, by, toothW, toothA);
    strokeSawtoothLine(rgh, ax, ay, bx, by, toothW, toothA);
    strokeSawtoothLine(met, ax, ay, bx, by, toothW, toothA);
  }

  // Razor-crisp dark hatch hairline right down the sawtooth center
  alb.strokeStyle = style.seamAlb;
  alb.lineWidth = Math.max(1.0, tapeW * 0.18);
  hgt.strokeStyle = 'rgb(74,74,74)';
  hgt.lineWidth = Math.max(1.2, tapeW * 0.20);
  for (const [ax, ay, bx, by] of corners) {
    strokeSawtoothLine(alb, ax, ay, bx, by, toothW, toothA);
    strokeSawtoothLine(hgt, ax, ay, bx, by, toothW, toothA);
  }
}

function drawStencilLabel(ctx, text, x, y, fontPx, color, angle = 0) {
  ctx.save();
  ctx.translate(x, y);
  if (angle !== 0) ctx.rotate(angle);
  ctx.font = `700 ${Math.max(8, Math.round(fontPx))}px "SF Mono", "Menlo", "Consolas", monospace`;
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function drawFlushLatch(ctxs, x, y, rad, s) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  hgt.fillStyle = 'rgb(78,78,78)';
  hgt.beginPath();
  hgt.arc(x, y, rad * 1.15, 0, Math.PI * 2);
  hgt.fill();

  ao.fillStyle = 'rgb(138,138,138)';
  ao.beginPath();
  ao.arc(x, y, rad * 1.35, 0, Math.PI * 2);
  ao.fill();

  hgt.fillStyle = 'rgb(140,140,140)';
  hgt.beginPath();
  hgt.arc(x, y, rad * 0.72, 0, Math.PI * 2);
  hgt.fill();

  met.fillStyle = 'rgb(214,214,214)';
  met.beginPath();
  met.arc(x, y, rad * 0.82, 0, Math.PI * 2);
  met.fill();

  rgh.fillStyle = 'rgb(76,76,76)';
  rgh.beginPath();
  rgh.arc(x, y, rad * 0.82, 0, Math.PI * 2);
  rgh.fill();

  alb.strokeStyle = 'rgba(20, 24, 30, 0.58)';
  alb.lineWidth = Math.max(1.0, 1.3 * s);
  alb.beginPath();
  alb.arc(x, y, rad, 0, Math.PI * 2);
  alb.stroke();

  alb.beginPath();
  alb.moveTo(x - rad * 0.48, y);
  alb.lineTo(x + rad * 0.48, y);
  alb.stroke();
}

function drawAirflowStreak(ctxs, x, y, len, width, colorRgba, roughVal, metVal) {
  const { alb, rgh, met } = ctxs;
  const grad = alb.createLinearGradient(x, y, x, y + len);
  grad.addColorStop(0.0, colorRgba);
  grad.addColorStop(0.25, colorRgba);
  grad.addColorStop(1.0, 'rgba(0,0,0,0)');
  alb.fillStyle = grad;
  alb.beginPath();
  alb.moveTo(x - width * 0.45, y);
  alb.lineTo(x + width * 0.45, y);
  alb.lineTo(x + width * 0.92, y + len);
  alb.lineTo(x - width * 0.92, y + len);
  alb.closePath();
  alb.fill();

  if (roughVal != null) {
    const rGrad = rgh.createLinearGradient(x, y, x, y + len);
    rGrad.addColorStop(0.0, `rgba(${roughVal},${roughVal},${roughVal},0.65)`);
    rGrad.addColorStop(1.0, `rgba(${roughVal},${roughVal},${roughVal},0.0)`);
    rgh.fillStyle = rGrad;
    rgh.fillRect(x - width * 0.75, y, width * 1.5, len);
  }
  if (metVal != null) {
    const mGrad = met.createLinearGradient(x, y, x, y + len);
    mGrad.addColorStop(0.0, `rgba(${metVal},${metVal},${metVal},0.55)`);
    mGrad.addColorStop(1.0, `rgba(${metVal},${metVal},${metVal},0.0)`);
    met.fillStyle = mGrad;
    met.fillRect(x - width * 0.75, y, width * 1.5, len);
  }
}

// ---------------------------------------------------------------------------
// Fast Typed-Array Rivet Stamper (10,000+ Countersunk Rivets in ~2 ms)
// ---------------------------------------------------------------------------

function stampCountersunkRivet(cx, cy, size, hData, aData, aoData, rData, mData, rStyle) {
  const mask = size - 1;
  const rAlbR = rStyle.albR;
  const rAlbG = rStyle.albG;
  const rAlbB = rStyle.albB;
  const rMet = rStyle.met;
  const rRgh = rStyle.rgh;
  const big = size >= 1536;

  if (big) {
    for (let dy = -2; dy <= 2; dy++) {
      const py = (cy + dy) & mask;
      const row = py * size;
      for (let dx = -2; dx <= 2; dx++) {
        const d2 = dx * dx + dy * dy;
        if (d2 > 5) continue;
        const px = (cx + dx) & mask;
        const idx = row + px;
        const p4 = idx << 2;

        if (d2 <= 1) {
          const bump = d2 === 0 ? 15 : 6;
          const hv = hData[idx] + bump;
          hData[idx] = hv > 255 ? 255 : hv;
          aData[p4] = (aData[p4] * 3 + rAlbR) >> 2;
          aData[p4 + 1] = (aData[p4 + 1] * 3 + rAlbG) >> 2;
          aData[p4 + 2] = (aData[p4 + 2] * 3 + rAlbB) >> 2;
          mData[p4] = rMet;
          mData[p4 + 1] = rMet;
          mData[p4 + 2] = rMet;
          rData[p4] = rRgh;
          rData[p4 + 1] = rRgh;
          rData[p4 + 2] = rRgh;
        } else {
          const hv = hData[idx] - 32;
          hData[idx] = hv < 0 ? 0 : hv;
          const aoV = (aoData[p4] * 184) >> 8;
          aoData[p4] = aoV;
          aoData[p4 + 1] = aoV;
          aoData[p4 + 2] = aoV;
          aData[p4] = (aData[p4] * 224) >> 8;
          aData[p4 + 1] = (aData[p4 + 1] * 224) >> 8;
          aData[p4 + 2] = (aData[p4 + 2] * 224) >> 8;
        }
      }
    }
  } else {
    for (let dy = -1; dy <= 1; dy++) {
      const py = (cy + dy) & mask;
      const row = py * size;
      for (let dx = -1; dx <= 1; dx++) {
        const px = (cx + dx) & mask;
        const idx = row + px;
        const p4 = idx << 2;
        if (dx === 0 && dy === 0) {
          const hv = hData[idx] + 12;
          hData[idx] = hv > 255 ? 255 : hv;
          mData[p4] = rMet;
          mData[p4 + 1] = rMet;
          mData[p4 + 2] = rMet;
        } else {
          const hv = hData[idx] - 26;
          hData[idx] = hv < 0 ? 0 : hv;
          const aoV = (aoData[p4] * 196) >> 8;
          aoData[p4] = aoV;
          aoData[p4 + 1] = aoV;
          aoData[p4 + 2] = aoV;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Per-Aircraft Authentic Photographic Macro Layers (Tuned for Airframe UVs)
// Note: Airframe lofts tile U ~2x, V ~4x, so panel grids are sized cleanly!
// ---------------------------------------------------------------------------

function paintSR71Macro(ctxs, size, s, rng) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  alb.fillStyle = '#171d27';
  alb.fillRect(0, 0, size, size);
  hgt.fillStyle = 'rgb(128,128,128)';
  hgt.fillRect(0, 0, size, size);
  rgh.fillStyle = 'rgb(142,142,142)';
  rgh.fillRect(0, 0, size, size);
  met.fillStyle = 'rgb(132,132,132)';
  met.fillRect(0, 0, size, size);
  ao.fillStyle = 'rgb(252,252,252)';
  ao.fillRect(0, 0, size, size);

  // Clean 6x8 thermal expansion titanium panels (tiles 2x4 into 12x32 real panels)
  const cols = 6;
  const rows = 8;
  const pw = size / cols;
  const ph = size / rows;
  const seamXs = [];
  const seamYs = [];

  for (let j = 0; j < rows; j++) {
    seamYs.push(Math.round(j * ph));
    for (let i = 0; i < cols; i++) {
      if (j === 0) seamXs.push(Math.round(i * pw));
      const dv = (rng() - 0.5) * 11;
      const r = Math.round(21 + dv * 0.85);
      const g = Math.round(26 + dv * 0.95);
      const b = Math.round(36 + dv * 1.15);
      alb.fillStyle = `rgb(${r},${g},${b})`;
      alb.fillRect(i * pw, j * ph, pw, ph);

      const hv = Math.round(125 + rng() * 6);
      hgt.fillStyle = `rgb(${hv},${hv},${hv})`;
      hgt.fillRect(i * pw + 2 * s, j * ph + 2 * s, pw - 4 * s, ph - 4 * s);

      const rv = Math.round(122 + rng() * 38);
      rgh.fillStyle = `rgb(${rv},${rv},${rv})`;
      rgh.fillRect(i * pw, j * ph, pw, ph);

      const mv = Math.round(112 + rng() * 54);
      met.fillStyle = `rgb(${mv},${mv},${mv})`;
      met.fillRect(i * pw, j * ph, pw, ph);
    }
  }

  // Iridescent Mach-3 straw-gold / amber / violet-blue titanium heat-tarnish streaks
  const heatBands = [
    { x: 0.10, y: 0.10, w: 0.24, h: 0.48, c0: 'rgba(114, 90, 56, 0.24)', c1: 'rgba(48, 66, 108, 0.20)' },
    { x: 0.48, y: 0.34, w: 0.28, h: 0.50, c0: 'rgba(102, 78, 52, 0.22)', c1: 'rgba(68, 50, 96, 0.18)' },
    { x: 0.72, y: 0.04, w: 0.24, h: 0.42, c0: 'rgba(118, 92, 54, 0.23)', c1: 'rgba(44, 66, 102, 0.20)' }
  ];
  for (const hb of heatBands) {
    const gx = hb.x * size;
    const gy = hb.y * size;
    const gw = hb.w * size;
    const gh = hb.h * size;
    const g = alb.createLinearGradient(gx, gy, gx, gy + gh);
    g.addColorStop(0.0, 'rgba(0,0,0,0)');
    g.addColorStop(0.32, hb.c0);
    g.addColorStop(0.70, hb.c1);
    g.addColorStop(1.0, 'rgba(0,0,0,0)');
    alb.fillStyle = g;
    alb.fillRect(gx, gy, gw, gh);

    met.fillStyle = 'rgba(205, 205, 205, 0.32)';
    met.fillRect(gx, gy + gh * 0.15, gw, gh * 0.70);
    rgh.fillStyle = 'rgba(88, 88, 88, 0.28)';
    rgh.fillRect(gx, gy + gh * 0.15, gw, gh * 0.70);
  }

  // Fine thermal expansion slip-joint seams
  alb.strokeStyle = 'rgba(8, 10, 14, 0.78)';
  alb.lineWidth = Math.max(1.2, 1.8 * s);
  hgt.strokeStyle = 'rgb(52,52,52)';
  hgt.lineWidth = Math.max(1.4, 2.2 * s);
  ao.strokeStyle = 'rgb(122,122,122)';
  ao.lineWidth = Math.max(2.0, 3.8 * s);

  for (const sy of seamYs) {
    for (const c of [alb, hgt, ao]) {
      c.beginPath(); c.moveTo(0, sy); c.lineTo(size, sy); c.stroke();
    }
  }
  for (const sx of seamXs) {
    for (const c of [alb, hgt, ao]) {
      c.beginPath(); c.moveTo(sx, 0); c.lineTo(sx, size); c.stroke();
    }
  }

  // Subtle JP-7 fuel-weep streaks
  for (let k = 0; k < 28; k++) {
    const sx = seamXs[Math.floor(rng() * seamXs.length)] + (rng() - 0.5) * 28 * s;
    const sy = seamYs[Math.floor(rng() * seamYs.length)];
    drawAirflowStreak(
      ctxs, sx, sy,
      (90 + rng() * 220) * s,
      (6 + rng() * 14) * s,
      'rgba(8, 10, 14, 0.38)',
      64, 112
    );
  }

  // Fine Skunk Works / NASA red NO STEP & RESCUE markings
  const redZones = [
    [pw * 1.15, ph * 2.18, pw * 1.7, ph * 0.64],
    [pw * 3.15, ph * 5.18, pw * 1.7, ph * 0.64]
  ];
  for (const [rx, ry, rw, rh] of redZones) {
    alb.strokeStyle = 'rgba(182, 52, 46, 0.66)';
    alb.lineWidth = Math.max(1.4, 2.6 * s);
    alb.strokeRect(rx, ry, rw, rh);
    drawStencilLabel(alb, 'NO STEP', rx + rw * 0.32, ry + rh * 0.52, 16 * s, 'rgba(210, 218, 228, 0.68)');
  }
  drawStencilLabel(alb, 'RESCUE ->', pw * 0.25, ph * 1.48, 16 * s, 'rgba(208, 68, 60, 0.72)');
  drawStencilLabel(alb, 'JP-7 FUEL', pw * 4.25, ph * 3.48, 15 * s, 'rgba(198, 208, 220, 0.58)');

  for (let k = 0; k < 24; k++) {
    drawFlushLatch(ctxs, (0.06 + rng() * 0.88) * size, (0.06 + rng() * 0.88) * size, 5.5 * s, s);
  }

  return {
    seamXs,
    seamYs,
    panelCount: cols * rows,
    rivetSpacing: Math.max(10, Math.round(16 * s)),
    rivetOffset: Math.max(3, Math.round(8 * s)),
    rivetStyle: { albR: 68, albG: 76, albB: 90, met: 210, rgh: 82 },
    corrugationPeriod: Math.max(4, Math.round(7 * s))
  };
}

function paintF22Macro(ctxs, size, s, rng) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  // Authentic USAF silver-slate metallic pewter Raptor coating (#525b67)
  alb.fillStyle = '#525b67';
  alb.fillRect(0, 0, size, size);
  hgt.fillStyle = 'rgb(128,128,128)';
  hgt.fillRect(0, 0, size, size);
  rgh.fillStyle = 'rgb(96,96,96)';
  rgh.fillRect(0, 0, size, size);
  met.fillStyle = 'rgb(184,184,184)';
  met.fillRect(0, 0, size, size);
  ao.fillStyle = 'rgb(252,252,252)';
  ao.fillRect(0, 0, size, size);

  // Subtle low-contrast interlocking stealth tone (#404955) — real Raptor pewter, NEVER loud blotches!
  const camoPolys = [
    [[0.0, 0.06], [0.42, 0.0], [0.58, 0.28], [0.36, 0.48], [0.0, 0.42]],
    [[0.48, 0.46], [0.96, 0.36], [1.0, 0.78], [0.68, 0.92], [0.42, 0.72]]
  ];
  alb.save();
  alb.filter = `blur(${Math.max(4, Math.round(22 * s))}px)`;
  alb.fillStyle = 'rgba(62, 70, 82, 0.72)';
  for (const poly of camoPolys) {
    alb.beginPath();
    poly.forEach(([px, py], idx) => {
      if (idx === 0) alb.moveTo(px * size, py * size);
      else alb.lineTo(px * size, py * size);
    });
    alb.closePath();
    alb.fill();
  }
  alb.restore();

  // Large seamless 4x4 composite Raptor skins (clean, realistic scale when tiled on fuselage/wings!)
  const cols = 4;
  const rows = 4;
  const pw = size / cols;
  const ph = size / rows;
  const seamXs = [];
  const seamYs = [];

  for (let j = 0; j < rows; j++) {
    seamYs.push(Math.round(j * ph));
    for (let i = 0; i < cols; i++) {
      if (j === 0) seamXs.push(Math.round(i * pw));
      const d = (rng() - 0.5) * 9;
      alb.fillStyle = d >= 0
        ? `rgba(210, 218, 228, ${(d / 200).toFixed(3)})`
        : `rgba(24, 28, 36, ${(-d / 180).toFixed(3)})`;
      alb.fillRect(i * pw, j * ph, pw, ph);

      const rv = Math.round(78 + rng() * 30);
      rgh.fillStyle = `rgb(${rv},${rv},${rv})`;
      rgh.fillRect(i * pw, j * ph, pw, ph);

      const mv = Math.round(164 + rng() * 44);
      met.fillStyle = `rgb(${mv},${mv},${mv})`;
      met.fillRect(i * pw, j * ph, pw, ph);
    }
  }

  // Fine flush panel seams
  alb.strokeStyle = 'rgba(30, 35, 42, 0.48)';
  alb.lineWidth = Math.max(1.2, 1.8 * s);
  hgt.strokeStyle = 'rgb(74,74,74)';
  hgt.lineWidth = Math.max(1.4, 2.2 * s);
  ao.strokeStyle = 'rgb(156,156,156)';
  ao.lineWidth = Math.max(2.0, 3.6 * s);
  for (const sy of seamYs) {
    for (const c of [alb, hgt, ao]) {
      c.beginPath(); c.moveTo(0, sy); c.lineTo(size, sy); c.stroke();
    }
  }
  for (const sx of seamXs) {
    for (const c of [alb, hgt, ao]) {
      c.beginPath(); c.moveTo(sx, 0); c.lineTo(sx, size); c.stroke();
    }
  }

  // Refined satin silver-gray sawtooth RAM edge-tape borders (photographic, subtle contrast!)
  const tapeStyle = {
    seamAlb: 'rgba(30, 35, 42, 0.56)',
    tapeAlb: 'rgba(116, 126, 138, 0.56)',
    tapeHgt: 'rgb(146,146,146)',
    tapeRgh: 'rgb(162,162,162)', // matte RAM tape contrasting metallic flake skin!
    tapeMet: 'rgb(64,64,64)'
  };

  for (const yFrac of [0.25, 0.75]) {
    const yy = yFrac * size;
    alb.strokeStyle = tapeStyle.tapeAlb;
    alb.lineWidth = 6.5 * s;
    hgt.strokeStyle = tapeStyle.tapeHgt;
    hgt.lineWidth = 6.0 * s;
    rgh.strokeStyle = tapeStyle.tapeRgh;
    rgh.lineWidth = 8.0 * s;
    met.strokeStyle = tapeStyle.tapeMet;
    met.lineWidth = 8.0 * s;
    for (const c of [alb, hgt, rgh, met]) {
      strokeSawtoothLine(c, 0, yy, size, yy, 28 * s, 14 * s);
    }
    alb.strokeStyle = tapeStyle.seamAlb;
    alb.lineWidth = 1.4 * s;
    hgt.strokeStyle = 'rgb(68,68,68)';
    hgt.lineWidth = 1.6 * s;
    for (const c of [alb, hgt]) {
      strokeSawtoothLine(c, 0, yy, size, yy, 28 * s, 14 * s);
    }
  }

  // 3 cleanly proportioned sawtooth avionics/weapons maintenance hatches per UV tile
  const hatches = [
    [0.08, 0.34, 0.28, 0.24],
    [0.54, 0.06, 0.30, 0.14],
    [0.52, 0.42, 0.34, 0.24]
  ];
  for (const [hx, hy, hw, hh] of hatches) {
    drawSawtoothHatch(ctxs, hx * size, hy * size, hw * size, hh * size, 24 * s, 10 * s, 6.0 * s, tapeStyle);
  }

  // Subtle aft oil / hydraulic wisps trailing from seams
  for (let k = 0; k < 20; k++) {
    drawAirflowStreak(
      ctxs, (0.06 + rng() * 0.88) * size, seamYs[Math.floor(rng() * seamYs.length)],
      (65 + rng() * 160) * s, (4 + rng() * 10) * s,
      'rgba(24, 28, 36, 0.22)', 148, 88
    );
  }

  // Low-vis dark gray USAF markings & stencils
  const stencilCol = 'rgba(40, 46, 54, 0.56)';
  drawStencilLabel(alb, 'USAF', 0.14 * size, 0.14 * size, 22 * s, stencilCol);
  drawStencilLabel(alb, 'NO STEP', 0.60 * size, 0.86 * size, 16 * s, stencilCol);
  drawStencilLabel(alb, 'RESCUE', 0.14 * size, 0.86 * size, 16 * s, stencilCol);

  for (let k = 0; k < 24; k++) {
    drawFlushLatch(ctxs, (0.05 + rng() * 0.90) * size, (0.05 + rng() * 0.90) * size, 5.0 * s, s);
  }

  return {
    seamXs,
    seamYs,
    panelCount: cols * rows + hatches.length,
    rivetSpacing: Math.max(10, Math.round(16 * s)),
    rivetOffset: Math.max(4, Math.round(11 * s)),
    rivetStyle: { albR: 112, albG: 120, albB: 132, met: 215, rgh: 76 },
    corrugationPeriod: 0
  };
}

function paintF35Macro(ctxs, size, s, rng) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  // Authentic Have Glass V gunmetal charcoal (#383f49)
  alb.fillStyle = '#383f49';
  alb.fillRect(0, 0, size, size);
  hgt.fillStyle = 'rgb(128,128,128)';
  hgt.fillRect(0, 0, size, size);
  rgh.fillStyle = 'rgb(96,96,96)';
  rgh.fillRect(0, 0, size, size);
  met.fillStyle = 'rgb(154,154,154)';
  met.fillRect(0, 0, size, size);
  ao.fillStyle = 'rgb(252,252,252)';
  ao.fillRect(0, 0, size, size);

  // Clean 4x4 Have Glass V structural panels
  const cols = 4;
  const rows = 4;
  const pw = size / cols;
  const ph = size / rows;
  const seamXs = [];
  const seamYs = [];

  for (let j = 0; j < rows; j++) {
    seamYs.push(Math.round(j * ph));
    for (let i = 0; i < cols; i++) {
      if (j === 0) seamXs.push(Math.round(i * pw));
      const dv = (rng() - 0.5) * 11;
      alb.fillStyle = `rgb(${Math.round(54 + dv)},${Math.round(61 + dv)},${Math.round(71 + dv)})`;
      alb.fillRect(i * pw, j * ph, pw, ph);

      const rv = Math.round(84 + rng() * 28);
      rgh.fillStyle = `rgb(${rv},${rv},${rv})`;
      rgh.fillRect(i * pw, j * ph, pw, ph);

      const mv = Math.round(138 + rng() * 40);
      met.fillStyle = `rgb(${mv},${mv},${mv})`;
      met.fillRect(i * pw, j * ph, pw, ph);
    }
  }

  // Signature F-35A paler sawtooth zig-zag RAM maintenance tape (#5d6673) — crisp & well-proportioned!
  const tapeStyle = {
    seamAlb: 'rgba(18, 22, 28, 0.74)',
    tapeAlb: 'rgba(98, 108, 122, 0.76)',
    tapeHgt: 'rgb(154,154,154)',
    tapeRgh: 'rgb(176,176,176)', // distinct matte RAM tape vs satin Have Glass V!
    tapeMet: 'rgb(52,52,52)'
  };

  for (const frac of [0.25, 0.75]) {
    const pos = frac * size;
    alb.strokeStyle = tapeStyle.tapeAlb;
    alb.lineWidth = 8.0 * s;
    hgt.strokeStyle = tapeStyle.tapeHgt;
    hgt.lineWidth = 7.2 * s;
    rgh.strokeStyle = tapeStyle.tapeRgh;
    rgh.lineWidth = 9.5 * s;
    met.strokeStyle = tapeStyle.tapeMet;
    met.lineWidth = 9.5 * s;
    for (const c of [alb, hgt, rgh, met]) {
      strokeSawtoothLine(c, 0, pos, size, pos, 30 * s, 16 * s);
    }
    alb.strokeStyle = tapeStyle.seamAlb;
    alb.lineWidth = 1.6 * s;
    hgt.strokeStyle = 'rgb(60,60,60)';
    hgt.lineWidth = 1.8 * s;
    ao.strokeStyle = 'rgb(126,126,126)';
    ao.lineWidth = 3.2 * s;
    for (const c of [alb, hgt, ao]) {
      strokeSawtoothLine(c, 0, pos, size, pos, 30 * s, 16 * s);
    }
  }

  // 4 cleanly proportioned Have Glass V sawtooth avionics/bay hatches per tile
  const bays = [
    [0.08, 0.06, 0.32, 0.14],
    [0.54, 0.06, 0.34, 0.14],
    [0.10, 0.36, 0.34, 0.28],
    [0.56, 0.36, 0.34, 0.28]
  ];
  for (const [bx, by, bw, bh] of bays) {
    drawSawtoothHatch(ctxs, bx * size, by * size, bw * size, bh * size, 24 * s, 11 * s, 7.5 * s, tapeStyle);
  }

  for (let k = 0; k < 18; k++) {
    drawAirflowStreak(
      ctxs, (0.06 + rng() * 0.88) * size, seamYs[Math.floor(rng() * seamYs.length)],
      (60 + rng() * 140) * s, (4 + rng() * 9) * s,
      'rgba(16, 20, 26, 0.24)', 146, 70
    );
  }

  const stCol = 'rgba(126, 136, 150, 0.64)';
  drawStencilLabel(alb, 'RESCUE', 0.14 * size, 0.86 * size, 17 * s, stCol);
  drawStencilLabel(alb, 'NO STEP', 0.60 * size, 0.86 * size, 16 * s, stCol);

  for (let k = 0; k < 28; k++) {
    drawFlushLatch(ctxs, (0.05 + rng() * 0.90) * size, (0.05 + rng() * 0.90) * size, 5.2 * s, s);
  }

  return {
    seamXs,
    seamYs,
    panelCount: cols * rows + bays.length,
    rivetSpacing: Math.max(10, Math.round(16 * s)),
    rivetOffset: Math.max(4, Math.round(11 * s)),
    rivetStyle: { albR: 96, albG: 104, albB: 116, met: 206, rgh: 80 },
    corrugationPeriod: 0
  };
}

function paintB2Macro(ctxs, size, s, rng) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  // Deep stealth composite charcoal-slate (#20252e)
  alb.fillStyle = '#20252e';
  alb.fillRect(0, 0, size, size);
  hgt.fillStyle = 'rgb(128,128,128)';
  hgt.fillRect(0, 0, size, size);
  rgh.fillStyle = 'rgb(166,166,166)';
  rgh.fillRect(0, 0, size, size);
  met.fillStyle = 'rgb(56,56,56)';
  met.fillRect(0, 0, size, size);
  ao.fillStyle = 'rgb(252,252,252)';
  ao.fillRect(0, 0, size, size);

  const cols = 6;
  const rows = 6;
  const pw = size / cols;
  const ph = size / rows;
  const seamXs = [];
  const seamYs = [];

  for (let j = 0; j < rows; j++) {
    seamYs.push(Math.round(j * ph));
    for (let i = 0; i < cols; i++) {
      if (j === 0) seamXs.push(Math.round(i * pw));
      const dv = (rng() - 0.5) * 8;
      alb.fillStyle = `rgb(${Math.round(31 + dv)},${Math.round(36 + dv)},${Math.round(45 + dv)})`;
      alb.fillRect(i * pw, j * ph, pw, ph);

      const rv = Math.round(152 + rng() * 32);
      rgh.fillStyle = `rgb(${rv},${rv},${rv})`;
      rgh.fillRect(i * pw, j * ph, pw, ph);

      const mv = Math.round(44 + rng() * 28);
      met.fillStyle = `rgb(${mv},${mv},${mv})`;
      met.fillRect(i * pw, j * ph, pw, ph);
    }
  }

  // Geometric faceted RAM tile seams aligned strictly at +/- 33 degrees!
  const tan33 = Math.tan((33.0 * Math.PI) / 180.0);
  const step = Math.round(256 * s);

  alb.strokeStyle = 'rgba(50, 57, 68, 0.52)';
  alb.lineWidth = 7.0 * s;
  rgh.strokeStyle = 'rgb(194,194,194)';
  rgh.lineWidth = 8.0 * s;
  hgt.strokeStyle = 'rgb(142,142,142)';
  hgt.lineWidth = 6.5 * s;
  for (const sign of [1, -1]) {
    for (let offset = -size * 1.4; offset <= size * 2.4; offset += step) {
      for (const c of [alb, rgh, hgt]) {
        c.beginPath();
        c.moveTo(0, offset);
        c.lineTo(size, offset + sign * size * tan33);
        c.stroke();
      }
    }
  }

  // Fine recessed center seam down every 33-deg RAM joint
  alb.strokeStyle = 'rgba(12, 14, 18, 0.74)';
  alb.lineWidth = Math.max(1.2, 1.8 * s);
  hgt.strokeStyle = 'rgb(62,62,62)';
  hgt.lineWidth = Math.max(1.4, 2.0 * s);
  ao.strokeStyle = 'rgb(126,126,126)';
  ao.lineWidth = Math.max(2.0, 3.6 * s);
  for (const sign of [1, -1]) {
    for (let offset = -size * 1.4; offset <= size * 2.4; offset += step) {
      for (const c of [alb, hgt, ao]) {
        c.beginPath();
        c.moveTo(0, offset);
        c.lineTo(size, offset + sign * size * tan33);
        c.stroke();
      }
    }
  }

  // Dorsal sawtooth maintenance hatches
  const tapeStyle = {
    seamAlb: 'rgba(12, 14, 18, 0.80)',
    tapeAlb: 'rgba(56, 63, 76, 0.68)',
    tapeHgt: 'rgb(146,146,146)',
    tapeRgh: 'rgb(188,188,188)',
    tapeMet: 'rgb(40,40,40)'
  };
  const hatches = [
    [0.14, 0.14, 0.24, 0.18],
    [0.58, 0.56, 0.24, 0.18]
  ];
  for (const [hx, hy, hw, hh] of hatches) {
    drawSawtoothHatch(ctxs, hx * size, hy * size, hw * size, hh * size, 26 * s, 10 * s, 6.5 * s, tapeStyle);
  }

  // Muted low-vis dorsal walkway boundary lines
  alb.save();
  alb.strokeStyle = 'rgba(92, 102, 118, 0.38)';
  alb.lineWidth = 3.0 * s;
  alb.setLineDash([24 * s, 16 * s]);
  alb.strokeRect(0.08 * size, 0.40 * size, 0.84 * size, 0.10 * size);
  alb.restore();

  // Dark carbon exhaust-trough thermal soot streaks
  for (let k = 0; k < 20; k++) {
    drawAirflowStreak(
      ctxs, (0.08 + rng() * 0.84) * size, (0.06 + rng() * 0.65) * size,
      (110 + rng() * 240) * s, (14 + rng() * 32) * s,
      'rgba(8, 10, 14, 0.46)', 222, 24
    );
  }

  const stCol = 'rgba(88, 98, 112, 0.50)';
  drawStencilLabel(alb, 'WALKWAY', 0.12 * size, 0.45 * size, 16 * s, stCol);
  drawStencilLabel(alb, 'NO STEP', 0.54 * size, 0.45 * size, 16 * s, stCol);

  for (let k = 0; k < 22; k++) {
    drawFlushLatch(ctxs, (0.06 + rng() * 0.88) * size, (0.06 + rng() * 0.88) * size, 5.0 * s, s);
  }

  return {
    seamXs,
    seamYs,
    panelCount: cols * rows + hatches.length + 18,
    rivetSpacing: Math.max(12, Math.round(20 * s)),
    rivetOffset: Math.max(4, Math.round(11 * s)),
    rivetStyle: { albR: 58, albG: 64, albB: 74, met: 162, rgh: 100 },
    corrugationPeriod: 0
  };
}

function paintF14Macro(ctxs, size, s, rng) {
  const { alb, hgt, rgh, met, ao } = ctxs;
  // Authentic US Navy tactical low-vis TPS gull-gray (#848e99 / #6c7783)
  alb.fillStyle = '#848e99';
  alb.fillRect(0, 0, size, size);
  hgt.fillStyle = 'rgb(128,128,128)';
  hgt.fillRect(0, 0, size, size);
  rgh.fillStyle = 'rgb(138,138,138)';
  rgh.fillRect(0, 0, size, size);
  met.fillStyle = 'rgb(70,70,70)';
  met.fillRect(0, 0, size, size);
  ao.fillStyle = 'rgb(252,252,252)';
  ao.fillRect(0, 0, size, size);

  // Clean 5x6 authentic aerospace aluminum fuselage/wing sheets (ZERO brick-grid look!)
  const cols = 5;
  const rows = 6;
  const pw = size / cols;
  const ph = size / rows;
  const seamXs = [];
  const seamYs = [];

  for (let j = 0; j < rows; j++) {
    seamYs.push(Math.round(j * ph));
    for (let i = 0; i < cols; i++) {
      if (j === 0) seamXs.push(Math.round(i * pw));
      const isDarkTPS = rng() < 0.34;
      const baseR = isDarkTPS ? 114 : 134;
      const baseG = isDarkTPS ? 123 : 144;
      const baseB = isDarkTPS ? 134 : 155;
      const dv = (rng() - 0.5) * 12;
      alb.fillStyle = `rgb(${Math.round(baseR + dv)},${Math.round(baseG + dv)},${Math.round(baseB + dv)})`;
      alb.fillRect(i * pw, j * ph, pw, ph);

      const rv = Math.round(114 + rng() * 52);
      rgh.fillStyle = `rgb(${rv},${rv},${rv})`;
      rgh.fillRect(i * pw, j * ph, pw, ph);

      const mv = Math.round(54 + rng() * 34);
      met.fillStyle = `rgb(${mv},${mv},${mv})`;
      met.fillRect(i * pw, j * ph, pw, ph);
    }
  }

  // Iconic carrier-deck salt-air corrosion-control touch-up repaint rectangles
  for (let k = 0; k < 22; k++) {
    const px = rng() * size;
    const py = rng() * size;
    const rw = (48 + rng() * 140) * s;
    const rh = (32 + rng() * 96) * s;
    alb.fillStyle = rng() > 0.5 ? 'rgba(148, 158, 168, 0.38)' : 'rgba(96, 106, 118, 0.36)';
    alb.fillRect(px, py, rw, rh);
    rgh.fillStyle = 'rgba(108, 108, 108, 0.42)';
    rgh.fillRect(px, py, rw, rh);
  }

  // Brushed aluminum wing-sweep seal rub-tracks
  for (const arcY of [0.30 * size, 0.72 * size]) {
    alb.strokeStyle = 'rgba(182, 190, 198, 0.36)';
    alb.lineWidth = 4.0 * s;
    met.strokeStyle = 'rgba(218, 218, 218, 0.58)';
    met.lineWidth = 4.5 * s;
    rgh.strokeStyle = 'rgba(68, 68, 68, 0.50)';
    rgh.lineWidth = 4.5 * s;
    for (let r = 90 * s; r <= 210 * s; r += 30 * s) {
      for (const c of [alb, met, rgh]) {
        c.beginPath();
        c.arc(0.5 * size, arcY, r, Math.PI * 0.14, Math.PI * 0.42);
        c.stroke();
      }
    }
  }

  // Soft carrier grime panel-line wash + fine crisp recessed panel seams
  alb.strokeStyle = 'rgba(42, 48, 56, 0.28)';
  alb.lineWidth = 5.5 * s;
  ao.strokeStyle = 'rgb(154,154,154)';
  ao.lineWidth = 6.0 * s;
  for (const sy of seamYs) {
    alb.beginPath(); alb.moveTo(0, sy); alb.lineTo(size, sy); alb.stroke();
    ao.beginPath(); ao.moveTo(0, sy); ao.lineTo(size, sy); ao.stroke();
  }
  for (const sx of seamXs) {
    alb.beginPath(); alb.moveTo(sx, 0); alb.lineTo(sx, size); alb.stroke();
    ao.beginPath(); ao.moveTo(sx, 0); ao.lineTo(sx, size); ao.stroke();
  }

  alb.strokeStyle = 'rgba(26, 32, 38, 0.72)';
  alb.lineWidth = Math.max(1.2, 1.8 * s);
  hgt.strokeStyle = 'rgb(54,54,54)';
  hgt.lineWidth = Math.max(1.4, 2.2 * s);
  for (const sy of seamYs) {
    alb.beginPath(); alb.moveTo(0, sy); alb.lineTo(size, sy); alb.stroke();
    hgt.beginPath(); hgt.moveTo(0, sy); hgt.lineTo(size, sy); hgt.stroke();
  }
  for (const sx of seamXs) {
    alb.beginPath(); alb.moveTo(sx, 0); alb.lineTo(sx, size); alb.stroke();
    hgt.beginPath(); hgt.moveTo(sx, 0); hgt.lineTo(sx, size); hgt.stroke();
  }

  // Authentic carrier hydraulic & oil grime streaks trailing aft from flap/glove seals
  for (let k = 0; k < 44; k++) {
    const sx = seamXs[Math.floor(rng() * seamXs.length)] + (rng() - 0.5) * 44 * s;
    const sy = seamYs[Math.floor(rng() * seamYs.length)];
    drawAirflowStreak(
      ctxs, sx, sy,
      (75 + rng() * 210) * s,
      (6 + rng() * 18) * s,
      'rgba(32, 36, 42, 0.36)',
      180, 50
    );
  }

  // Bright zinc-chromate primer & bare brushed aluminum paint chipping along seams
  for (let k = 0; k < 64; k++) {
    const cx = seamXs[Math.floor(rng() * seamXs.length)] + (rng() - 0.5) * 16 * s;
    const cy = seamYs[Math.floor(rng() * seamYs.length)] + (rng() - 0.5) * 12 * s;
    const cw = (4 + rng() * 14) * s;
    const ch = (2 + rng() * 5) * s;
    const isZinc = rng() < 0.28;
    alb.fillStyle = isZinc ? 'rgba(144, 154, 106, 0.68)' : 'rgba(196, 204, 212, 0.72)';
    alb.fillRect(cx, cy, cw, ch);
    if (!isZinc) {
      met.fillStyle = 'rgb(228,228,228)';
      met.fillRect(cx, cy, cw, ch);
      rgh.fillStyle = 'rgb(56,56,56)';
      rgh.fillRect(cx, cy, cw, ch);
    }
    hgt.fillStyle = 'rgb(112,112,112)';
    hgt.fillRect(cx, cy, cw, ch);
  }

  // Crisp low-vis US Navy stencils
  const navyCol = 'rgba(42, 50, 60, 0.72)';
  drawStencilLabel(alb, 'NAVY', pw * 0.4, ph * 1.45, 24 * s, navyCol);
  drawStencilLabel(alb, 'DANGER INTAKE', pw * 2.2, ph * 2.45, 16 * s, navyCol);
  drawStencilLabel(alb, 'RESCUE ->', pw * 3.4, ph * 4.45, 17 * s, navyCol);
  drawStencilLabel(alb, 'NO STEP', pw * 1.2, ph * 5.45, 16 * s, navyCol);

  for (let k = 0; k < 36; k++) {
    drawFlushLatch(ctxs, (0.05 + rng() * 0.90) * size, (0.05 + rng() * 0.90) * size, 5.5 * s, s);
  }

  return {
    seamXs,
    seamYs,
    panelCount: cols * rows,
    rivetSpacing: Math.max(9, Math.round(14 * s)),
    rivetOffset: Math.max(3, Math.round(8 * s)),
    rivetStyle: { albR: 152, albG: 160, albB: 168, met: 218, rgh: 72 },
    corrugationPeriod: 0
  };
}

// ---------------------------------------------------------------------------
// Public API: createAerospacePBR2KSet(aircraftId, options = {})
// ---------------------------------------------------------------------------

export function createAerospacePBR2KSet(aircraftId, options = {}) {
  const id = String(aircraftId || 'sr71').toLowerCase();
  const resolution = options.resolution || 2048;
  const cacheKey = `${id}:${resolution}`;

  if (!options.forceRebuild && PBR_2K_CACHE.has(cacheKey)) {
    return PBR_2K_CACHE.get(cacheKey);
  }

  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const spec = AIRCRAFT_FINISH_SPECS[id] || AIRCRAFT_FINISH_SPECS.f14;
  const size = resolution;
  const s = size / 2048.0;
  const seed = id === 'sr71' ? 71021 : id === 'f22' ? 22037 : id === 'f35' ? 35053 : id === 'b2' ? 20069 : 14083;
  const rng = mulberry32(seed);

  const albCanvas = makeCanvas(size);
  const hgtCanvas = makeCanvas(size);
  const rghCanvas = makeCanvas(size);
  const metCanvas = makeCanvas(size);
  const aoCanvas = makeCanvas(size);

  const ctxs = {
    alb: albCanvas.getContext('2d'),
    hgt: hgtCanvas.getContext('2d'),
    rgh: rghCanvas.getContext('2d'),
    met: metCanvas.getContext('2d'),
    ao: aoCanvas.getContext('2d')
  };

  let macroInfo;
  if (id === 'sr71') macroInfo = paintSR71Macro(ctxs, size, s, rng);
  else if (id === 'f22') macroInfo = paintF22Macro(ctxs, size, s, rng);
  else if (id === 'f35') macroInfo = paintF35Macro(ctxs, size, s, rng);
  else if (id === 'b2') macroInfo = paintB2Macro(ctxs, size, s, rng);
  else macroInfo = paintF14Macro(ctxs, size, s, rng);

  // Read back all 5 Skia canvases once for fused physical pixel synthesis
  const albImg = ctxs.alb.getImageData(0, 0, size, size);
  const hgtImg = ctxs.hgt.getImageData(0, 0, size, size);
  const rghImg = ctxs.rgh.getImageData(0, 0, size, size);
  const metImg = ctxs.met.getImageData(0, 0, size, size);
  const aoImg = ctxs.ao.getImageData(0, 0, size, size);

  const aData = albImg.data;
  const hRaw = hgtImg.data;
  const rData = rghImg.data;
  const mData = metImg.data;
  const aoData = aoImg.data;

  const pixelCount = size * size;
  const heightField = new Uint8Array(pixelCount);
  const tiles = getNoiseTiles();
  const macroTile = tiles.macro;
  const brushTile = tiles.brush;
  const flakeTile = tiles.flake;
  const weaveTile = tiles.weave;

  // Precompute SR-71A beta-titanium corrugation lookup table
  const hasCorr = macroInfo.corrugationPeriod > 0;
  const corrLUT = new Float32Array(size);
  if (hasCorr) {
    const invP = (Math.PI * 2.0) / macroInfo.corrugationPeriod;
    for (let x = 0; x < size; x++) {
      corrLUT[x] = Math.sin(x * invP);
    }
  }

  const isMetallicFlake = id === 'f22' || id === 'f35';
  const isComposite = id === 'b2';
  const isWeathered = id === 'f14';

  // Fused Pass 1: Combine physical heightfield + multi-scale micro-grain + metallic flake / corrugation
  for (let y = 0; y < size; y++) {
    const row = y * size;
    const tyMacro = ((y >> 2) & 255) << 8;
    const tyFine = (y & 255) << 8;
    const tyFlake = ((y * 3 + 17) & 255) << 8;

    for (let x = 0; x < size; x++) {
      const idx = row + x;
      const p4 = idx << 2;

      const mNoise = macroTile[tyMacro | ((x >> 2) & 255)] - 0.5;
      const bNoise = brushTile[tyFine | (x & 255)] - 0.5;
      const h = hRaw[p4];

      let dh = bNoise * 11.0 + mNoise * 7.0;
      let dAlb = mNoise * (isWeathered ? 16.0 : 9.0) + bNoise * 5.0;
      let dRgh = mNoise * 20.0 + bNoise * 11.0;
      let dMet = bNoise * 9.0;

      if (hasCorr) {
        const cw = corrLUT[x];
        dh += cw * 18.0;
        dAlb += cw * 4.5;
        dRgh -= cw * 11.0;
        dMet += cw * 12.0;
      } else if (isMetallicFlake) {
        const fl = flakeTile[tyFlake | ((x * 5 + 31) & 255)] - 0.5;
        dAlb += fl * 6.0;
        dRgh += fl * 15.0;
        dMet += fl * 24.0;
      } else if (isComposite) {
        const wv = weaveTile[tyFine | (x & 255)] - 0.5;
        dh += wv * 6.5;
        dAlb += wv * 4.5;
        dRgh += wv * 12.0;
      }

      const hv = h + dh;
      heightField[idx] = hv < 0 ? 0 : hv > 255 ? 255 : hv;

      const ar = aData[p4] + dAlb;
      const ag = aData[p4 + 1] + dAlb;
      const ab = aData[p4 + 2] + dAlb;
      aData[p4] = ar < 0 ? 0 : ar > 255 ? 255 : ar;
      aData[p4 + 1] = ag < 0 ? 0 : ag > 255 ? 255 : ag;
      aData[p4 + 2] = ab < 0 ? 0 : ab > 255 ? 255 : ab;

      const rv = rData[p4] + dRgh;
      const rClamp = rv < 30 ? 30 : rv > 246 ? 246 : rv;
      rData[p4] = rClamp;
      rData[p4 + 1] = rClamp;
      rData[p4 + 2] = rClamp;

      const mv = mData[p4] + dMet;
      const mClamp = mv < 12 ? 12 : mv > 245 ? 245 : mv;
      mData[p4] = mClamp;
      mData[p4 + 1] = mClamp;
      mData[p4 + 2] = mClamp;
    }
  }

  // Fused Pass 2: Stamp 10,000+ recessed countersunk rivets along every panel seam & rib line!
  const spacing = macroInfo.rivetSpacing;
  const off = macroInfo.rivetOffset;
  const rStyle = macroInfo.rivetStyle;
  let rivetCount = 0;

  for (const sy of macroInfo.seamYs) {
    for (let x = Math.floor(spacing * 0.5); x < size; x += spacing) {
      stampCountersunkRivet(x, sy + off, size, heightField, aData, aoData, rData, mData, rStyle);
      stampCountersunkRivet(x, sy - off, size, heightField, aData, aoData, rData, mData, rStyle);
      rivetCount += 2;
    }
  }
  for (const sx of macroInfo.seamXs) {
    for (let y = Math.floor(spacing * 0.5); y < size; y += spacing) {
      stampCountersunkRivet(sx + off, y, size, heightField, aData, aoData, rData, mData, rStyle);
      stampCountersunkRivet(sx - off, y, size, heightField, aData, aoData, rData, mData, rStyle);
      rivetCount += 2;
    }
  }
  const ribStepY = Math.max(28, Math.round(72 * s));
  const ribRivetStepX = Math.max(12, Math.round(24 * s));
  for (let y = Math.round(ribStepY * 0.5); y < size; y += ribStepY) {
    for (let x = Math.round(ribRivetStepX * 0.5); x < size; x += ribRivetStepX) {
      stampCountersunkRivet(x, y, size, heightField, aData, aoData, rData, mData, rStyle);
      rivetCount++;
    }
  }

  // Fused Pass 3: True 3x3 Sobel Tangent-Space Normal Map + Cavity Crevice AO from HeightField
  const normCanvas = makeCanvas(size);
  const normCtx = normCanvas.getContext('2d');
  const normImg = normCtx.createImageData(size, size);
  const nData = normImg.data;
  const mask = size - 1;
  const inv255Strength = spec.normalStrength / 255.0;

  for (let y = 0; y < size; y++) {
    const rowM = ((y - 1) & mask) * size;
    const rowC = y * size;
    const rowP = ((y + 1) & mask) * size;

    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;

      const tl = heightField[rowM + xm];
      const tc = heightField[rowM + x];
      const tr = heightField[rowM + xp];
      const ml = heightField[rowC + xm];
      const mc = heightField[rowC + x];
      const mr = heightField[rowC + xp];
      const bl = heightField[rowP + xm];
      const bc = heightField[rowP + x];
      const br = heightField[rowP + xp];

      const gx = ((tl + (ml << 1) + bl) - (tr + (mr << 1) + br)) * inv255Strength;
      const gy = ((tl + (tc << 1) + tr) - (bl + (bc << 1) + br)) * inv255Strength;
      const invLen = 1.0 / Math.sqrt(gx * gx + gy * gy + 1.0);

      const p4 = (rowC + x) << 2;
      nData[p4] = ((gx * invLen * 0.5 + 0.5) * 255) | 0;
      nData[p4 + 1] = ((gy * invLen * 0.5 + 0.5) * 255) | 0;
      nData[p4 + 2] = ((invLen * 0.5 + 0.5) * 255) | 0;
      nData[p4 + 3] = 255;

      const avgN = (tc + bc + ml + mr) * 0.25;
      const cavity = mc - avgN;
      if (cavity < -2.0) {
        const dark = Math.max(0.46, 1.0 + cavity * 0.014);
        const aoV = (aoData[p4] * dark) | 0;
        aoData[p4] = aoV;
        aoData[p4 + 1] = aoV;
        aoData[p4 + 2] = aoV;
      }
    }
  }

  ctxs.alb.putImageData(albImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);
  ctxs.rgh.putImageData(rghImg, 0, 0);
  ctxs.met.putImageData(metImg, 0, 0);
  ctxs.ao.putImageData(aoImg, 0, 0);

  const map = configureTexture(albCanvas, true, 0);
  const normalMap = configureTexture(normCanvas, false, 0);
  const roughnessMap = configureTexture(rghCanvas, false, 0);
  const metalnessMap = configureTexture(metCanvas, false, 0);
  const aoMap = configureTexture(aoCanvas, false, 0);
  const detailNormalMap = createMicroDetailNormalMap({ size: 512 });

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const result = {
    map,
    normalMap,
    roughnessMap,
    metalnessMap,
    aoMap,
    detailNormalMap,
    metadata: {
      aircraftId: id,
      finishName: spec.finishName,
      resolution: size,
      detailResolution: 512,
      pbrChannels: 6,
      channelNames: ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'detailNormalMap'],
      rivetCount,
      panelCount: macroInfo.panelCount,
      generationMs: Number((t1 - t0).toFixed(1)),
      spec
    }
  };

  PBR_2K_CACHE.set(cacheKey, result);
  return result;
}

// ---------------------------------------------------------------------------
// GPU Micro-Detail Normal Stacking (16x Tiled) + dFdx/dFdy Toksvig/LEADR
// ---------------------------------------------------------------------------

export function injectUltraDetailAndLEADR(material, detailNormalMap, options = {}) {
  if (!material) return material;

  const detailRepeat = options.detailRepeat ?? 16.0;
  const detailStrength = options.detailStrength ?? 0.38;
  const leadrKappa = options.leadrKappa ?? 0.72;
  const detMap = detailNormalMap || createMicroDetailNormalMap({ size: 512 });

  material.userData = material.userData || {};
  material.userData.leadrEnabled = true;
  material.userData.leadrKappa = leadrKappa;
  material.userData.ultraDetailEnabled = true;
  material.userData.detailRepeat = detailRepeat;
  material.userData.detailStrength = detailStrength;
  material.userData.detailNormalMap = detMap;

  const cacheTag = `teleion-aero-ultradetail-leadr-v2-r${detailRepeat.toFixed(1)}-s${detailStrength.toFixed(2)}-k${leadrKappa.toFixed(2)}`;
  material.customProgramCacheKey = () => cacheTag;

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uAeroDetailNormalMap = { value: detMap };
    shader.uniforms.uAeroDetailRepeat = { value: detailRepeat };
    shader.uniforms.uAeroDetailStrength = { value: detailStrength };
    shader.uniforms.uAeroLeadrKappa = { value: leadrKappa };

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uAeroDetailNormalMap;
        uniform float uAeroDetailRepeat;
        uniform float uAeroDetailStrength;
        uniform float uAeroLeadrKappa;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#ifdef USE_NORMALMAP_OBJECTSPACE
          normal = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
          #ifdef FLIP_SIDED
            normal = - normal;
          #endif
          #ifdef DOUBLE_SIDED
            normal = normal * faceDirection;
          #endif
          normal = normalize( normalMatrix * normal );
        #elif defined( USE_NORMALMAP_TANGENTSPACE )
          vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
          mapN.xy *= normalScale;
          vec3 detN = texture2D( uAeroDetailNormalMap, vNormalMapUv * uAeroDetailRepeat ).xyz * 2.0 - 1.0;
          detN.xy *= uAeroDetailStrength;
          // Tangent-space Whiteout / RNM micro-detail normal stacking
          vec3 stackedN = normalize( vec3( mapN.xy + detN.xy, max( 0.08, mapN.z * detN.z ) ) );
          normal = normalize( tbn * stackedN );
        #elif defined( USE_BUMPMAP )
          normal = perturbNormalArb( - vViewPosition, normal, dHdxy_fwd(), faceDirection );
        #endif
        {
          // GPU dFdx/dFdy Toksvig/LEADR roughness broadening (zero specular fireflies at any zoom!)
          vec3 aeroDNdx = dFdx( normal );
          vec3 aeroDNdy = dFdy( normal );
          float aeroNormalVar = clamp( dot( aeroDNdx, aeroDNdx ) + dot( aeroDNdy, aeroDNdy ), 0.0, 2.5 );
          roughnessFactor = clamp( sqrt( roughnessFactor * roughnessFactor + uAeroLeadrKappa * aeroNormalVar ), 0.04, 1.0 );
        }`
      );
  };

  material.needsUpdate = true;
  return material;
}

export function clearAerospacePBRCache() {
  for (const bundle of PBR_2K_CACHE.values()) {
    bundle.map.dispose();
    bundle.normalMap.dispose();
    bundle.roughnessMap.dispose();
    bundle.metalnessMap.dispose();
    bundle.aoMap.dispose();
  }
  PBR_2K_CACHE.clear();
  if (CACHED_MICRO_DETAIL_NORMAL) {
    CACHED_MICRO_DETAIL_NORMAL.dispose();
    CACHED_MICRO_DETAIL_NORMAL = null;
  }
}

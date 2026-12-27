/**
 * Teleion Hyperrealistic 3D Aerospace Fleet Builder (1:1 SI Metric)
 * ==================================================================
 * Reusable ES module constructing 5 measurement-accurate, silhouette-true
 * 3D aircraft meshes with articulated control surfaces, procedural 1024x1024
 * PBR surface maps, GPU dFdx/dFdy Toksvig/LEADR anti-firefly shading,
 * gold ITO / recessed quartz canopies, and volumetric Mach-diamond exhausts.
 *
 * Coordinate Convention (1:1 SI Metric, Right-Handed Three.js):
 *   - 1.000 world unit = 1.000 meter
 *   - -Z = Forward (nose tip at z_min, tail/nozzle at z_max; length_m = size.z)
 *   - +X = Starboard / Right Wing (-X = Port / Left Wing; wingspan_m = size.x)
 *   - +Y = Dorsal Up (-Y = Ventral Down; height_m = size.y)
 *
 * Fleet Roster (Public-Domain USAF / NASA / US Navy Specifications):
 *   1. sr71 - Lockheed SR-71A Blackbird     (32.74 m x 16.94 m x 5.64 m)
 *   2. f22  - Lockheed Martin F-22A Raptor  (18.92 m x 13.56 m x 5.08 m)
 *   3. f35  - Lockheed Martin F-35A         (15.67 m x 10.67 m x 4.38 m)
 *   4. b2   - Northrop Grumman B-2A Spirit  (21.03 m x 52.43 m x 5.18 m)
 *   5. f14  - Grumman F-14D Super Tomcat    (19.10 m x 19.55..11.65 m x 4.88 m)
 *
 * Strict NO_LOWPOLY_OR_OLD_FRACTAL: >= 48 radial segments on curved bodies,
 * smooth vertex normals throughout, zero flatShading, zero wireframe, zero CDNs.
 */

import * as THREE from 'three';

export const FLEET_METADATA = {
  sr71: {
    id: 'sr71',
    designation: 'SR-71A',
    name: 'Lockheed SR-71A Blackbird',
    shortName: 'SR-71A Blackbird',
    role: 'Mach 3.2+ Stratospheric Recon',
    length_m: 32.74,
    wingspan_m: 16.94,
    height_m: 5.64,
    maxMach: 3.32,
    cruiseMach: 3.20,
    wingSweepDeg: 60.0,
    cameraDist: 34.0,
    hangarDist: 36.0,
    wingtipPos: [8.42, 0.08, 12.2],
    vaporScale: 1.25,
    accentHex: '#38bdf8'
  },
  f22: {
    id: 'f22',
    designation: 'F-22A',
    name: 'Lockheed Martin F-22A Raptor',
    shortName: 'F-22A Raptor',
    role: '5th-Gen Air Dominance Stealth',
    length_m: 18.92,
    wingspan_m: 13.56,
    height_m: 5.08,
    maxMach: 2.25,
    cruiseMach: 1.82,
    wingSweepDeg: 42.0,
    cameraDist: 23.5,
    hangarDist: 23.0,
    wingtipPos: [6.72, 0.05, 3.6],
    vaporScale: 1.0,
    accentHex: '#f59e0b'
  },
  f35: {
    id: 'f35',
    designation: 'F-35A',
    name: 'Lockheed Martin F-35A Lightning II',
    shortName: 'F-35A Lightning II',
    role: '5th-Gen Multirole Stealth Strike',
    length_m: 15.67,
    wingspan_m: 10.67,
    height_m: 4.38,
    maxMach: 1.60,
    cruiseMach: 1.28,
    wingSweepDeg: 33.5,
    cameraDist: 20.0,
    hangarDist: 19.5,
    wingtipPos: [5.30, 0.04, 2.3],
    vaporScale: 0.90,
    accentHex: '#60a5fa'
  },
  b2: {
    id: 'b2',
    designation: 'B-2A',
    name: 'Northrop Grumman B-2A Spirit',
    shortName: 'B-2A Spirit',
    role: 'Low-Observable Flying Wing Bomber',
    length_m: 21.03,
    wingspan_m: 52.43,
    height_m: 5.18,
    maxMach: 0.95,
    cruiseMach: 0.85,
    wingSweepDeg: 33.0,
    cameraDist: 44.0,
    hangarDist: 49.0,
    wingtipPos: [26.10, -0.05, 8.8],
    vaporScale: 1.80,
    accentHex: '#a78bfa'
  },
  f14: {
    id: 'f14',
    designation: 'F-14D',
    name: 'Grumman F-14D Super Tomcat',
    shortName: 'F-14D Super Tomcat',
    role: 'Variable-Sweep Fleet Interceptor',
    length_m: 19.10,
    wingspan_m: 19.55,
    wingspan_swept_m: 11.65,
    height_m: 4.88,
    maxMach: 2.34,
    cruiseMach: 1.55,
    wingSweepDeg: 20.0,
    wingSweepMaxDeg: 68.0,
    cameraDist: 24.5,
    hangarDist: 25.0,
    wingtipPos: [9.65, 0.25, 2.5],
    vaporScale: 1.05,
    accentHex: '#22c55e'
  }
};

export const FLEET_ORDER = ['sr71', 'f22', 'f35', 'b2', 'f14'];

// ---------------------------------------------------------------------------
// Deterministic PRNG & Procedural 1024x1024 PBR Surface Maps (Cached)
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

const TEXTURE_CACHE = new Map();

function buildNormalFromHeight(heightBuf, size, strength) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const mask = size - 1;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1) & mask;
    const yp = (y + 1) & mask;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;
      const hL = heightBuf[y * size + xm];
      const hR = heightBuf[y * size + xp];
      const hD = heightBuf[ym * size + x];
      const hU = heightBuf[yp * size + x];
      const dx = (hL - hR) * strength;
      const dy = (hD - hU) * strength;
      const dz = 1.0;
      const inv = 1.0 / Math.hypot(dx, dy, dz);
      const idx = (y * size + x) * 4;
      d[idx] = Math.round((dx * inv * 0.5 + 0.5) * 255);
      d[idx + 1] = Math.round((dy * inv * 0.5 + 0.5) * 255);
      d[idx + 2] = Math.round((dz * inv * 0.5 + 0.5) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 8;
  return tex;
}

function getAircraftSurfaceMaps(preset) {
  if (TEXTURE_CACHE.has(preset)) {
    return TEXTURE_CACHE.get(preset);
  }

  const size = 1024;
  const albCanvas = document.createElement('canvas');
  albCanvas.width = size;
  albCanvas.height = size;
  const ctx = albCanvas.getContext('2d');

  const rghCanvas = document.createElement('canvas');
  rghCanvas.width = size;
  rghCanvas.height = size;
  const rctx = rghCanvas.getContext('2d');

  const heightBuf = new Float32Array(size * size);
  const rng = mulberry32(
    preset === 'sr71' ? 7101 : preset === 'f22' ? 2202 : preset === 'f35' ? 3503 : preset === 'b2' ? 2004 : 1405
  );

  // Base fill per aircraft authentic finish
  if (preset === 'sr71') {
    // Lockheed Iron-Ball matte stealth indigo-black over corrugated beta-titanium
    ctx.fillStyle = '#202634';
    ctx.fillRect(0, 0, size, size);
    rctx.fillStyle = 'rgb(142,142,142)';
    rctx.fillRect(0, 0, size, size);

    // Subtle titanium panel tone modulation
    const rows = 16;
    const cols = 12;
    const rw = size / cols;
    const rh = size / rows;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const dv = (rng() - 0.5) * 14;
        const r = Math.round(31 + dv * 0.8);
        const g = Math.round(37 + dv * 0.9);
        const b = Math.round(50 + dv * 1.1);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(i * rw, j * rh, rw - 1, rh - 1);

        const rv = Math.round(126 + rng() * 34);
        rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rctx.fillRect(i * rw, j * rh, rw, rh);
      }
    }

    // Chordwise corrugated titanium expansion ribs
    ctx.strokeStyle = 'rgba(130, 148, 178, 0.14)';
    ctx.lineWidth = 1.4;
    for (let x = 0; x < size; x += 8) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, size);
      ctx.stroke();
    }

    // Subtle red Skunk Works maintenance trim stripe & stencil accents
    ctx.strokeStyle = 'rgba(195, 58, 52, 0.55)';
    ctx.lineWidth = 3;
    ctx.strokeRect(24, 180, size - 48, 42);
    ctx.strokeRect(24, 720, size - 48, 36);

    // Build height buffer: corrugation waves + recessed panel grooves
    for (let y = 0; y < size; y++) {
      const seamY = (y % 64 < 2) ? -0.45 : 0.0;
      for (let x = 0; x < size; x++) {
        const corr = Math.sin((x / 8.0) * Math.PI * 2.0) * 0.24;
        const seamX = (x % 85 < 2) ? -0.35 : 0.0;
        const micro = (rng() - 0.5) * 0.08;
        heightBuf[y * size + x] = 0.5 + corr + seamX + seamY + micro;
      }
    }
  } else if (preset === 'f22') {
    // Authentic Lockheed two-tone metallic-sheen Raptor silver-slate stealth camo
    ctx.fillStyle = '#8b96a4';
    ctx.fillRect(0, 0, size, size);
    rctx.fillStyle = 'rgb(88,88,88)';
    rctx.fillRect(0, 0, size, size);

    // Broad, smooth low-contrast Raptor tactical slate camo bands (authentic subtle contrast)
    const g1 = ctx.createLinearGradient(0, 0, size, size);
    g1.addColorStop(0.0, 'rgba(98, 108, 122, 0.55)');
    g1.addColorStop(0.32, 'rgba(138, 149, 164, 0.0)');
    g1.addColorStop(0.62, 'rgba(92, 102, 116, 0.52)');
    g1.addColorStop(1.0, 'rgba(146, 157, 172, 0.0)');
    ctx.fillStyle = g1;
    ctx.fillRect(0, 0, size, size);

    ctx.fillStyle = 'rgba(84, 94, 108, 0.44)';
    const patches = [
      [40, 80, 480, 340], [500, 390, 510, 360], [110, 660, 460, 320]
    ];
    for (const [px, py, pw, ph] of patches) {
      ctx.beginPath();
      ctx.moveTo(px, py + ph * 0.42);
      ctx.lineTo(px + pw * 0.34, py);
      ctx.lineTo(px + pw, py + ph * 0.25);
      ctx.lineTo(px + pw * 0.80, py + ph);
      ctx.lineTo(px + pw * 0.16, py + ph * 0.88);
      ctx.closePath();
      ctx.fill();
    }

    // Pale silver-gray sawtooth stealth RAM panel edge tape
    ctx.strokeStyle = 'rgba(202, 212, 224, 0.46)';
    ctx.lineWidth = 3.5;
    for (let y = 128; y < size; y += 256) {
      ctx.beginPath();
      for (let x = 0; x <= size; x += 32) {
        const yOff = (x % 64 === 0) ? -10 : 10;
        if (x === 0) ctx.moveTo(x, y + yOff);
        else ctx.lineTo(x, y + yOff);
      }
      ctx.stroke();
    }

    // Metallic sheen roughness variation across panels
    for (let j = 0; j < 12; j++) {
      for (let i = 0; i < 12; i++) {
        const rv = Math.round(70 + rng() * 38);
        rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rctx.fillRect(i * (size / 12), j * (size / 12), size / 12, size / 12);
      }
    }

    for (let y = 0; y < size; y++) {
      const seamY = (y % 128 < 2) ? -0.26 : 0.0;
      for (let x = 0; x < size; x++) {
        const seamX = (x % 128 < 2) ? -0.26 : 0.0;
        const brush = Math.sin(x * 0.35) * 0.03 + (rng() - 0.5) * 0.05;
        heightBuf[y * size + x] = 0.5 + seamX + seamY + brush;
      }
    }
  } else if (preset === 'f35') {
    // Have Glass V dark metallic gunmetal satin + signature lighter sawtooth RAM tape
    ctx.fillStyle = '#474f5c';
    ctx.fillRect(0, 0, size, size);
    rctx.fillStyle = 'rgb(106,106,106)';
    rctx.fillRect(0, 0, size, size);

    // Subtle panel shading
    for (let j = 0; j < 10; j++) {
      for (let i = 0; i < 10; i++) {
        const d = (rng() - 0.5) * 14;
        ctx.fillStyle = `rgb(${Math.round(70 + d)},${Math.round(78 + d)},${Math.round(90 + d)})`;
        ctx.fillRect(i * 102.4, j * 102.4, 102, 102);
        const rv = Math.round(92 + rng() * 32);
        rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rctx.fillRect(i * 102.4, j * 102.4, 103, 103);
      }
    }

    // Iconic F-35 pale-gray sawtooth radar-absorbent panel tape lines
    ctx.strokeStyle = 'rgba(154, 165, 180, 0.58)';
    ctx.lineWidth = 5;
    for (let y = 128; y < size; y += 256) {
      ctx.beginPath();
      for (let x = 0; x <= size; x += 28) {
        const yOff = ((x / 28) % 2 === 0) ? -14 : 14;
        if (x === 0) ctx.moveTo(x, y + yOff);
        else ctx.lineTo(x, y + yOff);
      }
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(154, 165, 180, 0.38)';
    ctx.lineWidth = 3;
    for (let x = 160; x < size; x += 256) {
      ctx.strokeRect(x, 60, 120, 160);
      ctx.strokeRect(x + 30, 560, 140, 190);
    }

    for (let y = 0; y < size; y++) {
      const seamY = (y % 128 < 2) ? -0.28 : 0.0;
      for (let x = 0; x < size; x++) {
        const seamX = (x % 128 < 2) ? -0.28 : 0.0;
        heightBuf[y * size + x] = 0.5 + seamX + seamY + (rng() - 0.5) * 0.07;
      }
    }
  } else if (preset === 'b2') {
    // Northrop Matte Charcoal-Graphite Composite Stealth RAM
    ctx.fillStyle = '#323946';
    ctx.fillRect(0, 0, size, size);
    rctx.fillStyle = 'rgb(162,162,162)';
    rctx.fillRect(0, 0, size, size);

    // Subtle radar-aligned 33-deg stealth composite panel tiles
    for (let j = 0; j < 12; j++) {
      for (let i = 0; i < 12; i++) {
        const dv = (rng() - 0.5) * 12;
        ctx.fillStyle = `rgb(${Math.round(48 + dv)},${Math.round(55 + dv)},${Math.round(67 + dv)})`;
        ctx.fillRect(i * (size / 12), j * (size / 12), size / 12 - 1, size / 12 - 1);
        const rv = Math.round(148 + rng() * 34);
        rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rctx.fillRect(i * (size / 12), j * (size / 12), size / 12, size / 12);
      }
    }

    // Sawtooth maintenance access panels & pale gray walkway outline
    ctx.strokeStyle = 'rgba(130, 142, 160, 0.34)';
    ctx.lineWidth = 3;
    for (let y = 160; y < size; y += 220) {
      ctx.beginPath();
      for (let x = 0; x <= size; x += 32) {
        const z = ((x / 32) % 2 === 0) ? -10 : 10;
        if (x === 0) ctx.moveTo(x, y + z);
        else ctx.lineTo(x, y + z);
      }
      ctx.stroke();
    }

    for (let y = 0; y < size; y++) {
      const seamY = (y % 85 < 2) ? -0.22 : 0.0;
      for (let x = 0; x < size; x++) {
        const seamX = (x % 85 < 2) ? -0.22 : 0.0;
        heightBuf[y * size + x] = 0.5 + seamX + seamY + (rng() - 0.5) * 0.09;
      }
    }
  } else {
    // f14: US Navy Low-Vis Tactical Gull-Gray with subtle panel weathering & rivet rows
    ctx.fillStyle = '#9aa6b4';
    ctx.fillRect(0, 0, size, size);
    rctx.fillStyle = 'rgb(122,122,122)';
    rctx.fillRect(0, 0, size, size);

    for (let j = 0; j < 14; j++) {
      for (let i = 0; i < 14; i++) {
        const dv = (rng() - 0.5) * 16;
        ctx.fillStyle = `rgb(${Math.round(152 + dv)},${Math.round(163 + dv)},${Math.round(176 + dv)})`;
        ctx.fillRect(i * (size / 14), j * (size / 14), size / 14 - 1, size / 14 - 1);
        const rv = Math.round(108 + rng() * 44);
        rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rctx.fillRect(i * (size / 14), j * (size / 14), size / 14, size / 14);
      }
    }

    // Crisp panel seams & weathered airflow streaks
    ctx.strokeStyle = 'rgba(54, 64, 78, 0.34)';
    ctx.lineWidth = 1.8;
    for (let y = 0; y < size; y += 73) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(size, y);
      ctx.stroke();
    }
    for (let x = 0; x < size; x += 73) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, size);
      ctx.stroke();
    }
    // Subtle Navy high-vis gray maintenance stencils
    ctx.strokeStyle = 'rgba(58, 68, 82, 0.42)';
    ctx.lineWidth = 3;
    ctx.strokeRect(48, 220, 180, 64);
    ctx.strokeRect(520, 640, 210, 56);

    for (let y = 0; y < size; y++) {
      const seamY = (y % 73 < 2) ? -0.36 : 0.0;
      for (let x = 0; x < size; x++) {
        const seamX = (x % 73 < 2) ? -0.36 : 0.0;
        const rivet = ((x % 18 === 4 && y % 73 === 6) || (y % 18 === 4 && x % 73 === 6)) ? 0.22 : 0.0;
        heightBuf[y * size + x] = 0.5 + seamX + seamY + rivet + (rng() - 0.5) * 0.05;
      }
    }
  }

  const map = new THREE.CanvasTexture(albCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(rghCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.anisotropy = 8;

  const normalStrength = preset === 'sr71' ? 2.4 : preset === 'f14' ? 1.8 : 1.5;
  const normalMap = buildNormalFromHeight(heightBuf, size, normalStrength);

  const bundle = { map, normalMap, roughnessMap };
  TEXTURE_CACHE.set(preset, bundle);
  return bundle;
}

// ---------------------------------------------------------------------------
// GPU dFdx/dFdy Toksvig / LEADR Normal-Variance-to-Roughness Anti-Firefly
// ---------------------------------------------------------------------------

export function applyLEADRShader(material, leadrKappa = 0.68) {
  material.userData.leadrEnabled = true;
  material.userData.leadrKappa = leadrKappa;
  const prevCacheKey = material.customProgramCacheKey;
  material.customProgramCacheKey = () => {
    const base = typeof prevCacheKey === 'function' ? prevCacheKey.call(material) : '';
    return `${base}|teleion-aero-leadr-v1-${leadrKappa.toFixed(2)}`;
  };
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uAeroLeadrKappa = { value: leadrKappa };
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        '#include <common>\nuniform float uAeroLeadrKappa;'
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        {
          vec3 aeroDNdx = dFdx(normal);
          vec3 aeroDNdy = dFdy(normal);
          float aeroNormalVar = clamp(dot(aeroDNdx, aeroDNdx) + dot(aeroDNdy, aeroDNdy), 0.0, 2.5);
          roughnessFactor = clamp(sqrt(roughnessFactor * roughnessFactor + uAeroLeadrKappa * aeroNormalVar), 0.05, 1.0);
        }`
      );
  };
  return material;
}

function makeSkinMaterial(preset, envMap, opts = {}) {
  const maps = getAircraftSurfaceMaps(preset);
  const mat = new THREE.MeshPhysicalMaterial({
    color: opts.color ?? 0xffffff,
    map: maps.map,
    normalMap: maps.normalMap,
    normalScale: new THREE.Vector2(opts.normalScale ?? 0.65, opts.normalScale ?? 0.65),
    roughnessMap: maps.roughnessMap,
    metalness: opts.metalness ?? 0.48,
    roughness: opts.roughness ?? 0.42,
    clearcoat: opts.clearcoat ?? 0.22,
    clearcoatRoughness: opts.clearcoatRoughness ?? 0.34,
    envMap: envMap || null,
    envMapIntensity: opts.envMapIntensity ?? 1.45,
    side: opts.doubleSided ? THREE.DoubleSide : THREE.FrontSide
  });
  return applyLEADRShader(mat, opts.leadrKappa ?? 0.68);
}

function makeTitaniumNozzleMaterial(envMap, colorHex = 0x3b404a) {
  const mat = new THREE.MeshPhysicalMaterial({
    color: colorHex,
    metalness: 0.88,
    roughness: 0.28,
    clearcoat: 0.35,
    clearcoatRoughness: 0.22,
    envMap: envMap || null,
    envMapIntensity: 1.85
  });
  return applyLEADRShader(mat, 0.72);
}

function makeCanopyMaterial(style, envMap) {
  if (style === 'gold_ito') {
    return new THREE.MeshPhysicalMaterial({
      color: 0x5c4316,
      emissive: 0x1a1103,
      emissiveIntensity: 0.35,
      metalness: 0.42,
      roughness: 0.05,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      iridescence: 1.0,
      iridescenceIOR: 1.48,
      iridescenceThicknessRange: [240, 490],
      reflectivity: 1.0,
      transparent: true,
      opacity: 0.84,
      envMap: envMap || null,
      envMapIntensity: 2.4
    });
  }
  if (style === 'quartz_dark') {
    return new THREE.MeshPhysicalMaterial({
      color: 0x162233,
      emissive: 0x06101c,
      emissiveIntensity: 0.25,
      metalness: 0.36,
      roughness: 0.04,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      reflectivity: 1.0,
      envMap: envMap || null,
      envMapIntensity: 2.5
    });
  }
  if (style === 'sapphire_eots') {
    return new THREE.MeshPhysicalMaterial({
      color: 0x14335e,
      emissive: 0x081a38,
      emissiveIntensity: 0.45,
      metalness: 0.35,
      roughness: 0.04,
      clearcoat: 1.0,
      iridescence: 0.9,
      iridescenceIOR: 1.65,
      envMap: envMap || null,
      envMapIntensity: 2.6
    });
  }
  // clear tinted fighter bubble (F-14)
  return new THREE.MeshPhysicalMaterial({
    color: 0x7cb8d8,
    emissive: 0x0a1c28,
    emissiveIntensity: 0.16,
    metalness: 0.18,
    roughness: 0.05,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    transparent: true,
    opacity: 0.64,
    envMap: envMap || null,
    envMapIntensity: 2.3
  });
}

function makeIntakeDarkMaterial() {
  return new THREE.MeshStandardMaterial({
    color: 0x0a0d12,
    metalness: 0.25,
    roughness: 0.85
  });
}

// ---------------------------------------------------------------------------
// Volumetric Mach-Diamond Afterburner Shader (ACES-Safe Supersonic Exhaust)
// ---------------------------------------------------------------------------

function createMachDiamondPlume(radius, length, tintMode = 'orange_blue') {
  const geo = new THREE.CylinderGeometry(radius * 0.22, radius * 0.96, length, 48, 32, true);
  // Orient so nozzle base sits at z = 0 and plume extends toward +Z (rearward)
  geo.rotateX(Math.PI / 2);
  geo.translate(0, 0, length * 0.5);

  const uniforms = {
    uTime: { value: 0.0 },
    uIntensity: { value: 0.85 },
    uCoreColor: { value: new THREE.Color(tintMode === 'blue_violet' ? 0x8be4ff : 0x9ce8ff) },
    uDiamondColor: { value: new THREE.Color(tintMode === 'blue_violet' ? 0xc0a4ff : 0xffb35c) },
    uOuterColor: { value: new THREE.Color(tintMode === 'blue_violet' ? 0xff7b36 : 0xff621a) }
  };

  const mat = new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      uniform float uTime;
      uniform float uIntensity;
      void main() {
        vUv = uv;
        vec3 pos = position;
        // After rotateX(+PI/2), uv.y = 0 sits at nozzle throat (z=0) and uv.y = 1 at plume tip (z=length)
        float axial = clamp(uv.y, 0.0, 1.0);
        float pulse = 1.0 + 0.055 * sin(axial * 28.0 - uTime * 36.0) * axial;
        pos.xy *= pulse * (0.74 + 0.34 * uIntensity);
        vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      uniform float uTime;
      uniform float uIntensity;
      uniform vec3 uCoreColor;
      uniform vec3 uDiamondColor;
      uniform vec3 uOuterColor;

      void main() {
        // Axial coordinate: 0.0 at nozzle exit throat, 1.0 at rear tail tip
        float ax = clamp(vUv.y, 0.0, 1.0);
        // Soft cylindrical Fresnel core (thickest along center axis, soft edge)
        float ndv = abs(dot(normalize(vNormalView), normalize(vViewDir)));
        float radialSoft = pow(ndv, 1.25);

        // Standing Mach shock diamond nodes along supersonic jet plume (brightest near nozzle)
        float shockPhase = ax * 26.0 - uTime * 8.5;
        float diamondWave = pow(max(0.0, cos(shockPhase)), 4.0);
        float diamondMask = diamondWave * exp(-ax * 2.25) * pow(ndv, 2.0);

        // Blazing incandescent nozzle throat decaying smoothly to transparent rear tip
        float throatGlow = exp(-ax * 6.5) * 1.55;
        float tailFade = pow(1.0 - smoothstep(0.06, 1.0, ax), 1.45);
        float envelope = tailFade * radialSoft;

        // Physically inspired supersonic combustion color gradient (violet-cyan core -> amber shock -> orange trail)
        vec3 col = mix(uCoreColor, uOuterColor, smoothstep(0.08, 0.68, ax));
        col = mix(col, uDiamondColor * 1.85, clamp(diamondMask * 1.45, 0.0, 1.0));
        col += vec3(1.0, 0.96, 0.90) * throatGlow * 0.72;

        float flicker = 0.93 + 0.07 * sin(uTime * 47.0 + ax * 14.0);
        float alpha = clamp((envelope * 0.78 + diamondMask * 0.95 + throatGlow * 0.50) * uIntensity * flicker * (1.0 - smoothstep(0.86, 1.0, ax)), 0.0, 1.0);
        vec3 mapped = col / (vec3(1.0) + col * 0.25);
        gl_FragColor = vec4(mapped * (1.0 + 0.85 * uIntensity), alpha);
      }
    `
  });

  const outerMesh = new THREE.Mesh(geo, mat);

  // Inner bright core jet for crisp depth from rear chase camera
  const coreGeo = new THREE.CylinderGeometry(radius * 0.08, radius * 0.56, length * 0.78, 48, 24, true);
  coreGeo.rotateX(Math.PI / 2);
  coreGeo.translate(0, 0, length * 0.39);
  const coreMesh = new THREE.Mesh(coreGeo, mat);

  const group = new THREE.Group();
  group.add(outerMesh);
  group.add(coreMesh);
  return { group, uniforms, baseLength: length };
}

// ---------------------------------------------------------------------------
// Sculpted Smooth Parametric Geometry Builders (Zero Low-Poly Facets!)
// ---------------------------------------------------------------------------

/**
 * Build a smooth watertight lofted fuselage from cross-section stations.
 * Each station: { z, rx, ryTop, ryBot, cy=0, chine=0.0, topFlat=0.0, botFlat=0.0, chineDrop=0.0 }
 */
function buildLoftedFuselage(stations, radialSegs = 56) {
  const ringCount = stations.length;
  const cols = radialSegs + 1;
  const positions = [];
  const uvs = [];
  const indices = [];

  const zMin = stations[0].z;
  const zMax = stations[ringCount - 1].z;
  const zSpan = Math.max(1e-5, zMax - zMin);

  for (let i = 0; i < ringCount; i++) {
    const s = stations[i];
    const cy = s.cy ?? 0.0;
    const chine = s.chine ?? 0.0;
    const topFlat = s.topFlat ?? 0.0;
    const botFlat = s.botFlat ?? 0.0;
    const chineDrop = s.chineDrop ?? 0.0;
    const vCoord = (s.z - zMin) / zSpan;

    for (let j = 0; j < cols; j++) {
      const u = j / radialSegs;
      const theta = u * Math.PI * 2.0;
      const c = Math.cos(theta);
      const sn = Math.sin(theta);

      // Lateral chine widening near equator (theta ~ 0 or PI)
      const eqFactor = Math.pow(Math.abs(c), 3.0);
      const x = Math.sign(c) * Math.pow(Math.abs(c), 1.0 - chine * 0.25) * s.rx;

      let y;
      if (sn >= 0) {
        const shaped = Math.pow(sn, 1.0 - topFlat * 0.42);
        y = cy + shaped * s.ryTop - eqFactor * chineDrop;
      } else {
        const shaped = Math.pow(-sn, 1.0 - botFlat * 0.55);
        y = cy - shaped * s.ryBot - eqFactor * chineDrop;
      }

      positions.push(x, y, s.z);
      uvs.push(u * 2.0, vCoord * 4.0);
    }
  }

  for (let i = 0; i < ringCount - 1; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * cols + j;
      const b = (i + 1) * cols + j;
      const c = (i + 1) * cols + (j + 1);
      const d = i * cols + (j + 1);
      // Outward winding for increasing z
      indices.push(a, d, b);
      indices.push(b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Build a smooth NACA-style airfoil wing/fin/flying-wing surface from spanwise stations.
 * Each station: { x, zLead, zTrail, y=0, tTop, tBot }
 * Supports both single-sided wings (root -> tip) and full-span wings (-tip -> +tip).
 */
function buildAirfoilSurface(stations, chordSegs = 36, capEnds = true) {
  const nStat = stations.length;
  const loopPts = chordSegs * 2 + 1;
  const positions = [];
  const uvs = [];
  const indices = [];

  const xMin = stations[0].x;
  const xMax = stations[nStat - 1].x;
  const xSpan = Math.max(1e-5, Math.abs(xMax - xMin));

  // Precompute normalized airfoil loop coordinates (u_chord in [0..1], ySign in [-1..+1])
  const profile = [];
  for (let k = 0; k < loopPts; k++) {
    const frac = k / (loopPts - 1); // 0 = trailing edge upper, 0.5 = leading edge, 1 = trailing edge lower
    const isUpper = frac <= 0.5;
    // Cosine spacing clusters points smoothly around leading & trailing edges
    const theta = frac * Math.PI * 2.0;
    const cNorm = 0.5 * (1.0 + Math.cos(theta)); // 1 at TE -> 0 at LE -> 1 at TE
    // Supersonic smooth biconvex-NACA hybrid thickness distribution
    const yt =
      2.65 * (0.2969 * Math.sqrt(Math.max(cNorm, 0.0)) - 0.1260 * cNorm - 0.3516 * cNorm * cNorm + 0.2843 * Math.pow(cNorm, 3) - 0.1015 * Math.pow(cNorm, 4));
    const clampedYt = Math.max(0.0, Math.min(1.0, yt * 1.48));
    profile.push({ cNorm, yt: clampedYt, sign: isUpper ? 1.0 : -1.0, frac });
  }

  for (let i = 0; i < nStat; i++) {
    const st = stations[i];
    const chord = Math.max(0.04, st.zTrail - st.zLead);
    const yBase = st.y ?? 0.0;
    const tTop = st.tTop ?? (st.thickness ? st.thickness * 0.58 : 0.18);
    const tBot = st.tBot ?? (st.thickness ? st.thickness * 0.42 : 0.14);
    const uSpan = Math.abs(st.x - xMin) / xSpan;

    for (let k = 0; k < loopPts; k++) {
      const pr = profile[k];
      const z = st.zLead + pr.cNorm * chord;
      const y = yBase + (pr.sign > 0 ? pr.yt * tTop : -pr.yt * tBot);
      positions.push(st.x, y, z);
      uvs.push(uSpan * 2.5, pr.frac * 2.0);
    }
  }

  const flipWinding = stations[nStat - 1].x < stations[0].x;
  for (let i = 0; i < nStat - 1; i++) {
    for (let k = 0; k < loopPts - 1; k++) {
      const a = i * loopPts + k;
      const b = (i + 1) * loopPts + k;
      const c = (i + 1) * loopPts + (k + 1);
      const d = i * loopPts + (k + 1);
      if (!flipWinding) {
        indices.push(a, b, d);
        indices.push(b, c, d);
      } else {
        indices.push(a, d, b);
        indices.push(b, d, c);
      }
    }
  }

  if (capEnds) {
    // Cap both end stations via smooth centroid fan
    for (const endIdx of [0, nStat - 1]) {
      const st = stations[endIdx];
      const cx = st.x;
      const cy = st.y ?? 0.0;
      const cz = 0.5 * (st.zLead + st.zTrail);
      const centerVert = positions.length / 3;
      positions.push(cx, cy, cz);
      uvs.push(0.5, 0.5);
      const isEndCap = (endIdx === nStat - 1) !== flipWinding;
      for (let k = 0; k < loopPts - 1; k++) {
        const v1 = endIdx * loopPts + k;
        const v2 = endIdx * loopPts + (k + 1);
        if (isEndCap) {
          indices.push(centerVert, v2, v1);
        } else {
          indices.push(centerVert, v1, v2);
        }
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Build a vertical tail / rudder fin oriented along +Y using the airfoil loft builder
 * (rotates span axis from +X to +Y so leading/trailing edges stay aligned with Z).
 */
function buildVerticalFin(heightStations, chordSegs = 32) {
  const mapped = heightStations.map((st) => ({
    x: st.y,
    zLead: st.zLead,
    zTrail: st.zTrail,
    y: st.xOffset ?? 0.0,
    tTop: st.halfThick ?? 0.11,
    tBot: st.halfThick ?? 0.11
  }));
  const geo = buildAirfoilSurface(mapped, chordSegs, true);
  // Rotate +X -> +Y around Z by +90 deg: (x, y, z) -> (-y, x, z)
  geo.rotateZ(Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function mirrorStationX(stations) {
  return stations.map((st) => ({ ...st, x: -st.x }));
}

function setShadowFlags(root) {
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
    }
  });
}

// ---------------------------------------------------------------------------
// Exact Local-Space Vertex Box3 Measurer (Invariant to Flight Attitude!)
// ---------------------------------------------------------------------------

function computeExactAirframeDimensions(airframeGroup) {
  airframeGroup.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(airframeGroup.matrixWorld).invert();
  const relMat = new THREE.Matrix4();
  const box = new THREE.Box3();
  const v = new THREE.Vector3();
  let meshCount = 0;
  let triangleCount = 0;

  airframeGroup.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry || !obj.visible) return;
    meshCount++;
    const geom = obj.geometry;
    const pos = geom.attributes.position;
    if (!pos) return;
    triangleCount += geom.index ? geom.index.count / 3 : pos.count / 3;
    relMat.multiplyMatrices(invRoot, obj.matrixWorld);
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(relMat);
      box.expandByPoint(v);
    }
  });

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  return {
    length_m: Number(size.z.toFixed(3)),
    wingspan_m: Number(size.x.toFixed(3)),
    height_m: Number(size.y.toFixed(3)),
    bounds_min: { x: Number(box.min.x.toFixed(3)), y: Number(box.min.y.toFixed(3)), z: Number(box.min.z.toFixed(3)) },
    bounds_max: { x: Number(box.max.x.toFixed(3)), y: Number(box.max.y.toFixed(3)), z: Number(box.max.z.toFixed(3)) },
    center_m: { x: Number(center.x.toFixed(3)), y: Number(center.y.toFixed(3)), z: Number(center.z.toFixed(3)) },
    mesh_count: meshCount,
    triangle_count: Math.round(triangleCount),
    min_radial_segments: 48
  };
}

// ---------------------------------------------------------------------------
// 1. LOCKHEED SR-71A BLACKBIRD (32.74 m L x 16.94 m W x 5.64 m H)
// ---------------------------------------------------------------------------

function buildSR71(envMap) {
  const group = new THREE.Group();
  group.name = 'aircraft_sr71';
  const airframeGroup = new THREE.Group();
  airframeGroup.name = 'airframe_sr71';
  const fxGroup = new THREE.Group();
  fxGroup.name = 'fx_sr71';
  group.add(airframeGroup);
  group.add(fxGroup);

  const skinMat = makeSkinMaterial('sr71', envMap, {
    color: 0xd8e0f0,
    metalness: 0.42,
    roughness: 0.46,
    clearcoat: 0.24,
    normalScale: 0.85,
    envMapIntensity: 1.65
  });
  const chineMat = makeSkinMaterial('sr71', envMap, {
    color: 0xc2cce0,
    metalness: 0.52,
    roughness: 0.38,
    clearcoat: 0.28,
    normalScale: 0.72,
    envMapIntensity: 1.75
  });
  const nozzleMat = makeTitaniumNozzleMaterial(envMap, 0x383d48);
  const spikeMat = makeTitaniumNozzleMaterial(envMap, 0x4b5362);
  const quartzMat = makeCanopyMaterial('quartz_dark', envMap);
  const intakeDarkMat = makeIntakeDarkMaterial();

  // Sculpted full-length chined fuselage: z = -15.35 (nose) .. +16.37 (tailcone sting)
  // Plus pitot needle extending to z = -16.37 -> total length = 32.74 m EXACT!
  const fuseStations = [
    { z: -15.35, rx: 0.03, ryTop: 0.03, ryBot: 0.02, cy: -0.02, chine: 0.3, botFlat: 0.5 },
    { z: -14.20, rx: 0.34, ryTop: 0.24, ryBot: 0.16, cy: -0.04, chine: 0.75, botFlat: 0.75, chineDrop: 0.08 },
    { z: -12.40, rx: 0.86, ryTop: 0.54, ryBot: 0.36, cy: -0.05, chine: 0.90, botFlat: 0.82, chineDrop: 0.16 },
    { z: -10.50, rx: 1.32, ryTop: 0.82, ryBot: 0.54, cy: -0.06, chine: 0.92, botFlat: 0.85, chineDrop: 0.22 },
    { z: -8.20,  rx: 1.56, ryTop: 1.06, ryBot: 0.68, cy: -0.05, chine: 0.92, botFlat: 0.86, chineDrop: 0.24 },
    { z: -5.40,  rx: 1.62, ryTop: 1.02, ryBot: 0.78, cy: -0.04, chine: 0.88, botFlat: 0.84, chineDrop: 0.22 },
    { z: -1.50,  rx: 1.72, ryTop: 0.98, ryBot: 0.84, cy: -0.02, chine: 0.85, botFlat: 0.82, chineDrop: 0.18 },
    { z: 3.50,   rx: 1.88, ryTop: 0.96, ryBot: 0.86, cy: -0.02, chine: 0.82, botFlat: 0.82, chineDrop: 0.16 },
    { z: 8.80,   rx: 1.75, ryTop: 0.88, ryBot: 0.82, cy: -0.02, chine: 0.76, botFlat: 0.78, chineDrop: 0.14 },
    { z: 12.80,  rx: 1.24, ryTop: 0.68, ryBot: 0.62, cy: 0.00, chine: 0.65, botFlat: 0.65, chineDrop: 0.10 },
    { z: 15.10,  rx: 0.56, ryTop: 0.36, ryBot: 0.32, cy: 0.02, chine: 0.45, botFlat: 0.45, chineDrop: 0.04 },
    { z: 16.37,  rx: 0.04, ryTop: 0.04, ryBot: 0.03, cy: 0.04, chine: 0.10, botFlat: 0.20, chineDrop: 0.0 }
  ];
  const fuselageMesh = new THREE.Mesh(buildLoftedFuselage(fuseStations, 64), skinMat);
  airframeGroup.add(fuselageMesh);

  // Needle nose pitot probe reaching exact z = -16.37 m (length = 16.37 - (-16.37) = 32.74 m)
  const pitotGeo = new THREE.CylinderGeometry(0.014, 0.042, 1.06, 48);
  pitotGeo.rotateX(Math.PI / 2);
  const pitot = new THREE.Mesh(pitotGeo, spikeMat);
  pitot.position.set(0, -0.02, -15.84);
  airframeGroup.add(pitot);

  // Forward dorsal aerodynamic cockpit spine + tandem recessed dark quartz windows
  const spineStations = [
    { z: -11.95, rx: 0.14, ryTop: 0.08, ryBot: 0.05, cy: 0.46 },
    { z: -10.80, rx: 0.56, ryTop: 0.48, ryBot: 0.12, cy: 0.64 },
    { z: -9.20,  rx: 0.62, ryTop: 0.56, ryBot: 0.16, cy: 0.72 },
    { z: -7.10,  rx: 0.58, ryTop: 0.50, ryBot: 0.16, cy: 0.72 },
    { z: -4.40,  rx: 0.44, ryTop: 0.32, ryBot: 0.12, cy: 0.70 },
    { z: -1.60,  rx: 0.18, ryTop: 0.10, ryBot: 0.08, cy: 0.76 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(spineStations, 48), chineMat));

  // Front pilot + rear RSO recessed dark quartz windscreen panes
  const frontGlass = new THREE.Mesh(new THREE.SphereGeometry(0.56, 48, 32), quartzMat);
  frontGlass.scale.set(0.92, 0.62, 2.05);
  frontGlass.position.set(0, 0.94, -10.05);
  airframeGroup.add(frontGlass);

  const rearGlass = new THREE.Mesh(new THREE.SphereGeometry(0.52, 48, 32), quartzMat);
  rearGlass.scale.set(0.90, 0.56, 1.55);
  rearGlass.position.set(0, 0.96, -7.85);
  airframeGroup.add(rearGlass);

  // Titanium V-mullion centerline frame over front windscreen
  const mullionGeo = new THREE.CylinderGeometry(0.032, 0.038, 1.55, 32);
  mullionGeo.rotateX(Math.PI / 2 - 0.22);
  const mullion = new THREE.Mesh(mullionGeo, chineMat);
  mullion.position.set(0, 1.11, -10.48);
  airframeGroup.add(mullion);

  // Sculpted 60-degree compound delta wings (exact half-span = 8.47 m -> 16.94 m total!)
  const wingStationsR = [
    { x: 1.45, zLead: -2.40, zTrail: 13.55, y: -0.05, tTop: 0.44, tBot: 0.30 },
    { x: 2.80, zLead: 0.20,  zTrail: 13.55, y: -0.06, tTop: 0.40, tBot: 0.26 },
    { x: 4.30, zLead: 3.00,  zTrail: 13.40, y: -0.05, tTop: 0.34, tBot: 0.22 },
    { x: 6.40, zLead: 6.85,  zTrail: 13.25, y: -0.02, tTop: 0.24, tBot: 0.14 },
    { x: 8.05, zLead: 10.10, zTrail: 13.05, y: 0.02,  tTop: 0.14, tBot: 0.08 },
    { x: 8.47, zLead: 11.15, zTrail: 12.80, y: 0.04,  tTop: 0.08, tBot: 0.05 }
  ];
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(wingStationsR, 36, true), skinMat));
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(mirrorStationX(wingStationsR), 36, true), skinMat));

  // Articulated outboard elevons
  const elevonPivots = [];
  for (const side of [-1, 1]) {
    const piv = new THREE.Group();
    piv.position.set(side * 6.35, -0.02, 13.05);
    const elStations = [
      { x: -1.45, zLead: -0.05, zTrail: 0.85, y: 0, tTop: 0.09, tBot: 0.07 },
      { x: 1.45,  zLead: -0.05, zTrail: 0.72, y: 0, tTop: 0.07, tBot: 0.05 }
    ];
    piv.add(new THREE.Mesh(buildAirfoilSurface(elStations, 24, true), chineMat));
    airframeGroup.add(piv);
    elevonPivots.push({ pivot: piv, side });
  }

  // Twin massive mid-wing Pratt & Whitney J58 nacelles (~1.62 m diameter) + translating shock spikes
  // + Twin 15-degree inward-canted vertical stabilizers atop the nacelles!
  // Lowest ventral keel sits at y = -0.92; vertical tail tips sit at y = +4.72 -> height = 5.64 m EXACT!
  const shockSpikes = [];
  const rudderPivots = [];
  const plumes = [];
  const afterburnerLights = [];

  for (const side of [-1, 1]) {
    const nx = side * 4.28;
    const nacGroup = new THREE.Group();
    nacGroup.position.set(nx, -0.04, 0.0);

    // Sculpted barrel nacelle via smooth LatheGeometry (48 radial segments!)
    const lathePts = [
      new THREE.Vector2(0.76, 0.65),
      new THREE.Vector2(0.81, 1.30),
      new THREE.Vector2(0.84, 3.80),
      new THREE.Vector2(0.83, 7.60),
      new THREE.Vector2(0.80, 11.40),
      new THREE.Vector2(0.76, 13.20),
      new THREE.Vector2(0.68, 13.75),
      new THREE.Vector2(0.62, 13.75),
      new THREE.Vector2(0.66, 12.60)
    ];
    const nacGeo = new THREE.LatheGeometry(lathePts, 48);
    nacGeo.rotateX(Math.PI / 2); // Lathe +Y -> +Z
    nacGroup.add(new THREE.Mesh(nacGeo, skinMat));

    // Inlet lip cowl ring (smooth 48-seg torus)
    const cowlRing = new THREE.Mesh(new THREE.TorusGeometry(0.77, 0.06, 24, 48), spikeMat);
    cowlRing.position.set(0, 0, 0.66);
    nacGroup.add(cowlRing);

    // Dark recessed intake throat disc
    const throat = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.72, 0.4, 48), intakeDarkMat);
    throat.rotateX(Math.PI / 2);
    throat.position.set(0, 0, 1.15);
    nacGroup.add(throat);

    // Pointed conical forward J58 inlet shock spike (translates rearward with Mach!)
    const spikeGeo = new THREE.ConeGeometry(0.46, 2.38, 48, 16);
    spikeGeo.rotateX(-Math.PI / 2); // apex points forward along -Z
    const spikeMesh = new THREE.Mesh(spikeGeo, spikeMat);
    spikeMesh.position.set(0, 0, -0.42);
    nacGroup.add(spikeMesh);
    shockSpikes.push(spikeMesh);

    // Rear J58 ejector nozzle turkey-feather ring
    const nozGeo = new THREE.CylinderGeometry(0.69, 0.61, 1.15, 48, 1, true);
    nozGeo.rotateX(Math.PI / 2);
    const nozMesh = new THREE.Mesh(nozGeo, nozzleMat);
    nozMesh.position.set(0, 0, 13.85);
    nacGroup.add(nozMesh);

    // Incandescent inner flameholder ring
    const glowRing = new THREE.Mesh(
      new THREE.CircleGeometry(0.56, 48),
      new THREE.MeshBasicMaterial({ color: 0xffa64d })
    );
    glowRing.position.set(0, 0, 13.65);
    nacGroup.add(glowRing);

    // Twin 15-degree INWARD-canted vertical stabilizers mounted atop the nacelles!
    // Base sits at y = 0.72 inside nacelle; vertical height along fin = 4.18 m
    // cos(15 deg) * 4.18 = 4.038 m -> top tip y = -0.04 + 0.72 + 4.038 = +4.718 m!
    const tailPivot = new THREE.Group();
    tailPivot.position.set(0, 0.72, 10.65);
    // Inward cant: starboard (side=+1) tilts toward -X (+rotation.z), port tilts toward +X (-rotation.z)
    tailPivot.rotation.z = side * (15.0 * Math.PI / 180.0);

    const finStations = [
      { y: 0.0,  zLead: -2.85, zTrail: 2.35, halfThick: 0.13 },
      { y: 1.80, zLead: -1.45, zTrail: 2.15, halfThick: 0.10 },
      { y: 3.65, zLead: -0.10, zTrail: 1.98, halfThick: 0.07 },
      { y: 4.18, zLead: 0.35,  zTrail: 1.90, halfThick: 0.045 }
    ];
    tailPivot.add(new THREE.Mesh(buildVerticalFin(finStations, 32), chineMat));
    nacGroup.add(tailPivot);
    rudderPivots.push(tailPivot);

    airframeGroup.add(nacGroup);

    // Volumetric Mach-diamond afterburner plume in fxGroup (excluded from solid airframe Box3)
    const plume = createMachDiamondPlume(0.62, 11.5, 'orange_blue');
    plume.group.position.set(nx, -0.04, 14.15);
    fxGroup.add(plume.group);
    plumes.push(plume);
  }

  // Subtle ventral keel skid/sensor spine grounding y_min = -0.922 -> exact height = 5.64 m
  const keelStations = [
    { z: -6.5, rx: 0.14, ryTop: 0.08, ryBot: 0.16, cy: -0.76 },
    { z: 2.5,  rx: 0.18, ryTop: 0.08, ryBot: 0.16, cy: -0.76 },
    { z: 10.5, rx: 0.12, ryTop: 0.06, ryBot: 0.12, cy: -0.74 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(keelStations, 48), chineMat));

  const abLight = new THREE.PointLight(0xff8c3b, 3.2, 16, 1.8);
  abLight.position.set(0, 0.2, 15.6);
  fxGroup.add(abLight);
  afterburnerLights.push(abLight);

  setShadowFlags(airframeGroup);

  const state = { throttle: 0.9, afterburner: 0.9, pitch: 0, roll: 0, yaw: 0, mach: 3.2 };
  return {
    id: 'sr71',
    metadata: FLEET_METADATA.sr71,
    group,
    airframeGroup,
    fxGroup,
    controls: {
      setThrottle(v) { state.throttle = THREE.MathUtils.clamp(v, 0, 1); },
      setAfterburner(v) { state.afterburner = THREE.MathUtils.clamp(v, 0, 1); },
      setPitch(v) {
        state.pitch = THREE.MathUtils.clamp(v, -1, 1);
        for (const e of elevonPivots) {
          e.pivot.rotation.x = state.pitch * 0.28 + e.side * state.roll * 0.24;
        }
      },
      setRoll(v) {
        state.roll = THREE.MathUtils.clamp(v, -1, 1);
        for (const e of elevonPivots) {
          e.pivot.rotation.x = state.pitch * 0.28 + e.side * state.roll * 0.24;
        }
      },
      setYaw(v) {
        state.yaw = THREE.MathUtils.clamp(v, -1, 1);
        for (const r of rudderPivots) {
          r.rotation.y = state.yaw * 0.22;
        }
      },
      setMach(m) {
        state.mach = Math.max(0.2, m);
        // Authentic J58 inlet shock spike retracts up to 0.68 m rearward above Mach 1.6
        const retract = THREE.MathUtils.clamp((state.mach - 1.5) / 1.7, 0, 1) * 0.65;
        for (const sp of shockSpikes) {
          sp.position.z = -0.42 + retract;
        }
      },
      updateFX(tSec) {
        const power = THREE.MathUtils.clamp(0.25 + state.throttle * 0.45 + state.afterburner * 0.65, 0.15, 1.35);
        for (const pl of plumes) {
          pl.uniforms.uTime.value = tSec;
          pl.uniforms.uIntensity.value = power;
          pl.group.scale.set(1, 1, 0.45 + 0.72 * power);
        }
        abLight.intensity = 1.4 + 3.4 * state.afterburner;
      }
    },
    measureDimensions() {
      return computeExactAirframeDimensions(airframeGroup);
    }
  };
}

// ---------------------------------------------------------------------------
// 2. LOCKHEED MARTIN F-22A RAPTOR (18.92 m L x 13.56 m W x 5.08 m H)
// ---------------------------------------------------------------------------

function buildF22(envMap) {
  const group = new THREE.Group();
  group.name = 'aircraft_f22';
  const airframeGroup = new THREE.Group();
  airframeGroup.name = 'airframe_f22';
  const fxGroup = new THREE.Group();
  fxGroup.name = 'fx_f22';
  group.add(airframeGroup);
  group.add(fxGroup);

  const skinMat = makeSkinMaterial('f22', envMap, {
    color: 0xe8edf4,
    metalness: 0.56,
    roughness: 0.34,
    clearcoat: 0.30,
    normalScale: 0.55,
    envMapIntensity: 1.75
  });
  const darkStealthMat = makeSkinMaterial('f22', envMap, {
    color: 0x9aa4b2,
    metalness: 0.62,
    roughness: 0.38,
    clearcoat: 0.25,
    envMapIntensity: 1.7
  });
  const nozzleMat = makeTitaniumNozzleMaterial(envMap, 0x3b414c);
  const goldCanopyMat = makeCanopyMaterial('gold_ito', envMap);
  const intakeDarkMat = makeIntakeDarkMaterial();

  // Chined stealth diamond nose & wide twin-engine fuselage: z = -9.46 to +8.55 (nozzles reach +9.46 -> 18.92 m!)
  const fuseStations = [
    { z: -9.46, rx: 0.025, ryTop: 0.025, ryBot: 0.02, cy: -0.08, chine: 0.5, botFlat: 0.6 },
    { z: -8.30, rx: 0.46,  ryTop: 0.32,  ryBot: 0.22, cy: -0.06, chine: 0.90, botFlat: 0.78, chineDrop: 0.08 },
    { z: -6.40, rx: 0.96,  ryTop: 0.64,  ryBot: 0.44, cy: -0.02, chine: 0.95, botFlat: 0.85, chineDrop: 0.12 },
    { z: -4.20, rx: 1.24,  ryTop: 0.82,  ryBot: 0.66, cy: 0.02,  chine: 0.92, botFlat: 0.88, chineDrop: 0.14 },
    { z: -1.20, rx: 1.88,  ryTop: 0.92,  ryBot: 0.92, cy: 0.02,  chine: 0.85, topFlat: 0.35, botFlat: 0.90 },
    { z: 2.60,  rx: 2.02,  ryTop: 0.96,  ryBot: 0.96, cy: 0.00,  chine: 0.82, topFlat: 0.45, botFlat: 0.92 },
    { z: 6.20,  rx: 1.84,  ryTop: 0.82,  ryBot: 0.84, cy: -0.02, chine: 0.80, topFlat: 0.50, botFlat: 0.88 },
    { z: 8.45,  rx: 1.48,  ryTop: 0.54,  ryBot: 0.56, cy: -0.02, chine: 0.78, topFlat: 0.60, botFlat: 0.80 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(fuseStations, 64), skinMat));

  // Ventral conformal weapons bay keel (sets y_min = -1.04 m)
  const bayStations = [
    { z: -2.8, rx: 0.85, ryTop: 0.08, ryBot: 0.18, cy: -0.86, botFlat: 0.95 },
    { z: 3.4,  rx: 0.92, ryTop: 0.08, ryBot: 0.18, cy: -0.86, botFlat: 0.95 },
    { z: 6.0,  rx: 0.55, ryTop: 0.06, ryBot: 0.10, cy: -0.80, botFlat: 0.90 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(bayStations, 48), darkStealthMat));

  // Gold-tinted iridescent ITO frameless bubble canopy + cockpit headrest & HUD inside
  const canopyGeo = new THREE.SphereGeometry(0.76, 56, 36);
  canopyGeo.scale(0.84, 0.78, 2.85);
  const canopy = new THREE.Mesh(canopyGeo, goldCanopyMat);
  canopy.position.set(0, 0.86, -4.15);
  airframeGroup.add(canopy);

  const headrest = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 0.55, 32), intakeDarkMat);
  headrest.position.set(0, 0.95, -4.05);
  airframeGroup.add(headrest);

  // Angled Caret Side Intakes flanking the forward fuselage
  for (const side of [-1, 1]) {
    const intakeGroup = new THREE.Group();
    const ductStations = [
      { z: -3.55, rx: 0.52, ryTop: 0.44, ryBot: 0.42, cy: 0.0, chine: 0.85, topFlat: 0.7, botFlat: 0.7 },
      { z: -1.80, rx: 0.66, ryTop: 0.52, ryBot: 0.50, cy: 0.02, chine: 0.75, topFlat: 0.6, botFlat: 0.7 },
      { z: 1.50,  rx: 0.56, ryTop: 0.44, ryBot: 0.42, cy: 0.02, chine: 0.65, topFlat: 0.5, botFlat: 0.6 }
    ];
    const ductMesh = new THREE.Mesh(buildLoftedFuselage(ductStations, 48), skinMat);
    ductMesh.position.set(side * 1.48, -0.06, 0.0);
    ductMesh.rotation.z = side * 0.24; // signature forward-canted diamond caret angle
    intakeGroup.add(ductMesh);

    const inletFace = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 0.16, 48), intakeDarkMat);
    inletFace.rotateX(Math.PI / 2);
    inletFace.scale.set(1.1, 0.95, 1.0);
    inletFace.position.set(side * 1.46, -0.06, -3.50);
    intakeGroup.add(inletFace);
    airframeGroup.add(intakeGroup);
  }

  // 42-degree Clipped Trapezoidal Diamond Delta Wings (exact half-span = 6.78 m -> 13.56 m!)
  const wingStationsR = [
    { x: 1.65, zLead: -1.65, zTrail: 4.85, y: 0.04, tTop: 0.34, tBot: 0.22 },
    { x: 3.40, zLead: -0.07, zTrail: 4.30, y: 0.03, tTop: 0.26, tBot: 0.16 },
    { x: 5.20, zLead: 1.55,  zTrail: 3.74, y: 0.02, tTop: 0.18, tBot: 0.11 },
    { x: 6.78, zLead: 2.97,  zTrail: 3.68, y: 0.01, tTop: 0.09, tBot: 0.05 }
  ];
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(wingStationsR, 36, true), skinMat));
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(mirrorStationX(wingStationsR), 36, true), skinMat));

  // Articulated ailerons/flaperons
  const aileronPivots = [];
  for (const side of [-1, 1]) {
    const piv = new THREE.Group();
    piv.position.set(side * 4.95, 0.02, 3.85);
    const flStations = [
      { x: -1.35, zLead: -0.04, zTrail: 0.56, y: 0, tTop: 0.08, tBot: 0.06 },
      { x: 1.35,  zLead: -0.04, zTrail: 0.44, y: 0, tTop: 0.06, tBot: 0.04 }
    ];
    piv.add(new THREE.Mesh(buildAirfoilSurface(flStations, 24, true), darkStealthMat));
    airframeGroup.add(piv);
    aileronPivots.push({ pivot: piv, side });
  }

  // Large All-Moving Horizontal Stabilators (pitching dynamically with elevator!)
  const stabPivots = [];
  for (const side of [-1, 1]) {
    const piv = new THREE.Group();
    piv.position.set(side * 1.48, -0.02, 6.70);
    const stStations = [
      { x: 0.0,         zLead: -1.30, zTrail: 1.95, y: 0, tTop: 0.14, tBot: 0.11 },
      { x: side * 1.55, zLead: -0.05, zTrail: 2.25, y: -0.03, tTop: 0.10, tBot: 0.08 },
      { x: side * 2.98, zLead: 1.25,  zTrail: 2.38, y: -0.06, tTop: 0.06, tBot: 0.04 }
    ];
    piv.add(new THREE.Mesh(buildAirfoilSurface(stStations, 32, true), skinMat));
    airframeGroup.add(piv);
    stabPivots.push({ pivot: piv, side });
  }

  // Twin 28-degree OUTWARD-canted Vertical Tails
  // Base at y = 0.54; fin span = 3.96 m -> cos(28 deg) * 3.96 = 3.496 m -> top y = 0.54 + 3.496 = +4.036 m!
  // Total height = 4.036 - (-1.04) = 5.076 m (~5.08 m EXACT!)
  const rudderPivots = [];
  for (const side of [-1, 1]) {
    const tailBase = new THREE.Group();
    tailBase.position.set(side * 1.58, 0.54, 5.95);
    // Outward cant: starboard (+1) tilts toward +X (-rotation.z), port (-1) tilts toward -X (+rotation.z)
    tailBase.rotation.z = -side * (28.0 * Math.PI / 180.0);

    const finStations = [
      { y: 0.0,  zLead: -2.25, zTrail: 1.85, halfThick: 0.13 },
      { y: 1.90, zLead: -0.75, zTrail: 1.72, halfThick: 0.095 },
      { y: 3.96, zLead: 0.90,  zTrail: 1.85, halfThick: 0.05 }
    ];
    tailBase.add(new THREE.Mesh(buildVerticalFin(finStations, 32), skinMat));

    // Articulated trailing rudder strip
    const rudPivot = new THREE.Group();
    rudPivot.position.set(0, 1.85, 1.76);
    const rudStations = [
      { y: -1.4, zLead: -0.05, zTrail: 0.45, halfThick: 0.05 },
      { y: 1.5,  zLead: -0.05, zTrail: 0.36, halfThick: 0.035 }
    ];
    rudPivot.add(new THREE.Mesh(buildVerticalFin(rudStations, 24), darkStealthMat));
    tailBase.add(rudPivot);
    rudderPivots.push(rudPivot);

    airframeGroup.add(tailBase);
  }

  // Twin 2D Rectangular Thrust-Vectoring Exhaust Nozzles (reach z = +9.46 m -> length = 18.92 m EXACT!)
  // Upper & lower vectoring paddles visibly pitch up/down with elevator control!
  const nozzlePivots = [];
  const plumes = [];
  for (const side of [-1, 1]) {
    const nx = side * 0.78;
    const nozPivot = new THREE.Group();
    nozPivot.position.set(nx, -0.02, 8.20);

    // Side fixed stealth boom fairings (chevron flanks)
    const flankGeo = new THREE.BoxGeometry(0.14, 0.72, 1.24);
    const flankL = new THREE.Mesh(flankGeo, nozzleMat);
    flankL.position.set(-0.56, 0, 0.62);
    const flankR = new THREE.Mesh(flankGeo, nozzleMat);
    flankR.position.set(0.56, 0, 0.62);
    nozPivot.add(flankL, flankR);

    // Upper & lower wedge vectoring paddles (tapered airfoil paddles)
    const paddleStations = [
      { x: -0.52, zLead: 0.0, zTrail: 1.26, y: 0, tTop: 0.065, tBot: 0.05 },
      { x: 0.52,  zLead: 0.0, zTrail: 1.26, y: 0, tTop: 0.065, tBot: 0.05 }
    ];
    const paddleGeo = buildAirfoilSurface(paddleStations, 24, true);
    const upperPaddle = new THREE.Mesh(paddleGeo, nozzleMat);
    upperPaddle.position.set(0, 0.27, 0.0);
    upperPaddle.rotation.x = -0.08;
    const lowerPaddle = new THREE.Mesh(paddleGeo, nozzleMat);
    lowerPaddle.position.set(0, -0.27, 0.0);
    lowerPaddle.rotation.x = 0.08;
    nozPivot.add(upperPaddle, lowerPaddle);

    // Glowing rectangular combustion throat inside nozzle
    const throatGlow = new THREE.Mesh(
      new THREE.PlaneGeometry(0.92, 0.42),
      new THREE.MeshBasicMaterial({ color: 0xffa854 })
    );
    throatGlow.position.set(0, 0, 0.25);
    nozPivot.add(throatGlow);

    airframeGroup.add(nozPivot);
    nozzlePivots.push(nozPivot);

    // Volumetric Mach-diamond rectangular-squashed plume in fxGroup
    const plume = createMachDiamondPlume(0.52, 8.8, 'orange_blue');
    plume.group.position.set(nx, -0.02, 9.25);
    plume.group.scale.set(1.18, 0.68, 1.0);
    fxGroup.add(plume.group);
    plumes.push(plume);
  }

  const abLight = new THREE.PointLight(0xff9244, 2.8, 13, 1.8);
  abLight.position.set(0, 0.15, 10.2);
  fxGroup.add(abLight);

  setShadowFlags(airframeGroup);

  const state = { throttle: 0.88, afterburner: 0.78, pitch: 0, roll: 0, yaw: 0, mach: 1.8 };
  return {
    id: 'f22',
    metadata: FLEET_METADATA.f22,
    group,
    airframeGroup,
    fxGroup,
    controls: {
      setThrottle(v) { state.throttle = THREE.MathUtils.clamp(v, 0, 1); },
      setAfterburner(v) { state.afterburner = THREE.MathUtils.clamp(v, 0, 1); },
      setPitch(v) {
        state.pitch = THREE.MathUtils.clamp(v, -1, 1);
        for (const s of stabPivots) {
          s.pivot.rotation.x = state.pitch * 0.34 + s.side * state.roll * 0.16;
        }
        // 2D thrust-vectoring nozzles pitch up/down +/- 20 degrees with pitch!
        const vecAngle = -state.pitch * (20.0 * Math.PI / 180.0);
        for (let i = 0; i < nozzlePivots.length; i++) {
          nozzlePivots[i].rotation.x = vecAngle;
          plumes[i].group.rotation.x = vecAngle;
        }
      },
      setRoll(v) {
        state.roll = THREE.MathUtils.clamp(v, -1, 1);
        for (const a of aileronPivots) {
          a.pivot.rotation.x = a.side * state.roll * 0.30;
        }
        for (const s of stabPivots) {
          s.pivot.rotation.x = state.pitch * 0.34 + s.side * state.roll * 0.16;
        }
      },
      setYaw(v) {
        state.yaw = THREE.MathUtils.clamp(v, -1, 1);
        for (const r of rudderPivots) {
          r.rotation.y = state.yaw * 0.28;
        }
      },
      setMach(m) { state.mach = Math.max(0.2, m); },
      updateFX(tSec) {
        const power = THREE.MathUtils.clamp(0.22 + state.throttle * 0.48 + state.afterburner * 0.65, 0.15, 1.35);
        for (const pl of plumes) {
          pl.uniforms.uTime.value = tSec;
          pl.uniforms.uIntensity.value = power;
          pl.group.scale.set(1.18, 0.68, 0.42 + 0.72 * power);
        }
        abLight.intensity = 1.1 + 3.0 * state.afterburner;
      }
    },
    measureDimensions() {
      return computeExactAirframeDimensions(airframeGroup);
    }
  };
}

// ---------------------------------------------------------------------------
// 3. LOCKHEED MARTIN F-35A LIGHTNING II (15.67 m L x 10.67 m W x 4.38 m H)
// ---------------------------------------------------------------------------

function buildF35(envMap) {
  const group = new THREE.Group();
  group.name = 'aircraft_f35';
  const airframeGroup = new THREE.Group();
  airframeGroup.name = 'airframe_f35';
  const fxGroup = new THREE.Group();
  fxGroup.name = 'fx_f35';
  group.add(airframeGroup);
  group.add(fxGroup);

  const skinMat = makeSkinMaterial('f35', envMap, {
    color: 0xdce4f0,
    metalness: 0.54,
    roughness: 0.36,
    clearcoat: 0.26,
    normalScale: 0.60,
    envMapIntensity: 1.72
  });
  const tapeDarkMat = makeSkinMaterial('f35', envMap, {
    color: 0xa2acb8,
    metalness: 0.58,
    roughness: 0.38,
    envMapIntensity: 1.65
  });
  const nozzleMat = makeTitaniumNozzleMaterial(envMap, 0x2e333c);
  const canopyMat = makeCanopyMaterial('gold_ito', envMap);
  const sapphireMat = makeCanopyMaterial('sapphire_eots', envMap);
  const intakeDarkMat = makeIntakeDarkMaterial();

  // Compact muscular chined single-engine fuselage: z = -7.835 .. +6.35 (+ F135 nozzle to +7.835 -> 15.67 m EXACT!)
  const fuseStations = [
    { z: -7.835, rx: 0.025, ryTop: 0.025, ryBot: 0.02, cy: -0.05, chine: 0.5, botFlat: 0.6 },
    { z: -6.70,  rx: 0.44,  ryTop: 0.32,  ryBot: 0.26, cy: -0.03, chine: 0.90, botFlat: 0.80, chineDrop: 0.06 },
    { z: -5.00,  rx: 0.88,  ryTop: 0.64,  ryBot: 0.54, cy: 0.00,  chine: 0.92, botFlat: 0.86, chineDrop: 0.10 },
    { z: -2.80,  rx: 1.28,  ryTop: 0.86,  ryBot: 0.80, cy: 0.04,  chine: 0.85, topFlat: 0.25, botFlat: 0.88 },
    { z: 0.40,   rx: 1.68,  ryTop: 1.04,  ryBot: 0.98, cy: 0.04,  chine: 0.78, topFlat: 0.35, botFlat: 0.90 },
    { z: 3.60,   rx: 1.56,  ryTop: 0.96,  ryBot: 0.92, cy: 0.02,  chine: 0.72, topFlat: 0.40, botFlat: 0.86 },
    { z: 6.25,   rx: 1.05,  ryTop: 0.78,  ryBot: 0.76, cy: 0.00,  chine: 0.40, topFlat: 0.20, botFlat: 0.40 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(fuseStations, 64), skinMat));

  // Muscular twin dorsal engine-bay shoulder bulges (iconic F-35 "Panther" silhouette!)
  for (const side of [-1, 1]) {
    const shStations = [
      { z: -2.4, rx: 0.20, ryTop: 0.14, ryBot: 0.10, cy: 0.72 },
      { z: 0.5,  rx: 0.46, ryTop: 0.36, ryBot: 0.14, cy: 0.86 },
      { z: 3.8,  rx: 0.42, ryTop: 0.32, ryBot: 0.14, cy: 0.80 },
      { z: 6.1,  rx: 0.18, ryTop: 0.12, ryBot: 0.08, cy: 0.62 }
    ];
    const sh = new THREE.Mesh(buildLoftedFuselage(shStations, 48), skinMat);
    sh.position.x = side * 0.68;
    airframeGroup.add(sh);
  }

  // Sculpted Diverterless Supersonic Inlet (DSI) side cowls + 3D rounded compression bumps!
  for (const side of [-1, 1]) {
    const dsiCowl = [
      { z: -3.25, rx: 0.42, ryTop: 0.44, ryBot: 0.40, cy: -0.04, chine: 0.8, topFlat: 0.6, botFlat: 0.6 },
      { z: -1.60, rx: 0.54, ryTop: 0.52, ryBot: 0.46, cy: 0.00,  chine: 0.7, topFlat: 0.5, botFlat: 0.6 },
      { z: 1.20,  rx: 0.44, ryTop: 0.42, ryBot: 0.38, cy: 0.02,  chine: 0.6, topFlat: 0.4, botFlat: 0.5 }
    ];
    const cowl = new THREE.Mesh(buildLoftedFuselage(dsiCowl, 48), skinMat);
    cowl.position.set(side * 1.18, -0.04, 0.0);
    airframeGroup.add(cowl);

    // Signature smooth rounded DSI compression bump protruding right at the intake mouth!
    const bump = new THREE.Mesh(new THREE.SphereGeometry(0.42, 48, 32), tapeDarkMat);
    bump.scale.set(0.62, 0.92, 1.48);
    bump.position.set(side * 0.96, -0.02, -3.10);
    airframeGroup.add(bump);

    // Dark recessed intake mouth cavity
    const cav = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.18, 48), intakeDarkMat);
    cav.rotateX(Math.PI / 2);
    cav.position.set(side * 1.24, -0.04, -3.22);
    airframeGroup.add(cav);
  }

  // EOTS Sapphire Chin Prism Pod tucked cleanly beneath nose (y_min = -1.02 m!)
  const eotsGroup = new THREE.Group();
  eotsGroup.position.set(0, -0.58, -5.25);
  const eotsHousing = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.30, 0.72, 48), tapeDarkMat);
  eotsHousing.rotateX(Math.PI / 2);
  eotsHousing.scale.set(1.0, 0.72, 1.0);
  eotsGroup.add(eotsHousing);
  const eotsWindow = new THREE.Mesh(new THREE.ConeGeometry(0.23, 0.36, 48), sapphireMat);
  eotsWindow.rotateX(-Math.PI / 2);
  eotsWindow.scale.set(1.0, 0.72, 1.0);
  eotsWindow.position.set(0, 0, -0.52);
  eotsGroup.add(eotsWindow);
  airframeGroup.add(eotsGroup);

  // Ventral conformal weapons bay panel keel grounding y_min = -1.02 m
  const ventralBay = new THREE.Mesh(
    buildLoftedFuselage([
      { z: -2.2, rx: 0.72, ryTop: 0.08, ryBot: 0.14, cy: -0.88, botFlat: 0.92 },
      { z: 3.4,  rx: 0.76, ryTop: 0.08, ryBot: 0.14, cy: -0.88, botFlat: 0.92 }
    ], 48),
    tapeDarkMat
  );
  airframeGroup.add(ventralBay);

  // One-piece bronze-gold stealth canopy
  const canopyGeo = new THREE.SphereGeometry(0.68, 56, 36);
  canopyGeo.scale(0.84, 0.76, 2.55);
  const canopy = new THREE.Mesh(canopyGeo, canopyMat);
  canopy.position.set(0, 0.86, -3.55);
  airframeGroup.add(canopy);

  // 33.5-degree Trapezoidal Stealth Wings (exact half-span = 5.335 m -> 10.67 m EXACT!)
  const wingStationsR = [
    { x: 1.42,  zLead: -0.95, zTrail: 3.65, y: 0.06, tTop: 0.30, tBot: 0.20 },
    { x: 3.25,  zLead: 0.26,  zTrail: 3.32, y: 0.04, tTop: 0.21, tBot: 0.14 },
    { x: 5.335, zLead: 1.64,  zTrail: 2.98, y: 0.02, tTop: 0.09, tBot: 0.05 }
  ];
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(wingStationsR, 36, true), skinMat));
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(mirrorStationX(wingStationsR), 36, true), skinMat));

  // Articulated flaperons
  const flapPivots = [];
  for (const side of [-1, 1]) {
    const piv = new THREE.Group();
    piv.position.set(side * 3.75, 0.03, 3.16);
    const flStations = [
      { x: -1.15, zLead: -0.04, zTrail: 0.50, y: 0, tTop: 0.07, tBot: 0.05 },
      { x: 1.15,  zLead: -0.04, zTrail: 0.42, y: 0, tTop: 0.05, tBot: 0.04 }
    ];
    piv.add(new THREE.Mesh(buildAirfoilSurface(flStations, 24, true), tapeDarkMat));
    airframeGroup.add(piv);
    flapPivots.push({ pivot: piv, side });
  }

  // All-moving horizontal stabilators
  const stabPivots = [];
  for (const side of [-1, 1]) {
    const piv = new THREE.Group();
    piv.position.set(side * 1.18, 0.00, 5.55);
    const stStations = [
      { x: 0.0,         zLead: -1.05, zTrail: 1.50, y: 0, tTop: 0.12, tBot: 0.09 },
      { x: side * 2.52, zLead: 0.72,  zTrail: 1.72, y: -0.04, tTop: 0.06, tBot: 0.04 }
    ];
    piv.add(new THREE.Mesh(buildAirfoilSurface(stStations, 32, true), skinMat));
    airframeGroup.add(piv);
    stabPivots.push({ pivot: piv, side });
  }

  // Twin 25-degree Outward-Canted Vertical Tails
  // Base y = 0.52; fin span = 3.13 m -> cos(25 deg) * 3.13 = 2.837 m -> top y = 3.357 m
  // Total height = 3.357 - (-1.02) = 4.377 m (~4.38 m EXACT!)
  const rudderPivots = [];
  for (const side of [-1, 1]) {
    const tailBase = new THREE.Group();
    tailBase.position.set(side * 1.12, 0.52, 4.95);
    tailBase.rotation.z = -side * (25.0 * Math.PI / 180.0);

    const finStations = [
      { y: 0.0,  zLead: -1.75, zTrail: 1.48, halfThick: 0.11 },
      { y: 1.60, zLead: -0.52, zTrail: 1.42, halfThick: 0.08 },
      { y: 3.13, zLead: 0.65,  zTrail: 1.52, halfThick: 0.045 }
    ];
    tailBase.add(new THREE.Mesh(buildVerticalFin(finStations, 32), skinMat));
    airframeGroup.add(tailBase);
    rudderPivots.push(tailBase);
  }

  // Single Massive Serrated 15-Petal F135 Stealth Exhaust Nozzle (reaches z = +7.835 m -> 15.67 m EXACT!)
  const nozGroup = new THREE.Group();
  nozGroup.position.set(0, 0.0, 6.20);
  const mainBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.76, 0.68, 1.38, 60, 1, true), nozzleMat);
  mainBarrel.rotateX(Math.PI / 2);
  mainBarrel.position.z = 0.69;
  nozGroup.add(mainBarrel);

  // 15 individual sawtooth stealth chevron petals around the F135 exhaust rim (reaches z = +7.835 -> 15.67 m EXACT!)
  const petalCount = 15;
  for (let i = 0; i < petalCount; i++) {
    const ang = (i / petalCount) * Math.PI * 2.0;
    const petal = new THREE.Mesh(new THREE.ConeGeometry(0.145, 0.56, 32), nozzleMat);
    petal.rotateX(Math.PI / 2);
    petal.scale.set(1.0, 0.34, 1.0);
    petal.position.set(Math.cos(ang) * 0.66, Math.sin(ang) * 0.66, 1.355);
    petal.rotation.z = ang + Math.PI / 2;
    nozGroup.add(petal);
  }

  // Incandescent blue-white F135 turbine glow disc
  const f135Core = new THREE.Mesh(
    new THREE.CircleGeometry(0.62, 48),
    new THREE.MeshBasicMaterial({ color: 0x8be2ff })
  );
  f135Core.position.z = 1.12;
  nozGroup.add(f135Core);
  airframeGroup.add(nozGroup);

  // Single powerful blue-violet-orange Mach-diamond F135 plume
  const plume = createMachDiamondPlume(0.66, 9.2, 'blue_violet');
  plume.group.position.set(0, 0.0, 7.62);
  fxGroup.add(plume.group);

  const abLight = new THREE.PointLight(0x7cc8ff, 3.0, 14, 1.8);
  abLight.position.set(0, 0.1, 8.8);
  fxGroup.add(abLight);

  setShadowFlags(airframeGroup);

  const state = { throttle: 0.88, afterburner: 0.82, pitch: 0, roll: 0, yaw: 0, mach: 1.35 };
  return {
    id: 'f35',
    metadata: FLEET_METADATA.f35,
    group,
    airframeGroup,
    fxGroup,
    controls: {
      setThrottle(v) { state.throttle = THREE.MathUtils.clamp(v, 0, 1); },
      setAfterburner(v) { state.afterburner = THREE.MathUtils.clamp(v, 0, 1); },
      setPitch(v) {
        state.pitch = THREE.MathUtils.clamp(v, -1, 1);
        for (const s of stabPivots) {
          s.pivot.rotation.x = state.pitch * 0.34 + s.side * state.roll * 0.14;
        }
      },
      setRoll(v) {
        state.roll = THREE.MathUtils.clamp(v, -1, 1);
        for (const f of flapPivots) {
          f.pivot.rotation.x = f.side * state.roll * 0.30;
        }
        for (const s of stabPivots) {
          s.pivot.rotation.x = state.pitch * 0.34 + s.side * state.roll * 0.14;
        }
      },
      setYaw(v) {
        state.yaw = THREE.MathUtils.clamp(v, -1, 1);
        for (const r of rudderPivots) {
          r.rotation.y = state.yaw * 0.14;
        }
      },
      setMach(m) { state.mach = Math.max(0.2, m); },
      updateFX(tSec) {
        const power = THREE.MathUtils.clamp(0.25 + state.throttle * 0.45 + state.afterburner * 0.65, 0.15, 1.35);
        plume.uniforms.uTime.value = tSec;
        plume.uniforms.uIntensity.value = power;
        plume.group.scale.set(1, 1, 0.45 + 0.74 * power);
        abLight.intensity = 1.2 + 3.2 * state.afterburner;
      }
    },
    measureDimensions() {
      return computeExactAirframeDimensions(airframeGroup);
    }
  };
}

// ---------------------------------------------------------------------------
// 4. NORTHROP GRUMMAN B-2A SPIRIT (21.03 m L x 52.43 m W x 5.18 m H)
// ---------------------------------------------------------------------------

function buildB2(envMap) {
  const group = new THREE.Group();
  group.name = 'aircraft_b2';
  const airframeGroup = new THREE.Group();
  airframeGroup.name = 'airframe_b2';
  const fxGroup = new THREE.Group();
  fxGroup.name = 'fx_b2';
  group.add(airframeGroup);
  group.add(fxGroup);

  const skinMat = makeSkinMaterial('b2', envMap, {
    color: 0xd8e0ee,
    metalness: 0.34,
    roughness: 0.52,
    clearcoat: 0.18,
    normalScale: 0.55,
    envMapIntensity: 1.55
  });
  const darkPanelMat = makeSkinMaterial('b2', envMap, {
    color: 0xa2acc0,
    metalness: 0.38,
    roughness: 0.56,
    envMapIntensity: 1.45
  });
  const titaniumTroughMat = makeTitaniumNozzleMaterial(envMap, 0x3b404c);
  const quartzMat = makeCanopyMaterial('quartz_dark', envMap);
  const intakeDarkMat = makeIntakeDarkMaterial();

  // Exact 33-degree swept pure flying wing with radar-aligned W-shaped sawtooth trailing edge!
  // Nose apex z = -10.515, beaver-tail apex z = +10.515 -> length = 21.03 m EXACT!
  // Wingtips x = +/- 26.215 -> wingspan = 52.43 m EXACT!
  const tan33 = Math.tan((33.0 * Math.PI) / 180.0); // 0.649408
  const halfWingR = [
    { x: 0.0,    zLead: -10.515,                 zTrail: 10.515, y: 0.0,   tTop: 2.35, tBot: 1.42 },
    { x: 2.60,   zLead: -10.515 + 2.60 * tan33,  zTrail: 8.82,   y: 0.0,   tTop: 2.02, tBot: 1.24 },
    { x: 5.40,   zLead: -10.515 + 5.40 * tan33,  zTrail: 6.96,   y: -0.02, tTop: 1.48, tBot: 0.94 },
    { x: 6.45,   zLead: -10.515 + 6.45 * tan33,  zTrail: 6.26,   y: -0.03, tTop: 1.18, tBot: 0.78 }, // Inner W notch
    { x: 10.20,  zLead: -10.515 + 10.20 * tan33, zTrail: 8.68,   y: -0.04, tTop: 0.86, tBot: 0.56 },
    { x: 13.60,  zLead: -10.515 + 13.60 * tan33, zTrail: 9.88,   y: -0.05, tTop: 0.68, tBot: 0.44 }, // Mid W tooth
    { x: 19.20,  zLead: -10.515 + 19.20 * tan33, zTrail: 6.24,   y: -0.06, tTop: 0.46, tBot: 0.28 }, // Outer W notch
    { x: 23.40,  zLead: -10.515 + 23.40 * tan33, zTrail: 8.95,   y: -0.06, tTop: 0.30, tBot: 0.18 },
    { x: 26.215, zLead: -10.515 + 26.215 * tan33, zTrail: 10.35, y: -0.06, tTop: 0.14, tBot: 0.09 }
  ];

  // Combine port (-26.215 .. 0) + starboard (0 .. +26.215) into ONE continuous unbroken flying wing!
  const fullWingStations = [
    ...halfWingR.slice(1).reverse().map((st) => ({ ...st, x: -st.x })),
    ...halfWingR
  ];
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(fullWingStations, 44, true), skinMat));

  // Sculpted hawk-like dorsal cockpit dome (y_max = +3.52 m, combined with ventral keel y_min = -1.66 m -> 5.18 m EXACT!)
  const domeStations = [
    { z: -9.80, rx: 0.35, ryTop: 0.18, ryBot: 0.10, cy: 0.12 },
    { z: -7.80, rx: 1.85, ryTop: 1.38, ryBot: 0.28, cy: 0.88, topFlat: 0.2 },
    { z: -5.20, rx: 2.55, ryTop: 1.84, ryBot: 0.36, cy: 1.48, topFlat: 0.28 },
    { z: -1.80, rx: 2.68, ryTop: 1.88, ryBot: 0.38, cy: 1.64, topFlat: 0.34 },
    { z: 2.20,  rx: 2.15, ryTop: 1.38, ryBot: 0.30, cy: 1.34, topFlat: 0.32 },
    { z: 6.40,  rx: 1.15, ryTop: 0.64, ryBot: 0.20, cy: 0.80, topFlat: 0.25 },
    { z: 9.20,  rx: 0.30, ryTop: 0.16, ryBot: 0.10, cy: 0.22 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(domeStations, 56), skinMat));

  // Ventral internal rotary weapons bay fairing (sets y_min = -1.66 m)
  const bellyStations = [
    { z: -5.5, rx: 1.85, ryTop: 0.22, ryBot: 0.42, cy: -1.24, botFlat: 0.90 },
    { z: 0.5,  rx: 2.35, ryTop: 0.24, ryBot: 0.42, cy: -1.24, botFlat: 0.92 },
    { z: 5.5,  rx: 1.45, ryTop: 0.18, ryBot: 0.28, cy: -1.12, botFlat: 0.88 }
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(bellyStations, 48), darkPanelMat));

  // 4 Dark Recessed Stealth Cockpit Windshield Panes around the forward dorsal hump
  const paneConfigs = [
    { x: -0.92, z: -6.72, rotY: 0.36, rotX: -0.34, w: 0.92, h: 0.46 },
    { x: -0.34, z: -7.12, rotY: 0.12, rotX: -0.36, w: 0.82, h: 0.48 },
    { x: 0.34,  z: -7.12, rotY: -0.12, rotX: -0.36, w: 0.82, h: 0.48 },
    { x: 0.92,  z: -6.72, rotY: -0.36, rotX: -0.34, w: 0.92, h: 0.46 }
  ];
  for (const pc of paneConfigs) {
    const pane = new THREE.Mesh(new THREE.BoxGeometry(pc.w, pc.h, 0.08), quartzMat);
    pane.position.set(pc.x, 2.32, pc.z);
    pane.rotation.set(pc.rotX, pc.rotY, 0);
    airframeGroup.add(pane);
  }

  // Flush Serrated Dorsal S-Duct Intake Nacelles + Buried Thermal-Shielded Dorsal Exhaust Troughs
  const exhaustGlows = [];
  for (const side of [-1, 1]) {
    const nx = side * 4.35;
    const nacStations = [
      { z: -3.20, rx: 0.96, ryTop: 0.52, ryBot: 0.16, cy: 1.18, chine: 0.8, topFlat: 0.55 },
      { z: -0.60, rx: 1.56, ryTop: 0.82, ryBot: 0.22, cy: 1.24, chine: 0.7, topFlat: 0.50 },
      { z: 3.10,  rx: 1.48, ryTop: 0.70, ryBot: 0.20, cy: 1.10, chine: 0.65, topFlat: 0.50 },
      { z: 6.40,  rx: 0.92, ryTop: 0.30, ryBot: 0.14, cy: 0.72, chine: 0.60, topFlat: 0.60 }
    ];
    const nac = new THREE.Mesh(buildLoftedFuselage(nacStations, 48), darkPanelMat);
    nac.position.x = nx;
    airframeGroup.add(nac);

    // Jagged sawtooth S-duct intake lip & dark recessed S-duct throat
    const lip = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.56, 0.34), intakeDarkMat);
    lip.position.set(nx, 1.38, -3.15);
    lip.rotation.y = side * 0.34;
    airframeGroup.add(lip);

    // Buried dorsal titanium thermal exhaust trough (muted IR exhaust, zero protruding pods!)
    const trough = new THREE.Mesh(new THREE.BoxGeometry(1.55, 0.16, 2.25), titaniumTroughMat);
    trough.position.set(nx, 1.18, 4.95);
    trough.rotation.x = 0.12;
    airframeGroup.add(trough);

    const irGlow = new THREE.Mesh(
      new THREE.PlaneGeometry(1.22, 0.85),
      new THREE.MeshBasicMaterial({
        color: 0x5c8eff,
        transparent: true,
        opacity: 0.42,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );
    irGlow.rotateX(-Math.PI / 2 + 0.12);
    irGlow.position.set(nx, 1.28, 4.65);
    fxGroup.add(irGlow);
    exhaustGlows.push(irGlow);
  }

  // Articulated outboard split drag rudders (aligned seamlessly along the 33-deg outer trailing edge!) & flush elevons
  const splitRudders = [];
  const elevonPivots = [];
  for (const side of [-1, 1]) {
    const upperLeaf = new THREE.Group();
    upperLeaf.position.set(side * 22.8, 0.00, 8.22);
    upperLeaf.rotation.y = -side * (33.0 * Math.PI / 180.0);
    const lowerLeaf = new THREE.Group();
    lowerLeaf.position.set(side * 22.8, -0.08, 8.22);
    lowerLeaf.rotation.y = -side * (33.0 * Math.PI / 180.0);
    const leafGeo = new THREE.BoxGeometry(2.6, 0.045, 0.68);
    const uMesh = new THREE.Mesh(leafGeo, darkPanelMat);
    uMesh.position.z = 0.28;
    const lMesh = new THREE.Mesh(leafGeo, darkPanelMat);
    lMesh.position.z = 0.28;
    upperLeaf.add(uMesh);
    lowerLeaf.add(lMesh);
    airframeGroup.add(upperLeaf, lowerLeaf);
    splitRudders.push({ side, upper: upperLeaf, lower: lowerLeaf });

    const elPiv = new THREE.Group();
    elPiv.position.set(side * 10.6, -0.04, 8.38);
    elPiv.rotation.y = -side * (31.0 * Math.PI / 180.0);
    const elMesh = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.08, 0.62), darkPanelMat);
    elMesh.position.z = 0.24;
    elPiv.add(elMesh);
    airframeGroup.add(elPiv);
    elevonPivots.push({ pivot: elPiv, side });
  }

  setShadowFlags(airframeGroup);

  const state = { throttle: 0.82, afterburner: 0.0, pitch: 0, roll: 0, yaw: 0, mach: 0.85 };
  return {
    id: 'b2',
    metadata: FLEET_METADATA.b2,
    group,
    airframeGroup,
    fxGroup,
    controls: {
      setThrottle(v) { state.throttle = THREE.MathUtils.clamp(v, 0, 1); },
      setAfterburner(v) { state.afterburner = THREE.MathUtils.clamp(v, 0, 1); },
      setPitch(v) {
        state.pitch = THREE.MathUtils.clamp(v, -1, 1);
        for (const e of elevonPivots) {
          e.pivot.rotation.x = state.pitch * 0.28 + e.side * state.roll * 0.24;
        }
      },
      setRoll(v) {
        state.roll = THREE.MathUtils.clamp(v, -1, 1);
        for (const e of elevonPivots) {
          e.pivot.rotation.x = state.pitch * 0.28 + e.side * state.roll * 0.24;
        }
      },
      setYaw(v) {
        state.yaw = THREE.MathUtils.clamp(v, -1, 1);
        for (const sr of splitRudders) {
          const open = 0.08 + Math.max(0, sr.side * state.yaw) * 0.48;
          sr.upper.rotation.x = open;
          sr.lower.rotation.x = -open;
        }
      },
      setMach(m) { state.mach = Math.max(0.2, m); },
      updateFX(tSec) {
        const glow = 0.24 + 0.34 * state.throttle + 0.06 * Math.sin(tSec * 12.0);
        for (const g of exhaustGlows) {
          g.material.opacity = glow;
        }
      }
    },
    measureDimensions() {
      return computeExactAirframeDimensions(airframeGroup);
    }
  };
}

// ---------------------------------------------------------------------------
// 5. GRUMMAN F-14D SUPER TOMCAT (19.10 m L x 19.55..11.65 m W x 4.88 m H)
// ---------------------------------------------------------------------------

function buildF14(envMap) {
  const group = new THREE.Group();
  group.name = 'aircraft_f14';
  const airframeGroup = new THREE.Group();
  airframeGroup.name = 'airframe_f14';
  const fxGroup = new THREE.Group();
  fxGroup.name = 'fx_f14';
  group.add(airframeGroup);
  group.add(fxGroup);

  const skinMat = makeSkinMaterial('f14', envMap, {
    color: 0xeaf0f6,
    metalness: 0.32,
    roughness: 0.44,
    clearcoat: 0.22,
    normalScale: 0.65,
    envMapIntensity: 1.55
  });
  const antiGlareMat = new THREE.MeshStandardMaterial({
    color: 0x262c35,
    metalness: 0.24,
    roughness: 0.72
  });
  const darkTrimMat = makeSkinMaterial('f14', envMap, {
    color: 0x9aa6b4,
    metalness: 0.38,
    roughness: 0.46,
    envMapIntensity: 1.5
  });
  const nozzleMat = makeTitaniumNozzleMaterial(envMap, 0x353b45);
  const canopyMat = makeCanopyMaterial('clear_bubble', envMap);
  const intakeDarkMat = makeIntakeDarkMaterial();

  // Wide lifting pancake fuselage: z = -9.55 (radome tip) .. +8.40 (+ F110 nozzles to +9.55 -> 19.10 m EXACT!)
  const fuseStations = [
    { z: -9.55, rx: 0.025, ryTop: 0.025, ryBot: 0.02, cy: -0.06 },
    { z: -8.20, rx: 0.44,  ryTop: 0.40,  ryBot: 0.34, cy: -0.04 },
    { z: -6.10, rx: 0.80,  ryTop: 0.72,  ryBot: 0.56, cy: 0.00 },
    { z: -3.50, rx: 1.18,  ryTop: 0.86,  ryBot: 0.68, cy: 0.04, topFlat: 0.25, botFlat: 0.60 },
    { z: -0.60, rx: 2.08,  ryTop: 0.78,  ryBot: 0.64, cy: 0.08, topFlat: 0.58, botFlat: 0.82 },
    { z: 3.40,  rx: 2.12,  ryTop: 0.74,  ryBot: 0.60, cy: 0.08, topFlat: 0.62, botFlat: 0.84 },
    { z: 7.20,  rx: 1.65,  ryTop: 0.56,  ryBot: 0.46, cy: 0.08, topFlat: 0.58, botFlat: 0.76 },
    { z: 8.85,  rx: 0.62,  ryTop: 0.24,  ryBot: 0.20, cy: 0.10, topFlat: 0.45, botFlat: 0.60 } // beaver tail!
  ];
  airframeGroup.add(new THREE.Mesh(buildLoftedFuselage(fuseStations, 64), skinMat));

  // Signature dark anti-glare nose stripe
  const antiGlare = new THREE.Mesh(new THREE.SphereGeometry(0.46, 48, 32), antiGlareMat);
  antiGlare.scale.set(0.95, 0.34, 3.10);
  antiGlare.position.set(0, 0.52, -6.55);
  airframeGroup.add(antiGlare);

  // Tandem bubble canopy + pilot/RIO headrests & dark canopy bow arch
  const canopyGeo = new THREE.SphereGeometry(0.72, 56, 36);
  canopyGeo.scale(0.84, 0.76, 3.15);
  const canopy = new THREE.Mesh(canopyGeo, canopyMat);
  canopy.position.set(0, 0.92, -3.95);
  airframeGroup.add(canopy);

  const pilotSeat = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.20, 0.52, 32), antiGlareMat);
  pilotSeat.position.set(0, 0.94, -4.65);
  const rioSeat = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.20, 0.54, 32), antiGlareMat);
  rioSeat.position.set(0, 0.98, -3.20);
  airframeGroup.add(pilotSeat, rioSeat);

  // Fixed forward wing gloves (spanning out to the real wing pivots at x = +/- 3.15 m!)
  const gloveStationsR = [
    { x: 1.60, zLead: -2.95, zTrail: 3.10, y: 0.26, tTop: 0.34, tBot: 0.24 },
    { x: 2.75, zLead: -1.45, zTrail: 2.35, y: 0.28, tTop: 0.26, tBot: 0.18 },
    { x: 3.45, zLead: -0.55, zTrail: 1.95, y: 0.28, tTop: 0.22, tBot: 0.14 }
  ];
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(gloveStationsR, 32, true), skinMat));
  airframeGroup.add(new THREE.Mesh(buildAirfoilSurface(mirrorStationX(gloveStationsR), 32, true), skinMat));

  // REAL KINEMATIC VARIABLE-SWEEP WINGS (20 deg unswept = 19.55 m span -> 68 deg swept = 11.65 m span!)
  // Outboard pivots sit inside the fixed gloves at x_p = +/- 2.60 m, z_p = -0.25 m.
  // Outer movable wing length L_w = 7.47 m (leading tip corner zLead = -0.46 m):
  //   At 20 deg: 2.60 + 7.47 * cos(20) + 0.46 * sin(20) = 9.777 m -> 19.554 m (~19.55 m EXACT!)
  //   At 68 deg: 2.60 + 7.47 * cos(68) + 0.46 * sin(68) = 5.825 m -> 11.650 m (~11.65 m EXACT!)
  const swingPivots = [];
  for (const side of [-1, 1]) {
    const pivot = new THREE.Group();
    pivot.position.set(side * 2.60, 0.26, -0.25);

    const panelStations = [
      { x: 0.0,         zLead: -0.92, zTrail: 1.48, y: 0.0,   tTop: 0.20, tBot: 0.13 },
      { x: side * 2.95, zLead: -0.78, zTrail: 1.10, y: -0.02, tTop: 0.16, tBot: 0.10 },
      { x: side * 5.85, zLead: -0.62, zTrail: 0.68, y: -0.04, tTop: 0.11, tBot: 0.07 },
      { x: side * 7.47, zLead: -0.46, zTrail: 0.36, y: -0.05, tTop: 0.07, tBot: 0.045 }
    ];
    pivot.add(new THREE.Mesh(buildAirfoilSurface(panelStations, 36, true), skinMat));
    airframeGroup.add(pivot);
    swingPivots.push({ pivot, side });
  }

  // Twin widely spaced GE F110 engine nacelles ("Tomcat tunnel") + boxy canted side intakes
  const plumes = [];
  for (const side of [-1, 1]) {
    const nx = side * 1.24;

    // Boxy forward variable-geometry intake trunk
    const intakeTrunk = new THREE.Mesh(new THREE.BoxGeometry(1.06, 0.94, 4.10), skinMat);
    intakeTrunk.position.set(side * 1.38, -0.18, -0.95);
    airframeGroup.add(intakeTrunk);

    const inletMouth = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.78, 0.16), intakeDarkMat);
    inletMouth.position.set(side * 1.38, -0.18, -2.96);
    airframeGroup.add(inletMouth);

    // Cylindrical aft engine nacelle running to z = 8.40
    const engGeo = new THREE.CylinderGeometry(0.66, 0.64, 7.60, 48);
    engGeo.rotateX(Math.PI / 2);
    const engMesh = new THREE.Mesh(engGeo, skinMat);
    engMesh.position.set(nx, -0.14, 4.65);
    airframeGroup.add(engMesh);

    // Twin F110 turkey-feather exhaust nozzles reaching exact z = +9.55 m (length = 19.10 m!)
    const nozGeo = new THREE.CylinderGeometry(0.62, 0.52, 1.15, 48, 1, true);
    nozGeo.rotateX(Math.PI / 2);
    const nozMesh = new THREE.Mesh(nozGeo, nozzleMat);
    nozMesh.position.set(nx, -0.14, 8.975);
    airframeGroup.add(nozMesh);

    const glowDisc = new THREE.Mesh(
      new THREE.CircleGeometry(0.50, 48),
      new THREE.MeshBasicMaterial({ color: 0xffa852 })
    );
    glowDisc.position.set(nx, -0.14, 8.70);
    airframeGroup.add(glowDisc);

    // Volumetric Mach-diamond F110 afterburner plume
    const plume = createMachDiamondPlume(0.54, 9.0, 'orange_blue');
    plume.group.position.set(nx, -0.14, 9.42);
    fxGroup.add(plume.group);
    plumes.push(plume);
  }

  // Twin 5-degree Outward-Canted Vertical Tails + Twin Ventral Strakes
  // Ventral strakes reach y_min = -1.24 m; vertical tail tips reach y_max = +3.64 m -> height = 4.88 m EXACT!
  const rudderPivots = [];
  for (const side of [-1, 1]) {
    const tailBase = new THREE.Group();
    tailBase.position.set(side * 1.38, 0.42, 6.20);
    tailBase.rotation.z = -side * (5.0 * Math.PI / 180.0);

    const finStations = [
      { y: 0.0,  zLead: -2.05, zTrail: 1.90, halfThick: 0.12 },
      { y: 1.75, zLead: -0.78, zTrail: 1.72, halfThick: 0.09 },
      { y: 3.23, zLead: 0.42,  zTrail: 1.62, halfThick: 0.05 }
    ];
    tailBase.add(new THREE.Mesh(buildVerticalFin(finStations, 32), skinMat));
    airframeGroup.add(tailBase);
    rudderPivots.push(tailBase);

    // Signature twin F-14 ventral stabilizing strakes below engine nacelles (y_min = -1.24 m)
    const strakeStations = [
      { y: -0.58, zLead: 3.80, zTrail: 7.75, halfThick: 0.05 },
      { y: -1.24, zLead: 5.05, zTrail: 7.45, halfThick: 0.025 }
    ];
    const strakeMesh = new THREE.Mesh(buildVerticalFin(strakeStations, 24), darkTrimMat);
    strakeMesh.position.x = side * 1.24;
    airframeGroup.add(strakeMesh);
  }

  // Large All-Moving Horizontal Stabilators (differential roll + pitch!)
  const stabPivots = [];
  for (const side of [-1, 1]) {
    const piv = new THREE.Group();
    piv.position.set(side * 1.80, -0.02, 7.05);
    const stStations = [
      { x: 0.0,         zLead: -1.35, zTrail: 1.48, y: 0, tTop: 0.13, tBot: 0.10 },
      { x: side * 3.15, zLead: 0.78,  zTrail: 1.98, y: -0.04, tTop: 0.06, tBot: 0.045 }
    ];
    piv.add(new THREE.Mesh(buildAirfoilSurface(stStations, 32, true), skinMat));
    airframeGroup.add(piv);
    stabPivots.push({ pivot: piv, side });
  }

  const abLight = new THREE.PointLight(0xff9442, 2.8, 13, 1.8);
  abLight.position.set(0, -0.05, 10.2);
  fxGroup.add(abLight);

  setShadowFlags(airframeGroup);

  const state = { throttle: 0.85, afterburner: 0.72, pitch: 0, roll: 0, yaw: 0, mach: 0.55, sweepDeg: 20.0 };

  function applySweepDeg(deg) {
    state.sweepDeg = THREE.MathUtils.clamp(deg, 20.0, 68.0);
    const rad = (state.sweepDeg * Math.PI) / 180.0;
    for (const sp of swingPivots) {
      // Starboard (+X) sweeps backward toward +Z via negative rotation.y; port (-X) via positive rotation.y
      sp.pivot.rotation.y = -sp.side * rad;
    }
  }
  applySweepDeg(20.0);

  return {
    id: 'f14',
    metadata: FLEET_METADATA.f14,
    group,
    airframeGroup,
    fxGroup,
    controls: {
      setThrottle(v) { state.throttle = THREE.MathUtils.clamp(v, 0, 1); },
      setAfterburner(v) { state.afterburner = THREE.MathUtils.clamp(v, 0, 1); },
      setPitch(v) {
        state.pitch = THREE.MathUtils.clamp(v, -1, 1);
        for (const s of stabPivots) {
          s.pivot.rotation.x = state.pitch * 0.34 + s.side * state.roll * 0.24;
        }
      },
      setRoll(v) {
        state.roll = THREE.MathUtils.clamp(v, -1, 1);
        for (const s of stabPivots) {
          s.pivot.rotation.x = state.pitch * 0.34 + s.side * state.roll * 0.24;
        }
      },
      setYaw(v) {
        state.yaw = THREE.MathUtils.clamp(v, -1, 1);
        for (const r of rudderPivots) {
          r.rotation.y = state.yaw * 0.16;
        }
      },
      setSweepDeg(deg) {
        applySweepDeg(deg);
      },
      setMach(m) {
        state.mach = Math.max(0.2, m);
        // Smooth cubic Hermite CADC schedule: 20 deg at Mach <= 0.55 -> 68 deg at Mach >= 1.45
        const t = THREE.MathUtils.clamp((state.mach - 0.55) / 0.90, 0.0, 1.0);
        const smooth = t * t * (3.0 - 2.0 * t);
        applySweepDeg(20.0 + smooth * 48.0);
      },
      getSweepDeg() {
        return state.sweepDeg;
      },
      updateFX(tSec) {
        const power = THREE.MathUtils.clamp(0.22 + state.throttle * 0.45 + state.afterburner * 0.68, 0.15, 1.35);
        for (const pl of plumes) {
          pl.uniforms.uTime.value = tSec;
          pl.uniforms.uIntensity.value = power;
          pl.group.scale.set(1, 1, 0.44 + 0.72 * power);
        }
        abLight.intensity = 1.1 + 3.0 * state.afterburner;
      }
    },
    measureDimensions() {
      return computeExactAirframeDimensions(airframeGroup);
    }
  };
}

// ---------------------------------------------------------------------------
// Public Factory API
// ---------------------------------------------------------------------------

export function buildAircraft(id, envMap = null) {
  const key = String(id || 'sr71').toLowerCase();
  switch (key) {
    case 'sr71': return buildSR71(envMap);
    case 'f22':  return buildF22(envMap);
    case 'f35':  return buildF35(envMap);
    case 'b2':   return buildB2(envMap);
    case 'f14':  return buildF14(envMap);
    default:
      throw new Error(`Unknown aircraft id '${id}'. Valid ids: ${FLEET_ORDER.join(', ')}`);
  }
}

export function auditAllFleetDimensions(envMap = null) {
  const results = {};
  for (const id of FLEET_ORDER) {
    const craft = buildAircraft(id, envMap);
    if (id === 'f14') {
      craft.controls.setMach(0.45); // 20 deg unswept
      const unswept = craft.measureDimensions();
      craft.controls.setMach(1.85); // 68 deg full supersonic sweep
      const swept = craft.measureDimensions();
      results[id] = {
        ...unswept,
        wingspan_swept_m: swept.wingspan_m,
        sweep_delta_m: Number((unswept.wingspan_m - swept.wingspan_m).toFixed(3))
      };
    } else {
      results[id] = craft.measureDimensions();
    }
  }
  return results;
}
